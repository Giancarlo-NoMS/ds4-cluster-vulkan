# HANDOFF — DSpark Vulkan SMALLN e otimizações de cluster

**Data:** 2026-08-20
**Estado:** funcional e estável; `verify_layer` atribuído no par, ainda mais
lento que o target sem especulação; Q8 grouped SMALLN transferiu para o
cluster (+2,1% no par de logs retido); atenção K/V dequant-once foi testada no
par e a geração permaneceu em 9,2 t/s, sem incremento E2E mensurável
**Par atual:** líder Ryzen 5 8600G / Radeon 760M / 96 GB (memória informada
temporariamente em DDR5-7200) e worker Ryzen 7 8700G / Radeon 780M / 48 GB
**Hardware de destino futuro:** cluster 2× Ryzen 7 8700G
**Modelo atual:** DeepSeek-V4-Flash preview + seu GGUF de suporte DSpark
**Último binário medido no cluster:** `ds4` SHA-256
`6cfd13ed943e814cb5620cd22b86fbf5100acae65a54f6141b8ae63219201c35`

**Build diagnóstica medida no par atual:** `ds4` SHA-256
`374ddea0b089236b8fd0e483c981f79cdf032a5878c10e0ac8dbd5f19b24f95f`;
`ds4-server` SHA-256
`38fcec7b407b3f5fbc490eb249fa7bcb5a3febaf90bf7937b5ea8eeb89bc5466`.
Ela acrescenta atribuição opt-in/estatística do verifier. O perfil está em
`log/log_dspark/dspark-next.log` (líder) e
`log/log_dspark/worker_new.log` (worker).

**Candidato local atual (Q8 grouped + atenção dequant-once):** `ds4` SHA-256
`ca8623a04c887f5eb3964650106e89169fb653dd1981d9b83773057c68fff42a`;
`ds4-server` SHA-256
`2b48a280fdc0dcd27a94e57ded6b47eeb6793a5842018221f412af753814545b`.

## Resumo para retomar em 30 segundos

O DSpark não crasha mais e agora propõe drafts corretos. No último run de
cluster (`dspark-next.log`) aceitou 19/21 drafts, 90,48%, sem erros ou
fallbacks. As otimizações mais recentes reduziram o agregado especulativo em
2,01% e elevaram a geração de 9,07 para 9,17 t/s em comparação com
`dspark-smalln.log`. A carga lógica foi exatamente igual nos dois runs, o que
torna o A/B interno confiável.

Ainda não há ganho líquido: o controle informado sem DSpark foi ~9,7 t/s e
`net_saved=-1913,465 ms` no último A/B sem instrumentação. O perfil novo
fechou a atribuição: no líder, Q8 SMALLN + Q8 grouped somam ~48,3% do tempo de
GPU do verifier, MoE ~20,9--23,4%, F16 ~11--12%, atenção ~10% e normalização
~8%. O RDMA efetivo custa somente ~0,44--0,48 ms por gate; não é o gargalo.

Depois desse perfil, entrou um kernel específico para o `out_a` Q8 agrupado do
attention. Na 760M, com a geometria real de 34 MiB, ele reduziu o microbench de
0,745 para 0,437 ms em N=2 e de 1,119 para 0,477 ms em N=3. A projeção sobre o
perfil do cluster é economizar ~12,5/~26,0 ms por verifier, respectivamente;
o par final de logs transferiu isso para **9,02→9,21 t/s (+2,1%)**, com
prefill 10,15→10,14 t/s. Só um par ficou retido nos arquivos, embora o usuário
tenha observado o mesmo ganho em repetições anteriores, portanto a direção é
forte mas a variância ainda não está quantificada.

O passo seguinte foi implementado no shader de atenção baseline. Como o
MLA usa a mesma linha latente como K e V, a linha arredondada para o produto QK
agora permanece em registradores e é reutilizada no acúmulo de V, evitando a
segunda leitura/conversão. Em 64 heads × 192 linhas de cache, a 760M passou de
0,506→0,310 ms em N=2 e 0,667→0,408 ms em N=3, redução de ~39%. O caminho é
bit-exato contra o reload antigo. O usuário testou o candidato no cluster e a
geração permaneceu em **9,2 t/s**. Isso é coerente com o teto projetado de
~70 ms em toda a execução e classifica a transferência E2E como não mensurável,
não como regressão.

O rank crítico é o líder 760M, que também possui 65% dos experts. Em
verificações regulares, seus kernels gastaram 193,60 ms contra 146,75 ms no
worker em N=2 e 240,22 contra 182,74 ms em N=3: cerca de 1,32×, não 2,8×.
A razão próxima de 2,8× aparece especificamente no `MoE sum6` e é coerente
com 65/35 de trabalho multiplicado por 12/8 CUs. O worker espera o líder nos
gates, por isso wall time ou `exchange` do worker não mede seu custo de GPU.

Não limpar nem resetar a árvore: há muitas alterações do projeto e artefatos
de teste ainda sem commit. Os logs e documentos desta sessão são parte da
evidência.

## Último comando diagnóstico do líder

```sh
DS4_TP_RDMA_RC=1 \
DS4_VK_TS=1 DS4_TP_GATE_TRACE=1 DS4_DSPARK_VERIFY_PROFILE=1 \
DS4_DSPARK_STATS=1 \
./ds4 --cuda \
  --role coordinator --tensor-parallel --listen 0.0.0.0 50052 \
  --transport rdma --rdma-device rocep1s0f0 --rdma-gid-index 4 \
  --tp-expert-percent 65 \
  -m ds4flash.gguf \
  --mtp /home/terminator/ds4/gguf/DeepSeek-V4-Flash-DSpark-support.gguf \
  --dspark --temp 0 \
  -c 32768 -p "faca um jogo pong html js" -n 256 \
  2> log/log_dspark/dspark-next.log
```

O worker deve usar o mesmo binário e o mesmo GGUF base; não precisa de
`--mtp`:

```sh
DS4_TP_RDMA_RC=1 \
DS4_VK_TS=1 DS4_TP_GATE_TRACE=1 DS4_DSPARK_VERIFY_PROFILE=1 \
./ds4 --cuda \
  --role worker --tensor-parallel --coordinator <LEADER_IP> 50052 \
  --transport rdma --rdma-device rocep1s0f0 --rdma-gid-index 4 \
  --tp-expert-percent 65 \
  -m ds4flash.gguf -c 32768 \
  2> log/log_dspark/worker_new.log
```

Manter `DS4_TP_RDMA_RC=1` e o mesmo `--tp-expert-percent` nos dois nós.
`--cuda` é o seletor legado que entra no backend Vulkan neste build. O worker
não carrega o suporte DSpark. As três variáveis de perfil acima são intrusivas
e devem ser removidas de qualquer medição de throughput.

## Resultado do A/B mais recente

Os dois logs abaixo produziram a mesma sequência especulativa:

- `dspark-smalln.log`: antes de Markov fundido/head fundida/ROWLIST automático;
- `dspark-next.log`: depois das otimizações.

Contadores comuns: `cycles=24`, `first_tokens=24`, `proposed=21`,
`accepted_draft=19`, `accept_rate=90.48%`, `avg_accept=0.792`, `full=8`,
`partial=1`, `direct_full=8`, `direct_partial=1`, `no_draft=15`,
`scheduler_skips=204`, `scheduler_economic_pauses=5`,
`scheduler_cache_reseeds=3`, `tail_skips=8`. Histogramas comuns:
`draft_len=2:6,3:3` e `accepted_len=0:15,1:1,2:6,3:2`.

| Métrica | Antes | Agora | Delta |
|---|---:|---:|---:|
| Prefill | 10,11 t/s | 10,13 t/s | +0,20% |
| Geração | 9,07 t/s | **9,17 t/s** | **+1,10%** |
| Proponente | 1130,831 ms | 1092,953 ms | -3,35% |
| Cadeia do suporte | 634,762 ms | 611,656 ms | -3,64% |
| Markov | 78,062 ms | 64,546 ms | **-17,31%** |
| Snapshot | 57,016 ms | 32,551 ms | -42,91% |
| Verifier | 2792,637 ms | 2761,626 ms | -1,11% |
| Camadas do verifier | 2776,312 ms | 2744,427 ms | -1,15% |
| Total especulativo | 2855,574 ms | 2798,180 ms | **-2,01%** |
| Target normal | 24211,832 ms | 23993,047 ms | -0,90% |
| Trabalho economizado | 1973,487 ms | 1977,667 ms | +0,21% |
| `net_saved` | -2012,918 ms | **-1913,465 ms** | +99,453 ms |

O +0,10 t/s é um pequeno ganho aparente, mas ainda pode conter ruído de run:
o target normal também variou 0,90%. Já os tempos internos, sobretudo Markov
(-17,31%) e total especulativo (-2,01%), são evidência melhor porque a
quantidade e o comprimento dos drafts são idênticos.

Houve nove verificações efetivas (`full + partial`). Em média:

- 2,11 drafts aceitos por verificação;
- 306,85 ms de verifier por bloco;
- 304,94 ms só nas camadas por bloco;
- 219,74 ms de target economizado por bloco.

Logo, verifier + snapshot já custam mais que o trabalho economizado, mesmo
antes do custo do proponente. Esse é o motivo estrutural de ainda perder para
~9,7 t/s sem DSpark.

## Correções e otimizações presentes no binário

1. **Estabilidade/correção da implementação DSpark**
   - lifetimes, layouts e sincronização Vulkan corrigidos;
   - verifier TP deixa de falhar por ausência de worker/snapshot;
   - associação do suporte preview e comportamento do DS4/antirez preservados;
   - scheduler econômico não altera correção e pode pausar drafts ruins.

2. **Q8_0 e F16 SMALLN**
   - kernels tiled dedicados a blocos N=2–8;
   - microbench Q8_0: 1,55–3,50× em N=2–8;
   - microbench F16: 1,13–2,00×;
   - usados pelo q-path e por projeções pequenas do proponente/verifier.

3. **Q8_0 grouped SMALLN do attention output**
   - novo tile mantém 2 rows × até 8 tokens em registradores;
   - cada bloco de pesos de `out_a` é carregado uma vez por tile, em vez de uma
     vez por token;
   - geometria real `8×1024×4096`, 34,0 MiB: 1,70× em N=2 e 2,35× em N=3;
   - default em N=2--8; rollback estreito `DS4_VK_Q8_GROUPS_SMALLN=0`;
   - saída low e projeção final comparadas com `memcmp` ao baseline.

4. **Atenção K/V dequant-once**
   - o cache MLA fornece a mesma linha latente como K e V;
   - a linha carregada e arredondada para o score QK agora é mantida em
     registradores e reutilizada no acúmulo de V;
   - microbench DSpark (64 heads, 192 linhas): 1,63× em N=2 e 1,64× em N=3;
   - default no kernel baseline, já prewarmed; rollback estreito
     `DS4_VK_ATTN_DEQUANT_ONCE=0`;
   - default e reload legado produzem saída bit a bit idêntica.

5. **Markov Q8_0 + argmax inteiramente na GPU**
   - substitui o stub/fallback e evita download dos logits completos;
   - uma wave32 processa grupos de vocabulário e a CPU lê só a chave vencedora
     de 8 bytes;
   - geometria real 128000×256 na 760M: 0,476 ms, 73,1 GB/s, 2048 grupos;
   - no cluster, `prop_markov` caiu 17,31% no A/B.

6. **RMSNorm por cabeça + RoPE YaRN fundidos**
   - um dispatch para o q-path do suporte e do target;
   - LDS preserva a fronteira numérica f32 anterior;
   - 1,09–1,21× em microbench real, com ganho absoluto pequeno.

7. **MoE ROWLIST v2 pair-only bit-exato**
   - agrupa gate/up por expert e mantém o `sum6` down original;
   - automático para N=3–8; N=2 fica no baseline;
   - afeta o suporte preview porque ele realmente usa IQ2_XXS/Q2_K, além do
     target;
   - 0,5–9,0% no microbench seguro e saída `memcmp` idêntica;
   - scratch persistente agora cresce com capacidade explícita e retirement
     por timeline, corrigindo o overflow observado na sequência 4→256 experts.

8. **Stubs opcionais**
   - chamadas F16 impossíveis quando `batch_q_half == NULL` não poluem mais o
     log;
   - `ds4_gpu_set_streaming_expert_cache_budget() not implemented yet` é um
     aviso antigo da inicialização genérica. Sem `--ssd-streaming`, como nestes
     runs, o orçamento não é usado; o aviso também está em todos os controles
     anteriores e não é um custo DSpark;
   - ainda aparece
     `ds4_gpu_matmul_f16_pair_compressor_store_tensor() not implemented yet`.
     Ele possui fallback correto; não é erro funcional nem o Markov. Só vale
     implementá-lo depois de provar participação material no perfil.

## Marcadores esperados no log

Um run com esta build deve conter:

```text
fused Vulkan head RMSNorm + RoPE enabled
f16 SMALLN tiled kernel
Q8_0 SMALLN tiled kernel
Q8_0 groups SMALLN tiled (2..8-token verifier)
attention K/V dequant-once enabled (shared MLA row)
MoE ROWLISTS v2 pair-only bit-exact
Vulkan DSpark fused Q8_0 Markov argmax enabled (2048 Wave32 groups)
```

Estado saudável no fim: `errors=0`, `replay_fallbacks=0`,
`verifier_unavailable=0`, `scheduler_cache_resets=0`. Muito `skip non-draft`
não significa falha: o scheduler evita iniciar o proponente em tokens que não
são fronteira de draft ou em pausas econômicas. Avaliar pelos contadores
agregados e pelo `net_saved`.

Não habilitar `DS4_DSPARK_PROBE` em medição de throughput: ele é diagnóstico e
muda o caminho/custo. `DS4_DSPARK_STATS=1` é apropriado.

## Instrumentação preparada na retomada

O resumo de `DS4_DSPARK_STATS=1` agora emite uma linha adicional por N que
realmente entrou no verifier, por exemplo `DSpark verify-by-len N=2`. Ela
contém número de blocos, `verify`, média por bloco, `upload`, `layer`, média de
camadas, `head`, `read` e contagem da cabeça fundida. Isso não usa o histograma
de propostas como aproximação: uma proposta rejeitada pelo primeiro logit não
é contada como chamada do verifier.

`DS4_DSPARK_VERIFY_PROFILE=1` continua restrito ao primeiro verifier do
processo e agora identifica explicitamente `setup`, cada
`layer=0..n_layers-1` e `head`, todos com `wall_ms`. A última camada deixou de
ser misturada à cabeça.
Combinar esse diagnóstico com `DS4_VK_TS=1` atribui os kernels de cada trecho;
`DS4_TP_GATE_TRACE=1` nos dois ranks expõe, para cada gate com `rows=N`, espera
de chegada, troca, rodada RDMA e sincronização. As três variáveis são somente
de diagnóstico e não entram no A/B de throughput.

## Resultado do perfil diagnóstico no par misto

Os logs `log/log_dspark/dspark-next.log` e
`log/log_dspark/worker_new.log` executaram a build diagnóstica nos dois ranks.
O run repetiu a mesma carga lógica do A/B: 24 ciclos, nove verificações, 21
drafts propostos, 19 aceitos, 90,48% de aceitação e os mesmos histogramas.
Terminou com `errors=0`, `replay_fallbacks=0` e
`verifier_unavailable=0`. A geração reportada foi 8,97 t/s, mas **não é uma
nova regressão de throughput**: timestamps por dispatch, trace de cada gate e
quebra de command buffer por camada distorcem o caminho.

### Custo por tamanho realmente verificado

| N | Blocos | `verify` | Média/bloco | `verify_layer` | Média de camada/bloco |
|---:|---:|---:|---:|---:|---:|
| 2 | 6 | 1724,286 ms | 287,381 ms | 1714,376 ms | 285,729 ms |
| 3 | 3 | 1133,230 ms | 377,743 ms | 1126,357 ms | 375,452 ms |

N=3 custa 31,4% mais por bloco que N=2, mas ainda amortiza melhor por linha:
125,91 contra 143,69 ms, ganho de 12,4% por token verificado. Logo, reduzir
todo draft para N=2 não é a solução; o problema é o custo absoluto do batch.

### Rank crítico e kernels

O primeiro profile por camada ficou sincronizado pelo TP: 381,484 ms de
camadas no líder e 360,599 ms no worker. Esse wall time quase igual não quer
dizer GPUs igualmente rápidas: o worker chega antes e espera o líder. Nos oito
verifiers regulares seguintes, os timestamps de GPU deram:

| N | Líder 760M | Worker 780M | Razão líder/worker |
|---:|---:|---:|---:|
| 2 | 193,600 ms | 146,752 ms | 1,319× |
| 3 | 240,220 ms | 182,740 ms | 1,315× |

No líder, a média dos kernels regulares foi:

| Família | N=2 | N=3 | Fração aproximada da GPU |
|---|---:|---:|---:|
| Q8 SMALLN + grouped | 93,77 ms | 115,92 ms | 48,3% |
| MoE pair/ROWLIST + sum6 | 40,51 ms | 56,22 ms | 20,9--23,4% |
| F16 SMALLN + F16x16 | 22,80 ms | 27,51 ms | 11--12% |
| Atenção | 19,14 ms | 22,22 ms | ~10% |
| RMSNorm e restantes | ~18,0 ms | ~18,4 ms | ~8--9% |

O valor próximo de 2,8× visto em `vk_moe_sum6_spv` é local a esse kernel, não
ao verifier inteiro. O líder possui 166 experts contra 90, razão 1,84×, e a
760M possui 8 CUs contra 12 da 780M; para uma fase compute-bound, a razão
esperada é `(65/35) × (12/8) = 2,79×`. A DDR5-7200 temporária do 8600G pode
ajudar kernels limitados por banda, mas não remove a diferença de CUs nem o
trabalho extra do shard.

O `vk_matvec_q8_0_smalln` faz 302 chamadas em N=2 (sete por camada mais a
cabeça), e `vk_matvec_q8_0_groups` faz uma por camada. Juntos são o maior alvo
de código. O stub `matmul_f16_pair_compressor_store` não aparece no caminho
batch do verifier; implementá-lo não resolve este perfil.

### Gates e limite de memória

No líder, os gates regulares somaram ~32,2 ms por verifier. A rodada RDMA
efetiva somou ~18,8 ms em N=2 e ~20,8 ms em N=3, ou ~0,44--0,48 ms por uma das
43 camadas. O `exchange` maior do worker (até 123 ms por verifier) é espera de
sincronização pelo rank lento, não custo de fio. Não somar `arrival` aos
timestamps de GPU: ele representa trabalho pré-gate já incluído nos kernels.

O par atual não permite 50/50 com folga. A partir dos mapeamentos observados
(55,25 GiB em 65% e 33,71 GiB em 35%), o modelo tem aproximadamente 8,58 GiB
replicados e 71,80 GiB de experts distribuíveis. No worker de 48 GB:

| Split líder/worker | Modelo residente estimado no worker | Planejado com contexto/buffers |
|---:|---:|---:|
| 65/35 atual | 33,71 GiB | 34,74 GiB observado |
| 54/46 | 41,61 GiB | ~42,64 GiB |
| 50/50 | 44,48 GiB | ~45,51 GiB |

Antes do teste real, **54/46 era o A/B projetado mais agressivo**. Ele reduziria
a razão teórica MoE de ~2,79× para `(54/46) × (12/8) = 1,76×`, ainda com o líder crítico. Pela
fração MoE medida, a economia projetada é só ~6,9 ms por verifier N=2 e
~9,5 ms em N=3, ou aproximadamente 2,4--2,5% de `verify_layer`; Q8 denso e
demais projeções são replicados e não mudam com o split. O run seguinte
invalidou esse plano por memória.

## Teste de rebalanceamento 55/45 com contexto 1024

O run seguinte usou `--tp-expert-percent 55`, `-c 1024`, timestamps Vulkan e
trace de gates. Evidência: `dspark-next.log` no líder e `worker55_45.log` no
worker. Embora o comando tenha definido `DS4_DSPARK_VERIFY_PROFILE=0`, o modo
continuou ativo no primeiro verifier: o código testa apenas se a variável
existe. Para desligá-lo é preciso **remover a variável do ambiente**.

O run foi saudável: 344/344 gates batch em cada rank terminaram com `ok=1` e
`sync=0`, sem erro, replay ou verifier indisponível. As decisões, porém,
mudaram para 25 ciclos, 20 drafts, 18 aceitos e oito verificações
(`N=2:4`, `N=3:4`); por isso geração 9,01 t/s, `verify` total e `net_saved` não
formam A/B com o run 65/35. Além disso, timestamps/trace/profile permanecem
intrusivos.

Excluindo o primeiro verifier perfilado, as médias de GPU foram:

| N | 65/35 líder | 65/35 worker | 55/45 líder | 55/45 worker | Razão ranks 65 → 55 |
|---:|---:|---:|---:|---:|---:|
| 2 | 193,600 ms | 146,752 ms | 187,827 ms | 147,630 ms | 1,319× → 1,272× |
| 3 | 240,220 ms | 182,740 ms | 234,287 ms | 191,237 ms | 1,315× → 1,225× |

No líder, o GPU total caiu 2,98% em N=2 e 2,47% em N=3. MoE caiu de 40,513
para 35,765 ms (-11,72%) em N=2 e de 56,220 para 48,107 ms (-14,43%) em N=3.
Q8 permaneceu essencialmente constante: 93,767→94,280 ms e
115,915→116,023 ms. No worker, MoE subiu 21,2%/32,0%, como esperado pelos 26
experts adicionais, mas ele ainda termina antes do líder.

A espera `exchange` do worker caiu de 78,70 para 71,98 ms em N=2 e de 120,05
para 92,43 ms em N=3. A rodada RDMA permaneceu da mesma ordem, ~0,3--0,5 ms
por camada; o rebalanceamento reduziu espera, não tráfego. A diferença absoluta
de GPU entre ranks caiu ~14% em N=2 e ~25% em N=3.

### Memória real do worker

O worker mapeou 41,08 GiB de modelo e planejou 41,18 GiB com contexto 1024.
Ele também emitiu:

```text
WARNING: tight memory for the model arena (MemAvailable 44 GiB, arena 41 GiB)
```

Portanto, a RAM nominal de 48 GB não equivale à margem útil do Vulkan. Em
54/46, a estimativa corrigida pelo mapeamento real é ~41,80 GiB de modelo e
~41,90 GiB totais mesmo em contexto 1024, sem folga confortável. Em 55/45 com
contexto 32768, o total subiria de 41,18 para ~42,11 GiB. Decisão: **não testar
54/46 neste worker**. Usar 55/45 apenas para caracterização curta. O usuário
confirmou que 56/44 em `-c 32768` também é virtualmente impraticável na
configuração real do worker; a projeção de ~41,39 GiB não inclui folga
operacional suficiente para SO/driver/reclaim. Portanto, **não há split
agressivo aprovado para contexto 32768 neste par**. Voltar a um split que
caiba com margem (65/35 é a referência conhecida) e tratar distribuição apenas
como restrição de hardware, não como a rota para rentabilizar o DSpark.

## A/B de throughput do Q8 grouped SMALLN

Os arquivos finais `dspark-fixed_q8_groups_0.log` e
`dspark-fixed_q8_groups_1.log` registram o mesmo cenário 65/35 e contexto
32768, sem timestamps/gate trace/profile. O sufixo `_1` contém o marcador do
kernel novo; `_0` é o rollback `DS4_VK_Q8_GROUPS_SMALLN=0`.

| Variante | Prefill | Geração |
|---|---:|---:|
| Reload/rollback (`_0`) | 10,15 t/s | 9,02 t/s |
| Q8 grouped SMALLN (`_1`) | 10,14 t/s | **9,21 t/s** |
| Delta | -0,1% | **+2,1%** |

O prefill invariável é coerente com um kernel exclusivo do batch pequeno do
verifier. O usuário fez mais de uma repetição e percebeu o ganho de forma
consistente, mas os nomes foram reutilizados e somente este par ficou retido.
Além disso, esses logs não contêm os contadores DSpark finais, então não é
possível demonstrar que a sequência de drafts foi idêntica. Classificação:
**transferência positiva confirmada, tamanho do efeito ainda a quantificar com
três pares intercalados**.

## “Hickups” percebidos na saída

Não há evidência de uma pausa externa adicional nos logs disponíveis. No
trace diagnóstico do líder, o maior intervalo entre linhas consecutivas de
gate foi 78 ms; não apareceu intervalo próximo de 1 s, erro, fallback ou
replay. O caminho especulativo da CLI chama
`ds4_session_eval_speculative_argmax()` e só depois imprime juntos os tokens
retornados. Enquanto isso, um ciclo bem-sucedido espera target, proponente e
verifier; pelos tempos já medidos, é normal a saída ficar silenciosa por
aproximadamente 0,4--0,6 s e então chegar em rajada.

Essa cadência afeta a percepção de fluidez, mas não representa custo oculto
fora da taxa de geração: o tempo do ciclo já entra no wall time reportado. Os
dois logs de throughput guardam apenas `stderr`, sem timestamp por token em
`stdout`, portanto não permitem medir a distribuição exata das pausas. Por
decisão desta sessão, isso fica em prioridade baixa. Só reabrir se houver
pausas reproduzíveis acima de 1 s; nesse caso, adicionar timestamp no ponto de
emissão de cada token e correlacionar por ciclo, sem alterar antecipadamente a
ordem de impressão.

## Atenção K/V dequant-once

O próximo alvo foi implementado diretamente no `vk_attn_prefill.comp`. No MLA
do modelo, cada linha latente é usada como K no score e como V no acúmulo. O
shader antigo carregava e aplicava o mesmo arredondamento f16 duas vezes por
linha. O default agora mantém os 16 valores por lane em registradores após QK
e os reutiliza em V. A especialização `0` conserva o segundo load para A/B;
`DS4_VK_ATTN_DEQUANT_ONCE=0` seleciona esse rollback.

Microbenchmark na Radeon 760M, geometria DSpark de 64 heads, head dimension
512, 128 linhas raw + 64 comprimidas:

| N | Reload antigo | Dequant-once | Speedup | Redução |
|---:|---:|---:|---:|---:|
| 2 | 0,506 ms | 0,310 ms | 1,63× | 38,8% |
| 3 | 0,667 ms | 0,408 ms | 1,63× | 38,8% |

Aplicado somente à família de atenção do profile antigo, isso projeta cerca de
7,4 ms por verifier N=2 e 8,6 ms por N=3, ou ~70 ms na sequência de seis N=2
e três N=3. É ~2,3--2,6% de `verify_layer`: útil, ainda insuficiente para
break-even sozinho. A suíte completa passou **2039/2039**, incluindo os casos
DSpark N=2/N=3 e `memcmp` entre default e rollback. A pipeline default usa a
especialização embutida e continua prewarmed, portanto não introduz compilação
lazy no primeiro ciclo.

## Hipótese: dGPU auxiliar para DSpark + experts quentes

Esta é uma rota plausível e potencialmente mais forte que rebalancear 65/35.
O desenho útil não é mover o processo inteiro para a dGPU, mas tratá-la como
executor auxiliar: suporte DSpark residente em VRAM durante a proposta e,
durante o verifier, cache de experts quentes do shard do líder. As duas fases
são sequenciais e podem compartilhar a mesma VRAM/compute sem concorrer ao
mesmo tempo na maior parte do ciclo.

O limite superior mostra por que vale investigar, mas também por que não é uma
solução isolada. No A/B controlado, `propose=1092,953 ms`; mesmo tornar o
proponente gratuito moveria `net_saved` apenas de -1913 para aproximadamente
-820 ms. Todo o MoE do líder somava mais ~412 ms na sequência de seis
verifiers N=2 e três N=3. Uma dGPU real elimina só frações desses dois custos e
adiciona sincronização, portanto ainda depende das otimizações de Q8/atenção.

O tráfego de ativações é favorável. O suporte consome três hidden states do
target por token (dezenas de KiB), mantém seu próprio KV na dGPU e pode devolver
somente tokens/confiança. Um expert auxiliar recebe uma linha de ativação e
devolve uma parcial de dimensão 4096; os pesos, que dominam bytes, permanecem
na VRAM. O risco principal são 43 sincronizações por verifier, não banda PCIe.

O bloqueio atual é software:

- Vulkan mantém um único `g_vk`, escolhe preferencialmente a iGPU e
  `ds4_gpu_set_current_device()` é no-op;
- alocações atuais priorizam memória host-visible da UMA; uma dGPU precisa de
  buffers `DEVICE_LOCAL` e staging explícito, ou leria pesos pela PCIe;
- `ds4_gpu_device_cache_tensors()` e
  `ds4_gpu_device_cache_support_tensors()` ainda são stubs Vulkan;
- o TP-EP distribuído assume dois participantes; encaixar uma terceira GPU
  diretamente no gate ampliaria bastante o protocolo.

O caminho de menor risco é primeiro um executor local DSpark-only, sem alterar
o TP: copiar a captura de hidden para a dGPU, manter os 5,58 GiB de suporte +
embedding/workspaces residentes e devolver o bloco proposto. Depois, medir um
histograma `(layer, expert)` e usar a VRAM livre para substituir somente
experts quentes que hoje pertencem ao líder, preservando a ordem de soma. Uma
dGPU de 8 GB fica apertada só com suporte, embedding e scratch; 12 GB é piso
prático para o experimento e 16 GB ou mais torna o cache de experts material.
Não escolher placa antes de medir o histograma e confirmar a topologia física:
o 8600G oferece PCIe 4.0 com 20 lanes nativas/16 utilizáveis e a ConnectX-4 Lx
já está no root complex deste líder.

## Rollbacks disponíveis

| Área | Variável |
|---|---|
| Markov fundido | `DS4_VK_DSPARK_MARKOV=0` |
| Tuning Markov | `DS4_VK_DSPARK_MARKOV_GROUPS=32..8192` |
| RMSNorm+RoPE fundido | `DS4_VK_HEAD_NORM_ROPE=0` |
| Q8 SMALLN | `DS4_VK_Q8_SMALLN=0` |
| Q8 grouped SMALLN | `DS4_VK_Q8_GROUPS_SMALLN=0` |
| Atenção K/V dequant-once | `DS4_VK_ATTN_DEQUANT_ONCE=0` |
| F16 SMALLN | `DS4_VK_F16_SMALLN=0` |
| ROWLIST SMALLN automático | `DS4_VK_MOE_SMALLN_ROWLIST=0` |
| ROWLIST explícito | `DS4_VK_MOE_ROWLISTS=0|1|2` |
| MoE batched TP | `DS4_VK_TP_VERIFY_SCALAR_MOE=1` |
| Scheduler econômico/timing | `DS4_DSPARK_SCHEDULER=0` / `DS4_DSPARK_SCHEDULER_TIMING=0` |

O modo ROWLIST 2 é o seguro/bit-exato. O modo 1 também agrupa a projeção down
e pode ser mais rápido, mas muda a ordem de soma dentro da tolerância; não é o
default do verifier.

## Próximos passos históricos (substituídos pelo plano final)

Esta lista registra a ordem pensada antes do A/B final da atenção. O plano
vigente, com break-even, critérios go/no-go, MTP legado, proposer no worker e
dGPU, está em
`docs/studies/STUDY-2026-08-20-dspark-roadmap-break-even.md`.

### 1. Medir atenção dequant-once no cluster

Copiar o candidato SHA-256
`ca8623a04c887f5eb3964650106e89169fb653dd1981d9b83773057c68fff42a`
para os dois ranks. Manter 65/35 e `-c 32768`, já conhecidos por caber. Fazer
A/B do mesmo binário com Q8 grouped ligado nos dois casos: default versus
`DS4_VK_ATTN_DEQUANT_ONCE=0`, mesmo prompt/seed/temperatura e cluster aquecido.
Para throughput, manter só `DS4_DSPARK_STATS=1`; remover `DS4_VK_TS`,
`DS4_TP_GATE_TRACE` e `DS4_DSPARK_VERIFY_PROFILE` do ambiente. Não defini-las
como `0`.

### 2. Repetir DSpark on/off no cenário que realmente cabe

Com Q8 grouped e atenção dequant-once ativos, repetir DSpark on/off pelo menos
três vezes, intercalado, no contexto/split de produção. O objetivo é medir se
o conjunto cruza `net_saved=0`, não provar equilíbrio dos ranks. O par Q8
retido mostrou +2,1%, mas não contém a sequência lógica para controlar a
variância. 55/45 em contexto 1024 permanece somente evidência de atribuição:
o ganho de ~2,5% no líder é pequeno demais para justificar abandonar contexto
32768.

### 3. Continuar no verifier: Q8 comum e overhead entre dispatches

Se dequant-once transferir, o próximo profile deve separar o
`vk_matvec_q8_0_smalln` comum (302 chamadas em N=2) do tempo residual de
submits/barreiras. O Q8 grouped e a segunda leitura de K/V já foram removidos;
o alvo seguinte precisa reduzir bytes ou dispatches reais, não apenas mover
trabalho entre os ranks. Uma fusão `q_a`+`kv` economiza uma barreira por camada
mas não leitura de pesos, portanto só sobe de prioridade se o residual de host
for confirmado.

### 4. Atribuir `prop_chain`

Depois do verifier, separar os 611,656 ms da cadeia do suporte. O GGUF preview
usa IQ2_XXS/Q2_K nos três blocos MoE e Q8_0 nas demais projeções; portanto
ROWLIST e SMALLN entram de fato. Medir stages/backbone antes de criar novos
shaders. `prop_logits=148,810 ms` também é material; Markov, a 64,546 ms total,
não é mais prioridade.

### 5. Só então considerar algoritmo

O paper local `docs/2608.02123v1.pdf` propõe PCTree compatível com a cabeça
Markov sem retreino, mas exige top-k batched, máscara tree-attention, retrieve
indices e verifier de até ~32 nós. Com o verifier linear atual já caro em N≤5,
isso provavelmente pioraria o cluster. Retomar apenas depois de
`net_saved > 0`; começar com `k=2` e árvore pequena.

Execução CPU do suporte também fica adiada: nas APUs CPU e iGPU disputam a
mesma DDR5, e o backbone DSpark é grande demais para depender só de cache.
Perfil híbrido só faz sentido após medir tráfego e ocupação; o caminho mais
promissor no estado atual é reduzir dispatches, trabalho MoE e gates do
verifier Vulkan.

## Validação já concluída

- suíte Vulkan anterior: **1916 checks, 0 falhas**;
- após Q8 grouped SMALLN: **1920 checks, 0 falhas**;
- após atenção K/V dequant-once: **2039 checks, 0 falhas**;
- inclui Q8/F16 SMALLN, Markov, head fundida, MoE real, sequência de capacidade
  4→256 experts e TP-EP 60/40;
- MoE ROWLIST v2 comparado com `memcmp` em geometria real;
- Q8 grouped SMALLN comparado com `memcmp` no low e no output final;
- atenção default comparada com `memcmp` ao reload legado, incluindo DSpark
  N=2/N=3;
- microbench grouped realista na 760M: N=2 0,745→0,437 ms (-41,3%),
  N=3 1,119→0,477 ms (-57,4%), N=5 -66,6% e N=8 -69,4%;
- microbench de atenção na 760M: N=2 0,506→0,310 ms (-38,8%) e N=3
  0,667→0,408 ms (-38,8%);
- build `make vulkan` concluída; apenas warnings preexistentes;
- perfil da build diagnóstica concluído no par 8600G/8700G, com as mesmas
  decisões especulativas e sem erros/fallbacks;
- `ds4-server` SHA-256:
  `38fcec7b407b3f5fbc490eb249fa7bcb5a3febaf90bf7937b5ea8eeb89bc5466`
  na build diagnóstica atual; o binário do A/B de throughput anterior era
  `4ca9b96d0f6564119d171ee82e6ad47a61e522c9673bcd305e10e1be05c48225`.

Não tentar um E2E local com modelo base e suporte em contexto alto: a máquina
tem memória insuficiente/limítrofe para ~81 GiB + 5,6 GiB com folga. Se for
necessário testar o modelo base sozinho, usar contexto baixo; o suporte GGUF
sozinho cabe e pode ser usado para validações isoladas.

## Arquivos principais alterados

- `ds4.c`, `ds4_vulkan.c`, `vulkan/ds4_vk_stubs.c`;
- `vulkan/vk_mem.c`, `vulkan/vk_mem.h`, `vulkan/vk_pipeline.c`;
- `vulkan/shaders/vk_dspark_markov_argmax.comp`;
- `vulkan/shaders/vk_head_rms_norm_rope.comp`;
- `vulkan/shaders/vk_matvec_q8_0_smalln.comp`;
- `vulkan/shaders/vk_matvec_q8_0_groups_smalln.comp` e seu SPIR-V/header;
- `vulkan/shaders/vk_attn_prefill.comp` e seu SPIR-V/header;
- `vulkan/shaders/vk_matvec_f16_smalln.comp`;
- `vulkan/shaders/vk_pack_slot_rows.comp` e shaders MoE relacionados;
- `tests/test_vulkan_parity.c`, `tests/test_vk_microbench.c`;
- auditoria completa:
  `docs/audits/AUDIT-2026-08-20-dspark-vulkan-implementacao.md`.

O GGUF preview deve continuar usando seu respectivo suporte DSpark. A futura
migração para 0731 é válida desde que seja usado o suporte correspondente e
as dimensões/metadata sejam validadas no carregamento; não misturar suporte
preview e modelo 0731.

## Checkpoint final da sessão

O usuário executou o candidato com atenção K/V dequant-once e relatou que a
geração **permaneceu em 9,2 t/s**. O resultado encerra o A/B pendente: manter a
otimização bit-exata, mas atribuir ganho E2E zero dentro da resolução do teste.

A conta consolidada muda a prioridade. Nos nove blocos anteriores,
`propose + spec_total = 3891,133 ms` para `saved=1977,667 ms`: o caminho
especulativo custa 1,968x o trabalho poupado e precisa cortar 49,18% do custo
mantendo os mesmos aceites. Mesmo com os 21 drafts propostos todos aceitos e
proposer gratuito, o saved estimado (~2186 ms) ainda seria menor que os
2798,180 ms de verifier/snapshot. Logo, a mistura atual N=2/N=3 é
estruturalmente deficitária; aceitação de 90,48% não é o problema principal.

O próximo começo é: (1) telemetria por ciclo; (2) matriz de custo N=2--5 por
comprimento de KV; (3) caminho verifier SMALLN dedicado, começando pelo Q8
comum e MoE N=2; (4) scheduler baseado em custo com gate barato antes do
proposer; (5) somente depois, `prop_chain` e execução do suporte na 780M do
worker. O MTP legado local é menor (3,55 GiB versus 5,58 GiB), mas é ignorado
explicitamente sob TP e reutilizaria o mesmo verifier N=2 já deficitário. Não
implementá-lo antes de reduzir N=2 para uma faixa claramente menor que dois
decodes target.
