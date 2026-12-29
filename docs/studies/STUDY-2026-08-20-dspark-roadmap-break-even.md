# Estudo e plano — tornar DSpark lucrativo no par 8600G/8700G

**Data:** 2026-08-20  
**Estado:** plano para a próxima sessão; nenhuma das ideias abaixo está
implicitamente aprovada como default sem A/B e rollback  
**Cenário de referência:** líder Ryzen 5 8600G/Radeon 760M/96 GB,
temporariamente DDR5-7200; worker Ryzen 7 8700G/Radeon 780M/48 GB; TP-EP
65/35; RDMA; contexto máximo 32768; DeepSeek-V4-Flash preview e suporte
DSpark correspondente.

## 1. Conclusão executiva

O último teste do candidato com Q8 grouped e atenção K/V dequant-once
permaneceu em **9,2 t/s**. A otimização de atenção é correta e reduz o kernel
sintético em ~39%, mas não produziu incremento E2E mensurável. Ela deve
permanecer ligada por ser bit-exata e não regressiva nos testes; não deve ser
contabilizada como ganho de cluster até aparecer em uma série intercalada.

O DSpark é difícil de rentabilizar aqui por uma combinação de três fatores:

1. o verifier genérico de `N=2/3` escala mal e já custa mais que o target que
   ele substitui, antes mesmo do proposer;
2. o proposer é um modelo de 5,58 GiB/19,85 B parâmetros lógicos e percorre
   pesos muito maiores que cache, no mesmo domínio DDR da 760M;
3. o regime é single-stream, com dependência estrita
   `target -> draft -> verify`; não existe outro request para esconder o
   draft e amortizar a verificação como no serving de alta concorrência.

Não é um único bug nem apenas “o 8600G é fraco”. Há um gargalo real de
hardware — UMA/DDR, 8 CUs no rank crítico e split 65/35 — sobreposto a um
gargalo de forma de execução: milhares de operações grandes são submetidas
como microbatch de somente duas ou três linhas. Trocar o líder por um 8700G ou
subir a memória ajuda, mas uma melhora de 10--25% em partes do verifier não
fecha sozinha um déficit que exige aproximadamente metade de todo o trabalho
especulativo atual.

## 2. A conta de break-even que deve guiar o trabalho

No A/B controlado anterior, com exatamente a mesma sequência lógica:

| Quantidade | Medido |
|---|---:|
| Blocos verificados | 9 (seis `N=2`, três `N=3`) |
| Drafts propostos/aceitos | 21/19 (90,48%) |
| `propose` | 1092,953 ms |
| `spec_total` | 2798,180 ms |
| `verify` / `verify_layer` | 2761,626 / 2744,427 ms |
| Target economizado (`saved`) | 1977,667 ms |
| `net_saved` | **-1913,465 ms** |

Assim:

```text
custo especulativo = propose + spec_total = 3891,133 ms
custo / benefício  = 3891,133 / 1977,667 = 1,968x
redução mínima, mantendo o mesmo saved = 49,18% do custo especulativo
```

Cada draft aceito economizou ~104,09 ms de target. Distribuindo o custo global
pelos nove blocos, seriam necessários aproximadamente **4,15 drafts aceitos
por bloco** para empatar; o observado foi 2,11. Mais importante: até com os 21
drafts aceitos e proposer gratuito, o máximo economizado seria ~2186 ms,
ainda abaixo dos 2798 ms do verifier/snapshot. Com a mistura atual de `N=2/3`,
aceitação perfeita continua deficitária.

Dois limites úteis para avaliar patches:

- mantendo `propose=1093 ms`, `spec_total` teria de cair de 2798 para no
  máximo **885 ms** (-68,4%) com o mesmo número de aceites;
- uma combinação mais plausível, `propose` -45% e `spec_total` -50%, chegaria
  a ~2000 ms e ficaria perto do empate; comprimentos maiores/mais aceites
  precisariam fornecer o restante.

Consequência: ganhos de 5--15 ms por bloco são válidos, mas não mudam a
decisão. Cada fase abaixo deve reportar a variação em `net_saved`, não somente
speedup de shader.

## 3. Por que o verifier custa tanto nesta máquina

### 3.1 SMALLN é o pior ponto de amortização

O verifier executa as 43 camadas em ordem para apenas duas ou três linhas. O
Q8 comum já reutiliza o peso entre os tokens no shader SMALLN, mas ainda há
302 chamadas em `N=2` — sete projeções por camada mais o head. Os pesos densos
precisam ser percorridos novamente em cada projeção/camada, e uma batelada tão
pequena não cria ocupação suficiente para esconder latência e dispatches.

No profile do líder, Q8 comum + grouped eram ~48,3% do GPU time do verifier;
MoE, ~20,9--23,4%; F16, ~11--12%; atenção, ~10%; normalização/restante, ~8--9%.
O `verify_layer` representa 99,4% do wall time do verifier. Isso explica por
que reduzir em 39% uma subfamília que vale ~10% projetava somente ~70 ms em
nove blocos — efeito pequeno demais para separar de ruído no E2E.

### 3.2 O rank crítico combina mais trabalho com a GPU menor

O líder tem 760M/8 CUs e conserva 65% dos experts; o worker tem 780M/12 CUs e
35%. No verifier completo, a razão de GPU time é ~1,32x, não 2,8x. A razão
teórica próxima de 2,79x aparece na parte compute-bound do MoE:
`(65/35) * (12/8)`. O worker termina seus kernels antes e espera o líder.

O RDMA medido (~0,44--0,48 ms por gate) não é o custo dominante. Mover experts
para 55/45 reduziu apenas ~2,5% do GPU time crítico e estourou a margem de
memória necessária ao contexto 32768. Logo, otimizar transporte ou forçar
novo split não é o próximo passo.

### 3.3 O proposer não é uma “cabecinha” barata

O suporte DSpark local possui três stages, 81 tensores, 19,85 B parâmetros
lógicos e 5,58 GiB quantizados. A cadeia medida custa 611,656 ms no agregado,
`prop_logits` 148,810 ms e Markov 64,546 ms. O backbone percorre cerca de
1,9--2 GiB de pesos por tentativa; isso excede largamente os caches Zen 4 e
depende de DDR.

Foram 24 tentativas, mas apenas nove chegaram ao verifier; 15 terminaram em
`no_draft` depois de pagar o proposer/confiança. O scheduler já pula 204 ciclos
e evita muito prejuízo, porém a decisão por confiança ocorre tarde demais para
recuperar o custo das tentativas que produzem comprimento zero.

### 3.4 O regime difere do objetivo do paper

O DSpark combina backbone paralelo, cabeça sequencial leve e scheduler de
confiança. O scheduler descrito no paper escolhe comprimentos usando curvas de
throughput do engine e capacidade global de batch em serving. O resultado
publicado de 60--85% sobre MTP-1 é em tráfego real, alta concorrência e
throughput agregado casado — não uma promessa para uma única sessão em duas
APUs heterogêneas.

Em single-stream, o próximo draft depende do último token aceito no verifier
anterior. CPU, iGPU ou dGPU podem tornar uma fase mais rápida, mas não podem
simplesmente esconder `T_draft` sob o mesmo `T_verify` sem speculative
chaining e trabalho potencialmente descartado.

## 4. Plano detalhado para a próxima sessão

### P0 — Congelar a verdade experimental (primeiro, 1--2 h)

1. Copiar exatamente o mesmo binário para os dois ranks e registrar SHA-256.
2. Usar 65/35, `-c 32768`, `--temp 0 --seed 1`, o mesmo prompt e cluster já
   aquecido. Não definir `DS4_VK_TS`, `DS4_TP_GATE_TRACE`,
   `DS4_DSPARK_VERIFY_PROFILE` ou `DS4_DSPARK_PROP_PROFILE`, nem mesmo como
   zero.
3. Rodar três séries intercaladas `target / strict / DSpark`:
   - **target:** sem `--mtp` e sem `--dspark`;
   - **strict:** suporte carregado, `--dspark --dspark-strict`, para medir o
     imposto passivo de arena/captura sem draft;
   - **DSpark:** suporte + `--dspark`, somente `DS4_DSPARK_STATS=1`.
4. Nunca reutilizar nomes de log. Gravar SHA, temperatura/clocks, throughput,
   `cycles`, propostos/aceitos, histogramas, tempos por N e `net_saved`.
5. Aceitar um patch como E2E somente se a mediana intercalada melhorar e a
   direção aparecer em pelo menos dois dos três pares. Usar tempos internos
   para atribuição, não para substituir o E2E.

Implementar também telemetria opt-in por ciclo, por exemplo
`DS4_DSPARK_CYCLE_STATS=1`, emitindo uma linha estável/CSV com:

```text
cycle,ctx,N,accepted,propose_ms,snapshot_ms,verify_layer_ms,
verify_head_ms,saved_ms,net_ms,confidence[0..N-1]
```

Isso elimina a ambiguidade de distribuir 1093 ms de proposer por nove
verifiers quando houve 15 tentativas sem draft.

**Go/no-go P0:** se `strict` já regredir >1%, medir primeiro captura e pressão
de memória; caso contrário, usar `target` como baseline e seguir.

### P1 — Construir a curva econômica por N e contexto (antes de shaders)

Adicionar um knob diagnóstico `DS4_DSPARK_MAX_VERIFY_ROWS=2..5` que apenas
trunque um bloco DSpark válido; `--dspark-confidence 0` fornece o bloco máximo
para o teste. Medir `N=2,3,4,5` no mesmo binário. Para cada N registrar:

- `Tverify(N)`, `Tverify_layer(N)` e head/snapshot;
- bytes/tempo por família Q8, grouped, MoE, F16, atenção e host residual;
- aceites reais e `saved` por posição;
- custo incremental `Tverify(N)-Tverify(N-1)`.

Primeiro medir no contexto curto do prompt atual. Depois repetir ao menos em
~4k e ~16k tokens de KV se esses comprimentos representam o uso real. `-c
32768` muda a reserva de memória; o custo da atenção depende do KV realmente
ocupado, portanto a tabela deve usar comprimento vivo, não apenas o máximo.

Derivar para cada N:

```text
benefit(N) = D(ctx) * sum_j P(prefix aceita ate j)
cost(N)    = Tdraft amortizado + Tverify(N,ctx) + snapshot(N,ctx)
```

**Go/no-go P1:** nenhum novo algoritmo de scheduling antes de existir ao menos
uma faixa de N/contexto com custo projetado próximo do benefício. Se todos os
`N<=5` perderem mesmo com proposer zero, o único trabalho racional é verifier
ou hardware.

### P2 — Verifier dedicado SMALLN (maior prioridade de código)

#### P2.1 — Q8 comum, alvo principal

O kernel já carrega duas linhas de peso e as reutiliza para até oito tokens.
As próximas variantes devem reduzir dispatches ou melhorar ocupação, não
reimplementar o mesmo reuso:

1. classificar as 302 chamadas por `(in_dim,out_dim,semântica)` e somar tempo
   e bytes; otimizar primeiro as duas geometrias que acumularem mais wall;
2. microbench de tile 4 rows x N contra o atual 2 rows x N, observando VGPR,
   waves/CU e regressão N=2; manter specialization/rollback no mesmo shader;
3. repetir `LOAD_MODE` escalar/uvec4 somente nas geometrias reais — tentativas
   anteriores mostram que “load vetorial” não deve ser presumido melhor;
4. fundir pares de projeções que leem a mesma ativação e têm saídas disjuntas,
   começando por `q_a + kv`. A primeira versão pode usar dois dispatches sem
   barreira; uma versão realmente fundida só vale se profile provar custo de
   host/ativação material, pois os dois conjuntos de pesos continuam sendo
   lidos;
5. avaliar um caminho de ativações pré-quantizadas Q8 para `N=2/3`, inspirado
   no decode escalar, quantizando cada linha uma vez e compartilhando-a entre
   projeções. É a hipótese estrutural de maior ganho, mas altera a aritmética:
   precisa comparar top-1/decisões e manter rollback, não somente tolerância de
   tensor.

**Meta P2.1:** pelo menos -25% na soma Q8 comum do profile real e melhora de
`net_saved`; um speedup isolado sem queda do verifier não promove o kernel.

#### P2.2 — MoE N=2 e trabalho por expert

ROWLIST v2 hoje beneficia N=3--8; N=2 permanece baseline. Antes de escrever
shader, emitir por camada o número de experts únicos, colisões entre tokens e
bytes que poderiam ser reutilizados. Se houver interseção suficiente:

1. criar tile pair específico para N=2, agrupado por expert, bit-exato na ordem
   de soma dos seis experts;
2. testar 2/4 output rows por wave e uso de LDS somente se reduzir leituras;
3. preservar `DS4_VK_MOE_SMALLN_ROWLIST=0` e o baseline para A/B.

Sem colisões de experts, rowlist não reduz pesos e essa trilha deve parar. O
MoE completo do líder valeu ~412 ms nos nove blocos; esse é o teto teórico,
não o ganho esperado.

#### P2.3 — Atenção entre queries

O dequant-once atual reutiliza K como V dentro da mesma query. O passo ainda
ausente é processar 2--4 queries no mesmo workgroup e carregar cada linha K/V
uma vez para todas elas, com estados de softmax separados. Começar por `N=2`
e cache raw+comprimido da geometria DSpark.

O teto é pequeno em contexto curto (~10% do profile), mas cresce com KV. Só
priorizar acima do MoE se a curva P1 mostrar atenção dominante em 4k/16k. A/B:
saída bit-exata se possível; caso a árvore de redução mude, comparar decisões
do target e documentar explicitamente a divergência.

#### P2.4 — F16, normas e barreiras

F16 representa ~11--12%; localizar pares/quadruplas que compartilham a mesma
entrada e portar as fusões já existentes no decode escalar para o batch
SMALLN. Normas e operações HC só entram depois. Medir separadamente:

- GPU timestamp por família;
- wall de uma camada;
- diferença wall menos soma GPU, que limita o ganho possível de command
  buffers, submits e barreiras.

Não priorizar RDMA: o wire time observado é pequeno. Existem 43 dependências
de camada semanticamente obrigatórias; reduzir um gate exigiria manter mais
trabalho local ou mudar a partição, não apenas compactar mensagens.

**Meta conjunta P2:** reduzir `spec_total` ao menos 35% antes de mover o foco
principal ao proposer. O break-even com o proposer atual exigiria 68%; por
isso P2 provavelmente precisa ser combinado com P3/P4 e N mais rentável.

### P3 — Scheduler que decide pelo custo desta máquina

O scheduler atual detecta janelas negativas e aplica pausas longas; deve ser
preservado como proteção. Há duas melhorias distintas:

1. **escolha de N após o draft:** substituir limiar fixo isolado por uma tabela
   `Tverify(N,ctx)` e probabilidades cumulativas calibradas. Escolher o N de
   maior benefício esperado, inclusive N=0;
2. **gate antes do draft:** usar sinais já disponíveis e baratos do target
   (margem top-1/top-2, entropia aproximada, histórico recente, domínio/code)
   para evitar executar o backbone quando a chance de produzir ao menos N=2
   é baixa. Isso ataca as 15/24 tentativas `no_draft` que já pagaram proposer.

Calibrar as confidências em um conjunto de prompts reais, por posição, e não
só no prompt Pong. Registrar confiabilidade: confiança prevista versus
frequência observada de sobrevivência do prefixo. Fazer sweep diagnóstico de
`--dspark-confidence` (por exemplo 0,45/0,55/0,65/0,70/0,80), mas promover
apenas a política baseada em custo; um threshold que aumenta aceitação ao
produzir só N=2 pode piorar o resultado.

**Meta P3:** cortar pela metade o custo de proposer desperdiçado em `no_draft`
sem remover mais de 10% dos drafts que teriam lucro previsto.

### P4 — Proposer, somente depois de P1/P2

Usar `DS4_DSPARK_PROP_PROFILE=1` e
`DS4_DSPARK_STAGE_PROFILE=1` em um run diagnóstico curto. Separar os três
stages por `attn_hc_pre`, `q_path`, `kv_path`, atenção, output HC, FFN e cópias.
Atacar nesta ordem:

1. `prop_chain=611,656 ms`: verificar se Q8/ROWLIST SMALLN já cobrem cada
   stage e otimizar a família dominante;
2. `prop_logits=148,810 ms`: procurar leitura duplicada de embedding/head,
   agrupamento de cinco rows e redução top-1 sem materializar logits que não
   são usados pelo host;
3. setup/cópias/transições de stage: manter command buffer aberto e eliminar
   round-trips host somente onde o profile mostrar wall residual;
4. `prop_markov=64,546 ms` fica abaixo desses itens; já ganhou 17,31% e não é
   prioridade.

Não reduzir precisão do suporte às cegas: ele já usa IQ2_XXS/Q2_K nos blocos
MoE. Um drafter menor que perde aceitação pode aumentar `net_saved` negativo.
Qualquer nova quantização deve medir simultaneamente `Tdraft`, comprimento
aceito e `net_saved`.

**Meta P4:** `propose` -35--45% com aceitação não pior que -5% relativa.

### P5 — Executar o proposer no worker 8700G

Esta hipótese é mais barata que multi-GPU local e explora um recurso hoje
ocioso: depois do target TP, o worker aguarda enquanto o suporte roda apenas no
coordenador/760M. Em 65/35 e contexto 32768, o worker foi planejado em 34,74
GiB; suporte (5,58 GiB) + workspace (~0,4 GiB) projetam ~40,7 GiB contra
`MemAvailable` observado de ~44 GiB. Pode caber, mas a margem de ~3,3 GiB é
estreita e precisa de gate de memória, sem kswapd/reclaim.

Plano incremental:

1. provar no trace que o worker está ocioso por todo `propose`;
2. permitir que o worker carregue o GGUF de suporte e capture as camadas
   40/41/42 localmente; após cada gate TP, ambos os ranks já possuem a
   ativação combinada, então talvez não seja necessário transferir hidden
   grande;
3. adicionar mensagem TP “prepare/return proposal” com tokens, confidências e
   estado mínimo; manter target/verifier autoritativos no líder;
4. comparar memória real, proposer e geração; fallback automático para o
   coordenador se o suporte não couber.

Uma 780M 12-CU pode reduzir o proposer em algo próximo da diferença real entre
ranks, mas mesmo eliminar todos os 1093 ms não torna o verifier atual
lucrativo. Portanto P5 só sobe antes de P2 se a implementação for muito curta
ou se P2 já tiver aproximado `net_saved` de zero.

### P6 — dGPU PCIe e experts quentes (arquitetural, não para amanhã)

O primeiro marco de dGPU deve ser DSpark-only: segundo contexto Vulkan,
suporte/workspaces/embedding residentes em memória `DEVICE_LOCAL`, staging
explícito das três capturas e retorno de tokens/confiança. A build atual tem um
único `g_vk`, prioriza a iGPU, `set_current_device` é no-op e os caches por
device são stubs.

Depois medir um histograma `(layer,expert)` e calcular hit-rate por GiB. Só
então usar VRAM restante para experts quentes do shard do líder. Não colocar a
dGPU como terceiro rank genérico: isso adicionaria 43 handoffs ao protocolo.
8 GB é apertado; 12 GB é piso de experimento e 16 GB+ oferece espaço útil para
experts. Validar lanes/bifurcação da placa-mãe para não degradar ConnectX/RDMA.

### P7 — Ideias de longo prazo e critérios para retomá-las

| Ideia | Quando retomar | Motivo de não ser prioridade agora |
|---|---|---|
| CPU/AVX-512 para proposer | Após profile P4 ou para servidor multi-sessão | CPU e iGPU disputam a mesma DDR; ~2 GiB/ciclo não cabem em cache |
| PCTree/top-k tree | Só com DSpark linear `net_saved > 0` | verifier de até dezenas de nós agravaria o gargalo atual |
| Speculative chaining | Depois de P2--P5 | cria overlap single-stream, mas desperdiça draft em branches rejeitados |
| Batching multi-sessão | Quando `ds4-server` suportar fila útil | é o regime natural do paper e pode esconder proposer entre requests |
| Mais ranks/TP world>2 | Com memória/hardware novos | protocolo, sincronização e placement crescem bastante |
| Rebalancear além de 65/35 | Somente com mais RAM no worker | 48 GB não oferece margem a contexto 32768 |

## 5. O MTP separado seria melhor?

Há duas coisas diferentes escondidas pelo nome da opção `--mtp`:

- o arquivo atual `DeepSeek-V4-Flash-DSpark-support.gguf` é **DSpark**:
  5,58 GiB, três stages, bloco máximo 5, Markov e confidence head;
- `DeepSeek-V4-Flash-MTP-Q4K-Q8_0-F32.gguf` é o **MTP legado/MTP-1**:
  3,55 GiB, uma stage, 32 tensores, 6,61 B parâmetros lógicos, principalmente
  Q4_K.

O MTP legado tem vantagem de memória e pode ser uma boa sonda de drafter curto
`--mtp-draft 2`. Porém ele é autoregressivo: o primeiro draft é preparado a
partir do anchor e cada draft adicional executa novamente a camada de suporte.
O custo cresce com a profundidade; o DSpark produz até cinco posições com um
backbone paralelo e uma cabeça sequencial leve.

Mais decisivo para este cluster:

1. o código ignora explicitamente MTP legado quando TP está ativo
   (`ds4.c`, mensagem “legacy MTP support is ignored under tensor
   parallelism”);
2. a função especulativa também retorna ao decode normal porque o verifier MTP
   ainda não é espelhado no TP;
3. o verifier `N=2` atual custa ~287 ms/bloco, enquanto dois drafts aceitos
   economizam da ordem de ~208--224 ms. Até um drafter MTP gratuito perderia
   nessa geometria.

Portanto, **MTP não é hoje uma alternativa utilizável nem provável de resolver
o déficit**. Implementá-lo no TP antes de consertar o verifier duplicaria
infraestrutura em cima do mesmo gargalo. Ele merece um A/B depois que `N=2`
ficar claramente abaixo do custo de dois decodes — alvo prático inicial
~150--180 ms — ou em uma máquina single-GPU/dGPU onde já funcione sem TP.

Nesse ponto o teste correto será MTP-1 `draft=2` versus DSpark com N limitado a
2, mesmo target/prompt e contabilização completa. A hipótese favorável ao MTP
é menor footprint/menor latência para single-stream curto; a hipótese favorável
ao DSpark é melhor amortização para blocos 3--5 e para serving concorrente.

## 6. Ordem recomendada e condição de encerramento

Ordem de implementação:

1. P0 telemetria por ciclo e A/B `target/strict/DSpark`;
2. P1 tabela `N x contexto`;
3. P2.1 Q8 comum e P2.2 MoE N=2, escolhidos pelos bytes/tempo medidos;
4. P3 gate pré-draft + escolha de N por custo;
5. repetir E2E; somente então P4 proposer e P5 proposer no worker;
6. atenção cross-query/F16 conforme o profile de contexto;
7. MTP legado, dGPU, PCTree e chaining ficam condicionais.

Critério de sucesso mínimo: três pares intercalados com DSpark não pior que o
target, `net_saved >= 0` e nenhuma regressão de estabilidade/paridade. Meta
útil: ganho >=3% de geração para justificar a complexidade.

Critério de parada: se, após P2+P3, nenhuma faixa `N<=5` apresentar economia
positiva e o melhor E2E continuar >3% abaixo do target, manter DSpark opt-in
com scheduler defensivo e classificar single-stream neste par como hardware/
forma de execução não rentável. Isso não invalida DSpark para 2x8700G, dGPU ou
servidor concorrente; evita gastar tempo em kernels cujo teto não fecha a
conta.

## 7. Referências locais

- `docs/handoffs/HANDOFF-2026-08-20-dspark-vulkan-smalln-otimizacoes.md`
- `docs/audits/AUDIT-2026-08-20-dspark-vulkan-implementacao.md`
- `docs/studies/STUDY-2026-08-13-dspark-cpu-offload.md`
- `docs/dspark.pdf` / `docs/2607.05147v1.pdf`, quando presente
- paper DSpark: <https://arxiv.org/abs/2607.05147>

