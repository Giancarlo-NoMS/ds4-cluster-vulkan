# Auditoria do prefill DeepSeek após as otimizações — single-node e TP-EP

Data: 2026-09-23. Escopo: árvore de trabalho local, Vulkan residente, modelo
DeepSeek V4 Flash IQ2_XXS/Q2_K, campanhas de 20–23/09 e seus artefatos.
Solicitação: revisar o coopmat no TP-EP e as demais implementações do audit
original; propor correções e melhorias. **Não é uma nova qualificação de GPU.**

## 1. Resultado principal

**A conclusão de que a atenção coopmat deixou de dar ganho no TP-EP não é
sustentada pelos próprios logs. O experimento que motivou o retorno do gate
comparou COOPMAT contra COOPMAT.** Na comparação seguinte, chamada
apples-to-apples, os dois braços TP executaram sem COOPMAT. Além disso, o
harness novo retirou a ativação explícita dos experts Q8_K: o TP medido
executou experts FP32 e não alcançou o pair Q8_K T8 nem o down Q8_K agrupado.

Isso muda a prioridade: corrigir a identificação dos caminhos e requalificar
o par antes de atribuir a diferença ao Mesa, aos experts ou aos gates.
Os números single-node observados continuam sendo evidência para aqueles
workloads; o teto de escalabilidade do par otimizado continua desconhecido.

Há também defeitos concretos no caminho novo: padding de K/V sem
inicialização, leitura de máscaras/IDs além da cauda de queries, máximo do
softmax sem o bias aditivo e scratch de atenção não limpo no teardown.
O alcance de cada defeito é diferente e está discriminado abaixo. A
barreira que corrigiu a corrida de `s_tile` está presente; essa correção
não cobre esses outros casos.

Nenhum código de produção, shader, binário ou gate foi alterado nesta
auditoria. Não houve inferência, benchmark, rebuild nem acesso ao worker.
Foram lidos fonte, harnesses, handoffs e logs; executaram-se extração local
de evidências, exemplos analíticos de índices/matemática e um teste CPU do
status do wrapper, com dmesg/timeout substituídos e sem SSH.

## 2. Evidência e identidade

O ponto de partida foi [o audit original](AUDIT-deepseek-v4-prefill-vulkan.md),
o [handoff coopmat §§8–11](../handoffs/HANDOFF-2026-09-23-deepseek-prefill-coopmat-attn.md),
`RESUME.md`, `docs/AGENT.md`, o PROMPT vigente e os handoffs das campanhas.
Executado `scripts/pi-resume.sh` antes da análise. A árvore contém WIP amplo;
HEAD `c50e4d40e1b5896e818b8ad5d68d5265b0e24a6b` não identifica sozinho o código.

| Arquivo local | SHA-256, primeiros 16 caracteres |
|---|---|
| `ds4` | `33da9ae97685804b` |
| `ds4-bench` | `2d0f01bb8af0e2bf` |
| `ds4.c` | `c3cf42a9d32c6268` |
| `ds4_vulkan.c` | `9aa558d6ccce02cc` |
| `vk_attn_prefill_cm.comp` | `b3fdfadd178b45fc` |
| `vk_attn_prefill_cm.spv` | `b574a84231536a43` |
| `tests/test_vulkan_parity` | `7d16cd59f455f959` |
| `tests/test_vk_microbench` | `3c16983640de4ccf` |

Hashes completos, incluindo 28 logs dos dois ranks, estão em
[sha256.txt](artifacts/deepseek-prefill-20260923-audit/sha256.txt).
O [extrator](artifacts/deepseek-prefill-20260923-audit/extract_evidence.py)
produz [CSV de caminhos efetivos](artifacts/deepseek-prefill-20260923-audit/tp-effective-paths.csv)
com arquivo e linha de cada ocorrência. Ele confirmou 14 pares de logs,
inclusive as duas inconsistências de A/B e a ausência de Q8_K nos 14 pares.
Os [contraexemplos](artifacts/deepseek-prefill-20260923-audit/source-counterexamples.json)
são derivados do fonte, **não reproduções em GPU**.

Classificação usada: **confirmado** = leitura direta de fonte/log;
**risco demonstrável** = contrato permite um caso inválido, ainda sem execução
dirigida em GPU; **hipótese** = mecanismo/ganho que precisa de experimento.
P0 significa corrigir a base da decisão ou bloquear qualificação inválida;
P1, correção funcional antes de ampliar uso; P2, otimização posterior.
Linhas citadas referem-se aos hashes acima.

## 3. Reconstrução dos A/B: o que os números realmente medem

Todos os logs desta seção estão em
[deepseek-prefill-coopmat-20260923](../handoffs/artifacts/deepseek-prefill-coopmat-20260923/).
“CM” na tabela significa a mensagem específica `attn prefill COOPMAT kernel`,
e não uma busca genérica por “coopmat available”.

| Série / labels | t/s, braço A → B | Atenção efetiva A → B nos dois ranks | Experts TP | Interpretação |
|---|---:|---|---|---|
| `tp-tim-f1024-off/on` | 41,53 → 50,15 | sem CM → CM | FP32 → FP32 | A/B de atenção com caminhos distintos, drivers mistos |
| `tp-tim-f4096-off/on` | 29,88 → 33,98 | sem CM → CM | FP32 → FP32 | Idem, chunk 2048 |
| `tp-mesa-f1024-off` / `tp-mesa-f1024` | 48,89 → 48,92 | **CM → CM** | FP32 → FP32 | Não mede ganho de CM |
| `tp-mesa-f1024-off-r2/r2` | 47,19 → 45,26 | **CM → CM** | FP32 → FP32 | Repetição do mesmo tratamento |
| `tp-mesa-f1024-off-r3/r3` | 48,81 → 48,86 | **CM → CM** | FP32 → FP32 | Repetição do mesmo tratamento |
| `tp-mesa-f4096-off` / `tp-mesa-f4096` | 32,81 → 32,84 | **CM → CM** | FP32 → FP32 | Não mede ganho de CM |
| `app-tp-cm` / `app-tp-tiled` | 42,18 → 42,10 | **sem CM → sem CM** | FP32 → FP32 | Não mede ganho de CM |

Provas curtas, verificáveis sem rodar modelo:

- [state-mesa3/tp-mesa-f1024-off.log](../handoffs/artifacts/deepseek-prefill-coopmat-20260923/state-mesa3/tp-mesa-f1024-off.log),
  linhas 12–17: 48,89 t/s, `Q8K line absent` nos dois ranks e
  `COOPMAT lines: 1` nos dois. Os logs completos confirmam o dispatch anunciado.
- [state-app/app-tp-cm.log](../handoffs/artifacts/deepseek-prefill-coopmat-20260923/state-app/app-tp-cm.log),
  linhas 12–17: 42,18 t/s, Q8K ausente e `COOPMAT lines: 0` nos dois ranks.
- `queue-mesa2623{b,c,d}.queue` não explicita on/off. Os labels mudam, mas
  os comandos chamam o mesmo harness com `MODE=timing`.
- `queue-app.queue` também não passa `TP_ENV` diferente entre os dois braços TP.

### A01 — P0, confirmado: labels substituíram a configuração experimental

O [harness](../handoffs/artifacts/deepseek-prefill-coopmat-20260923/tp-cm-run.sh)
usa `LABEL` apenas para nomes de arquivo. Não interpreta sufixos `off`,
`on`, `cm` ou `tiled`. `BASE="${TP_ENV:-}"` é a configuração enviada aos
dois processos. Uma promoção de default entre as séries transforma um
“controle sem env” em tratamento; o retorno do gate transforma os dois
braços sem env em controle. Os logs demonstram ambos os casos.

**Correção proposta:** braços explícitos e imutáveis, registrar env efetivo,
hash do binário de cada rank e contagem de dispatches por kernel/shape.
Rejeitar run cujo caminho não corresponda à expectativa. Não deduzir
execução a partir do nome, nem de uma única mensagem de capacidade do device.

### A02 — P0, confirmado: Q8_K e otimizações dependentes saíram do TP medido

O [harness anterior](../handoffs/artifacts/deepseek-tp-q8k-20260921/harness-tp-run.sh)
incluía `DS4_VK_MOE_Q8K=$Q8K`; o novo o omitiu.
Em `ds4_vulkan.c:13832`, na ausência dessa env, `use_q8k` só é verdadeiro
quando `n_bind_expert == n_total_expert`. Nos shards 166/90 de um total 256,
é falso. A configuração TP qualificada com Q8_K continua exigindo `=1`.

Sem Q8_K, não há pair IQ2×Q8_K T8, down Q2×Q8_K T4 nem os wide loads
desse down. O par cai no caminho FP32 tiled T2 e down correspondente.
Ligar `DS4_VK_MOE_PAIR_T8=1` ou `DS4_VK_MOE_Q8K_DOWN_TILE=1` isoladamente
não torna os ramos alcançáveis. Os 28 logs examinados não registram Q8_K;
os wrappers inclusive imprimiram a ausência, mas aceitaram os resultados.

**Consequências:** 55,09 t/s históricos com Q8_K versus 48,89 atuais com
FP32 e atenção CM não isola driver. O single de 44,35 usa Q8_K + CM;
o par de 42,18 usa FP32 + sem CM. O ranking descreve essas configurações
concretas, mas não o desempenho de dois nós com todas as otimizações.

O antigo `DS4_TP_RDMA_RC=1` também saiu do harness, porém RC já é default
em `ds4_tp.c:1505`; a omissão sozinha não prova mudança de transporte.

### O que permanece válido e o que deve ser retirado das conclusões

- O ganho single-node F1024 43,40 → 58,38 t/s é um A/B com kill switch
  explícito. Não foi reexecutado nesta auditoria.
- +20,8%/+13,7% antigos são observações de um A/B que realmente alternou
  atenção CM, **com experts FP32 e drivers mistos**. Não ficam refutados
  pela série posterior CM/CM, nem qualificam automaticamente TP Q8_K atual.
- A série pós-update não demonstra ganho zero, nem que experts/gates
  escondem a atenção. Falta um perfil por rank do tratamento correto.
- “Mesa causou −11% no par” e “desalinhamento causava o ganho antigo”
  são hipóteses confundidas por caminho numérico, build e ambiente.
  Mesmo 50,15 → 48,92 (≈−2,5%) é comparação histórica, sem isolar Mesa
  de kernel/reboot/estado térmico. Não é uma estimativa causal limpa.
- O ganho micro M17 8,74× mede aquele operador, com preparação/configuração
  específica. Não estabelece o ganho dos dispatches de cada rank no E2E.
- Manter o gate por prudência é uma decisão possível; justificá-lo por
  “ganho zero comprovado” precisa ser corrigido. Esta auditoria não o remove.

## 4. Alcance real das otimizações no código atual

O grafo TP divide **queries por linhas**, não as 64 heads deste consumidor.
Em `ds4.c:31327`, Q_a/KV/compressor/indexer permanecem replicados; Q_b,
consumo de atenção e projeção de saída usam metade das queries em chunks
iniciais elegíveis, seguidos por troca das linhas de saída. O shared expert
também pode dividir linhas (`:33580`); routed experts são divididos por
ownership. O split 65/35 dos experts não implica divisão 65/35 da atenção.

| Implementação / audit original | Single-node atual | TP atual / condicionantes | Avaliação da revisão |
|---|---|---|---|
| Poda exata raw/causal/visibilidade e precheck de máscara, rank 1 | Default dos kernels escalares | Mesmo código | Preservar; evidência histórica bit-exata |
| IDs top-k ordenados + correção do sort não potência de 2 | Evita máscara densa no caminho normal | Idem | Preservar; testar junto com caudas e novos consumidores |
| Pair expert-major FP32 T2, rank 2 | Fallback | Default sem Q8_K explícito | Não confundir com T8 Q8_K |
| Quantizador exato Q8_K + integer dot | Default multi-token | **Requer `DS4_VK_MOE_Q8K=1`** | Qualificação histórica existe; harness novo não a reproduz |
| Down agrupado T4 + combine, campanha E | Default com Q8_K | Disponível quando Q8_K ativo | Mudou ordem float; 16 tokens greedy não cobrem todo domínio |
| Pair T8, campanha F | Default com Q8_K | Idem | Evidência T8=T4 bit-exata; logging deve refletir flag real |
| Wide loads Q2, rank 12 | No down agrupado Q8_K | Inativo sem esse ramo | Não transferir loads u32 para bloco IQ2 de 66 B |
| RoPE batched do compressor, campanha A | Default | Disponível | Mantém posições; revisar prefixos não alinhados |
| Fill no command buffer, campanha A | Default | **Gate força legado** | Mitigação de hang; causa exata ainda aberta |
| Shared fusion + liveness, campanha B | Fusão off; stores condicionados; `routed_down` removido | Staging TP permanece; store gating do ramo Q8_K | Rejeição da fusão escalar permanece bem motivada |
| HC FP16 fold 4×8 e Q8 toktile, campanha C/retune | Default nos shapes elegíveis | Disponível | Ganhos pequenos de HC; não priorizar nova geometria sem perfil |
| Atenção tiled podada + seletor J | Fallback sob CM | Default sem CM; auto denso em top-k | `TILED=0/1` não sobrepõe CM; desligar CM no A/B |
| Dense Q8 coopmat + output_a, rank 13 | Default, **M≥64 e M%16=0**, shapes/strides elegíveis | **Hard gate**, mesmo com `Q8_COOPMAT=1` | Ganho não portado ao TP; causa do incidente não isolada por família |
| Atenção coopmat, OT-6.1 | Default **n_q≥16, !ring, hd=512** | Só com `ATTN_PREFILL_CM_TP=1` e global ligado | Integração parcial; defeitos §§5–6 |
| Continuation cap 2048 | Não aplicado com world=1 | Default com world=2, pos0≠0 | Mitigação; não é limite matemático nem de rede |
| Router fusion, cache comp f16, dequant persistente | Não promovidos | Não promovidos | Manter adiados até perfil/contrato/memória justificarem |
| Split-K e O-rescale experimentais | Revertidos | Não são defaults | Não contar como otimizações implementadas em produção |

### A03 — P1, confirmado: atenção CM não alcança indexed/ring/continuação

`ds4_vk_attn_prefill_common`, `ds4_vulkan.c:16030`, exige `!ring`.
`ds4_gpu_attention_indexed_mixed_batch_heads_tensor` chama o common com
`ring=true` (`:15590`, `:15607`), inclusive quando o primeiro chunk entrega
raw fisicamente contíguo. Os wrappers de decode/ubatch raw e mixed também
passam `true` (`:16217`, `:16246`). Esses são os caminhos dos chunks
não iniciais em `ds4.c:31817` e `:32544`.

**Portanto, o protótipo sabe processar top-k, mas o caminho indexed do
modelo não seleciona esse shader.** No F4096 c2048 o primeiro chunk está
elegível em raw/static; o seguinte usa ring e fallback. Em F8192 c1024,
não se pode aplicar a aceleração M17 ao tempo de atenção dos oito chunks.
A divisão de queries TP também é condicionada a `zero_prefix`.
Isso é uma explicação estrutural para ganhos limitados em long-context;
sua contribuição quantitativa precisa de perfil por chunk.

**Melhoria proposta:** preparar raw linearizado e zerado, já em f16,
respeitando `(raw_start+k)%raw_cap` e `first_kpos`, ou implementar gather
por tile dentro do shader. Não basta remover `!ring`: ele ignora o wrap.
Qualificar primeiro indexed contíguo, depois wrap e continuação; preservar
visibilidade por query, cache anterior e estado do compressor.

### A04 — P2, confirmado: elegibilidade dense varia abruptamente com M

`matvec_q8_0_common_ex:3348` e output_a `:15329` exigem M múltiplo de 16.
1016 tokens (508 por rank no TP) não satisfazem isso. Assim, o single
“CM” de 44,35 mede **atenção CM com dense Q8 toktile**; não o conjunto
completo que alcança 58,38 no bench de 1024 tokens. Os dois testes usam
ferramenta/capacidade/tokenização diferentes; não derivar custo de ctx
ou escalabilidade comparando diretamente esses absolutos.

**Melhoria proposta:** CM no prefixo múltiplo de 16 e fallback na cauda,
ou scratch padded + store limitado. O shader dense faz loads/stores de
fragmentos inteiros de 16 (`vk_matvec_q8_0_coopmat.comp:65`); retirar o
guard de M causaria acesso fora dos buffers. Medir 1008/1016/1024/1031,
caudas de 1–15 e metades TP, incluindo erro na fronteira entre kernels.

## 5. Defeitos do shader e do scratch da atenção CM

### A05 — P1, confirmado no fonte: padding de K/V sem inicialização

O host arredonda `n_kv/n_comp` para 16 e aloca scratch (`:16033`), mas
converte somente `n_kv/n_comp` linhas (`:16054`). O conversor
`vk_qwen_f32_to_f16.comp` não escreve a cauda. `ds4_vk_span_alloc`
(`vulkan/vk_mem.c:709`) não inicializa o conteúdo retornado por Vulkan.

O shader carrega 16 linhas inteiras em QK e PV. Mascarar o score faz P=0;
**não torna seguro multiplicar esse zero por V não inicializado**. NaN/Inf
no padding pode contaminar o acumulador, inclusive de queries válidas.
Alocação arredondada evita OOB de K/V, mas não define seus valores.
Exemplo alcançável: n_kv=1016 deixa 8 linhas; n_comp=254 deixa 2.

O M17 zera explicitamente `raw16`, `comp` e `comp16` antes de medir
(`tests/test_vk_microbench.c:2510`), ocultando a diferença de contrato.

**Correção:** o conversor deve escrever zero até o número padded de linhas,
ou emitir clear da cauda com ordenação adequada. Fazer isso em cada reuse,
inclusive após encolher n_comp/n_kv. Não usar memset host sobre scratch com
GPU pendente. Testar padding envenenado com NaN/Inf, crescimento/encolhimento
e comprimentos 1, 15, 16, 17, 127, 128, 129, 1016; saída deve ser finita e
independente do conteúdo anterior. A ocorrência de corrupção real nesses
logs não foi demonstrada.

### A06 — P1, confirmado no fonte: cauda de queries lê máscara/IDs fora do limite

`qrow=q0+row` e `row_ok` são calculados no shader, mas `row_ok` protege
raw/Q e o store final, não as leituras de `tk_visible` nem de cmask
(`vk_attn_prefill_cm.comp:285`, `:334`, `:343`). Num tile final parcial,
lanes de queries inexistentes continuam chamando essas leituras.

Exemplo: n_q=17, n_comp=16; qrow=17 tenta cmask[272], exatamente após os
272 elementos do contrato. Para top_k=8, o primeiro ID lido é ids[136]
num buffer de 136 elementos. O common só exige bytes para n_q real.
Os WGs não podem simplesmente retornar por lane antes das barreiras.

**Alcance:** masked prefill não-ring pode alcançar o defeito hoje;
top-k no modelo está protegido incidentalmente pelo fallback ring de A03,
mas o shader direto/M17 e qualquer integração futura ficam expostos.
No M17, cmask é superalocada para NQMAX×NC, escondendo caudas pequenas.

**Correção:** tornar invisíveis as linhas inválidas e proteger todas as
leituras auxiliares com `row_ok`, mantendo todas as lanes nas barreiras
e operações coletivas. Testar máscaras/IDs com tamanho exato, n_q=17/31/33,
split TP ímpar e variações combinadas, não só “cauda sem máscara”.

### A07 — P1, confirmado: o máximo do softmax ignora o bias aditivo

Na passada 1, scores são mascarados e entram em `mx0/mx1` sem o cmask;
na passada 2, `f16r(cmask)` é somado (`:343`). Logo `m` pode ser menor
que o verdadeiro máximo. Exemplo analítico: QK=0, sink=0, bias=+20;
m=0 produz exp(20)≈4,85e8, maior que 65504 antes de converter P a f16.
Com m=20 o termo seria 1. Bias negativos fortes também podem levar P a
underflow evitável ao excluir do máximo efetivo uma chave antes dominante.

**Correção:** uma função comum para score+visibilidade+bias nas duas
passadas, máximo sobre o mesmo conjunto efetivo e sink. Preservar a
convenção de máscara totalmente fechada. Testar bias ±20/±100, −Inf,
sink dominante, todas as chaves mascaradas e cauda combinada. O M17 usa
bias de pequena amplitude (1,0); seu resultado não valida esse domínio.
No fluxo principal com top-k direto, este ramo não é executado hoje.

### A08 — P1, confirmado: cleanup não reinicializa scratch CM

`g_attn_cm_raw16`, `g_attn_cm_comp16`, capacidades e flag de impressão
estão definidos em `ds4_vulkan.c:15474`. Não aparecem em
`ds4_gpu_cleanup:1117`, ao contrário dos quatro buffers dense Q8 CM.
O cleanup libera os spans globalmente (`:1182`), deixando esses wrappers
com ponteiros/capacidades obsoletos. Num init→uso→cleanup→init no mesmo
processo, o seletor pode reutilizá-los; resolução de endereço pode falhar
ou encontrar outro span se o endereço for reutilizado. Não é um vazamento
ilimitado de BO após o teardown: os BOs são liberados pelo registro global;
o problema é estado estático pendurado e wrappers não liberados.

**Correção:** cleanup dedicado antes de `ds4_vk_spans_release`, com drain,
free e reset de ponteiros/capacidades/logs. Testar dois ciclos de init e
cleanup com geometria igual e menor. Não reproduzido em GPU nesta revisão.

### Correção de `s_tile` existente e alcance da validação

A barreira interpassadas está em `vk_attn_prefill_cm.comp:305` e ordena
a última leitura da passada 1 antes do primeiro store da passada 2.
Não foi identificado novo acesso cruzado de `s_tile` sem barreira nessa
transição. Manter regressão explícita com **nblk ímpar e par**, variando
janelas e posição; dois dumps idênticos são evidência de determinismo
para aquele caso, não prova de ausência de toda corrida.

## 6. Demais riscos de implementação e validação

### A09 — P1, risco demonstrável: free imediato ainda existe no grow do MoE

Os buffers `g_moe_rl_entries/counts/offsets/entry_of`, tiles T2/T4/T8,
`g_moe_q8k_xq/midq/down_slots` ainda usam `ds4_gpu_tensor_free` ao crescer
(`ds4_vulkan.c:13876`, `:13978`, `:14043`, `:14087`, `:14180`).
A API de free libera o span imediatamente (`:2404`); não faz retire.

É a mesma classe de vida útil corrigida no dense output_a. Se um shape
maior chegar enquanto dispatches anteriores referenciam esses buffers,
o BO pode ser destruído cedo. Capacidade correta não resolve vida útil.
No prefill fixo com primeiro chunk maior, o crescimento pode ocorrer antes
do primeiro uso e não disparar o defeito; **não há prova de que este seja
o mecanismo do hang histórico**.

**Correção:** retire-on-grow uniforme, alocação transacional e limites
contabilizados. Teste dirigido: gravar uso pequeno, crescer e gravar uso
maior sem submit/wait intermediário; validar saídas e ausência de fault.
Auditar também `g_attn_mask_scratch:15575` no modo diagnóstico de máscara.

### A10 — P0, confirmado: harness pode publicar sucesso após falha

`tp-cm-run.sh` imprime `leader exit=$?`, mas não preserva esse status
como resultado final; o worker é destacado sem status final validado.
O precheck remoto apenas imprime `busy`, sem abortar a sequência local.
Falha de SSH no polling pode ser interpretada como worker encerrado.
Ausência de Q8_K e delta de reset são avisos; não fazem o run falhar.
O último pipeline de grep/sed pode retornar 0 mesmo com resultado inválido.

`run-reset-delta.sh` guarda `rc`, mas termina em `echo`, sem `exit "$rc"`.
Logo um comando que falha normalmente pode ser marcado DONE pela fila;
reset>0 também retorna sucesso. Os quatro logs de `state-reset` mostram
delta líder=1 e a fila/guard rc=0. Isso é evidência de execução, não gate
de saúde aprovado.

**Reprodução CPU nesta auditoria:** chamou-se o wrapper existente com
`/bin/false`, substituindo suas chamadas a dmesg/timeout por funções locais
sem efeitos externos. Ele imprimiu `rc=1`, mas retornou **0**. Resultado
em [wrapper-status-probe.txt](artifacts/deepseek-prefill-20260923-audit/wrapper-status-probe.txt).

**Correção:** contrato de resultado estruturado com status dos dois ranks,
timeout, caminho esperado, hashes, contagem de resets/faults e sucesso de
coleta. Propagar erro; reset novo invalida qualificação, independentemente
do t/s. `dmesg` indisponível deve ser “desconhecido”, não zero. Encerrar
somente processos pertencentes ao run. Criar testes CPU do harness com
comandos falsos: líder falha, worker ocupado, SSH indisponível, reset novo,
log faltante e kernel inesperado; todos precisam rejeitar o resultado.

### A11 — P1, confirmado: parity não garante o A/B de kernels anunciado

`tests/test_vulkan_parity.c:11415` chama prefill, liga `ATTN_PREFILL_TILED=1`
e chama novamente. Como o common prioriza CM, os casos elegíveis passam
pelo CM nas duas chamadas. Só `test_attn_skip` fixa CM=0. Os casos masked
da suite têm n_q=12 (abaixo do limiar CM); a faixa TP de queries tem
n_q=8; mixed f16 com n_comp=6 cai no fallback pelo guard de alinhamento.
Assim, **2002/0 não prova cobertura de CM masked/caudas/rank ranges** nem
comparação CM versus tiled em todas as famílias.

O M17 calcula e imprime erros/nonfinite, mas não transforma esses valores
em falha do processo (`test_vk_microbench.c:2690–2831`). Também aceita
envs sem validação suficiente: há `pool[512]` com loop até NC e referência
CPU `NQ-8`; NC>512 ou NQ<8 podem invalidar o próprio harness.
`M17_ONLY` pula até o bloco, mas ainda percorre o bloco seguinte.

**Correção:** seleção explícita dos três consumidores com contador de
execução; assertions de erro absoluto/relativo, não-finitos e repetibilidade
com limites definidos antes do teste. Validar dimensões/combinações de
envs; parar no bloco solicitado. Cobrir buffers de tamanho exato e padding
envenenado. M17 é útil como instrumento, mas rc=0 sozinho não é um gate.

### A12 — P1, confirmado parcialmente: ring timeout não foi explicado

Os 2+2 runs CM/kill de `state-reset` demonstram que o timeout não depende
exclusivamente da atenção CM. Não demonstram que a causa é “TTM cheio”.
O [postrun de cm-r1](../handoffs/artifacts/deepseek-prefill-coopmat-20260923/state-reset/f4096-cm-r1.guard.postrun)
identifica **Process ds4-bench**, enquanto o incidente de desktop documentado
é falha de command submission do Xorg. Não fundir os dois diagnósticos.
O kill switch de atenção também deixa dense Q8 CM e outras mudanças ativos.

**Investigação proposta:** reproduzir somente em configuração admitida
pela política de sessão, capturar dmesg incremental/boot_id/PID/dispatch
final e trace de vida útil; separar GPUVM fault, watchdog e falta de memória
de command submission. Comparar fill single-node on/off e dense CM on/off
em campanhas próprias, depois headless com mesmo chunk. Correlacionar
memória é útil, mas não basta para causalidade. Não promover números de
runs com reset como configurações estáveis.

O fill TP continua sendo uma mitigação estatisticamente útil. A barreira
genérica atual usa ALL_COMMANDS/MEMORY_WRITE para READ|WRITE
(`vulkan/vk_pipeline.c:1248`); não há base para declarar simplesmente
“faltou barrier após fill”. O contrato de publicação host/GPU do gate
permanece investigação separada, já descrita no
[audit do hang](../handoffs/AUDIT-2026-09-21-deepseek-tp-prefill-hang-suspects.md).
Não retirar o gate do fill para tentar recuperar ganho de ~0,2%.

### A13 — P1/P2: contratos e memória ainda precisam ser consolidados

- **Qualidade numérica:** poda, RoPE batching, HC tile e T8 têm evidência
  bit-exata específica. Q8_K, down regrouping, dense f16 e atenção P f16
  mudam o contrato. “Mesma classe de drift” e 16 tokens de uma trajetória
  não validam todas as combinações. Manter oráculos por operador e ampliar
  corpus fixo, posições/chunks/prefixos e margem top1-top2. Fixar tokens
  de referência ajuda a separar drift de realimentação autoregressiva.
- **Logging enganoso:** `tiled kernel` é impresso antes da escolha CM
  (`ds4_vulkan.c:16016`); um run CM imprime ambos. A linha MoE anuncia T8
  e down T4 antes de ler seus kill switches. Mover logging para o dispatch
  escolhido; contar fallback por motivo, sem prints no hot loop.
- **Continuation cap:** `ds4.c:38643` aceita sufixo inválido após número;
  o cap é lido localmente, sem negociação dedicada encontrada no hello TP.
  Divergência entre ranks muda sequência de gates. Validar string inteira
  e negociar a política antes do prefill. O guard é `g->tp_world==2`, não
  um `#ifdef` Vulkan: documentar/verificar o alcance sobre outros backends,
  em vez de afirmar que Metal fica intocado por construção.
- **Memória MoE:** a remoção de `routed_down` da campanha B foi seguida
  pela alocação `g_moe_q8k_down_slots` de B×6×4096×4 bytes da campanha E
  (96 MiB em B1024; 192 em B2048). Gate/up [B,6,2048] também continuam
  alocados/exigidos mesmo quando não escritos (96 MiB somados em B1024).
  Medir o conjunto vivo final; não somar economias intermediárias como se
  ainda estivessem todas presentes. TP mantém staging adicional por contrato.
- **Dequant persistente:** continua baixa prioridade. A justificativa
  histórica de +5,62 GiB assume substituição; o código atual mantém Q8
  residente, inclusive para decode. Adicionar cache f16 soma a cópia inteira,
  menos scratch que puder ser retirado. Se 5,62 GiB forem bytes Q8_0
  (34 B/32 valores), a cópia custa ≈10,58 GiB (64 B/32), não simplesmente
  +5,62. Recalcular por tensor, retenção e residency antes de implementar.
- **Retomada:** RESUME contém “integrar” algo já promovido, hashes conflitantes
  do shader e instruções antigas relaxando desktop; `pi-resume.sh` enumera
  só quatro filas antigas. A entrada viva deve apontar a campanha atual;
  a política explícita do AGENTS continua prevalecendo sobre exemplos antigos.

## 7. Plano de correção e requalificação

### Etapa 1 — restaurar a confiança no experimento

Corrigir A01/A02/A10/A11, manter defaults atuais até concluir gates e
registrar expectativa explícita por rank. O conjunto mínimo no binário
atual é o seguinte; são **configurações propostas, não comandos já executados**:

| Braço | Env comum aos dois ranks | Expectativa |
|---|---|---|
| TP Q8_K, referência | `DS4_VK_MOE_Q8K=1 DS4_VK_ATTN_PREFILL_CM=0 DS4_VK_ATTN_PREFILL_CM_TP=0 DS4_VK_Q8_COOPMAT=0` | Q8_K presente; atenção CM ausente |
| TP Q8_K, atenção CM | `DS4_VK_MOE_Q8K=1 DS4_VK_ATTN_PREFILL_CM=1 DS4_VK_ATTN_PREFILL_CM_TP=1 DS4_VK_Q8_COOPMAT=0` | Q8_K presente; CM em raw/static elegíveis |
| TP FP32, referência | Mesmo primeiro braço com `DS4_VK_MOE_Q8K=0` | Reproduzir a família do controle antigo |
| TP FP32, atenção CM | Mesmo segundo braço com `DS4_VK_MOE_Q8K=0` | Isolar interação atenção × experts |
| Single de comparação | Q8_K e atenção explicitamente iguais ao braço TP; dense CM inicialmente 0 | Comparação com família numérica controlada |

Depois comparar também **melhor single qualificado versus melhor par
qualificado**, deixando clara a diferença entre comparação de algoritmo
e comparação de configuração de produto. Não ativar dense CM TP nessa
etapa: seu hard gate é independente e `Q8_COOPMAT=1` não o remove.

Usar mesmos token IDs, quantidade real, contexto alocado, chunk, raw/chat,
seed e modo sem dump para timing. Incluir 1016 e 1024 tokens como workloads
distintos. Registrar estado térmico, driver/kernel/firmware e binários
dos dois ranks. A/B intercalado (ex.: ABBA, ao menos três observações válidas
por braço), mediana e dispersão; não promover ganho menor que a variabilidade
observada. Dumps e instrumentação em runs separados de timing.

Todos os runs de modelo futuros devem usar `scripts/vk-queue.sh --detach`,
um por vez e GTT drenado. Com Xorg: 82 GiB/5000 MiB; `--ctx-start/max>2048`
permanece proibido. F4096/F8192 que ultrapassem essa política ficam para
headless, guard 85 GiB/3000 MiB. Esta auditoria não propõe elevar limites.

### Etapa 2 — fechar os defeitos funcionais antes de ampliar CM

Implementar A05–A09 em mudanças pequenas, cada uma com teste discriminante.
Matriz mínima: raw/static/indexed/masked; comp f32 e f16; queries/chaves
alinhadas e caudas; nblk ímpar/par; sink dominante; nenhum raw visível;
IDs inválidos/ordenados; init/cleanup e grow/reuse de scratch.
Separar erro de operador de erro de logits; exigir finite e determinismo
de cada configuração antes da comparação entre configurações.

### Etapa 3 — medir o caminho crítico do TP correto

Instrumentar por rank/camada/chunk: CPU encode, GPU atenção, conversões,
dense, routed/shared, arrival, início/fim da troca e retomada do consumidor.
Registrar `pos0`, n_q, n_kv, n_comp, top_k, ring, kernel real e bytes enviados.
Não somar tempos paralelos dos dois ranks e tratá-los como wall; esperas
de gate incluem desequilíbrio de chegada, além de transporte.

Preservar logits/rotas como diagnóstico: a troca CM pode mudar ownership
efetiva por alterar rotas, mesmo que o split nominal fique 65/35. Medir
linhas por expert/rank e tempo do rank mais lento antes de retunar split.
Não extrapolar o histograma single antigo para o novo contrato numérico.

### Etapa 4 — melhorias com maior retorno provável

1. **Atenção CM em indexed e continuação**, após A05–A07: ampliar o alcance
   medido em A03, com gather f16 correto do ring. Medir conversão + kernel
   + scratch total; só depois otimizar LDS, PV transpose ou união de top-k.
2. **Dense Q8 CM TP por família:** auditar offsets realmente residentes,
   spans contíguos, strides, caudas e retire para Q_a/KV, Q_b, output_a/b
   e shared separadamente. Os crashes anteriores não provam que WMMA seja
   intrinsecamente incompatível com TP. Introduzir override experimental
   específico e testes de shard antes de qualquer promoção.
3. **Caudas dense M%16**, A04: aproveitar prompts reais sem padding do
   prompt semântico; completar a matriz de thresholds e splits.
4. **Memória e liveness finais:** reduzir buffers gate/up quando não usados,
   reutilizar staging somente com prova de não sobreposição, contabilizar
   picos de scratch retired. Mais margem pode viabilizar chunks maiores
   sem elevar TTM; economia e ganho precisam ser medidos.
5. **Balanceamento/overlap TP:** após perfil, retunar ownership por custo
   e separar tempo de GPU de espera de rede. O row split atual divide
   quantidades de queries, não necessariamente custo causal. Não adiar
   reduções através de camadas dependentes para esconder comunicação.
6. **Revisitar cap de continuação** apenas após corrigir vida útil e
   qualificar o fill/gate; manter 2048 como mitigação enquanto isso.

Router fusion, cache persistente de todo Q8, mudanças cosméticas na
geometria HC e variantes já rejeitadas ficam abaixo dessas prioridades.
Não há base nesta revisão para prometer um fator de ganho novo no par.

## 8. Critérios de fechamento

| Entrega | Evidência necessária |
|---|---|
| A/B confiável | Manifesto de ambos os ranks, env explícito, hashes, cobertura de dispatch, status e saúde validados |
| Correções de CM | Testes que falham nos casos A05–A08 antes da correção e passam depois; finite, determinismo e oráculo |
| Portabilidade TP de Q8_K/T8/down | Log efetivo + teste ownership 166/90, soma dos ranks e E2E com o contrato correto |
| Promoção de atenção CM TP | A/B real pós-correções, ganho acima da dispersão, corpus/trajectory e zero faults/resets |
| Long-context qualificado | Perfil por chunk, indexed/ring cobertos, prefixos retomados e respeito ao envelope de memória |
| Causa de hang encerrada | Mecanismo demonstrado e reproduzível; gate/fill-off ou “headless passou” isoladamente são mitigação |
| Documentação consistente | RESUME/AGENT/SUMMARY apontam esta retificação; histórico antigo preservado e marcado como superado |

**Estado ao entregar:** auditoria documental concluída; evidências locais
extraídas e verificadas. Correções de runtime/harness/shader e novos A/B
constituem o trabalho proposto, não implementado neste documento.
