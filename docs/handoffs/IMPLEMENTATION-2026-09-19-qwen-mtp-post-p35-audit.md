# Implementação da auditoria pós-P3.5 (AUDIT-2026-09-19)

Documento de trabalho: cada passo implementado/testado é registrado aqui com
arquivos, hashes e evidência. Ordem segue a §9 da auditoria
(`docs/audits/AUDIT-2026-09-19-qwen-mtp-post-p35-optimization.md`).

Estado inicial (igual ao auditado):

| Arquivo | SHA-256 (16) |
|---|---|
| `ds4` | `2fda7e66672d85e6` |
| `ds4.c` | `d4e8ee1d1b3cbb73` |
| `ds4.h` | `4fab0d90daa99232` |
| `ds4_cli.c` | `520d1148d0d8330a` |
| `ds4_vulkan.c` | `2563d3f7ed7e995b` |

Ambiente: líder local (Phoenix 780M, 91 GiB), worker EP `root@10.10.10.2`
(46 GiB) sob `scripts/run_mtp_ep_7b.sh`.

## Plano (P0..P6)

- [x] **P0** instrumentação: árvore do profiler, manifesto de tier/flags,
  counters startup/repair, logs por shape.
- [x] **P1** EP: A/B `Q6_F32_TM2`, head EP batelado (R2.2), shared EP
  batelado (R2.1) — implementados; shared e head ficam opt-in por
  divergência 2k/neutralidade.
- [x] **P2a** R5: argmax device no draft; router/scalar pendentes.
- [x] **P2b** R7: prime cache-only em batch (promovido); A/B WMMA pendente.
- [ ] **P3** R1: small-M uniforme M=2..5 + sweep K.
- [ ] **P4** R6: profile predictor, consumer GQA, cache do indexer.
- [ ] **P5** R3: IQ4 down pair / gate-up fundido.
- [~] **P6** R8/R9: política AUTO corrigida e verificada; cobertura da
  shortlist medida só como proxy coding (compacto vs completo).
- [ ] Condicional R4: sobreposição PLE.

### Sessão 2026-09-20 (continuação) — R2 primeiro

- [x] **R2/§9** instrumentação dos stalls EP dentro do `verify_ms`
  (GPU local vs esperado exposto vs transporte) e partição publicada.
- [x] **P3/R1** small-M TM=2+tail M=1 (default ON, opt-out); A/B bit-exato
  M=2..5, sweep K EP com goldens e C/E[c].
- [~] **P4/R6** consumer GQA2 F32 implementado (opt-in); A/B local neutro;
  cache do indexer e F16/WMMA GQA não promovidos (sem evidência).
- [x] **§8** coopmat revalidado; §8.4 coberto pelo R1; §8.2 WMMA prime
  **fechado como não aplicável** (o prime cache-only virou
  host/dispatch-bound; teto WMMA medido ≤7 ms de GPU contra ~296 ms de
  host por prompt 2k).
- [x] **P5/R3** histograma m_e revalidado (single-node; EP não
  instrumentado) e A/B do routed MoE: o F2 grouped default corta ~35 % do
  GPU do `batch_moe` e ~52 % do down vs selected-rows4, mas o ciclo
  integral é neutro (110,9 vs 109,4 ms) — no EP o MoE não é o gargalo;
  sem kernel novo.
- [x] **R5** router/top-k device (opt-in, neutro) + sigmoid do shared
  scalar no shader `vk_mtp_moe_reduce` + buffers host persistentes do MoE
  do predictor; A/B EP neutro e goldens intactos.
- [~] **P6/R8** cobertura por idioma/tarefa medida (prosa PT 74,3 %); head
  compacto é perda líquida no enso; shortlist offline pendente.
- [x] **P6/R9** histerese `confirm` (default 3), calibração do band factor
  (1,266 ± 0,026), startup/break-even medidos, gate por orçamento
  (`MIN_TOKENS`, opt-in) e época por request/turno; matriz EP estendida
  validada.
- [x] **R4** tracing do PLE: a parcela exposta (~8–9 ms/banda) é
  latência de armazenamento (hash 0,001 ms; write 0,001 ms); o prefetch do
  `first_token` durante o draft foi implementado e **promovido**
  (`DS4_QWEN_PLE_PREFETCH=0` desliga): A/B local −7,0 ms de verify
  (−6,5 %), −6,0 % de ciclo, +6,3 % de geração, stdout idêntico; EP cai
  para 0,9 ms de read e mantém o golden nas repetições.
- [x] **§10** matriz EP estendida (14 células com AUTO=1) completa, incluindo
  coding longo, ES, repetição/copiar e 8k; incidente do worker resolvido com
  retomada.

---

## P0.1 — Árvore do profiler GPU

Problema (auditoria §2.1): a tabela do `qwen GPU coarse profile` reporta
ranges pai e filho juntos (`vf_head_mv` dentro de `vf_head`), e o analyzer
arquivado somava todos no `table_ms`. O runtime já exclui filhos do
`TOTAL`, mas o texto não identifica a hierarquia.

Mudanças:
- `vulkan/vk_pipeline.c`: coluna `scope=top|child` e `parent=NAME` no
  relatório; contagem/percentual de filhos explicitamente marcada.
- `docs/handoffs/artifacts/qwen-mtp-p35-20260920/analyze_gpu_profile.py`:
  separar pais e filhos (nunca somar), validar a partição contra o TOTAL e
  só analisar blocos do verify band (`vf_moe` presente).

Status: IMPLEMENTADO e verificado (célula coding local, 10 relatórios de
verify; soma dos pais = TOTAL; `vf_head_mv` reportado como
`scope=child parent=vf_head`; analyzer legacy reproduz 43.51/21.53/19.28 ms
de `vf_moe`/`vf_dense1`/`vf_attn` do P3.5 sem warnings).

## P0.2 — Manifesto de tier/flags

- `ds4.c`: a allowlist de flags `DS4_QWEN_*` ganhou os flags promovidos
  (`Q4/Q5/Q6/Q6_F32_TM2`, `HC_TM2`, `GDN_SSM_OUT_BATCH`, `QSA_*_BATCH`) e
  todos os `DS4_QWEN_MTP_*` — antes o startup imprimia “unknown ... ignored”
  para flags que o executor realmente lê.
- `ds4.c`: uma linha `Qwen MTP verify policy:` (gated por
  `DS4_QWEN_TRACE_MTP`) registra rows/EP/band/hc/moe/ple/conv/head/share/
  state_banks/direct_ok, para o log provar qual caminho rodou.

Status: IMPLEMENTADO e verificado (0 warnings “unknown flag” na célula
coding; linha `rows=2 ep=0 band=1 hc=1 moe=0 ple=1 conv=1 head=1 share=1
state_banks=1 direct_ok=1`).

## P0.3 — Counters startup/repair

- `struct qwen_mtp_session`: `repair_ms`, `repair_steps`, `prime_is_repair`.
- `qwen_mtp_session_repair` e os re-primes de `ds4_session_rewind` contam
  no subconjunto de repair; `prime_ms`/`prime_steps` continuam totais.
- Novo accessor `ds4_session_qwen_mtp_cost_stats`; `mtp-accounting` agora
  imprime `prime_startup_ms` e `repair_ms`/`repair_steps`.

Status: IMPLEMENTADO e verificado (`prime_ms=75.5 prime_steps=99
prime_startup_ms=69.4 repair_ms=6.1 repair_steps=6` na célula coding).

## P0.4 — Logs por shape

- `vulkan/vk_pipeline.c`: o header do relatório coarse agora inclui
  `n_tokens=%u` (`ds4_vk_qwen_gpu_stage_set_shape`), e `ds4.c` marca o shape
  antes de cada report (token/batch e verify band).

Status: IMPLEMENTADO e verificado (`n_tokens=2` no relatório do verify band,
`n_tokens=94` no prefill).

Qualificação fase 6b do binário com P0+P1 (opt-in desligado): passou
(`qualified=0x3d`, 10 `pass=1`, 2 `pass=0` históricos).

---

## P1.1 — A/B `DS4_QWEN_Q6_F32_TM2` no EP

Flag já existia; o gap era o manifesto/campanha. Resultado da campanha
`run_ep_p1_ab.sh` (coding, K=1, `full-exact`, 6 células, todas rc=0):

| célula | gen t/s | vs OFF | E[c] | verify ms | ciclo ms | saída |
|---|---:|---:|---:|---:|---:|---|
| off | 15.89 | 1.000× | — | — | — | md5 `967af8117f87` |
| noq6 | 18.45 | 1.161× | 1.939 | 97.69 | 105.10 | idêntica |
| q6 (`Q6_F32_TM2=1`) | 18.43 | 1.160× | 1.939 | 97.48 | 105.19 | idêntica |
| head (`EP_HEAD_TM2=1`) | 18.41 | 1.159× | 1.939 | 97.42 | 105.28 | idêntica |
| share (`EP_SHARED_BATCH=1`) | 18.97 | **1.194×** | 1.939 | **94.85** | **102.18** | idêntica |
| all | 19.02 | **1.197×** | 1.939 | **94.25** | **101.94** | idêntica |

`Q6_F32_TM2` e o head batelado são neutros (dentro do ruído); o shared
batelado reduz ~2,8 ms/ciclo de verify e sobe o ganho de 1.161× para
1.194×. Paridade byte-a-byte com OFF em todas as células.

Status: CONCLUÍDO — promoção do shared; ver P1.3.

## P1.2 — Head EP batelado (R2.2)

Implementação opt-in `DS4_QWEN_MTP_EP_HEAD_TM2=1` em `ds4.c`
(`qwen_vulkan_executor_eval_verify_band`, ramo EP do head): uma chamada
`qwen_vulkan_gdn_matvec_head_tm2_tensor` sobre o vocabulário local, resultado
compacto no início do buffer de logits, expansão por linha (da última para a
primeira) para o stride de vocabulário completo, e o argmax/valor local
existentes sem mudança de contrato.

Status: IMPLEMENTADO e medido no EP coding (neutro: 97.42 vs 97.69 ms de
verify, dentro do ruído). Mantido opt-in; não promovido.

## P1.3 — Shared EP batelado (R2.1)

Implementação em `qwen_vulkan_moe_verify_rows` (novo parâmetro
`shared_batch`): o routed continua no caminho M=1 exato
(`qwen_moe_tensor_routed_only`) e o shared roda uma vez por banda via
`qwen_vulkan_moe_shared_batch(..., m1_exact=true)`, que já trata a partição
split negociada; a única troca FFN por camada permanece.

Status: **RESOLVIDO e PROMOVIDO a default** (`=0` restaura o per-row).
A tarefa focada de 2026-09-19 (ver
`HANDOFF-2026-09-19-qwen-mtp-ep-shared-exactness.md`) provou com um
diagnóstico estágio-a-estágio (`DS4_QWEN_MTP_EP_SHARED_DIFF=1`) que o
caminho batelado é bit-idêntico ao per-row em todos os layers/rows/estágios
(router, gate, up, SwiGLU, down-input, down, scaled) no 2k e no 8k; a
“divergência” 2k original (`72880eee` vs `cad717e7`) era um outlier de
não-determinismo EP run-to-run (já documentado no comentário do
exchange) e os rótulos estavam invertidos.  Ganho: coding 18.53→19.04 t/s
(+2.7 %), 2k verify ~99→~97 ms e ciclo ~110→~108.6 ms.  A variante híbrida
C (`DS4_QWEN_MTP_EP_SHARED_HYBRID=1`, gate/up batelados + down exato por
linha) também é exata e mostra que o ganho vem sobretudo do gate/up.

---

## P2a — R5 device execution

Implementado o primeiro marco: **argmax device no draft**.
- `qwen_mtp_gpu_scratch` ganhou `argmax` (int32); `mtp_gpu_step_core`
  despacha `ds4_gpu_argmax_tensor` logo após o head (contrato de desempate
  por menor ID, igual ao argmax da CPU).
- `qwen_mtp_session_draft_ex` lê 4 bytes (índice compacto) em vez da linha
  de logits (192 KiB no head compacto, 1 MiB no completo) e mapeia para o
  token global.

Pendente (documentado): router/top-k/softmax device do predictor, sigmoid do
shared scalar device, buffers persistentes.  O profile do prime (marcadores
`batch_mtp_prime_*`) foi adicionado para dimensionar R7.

Status: IMPLEMENTADO o argmax; qualificação 6b passou sem regressão e a
paridade de saída foi verificada nas células locais.

## P2b — R7 prime batelado + WMMA

Instrumentação: marcadores `batch_mtp_prime_embed/ehproj/hcmix/kv` no
`mtp_gpu_prime_step`.  Medição 2k (2039 linhas, GPU ms):
embed **753.7**, eh_proj **677.2**, hc_mix **199.7**, kv **103.7**
(total 1734 ms; bate com `prime_ms=1743.8`).  Os dois dominantes são
embedding+normas e eh_proj.

Implementação `DS4_QWEN_MTP_PRIME_BATCH=1` (opt-in):
`mtp_gpu_prime_rows` roda um chunk de até 64 linhas independentes com
embedding batelado (`embed_tokens_q8_0`), normas por linhas
(`rms_norm_weight_rows/group_rows`), `repeat_hc_rows`,
eh_proj em dois `kslice_compact_batch` + add, HC mix batelado
(`mtp_gpu_hc_mix_rows` com `hc_reduce_rows`), projeções K/V/index
bateladas, RoPE multi-token e scatter contíguo de cache.

Resultados locais (coding, saída idêntica à linha a linha):
- `prime_startup_ms` 70.3 → **14.3** (4.9×) no prompt de 94 tokens;
  `repair_ms` absorve a espera do submit (106.5 vs 56.8), total
  127.1 → 120.7 ms; TTFT 2.761 → 2.724 s.
- 2k (2025 tokens): `prime_startup_ms` 1555.9 → **276.1** (5.6×),
  TTFT 40.386 → **38.965 s** (−1.42 s), prefill 50.42 → 52.21 t/s,
  saída md5 idêntica (`f992ee21d5f1…`).
- 8k (8024 tokens): `prime_startup_ms` 6196.7 → **1128.4** (5.5×),
  TTFT 166.303 → **161.099 s** (−5.20 s), prefill 48.30 → 49.86 t/s,
  mesma saída (20 tokens, EOG).

WMMA do prime: pendente (exige contrato Q8 de ativação; ver §8.2 da
auditoria).  O caminho batelado exato é a linha de base do A/B.

Qualificação: com `DS4_QWEN_MTP_PRIME_BATCH=1` a fase 6b completa passou
(`qualified=0x3d`, mesmos 10 `pass=1`/2 `pass=0`, K sweep ok,
`prime_ms=27.75`).  Com o default já promovido, a primeira execução passou
toda a fase 6b e morreu no K sweep com
`amdgpu: Not enough memory for command submission!` (erro ambiental de GPU);
a reexecução limpa passou completa (`p2b-qual-default2.stdout`:
`qualified=0x3d`, 10 `pass=1`, 2 `pass=0`, K sweep ok, `prime_ms=29.42`).

Status: IMPLEMENTADO e **PROMOVIDO a default**; `=0` restaura o controle
por linha.

## P3 — R1 small-M

Status: implementado o primeiro marco (composição TM=2 + tail M=1) e
qualificado; sweep K/EP em andamento.

**Plano resolvido:** a decisão small-M vive nos dispatchers compartilhados,
com uma única flag mestre (`DS4_QWEN_MTP_SMALL_M`, default ON; `=0`
restaura a dispatch pré-R1):

- `ds4_vulkan.c`: `ds4_gpu_matmul_q8_0_small_m_tensor` — HC down/up e
  output HC: n=2 usa o tile TM=2 nativo; n=3..5 usa ceil(n/2) pares TM=2 +
  tail M=1; n>5 ou flag off cai no kernel genérico (com o TM=2 nativo em
  n=2 preservado no modo off).
- `ds4.c`: `qwen_vulkan_gdn_matvec_small_m_try` — GDN QKV/control e
  ssm_out nas famílias Q4_K/Q5_K/Q6_K (Q8_K) e Q6_K F32; mesma política,
  com as ativações pré-quantizadas fatiadas por linha (views).
- Head Q4_K: passa pelo mesmo `_ex`, então herda a política.
- Recorrência GDN, conv causal, máscaras e captura de bancos continuam na
  ordem temporal (só as projeções independentes são partidas).
- Traço de manifesto: `Qwen MTP small-M plan: rows=… native_tm2=… pairs=…
  tail=…` com `DS4_QWEN_TRACE_MTP=1`.

**Qualificação (phase6b, single-node, sem GPU profile):**

| M | banda pré-R1 (referência) | banda R1 (`SMALL_M=1`) | ganho |
|---|---:|---:|---:|
| 2 | 99,1 | 99,0 | neutro (TM=2 nativo) |
| 3 | 174,6 | **157,5** | −17,1 ms (−9,8 %) |
| 4 | 229,9 | **192,4** | −37,5 ms (−16,3 %) |
| 5 | 285,5 | **251,8** | −33,7 ms (−11,8 %) |

Controle `SMALL_M=0` reproduz a referência (98,8 / 174,9 / 230,4 / 286,2 em
M=2..5); a diferença é bit-exata nos 4 M (`phase6b M=… differential`
R_max=logits_max=0, argmax/bancos 0).  Os flags TM2 dedicados
(HC/Q4/Q5/Q6/Q6_F32) seguem opt-in como antes; a composição usa os mesmos
kernels bit-exatos.

**Sweep K no EP real (coding 94 tok, N=128, full-exact, `SMALL_M` default):**

| K | M | E[c] | draft ms | verify ms | ciclo ms | C/E[c] ms/token | gen t/s | golden |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 2 | 1,938 | 4,18 | 95,36 | 102,08 | **52,68** | **18,69** | `967af8117f87` |
| 2 | 3 | 2,638 | 8,41 | 154,15 | 166,12 | 62,96 | 15,52 | `967af8117f87` |
| 3 | 4 | 3,100 | 12,05 | 176,89 | 192,77 | 62,19 | 15,56 | `967af8117f87` |

Os três K produzem o golden byte-idêntico (o corpo do stdout é o mesmo
`967af8117f87…`); a composição small-M melhorou a economia de K>1 (o sweep
histórico P5 tinha verify 182/235 ms e C/E[c] maior), mas **K=1 continua o
melhor C/E[c]** e o MTP segue opt-in.  O sweep K=2..4 interno do teste
(`phase5 K sweep ok`, `phase6b-all K sweep ok`) também passou com a
composição.

## P4 — R6 predictor

Instrumentação de draft implementada (marcadores
`batch_mtp_draft_embed/ehproj/hcmix_attn/qkv/select/attn/hcmix_ffn/moe/head`).
Medição 2k (21 drafts, GPU ms médio por draft):

| estágio | ms/draft |
|---|---:|
| attention indexed + out (consumer) | **4.512** |
| head | 1.271 |
| MoE | 1.262 |
| embed+normas | 0.655 |
| projeções Q/K/V/index | 0.403 |
| eh_proj | 0.334 |
| HC mix (attn/ffn) | 0.097 + 0.097 |
| selector | **0.033** |

O **consumer** da atenção indexed domina o draft (~4,5 ms de ~8,7);
o selector é desprezível.  O próximo passo de R6 é o consumer GQA/tiled
compartilhando K/V entre as 12 queries por KV (a cache do indexer é
prioridade baixa dado o custo do selector).  WMMA GQA (§8.3) é o candidato
seguinte.

**Marco 1 (2026-09-20) — consumer GQA2 F32 exato:**

O shader `vk_qwen_attention_indexed_gqa2.comp` já existia para BF16
(target); foi exposta uma entrada F32
(`ds4_gpu_qwen_attention_indexed_gqa2_f32_tensor`, key_type=0) que preserva
ordem por head idêntica ao bridge.  A/B local coding (single-node,
N=128, full-exact):

| consumer | draft médio ms | verify ms | total ms | stdout body |
|---|---:|---:|---:|---|
| bridge (`indexed`) | 4,618 | 117,56 | 124,02 | `967af8117f87…` |
| GQA2 F32 | 4,663 | 117,74 | 124,23 | `967af8117f87…` |

Resultado **neutro** (dentro do ruído) e byte-idêntico; o consumer F32 não
é limitado por carga de K/V (a hipótese de reuse não se confirmou).  A flag
`DS4_QWEN_MTP_ATTN_GQA2=1` fica opt-in (default OFF); o bridge permanece o
default.  Cache do indexer: selector 0,033 ms/draft — não investir (o
próprio audit classifica como prioridade baixa).  F16/BF16/WMMA GQA:
sem evidência de ganho dado o resultado F32 neutro; fica registrado como
não promovido até um profile que mostre o consumer limitado por tráfego.

## P5 — R3 MoE routed

Status: gate de medição registrado; kernel down-pair **não** implementado.

A evidência existente (union/pair neutro +1,5 ms/ciclo no handoff de state
banks; conclusão de que experts repetidos estavam em L2) mantém o teto do
componente baixo.  O audit exige um histograma de `m_e` **por rank no EP
real** antes de escrever o kernel; a captura atual de histograma só roda no
caminho single-node (o EP por linha não lê `moe_selected_gpu` durante a
banda sem quebrar a cadeia do producer).  Implementar isso exige um
contador device-side ou um scratch por linha — trabalho de kernel próprio.
Decisão: não investir no kernel down-pair sem essa medição; registrar como
pendente condicional.  Nenhum caminho de produção foi alterado.

## R5 — Draft device execution (restante)

Além do argmax device (P2a), foi implementado o **router/top-k/softmax
device** no MoE do predictor:

- `ds4.c`: scratch `moe_sel`/`moe_sel_w`; `mtp_gpu_moe` despacha
  `ds4_gpu_qwen_router_select_owned_tensor` no mesmo command buffer do
  matmul do router e lê de volta apenas K ids + K pesos (80 B) em vez dos
  512 logits (2 KiB); a rota CPU (`mtp_gpu_route`) é pulada.
- Flag `DS4_QWEN_MTP_ROUTER_DEVICE=1` (opt-in; default OFF).
- Diagnóstico `DS4_QWEN_MTP_ROUTER_DEVICE_CHECK=1`: compara a rota device
  com o contrato CPU nos mesmos logits.

A/B local coding (single-node, N=128, full-exact, GPU profile):

| célula | draft médio ms | verify ms | total ms | stdout |
|---|---:|---:|---:|---|
| router host | 4,584 | 117,29 | 123,65 | `8215964bf247dd81` |
| router device | 4,691 | 117,96 | 125,28 | `8215964bf247dd81` |

Rota device idêntica (`id_mismatch=0`; `weight_max=7,45e-09` = arredondamento
F32 do softmax), saída byte-idêntica, mas **neutro/levemente pior** no
draft.  Mantido opt-in.  **Fechamento R5 (2026-09-20):** o sigmoid do
shared scalar foi movido para o shader `vk_mtp_moe_reduce` (o host não lê
mais o escalar nem faz upload do gate) e os quatro buffers host do MoE do
predictor (`host_router`/`host_sel`/`host_weight`/`host_expert`) viraram
scratch persistente — sem malloc por passo.  A/B EP 2k128
(`MOE_DEVICE=1`, com e sem `ROUTER_DEVICE=1`): `draft_ms` médio 8,46–8,51
(vs 8,42–8,47 antes), `id_mismatch=0`, `weight_max=1,5e-08`, golden
`cad717e7e931` inalterado.  Neutro a K=1; sem custo de exatidão.

## P6 — R8/R9 shortlist e AUTO

R9 implementado:
- janela de 12 ciclos documentada (o comentário/handoff dizia 8);
- regra `trend` agora exige que a janela seja pior que o contrafactual
  (`win > target × margem`), eliminando o fallback falso do contraexemplo
  sintético da auditoria (verificado por
  `artifacts/qwen-mtp-post-p35-impl/check_auto_policy.py`);
- `band_factor` e `max_prompt` expostos como knobs
  (`DS4_QWEN_MTP_AUTO_BAND_FACTOR`, `DS4_QWEN_MTP_AUTO_MAX_PROMPT`) e
  logados no trace;
- `qwen_mtp_auto_reset` limpa todo o estado de lucratividade em
  `qwen_mtp_session_reset` (por sequência/época, não por objeto);
- **histerese `confirm` (2026-09-20):** os gatilhos marginais
  (`absolute`/`trend`) só promovem o fallback sticky após
  `DS4_QWEN_MTP_AUTO_CONFIRM` ciclos de avaliação consecutivos (default
  3); o gatilho `extreme` (≥1,25× target) continua imediato.  Trace
  `pending cycle=… streak=N/confirm=M` para o período de carência.  A
  mudança parte do achado do replay: as quatro decisões reais registradas
  (`s10-auto-2k128`, `s10-auto-2k256`, `s10-auto-enso`, `p6-2k-auto`) foram
  cruzamentos de **um único ciclo** (streak=1), dentro da resolução do
  estimador (o `band_factor` 1,25 tem incerteza de ±3 %).

Status: R9 IMPLEMENTADO e verificado offline + em runs reais.  Replay
fiel dos traces EP reais (`artifacts/qwen-mtp-post-p35-r1/
check_auto_hysteresis.py`): a emulação reproduz exatamente as decisões
observadas (ciclo, motivo, cum/win/target) e com `confirm=3` nenhum dos
fallbacks registrados teria disparado no mesmo ciclo (os traces são
cortados no fallback; a persistência posterior não é observável neles).
Validação EP com o binário `ds4 6acad781…` (2026-09-20, K=1, full-exact):

| célula | decisão AUTO | ciclo | gen t/s | corpo md5 |
|---|---|---:|---:|---|
| 2k128 controle ON | — | — | 16,19 | `cad717e7e931` |
| 2k128 `CONFIRM=1` | fallback `trend` | 30 (streak 1) | 16,09 | `cad717e7e931` |
| 2k128 `CONFIRM=3` | **keep** (pending 1/3→2/3 recompondo) | — | **16,51** | `cad717e7e931` |
| enso `CONFIRM=3` | fallback `absolute` | 17 (pending 1/3, 2/3, **streak 3/3**) | 15,37 | `5093c24a9714` |
| 2k256 `CONFIRM=3` | **keep** (pending 1/3 recompondo) | — | **16,58** | `d84a117f4594` |

Os corpos EP batem os goldens históricos das respectivas células (2k
`cad717e7`, enso `5093c24a`, 2k256 `d84a117f`), inclusive quando o ponto
de fallback mudou (enso 15→17, 2k256 keep vs fallback@30).  O enso, onde
MTP é perda real (~10 %, ON 14,38 vs OFF puro 15,92 t/s), continua caindo:
a histerese só atrasa o desligamento em 2 ciclos (~0,2 s).  `CONFIRM=1`
restaura a política anterior.  A mudança R1 não altera o estimador de M=2
usado pelo AUTO.

**R9 — calibração do estimador OFF e startup (2026-09-20, binário
`ds4 d23b5e15…`):**

`band_factor` empírico pareado (13 pares ON/OFF, EP/M=2,
`artifacts/qwen-mtp-post-p35-r9/analyze_band_factor.py`): faixa
1,206–1,297, **média 1,266 ± 0,026**; o default 1,25 fica 1,3 % abaixo da
média e dentro do spread por fixture — mantido por conservadorismo (1,27
registrado como valor calibrado EP no knob
`DS4_QWEN_MTP_AUTO_BAND_FACTOR`).  Startup/break-even de geração
(`analyze_startup.py`): coding ~20 tokens, instruction ~27, 2k128 ~76,
2k256 ~138, enso nunca; gate por orçamento de geração fica recomendado
como follow-up (não implementado).

**Bug do gate de prime (corrigido):** o `qwen_mtp_auto_prompt_gate` era
chamado antes do reset de sequência em `qwen4exp_session_sync`; como
`qwen4exp_reset_session_state` chama `qwen_mtp_auto_reset` (que limpa o
gate), prompts acima de `max_prompt` pagavam o prime inteiro do preditor
durante a prefill e só eram gateados no decode.  O gate foi movido para
depois do reset (antes de qualquer prime).  Validação EP full-exact:
8k128/8k256 gated agora com `prime_ms=0 / prime_steps=0`
(antes 1203–1208 ms / 8023 passos) e prefill 132,7 s (antes
134,3–134,4 s); corpos `74f8374bc8b6` (histórico) e controle 2k
`cad717e7e931` com prime normal (360,8 ms / 2081).  O outlier
`7c9dbd2c` do 8k256 r1 é o não-determinismo EP documentado (r2 reproduziu
o histórico).

**R9 — gate por orçamento de geração e época por request (2026-09-20):**
`DS4_QWEN_MTP_AUTO_MIN_TOKENS` (default 0 = desligado) + orçamento por
sessão (`ds4_session_set_qwen_mtp_gen_budget`, setado pelo CLI antes do
sync): requests com `-n` abaixo do break-even calibrado caem no caminho OFF
puro **antes** do prime.  Validação EP 2k128: `n=8` + `MIN_TOKENS=64` →
`FALLBACK(budget) budget=8 < 64`, `prime_ms=0`, corpo `acbf28aaa0c3`
byte-idêntico ao controle OFF puro; `n=128` + `MIN_TOKENS=64` mantém a
política normal (prime 355 ms, 71 ciclos).  Além disso,
`ds4_session_qwen_mtp_new_epoch` reinicia apenas o estado de lucratividade
a cada request/turno de chat (o frontier transacional permanece), para que
um fallback sticky não atravesse épocas em continuações de prefixo.

Calibração do gate (EP, 2026-09-20; total = TTFT + geração):

| célula | decisão | total s |
|---|---|---:|
| coding N=16 `MIN=0` | MTP | 3,200 |
| coding N=16 `MIN=32` | gate (OFF) | **3,113 (−87 ms)** |
| 2k N=32 `MIN=0` | MTP | 33,756 |
| 2k N=32 `MIN=64` | gate (OFF) | **33,655 (−101 ms)** |
| enso N=64 `MIN=0` | fallback da política (ciclo 22) | 5,163 |
| enso N=64 `MIN=65` | gate upfront | **4,924 (−239 ms)** |

Valores recomendados por workload: coding `MIN_TOKENS≈24`, 2k `MIN≈64–96`,
enso/ES `MIN>N` (o gate upfront vence o fallback tardio da política por
~4,6 %).  Corpos: as células gated produzem o corpo OFF puro (ex.: enso
`af803fa2d2e1`) — é uma troca de caminho desde o início, como o prompt gate.

**R8 — cobertura da shortlist por idioma/tarefa (2026-09-20):**

Metodologia: head completo (`DS4_QWEN_MTP_HEAD_TOPK=`) +
`DS4_QWEN_MTP_HEAD_STATS=1`; a shortlist default é `[0,47148] ∪
[vocab−2048,vocab)` com vocab=248320 (49197 ids).

| fixture | drafts | fora | cobertura | ids fora |
|---|---:|---:|---:|---|
| coding (EN C) | 67 | 3 | 95,5 % | 71093, 76531, 84282 |
| instruction (EN) | 69 | 3 | 95,7 % | 71093, 83876 |
| **enso (prosa PT)** | 70 | **18** | **74,3 %** | 53767, 66752, 194797, 86490, … |
| 2k (EN prosa) | 21 | 2 | 90,5 % | 158819 |
| es (prosa ES, 2026-09-20) | 72 | 6 | 91,7 % | 92245, 75377, 73582, 61446, 86490, 53600 |
| repeat/copiar (EN) | 65 | 5 | 92,3 % | 78592, 69295, 54244, 78902, 68366 |
| longcoding (EN C) | 67 | 2 | 97,0 % | 91938, 76531 |

A perda estrutural é real e dependente de idioma/tarefa (prosa em português
cai para ~74 %).  A shortlist default não é representativa fora de
código/inglês; a recomendação da auditoria (IDs offline por corpus, união
com tokens do prompt/especiais, ou adaptação por tarefa) passa a ter
evidência.

**União offline (`DS4_QWEN_MTP_HEAD_EXTRA`, 2026-09-20):** novo env opt-in
que anexa IDs à shortlist compacta (ordem preservada, sem duplicatas e sem
IDs já cobertos pelo topk/tail).  A união de todos os IDs observados fora
da shortlist nos 7 fixtures é de **34 IDs** (52k–242k).  A/B EP no enso
(N=64, K=1):

| head | gen t/s | E[c] | corpo |
|---|---:|---:|---|
| completo (248320 rows) | 16,58 | 1,879 | `5093c24a9714` |
| compacto default (49197) | 15,24 | 1,650 | `5093c24a9714` |
| compacto + 18 IDs do enso (49215) | **17,00** | 1,824 | `5093c24a9714` |

Os extras recuperam e superam o head completo no enso (+2,5 % vs full,
+11,5 % vs compacto default) com saída byte-idêntica.  Promoção universal
do head compacto continua condicionada a shortlist por corpus/tarefa; o
knob permite montar a união sem rebuild.

**A/B compacto vs head completo no enso (EP, K=1, N=64):**

| head | E[c] | draft ms | ciclo ms | gen t/s | golden |
|---|---:|---:|---:|---:|---|
| compacto (TOPK=47149) | 1,590 | 3,93 | 102,47 | 14,82 | `5093c24a…` |
| completo | **1,879** | 8,73 | 108,25 | **16,72** | `5093c24a…` |

No enso o head compacto é **perda líquida** (−11 % de geração) apesar do
draft quase 2× mais rápido: a queda de E[c] (−15 %) domina.  No coding o
proxy anterior mostrava o compacto como ganho líquido (E[c] 1,882 vs 1,910
com draft 4,91 vs 8,92 ms).  Conclusão: o head compacto precisa de shortlist
por corpus/idioma (ou gate por tarefa) antes de ser um default universal;
nenhuma mudança de default foi feita (a flag continua opt-in do runner).

R8 pendente: posição do primeiro erro recursivo (com K=1 é exatamente a
taxa de aceitação; com K>1 exigiria trace de draft por profundidade) e a
nova shortlist offline.

## §8.2/§8.4 — WMMA e cooperative matrix

- **Revalidação do driver (feita):** a célula local com
  `DS4_VK_DUMP_COOPMAT=1` mostra 14 shapes `16x16x16` no RADV atual, com a
  mesma matriz de tipos do dump arquivado (AType=7/BType=7/CType=9/5 para
  INT8→INT32, AType=3/BType=3, AType=0 FP16), `coopmat available` no
  init.  Artefato: `artifacts/qwen-mtp-post-p35-r1/r1-coopmat-revalidate.log`.
- **§8.4 verifier M=2..5 vs TM2+tail (feito via R1):** o A/B genérico vs
  composição TM=2+tail é bit-exato nos 4 M e reduz a banda em 9,6–16,2 %
  (M≥3).  WMMA no verifier small-M não é aplicável pelo threshold atual
  (`m_e≥8`, e K≤4 tem M≤5) — o próprio audit registra que o threshold
  exclui a banda.
- **§8.2 WMMA do prime (não implementado):** exige contrato de ativação
  Q8_0 (aproximado) para `eh_proj`/HC/K-V e novo plumbing de host; o
  baseline exato batelado (R7, 5,5×) permanece.  Fica pendente como
  candidato de TTFT, sem promoção neste ciclo.

---

## R2/§9 — Stalls da exchange EP dentro do verify_ms (2026-09-20)

**Objetivo da auditoria:** antes de qualquer kernel EP, particionar o
`verify_ms` em GPU local, espera peer e transporte.  A auditoria de gate
(`DS4_QWEN_GATE_AUDIT=1`) já existia, mas (a) o caminho batelado do verify
(`qwen_vulkan_moe_tp_exchange_batch`) não marcava `MERGE_BEGIN/END` no
GPU, então `gpu_ts=0`; e (b) não havia uma leitura agregada publicada no
ciclo MTP.

Mudanças (todas inertes sem as flags de auditoria):

- `vulkan/vk_pipeline.c|h`: `ds4_vk_gate_ts_read_ex` devolve também
  `exposed_ms = MERGE_BEGIN − PRODUCER_END`, a espera exposta no timeline
  da GPU entre o fim do produtor local e o início do merge.
- `ds4_vulkan.c`: `ds4_gpu_tp_audit_gpu_prepare` mantém o primeiro slot
  preparado (o verify M-row chama prepare por linha; sem isso
  `PRODUCER_BEGIN` cairia só na última linha); novo sumário cumulativo
  `ds4_gpu_tp_audit_summary` com spans nomeados (arrival, transport,
  staging, post, peer, copy, release, queue, engine_rec, submit) mais
  `gpu_producer/merge/exposed`; `ds4_gpu_tp_audit_summary_flush` drena os
  registros atrasados antes da leitura.
- `ds4.c`: `qwen_vulkan_moe_tp_exchange_batch` marca `MERGE_BEGIN/END` no
  CB do merge; `qwen_mtp_tx_verify_run` publica a partição por banda com
  `DS4_QWEN_MTP_EP_STALLS=1` (exige `DS4_QWEN_GATE_AUDIT=1` e/ou
  `DS4_QWEN_GATE_GPU_TS=1`) na linha `ds4: mtp-ep-stalls:`.

Baseline reproduzido antes da mudança (célula coding EP, K=1,
`full-exact`, N=32, `r2-baseline-audit`): 32 tokens, `verify_ms` ~95–100,
`draft_ms` ~4, E[c]=2, `gates_this_cycle=48`; no audit, arrival T4→T5
~85 ms/ciclo e exchange T7→T11 ~3–6 ms/ciclo no service thread.

Status: implementado; medição e partição publicadas em
`artifacts/qwen-mtp-post-p35-r2/` (ver `SUMMARY-R2.md`).

**Resultado (bandas steady M=2, K=1, EP, full-exact):**

| fixture | verify_ms | local_gpu | exposed | transport | arrival |
|---|---:|---:|---:|---:|---:|
| coding | 96,4 | 28,7 (29,7 %) | 13,3 (13,8 %) | 4,6 (4,8 %) | 86,2 |
| 2k | 104,1 | 28,1 (27,0 %) | 15,7 (15,1 %) | 4,8 (4,6 %) | 90,6 |

**Decisão:** o transporte é ~5 % do verify e a espera exposta ~14–15 %;
a causa da exposição é a serialização do service thread por gate
(esperando o produtor local), não a latência do fio.  Não há orçamento
para kernel de transporte; os alvos seguem R1/R3/R6.  R2 encerrado como
medição.

## R4 — PLE overlap

Tracing feito (coding local, `DS4_QWEN_PROFILE=1`, N=64): `vf_pleprep` é
**9,0–9,9 ms por banda** (steady, ~8,5–9,1 % do total do report), quase todo
`qwen_vulkan_ple_prepare_batch`; `vf_ple` GPU é 0,01 ms.  Ou seja, a parcela
host é relevante e está **dentro do `verify_ms`** (o prepare roda entre
`verify_t0` e o `begin_commands` da banda).

**Implementação (2026-09-20):** o breakdown instrumentado
(`DS4_QWEN_PLE_IO_PROFILE=1`, `DS4_QWEN_PLE_READ_PROFILE=2`) mostrou que a
parcela exposta é **latência de armazenamento**: hash 0,001 ms, write
0,001 ms, read 8,4–9,6 ms por banda de decode (32 linhas espalhadas em um
tabela de 26,8 GiB).  fadvise vs pread é neutro (o A/B
`DS4_QWEN_PLE_FADVISE=0` mantém ~8,3 ms com os preads lentos sobrepostos).

O overlap foi feito com um **prefetch do `first_token`** (conhecido antes do
draft): uma thread roda `ds4_qwen4exp_state_ple_hash_next` + o prologue
WILLNEED para os 16 rows do token enquanto o draft GPU roda; join antes do
verify.  Nada do estado do band é tocado (só page cache), então é inerte
numericamente.  Flag `DS4_QWEN_PLE_PREFETCH` (default ON desde a promoção;
`=0` desliga).  A/B pareado local (2k, mesmo binário): verify 109,11 →
102,07 ms (**−6,5 %**), ciclo 119,14 → 111,97 ms (**−6,0 %**), geração
14,10 → 14,99 t/s (**+6,3 %**), stdout `6f58ba7b5fa9` idêntico.  No EP o
read cai de 2,9 para 0,9 ms (mean) e as repetições r2/r3 mantêm o golden
`cad717e7e931` (r1 = outlier de não-determinismo EP).

## §10 — Matriz EP estendida (2026-09-20)

Campanha `x10-*` (14 células, EP, `AUTO=1`, `CONFIRM=3`, K=1,
full-exact, binário `ds4 c1fa30df…`).  Análise em
`artifacts/qwen-mtp-post-p35-r9/analyze_x10.py`; tabela completa no
`SUMMARY.md` do mesmo diretório.  Resumo:

- coding-128 18,98 t/s keep `967af8117f87`; coding-256 18,40 fallback@118;
- instruction-128 18,09 keep `c3a8e6eb9809`; instruction-256 16,61
  fallback@31;
- enso-128/256 fallback@22 (histerese visível: primeira streak em 15);
  es-128 fallback@16; prosa PT/ES desliga cedo (cobertura de shortlist);
- 2k-128 16,18 keep `cad717e7e931`; 2k-256 15,90 fallback@53
  `d84a117f4594`;
- 8k-128/256 prompt-gated, `prime_ms=0` (gate corrigido), `74f8374bc8b6`;
- repeat-128/256 18,74/18,72 keep (E[c]≈1,90 — melhor caso);
- longcoding-128 17,25 keep.

8/14 corpos batem goldens históricos; os novos ficam registrados no
`analyze_x10.py`.  Incidente: o worker caiu durante a primeira passagem da
célula 2k-256 (classe de hard-hang já documentada); após o reboot, a
retomada (`/tmp/s10ext2.sh`) completou as 6 células pendentes sem outra
falha.

## P5/R3 — histograma m_e revalidado (single-node, binário atual)

`DS4_QWEN_MTP_EXPERT_HIST=1` (o ponto instrumentado é a banda single-node;
o caminho EP não o exercita — 0 registros nos runs EP).  N=128, 2k:
1056 grupos (cycle,layer), 21120 seleções, `mean_distinct=16,894` (uniforme
19,805), **m=1: 14560, m=2: 3280, m>=3: 0**, 880 grupos (83,3 %) com
overlap, `max_m=2`.  Confirma a medição anterior (6123 pares em 1680
grupos) e mantém a justificativa do P4.3b (especialização de 2 linhas por
expert).

**A/B do routed MoE (2k128 EP, `DS4_QWEN_GPU_PROFILE=1`, primeira tabela):**

| rota | `batch_moe` | down | gate/up | verify ms | ciclo ms | gen t/s |
|---|---:|---:|---:|---:|---:|---:|
| F2 v2 grouped (default) | 592,0 (55,6 %) | 186,3 (17,5 %) | 166,6 (15,7 %) | 98,55 | 110,88 | 16,06 |
| `ROWLISTS=0` (selected rows4) | 913,0 (66,1 %) | 389,9 (28,2 %) | 270,9 (19,6 %) | 97,00 | 109,39 | 16,29 |
| `IQ3_ROWS4=0` (pair IQ3) | 618,6 (56,8 %) | 186,2 (17,1 %) | 201,0 (18,5 %) | 99,22 | 111,58 | 15,97 |

Corpos `cad717e7e931` nas três rotas.  **Conclusão:** o ganho de GPU dos
kernels agrupados/par já está capturado pelo default (F2 v2 é ~2× mais
rápido no down que a rota selected-rows4) e não se traduz em ciclo no EP:
a folha do MoE não é o caminho crítico (a espera exposta do R2 domina).
A hipótese de 3–6 ms/ciclo do down pair não se confirma; o pair legado
permanece só como fallback IQ3/oversize.  O próximo orçamento real está na
espera (R2/R4), não em novos kernels de MoE.

## §8.2 — WMMA do prime: fechado como não aplicável (2026-09-20)

Medição com `DS4_QWEN_GPU_PROFILE=1` no binário atual (2k ON, -n 64, 14
chunks de prime), partição do prime **cache-only** (P2b/P3.4b):

| stage | GPU ms | observação |
|---|---:|---|
| `batch_mtp_prime_embed` | 5,47 | gather de embedding (não é matmul) |
| `batch_mtp_prime_ehproj` | 4,89 | Q8_0 (elegível a WMMA) |
| `batch_mtp_prime_hcmix` | 1,43 | HC down/up (elegível) |
| `batch_mtp_prime_kv` | 0,78 | K/V Q8_0 (elegível) |
| **total** | **12,58** | |

Accounting correspondente: `prime_ms=296,3` (host), `prime_startup_ms=275,2`,
2040 passos.  Ou seja, o prime é **host/dispatch-bound**; o único alvo
WMMA (ehproj+hcmix+kv) soma **7,1 ms de GPU** por prompt 2k — teto de
~0,02 % do prefill de ~32 s e ~2 % do próprio prime host.  Um A/B de WMMA
não tem orçamento para pagar o novo kernel (contrato de ativação + plumbing
+ validação), como a auditoria condicionava.

O `DS4_QWEN_MTP_PRIME_FULL_STEP=1` (caminho pré-P3.4b, com FFN/MoE no
prime) foi re-medido como controle: `prime_ms=453,4` / `startup=329,8`
(+53 % de host) e o corpo gerado continua `6f58ba7b5fa9` — o passo
cache-only é o default correto.

Infra disponível caso um workload futuro volte a deixar o prime
matmul-bound: `ds4_gpu_qwen_int8_wmma_q8_0_tensor` (+prepare/cache) e os
shaders `vk_qwen_int8_wmma_fused_q8*`; a cooperative matrix já foi
revalidada no driver (14 shapes 16x16x16).  Target intacto por construção
(o prime só escreve caches do preditor).
