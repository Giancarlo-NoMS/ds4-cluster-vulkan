# HANDOFF — Qwen MTP pós-P3.5: R2 (stalls EP), R1 (small-M), R6/R5/R8/R4 (2026-09-20)

Continuação da auditoria `AUDIT-2026-09-19-qwen-mtp-post-p35-optimization`
(§9).  O diário completo está em
`IMPLEMENTATION-2026-09-19-qwen-mtp-post-p35-audit.md`; os artefatos desta
sessão em `docs/handoffs/artifacts/qwen-mtp-post-p35-r1/` e
`.../qwen-mtp-post-p35-r2/`.

## 1. Estado a confiar (fim da sessão)

| Arquivo | SHA-256 (16) |
|---|---|
| `ds4` | `4ab51d85c027fd95` |
| `ds4.c` | `bf6843c6fa48d736` |
| `ds4.h` | `42ba4e6b61d68382` (inalterado) |
| `ds4_cli.c` | `fe9d8a032840c114` (inalterado) |
| `ds4_vulkan.c` | `3dd583ce75991649` |
| `tests/test_qwen_mtp_session` | `ab898577f9dcf825` |
| `vulkan/vk_pipeline.c` | `ccc691f9cde3a5de` |
| `vulkan/vk_pipeline.h` | `c8a1caaf7451d796` |

Base funcional: o estado EP shared-exactness (`ds4 60fc6c8d…`, `ds4.c
e1c1dfdb…`) permanece nos caminhos de produção; as mudanças desta sessão
são R1 (small-M, default ON com opt-out) e instrumentação/opt-ins inertes
sem as respectivas flags.  Rebuild reproduziu o estado inicial byte a byte
antes de qualquer edição.

## 2. R2 — partição dos stalls da exchange EP dentro do `verify_ms` (FEITO)

Instrumentação (inerte sem `DS4_QWEN_GATE_AUDIT`/`DS4_QWEN_GATE_GPU_TS`/
`DS4_QWEN_MTP_EP_STALLS`):

* `vk_pipeline.c|h`: `ds4_vk_gate_ts_read_ex` devolve `exposed_ms =
  MERGE_BEGIN − PRODUCER_END`.
* `ds4_vulkan.c`: marcas `MERGE_BEGIN/END` no exchange batelado; primeiro
  slot GPU preservado entre as linhas do verify; sumário cumulativo
  (`ds4_gpu_tp_audit_summary`) com spans nomeados; leitura das queries
  postergada para `summary_flush` (o `audit_finish` acontece antes da GPU
  executar o merge).
* `ds4.c`: linha `ds4: mtp-ep-stalls:` por banda.

Partição (bandas steady, M=2, K=1, EP, full-exact; ms/banda):

| fixture | verify | local_gpu | exposed | transport | arrival | peer |
|---|---:|---:|---:|---:|---:|---:|
| coding | 96,4 | 28,7 (29,7 %) | 13,3 (13,8 %) | 4,6 (4,8 %) | 86,2 | 3,0 |
| 2k | 104,1 | 28,1 (27,0 %) | 15,7 (15,1 %) | 4,8 (4,6 %) | 90,6 | 3,0 |

**Decisão: medida; nenhum kernel de transporte.**  O transporte é ~5 %; a
espera exposta (~14–15 %) vem da serialização do service thread por gate
(espera o produtor local), não da latência do fio.  Detalhes/analyzer:
`artifacts/qwen-mtp-post-p35-r2/SUMMARY-R2.md`,
`analyze_ep_stalls.py`.

## 3. P3/R1 — small-M TM=2 + tail M=1 (FEITO, PROMOVIDO)

Implementado nos dispatchers compartilhados (single e EP):

* `ds4_gpu_matmul_q8_0_small_m_tensor` (HC down/up + output HC).
* `qwen_vulkan_gdn_matvec_small_m_try` (GDN QKV/control/ssm_out:
  Q4_K/Q5_K/Q6_K-Q8_K e Q6_K-F32; head Q4_K herda via `_ex`).
* Flag mestre `DS4_QWEN_MTP_SMALL_M` (default ON; `=0` restaura a dispatch
  pré-R1, inclusive o TM=2 nativo em M=2).
* Recorrência GDN/conv/máscaras/bancos permanecem na ordem temporal.
* Traço `Qwen MTP small-M plan: rows=… native_tm2=… pairs=… tail=…`.

A/B `phase6b` (single-node, sem profile; banda ms):

| M | pré-R1 (`SMALL_M=0`) | R1 (`=1`) | ganho |
|---|---:|---:|---:|
| 2 | 98,84 | 99,09 | neutro (TM=2 nativo) |
| 3 | 174,92 | **158,08** | −9,6 % |
| 4 | 230,44 | **193,16** | −16,2 % |
| 5 | 286,20 | **252,20** | −11,9 % |

Exactness: diferencial novo `phase6b M=… differential` (banda qualificada
vs all-per-row em R/logits/argmax/bancos) passou com `R_max=logits_max=0`,
0 mismatches nos 4 M; `qualified=0x3d`; `phase5`/`phase6b-all` K sweep ok.
Sweep K no EP real (coding, N=128): goldens byte-idênticos
`967af8117f87` em K=1/2/3.

| K | M | E[c] | verify ms | ciclo ms | C/E[c] ms/token | gen t/s |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 1,938 | 95,36 | 102,08 | **52,68** | **18,69** |
| 2 | 3 | 2,638 | 154,15 | 166,12 | 62,96 | 15,52 |
| 3 | 4 | 3,100 | 176,89 | 192,77 | 62,19 | 15,56 |

**Decisão: promover a composição small-M.**  K>1 melhorou a economia
(verify 154/177 vs 182/235 históricos) mas K=1 continua o melhor C/E[c];
MTP segue opt-in.

## 4. P4/R6 — consumer do predictor (MARCO 1: neutro, opt-in)

`ds4_gpu_qwen_attention_indexed_gqa2_f32_tensor` (mesmo shader GQA2, K/V
F32; ordem por head idêntica ao bridge).  A/B local coding N=128:
draft 4,584 (bridge) vs 4,691 (GQA2) ms, stdout idêntico
(`8215964bf247dd81`).  **Neutro** — o consumer F32 não é limitado por
tráfego de K/V.  Flag `DS4_QWEN_MTP_ATTN_GQA2=1` mantida opt-in; cache do
indexer não investida (selector 0,033 ms/draft); F16/BF16/WMMA GQA sem
evidência de ganho dado o resultado neutro.

## 5. R5 — router/top-k/softmax device no predictor (opt-in, neutro)

`DS4_QWEN_MTP_ROUTER_DEVICE=1` usa
`ds4_gpu_qwen_router_select_owned_tensor` no mesmo CB e lê só K ids/K
pesos; diagnóstico `…_CHECK=1` compara com a rota CPU.  A/B local coding:
draft 4,584 vs 4,691 ms, saída idêntica, rota idêntica
(`id_mismatch=0`, `weight_max=7,45e-09`).  **Neutro**; mantido opt-in.
Pendentes: sigmoid do shared scalar em device, buffers persistentes.

## 6. §8.2/§8.4 — WMMA e cooperative matrix

* **Coopmat revalidado no driver atual**: 14 shapes `16x16x16`, mesmos
  tipos do dump arquivado; `coopmat available` no init
  (`r1-coopmat-revalidate.log`).
* **§8.4 verifier M=2..5 vs TM2+tail**: coberto pelo A/B do R1 (bit-exato,
  ganho em M≥3); WMMA small-M não se aplica (`m_e≥8`, M≤5).
* **§8.2 WMMA do prime**: não implementado (exige contrato de ativação
  Q8_0 aproximado + plumbing); baseline exato batelado (R7, 5,5×)
  permanece.

## 7. P6/R8 — cobertura da shortlist (FEITO) e head compacto

Cobertura do argmax completo do predictor na shortlist default
(`[0,47148] ∪ [vocab−2048,vocab)`, vocab=248320):

| fixture | drafts | fora | cobertura |
|---|---:|---:|---:|
| coding (EN C) | 67 | 3 | 95,5 % |
| instruction (EN) | 69 | 3 | 95,7 % |
| **enso (prosa PT)** | 70 | **18** | **74,3 %** |
| 2k (EN prosa) | 21 | 2 | 90,5 % |

A/B EP no enso (K=1, N=64): compacto E[c]=1,590 / gen 14,82 t/s vs head
completo E[c]=1,879 / gen 16,72 t/s, mesmo golden `5093c24a…`.  **O head
compacto é perda líquida em prosa portuguesa** (−11 % de geração) apesar
do draft ~2× mais rápido; no coding o proxy anterior mostrava ganho.
Recomendação: shortlist offline por corpus/idioma (união com
prompt/especiais) ou gate por tarefa antes de qualquer promoção universal.

## 8. R4 — PLE tracing (FEITO)

`vf_pleprep` = **9,0–9,9 ms por banda** (steady, ~8,5–9,1 %) dentro do
`verify_ms`; `vf_ple` GPU 0,01 ms.  Parcela relevante; overlap exige
separar hash dependente do prefixo do dependente do candidato.  Não
implementado neste ciclo; registrado como próximo passo condicional.

## 9. Matriz EP com AUTO=1 (§10)

Células EP com `DS4_QWEN_MTP_AUTO=1` (coding/enso/instruction/2k128/2k256):

| célula | gen t/s | E[c] | ciclo ms | AUTO | k0_tokens | golden |
|---|---:|---:|---:|---|---:|---|
| coding 128 | 18,67 | 1,938 | 102,41 | keep | 0 | `967af8117f87` ✓ |
| enso 64 | 15,33 | 1,692 | 102,69 | fallback@15 | 40 | `5093c24a` ✓ |
| instruction 128 | 17,97 | 1,866 | 101,74 | keep | 0 | `c3a8e6eb` ✓ |
| 2k 128 | 15,60 | 1,778 | 111,34 | fallback@20 | 92 | `e066f037` **≠ histórico** |
| 2k 256 | 15,82 | 1,821 | 109,43 | fallback@30 | 201 | `d84a117f` |

O AUTO desliga corretamente no enso (onde o head compacto perde, §7) e
mantém no coding/instruction, com goldens exatos.  **Achado aberto:** no 2k
a saída AUTO divergiu do golden histórico `cad717e7` a partir de ~char 118
do corpo.  **Resolvido como não-regressão:** no single-node o corpo ON/AUTO
da 2k do binário atual (`6ebd7692a1bf95ce`) é **byte-idêntico** ao corpo ON
do P3.4 (`ab1-p34-2k-on-noffn.stdout`), e o `6f58ba7b` é o golden do
caminho **pure OFF**; a divergência single-node já existia no P3.4 (near
tie do caminho MTP, não bit-estável com o OFF).  No EP, o `e066f037` da
célula AUTO difere do golden `cad717e7`, mas o EP tem
não-determinismo run-to-run documentado (outlier `72880eee` no handoff de
exactness); re-rodar com o worker são é necessário para separar.  É
exatamente o caso que o R9 pede para testar (alternância/rollback com
continuação longa).

Validação local (single-node, `run_local_cell.sh`):

| célula | decisão AUTO | gerado | corpo md5 |
|---|---|---:|---|
| 2k | fallback@20 | 38 (EOG) | `6ebd7692` (== ON controle, == P3.4 ON) |
| 8k | prompt gate (8024>4096), cycles=0 | 20 (EOG) | `d41d8cd9` (== P3.4 ON) |

**Incidente de worker:** a célula EP 8k128 falhou com `Qwen TP-EP routed
batch exchange failed at layer 0 (rows=64)` / `worker failed during
prefill sync` e o worker ficou inacessível (connection refused) — mesma
classe do hard-hang já documentado (2026-09-19/20).  As células EP 8k
ficaram incompletas; a matriz local (2k/8k) foi usada como controle.  As
células EP 8k devem ser re-rodadas quando o worker voltar.

## 10. Decisões

| Item | Decisão |
|---|---|
| R2 stalls EP | medido; nenhum kernel de transporte |
| R1 small-M | **promovido** (default ON, opt-out) |
| R6 GQA2 F32 | opt-in; neutro |
| R5 router device | opt-in; neutro |
| §8.2 WMMA prime | pendente (não implementado) |
| P5/R3 down pair | pendente condicional (falta histograma EP por rank) |
| R8 shortlist | medido; head compacto não é universal |
| R4 PLE overlap | tracing feito; implementação condicional |
| AUTO/R9 | mantido opt-in; validado offline/real |

## 11. Reprodutibilidade

* R2: `qwen-mtp-post-p35-r2/` (`SUMMARY-R2.md`, `analyze_ep_stalls.py`,
  `r2-stalls-audit2-*`, `r2-stalls-2k-*`, `r2-baseline-audit-*`).
* R1: `qwen-mtp-post-p35-r1/` (`r1-qual-smallm-{on,off}.log`,
  `r1-ep-ksweep.log`, `r1ep-k{1,2,3}-*`).
* R6/R5: `qwen-mtp-post-p35-impl/r6-gqa2-*.log`, `r5-router-*.log`.
* R8: `r8-{coding,enso,instruction,2k}.log`, `r8enso-{compact,full}-*`.
* R4: `r4-ple.log`; coopmat: `r1-coopmat-revalidate.log`.
* §10: `s10-auto.log` + `s10-auto-*`.
