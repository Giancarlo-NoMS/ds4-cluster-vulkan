# HANDOFF — 2026-09-17 — Qwen E4d.1: fast-ring staging é o maior bloco do transporte

**Resposta central:** o transporte de ~56 µs/gate (p50, líder) não é
verbs/CQ: **24 µs são o staging tx** — um `memcpy` de 10 KiB lendo o
parcial do GPU de memória GTT mapeada write-combined. O fast ring foi
sub-instrumentado (T7A/T7B/T7C, T8/T9/T9B, T10/T10B, T10C, T11A) atrás de
`DS4_QWEN_GATE_AUDIT`, o staging foi trocado por cópia com MOVNTDQA
(byte-idêntica, rollback `DS4_TP_WC_STAGE=0`) e validado: **tx stage
24 → 1 µs p50**, transporte líder 55 → 33 µs e worker 82 → 57 µs, com
**prefill +7,9%** e **geração +2,3–2,7%** no story2k (N=128/256,
audit OFF). Promovido a default nos dois ranks.

## 1. Diagnóstico executivo

| afirmação (antes) | medido (agora) |
|---|---|
| "os ~50 µs restantes estão em verbs/CQ/peer" | verbs post ≈ 0 µs; send CQ 7 µs; copy-out 6 µs; **staging tx 24 µs** (p95 31) |
| "staging = 1–2 µs de memcpy" | staging = 24 µs/gate: o parcial do GPU é GTT **WC** e o `memcpy` lê a ~0,43 GB/s |
| "wire/verbs domina" | release 4 µs, pré-post ring ≈ 0 µs, peer recv dependente do staging do outro rank |
| "audit transporta só +1,4%" | o print `qwen-gate-transport` custa **14 µs (líder) / 20 µs (worker)** dentro de T5→T11; é diagnóstico, não transporte |
| candidato ≥20 µs/gate não existia | **24 µs/gate** removíveis com cópia WC streaming; ganho de token consistente |

## 2. Instrumentação (Phase 1b)

`tp_rdma_qwen_fast_gate_exchange` (ds4_tp.c) agora marca, sob
`DS4_QWEN_GATE_AUDIT` (sem printf novo no hot path):

| marca | significado | onde |
|---|---|---|
| T7A | entrada no fast path (após validação) | ds4_tp.c |
| T7B | ring de recv pré-posteado | idem |
| T7C | staging tx pronto (header + payload no slab) | idem |
| T8/T9 | post_send begin/return | idem |
| T9B | send CQ observado (timestamp do poll) | idem |
| T10 | recv CQ do peer observado (timestamp do poll) | idem |
| T10B | copy-out slab → scratch do peer | idem |
| T10C | print do transport audit terminou (diagnóstico) | ds4_tp.c (pós-print) |
| T11 | remote ready (inalterado) | ds4_vulkan.c |
| T11A | release signal (`vkSignalSemaphore`) | ds4_vulkan.c |

O record do audit é amarrado por **TLS** (`g_tp_audit_tls`) à thread de
serviço durante o exchange, então as marcas não caem no record da camada
seguinte quando o engine já abriu a próxima (`ds4_gpu_tp_audit_mark` e o
novo `ds4_gpu_tp_audit_mark_at` preferem o TLS). `service_done` foi movido
para depois do release/T11A, para que o record nunca seja liberado
enquanto a thread de serviço ainda escreve nele.

Parser: `docs/handoffs/artifacts/.../parse_gate_subphase.py` (filtra
`rows=1`, p50/p95/p99 por intervalo, intervalos derivados `poll total
T9→max` e `poll skew min→max`).

## 3. Orçamento por fase (v70, control memcpy; 288 gates decode)

Líder (p50/p95 µs) — o worker entre parênteses quando difere:

| fase | p50 | p95 |
|---|---:|---:|
| arrival T4→T5 (pace GPU) | 1216 | 1459 |
| fast entry T7→T7A | 0 | 1 |
| ring ready T7A→T7B | 0 | 1 |
| **tx stage T7B→T7C** | **24** | **31** |
| stage→post T7C→T8 | 0 | 0 |
| verbs post T8→T9 | 0 | 3,6 |
| post→send T9→T9B | 7 | 14 |
| post→recv T9→T10 | 2 (48) | 144 (227) |
| copy-out T10→T10B | 6 (1) | 13 (10) |
| **io print T10B→T10C** | **14 (20)** | **23 (34)** |
| set release T10C→T11 | 0 | 1 |
| release T11→T11A | 4 | 7 |
| **transport T5→T11** | **56 (94)** | **188 (271)** |
| service T4→T11 | 1296 | 1688 |

O `io print` é artefato do próprio audit (fprintf de ~600 B no stderr,
não-bufferizado) e roda entre o copy-out e o release — ou seja, dentro da
janela exposta. Fora do audit esse custo não existe; o transporte medido
com audit (33 µs no braço WC) inclui ~14 µs de print no líder.

## 4. Candidato: staging WC streaming (MOVNTDQA)

- **Causa:** o parcial do produtor é um span Vulkan `HOST_VISIBLE|
  HOST_COHERENT` (GTT, tipo 2 com `DS4_VK_MEM_NO_DEVICE_LOCAL=1`), que o
  RADV mapeia **write-combined**; loads ordinários leem ~1 transação por
  linha (~0,43 GB/s). As duas outras cópias do caminho (copy-out para o
  scratch, 6 µs) fazem *writes* WC, que são baratos.
- **Fix:** `tp_stage_copy_tx()` (ds4_tp.c) usa `_mm_stream_load_si128`
  (MOVNTDQA) no payload, com cabeça/rabo por loads normais; stores
  normais no slab WB. Cópia byte-idêntica. Fallback de compilação sem
  SSE4.1 e rollback de runtime `DS4_TP_WC_STAGE=0/false/off/no`.
- **Promoção:** default ON nos dois ranks (17/09); `DS4_TP_WC_STAGE=0`
  restaura o `memcpy`. Atinge só o fast gate Qwen; DeepSeek nunca entra.

### A/B focado (mesmo binário `abf385e1`, gate audit, N=8)

| fase p50 | control (memcpy) | WC (MOVNTDQA) |
|---|---:|---:|
| tx stage líder | 24 µs | **1 µs** (p95 31,7 → 2,0) |
| tx stage worker | 24 µs | **1 µs** (p95 26 → 2) |
| transport líder | 55 µs | **33 µs** |
| transport worker | 82 µs | **57 µs** |
| service T4→T11 líder | 1288 µs | **1251,5 µs** |
| service T4→T11 worker | 1285 µs | **1248 µs** |

O restante do transporte do líder (33 µs) é ~15 µs de print do audit,
7 de send CQ, 6 de copy-out, 4 de release, ~1 de staging — o caminho real
de produção fica ~19 µs (líder). O worker fica ~37 µs, dominado pela
espera do recv (staging do peer + wire + escalonamento).

## 5. A/B de produção (audit OFF, story2k, mesmos binários/BUILD)

| série | prefill control → WC | geração control → WC |
|---|---|---|
| N=128, 3 pares | 59,38/59,32/59,31 → 64,17/63,98/64,00 | 14,85/14,89/14,88 → 15,24/15,23/15,12 |
| mediana pareada | **+7,9%** | **+2,28%** |
| N=256, pares 1–3 | 59,24/59,25/59,31 → 63,97/63,90/63,57 | 14,80/14,88/14,93 → 15,32/15,24/15,33 |
| mediana pareada | **+7,8%** | **+2,68%** |
| temp=1, N=128 | 59,20 → 63,81 | 13,93 → 14,09 |

O ganho de prefill escala com o payload: no fast gate de 64 rows o
staging custa ~1,5 ms por gate de 640 KiB no control; a cópia WC remove
isso (mediana ~+7,9%). Contagens de 10/10 rc=0, dmesg limpo nos dois
ranks, sem GPUVM/ring/DEVICE_LOST/ENOMEM/fallback e sem output
nonfinite.

**N=32 audit com o default promovido (v81, 1441 gates/rank):** líder
staging 1 µs, transporte T5→T11 33/165 (p50/p95), post→recv 3/144,
io-print 14/25; worker staging 1, transporte 72/249, post→recv 43/219,
io-print 22/37. Confirma que o candidato segura no run maior e que o
gargalo restante do worker é a espera do recv.

## 6. Fidelidade

- Greedy: `md5` do stdout idêntico em 6/6 runs N=128 (6904d2ab…); em
  N=256, 5/6 (99bd8d81…) — **1 outlier ocorreu num run de CONTROLE**
  (ca1c9548…, divergiu já no início) e 0/3 no braço WC. É flake
  pré-existente do par (mesmo binário, sem fallback/erro de transporte
  nos logs); registrar e investigar só se repetir.
- `temp=1` (seed 42, fetch lazy de logits): stdout byte-idêntico control
  vs WC (`a8316d32…`).
- Promovido vs rollback: `v79` default 63,72/15,25 e `v80`
  (`DS4_TP_WC_STAGE=0`) 59,27/14,73, ambos com o mesmo stdout (6904d2ab…).

## 7. Estado de produção congelado (novo)

```
expert mode        = EP (DS4_QWEN_EXPERT_MODE=ep)
shared split       = ON/default
vocab split        = ON/default
QSA/GDN dense      = OFF
TP-expert          = FROZEN
RDMA fast          = FAST_MAX_ROWS=64 FAST_RING=4
memory policy      = GTT-only (DS4_VK_MEM_NO_DEVICE_LOCAL=1)
staging tx         = WC streaming ON/default (rollback DS4_TP_WC_STAGE=0)
binário            = 412b5f7afc02bde6cf7e4e28d4faad7875d4e698bd269a4bd4c45d9150c148b3
                     nos dois ranks
backups            = ds4.412b5f7a.bak (novo, ambos) + ds4.1836a0f2.bak (anterior)
```

## 8. Segurança

- Snapshot pré-run em v69–v80; drenagem local/worker antes das rodadas
  pesadas; um processo residente por vez.
- dmesg pós-run limpo nos dois nós para toda a série; guarda DeepSeek
  (`cuda_tp_ep|metal_graph_cuda|dist_session|deepseek4`) vazia.
- Nenhum default denso reaberto; TP-expert intocado; DeepSeek intocado.
- Worktree + handoffs, sem commit.

## 9. Continuação (rx/asymmetry + orçamento denso) e próxima recomendação

**A assimetria líder/worker é skew de chegada, não transporte.** Join por
seq de 1441 gates (v81): worker espera 43 µs p50 no recv (líder 3 µs),
mas o ciclo T4→T11 é balanceado (1274 líder vs 1270 worker); o worker
chega ~40 µs antes e espera o líder. `corr(L_arrival, W_recv)=+0,26`,
consistente com skew (T4 não alinháveis entre hosts). O rx restante são
peças <10 µs (copy-out 6, send CQ ~5, release 4, wire 3,3) + o print do
audit (14–22, diagnóstico): **não há candidato ≥20 µs; o transporte
chegou ao piso.**

**Orçamento denso atualizado** (`DS4_QWEN_TP_ATTN_SPLIT=1`, N=64,
`PROFILE=1`, 3 pares): delta do split caiu de ~0,93 para **~0,42
ms/token**; gate bruto ~1,02 ms/12 gates; QSA full-ownership previsto
**+1,89 ms/token (~3,0%)** — acima do +1,43 antigo, mas dentro da margem
de integração. GDN segue NO-GO (bloco ~+0,32 ms mesmo com o transporte
novo). Produto: prefill ~**1,22×** single (alvo inicial), geração ~1,01×.

**Decisão QSA full-ownership (regra do net ≥ 2,5 ms/token):** o orçamento
medido dá +1,89 ms/token (~2,9–3,0%), abaixo do critério → **NO-GO
definitivo**, teste integrado de 1 camada não construído (regra: parar
antes da integração ampla quando o ideal não prevê ganho claro). A ilha
usa caches compactos; o cache real é `[ctx][2][256]` intercalado e
exigiria kernel com stride/offset — custo ausente dos 2,913 e que só
reduz o net. GDN fecha junto (~+0,32 ms com o transporte novo).
**TP denso FECHADO em definitivo.**

**Exatamente uma próxima recomendação:** validação de produto
(single×EP em ctx ~2k e ~8k, N=128/256, TTFT, p50/p95, memória, EOS) e
decisão de meta de decode. Não mexer mais no transporte nem reabrir
denso.

## Artefatos

- Sub-fases: `v69-gate-subphase-r1*`, `v70-gate-subphase-r2*`,
  `parse_gate_subphase.py`, `v79-phase1b-summary.txt`.
- A/B focado: `v71-gate-wc-off-r1*`, `v72-gate-wc-on-r1*`.
- A/B produção: `v73/v74` (N=128), `v75/v76` (N=256), `v77/v78` (temp1).
- Promoção/rollback: `v79-default-n128-r1*`, `v80-rollback-n128-r1*`.
- Plan: `plan_qwen.md` §143.64.
