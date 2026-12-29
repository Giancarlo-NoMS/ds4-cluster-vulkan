# HANDOFF — 2026-09-10 — Qwen M=1 QSA split-K consumer campaign

Status: **PROMOTED to production default (2026-09-10)** by explicit project
decision.  The split-K compact consumer is now the normal M=1 QSA path;
`DS4_QWEN_QSA_SPLITK=0` restores the previous bit-exact tiled consumer.

This executes the plan of
[HANDOFF-2026-09-10-qwen-qsa-consumer-differential.md](HANDOFF-2026-09-10-qwen-qsa-consumer-differential.md)
and finalizes the campaign opened there.

## 1. Executive result

The split-K compact consumer removes the serial 2049-slot critical path of
the production tiled consumer.  Exact-shape GPU microbench (BF16 cache, real
24Q/2KV/256 geometry):

| selected | baseline tiled | split-K 8 | body speedup | gather+split-K 8 | combined speedup |
|---:|---:|---:|---:|---:|---:|
| 129 | 0.0305 ms | 0.0147 ms | 2.16× | 0.0206 ms | 1.82× |
| 513 | 0.1216 ms | 0.0318 ms | 3.82× | 0.0515 ms | 2.77× |
| 2049 | 0.4616 ms | 0.0968 ms | **4.77×** | 0.1742 ms | **3.11×** |

Whole-token, fixed-token contract (`54767`, 32 generated, 31 steady), matched
pairs:

| frontier | baseline tok/s | split-K tok/s | gain |
|---|---:|---:|---:|
| ctx2048 (first matched pair) | 12.59 | **13.33** | **+5.9%** |
| ctx2048 (post-promotion default) | — | **13.33** | — |
| ctx2048 sweep | 12.27 | 13.04 | +6.3% |
| ctx8192 sweep | 12.14 | 12.89 | +6.2% |
| ctx512 sweep | 12.39 | 12.55 | +1.3% |
| ctx128 sweep | 12.02 | 11.97 | −0.4% (noise) |

In-graph profile at ctx2048: `batch_qsa_consumer` 5.664 → **1.210 ms/token**
(−4.45 ms), `batch_qsa_attention` 6.601 → 2.145 ms, GPU closed total
76.638 → 71.969 ms.  Prefill is unchanged (23.29/23.40 vs 23.36 tps in the
matched pairs).

## 2. Numerical-equivalence policy (promotion basis)

The split-K softmax merge is mathematically equivalent to the sequential
consumer but **not bit-identical**.  Measured and accepted bounds:

| metric | limit | measured |
|---|---:|---:|
| max_abs vs bit-exact baseline (F32, pre-round) | ≤ 1e-6 | 2.76e-07 |
| RMS | — | 6.88e-08 |
| values differing after the production F16 round | ≤ 0.1 % | 4/6144 = 0.065 % |
| delta of those values | ≤ 1 F16 ULP | 6.10e-05 |
| non-finite | 0 | 0 |

The QSA attention output is immediately F16-rounded in production; the
perturbation is ~2000× below that ULP at typical magnitudes and is confined
to F16 rounding boundaries.  Greedy argmax tie-breaks can therefore differ;
the extended validation matrix quantifies the rate:

| prompt | ctx128 | ctx512 | ctx2048 | ctx8192 |
|---|---|---|---|---|
| long_context_story (32 tok) | identical | **tie-break** | identical | identical |
| long_context_security (32 tok) | identical | identical | identical | **tie-break** |

6 of 8 continuations were byte-identical; the two divergences are
deterministic (re-running the same configuration reproduces the same text)
and both continuations remain coherent.  This is an accepted numerical
equivalence, not unexplained drift.  It is the one documented exception to
the bit-exact QSA rule.

Rollback is exact and one switch: `DS4_QWEN_QSA_SPLITK=0` (verified: tiled
consumer re-selected, 12.40 tok/s at ctx2048, byte-exact behavior restored).

## 3. Implementation (promoted)

Shaders (compiled by `vulkan/shaders/gen_spv.sh`, wired in the Makefile):

- `vk_qwen_attention_indexed_tiled_compact_splitk.comp` — stage 1: grid
  `n_head_kv * n_splits`, 384 threads (12 Wave32 states), LDS BF16 tile
  staging, per-slot arithmetic identical to the tiled consumer, emits
  `(m, l, O)` partials.
- `vk_qwen_attention_indexed_tiled_compact_splitk_reduce.comp` — stage 2:
  one workgroup per head, one invocation per head dimension, merges with
  `exp(m_s - m_global)`.

Backend (`ds4_vulkan.c` / `ds4_gpu.h`):

- `ds4_gpu_qwen_attention_indexed_tiled_compact_splitk_tensor()`
- `ds4_gpu_qwen_attention_indexed_tiled_compact_splitk_reduce_tensor()`
- partials `[head][split][256]` + `[head][split][2]`.

Runtime (`ds4.c`):

- session scratch `qsa_split_o_gpu` / `qsa_split_ml_gpu`, max 16 splits
  (≈393 KB + 3 KB).
- selector `qwen_vulkan_qsa_splitk_splits()`: **enabled by default** for the
  exact 24Q/2KV/256 compact contract with `n_selected >= 32`.
  - `DS4_QWEN_QSA_SPLITK` unset / `1`/`true` → 8 splits;
  - `DS4_QWEN_QSA_SPLITK=N` (2..16) → explicit count;
  - `DS4_QWEN_QSA_SPLITK=0`/`false`/`off` → rollback to the tiled consumer;
  - `DS4_QWEN_EXPERIMENTAL_QSA_SPLITK` remains a compatibility alias.

Microbench: `tests/test_qwen_vk_microbench.c` `bench_qsa_splitk()`
(`DS4_QWEN_QSA_SPLITK_BENCH_ONLY=1`, `DS4_QWEN_QSA_SPLITK_SPLITS=...`) with
F32 and post-F16-round correctness.

## 4. Promotion verification

```
default (no env) ctx2048 fixed-token:
  ds4: QSA split-K compact M=1 production path active (splits=8; set
       DS4_QWEN_QSA_SPLITK=0 to roll back to the bit-exact tiled consumer)
  ctx_tokens=2048 prefill_tps=23.40 gen_steady_tps=13.33   (rc=0)

DS4_QWEN_QSA_SPLITK=0 ctx2048:
  ds4: QSA tiled compact M=1 production path active (12Q/2KV LDS tile, ...)
  ctx_tokens=2048 prefill_tps=23.40 gen_steady_tps=12.40   (rc=0)
```

Every Vulkan run in this campaign was preceded by a session snapshot
(`scripts/vk-session-snapshot.sh`); no run produced a GPUVM fault, ring
timeout, reset, or `VK_ERROR_DEVICE_LOST`.

## 5. Reproduce

```
# microbench (exact shape, default selector)
DS4_QWEN_QSA_SPLITK_BENCH_ONLY=1 DS4_QWEN_QSA_SPLITK_SPLITS=8 \
  ./tests/test_qwen_vk_microbench

# promoted fixed-token authority
DS4_BENCH_FIXED_TOKEN_ID=54767 ./ds4-bench -m <Q2_K_XL shard 1> \
  --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 --ctx-max 2048 --gen-tokens 32

# rollback
DS4_BENCH_FIXED_TOKEN_ID=54767 DS4_QWEN_QSA_SPLITK=0 ./ds4-bench ...

# extended trajectory matrix
[DS4_QWEN_QSA_SPLITK=0] ./ds4-bench -m <...> --prompt-file <prompt> \
  --ctx-start 128 --ctx-max 8192 --step-mul 4 --gen-tokens 32 --show-output
```

Artifacts: `artifacts/qwen-qsa-consumer-differential-20260910/`
(`splitk-microbench*.txt`, `ds4-ctx2048-splitk.*`,
`ds4-fixed-ctx2048-{baseline-matched,splitk}.csv`,
`matrix-{story,security}-{baseline,splitk}.*`,
`ds4-promotion-{default,rollback}-ctx2048.*`, `traj-*`).

## 6. Portability and future work

- Q4_K_XL: the consumer is weight-quantization independent (BF16 cache, no
  GGUF weights), so the promoted path ports unchanged.
- The remaining ~1.2 ms consumer + 0.92 ms gather at ctx2048 is now close to
  the same-contract llama FA (~0.16 ms host p50 + gather-free).  Gather
  elimination (indexing the cache directly) is a possible follow-up but is
  not part of this promotion.
- The earlier GDN/HC local opportunities (HC norm/tail geometry, GDN conv
  wave geometry, Q6 `ssm_out`) remain open and independent.

## 7. Continuation

**Item 1 (QSA selected-K/V gather elimination) is done and promoted**: see
[HANDOFF-2026-09-10-qwen-qsa-gather-direct.md](HANDOFF-2026-09-10-qwen-qsa-gather-direct.md)
(compact checkpoint:
`SESSION_STATE-2026-09-10-qwen-gather-direct-promoted.md`).  The split-K
stage-1 now reads the raw BF16 cache through `selected[]`; the gather is
skipped and the output is bit-identical to gather+split-K.  Rollback:
`DS4_QWEN_QSA_SPLITK_RAW=0`.

The remaining next-session work is staged in
[HANDOFF-2026-09-10-qwen-next-session-backlog.md](HANDOFF-2026-09-10-qwen-next-session-backlog.md):
1. HC norm/tail geometry (≈2–3 ms);
2. GDN `ssm_out` Q6_K kernel (1.1–2.7 ms).

Item C (GDN conv wide geometry) was also promoted the same day; see
[HANDOFF-2026-09-10-qwen-gdn-conv-wide.md](HANDOFF-2026-09-10-qwen-gdn-conv-wide.md).
