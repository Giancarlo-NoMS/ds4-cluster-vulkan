# HANDOFF — 2026-09-11 — Qwen shared-expert batch gate/up token-tiled promotion

Status: **promoted to production default.**  The regular prefill/batch shared
expert gate/up (Q5_K and Q6_K) now runs the non-fused token-tiled F32 matvecs
+ SwiGLU whenever the batch has `n_tokens >= 32`, instead of the fused
row-per-token (Q6) / `M_TILE=4` decode-reuse (Q5) kernels.  The island proves
the two paths are **bit-identical** (mid max_abs = 0) for every M where the
new path is selected, and the full trajectory matrix is byte-identical.

- Predecessor audit:
  [HANDOFF-2026-09-10-qwen-shared-expert-audit.md](HANDOFF-2026-09-10-qwen-shared-expert-audit.md)
  §4/§5 (the "prefill/batch fused path ~4.8x slower" open item).
- Previous session checkpoint:
  [SESSION_STATE-2026-09-10-qwen-backlog-complete.md](SESSION_STATE-2026-09-10-qwen-backlog-complete.md) §9.1.

## 1. What changed

`qwen_vulkan_moe_shared_batch()` (`ds4.c:57820`) already had a non-fused
fallback (two `ds4_gpu_matmul_q5_k_tensor`/`q6_k_tensor` calls + SwiGLU) behind
`DS4_QWEN_VULKAN_MOE_SHARED_QK_FUSED=0`.  The new selector
`qwen_vulkan_moe_shared_batch_tiled_enabled()` (default on)
skips the fused branch for `n_tokens >= 32` so the existing non-fused code
runs, and reports the active path once at startup:

```
ds4: Qwen shared Q5_K/Q6_K batch gate/up token-tiled path active
      (tokens>=32; set DS4_QWEN_SHARED_BATCH_TILED=0 for the fused rollback)
```

Threshold rationale (see §3): 32 is the same limit used by
`ds4_vk_k_tiled_enabled()`; below it the tiled kernels are disabled and the
existing fused/batch-reuse choices stay in place.  No shader was added or
modified — the promotion reuses the production `vk_matvec_q5_k_tiled.comp` /
`vk_matvec_q6_k_tiled.comp` kernels.

## 2. Model correction (important for future sessions)

The 2026-09-10 audit labelled the decode fused shared gate/up as "Q6_K".
The production model is a **mixed** shared expert: 47 layers are Q5_K and one
layer (`blk.2`) is Q6_K (`ffn_gate_shexp`/`ffn_up_shexp`: 94 Q5_K + 2 Q6_K
tensors).  The prefill fused kernel that dominated the batch stage was
therefore the Q5_K split-weights / `M_TILE=4` path; a Q6-only selector moved
only 1 of 48 layers (prefill 23.82 vs 23.76 tok/s, noise).  The final selector
covers Q5_K + Q6_K and moves the real stage.

## 3. Island (exact shape [2560 -> 640], `DS4_QWEN_SHARED_BATCH_GEOM_BENCH_ONLY`)

Q5_K (`shared_q5_fill_block` matrix; fused = split-weights kernel, tiled =
`matmul_q5_k` x2 + SwiGLU, reuse = `M_TILE=4` batch kernel):

| tokens | fused ms | tiled ms | tiled x | reuse ms | reuse x | mid max_abs (tiled) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.0988 | 0.1028 | 0.96 | — | — | 0 |
| 16 | 1.399 | 1.424 | 0.98 | 0.854 | **1.64** | 0 |
| 32 | 2.786 | 0.480 | **5.80** | 1.693 | 1.65 | 0 |
| 64 | 5.559 | 0.780 | **7.13** | 3.373 | 1.65 | 0 |
| 128 | 11.106 | 1.471 | **7.55** | 6.734 | 1.65 | 0 |
| 512 | 44.391 | 5.483 | **8.10** | — | — | 0 |
| 2048 | 177.512 | 21.546 | **8.24** | — | — | 0 |

Q6_K (`shared_fill_q6k`; no reuse variant):

| tokens | fused ms | tiled ms | tiled x | mid max_abs |
|---:|---:|---:|---:|---:|
| 1 | 0.1959 | 0.1408 | 1.39 | 0.0625 (rows4 path) |
| 16 | 2.698 | 1.528 | 1.77 | 0.0625 (rows4 path) |
| 32 | 5.368 | 1.759 | **3.05** | 0 |
| 64 | 10.705 | 2.627 | **4.08** | 0 |
| 128 | 21.381 | 4.955 | **4.32** | 0 |
| 512 | 85.422 | 18.579 | **4.60** | 0 |
| 2048 | 341.657 | 72.913 | **4.69** | 0 |

The tiled path is bit-identical to the fused reference for every production
selection (Q5 at all M, Q6 at M >= 32); below 32 the production path is
unchanged (Q5: reuse kernel for 16..31, else fused; Q6: fused).

## 4. In-graph profile (ctx2048, fixed token 54767, gen=8)

`DS4_QWEN_GPU_PROFILE=1` per-M=128-chunk prefill windows (16 windows each):

| marker | fused (rollback) | token-tiled (default) | speedup |
|---|---:|---:|---:|
| `batch_moe_shared_gate_up` | 339.555 ms avg | **70.892** | **4.79x** |
| `batch_moe_shared_total` | 364.268 ms avg | **95.830** | **3.80x** |

Decode M=1 windows (`batch_moe_shared_gate_up`, Q8_K chain unchanged):
1.53 ms for both configurations.

## 5. Fixed-token A/B (ctx2048, 32 gen, 31 steady)

| configuration | prefill tok/s | gen_steady tok/s |
|---|---:|---:|
| previous authority (2026-09-10) | 23.76 | 15.36 |
| rollback `DS4_QWEN_SHARED_BATCH_TILED=0` | 23.73 | 15.53 |
| **default (tiled)** | **25.00** | **15.51** |

Prefill +5.4 % over the previous authority with the decode rate unchanged.

## 6. Correctness witnesses

- **Island bit-exactness**: `mid_max_abs = 0` for the tiled path at every
  selected M (Q5 all sizes; Q6 M >= 32), measured against the fused kernel
  that was the previous default.
- **Greedy trajectory** (`ctx2048`, 32 greedy tokens, no fixed-token flag):
  generated text byte-identical between default and rollback.
- **Matrix** (`--ctx-start 128 --ctx-max 8192 --step-mul 4 --gen-tokens 32
  --show-output`, fixed token 54767): story and security decoded text
  byte-identical at ctx 128/512/2048/8192, default vs rollback.
- Story prefill deltas (incremental contexts, default vs rollback):
  512: 21.73 vs 20.76; 2048: 27.06 vs 25.60; 8192: 26.60 vs 25.22 tok/s.
  Security: 512: 21.33 vs 20.70; 2048: 25.85 vs 24.48; 8192: 26.29 vs 24.89.
  ctx128 (single chunk) is inside run noise.
- No GPU fault signature (GPUVM, ring timeout, reset,
  `VK_ERROR_DEVICE_LOST`) in any run; `dmesg-after-all-runs.txt` is clean.

## 7. Controls

| purpose | switch |
|---|---|
| rollback to the fused Q5 `M_TILE=4` / Q6 row-per-token kernels | `DS4_QWEN_SHARED_BATCH_TILED=0` |
| pre-existing global fused/non-fused selector (still consulted) | `DS4_QWEN_VULKAN_MOE_SHARED_QK_FUSED=0` |
| Q5 `M_TILE=4` batch-reuse escape (unchanged, used below 32) | `DS4_QWEN_SHARED_Q5_BATCH_REUSE=0` |
| M=1 Q8_K activation chain (unchanged) | `DS4_QWEN_SHARED_Q8K_GATE_UP=0` |

## 8. Reproduce

```
# island (Q6 default, Q5 with DS4_QWEN_SHARED_BATCH_GEOM_TYPE=q5)
DS4_QWEN_SHARED_BATCH_GEOM_BENCH_ONLY=1 ./tests/test_qwen_vk_microbench
DS4_QWEN_SHARED_BATCH_GEOM_BENCH_ONLY=1 DS4_QWEN_SHARED_BATCH_GEOM_TYPE=q5 \
  ./tests/test_qwen_vk_microbench
# token sweep override: DS4_QWEN_SHARED_BATCH_TOKENS=32,128,2048

# profile
DS4_BENCH_FIXED_TOKEN_ID=54767 DS4_QWEN_GPU_PROFILE=1 DS4_QWEN_PROFILE=1 \
  ./ds4-bench -m <Q2_K_XL shard 1> --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 --ctx-max 2048 --gen-tokens 8

# authority A/B
DS4_BENCH_FIXED_TOKEN_ID=54767 [DS4_QWEN_SHARED_BATCH_TILED=0] ./ds4-bench \
  -m <Q2_K_XL shard 1> --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 --ctx-max 2048 --gen-tokens 32 --csv <file>.csv

# trajectory matrix (2 prompts x 4 contexts)
DS4_BENCH_FIXED_TOKEN_ID=54767 [DS4_QWEN_SHARED_BATCH_TILED=0] ./ds4-bench \
  -m <Q2_K_XL shard 1> --prompt-file <story|security>_prompt.txt \
  --ctx-start 128 --ctx-max 8192 --step-mul 4 --gen-tokens 32 --show-output
```

## 9. Artifacts

`docs/handoffs/artifacts/qwen-shared-batch-20260911/`:

- `shared-batch-geom-q6.txt`, `shared-batch-geom-q5.txt` — island curves.
- `ds4-prof-default.log`, `ds4-prof-rollback.log` — in-graph profiles.
- `ds4-fixed-batchtiled.{csv,log}`, `ds4-fixed-rollback.{csv,log}` —
  fixed-token authority A/B.
- `greedy-story-ctx2048-{default,rollback}.log` — greedy trajectory.
- `matrix-{story,security}-{default,rollback}.{csv,log}` — 2x4 matrix.
- `session-before-*.txt` — pre-run snapshots for every GPU command.
- `dmesg-after-all-runs.txt` — post-campaign fault scan (clean).
- `README.md` — index.

## 10. Follow-ups

- The non-fused tiled path still re-reads each weight block once per 32-token
  tile.  A true GEMM (cooperative-matrix or a larger token tile) would read
  weights ~once per layer, a further ~4x on this stage (70.9 -> ~18 ms per
  chunk projected).  That needs the Q6_K/Q5_K integer-activation repack work
  (`vk_qwen_int8_wmma_fused_q6_k_q8_k.comp` already exists for the GDN
  `ssm_out` shape) and is a separate campaign.
- §9.2 of the 2026-09-10 session state (routed MoE re-measurement with the
  noop-calibrated boundary) is still open.
