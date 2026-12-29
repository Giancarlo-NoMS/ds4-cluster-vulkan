# HANDOFF — 2026-09-11b — Qwen tiled F32 matvec four-row geometry promotion

Status: **promoted to production default.**  The token-tiled F32 matvecs for
Q5_K and Q6_K now compute four output rows per wave (16-token tiles) instead
of two rows (32-token tiles).  Each activation value is reused across four
rows, halving the redundant L2 activation traffic; the per-lane K assignment
and accumulation order are unchanged, so the output is **bit-identical**.

- Predecessor campaign (same day):
  [HANDOFF-2026-09-11-qwen-shared-batch-tiled.md](HANDOFF-2026-09-11-qwen-shared-batch-tiled.md).
- Session checkpoint:
  [SESSION_STATE-2026-09-11-qwen-shared-batch-tiled.md](SESSION_STATE-2026-09-11-qwen-shared-batch-tiled.md).

## 1. Why (the original "true GEMM" projection was wrong)

The follow-up note from the previous session projected a "true GEMM" that
reads the weights once per layer.  Measuring the production kernel showed the
real cost model:

- `vk_matvec_q5_k_tiled` runs at ~300 GFMA/s independent of M (21.5 ms for
  [2048x640x2560]x2 at M=2048), so it is not weight-traffic-bound: at M=2048
  the weight re-reads are only ~6 % of the time.
- The dominant traffic is the **activation (x) re-read**: every output
  row-pair group walks the whole x matrix.  For [128x640x2560] the 2-row
  kernel reads x 320 times (one per row pair) = ~419 MB per projection from
  L2, far above the 2.25 MB of weights.
- The ACO stats confirmed the kernel is otherwise clean (VGPRs 112, no
  scratch/spills, token loop fully unrolled, vec4 x loads).

So the lever is rows-per-wave, not weight reuse.  With `ROWS x TOKENS = 64`
accumulators per lane fixed, the candidates trade x traffic (`~1/ROWS`)
against weight-decode work (`~1/TOKENS`).  Measured:

| geometry | x traffic | dequant work | Q5 result |
|---|---:|---:|---:|
| 2 rows x 32 tokens (previous) | 1.0x | 1.0x | baseline |
| **4 rows x 16 tokens (promoted)** | 0.5x | 1.0x | **1.33-1.45x** |
| 8 rows x 8 tokens (discarded) | 0.25x | 2.0x | 0.69-0.76x |

The 8x8 variant stayed bit-exact but lost to the dequant increase, so it was
deleted from the tree; the measurement is recorded here.

## 2. What changed

New shaders (mirror the production 2-row kernels, same push constants):

- `vulkan/shaders/vk_matvec_q5_k_tiled_r4.comp` — 4 rows x 16 tokens,
  vec4 activation loads, shared Q5_K decode helper.
- `vulkan/shaders/vk_matvec_q6_k_tiled_r4.comp` — 4 rows x 16 tokens,
  same half/quarter element order and scalar per-element loads as the 2-row
  Q6 kernel.

`ds4_vulkan.c`:

- `ds4_vk_tiled_r4_enabled()` (default on for `out_dim >= 4 && n_tok >= 32`)
  and `ds4_vk_matvec_k_tiled_r4_dispatch()` (grid `(out+3)/4 x (n_tok+15)/16`);
- `ds4_gpu_matmul_q5_k_tensor()` and `ds4_gpu_matmul_q6_k_tensor()` select
  the r4 pipeline/dispatch; `matvec_k_f32_common()` gained a `tiled_r4`
  argument (Q4_K passes false);
- pipeline warmup table entries for both new SPIR-V modules.

Note the blast radius: both wrappers are reached through
`ds4_gpu_matmul_quant_tensor()`, the generic dense-quant dispatch, so the r4
geometry applies to every Q5_K/Q6_K F32-activation matmul with `n_tok >= 32`
(Qwen shared/prefill and any other caller).  The change is bit-exact and the
2-row geometry remains one env away.

## 3. Island ([2560 -> 640], `DS4_QWEN_TILED_ROWS4_BENCH_ONLY=1`)

Q5_K, 2 rows/32 tokens vs 4 rows/16 tokens:

| tokens | ref 2x32 ms | r4 4x16 ms | speedup | max_abs |
|---:|---:|---:|---:|---:|
| 32 | 0.2339 | 0.1614 | **1.45x** | 0 |
| 64 | 0.3827 | 0.2867 | **1.34x** | 0 |
| 128 | 0.7244 | 0.5368 | **1.35x** | 0 |
| 512 | 2.7173 | 2.0374 | **1.33x** | 0 |
| 2048 | 10.7011 | 8.0411 | **1.33x** | 0 |

Q6_K (`DS4_QWEN_TILED_ROWS4_TYPE=q6`):

| tokens | ref 2x32 ms | r4 4x16 ms | speedup | max_abs |
|---:|---:|---:|---:|---:|
| 32 | 0.8137 | 0.3425 | **2.38x** | 0 |
| 128 | 2.4586 | 1.1024 | **2.23x** | 0 |
| 2048 | 36.342 | 16.273 | **2.23x** | 0 |

The Q6 gain is larger because the 2-row Q6 kernel issues per-element scalar
loads (its lanes stride 32 floats), while the r4 kernel amortizes the same
decode/load pattern over four rows.

## 4. In-graph profile (ctx2048, fixed token 54767, gen=8)

Per-M=128-chunk prefill windows (16 each):

| marker | 2-row tiled | 4-row tiled | speedup |
|---|---:|---:|---:|
| `batch_moe_shared_gate_up` | 70.849 ms | **51.307** | **1.38x** |
| `batch_moe_shared_total` | 95.873 ms | **76.245** | **1.26x** |

Decode M=1 windows are 1.53 ms in both (Q8_K chain unchanged).

## 5. Fixed-token A/B (ctx2048, 32 gen, 31 steady)

| configuration | prefill tok/s | gen_steady tok/s |
|---|---:|---:|
| `DS4_QWEN_TILED_R4=0` (2-row) | 25.07 | 15.50 |
| **default (4-row)** | **25.22** | **15.50** |

The prefill delta is small because the whole shared gate/up stage is now only
~1.7 % of the prefill; the stage-attributed gain is the authority (1.38x).

## 6. Correctness witnesses

- Island bit-exactness: `max_abs = 0` for both Q5_K and Q6_K at every size.
- Greedy story ctx2048 (32 greedy tokens): byte-identical to the 2-row tiled
  run (and to the pre-r4 default).
- The earlier 2-prompt x 4-context fixed-token matrix (batch-tiled campaign)
  remains the trajectory witness for the surrounding path; the kernel change
  itself is value-identical.
- No GPU fault signature in any run; `dmesg-after-all-runs.txt` is clean.

## 7. Controls

| purpose | switch |
|---|---|
| restore the 2-row/32-token tiled kernels | `DS4_QWEN_TILED_R4=0` |
| restore the fused batch kernels (previous campaign rollback) | `DS4_QWEN_SHARED_BATCH_TILED=0` |
| disable the tiled path entirely | `DS4_VK_K_TILED=0` |

## 8. Reproduce

```
# islands
DS4_QWEN_TILED_ROWS4_BENCH_ONLY=1 ./tests/test_qwen_vk_microbench
DS4_QWEN_TILED_ROWS4_BENCH_ONLY=1 DS4_QWEN_TILED_ROWS4_TYPE=q6 \
  ./tests/test_qwen_vk_microbench

# profile
DS4_BENCH_FIXED_TOKEN_ID=54767 DS4_QWEN_GPU_PROFILE=1 DS4_QWEN_PROFILE=1 \
  [DS4_QWEN_TILED_R4=0] ./ds4-bench -m <Q2_K_XL shard 1> \
  --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 --ctx-max 2048 --gen-tokens 8

# authority
DS4_BENCH_FIXED_TOKEN_ID=54767 [DS4_QWEN_TILED_R4=0] ./ds4-bench \
  -m <Q2_K_XL shard 1> --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 --ctx-max 2048 --gen-tokens 32 --csv <file>.csv
```

## 9. Artifacts

`docs/handoffs/artifacts/qwen-shared-batch-20260911/`:
`shared-tiled-rows4-q5.txt`, `shared-tiled-rows4-q6.txt`,
`ds4-prof-r4-{default,rollback}.log`,
`ds4-fixed-r4{,-rollback}.{csv,log}`,
`greedy-story-ctx2048-r4.log`,
`session-before-*.txt`, `dmesg-after-all-runs.txt`, `README.md`.

## 10. Follow-ups

- A deeper GEMM (LDS activation staging or a real N x M tile, e.g. 16 rows x
  8 tokens with 128 accumulators) could go beyond 1.4x, but the shared
  gate/up stage is now ~51 ms of a ~4.3 s M=128 chunk; the next real target
  is the routed MoE (~40 % of the chunk).
- The Q6 gain suggests auditing the other F32-activation Q6 users (Q4_K has
  no tiled path) for the same per-element-load pattern.
