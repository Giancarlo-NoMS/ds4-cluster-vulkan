# HANDOFF — 2026-09-12 — Qwen prefill P0: Q5_K/Q6_K token-tiled GEMM

Status: **promoted to production default** (Q5_K and Q6_K × Q8_K prefill
matmuls).  The token-tiled GEMM keeps the exact production arithmetic and
changes only the work decomposition: one workgroup decodes each quantized
weight block once for a tile of tokens instead of once per token.  This is
the first implementation step derived from
[AUDIT-2026-09-12-qwen-prefill-vs-llama.md](../audits/AUDIT-2026-09-12-qwen-prefill-vs-llama.md),
which showed the dense projections running 11–32× behind llama.cpp at the
same M because the production kernel is per-token weight-bandwidth-bound.

## 1. What changed

Two new shaders (SPIR-V embedded by the normal `gen_spv.sh` flow):

- `vulkan/shaders/vk_matvec_q5_k_q8_k_dp4_rows4_toktile.comp`
- `vulkan/shaders/vk_matvec_q6_k_q8_k_dp4_rows4_toktile.comp`

Both keep exactly the production arithmetic of the packed-weight-word
kernels:

- same Q5/Q6 packed decode (including the Q6 aligned-word loader for the
  2-byte block offset);
- same integer dot (`dotPacked4x8EXT`);
- same affine/Q5 min term and the same expression order;
- same `subgroupClusteredAdd(..., 8)` group reduction (Q5: FP32 locals;
  Q6: integer totals);
- same increasing-block FP32 accumulation and output layout.

The only change is geometry: a workgroup covers **4 rows × TM tokens**
(`TM` is a specialization constant; 16 for `16 ≤ n_tok < 64`, 32 for
`n_tok ≥ 64`) and hoists the weight decode out of the token loop.  The Q5
kernel also replaces the production inline 32-value `xsum` with the
canonical Q8_K `bsums` pair — an exact integer identity
(`bsums[2g] + bsums[2g+1]`) already used by other family kernels.

Wiring:

- `ds4_vulkan.c`: `qwen_q5_k_toktile_pipeline()` /
  `qwen_q6_k_toktile_pipeline()` (spec-constant pipelines, cache-safe),
  dispatch branches in `ds4_gpu_matmul_q5_k_q8_k_tensor` and
  `matvec_k_q8_common`, both prefill-only (`n_tok >= 16`).
- `ds4.c`: the Qwen GDN `ssm_out` path now lets the token-tiled Q6 GEMM
  take precedence over the INT8-WMMA path for prefill batches.

## 2. Island ([2560 → 10240] Q5_K, `DS4_QWEN_Q5_Q8K_TOKTILE_BENCH_ONLY=1`)

Baseline is the production packed-activation q5w kernel; candidate is the
token-tiled GEMM.  `max_diff = 0` and both `base_err`/`tile_err` against
the exact CPU reference are 0 at every M.

| M | base p50 ms | tile p50 ms | speedup | base GMAC/s | tile GMAC/s |
|---:|---:|---:|---:|---:|---:|
| 16 | 2.6752 | 0.6163 | **4.34×** | 156.8 | 680.6 |
| 32 | 5.3745 | 1.2134 | **4.43×** | 156.1 | 691.3 |
| 64 | 10.7287 | 2.4056 | **4.46×** | 156.4 | 697.4 |
| 128 | 21.4571 | 4.7915 | **4.48×** | 156.4 | 700.3 |
| 256 | 43.2867 | 9.5699 | **4.52×** | 155.0 | 701.2 |

TM sweep at M=128/256: TM=16 4.48/4.52×, TM=32 **4.69/4.72×** (732–733
GMAC/s), TM=64 4.66/4.72×.  TM=16 wins below M≈64 (tail waste), so the
production selector uses 16 for 16–63 and 32 from 64 up.

## 3. In-graph profile (story ctx2048, fixed token 54767, gen 8)

Median prefill chunk GPU (ms), `DS4_QWEN_GPU_PROFILE=1`:

| stage | baseline | Q5 tile | Q5+Q6 tile |
|---|---:|---:|---:|
| `batch_gdn_qkv_projection` (Q5/Q6) | 769.3 | **181.0** | **181.0** |
| `batch_gdn_control_attn_gate` (z) | 462.4 | **107.3** | **107.3** |
| `batch_qsa_batched_proj` (q) | 309.7 | **66.9** | **66.9** |
| `batch_gdn_ssm_out` (Q6) | 307.1 | 307.1 | **131.1** |
| chunk GPU total | 4428.6 | ~3162 | **~2986** |

The `ssm_out` Q6 GEMM is 2.34× in-graph; the Q5 family is 4.2–4.6×.

## 4. Authority A/B (story ctx2048, 32 gen, 31 steady)

| configuration | prefill t/s | gen steady t/s |
|---|---:|---:|
| production baseline | 24.88 | 15.57 |
| Q5 token-tiled | **33.92** (+36.3%) | 15.51 |
| Q5+Q6 token-tiled (opt-in) | **35.62** (+43.2%) | 15.46 |
| **promoted default (no env)** | **35.79** (+43.9%) | 15.46 |

Trajectory matrix (incremental prefill t/s, promoted default):
story 128→22.23, 512→29.15, 2048→39.82, 8192→38.82;
security 128→22.39, 512→28.80, 2048→37.16, 8192→38.06.
ctx4096 story: 26.07 → **35.63** t/s (+36.7%).
Decode M=1 never enters the token-tiled path (`n_tok >= 16` gate).

## 5. Correctness witnesses

- **Island bit-exactness**: Q5 `max_diff=0` vs production and CPU reference
  at M=16/32/64/128/256 (TM=16/32/64).
- **Trajectory matrix** (`--ctx-start 128 --ctx-max 8192 --step-mul 4
  --gen-tokens 32 --show-output`, fixed token 54767): story and security
  decoded text byte-identical to
  `docs/handoffs/artifacts/qwen-shared-batch-20260911/matrix-{story,security}-default.log`
  for Q5 only (4/4 contexts × 2 prompts) and for the promoted Q5+Q6
  default (`matrix-*-toktile56.log`).
- **Authority default run** (no env flags): both token-tiled production
  messages present, 35.79 t/s, decode 15.46 t/s.
- **No GPU fault**: `amdgpu` fault/reset/timeout and GPUVM counter remained
  0 for every run.

## 6. Controls

| purpose | switch |
|---|---|
| roll back Q5 token-tiled GEMM | `DS4_QWEN_EXPERIMENTAL_Q5_TOKTILE=0` |
| roll back Q6 token-tiled GEMM | `DS4_QWEN_EXPERIMENTAL_Q6_TOKTILE=0` |
| roll back the INT8-WMMA ssm_out path | `DS4_QWEN_EXPERIMENTAL_INT8_WMMA_GDN_SSM_OUT=0` |

## 7. Reproduce

```bash
# island
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_Q5_Q8K_TOKTILE_BENCH_ONLY=1 ./tests/test_qwen_vk_microbench
DS4_QWEN_Q5_Q8K_TOKTILE_BENCH_ONLY=1 DS4_QWEN_Q5_TOKTILE_TM=32 ./tests/test_qwen_vk_microbench

# authority
DS4_BENCH_FIXED_TOKEN_ID=54767 \
[DS4_QWEN_EXPERIMENTAL_Q5_TOKTILE=1 DS4_QWEN_EXPERIMENTAL_Q6_TOKTILE=1] \
./ds4-bench -m <Q2_K_XL shard 1> \
  --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 --ctx-max 2048 --gen-tokens 32 --csv <file>.csv

# profile
DS4_BENCH_FIXED_TOKEN_ID=54767 DS4_QWEN_GPU_PROFILE=1 DS4_QWEN_PROFILE=1 \
  ./ds4-bench ... --gen-tokens 8
```

## 8. Artifacts

`docs/audits/artifacts/qwen-prefill-20260912/`:

- `island-q5-toktile.log` — Q5 island sweep.
- `ds4-toktile-ctx2048.{csv,log}`, `ds4-toktile-ctx4096.{csv,log}` — Q5.
- `ds4-toktile56-ctx2048.{csv,log}` — Q5+Q6 authority.
- `ds4-toktile-prof.log`, `ds4-toktile56-prof.log` — stage profiles.
- `smoke-*-ctx128.log`, `matrix-*-toktile*.log` — trajectory witnesses.

## 9. Follow-ups

- The remaining prefill chunk is now dominated by the **routed MoE**
  (`batch_moe` 1723.7 ms, 57.7% of the chunk).  P1 of the audit.
- `batch_qsa_batched_attn_k/_v` (57 ms each) did not improve: check whether
  they use a different weight family/path.
- `batch_hc_attn`/`batch_hc_ffn` (247 ms) and the F32 router (86 ms) are
  the remaining Q8_0/F32 dense candidates.
- The Q6 INT8-WMMA weight repack (36 matrices, 578 MiB, ~4.7 s startup)
  still runs even when the token-tiled Q6 path is active; gate or drop it
  when the token-tiled path is the default.
