# HANDOFF — 2026-09-10 — Shared-expert Q8_K gate/up activation path

Status: **promoted to production default**.  The M=1 shared-expert gate/up
now quantizes the 2560-wide input to Q8_K once per layer and runs two
Q6_K × Q8_K matvecs plus SwiGLU, instead of the fused Q6_K × F32 kernel.
This is a documented int8-activation tolerance deviation (relative RMS
~0.56 % on gate/up), witnessed by byte-identical trajectories on the
2-prompt × 4-context matrix.

- Predecessor audit:
  [HANDOFF-2026-09-10-qwen-shared-expert-audit.md](HANDOFF-2026-09-10-qwen-shared-expert-audit.md).
- Session cumulative state:
  [SESSION_STATE-2026-09-10-qwen-backlog-complete.md](SESSION_STATE-2026-09-10-qwen-backlog-complete.md).

## 1. What changed

In `qwen_vulkan_moe_shared()` (ds4.c, M=1 bridge), when the new default is
active (`DS4_QWEN_SHARED_Q8K_GATE_UP`, enabled) and the gate/up types are
Q5_K/Q6_K:

1. quantize `shared_input` (2560 F32) to Q8_K in `x->qwen_q8_k_gpu`
   (24-block scratch, 10 blocks used);
2. `ds4_gpu_matmul_q6_k_q8_k_tensor()` for gate and for up (the Item-D
   direct-activation bsum kernel);
3. `ds4_gpu_swiglu_tensor()`.

The batch/prefill shared path (`qwen_vulkan_moe_shared_batch`) is untouched;
the fused F32 shader remains the rollback.

## 2. Island result ([2560→640], exact shape)

`DS4_QWEN_SHARED_Q8K_BENCH_ONLY=1 ./tests/test_qwen_vk_microbench`:

| variant | p50 | speedup |
|---|---:|---:|
| fused Q6_K × F32 + SwiGLU | 0.193007 ms/layer | 1.00× |
| Q8_K chain (quant + 2 matvecs + SwiGLU) | **0.048372 ms/layer** | **3.99×** |

Deltas of the Q8_K chain vs the fused reference:
`gate_rel = 0.565 %`, `up_rel = 0.561 %`, `mid_rel = 0.937 %`
(`gate_max_abs = 2.82` on the random fixture) — the expected int8-activation
error.

## 3. In-graph (ctx2048, fixed token 54767, gen=8)

| marker | fused | Q8_K |
|---|---:|---:|
| `batch_moe_shared_gate_up` | 4.606–4.628 ms/token | **1.531–1.556 ms/token (2.97×)** |
| `batch_moe_shared_total` | 5.885–5.964 ms/token | **2.740–2.773 ms/token (2.13×)** |

Saving ~3.1 ms/token.

## 4. Correctness and trajectories

- Fixed-token ctx2048 (32 gen, 31 steady): control 14.66 tok/s → Q8_K
  **15.37 tok/s** (+4.8 %); generated trajectory identical.
- Extended matrix (`--ctx-start 128 --ctx-max 8192 --step-mul 4 --gen-tokens
  32 --show-output`, 2 prompts): **story and security byte-identical at
  ctx 128/512/2048/8192**.

## 5. Promotion verification

```
default (no env):
  ds4: Qwen shared Q8_K gate/up activation path active (set
       DS4_QWEN_SHARED_Q8K_GATE_UP=0 to roll back)
  prefill_tps=23.76 gen_steady_tps=15.36

DS4_QWEN_SHARED_Q8K_GATE_UP=0:
  (no Q8_K line; fused Q6_K x F32)
  prefill_tps=23.78 gen_steady_tps=14.66
```

Every Vulkan run was preceded by `scripts/vk-session-snapshot.sh`; no run
produced a GPUVM fault, ring timeout, reset or `VK_ERROR_DEVICE_LOST`.

## 6. Controls

| purpose | switch |
|---|---|
| rollback to the fused Q6_K × F32 gate/up | `DS4_QWEN_SHARED_Q8K_GATE_UP=0` |

## 7. Numerics note

This is a real activation-precision change: the shared-expert CPU reference
uses F32 activations, and the Q8_K path quantizes them with 256-value block
scales (relative RMS ~0.56 % on gate/up).  It is accepted on the same basis
as the GDN Q8_K contract: documented, with the island delta, the fixed-token
A/B and the byte-identical 2-prompt × 4-context trajectory matrix as
witnesses.  Roll back with the env above if a future campaign needs the F32
reference exactly.

## 8. Reproduce

```
# island
DS4_QWEN_SHARED_Q8K_BENCH_ONLY=1 ./tests/test_qwen_vk_microbench

# profile
DS4_BENCH_FIXED_TOKEN_ID=54767 DS4_QWEN_GPU_PROFILE=1 DS4_QWEN_PROFILE=1 \
  DS4_QWEN_SHARED_Q8K_GATE_UP=1 ./ds4-bench -m <Q2_K_XL shard 1> \
  --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 --ctx-max 2048 --gen-tokens 8

# trajectory matrix
DS4_BENCH_FIXED_TOKEN_ID=54767 [DS4_QWEN_SHARED_Q8K_GATE_UP=1] ./ds4-bench \
  -m <Q2_K_XL shard 1> --prompt-file <story|security> \
  --ctx-start 128 --ctx-max 8192 --step-mul 4 --gen-tokens 32 --show-output
```

## 9. Artifacts

`docs/handoffs/artifacts/qwen-shared-expert-20260910/`:
`shared-q8k-island.txt`, `ds4-ctx2048-shared-q8k.{csv,log}`,
`ds4-fixed-ctx2048-shared-{control,q8k}.{csv,log}`,
`matrix-{story,security}-shared-{control,q8k}.{csv,log,diff}`,
`ds4-promotion-{default,rollback}-ctx2048.{csv,log}`,
`session-before-*.txt`, `dmesg-after-all-runs.txt`, `README.md`.

## 10. Remaining shared-expert follow-ups

- The batch/prefill shared path still uses the fused F32 kernel; the audit
  measured it ~4.8× slower than the non-fused batch path (70.6 vs 338
  cumulative) — a separate gated campaign.
- The down Q8_0 matvec (~97 GB/s) and the router are already near their
  shapes' rates.
