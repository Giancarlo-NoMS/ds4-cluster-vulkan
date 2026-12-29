# HANDOFF — 2026-09-10 — Shared-expert decode audit (gate/up bottleneck)

Status: **audit + experiments, nothing promoted.**  The shared expert is the
largest measured anomaly left after the A–D backlog (5.89 ms/token at
≈33 GB/s).  This document records the M=1 stage breakdown, the three
experimental kernels that were tried (all env-gated off), and the measured
ceiling that defines the next campaign.

- Context: deferred item of
  [HANDOFF-2026-09-10-qwen-next-session-backlog.md](HANDOFF-2026-09-10-qwen-next-session-backlog.md) §6.
- Session result so far:
  [SESSION_STATE-2026-09-10-qwen-backlog-complete.md](SESSION_STATE-2026-09-10-qwen-backlog-complete.md).

## 1. New M=1 stage markers

The decode shared path (`qwen_vulkan_moe_shared()`) had only the outer
`batch_moe_shared_total` marker; the batch/prefill function already had
sub-stage markers.  Added diagnostic-only markers (no behavior change) in
`ds4.c`: `batch_moe_shared_router`, `_gate_up`, `_mid_quant`, `_down`.

## 2. Decode breakdown (ctx2048, fixed token 54767, gen=8, 48 layers)

| stage | ms/token | per layer |
|---|---:|---:|
| `batch_moe_shared_gate_up` (fused Q6_K gate/up + SwiGLU) | **4.606–4.628** | ~96 µs |
| `batch_moe_shared_down` (Q8_0) | 0.838–0.894 | ~18 µs |
| `batch_moe_shared_router` (F32 2560→1) | 0.264–0.278 | ~5.6 µs |
| `batch_moe_shared_mid_quant` (Q8_0 reconstruct) | 0.228–0.236 | ~4.8 µs |
| `batch_moe_shared_total` | 5.885–5.964 | ~123 µs |

`gate_up` is 78 % of the stage.  It reads 2 × 640×10×210 B = 2.688 MB per
layer in ~96 µs → **~28–31 GB/s**.

## 3. Experiments (all `DS4_QWEN_SHARED_Q6W_GATE_UP`, default off)

| variant | gate_up ms/token | total ms/token |
|---|---:|---:|
| reference fused (one row/WG, byte loads) | 4.606–4.628 | 5.885–5.964 |
| non-fused rows4 matvecs + swiglu (`DS4_QWEN_VULKAN_MOE_SHARED_QK_FUSED=0`) | 4.403–4.490 | 5.664–5.799 |
| q6w fused (dword weights, direct F32 reads) | 4.451–4.493 | 5.739–5.858 |
| q6w fused + LDS activation staging | 4.419–4.460 | 5.719–5.740 |

None reaches a safe promotion margin (best ~4.8 % on the stage), and the
numeric witness is missing: `DS4_QWEN_VULKAN_MOE_SHARED_CHECK` is skipped in
the executor path because the CPU `input` pointer is NULL there.  The
experimental shaders stay in the tree but unreferenced by default.

Source (present, not promoted):
`vulkan/shaders/vk_shared_gate_up_q6_k_swiglu_q6w.comp` (intermediate) and
`..._q6w_lds.comp` (selected when the env is on).

## 4. Measured ceiling

The Q8_K-activation direct kernel (`Item D`) at the exact gate/up shape is
much faster than the F32 path:

```
DS4_QWEN_Q6_Q8K_PACKED_WEIGHT_WORDS_BENCH_ONLY=1 \
  DS4_QWEN_Q6_BENCH_IN=2560 DS4_QWEN_Q6_BENCH_OUT=640 \
  ./tests/test_qwen_vk_microbench
```

direct2 GPU p50 = **0.0224 ms** for one 1.344 MB matrix = **~120 GB/s**.
Gate+up with that kernel would be ~45 µs, plus one Q8_K quantize (~5 µs) and
one SwiGLU (~2 µs) → ~52 µs/layer vs the current ~96 µs, i.e. a projected
**~1.8–2.0 ms/token** saving.

The blocker is the contract: the shared expert's CPU reference uses F32
activations (`qwen_matvec_any`); using Q8_K activations is a documented
numerical deviation like the GDN Q8_K path, and needs its own witnesses
(shared-expert reference with a CPU input, fixed-token A/B, trajectory).

## 5. Also observed

- Prefill/batch: the non-fused path is ~4.8× faster than the fused batch
  path (`batch_moe_shared_gate_up` 70.6 vs 338 cumulative at ctx2048), but
  flipping that default affects prefill and needs its own gated campaign.
- The down Q8_0 matvec (18 µs for 1.74 MB = 97 GB/s) and the rest are near
  their expected rates; the router F32 2560→1 is a latency-bound 1-WG
  dispatch but only ~5.6 µs/layer.

## 6. Next session (proposed)

1. Add a shared-expert island (or a CPU-input check run) so correctness is
   witnessable in the executor path.
2. Try the Q8_K-activation contract for gate/up: quantize the shared input
   once, dispatch the Item-D direct2 kernel for gate and up, then SwiGLU.
   Gate on shared-check max_abs + fixed-token A/B + trajectory.
3. Only then consider prefill: re-evaluate the fused vs non-fused batch
   default with the measured 4.8× gap.

## 7. Artifacts

`docs/handoffs/artifacts/qwen-shared-expert-20260910/`:
`ds4-ctx2048-shared-prof.{csv,log}` (stage breakdown),
`ds4-ctx2048-shared-split.{csv,log}` (non-fused),
`ds4-ctx2048-shared-q6w.{csv,log}` (q6w direct),
`ds4-ctx2048-shared-q6w-lds.{csv,log}` (q6w + LDS),
`q6-direct2-2560x640.txt` (ceiling),
`shared-check-q6w.log`, `session-before-*.txt`, `dmesg-after-all-runs.txt`,
`README.md`.

Every Vulkan run was preceded by `scripts/vk-session-snapshot.sh`; no run
produced a GPUVM fault, ring timeout, reset or `VK_ERROR_DEVICE_LOST`.
