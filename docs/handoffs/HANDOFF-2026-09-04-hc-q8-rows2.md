# HANDOFF-2026-09-04 — HC Q8 Wave32 rows2 activation reuse

Date: 2026-09-04  
Model: Qwen3.8-Flash-Next UD-Q2_K_XL, three GGUF shards  
GPU: AMD Radeon 780M / RADV PHOENIX / GFX1103  
Production shader: `matvec_q8_0`  

## Executive result

The HC-specific Wave32 rows2 experiment is **DISPROVEN as a performance
optimization**.  It is numerically correct and the final ACO does reuse the
activation load, but it loses the real-shape GPU timestamp in both HC
projections:

```text
HC Q8 rows2 activation reuse = DISPROVEN (performance)
promotion = NO
production = rows1 `matvec_q8_0`
experiment = retained as opt-in fallback/debug path, quarantined
```

The important result is that source-level activation reuse survived lowering:
two `global_load_b128` activation loads remain per rows2 workgroup, the same
count as one rows1 workgroup.  That saving does not compensate for the second
weight stream, second reduction, second store, and the resulting wait/issue
overhead.

No other shader family was modified or optimized in this task.

## Current rows1 architecture

The production path is one Wave32 workgroup per output row.  All 32 lanes
cover the K dimension; each lane loads two adjacent `vec4` chunks from the
common F32 activation and consumes eight scalar `int8` Q8_0 weight values plus
one F16 scale for each eight-block iteration.  The final reduction is four
DPP additions followed by one scalar output store.  There is no LDS or
activation repack.

The generic selector remains unchanged.  The new selector is called only by
the resident HC decode mixer in
[`ds4.c`](../../ds4.c:56869), only for `n_tokens == 1`, and only when
`DS4_QWEN_EXPERIMENTAL_HC_Q8_ROWS2` is enabled.  Generic MoE/output/PREFILL
call sites stay on rows1.  An explicit `DS4_VK_Q8_LOAD_MODE=1` request also
stays on rows1 because the probe has no matching window-load specialization.

## Exact production shapes

| projection | input → output | Q8_0 blocks/row | row stride | weight span | activation span | rows1 grid | rows2 grid |
|---|---:|---:|---:|---:|---:|---:|---:|
| HC down | 10240 → 320 | 320 | 10,880 B | 3,481,600 B | 40,960 B | 320 | 160 |
| HC up | 320 → 10240 | 10 | 340 B | 3,481,600 B | 1,280 B | 10,240 | 5,120 |

The real model uses 96 HC Q8 `matvec_q8_0` dispatches in attention and 96 in
FFN, or 192 HC Q8 dispatches per decode token.  The broader `hc_attn` and
`hc_ffn` stage counters include their norm/reconstruct/reduce work as well;
the histogram count above is the underlying Q8 projection count.

## Rows2 design and implementation

The opt-in shader is
[`vk_matvec_q8_0_f32_rows2.comp`](../../vulkan/shaders/vk_matvec_q8_0_f32_rows2.comp:52).
One Wave32 workgroup maps `WG.x` to `row0 = 2*WG.x` and `row1 = row0+1`.
Each lane keeps `sum0` and `sum1`, loads the two F32 activation `vec4`s once,
then applies the unchanged scalar Q8_0 weight/dequant path to both rows.  It
performs two subgroup reductions and writes two outputs.  The final odd-row
guard is uniform and avoids an invalid second-row read/write.

The Vulkan wrapper is
[`ds4_gpu_matmul_q8_0_rows2_tensor()`](../../ds4_vulkan.c:2392), with the
same 48-byte push-constant ABI as the production shader and dispatch grid
`ceil(out_dim/2), n_tokens, 1`.  The HC-only calls are visible at
[`qwen_vulkan_hc_mix_device()`](../../ds4.c:56936) and
[`qwen_vulkan_hc_mix_device()`](../../ds4.c:56953).

No LDS, subgroup shuffle/broadcast, wider weight transaction, Q8 format,
prefetch, Wave size, output arithmetic, or non-HC selector was changed.

An early source formulation that read an aggregate weight block caused ACO to
change the weight path to many `global_load_d16_b16` operations.  That was
discarded before the measured candidate.  The final candidate uses the
baseline scalar weight accesses so the A/B isolates row geometry and
activation reuse.

## Final RADV/ACO comparison

Artifacts:

- [`rows1/rows2 ACO dumps`](artifacts/hc-q8-rows2-aco-scalarweights/)
- [`rows2 shader`](artifacts/hc-q8-rows2-aco-scalarweights/HC_Q8_ROWS2_REAL_SHAPE_0000000000000000_exec0.Assembly.txt)
- [`rows1 shader`](artifacts/hc-q8-rows2-aco-scalarweights/HC_Q8_ROWS1_REAL_SHAPE_0000000000000000_exec0.Assembly.txt)

| final ACO metric | rows1 production | rows2 experiment | delta |
|---|---:|---:|---:|
| SGPR | 108 | 108 | 0 |
| VGPR | 64 | 64 | 0 |
| spilled SGPR/VGPR | 0 / 0 | 0 / 0 | 0 |
| LDS | 0 B | 0 B | 0 |
| scratch | 0 B | 0 B | 0 |
| subgroups/SIMD | 16 | 16 | 0 |
| code size | 768 B | 1,328 B | +73% |
| instructions | 151 | 260 | +109 |
| VALU | 83 | 136 | +53 |
| SALU | 19 | 33 | +14 |
| VMEM | 12 | 22 | +10 |
| SMEM | 0 | 0 | 0 |
| VMEM clauses | 2 | 5 | +3 |
| static `s_waitcnt` | 9 | 18 | +9 |
| branches | 3 | 5 | +2 |
| copies | 12 | 20 | +8 |
| VOPD | 4 | 5 | +1 |
| ACO latency estimate | 2,218 | 3,199 | +44% |
| inverse throughput estimate | 605 | 812 | +34% |

Static hot-operation counts show why the reuse did not win:

| operation | rows1 per WG | rows2 per WG | interpretation |
|---|---:|---:|---|
| activation `global_load_b128` | 2 | 2 | reuse survived ACO |
| weight `global_load_i8` | 8 | 16 | one stream per output row |
| Q8 scale `global_load_u16` | 1 | 2 | one scale stream per row |
| output `global_store_b32` | 1 | 2 | expected |
| `v_fmac_f32_e32` | 6 | 14 | two rows plus scheduling cost |
| `v_fma_mix_f32` | 1 | 2 | one scale/accumulate per row |
| DPP reduction adds | 4 | 8 | one reduction per row |
| `v_permlanex16_b32` | 1 | 2 | one reduction completion per row |

This is an F32-activation/Q8_0-weight FMA shader, not an integer-dot Q8_K
shader.  Consequently `v_dot4_i32`/`dotPacked`/`v_bfe`/`v_perm_b32` and LDS
load/store counts are zero in both final pipelines; the four reductions are
DPP F32 reductions, not integer dot instructions.

The representative assembly schedule is also unfavorable.  In rows1, the
weight clause is followed immediately by the `vmcnt(8)` wait and then a
conversion ladder; the final scale is consumed after `vmcnt(0)` by the FMA.
Rows2 has the same immediate load-to-wait behavior twice: the second row adds
another weight clause, conversion ladder, final wait, reduction, and store.
The two accumulator chains remain register-resident, but ACO does not turn
them into enough useful overlap to offset the doubled issue/wait work.

Answers to the required ISA questions:

- Activation load reuse: **yes**, exactly two B128 loads per rows2 WG, not
  four.
- Activation VMEM per output row: half of rows1 in the rows2 mapping.
- Weight streams: **yes**, one independent scalar stream per row; loads double
  per workgroup as expected.
- VGPR/occupancy: final allocation remains VGPR64 and 16 subgroups/SIMD;
  pre-schedule VGPR rose from 27 to 41, but no occupancy-class change was
  reported.
- Accumulator chains: **yes**, two sums survive in registers.
- Wait coverage: **worse**, 9 to 18 static waits and 2 to 5 VMEM clauses.
- Reduction/output cost: approximately doubles, without pathological control
  growth but with enough extra issue pressure to lose.

## Focused same-session A/B

The harness in
[`tests/test_qwen_vk_microbench.c`](../../tests/test_qwen_vk_microbench.c:734)
uses five warmups, 51 measured samples, interleaves rows1/rows2 in one
session, and brackets each dispatch with GPU timestamps.  It uses the exact
two production dimensional shapes and native 34-byte Q8_0 block stride.

| shape/path | host p50 ms | host p95 ms | host min ms | GPU p50 us | GPU p95 us | GPU min us | max abs vs reference |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10240→320 rows1 | 0.064841 | 0.079751 | 0.059601 | 32.301 | 33.985 | 31.901 | 0 |
| 10240→320 rows2 | 0.066311 | 0.076391 | 0.060161 | 33.824 | 36.990 | 33.343 | 0 |
| 320→10240 rows1 | 0.068701 | 0.076041 | 0.063131 | 33.784 | 35.027 | 31.901 | 0 |
| 320→10240 rows2 | 0.071581 | 0.080761 | 0.067191 | 37.070 | 38.072 | 35.067 | 0 |

Results:

```text
down GPU p50 ratio = 1.047146, speedup = 0.954976,
                    expected savings = -1.523 us/dispatch
down GPU p95 ratio = 1.088443

up   GPU p50 ratio = 1.097272, speedup = 0.911351,
                    expected savings = -3.286 us/dispatch
up   GPU p95 ratio = 1.086957
```

Thus the experiment loses both shapes, including the shape with the larger
activation vector.  Applying the measured deltas to the 96-dispatch/token
HC subtotals would be a regression, not a saving: approximately +0.15 ms for
down and +0.32 ms for up per 96-call subtotal at the focused p50 deltas.

The odd-tail correctness probe `64→65` also passed: rows2 grid 33 versus
rows1 grid 65, reference error 0, pair error 0.

Evidence: [`hc-q8-rows2-bench-scalarweights.log`](artifacts/hc-q8-rows2-bench-scalarweights.log).

## Correctness, parity, and safety

- `make -B vulkan-shaders`: PASS.
- `make -B tests/test_qwen_vk_microbench`: PASS.
- `spirv-val --target-env vulkan1.3` for the rows2 SPIR-V: PASS.
- Focused exact CPU/reference comparison: both shapes, rows1 and rows2,
  `max_abs_ref=0`.
- Focused rows1-versus-rows2 comparison: both shapes,
  `pair_max_abs=0`.
- Odd output dimension `64→65`: PASS, no out-of-range row access.
- Isolated Vulkan Q8 parity: `20 checks, 0 failures` for `320→10240`.
- Full graph temperature-0 stream parity: rows1 and rows2 JSON outputs are
  byte-identical for four generated steps, selected IDs
  `[0, 1165, 3849, 13293]`, all 80 compared top-logit entries equal, maximum
  logit difference 0.  The corresponding artifacts are
  [`rows1 JSON`](artifacts/hc-q8-rows2-stream-rows1.json) and
  [`rows2 JSON`](artifacts/hc-q8-rows2-stream-rows2.json).
- The full Vulkan parity runner's broad 1,956-check mode was blocked by its
  existing GTT-drain safety guard at 309 MiB; it was not overridden for this
  losing candidate.  The unchanged production rows1 path retains the prior
  full-parity result of `1,956 checks, 0 failures`.
- Focused and full-graph opt-in runs reported no `GPUVM`, `DEVICE_LOST`,
  device fault, or validation error.  No rows2 full-model timing run was
  needed after both focused GPU gates failed.

Evidence: [`isolated parity log`](artifacts/hc-q8-rows2-vulkan-parity-q8.log),
[`stream rows1 log`](artifacts/hc-q8-rows2-stream-rows1.log), and
[`stream rows2 log`](artifacts/hc-q8-rows2-stream-rows2.log).

## Fresh production short-context profile

After the focused loss, the model was profiled with
`DS4_QWEN_EXPERIMENTAL_HC_Q8_ROWS2=0`, so the result is the production rows1
control.  Command evidence is
[`hc-q8-rows2-full-baseline.log`](artifacts/hc-q8-rows2-full-baseline.log).

Stable decode positions 2–7 measured host totals of 72.12–73.92 ms/token,
mean 73.13 ms/token.  The per-stage Vulkan timestamp sums were 68.28–69.95
ms/token, mean 68.69 ms/token.  The run completed eight temperature-0 tokens
at reported generation throughput 13.67 t/s; throughput is secondary because
the host includes submit/control variability.

The final steady-state timestamp window was 68.34 ms/token.  The ranked
kernel table below uses that representative final histogram; percentages use
the stable-window mean 68.69 ms/token.  The apparent difference from the
earlier ~69.33 ms authority is normal run-to-run timestamp noise and does not
come from rows2, which was disabled.

| rank | kernel/path | GPU ms/token | us/dispatch | dispatch count/token | % total GPU token |
|---:|---|---:|---:|---:|---:|
| 1 | `attn_gdn / vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv` | 9.77 | 139.63 | 70 | 14.22% |
| 2 | `moe / vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv` | 8.45 | 176.14 | 48 | 12.30% |
| 3 | `moe / vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act_spv` | 7.47 | 79.48 | 94 | 10.88% |
| 4 | `attn_gdn / vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w_spv` | 6.57 | 182.39 | 36 | 9.56% |
| 5 | `moe / vk_shared_gate_up_q5_k_swiglu_split_weights_spv` | 4.44 | 94.48 | 47 | 6.46% |
| 6 | `logits / vk_matvec_q4_k_q8_k_dp4_rows4_packed_act_spv` | 3.38 | 3,376.53 | 1 | 4.92% |
| 7 | `hc_ffn / matvec_q8_0` | 3.16 | 32.96 | 96 | 4.60% |
| 8 | `hc_attn / matvec_q8_0` | 3.16 | 32.94 | 96 | 4.60% |
| 9 | `moe / vk_matvec_f32_spv` | 2.51 | 26.18 | 96 | 3.65% |
| 10 | `qsa_proj / vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv` | 2.47 | 205.86 | 12 | 3.60% |
| 11 | `attn_gdn / vk_gdn_recurrence_decode_spv` | 2.18 | 60.39 | 36 | 3.17% |
| 12 | `hc_ffn / vk_rms_norm_spv` | 1.75 | 36.22 | 48 | 2.55% |
| 13 | `hc_attn / vk_rms_norm_spv` | 1.73 | 36.12 | 48 | 2.52% |
| 14 | `qsa_proj / vk_matvec_q6_k_rows4_spv` | 1.53 | 63.58 | 24 | 2.23% |
| 15 | `attn_gdn / vk_gdn_conv_decode_spv` | 1.50 | 41.50 | 36 | 2.18% |
| 16 | `attn_gdn / vk_matvec_q6_k_rows4_spv` | 1.49 | 744.25 | 2 | 2.17% |
| 17 | `qsa_out / vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv` | 1.24 | 103.30 | 12 | 1.81% |
| 18 | `moe / matvec_q8_0` | 0.79 | 16.43 | 48 | 1.15% |
| 19 | `hc_ffn / vk_matvec_f32_spv` | 0.74 | 15.37 | 48 | 1.08% |
| 20 | `hc_attn / vk_matvec_f32_spv` | 0.72 | 14.94 | 48 | 1.05% |

The aggregate timestamp stages in the same final window were:

| stage | GPU ms/token | % |
|---|---:|---:|
| `moe` | 24.80 | 36.3% |
| `attn_gdn` | 21.86 | 32.0% |
| `hc_ffn` | 5.76 | 8.4% |
| `hc_attn` | 5.73 | 8.4% |
| `qsa_proj` | 4.13 | 6.0% |
| `logits` | 3.40 | 5.0% |
| `qsa_out` | 1.26 | 1.8% |
| `qsa_indexer` | 0.54 | 0.8% |
| `ple` | 0.50 | 0.7% |
| `qsa_attention` | 0.18 | 0.3% |
| all other stages | 0.00 | 0.0% |

The HC Q8 family remains a meaningful aggregate at 6.32 ms/token, but rows2
does not improve it.  The long-context QSA result remains much more important
than this short-context ranking: the completed QSA audit measured about
55.85 ms/token for selected attention at 32k context, with repeated KV-row
visits across grouped query heads.

## Promotion/quarantine decision

The rows2 shader is retained for reproducible debugging and future ISA
experiments behind `DS4_QWEN_EXPERIMENTAL_HC_Q8_ROWS2=1`, but it is not
selected by default.  Rows1 remains the only production HC Q8 path for both
`10240→320` and `320→10240`.  The focused performance gate is decisive even
though all numerical and safety gates passed.

The shared-expert kernel is not considered exhausted.  These two hypotheses
remain deferred and were not implemented here:

1. chunked/interleaved gate+up Q5 staging that preserves zero spills while
   recovering VOPD/dual-FMA;
2. a later rows4 experiment that reuses the common F32 activation across
   multiple shared-expert output rows.

The QSA GQA reuse opportunity is likewise recorded only as future work here:
24 query heads share 2 KV heads, so groups of 2 or 4 query heads per workgroup
could reduce repeated selected K/V visits.  No QSA shader was changed.

## Exactly one recommended next task

Implement a **quarantined QSA GQA query-head/KV-reuse architectural prototype**
for the long-context selected-attention path, beginning with a final-ISA and
shape audit and comparing groups of 2 versus 4 query heads.  This is the one
recommendation because the 32k profile, not the short HC ranking, exposes the
largest remaining structural opportunity: selected attention is already
top-k-only, but the same selected K/V rows are revisited by the 12 query heads
mapped to each KV head.  Do not implement that prototype as part of this
handoff.
