# Q6_K × Q8_K packed activation LDS — handoff

Date: 2026-09-04  
Device: AMD Radeon 780M Graphics / RADV PHOENIX / GFX1103

## Decision

Q6_PACKED_ACTIVATION_LDS = CONFIRMED

Promotion status: PROMOTED_DEFAULT for the supported Wave32, rows4,
integer-dot path.  The original Q6 rows4 shader remains available as the
fallback/debug path with:

    DS4_QWEN_EXPERIMENTAL_Q6_PACKED_ACTIVATION_LDS=0

The default (unset variable) now selects the packed-activation pipeline.  The
change passed focused numerical checks, isolated Q6 parity, full Vulkan
parity, final ACO inspection, the real-shape GPU benchmark, and the
post-promotion full-model profile.

This was a Q6-only implementation.  IQ2, IQ4, Q5, Q6 F32, geometry,
scheduling, weight loads, quantization formats, ABI, and output arithmetic
were not otherwise changed.

## Implementation summary

The new opt-in-first shader is:

[vk_matvec_q6_k_q8_k_dp4_rows4_packed_act.comp](../../vulkan/shaders/vk_matvec_q6_k_q8_k_dp4_rows4_packed_act.comp)

It is registered in the production selector at
[ds4_vulkan.c:2855](../../ds4_vulkan.c:2855), with generated SPIR-V in
[vk_matvec_q6_k_q8_k_dp4_rows4_packed_act.spv.h](../../vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4_packed_act.spv.h).
The focused A/B fixture is in
[test_qwen_vk_microbench.c:755](../../tests/test_qwen_vk_microbench.c:755).

The baseline materializes each Q8_K block as 256 sign-extended integers:

    Q8_K int8 bytes
      -> scalar global byte loads
      -> shared int sx_q[256]
      -> scalar LDS reloads
      -> byte masks/shifts and repacking
      -> dotPacked4x8EXT

The packed variant changes only that activation representation:

    256 Q8_K int8 bytes
      -> 64 aligned packed uint32 values
      -> shared uint sx_q_packed[64]
      -> group-aligned packed LDS load
      -> dotPacked4x8EXT

Each Wave32 lane loads two aligned dwords, covering the 64 dwords in two
indexed passes.  The Q8 scale is still shared through LDS.  Q6 weight loads,
Q6 extraction/dequantization, four 8-lane row clusters, clustered reduction,
two barriers per block, grid, local size, and output arithmetic remain as in
the baseline.  There is no subgroup shuffle/broadcast, ds_bpermute, zero-LDS
path, prefetch-depth change, weight-load-width change, Wave64 path, or
geometry change.

The SPIR-V was regenerated with vulkan/shaders/gen_spv.sh and passed:

    spirv-val --target-env vulkan1.3

## Exact real GDN Q6 dispatch

The production hot dispatch is the Qwen4Exp GDN ssm_out projection:

| item | value |
|---|---:|
| input dimension | 6144 |
| output dimension | 2560 |
| tokens | 1 |
| Q8_K blocks per activation | 24 |
| Q6 row size | 24 × 210 = 5040 B |
| Q6 weight span | 2560 × 5040 = 12,902,400 B |
| Q8_K activation span | 24 × 292 = 7,008 B |
| output span | 2560 × 4 = 10,240 B |
| local size | 32 × 1 |
| rows per workgroup | 4 |
| lanes per row | 8 |
| grid | 640 × 1 × 1 |
| push constants | 40 B, unchanged |
| specialization | default selection (NULL), unchanged |
| subgroup | Wave32, clustered subgroup arithmetic, integer dot4 |
| production dispatch count | 36 per decode token |

The prior production authority was approximately 221.5 us/dispatch and
7.97 ms/token for these 36 GDN Q6 dispatches.  The focused harness reproduces
the dimensions, block counts, local size, grid, ABI, specialization selection,
and relevant BDA buffers.  Its synthetic exact-reference contents make its
absolute time independent of graph state, but the real-shape baseline is in
the same approximately 220 us dispatch class rather than the old small
fixture's approximately 22 us class.

## Final RADV/ACO comparison

Final capture files are in:

    /tmp/qwen-q6-packed-act-isa-20260904/

The baseline and packed pipelines were captured from the same focused
benchmark session.  Final ACO statistics:

| metric | baseline rows4 | packed activation rows4 |
|---|---:|---:|
| SGPR | 108 | 108 |
| VGPR | 64 | 64 |
| SGPR spills | 0 | 0 |
| VGPR spills | 0 | 0 |
| LDS allocation | 2048 B | 1024 B |
| scratch | 0 | 0 |
| code size | 7548 B | 6656 B |
| instructions | 1295 | 1161 |
| branches | 4 | 4 |
| VALU | 905 | 838 |
| SALU | 35 | 35 |
| VMEM | 82 | 76 |
| SMEM | 1 | 1 |
| VMEM clauses | 31 | 27 |
| ACO s_waitcnt in assembly | 53 | 29 |
| ds_load | 17 | 5 |
| ds_store | 9 | 2 |
| v_perm_b32 | 32 | 16 |
| ds_bpermute | 0 | 0 |
| v_dot4_i32 | 8 | 8 |
| static global-load opcodes | 81 | 75 |
| static global stores | 1 | 1 |

The final ISA shows the intended representation reaching LDS.  The packed
variant has two global dword loads per lane for activation staging, paired
dword LDS stores, and packed dword LDS consumers.  It has fewer activation
LDS operations and does not reconstruct the dot operand from scalar LDS
bytes.  The remaining v_perm_b32 instructions are in Q6 weight
decode/dequantization; there is no activation broadcast path and no
ds_bpermute.

Dot count and control-flow shape are unchanged.  Total VMEM and static global
loads decrease, so there is no evidence of hidden duplicate weight loads or
unexpected branches.  The compiler's ACO latency estimate increased from
19336 to 22378 even though inverse throughput improved from 11279 to 10423
and GPU timestamps improved.  Measured GPU time is authoritative for this
decision.

## Focused same-session A/B benchmark

The benchmark used five warmups and 51 measured iterations, interleaving
baseline and packed dispatches in one process and timestamp pool.  Both
fixtures use exact synthetic references; the expected outputs are -180 for
the 10-block continuity shape and -432 for the 24-block real GDN shape.

| shape | variant | host p50 / p95 / min (us) | GPU p50 / p95 / min (us) | max_abs | result |
|---|---|---:|---:|---:|---|
| 2560 × 640, 10 blocks | baseline | 68.491 / 110.501 / 53.871 | 30.578 / 57.469 / 29.977 | 0 | reference |
| 2560 × 640, 10 blocks | packed | 70.661 / 123.902 / 59.681 | 29.536 / 56.828 / 28.815 | 0 | WIN |
| 6144 × 2560, 24 blocks, real GDN | baseline | 272.464 / 288.554 / 263.984 | 223.425 / 223.905 / 222.463 | 0 | reference |
| 6144 × 2560, 24 blocks, real GDN | packed | 258.224 / 268.894 / 246.853 | 209.117 / 209.678 / 208.196 | 0 | WIN |

For the real-shape fixture, packed versus baseline GPU ratios are 0.935964 at
p50 and 0.936460 at p95.  The baseline reproduces the production class:
approximately 223 us focused versus approximately 221.5 us in the model
profile.  This is a real dispatch-shape comparison, not only the much smaller
continuity fixture.

Evidence:

    /tmp/qwen-q6-packed-act-capture-20260904.log

## Correctness, parity, and safety

Passed:

- exact focused Q6 reference for both shapes and both variants:
  max_abs=0 and max_diff=0;
- isolated Q6 baseline parity: 10 checks, 0 failures;
- isolated Q6 packed parity: 10 checks, 0 failures;
- full Vulkan parity with the old Q6 selector: 1956 checks, 0 failures;
- full Vulkan parity with packed Q6 selected: 1956 checks, 0 failures;
- post-promotion default packed Q6 parity: 10 checks, 0 failures;
- explicit post-promotion baseline fallback parity: 10 checks, 0 failures;
- zero SGPR spills and zero VGPR spills in final ACO;
- SPIR-V validation and the Vulkan build targets.

The repository full-parity safety guard required the explicit
DS4_VK_ALLOW_FULL_PARITY=1 override after its GTT pre-check.  The completed
focused, parity, and full-model runs produced no DEVICE_LOST, GPUVM,
device-fault, or reset result.  Existing unrelated system log warnings were
not emitted by this shader run.

Parity evidence:

    /tmp/qwen-q6-packed-act-parity-q6-baseline-20260904.log
    /tmp/qwen-q6-packed-act-parity-q6-packed-20260904.log
    /tmp/qwen-q6-packed-act-parity-full-packed-20260904.log
    /tmp/qwen-q6-packed-act-parity-q6-default-postpromo-20260904.log
    /tmp/qwen-q6-packed-act-parity-q6-fallback-postpromo-20260904.log

## Full-model result

The A/B runs used the same Qwen3.8-Flash-Next Q2_K_XL model, context 32768,
prompt, seed, temperature, four-token generation, and steady-state token
selection.  The selected steady token was position 24.

| run | Q6 selector | GDN Q6 GPU ms/token | GDN Q6 us/dispatch | total GPU ms/token | host total at pos24 |
|---|---|---:|---:|---:|---:|
| fresh baseline | explicit =0 | 8.02 | 222.90 | 75.02 | 78.71 |
| packed A/B | explicit =1 | 7.52 | 208.93 | 74.58 | 78.20 |
| fresh post-promotion | variable unset | 7.46 | 207.13 | 74.74 | 78.32 |

The packed A/B result reduces the GDN Q6 subtotal by approximately 0.50
ms/token, or 6.2%, and the post-promotion run confirms the packed selector
and a 7.46 ms/token subtotal.  The total GPU difference is smaller because
the rest of the decode is concurrently variable, but it is not a regression.
The QSA Q6 path is a separate Q6 F32 rows4 kernel and remained approximately
1.52 ms/token; this Q8_K change does not claim or alter that path.

The fresh post-promotion profile had 2326 dispatches and 1954 barriers.  Its
GPU histogram sums to 74.74 ms/token.  Generation rate was 13.91 tokens/s
and is secondary/noisy context, not the promotion authority.

Profile evidence:

    /tmp/qwen-q6-packed-act-full-baseline-20260904.log
    /tmp/qwen-q6-packed-act-full-packed-20260904.log
    /tmp/qwen-q6-packed-act-full-postpromotion-20260904.log

## Fresh ranked GPU profile after promotion

The following is the steady-state position-24 histogram from the
post-promotion run.  Percentages use the 74.74 ms GPU-token total.  “Other”
keeps the remaining low-cost paths visible in the accounting.

| kernel/path | GPU ms/token | us/dispatch | dispatch count | % total GPU token |
|---|---:|---:|---:|---:|
| GDN Q5 packed rows4 | 11.65 | 166.36 | 70 | 15.59% |
| routed IQ2 selected rows4 | 8.57 | 91.18 | 94 | 11.47% |
| routed IQ4 packed rows4 | 8.39 | 174.79 | 48 | 11.23% |
| GDN Q6 packed activation rows4 | 7.46 | 207.13 | 36 | 9.98% |
| shared expert Q5 gate/up | 4.43 | 94.15 | 47 | 5.93% |
| output/logits Q4 rows4 | 4.42 | 4421.20 | 1 | 5.91% |
| HC attention Q8_0 matvec | 3.23 | 33.66 | 96 | 4.32% |
| HC FFN Q8_0 matvec | 3.20 | 33.31 | 96 | 4.28% |
| QSA projection Q5 packed | 2.98 | 248.31 | 12 | 3.99% |
| routed MoE F32 matvec | 2.58 | 26.89 | 96 | 3.45% |
| GDN recurrence decode | 2.21 | 61.40 | 36 | 2.96% |
| HC attention RMS norm | 1.74 | 36.32 | 48 | 2.33% |
| HC FFN RMS norm | 1.74 | 36.24 | 48 | 2.33% |
| QSA output Q5 packed | 1.63 | 135.69 | 12 | 2.18% |
| QSA projection Q6 F32 rows4 | 1.52 | 63.38 | 24 | 2.03% |
| GDN convolution | 1.51 | 41.91 | 36 | 2.02% |
| GDN Q6 F32 rows4 | 1.50 | 749.56 | 2 | 2.01% |
| routed MoE Q8_0 matvec | 0.81 | 16.82 | 48 | 1.08% |
| HC attention F32 matvec | 0.75 | 15.71 | 48 | 1.00% |
| HC FFN F32 matvec | 0.75 | 15.68 | 48 | 1.00% |
| Other paths | 3.67 | — | 1380 | 4.91% |

The largest aggregate stage is routed MoE, at approximately 26.1 ms/token.
The largest individual path is still GDN Q5 at 11.65 ms/token, but that
kernel is already packed and promoted.  The largest remaining unmodified
major path is routed IQ2 selected rows4 at 8.57 ms/token, ahead of routed IQ4
at 8.39 ms/token.  Therefore IQ4 is not reopened, and no IQ2 implementation
was started in this Q6 task.

## Promotion status and one next target

Q6_PACKED_ACTIVATION_LDS = CONFIRMED  
Promotion = PROMOTED_DEFAULT  
Fallback = DS4_QWEN_EXPERIMENTAL_Q6_PACKED_ACTIVATION_LDS=0

Exactly one recommended next implementation:

    Perform the required final-ISA audit and implement one opt-in packed
    activation-LDS variant of
    vk_matvec_iq2_xs_q8_k_selected_rows4_spv, preserving its existing
    activation reuse, geometry, and dispatch ABI.

This recommendation follows the fresh GPU ranking: routed IQ2 is now the
largest major path that has not already received the proven packed-LDS
treatment.  Do not begin that implementation as part of this handoff; it is
the next task.
