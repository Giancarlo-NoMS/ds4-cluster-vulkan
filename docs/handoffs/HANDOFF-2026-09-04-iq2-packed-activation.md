# IQ2_XS × Q8_K selected rows4 packed activation LDS — handoff

Date: 2026-09-04  
Device: AMD Radeon 780M Graphics / RADV PHOENIX / GFX1103

## Decision

IQ2_PACKED_ACTIVATION_LDS = CONFIRMED

Promotion status: PROMOTED_DEFAULT for the supported Wave32, selected rows4,
integer-dot path.  The original IQ2 selected rows4 shader remains available as
the fallback/debug path with:

    DS4_QWEN_EXPERIMENTAL_IQ2_PACKED_ACTIVATION_LDS=0

When the variable is unset, the selector now chooses the packed-activation
pipeline.  The change passed the exact focused reference, selected-expert
parity, full Vulkan parity, final ACO inspection, the real-shape GPU A/B, and
the post-promotion full-model profile.

This was an IQ2 activation-representation-only change.  IQ2 weight/metadata
staging, selected-expert addressing, Wave32 geometry, scheduling, dot/reduction
arithmetic, ABI, and output arithmetic were not otherwise changed.  IQ4 was
not reopened.

## Implementation summary

The new shader is:

[vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act.comp](../../vulkan/shaders/vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act.comp)

It is registered in the pipeline table and production selector at
[ds4_vulkan.c:3285](../../ds4_vulkan.c:3285).  The default/fallback policy is
implemented at [ds4_vulkan.c:263](../../ds4_vulkan.c:263).  Generated SPIR-V
is included in
[vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act.spv.h](../../vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act.spv.h).
The focused direct-dispatch harness is at
[test_qwen_vk_microbench.c:1237](../../tests/test_qwen_vk_microbench.c:1237).

The control shader uses this activation path:

    Q8_K int8 bytes
      -> eight per-lane byte loads
      -> sign-extended shared int sx_q[256]
      -> scalar LDS reloads
      -> masks/shifts and byte repacking
      -> dotPacked4x8EXT

The packed shader changes only that representation:

    256 Q8_K int8 bytes
      -> 64 aligned uint32 dwords
      -> shared uint sx_q_packed[64]
      -> packed LDS reloads
      -> direct dotPacked4x8EXT operands

Each Wave32 lane loads two aligned dwords, `lane` and `32 + lane`.  The
existing barrier after activation and IQ2 metadata staging publishes the tile;
the existing second barrier preserves the block schedule.  The consumer reads
the two dwords covering each eight-byte dot segment directly.  There is no
subgroup shuffle/broadcast, ds_bpermute, zero-LDS path, prefetch-depth change,
weight-load change, Wave64 path, or geometry change.

## Exact real-shape focused dispatch

The production-class selected-expert shape reproduced by the focused harness
is:

| item | value |
|---|---:|
| input dimension | 2560 |
| output dimension | 640 |
| tokens | 1 |
| selected slots | 10 |
| total experts in focused fixture | 10 |
| Q8_K blocks per activation | 10 |
| Q8_K block size | 292 B |
| IQ2_XS block size | 74 B |
| IQ2 weight span | 10 × 640 × 10 × 74 = 4,736,000 B |
| Q8_K activation span | 10 × 292 = 2,920 B |
| output span | 10 × 640 × 4 = 25,600 B |
| local size | 32 × 1 |
| rows per workgroup | 4 |
| lanes per row | 8 |
| grid | 160 × 10 × 1 |
| push constants | 80 B, unchanged |
| specialization | default selection (NULL) |
| subgroup | Wave32, clustered subgroup arithmetic, integer dot4 |

The focused fixture matches the real dimensions, block count, local size, grid,
ABI, specialization selection, and BDA dispatch shape.  It uses deterministic
synthetic buffers and an exact reference, while the production authority is the
full-model timestamp profile.  The old small continuity fixture is 512 × 64,
2 blocks, and grid 16 × 10; it is retained only for continuity.

The model authority before this task was approximately 91.18 us/dispatch,
94 dispatches/token, and 8.57 ms/token for routed IQ2 selected rows4.  The
focused control was approximately 99.7 us/dispatch, in the same performance
class rather than the approximately 22 us old small fixture.

## Baseline final ACO audit

The control source is
[vk_matvec_iq2_xs_q8_k_selected_rows4.comp](../../vulkan/shaders/vk_matvec_iq2_xs_q8_k_selected_rows4.comp).
Its activation staging is `shared int sx_q[256]`: each lane performs eight
byte-oriented loads, sign-extends them, and stores eight scalar LDS values.
The final ACO shows the expected VMEM-to-wait ladder, followed later by scalar
activation LDS reloads and `v_perm_b32`/bit operations that form the two packed
dot operands.

The IQ2 weight path is separate and was left intact.  Each of the four row
clusters stages `d`, 32 `qs` values, and eight `scales` values into
`sw_d[4]`, `sw_qs[4][32]`, and `sw_scales[4][8]`; the final shader still has
the same IQ2 grid/sign/scale decode and eight integer dot instructions.  The
baseline final assembly has no `ds_bpermute`.

Static final-ISA audit counts are:

| item observed in final ACO/assembly | baseline |
|---|---:|
| SGPR | 108 |
| VGPR | 64 |
| SGPR spills | 0 |
| VGPR spills | 0 |
| code size | 4,336 B |
| LDS allocation | 2,048 B |
| instructions | 701 |
| VALU | 407 |
| SALU | 87 |
| VMEM | 25 |
| SMEM | 11 |
| VMEM clauses | 8 |
| SMEM clauses | 10 |
| `s_waitcnt` | 47 |
| `ds_load` | 23 |
| `ds_store` | 22 |
| `v_perm_b32` | 32 |
| `ds_bpermute` | 0 |
| `v_dot4_i32` | 8 |
| static `global_load` opcodes | 20 |
| static `global_store` opcodes | 1 |
| subgroups per SIMD | 16 |

The `ds_load`/`ds_store` and opcode counts are static instruction counts, not
dynamic byte counts.  They include both activation and the unchanged IQ2
metadata staging, so the activation-specific reduction is interpreted together
with the source and final assembly rather than as a standalone LDS count.

## Final ACO baseline versus packed activation

The two pipelines were captured in the same microbenchmark session.  Capture
artifacts are in:

    /tmp/ds4-iq2-packed-act-isa-20260904/

| metric | baseline rows4 | packed activation rows4 |
|---|---:|---:|
| SGPR | 108 | 108 |
| VGPR | 64 | 64 |
| SGPR spills | 0 | 0 |
| VGPR spills | 0 | 0 |
| LDS allocation | 2,048 B | 1,024 B |
| scratch | 0 | 0 |
| subgroups per SIMD | 16 | 16 |
| code size | 4,336 B | 3,588 B |
| instructions | 701 | 593 |
| branches | 12 | 12 |
| VALU | 407 | 343 |
| SALU | 87 | 87 |
| VMEM | 25 | 19 |
| SMEM | 11 | 11 |
| VMEM clauses | 8 | 7 |
| SMEM clauses | 10 | 10 |
| `s_waitcnt` | 47 | 34 |
| `ds_load` | 23 | 11 |
| `ds_store` | 22 | 15 |
| `v_perm_b32` | 32 | 16 |
| `ds_bpermute` | 0 | 0 |
| `v_dot4_i32` | 8 | 8 |
| static `global_load` opcodes | 20 | 14 |
| static `global_store` opcodes | 1 | 1 |

The packed representation reached final ISA as packed LDS data.  ACO retained
the same dot count, branches, SGPR/VGPR allocation, occupancy class, and
metadata staging while halving the LDS allocation.  It reduced code size by
17.2%, instructions by 15.4%, VALU by 15.7%, VMEM by 24%, wait-count opcodes
by 27.7%, `ds_load` by 52.2%, `ds_store` by 31.8%, and `v_perm_b32` by 50%.

The remaining `v_perm_b32` work is in the IQ2 grid/sign/weight/metadata decode;
the activation path no longer repacks scalar LDS bytes.  Static global loads
also decreased, with no duplicated weight-load sequence, no unexpected branch
growth, and no `ds_bpermute`.  ACO's static latency estimate was 12,840 to
12,090 cycles and inverse throughput 4,723 to 3,903; GPU timestamps are the
authority for promotion.

The exact final assembly count comparison is reproduced from:

    IQ2_XS_Q8K_ROWS4_BASELINE_PACKED_ACT_AB_0000000000000000_exec0.Assembly.txt
    IQ2_XS_Q8K_ROWS4_PACKED_ACT_AB_0000000000000000_exec0.Assembly.txt

## Focused same-session A/B benchmark

The benchmark used five warmups and 51 measured iterations, interleaving
baseline and packed dispatches in one process and timestamp pool.  `max_abs`
is against the exact reference; `max_diff` is the baseline-versus-packed output
difference.

| shape | variant | host p50 / p95 / min (us) | GPU p50 / p95 / min (us) | max_abs | expected | result |
|---|---|---:|---:|---:|---:|---|
| 512 × 64, 2 blocks | baseline | 33.681 / 42.111 / 31.251 | 4.689 / 4.809 / 4.569 | 0 | -36 | reference |
| 512 × 64, 2 blocks | packed | 33.161 / 36.980 / 30.770 | 4.168 / 7.053 / 4.048 | 0 | -36 | WIN, max_diff=0 |
| 2560 × 640, 10 blocks, real shape | baseline | 148.852 / 151.532 / 148.032 | 99.669 / 100.150 / 99.028 | 0 | -180 | reference |
| 2560 × 640, 10 blocks, real shape | packed | 135.882 / 140.272 / 134.532 | 86.765 / 87.366 / 85.923 | 0 | -180 | WIN, max_diff=0 |

The real-shape GPU ratios are 0.870527 at p50 and 0.872349 at p95, a
12.9% and 12.8% reduction respectively.  The small fixture's packed p95 is
noisy and slower, but it is not the production-shaped gate; the real-shape
fixture wins both GPU p50 and p95 while preserving the exact output.

Evidence:

    /tmp/ds4-iq2-packed-act-capture-20260904.log

## Correctness, parity, and safety

Passed:

- exact focused reference for both shapes and both variants: `max_abs=0` and
  `max_diff=0`;
- selected-expert/reduction Vulkan parity: 43 checks, 0 failures for the
  baseline and 43 checks, 0 failures for packed;
- full Vulkan parity with packed selection: 1,956 checks, 0 failures;
- full Vulkan parity with the explicit post-promotion baseline fallback:
  1,956 checks, 0 failures;
- zero SGPR spills and zero VGPR spills in both final ACO pipelines;
- SPIR-V validation and `make -B vulkan -j8` succeeded.

Parity evidence:

    /tmp/ds4-iq2-packed-act-parity-baseline-20260904.log
    /tmp/ds4-iq2-packed-act-parity-packed-20260904.log
    /tmp/ds4-iq2-packed-act-full-parity-baseline-20260904.log
    /tmp/ds4-iq2-packed-act-full-parity-packed-20260904.log
    /tmp/ds4-iq2-packed-act-parity-fallback-postpromotion-20260904.log

All focused, parity, and full-model processes exited successfully without an
application-level `VK_ERROR_DEVICE_LOST`, GPUVM fault, or device-fault result.
The full-parity repository guard reported its existing GTT-drain timeout and an
unrelated flash-attention push-constant diagnostic before continuing.  The
broader machine `dmesg` history also contains older amdgpu fault/reset entries
for a different `test_qwen_vk_mi` process and a generic VM-memory-at-fini
warning during parity teardown; no new page fault or reset was emitted by the
IQ2 packed shader runs.

## Full-model result

The runs used the same Qwen3.8-Flash-Next Q2_K_XL model, context 32768, prompt,
seed, temperature, four-token generation, and steady-state token selection.
Position 24 is the representative steady-state token.  Q5, Q6, and IQ4
remained on their already promoted paths in every run.

| run | IQ2 selector | routed IQ2 GPU ms/token | IQ2 us/dispatch | total GPU ms/token | host total at pos24 |
|---|---|---:|---:|---:|---:|
| fresh baseline | explicit `=0` | 8.64 | 91.87 | 74.70 | 78.47 |
| packed A/B | explicit `=1` | 7.47 | 79.51 | 73.48 | 77.19 |
| fresh post-promotion | variable unset | 7.46 | 79.41 | 73.35 | 76.96 |

The packed A/B reduces the routed IQ2 subtotal by approximately 1.17 ms/token
(13.5%).  The post-promotion profile confirms the same 7.46 ms/token result
with the default selector.  The rounded full GPU histogram decreases by about
1.35 ms/token from the fresh baseline; the remaining difference is distributed
across concurrent/variable paths.  Generation throughput was 14.08, 14.09,
and 13.80 tokens/s for the three runs and is secondary/noisy context, not the
promotion authority.

Post-promotion profile accounting was 2,326 dispatches and 1,954 barriers per
token.  The new production log explicitly reports:

    Qwen IQ2_XS selected rows4 packed-activation LDS path active
    (production default; set DS4_QWEN_EXPERIMENTAL_IQ2_PACKED_ACTIVATION_LDS=0
     for baseline fallback)

Profile evidence:

    /tmp/ds4-iq2-packed-act-full-baseline-20260904.log
    /tmp/ds4-iq2-packed-act-full-packed-20260904.log
    /tmp/ds4-iq2-packed-act-full-postpromotion-20260904.log

## Fresh ranked GPU profile after promotion

This is the steady-state position-24 GPU timestamp histogram from the fresh
post-promotion profile.  The 73 displayed kernel paths sum to 73.35 ms/token;
percentages use that GPU timestamp total.  `Other paths` accounts for the
remaining 53 low-cost paths and 1,380 dispatches.

| kernel/path | GPU ms/token | us/dispatch | dispatch count | % total GPU token |
|---|---:|---:|---:|---:|
| GDN Q5 packed rows4 | 11.51 | 164.41 | 70 | 15.69% |
| routed IQ4 packed rows4 | 8.41 | 175.26 | 48 | 11.47% |
| GDN Q6 packed activation rows4 | 7.52 | 208.91 | 36 | 10.25% |
| routed IQ2 packed activation selected rows4 | 7.46 | 79.41 | 94 | 10.17% |
| shared expert Q5 gate/up | 4.46 | 94.95 | 47 | 6.08% |
| output/logits Q4 rows4 | 4.46 | 4,460.31 | 1 | 6.08% |
| HC FFN Q8_0 matvec | 3.17 | 33.04 | 96 | 4.32% |
| HC attention Q8_0 matvec | 3.15 | 32.82 | 96 | 4.29% |
| QSA projection Q5 packed | 2.96 | 246.32 | 12 | 4.04% |
| routed MoE F32 matvec | 2.52 | 26.28 | 96 | 3.44% |
| GDN recurrence decode | 2.17 | 60.26 | 36 | 2.96% |
| HC FFN RMS norm | 1.74 | 36.17 | 48 | 2.37% |
| HC attention RMS norm | 1.73 | 36.08 | 48 | 2.36% |
| QSA output Q5 packed | 1.64 | 136.43 | 12 | 2.24% |
| QSA projection Q6 F32 rows4 | 1.52 | 63.34 | 24 | 2.07% |
| GDN convolution | 1.49 | 41.44 | 36 | 2.03% |
| GDN Q6 F32 rows4 | 1.49 | 745.52 | 2 | 2.03% |
| routed MoE Q8_0 matvec | 0.78 | 16.26 | 48 | 1.06% |
| HC FFN F32 matvec | 0.75 | 15.65 | 48 | 1.02% |
| HC attention F32 matvec | 0.73 | 15.12 | 48 | 1.00% |
| Other paths | 3.69 | — | 1,380 | 5.03% |

The fresh aggregate stage totals are:

| stage | GPU ms/token | % total |
|---|---:|---:|
| routed MoE | 24.78 | 33.8% |
| attention/GDN | 24.54 | 33.5% |
| HC FFN | 5.80 | 7.9% |
| HC attention | 5.74 | 7.8% |
| QSA projection | 4.61 | 6.3% |
| logits | 4.49 | 6.1% |
| QSA output | 1.66 | 2.3% |
| QSA indexer | 0.53 | 0.7% |
| QSA attention | 0.52 | 0.7% |
| PLE | 0.50 | 0.7% |

The largest aggregate remains routed MoE, but the largest individual paths are
now already promoted packed Q5, packed IQ4, packed Q6, and packed IQ2.  IQ2
fell below the Q6 and IQ4 paths after this change.  The largest remaining
unmodified single kernel is the output/logits Q4 path at 4.46 ms/token and
4,460.31 us/dispatch; shared expert Q5 gate/up ties it in total time but is
not a single-dispatch latency outlier.

## Exactly one recommended next implementation

Audit and optimize `vk_matvec_q4_k_q8_k_dp4_rows4_spv`, the output/logits Q4
path.  Begin with a final-ACO audit and one isolated experiment; do not mix it
with IQ2 metadata staging, Q6, or IQ4 changes.

No additional implementation was started in this task.
