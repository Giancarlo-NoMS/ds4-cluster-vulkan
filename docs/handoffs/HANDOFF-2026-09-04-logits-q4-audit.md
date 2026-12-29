# Q4_K x Q8_K logits audit and packed activation LDS handoff

Date: 2026-09-04  
Device: AMD Radeon 780M Graphics / RADV PHOENIX / GFX1103

## Decision

Q4_PACKED_ACTIVATION_LDS = CONFIRMED

Promotion status: PROMOTED_DEFAULT for the supported Wave32, integer-dot,
rows4 path.  The original Q4 rows4 shader remains available as the explicit
fallback/debug path with:

    DS4_QWEN_EXPERIMENTAL_Q4_PACKED_ACTIVATION_LDS=0

When the variable is unset, the selector now uses the packed activation LDS
pipeline.  The focused real-shape GPU A/B, exact numerical reference, isolated
parity, full Vulkan parity, and full-model profile all passed.  The packed
path reduced the Q4 kernel from approximately 4.45 ms to approximately
3.41 ms per steady-state logits dispatch.

This task changed only the Q8_K activation representation.  Q4_K weight
loads, unpack/scales/min handling, Wave32 geometry, rows/WG, barriers,
reduction, ABI, grid, scheduling intent, and output arithmetic were retained.
IQ2, IQ4, Q5, Q6, and shared-expert kernels were not modified.

## Exact real logits dispatch shape

The production output head is the Q4_K x Q8_K logits dispatch used by the
Qwen3.8-Flash-Next executor:

| item | value |
|---|---:|
| input dimension | 2,560 |
| output dimension / vocabulary | 248,320 |
| tokens | 1 |
| Q4_K blocks per output row | 10 |
| total Q4_K blocks | 2,483,200 |
| Q4_K block size | 144 B |
| Q8_K activation blocks | 10 |
| Q8_K block size | 292 B |
| weight span | 357,580,800 B |
| activation span | 2,920 B |
| output span | 993,280 B |
| local size | 32 x 1 |
| Wave size | Wave32 |
| rows per workgroup | 4 |
| lanes per row | 8 |
| grid | 62,080 x 1 x 1 |
| specialization constants | default pipeline selection; no override |
| dispatch ABI | 40 B BDA push constants |

The 40-byte push constants are three 64-bit BDA addresses (`w`, `x`, `dst`)
followed by `in_dim`, `out_dim`, `n_tok`, and `pad`.  The production wrapper
continues to pass the real model-map weight offset through `w`; the focused
harness uses the same ABI and geometry with a synthetic exact-shape weight
span.

The direct focused harness is at
[test_qwen_vk_microbench.c:1130](../../tests/test_qwen_vk_microbench.c:1130).
It measures the exact `2560 -> 248320`, one-token shape rather than using a
small proxy as the promotion gate.

## Baseline final-ACO audit

The control shader is
[vk_matvec_q4_k_q8_k_dp4_rows4.comp](../../vulkan/shaders/vk_matvec_q4_k_q8_k_dp4_rows4.comp).
Its activation path is:

    Q8_K bytes
      -> eight per-lane global i8 loads
      -> sign-extended scalar int sx_q[256]
      -> scalar LDS stores
      -> later scalar LDS reloads
      -> masks/shifts/permutes to form dot operands
      -> dotPacked4x8EXT

The baseline final ACO has the expected activation load-to-wait ladder:
the eight `global_load_i8` instructions are followed by descending
`s_waitcnt vmcnt(...)` waits before the scalar LDS stores.  The later
consumer reloads scalar activation values and repacks them for the dot.  This
is a direct dependency chain with little independent activation work between
the VMEM completion and LDS materialization.

The Q4 weight path is separate and already has one `global_load_b128` plus
32 static `global_load_u8` instructions for the block data/metadata path.  No
duplicated weight-load sequence or unexpected branch expansion was present.
The Q4 scale/minimum decode retains 37 `v_bfe_u32` operations in both
variants.  The eight `v_dot4_i32_iu8` operations and clustered row reduction
are also unchanged.

Static final-ISA counts for the production-shape pipeline capture are:

| item | baseline |
|---|---:|
| SGPR | 108 |
| VGPR | 64 |
| SGPR spills | 0 |
| VGPR spills | 0 |
| code size | 4,164 B |
| LDS allocation | 2,048 B |
| scratch | 0 B |
| instructions | 690 |
| branches | 6 |
| VALU | 396 |
| SALU | 72 |
| VMEM | 42 |
| SMEM | 1 |
| VMEM clauses | 14 |
| SMEM clauses | 1 |
| `s_waitcnt` | 58 |
| `ds_load` | 17 |
| `ds_store` | 9 |
| `v_perm_b32` | 31 |
| `ds_bpermute` | 0 |
| `v_dot4_i32_iu8` | 8 |
| static global loads | 41 |
| static global stores | 1 |
| subgroups per SIMD | 16 |

The counts are static instructions in the final ACO assembly, not dynamic
byte counts.  The production Q4 time was therefore classified as mixed:
avoidable activation LDS latency/traffic and activation repack VALU were
material, while Q4 unpack/dequant and the unchanged weight stream remained
real residual costs.  There was no hardware-counter evidence to claim DRAM
saturation, and the final ISA did not justify changing weight transaction
widths or coalescing.

## Data-path decomposition and selected experiment

| path | baseline evidence | conclusion |
|---|---|---|
| A. Q8_K activation | 8 `global_load_i8`, scalar `sx_q[256]`, 9 scalar LDS stores, 15 `ds_load_b64` plus scalar loads, then repack | primary justified target |
| B. Q4_K weights | 1 `global_load_b128` + 32 `global_load_u8` | unchanged; no duplicated-load problem |
| C. Q4 unpack/scales/min | Q4 metadata decode, 37 `v_bfe_u32`, shifts/permutes | residual work, but not the only or first target |
| D. dot/reduction | 8 `v_dot4_i32_iu8`, clustered add | unchanged |
| E. output | 1 global output store | unchanged and negligible relative to the matvec |

The smallest supported experiment was therefore packed Q8_K activation LDS:

    256 activation bytes
      -> 64 aligned uint32 values
      -> shared uint sx_q_packed[64]
      -> packed LDS reload
      -> direct dotPacked4x8EXT operand

Each Wave32 lane loads two dwords, covering all 64 packed values.  The packed
shader is
[vk_matvec_q4_k_q8_k_dp4_rows4_packed_act.comp](../../vulkan/shaders/vk_matvec_q4_k_q8_k_dp4_rows4_packed_act.comp).
It does not use subgroup broadcast/shuffle, `ds_bpermute`, a zero-LDS path,
new prefetch depth, changed weight loads, changed rows/WG, or changed Wave
size.  Signed Q8_K semantics are preserved by explicit sign extension when
forming the scalar correction sum.

## Final ACO baseline versus experiment

Capture artifacts are in:

    /tmp/ds4-q4-packed-act-isa-20260904/

| metric | baseline rows4 | packed activation rows4 |
|---|---:|---:|
| SGPR | 108 | 108 |
| VGPR | 64 | 64 |
| SGPR spills | 0 | 0 |
| VGPR spills | 0 | 0 |
| LDS allocation | 2,048 B | 1,024 B |
| scratch | 0 | 0 |
| subgroups per SIMD | 16 | 16 |
| code size | 4,164 B | 3,568 B |
| instructions | 690 | 609 |
| branches | 6 | 6 |
| VALU | 396 | 369 |
| SALU | 72 | 72 |
| VMEM | 42 | 36 |
| SMEM | 1 | 1 |
| VMEM clauses | 14 | 9 |
| SMEM clauses | 1 | 1 |
| `s_waitcnt` | 58 | 41 |
| `ds_load` | 17 | 5 |
| `ds_store` | 9 | 2 |
| `v_perm_b32` | 31 | 15 |
| `ds_bpermute` | 0 | 0 |
| `v_dot4_i32_iu8` | 8 | 8 |
| static global loads | 41 | 35 |
| static global stores | 1 | 1 |

Opcode-level activation/weight detail:

| final ACO opcode | baseline | packed |
|---|---:|---:|
| `global_load_b128` | 1 | 1 |
| `global_load_i8` activation | 8 | 0 |
| `global_load_b32` activation | 0 | 2 |
| `global_load_u8` Q4 path | 32 | 32 |
| `ds_store_b32` | 9 | 1 |
| `ds_store_2addr_b32` | 0 | 1 |
| `ds_load_b64` | 15 | 3 |
| `ds_load_b32` | 1 | 1 |
| `ds_load_2addr_b32` | 1 | 1 |
| `v_and_or_b32` | 9 | 1 |
| `v_bfe_u32` | 37 | 37 |
| `v_lshl_or_b32` | 33 | 25 |
| `v_perm_b32` | 31 | 15 |
| `v_dot4_i32_iu8` | 8 | 8 |

The packed representation reached final ISA as packed LDS data.  It reduced
code size by 14.3%, instructions by 11.7%, VALU by 6.8%, VMEM by 14.3%,
`s_waitcnt` by 29.3%, `ds_load` by 70.6%, `ds_store` by 77.8%, and
`v_perm_b32` by 51.6%, with unchanged SGPR/VGPR allocation and no spills.
The static global-load total fell from 41 to 35 because the eight byte
activation instructions became two dword instructions; the one weight
`b128` load and 32 Q4 `u8` loads remained identical.  Dots and branches did
not change.  There is no hidden `ds_bpermute`, duplicated weight load, or
large control-flow expansion.

The assembly comparison is authoritative over source appearance.  The packed
capture has the expected `2 x global_load_b32 -> ds_store_2addr_b32 -> packed
ds_load_b64` path rather than scalar LDS activation materialization.

## Focused same-session real-shape A/B

The benchmark interleaved five warmups and 51 measured baseline/packed pairs
in one process and used GPU timestamps for each dispatch.  The fixture has
10 Q4/Q8 blocks per row, the full vocabulary output, the production 40-byte
ABI, and grid `62080 x 1`.  The exact reference uses signed activation values;
the expected output for every row is `-180`.

| variant | host p50 (ms) | host p95 (ms) | host min (ms) | GPU p50 (ms) | GPU p95 (ms) | GPU min (ms) | max_abs | result |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 4.545711 | 5.034178 | 4.495750 | 4.455345 | 4.457990 | 4.450736 | 0 | reference |
| packed activation | 3.512884 | 4.008812 | 3.413033 | 3.376776 | 3.411241 | 3.364633 | 0 | WIN, `max_diff=0` |

The real-shape GPU p50 ratio is 0.757916 and p95 ratio is 0.765197: a
24.2% p50 reduction and a 23.5% p95 reduction.  The focused result is in
the same performance class as the approximately 4.46 ms production
dispatch; it is not the old tiny-fixture result.

Evidence:

    /tmp/ds4-q4-packed-act-ab-20260904.log

## Correctness, parity, and safety

Passed:

- exact focused numerical reference for baseline and packed: `max_abs=0`;
- exact baseline-versus-packed output comparison: `max_diff=0`;
- isolated Q4 Vulkan parity: 10 checks, 0 failures;
- full Vulkan parity with packed selection: 1,956 checks, 0 failures;
- zero SGPR spills and zero VGPR spills in both final ACO pipelines;
- `make -B vulkan -j8` after promotion and selector-message update.

Evidence:

    /tmp/ds4-q4-packed-act-parity-20260904.log
    /tmp/ds4-q4-logits-full-parity-packed-20260904.log

The focused A/B, parity, and full-model runs exited without an application
level `VK_ERROR_DEVICE_LOST`, GPUVM fault, or device-fault result.  The full
parity guard reported its existing GTT-drain timeout and continued to the
1,956-check pass.  A separate broad microbench capture had a later GPUVM
failure in the wider test process and was not used as a Q4 gate; the isolated
Q4 A/B and full-model sessions were clean.  The machine `dmesg` history also
contained older amdgpu faults from different PIDs, with no new page fault or
reset associated with these successful Q4 runs.

## Full-model result

The three runs used the same Qwen3.8-Flash-Next Q2_K_XL model, context 32768,
temperature 0, seed 42, prompt, and four-token generation.  Q5, Q6, IQ2, and
IQ4 remained on their already promoted production paths.  Position 24 is the
representative steady-state decode token.

| run | Q4 selector | Q4 GPU us/dispatch | total GPU histogram ms/token | host total at pos24 | generation |
|---|---|---:|---:|---:|---:|
| fresh baseline | explicit `=0` | 4,454.42 | 73.51 | 77.18 ms | 14.03 t/s |
| packed A/B | explicit `=1` | 3,377.50 | 72.31 | 76.61 ms | 13.85 t/s |
| post-promotion | variable unset | 3,407.63 | 72.34 | 76.20 ms | 13.71 t/s |

The production logits path is one dispatch per token.  The Q4 kernel fell
from 4.45 to 3.41 ms in the post-promotion run, a 23.5% reduction.  The
full GPU timestamp histogram fell 1.17 ms/token from the matched fresh
baseline (73.51 to 72.34 ms).  The small generation-throughput variation is
secondary host/graph noise and was not used as the promotion authority.

The post-promotion profile reports 2,326 dispatches and 1,954 barriers at the
steady-state token.  The default/fallback policy is implemented in
[ds4_vulkan.c:317](../../ds4_vulkan.c:317), with Q4 pipeline selection at
[ds4_vulkan.c:2802](../../ds4_vulkan.c:2802).  The generated packed shader is
registered in the Vulkan shader lists and included in the build.

Profile evidence:

    /tmp/ds4-q4-logits-full-baseline-20260904.log
    /tmp/ds4-q4-logits-full-packed-20260904.log
    /tmp/ds4-q4-logits-full-postpromotion-20260904.log

## Fresh ranked GPU profile after promotion

This is the position-24 GPU timestamp histogram from the fresh post-promotion
run.  The 73 displayed paths sum to 72.34 ms/token; percentages below use
that GPU timestamp total.  Counts are dispatches per decode token and the
per-dispatch value is the displayed path average.

| kernel/path | GPU ms/token | us/dispatch | dispatch count | % total GPU token |
|---|---:|---:|---:|---:|
| GDN Q5 packed rows4 | 11.51 | 164.37 | 70 | 15.91% |
| routed IQ4 packed rows4 | 8.43 | 175.56 | 48 | 11.65% |
| GDN Q6 packed activation rows4 | 7.52 | 208.82 | 36 | 10.40% |
| routed IQ2 packed activation selected rows4 | 7.47 | 79.49 | 94 | 10.33% |
| shared expert Q5 gate/up | 4.46 | 94.93 | 47 | 6.17% |
| output/logits Q4 packed rows4 | 3.41 | 3,407.63 | 1 | 4.71% |
| HC attention Q8_0 matvec | 3.19 | 33.20 | 96 | 4.41% |
| HC FFN Q8_0 matvec | 3.16 | 32.89 | 96 | 4.37% |
| QSA projection Q5 packed | 2.96 | 246.33 | 12 | 4.09% |
| routed MoE F32 matvec | 2.52 | 26.24 | 96 | 3.48% |
| GDN recurrence decode | 2.16 | 60.07 | 36 | 2.99% |
| HC attention RMS norm | 1.74 | 36.26 | 48 | 2.41% |
| HC FFN RMS norm | 1.74 | 36.23 | 48 | 2.41% |
| QSA output Q5 packed | 1.62 | 134.92 | 12 | 2.24% |
| QSA projection Q6 rows4 | 1.52 | 63.39 | 24 | 2.10% |
| GDN convolution | 1.49 | 41.51 | 36 | 2.06% |
| GDN Q6 rows4 | 1.49 | 744.67 | 2 | 2.06% |
| routed MoE Q8_0 matvec | 0.79 | 16.38 | 48 | 1.09% |
| HC FFN F32 matvec | 0.75 | 15.66 | 48 | 1.04% |
| HC attention F32 matvec | 0.73 | 15.10 | 48 | 1.01% |
| other 53 paths | 3.68 | — | 1,380 | 5.09% |

Aggregate stage timestamps for the same token were approximately:

| stage | GPU ms/token | % total |
|---|---:|---:|
| MoE | 24.80 | 34.3% |
| attention/GDN | 24.53 | 33.9% |
| HC attention | 5.79 | 8.0% |
| HC FFN | 5.78 | 8.0% |
| QSA projection | 4.61 | 6.4% |
| logits | 3.43 | 4.7% |
| QSA output | 1.64 | 2.3% |
| QSA attention | 0.54 | 0.7% |
| QSA indexer | 0.52 | 0.7% |
| PLE | 0.50 | 0.7% |

The routed MoE remains the largest aggregate stage.  Among the paths that
were not already promoted, shared-expert Q5 gate/up is now larger than the
packed logits Q4 path.  Q4 optimization is therefore complete for this task
and should not be reopened based on its former 4.46 ms ranking.

## Exactly one recommended next target

Audit `vk_shared_gate_up_q5_k_swiglu_spv` as the next implementation target.
It is the largest remaining unmodified single kernel in the fresh profile at
4.46 ms/token across 47 dispatches.  Begin with a final-ACO/profile audit and
select one isolated experiment from that evidence; no implementation of that
target was started here.

