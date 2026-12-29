# HANDOFF-2026-09-08 — Qwen routed-MoE IQ2_XS decode-once/reuse-many

Date: 2026-09-08  
Device: AMD Radeon 780M / RADV GFX1103, Wave32  
Scope: single-node Qwen Vulkan prefill

## 1. Decision

The decode-amortization hypothesis is valid. A decode-free upper bound is
`2.084x–2.272x` faster than the current IQ2_XS grouped kernel for `M_e >= 16`,
with exact output parity. The implemented decode-once/reuse-many kernel is
also `2.165x–2.305x` faster at the useful shapes and preserves exact model
logits.

The hybrid path is therefore **promoted as an opt-in path**, not made the
default in this campaign:

```text
DS4_QWEN_MOE_IQ2_DECODE_REUSE=1
DS4_QWEN_MOE_IQ2_DECODE_REUSE_THRESHOLD=16
```

The normal production authority remains the existing grouped `MAXM=32` IQ2
path. The rejected `MAXM=64` branch was not reopened, reused, or integrated.

## 2. Fixed authority, control, and validity

Both sides kept the already validated production wins enabled:

- GDN ssm_out INT8-WMMA;
- QSA aligned batching default;
- IQ3_XXS rows4 default;
- IQ2_XS grouped `MAXM=32` for control;
- IQ4_NL production path.

Control was current production IQ2. Candidate was the same build with only
the decode-reuse flag and threshold enabled. The candidate is restricted to
the IQ2 gate/up contract `gate_type=17`, `in_dim=2560`, `expert_mid_dim=640`
and prefill `n_tokens >= 16`. Decode and all other expert formats are
unchanged.

All authority commands returned `rc=0`, completed their requested workload,
used Vulkan, and produced finite output. Kernel-log snapshots were taken
before and after the upper-bound probe, geometry probe, model profiles, the
five-pair A/B, and greedy check. No new GPUVM fault, ring timeout, reset,
device-lost, or submission-ENOMEM delta was present. The snapshots contain an
older MAXM=64 reset in both before and after files; it is historical and is
not attributable to these runs.

Evidence is archived under
`docs/handoffs/artifacts/qwen-moe-iq2-decode-reuse-20260908/`.

## 3. Exact IQ2_XS x Q8_K contract

The implementation keeps the original GGUF bytes and production arithmetic.
For each `K=256` IQ2 block:

- weight storage is 74 bytes: FP16 `d`, 32 packed 16-bit `qs` codes, and 8
  scale bytes;
- each `qs[c]` has a 9-bit grid index (`code & 511`) and a 7-bit sign code
  (`code >> 9`);
- the production parity/sign transform is
  `signs = sign_code ^ ((popcount(sign_code) & 1) << 7)`;
- the 512-entry `IQ2XS_GRID` supplies two packed four-byte integer vectors;
  each byte is sign-applied without requantization;
- `scales[c >> 2]` supplies the nibble, low nibble for `c % 4 < 2` and high
  nibble otherwise, expanded as the exact integer factor `2*nibble + 1`;
- the activation is one Q8_K block (FP32 `d`, 256 signed int8 `qs`, and the
  stored `bsums` field). This production dot path reads the Q8_K `d` and `qs`
  directly; it does not introduce a zero/min correction or use `bsums` for a
  separate approximation;
- two `dotPacked4x8EXT` products per code are accumulated in the same
  Wave32/cluster-of-eight reduction order;
- each block contributes
  `float16(weight_d) * q8_k.d * float(block_sum)` in ascending block order;
- the existing single FP32 epilogue multiplies the final gate/up accumulators
  by `0.125`.

The transient candidate representation contains exactly the signed integer
values and integer scale factors described above. It is an execution layout,
not a new quantization format.

## 4. Decode-free upper-bound design

`vk_qwen_moe_grouped_iq2_xs_predecoded.comp` is benchmark-only. A host-side
probe decodes the same IQ2 bytes before the timed dispatch into signed int8
dot words plus exact expanded integer scales. The timed shader keeps the Q8_K
activation, FP32 epilogue, and reduction order; only grid/sign/scale decode is
removed from the measured kernel.

The diagnostic representation is deliberately not a model cache:

| quantity | value |
|---|---:|
| compressed gate+up bytes | 947,200 |
| predecoded transient bytes | 3,737,600 |
| expansion | 3.946x |
| preparation time | 172.796 ms |

Preparation time and the expanded bytes are outside the timed kernel and are
reported to establish the ceiling only. No persistent expansion or GGUF
change was made.

## 5. Decode-free upper-bound microbench

The exact real shape was used (`K=2560`, `N=640`, IQ2_XS x Q8_K, local
32x1, four output rows per workgroup), with five warmups and 51 clean samples
per point. All points had `max_abs=0`, `RMS=0`, and `nonfinite=0`.

| `M_e` | production p50 (ms) | decode-free p50 (ms) | speedup |
|---:|---:|---:|---:|
| 1 | 0.026049 | 0.054423 | 0.479x |
| 2 | 0.044404 | 0.051859 | 0.856x |
| 4 | 0.082437 | 0.059593 | 1.383x |
| 8 | 0.157619 | 0.087526 | 1.801x |
| 16 | 0.308025 | 0.147801 | 2.084x |
| 32 | 0.608917 | 0.272277 | 2.236x |
| 64 | 1.213025 | 0.533894 | 2.272x |
| 128 | 2.425609 | 1.071877 | 2.263x |

The required gate is passed decisively at real useful sizes (`M_e >= 16`), so
engineering a transient decode-reuse kernel was justified. The poor `M_e=1`
result is why the production path remains hybrid rather than universal.

## 6. Decode-reuse architecture

`vk_qwen_moe_grouped_iq2_xs_decode_reuse.comp` keeps compressed IQ2 global
memory authoritative:

```text
IQ2_XS bytes in global memory
        -> one K/N block load per output-row cluster
        -> exact grid/sign/scale decode once
        -> transient shared packed int8 words and integer scales
        -> reuse for tile_m routed activation rows
        -> dotPacked4x8EXT and existing FP32 epilogue
```

The controlled `tile_m` sweep was 4, 8, 16, and 32. The selected kernel uses
`tile_m=32`, four output rows per workgroup, Wave32, and the same indirect
expert-major rowlist/slot layout as production. The production shader and the
candidate use a high-bit `n_owned` marker only when the opt-in is active: the
candidate handles `M_e >= threshold`, and the unchanged arithmetic production
shader handles the complementary small experts. If candidate pipeline setup
or dispatch fails, the host falls back to the complete production dispatch.

There is no full-model decoded cache, no repack at initialization, no load-time
conversion, and no GGUF/artifact change.

## 7. Geometry sweep and selected threshold

The final sweep used 51 samples after five warmups and exact output comparison.
The values below are candidate speedup over production at each tile size.

| `M_e` | tile 4 | tile 8 | tile 16 | tile 32 |
|---:|---:|---:|---:|---:|
| 1 | 0.991x | 0.989x | 0.990x | 0.993x |
| 2 | 1.310x | 1.305x | 1.308x | 1.311x |
| 4 | 1.678x | 1.676x | 1.673x | 1.678x |
| 8 | 1.696x | 1.967x | 1.966x | 1.968x |
| 16 | 1.700x | 1.992x | 2.166x | **2.167x** |
| 32 | 1.700x | 1.999x | 2.184x | **2.284x** |
| 64 | 1.704x | 2.006x | 2.196x | **2.301x** |
| 128 | 1.704x | 2.008x | 2.200x | **2.305x** |

`M_e=1` is not a candidate path. Although `M_e=2` and `M_e=4` happen to
benefit in isolation, threshold 16 was selected conservatively to avoid
extra split-dispatch overhead on the numerous small experts and to align the
measured large-row coverage gate.

## 8. Final exact-shape candidate microbench

The selected `tile_m=32` candidate was compared with the current grouped
production shader on the exact shape. Every row has `max_abs=0`, `RMS=0`, and
`nonfinite=0`.

| `M_e` | production p50 (ms) | decode-reuse p50 (ms) | speedup |
|---:|---:|---:|---:|
| 16 | 0.308145 | 0.142350 | 2.165x |
| 32 | 0.609117 | 0.266627 | 2.285x |
| 64 | 1.213506 | 0.527643 | 2.300x |
| 128 | 2.422803 | 1.051277 | 2.305x |

This clears the hard `>1.10x` gate by a wide margin and is well above the
`>1.30x` integration target. The benchmark did not pad a routed workload to
manufacture a large expert; it directly exercised each representative row
count with the real K/N/quantization contract.

## 9. Final RADV/ACO authority

The final captures are archived in `artifacts/.../isa-final/`. Current
production and candidate resources are:

| resource | production grouped | decode-reuse |
|---|---:|---:|
| Wave | Wave32 | Wave32 |
| SGPR | 108 | 108 |
| VGPR | 64 | 128 |
| LDS/workgroup | 2048 B | 4096 B |
| scratch / spills | 0 / 0 | 0 / 0 |
| subgroups/SIMD | 16 | 8 |
| code size | 11,572 B | 11,772 B |
| instructions | 1,987 | 2,009 |
| VMEM / SMEM | 118 / 10 | 126 / 13 |
| VALU / SALU / VOPD | 1080 / 204 / 29 | 1110 / 212 / 27 |

The candidate has a real occupancy/resource cost (VGPR doubles and the
estimated subgroups/SIMD halves), but still wins by more than 2.16x at the
integration sizes. The final assembly contains 16 `v_dot4_i32_iu8`
occurrences. This is intentionally not a WMMA kernel; no `v_wmma_*` emission
is expected or claimed.

## 10. Real row coverage and projected benefit

The physical M=128 rowlist distribution from the routed-MoE authority was:

| `M_e` bucket | expert invocations | routed rows | % routed rows |
|---:|---:|---:|---:|
| 0 | 19,368 | 0 | 0.000% |
| 1–3 | 2,523 | 4,070 | 6.624% |
| 4–7 | 912 | 4,784 | 7.786% |
| 8–15 | 717 | 7,820 | 12.728% |
| 16–31 | 533 | 11,820 | 19.238% |
| 32–63 | 324 | 13,938 | 22.686% |
| 64+ | 199 | 19,008 | 30.938% |

`M_e >= 16` therefore covers **72.861% of routed rows**, despite only about
4.3% of nonzero expert invocations. A simple row-weighted extrapolation using
the approximately 2.30x large-M speedup predicts roughly 41.2% reduction of
the IQ2 component, or about 378 ms of the approximately 919 ms IQ2 stage.
That is explicitly an estimate, not GPU-time authority; decode and scheduling
costs are not uniform per row.

## 11. First integrated hybrid policy

The host selects the candidate only for the exact 47-layer IQ2 gate/up
contract and only for prefill. The threshold environment accepts 8 through
64, defaults to 16 when the opt-in flag is set, and uses tile 32. The normal
unset environment leaves the existing single grouped production dispatch
unchanged. Decode (`M=1`) is never routed to this candidate.

The hybrid adds one candidate and one complementary production dispatch per
expert layer (first-batch profile: 816 versus 769 total MoE dispatches). No
CPU readback or rowlist reconstruction is introduced; both dispatches consume
the same GPU `entries` and `offsets`.

## 12. Numerical and semantic model gate

The microkernel comparison was exact at every tested M/tile point. The exact
N=128 model control and candidate raw-logit JSON files are byte-identical:

```text
sha256 = b4972596b8dc38800da7d04af841b4ff32b59b3c381a33dd158d7f3749d4faaf
```

The byte comparison implies `max_abs=0`, `RMS=0`, and no nonfinite logits;
both exact-N=128 runs selected the same EOG token (`248046`). The separate
greedy `-n8` continuation check on the 136-token tail sanity workload also
matched token-for-token.

The candidate consumes the same router-produced rowlist and routing weights;
it changes only the transient IQ2 gate/up execution. No selector or rowlist
divergence was observed. The greedy `-n8` control and candidate both emitted
the same continuation (`alpha` as the first token and the same eight-token
stream), with no nonfinite output. The model logs show the hybrid activation
only in the candidate and retain the production QSA/GDN/IQ3 paths.

## 13. Coarse GPU-stage A/B

The first physical batch is the required `M=128` batch. Timestamp ranges are
low-perturbation aggregate ranges; the sum is the profiled GPU authority for
this comparison.

| stage | control (ms) | candidate (ms) | delta |
|---|---:|---:|---:|
| profiled total | 6088.70 | 5758.67 | **-5.420%** |
| routed MoE total | 2622.49 | 2289.96 | **-12.680%** |
| IQ2 gate/up | 912.11 | 579.18 | **-36.501%** |
| IQ2 production small-M half | — | 306.02 | diagnostic split |
| IQ2 decode-reuse large-M half | — | 273.16 | diagnostic split |
| IQ3 gate/up | 33.72 | 33.76 | +0.1% |
| IQ4 down | 812.78 | 813.03 | +0.03% |
| shared gate/up | 521.68 | 521.88 | +0.04% |
| QSA Q projection | 309.60 | 309.20 | -0.13% |
| QSA output projection | 148.42 | 148.32 | -0.07% |
| QSA indexed attention | 140.60 | 140.83 | +0.16% |
| GDN/attention aggregate | 2436.60 | 2439.33 | +0.11% |

The target reduction reconciles with the total: `-332.53 ms` in routed MoE
and `-330.03 ms` in the profiled sum. The small QSA/GDN fluctuations are below
the target effect and do not indicate a regression.

## 14. Five-pair full-model A/B

Five interleaved pairs ran with the same model, prompt, seed, temperature, and
production controls. A dedicated prompt was verified by `--dump-tokens` to
contain exactly 128 input tokens (`--prefill-chunk 128`), so this is the
literal N=128 authority workload. The earlier 136-token (M=128 + tail 8)
run remains archived as a tail/fallback sanity check.

| side | prefill tok/s min | p50 | max | mean | SD (sample) | prefill ms mean |
|---|---:|---:|---:|---:|---:|---:|
| control | 19.91 | 19.94 | 20.07 | 19.980 | 0.0742 | 6406.48 |
| candidate | 21.18 | 21.23 | 21.30 | 21.232 | 0.0466 | 6028.66 |

Incremental over current production is **+6.266266% throughput** and
**-5.897433% mean prefill wall time**. All ten runs completed with `rc=0`;
the five candidate logs each report the opt-in hybrid activation. The
dedicated before/after kernel snapshots have no new fault/reset/device-lost/
ENOMEM delta.

## 15. Incremental and cumulative gains

The directly measured previous authority (without this opt-in) remains:

```text
old direct baseline: 6582.190 ms, 19.4464 tok/s, 6410.421 ms GPU
current production:  5834.110 ms, 21.9399 tok/s, 5666.264 ms GPU
direct cumulative:   +12.822521% throughput, -11.608546% GPU
```

The decode-reuse result is **incremental over current production**:
`+6.266266%` throughput on exact N=128. Multiplying the two measured
throughput gains gives an estimated stacked cumulative throughput of
**+19.8923%** versus the old direct baseline; the old and new runs are still
different campaign snapshots, so this is an estimate rather than a direct
same-command rerun.
Combining the old direct GPU ratio with the profiled `-5.420%` target result
would imply an estimated cumulative GPU reduction of about **16.40%**, also
not a replacement for a same-workload direct rerun.

## 16. Memory, load-time, and promotion decision

The candidate adds no persistent weight storage, no decoded model cache, no
repack/load-time work, and no artifact bytes. The only memory change is
transient workgroup LDS, 2048 B -> 4096 B, plus the corresponding register
increase shown by ACO. The decode-free diagnostic's 3,737,600-byte expansion
and 172.796 ms preparation are not part of the candidate and are not resident.

**Promotion decision:** promote the decode-once/reuse-many IQ2 path as a
validated **opt-in hybrid** at threshold 16/tile 32. Keep the existing grouped
`MAXM=32` path as the default until a larger multi-batch authority run is
completed. Do not promote the decode-free representation, and do not promote
or reopen MAXM=64.

## 17. Exactly one next recommendation

Run one separate N=512 multi-batch authority A/B with
`DS4_QWEN_MOE_IQ2_DECODE_REUSE=1` versus unset, preserving all existing wins;
use that result to decide whether the threshold-16 hybrid should become the
normal IQ2 default, without changing the GGUF artifact or revisiting MAXM=64.
