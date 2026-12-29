# HANDOFF-2026-09-08 — Qwen IQ2 productionization and IQ4_NL down analysis

Date: 2026-09-08  
Device: AMD Radeon 780M / RADV GFX1103, Wave32  
Scope: single-node Qwen Vulkan prefill

## 1. Decision

Phase A passed. IQ2_XS decode-once/reuse-many is now the normal prefill path
for the validated `K=2560,N=640`, `M_e >= 16` contract. The old grouped
`MAXM=32` path remains the rollback/debug path:

```text
default:       IQ2 decode-reuse hybrid, threshold 16, tile_m=32
rollback:      DS4_QWEN_MOE_IQ2_DECODE_REUSE=0
threshold A/B: DS4_QWEN_MOE_IQ2_DECODE_REUSE_THRESHOLD=8|16|32|64
```

The default change is in `ds4_vulkan.c`; no model bytes, GGUF layout, or
decode path changed.

The post-Phase-A production baseline for every later comparison is therefore:
`ssm_out WMMA ON + QSA batching ON + IQ3 rows4 ON + IQ2 decode-reuse hybrid
ON (threshold 16) + current IQ4_NL`. The old grouped IQ2 implementation is
not used as the primary baseline after this point.

Phase B was a measurement-only IQ4_NL down campaign. The exact decode-free
ceiling is only `1.116x` at `M_e=128` and `1.079x` at `M_e=16`, below the
`1.15x` hard gate. IQ4 decode-reuse is rejected and was not integrated. The
weighted reduction is only 7.44 ms, so a reduction-fusion experiment cannot
reach the required 2% whole-GPU opportunity.

## 2. Fixed control and validity

All N=512 control/candidate measurements kept the current wins enabled:

- GDN ssm_out INT8-WMMA;
- QSA aligned batching;
- IQ3_XXS rows4;
- IQ4_NL production path;
- all other production paths unchanged.

Control used `DS4_QWEN_MOE_IQ2_DECODE_REUSE=0`. Candidate used threshold 16.
The default smoke runs omitted the variable and selected the candidate path.

Every authority run completed with `rc=0`, Vulkan execution, finite output,
and no CPU fallback. Before/after kernel snapshots are in
`docs/handoffs/artifacts/qwen-moe-iq4-optimization-20260908/`. No new GPUVM
fault, ring timeout, GPU reset, device-lost, or submission-ENOMEM line was
introduced. The N=512 dmesg diff contains unrelated BTRFS checksum warnings,
not GPU faults; they are called out rather than treated as performance
evidence.

## 3. IQ2 N=512 authority

The 512-token prompt was verified by `--dump-tokens` to contain exactly four
physical `M=128` batches. Five interleaved pairs produced:

| side | tok/s samples | mean | sample SD | min | max |
|---|---|---:|---:|---:|---:|
| control | 19.34, 19.35, 19.37, 19.42, 19.38 | 19.372 | 0.031145 | 19.34 | 19.42 |
| candidate | 20.41, 20.38, 20.48, 20.38, 20.39 | 20.408 | 0.042071 | 20.38 | 20.48 |

The candidate gain is **+5.3479% throughput**. Equivalent mean prefill wall
time is 26,429.9 ms versus 25,088.2 ms (`-5.0764%`). The gain exceeds the
3% N=512 promotion threshold.

For reference, the prior exact N=128 five-pair authority was control
`19.980` tok/s versus candidate `21.232` tok/s (`+6.2663%`), with the
low-perturbation profiled GPU sum moving `6,088.70 -> 5,758.67` ms
(`-5.4204%`). Those numbers are the same production authority now enabled by
default; the N=512 result is the required multi-batch validation.

Per-physical-batch analysis was run separately with the deliberate selected-ID
readback diagnostic (not used for timing):

| batch | routed rows | IQ2 rows | experts `M_e>=16` | rows `M_e>=16` | coverage | max `M_e` | mean nonzero `M_e` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 61,440 | 60,160 | 1,104 | 46,699 | 76.007% | 128 | 13.134 |
| 2 | 61,440 | 60,160 | 1,156 | 42,334 | 68.903% | 127 | 10.747 |
| 3 | 61,440 | 60,160 | 1,108 | 40,824 | 66.445% | 128 | 10.023 |
| 4 | 61,440 | 60,160 | 1,093 | 38,861 | 63.250% | 127 | 9.121 |

The table includes the one IQ3 layer (`1,280` rows) in the routed-row total;
the candidate itself applies only to the `60,160` IQ2 rows in each batch.
Coverage changes with context but remains useful in every batch.

The independent low-perturbation GPU profile also emitted one coarse report
per physical batch. These timestamps are supporting evidence rather than the
five-pair throughput authority. `speedup` is control GPU divided by candidate
GPU; percentages are candidate relative to control:

| batch | control GPU ms | candidate GPU ms | speedup | control MoE -> candidate | control IQ2 -> candidate | control down -> candidate |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6,099.356 | 5,726.540 | 1.065x (-6.112%) | 2,617.486 -> 2,234.424 (-14.635%) | 917.404 -> 534.513 (-41.736%) | 808.090 -> 808.195 (+0.013%) |
| 2 | 6,375.023 | 6,028.418 | 1.057x (-5.437%) | 2,624.773 -> 2,280.909 (-13.101%) | 914.803 -> 571.245 (-37.555%) | 818.714 -> 818.955 (+0.029%) |
| 3 | 6,659.256 | 6,318.088 | 1.054x (-5.123%) | 2,628.654 -> 2,298.947 (-12.543%) | 913.577 -> 584.677 (-36.001%) | 822.910 -> 823.256 (+0.042%) |
| 4 | 6,919.254 | 6,606.808 | 1.047x (-4.516%) | 2,633.336 -> 2,321.624 (-11.837%) | 911.695 -> 600.878 (-34.092%) | 830.052 -> 829.698 (-0.043%) |

The falling IQ2 reduction tracks the falling large-expert coverage; IQ4 down
is unchanged within coarse timestamp noise. This supports the hybrid's
multi-batch usefulness and isolates the remaining campaign target.

## 4. IQ2 correctness and default authority

N=512 control and candidate raw-logit JSON files are byte-identical:

```text
SHA-256 11102082e2ac57f3980ce3ff31bec6a5853f4f765539a7e0cfaaf6d2eed4d93f
```

Both runs had the same argmax and the same eight-token greedy continuation
(`alpha beta gamma delta alpha beta gamma delta`). There were no nonfinite
values or state/cache errors. The exact N=128 authority remains byte-identical
as recorded in the previous handoff (`+6.2663%` over the current grouped IQ2
control); the default N=128 and N=512 smoke logs both print
`production prefill default` and select threshold 16.

The direct N=512 result is the new multi-batch authority. The historical
N=128 no-ssm/no-QSA baseline (`19.4464` tok/s) is retained only for a
cross-campaign estimate; it is not mixed with the N=512 A/B as a direct
comparison. The exact N=128 stacked result (`21.232` versus `19.4464` tok/s)
was approximately `+9.182%` historically.

## 5. IQ4_NL down decomposition

The low-perturbation N=128 profile used the current default IQ2 path and
coarse GPU timestamps. It reported 48 routed layers and reconciled the outer
down range as follows:

| range | calls | GPU ms | % coarse GPU sum |
|---|---:|---:|---:|
| routed MoE total | 48 | 2,233.752 | 39.13% |
| IQ4 down outer | 48 | 808.549 | 14.16% |
| IQ4 grouped producer + per-slot materialization | 48 | 801.099 | 14.03% |
| weighted token reduction | 48 | 7.444 | 0.13% |

The producer timestamp includes the IQ4 dot body and its writes to
`down_slots` and `partials`; the reduction timestamp covers routing-weight
application and token-major accumulation. This makes the bottleneck a
current-format IQ4 producer (decode/bandwidth/indirect row geometry), not the
final reduction.

### Intermediate traffic at `M=128`, top-10

- routed slots: `128 * 10 = 1,280`;
- IQ4 down geometry: `[M_e,640] x [640,2560]`, weight IQ4_NL, activation Q8_0;
- each Q8_0 intermediate block is 34 bytes (`2-byte d + 32 qs`), so the
  `mid_q8` input for the 1,280 slots is `1,280 * 20 * 34 = 870,400` bytes;
- `down_slots` writes `1,280 * 2,560 * 4 = 13,107,200` bytes (12.50 MiB);
- the grouped producer also writes the compatibility/diagnostic `partials`
  buffer: another 13,107,200 bytes;
- reduction reads the 13,107,200-byte `down_slots`, 5,120 bytes of routing
  weights, and 5,120 bytes of `entry_of`, then writes the token-major output
  (`128 * 2,560 * 4 = 1,310,720` bytes, 1.25 MiB).

The measured 7.444 ms reduction is far too small for a 2% whole-GPU target;
removing it entirely would recover only about 0.13% of the coarse sum.

## 6. Current IQ4 arithmetic contract

Each IQ4_NL weight block is 18 bytes: FP16 `d` followed by 16 bytes carrying
32 four-bit codebook indices. The exact signed codebook is:

```text
{-127, -104, -83, -65, -49, -35, -22, -10,
    1,   13,  25,  38,  53,  69,  89, 113}
```

Each Q8_0 activation block is 34 bytes: FP16 `d` and 32 signed int8 values.
The production grouped shader forms packed four-value dot operands,
`dotPacked4x8EXT`, performs the Wave32 clustered reduction, and accumulates
in FP32 in ascending K-block order. The block contribution is exactly
`float16(weight_d) * float16(activation_d) * float(block_integer_dot)`.
No alternate scale, requantization, FP16 materialization, or changed
reduction order is introduced by the diagnostic.

## 7. Current IQ4 final RADV/ACO

The real grouped IQ4 producer capture reports:

| resource | grouped producer |
|---|---:|
| subgroup | Wave32 |
| SGPR / VGPR | 108 / 64 |
| LDS | 1,024 B |
| scratch / spills | 0 / 0 |
| estimated subgroups per SIMD | 16 |
| code size | 1,768 B |
| instructions | 341 |
| VMEM / SMEM | 15 / 10 |
| VALU / SALU / VOPD | 117 / 85 / 3 |

The reduction shader is also Wave32, SGPR/VGPR 108/64, LDS 0, no spills,
538 instructions, 5 VMEM, 27 SMEM, 98 VALU, 265 SALU. The capture contains
no `v_wmma_*`; this campaign did not assume WMMA.

## 8. IQ4 decode-free upper bound

`vk_qwen_moe_grouped_iq4_nl_predecoded.comp` is diagnostic-only. The host
expands each exact nibble into its codebook int8 value before timing; the
timed shader keeps the same expert-major grouped geometry, Q8_0 activation,
FP32 epilogue, and output writes. It is not a persistent cache and does not
change the GGUF artifact.

| quantity | value |
|---|---:|
| raw IQ4 bytes (`640 -> 2560`) | 921,600 B |
| decoded temporary bytes | 1,740,800 B |
| expansion | 1.889x |
| host preparation | 1.079 ms |

Five warmups and 51 clean GPU timestamp samples were used at each exact
`M_e`. All points were exact (`max_abs=0`, `RMS=0`, `nonfinite=0`):

| `M_e` | production p50 (ms) | decode-free p50 (ms) | speedup |
|---:|---:|---:|---:|
| 1 | 0.027853 | 0.034465 | 0.808x |
| 2 | 0.042320 | 0.045246 | 0.935x |
| 4 | 0.070734 | 0.070053 | 1.010x |
| 8 | 0.126641 | 0.120589 | 1.050x |
| 16 | 0.238694 | 0.221140 | 1.079x |
| 32 | 0.462038 | 0.420840 | 1.098x |
| 64 | 0.918826 | 0.826370 | 1.112x |
| 128 | 1.835688 | 1.644805 | 1.116x |

The useful-size ceiling is `<=1.15x` for every `M_e >= 16`. Per the hard
gate, no LDS decode-once/reuse-many IQ4 kernel was engineered, no threshold
sweep was justified, and no model integration or N=128/N=512 IQ4 A/B was
run.

The diagnostic predecoded capture used Wave32, SGPR/VGPR 108/64, LDS 1,024 B,
no spills, 16 subgroups/SIMD, 328 instructions, 1,704 B code, 13 VMEM,
10 SMEM, 116 VALU, 82 SALU, and 4 VOPD. Its modest instruction reduction
does not produce a useful GPU win, even with preparation and memory excluded.

The Amdahl ceiling is also below the integration gate: applying the optimistic
`1.116x` producer result to the measured 801.099 ms producer would recover only
about 83 ms, or roughly 1.46% of the 5,708.655 ms coarse GPU sum. Real routed
row-size weighting can only reduce that estimate; therefore no projected
coverage reaches the required >=2% whole-GPU opportunity.

## 9. Promotion/rejection

- **IQ2 decode-reuse:** promoted to the default prefill path after exact
  N=128 and N=512 correctness, +5.3479% N=512 throughput, stable coverage,
  and fault-free authority runs. Old grouped IQ2 remains rollback-only.
- **IQ4 decode-reuse:** rejected at the diagnostic ceiling. It fails the
  `>1.15x` useful-size gate before model integration. No quality trade or
  artifact change was accepted.
- **Selected IQ4 family:** current-format decode-removal was the only family
  selected for an upper-bound probe. It was rejected before any production
  kernel, threshold, or model path was created.
- **IQ4 fused reduction:** not selected; the measured reduction is only
  7.444 ms (0.13%), so it cannot meet the projected >=2% whole-GPU gate.

## 10. Files and evidence

Implementation and diagnostic files are:

- `ds4_vulkan.c` — IQ2 default/rollback policy and IQ4 stage ranges;
- `ds4.c` — per-physical-batch MoE coverage diagnostic and delayed timestamp
  report after the required readback;
- `vulkan/shaders/vk_qwen_moe_grouped_iq4_nl_predecoded.comp` and generated
  SPIR-V — benchmark-only decode-free ceiling;
- `tests/test_qwen_vk_microbench.c` — exact IQ4 upper-bound harness.

Logs, dmesg snapshots, logits, and ACO captures are under
`docs/handoffs/artifacts/qwen-moe-iq4-optimization-20260908/`.

## 11. Exactly one next recommendation

Run one isolated hardware-specific IQ4_NL execution-layout experiment (a
prepacked/tile-major artifact representation) against the current 18-byte
GGUF path; do not begin another IQ4 decode-reuse or reduction-fusion variant
until that layout comparison establishes a meaningful exact-shape ceiling.
