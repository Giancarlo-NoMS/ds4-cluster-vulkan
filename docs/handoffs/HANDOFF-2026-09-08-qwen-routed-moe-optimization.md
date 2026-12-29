# HANDOFF — Qwen routed-MoE dominant-stage analysis and first target

Date: 2026-09-08  
Scope: single-node Qwen Vulkan prefill, physical batch `M=128`.  
Device path: RADV Vulkan on the GFX1103-class Radeon 780M; Wave32 kernels.

## Executive result

The new direct measurement replaces the previous compounded estimate. On the
same build and workload, the current production authority (GDN `ssm_out`
INT8-WMMA on and aligned QSA batching on) is `9.405%` faster in prefill than
the old flags-off baseline, `10.381%` higher in host throughput, and `9.403%`
lower in total GPU time.

Routed MoE is confirmed as the dominant stage: `2766.941 ms`, `47.64%` of
the current `5807.565 ms` GPU total. The decomposition is not a single
uniform matrix. It is 47 IQ2_XS gate/up layers, one IQ3_XXS gate/up layer,
IQ4_NL down on all 48 layers, an F32 router, irregular expert rowlists, and a
separate shared expert.

Exactly one optimization family was selected: route the one IQ3_XXS gate/up
layer through the existing selected-rows4 Wave32 integer-dot kernel instead of
the rowlist pair shader. The opt-in flag is
`DS4_QWEN_EXPERIMENTAL_MOE_IQ3_ROWS4=1`. It preserves the current rowlist
gather for the IQ4 down consumer and changes no quantization format or model
artifact. The exact real-shape five-pair stage A/B is `177.400 -> 33.773 ms`
(`5.253x`), and the full-model result is an incremental `+2.372%` prefill
throughput over the current production authority. The path is promoted as
experimental opt-in, not as the default.

All performance runs below retained the existing wins:

```text
DS4_QWEN_EXPERIMENTAL_INT8_WMMA_GDN_SSM_OUT=1
QSA batching default ON
Q5_K WMMA, QKV WMMA, GDN-control WMMA: OFF
```

## 1. Validity and artifacts

Every authority run completed the requested `N=128` Vulkan workload with
`rc=0`. The logs show the Vulkan GPU-only executor and no CPU fallback. The
before/after kernel-log snapshots were checked for GPUVM/page faults, ring
timeouts, GPU reset, device loss, and submission `ENOMEM`; the severe-signature
delta was zero for every baseline, analysis, A/B, greedy, and ISA capture run.
No run had NaN or nonfinite output.

The complete evidence is under:

```text
docs/handoffs/artifacts/qwen-routed-moe-optimization-20260908/
  baseline/       five old/current production pairs and dmesg snapshots
  analysis/       low-perturbation MoE shape/row distribution run
  rowlist-marker/ one control/candidate rowlist-range decomposition pair
  exact-ab5/      five interleaved control/candidate pairs
  greedy/         control/candidate continuation and dmesg snapshots
  isa-candidate/ final RADV/ACO capture
```

The final build was recompiled with `make -j2 vulkan` (`rc=0`).

## 2. Direct cumulative baseline authority

The old side disabled both prior wins:
`DS4_QWEN_EXPERIMENTAL_INT8_WMMA_GDN_SSM_OUT=0` and
`DS4_QWEN_QSA_BATCHED=0`. The current side used the normal production
configuration. Five runs of each side were interleaved on the same build,
prompt, seed, model, context, and `N=128` workload.

| side | prefill min / p50 / max (ms) | mean ± sample sd (ms) | mean tok/s | GPU min / p50 / max (ms) | GPU mean ± sd (ms) |
|---|---:|---:|---:|---:|---:|
| old, both wins off | 6578.840 / 6581.720 / 6586.130 | 6582.190 ± 2.748 | 19.4464 | 6404.748 / 6411.003 / 6412.912 | 6410.421 ± 3.319 |
| current production | 5950.710 / 5963.280 / 5975.610 | 5963.136 ± 8.957 | 21.4652 | 5804.907 / 5806.638 / 5811.018 | 5807.617 ± 2.507 |

Direct measured cumulative gain of current production versus the old baseline:

- prefill: `-9.404985%` (`+10.381350%` throughput);
- total GPU: `-9.403489%`.

This is the direct authority for the cumulative baseline; the earlier
`~+7.69%` compounded estimate is not used.

## 3. Routed-MoE decomposition

The exact-ab5 control mean is the low-perturbation GPU authority. The outer
`batch_moe` range includes routed experts and the shared expert. The inner
ranges reconcile to it within timestamp rounding.

| phase | calls | GPU ms | % total GPU | % `batch_moe` | geometry / contract | current Vulkan path |
|---|---:|---:|---:|---:|---|---|
| router + select | 48 | 282.421 | 4.863% | 10.207% | `M=128,K=2560 -> N=512`, F32; top-10 | F32 matmul + `vk_qwen_router_select_parallel` |
| input quantization | 48 | 1.142 | 0.020% | 0.041% | `128x2560` F32 -> Q8_K | Q8_K quantizer |
| rowlist / expert-index preparation | 48 | 0.368 | 0.006% | 0.013% | two gather passes over `[128,10]` selected IDs | `vk_qwen_moe_gather_rowlist` |
| routed gate/up, all | 48 | 1094.517 | 18.846% | 39.557% | per expert `K=2560,N=640`, variable `M_e`; Q8_K -> F32 | rowlist consumers |
| gate/up IQ2_XS | 47 | 917.113 | 15.792% | 33.145% | 60,160 routed rows; Q8_K activation | `vk_qwen_moe_grouped_iq2_xs` |
| gate/up IQ3_XXS | 1 | 177.400 | 3.055% | 6.411% | 1,280 routed rows; Q8_K activation | `vk_qwen_moe_pair_iq3_xxs_rowlist` |
| SwiGLU | 48 | 4.509 | 0.078% | 0.163% | `61,440*640` elementwise F32 | `ds4_gpu_swiglu_tensor` |
| mid quantization | 48 | 2.071 | 0.036% | 0.075% | F32 -> Q8_0, `K=640` | Q8_0 quantizer |
| routed down IQ4_NL | 48 | 814.140 | 14.019% | 29.424% | per expert `K=640,N=2560`, variable `M_e`; Q8_0 -> F32 | grouped IQ4_NL + weighted reduction |
| shared expert, total | 48 | 568.125 | 9.782% | 20.533% | dense shared path, `M=128`, shared FF dimension from model config | `batch_moe_shared_*` |
| **routed-MoE outer total** | **48** | **2766.941** | **47.644%** | **100%** | routed + shared + quant/SwiGLU | `batch_moe` |

The rowlist number comes from a separate low-perturbation decomposition pair
(`rowlist-marker/`), where one aggregate marker surrounds the two
`vk_qwen_moe_gather_rowlist` dispatches. It is nested inside the gate/up range,
so it must not be added to the table totals. The five-pair exact-ab5 GPU totals
are the performance authority and were run with the same computation before
this diagnostic marker was added. The buffers and layout are explicit:
`entries[token,slot] = {token, slot, expert}`, expert-major offsets, and
absolute per-expert bases. The grouped down path also performs its per-slot
output and final weighted reduction within `batch_moe_down`;
`batch_moe_reduce` is not separately emitted when the rowlist down consumer
returns successfully.

The shared expert is reported separately because it is not routed expert work:
`543.214 ms` gate/up, `21.473 ms` down, `2.649 ms` combine, `0.473 ms` router,
and `0.230 ms` mid reconstruction.

## 4. Quant-format GPU-time breakdown

| format / operation | layers | routed rows or slots | mean rows/expert (including zero) | GPU ms | % routed-MoE | % total GPU | bytes per weight row |
|---|---:|---:|---:|---:|---:|---:|---:|
| IQ2_XS gate/up | 47 | 60,160 | 2.500 | 917.113 | 33.145% | 15.792% | `10*74 = 740 B` |
| IQ3_XXS gate/up | 1 | 1,280 | 2.500 | 177.400 | 6.411% | 3.055% | `10*98 = 980 B` |
| IQ4_NL down | 48 | 61,440 slots | 2.500 | 814.140 | 29.424% | 14.019% | `20*18 = 360 B` |

The static row sizes follow the GGUF structs in `ds4.c`: IQ2_XS has 256
values/74 B, IQ3_XXS 256 values/98 B, IQ4_NL 32 values/18 B. A Q8_K input
row is ten 292-B blocks (`2,920 B`); a Q8_0 mid row is twenty 34-B blocks
(`680 B`). These are format sizes, not a claim that every byte is fetched
once; the GPU time is the authority.
No hardware byte counter was enabled in this low-perturbation profile, so
aggregate bytes touched are not claimed; the table reports the exact static
per-row representation sizes instead.

The overall mean is `61,440 / 24,576 = 2.5` rows per expert invocation
(including the 78.809% zero-row invocations); among nonzero invocations it is
`11.797` rows.

## 5. Rows-per-expert distribution

The analysis run read the selected IDs once per routed layer solely to classify
the distribution. It found 48 layers, 512 experts, top-10, hence 24,576
expert invocations and 61,440 routed rows. The important result is row mass,
not expert count: rows belonging to experts with `M_e >= 16` are `72.861%` of
all routed rows even though only `4.297%` of expert invocations are in those
buckets.

| rows/expert bucket | expert invocations | invocation % | routed rows | row % | direct GPU-ms attribution | row-proportional estimate: gate/up / down (ms) |
|---|---:|---:|---:|---:|---|---:|
| 0 | 19,368 | 78.809% | 0 | 0.000% | not separable in grouped dispatch | 0.000 / 0.000 |
| 1–3 | 2,523 | 10.266% | 4,070 | 6.624% | not separable | 72.505 / 53.931 |
| 4–7 | 912 | 3.711% | 4,784 | 7.786% | not separable | 85.224 / 63.393 |
| 8–15 | 717 | 2.917% | 7,820 | 12.728% | not separable | 139.309 / 103.623 |
| 16–31 | 533 | 2.169% | 11,820 | 19.238% | not separable | 210.566 / 156.627 |
| 32–63 | 324 | 1.318% | 13,938 | 22.686% | not separable | 248.297 / 184.692 |
| 64+ | 199 | 0.810% | 19,008 | 30.938% | not separable | 338.616 / 251.875 |

The estimates in the last column simply multiply the aggregate gate/up
(`1094.517 ms`) and down (`814.140 ms`) ranges by row share. They are not
performance evidence: grouped kernels have fixed per-expert overhead, so the
bucket GPU time cannot be recovered from the current aggregate timestamps
without changing the command stream. No claim that “most experts are small”
is made from invocation count alone.

## 6. Exact routed geometry and memory access

The model has `n_embd=2560`, `n_expert=512`, `n_expert_used=10`,
`n_expert_ff=640`, and 48 routed layers.

| operation | weight | activation | effective shape | input/output layout | reuse / irregularity |
|---|---|---|---|---|---|
| router | F32 | F32 | `[128,2560] x [2560,512]` | token-major dense logits, then selected/weights | regular dense matmul |
| gate/up | IQ2_XS (47 layers) or IQ3_XXS (1) | Q8_K | each expert `[M_e,2560] x [2560,640]` | indirect token rows via rowlist; output token-slot-major F32 | same expert weights reused across its `M_e` rows; rows are not contiguous globally |
| SwiGLU | none | F32 | `61,440*640` | token-slot-major | fully regular once gate/up completes |
| down | IQ4_NL | Q8_0 | each expert `[M_e,640] x [640,2560]` | rowlist input; per-slot partials then token-major weighted reduction | expert outputs are scattered/reduced |
| shared expert | Q5_K/Q6_K gate/up, Q8_0 down | F32 then reconstructed Q8_0 | `[128,2560]` against model shared FF width | dense token-major | one shared matrix per layer |

No routed operation is equivalent to one dense `M=128` GEMM: the expert
dimension is indirect and `M_e` varies per expert. The large-row coverage
does make a future hybrid scheduler plausible, but the selected target in this
campaign is the measured IQ3 kernel mismatch, not a speculative padding path.

## 7. Current kernel and ACO analysis

The default route is the F2 grouped rowlist path. IQ2 gate/up uses one
workgroup per expert with four output rows and stages/reuses weights; IQ4 down
uses the corresponding grouped consumer and weighted reduction. IQ3 was left
on the older pair consumer because its rowlist shader processes one output row
and one entry per workgroup.

The final capture is in `isa-candidate/`; all listed pipelines report
`subgroupSize=32` (Wave32), with no WMMA involved:

| pipeline | SGPR / VGPR | spills | LDS | scratch | subgroups/SIMD | code | instructions | VMEM / SMEM | VALU / SALU / VOPD | observed ISA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| candidate `vk_matvec_iq3_xxs_q8_k_selected_rows4` | 108 / 80 | 0 / 0 | 3072 B | 0 | 11 | 6208 B | 1012 | 43 / 11 | 592 / 97 / 5 | 8 `v_dot4_i32_iu8`, 32 `v_perm_b32` |
| production `vk_qwen_moe_pair_iq3_xxs_rowlist` | 108 / 64 | 167 / 0 | 0 B | 0 | 16 | 17140 B | 3437 | 18 / 43 | 1189 / 1496 / 17 | 16 `v_permlanex16_b32`, no dot4 |
| production IQ2 grouped | 108 / 64 | 0 / 0 | 2048 B | 0 | 16 | 11572 B | 1987 | 118 / 10 | 1080 / 204 / 29 | IQ2 grouped decode |
| production IQ4 grouped | 108 / 64 | 0 / 0 | 1024 B | 0 | 16 | 1768 B | 341 | 15 / 10 | 117 / 85 / 3 | IQ4 grouped decode |

The candidate is faster for a concrete ISA reason: it uses the existing
integer dot4 path and shared Q8_K activation staging, whereas the IQ3 pair
shader has 1,496 SALU instructions, 167 SGPR spills, and no dot4 instruction.
This is a current-format kernel/scheduling win, not a WMMA claim. No
`v_wmma_*` is expected or emitted.

## 8. Quant-decode cost and bottleneck classification

The IQ formats are not bandwidth-only operands on this GPU:

- IQ3_XXS reconstructs eight 32-value segments from 3-bit grid indices,
  sign codes, and odd integer scales; the old pair shader performs scalar
  signed products and subgroup reductions per row/entry. Its ACO profile is
  control/SALU and spill dominated.
- IQ2_XS uses lookup-grid/sign extraction and scale pairs in the grouped
  kernel. Its 1,987-instruction shader has 118 VMEM and 1,080 VALU
  instructions, so decode and weight traffic are both material.
- IQ4_NL uses 18-B/32-value blocks and a small lookup table. The grouped
  shader is compact (341 instructions), making its 814-ms cost more consistent
  with repeated indirect row geometry and memory traffic than compiler control
  explosion.

Thus the first bottleneck classification is **C/D** for the selected IQ3
path: quant decode plus irregular row geometry and poor instruction shape,
not a missing WMMA opportunity. The remaining dominant IQ2/IQ4 work is not
reclassified from one IQ3 result.

## 9. Target ranking

The ranking uses measured GPU time, attainable speedup indicated by the ACO,
regularity, and semantic risk. “Theoretical gain” is an opportunity bound,
not a claim of achieved speedup.

| candidate | GPU ms | % total | Amdahl gain at 2x | expected speedup | risk / memory / artifact | decision |
|---|---:|---:|---:|---|---|---|
| IQ2_XS grouped gate/up | 917.113 | 15.792% | 7.896% | unknown; likely decode/layout work | medium; no artifact change if kernel-only | ranked follow-up, not selected |
| IQ4_NL grouped down/reduce | 814.140 | 14.019% | 7.009% | unknown | medium/high due scatter/reduction | not selected |
| shared gate/up | 543.214 | 9.354% | 4.677% | unknown | separate dense Q5/Q6 contract | not selected |
| router/select | 282.421 | 4.863% | 2.432% | modest | regular F32 but below preferred stage size | not selected |
| **IQ3_XXS gate/up rows4** | **177.400** | **3.055%** | **1.527%** | **5.253x measured** | low: existing exact arithmetic/kernel, no format change | **selected** |

The selected stage is below the preferred `>=5%` total-stage heuristic, but it
had an already available exact arithmetic path whose production consumer was
measurably dominated by the pair shader. It therefore cleared the hard
microbench gate with very low implementation risk and produced a real
whole-model gain. No larger target was integrated speculatively.

The table's Amdahl column is the simple `stage_share / 2` gain bound for a
2x stage speedup; the measured IQ3 result is stronger than that bound because
the observed speedup was `5.253x`.

## 10. Selected target and implementation

The candidate changes exactly one family: IQ3_XXS routed gate/up. In
`ds4_vk_qwen_moe_gate_up_rowlist`, the experimental flag still performs both
rowlist gather passes (needed by the IQ4 down path), then returns a distinct
mode so gate and up dispatch through the existing
`ds4_gpu_matmul_iq3_xxs_q8_k_selected_bases_tensor` selected-rows4 Wave32
kernel. IQ2 gate/up, IQ4 down, router, shared expert, SwiGLU, and reduction
remain the production path.

The mathematical contract is unchanged. IQ3 blocks contain FP16 `d` and 96
packed bytes; each 32-value group reconstructs grid values/signs and odd
scale `2*s+1`, then computes the integer dot against Q8_K signed bytes. The
candidate uses `dotPacked4x8EXT`, clustered 8-lane reduction, and the same
`0.25 * f16(d) * x.d` epilogue as the production/reference implementation.
No FP16 activation materialization, weight repack, GGUF edit, or format change
was introduced.

The flag is opt-in and prefill-only in practice; decode remains on its normal
production dispatch. A one-time log line confirms activation:
`Qwen MoE IQ3_XXS gate/up rows4 path active (experimental; IQ4 down remains
grouped)`.

## 11. Exact real-shape microbench gate

An isolated synthetic GEMM would not preserve the rowlist/scatter contract, so
the gate uses the real one-IQ3-layer range in the full `M=128` routed graph.
It is five clean interleaved control/candidate repetitions; the stage marker
contains the actual IQ3 layer and no readback.

| side | IQ3 gate/up GPU ms (five runs) | mean ± sd | speedup / reduction |
|---|---|---:|---:|
| production pair rowlist | 177.448, 177.421, 177.416, 177.281, 177.436 | 177.400 ± 0.068 | — |
| candidate selected rows4 | 33.765, 33.805, 33.757, 33.766, 33.773 | 33.773 ± 0.019 | **5.253x / -80.962%** |

The candidate is well above the mandatory `1.10x` gate and is not slower. No
model integration was attempted for any losing microkernel; this is the only
candidate family integrated in this campaign.

## 12. Numerical and semantic gate

The candidate and control use the same selected IDs, routing weights, rowlist
gather, SwiGLU, IQ4 down, and weighted reduction. The changed IQ3 operation
uses the already existing selected-rows4 production arithmetic.

The branch is after router/select: it does not write `selected` or `weights`,
and the analysis readback reported `invalid=0` for all 61,440 IDs. Thus
selector identity is structural here; the candidate changes only the gate/up
consumer of those IDs.

For the five A/B pairs:

- candidate repetitions were mutually bit-identical: `max_abs=0`, `RMS=0`,
  zero nonfinite values, argmax `8029` for every run;
- candidate run 1 versus control run 1 was bit-identical (`max_abs=0`,
  `RMS=0`); runs 3 and 4 were also exact;
- control runs 2 and 5 exhibit the same pre-existing current-path
  nondeterministic F32 drift seen in the baseline (candidate-vs-control
  `max_abs=1.5767` / `0.7229`, argmax still `8029`), rather than a
  candidate-only drift. No NaN/nonfinite value appeared;
- the greedy continuation harness (`-n 8`, temperature 0, seed 42) produced
  the identical eight-token sequence (`8029`, text `" alpha"`) for control and
  candidate, with clean dmesg snapshots.

The final-logit comparison therefore passes the target semantic gate against
the stable reference and preserves trajectory/argmax. The existing control
run-to-run F32 variability is recorded rather than hidden; this campaign did
not redesign unrelated nondeterminism.

## 13. Five-pair full-model A/B

The control is current production (ssm_out WMMA on, QSA batching on); the
candidate adds only `DS4_QWEN_EXPERIMENTAL_MOE_IQ3_ROWS4=1`.

| pair | control prefill ms | candidate prefill ms | control GPU ms | candidate GPU ms |
|---:|---:|---:|---:|---:|
| 1 | 5952.19 | 5810.30 | 5800.522 | 5666.515 |
| 2 | 5976.53 | 5833.37 | 5812.148 | 5667.119 |
| 3 | 5969.63 | 5848.98 | 5807.370 | 5664.814 |
| 4 | 5981.73 | 5839.83 | 5807.698 | 5668.242 |
| 5 | 5982.36 | 5838.07 | 5810.088 | 5664.630 |

| side | prefill min / p50 / max (ms) | mean ± sd (ms) | mean tok/s | GPU min / p50 / max (ms) | GPU mean ± sd (ms) |
|---|---:|---:|---:|---:|---:|
| control | 5952.19 / 5976.53 / 5982.36 | 5972.488 ± 12.444 | 21.4316 | 5800.522 / 5807.698 / 5812.148 | 5807.565 ± 4.388 |
| candidate | 5810.30 / 5838.07 / 5848.98 | 5834.110 ± 14.465 | 21.9399 | 5664.630 / 5666.515 / 5668.242 | 5666.264 ± 1.539 |

Incremental candidate gain over the current production authority:

- prefill: `-2.316924%`, or `+2.371879%` mean throughput;
- total GPU: `-2.433054%`;
- versus the newly measured old baseline, candidate cumulative prefill is
  `-11.365214%` (`+12.822521%` throughput) and cumulative GPU is
  `-11.608546%`;
- routed-MoE outer: `2766.941 -> 2623.836 ms`, `-5.171964%`;
- gate/up total: `1094.517 -> 950.747 ms`, `-13.1355%`;
- IQ3 gate/up: `177.400 -> 33.773 ms`, `-80.9622%`;
- IQ2 gate/up: `917.113 -> 916.969 ms` (`+0.016%`, noise);
- IQ4 down: `814.140 -> 814.528 ms` (`+0.048%`, noise);
- router: `282.421 -> 282.566 ms` (`+0.051%`, noise);
- shared expert: `568.125 -> 568.238 ms` (`+0.020%`, noise).

Amdahl consistency is good: IQ3 itself removes `143.627 ms`, the aggregate
gate/up range removes `143.771 ms`, and the total GPU range removes
`141.301 ms`; the small difference is ordinary overlap/timestamp noise, not
an unaccounted second optimization.

The candidate adds one host dispatch and one barrier in the profile
(`8469/8061 -> 8470/8062`), so the win is GPU execution work, not a dispatch
count artifact.

## 14. GPU regression controls

The existing wins remain intact in the same A/B:

| stage | control mean (ms) | candidate mean (ms) | delta |
|---|---:|---:|---:|
| GDN `ssm_out` total | 306.752 | 306.823 | +0.023% |
| GDN `ssm_out` INT8-WMMA body | 304.229 | 304.294 | +0.021% |
| QSA total | 759.440 | 758.829 | -0.080% (noise) |
| routed MoE | 2766.941 | 2623.836 | **-5.172%** |
| total GPU | 5807.565 | 5666.264 | **-2.433%** |

The exact QSA subranges and all GDN controls are present in each profile; no
regression outside the selected IQ3 range exceeds ordinary run noise. The
ssm_out control is especially stable, so its prior `+4.595%` model win is
preserved in both sides.

## 15. Memory, load-time, and artifact cost

This optimization reuses an existing shader and existing selected-row/
rowlist scratch. It adds:

- no GGUF change and no quant-format change;
- no persistent weight repack or model-load conversion;
- no new resident weight cache or per-layer persistent allocation;
- no timed prefill preparation cost.

The existing session still reports the ssm_out WMMA cache (36 matrices,
`577.97 MiB`) and its normal load-time repack. The IQ3 experiment adds only
the already compiled pipeline selection and one experimental dispatch choice;
added resident model memory is `0 B` within allocator accounting.

## 16. Artifact/layout implications

The measured IQ3 result is a runtime execution-format/kernel issue, not a
quality trade: the GGUF bytes are consumed unchanged and the exact integer
contract is retained. Therefore no tensor reconstruction error, perplexity,
or NLL quality cost is introduced by this candidate, and no artifact promotion
is needed.

The larger IQ2 (`15.792%` total) and IQ4 (`14.019%` total) ranges still justify
future hardware-specific layout experiments. Their rowlist geometry and
decode behavior must be measured independently; this IQ3 result must not be
extrapolated to them.

## 17. Promotion decision

**PROMOTE as experimental opt-in only.** The candidate:

- passes the exact real-shape hard stop by a wide margin;
- preserves the selected-row arithmetic and has exact stable-reference logits;
- keeps argmax and greedy continuation unchanged;
- has no GPU fault, reset, device-loss, CPU fallback, NaN, or nonfinite delta;
- produces a reproducible `+2.372%` incremental full-model prefill gain;
- leaves the ssm_out WMMA and QSA batching wins intact;
- has no model-artifact or resident-memory cost.

It is not made default because it covers only one IQ3 layer and the control
has documented run-to-run F32 variability. The flag remains the rollback and
debugging boundary:

```text
DS4_QWEN_EXPERIMENTAL_MOE_IQ3_ROWS4=1   # candidate
unset or 0                              # current production IQ3 pair path
```

## 18. Exactly one next recommendation

Target the **IQ2_XS grouped gate/up path** next with an exact real-shape
kernel/layout microbench (no model integration unless it exceeds `1.10x` and
passes the same semantic gate).
