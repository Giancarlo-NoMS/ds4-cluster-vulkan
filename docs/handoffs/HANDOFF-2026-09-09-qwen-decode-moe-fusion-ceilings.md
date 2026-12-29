# HANDOFF — Qwen M=1 routed-MoE graph ceiling, multi-wave, and fusion

Date: 2026-09-09  
Scope: single-node Qwen Vulkan steady-state decode (`M=1`).

## Executive result

This campaign is **NO-GO for routed-MoE integration**.  The three independent
opportunities were measured without changing the production rows4 arithmetic:

| opportunity | result | decision |
|---|---:|---|
| graph/materialization ceiling | only about `0.70 ms/token` of measured cheap GPU work, below `1%` of the roughly `100–107 ms/token` decode | reject a large persistent scheduler for this evidence |
| IQ2 rows4 multi-wave | rows8 `1.006x`, rows16 `1.022x` (candidate/current) | reject |
| IQ4 rows4 multi-wave | rows8 `1.074x`, rows16 `1.084x` | reject |
| IQ2 gate+up+SwiGLU fusion | previous exact-shape fused `20.76 ms` versus split `15.85 ms` | reject |

All multi-wave diagnostic microbenchmarks returned `rc=0`, were finite and
bit-exact at the kernel output witness, and had no before/after kernel-log
delta.  The previously measured fused path also passed its isolated semantic
witness (with the small documented FP32 reassociation error), but lost its
exact-shape performance gate.  No model path was integrated, so there is no
new decode A/B or trajectory promotion to report.  The existing M=1 rows4
paths remain the production authority; prefill remains frozen.

Exactly one next recommendation is given in §14: close this routed-MoE M=1
branch and profile the GDN M=1 architecture.

All campaign artifacts are in
[`artifacts/qwen-decode-moe-fusion-ceilings-20260909`](artifacts/qwen-decode-moe-fusion-ceilings-20260909).

## 1. Production control and validity

The control retained every previously promoted path:

- GDN ssm_out INT8-WMMA;
- GDN recurrence col4;
- QSA aligned frontend and compact selected-K/V decode path;
- routed IQ3 rows4;
- routed IQ2 decode-reuse (prefill selector only);
- routed IQ4 transient INT8-WMMA (prefill selector only);
- shared Q5 batch decode-reuse;
- F32 router rows4.

The fresh profile command used a completed context-2048 prefill, excluded the
first generated token, and collected steady generation samples.  Its compact
CSV is [`baseline-ctx2048.csv`](artifacts/qwen-decode-moe-fusion-ceilings-20260909/baseline-ctx2048.csv):

| context | generation samples | steady tok/s | ms/token |
|---:|---:|---:|---:|
| 2048 | 32 | 9.67 | 103.4 |

The clean cross-frontier authority carried from the previous campaign remains
the multi-context control (31 steady tokens, first token excluded):

| context | tok/s | ms/token |
|---:|---:|---:|
| 128 | 10.35 | 96.62 |
| 512 | 11.38 | 87.87 |
| 2048 | 9.75 | 102.56 |
| 8192 | 9.76 | 102.46 |

The two-token marker run was used only for decomposition, not throughput
authority.  `make vulkan -j2` and the final
`make tests/test_qwen_vk_microbench -j2` completed; compiler output contains
warnings but no errors.  The multi-wave IQ2 and IQ4 reruns both returned
`rc=0`.  Their
before/after `dmesg -T` snapshots are byte-identical (there is no new reset,
timeout, page fault, device-lost, or ENOMEM line); pre-existing historical
amdgpu lines are present in both snapshots and are not attributed to these
runs.

## 2. Exact M=1 routed graph

The actual decode graph has one token and top-10 routing.  Selected experts
have one routed row each (`M_e=1`) in the production rowlist.  The principal
per-layer sequence is:

```text
F32 router projection/select
  -> Q8_K input preparation
  -> IQ2 gate and IQ2 up (47 layers, two projections/layer)
  -> SwiGLU and mid preparation
  -> IQ4 down (48 layers)
  -> routing-weighted reduction
  -> shared Q5/Q6 gate/up, shared down, combine
```

The low-level decode authority is approximately `768 dispatches` and `672
barriers` per token for the routed-MoE stage.  The profile split run reports
`2385/2013` because timestamp markers add diagnostic commands; that inflated
counter is not used as performance authority.

The dominant leaves around context 2048 are:

| leaf | calls/token | GPU ms/token | role |
|---|---:|---:|---|
| `vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv` | 48 | 8.43 | routed IQ4 down |
| `vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act_spv` | 94 | 7.48 | routed IQ2 gate/up |
| `vk_shared_gate_up_q5_k_swiglu_split_weights_spv` | 47 | 4.44 | shared Q5 gate/up |
| `vk_matvec_f32_spv` | 96 | 2.50 | router/auxiliary F32 work |
| `vk_qwen_router_select_parallel_spv` | 48 | 0.35 | top-10 selection |
| `vk_matvec_iq3_xxs_q8_k_selected_rows4_spv` | 2 | 0.27 | IQ3 |
| `matvec_q8_0` | 48 | 0.81 | Q8 down-side work |
| `vk_qwen_hc_weighted_sum_spv` | 48 | 0.11 | weighted reduction |

The leaf values are intentionally not summed as a wall-time model: nested
markers overlap the outer MoE range.  They do establish that the two packed
projection families, not dispatch glue or the final reduction alone, dominate.

## 3. Graph/materialization decomposition and ceiling

Diagnostic aggregate markers were added only when `DS4_QWEN_GPU_PROFILE=1` is
set.  They bracket logical layer stages without changing the default command
graph.  Two adjacent context-2048 tokens produced:

| stage | logical markers | token 2048 (ms) | token 2049 (ms) |
|---|---:|---:|---:|
| router projection/auxiliary | 48 | 2.430 | 2.296 |
| IQ2 gate | 48 | 4.299 | 4.183 |
| IQ2 up | 48 | 3.673 | 3.590 |
| IQ4 down | 48 | 8.571 | 8.453 |
| reduction | 48 | 0.142 | 0.141 |
| input Q8_K preparation | 48 | 0.078 | 0.077 |
| SwiGLU | 48 | 0.070 | 0.068 |
| mid quantization | 48 | 0.067 | 0.066 |

The independent low-level histogram places router select at about `0.35
ms/token`.  Thus the directly measured cheap work that a scheduler/fusion
could remove (input preparation + SwiGLU + mid quantization + reduction +
router select) is only:

```text
0.078 + 0.070 + 0.067 + 0.142 + 0.35 ≈ 0.707 ms/token
```

The value is an upper bound for those measured leaves; it is not a claim that
all of them can be removed safely.  Against the roughly `100–107 ms/token`
steady decode this is about `0.66–0.71%`, far below the required `>=2%`
whole-decode opportunity.  Against the `24.75 ms` routed-MoE envelope it is
only about `2.9%`, and it still would not remove the dominant packed matvecs.

This was deliberately a legal, low-perturbation ceiling: the heavy matvec
bodies were not replaced by invalid no-op shaders.  Such a no-op graph would
not preserve dependencies and would not be performance evidence.  The
measured cheap-leaf sum is therefore the defensible recoverable upper bound
for a first scheduler decision.

The exact intermediate traffic explains why this ceiling is small:

- one Q8_K input row is `2560/256 = 10` blocks, about `10 × 292 = 2920 B`;
- each selected gate/up output is `10 × 640 × 4 = 25,600 B`;
- the split SwiGLU reads two such buffers and writes another `25,600 B` mid
  buffer;
- per layer, direct gate+up-to-mid fusion can avoid roughly `102,400 B` of
  gate/up/SwiGLU intermediate traffic, or about `4.8 MiB` over 47 IQ2 layers;
- the logical IQ2 packed-weight touches are about `445.2 MB/token`, and IQ4
  down is about `433.2 MB/token`.

The source/dataflow audit confirms that input quantization is already prepared
once per layer, gate and up read the same immutable Q8_K input, and the only
mandatory producer/consumer boundary is before SwiGLU.  Therefore there is no
hidden duplicate activation quantization large enough to change the ceiling.
The measured graph ceiling is a NO-GO for a large persistent scheduler.

The stage graph's known multiplicities are also consistent with the low-level
counter: 96 F32 router/auxiliary matvec launches, 48 selector launches, 48
input-quant launches, 94 IQ2 gate/up launches, two IQ3 launches, 48 SwiGLU
steps, 48 mid-quant steps, 48 IQ4 down launches, and 48 reductions, plus the
shared-expert/combine tail.  The aggregate marker API does not expose a
non-perturbing per-stage barrier split; the authoritative total is 768
dispatches/672 barriers.  Splitting every dispatch would produce the known
2385/2013 diagnostic inflation and was intentionally not used for ranking.

## 4. Existing rows4 arithmetic and multi-wave design

The production contract is unchanged:

- IQ2_XS × Q8_K, `K=2560`, `N=640`;
- IQ4_NL × Q8_0, `K=640`, `N=2560`;
- Wave32, four output rows per wave, eight lanes per output;
- clustered-8 reduction and the existing dot4, scale, and FP32 boundaries.

Benchmark-only multi-wave shaders preserve that ownership inside every wave:

```text
rows4: 1 Wave32  = 4 outputs × 8 lanes
rows8: 2 Wave32  = 8 outputs × 8 lanes
rows16: 4 Wave32 = 16 outputs × 8 lanes
```

The only new sharing is block-local Q8 activation/metadata staging.  Weight
bytes remain unique per output row; no weight reuse is claimed.  The source
files and generated SPIR-V are listed in §11 and are not selected by the model
runtime.

## 5. IQ2 exact microbench

Harness: ten selected experts, `M_e=1`, real IQ2_XS bytes, `K=2560`, `N=640`,
Q8_K activation, five warmups and 51 clean GPU samples.  All outputs were
finite, `max_abs=0`, and pair-identical.

| geometry | GPU p50 (ms) | GPU p95 (ms) | candidate/current | effective packed GB/s |
|---|---:|---:|---:|---:|
| rows4 | 0.087005 | 0.088328 | 1.000000× | 54.433 |
| rows8 | 0.087566 | 0.088368 | 1.006449× | 54.085 |
| rows16 | 0.088929 | 0.089931 | 1.022110× | 53.256 |

Rows8 and rows16 are both at or below the hard `1.10×` gate.  The measured
activation sharing does not repay the extra workgroup synchronization and
larger LDS allocation.  IQ2 multi-wave is closed.

## 6. IQ4 exact microbench

Harness: ten selected experts, `M_e=1`, real IQ4_NL bytes, `K=640`, `N=2560`,
Q8_0 activation, five warmups and 51 clean GPU samples.  All outputs were
finite, `max_abs=0`, and pair-identical.

| geometry | GPU p50 (ms) | GPU p95 (ms) | candidate/current | effective packed GB/s |
|---|---:|---:|---:|---:|
| rows4 | 0.179862 | 0.180663 | 1.000000× | 51.239 |
| rows8 | 0.193087 | 0.193568 | 1.073529× | 47.730 |
| rows16 | 0.194970 | 0.195852 | 1.084002× | 47.269 |

Rows8/rows16 are exact but slower.  No rows32 experiment was justified after
both tested geometries moved in the wrong direction.  IQ4 multi-wave is
closed.

## 7. Final ACO/resource evidence

The serious candidates were captured from final RADV/ACO, not inferred from
SPIR-V.  All are Wave32 and have no scratch or spills:

| pipeline | SGPR | VGPR | LDS | scratch | SIMD/subgroups | instr. | VMEM | VALU | SALU | VOPD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IQ2 rows4 | 108 | 64 | 1024 B | 0 | 16 | 593 | 19 | 343 | 87 | 10 |
| IQ2 rows8 | 108 | 64 | 2048 B | 0 | 16 | 606 | 18 | 348 | 86 | 5 |
| IQ2 rows16 | 108 | 64 | 3072 B | 0 | 16 | 606 | 18 | 348 | 86 | 5 |
| IQ4 rows4 | 108 | 64 | 1024 B | 0 | 16 | 482 | 19 | 176 | 136 | 12 |
| IQ4 rows8 | 108 | 64 | 3072 B | 0 | 16 | 547 | 19 | 194 | 155 | 10 |
| IQ4 rows16 | 108 | 64 | 5120 B | 0 | 16 | 548 | 19 | 194 | 156 | 10 |

The IQ2 rows8/rows16 assemblies contain real `v_dot4_i32_iu8` instructions
(eight per shader); IQ4 contains one.  There is no WMMA claim in this
campaign.  The extra LDS and instruction count correlate with the measured
slowdown, while occupancy did not improve.

## 8. IQ2 gate/up+SwiGLU fusion audit

The default M1 dataflow in `ds4.c` is:

```text
device_input_q8 (prepared once)
  -> selected IQ2 gate -> device_gate
  -> selected IQ2 up   -> device_up
  -> exact SwiGLU(device_gate, device_up) -> device_mid
  -> Q8_0 mid quantization -> IQ4 down -> weighted reduction
```

Gate and up use disjoint output buffers and the same immutable activation.  The
runtime uses a no-barrier dispatch transition between them and places the real
producer/consumer boundary before SwiGLU.  The fused implementation remains
behind `DS4_QWEN_EXPERIMENTAL_MOE_FUSED_GATE_UP`; it is not the default.

The existing direct A/B is the exact-shape authority for diagnostic C:

| path | decode gate/up/SwiGLU time | result |
|---|---:|---|
| split rows4 gate + up + SwiGLU | 15.85 ms | control |
| fused v1 | 21.19 ms | 1.34× slower |
| fused v2, no-LDS/direct reads | 20.76 ms | 1.31× slower |

The same comparison over a 75-token batch was `3182 ms` fused versus `2650 ms`
split.  The isolated correctness witness had 15,480 checks with zero failures;
IQ2 mid max-absolute error was `4.77e-7`, IQ3 `2.38e-7`, and Q8 mismatch was
`0/240`.  This is sufficient to show semantic feasibility, but the exact
microbench loses decisively and therefore no model integration or trajectory
run was authorized.

Fusion can remove the gate/up buffers and the intermediate SwiGLU read traffic,
but cannot remove either packed weight stream.  The roughly `4.8 MiB/token`
traffic opportunity is tiny beside the approximately `445.2 MB/token` IQ2
weight touches.  Fusion is consequently rejected on both performance and
Amdahl grounds.

## 9. Ranked opportunity table

Projected savings use measured leaf times and candidate/current ratios.  A
positive number in the last column would be a saving; negative numbers are
slowdowns.

| candidate | target GPU ms/token | measured ratio | projected target delta | projected whole-decode result | decision |
|---|---:|---:|---:|---:|---|
| persistent graph scheduler | cheap measured ceiling `~0.707` | upper bound only | at most `~0.707 ms` | `~0.66–0.71%` | reject; below 2% |
| IQ2 rows8 | 7.48 | 1.006 | `-0.048 ms` | negative | reject |
| IQ2 rows16 | 7.48 | 1.022 | `-0.165 ms` | negative | reject |
| IQ4 rows8 | 8.43 | 1.074 | `-0.620 ms` | negative | reject |
| IQ4 rows16 | 8.43 | 1.084 | `-0.709 ms` | negative | reject |
| fused IQ2 gate/up/SwiGLU | ~15.85 split control | 20.76/15.85 | `-4.91 ms` in exact A/B | strongly negative | reject |

No candidate reaches the mandatory `>=2%` whole-decode opportunity.  The
rows4 kernels remain the correct M1 geometry.

## 10. Correctness, integration, and promotion

The multi-wave harness compared each candidate to rows4 at the exact packed
contract and found `max_abs=0`, RMS zero by the exact witness, finite outputs,
and pair-identical repeated results.  The fused path's isolated witness is
recorded in §8, but its loss means it did not pass the integration gate.

There was **no model integration** in this campaign:

- no runtime selector was changed;
- no new environment variable is required for normal execution;
- no 8/32-token trajectory A/B was started for a rejected candidate;
- no N=128/N=512 prefill path was changed.

The only source changes are diagnostic markers, timestamp capacity for the
diagnostic profile, benchmark-only multi-wave shaders, and their test/build
registration.  They do not alter the default decode or prefill selectors.
Consequently the current rows4 decode path remains the default and the prior
trajectory/prefill authorities remain valid.  There is no promotion to make.

## 11. Artifacts and reproducibility

Primary files:

- fresh profile: [`baseline-ctx2048.csv`](artifacts/qwen-decode-moe-fusion-ceilings-20260909/baseline-ctx2048.csv), [`m1markers-ctx2048.log`](artifacts/qwen-decode-moe-fusion-ceilings-20260909/m1markers-ctx2048.log);
- IQ2 authority rerun: [`multiwave-iq2-authority-rerun.log`](artifacts/qwen-decode-moe-fusion-ceilings-20260909/multiwave-iq2-authority-rerun.log);
- IQ4 authority rerun: [`multiwave-iq4-authority-rerun.log`](artifacts/qwen-decode-moe-fusion-ceilings-20260909/multiwave-iq4-authority-rerun.log);
- kernel-log snapshots: `dmesg-before/after-multiwave-iq2.txt` and
  `dmesg-before/after-multiwave-iq4.txt` in the same directory;
- final ACO trees: [`aco-multiwave-iq2`](artifacts/qwen-decode-moe-fusion-ceilings-20260909/aco-multiwave-iq2) and [`aco-multiwave-iq4`](artifacts/qwen-decode-moe-fusion-ceilings-20260909/aco-multiwave-iq4).

Benchmark-only sources are:

- `vulkan/shaders/vk_matvec_iq2_xs_q8_k_selected_rows8_packed_act.comp`;
- `vulkan/shaders/vk_matvec_iq2_xs_q8_k_selected_rows16_packed_act.comp`;
- `vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows8_packed.comp`;
- `vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows16_packed.comp`.

They are compiled for `tests/test_qwen_vk_microbench` only.  No production
pipeline points to them.

## 12. Q4_K_XL portability

The negative multi-wave result is quant-contract-specific because dot4 decode,
block metadata, and activation packing determine the 8-lane ownership.  The
general lesson that extra waves must amortize real activation/address work is
portable, but these IQ2/IQ4 shaders are not Q4_K_XL implementations.

The graph/materialization audit and the gate/up-fusion concept are
architecture-level and can be re-evaluated for Q4_K_XL.  No persistent
expanded quant representation or GGUF change was introduced here.

## 13. Final decision

**REJECT all three candidate families for production in this campaign.**

- Keep IQ2 and IQ4 rows4 as the normal M1 paths.
- Keep the fused gate/up path quarantined behind its existing diagnostic flag.
- Do not build a persistent scheduler from a sub-1% measured GPU ceiling.
- Do not run model-level five-pair A/B for candidates that already failed their
  exact-shape gate.

## 14. Exactly one next recommendation

Close routed-MoE M1 optimization for now and begin a fresh **GDN M1
architecture decomposition**, ranking its recurrence/projection/state traffic
with the same decode-only methodology.  Do not reopen rows1/rows2, IQ2
predecode, QSA PIPE2/GQA2, or this rejected fusion/multi-wave branch.
