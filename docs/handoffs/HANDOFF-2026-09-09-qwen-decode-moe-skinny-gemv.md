# HANDOFF — Qwen M=1 routed-MoE skinny-GEMV campaign

Date: 2026-09-09  
Scope: single-node Qwen Vulkan steady-state decode (`M=1`).

## Executive result

The current M=1 routed-MoE kernels already use a four-output-row Wave32
mapping (four rows × eight lanes).  I tested the proposed skinny alternatives
on the exact packed-byte contracts, real `K/N` shapes, and ten selected expert
slots:

| family | current rows4 GPU p50 | rows2 GPU p50 | rows1 GPU p50 | result |
|---|---:|---:|---:|---|
| IQ2_XS × Q8_K, `2560×640` | 0.087206 ms | 41.351729 ms (474.19×) | 0.149805 ms (1.72×) | reject |
| IQ4_NL × Q8_0, `640×2560` | 0.179742 ms | 0.451257 ms (2.51×) | 0.705621 ms (3.92×) | reject |

Every completed corrected run was bit-exact (`max_abs=0`, pair difference `0`,
finite).  Neither rows1 nor rows2 clears the mandatory `>1.10×` gate; no model
path was integrated, no production selector was changed, and the prefill stack
remains frozen.  The M=1 skinny-GEMV hypothesis is therefore **NO-GO**.

The next recommendation is one architectural diagnostic: measure a persistent
M=1 routed-expert scheduler that reduces rowlist/quantization/launch barriers
while retaining the existing rows4 arithmetic.  Do not retune rows geometry or
reopen the QSA path.

All campaign artifacts are in
[`artifacts/qwen-decode-moe-skinny-gemv-20260909`](artifacts/qwen-decode-moe-skinny-gemv-20260909).

## 1. Post-QSA decode authority

The unchanged clean authority from the compact-K/V campaign is the control for
this work.  It was measured after completed prefill, excluded the first
generated token, and used 31 steady tokens per frontier:

| context | tok/s | ms/token | GPU leaf sum |
|---:|---:|---:|---:|
| 128 | 10.38 | 96.34 | 71.711 ms |
| 512 | 11.50 | 86.96 | 76.803 ms |
| 2048 | 8.82 | 113.38 | 101.235 ms |
| 8192 | 9.32 | 107.30 | 101.532 ms |

At contexts 2048 and 8192, the default selector chose the compact-K/V path
(`n_selected >= 1024`).  Its rollback remains
`DS4_QWEN_QSA_COMPACT_KV=0`.

A fresh post-QSA diagnostic sweep was started in this campaign, but the
profile-enabled process stopped before the 8192 frontier.  Its partial CSV is
not used as throughput authority; the clean table above remains the control.

## 2. Matched llama.cpp reference

No matched steady decode rows were available.  The local `llama-bench` binary
returned prefill rows but did not produce decode rows for this Qwen GGUF/Vulkan
configuration.  Consequently no `ds4/llama.cpp` ratio is claimed here.  This
does not block the M1 kernel gate.

## 3. M=1 routed-MoE graph and decomposition

The stable routed-MoE outer leaf is approximately constant with context:

| context | routed-MoE GPU leaf |
|---:|---:|
| 128 | 24.891 ms/token |
| 512 | 24.747 ms/token |
| 2048 | 24.795 ms/token |
| 8192 | 24.751 ms/token |

The low-perturbation histogram at the 2048 frontier gives the following leaf
ranking.  These leaves intentionally are not summed as an additive wall-time
model: some ranges are nested/overlap the outer MoE marker.

| leaf/kernel | calls per steady token | GPU ms | role |
|---|---:|---:|---|
| `vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv` | 48 | 8.43 | routed IQ4 down |
| `vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act_spv` | 94 | 7.48 | routed IQ2 gate + up |
| `vk_shared_gate_up_q5_k_swiglu_split_weights_spv` | 47 | 4.44 | shared gate/up |
| `vk_matvec_f32_spv` | 96 | 2.50 | M1 F32 router/auxiliary matvec work |
| `vk_qwen_router_select_parallel_spv` | 48 | 0.35 | top-10 selection |
| `vk_matvec_iq3_xxs_q8_k_selected_rows4_spv` | 2 | 0.27 | IQ3 layer |
| `vk_shared_gate_up_q6_k_swiglu_spv` | 1 | 0.19 | shared Q6 gate/up |
| `matvec_q8_0` | 48 | 0.81 | routed/shared Q8 down-side work |
| `vk_qwen_hc_weighted_sum_spv` | 48 | 0.11 | routed reduction/glue |

Other small leaves include input/mid Q8 quantization, sigmoid/SwiGLU, rowlist
gather, and reconstruction.  The current M1 path is therefore dominated by
the two packed routed projections, not the reduction kernel alone.

## 4. Exact M1 geometry and stage graph

The Qwen routed contract is 48 layers, top-10 experts, and one generated token.
For the selected experts, the actual rowlist has one routed row per selected
expert (`M_e=1`) in this decode path:

```text
router F32 projection/select
  -> Q8_K input preparation
  -> IQ2 gate + IQ2 up (47 layers, 2 × 47 launches)
  -> IQ3 selected rows4 layer (2 launches)
  -> SwiGLU / Q8_0 or Q8_K mid preparation
  -> IQ4 down (48 launches)
  -> routing-weighted reduction / scatter
  -> shared Q5/Q6 gate-up, shared down, combine
```

The representative clean M1 accounting is approximately 768 routed-MoE
dispatches and 672 barriers per token.  The profiler-enabled diagnostic showed
larger counts because timestamp split markers add work; those inflated counts
are not authority.  The important structural fact is that each IQ2 output
projection still has ten independent single-row experts, while the selected
rows4 shader groups four output rows inside each workgroup.

Logical packed-weight lower bounds remain:

| family | calculation | bytes/token |
|---|---|---:|
| IQ2 gate/up | `47 layers × 2 matrices × 10 experts × 640 rows × 10 blocks × 74 B` | ~445.2 MB |
| IQ4 down | `48 layers × 10 experts × 2560 rows × 20 blocks × 18 B` | ~433.2 MB |

These are model-byte touches, not a claim of external DRAM traffic.

## 5. Current production ACO and lane ownership

The production IQ2 shader is
[`vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act.comp`](../../vulkan/shaders/vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act.comp).
Its `local_size_x=32`, `cluster=lane>>3`, and `pack=lane&7` map one Wave32 to
four output rows with eight lanes per row.  Each lane decodes four IQ2 `c`
segments, performs the exact grid/sign/scale reconstruction, uses
`dotPacked4x8EXT`, and reduces with `subgroupClusteredAdd(..., 8)`.

The production IQ4 shader is
[`vk_matvec_iq4_nl_q8_0_selected_rows4_packed.comp`](../../vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows4_packed.comp).
It uses the same four-row/eight-lane ownership.  Each IQ4 K32 block keeps the
single FP16 weight scale and single FP16 Q8_0 activation scale at the original
epilogue point; no quantization or model bytes change.

Final RADV/ACO stats from the real diagnostic pipelines:

| pipeline | SGPR | VGPR | LDS | scratch | subgroups/SIMD | instructions | VMEM | VALU | SALU | VOPD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IQ2 rows4 | 108 | 64 | 1024 B | 0 | 16 | 593 | 19 | 343 | 87 | 10 |
| IQ2 rows2 | 108 | 256 | 1024 B | 131072 B | 4 | 2817 | 525 | 1998 | 95 | 47 |
| IQ2 rows1 | 108 | 64 | 1024 B | 0 | 16 | 337 | 8 | 105 | 113 | 6 |
| IQ4 rows4 | 108 | 64 | 1024 B | 0 | 16 | 482 | 19 | 176 | 136 | 12 |
| IQ4 rows2 | 108 | 64 | 1024 B | 0 | 16 | 262 | 8 | 80 | 80 | 4 |
| IQ4 rows1 | 108 | 64 | 1024 B | 0 | 16 | 249 | 5 | 39 | 118 | 4 |

The rows4 IQ2 assembly contains eight `v_dot4_i32_iu8` and 16
`v_perm_b32`; IQ4 rows4 contains one `v_dot4_i32_iu8` and six permutations.
No WMMA instruction is involved in this M1 experiment.  The rows2 IQ2
compiler result is especially clear: register pressure causes 128 KiB scratch,
only four subgroups/SIMD, and 525 VMEM instructions.

## 6. Effective packed-byte rate

Using the logical bytes above and stable leaf GPU times (not physical DRAM
claims):

| family | logical bytes/token | leaf GPU time | effective packed-byte rate |
|---|---:|---:|---:|
| IQ2 gate/up | ~445.2 MB | ~7.48 ms | ~59.5 GB/s |
| IQ4 down | ~433.2 MB | ~8.43 ms | ~51.4 GB/s |

The exact ten-slot microbench rates are 54.3 GB/s for IQ2 and 51.3 GB/s for
IQ4.  The rates are not sufficient to prove UMA saturation, but they show that
the current rows4 kernels are already a high-throughput streaming path; a
skinny regrouping must overcome lower wave occupancy and less coalesced work,
not merely expose more arithmetic parallelism.

## 7. Skinny-GEMV candidate architecture

The probes changed only output-row ownership.  They retained the same packed
IQ2/IQ4 bytes, activation formats, decode tables, FP16 scales, dot4 operation,
and output layout:

```text
rows4: 4 output rows × 8 lanes (production)
rows2: 2 output rows × 16 lanes
rows1: 1 output row × 32 lanes
```

The benchmark-only IQ2 shaders are
[`rows2`](../../vulkan/shaders/vk_matvec_iq2_xs_q8_k_selected_rows2_packed_act.comp)
and
[`rows1`](../../vulkan/shaders/vk_matvec_iq2_xs_q8_k_selected_rows1_packed_act.comp).
The corresponding IQ4 probes are
[`rows2`](../../vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows2_packed.comp)
and
[`rows1`](../../vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows1_packed.comp).
No production selector references these pipelines.

## 8. Exact IQ2 skinny microbench

Harness: `K=2560`, `N=640`, ten selected experts, `M_e=1`, ten Q8_K packed
activation slots, 5 warmups and 51 clean GPU samples.  Weight bytes per
dispatch were 4,736,000.  All three outputs were finite and exactly matched
rows4.

| geometry | GPU p50 | GPU p95 | speedup vs rows4 | effective GB/s | `max_abs` / pair diff |
|---|---:|---:|---:|---:|---|
| rows4 | 0.087206 ms | 0.088889 ms | 1.000× | 54.308 | 0 / 0 |
| rows2 | 41.351729 ms | 42.038514 ms | 0.002× (474.19× slower) | 0.115 | 0 / 0 |
| rows1 | 0.149805 ms | 0.151247 ms | 0.582× (1.72× slower) | 31.615 | 0 / 0 |

The rows2 result is explained by the ACO resource collapse above.  Rows1
avoids spills but halves useful packed-stream throughput and adds no model
parallelism benefit.

## 9. Exact IQ4 skinny microbench

Harness: `K=640`, `N=2560`, ten selected experts, `M_e=1`, Q8_0 activations,
5 warmups and 51 clean GPU samples.  Weight bytes per dispatch were 9,216,000.
The corrected authority run was `rc=0` with no GPU fault delta and exact
outputs:

| geometry | GPU p50 | GPU p95 | speedup vs rows4 | effective GB/s | `max_abs` / pair diff |
|---|---:|---:|---:|---:|---|
| rows4 | 0.179742 ms | 0.180503 ms | 1.000× | 51.274 | 0 / 0 |
| rows2 | 0.451257 ms | 0.491173 ms | 0.399× (2.51× slower) | 20.423 | 0 / 0 |
| rows1 | 0.705621 ms | 0.733914 ms | 0.255× (3.92× slower) | 13.061 | 0 / 0 |

The first IQ4 rows2 probe was invalid: a benchmark-only staging bug indexed
past the 32-byte activation tile and also evaluated a null `expert_bases`
address.  The resulting page fault/reset is preserved in
`iq4-skinny-rows-fault.log` and is not performance evidence.  After correcting
both diagnostics, the final run above completed without an amdgpu fault,
timeout, reset, or device-lost delta.

## 10. Conditional IQ2 decode ceiling

The previous exact IQ2 decode-free authority already answers the M1 conditional
question.  At `M_e=1`, removing grid/sign/scale reconstruction outside the
timed kernel measured `0.026049 -> 0.054423 ms`, only `0.479×` (slower), with
exact parity.  The same diagnostic becomes useful only at `M_e>=4`; it cannot
help the M1 workload where every selected expert has one row.  Therefore a new
M1 predecode kernel is not justified by the current evidence.

## 11. Candidate ranking and decision

| target | leaf GPU share/opportunity | exact microbench | resource risk | decision |
|---|---:|---:|---|---|
| IQ2 rows1 | ~7.48 ms/token | 0.582× | none, but underutilized | reject |
| IQ2 rows2 | ~7.48 ms/token | 0.002× | 128 KiB scratch, 4 subgroups/SIMD | reject immediately |
| IQ4 rows1 | ~8.43 ms/token | 0.255× | lower wave utilization | reject |
| IQ4 rows2 | ~8.43 ms/token | 0.399× | lower wave utilization | reject |
| IQ2 M1 decode-free | IQ2-only ceiling | 0.479× | 3.946× transient expansion | close |

No candidate reaches `>1.10×`, so the projected whole-decode opportunity is
zero and the `>=2%` integration gate is not approached.  Selecting a target
would violate the hard stop.

## 12. Correctness and validity

The successful corrected microbench runs had `rc=0`, finite outputs,
`max_abs=0`, and pair difference `0`.  The invalid first IQ4 run was excluded
because the kernel log recorded an amdgpu page fault at address zero and a ring
reset.  No candidate reached model integration, so there is no candidate
trajectory A/B to report and no new router-ID, KV-state, or logits authority is
claimed.

The production selectors remain unchanged: M1 still selects the existing
IQ2/IQ4 rows4 shaders.  Thus no new prefill or decode default was introduced,
and no prefill regression test was needed beyond the successful
`make vulkan -j2` build (warnings only).

## 13. ACO artifacts and build

The full RADV/ACO captures, shader logs, and dmesg snapshots are under:

```text
docs/handoffs/artifacts/qwen-decode-moe-skinny-gemv-20260909/aco-iq2-skinny/
docs/handoffs/artifacts/qwen-decode-moe-skinny-gemv-20260909/aco-iq4-skinny/
```

The final build completed with `make vulkan -j2` (`rc=0`).  Benchmark-only
rows1/rows2 sources and their generated SPIR-V remain available for diagnosis,
but are not in any runtime selector.

## 14. Q4_K_XL portability

The lesson is architecture-level: on this GFX1103/RDNA3 target, a single
Wave32 per output row is not automatically better for M1 when the packed
quantized dot already streams efficiently.  The exact IQ2/IQ4 shaders and
decode tables are Q2-specific, but the rows4-versus-skinny scheduling result
must be retested for future Q4_K/Q5_1 M1 kernels rather than copied blindly.
The recommended next scheduler experiment is graph/rowlist-level and should
be reusable with Q4_K_XL weights.

## 15. Promotion/rejection

**Rejected.**  No skinny rows1/rows2 path is integrated or promoted.  Current
production remains:

```text
QSA compact-K/V hybrid default
IQ2 selected rows4 packed activation
IQ4 selected rows4 packed dot4
```

There is no new environment variable and no change to prefill behavior.

## Exactly one next recommendation

Build a benchmark-only **persistent M1 routed-expert scheduler** that retains
the existing rows4 IQ2/IQ4 arithmetic but combines rowlist/input-preparation
and selected-expert work into a small fixed dispatch sequence, then measure
GPU time against the current ~768-dispatch/~672-barrier graph.  Do not revisit
skinny row geometry, IQ2 predecode, QSA compact-K/V, or any prefill path until
that launch/materialization ceiling is measured.
