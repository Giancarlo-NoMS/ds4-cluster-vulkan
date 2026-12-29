# HANDOFF-2026-09-05 — QSA exact online-softmax streaming

Date: 2026-09-05  
GPU: AMD Radeon 780M / RADV PHOENIX / GFX1103  
Model: Qwen3.8-Flash-Next UD-Q2_K_XL, three GGUF shards  
Scope: final single-node QSA architectural experiment before TP-EP

## Executive result

The exact online-softmax experiment is **CONFIRMED and PROMOTED** for the
production BF16 QSA specialization.

```text
QSA_ONLINE_SOFTMAX = CONFIRMED
promotion          = production default
production         = vk_qwen_attention_indexed_online_spv
fallback           = DS4_QWEN_EXPERIMENTAL_QSA_ONLINE=0
next phase         = TP-EP
```

The experiment removed the complete selected-score LDS cache and the second
selected-list traversal.  It kept one query head per Wave32 workgroup, the
same selected list and order, the same BF16 K/V cache, the same 24-query-head
grid, and the same output path.

At the saturated focused shape (24 query heads, 2 KV heads, 2,051 selected
positions), GPU p50 fell from `4.686184 ms` to `2.692476 ms` (`-42.5%`),
p95 from `4.765575 ms` to `2.704619 ms` (`-43.2%`), with no spills.  The
real 4k decode changed QSA attention from `55.37` to `32.44 ms/token` and
the summed GPU token from approximately `124.0` to `101.2 ms/token`.  The
temperature-0 generated stream was bit-identical in the two runs.

The final ACO is not smaller: the online shader has more static instructions,
VMEM clauses, waits, and output-store sites.  The important hardware result is
that it eliminates `LDS=9,216 B`, reduces physical VGPR allocation from 256 to
64, and raises the reported resident waves/SIMD from 4 to 16 without scratch
or spills.  On this GFX1103 workload that resource change and removal of the
score-cache phase dominate the larger instruction footprint.

## Production algorithm and exact replacement

The production specialization before this task was
`vk_qwen_attention_indexed_mixed_spv`:

```text
PASS 1:
  selected[slot] -> scattered BF16 K load -> Q.K reduction
  -> score_cache[slot] in LDS

  max/softmax over score_cache

PASS 2:
  selected[slot] -> scattered BF16 V load
  -> score_cache[slot] -> exp/weight -> output accumulation
```

The score cache was one F32 value for every selected position:

```text
2051 * 4 bytes = 8204 bytes, allocated as 9216 bytes per workgroup
```

The exact streaming state is maintained independently by each lane for its
eight output elements:

```text
m = -INF
l = 0
O[8] = 0
```

For the selected positions in the existing order, the shader computes:

```text
m_new = max(m, s_i)
alpha  = exp(m - m_new)
beta   = exp(s_i - m_new)
l_new = alpha * l + beta
O_new = alpha * O + beta * V_i
m     = m_new
```

After the final slot it writes `O/l`.  This is the stable online-softmax
identity for the same ordered score/value sequence; it is not an approximate
softmax and does not reduce top-k.  The old score cache is not aliased or
replaced by another O(selected) buffer.

The implementation is
[`vk_qwen_attention_indexed_online.comp`](../../vulkan/shaders/vk_qwen_attention_indexed_online.comp),
registered as `vk_qwen_attention_indexed_online_spv`.  The selector is
limited to the production `24Q/2KV/head_dim=256/BF16/non-hybrid` shape and
`1 <= n_selected <= 2051`.  Other types/shapes use their existing path.

The default selector is implemented in
[`ds4.c`](../../ds4.c).  `DS4_QWEN_EXPERIMENTAL_QSA_ONLINE=0` explicitly
selects the old two-pass implementation for A/B and debugging; unset and
`=1` select the online path for the supported production specialization.

## Geometry and dataflow audit

| property | value |
|---|---:|
| query heads | 24 |
| KV heads | 2 |
| Q heads per KV head | 12 |
| QSA/full-attention layers | 12 |
| head dimension | 256 |
| selected cap | 2,051 |
| K/V cache | BF16 / BF16 |
| subgroup / local size | Wave32 / 32 |
| query heads per WG | 1 |
| workgroups per QSA layer | 24 |
| main attention dispatches/token | 12 |
| attention workgroups/token | 288 |
| score LDS, baseline | 9,216 B/WG |
| score LDS, online | 0 B/WG |

The online shader retains the natural `32 lanes x 8 output values = 256`
mapping.  Each lane loads its Q fragment once and retains its eight output
accumulators.  For each selected slot it loads the K fragment, performs the
existing subgroup score reduction, loads the V fragment for that same slot,
performs the running max/denominator update and rescales its local output
accumulators.  There is no separate V traversal and no score LDS barrier.

The online implementation intentionally does not add explicit PIPE2/PIPE3
lookahead.  It changes only the two-pass state/dataflow architecture and lets
the compiler schedule the resulting K/softmax/V work.

## Final ACO comparison

Captured final RADV/ACO artifacts are in
[`artifacts/qsa-online-softmax-20260905/`](artifacts/qsa-online-softmax-20260905/).
The stats files are the authority for allocation and static compiler metrics.

| final ACO metric | two-pass mixed | online streaming | delta |
|---|---:|---:|---:|
| SGPR | 108 | 108 | 0 |
| VGPR | 256 | 64 | -192 |
| spilled SGPR | 0 | 0 | 0 |
| spilled VGPR | 0 | 0 | 0 |
| LDS | 9,216 B | 0 B | -9,216 B |
| scratch | 0 B | 0 B | 0 |
| resident subgroups/SIMD | 4 | 16 | +12 |
| code size | 3,552 B | 6,048 B | +70.3% |
| instructions | 723 | 1,153 | +430 |
| copies | 70 | 122 | +52 |
| branches | 76 | 122 | +46 |
| VALU | 272 | 483 | +211 |
| SALU | 149 | 184 | +35 |
| VMEM | 27 | 48 | +21 |
| SMEM | 19 | 37 | +18 |
| VMEM clauses | 27 | 48 | +21 |
| SMEM clauses | 17 | 36 | +19 |
| VOPD | 1 | 18 | +17 |
| ACO estimated latency | 22,078 | 22,544 | +466 |
| ACO inverse throughput estimate | 11,039 | 2,818 | — |

The larger code is a real cost and is recorded explicitly.  It did not come
with the failure signatures seen in earlier probes: no spills, scratch, LDS
occupancy collapse, `ds_bpermute`, duplicated logical K/V work, or invalid
output.  Measured GPU time, not ACO's static latency estimate, is the
promotion authority.

### Instruction/data-path deltas

Static Assembly counts for the production BF16 specialization:

| operation | two-pass mixed | online | interpretation |
|---|---:|---:|---|
| `global_load_b32` | 26 | 40 | 8 Q-fragment sites in both; online has more lowered K/V sites |
| `global_store_b32` | 1 | 8 | static output-loop sites; logical output remains 256 F32 values/WG |
| `ds_load_b32` | 2 | 0 | score-cache reload removed |
| `ds_store_b32` | 1 | 0 | score-cache store removed |
| `s_waitcnt` total | 51 | 96 | more static waits, but no resource collapse |
| `s_waitcnt vmcnt(0)` | 28 | 49 | K/V lowering remains scalar B32 |
| `s_waitcnt lgkmcnt(0)` | 18 | 36 | control/pointer dependencies |
| `s_waitcnt_depctr` | 5 | 11 | scheduler dependency control |
| `v_exp_f32` | 2 | 2 | online alpha/beta in the loop body |
| `v_cvt_f32_f16` | 18 | 32 | K/V conversion sites |
| `v_add_f32_dpp` | 8 | 4 | existing score reduction remains; one lowered sequence |
| `v_permlanex16_b32` | 2 | 1 | reduction/broadcast path |
| `v_perm_b32` | 0 | 0 | no new repack network |
| `v_bfe` | 0 | 0 | no bitfield path |
| `v_dot4_i32` | 0 | 0 | this Q/K path is F32, not integer dot |
| `ds_bpermute` | 0 | 0 | no subgroup/LDS emulation |
| `s_barrier` | 0 | 0 | no score-cache phase barrier |

The logical memory work is unchanged per selected slot: one selected index,
one complete K row, and one complete V row.  The key change is the number of
logical traversals:

| logical path | two-pass mixed | online |
|---|---|---|
| selected-list traversal | K pass + V pass | one K/softmax/V pass |
| selected index use | once per pass | once per slot |
| K selected row | one per slot | one per slot |
| V selected row | one per slot | one per slot, same iteration |
| O(selected) score storage | LDS | none |
| running state | score array plus phase state | `m`, `l`, and per-lane `O[8]` |

The static `global_load_b32` site count is not a dynamic byte-count claim:
both shaders have eight Q-fragment sites; the mixed listing has 16 K-load
sites and two V-load sites in its type/unroll branches, while the online
listing has 16 K-load sites and 16 V-load sites.  At runtime the supported
BF16 path executes the corresponding logical K and V loads once per selected
slot.  The online selected-index load occurs in the single loop (Assembly
line 254); the mixed implementation resolves the selected list in its K and
V phases.  This is why the semantic traversal count, rather than the raw
static opcode total, is the correct comparison.

The first representative K load appears at Assembly line 257 in the
two-pass shader and line 276 in the online shader; the first consuming
`vmcnt(0)` is at lines 262 and 281 respectively.  The two-pass V load/wait
pair is at lines 774/779.  The online V pair is at lines 709/714.  Thus this
experiment did not claim an explicit future-slot latency hide: its ACO still
has short local load-to-wait distances.  The winning mechanism is the fused
selected traversal, elimination of score LDS traffic, and much smaller
physical allocation.

The online hot loop is the ACO block beginning at Assembly line 239.  The
selected index/address and K path occur before the V path beginning near line
674; the online `v_max_f32`, two `v_exp_f32`, denominator FMA, and per-lane
output FMAs occur at lines 1111–1141 before the loop branches back at line
1144.  The production ACO instead has separate score-cache store/load regions
around lines 679 and 695/745.  The online artifact contains no `ds_` opcode or
barrier and no hidden score array.

## Focused selected-count A/B

The focused harness used the production shape, exact BF16 cache semantics,
Wave32/local32, 24 workgroups, and interleaved two-pass versus online runs in
one session.  For selected counts up to 65 the synthetic cache has 65 rows;
for larger counts it has 4,097 rows.  The attention loop consumes exactly the
requested selected count.

GPU and host values are milliseconds for the complete 24-head fixture.

| selected | baseline GPU p50 / p95 / min | online GPU p50 / p95 / min | baseline host p50 | online host p50 | p50 speedup | result |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.003527 / 0.003687 / 0.003487 | 0.002966 / 0.003086 / 0.002926 | 0.031431 | 0.031440 | 1.189x | WIN |
| 2 | 0.006853 / 0.007414 / 0.005170 | 0.005731 / 0.006132 / 0.004168 | 0.036500 | 0.035251 | 1.196x | WIN |
| 65 | 0.115700 / 0.116301 / 0.114457 | 0.089771 / 0.090612 / 0.086444 | 0.164853 | 0.138872 | 1.289x | WIN |
| 512 | 1.019778 / 1.025348 / 1.015690 | 0.672718 / 0.676125 / 0.670995 | 1.071837 | 0.722081 | 1.516x | WIN |
| 1,024 | 2.038874 / 2.048813 / 2.021080 | 1.344715 / 1.352850 / 1.330167 | 2.092373 | 1.394462 | 1.516x | WIN |
| 2,051 | 4.686184 / 4.765575 / 4.667989 | 2.692476 / 2.704619 / 2.685262 | 4.808875 | 2.788543 | 1.740x | **WIN** |

At 2,051, the focused GPU p50 gain is `42.54%`, p95 gain `43.25%`, and
minimum gain `42.48%`.  The gain increases with the selected count, which is
consistent with removing the second traversal and score-cache phase rather
than a dispatch/setup artifact.

The raw interleaved log is
[`ds4-qsa-online-bench-final.log`](artifacts/qsa-online-softmax-20260905/ds4-qsa-online-bench-final.log).

## Correctness and numerical stress

The focused selected-count reference and baseline-pair comparison passed:

| selected | online max abs vs CPU reference | online vs two-pass max abs |
|---:|---:|---:|
| 1 | 0 | 0 |
| 2 | 2.98e-8 | 0 |
| 65 | 1.68e-8 | 1.86e-8 |
| 512 | 4.28e-8 | 4.47e-8 |
| 1,024 | 7.08e-8 | 7.45e-8 |
| 2,051 | 7.82e-8 | 7.64e-8 |

The dedicated attention test reported:

```text
qwen indexed attention ONLINE BF16: ref=2.98023224e-08 pair=2.98023224e-08
```

The pathological harness exercised equal scores, increasing and decreasing
scores, a late new maximum, very negative scores, repeated maxima, and
duplicate selected indices at 1/65/2,051 positions.  Every case reported
finite output and `correct=yes`.  The largest observed stress error was
`4.76837158e-7` on the increasing-score 2,051 case, inside the existing
`3e-3` attention tolerance.  This is expected floating-point operation-order
rounding from the exact online recurrence, not an approximation.

Artifacts:

- [`ds4-qsa-online-attention.log`](artifacts/qsa-online-softmax-20260905/ds4-qsa-online-attention.log)
- [`ds4-qsa-online-pathology.log`](artifacts/qsa-online-softmax-20260905/ds4-qsa-online-pathology.log)

Both KV-head mappings are covered by the 24-head focused fixture.  The full
Vulkan parity suite passed with the online selector enabled and again with
the promoted default selector:

```text
Vulkan parity: 1956 checks, 0 failures
```

There were no GPUVM faults, `DEVICE_LOST`, validation errors, device faults,
or spills.  The existing informational flash push-constant warning is
unrelated to this QSA path and did not produce a failure.

The temperature-0 c64 end-to-end dumps are byte-identical:

```text
baseline SHA256 = 886b0e1d98f9b3798e2d6d143fd9a511e44af62617eb1e415fee9b4c3f048653
online   SHA256 = 886b0e1d98f9b3798e2d6d143fd9a511e44af62617eb1e415fee9b4c3f048653
cmp      = 0
```

## Full-model A/B and promotion

The model A/B used the same Qwen model, prompt, seed, graph, selected list
semantics, and steady-state token position.  The 4k decode sample is the
primary authority because it reaches the saturated 2,051-selected regime.
The GPU total is the sum of Vulkan stage timestamps; the `qwen profile total`
and host columns are wall/host token measurements.

### c64 control and promoted default

| selector | QSA attention stage | summed GPU/token | host/token | generation |
|---|---:|---:|---:|---:|
| two-pass, `=0` | 0.18 ms | ~68.21 ms | 72.04 ms | 13.91 t/s |
| online, `=1` | 0.15 ms | ~68.37 ms | 72.41 ms | 13.90 t/s |
| default, unset | 0.15 ms | ~68.36 ms | 72.26 ms | 14.01 t/s |

The c64 whole-model difference is noise-level because selected attention is
small at this depth.  The default run prints the production-selector message
and uses `vk_qwen_attention_indexed_online_spv`.

### 4k saturated selected regime

| selector | QSA attention stage | online/mixed main shader | summed GPU/token | host/token | generation overall / steady |
|---|---:|---:|---:|---:|---:|
| two-pass, `=0` | 55.37 ms | mixed 55.37 ms | ~124.0 ms | 127.83 ms | 7.33 / 7.83 t/s |
| online, `=1` | 32.44 ms | online 32.43 ms | ~101.1 ms | 105.04 ms | 8.76 / 9.52 t/s |
| default, unset | 32.45 ms | online 32.44 ms | ~101.2 ms | 105.06 ms | 8.72 / 9.51 t/s |

The default post-promotion token was `pos=4103`, with 12 online attention
dispatches and no change to the dispatch geometry.  The QSA stage includes
the small `vk_qwen_f16_round_spv` output step; the main online shader itself
accounts for `32.44 ms` (`12 x 2703.32 us` in the default histogram).

The 4k artifacts are:

- [`ds4-qsa-online-4k-baseline.log`](artifacts/qsa-online-softmax-20260905/ds4-qsa-online-4k-baseline.log)
- [`ds4-qsa-online-4k-online.log`](artifacts/qsa-online-softmax-20260905/ds4-qsa-online-4k-online.log)
- [`ds4-qsa-online-4k-default.log`](artifacts/qsa-online-softmax-20260905/ds4-qsa-online-4k-default.log)
- [`ds4-qsa-online-4k-default.csv`](artifacts/qsa-online-softmax-20260905/ds4-qsa-online-4k-default.csv)

## Fresh ranked GPU profiles

These are fresh post-promotion profiles.  Percentages use the summed Vulkan
stage timestamp denominator; rounded rows may leave a small `other` bucket.

### Short context, c64

| rank | stage/path | GPU ms/token | dispatches/token | % GPU |
|---:|---|---:|---:|---:|
| 1 | routed MoE | 24.74 | 768 | 36.2% |
| 2 | GDN aggregate | 21.94 | 431 | 32.1% |
| 3 | HC attention | 5.76 | 384 | 8.4% |
| 4 | HC FFN | 5.74 | 384 | 8.4% |
| 5 | QSA Q/K/V projection+cache | 4.14 | 132 | 6.1% |
| 6 | output/logits | 3.41 | 4 | 5.0% |
| 7 | QSA output projection | 1.26 | 36 | 1.8% |
| 8 | QSA indexer | 0.53 | 72 | 0.8% |
| 9 | PLE | 0.50 | 9 | 0.7% |
| 10 | QSA online attention | 0.15 | 24 | 0.2% |
| — | other | 0.19 | — | 0.3% |
|  | **total** | **~68.36** | — | **100%** |

### Saturated selected regime, 4k

| rank | stage/path | GPU ms/token | dispatches/token | % GPU |
|---:|---|---:|---:|---:|
| 1 | QSA online attention | 32.45 | 24 stage / 12 main | 32.1% |
| 2 | routed MoE | 24.78 | 768 | 24.5% |
| 3 | GDN aggregate | 21.87 | 431 | 21.6% |
| 4 | HC FFN | 5.78 | 384 | 5.7% |
| 5 | HC attention | 5.75 | 384 | 5.7% |
| 6 | QSA Q/K/V projection+cache | 4.13 | 132 | 4.1% |
| 7 | output/logits | 3.40 | 4 | 3.4% |
| 8 | QSA output projection | 1.27 | 36 | 1.3% |
| 9 | QSA selector/top-k | 0.56 | 84 | 0.6% |
| 10 | QSA indexer | 0.55 | 72 | 0.5% |
| 11 | PLE | 0.50 | 9 | 0.5% |
| — | other | 0.14 | — | 0.1% |
|  | **total** | **~101.18** | — | **100%** |

The prior complete 32k control remains useful historical context: before this
promotion it measured approximately `127.6 ms/token` GPU and `55.85 ms/token`
two-pass QSA attention.  A new full 32k prefill was not required for this
classification; the selected-saturated focused test and the real 4k decode
are the post-online authorities.  No post-online 32k number is claimed here.

## Single-node campaign state

### Production selections promoted

The current production family includes:

- Q5/Q8 packed activation LDS and Q5 packed weight words (`q5w`);
- Q6/Q8 packed activation LDS and Q6 packed weight words (`q6w`);
- IQ2 selected rows4 packed activation;
- IQ4 selected rows4 PACKED/PINGPONG representation;
- Q4 logits packed activation;
- shared-expert fused Q5 gate/up+SwiGLU split-weight path;
- exact QSA online-softmax streaming for supported BF16 24Q/2KV/256 decode.

Every promoted path retains its old implementation through an explicit
fallback/debug selector where applicable.

### Quarantined, disproven, or closed

- QSA compact gather: unnecessary because production attention is already
  selected-only.
- QSA GQA2: exact K/V reuse but performance loss from LDS 9,216 -> 17,408 B
  and resident waves/SIMD 4 -> 2. GQA4 was not justified.
- QSA selected-slot PIPE2: source intent did not survive ACO and performance
  lost; PIPE3/PIPE4 are not attempted.
- IQ4 KVALUES compact-constant/LUT probe, PIPE2-B, and PIPE3: quarantined;
  the IQ4 Q8_0 packed-activation cleanup also lost.  IQ4 local cleanup is
  exhausted; the remaining gap to llama.cpp (~175 vs ~98–99 us/dispatch) is
  architectural.
- HC Wave32 rows2 activation reuse: activation reuse survived ACO, but both
  `10240 -> 320` and `320 -> 10240` production shapes regressed.
- Q5 activation broadcast/register sharing: decisively slower.
- predecessor indexing for PLE/n-gram: lookup was already O(1) and flat with
  context; no new index was justified.
- QSA online is no longer quarantined; it is the one exception above that
  passed the focused and real-model gates and is now promoted.

### Remaining known single-node bottlenecks

At c64 the aggregate routed MoE and GDN stages dominate (`24.74` and
`21.94 ms/token`).  In the saturated 4k regime, exact QSA remains the largest
single stage even after the online rewrite (`32.45 ms/token`), followed by
routed MoE (`24.78`) and GDN (`21.87`).  Further meaningful IQ4 work would
require the deferred K-split/row-replicated architecture rather than another
local representation patch.

The following ideas remain explicitly deferred: a new QSA GQA grouping made
possible by the score-LDS removal, selector/radix work, indexed-load
batching/prefetch, online-kernel reduction redesign, IQ4 architectural
row-replication, and the shared-Q5 chunked/interleaved gate/up or common-F32
rows4 experiments.  They are not new implementation recommendations in this
handoff.

## Promotion decision and next phase

Promotion is complete.  The online path is selected by default for the exact
production BF16 QSA specialization; setting
`DS4_QWEN_EXPERIMENTAL_QSA_ONLINE=0` restores the two-pass shader for rollback
and debugging.  Focused and real-model timestamps, final ACO, numerical
stress, full Vulkan parity, and temperature-0 stream parity all passed.

This concludes the single-node shader optimization campaign.  Exactly one
next task is recommended:

> **Move to TP-EP development, beginning with a distributed baseline and
> end-to-end correctness/communication profile.**

Do not automatically start another single-node shader experiment before that
TP-EP baseline is established.
