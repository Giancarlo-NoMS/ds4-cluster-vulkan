# HANDOFF-2026-09-05 — QSA online GQA2 K/V reuse

Date: 2026-09-05  
GPU: AMD Radeon 780M / RADV PHOENIX / GFX1103  
Model: Qwen3.8-Flash-Next UD-Q2_K_XL, three GGUF shards  
Scope: one architectural experiment after exact online-softmax promotion

## Executive result

The online-softmax GQA2 hypothesis is **DISPROVEN as a performance
optimization**. The experiment is numerically correct and the final ACO
proves that one selected K row and one selected V row are physically reused
by two independent query-head calculations. Nevertheless, the candidate loses
at every selected count, including the production-saturated count of 2,051.

```text
QSA_ONLINE_GQA2 = DISPROVEN (performance)
promotion      = NO
production     = vk_qwen_attention_indexed_online_spv
candidate      = vk_qwen_attention_indexed_online_gqa2_spv (quarantined)
GQA4           = NOT IMPLEMENTED; gate did not open
```

At 2,051 selected positions, the clean interleaved focused benchmark changed
GPU p50 from `2.692195 ms` to `2.790903 ms`, a `3.666%` regression.  The
candidate also regressed at 1, 2, 65, 512, and 1,024 selected positions.  It
passes the exact CPU reference comparison and the pair comparison, so this
is a measured architectural loss rather than a correctness failure.

The old two-pass GQA2 failure mechanism was removed: the new candidate has
`LDS=0`, not the old `17,408 B`, and it keeps the online baseline's
`VGPR=64`, `16` resident subgroups/SIMD, zero spills, and zero scratch.  The
remaining loss is therefore not the previous score-LDS occupancy collapse.
The final ACO shows a larger two-head instruction/dataflow body, more VALU,
more VOPD, more VMEM/output sites, and the reduced workgroup count.  The
measured result says that saving the repeated K/V stream is not valuable
enough on this architecture to pay for that per-workgroup cost.

## Production online architecture

The current production shader is
[`vk_qwen_attention_indexed_online.comp`](../../vulkan/shaders/vk_qwen_attention_indexed_online.comp),
registered as `vk_qwen_attention_indexed_online_spv`.

| property | production value |
|---|---:|
| query heads | 24 |
| KV heads | 2 |
| query heads per KV head | 12 |
| QSA/full-attention layers | 12 |
| head dimension | 256 |
| selected cap | 2,051 |
| K/V cache | BF16 / BF16 |
| subgroup / local size | Wave32 / 32 |
| query heads per workgroup | 1 |
| workgroups per QSA layer | 24 |
| attention dispatches/token | 12 |
| attention workgroups/token | 288 |
| score LDS | 0 B |

Each lane holds eight Q values and eight output values.  For each selected
slot the shader loads the selected cell, loads the shared KV-head K row,
reduces `Q.K`, updates the exact online state, loads the V row, and updates
the output accumulator.  The independent per-head state is:

```text
m = -INF
l = 0
O[8] = 0 per lane
```

The stable recurrence is:

```text
m_new = max(m, s_i)
alpha  = exp(m - m_new)
beta   = exp(s_i - m_new)
l      = alpha*l + beta
O      = alpha*O + beta*V_i
m      = m_new
```

The online shader is the promoted default.  Setting
`DS4_QWEN_EXPERIMENTAL_QSA_ONLINE=0` retains the old two-pass path for
fallback/debugging.

## Old GQA2 failure and reason to retry after online softmax

The earlier two-pass GQA2 shader paired adjacent query heads but kept a
separate score cache for each head:

```text
score_cache0[2051] + score_cache1[2051]
9216 B -> 17408 B LDS allocation
resident subgroups/SIMD: 4 -> 2
```

That candidate was correct and did share K/V traffic, but lost because the
extra per-head score storage reduced occupancy.  It was not reused here.

Online softmax removes the O(selected) score arrays entirely.  This reopened
the narrower hypothesis that two query heads could share K/V while keeping
only two independent constant-size online states.  The new implementation
therefore tests a different architecture, not a resurrection of the old
shader.

## Online GQA2 design

The new shader is
[`vk_qwen_attention_indexed_online_gqa2.comp`](../../vulkan/shaders/vk_qwen_attention_indexed_online_gqa2.comp),
with wrapper
[`ds4_gpu_qwen_attention_indexed_online_gqa2_tensor`](../../ds4_vulkan.c:7553).
It is selected only by:

```text
DS4_QWEN_EXPERIMENTAL_QSA_ONLINE_GQA2=1
```

The production shader remains untouched and remains the default when that
variable is absent.  The wrapper restricts the candidate to the exact
24Q/2KV/head_dim=256/BF16/non-hybrid geometry.

The pairing is adjacent and stays within the same KV group:

```text
KV head 0: (Q0,Q1), (Q2,Q3), (Q4,Q5), (Q6,Q7), (Q8,Q9), (Q10,Q11)
KV head 1: (Q12,Q13), (Q14,Q15), (Q16,Q17), (Q18,Q19), (Q20,Q21), (Q22,Q23)
```

The grid changes only for the candidate from 24 to 12 workgroups per QSA
layer.  Both heads retain their own Q fragment, `m`, `l`, and `O[8]`.  Only
these are shared:

```text
selected[slot] and common KV address
one K fragment -> score0 and score1
one V fragment -> O0 and O1
```

There is no score cache, no selected-sized replacement buffer, no subgroup
shuffle, no gather, no top-k change, no K/V format change, and no explicit
PIPE2/PIPE3 scheduling.

## Final ACO: production online versus online GQA2

The captures are in
[`artifacts/qsa-online-gqa2-20260905/`](artifacts/qsa-online-gqa2-20260905/).
Both rows below are one compiled workgroup.  For a logical two-head
comparison, the production workgroup is executed twice while GQA2 executes
once.

| final ACO metric | online, 1 Q/WG | online GQA2, 2 Q/WG | delta |
|---|---:|---:|---:|
| SGPR | 108 | 108 | 0 |
| VGPR | 64 | 64 | 0 |
| pre-schedule SGPR | 35 | 37 | +2 |
| pre-schedule VGPR | 34 | 53 | +19 |
| spilled SGPR/VGPR | 0 / 0 | 0 / 0 | 0 |
| LDS | 0 B | 0 B | 0 |
| scratch | 0 B | 0 B | 0 |
| resident subgroups/SIMD | 16 | 16 | 0 |
| code size | 6,048 B | 7,608 B | +25.8% |
| instructions | 1,153 | 1,389 | +20.5% |
| copies | 122 | 141 | +19 |
| branches | 122 | 123 | +1 |
| VALU | 483 | 663 | +37.3% |
| SALU | 184 | 169 | -15 |
| VMEM | 48 | 64 | +16 |
| SMEM | 37 | 37 | 0 |
| VMEM clauses | 48 | 48 | 0 |
| SMEM clauses | 36 | 36 | 0 |
| VOPD | 18 | 55 | +37 |
| ACO latency estimate | 22,544 | 9,690 | not predictive |
| ACO inverse throughput | 2,818 | 1,572 | not predictive |

The candidate's lower ACO latency estimate did not predict the GPU timestamp
and is not a promotion signal.  The physical allocation class stayed healthy,
but the body became materially larger and more VALU/VOPD-heavy.

### Static operation audit

| Assembly operation, one WG | online | online GQA2 | interpretation |
|---|---:|---:|---|
| `global_load_b32`, all static paths | 40 | 48 | both use B32 cache transactions; Q sites double for two heads |
| `global_store_b32` | 8 | 16 | two output vectors are written by the candidate |
| `s_load_b32` | 18 | 18 | scalar selected/control load sites do not grow |
| `s_load_b64` | 19 | 19 | descriptor/BDA load sites unchanged |
| `s_waitcnt` total | 96 | 99 | only a small static increase |
| `s_waitcnt lgkmcnt(0)` | 36 | 36 | unchanged |
| `s_waitcnt vmcnt(0)` | 49 | 42 | candidate also uses 8 `vmcnt(1)` waits |
| `s_waitcnt vmcnt(1)` | 0 | 8 | candidate's two-stream lowering |
| `s_waitcnt_depctr` | 11 | 13 | +2 |
| `v_cvt_f32_f16` | 32 | 32 | BF16 conversion paths remain present |
| `v_add_f32_dpp` | 4 | 8 | two independent score reductions |
| `v_permlanex16_b32` | 1 | 2 | one broadcast/reduction completion per head |
| `v_exp_f32` | 2 | 4 | two independent online softmax states |
| `v_perm_b32` | 0 | 0 | no repack/shuffle network |
| `v_bfe` | 0 | 0 | no bitfield path |
| `ds_load` / `ds_store` | 0 / 0 | 0 / 0 | no LDS state appeared |
| `ds_bpermute` | 0 | 0 | no hidden broadcast path |
| `v_dot4_i32` | 0 | 0 | attention uses F32 BF16 conversion/FMA |

The static total `global_load_b32` count includes the query and alternate
cache-type control-flow paths; it is not a dynamic byte-count claim.  The
active BF16 path has eight K fragment loads and eight V fragment loads per
one-head workgroup.  The candidate has the same eight K and eight V loads in
one paired workgroup, while the conceptual production pair has those streams
twice.  The extra candidate loads are the second Q fragment and the second
output path, as expected.

### Final-ISA proof of physical K/V reuse

The candidate's K fragment is loaded into the registers later consumed by the
paired score FMAs.  In the first active BF16 K path, the eight load sites are
at Assembly lines 344, 394, 444, 494, 544, 594, 644, and 694 in the captured
[`online_gqa2 Assembly`](artifacts/qsa-online-gqa2-20260905/vk_qwen_attention_indexed_online_gqa2_spv_0000000000000000_exec0.Assembly.txt).
The paired dot body uses each loaded K register in two independent FMA
destinations: for example, the adjacent `v_fma_f32` pairs at lines 731–762
multiply the same K registers by the Q0 and Q1 fragments.

The active BF16 V path has eight load sites at lines 815, 868, 921, 974,
1027, 1080, 1133, and 1186.  The subsequent dual-FMAC/VOPD body updates the
two independent output accumulators from the shared V fragment, with separate
softmax factors.  The selected index and common KV address are likewise
computed once in the paired loop; no second selected traversal or hidden
selected-sized storage is present.

This is a real K/V reuse result in final ACO.  It nevertheless does not win
GPU time.

## Focused selected-count A/B

The benchmark was same-session and interleaved.  It used the exact focused
shape: 24 query heads, 2 KV heads, head dimension 256, BF16 K/V, Wave32,
local32, the same selected list and cache contents.  Counts above 65 use a
4,097-row cache so the 2,051 point is the saturated class.  Values are
milliseconds for the complete 24-head fixture.

| selected | online GPU p50 / p95 / min | GQA2 GPU p50 / p95 / min | online host p50 | GQA2 host p50 | p50 change | result |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.002966 / 0.003006 / 0.002926 | 0.003406 / 0.003567 / 0.003326 | 0.031320 | 0.031380 | +14.83% | LOSS |
| 2 | 0.004248 / 0.005851 / 0.004168 | 0.004809 / 0.006372 / 0.004609 | 0.034510 | 0.035040 | +13.20% | LOSS |
| 65 | 0.089730 / 0.090652 / 0.087486 | 0.090732 / 0.091253 / 0.089250 | 0.138392 | 0.138342 | +1.12% | LOSS |
| 512 | 0.672999 / 0.678930 / 0.667548 | 0.697926 / 0.698848 / 0.688428 | 0.721680 | 0.747591 | +3.70% | LOSS |
| 1,024 | 1.343593 / 1.352730 / 1.340868 | 1.394049 / 1.395251 / 1.388719 | 1.393380 | 1.442350 | +3.75% | LOSS |
| **2,051** | **2.692195 / 2.702455 / 2.684220** | **2.790903 / 2.792506 / 2.781365** | **2.792759** | **2.893261** | **+3.67%** | **LOSS** |

The primary saturated point is therefore outside the useful-gain gate.  The
loss is not a noisy p50-only result: p95 is also slower at 2,051 (`2.702455`
to `2.792506 ms`), and the candidate loses at every count.

The clean timing log is
[`ds4-qsa-online-gqa2-focused-clean.log`](artifacts/qsa-online-gqa2-20260905/ds4-qsa-online-gqa2-focused-clean.log).
The capture-session log, which also contains the register dump, is
[`ds4-qsa-online-gqa2-focused.log`](artifacts/qsa-online-gqa2-20260905/ds4-qsa-online-gqa2-focused.log).

## Correctness and safety

The focused harness compared both online and GQA2 outputs to an exact CPU
BF16-cache reference and compared the two GPU outputs directly.  All six
selected counts passed with finite outputs, `pair_max_abs=0`, and maximum
reference errors below `8e-8` in the clean run.

The full synthetic Vulkan attention matrix test was extended to execute the
new primitive.  It passed:

```text
qwen indexed attention ONLINE GQA2 BF16: ref=2.98023224e-08 pair=2.98023224e-08
exit status = 0
```

All 21 online-softmax pathological cases (seven cases × selected counts 1,
65, and 2,051) passed for the online baseline versus GQA2 and CPU reference:

| case | maximum experiment/reference error | result |
|---|---:|---|
| equal | 0 | PASS |
| increasing | 4.76837158e-7 | PASS |
| decreasing | 5.96046448e-8 | PASS |
| late maximum | 0 | PASS |
| very negative | 0 | PASS |
| repeated maximum | 0 | PASS |
| duplicate selected indices | 8.94069672e-8 | PASS |

The cases cover both KV-head groups because the fixture executes all 24 query
heads.  Selected counts 1 and 2 cover the short-loop edges; 65 and 2,051
cover the normal and saturated loops.  The exact pathology log is
[`ds4-qsa-online-gqa2-pathology.log`](artifacts/qsa-online-gqa2-20260905/ds4-qsa-online-gqa2-pathology.log).

There were no spills, scratch allocations, GPUVM faults, `DEVICE_LOST`,
device faults, validation failures, or Vulkan errors.  Since the focused
performance gate failed, a candidate full-model A/B, temperature-0 stream
comparison, and full-model parity run were not started; those are required
only for a candidate that first wins the real saturated focused timing.
The production online path already retains the full-model parity and
temperature-0 evidence recorded in
[`HANDOFF-2026-09-05-qsa-online-softmax.md`](HANDOFF-2026-09-05-qsa-online-softmax.md).

## Promotion decision

The candidate is **quarantined**.  It remains compiled and opt-in for
reproduction/debugging, but the selector is not default-on:

```text
unset DS4_QWEN_EXPERIMENTAL_QSA_ONLINE_GQA2 -> production online shader
DS4_QWEN_EXPERIMENTAL_QSA_ONLINE_GQA2=1 -> quarantined online GQA2
```

The production selector continues to choose
`vk_qwen_attention_indexed_online_spv`.  The old two-pass GQA2 shader is also
unchanged and remains only as its prior quarantined/debug path.  GQA4 was not
implemented because GQA2 failed the required focused timing gate and showed
no resource-class improvement that would justify another grouping level.

## Final single-node QSA authority

The candidate did not run in the full model.  The following are the current
production online controls from the preceding promotion handoff:

| regime | QSA attention | total GPU/token | host/token | generation |
|---|---:|---:|---:|---:|
| c64 / short | ~0.15 ms | ~68.36 ms | ~72.26 ms | ~14.01 t/s |
| saturated selected / 4k | ~32.45 ms | ~101.18 ms | ~105.06 ms | ~8.72 overall / ~9.51 steady t/s |

At saturation, exact QSA online remains the largest single stage, but this
GQA2 result closes the tested zero-LDS K/V-sharing direction.  The online
shader remains the QSA production authority; the candidate does not change
the single-node profile.

## QSA campaign state

| path/experiment | status |
|---|---|
| exact online softmax, one Q/Wave32 WG | **promoted production default** |
| old two-pass GQA2 | quarantined; lost from score-LDS occupancy collapse |
| online GQA2 | quarantined; exact K/V reuse but slower at all counts |
| GQA4 | not implemented; gate did not open |
| compact gather | disproven/unnecessary; production is selected-only |
| selected-slot PIPE2 | closed; lowering/timing did not win |
| deeper PIPE3/PIPE4 | not attempted |

No selector/top-k, radix selection, gather, K/V format, GQA mapping outside
this probe, or other shader family was changed in this task.  QSA work is
now frozen after the exact online promotion and this final GQA2 test.

## Exactly one next task

> **IQ4 K-split / row-replicated architectural rewrite.**

This is the next task, not GQA4 and not another local QSA scheduling patch.
The rewrite should preserve the proven IQ4 packed/PINGPONG/Q8_0/Wave32
properties while testing llama-like K collaboration and four-row reuse.

