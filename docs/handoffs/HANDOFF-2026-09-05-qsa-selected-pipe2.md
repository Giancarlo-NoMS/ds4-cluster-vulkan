# HANDOFF-2026-09-05 — QSA selected-slot PIPE2

Date: 2026-09-05  
Model: Qwen3.8-Flash-Next UD-Q2_K_XL, three GGUF shards  
GPU: AMD Radeon 780M / RADV PHOENIX / GFX1103  
Production shader: `vk_qwen_attention_indexed_mixed_spv`

## Executive result

The one-selected-slot QSA lookahead is **DISPROVEN as a production
optimization** and remains quarantined. The PIPE2 shader is numerically
correct and resource allocation stays in the same nominal class, but the
intended schedule did not survive RADV/ACO: the next selected K/V load is
still emitted after the current `s_waitcnt vmcnt(0)`. The generated program
also expands substantially and loses at every selected count.

```text
QSA_SELECTED_PIPE2 = DISPROVEN (lowering and performance)
promotion          = NO
production         = vk_qwen_attention_indexed_mixed_spv
PIPE2              = quarantined opt-in/debug path only
GQA2/GQA4          = unchanged; not reopened
PIPE3              = not implemented
```

At the saturated focused point of 2,051 selected positions, GPU p50 is
4.676846 ms for production and 4.881274 ms for PIPE2: **+4.3711%**. Since
the focused real-shape gate failed decisively, no full-model PIPE2 timing A/B
was run and no promotion was attempted.

## Production geometry and hot loop

The tested production specialization is:

| parameter | value |
|---|---:|
| query heads | 24 |
| KV heads | 2 |
| query heads per KV head | 12 |
| head dimension | 256 |
| QSA/full-attention layers | 12 |
| selected cap | 2,051 |
| cache type | BF16 K / BF16 V |
| subgroup / local size | Wave32 / 32 |
| query heads per workgroup | 1 |
| grid | 24 WGs/layer |
| attention dispatches | 12/layer/token |
| attention WGs | 288/token |
| score LDS | 9,216 B/WG |

The production K path is selected-only:

```text
selected[slot]
  -> scattered BF16 K address/load
  -> short conversion/F32 dot work
  -> s_waitcnt vmcnt(0)
  -> score reduction
  -> score_cache[slot]
```

The V path performs the analogous second traversal:

```text
score_cache[slot]
  -> selected[slot] / V address
  -> scattered BF16 V load
  -> s_waitcnt vmcnt(0)
  -> exp-weighted F32 accumulation
```

The production final ACO has only a short load-to-consumer window. In the
representative BF16 K sequence, `global_load_b32` is at Assembly line 257,
the consuming `s_waitcnt vmcnt(0)` is at line 262, and the next K load is not
until line 282. The V sequence is analogous: lines 774, 779, and 799. There
is one relevant VMEM operation outstanding before the consuming wait.

Per logical selected slot, both variants still process one selected index and
one complete 256-element BF16 K row in the K pass, followed by one selected
index and one complete 256-element BF16 V row in the V pass. PIPE2 changes
the order of those logical operations, not their byte count. The source
`first_cell` is reused between passes, but the future-slot index/address work
is repeated independently for K and V. The final opcode stream has no symbol
information to split selected-index loads from K/V loads; all are scalar
`global_load_b32` operations. The static total nevertheless rises from 26 to
44, while the representative outstanding-load count remains one.

## PIPE2 design and implementation

The new shader is
[`vk_qwen_attention_indexed_pipe2.comp`](../../vulkan/shaders/vk_qwen_attention_indexed_pipe2.comp).
It is selected only for the production 24Q/2KV/head-dim-256 BF16 path by
`DS4_QWEN_EXPERIMENTAL_QSA_PIPE2=1`; the focused harness uses
`DS4_QWEN_QSA_PIPE2_BENCH_ONLY=1`.

The source primes slot zero, loads slot `N+1` into a separate temporary, then
computes slot `N` and rolls the temporary forward. The same pattern is used
for the V pass. It keeps one query head per workgroup, the 9,216-byte score
cache, the same selected list, and grid 24. It does not change GQA mapping,
top-k, cache format, softmax, or score representation.

The wrapper is restricted to the same production ABI and grid in
[`ds4_vulkan.c`](../../ds4_vulkan.c:7423), and the model selector is in
[`ds4.c`](../../ds4.c:60245). No production call site enables it by default.

## Final RADV/ACO comparison

Captures were taken in one focused Vulkan capture session. Full artifacts are
in [`artifacts/qsa-selected-pipe2-20260905`](artifacts/qsa-selected-pipe2-20260905).

| final ACO metric | production | PIPE2 | delta |
|---|---:|---:|---:|
| SGPR | 108 | 108 | 0 |
| VGPR | 256 | 256 | 0 |
| spilled SGPR/VGPR | 0 / 0 | 0 / 0 | unchanged |
| LDS | 9,216 B | 9,216 B | 0 |
| scratch | 0 | 0 | 0 |
| resident subgroups/SIMD | 4 | 4 | 0 |
| code size | 3,552 B | 6,116 B | +72.2% |
| instructions | 723 | 1,167 | +61.4% |
| copies | 70 | 130 | +85.7% |
| branches | 76 | 131 | +72.4% |
| VALU | 272 | 470 | +72.8% |
| SALU | 149 | 212 | +42.3% |
| VMEM instructions / clauses | 27 / 27 | 45 / 45 | +66.7% |
| SMEM instructions / clauses | 19 / 17 | 27 / 26 | +42.1% / +52.9% |
| VOPD | 1 | 6 | increased |
| ACO latency estimate | 22,078 | 12,004 | not predictive |

Static opcode counts from final Assembly:

| opcode | production | PIPE2 |
|---|---:|---:|
| `global_load_b32` | 26 | 44 |
| `global_store_b32` | 1 | 1 |
| `ds_load_b32` | 2 | 2 |
| `ds_store_b32` | 1 | 1 |
| `s_waitcnt` | 51 | 72 |
| `s_waitcnt vmcnt(0)` | 28 | 40 |
| `s_waitcnt lgkmcnt(0)` | 18 | 27 |
| `s_waitcnt_depctr` | 5 | 5 |
| `v_permlanex16_b32` | 2 | 2 |
| `v_perm_b32` | 0 | 0 |
| `v_bfe*` | 0 | 0 |
| `v_dot4_i32*` | 0 | 0 |
| `ds_bpermute` | 0 | 0 |
| `s_barrier` | 0 | 0 |
| `v_cvt_f32_f16` | 18 | 36 |
| `v_exp_f32` | 2 | 2 |

All final global transactions are scalar `global_load_b32`; neither shader
has a wider K/V transaction. The `global_load_b32` total includes query,
selected-index, K, and V traffic, so the opcode alone cannot attribute every
load to one logical stream. At the source/dataflow level, PIPE2 retains the
same selected-index and K/V logical work; it does not reduce bytes. The final
increase from 26 to 44 is therefore compiler-emitted static load/control
work, not useful latency hiding.

The final Assembly does not establish a clean one-to-one dynamic load mapping
for the extra 18 static loads, so this report does not claim a precise number
of duplicated runtime K/V transactions. It does establish the relevant
negative result: no future K/V load is outstanding at the current consuming
wait, and the extra static load/control paths are accompanied by more waits,
branches, conversions, and code. That is sufficient to reject the variant.

### Lookahead proof from final Assembly

For PIPE2, the first BF16 K sequence is:

```text
257  global_load_b32 v9,  v[14:15], off       # current K
258  s_cmp_eq_i32 ...
259  s_cbranch_scc0 ...
260  BB27
261  v_lshlrev_b32 ...
262  s_waitcnt vmcnt(0)                       # current consumer wait
...
282  global_load_b32 v10, v[12:13], off       # next K candidate
```

The first BF16 V sequence is:

```text
1195 global_load_b32 v4, v[6:7], off          # current V
1197 s_cmp_eq_i32 ...
1198 s_cbranch_scc0 ...
1200 v_lshlrev_b32 ...
1201 s_waitcnt vmcnt(0)                       # current consumer wait
...
1221 global_load_b32 v2, v[4:5], off          # next V candidate
```

Thus the required relation

```text
load(slot N) -> load(slot N+1) -> wait(slot N)
```

does not exist in the lowered hot path. The observed relation remains

```text
load(slot N) -> wait(slot N) -> conversion/compute -> load(slot N+1)
```

The K/V load-to-first-wait distance remains approximately 4–5 instructions,
and only one relevant VMEM operation is outstanding. PIPE2 adds branches and
alternate materialization paths without creating a second useful in-flight
selected load. The two `v_permlanex16_b32` operations and LDS counts are
unchanged; no `ds_bpermute`, `v_bfe`, or integer dot operation appeared.

## Focused same-session A/B

The harness uses 24 query heads, 2 KV heads, head dimension 256, BF16 cache
rows, Wave32/local size 32, and grid 24 for both variants. It runs the exact
same selected list and cache contents. For continuity, the synthetic cache
capacity is 65 rows for selected counts 1/65 and 4,097 rows for the larger
counts; the production attention loop still consumes exactly the requested
selected count. The 2,051-selected point is therefore the selected-saturated
shape, not a claim that the harness allocates the full 32k cache.

| selected | production GPU p50/p95/min (ms) | PIPE2 GPU p50/p95/min (ms) | production host p50 (ms) | PIPE2 host p50 (ms) | PIPE2 / base p50 | result |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.003647 / 0.005010 / 0.003527 | 0.003807 / 0.005370 / 0.003767 | 0.033910 | 0.034191 | 1.043956 | loss |
| 65 | 0.115379 / 0.116181 / 0.113656 | 0.121391 / 0.122192 / 0.120228 | 0.164522 | 0.170742 | 1.052101 | loss |
| 512 | 1.019978 / 1.022623 / 1.014127 | 1.069191 / 1.071235 / 1.063661 | 1.073862 | 1.120933 | 1.048250 | loss |
| 1,024 | 2.037632 / 2.048572 / 2.030258 | 2.134496 / 2.141549 / 2.122633 | 2.134334 | 2.209355 | 1.047538 | loss |
| 2,051 | 4.676846 / 4.718004 / 4.649514 | 4.881274 / 4.996654 / 4.867288 | 4.786314 | 5.018137 | 1.043711 | loss |

The PIPE2 p50 penalty at 2,051 is 0.204428 ms per focused dispatch, or
4.3711%. The loss is present at selected=1 and does not improve with a
longer selected loop; there is no latency-hiding signature.

## Correctness, parity, and safety

- `spirv-val --target-env vulkan1.3` passed for the PIPE2 SPIR-V.
- The focused A/B passed finite output, CPU/reference comparison, and
  baseline-versus-PIPE2 comparison at selected counts 1, 65, 512, 1,024,
  and 2,051. Maximum baseline-versus-PIPE2 difference was zero. Reference
  max-absolute errors were between 0 and `1.86264515e-8`.
- Both KV-head groups are exercised because all 24 query heads are computed;
  selected=1 and selected=2,051 are both covered.
- The expanded Vulkan attention matrix test passed. PIPE2 BF16 reference
  max-absolute error was `2.98023224e-8`, with pairwise difference zero.
- The temperature-0 c64 end-to-end stream passed with identical dumped
  log-probability JSON. Both files have SHA-256
  `fdc7a182746024ad8f4ae5040ec55fea73fdecd92206afb382e9d6b44eabfc0d`.
- The focused, attention-matrix, and stream logs contain no GPUVM,
  `DEVICE_LOST`, device-fault, or Vulkan validation-error marker.
- No full-model PIPE2 A/B was started after the focused performance gate
  failed; therefore no full-model promotion or long-context PIPE2 claim is
  made.

## Production profile controls

The last production profile remains the authority because PIPE2 failed before
the full-model gate:

| regime | production total GPU/token | QSA attention |
|---|---:|---:|
| c64 | approximately 68 ms | tiny |
| 4k and above | approximately 124–128 ms | approximately 55–56 ms |
| 32k | approximately 127.6 ms | approximately 55.85 ms |

The saturated QSA cost is still the architectural long-context hotspot, but
this source-level one-slot scheduling attempt did not improve it. No new
whole-model ranking is inferred from an unpromoted losing shader.

## Decision and exactly one next recommendation

PIPE2 is quarantined. Production remains
`vk_qwen_attention_indexed_mixed_spv`; no selector defaults or QSA geometry
were changed. Do not try PIPE3, PIPE4, GQA4, or another small selected-slot
wait patch based on this result. The nominal resource class stayed healthy,
but the final program expansion and lack of a future load before the wait
make the experiment a failure.

The exactly one next task is:

> **Design and benchmark an online-softmax / streaming selected-attention
> QSA kernel** that removes the separate score-cache traversal while
> preserving exact selected-only semantics.

This is an architectural follow-up, not implemented here. It should
investigate whether eliminating the approximately 9 KB score LDS and fusing
score/value processing can reduce the repeated selected traversal and expose
more independent K/V work. Keep the current production shader as the
fallback and re-audit final ACO before any promotion.
