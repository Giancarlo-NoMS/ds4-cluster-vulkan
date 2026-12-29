# HANDOFF-2026-09-05 — IQ4 K-split / row-replicated experiment

## Result

The Wave32 K-split/row-replicated IQ4 experiment is quarantined. It is numerically correct and the intended four-row accumulator structure survived RADV/ACO, but the final kernel is substantially slower than the current PACKED production shader:

| real-shape GPU p50 | us/dispatch |
| --- | ---: |
| PACKED production | 177.778 |
| Wave32 K-split rows4 | 348.141 |

The candidate is **1.958x slower**. It fails the focused performance gate, so it was not promoted and was not run through a full-model candidate A/B. No Wave64 candidate was opened: the Wave32 result did not validate the architecture as a controlled, resource-sane improvement.

Production remains:

`vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv`

The next phase is **TP-EP**. No further single-node shader optimization is recommended in this handoff.

## Current production architecture

The current production shader is the promoted IQ4 PACKED/PINGPONG path:

- native GGUF IQ4_NL, including the 18-byte block layout;
- Q8_0 activations;
- Wave32, `local_size_x = 32`;
- four output rows per workgroup;
- one 8-lane cluster per output row;
- packed IQ4 data staged in LDS;
- one-block lookahead/double-buffer scheduling;
- `dotPacked4x8EXT` and clustered Wave32 reduction;
- selected-expert addressing and production ABI unchanged.

For lane `lane`:

```text
cluster = lane >> 3       // 0..3, output row within the workgroup
sublane = lane & 7        // 0..7, K contribution within that row
row     = workgroup_x*4 + cluster
```

Thus eight lanes contribute to each row, not all 32 lanes. A Q8_0 block is staged once into activation LDS and read by each row cluster. Each row has its own weight stream, dequantization, dot and scalar accumulator. The four rows share the activation staging and scheduling machinery, but the K contribution and row-weight/dequant work are duplicated across the four clusters.

The production shape used for the experiment was:

```text
K = 640
out_dim = 2560
Q8_0/IQ4 blocks per row = 20
selected experts/slots = 10
Wave32 / local32
rows/WG = 4
grid = 640 x 10
48 production dispatches/token
```

## Architectural reference

The captured llama.cpp reference is materially different:

| Property | DS4 production/candidate | llama reference |
| --- | --- | --- |
| wave/subgroup | Wave32 | Wave64 |
| rows/WG | 4 | 4 |
| K collaboration | production: 8 lanes/row; candidate: full Wave32 per row contribution | full subgroup for each row |
| row state | production: one row accumulator per active lane; candidate: `acc0..acc3` | four row accumulators/thread |
| activation | Q8_0 integer path | F32 activation |
| IQ4 path | native IQ4_NL, packed LDS, integer dot | LUT-only LDS/FMA-style path |
| block layout | native 18-byte GGUF blocks | different/reference transaction organization |
| reduction | cluster-8 production reduction; full-Wave32 candidate reductions | reference-specific full-subgroup reductions |

The reference's roughly 98–99 us/dispatch is evidence of a different execution geometry, not a target latency or a correctness authority. The fresh DS4 production baseline is about 177.8 us/dispatch, or approximately 1.80–1.82x the 98–99 us reference (about 79 us absolute gap). The experiment does not isolate which of wave size, datatype, transaction layout, dequantization, or reduction accounts for that gap.

## Wave32 K-split design

The opt-in shader is:

`vk_matvec_iq4_nl_q8_0_selected_ksplit_rows4`

with selector:

`DS4_QWEN_EXPERIMENTAL_IQ4_KSPLIT=1`

The production shader and selector remain unchanged. The candidate changes the lane interpretation to:

```text
part    = lane >> 3       // four K partitions
sublane = lane & 7
row0    = workgroup_x*4
```

All 32 lanes participate in each row's K traversal. Each lane retains four independent row accumulators:

```text
acc0, acc1, acc2, acc3
```

For a K partition, one Q8_0 activation fragment is decoded once and supplied to four `dotPacked4x8EXT` expressions, one for each row's IQ4 weights. Each row has its own native IQ4 weight staging and scale/dequant path. The candidate uses two group buffers so a following four-block group can be staged while the current group is consumed; this is the minimum buffering needed by the partitioned geometry and is not a new PIPE3/PIPE4 queue.

The candidate preserves:

- Q8_0 quantization and activation semantics;
- native IQ4_NL layout and expert offsets;
- packed IQ4 LDS representation;
- integer dot path;
- Wave32 and four rows/WG;
- output ordering and arithmetic;
- production grid and ABI.

It does not use subgroup broadcast/shuffle, Wave64, F32 activation, a model repack, a kvalues rewrite, or a new weight transaction format.

## Fresh final ACO comparison

Artifacts from the same build/toolchain and capture are in:

- [production ACO stats](artifacts/qwen-iq4-ksplit-20260905/IQ4_KSPLIT_BASELINE_PACKED_rows4_0000000000000000_exec0.stats.txt)
- [production ACO assembly](artifacts/qwen-iq4-ksplit-20260905/IQ4_KSPLIT_BASELINE_PACKED_rows4_0000000000000000_exec0.Assembly.txt)
- [candidate ACO stats](artifacts/qwen-iq4-ksplit-20260905/IQ4_KSPLIT_W32_ROWS4_0000000000000000_exec0.stats.txt)
- [candidate ACO assembly](artifacts/qwen-iq4-ksplit-20260905/IQ4_KSPLIT_W32_ROWS4_0000000000000000_exec0.Assembly.txt)
- [candidate ACO IR](artifacts/qwen-iq4-ksplit-20260905/IQ4_KSPLIT_W32_ROWS4_0000000000000000_exec0.ACO_IR.txt)

The important resource and code-size deltas are:

| metric | PACKED production | Wave32 K-split | change |
| --- | ---: | ---: | ---: |
| SGPR | 108 | 108 | unchanged |
| VGPR | 64 | 80 | +25% |
| spilled SGPR/VGPR | 0 / 0 | 0 / 0 | pass |
| LDS | 1,024 B | 3,072 B | 3.0x |
| scratch | 0 | 0 | pass |
| resident subgroups/SIMD | 16 | 11 | -31% |
| code size | 2,552 B | 11,520 B | 4.51x |
| instructions | 482 | 2,098 | 4.35x |
| copies | 106 | 343 | 3.24x |
| branches | 25 | 91 | 3.64x |
| VALU | 176 | 1,096 | 6.23x |
| SALU | 136 | 386 | 2.84x |
| VMEM | 19 | 62 | 3.26x |
| SMEM | 14 | 37 | 2.64x |
| VOPD | 12 | 35 | 2.92x |
| VMEM clauses | 12 | 40 | 3.33x |
| latency | 4,355 | 9,119 | 2.09x |
| inverse throughput | 791 | 3,631 | 4.59x |
| `s_waitcnt` | 24 | 69 | 2.88x |

The ACO static opcode counts are below. These are static sites in the compiled loop/body, not a claim that the logical matrix performs four times as many mathematical K blocks; the candidate has four explicit row expressions and more replicated staging/control paths.

| opcode/site count | PACKED production | Wave32 K-split |
| --- | ---: | ---: |
| `global_load_i8` | 2 | 8 |
| `global_load_u8` | 8 | 32 |
| `global_load_u16` | 4 | 18 |
| `global_load_b32/b64/b128` | 0 | 0 |
| `global_store_b32` | 1 | 4 |
| `ds_load_b32` | 3 | 2 |
| `ds_load_b64` | 2 | 8 |
| `ds_store_b32` | 9 | 21 |
| `ds_store_b128` | 0 | 2 |
| `v_perm_b32` | 6 | 18 |
| `v_bfe_u32` | 8 | 32 |
| `v_dot4_i32_iu8` | 1 | 4 |
| `v_add_nc_u32_dpp` | 3 | 0 |
| `v_add_f32_dpp` | 0 | 16 |
| `v_permlanex16_b32` | 0 | 4 |

The ACO IR independently reports three barriers and one reduction in the production body versus three barriers and four reductions in the candidate. The candidate's four `v_dot4_i32_iu8` sites are visible at ACO IR lines 2653, 3127, 3601 and 4075. The four full-Wave32 reduction tails each contain the expected DPP sequence and a `v_permlanex16_b32`; the production path uses the compact cluster-8 DPP reduction.

### Activation versus weight traffic

The source/shared offsets and final ACO show that both categories expanded:

- production Q8_0 activation: one byte load per lane into the scalar `sx_q[slot][lane]` representation, then LDS reads and `v_perm`/bit assembly for the row cluster;
- candidate Q8_0 activation: each K partition stages its four-byte fragment into `sx_q[slot][part]`, and the resulting `xbits` virtual value is used as the second operand at all four dot sites;
- production IQ4: each 8-lane row cluster stages its native qs payload and scale into the packed `sw_qpack`/`sw_d` representation;
- candidate IQ4: four row weight streams are staged for each of four K partitions, with two group slots. The ACO expands the helper calls into repeated byte/word loads, unpacking, branches and LDS materialization.

The static ACO does not carry source-level names for each LDS instruction, so aggregate `ds_*` counts cannot be assigned perfectly by opcode alone. The shared offsets in the IR identify the activation region and the `sw_qpack`/scale regions; the aggregate result is unambiguous: the candidate has substantially more LDS traffic, more byte/word global-load sites, more permutations and more bit-field extraction. There is no reduction in logical activation bytes per K traversal or in output-row traffic.

### Four-row reuse and accumulator proof

The intended structural properties did survive lowering:

1. `part = lane >> 3` makes every lane participate in a K partition rather than assigning a cluster to one output row.
2. One `xbits` value is computed for the partition. The four final `v_dot4_i32_iu8` sites use the same activation virtual register as their second operand.
3. Four independent accumulator chains are present, one for each row, followed by four separate `p_reduce op:fadd32 cluster_size:32` reductions.
4. The assembly has four independent full-Wave32 reduction groups and four output stores.

Therefore this is not a source-only reuse claim: common activation data reaches four row dot expressions, and four row accumulators are present in final ACO. However, the cost of constructing and staging the four row/partition streams overwhelms that reuse. The current group represents four K partitions × four row-weight streams, or 16 logical row/partition streams, with the other double-buffer slot available for the next group. ACO does not produce a compact queue of four efficiently overlapped memory streams; it emits expanded sequential helper/control paths with frequent waits and barriers.

### Load/wait scheduling

The candidate's first activation staging sequence issues the byte loads and a scale load, then reaches `s_waitcnt vmcnt(0)` after only a handful of useful address/materialization instructions (assembly lines 86–97 in the captured file). Weight staging has the same short-clause character: row d/qs loads are followed by short waits and LDS materialization, with later `vmcnt(2)`/`vmcnt(0)` waits around the helper-generated paths.

The production PACKED shader also uses short waits, but its compact body has only 24 static waits and 482 instructions. The candidate raises this to 69 waits and 2,098 instructions without establishing a stable multi-row outstanding-load schedule. The four row streams are logically independent, but ACO largely serializes their expanded staging/decode/control work. The result is not bandwidth evidence: no hardware bandwidth counters were collected, so the classification is based on ISA shape and timestamps, not a claim of DRAM saturation.

## Focused real-shape A/B

The benchmark was run in one session with interleaved baseline and candidate dispatches. It used the production selected-expert shape, native layouts, varied Q8_0 values and IQ4 nibbles/scales, 10 selected slots and the production `640 x 10` grid.

Command/capture details are in [the focused capture log](artifacts/qwen-iq4-ksplit-20260905/ksplit-focused-capture.log). The focused benchmark implementation is in `tests/test_qwen_vk_microbench.c` under `DS4_QWEN_IQ4_KSPLIT_BENCH_ONLY`.

| variant | host p50 | host p95 | host min | GPU p50 | GPU p95 | GPU min | max_abs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PACKED production | 0.228183 ms | 0.289173 ms | 0.216593 ms | 177.778 us | 180.423 us | 176.095 us | 0 |
| Wave32 K-split rows4 | 0.401655 ms | 0.419505 ms | 0.386874 ms | 348.141 us | 353.071 us | 346.418 us | 0 |

The candidate GPU p50 ratio is `1.958296`; p95 ratio is `1.956908`. The candidate loses by about 170 us/dispatch, not by measurement noise. It is approximately 3.53x the historical 98.5 us llama reference.

The focused CPU integer reference and production-vs-candidate comparison both reported `max_abs=0` for the tested fixture. The test used multiple selected experts, varied activation/weight values and scales, and deterministic repeated comparisons. The production dimensions are divisible by four; the shader contains final-row guards for non-multiple-of-four output dimensions, but no separate odd-output performance run was needed after the decisive real-shape loss. No out-of-range write was observed.

## Correctness and safety

Passed for the focused candidate:

- CPU/reference comparison;
- production-vs-candidate exact output comparison (`max_abs=0`);
- deterministic repeated dispatches;
- native IQ4/Q8_0 arithmetic and selected-expert addressing;
- zero spilled SGPRs and VGPRs;
- zero scratch;
- no GPUVM fault;
- no `DEVICE_LOST`;
- no Vulkan validation/device-fault marker in the capture.

The candidate did not pass the performance gate, so a full-model candidate parity/profile was not run. The production-only c64 and 4k runs below completed without GPUVM, `DEVICE_LOST`, device-fault or validation errors.

## Wave64 gate

The Wave64 gate is **closed**.

The instruction allowed Wave64 only if the Wave32 result either won meaningfully or clearly validated the architecture while exposing a limitation plausibly solved by 64 lanes. This result is a clean correctness result but not an architecture validation suitable for that gate: it is 1.96x slower, expands code 4.5x, expands instructions 4.35x, raises waits from 24 to 69, raises LDS from 1 KiB to 3 KiB, and reduces resident subgroups/SIMD from 16 to 11.

No Wave64 candidate was compiled or benchmarked. No Wave64 result should be inferred from the llama reference. Both the Wave64 implementation and further Wave32 variants are deferred to the TP-EP phase, if still relevant after distributed profiling.

## Promotion/quarantine decision

`IQ4_KSPLIT_ROWS4_W32 = DISPROVEN for this implementation / QUARANTINED`

The candidate remains available behind `DS4_QWEN_EXPERIMENTAL_IQ4_KSPLIT=1` for diagnosis, but it is not a production selector and must not be enabled in benchmarks or model runs used as authority. The promoted production fallback/default remains the PACKED/PINGPONG shader.

The loss is primarily a mixed execution-geometry implementation/lowering failure:

- the four-row activation reuse survives;
- the four independent accumulators and four full-wave reductions survive;
- but four row-weight streams across four K partitions multiply byte/word staging and reconstruction;
- `v_perm` and `v_bfe` rise 3x/4x;
- VMEM/SMEM clauses and waits rise substantially;
- reduction/control work becomes much larger;
- LDS rises and occupancy falls.

This does not prove that every llama-like architecture is impossible on DS4, but it does prove that this narrow Wave32 translation is not a controlled production optimization. The current local IQ4 representation campaign remains exhausted; no KVALUES, PIPE2-B, PIPE3, activation-format, or weight-transaction experiment was reopened.

## Fresh production profiles

After classifying the candidate, production was run with the experimental selector unset. The model was:

`/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf`

### c64 / short context

Steady host token timings at positions 2–7 averaged approximately **72.35 ms/token**. The stage timestamp sum was approximately **68.2 ms/token**, reported as **~68.3 ms/token GPU** for the fresh profile. Generation was **13.76 t/s** in this run.

| rank | path | GPU ms/token | us/dispatch | dispatches/token | % total GPU |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | GDN Q5 q5w | 9.78 | 139.71 | 70 | 14.3% |
| 2 | routed IQ4 PACKED | 8.41 | 175.25 | 48 | 12.3% |
| 3 | routed IQ2 packed activation | 7.47 | 79.44 | 94 | 10.9% |
| 4 | GDN Q6 q6w | 6.53 | 181.38 | 36 | 9.6% |
| 5 | shared Q5 gate/up | 4.43 | 94.26 | 47 | 6.5% |
| 6 | logits Q4 | 3.39 | 3390.28 | 1 | 5.0% |
| 7 | HC FFN `matvec_q8_0` | 3.16 | 32.92 | 96 | 4.6% |
| 8 | HC attention `matvec_q8_0` | 3.15 | 32.77 | 96 | 4.6% |
| 9 | MoE F32 paths | 2.51 | 26.17 | 96 | 3.7% |
| 10 | QSA projection Q5 | 2.45 | 204.27 | 12 | 3.6% |
| 11 | GDN recurrence | 2.16 | 59.89 | 36 | 3.2% |
| 12 | HC FFN RMS | 1.74 | 36.29 | 48 | 2.5% |
| 13 | HC attention RMS | 1.73 | 36.13 | 48 | 2.5% |
| 14 | QSA projection Q6 rows4 | 1.53 | 63.64 | 24 | 2.2% |
| 15 | GDN conv | 1.49 | 41.41 | 36 | 2.2% |
| 16 | QSA output Q5 | 1.24 | 103.33 | 12 | 1.8% |

### 4k / saturated selected attention

The real 4k prefill/decode run reached 4,096 context tokens. Steady host timings for the post-frontier tokens averaged approximately **105.20 ms/token**. The stage timestamp sum was approximately **101.3 ms/token GPU**. Generation was **8.40 t/s overall** and **9.50 t/s steady**.

| rank | path | GPU ms/token | us/dispatch | dispatches/token | % total GPU |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | QSA online attention | 32.49 | 2707.44 | 12 | 32.1% |
| 2 | GDN Q5 q5w | 9.83 | 140.43 | 70 | 9.7% |
| 3 | routed IQ4 PACKED | 8.42 | 175.50 | 48 | 8.3% |
| 4 | routed IQ2 packed activation | 7.47 | 79.48 | 94 | 7.4% |
| 5 | GDN Q6 q6w | 6.55 | 182.05 | 36 | 6.5% |
| 6 | shared Q5 gate/up | 4.44 | 94.45 | 47 | 4.4% |
| 7 | logits Q4 | 3.46 | 3436.73 | 1 | 3.4% |
| 8 | HC attention `matvec_q8_0` | 3.17 | 33.03 | 96 | 3.1% |
| 9 | HC FFN `matvec_q8_0` | 3.15 | 32.86 | 96 | 3.1% |
| 10 | QSA projection Q5 | 2.45 | 204.58 | 12 | 2.4% |
| 11 | GDN recurrence | 2.17 | 60.33 | 36 | 2.1% |
| 12 | QSA output Q5 | 1.28 | 106.32 | 12 | 1.3% |

The 4k ranking confirms that IQ4 is not the largest path in the saturated regime; QSA online attention dominates there. QSA is frozen for this single-node campaign, and the IQ4 architectural candidate does not justify reopening it.

## Final single-node production baseline

| family/stage | c64 GPU ms/token | 4k GPU ms/token |
| --- | ---: | ---: |
| routed MoE aggregate | ~24.73 | ~24.77 |
| GDN aggregate (`attn_gdn`) | ~21.81 | ~21.89 |
| QSA aggregate (projection + output + indexer/select + attention) | ~6.08 | ~38.98 |
| HC attention + HC FFN | ~11.51 | ~11.55 |
| total GPU timestamp | ~68.3 | ~101.3 |
| host token time | ~72.35 | ~105.20 |
| generation | 13.76 t/s | 8.40 overall / 9.50 steady |

Current production shader selections are:

- IQ4 routed down: `vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv`;
- IQ2 selected rows4: packed-activation default;
- Q5 rows4: packed activation plus q5w default;
- Q6 rows4: packed activation plus q6w default;
- shared gate/up: `vk_shared_gate_up_q5_k_swiglu_split_weights_spv`;
- QSA attention: `vk_qwen_attention_indexed_online_spv`;
- HC generic Q8_0 matvec: production rows1 mapping;
- HC rows2: quarantined;
- QSA compact gather, GQA2/GQA4, selected PIPE2, and online-GQA2: closed/quarantined;
- IQ4 K-split rows4 Wave32: quarantined;
- no Wave64 K-split candidate was opened.

## Single-node campaign closure

Promoted single-node techniques remain:

- IQ4 packed LDS representation and one-block PINGPONG latency hiding;
- Q5/Q6/IQ2 packed Q8 activation-LDS representations;
- Q5 packed weight words and Q6 packed weight words where promoted;
- shared gate/up split-weight production path;
- exact QSA online-softmax streaming attention.

Explicitly closed or deferred:

- IQ4 KVALUES compact-constant cleanup;
- IQ4 PIPE2-B and deeper PIPE3 scheduling;
- IQ4 packed Q8_0 activation cleanup after no useful result;
- HC rows2 activation-reuse shader;
- QSA compact gather, GQA grouping, selected PIPE2 and further local scheduling;
- QSA online-GQA2;
- IQ4 Wave64 and further K-split variants;
- any new IQ4 transaction-width or dequant-LUT rewrite;
- all QSA selector/GQA/prefetch/online-softmax follow-ups;
- Q6/Q5/IQ2 follow-up work not already promoted.

The single-node baseline is now frozen for distributed work. **Next phase: TP-EP.**

