# HANDOFF-2026-09-10 — Qwen M=1 Routed IQ4_NL Native Vector Parity

Status: diagnostic campaign complete; no production selector change.

The campaign confirmed a real directional IQ4_NL difference, reconstructed the
actual native llama.cpp M=1 selector, and tested one new ds4 execution engine.
The candidate was exact on its fixture but 1.57x slower than the current ds4
kernel.  It is rejected and is not present in the M=1 selector.

The QSA tiled compact-K/V path remains the production default.  Prefill remains
frozen.

## 1. Current production authority

The post-QSA fixed-token ctx2048 authority is:

| runtime | ms/token | tok/s |
|---|---:|---:|
| ds4 | 77.942 | 12.83 |
| llama.cpp | 57.565 | 17.3717 |

The remaining excess is approximately 20.38 ms/token.  Routed IQ4_NL is 48
M=1 down projections per generated token.  The previous directional estimate
was ds4 0.1801 ms/projection versus llama.cpp 0.1350 ms/projection, or about
2.16 ms/token of possible recovery.

The production ds4 selector is
`vk_matvec_iq4_nl_q8_0_selected_rows4_packed` (the packed rows4 variant in
the current build): Wave32, local size 32, four output rows, eight lanes per
output, Q8_0 activation, IQ4_NL packed weights, and integer dot/reduction.

## 2. Native truth recap and authority limitation

The native local llama.cpp selector is `mul_mat_vec_id_iq4_nl_f32`, not the
larger-M `matmul_id_subgroup_iq4_nl_*_f16acc` path.  The native minimal graph
used 10 selected experts, `K=640`, `N=2560`, `M_e=1`, with no perf logger in
the clean timing run.

The new matched-shape fixture measurements are:

| path | p50 GPU/body (ms) | p95 GPU/body (ms) | p50 host (ms) | p95 host (ms) |
|---|---:|---:|---:|---:|
| ds4 F32 -> Q8_0 -> IQ4 rows4 | 0.181224 | 0.182507 | 0.232515 | 0.290527 |
| llama native minimal graph | logger body 0.098827 | logger body 0.334756* | 0.137000 | 0.152000 |

`*` The llama GPU timestamp requires the local Vulkan perf logger.  Its p95 is
heavily synchronization-perturbed and is not authority.  The 101 clean native
host samples had p50 0.137 ms and p95 0.152 ms; the logger run showed p50
0.098827 ms for the native GPU body, but also 202 submits, 202 command buffers,
and 303 sync calls for 101 samples.  The p50 directional body ratio is about
1.83x in llama's favor; the old host-bound estimate was about 1.34x.

This is therefore a strong diagnostic confirmation, not a final production
truth table: both standalone harnesses used a valid deterministic IQ4_NL
fixture.  Exact tensor extraction from the 74-GiB split GGUF and a non-invasive
llama GPU timestamp path were not completed in this campaign.  No model-level
promotion is authorized on fixture data.

## 3. Data and timing contract

The harness contract is the exact routed shape:

* 512 logical experts, 10 selected IDs, one row per selected expert;
* IQ4_NL weights, `K=640`, `N=2560`;
* F32 logical activation and F32 output;
* selected weight bytes: `10 * 2560 * 20 * 18 = 9,216,000`;
* full 512-expert fixture bytes: 471,859,200;
* ds4 Q8_0 activation bytes for ten rows: `10 * 20 * 34 = 6,800`;
* native F32 activation bytes for ten rows: `10 * 640 * 4 = 25,600`;
* output bytes: `10 * 2560 * 4 = 102,400`.

The ds4 complete run placed production Q8_0 preparation and the production
packed rows4 body in one GPU-timestamped command sequence.  Its split was:

| ds4 component | p50 (ms) | p95 (ms) |
|---|---:|---:|
| Q8_0 preparation | 0.001363 | 0.001443 |
| IQ4 body | 0.179782 | 0.180663 |
| complete | 0.181224 | 0.182507 |

Preparation is under 1% of this fixture's complete GPU time; the old body-only
measurement was not hiding a large quantization cost.

The ds4 run used 5 warmups and 51 timed samples.  The native clean run used 10
warmups and 101 timed samples.  Pipelines were warmed before timing.  Both
completed with finite output and return code zero.  The captured dmesg tail has
no new amdgpu GPUVM fault, ring timeout, reset, device-lost, or submission
ENOMEM marker.

**Data caveat:** the IQ4 bytes in this particular matched-shape run are a
valid synthetic fixture, not selected rows copied from a real Qwen layer.  The
previous native truth run has the same limitation.  This is why the result is
used to reject the candidate, not to claim a final model A/B gain.

Artifacts and raw logs are in
[`artifacts/qwen-iq4-native-vector-parity-20260910/`](artifacts/qwen-iq4-native-vector-parity-20260910/).

## 4. Actual llama.cpp M=1 selector

`ggml_vk_use_mul_mat_vec_id()` selects the vector path when `ids->ne[1] <= 8`
and the source is F32/F16/quantized.  For this graph `ids` has one row, so
`ggml_vk_mul_mat_vec_id_q_f16()` creates `mul_mat_vec_iq4_nl_f32`.

The runtime specialization is `BLOCK_SIZE=64`, `NUM_ROWS=4`,
`NUM_COLS=1`, subgroup size 64, and workgroup denominator `[4,1,1]`.
Consequently the exact grid is:

```
ceil(N / 4) * selected = ceil(2560 / 4) * 10 = 6400 workgroups
```

The prompt's earlier “one output per workgroup” description is not consistent
with the local source or final ACO.  The native M=1 shader is **four rows per
Wave64 workgroup**, with all 64 lanes contributing to each row.  Each lane has
four row accumulators (`temp[NUM_COLS][NUM_ROWS]`), and `subgroupAdd` reduces
each row across the full Wave64.  Expert selection is `data_ids[WGID.y]`.

There is no WMMA, no dot instruction, and no `s_barrier` in the final native
binary.

## 5. Work and ownership comparison

| property | ds4 production | llama native | diagnostic candidate |
|---|---|---|---|
| wave/local size | Wave32 / 32 | Wave64 / 64 | Wave64 / 64 |
| rows per workgroup | 4 | 4 | 4 |
| output ownership | 8 lanes/output, clustered-8 | all 64 lanes/output, K-split | 16 lanes/output, clustered-16 |
| workgroups/projection | 640 x 10 = 6,400 | 640 x 10 = 6,400 | 640 x 10 = 6,400 |
| activation | Q8_0, staged in LDS | F32, direct vector loads | Q8_0, staged in LDS |
| weight decode | integer/dot4 path | F32 dequant/codebook path | integer/dot4 path |
| LDS role | activation and packed weight staging | 16-value IQ4 codebook (64 B logical; 1,024 B allocation) | activation and packed weight staging |

Both production paths launch the same number of workgroups.  The native win is
not a raw dispatch-count win.

For native K partitioning, `K_PER_ITER=8` and `BLOCK_SIZE=64`.  At `K=640`,
all 64 lanes execute the first 512 K values and lanes 0..15 execute the final
128 values.  A lane therefore handles 8 or 16 values per row, while keeping
four row accumulators.  The ds4 rows4 mapping gives each of eight lanes per
row 4 values per 32-value block over 20 blocks, or 80 values per output row
lane.  Native turns the long per-row serial chain into two K-split passes and
uses the same activation vector for all four rows.

## 6. Native IQ4_NL execution reconstruction

The local source (`ggml-vulkan/vulkan-shaders/mul_mat_vec.comp` and
`mul_mat_vec_base.glsl`) performs the following:

1. `get_offsets()` obtains the selected expert ID from `data_ids[WGID.y]` and
   computes the expert weight and output offsets.
2. Each Wave64 lane computes `col = i*64 + 8*tid`.
3. `dequantize4()` is called twice per 8-value unit.  IQ4_NL uses a 16-entry
   nonlinear codebook, an F16 scale, nibble extraction, and F32 FMA/dot
   accumulation.
4. The activation is loaded as vector F32 values and reused by all four row
   accumulators in that thread.
5. A full-subgroup reduction writes the four row outputs.

The final RADV/ACO confirms the specialization:

| metric | llama native |
|---|---:|
| Wave / local | 64 / 64 |
| SGPR / VGPR | 108 / 40 |
| LDS / scratch | 1,024 B / 0 |
| resident subgroups/SIMD | 24 |
| instructions / code | 4,085 / 21,116 B |
| VMEM / SMEM | 204 / 67 |
| VALU / SALU / VOPD | 2,167 / 320 / 0 |
| WMMA / dot | 0 / 0 |
| barriers | 0 `s_barrier` |

The 1,024-B reported LDS allocation is an allocation quantum; the useful
native table is 16 F32 codebook values (64 B).  Native does not stage the
activation or packed weights through LDS.

## 7. Current ds4 ACO and dynamic-work interpretation

The current production packed rows4 ACO is:

| metric | ds4 production |
|---|---:|
| Wave / local | 32 / 32 |
| SGPR / VGPR | 108 / 64 |
| LDS / scratch | 1,024 B / 0 |
| resident subgroups/SIMD | 16 |
| instructions / code | 482 / 2,552 B |
| VMEM / SMEM | 19 / 14 |
| VALU / SALU / VOPD | 176 / 136 / 12 |
| dot | integer `dotPacked4x8` contract |

Static instruction count is not dynamic-work authority.  The native binary is
large because it contains aggressively unrolled vector/dequant paths and
addressing.  Its steady loop has only the two K passes described above and
long independent FMA chains.  ds4 has fewer instructions but revisits 20
quant blocks, performs activation/weight LDS staging, and has short load-to-use
windows around its waits.  The native path does not do less arithmetic: it
does more F32 decode/FMA work per row but exposes it with wider vector loads and
more independent K work.

This is a transaction-shape and latency-hiding explanation, not a DRAM
saturation claim.  No hardware bandwidth counter was available in this run.

## 8. IQ4_NL decode and activation comparison

An IQ4_NL block is 18 bytes: one F16 scale plus 16 packed bytes containing 32
nibbles.  Both paths use the same nonlinear codebook conceptually.

* ds4 converts the Q8_0 activation and IQ4 bytes into a dot-compatible packed
  representation, stages activation/weight data in LDS, performs a dot4, then
  applies the block scales and clustered reduction.
* llama keeps the logical F32 activation, loads vectors directly, extracts
  nibbles, looks up the 16-value codebook from its small LDS table, and runs
  F32 FMA chains.  The activation load is shared by the four row accumulators
  in each lane.

The Q8_0 preparation split above is only about 1.36 microseconds.  Therefore
the observed difference is not explained by a large standalone quantizer; it
is primarily the consumer's transaction shape, register reuse, codebook/decode
schedule, and K-parallel reduction.

## 9. One candidate hypothesis

Exactly one benchmark candidate was built:

> Preserve ds4's exact Q8_0/IQ4 integer semantics, but use a Wave64 rows4
> workgroup with K-parallel ownership (16 lanes per output) and clustered-16
> reduction.

This is not the closed old rows1 kernel: it retains four output rows per
workgroup, uses a different wave and K ownership, and keeps the production
packed quant contract.  It intentionally does **not** add WMMA or change the
selected expert graph.

The benchmark-only shader is
`vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_wave64_rows4.comp`; it is not
referenced by the normal M=1 selector.

## 10. Candidate result and correctness

The exact-shape run used 5 warmups and 51 timed GPU samples:

| path | GPU p50 (ms) | GPU p95 (ms) | host p50 (ms) | host p95 (ms) |
|---|---:|---:|---:|---:|
| current rows4 control | 0.179822 | 0.181064 | 0.230044 | 0.233725 |
| Wave64 rows4 candidate | 0.283138 | 0.284460 | 0.332426 | 0.337017 |

Candidate/control speedup is **0.6351x**; equivalently the candidate is
approximately **1.574x slower**.  It fails the `>1.10x` hard gate
immediately.

The candidate output was exact against the control fixture:

```
max_abs = 0
RMS     = 0
nonfinite = 0
```

This is a single valid fixture witness, not a multi-layer model witness.

## 11. Candidate final ACO

| metric | current ds4 | native llama | candidate |
|---|---:|---:|---:|
| Wave / local | 32 / 32 | 64 / 64 | 64 / 64 |
| rows / output lanes | 4 / 8 | 4 / 64 K-split | 4 / 16 |
| SGPR / VGPR | 108 / 64 | 108 / 40 | 108 / 32 |
| LDS / scratch | 1,024 / 0 | 1,024 / 0 | 1,024 / 0 |
| resident subgroups/SIMD | 16 | 24 | 32 |
| instructions / code | 482 / 2,552 B | 4,085 / 21,116 B | 265 / 1,336 B |
| VMEM / SMEM | 19 / 14 | 204 / 67 | 8 / 10 |
| VALU / SALU / VOPD | 176 / 136 / 12 | 2,167 / 320 / 0 | 86 / 76 / 0 |
| WMMA / dot | no WMMA; dot4 | none | no WMMA; dot4 |

The candidate's low register count and high nominal occupancy did not help.  It
still performs the ds4-style LDS staging and integer contract, so changing the
wave/remap alone does not recreate the native direct-vector schedule.

## 12. Causal conclusion

The surviving explanation is:

1. Native and ds4 launch the same 6,400 workgroups per projection; dispatch
   multiplicity is not the advantage.
2. Native uses all Wave64 lanes to split K for each of four rows, with short
   K passes and four independent accumulators per lane.
3. Native issues direct F32 activation vectors, keeps them in registers across
   the four rows, and uses a small LDS codebook rather than staging every
   activation/weight block through LDS.
4. Native's lower VGPR pressure (40 vs 64) allows 24 resident subgroups/SIMD
   versus ds4's 16, improving latency hiding.
5. The exact-Q8 Wave64 candidate still loses, proving that wave size, row
   remapping, and occupancy are insufficient by themselves.  A faithful native
   numerical/transaction contract would require direct F32 vector staging and
   a different IQ4 decode schedule; that is a separate numerical-risk
   experiment, not authorized here.

Static ISA size is therefore not the right optimization target.  The evidence
supports wider/coalesced transactions, register reuse, short K-parallel
dependency chains, and native decode scheduling as the combined cause.

## 13. Integration and model validation decision

**Rejected.**  The candidate fails the microbench gate and was never connected
to the production selector.  Consequently there was no model trajectory,
router witness, five-pair full decode A/B, fixed-token post-integration run,
stress run, or prefill regression to report.  The current production IQ4
rows4 path is unchanged and remains the rollback/default path.

No WMMA, F32-direct, Q8_1, rows1/rows2, or second IQ4 geometry was started.

## 14. Updated opportunity view

| family | current evidence | clean recoverable opportunity | decision |
|---|---|---:|---|
| IQ4_NL routed down | native directional gap survives at fixture p50; candidate fails | 2.16 ms/token host-directional; up to ~3.95 ms/token from perturbed GPU-body p50 | close further geometry work; exact-GGUF truth remains a measurement caveat |
| IQ2_XS routed gate/up | native truth approximately parity | ~0 | closed |
| QSA compact/tiled | already production default | already banked | frozen |
| GDN / HC / residual families | not reprofiled in this campaign | unknown | rank only after fresh full-model differential |

The clean candidate saving is zero because the only tested candidate is slower;
the directional IQ4 opportunity is not an integration claim.  The full-model
gap remains approximately 20.38 ms/token at ctx2048.

## 15. Validity and artifact ledger

All reported microbench processes completed successfully with Vulkan execution,
finite outputs, and no CPU fallback.  Pipeline compilation was outside timed
samples.  The native logger run is explicitly diagnostic because it inserts
extra submits/waits; its p95 is excluded from authority decisions.

Relevant artifacts:

* `native-iq4-clean-new.log` — clean native host timing;
* `native-iq4-logger-101.log`, `native-iq4-gpuvals.txt` — diagnostic native GPU
  timestamps and parsed 101-sample values;
* `iq4-complete-run6.log` — ds4 F32-to-Q8_0-to-IQ4 complete timestamps;
* `iq4-wave64-q8.log` — candidate A/B and exactness witness;
* `mul_mat_vec_id_iq4_nl_f32_exec0.*` — native final ACO/ISA;
* `iq4_wave64_q8_rows4_candidate_*.{stats,ACO_IR,Assembly}` — candidate ACO;
* `ds4-production-iq4.stats.txt` — current production ACO summary;
* `AUDIT-2026-09-03-qwen-iq4-final-isa-gap-v3.md` — detailed prior ISA audit.

## 16. Q4_K_XL portability

The exact Q8_0/IQ4_NL candidate is quant-format-specific and is not a Q4_K_XL
promotion.  The reusable execution lessons are architecture-level:

* make K parallelism explicit at M=1;
* preserve useful multi-row activation reuse;
* prefer wide aligned vector transactions and long independent arithmetic
  chains over short load/use loops;
* treat codebook/decode representation and register lifetime as part of the
  kernel contract.

Those lessons can be retested for future Q4_K/Q5-family kernels, but no claim
of direct shader portability is made.

## 17. Exactly one next recommendation

Run one fresh **post-IQ4 full-model ds4-vs-llama differential profile** at
ctx128 and ctx2048, with exact-GGUF IQ4 data/timing used as the first validity
check, then select the largest remaining absolute excess-ms family.  Do not
start another IQ4 geometry sweep or production integration before that profile.
