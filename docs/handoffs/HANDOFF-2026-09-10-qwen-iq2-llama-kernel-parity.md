# Qwen M=1 IQ2_XS llama.cpp kernel-parity campaign

Date: 2026-09-10  
Device: AMD Radeon 780M / GFX1103, RADV Vulkan  
Model: Qwen3.8-Flash-Next UD-Q2_K_XL  
Status: **NO-GO for the one tested ds4 parity architecture; no production change**

This campaign kept prefill frozen and kept the QSA tiled compact-K/V path as
the M=1 production default. It reconstructed the local llama.cpp
`MUL_MAT_ID` subgroup path, built one genuinely different Wave64/LDS/WMMA
diagnostic candidate, and rejected it on a clean exact-shape microbenchmark.

Raw artifacts are in:

`docs/handoffs/artifacts/qwen-iq2-llama-parity-20260910/`

The relevant diagnostic source is
`vulkan/shaders/vk_qwen_iq2_subgroup_wmma_m1.comp`; it is benchmark-only and
is not selected by the normal M=1 or prefill graph.

## 1. Current post-QSA authority

QSA tiled compact/KV is already the default. Fixed-token ctx2048 authority
after that promotion is:

| runtime | ms/token | tok/s |
|---|---:|---:|
| ds4 | 77.942 | 12.83 |
| llama.cpp | 57.565 | 17.3717 |

ds4 is 73.86% of llama.cpp, with approximately 20.38 ms/token remaining.
The routed IQ2_XS family is approximately 7.47 ms/token in ds4 (47 routed
layers, gate plus up), versus the earlier directional llama logger value of
4.981 ms/token. That logger was perturbative and is a target-discovery value,
not promotion authority.

The exact M=1 contract is ten selected experts, one row per selected expert,
`K=2560`, `N=640`, with separate IQ2 gate and up projections. Existing ds4
production uses:

```text
F32 activation -> Q8_K preparation -> IQ2_XS rows4 packed-act gate/up
```

The current rows4 shader is Wave32, four output rows per wave, eight lanes per
output, clustered-8 reduction, approximately 1 KiB LDS, SGPR 108, VGPR 64,
no scratch and no spills. Rows1/rows2/rows8/rows16, multi-wave rows4,
predecode, gate/up fusion, and the persistent routed scheduler remain closed.

## 2. llama.cpp source-path reconstruction

The local source is `/home/terminator/IA/llama.cpp`:

- `ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp` creates the
  `MUL_MAT_ID_USE_SUBGROUPS` and `f16acc` variants. IQ2_XS uses aligned vector
  loads (`load_vec_quant=8`) and the f16acc variant uses `float16_t` accumulators.
- `ggml/src/ggml-vulkan/vulkan-shaders/mul_mm.comp` stages A and B tiles in
  shared memory, loops over `BK=32`, and uses cooperative matrix operations in
  the captured path.
- `mul_mm_id_funcs.glsl` compacts row IDs for one `expert_idx` into a shared
  `row_ids[BN]` array.
- `ggml/src/ggml-vulkan/ggml-vulkan.cpp` selects the AMD GCN tuning tuple
  `m_warptile_mmqid = {256,64,64,32,16,16,2,2,2,1,16}` for this class of
  shader and uses `wg_denoms={64,64,1}`.

The captured native pipeline is
`matmul_id_subgroup_iq2_xs_f32_f16acc_aligned_m`. Its final properties report
Wave64 and the expected `MUL_MAT_ID` subgroup path. The local-size
specialization is supplied by the runtime tuple; the source block size is 256
(four Wave64 subgroups), with a logical 64x64 output tile and K tile 32.

### Effective M=1 tile

The key result is that llama does **not** combine the ten selected experts into
one cross-expert matrix tile. In `mul_mm.comp`:

```text
expert_idx = gl_WorkGroupID.z
```

and each workgroup loads row IDs for that one expert. The N dimension is tiled
at 64 columns; `N=640` therefore gives ten output-column workgroups per expert,
or about 100 workgroups for ten selected experts in one projection. The M
tile is a 64-row padded tile even when the expert owns only one valid row; the
store path checks `p.M` and writes only the valid row.

Thus the effective useful matrix is not `10 experts x M=1` in one workgroup.
It is a per-expert padded `BM=64 x BN=64 x BK=32` tile. WMMA remains useful
because the N/K tile is regular and the matrix core handles the padded M tile;
expert grouping is not the source of the reuse.

## 3. Expert grouping and reuse audit

| item | llama.cpp subgroup path |
|---|---|
| experts/workgroup | 1 (`WorkGroupID.z`) |
| output columns/workgroup | 64 logical columns, ten tiles for N=640 |
| valid M rows | one for each M=1 expert; padded BM tile internally |
| activation reuse | staged in LDS for the workgroup's BM/K tile and reused by its subgroups/output columns |
| weight reuse | within the workgroup's K/N tile only; distinct experts do not share weights |
| selected-ID handling | subgroup ballot/compaction into shared `row_ids[BN]` |
| gate/up grouping | separate `MUL_MAT_ID` graph operations; no evidence of one fused gate+up kernel in this path |

This differs from the QSA win: QSA reused one K/V tile across twelve query
heads. The llama IQ2 path reuses activation tiles inside one expert/tile; it
does not reuse IQ2 weights across the ten experts.

## 4. llama LDS and matrix details

For the AMD tuple, `BM=64`, `BN=64`, and `BK=32`. The cooperative path uses
`SHMEM_STRIDE = BK/2 + 4` (the extra columns avoid shared-memory bank
conflicts). The shader has shared A and B staging arrays, shared row IDs and
subgroup ballot state, and a small cooperative-matrix staging area for stores.
The final pipeline reserves 16,384 B LDS. Final ACO contains repeated
`v_wmma_f16_16x16x16_f16` operations, Wave64 execution, and workgroup barriers
around the staged K tiles and partial stores.

The final artifact is:

`docs/handoffs/artifacts/qwen-ds4-vs-llama-operator-differential-20260910/llama-isa-moe/matmul_id_subgroup_iq2_xs_f32_f16acc_aligned_m_exec0.*`

It reports 16,384 B LDS, no scratch/spills, and 16 textual occurrences of the
f16 WMMA instruction form in the disassembly. The instruction form is inside
the K-tile loops; the count of dynamic products is larger than the textual
occurrence count.

## 5. Numeric-contract audit

The contracts are not identical:

| path | activation/weight arithmetic | accumulation |
|---|---|---|
| ds4 production | Q8_K integer activation, IQ2_XS integer reconstruction/dot4, existing d/scale boundaries | integer block accumulation followed by F32 scaling |
| llama subgroup | logical F32 activation staged/converted by the Vulkan path, IQ2 values converted for the f16acc/cooperative path | f16acc/WMMA accumulation, final conversion to output |

The llama shader generator explicitly sets `ACC_TYPE=float16_t` for the
`f16acc` variant and its ACO contains `v_wmma_f16_*`. Therefore a native llama
timing is an architectural reference, not an exact arithmetic oracle for ds4.
The candidate below deliberately retained integer IQ2 block accumulation and
applied the production scale boundaries; it did not silently adopt f16
accumulation.

## 6. Fair-harness status and baseline

The standalone ds4 harness uses the exact production dimensions, packed IQ2
block size and Q8_K layout, ten selected slots, and the complete selected
Q8_K-activation-to-output body. Its weight payload is a deterministic valid
IQ2 fixture with the production byte layout, not a readback of one GGUF layer;
this is explicitly a diagnostic ceiling and is not sufficient for promotion.
The F32-to-Q8_K preparation is a common
production stage and was kept outside the shader A/B so the control and
candidate receive identical bytes. A native llama Vulkan call could not be
embedded without importing its full ggml graph/runtime; the existing local
llama family logger remains the only native whole-family reference and is
explicitly marked perturbative. No native llama number is presented as an
unperturbed complete-path authority.

The clean ds4 body baseline (five warmups, 51 timed samples, exact shape) was:

| path | GPU p50 | GPU p95 | host p50 | host p95 |
|---|---:|---:|---:|---:|
| current rows4 packed activation | 0.087446 ms | 0.088248 ms | 0.137061 ms | 0.147632 ms |

The earlier independent baseline run was 0.0865 ms p50 and is within normal
run-to-run noise. The exact packed weight payload per one ten-expert projection
is 4,736,000 logical bytes.

The native llama logger reported 47 IQ2 calls totaling approximately 4.98084
ms, but it perturbed full-token runtime by more than 10%; it is used only to
rank the differential, not as the candidate's pass/fail timing.

## 7. One candidate architecture

Exactly one new execution engine was tested:

```text
one Wave64 workgroup
  -> one selected expert and one output-N16 tile
  -> stage/repeat Q8_K activation in LDS
  -> decode IQ2 values into an int8 tile
  -> coopmat<int8> dot into coopmat<int> accumulator
  -> apply IQ2 scale and Q8_K d at the existing block boundary
  -> write the N=640 output
```

This is not a rows1/rows2/rows8 variant and does not add a production selector.
It changes ownership, LDS staging and the execution engine. The benchmark
dispatch is `grid=(40,10,1)` for 40 N16 tiles and ten selected experts, local
size 64.

The candidate's exact implementation is in
`vulkan/shaders/vk_qwen_iq2_subgroup_wmma_m1.comp`. Its LDS allocation is 2,048
B; it uses the same 4,736,000 logical IQ2 weight bytes and the same 2,920 B
Q8_K activation row. It has one barrier sequence per staged K16 sub-tile and
one integer cooperative-matrix product form.

## 8. Exact-shape microbenchmark

The final clean authority used five warmups and 51 GPU samples. The process
returned rc=0 after the harness was changed to treat finite numerical mismatch
as a diagnostic result rather than a simulated device failure. The final log
is `ds4-iq2-wmma-final-authority.log`; the earlier nontrivial-payload runs are
also preserved as `ds4-iq2-wmma-candidate-varied.log` and `...varied2.log`.

| path | GPU p50 | GPU p95 | host p50 | host p95 |
|---|---:|---:|---:|---:|
| current ds4 rows4 | 0.087446 ms | 0.088248 ms | 0.137061 ms | 0.147632 ms |
| new Wave64/WMMA candidate | 0.595011 ms | 0.597736 ms | 0.643806 ms | 0.647966 ms |

Candidate/control GPU ratio is **0.1470x**. Equivalently, the candidate is
approximately **6.80x slower**. The prior varied-payload runs measured
0.1512x and 0.1516x, so this is not a noise-bound failure.

The candidate would need to be below approximately 0.0795 ms merely to clear
the 1.10x gate; it is about 7.5 times slower than that limit. It therefore
cannot project the required >=2% whole-decode gain. At the family level, a
1.5x IQ2 improvement would have saved approximately 2.49 ms/token, but this
candidate saves nothing and adds roughly 0.51 ms to one standalone projection
body.

## 9. Numerical witness

The final deterministic valid-IQ2 fixture produced:

```text
max_abs=0
rms=0
nonfinite=0
exact=yes
```

The output witness included nonzero values (for example, the first control and
candidate values were both `-2168.97314`), so the exact result is not explained
by an all-zero output. The earlier pre-rebuild varied-payload diagnostics are
retained for audit; after regenerating the final SPIR-V, the candidate and
control were exact on the current integer formulation while the performance
remained catastrophically worse. This is sufficient for a performance NO-GO;
it is not a model-level correctness qualification.

No router, expert-ID, trajectory, or full-model witness was authorized because
the candidate failed the microbenchmark gate. There was therefore no model
integration, no five-pair decode A/B, and no prefill regression run for this
rejected path.

## 10. Final RADV/ACO comparison

The authoritative final capture is in
`docs/handoffs/artifacts/qwen-iq2-llama-parity-20260910/candidate-isa-final-rerun/`.

| kernel | Wave | local | waves/WG | SGPR | VGPR | LDS | scratch | spills | resident subgroups/SIMD | instr. | code |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ds4 rows4 control | 32 | 32 | 1 | 108 | 64 | 1,024 B | 0 | 0 | 16 | 593 | 3,588 B |
| llama native subgroup | 64 | source AMD tuple: 256 | 4 | 108 | 128 | 16,384 B | 0 | 0 | 8 | 2,846 | 15,372 B |
| ds4 candidate | 64 | 64 | 1 | 108 | 56 | 2,048 B | 0 | 0 | 18 | 914 | 4,736 B |

Selected ISA counters:

| kernel | VMEM | SMEM | VALU | SALU | VOPD | WMMA |
|---|---:|---:|---:|---:|---:|---|
| ds4 rows4 | 19 | 11 | 343 | 87 | 10 | none |
| llama native | 81 | 103 | 1,373 | 334 | 0 | repeated `v_wmma_f16_16x16x16_f16` |
| ds4 candidate | 87 | 11 | 283 | 227 | 0 | `v_wmma_i32_16x16x16_iu8` |

The candidate has no scratch or spills and even lower VGPR use than the
control, so this is not an occupancy-collapse explanation. The ACO does show
far more control/barrier work relative to useful M=1 output: the candidate
repeats K16 staging/decode/matrix steps for a padded tile, whereas the current
rows4 integer path streams the packed blocks directly. A Wave64 and a WMMA
instruction by themselves are not sufficient to reproduce llama's tuned
f16acc path.

## 11. Work and logical-byte accounting

IQ2_XS uses 74 bytes per 256-value weight block. For one output projection:

```text
640 output rows × 10 K blocks × 74 B = 473,600 B/expert
10 selected experts                         = 4,736,000 B/projection
gate + up                                   = 9,472,000 B/layer
Q8_K activation (10 blocks)                 = 2,920 B/source row
```

The activation row is logically reused by all ten experts, but distinct expert
weights cannot be shared. These are logical packed bytes, not a DRAM counter.
At the measured control body time, the effective logical weight rate is about
54.2 GB/s per ten-expert projection; the candidate is about 8.0 GB/s because
its repeated decode, staging and matrix/barrier work dominates. The llama LDS
scheme stages activation tiles inside each expert workgroup; it does not remove
the 4.736 MB of distinct IQ2 weights.

## 12. Why the candidate lost

Evidence-supported ranking:

1. **M=1 padding cost:** the candidate maps one valid row onto repeated 16x16
   matrix tiles and cannot turn the padded rows into useful work.
2. **K-tile staging/decode cost:** each output tile repeatedly reconstructs IQ2
   bytes and executes the full K16 loop; the current packed rows4 path has a
   much shorter integer-dot/unpack schedule.
3. **Synchronization:** the candidate has multiple workgroup barriers per K
   sub-tile and an LDS round trip for A/B data. The current body has no
   equivalent matrix staging loop.
4. **Numeric/representation mismatch risk:** llama's f16acc/WMMA path is not
   the same arithmetic contract. The candidate kept exact integer arithmetic,
   which is the correct default for this campaign, but it removes the shortcut
   that may contribute to llama's directional advantage.

The evidence does **not** support “ten experts are grouped into one WMMA
matrix” as the explanation. Llama's source and `WorkGroupID.z` show one expert
per workgroup. Its advantage is a tuned per-expert tile/activation-staging
implementation, plus a different f16acc numeric contract, not a directly
portable cross-expert grouping trick.

## 13. Validity and build checks

- `make tests/test_qwen_vk_microbench -j2`: rc=0.
- `make vulkan -j2`: rc=0; final log is `make-vulkan-final.log`.
- Final candidate authority: rc=0, finite outputs, no CPU fallback.
- Before/after dmesg snapshots: `dmesg-before-final-authority.txt` and
  `dmesg-after-final-authority.txt` have no new GPUVM fault, ring timeout,
  reset, `VK_ERROR_DEVICE_LOST`, or submission ENOMEM.
- The harness explicitly reports numerical rejection separately from a device
  failure. This candidate was rejected by timing, not by a GPU fault.

QSA tiled compact remains production default. No M=1 selector, prefill
selector, model artifact, quantization format, GDN, HC, IQ3, IQ4, shared
expert, TP/RDMA, MTP or DSpark path was changed by this campaign.

## 14. Integration decision

**NO-GO.** The candidate fails the hard performance gate by a wide margin:

```text
candidate/control = 0.147x  (required >1.10x)
projected whole-decode saving = negative
```

It is not added to the production selector. There is no reason to run model
trajectory/A-B, fixed-token promotion, stress, or prefill regression for a
candidate that is already 6.8x slower in the complete exact-shape body.

The llama source reconstruction remains valuable: it closes the mistaken
hypothesis that selected experts are combined into one effective M dimension,
and it shows that a future parity attempt must reproduce the entire tuned
per-expert staging/decode contract rather than simply adding Wave64/WMMA.

## 15. Updated differential ranking

These are directional cross-runtime values, not interchangeable production
timings:

| family | ds4 ms/token | llama directional ms/token | excess | status |
|---|---:|---:|---:|---|
| QSA after tiled promotion | materially reduced from ~27 ms | dense FlashAttention contract, not directly comparable | remeasure | tiled production win; frozen |
| routed IQ4_NL down | ~8.42 | ~4.740 | ~3.68 ms | largest remaining same-quant directional family |
| routed IQ2_XS gate/up | ~7.47 | ~4.981 | ~2.49 ms | parity candidate rejected |
| GDN | ~21.9 total | family mapping not yet fair | ~4–7 ms directional in prior ranking | untouched |
| HC | ~11.5 total | prior directional excess ~1.5–3.5 | uncertain | untouched |

The QSA numbers must be remeasured under a fair selected-K/V contract before
being compared to dense llama FlashAttention. IQ2's one tested architecture is
closed; the old rows4 path remains the production authority.

## 16. Exactly one next recommendation

**Next production campaign: routed IQ4_NL M=1 llama.cpp execution-engine parity
diagnostic.**

Start with the same-model IQ4_NL down contract, reconstruct the local
`matmul_id_subgroup_iq4_nl_f32_f16acc_aligned_m` path and its complete
activation-to-output cost, then build one fair exact-shape candidate. Do not
combine it with IQ2, GDN, HC, QSA WMMA, or any prefill work. This recommendation
is based on the currently larger directional same-quantized excess (~3.68
ms/token), while explicitly requiring a fresh unperturbed measurement before
any implementation.
