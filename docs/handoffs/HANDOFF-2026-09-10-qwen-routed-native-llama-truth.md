# Qwen M=1 routed `MUL_MAT_ID`: native llama.cpp truth benchmark

Date: 2026-09-10  
Device: AMD Radeon 780M / GFX1103, RADV Vulkan  
Model context: Qwen3.8-Flash-Next UD-Q2_K_XL  
Status: **measurement complete; no production change**

This campaign replaced the perturbative llama.cpp family logger with a small
native ggml-Vulkan `MUL_MAT_ID` graph.  The important result is that the exact
M=1 selector in the current local llama.cpp does **not** select the previously
captured `matmul_id_subgroup_*_f16acc` path.  With ten selected experts and one
token it selects the Wave64 vector pipelines:

```text
mul_mat_vec_id_iq2_xs_f32
mul_mat_vec_id_iq4_nl_f32
```

The old subgroup/WMMA capture is a larger-M specialization and is not an
M=1 operator authority.  Clean native IQ2 is approximately at parity with the
current ds4 body.  IQ4 shows a real directional native advantage, but the
native complete path and ds4 prepacked-Q8 body still have different activation
boundaries; IQ4 therefore becomes the only justified next parity campaign.

Raw logs, ACO, source-build output and kernel-log snapshots are in:

`docs/handoffs/artifacts/qwen-routed-native-llama-truth-20260910/`

Diagnostic harness source:

`tools/qwen_native_mul_mat_id_truth.cpp`

No normal ds4 selector, prefill path, QSA path, GDN path, MoE path, or model
default was changed.

## 1. Current post-QSA authority

QSA tiled compact-K/V remains the M=1 production default.  The current
fixed-token context-2048 authority is:

| runtime | ms/token | tok/s |
|---|---:|---:|
| ds4 | 77.942 | 12.83 |
| llama.cpp | 57.565 | 17.3717 |

The remaining excess is approximately 20.38 ms/token.  The earlier routed
family numbers from the llama GPU perf logger (IQ2 about 4.981 ms/token and
IQ4 about 4.740 ms/token) were directional only; the logger changed whole-token
runtime by more than 10% and did not provide a fair M=1 operator boundary.

## 2. Previous IQ2 parity failure and closed branches

The prior ds4 IQ2 architecture candidate was a one-Wave64, N16 integer
cooperative-matrix kernel.  It measured 0.595011 ms versus 0.087446 ms for the
production rows4 body, approximately 6.8x slower, and is closed.  It did not
reproduce native llama's actual M1 selector, N64 matrix path, or f16acc
contract.

The following remain closed: IQ2 rows1/rows2/rows8/rows16, old multi-wave
rows4, IQ2 predecode, gate/up fusion, persistent routed scheduling, QSA tuning
or WMMA, GDN/HC work, prefill work, TP/RDMA and MTP.

## 3. Native minimal-graph harness

The harness constructs one ggml graph containing only `ggml_mul_mat_id`:

```text
expert tensor: [K, N, 512]
activation:    [K, 10, 1] F32
ids:           [10, 1] I32
output:        [N, 10, 1]
```

It loads the Vulkan backend once, allocates tensors and quantized weights before
the timed region, performs ten warmups, then executes 101 timed graph computes.
There is no transformer graph, sampling, model load, shader compilation,
first-use allocation, or `GGML_VK_PERF_LOGGER` in the measured region.  The
fixture quantizes one valid deterministic row and replicates its packed bytes
over the 512 experts.  Thus the test is exact for type/layout/shape/selector
behavior, but it is not a cache/content authority for one GGUF layer.

Build record: `artifacts/.../build-native-harness.log`.  The binary was linked
against the local `/home/terminator/llama.cpp/build/bin` Vulkan libraries and
returned rc=0 for both operators.

Timing is host wall around `ggml_backend_graph_compute`, after warmup.  This is
the complete native backend operation plus its normal submit/wait boundary;
there is no separate Vulkan timestamp around the shader body in this harness.
The ds4 controls below have GPU timestamps around the already-prepared body.
That boundary difference is explicit and is why the IQ4 result is called a
directional native gap pending an exact next harness.

## 4. Exact IQ2 graph contract

```text
type       IQ2_XS
experts    512
selected   10
M_e        1 per selected expert
K          2560
N          640
activation F32 logical [2560,10,1]
ids        I32 [10,1]
output     F32 [640,10,1]
```

The full allocated weight tensor is 242,483,200 bytes in this fixture.  The
ten selected rows logically touched by one projection are 4,736,000 bytes.

## 5. Exact IQ4 graph contract

```text
type       IQ4_NL
experts    512
selected   10
M_e        1 per selected expert
K          640
N          2560
activation F32 logical [640,10,1]
ids        I32 [10,1]
output     F32 [2560,10,1]
```

The full allocated weight tensor is 471,859,200 bytes.  The ten selected rows
logically touched by one projection are 9,216,000 bytes.

## 6. Selector and dispatch verification

Current local source is `/home/terminator/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp`.
The selector is effectively:

```cpp
return src2->ne[1] <= 8 &&
       (src0->type == GGML_TYPE_F32 ||
        src0->type == GGML_TYPE_F16 || ggml_is_quantized(src0->type));
```

For `ids=[10,1]`, `src2->ne[1] == 1`, so `ggml_vk_mul_mat_id()` calls the
vector implementation.  Pipeline registration uses the native names
`mul_mat_vec_id_iq2_xs_f32` and `mul_mat_vec_id_iq4_nl_f32`; on this AMD device
the selected reduction specialization has subgroup size 64, local size 64 and
`wg_denoms={4,1,1}`.  The dispatch loop uses `groups_x=N`, `groups_y=10`,
`groups_z=1`, and one `vkCmdDispatch` per graph execution (`nei1=1`).

Consequently the ten experts are covered by one dispatch grid, but they do not
share one matrix tile or one LDS activation tile.  Each Y workgroup owns one
selected ID; X covers output rows/columns using the native Wave64 reduction.

The earlier `matmul_id_subgroup_iq2_xs_f32_f16acc_aligned_m` and corresponding
IQ4 pipeline are still real local pipelines, but they are selected when the
M/token shape does not satisfy the vector-path condition.  They must not be
used as the M=1 truth reference.

## 7. Native timing authority

Both runs used 10 warmups and 101 timed iterations, with perf logger OFF:

| native op | host p50 (ms) | host p95 (ms) | mean (ms) | SD (ms) | output/nonfinite |
|---|---:|---:|---:|---:|---|
| IQ2_XS M=1, 10 experts | 0.093 | 0.218 | 0.107812 | 0.039571 | 6400 / 0 |
| IQ4_NL M=1, 10 experts | 0.135 | 0.166 | 0.138723 | 0.011595 | 25600 / 0 |

The p95 tail includes host scheduling and the graph's submit/wait boundary;
it is not a shader-only p95.  The native diagnostic counters reset immediately
before the samples report, for each operator:

```text
dispatches=101 submits=101 cmd_buffers=101 sync=101
```

That is one dispatch, one submission, one primary command-buffer execution and
one completion synchronization per timed graph iteration.  There was no
pipeline compile in the sample region.

Raw authority: `native-iq2-101-counters.log` and
`native-iq4-101-counters.log`.

## 8. Matched ds4 controls

The existing exact-shape ds4 controls use the production rows4 kernels and
GPU timestamps around the projection body:

| op | ds4 body GPU p50 (ms) | ds4 body GPU p95 (ms) | logical selected weight bytes | effective logical GB/s |
|---|---:|---:|---:|---:|
| IQ2_XS, 10 experts, Q8_K activation | 0.087206 | 0.088889 | 4,736,000 | 54.308 |
| IQ4_NL, 10 experts, Q8_0 activation | 0.180062 | 0.186514 | 9,216,000 | 51.182 |

The ds4 logs are `qwen-decode-moe-skinny-gemv-20260909/iq2-skinny-rows.log`
and `.../iq4-skinny-rows.log`.

Production activation preparation is shared across the routed graph.  The
ctx-2048 profile measured approximately 0.05 ms aggregate for 48 Q8_K
quantizations and 0.04 ms for 48 Q8_0 quantizations, so a conservative
amortized charge is about 0.001 ms per routed layer, not one full quantization
charge per gate/up projection.  This makes the complete-path estimates about
0.0883 ms for IQ2 and 0.1809 ms for IQ4, but these are estimates, not a new
same-clock ds4 harness.

## 9. Clean cross-runtime truth table

The following table keeps the timing boundary visible.  “ds4 complete-equiv”
means GPU body plus the measured shared-preparation amortization; “llama
native” is the complete native graph compute timing.

| contract | ds4 body p50 | ds4 complete-equiv | llama native p50 | directional ratio |
|---|---:|---:|---:|---:|
| IQ2_XS | 0.0872 ms | ~0.0883 ms | 0.0930 ms | llama is ~1.05x slower |
| IQ4_NL | 0.1801 ms | ~0.1809 ms | 0.1350 ms | llama is ~1.34x faster |

This is not a claim that the native host number is a pure GPU timestamp.  It
is a clean, non-logger native operator measurement and it verifies the actual
M=1 pipeline.  IQ2 has no positive operator opportunity under this contract.
IQ4 retains a meaningful directional difference that must be remeasured with
the exact production activation/weight bytes before implementation.

For reference, the standalone ds4 IQ4 F32 direct diagnostic is slower than the
production Q8_0 path: 0.315800 ms GPU p50 versus 0.179581 ms for the Q8_0
body (`ds4-iq4-wave64-only.log`).  Therefore “use F32” alone is not a valid
parity hypothesis; the next IQ4 experiment must reproduce the native staging
and quant arithmetic, not simply bypass Q8_0.

## 10. Old logger estimate versus native truth

| family | old logger direction | clean native result | conclusion |
|---|---:|---:|---|
| IQ2 gate/up | llama ~4.981 ms/token for the family | native M1 path is ~0.093 ms/projection, slightly slower than ds4 body | old IQ2 advantage was attribution/contract artifact; close IQ2 operator parity |
| IQ4 down | llama ~4.740 ms/token for the family | native M1 path is ~0.135 ms/projection vs ds4 ~0.180 ms body | real directional advantage remains, but exact complete-path validation is required |

The old family logger values cannot be divided into per-projection authority:
they were collected from a perturbed transformer graph and attributed by family
boundaries that do not equal the minimal native `MUL_MAT_ID` graph.

## 11. Projected whole-token excess

Using the known model multiplicity only as an Amdahl projection:

| family | projections/token | ds4 p50 basis | native p50 | projected difference |
|---|---:|---:|---:|---:|
| IQ2 gate/up | 94 | 94 × 0.0872 = 8.20 ms | 94 × 0.0930 = 8.74 ms | **-0.54 ms opportunity** (native direction is slower) |
| IQ4 down | 48 | 48 × 0.1801 = 8.64 ms | 48 × 0.1350 = 6.48 ms | **~2.16 ms opportunity** |

The IQ4 directional opportunity is about 2.16 ms/token, or roughly 10.6% of
the remaining 20.38 ms/token ctx-2048 gap.  The clean native data therefore
does not support the earlier ~6.3 ms routed quant-kernel excess.  At least
about 18 ms/token of the remaining gap lies elsewhere or in the still-unmatched
activation/backend boundary.

## 12. Native final ACO and ISA

Native captures were made with `GGML_VK_DUMP_ISA=1`, without the perf logger.
They are under `llama-isa-iq2/` and `llama-isa-iq4/`.

| field | native IQ2 `mul_mat_vec_id_iq2_xs_f32` | native IQ4 `mul_mat_vec_id_iq4_nl_f32` | ds4 IQ2 rows4 | ds4 IQ4 rows4 |
|---|---:|---:|---:|---:|
| subgroup / local | Wave64 / 64 | Wave64 / 64 | Wave32 / 32 | Wave32 / 32 |
| SGPR | 108 | 108 | 108 | 108 |
| VGPR | 64 | 40 | 64 | 64 |
| LDS | 4096 B | 1024 B | 1024 B | 1024 B |
| scratch / spills | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| resident subgroups/SIMD | 16 | 24 | 16 | 16 |
| instructions | 1578 | 4085 | 593 | 482 |
| code size | 8556 B | 21116 B | 3588 B | 2552 B |
| VMEM / SMEM | 48 / 57 | 204 / 67 | 19 / 11 | 19 / 14 |
| VALU / SALU | 882 / 224 | 2167 / 320 | 343 / 87 | 176 / 136 |
| VOPD | 0 | 0 | 10 | 12 |
| WMMA / v_dot | 0 / 0 | 0 / 0 | no WMMA; integer dot contract | no WMMA; integer dot contract |
| barriers in captured ISA | 0 | 0 | shader-specific | shader-specific |

The native M1 IQ2/IQ4 paths are therefore vector/dequant/LDS/FMA-style shaders,
not WMMA shaders.  The IQ4 native path has a much larger instruction stream and
more VMEM, but its lower measured time indicates a materially different load,
decode and reduction schedule.  A shader statistic by itself does not prove a
better path; the native timing and exact pipeline selection are the authority.

The older Wave64/f16acc subgroup ACO from the previous campaign remains useful
for larger-M graph research, but it is not included as an M1 comparison here.

## 13. Native expert grouping and reuse

The native M1 vector path groups the ten IDs in one dispatch grid (`Y=10`),
not in a shared ten-expert workgroup tile.  Each workgroup consumes one selected
ID and computes its output-row cluster.  There is no evidence in this path of
cross-expert weight reuse, cross-expert LDS activation reuse, or a fused gate/up
operation.  The regularity comes from the output-row reduction and native IQ
decode, not from an effective `10 x M_e` matrix.

This corrects the earlier assumption that M=1 necessarily used
`matmul_id_subgroup_*_f16acc`.  The old subgroup architecture should not be
used to justify another ungrounded ds4 WMMA experiment.

## 14. Native numeric contract

Both minimal graphs expose logical F32 activation and native quantized weight
types.  The current native vector shaders decode IQ2/IQ4 and accumulate through
their F32 shader variant; the captured M1 ACO has no WMMA or dot instruction.
The ds4 controls consume explicitly prepared Q8_K (IQ2) or Q8_0 (IQ4) bytes
and use the production integer quant/reduction boundaries.  These are not
bit-identical arithmetic contracts even though the output type and dimensions
match.

No numeric candidate was promoted or accepted.  Native outputs were finite;
the fixture output was used only to verify graph execution and selector
stability, not model-quality equivalence.

## 15. Why no faithful candidate was built in this campaign

IQ2 fails the truth gate: there is no clean native advantage to reproduce.
IQ4 shows a >1.30x directional advantage, but the current evidence compares a
native F32-input graph-compute boundary with a ds4 prepacked-Q8 GPU body plus a
separately measured shared-prep estimate.  Implementing a new ds4 execution
engine before closing that activation-boundary difference would repeat the
earlier unfair-comparison risk.

Accordingly this measurement campaign intentionally contains **no faithful
llama-style candidate**, no new shader selector and no production A/B.  The
candidate design, LDS derivation and numeric-quality/trajectory gates belong in
the next IQ4-specific campaign only after it has an exact GGUF-backed,
F32-to-output authority harness.  This is a deliberate NO-GO for implementation
here, not missing work hidden behind a timing claim.

## 16. Short Metal Qwen architectural audit

The existing `metal/moe.metal` is a third architectural oracle only.  Its Qwen
paths use Q2_K/Q4_K rather than IQ2_XS/IQ4_NL, so raw throughput is not
comparable.  `kernel_glm_q4_K_pair_swiglu_f32` uses one 256-thread threadgroup
per selected slot/token, threadgroup scratch and gate+up/SwiGLU production in
one kernel.  The Q2_K SIMD implementation uses two SIMD groups, direct selected
expert addressing and register-held activation values rather than a full
matrix/LDS tile.  Metal therefore agrees with neither a simple ds4 IQ2_XS
rows4 copy nor the old llama subgroup/WMMA assumption.  It suggests that
activation reuse and operation boundaries deserve separate measurement, but it
does not provide an IQ2_XS/IQ4_NL timing authority.

## 17. Updated routed opportunity ranking

| family / action | ds4 basis | clean native basis | absolute opportunity | decision |
|---|---:|---:|---:|---|
| IQ4_NL M1 execution parity | ~8.64 ms/token body | ~6.48 ms/token native projection estimate | ~2.16 ms/token directional | **next diagnostic** |
| IQ2_XS M1 execution parity | ~8.20 ms/token body | ~8.74 ms/token native projection estimate | none; native direction slower | close operator branch |
| IQ3_XXS | prior ~0.27 ms/token | no native authority in this campaign | small absolute target | do not select |
| routed graph/prep | prior ceiling ~0.707 ms/token | not enlarged by native truth | <1% whole decode | closed |

The IQ4 row is quantization-specific at the decode/unpack level.  The method of
native truth measurement, exact selector verification and complete activation
boundary matching is reusable for Q4_K_XL; the IQ2/IQ4 shader bytes are not.

## 18. Validity and fault checks

All native runs completed with rc=0, finite output, Vulkan execution on the
Radeon 780M and no CPU fallback.  Before/after dmesg snapshots are preserved
for IQ2 and IQ4.  They contain no new GPUVM fault, ring timeout, reset,
`VK_ERROR_DEVICE_LOST`, or submission ENOMEM.  The static display
`REG_WAIT timeout` text present in snapshots also predates the runs and did not
change.

The ds4 control artifacts likewise completed successfully and retained finite,
exact body witnesses.  No production default was modified, so no prefill
regression run was required for this measurement-only campaign.

## 19. Final decision and exactly one next recommendation

**IQ2:** close native operator parity for now.  The old logger's apparent
advantage was not reproduced by the actual native M=1 pipeline.

**IQ4:** a clean native vector pipeline is directionally about 1.33x faster
than the ds4 Q8_0 body and projects about 2.16 ms/token, but the activation
boundary is not yet exact enough for a production claim.

**Exactly one next recommendation:** begin a separate **IQ4_NL M=1 native
execution-parity diagnostic**.  First use exact GGUF IQ4_NL rows and a matched
F32-to-output/Q8_0 preparation boundary with unperturbed timestamps; only if
the >=2 ms/token opportunity survives should that campaign build one
IQ4-specific execution-engine candidate.  Keep IQ2, QSA, GDN, HC, prefill,
TP/RDMA, MTP and all production defaults frozen.

