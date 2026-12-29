# AUDIT — Qwen IQ4_NL Wave32 / HipFire investigation

**Date:** 2026-09-03  
**Authority device:** Ryzen 7 8700G / Radeon 780M / GFX1103 / 12 CU  
**Scope:** experimental IQ4_NL decode kernel investigation only

## Checkpoint 0 — direct F32/Wave64 gate setup

This document is intentionally created before the first Vulkan benchmark in
this continuation. The first required measurement is a same-session A/B on the
exact decode shape:

| path | input → output | selected slots | workgroups | status |
|---|---:|---:|---:|---|
| promoted IQ4 control | 640 → 2560 | 10 | 640 × 10, current rows4 geometry | measured |
| F32/Wave64 direct dispatch | 640 → 2560 | 10 | 640 × 10, 64×4 local size | measured / loss |

The F32/Wave64 row uses the already embedded
`vk_matvec_iq4_nl_f32_selected_rows4` SPIR-V and calls the low-level direct
dispatch entry from the test harness. It does not call the experimental DS4
F32 wrapper. Each path will report host p50/p95/min, GPU timestamp p50/p95/min,
and effective logical IQ4 weight GB/s. The synthetic fixture uses finite
`d=1` metadata and all-nibble code `1`, whose direct F32 reference is `-66560`
for the first output row.

**Required gate (completed in Checkpoint 1):**

```text
F32_WAVE64_DIRECT_RESULT = WIN
    iff direct p50 < control p50 * 0.90
F32_WAVE64_DIRECT_RESULT = LOSS otherwise
```

If the direct correct path is not at least 10% faster, Wave64 remains
quarantined and wrapper debugging stops. A Wave64 win is required before any
Phase 2 wrapper investigation.

## Proven facts inherited from the previous checkpoint

- Greedy llama.cpp decode is one autoregressive token per graph; the earlier
  batch=2 reading was a logger/prefill artifact.
- Correct llama routed-MoE reference is approximately IQ2 5.10 ms/token,
  IQ3 0.13 ms, IQ4 4.72 ms; routed subtotal 9.95 ms/token.
- DS4 is approximately IQ2 8.82 ms, IQ4 13.51 ms; routed subtotal 22.60 ms.
- IQ4 is the largest single routed-MoE opportunity.
- Zero-LDS register-only variants regressed without an occupancy/VGPR change.
- Q8_1/OpSDot is not llama.cpp’s IQ4 decode advantage.
- The F32/Wave64 shader is mathematically correct through direct dispatch but
  the current DS4 wrapper produces exactly half-K. Its old wrapper timing is
  invalid and is not used as a kernel verdict.
- Production IQ2/IQ4 selected_rows4, grouped MoE prefill, TP/EP ownership, and
  model layout remain unchanged.

## Results (updated by the chronological checkpoints below)

### F32_WAVE64_DIRECT_RESULT

Completed in Checkpoint 1: `F32_WAVE64_DIRECT_RESULT = LOSS`. The direct
shader is numerically correct but slower than the same-session control, so the
wrapper gate was not opened.

### Wrapper half-K root cause

Not investigated in this phase. The direct-performance gate comes first.

## HipFire forensic comparison

Completed in Checkpoint 2. The current tree was inspected and the comparison
separates generic RDNA scheduling ideas from HFQ4 physical-format assumptions.

## Experimental DS4 Wave32 variants

Implemented in Checkpoint 2. The new shaders remain opt-in and quarantined;
the production IQ4 shader was not edited.

## Root cause classification

| issue | PROVEN | STRONGLY SUPPORTED | POSSIBLE | DISPROVEN |
|---|---|---|---|---|
| F32/Wave64 wrapper half-K mechanism | — | — | untested structured execution/ABI/UB issue | — |
| direct Wave64 is a production win | — | — | — | yes |
| zero-LDS regression caused by occupancy | — | — | — | yes (inherited and rechecked) |

## Recommendation

**NEXT EXPERIMENT** — keep Wave64 and the tested F32 Wave32 probes quarantined
and investigate a native-IQ4 Wave32 design that retains the control's useful
integer/activation-reuse properties. The wrapper audit is not justified by the
failed direct-performance gate.

## Reproduction checkpoint

The focused test target builds successfully after adding the direct-dispatch
gate. The first GPU command is:

```text
DS4_QWEN_IQ4_WAVE64_DIRECT_ONLY=1 \
DS4_QWEN_VULKAN_IQ4_ROWS4=1 \
DS4_QWEN_EXPERIMENTAL_IQ4_MATVEC_REG=0 \
DS4_QWEN_EXPERIMENTAL_IQ4_MATVEC_HYB=0 \
./tests/test_qwen_vk_microbench
```

The run is intentionally isolated from the older broad Qwen microbench so
that the control and direct path share one process/session and the same
temperature/cache state.

## Checkpoint 1 — F32/Wave64 direct gate complete

Run completed on the authority device with the exact command above. The
control and direct path were interleaved in one process, with 5 warmups and 51
measured samples per path. The direct path used the same embedded
`vk_matvec_iq4_nl_f32_selected_rows4` SPIR-V as the quarantined wrapper, but
called `ds4_vk_dispatch` directly.

| metric | IQ4 control | F32/Wave64 direct |
|---|---:|---:|
| shape | 640 → 2560 | 640 → 2560 |
| slots / tokens | 10 / 1 | 10 / 1 |
| local / grid | 32×1 / 640×10 (rows4) | 64×4 / 640×10 |
| logical weight bytes | 9,216,000 | 9,216,000 |
| host p50 | 0.327225 ms | 0.364205 ms |
| host p95 | 0.347325 ms | 0.387216 ms |
| host min | 0.321055 ms | 0.354194 ms |
| GPU timestamp p50 | 0.278529 ms | 0.315800 ms |
| GPU timestamp p95 | 0.282497 ms | 0.317483 ms |
| GPU timestamp min | 0.275163 ms | 0.310270 ms |
| effective weight GB/s | 28.164 | 25.304 |
| numerical max_abs | 0 | 0 |
| expected first-row result | -66560 | -66560 |

`F32_WAVE64_DIRECT_RESULT = LOSS` because the direct correct path has
`p50_direct / p50_control = 1.113011`; it does not beat control by the
required 10%. The correct direct path is therefore **quarantined** for now.
The old wrapper timing remains invalid, and the wrapper half-K symptom is not
being debugged in this branch.

This is a kernel-performance result, not a cache/coherency result: the direct
shader produced the full-K value and was slower even with its own direct
dispatch path. The measured GPU timestamp period was 10.019 ns.

## Checkpoint 2 — HipFire forensic result and Wave32 experiment definition

The current HipFire tree was inspected at
`https://github.com/warpfront/hipfire` on 2026-09-03. The relevant sources are
the current `gemv_hfq4g256.hip`, its `gfx1100` override, the multi-row sibling,
the `gemv_hfq4g256_for_arch` selector, and the `gemv_hfq4g256` dispatch in
`crates/rdna-compute`. This is architectural prior art only; its HFQ4-G256
format is not native GGUF IQ4_NL.

### HipFire RDNA GEMV facts

The current single-row RDNA3 kernel uses one 32-thread workgroup, one wave,
and one output row. Each lane loads one packed `uint32` containing eight
nibbles from an HFQ4-G256 group, applies that group's F32 scale/zero metadata,
and accumulates four group-interleaved chains. The final order is
`(acc0 + acc1) + (acc2 + acc3)`, followed by a wave shuffle reduction and one
lane's output store. There is no LDS, no K-loop barrier, and no explicit
prefetch in this kernel. `__launch_bounds__(32,16)` is a compiler occupancy
target; the source documents a 96-VGPR/wave budget for the gfx1100 full
occupancy target. The gfx1100 source adds architecture-specific packed/resource
loads and a K=2048 baked-loop variant, but the general K loop remains dynamic.

The current multi-row source is explicitly opt-in and documents R=1 as faster
than R=2/R=4/R=8 on its tested gfx1100 dGPU matrices. Its own register counts
pin R=2/R=4 to the same 16 waves/SIMD and reduce R=8 occupancy. This is useful
negative evidence for assuming two rows per workgroup on Phoenix; it does not
decide the DS4 GFX1103 result.

The important architecture-selection caveat is that HipFire models `gfx1103`
as RDNA3 but not as `is_rdna3_dgpu`. Its current HFQ4 selector sends only
`gfx1100/1101/1102` to the gfx1100 source and sends gfx1103 to the generic
baseline. Therefore “use HipFire's gfx1100 kernel” is not a valid direct claim
for the Radeon 780M. The DS4 experiment below tests the Wave32 scheduling
ideas on the actual GFX1103 instead.

### DS4 vs llama.cpp vs HipFire geometry

| property | DS4 IQ4_NL CTRL | llama.cpp IQ4 reference | HipFire RDNA HFQ4-G256 | DS4 experiment |
|---|---|---|---|---|
| authority format | native GGUF IQ4_NL | native IQ4 decomposition | custom HFQ4-G256 | native GGUF IQ4_NL |
| decode activation | Q8_0 staged in LDS | direct F32 | direct F32 | direct F32 initially |
| threads / WG | 32 | 64×4 local shape in measured path | 32 | 32 (R2 probe: 32×2) |
| waves / WG | 1 Wave32 | 4 Wave64 subgroups | 1 Wave32 | 1 Wave32 (R2: 2) |
| rows / WG | 4 rows, 8 lanes/row | 4 rows, 64 lanes/row | 1 row by default | 1 row, optional 2 rows |
| weight loads | byte/cluster payload plus LDS staging | native IQ4 byte-oriented decode | aligned packed `uint32` payload | aligned `uint16` q-pair payload |
| quant/dequant | IQ4_NL + Q8_0 integer dot | IQ4_NL × F32 | HFQ4 nibble × F32 scale/zero | IQ4_NL nibble × F32 |
| accumulators | one row sum per 8-lane cluster | F32 lane accumulators | 4 independent chains | K1, K2, K4 (4 chains) |
| K scheduling | block loop with LDS/barriers | 4+2 decomposition | 4 group interleave | explicit 16-block K4 body + tail |
| LDS / barriers | yes / per block | no / no K-loop barriers | no / no | no / no |
| reduction | clustered integer add | subgroup add | shuffle offsets 16…1 | subgroup add |
| arch tuning | DS4 Wave32 device path | Wave64 reference path | gfx1100 dGPU override | GFX1103 direct probes |

### Generic ideas versus format-specific ideas

| idea | classification for native IQ4_NL |
|---|---|
| Wave32, one row/WG, one wave/WG | generic and directly testable |
| four independent accumulation chains | generic and directly testable; FP ordering is not promised bit-exact |
| K-loop unrolling / dependency-chain breaking | generic and directly testable |
| aligned packed loads | generic principle; width must follow IQ4_NL's 18-byte block layout |
| `uint32` HFQ4 payload load | HFQ4-specific; not a literal IQ4_NL mapping |
| IQ4_NL `uint16` q-pair load | native-format adaptation; aligned at `+2 + 2*pair` |
| F32 activation | generic baseline for isolating quantization/LDS effects |
| HFQ4 G256 scale/zero header | incompatible with native GGUF without repacking |
| HFQ4 physical packing / sidecar | format-specific; not implemented |
| no LDS and no barriers in K loop | generic hypothesis, not an assumption |
| architecture-specific gfx1100 dispatch | generic mechanism; must include a separately validated gfx1103 branch |
| low-CU/APU tuning | applicable with adaptation; HipFire's current gfx1100 dGPU evidence is not Phoenix evidence |

The DS4 Wave32 probes therefore use native 18-byte IQ4_NL blocks and keep
expert rows independently addressable through the existing stride contract.
No repack, sidecar, ownership change, or production dispatch change is part of
this experiment.

### Experimental variants implemented (still quarantined)

The following test-only shader sources are now in-tree; their generated SPIR-V
is produced by the existing shader generator and they are not referenced by
the production IQ4 selector:

| variant | geometry | purpose |
|---|---|---|
| `vk_matvec_iq4_nl_f32_wave32_k1.comp` | 32 lanes, 1 row/WG, one accumulator | A/B geometry baseline |
| `vk_matvec_iq4_nl_f32_wave32_k2.comp` | 32 lanes, 1 row/WG, two accumulators | cheap intermediate |
| `vk_matvec_iq4_nl_f32_wave32_k4.comp` | 32 lanes, 1 row/WG, four accumulators | primary ILP probe |
| `vk_matvec_iq4_nl_f32_wave32_k4_r2.comp` | 32 lanes × 2 waves, 2 rows/WG | low-CU geometry probe |

The K4 body covers four four-block groups with four independent F32 chains;
the 20-block `K=640` decode shape then uses a four-block tail in the same
interleave. The packed load is `uint16`, not an unsafe `uint32`: eight lanes
cover the 16-byte IQ4 payload of one 32-weight block, and every address is
2-byte aligned despite the 18-byte block stride. ISA/SPIR-V inspection and
the Phoenix microbench remain pending.

## Current decision state

The direct Wave64 gate is a measured **LOSS**. The Wave64 wrapper's structured
half-K symptom is not debugged: no debug buffer or host UB audit is justified
because a correct direct Wave64 kernel did not win the performance gate. The
direct Wave32 candidates were then benchmarked in the same process against the
same-session CTRL, with GPU timestamps, RADV executable properties, and valid
non-uniform numerical validation.

Promotion remains blocked unless a candidate beats the same-session CTRL by at
least 10% p50, has acceptable p95 behavior, passes numerical validation, and
shows no DEVICE_LOST/GPUVM faults. Checkpoint 13 records the final result.

## Checkpoint 3 — Wave32 direct microbench ready

The experimental shader set and test harness compile successfully. No
production IQ4 source or selector was changed. The next GPU run is the exact
same-session direct-dispatch A/B:

```text
DS4_QWEN_IQ4_WAVE32_BENCH_ONLY=1 \
DS4_QWEN_VULKAN_IQ4_ROWS4=1 \
DS4_QWEN_EXPERIMENTAL_IQ4_MATVEC_REG=0 \
DS4_QWEN_EXPERIMENTAL_IQ4_MATVEC_HYB=0 \
timeout 180s ./tests/test_qwen_vk_microbench
```

It interleaves the promoted CTRL, Wave32 K1, K2, K4, Wave32 K4/R2, and the
previous direct Wave64 shader over the real `640 -> 2560`, 10-slot, 1-token
shape. Each path has five warmups and 51 measured samples, host and GPU
timestamp p50/p95/min, logical IQ4 weight GB/s, and synthetic exact-result
validation. The run must be treated as a Vulkan test checkpoint; if it stops,
resume from this command and append the output below rather than reusing an
unverified session.

## Checkpoint 4 — Wave32 direct microbench result

The command above completed successfully on the authority device. There was
no DEVICE_LOST, GPUVM fault, or hang. CTRL and all experimental paths were
interleaved in the same process/session with five warmups and 51 measured
samples. The synthetic fixture is the same exact-result check used by the
Wave64 gate (`-66560` for every output).

| tag | local / rows per WG | grid | host p50 / p95 / min (ms) | GPU p50 / p95 / min (ms) | host GB/s | GPU GB/s | max_abs / RMS / cosine |
|---|---|---:|---:|---:|---:|---:|---:|
| CTRL | 32×1 / 4 | 640×10 | 0.329165 / 0.393915 / 0.320675 | 0.278850 / 0.281054 / 0.277006 | 27.998 | 33.050 | 0 / 0 / 1 |
| W32_K1 | 32×1 / 1 | 2560×10 | 0.350434 / 0.384535 / 0.345295 | 0.301052 / 0.301974 / 0.297646 | 26.299 | 30.613 | 0 / 0 / 1 |
| W32_K2 | 32×1 / 1 | 2560×10 | 0.352014 / 0.412925 / 0.342495 | 0.302174 / 0.303497 / 0.298567 | 26.181 | 30.499 | 0 / 0 / 1 |
| W32_K4 | 32×1 / 1 | 2560×10 | 0.352664 / 0.381155 / 0.347785 | 0.303136 / 0.305140 / 0.299048 | 26.133 | 30.402 | 0 / 0 / 1 |
| W32_K4_R2 | 32×2 / 2 | 1280×10 | 0.351805 / 0.375225 / 0.346005 | 0.302375 / 0.303697 / 0.298607 | 26.196 | 30.479 | 0 / 0 / 1 |
| W64_DIRECT | 64×4 / 4 | 640×10 | 0.365655 / 0.400256 / 0.359864 | 0.315840 / 0.317363 / 0.315119 | 25.204 | 29.179 | 0 / 0 / 1 |

`F32_WAVE32_RESULT = LOSS` for K1/K2/K4/R2: the best Wave32 candidate
(K1) is 6.46% slower than same-session CTRL by host p50, and 7.96% slower by
GPU timestamp. K4 is 7.14% slower by host p50 and 8.71% slower by GPU time;
the four independent chains did not pay back their extra F32 work on this
GFX1103 shape. R2 is also slower than R1, consistent with HipFire's negative
multi-row evidence, but it is not a proof that every Phoenix R2 geometry is
bad. The rerun of W64 is 11.09% slower than CTRL by host p50 and 13.27%
slower by GPU time, matching the previous Wave64 **LOSS**.

The exact synthetic validation is necessary but insufficient: all rows have
`max_abs=0`, `RMS=0`, and cosine 1 because this fixture is uniform. No
downstream MoE, logits, greedy-stream, or ENSO validation has been run for a
candidate, because none passed the promotion gate.

**Interim recommendation: QUARANTINE all tested Wave32 F32 variants.** The
next step is ISA/SPIR-V evidence and an attribution check, not promotion or a
production selector change. In particular, the loss may be the cost of four
scalar F32 dequant/activation paths and per-lane duplicated metadata loads,
not a verdict against Wave32 scheduling in a packed integer or
reused-activation design.

## Checkpoint 5 — executable statistics probe ready

Offline checks found `spirv-dis`, `spirv-val`, and `spirv-opt`, but no local
AMD LLVM/ISA compiler executable. The generated candidate SPIR-V is therefore
the first evidence source; RADV executable properties are the authoritative
runtime source for VGPR, SGPR, spills, LDS, and code size.

The test harness now has a test-only register-dump switch. Before the next
Vulkan invocation, this checkpoint records the exact recovery command:

```text
DS4_QWEN_IQ4_WAVE32_BENCH_ONLY=1 \
DS4_QWEN_IQ4_DUMP_REGS=1 \
DS4_QWEN_VULKAN_IQ4_ROWS4=1 \
DS4_QWEN_EXPERIMENTAL_IQ4_MATVEC_REG=0 \
DS4_QWEN_EXPERIMENTAL_IQ4_MATVEC_HYB=0 \
timeout 180s ./tests/test_qwen_vk_microbench
```

This repeats the focused microbench and, before Vulkan cleanup, asks RADV for
executable properties for the cached CTRL/K1/K2/K4/R2/Wave64 pipelines. If a
session stops, resume with this command and append the candidate-stat lines
below; do not infer register pressure from the source alone.

## Checkpoint 6 — RADV executable statistics

The Checkpoint 5 command completed successfully. The relevant RADV entries
were:

| pipeline | VGPR | SGPR | spills | LDS | subgroups/SIMD | code size |
|---|---:|---:|---:|---:|---:|---:|
| `iq4_f32_wave32_k1` | 64 | 108 | 0 / 0 | 0 | 16 | 1,952 B |
| `iq4_f32_wave32_k2` | 64 | 108 | 0 / 0 | 0 | 16 | 6,480 B |
| `iq4_f32_wave32_k4` | 64 | 108 | 0 / 0 | 0 | 16 | 12,236 B |
| `iq4_f32_wave32_k4_r2` | 64 | 108 | 0 / 0 | 0 | 16 | 12,260 B |
| `iq4_f32_wave64_direct` | 40 | 108 | 0 / 0 | 0 | 24 | 7,340 B |

The promoted IQ4 CTRL remains the previously measured 64-VGPR,
108-SGPR, zero-spill, 16-subgroup/SIMD path with 1,024 B LDS. Every new
Wave32 F32 candidate is also 64 VGPR, 108 SGPR, zero spill, and 16
subgroups/SIMD, but uses zero LDS. Thus the K1/K2/K4/R2 regression is not
explained by a changed VGPR occupancy class. K4 expanded the generated code
to 12,236 B without reducing the runtime dependency enough to win. The
Wave64 path has fewer VGPRs and more reported subgroups/SIMD, yet is slower;
this further rejects “Wave64 wins because it has better occupancy” as an
explanation for this shape.

Offline SPIR-V disassembly/validation of the new binaries found zero
`OpControlBarrier`, one `OpGroupNonUniformFAdd` reduction, `LocalSize 32 1 1`
for K1/K2/K4, and `LocalSize 32 2 1` for R2. The K4 module contains aligned
`OpLoad %ushort ... Aligned 2` operations for the packed q-pairs and aligned
F32 activation loads; no unsafe byte-addressing was introduced. This confirms
the intended load type at SPIR-V level. The driver statistics do not expose
the final AMD VMEM opcode selection, so that part remains unproven without a
lower-level ISA dump.

**Root-cause update:** the tested Wave32 F32 loss is **PROVEN not to be a
VGPR/spill/occupancy regression**. It is still **POSSIBLE** that the design
loses on F32 dequant/activation instruction count, code size, or memory
coalescing. This is not enough evidence to reject a future Wave32 integer or
activation-reuse design.

## Checkpoint 7 — non-uniform numerical validation ready

The harness now adds a deterministic non-uniform IQ4 payload and F32
activation fixture after timing. It dispatches every direct experimental
candidate again and compares all 25,600 outputs against a CPU F32 oracle. The
validation is excluded from timing and is intended to catch a lane/block
mapping error that the uniform `-66560` fixture could hide.

The code compiles successfully. The next Vulkan checkpoint is:

```text
DS4_QWEN_IQ4_WAVE32_BENCH_ONLY=1 \
DS4_QWEN_VULKAN_IQ4_ROWS4=1 \
DS4_QWEN_EXPERIMENTAL_IQ4_MATVEC_REG=0 \
DS4_QWEN_EXPERIMENTAL_IQ4_MATVEC_HYB=0 \
timeout 180s ./tests/test_qwen_vk_microbench
```

If it stops, resume from this command. The expected output includes both the
timing table and `IQ4_WAVE32_VALIDATE` lines for K1/K2/K4/R2/W64; append both
before changing the experiment.

## Checkpoint 8 — validation fixture failure, not a kernel verdict

The Checkpoint 7 Vulkan run completed without a hang, DEVICE_LOST, GPUVM
error, or numerical crash. The timing measurements remained in the same range
as Checkpoint 4, but every non-uniform validation line failed with essentially
the same result (`max_abs ≈ 6625.3`, cosine ≈ 0.067) for K1/K2/K4/R2/W64.

This is not credible as five independent shader failures: the existing direct
Wave64 path failed by the same amount, while its uniform fixture was exact.
The cause is in the validation fixture. `ds4_gpu_set_model_map()` registers a
translated Vulkan model arena copy; the validation then randomized the
original `model` allocation after registration. The CPU oracle read the
randomized original, while every shader still read the unchanged uniform arena
copy. `ds4_vk_note_host_write()` cannot repair that identity mismatch.

**Status:** the non-uniform validation result is invalid and does not change
the performance verdict. The next step is to refresh/register the exact
randomized model bytes in the Vulkan-visible arena, then rerun the same
validation. Do not promote or reject a kernel based on Checkpoint 8's invalid
oracle comparison.

## Checkpoint 9 — validation arena refresh fixed

The validation fixture now calls `ds4_gpu_model_range_replaced(model, 0,
weight_bytes)` after mutating the writable harness model. That API copies the
changed source range into the persistent Vulkan arena and marks the host-write
barrier; the activation tensor still receives its normal `ds4_vk_note_host_write()`.
This is a test-fixture correction only. It does not alter production model
layout, the IQ4 selector, or any decode path.

The build completed successfully (only the pre-existing unrelated
`ds4_vulkan.c` warning remains). Before the next Vulkan invocation, the exact
recovery command is:

```text
DS4_QWEN_IQ4_WAVE32_BENCH_ONLY=1 \
DS4_QWEN_VULKAN_IQ4_ROWS4=1 \
DS4_QWEN_EXPERIMENTAL_IQ4_MATVEC_REG=0 \
DS4_QWEN_EXPERIMENTAL_IQ4_MATVEC_HYB=0 \
timeout 180s ./tests/test_qwen_vk_microbench
```

This run repeats the same-session timing and then reruns the non-uniform CPU
oracle comparison. If the session stops, resume with this command and append
the complete timing and validation output here before making another change.

## Checkpoint 10 — arena/fixture identity probe ready

Checkpoint 9 still produced identical non-uniform failures for every direct
candidate, so the harness now verifies the invariant it was relying on before
dispatch: `memcmp(ds4_vk_model_translate(model), model, weight_bytes)` must
pass after the range refresh. It also prints the first activation and first
reference/GPU output. This separates a failed model refresh from an activation
visibility problem or an oracle/layout error without adding shader debug state.

The build completed successfully. The next Vulkan recovery command is:

```text
DS4_QWEN_IQ4_WAVE32_BENCH_ONLY=1 \
DS4_QWEN_VULKAN_IQ4_ROWS4=1 \
DS4_QWEN_EXPERIMENTAL_IQ4_MATVEC_REG=0 \
DS4_QWEN_EXPERIMENTAL_IQ4_MATVEC_HYB=0 \
timeout 180s ./tests/test_qwen_vk_microbench
```

This remains validation-only; no production shader or selector is touched.

## Checkpoint 11 — CPU oracle nibble order corrected

The Checkpoint 10 identity probe proved that the randomized model bytes reach
the Vulkan arena and that the first GPU result matches the shader's decoded
dot product. The remaining mismatch was in the CPU oracle: it grouped all
low nibbles before all high nibbles. Native IQ4_NL here is low/high
interleaved per byte, so the oracle now uses `byte = k / 2` and the nibble
selected by `k & 1`, matching both the production layout and the experimental
shader. The diagnostic also retains the arena `memcmp` and first-value fields
for this confirmation run.

The build completed successfully. Recovery command for the next Vulkan test:

```text
DS4_QWEN_IQ4_WAVE32_BENCH_ONLY=1 \
DS4_QWEN_VULKAN_IQ4_ROWS4=1 \
DS4_QWEN_EXPERIMENTAL_IQ4_MATVEC_REG=0 \
DS4_QWEN_EXPERIMENTAL_IQ4_MATVEC_HYB=0 \
timeout 180s ./tests/test_qwen_vk_microbench
```

This is the first valid non-uniform direct-dispatch validation checkpoint.
Append the complete timing and validation output before interpreting any
candidate result.

## Checkpoint 12 — F32 validation tolerance made explicit

The Checkpoint 11 run matched the corrected CPU oracle within
`max_abs=0.0044`, `RMS=0.00044`, and cosine 1 for every candidate, but the
harness marked it failed because `max_rel <= 1e-5` is not appropriate for
different F32 accumulation orders near small reference values. The
validation gate is now explicitly `max_abs <= 0.02` and `max_rel <= 1e-3`.
This remains a tight isolated-kernel check; it is not a production numerical
promotion gate. The build completed successfully.

Recovery command for the confirming Vulkan run:

```text
DS4_QWEN_IQ4_WAVE32_BENCH_ONLY=1 \
DS4_QWEN_VULKAN_IQ4_ROWS4=1 \
DS4_QWEN_EXPERIMENTAL_IQ4_MATVEC_REG=0 \
DS4_QWEN_EXPERIMENTAL_IQ4_MATVEC_HYB=0 \
timeout 180s ./tests/test_qwen_vk_microbench
```

Append the timing and validation lines. The performance verdict remains based
on the same-session CTRL comparison, not on relaxing this numerical check.

## Checkpoint 13 — final valid direct-dispatch result

The Checkpoint 12 Vulkan run completed successfully on Phoenix with no
DEVICE_LOST, GPUVM error, or hang. The corrected fixture reported
`model_refresh=yes`; all five non-uniform candidate validations passed. The
last tiny harness edit corrected the printed Wave64 local-X label from `32`
to the shader's actual `64`; it does not change the SPIR-V, dispatch, or any
timing result below.

### Performance

| tag | actual local / rows per WG | grid | host p50 / p95 / min (ms) | GPU p50 / p95 / min (ms) | host / GPU weight GB/s |
|---|---|---:|---:|---:|---:|
| CTRL | 32×1 / 4 | 640×10 | 0.327645 / 0.456826 / 0.324084 | 0.277968 / 0.279731 / 0.273720 | 28.128 / 33.155 |
| W32_K1 | 32×1 / 1 | 2560×10 | 0.349695 / 0.362735 / 0.343325 | 0.300691 / 0.302174 / 0.297405 | 26.354 / 30.649 |
| W32_K2 | 32×1 / 1 | 2560×10 | 0.350885 / 0.359145 / 0.340625 | 0.301693 / 0.303697 / 0.298207 | 26.265 / 30.548 |
| W32_K4 | 32×1 / 1 | 2560×10 | 0.351815 / 0.364045 / 0.345085 | 0.302575 / 0.303897 / 0.298447 | 26.196 / 30.459 |
| W32_K4_R2 | 32×2 / 2 | 1280×10 | 0.351375 / 0.372895 / 0.343055 | 0.301894 / 0.304298 / 0.297646 | 26.228 / 30.527 |
| W64_DIRECT | 64×4 / 4 | 640×10 | 0.364975 / 0.415746 / 0.359785 | 0.316000 / 0.317603 / 0.310630 | 25.251 / 29.165 |

The required direct gate is therefore:

```text
F32_WAVE64_DIRECT_RESULT = LOSS
```

The correct direct Wave64 kernel is 11.393% slower than CTRL by host p50 and
13.682% slower by GPU p50. The best Wave32 F32 probe is K1, 6.730% slower by
host p50 and 8.175% slower by GPU p50. K4 is 7.377% slower by host p50 and
8.852% slower by GPU p50; the four independent chains did not recover their
larger generated program. R2 is 7.243% / 8.607% slower. None reaches the
required 10% improvement, let alone the `<=230 us` promotion target.

`F32_WAVE32_RESULT = LOSS` for the tested K1/K2/K4/R2 set. The real decode
shape was `in_dim=640`, `out_dim=2560`, 10 selected slots, 1 token, and
9,216,000 logical IQ4 bytes. The timing used five warmups and 51 measured
samples per candidate in one process/session.

### Numerical validation

The random fixture used deterministic IQ4_NL bytes, finite `d=1`, and random
F32 activations. All candidates were compared against the CPU oracle over
25,600 outputs, after the arena refresh. Results were:

| tag | max_abs | max_rel | RMS | cosine | first ref / first GPU | pass |
|---|---:|---:|---:|---:|---:|---|
| W32_K1 | 0.0043945 | 0.0006940 | 0.0004462 | 1.000000 | 726.449646 / 726.447876 | yes |
| W32_K2 | 0.0041504 | 0.0005968 | 0.0004417 | 1.000000 | 726.449646 / 726.448059 | yes |
| W32_K4 | 0.0041504 | 0.0005927 | 0.0004398 | 1.000000 | 726.449646 / 726.448059 | yes |
| W32_K4_R2 | 0.0041504 | 0.0005927 | 0.0004398 | 1.000000 | 726.449646 / 726.448059 | yes |
| W64_DIRECT | 0.0043945 | 0.0005968 | 0.0004410 | 1.000000 | 726.449646 / 726.447998 | yes |

The isolated tolerance is `max_abs <= 0.02` and `max_rel <= 1e-3`, allowing
F32 accumulation-order differences while rejecting a format or address
mapping error. No candidate passed the performance gate, so no downstream MoE
parity, logits difference, Hello-128 greedy identity, or ENSO seed42 stream
test was warranted.

### Executable and SPIR-V evidence

The RADV executable-property dump for the experimental pipelines reported:

| pipeline | subgroup | waves/SIMD | VGPR | SGPR | spills SGPR/VGPR | LDS | code size |
|---|---:|---:|---:|---:|---:|---:|---:|
| IQ4 CTRL | 32 | 16 | 64 | 108 | 0 / 0 | 1024 B | 1632 B |
| W32_K1 | 32 | 16 | 64 | 108 | 0 / 0 | 0 B | 1952 B |
| W32_K2 | 32 | 16 | 64 | 108 | 0 / 0 | 0 B | 6480 B |
| W32_K4 | 32 | 16 | 64 | 108 | 0 / 0 | 0 B | 12236 B |
| W32_K4_R2 | 32 | 16 | 64 | 108 | 0 / 0 | 0 B | 12260 B |
| W64_DIRECT | 64 | 24 | 40 | 108 | 0 / 0 | 0 B | 7340 B |

SPIR-V validation/disassembly found `LocalSize 32×1` for K1/K2/K4,
`LocalSize 32×2` for R2, zero `OpControlBarrier`, one subgroup FAdd
reduction, and aligned `uint16` q-pair plus F32 activation loads. The
18-byte native block stride makes unconditional `uint32`/`uvec2` loads at
`block+2` unsafe because alignment alternates; the chosen 16-bit loads are
the naturally aligned packed width for this layout. No local AMD ISA compiler
was available, so final VMEM opcode selection remains unexposed. The large
K4 program and unchanged 64-VGPR/16-wave class provide stronger evidence than
source aesthetics, but do not isolate every instruction-level cost.

### A/B status

| requested isolation | status |
|---|---|
| A: Wave32 + K1 + one accumulator | implemented and measured; loss |
| B: Wave32 + K4 + four accumulators | implemented and measured; loss |
| C: Wave32 + K4 + wider packed loads | not implemented; native 18-byte alignment did not permit a safe unconditional 32-bit load, and no winner justified another branch |
| D: Wave32 + K4 + current activation quant path | not implemented; explicitly deferred after F32 candidates lost |
| E: Wave32 + K4 + F32 activation | represented by the measured K4 path; loss |

Per instruction, no further D/E branch or wrapper integration work was
started after the direct candidates failed the promotion gate.

## Wrapper and host-UB decision

The wrapper symptom remains exactly the previously reported structured
half-K result, but its direct counterpart is correct and slower. Therefore the
required gate says **do not debug the wrapper**. No shader debug buffer was
added for `pc.K`, subgroup state, lane masks, partials, or BDA fields, and no
Phase-2B `-O0`/aliasing/UBSan host audit was run. Those are justified only if a
correct direct Wave64 kernel first wins by at least 10% p50.

The two apparent numerical failures encountered during fixture development
were both harness issues and are now proven:

1. The first validation used a stale persistent model-arena copy after
   randomizing the writable source. `ds4_gpu_model_range_replaced()` fixed the
   source/arena identity, confirmed by a full `memcmp`.
2. The next CPU oracle grouped low nibbles before high nibbles; native IQ4_NL
   is low/high interleaved per byte. The corrected oracle matches the shader
   within F32 tolerance.

Neither issue changes the kernel performance results.

## ROOT CAUSE classification

| finding | classification | evidence / limit |
|---|---|---|
| Direct F32/Wave64 is slower than CTRL on Phoenix | **PROVEN** | same-session direct p50 and GPU timestamps; full-K and non-uniform correct |
| Tested F32 Wave32 K1/K2/K4/R2 do not beat CTRL | **PROVEN** | all valid candidates lose same-session p50 by 6.7–7.4% host and 8.2–8.9% GPU |
| Wave32 F32 loss is a VGPR/spill/occupancy regression | **DISPROVEN** | all W32 variants are 64 VGPR, zero spill, 16 waves/SIMD, same occupancy class as CTRL |
| K4 ILP alone pays back the cost on GFX1103 | **DISPROVEN** | K4 is slower than K1 and generated code is 12,236 B |
| F32 scalar dequant/activation work, load coalescing, and code size contribute to the loss | **STRONGLY SUPPORTED** | F32/no-LDS implementation, unchanged occupancy, K4 code expansion, measured loss; no final ISA dump to separate components |
| Wrapper half-K is caused by cache coherency | **POSSIBLE** | structured symptom, but wrapper state was not instrumented and no evidence supports coherency specifically |
| Wrapper half-K is an execution-state/ABI/host-UB class problem | **POSSIBLE** | exact K/2 symptom is structured; required direct gate prevented justified audit |
| Initial stale-arena validation failure | **PROVEN** | arena `memcmp` was absent before refresh and passed after `ds4_gpu_model_range_replaced()` |
| Later oracle nibble-order failure | **PROVEN** | first GPU value matched interleaved shader decode; corrected oracle passed all candidates |
| Current CTRL's LDS/activation reuse and integer-dot organization are useful on this shape | **STRONGLY SUPPORTED** | CTRL is faster despite same W32 occupancy class and 1,024 B LDS; this is attribution, not a component-isolated proof |

## HipFire ideas for later Qwen3.8/Qwen4_exp work

These are design notes only. No sidecar, repack, fusion, TP/EP change, or
production promotion was implemented in this task.

| idea | classification | ownership / format constraint |
|---|---|---|
| gate + up fusion using existing winning IQ2 primitive geometry | applicable with adaptation; interesting later | keep each expert independently addressable; native GGUF projections need separate decode-compatible pointers |
| shared activation staging/reuse | applicable with adaptation | likely useful for repeated expert/projection consumers; must be measured against LDS cost on Phoenix |
| fused projection families | applicable with adaptation | native GGUF is not HFQ4; fuse only with explicit per-expert base/stride metadata |
| GDN/QKVZA fusion concepts | interesting later, model-specific | may be applicable with adaptation, but do not assume projection format or state ownership; a cross-owner fusion can conflict with future TP/EP |
| routed expert epilogue fusion | applicable with adaptation | can reduce local partial traffic, but reduction/communication must remain owner-local before small payload exchange |
| architecture-specific dispatch | directly applicable | add a separately validated GFX1103/Phoenix branch; HipFire's gfx1100 dGPU selector is not evidence for 780M |
| per-CU-count tuning | directly applicable later | tune 12-CU Phoenix separately from 7900-class dGPU geometry; include p95 and watchdog stability |
| expert-parallel organization | applicable with adaptation | preserve `router → selected IDs → owner partition → compact local IDs → local expert kernel → small reduction/communication payload` |
| deterministic per-expert sidecar/repack | applicable with adaptation, not this task | acceptable only if experts remain independently addressable, movable node-by-node, and the format/version is deterministic |

Generic ideas worth carrying forward are Wave32 geometry, one-row workgroups,
independent accumulators, unrolling, wide loads where alignment permits,
dependency-chain breaking, and architecture/CU-specific dispatch. HFQ4-G256
packing, HFQ scale/zero metadata, and sidecar assumptions are format-specific
and cannot be copied into native IQ4_NL literally.

## Final recommendation

**NEXT EXPERIMENT:** QUARANTINE Wave64 and the measured F32 Wave32 kernels.
Do not touch production IQ2/IQ4 selected_rows4, grouped MoE prefill, TP/EP
ownership, or model layout. The next useful design is a third Wave32 native
IQ4_NL kernel that retains the control's activation/quantized or packed-integer
advantages while borrowing only the generic HipFire scheduling ideas. Start
with a safe native-GGUF packing strategy and explicit Phoenix measurements;
revisit wide loads, activation quantization, LDS, and fusion only through
isolated A/B gates. No candidate in this audit meets the promotion criteria.
