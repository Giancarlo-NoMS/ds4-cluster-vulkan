# IQ4 PACKED second pass: kvalues lookup audit

Date: 2026-09-04  
Device: AMD Radeon 780M Graphics / RADV PHOENIX / GFX1103

## Decision

`IQ4_PACKED_KVALUES_COMPACT_CONSTANT = DISPROVEN`.

Promotion status: `QUARANTINED / NOT PROMOTED`.

The production IQ4 path is unchanged:

    vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv

It remains the default PACKED/PINGPONG implementation.  The one second-pass
probe removed the four hot-path `buffer_load_b32` table loads, but the final
ACO replaced them with a larger dynamic constant-selection network.  The
real-shape GPU timestamp regressed by 23.2%, so the probe is not in the
production selector and no full-model run was attempted with it.

The fresh production profile still places IQ4 at 8.42 ms/token, second among
individual paths.  It remains performance-relevant, but this representation
does not explain the DS4/llama.cpp gap and no second IQ4 implementation was
stacked in this task.

## Exact production shape

The selected-expert dispatch used by production and by the focused A/B is:

| item | value |
|---|---:|
| input dimension | 640 |
| output dimension | 2,560 |
| selected experts/slots | 10 |
| tokens | 1 |
| Q8_0 blocks per slot | 20 |
| Q8_0 block size | 34 B |
| IQ4_NL blocks per output row | 20 |
| IQ4_NL block size | 18 B |
| per-expert weight span | 921,600 B |
| focused model weight span | 9,216,000 B |
| focused activation span | 6,800 B |
| focused output span | 102,400 B |
| local size | 32 x 1 x 1 |
| wave/subgroup | Wave32 / 32 lanes |
| rows per workgroup | 4 |
| lanes per row | 8 |
| focused grid | 640 x 10 x 1 |
| production dispatches/token | 48 |
| dispatch ABI | 80-byte BDA push constants |

The ABI contains BDA references for weights, Q8_0 activations, selected
experts, output, and expert bases, plus dimensions, expert stride, and the
expert-base mode.  No ABI, grid, row geometry, Wave size, Q8_0 format, weight
load path, reduction, or output arithmetic changed.

The current production source is
[`vk_matvec_iq4_nl_q8_0_selected_rows4_packed.comp`](../../vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows4_packed.comp).

## Fresh PACKED final-ACO audit

The fresh capture is in:

    /tmp/iq4-second-pass-isa-20260904/

The production assembly is
`IQ4_PACKED_IQ4_LDS_rows4_0000000000000000_exec0.Assembly.txt`; its stats
file is the corresponding `.stats.txt`.

### Resource and instruction summary

| metric | production PACKED |
|---|---:|
| SGPR allocated | 108 |
| VGPR allocated | 64 |
| SGPR spills | 0 |
| VGPR spills | 0 |
| scratch | 0 B |
| LDS | 1,024 B |
| code size | 2,552 B |
| instructions | 482 |
| VALU | 176 |
| SALU | 136 |
| VMEM | 19 |
| SMEM | 14 |
| VMEM clauses | 12 |
| SMEM clauses | 13 |
| static `s_waitcnt` | 24 |
| branches | 25 |
| ACO latency estimate | 4,355 |
| ACO inverse-throughput estimate | 791 |

Opcode counts from final ACO are:

| opcode/category | count |
|---|---:|
| `global_load_i8` | 2 |
| `global_load_u16` | 4 |
| `global_load_u8` | 8 |
| `buffer_load_b32` | 4 |
| `global_store_b32` | 1 |
| `s_load_b32` | 7 |
| `s_load_b64` | 7 |
| `ds_load_b32` | 3 |
| `ds_load_b64` | 2 |
| `ds_load_2addr_b32` | 1 |
| `ds_store_b32` | 9 |
| `v_perm_b32` | 6 |
| `v_bfe_u32` | 8 |
| `v_dot4_i32_iu8` | 1 |
| clustered DPP adds, `v_add_nc_u32_dpp` | 3 |

There is no `ds_bpermute`, no duplicate weight stream, and no spill code.

### Dataflow decomposition

#### A. Q8_0 activation

The IQ4 PACKED shader still uses the existing scalar activation LDS view:

    Q8_0 bytes
      -> narrow global loads
      -> signed values in sx_q[2][32]
      -> LDS reload
      -> v_perm/bit assembly into xbits
      -> dotPacked4x8EXT

This is distinct from the packed IQ4 weight representation.  The activation
path was not changed in this task.  The packed weight representation and the
Q8_0 staging are both retained through the two-slot PINGPONG schedule.

#### B/C. IQ4 scale and qs loads

The IQ4 scales use narrow 16-bit loads.  The 16-byte `qs` payload is loaded
through narrow per-lane byte accesses and stored in `sw_qpack[2][4][8]`; the
consumer reads the packed LDS words directly.  The canonical 18-byte block
stride is not widened and no alignment-dependent ladder is present.

#### D. Packed IQ4 LDS

The current consumer has six LDS loads and nine LDS stores in final ACO.  The
two packed q words are combined with the activation bytes before the integer
dot.  The fixed one-dot/three-DPP reduction shape is intact.

#### E. Nibble and dequant work

The final ISA has eight `v_bfe_u32` and six `v_perm_b32`.  These include the
packed IQ4 nibble and activation-byte assembly; they are not all kvalues
operations.  The dot count is exactly one static `v_dot4_i32_iu8` and the
clustered row reduction is three DPP adds.

#### F. kvalues lookup

The indexed `const int kvalues_iq4nl[16]` is not free in final ACO.  The
compiler emits four `buffer_load_b32` instructions in the hot loop.  The
constant data is visible at the end of the assembly, but each dynamically
selected four-byte table entry is still loaded through the buffer path.

The lookup sequence is:

    q-index arithmetic
      -> four buffer_load_b32 table accesses
      -> vmcnt(2), vmcnt(1), vmcnt(0)
      -> q byte assembly
      -> v_dot4_i32_iu8

#### G/H. Dot, reduction, and scale/accumulate

After the q and x packed operands are assembled, one integer dot is reduced
with three clustered DPP additions.  The row scale is read from LDS and the
integer result is converted and accumulated with the existing F16-derived
scale path.  No arithmetic or accumulation restructuring was attempted.

#### I. PINGPONG waits and representative dependencies

Representative final-ACO distances are:

* the current packed activation LDS load is around assembly line 414 and its
  `s_waitcnt lgkmcnt(0)` is line 420, followed by the first extraction at
  line 421;
* the current packed IQ4 LDS loads are lines 440--441, their LDS wait is line
  442, and the first packed merge is lines 443--444;
* the four kvalues `buffer_load_b32` operations are lines 435--438;
  `vmcnt(2)` appears at line 451, `vmcnt(1)` at line 453, and `vmcnt(0)` at
  line 458 before the dot at line 461;
* prefetched next-block VMEM remains overlapped by the existing descending
  waits.  No deeper prefetch or alternate scheduling was introduced.

The current path is therefore mixed: packed IQ4 LDS removed the larger
byte-oriented weight materialization cost, but scalar Q8_0 activation staging,
narrow 18-byte IQ4 loads, nibble assembly, and the kvalues VMEM dependency all
remain.  The table lookup was the smallest directly exposed cost and was
selected first.  This is not a claim of DRAM saturation; no hardware bandwidth
counters were used.

## The one KVALUES experiment

The experiment source is
[`vk_matvec_iq4_nl_q8_0_selected_rows4_packed_kvalues_lut.comp`](../../vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows4_packed_kvalues_lut.comp).

It changes only the lookup representation.  The sixteen signed values are
encoded as four compile-time packed dwords:

    0xbfad9881, 0xf6eaddcf, 0x26190d01, 0x71594535

The shader dynamically selects a dword, shifts out the selected byte, and
sign-extends it.  It does not add a 64-byte LDS LUT, change the PINGPONG
depth, change global weight loads, alter activation staging, change rows/WG,
change Wave size, or add a branch ladder for the 18-byte layout.

The focused harness and its opt-in entry point are in
[`test_qwen_vk_microbench.c`](../../tests/test_qwen_vk_microbench.c):

    DS4_QWEN_IQ4_KVALUES_LUT_BENCH_ONLY=1 \
      ./tests/test_qwen_vk_microbench

This is the only production-relevant IQ4 experiment made in this task.

## Final ACO A/B

The paired capture is:

    /tmp/iq4-kvalues-isa-20260904/

| metric | PACKED baseline | compact-constant LUT | delta |
|---|---:|---:|---:|
| SGPR allocated | 108 | 108 | unchanged |
| VGPR allocated | 64 | 64 | unchanged |
| SGPR spills | 0 | 0 | unchanged |
| VGPR spills | 0 | 0 | unchanged |
| LDS | 1,024 B | 1,024 B | unchanged |
| code size | 2,552 B | 2,660 B | +4.2% |
| instructions | 482 | 507 | +25 |
| VALU | 176 | 208 | +32 |
| SALU | 136 | 132 | -4 |
| VMEM | 19 | 15 | -4 |
| SMEM | 14 | 14 | unchanged |
| VMEM clauses | 12 | 11 | -1 |
| SMEM clauses | 13 | 13 | unchanged |
| static `s_waitcnt` | 24 | 21 | -3 |
| LDS loads | 6 | 6 | unchanged |
| LDS stores | 9 | 9 | unchanged |
| `v_perm_b32` | 6 | 6 | unchanged |
| `v_bfe_u32` | 8 | 8 | unchanged |
| `v_dot4_i32_iu8` | 1 | 1 | unchanged |
| clustered DPP adds | 3 | 3 | unchanged |
| branches | 25 | 25 | unchanged |
| VOPD | 12 | 16 | +4 |
| ACO latency estimate | 4,355 | 2,885 | -33.8% |
| inverse-throughput estimate | 791 | 1,175 | +48.5% |

Global transaction counts were unchanged for the data path:

| final ACO opcode | PACKED | compact constant |
|---|---:|---:|
| `global_load_i8` | 2 | 2 |
| `global_load_u16` | 4 | 4 |
| `global_load_u8` | 8 | 8 |
| `buffer_load_b32` (kvalues) | 4 | 0 |
| `global_store_b32` | 1 | 1 |
| `s_load_b32` | 7 | 7 |
| `s_load_b64` | 7 | 7 |

The compact variant has 15 VMEM instructions because the four kvalues buffer
loads disappeared.  It also has nine `v_cndmask_b32_e32` versus zero in the
baseline and nine `v_lshrrev_b32_e32` versus one.  The four literal constants
are materialized with `v_mov_b32`; dynamic component selection became a
multi-stage compare/cndmask network.  The variant did not duplicate weights,
increase branches, add `ds_bpermute`, or create hidden global loads.  The
theoretical wait reduction was real, but final ACO shows that it was purchased
with substantially more VALU and a worse occupied-throughput shape.

Notably, the ACO latency estimate went down while inverse throughput went up.
The GPU timestamp below is authoritative and rejects this representation.

## Real-shape focused microbenchmark

The same-session interleaved run used 5 warmups and 51 measured samples, one
timestamp pair per dispatch.  The CPU oracle exercised all low/high nibbles,
all signed kvalues, and the canonical 18-byte block layout.

| path | host p50 (ms) | host p95 (ms) | host min (ms) | GPU p50 (us) | GPU p95 (us) | GPU min (us) | max abs vs exact reference |
|---|---:|---:|---:|---:|---:|---:|---:|
| production PACKED | 0.228833 | 0.240863 | 0.217873 | 179.341 | 180.062 | 178.259 | 0 |
| compact-constant lookup | 0.270142 | 0.272763 | 0.260093 | 220.940 | 221.902 | 219.697 | 0 |

The focused production baseline is in the same performance class as the
real-model `175.52 us/dispatch` result.  The variant is 1.231955x the
baseline at GPU p50 and 1.232361x at GPU p95.  Classification is `LOSS`:

    IQ4_PACKED_KVALUES_COMPACT_CONSTANT = DISPROVEN

Numerical correctness is not the reason for rejection: both paths were
finite, both matched the exact CPU reference, and baseline-versus-variant
`max_diff` was zero.

## Correctness and safety

Passed for the isolated experiment:

* `glslangValidator -V --target-env vulkan1.3 -Os`;
* `spirv-val --target-env vulkan1.3`;
* exact focused CPU reference: baseline `max_abs=0`, variant `max_abs=0`;
* focused baseline-versus-variant comparison: `max_diff=0`;
* zero SGPR spills and zero VGPR spills in both final ACO pipelines;
* focused process exited normally without `DEVICE_LOST`, GPUVM, or device
  fault output.

The variant did not pass the GPU performance gate, so full Vulkan parity and
full-model parity were intentionally not run with it.  The current production
PACKED path is unchanged and retains its prior full Vulkan parity result of
`1,956 checks, 0 failures`, with no production IQ4 GPUVM/device fault.  The
existing production evidence is recorded in
[`HANDOFF-2026-09-03-qwen-iq4-packed.md`](HANDOFF-2026-09-03-qwen-iq4-packed.md).

## Fresh full-model profile

After the focused loss, the profile was rerun with the production PACKED path
and no KVALUES selector:

    env -u DS4_QWEN_EXPERIMENTAL_IQ4_KVALUES_LUT \
        DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_PROFILE=1 DS4_VK_TS=1 \
        timeout 240s ./ds4 --vulkan --raw \
        -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
        -c 64 --temp 0 --seed 42 -p Hello -n 8

Evidence: `/tmp/iq4-second-pass-full-profile-20260904.log`.

The run generated all 8 requested tokens.  Stable decode positions 2--7 had
median host time about `73.17 ms/token`; the median Vulkan timestamp total was
about `69.36 ms/token`.  Generation throughput was `13.86 t/s` and is
secondary/noisy.  The table below is the fresh stable production ranking;
percentages use the 69.36 ms GPU timestamp denominator.

| kernel/path | GPU ms/token | us/dispatch | dispatch count | % total GPU token |
|---|---:|---:|---:|---:|
| `attn_gdn / vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv` | 9.81 | 140.16 | 70 | 14.14% |
| `moe / vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv` | 8.42 | 175.52 | 48 | 12.14% |
| `attn_gdn / vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_spv` | 7.50 | 208.27 | 36 | 10.81% |
| `moe / vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act_spv` | 7.47 | 79.48 | 94 | 10.77% |
| `moe / vk_shared_gate_up_q5_k_swiglu_split_weights_spv` | 4.43 | 94.31 | 47 | 6.39% |
| `logits / vk_matvec_q4_k_q8_k_dp4_rows4_packed_act_spv` | 3.39 | 3,390.92 | 1 | 4.89% |
| `hc_attn / matvec_q8_0` | 3.17 | 33.05 | 96 | 4.57% |
| `hc_ffn / matvec_q8_0` | 3.16 | 32.92 | 96 | 4.56% |
| `moe / vk_matvec_f32_spv` | 2.54 | 26.41 | 96 | 3.66% |
| `qsa_proj / vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv` | 2.47 | 205.54 | 12 | 3.56% |
| `attn_gdn / vk_gdn_recurrence_decode_spv` | 2.17 | 60.29 | 36 | 3.13% |
| `hc_attn / vk_rms_norm_spv` | 1.74 | 36.16 | 48 | 2.51% |
| `hc_ffn / vk_rms_norm_spv` | 1.73 | 36.14 | 48 | 2.49% |
| `qsa_proj / vk_matvec_q6_k_rows4_spv` | 1.53 | 63.69 | 24 | 2.21% |
| `attn_gdn / vk_matvec_q6_k_rows4_spv` | 1.49 | 745.66 | 2 | 2.15% |
| `attn_gdn / vk_gdn_conv_decode_spv` | 1.49 | 41.35 | 36 | 2.15% |
| `qsa_out / vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv` | 1.24 | 103.41 | 12 | 1.79% |
| `moe / matvec_q8_0` | 0.78 | 16.32 | 48 | 1.12% |
| `hc_ffn / vk_matvec_f32_spv` | 0.75 | 15.53 | 48 | 1.08% |
| `hc_attn / vk_matvec_f32_spv` | 0.73 | 15.22 | 48 | 1.05% |
| other 53 paths | 3.35 | — | 1,380 | 4.83% |

The aggregate stage totals in the same run were:

| stage | GPU ms/token | % total |
|---|---:|---:|
| `moe` | 24.77 | 35.8% |
| `attn_gdn` | 22.82 | 32.9% |
| `hc_ffn` | 5.77 | 8.3% |
| `hc_attn` | 5.77 | 8.3% |
| `qsa_proj` | 4.13 | 6.0% |
| `logits` | 3.41 | 4.9% |
| `qsa_out` | 1.26 | 1.8% |
| `qsa_indexer` | 0.51 | 0.7% |
| `ple` | 0.50 | 0.7% |

This profile answers the bottleneck question: the compact kvalues lookup is
not a win, and the largest remaining individual path is now the already
promoted GDN Q5 packed-weight kernel at 9.81 ms/token.  IQ4 remains the
second-largest individual path, but it should not be reopened with the failed
constant-selection representation.

## Updated DS4 versus llama.cpp IQ4 gap

| path | GPU us/dispatch | comparison |
|---|---:|---:|
| DS4 production PACKED | 175.52 | authority |
| llama.cpp reference | 98--99 | reference |
| absolute gap | +76.52--77.52 us | DS4 slower |
| relative gap | 1.77--1.79x | DS4/reference |
| rejected compact-constant probe | 220.94 | 2.23--2.25x llama |

The failed lookup probe therefore does not support a table-load explanation
large enough to close the gap.  A llama-like diagnostic architecture was not
built because the production-relevant smaller probe already failed and the
task forbids stacking another IQ4 implementation here.

## Exactly one recommended next target

Perform a fresh final-ACO audit and one isolated experiment on
`vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv`, the GDN Q5 packed-weight
kernel.  It is the largest individual GPU path in the new profile at
`9.81 ms/token` across 70 dispatches.  No implementation of that next step was
started here.

