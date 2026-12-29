# Handoff — 2026-09-04 IQ4 packed Q8_0 activation LDS

Device: AMD Radeon 780M Graphics / RADV PHOENIX / GFX1103.  The production
IQ4 path remains `vk_matvec_iq4_nl_q8_0_selected_rows4_packed`.  This handoff
covers exactly one quarantined experiment: packed Q8_0 activation LDS for that
existing PACKED/PINGPONG kernel.

## Decision

The experiment is numerically correct and does reduce the activation LDS
representation, but it loses the authoritative GPU timestamp on the exact
production-shaped dispatch:

    PACKED baseline: 179.421 us p50
    packed activation: 186.234 us p50
    result: LOSS, +3.797%

`PACKED_Q8_0_ACTIVATION_LDS` is therefore rejected for promotion in the
current IQ4 PACKED/PINGPONG architecture and remains benchmark-only/quarantined.
The current IQ4 production shader was not changed.  No second small IQ4 patch
was stacked after this loss.  The compact-constant KVALUES probe remains
quarantined, as do the failed PIPE2-B and PIPE3 variants; none was retried.

The fresh whole-model profile makes the single next target:

    vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w

This is the GDN Q5 packed-weight path at 9.81 ms/token GPU and is now the
largest individual kernel.  The next task should re-audit that production
kernel, not apply another local IQ4 representation patch.

## Exact production dispatch

The focused A/B reproduces the real selected IQ4 down shape:

| property | value |
|---|---:|
| input dimension | 640 |
| output dimension | 2,560 |
| Q8_0 blocks per activation | 20 |
| Q8_0 block layout | 2-byte F16 d + 32 int8 qs = 34 bytes |
| IQ4_NL block layout | 2-byte F16 d + 16-byte qs = 18 bytes |
| selected slots | 10 |
| tokens | 1 |
| local size | 32 x 1 |
| subgroup | Wave32 |
| rows per workgroup | 4 |
| lanes per row | 8 |
| grid | 640 x 10 x 1 |
| focused weight span | 9,216,000 bytes |
| push-constant ABI | unchanged 80-byte selected-row PC |
| production dispatches/token | 48 |

The production path uses `flat_id = gl_WorkGroupID.y`, selected-expert
addressing, and either the expert-base or contiguous expert-stride mode.  The
focused harness uses the same 80-byte ABI and contiguous expert-stride mode;
its baseline timestamp is in the same class as the real-model authority of
about 175.5--180 us/dispatch.

The variant source is
[`vk_matvec_iq4_nl_q8_0_selected_rows4_packed_act.comp`](../../vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows4_packed_act.comp).
The interleaved focused entry point is
`DS4_QWEN_IQ4_PACKED_ACT_BENCH_ONLY=1` in
[`test_qwen_vk_microbench.c`](../../tests/test_qwen_vk_microbench.c).

## Baseline activation dataflow

The current PACKED shader still has the scalar Q8_0 activation path:

    Q8_0 qs bytes
      -> one narrow global byte load per lane
      -> sx_q[2][32] as sign-extended int LDS values
      -> scalar LDS reload
      -> v_bfe/shifts/v_perm/bit assembly
      -> xbits
      -> dotPacked4x8EXT

The activation F16 scale remains in `sx_d[2]`.  The IQ4 weight path is already
packed and is not part of this experiment:

    native 18-byte IQ4 block
      -> narrow qs/d loads
      -> sw_qpack[2][4][8] and sw_d[2][4]
      -> kvalues lookup and qpack assembly
      -> dotPacked4x8EXT

The existing one-block-lookahead PINGPONG schedule and all barriers are kept.

## Packed activation design

The opt-in variant changes only the Q8_0 `qs` view:

    32 signed bytes
      -> eight fixed dword loads at block + 2 + 4*lane, lanes 0..7
      -> sx_qpack[2][8] as packed uint32 LDS words
      -> one packed dword LDS load
      -> direct xbits
      -> existing dotPacked4x8EXT

The address is the native Q8_0 layout, including its offset-2 dword
alignment.  No buffer layout, quantization format, activation scale, weight
load, kvalues table, schedule, subgroup operation, or output arithmetic was
changed.  LDS is still used to share the activation across all four row
clusters; there is no subgroup broadcast/shuffle path.

## Current PACKED final-ACO audit

The production baseline was captured in the same process as the variant.  The
capture directory is:

    /tmp/iq4-packed-act-isa-20260904/

The baseline file is
`IQ4_PACKED_ACT_BASELINE_rows4_0000000000000000_exec0.Assembly.txt`, with the
corresponding ACO IR and statistics files in the same directory.

The baseline final ACO confirms the scalar activation anti-pattern:

* `global_load_i8` appears twice in the loop body (prime and next block);
* scalar activation stores write the 32-entry `sx_q` representation;
* activation consumption reloads scalar LDS data and performs byte extraction
  and repacking before the dot;
* Q8_0 d uses the existing `global_load_u16`/LDS scale path;
* the IQ4 weight stream uses unchanged narrow `global_load_u8`/`global_load_u16`
  operations, packed LDS, four kvalues `buffer_load_b32` loads, one integer
  dot, and three clustered DPP additions.

Relevant baseline totals:

| metric | PACKED baseline |
|---|---:|
| SGPR / VGPR | 108 / 64 |
| SGPR spills / VGPR spills | 0 / 0 |
| LDS | 1,024 B |
| code size | 2,552 B |
| instructions | 482 |
| VALU / SALU | 176 / 136 |
| VMEM / SMEM | 19 / 14 |
| VMEM / SMEM clauses | 12 / 13 |
| static `s_waitcnt` | 24 |
| branches | 25 |
| VOPD | 12 |
| ACO latency / inverse throughput | 4,355 / 791 |
| `ds_load` instructions | 6 |
| `ds_store` instructions | 9 |
| `v_perm_b32` | 6 |
| `v_bfe_u32` | 8 |
| `v_dot4_i32_iu8` | 1 |
| clustered DPP adds | 3 |
| `ds_bpermute` | 0 |
| subgroups per SIMD | 16 |

The representative consume sequence has the activation LDS read followed by
`s_waitcnt lgkmcnt(0)` and scalar extraction.  In the captured assembly the
activation read is around line 414, the wait is line 420, and the first
`v_bfe_u32` is line 421.  The four IQ4 kvalues loads are around lines 435--438;
the `vmcnt(2)`, `vmcnt(1)`, and `vmcnt(0)` waits precede the dot around lines
451, 453, 458, and 461.  This is the unchanged kvalues dependency ladder, not
an activation experiment.

The baseline global data opcodes are:

| final ACO opcode | count | role |
|---|---:|---|
| `global_load_i8` | 2 | Q8_0 activation qs, prime/next |
| `global_load_u16` | 4 | Q8_0/IQ4 scale fields |
| `global_load_u8` | 8 | native IQ4 qs bytes |
| `buffer_load_b32` | 4 | kvalues table |
| `global_store_b32` | 1 | output |

There are no hardware bandwidth counters in this run, so the path is not
classified as DRAM-saturated.  The source and final ACO point to a mixed
representation/latency path: scalar activation materialization, packed IQ4
weight decode, kvalues VMEM dependency, and the existing PINGPONG waits all
remain visible.

## Final ACO baseline versus packed activation

The variant capture is
`IQ4_PACKED_ACT_VARIANT_rows4_0000000000000000_exec0.Assembly.txt`, with ACO
IR and statistics beside it.  Final ACO, rather than GLSL appearance, is the
authority.

| metric | PACKED baseline | packed activation | delta |
|---|---:|---:|---:|
| SGPR / VGPR | 108 / 64 | 108 / 64 | unchanged |
| SGPR spills / VGPR spills | 0 / 0 | 0 / 0 | unchanged |
| LDS | 1,024 B | 1,024 B | unchanged |
| code size | 2,552 B | 2,628 B | +76 B / +3.0% |
| instructions | 482 | 507 | +25 / +5.2% |
| VALU / SALU | 176 / 136 | 177 / 158 | +1 / +22 |
| VMEM / SMEM | 19 / 14 | 19 / 14 | unchanged |
| VMEM / SMEM clauses | 12 / 13 | 12 / 13 | unchanged |
| static `s_waitcnt` | 24 | 24 | unchanged |
| branches | 25 | 27 | +2 |
| copies | 106 | 123 | +17 |
| VOPD | 12 | 12 | unchanged |
| ACO latency / inverse throughput | 4,355 / 791 | 4,284 / 747 | -1.6% / -5.6% |
| `ds_load` instructions | 6 | 5 | -1 |
| `ds_store` instructions | 9 | 9 | unchanged |
| `v_perm_b32` | 6 | 4 | -2 |
| `v_bfe_u32` | 8 | 8 | unchanged |
| `v_dot4_i32_iu8` | 1 | 1 | unchanged |
| clustered DPP adds | 3 | 3 | unchanged |
| `ds_bpermute` | 0 | 0 | unchanged |
| subgroups per SIMD | 16 | 16 | unchanged |

The global instruction comparison is:

| final ACO opcode | PACKED baseline | packed activation | interpretation |
|---|---:|---:|---|
| `global_load_i8` | 2 | 0 | activation replaced |
| `global_load_b32` | 0 | 2 | activation dword replacement |
| `global_load_u16` | 4 | 4 | unchanged scale fields |
| `global_load_u8` | 8 | 8 | unchanged IQ4 qs |
| `buffer_load_b32` | 4 | 4 | unchanged kvalues |
| `global_store_b32` | 1 | 1 | unchanged output |

The activation-specific ACO effect is real but incomplete as a performance
optimization:

* scalar `sx_q` stores become eight-lane packed dword stores to the packed
  activation region; the dynamic store footprint is 32 scalar dwords versus
  8 packed dwords per Q8_0 block;
* the scalar activation reload/repack sequence becomes one packed `ds_read_b32`
  and direct `xbits`; the activation-side `v_perm_b32` count falls by two;
* the activation read is visible in ACO as `ds_read_b64` for the scalar path
  versus `ds_read_b32` at the packed activation offset for the variant;
* Q8_0 `d`, IQ4 weight loads, IQ4 packed LDS, kvalues loads, dot count, and
  DPP reduction remain present;
* the static VMEM count and clause count do not fall: ACO emits two
  `global_load_b32` instructions for the masked eight-lane activation loads,
  versus two `global_load_i8` instructions for the baseline;
* the `lane < 8` representation requires extra exec-mask/control handling and
  address arithmetic.  This accounts for the +22 SALU, +25 instructions, and
  two extra branches.  The `vmcnt` distribution also shifts from
  4/2/2 (`vmcnt(0/1/2)`) to 6/1/1 without reducing the total wait count.

The variant has no duplicate IQ4 weight loads, no unexpected weight branch
ladder, no `ds_bpermute`, and no code-size explosion.  However, the saved
activation LDS/repack work is not enough to overcome the additional control
and unaligned dword-load address path.  The ACO latency estimate is slightly
lower, but GPU timestamps reject the variant; the estimate is not authority.

Representative final-ACO locations in the variant are the two activation
`global_load_b32` instructions around assembly lines 80 and 293, the packed
activation `ds_load_b32` around line 476, its `lgkmcnt(0)` wait around line
488, and the unchanged IQ4 dot at line 489.  The four kvalues loads and their
descending VMEM waits remain around lines 469--485.

## Real-shape focused A/B

The command was run in one session with five warmups and 51 measured samples,
interleaving baseline and variant dispatches and bracketing every dispatch with
GPU timestamps:

    DS4_VK_CAPTURE_INTERNAL_REPS=1 \
    DS4_VK_DUMP_DIR=/tmp/iq4-packed-act-isa-20260904 \
    DS4_QWEN_IQ4_PACKED_ACT_BENCH_ONLY=1 \
    DS4_QWEN_IQ4_DUMP_REGS=1 \
    ./tests/test_qwen_vk_microbench

Evidence: `/tmp/iq4-packed-act-bench-20260904.log`.

| path | host p50 (ms) | host p95 (ms) | host min (ms) | GPU p50 (us) | GPU p95 (us) | GPU min (us) | max abs vs reference |
|---|---:|---:|---:|---:|---:|---:|---:|
| production PACKED | 0.228844 | 0.325065 | 0.212573 | 179.421 | 180.783 | 176.215 | 0 |
| PACKED + packed Q8_0 activation | 0.235813 | 0.268984 | 0.219343 | 186.234 | 187.276 | 183.068 | 0 |

Baseline-to-variant ratios are 1.037972 at GPU p50 and 1.035912 at GPU
p95.  Both paths are finite and the baseline/variant output difference is
exactly zero.  The focused result is therefore a performance loss, not a
correctness failure.

## Correctness and safety

Passed for the isolated variant:

* `make vulkan-shaders` compiled the GLSL successfully;
* `spirv-val --target-env vulkan1.3`
  `vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_packed_act.spv`
  passed;
* exact CPU reference comparison: baseline `max_abs=0`, variant `max_abs=0`;
* baseline-versus-variant `max_diff=0`;
* zero SGPR spills and zero VGPR spills;
* focused run exited normally with no `DEVICE_LOST`, GPUVM, device-fault, or
  validation error output.

The focused GPU gate failed, so full Vulkan parity and a full-model run with
the variant were intentionally not performed.  The production PACKED path
was not changed and retains the prior full Vulkan parity result of 1,956
checks and 0 failures.  The fresh production profile below also completed
without a GPU fault and generated all eight requested tokens.

## Fresh full-model profile

After the focused loss, the model was profiled again with production PACKED
IQ4 and without either IQ4 experimental selector:

    env -u DS4_QWEN_EXPERIMENTAL_IQ4_KVALUES_LUT \
        DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_PROFILE=1 DS4_VK_TS=1 \
        timeout 240s ./ds4 --vulkan --raw \
        -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
        -c 64 --temp 0 --seed 42 -p Hello -n 8

Evidence: `/tmp/iq4-packed-act-full-profile-20260904.log`.

Stable decode positions 2--7 had a median host time of about 73.08 ms/token.
The median sum of the per-kernel GPU timestamps was 69.327 ms/token.  The
profile generated all 8 tokens; reported generation throughput was 14.20 t/s
and is secondary context.

The ranked table below averages positions 2--7.  Percentages use the 69.327
ms GPU timestamp denominator.  It is the fresh production ranking after the
failed IQ4 activation probe.

| rank | kernel/path | GPU ms/token | us/dispatch | dispatch count | % total GPU token |
|---:|---|---:|---:|---:|---:|
| 1 | `attn_gdn / vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv` | 9.807 | 140.11 | 70 | 14.15% |
| 2 | `moe / vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv` | 8.442 | 175.88 | 48 | 12.18% |
| 3 | `attn_gdn / vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_spv` | 7.500 | 208.39 | 36 | 10.82% |
| 4 | `moe / vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act_spv` | 7.478 | 79.57 | 94 | 10.79% |
| 5 | `moe / vk_shared_gate_up_q5_k_swiglu_split_weights_spv` | 4.438 | 94.39 | 47 | 6.40% |
| 6 | `logits / vk_matvec_q4_k_q8_k_dp4_rows4_packed_act_spv` | 3.390 | 3,390.28 | 1 | 4.89% |
| 7 | `hc_attn / matvec_q8_0` | 3.165 | 32.99 | 96 | 4.57% |
| 8 | `hc_ffn / matvec_q8_0` | 3.162 | 32.93 | 96 | 4.56% |
| 9 | `moe / vk_matvec_f32_spv` | 2.527 | 26.34 | 96 | 3.65% |
| 10 | `qsa_proj / vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv` | 2.467 | 205.62 | 12 | 3.56% |
| 11 | `attn_gdn / vk_gdn_recurrence_decode_spv` | 2.172 | 60.34 | 36 | 3.13% |
| 12 | `hc_ffn / vk_rms_norm_spv` | 1.740 | 36.23 | 48 | 2.51% |
| 13 | `hc_attn / vk_rms_norm_spv` | 1.733 | 36.14 | 48 | 2.50% |
| 14 | `qsa_proj / vk_matvec_q6_k_rows4_spv` | 1.532 | 63.80 | 24 | 2.21% |
| 15 | `attn_gdn / vk_gdn_conv_decode_spv` | 1.493 | 41.47 | 36 | 2.15% |
| 16 | `attn_gdn / vk_matvec_q6_k_rows4_spv` | 1.490 | 744.44 | 2 | 2.15% |
| 17 | `qsa_out / vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv` | 1.247 | 103.77 | 12 | 1.80% |
| 18 | `moe / matvec_q8_0` | 0.798 | 16.60 | 48 | 1.15% |
| 19 | `hc_ffn / vk_matvec_f32_spv` | 0.748 | 15.54 | 48 | 1.08% |
| 20 | `hc_attn / vk_matvec_f32_spv` | 0.728 | 15.16 | 48 | 1.05% |
| — | other 53 paths | 3.270 | — | 1,380 | 4.72% |

Aggregate fresh stages:

| stage | GPU ms/token | % total |
|---|---:|---:|
| `moe` | 24.812 | 35.79% |
| `attn_gdn` | 22.822 | 32.91% |
| `hc_ffn` | 5.790 | 8.35% |
| `hc_attn` | 5.762 | 8.31% |
| `qsa_proj` | 4.128 | 5.96% |
| `logits` | 3.412 | 4.92% |
| `qsa_out` | 1.267 | 1.83% |
| `qsa_indexer` | 0.525 | 0.76% |
| `ple` | 0.492 | 0.71% |

The profile proves that IQ4 is no longer the largest individual path.  Its
fresh 175.88 us/dispatch remains essentially at the prior 175--180 us
authority, while GDN Q5 is 9.807 ms/token across 70 dispatches.  The result is
not a reason to reopen kvalues, PIPE2-B, PIPE3, or another local IQ4 staging
patch.

## Updated IQ4 gap versus llama.cpp

| implementation | GPU us/dispatch |
|---|---:|
| DS4 production PACKED, fresh profile | 175.88 |
| llama.cpp reference | about 98--99 |
| absolute gap | about 77--78 us |
| relative gap | about 1.78x |

The packed activation variant is 186.23 us in the focused harness and does
not narrow this gap.  The remaining meaningful IQ4 question is architectural,
not another small representation patch: a llama-inspired K-split/
row-replicated Wave32 design with four-row activation reuse, multiple
independent accumulators, and more useful work between load and wait.  That is
deferred and is not the next implementation recommendation in this handoff.

## Promotion status and next step

Promotion status:

    current production IQ4 PACKED: retained
    packed Q8_0 activation variant: quarantined, not promoted
    production selector/ABI/grid: unchanged

Exactly one recommended next implementation:

    Re-audit and optimize
    vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w
    (GDN Q5 packed-weight path), using a fresh final-ACO audit before selecting
    one isolated experiment.

Do not implement that target in this task's IQ4 variant or combine it with any
new IQ4 work.
