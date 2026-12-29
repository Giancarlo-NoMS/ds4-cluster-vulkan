# Shared-expert Q5 gate/up + SwiGLU audit and split-weight experiment

Date: 2026-09-04  
Device: AMD Radeon 780M Graphics / RADV PHOENIX / GFX1103

## Decision

`SHARED_Q5_GATE_UP_SPLIT_WEIGHTS = CONFIRMED`

Promotion status: `PROMOTED_DEFAULT`.

The production Q5 shared-expert selector now uses
`vk_shared_gate_up_q5_k_swiglu_split_weights_spv`.  The original fused shader
remains available as an explicit fallback/debug path:

    DS4_QWEN_SHARED_Q5_SPLIT_WEIGHTS=0

The experiment was not a packed-activation experiment.  The final baseline
ISA showed F32 activation loads and no Q8_K or LDS activation materialization,
so the Q5/Q6/GDN packed-activation pattern was not applicable here.  The one
tested change reduced the live range of the gate and up Q5 block objects while
keeping one fused gate/up+SwiGLU dispatch and reusing each activation load for
both projections.

Focused real-shape GPU time improved from `100.711 us` to `99.669 us` p50.
In the real model, the shared Q5 subtotal improved from approximately
`4.46 ms/token` to `4.44 ms/token` for 47 dispatches.  The experimental final
ACO removed the baseline's two spilled SGPRs without increasing VMEM or
duplicating weight loads.  Full Vulkan parity completed with `1956 checks,
0 failures`.

## Exact production shape

The Qwen3.8-Flash-Next shared expert has one fused Q5 gate/up projection per
shared-expert layer.  The decode dispatch is one token and one output row per
workgroup:

| item | value |
|---|---:|
| input dimension | 2,560 F32 values |
| gate output dimension | 640 |
| up output dimension | 640 |
| tokens | 1 |
| Q5_K blocks per row | 10 |
| Q5_K block size | 176 B |
| gate weight span | 1,126,400 B |
| up weight span | 1,126,400 B |
| combined gate+up weight fixture | 2,252,800 B |
| activation span | 10,240 B |
| gate output span | 2,560 B |
| up output span | 2,560 B |
| fused mid output span | 2,560 B |
| local size | 32 x 1 x 1 |
| Wave size / subgroup | Wave32 / 32 |
| rows per workgroup | 1 |
| lanes per row | 32 lanes cover one row |
| grid | 640 x 1 x 1 |
| specialization constants | none; default pipeline |
| dispatch ABI | 72 B BDA push constants |

The push constants are six 64-bit addresses (`wg`, `wu`, `x`, `dst_gate`,
`dst_up`, `dst_mid`) followed by `in_dim`, `out_dim`, `n_tok`, `clamp`,
`store_gate_up`, and `pad`.  The production wrapper and the focused harness
use the same ABI.  The wrapper selection is in
[ds4_vulkan.c:9447](../../ds4_vulkan.c:9447), and the fused baseline dataflow
is in
[vk_shared_gate_up_q5_k_swiglu.comp:1](../../vulkan/shaders/vk_shared_gate_up_q5_k_swiglu.comp:1).

The fused role is:

    one F32 activation load
      -> Q5 gate dot and Q5 up dot
      -> subgroup reduction of both accumulators
      -> optional gate/up stores
      -> SiLU(gate) * up -> mid store

Gate and up are not two production dispatches.  The same activation values are
consumed by both accumulators before the lane-0 SwiGLU write.

## Baseline final-ACO/dataflow audit

The current production baseline was captured as
`/tmp/shared-q5-split-isa-20260904/SHARED_Q5_BASELINE_REAL_SHAPE_0000000000000000_exec0.*`.
The final assembly, rather than GLSL appearance, gives this dataflow.

### A. Activation loading and staging

The activation is F32, not Q8_K.  The baseline has two static
`global_load_b128` instructions in the block loop body, corresponding to the
two `vec4` pieces consumed by a lane.  For the ten-block production row this
is repeated by the loop; the same loaded values feed both gate and up FMA
paths.  There is:

    no shared int[256]
    no Q8_K quantization
    no activation LDS store/load round-trip
    no activation byte sign-extension/repack path

The first activation load is issued well before its `s_waitcnt vmcnt(0)`
consumer (assembly lines 360 and 595 in the baseline capture); the second has
a similarly long gap (lines 1417 and 1646).  Activation latency is therefore
partly hidden by Q5 decode work.  A packed Q8_K activation LDS variant would
have changed the representation that the baseline does not use, so it was
rejected before implementation.

### B. Gate and up Q5 weight loading

Each Q5 block is loaded through uniform scalar memory operations.  The final
ISA contains the same eight Q5 block load instructions per loop body for both
streams: `s_load_b512`, `s_load_b512`, `s_load_b256`, and `s_load_b128` for
gate, followed by the same four widths for up.  The baseline loads both full
block objects before decoding them and then waits on `lgkmcnt(0)` before the
decode path.

There is no global weight transaction stream and no duplicated weight-load
sequence.  The concern exposed by the ISA is the simultaneous gate+up scalar
live range: pre-scheduling needs 110 SGPRs and the baseline reports two
spilled SGPRs, even though its scratch allocation is zero.

### C. Q5 decode and accumulation

The block metadata and byte payload are selected through dynamic lane/group
indices.  The final ISA is control-flow/SALU heavy: `995 SALU`, `629 VALU`,
and `73` branches.  Scale/minimum selection, qh-bit extraction, qs nibble
selection, and masking dominate the instruction shape more than activation
movement.

Gate and up are interleaved.  The baseline has two accumulator chains and
`v_dual_fmac_f32`/VOPD instructions, so it already preserves useful projection
fusion.  There is no `v_dot4_i32` in this fused F32-activation shader; the
integer dot path in the separate Q5/Q8_K rows4 kernels must not be conflated
with this kernel.

### D. Intermediate values, SwiGLU, and output

Gate/up partial sums stay in registers.  No gate/up intermediate is written to
LDS or memory.  Only after the two subgroup reductions does lane 0 perform the
optional two output stores and the `exp`/reciprocal/multiply sequence for
`SiLU(gate) * up`.  This tail is small relative to the ten-block Q5 decode.

The baseline was therefore classified as mixed, with the actionable portion
being scalar Q5 staging/decode and SGPR live-range pressure.  It was not
classified as an activation-LDS, DRAM-saturation, or missing-dot problem; no
hardware counters were used to claim DRAM saturation.

## Rationale for the one experiment

The only production-relevant change tested was:

    vk_shared_gate_up_q5_k_swiglu_split_weights.comp

The variant is at
[vk_shared_gate_up_q5_k_swiglu_split_weights.comp:1](../../vulkan/shaders/vk_shared_gate_up_q5_k_swiglu_split_weights.comp:1).
For each Q5 block it loads the two F32 activation vectors once, processes the
gate block in one lexical scope, then processes the up block in a second scope
using the same activation registers.  Thus the gate and up Q5 block objects do
not need to be live simultaneously.  It preserves:

    Wave32 and local size 32
    one output row per workgroup and grid 640x1x1
    Q5_K layout and weight addresses
    F32 activation format
    gate/up fusion and activation reuse
    subgroup reductions and SwiGLU arithmetic
    72-byte ABI and all output spans

This is one variable: Q5 weight live-range/staging order.  It does give up
some of the baseline's gate/up dual-FMA interleaving; that tradeoff was left
visible to final ACO and GPU timing rather than hidden in source-level
reasoning.

## Final ACO comparison

Captures:

    /tmp/shared-q5-split-isa-20260904/

The production-shape final ACO statistics are:

| metric | baseline | split-weight | result |
|---|---:|---:|---|
| SGPR allocated | 108 | 108 | unchanged |
| VGPR allocated | 64 | 64 | unchanged |
| SGPR spills | 2 | 0 | improved |
| VGPR spills | 0 | 0 | unchanged |
| LDS allocation | 0 B | 0 B | unchanged |
| scratch | 0 B | 0 B | unchanged |
| code size | 10,664 B | 10,720 B | +0.5% |
| instructions | 2,170 | 2,196 | +1.2% |
| branches | 73 | 74 | +1 |
| VALU | 629 | 633 | +4 |
| SALU | 995 | 998 | +3 |
| VMEM | 5 | 5 | unchanged |
| SMEM | 14 | 14 | unchanged |
| VMEM clauses | 4 | 3 | -1 |
| SMEM clauses | 6 | 7 | +1 |
| `s_waitcnt` | 10 | 11 | +1 |
| `ds_load` | 0 | 0 | unchanged |
| `ds_store` | 0 | 0 | unchanged |
| `v_perm_b32` | 2 | 2 | unchanged |
| `ds_bpermute` | 0 | 0 | unchanged |
| `v_dot4_i32` | 0 | 0 | unchanged |
| VOPD | 12 | 4 | -8 |

Static opcode detail confirms that the change did not accidentally create a
second weight stream:

| final ACO detail | baseline | split-weight |
|---|---:|---:|
| `global_load_b128` activation | 2 | 2 |
| `global_store_b32` output | 3 | 3 |
| `s_load_*` total | 14 | 14 |
| Q5 block `s_load_*` per loop body | 8 | 8 |
| `v_dual_fmac_f32` | 7 | 0 |
| FMA/FMAC instruction lines | 26 | 36 |

Both versions have zero LDS activity because this fused path was already
register-based for activation.  The split variant removes the two SGPR spills
and lowers pre-scheduling SGPR usage from 110 to 68, but the allocated SGPR
class remains 108.  The cost is visible: dual FMA/VOPD use falls, code and
instruction count rise slightly, and one additional wait appears.  No
VMEM/global-load explosion, hidden duplicate load, `ds_bpermute`, or branch
catastrophe appears.

## Focused real-shape A/B

The focused harness is
[test_qwen_vk_microbench.c:433](../../tests/test_qwen_vk_microbench.c:433).
It dispatches the actual fused ABI and shape (`2560x640`, ten 176-byte Q5
blocks per row, two weight spans, F32 activation, grid `640x1x1`).  It is not
the standalone Q5 matvec proxy.  The baseline is in the same performance class
as the production `~94.9 us/dispatch` authority.

Run:

    env DS4_QWEN_SHARED_Q5_SPLIT_WEIGHTS_BENCH_ONLY=1 \
        timeout 180s ./tests/test_qwen_vk_microbench

The measurement used 5 warmups and 51 samples, with baseline and variant
interleaved in one session and GPU timestamps around each dispatch:

| path | host p50 | host p95 | host min | GPU p50 | GPU p95 | GPU min | max abs vs CPU reference |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.149952 ms | 0.167052 ms | 0.141452 ms | 100.711 us | 108.406 us | 99.188 us | 7.93457e-4 |
| split-weight | 0.149002 ms | 0.162052 ms | 0.142212 ms | 99.669 us | 105.360 us | 98.106 us | 7.93457e-4 |

The split/baseline GPU ratios were `0.989654` p50 and `0.971904` p95.  All
640 gate values, 640 up values, and 640 mid values were finite.  The maximum
baseline-vs-split difference was zero for the captured fixture.  The CPU
reference uses the complete Q5 qh/qs/scale addressing and the fused
`SiLU(gate)*up` result; it is not a constant-output smoke test.

Focused result: `WIN`, with a small but real GPU timestamp improvement and
zero spills in the experimental pipeline.

## Full-model A/B

The same Qwen model, context, prompt, seed, and `-n 8` run were used for both
processes:

    /tmp/shared-q5-baseline-full-20260904.log
    /tmp/shared-q5-split-full-20260904.log

Steady-state token positions 2--7 gave:

| path | shared Q5 GPU p50 per dispatch | aggregate shared Q5 | profile-token median | generation |
|---|---:|---:|---:|---:|
| baseline | 94.96 us | 4.46 ms/token | 75.82 ms | 13.20 t/s |
| split-weight | 94.44 us | 4.44 ms/token | 75.69 ms | 13.32 t/s |

The shared subtotal is the authoritative full-model comparison: 47 dispatches
per token and a consistent improvement of roughly 23--25 us/token.  The total
profile-token difference is small and noisy, but did not regress.  The
neighboring Q5/Q6 GDN, QSA, logits, and other kernel totals stayed within the
run-to-run spread; they were not changed by this experiment.

The final promoted default profile was recorded in
`/tmp/shared-q5-promoted-full-20260904.log` with the selector unset.  It
reported the split pipeline, completed eight generated tokens, and had no
`GPUVM`, `DEVICE_LOST`, or device-fault message in the application log.

## Correctness and safety

- focused exact CPU reference: both paths max absolute error `7.93457e-4`;
- focused baseline-vs-experiment output difference: `0` for gate, up, and mid;
- focused outputs: finite;
- final ACO experimental SGPR spills: `0`;
- final ACO experimental VGPR spills: `0`;
- full Vulkan parity with `DS4_QWEN_SHARED_Q5_SPLIT_WEIGHTS=1`:
  `1956 checks, 0 failures`;
- full-model promoted run: completed normally, no `DEVICE_LOST`, GPUVM, or
  application-reported device fault;
- production fallback: `DS4_QWEN_SHARED_Q5_SPLIT_WEIGHTS=0` selects the old
  fused shader.

The host `dmesg` tail still contains an older amdgpu ring-reset/device-wedge
record from a pre-existing process at 13:46:19.  No new reset was emitted by
the focused, parity, baseline full-model, or promoted full-model runs, so the
historical record was not attributed to this pipeline.

## Fresh promoted ranked GPU profile

The fresh default profile is
`/tmp/shared-q5-promoted-full-20260904.log`.  At a stable token, the Vulkan
timestamp stage sum was approximately `71.93 ms/token` (close to the prior
`~72.34 ms/token` authority); the host profile line was `75.50 ms/token`.
The table below uses the GPU timestamp sum for percentages.  Values are
aggregated per token; `us/dispatch` is the corresponding GPU timestamp
average.

| kernel/path | GPU ms/token | us/dispatch | dispatch count | % total GPU token |
|---|---:|---:|---:|---:|
| `attn_gdn / vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_spv` | 11.55 | 164.95 | 70 | 16.1% |
| `moe / vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv` | 8.42 | 175.51 | 48 | 11.7% |
| `attn_gdn / vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_spv` | 7.52 | 209.02 | 36 | 10.5% |
| `moe / vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act_spv` | 7.48 | 79.55 | 94 | 10.4% |
| `moe / vk_shared_gate_up_q5_k_swiglu_split_weights_spv` | 4.44 | 94.36 | 47 | 6.2% |
| `logits / vk_matvec_q4_k_q8_k_dp4_rows4_packed_act_spv` | 3.38 | 3375.09 | 1 | 4.7% |
| `hc_attn / matvec_q8_0` | 3.16 | 32.89 | 96 | 4.4% |
| `hc_ffn / matvec_q8_0` | 3.15 | 32.78 | 96 | 4.4% |
| `qsa_proj / vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_spv` | 2.97 | 247.65 | 12 | 4.1% |
| `moe / vk_matvec_f32_spv` | 2.52 | 26.27 | 96 | 3.5% |
| `attn_gdn / vk_gdn_recurrence_decode_spv` | 2.18 | 60.42 | 36 | 3.0% |
| `hc_ffn / vk_rms_norm_spv` | 1.74 | 36.22 | 48 | 2.4% |
| `hc_attn / vk_rms_norm_spv` | 1.73 | 36.13 | 48 | 2.4% |
| `qsa_out / vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_spv` | 1.61 | 134.49 | 12 | 2.2% |
| `qsa_proj / vk_matvec_q6_k_rows4_spv` | 1.52 | 63.52 | 24 | 2.1% |
| `attn_gdn / vk_gdn_conv_decode_spv` | 1.52 | 42.09 | 36 | 2.1% |
| `attn_gdn / vk_matvec_q6_k_rows4_spv` | 1.49 | 744.23 | 2 | 2.1% |
| `moe / matvec_q8_0` | 0.79 | 16.53 | 48 | 1.1% |
| `hc_ffn / vk_matvec_f32_spv` | 0.75 | 15.59 | 48 | 1.0% |
| `hc_attn / vk_matvec_f32_spv` | 0.72 | 15.10 | 48 | 1.0% |
| `qsa_indexer / vk_matvec_bf16_spv` | 0.47 | 19.51 | 24 | 0.7% |
| `ple / matvec_q8_0` | 0.31 | 154.03 | 2 | 0.4% |
| `moe / vk_matvec_iq3_xxs_q8_k_selected_rows4_spv` | 0.27 | 135.42 | 2 | 0.4% |
| `attn_gdn / vk_gdn_recurrence_rms_spv` | 0.23 | 6.41 | 36 | 0.3% |
| `moe / vk_shared_gate_up_q6_k_swiglu_spv` | 0.19 | 190.44 | 1 | 0.3% |
| `qsa_attention / vk_qwen_attention_indexed_mixed_spv` | 0.16 | 13.01 | 12 | 0.2% |
| `ple / vk_rms_norm_spv` | 0.11 | 36.44 | 3 | 0.2% |
| `moe / vk_hc_weighted_sum_spv` | 0.11 | 2.24 | 48 | 0.2% |

Stage totals in the same stable profile were approximately: `moe 24.78 ms`
(`34.4%`, 768 dispatches), `attn_gdn 24.62 ms` (`34.2%`, 431), `hc_ffn
5.76 ms` (`8.0%`, 384), `hc_attn 5.76 ms` (`8.0%`, 384), `qsa_proj 4.63 ms`
(`6.4%`, 132), `logits 3.40 ms` (`4.7%`, 4), and `qsa_out 1.64 ms`
(`2.3%`, 36).  The remaining stages were each below 1%.

## Exactly one recommended next target

`attn_gdn / vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_spv`

This already-promoted GDN Q5/Q8_K rows4 path is now the largest individual
kernel at `11.55 ms/token` (`70 x 164.95 us`), so the next task should begin
with a fresh final-ISA/dataflow audit of that path.  Do not assume another
activation-packing change or port the shared-expert split automatically; the
new profile, not the previous shared-expert bottleneck, is the authority.
