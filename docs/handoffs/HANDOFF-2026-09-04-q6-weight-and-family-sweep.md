# HANDOFF-2026-09-04 — Q6 weight words and shader-family sweep

Date: 2026-09-04
GPU: AMD Radeon 780M / RADV PHOENIX / GFX1103
Model: Qwen3.8-Flash-Next UD-Q2_K_XL
Scope: Q6_K × Q8_K rows4 weight representation, followed by a read-only
shader-family audit.

## Executive result

The Q6 packed-weight-word experiment is **CONFIRMED and PROMOTED**.

The production path now uses:

```text
vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w_spv
```

It preserves the promoted packed Q8_K activation LDS path and changes only
the Q6 `ql/qh` view. On the exact GDN shape, GPU p50 fell from `208.877 us`
to `182.266 us` per dispatch (`-12.7%`), with exact output parity. In the
full model, the 36-dispatch Q6 subtotal fell from approximately `7.52` to
`6.57 ms/token` (`-0.95 ms/token`, approximately `-12.6%`).

The fresh default profile averages `68.348 ms/token` of GPU timestamp time
over stable decode positions. The largest aggregate family is the already
optimized Q5 `q5w` family, but the largest useful *new* shared opportunity is
the generic `matvec_q8_0` family at `7.507 ms/token` over 244 dispatches. Its
HC call sites account for approximately `6.33 ms/token`. The final ACO shows
no activation-LDS anti-pattern there; instead, each Wave32 computes one row
and reloads the same F32 activation independently for many output rows.

Exactly one next task is recommended at the end of this document: a
HC-specific Wave32 rows2 activation-reuse prototype for `matvec_q8_0`.
That task is not implemented here.

## Q6 production shape and ABI

The hot GDN projection is:

| field | value |
|---|---:|
| input dimension | 6144 |
| output dimension | 2560 |
| Q8_K blocks per activation row | 24 |
| native Q6 block size | 210 bytes |
| workgroup | `local_size_x=32`, `local_size_y=1` |
| subgroup | Wave32 |
| rows per workgroup | 4 |
| grid | `640 x 1 x 1` |
| dispatches/token | 36 |
| previous packed-activation authority | approximately 208 us/dispatch |

The packed Q6 path is dispatched through the existing `matvec_k_q8_common`
wrapper with the existing 40-byte push-constant ABI, the existing expert
addressing, the existing `210`-byte row stride, and the existing output
layout. No model repack or quantization change was made.

The native Q6_K block is laid out as:

```text
ql[128]  qh[64]  scales[16]  d[2] = 210 bytes
```

The exact focused harness line was:

```text
Q6_Q8K_PACKED_WEIGHT_WORDS shape=6144x2560 tokens=1 blocks=24
local=32x1 rows_per_wg=4 grid=640x1 weight_bytes=12902400
```

## Q6 baseline audit

The baseline was the promoted packed-activation shader:

```text
vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_spv
```

Its activation path was already the desired packed form:

```text
Q8_K qs dwords -> packed LDS -> packed LDS reload -> dotPacked operand
```

The remaining Q6 weight path was byte-oriented:

```text
Q6 ql/qh bytes -> global byte loads -> v_bfe/v_perm reconstruction
             -> packed four-byte dot operand -> dotPacked4x8EXT
```

The final ACO contained 64 `global_load_u8` payload loads, 64
`v_bfe_u32`, and 16 `v_perm_b32`. The eight `global_load_i8` operations are
the Q6 scale bytes; the `global_load_u16` is `d`. The two `global_load_b32`
operations are the already-packed activation loads, not Q6 weights.

The payload and decode counts were:

| operation | baseline |
|---|---:|
| `global_load_b32` | 2 activation |
| `global_load_u8` | 64 Q6 `ql/qh` payload |
| `global_load_i8` | 8 Q6 scale bytes |
| `global_load_u16` | 1 Q6 `d` |
| `global_store_b32` | 1 |
| `v_bfe_u32` | 64 |
| `v_perm_b32` | 16 |
| `v_dot4_i32_iu8` | 8 |
| `ds_load` | 5 static operations |
| `ds_store` | 2 static operations |
| `s_waitcnt` | 29 |

The ACO has a large load clause for the byte payload, followed by decode
work that consumes the values after the VMEM wait. The dot consumer also
requires `lgkmcnt(0)` after the packed activation reload. There is useful
address arithmetic, but the individual Q6 byte values are immediately fed
through field extraction/reassembly; the independent work is not enough to
make the byte materialization free. This is a mixed transaction/decode and
dependency cost, not a bandwidth-saturation claim.

## One Q6 experiment

The only production experiment was a packed/chunked Q6 weight view:

```text
vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w_spv
```

It keeps the canonical 210-byte model layout but reads the Q6 payload through
aligned dword BDA views. Four Q6 values are assembled from dword payloads,
with the existing dot operand and scale arithmetic retained. For the odd
210-byte block alignment, the helper reads aligned source words and merges
the two words instead of issuing an unaligned BDA dword access.

The experiment did not change:

- packed Q8_K activation LDS representation;
- Wave32, rows4, grid, or scheduling depth;
- Q6 scales, `d`, dequantization semantics, or reduction;
- `dotPacked4x8EXT` count and output arithmetic;
- the model file or its native block stride.

An intermediate source form using `uint` arrays inside a `block[]` view was
compiled and faulted: `std430` rounded its stride to 212 bytes and it could
not represent native 210-byte GGUF blocks. That invalid form was quarantined
before any timing or promotion claim. The final experiment uses explicit
byte-address views and was the only measured/promoted packed-weight
implementation.

Source: `vulkan/shaders/vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w.comp`.

## Final ACO baseline versus Q6 packed weights

The final RADV/ACO captures are preserved in
[`q6-isa/`](artifacts/q6-weight-and-family-sweep-20260904/q6-isa/). The
following counts are static final-ACO counts for one compiled shader.

| metric | packed activation baseline | packed activation + Q6 words | delta |
|---|---:|---:|---:|
| SGPR | 108 | 108 | 0 |
| VGPR | 64 | 64 | 0 |
| SGPR spills | 0 | 0 | 0 |
| VGPR spills | 0 | 0 | 0 |
| LDS | 1024 B | 1024 B | unchanged |
| code size | 6656 B | 3460 B | -48.0% |
| instructions | 1161 | 648 | -44.2% |
| VALU | 838 | 334 | -60.1% |
| SALU | 35 | 64 | +29 |
| VMEM | 76 | 44 | -32 |
| SMEM | 1 | 1 | 0 |
| VMEM clauses | 27 | 35 | +8 |
| `s_waitcnt` | 29 | 64 | +35 |
| `ds_load` | 5 | 6 | +1 |
| `ds_store` | 2 | 2 | 0 |
| `v_perm_b32` | 16 | 0 | -16 |
| `v_bfe_u32` | 64 | 0 | -64 |
| `v_bfi_b32` | 0 | 8 | +8 |
| `v_dot4_i32_iu8` | 8 | 8 | unchanged |
| branches | 4 | 20 | +16 |
| VOPD | 32 | 7 | -25 |

The global transaction change is the important part:

| final-ACO global load | baseline | Q6 words |
|---|---:|---:|
| `global_load_u8` Q6 payload | 64 | 0 |
| `global_load_b32` Q6 payload | 0 | 32 |
| `global_load_i8` scales | 8 | 8 |
| `global_load_u16` `d` | 1 | 1 |
| `global_load_b32` packed activation | 2 | 2 |
| static global-load instructions (assembly) | 75 | 43 |

The stats count reports 76 and 44 VMEM operations respectively because it
also includes the output store. In the table above, the load-only payload
count is shown separately: 75 versus 43 loads; the experiment has 34
`global_load_b32` operations in the assembly, of which 32 are Q6 payload and
2 are activation. The remaining 9 loads are the unchanged scale/`d` and
other typed operations represented by the ACO count. The decisive comparison
is 64 byte payload loads replaced by 32 dword payload loads, with no second
full weight stream.

The packed variant has more control flow because native 210-byte rows make
every other block start at byte offset 2. It therefore has more `s_waitcnt`
and branches in the static schedule, and the compiler's estimated issue
latency is worse (`22378` to `48016` cycles). GPU timestamps contradict that
static estimate: the reduced byte/decode stream wins decisively. GPU time is
the authority for this promotion.

The experiment introduces no `ds_bpermute`, no dot duplication, no weight
load explosion, no occupancy-class change, and no spills. The small LDS
count increase is in the unchanged packed activation synchronization path;
the experiment did not attempt to reduce activation LDS traffic.

Representative ACO scheduling remains consistent with the hypothesis. The
baseline issues a large byte payload clause and then performs byte-field
decode before each dot. The Q6-word shader issues aligned dword payloads and
uses short `vmcnt(1/0)` waits around the odd-block merge path, then a
single `lgkmcnt(0)` before each dot. The wait count is not lower, but the
byte-oriented `v_bfe`/`v_perm` chain is gone.

## Focused same-session A/B

The focused test used the exact production shape, random block-dependent Q6
and Q8_K data, the production descriptors, and the same local size/grid.
The final capture run was:

| variant | host p50 | host p95 | host min | GPU p50 | GPU p95 | GPU min | max abs vs reference |
|---|---:|---:|---:|---:|---:|---:|---:|
| packed activation baseline | 258.394 us | 274.785 us | 242.384 us | 208.877 us | 209.638 us | 204.709 us | 0 |
| Q6 packed weight words | 231.875 us | 254.355 us | 211.214 us | 182.266 us | 184.911 us | 179.742 us | 0 |

GPU ratios were `0.872602` at p50 and `0.882049` at p95. The experiment
matched the exact CPU/reference result (`max_diff=0`) and finished without a
fault in the final focused run. The post-capture safety rerun also passed:
GPU p50 `182.346 us`, p95 `183.829 us`, min `180.022 us`, `max_diff=0`.

The continuity fixture was retained in the harness, but the real-shape
result is the promotion authority. The preserved logs are in
[`q6-weight-words-focused-r5-20260904.log`](artifacts/q6-weight-and-family-sweep-20260904/q6-weight-words-focused-r5-20260904.log)
and
[`q6-weight-words-postcapture-safety-20260904.log`](artifacts/q6-weight-and-family-sweep-20260904/q6-weight-words-postcapture-safety-20260904.log).

## Full-model A/B and promotion

The full-model A/B used the same model, prompt, seed, context, and eight
generated tokens. Stable positions 2–7 gave:

| variant | Q6 GPU average | Q6 dispatch average | generation t/s |
|---|---:|---:|---:|
| packed activation baseline | ~7.52 ms/token | ~208.96 us | 13.59 |
| Q6 packed weight words | ~6.57 ms/token | ~182.61 us | 14.00 |

The Q6 delta is about `-0.95 ms/token` for 36 dispatches. The full-model
logs show no application `DEVICE_LOST`, GPUVM, or device-fault message in
either scoped A/B run. Full Vulkan parity with the packed-weight default
completed:

```text
ds4: Vulkan parity: 1956 checks, 0 failures
```

The default selector now chooses Q6 packed activation plus packed weight
words. The old packed-activation shader remains available with:

```text
DS4_QWEN_EXPERIMENTAL_Q6_PACKED_WEIGHT_WORDS=0
```

The default/opt-out selector is implemented in `ds4_vulkan.c`; the source
selection and fallback are preserved for debug and regression comparisons.

### Safety caveat

One broad ISA-capture invocation of `test_qwen_vk_microbench` later hit a
GPUVM fault/device reset after it had progressed through the IQ2/Q4 portions
of that multi-kernel harness. It did not fault during the Q6 focused A/B,
the post-capture Q6 safety rerun, the full-model Q6 experiment, or the full
parity run. The broad capture was stopped and quarantined; it is not used as
Q6 performance evidence. Its log is preserved as
[`q6-family-microbench-capture-20260904.log`](artifacts/q6-weight-and-family-sweep-20260904/q6-family-microbench-capture-20260904.log).

## Fresh post-promotion profile

The final fresh profile was run with the Q6 packed-weight path selected by
default. Stable positions 2–7 averaged:

```text
GPU timestamp total: 68.348 ms/token
host profile total median: approximately 72.24 ms/token
```

Stage totals in the same profile were approximately:

| stage | GPU ms/token | % of 68.348 ms |
|---|---:|---:|
| `moe` | 24.80 | 36.3% |
| `attn_gdn` | 21.90 | 32.0% |
| `hc_ffn` | 5.78 | 8.5% |
| `hc_attn` | 5.78 | 8.4% |
| `qsa_proj` | 4.12 | 6.0% |
| `logits` | 3.39 | 5.0% |
| `qsa_out` | 1.26 | 1.8% |
| remaining stages | ~1.32 | ~1.9% |

The complete source profile is preserved in
[`q6-weight-words-full-final-20260904.log`](artifacts/q6-weight-and-family-sweep-20260904/q6-weight-words-full-final-20260904.log).

### Ranked GPU kernels

Percentages use the fresh `68.348 ms/token` GPU timestamp denominator. The
table shows the top 20 kernel/path entries; `other` contains the remaining
entries.

| rank | kernel/path | GPU ms/token | us/dispatch | dispatches/token | % total GPU token |
|---:|---|---:|---:|---:|---:|
| 1 | `attn_gdn / vk_matvec_q5..._q5w` | 9.805 | 140.08 | 70 | 14.35% |
| 2 | `moe / vk_matvec_iq4..._packed` | 8.443 | 175.96 | 48 | 12.35% |
| 3 | `moe / vk_matvec_iq2..._packed_act` | 7.465 | 79.43 | 94 | 10.92% |
| 4 | `attn_gdn / vk_matvec_q6..._q6w` | 6.557 | 182.10 | 36 | 9.59% |
| 5 | `moe / vk_shared_gate_up_q5...` | 4.435 | 94.36 | 47 | 6.49% |
| 6 | `logits / vk_matvec_q4..._packed_act` | 3.378 | 3378.59 | 1 | 4.94% |
| 7 | `hc_attn / matvec_q8_0` | 3.168 | 33.02 | 96 | 4.64% |
| 8 | `hc_ffn / matvec_q8_0` | 3.165 | 32.98 | 96 | 4.63% |
| 9 | `moe / vk_matvec_f32_spv` | 2.523 | 26.29 | 96 | 3.69% |
| 10 | `qsa_proj / vk_matvec_q5..._q5w` | 2.468 | 205.72 | 12 | 3.61% |
| 11 | `attn_gdn / vk_gdn_recurrence_decode_spv` | 2.187 | 60.71 | 36 | 3.20% |
| 12 | `hc_ffn / vk_rms_norm_spv` | 1.743 | 36.38 | 48 | 2.55% |
| 13 | `hc_attn / vk_rms_norm_spv` | 1.738 | 36.23 | 48 | 2.54% |
| 14 | `qsa_proj / vk_matvec_q6_k_rows4_spv` | 1.530 | 63.76 | 24 | 2.24% |
| 15 | `attn_gdn / vk_gdn_conv_decode_spv` | 1.495 | 41.56 | 36 | 2.19% |
| 16 | `attn_gdn / vk_matvec_q6_k_rows4_spv` | 1.490 | 744.23 | 2 | 2.18% |
| 17 | `qsa_out / vk_matvec_q5..._q5w` | 1.242 | 103.46 | 12 | 1.82% |
| 18 | `moe / matvec_q8_0` | 0.797 | 16.58 | 48 | 1.17% |
| 19 | `hc_ffn / vk_matvec_f32_spv` | 0.737 | 15.35 | 48 | 1.08% |
| 20 | `hc_attn / vk_matvec_f32_spv` | 0.723 | 15.04 | 48 | 1.06% |
| — | `other` | 3.258 | — | — | 4.77% |

The rounded kernel entries sum to the same approximately `68.35 ms/token`
profile total. The Q6 packed-weight promotion moved the GDN Q6 entry down
from approximately `7.52` to `6.56–6.59 ms/token`; it did not expose a new
Q6-specific bottleneck large enough to justify another Q6 pass here.

## Aggregated shader-family audit

This table combines call sites that use the same underlying shader/pipeline,
rather than selecting only the largest individual histogram entry.

| shader family | total GPU ms/token | dispatches/token | weighted average us/dispatch | call sites/stages |
|---|---:|---:|---:|---|
| Q5 `q5w` | 13.515 | 94 | 143.78 | GDN 70; QSA projection 12; QSA output 12 |
| Q6 (`q6w` + Q6 rows4) | 9.577 | 62 | 154.47 | GDN Q6w 36; GDN/QSA Q6 rows4 26 |
| IQ4 selected packed | 8.443 | 48 | 175.90 | routed MoE 48 |
| generic `matvec_q8_0` | 7.507 | 244 | 30.77 | HC attention 96; HC FFN 96; MoE 48; PLE 2; output-HC 2 |
| IQ2 selected packed | 7.465 | 94 | 79.41 | routed MoE 94 |
| `vk_matvec_f32_spv` | 3.983 | 264 | 15.09 | HC attention 48; HC FFN 48; MoE 96; GDN 72 |
| `vk_rms_norm_spv` | 3.762 | 148 | 25.42 | HC attention/FFN and smaller projection/index/output sites |
| logits Q4 packed | 3.378 | 1 | 3378.33 | logits 1 |
| GDN recurrence | 2.187 | 36 | 60.74 | GDN recurrence 36 |

The Q5 family is numerically largest, but its largest call site is the
recently optimized GDN Q5 q5w path and the user instruction explicitly
defers another GDN Q5 audit. The Q6 family has just received the controlled
weight-word test. IQ4 local representation cleanup is exhausted and the
remaining gap is architectural. The generic Q8 family, by contrast, is a
shared 244-dispatch family with a directly visible row-mapping/reuse issue;
that gives it better combined leverage and controlled-experiment potential
than immediately revisiting a newly promoted path.

## HC `matvec_q8_0` exact shapes and final ACO snapshot

The Qwen shape constants are:

```text
n_embd       = 2560
n_hc         = 4
hc_dim       = 10240
hc_low_rank  = 320
```

Both HC attention and HC FFN execute the same pair of Q8_0-weight/F32-
activation projections per layer:

```text
48 x 10240 -> 320   (down projection)
48 x   320 -> 10240  (up projection)
```

Thus each HC stage contributes 96 decode dispatches, and the two HC stages
contribute 192 dispatches and approximately `6.33 ms/token` together. Each
decode dispatch uses `local_size_x=32`, Wave32, one output row per
workgroup, and a grid of `(out_dim, 1, 1)`.

The final HC capture is preserved in
[`hc-isa/`](artifacts/q6-weight-and-family-sweep-20260904/hc-isa/). Its
stats are:

| metric | value |
|---|---:|
| SGPR | 108 |
| VGPR | 64 |
| spills | 0 |
| LDS | 0 B |
| code size | 768 B |
| instructions | 151 |
| VALU | 83 |
| SALU | 19 |
| VMEM | 12 |
| SMEM | 0 |
| VMEM clauses | 2 |
| branches | 3 |
| subgroup | 32 |

The static final-ACO operations are:

```text
global_load_b128    2   F32 activation values
global_load_i8      8   Q8_0 weight bytes
global_load_u16     1   Q8_0 scale
global_store_b32    1   output
s_waitcnt           9
ds_load/ds_store    0/0
v_perm_b32          0
v_bfe_u32           0
v_dot4              0
v_add_f32_dpp       4
v_permlanex16_b32   1
v_fmac_f32         6 plus one dual-FMAC
```

The activation path is already direct `global_load_b128`; there is no
scalar activation materialization, no LDS round trip, and no byte repack.
The weight path remains eight scalar `global_load_i8` operations per
8-value lane slice because Q8_0 blocks have a 34-byte stride. The ACO issues
the activation/weight clause and then walks a `vmcnt(8)` through
`vmcnt(0)` wait ladder while converting and consuming the byte weights. The
first conversions follow the first consuming wait with only a short
dependency distance; the final FMA waits for `vmcnt(0)`. There is no deep
independent accumulator bank: the per-lane F32 sum is a single chain, then
four DPP reductions and one `v_permlanex16_b32` complete the reduction.

Classification:

- not LDS-bound and not a scalar-activation-materialization problem;
- mixed byte-weight transaction/decode latency and row-reuse problem;
- effective rows/WG is one, so the same activation vector is loaded by each
  output-row workgroup in HC projections;
- no hardware counters were collected, so no DRAM-saturation claim is made;
- the existing Q8 uvec4 window mode is not evidence for a new transaction
  experiment: the historical real-model A/B was approximately 6% slower and
  remains quarantined.

The broad ACO capture did not show a hidden LDS or activation-repack issue
that could be removed with a Q5/Q6-style local patch. The strongest exposed
opportunity is to change HC row mapping so two output rows share the common
activation tile while retaining the Q8_0 weight format and the F32 math.

## Q6 classification and promotion status

```text
Q6_PACKED_WEIGHT_WORDS = CONFIRMED
promotion              = production default
fallback                = DS4_QWEN_EXPERIMENTAL_Q6_PACKED_WEIGHT_WORDS=0
```

Hard gates for the scoped Q6 path:

- focused numerical reference: passed, baseline and experiment `max_abs=0`;
- focused A/B parity: passed, experiment `max_diff=0`;
- full Vulkan parity: `1956 checks, 0 failures`;
- VGPR spills: zero;
- SGPR spills: zero;
- focused real-shape GPU timestamp: passed;
- full-model Q6 subtotal: passed;
- Q6 focused/full-model runs: no GPUVM, `DEVICE_LOST`, or device fault.

The separate broad capture-harness GPUVM fault is documented above and is
quarantined as a later IQ2/Q4 harness failure, not as a Q6 result.

## Exactly one recommended next task

Implement and benchmark one opt-in **HC-specific Wave32 rows2 activation-
reuse variant of `matvec_q8_0`** for the real `10240↔320` HC projections.

The single hypothesis is row mapping: one workgroup should load the common
F32 activation tile once and reuse it for two output rows, while retaining
the Q8_0 weight layout, existing F32 arithmetic, and exact HC ABI/output
semantics. Keep the current one-row shader as the fallback, and judge the
variant by final ACO plus the two HC full-model subtotals. Do not combine this
with a Q8 weight transaction rewrite or another Q6/Q5/IQ optimization.
