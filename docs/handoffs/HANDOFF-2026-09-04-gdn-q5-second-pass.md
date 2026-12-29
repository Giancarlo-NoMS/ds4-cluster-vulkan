# GDN Q5 second-pass audit: packed Q5 weight words

Date: 2026-09-04  
Device: AMD Radeon 780M Graphics / RADV PHOENIX / GFX1103

## Decision

`GDN_Q5_PACKED_WEIGHT_WORDS = CONFIRMED`

Promotion status: `PROMOTED_DEFAULT`.

The already-promoted Q8_K packed-activation kernel remains the reference
baseline.  The one post-packed experiment changed only the Q5 `qh`/`qs`
shader view from byte-at-a-time accesses to aligned dword chunks while keeping
the underlying 176-byte Q5_K block layout, addresses, quantization, rows4
geometry, dot path, reductions, and activation LDS representation unchanged.

The focused real-shape GPU p50 improved from `125.559 us` to `106.082 us`.
The full-model steady-state GDN Q5 subtotal improved from a median
`11.63 ms/token` to `9.81 ms/token` for 70 dispatches.  The same kernel is
also used by QSA projections and its Q5 subtotal improved there.  Full Vulkan
parity completed with `1956 checks, 0 failures`; both final pipelines have
zero SGPR/VGPR spills.

The promoted selector uses
`vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv` by default.  The previous
packed-activation shader remains an explicit fallback:

    DS4_QWEN_EXPERIMENTAL_Q5_PACKED_WEIGHT_WORDS=0

If that pipeline is unavailable, the wrapper also falls back to the promoted
packed-activation path and then to the original rows4 path as before.

## Scope and exact production shape

The production dispatch audited here is the recurrent GDN Q5_K x Q8_K rows4
projection:

| item | value |
|---|---:|
| input dimension | 2,560 |
| output dimension | 6,144 |
| tokens | 1 |
| Q8_K blocks per activation | 10 |
| Q8_K block size | 292 B |
| Q5_K blocks per output row | 10 |
| Q5_K block size | 176 B |
| Q5 weight span | 10,813,440 B |
| activation span | 2,920 B |
| output span | 24,576 B |
| local size | 32 x 1 x 1 |
| wave/subgroup | Wave32 / 32 lanes |
| rows per workgroup | 4 |
| lanes per row | 8 |
| grid | 1,536 x 1 x 1 |
| production dispatches/token | 70 |
| specialization | default Q5 rows4 integer-dot pipeline |
| dispatch ABI | 40-byte BDA push constants |

The 40-byte ABI contains three 64-bit buffer references (`w`, `x`, `dst`)
and four 32-bit values (`in_dim`, `out_dim`, `n_tok`, `pad`).  The focused
harness uses the same ABI, dimensions, block counts, local size, rows4
mapping, and `grid=1536x1`.

The shader sources are:

* baseline, already-promoted activation representation:
  `vulkan/shaders/vk_matvec_q5_k_q8_k_dp4_rows4_packed_act.comp`
* one experiment:
  `vulkan/shaders/vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w.comp`
* selector/default and fallback logic: `ds4_vulkan.c`

No Q6, IQ2, IQ4, shared-expert, activation, quantization, GGUF, geometry, or
Wave-size change was made in this task.

## Fresh final-ACO baseline audit

The production baseline for this task is the promoted packed-activation shader,
not the old scalar-activation shader.  The fresh focused capture is:

    /tmp/gdn-q5-second-pass-q5w-isa-20260904/

The baseline capture is
`Q5_Q8K_ROWS4_PACKED_ACT_WEIGHT_WORDS_BASELINE_..._exec0.*`; the experiment
capture is the corresponding `...EXPERIMENT_...` file.  Final RADV/ACO
assembly and stats, rather than GLSL appearance, are authoritative.

### A. Packed Q8_K activation loading/staging

The activation path was already fixed by the promoted Q5 packed-activation
work and was deliberately left unchanged:

    256 Q8_K bytes
      -> two packed dword loads per lane
      -> shared uint sx_q_packed[64]
      -> packed LDS reload
      -> dotPacked operand

There is no scalar `shared int sx_q[256]`, no per-byte sign-extended LDS
materialization, and no activation broadcast/shuffle.  The final assembly has
the same two activation `global_load_b32` operations per lane, packed LDS
stores, and packed LDS reloads in both captures.  The separate Q8 scale value
is staged through `sx_d_bits` as before.

This is why LDS did not fall further in this experiment: the change targeted
the Q5 weight stream, not the already-correct packed activation path.

### B. Q5_K weight loading

The baseline still exposes the byte-oriented Q5 payload pattern.  Its final
assembly has 69 static `global_load_u8` instructions for Q5 metadata/payload
selection and nibble/high-bit work, alongside the packed activation loads.
The Q5 `qh[32]` and `qs[128]` byte streams are repeatedly selected and
reassembled for each four-value dot operand.

The scales/minimum metadata is still loaded from the canonical block and is
not changed semantically.  There is no duplicated gate/weight stream, no
unexpected branch expansion, and no weight transaction claim based on DRAM
counters; no hardware bandwidth counters were used.

### C. Q5 scales, minimums, dequantization, and unpack

The baseline has 90 `v_bfe` operations and 16 `v_perm_b32` operations in the
static final assembly.  The qh bit extraction, qs nibble extraction, masks,
and byte assembly are a substantial part of the instruction shape.  The
eight `v_dot4_i32_iu8` operations are not the problem: they are the fixed
four-row dot work and remain unchanged.

### D. Dot and reduction

The four Wave32 row clusters and their clustered reduction are unchanged.  The
baseline and experiment both contain eight static
`v_dot4_i32_iu8` operations, six branches, the same 1,024-byte LDS allocation,
and the same one output store.  There is no `ds_bpermute`.

### E. Waits and dependency scheduling

The activation store dependency is intentionally unchanged: the two packed
activation global-load instructions are followed by the initial
`s_waitcnt vmcnt(0)` at a two-assembly-line distance before the packed LDS
store.  The Q5 payload is different: in the baseline the large byte-load
clause begins around assembly line 221 and the first VMEM decrement wait is
around line 293, after the clause and address/decode work.  Thus the baseline
does not have a single immediate `vmcnt(0)` for every byte load, but it does
carry a long byte-load/unpack stream and a larger wait ladder.  The experiment
issues dword clauses around lines 210--220 and reaches its first VMEM wait
around line 264, with subsequent waits at lower outstanding counts.

The audit therefore classifies the remaining baseline cost as mixed, with a
clear actionable center:

| suspected source | evidence | classification |
|---|---|---|
| Q5 weight transaction/issue pattern | 69 byte global loads and 20 VMEM clauses | primary |
| Q5 unpack/dequant VALU | 90 `v_bfe`, 16 `v_perm`, 176 `v_add` | primary |
| VMEM latency/overlap | descending wait ladder, but useful work exists between issue and waits | contributing |
| LDS latency | already packed; 5 `ds_load`/2 `ds_store` | not selected |
| reduction/accumulator dependency | fixed dot/reduction shape, unchanged dot count | not selected |

This is not a claim of DRAM saturation.  The final ISA shows avoidable
byte-oriented load and unpack pressure; GPU timestamps decide whether changing
that representation is useful.

## The one experiment

The experiment is:

    vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w

Its Q5 block declaration preserves the canonical 176-byte layout but exposes
the payload as aligned words:

    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint     qh_words[8];
    uint     qs_words[32];

For each four-value dot group the shader loads one aligned qh word and one
aligned qs word, then forms the packed Q5 operand with shifts/masks:

    qlow  = (qs_word >> q_shift) & 0x0f0f0f0f
    qhigh = ((qh_word >> group) & 0x01010101) << 4
    qpack = qlow | qhigh

That `qpack` is sent directly to the existing
`dotPacked4x8EXT(int(qpack), int(xbits))` path.  The Q8 packed LDS `xbits`,
the correction sum, Q5 scale/min calculation, clustered reduction, barriers,
loop structure, grid, and output arithmetic are unchanged.  This is one
variable: a compact/chunked Q5 weight representation in registers and its
corresponding aligned load width.  It is not a quantization or GGUF change.

## Final ACO comparison

| metric | promoted packed-act baseline | packed-act + q5w | delta |
|---|---:|---:|---:|
| SGPR allocated | 108 | 108 | unchanged |
| VGPR allocated | 64 | 64 | unchanged |
| SGPR spills | 0 | 0 | unchanged |
| VGPR spills | 0 | 0 | unchanged |
| LDS | 1,024 B | 1,024 B | unchanged |
| scratch | 0 B | 0 B | unchanged |
| subgroups/SIMD | 16 | 16 | unchanged |
| code size | 4,392 B | 2,140 B | -51.3% |
| instructions | 720 | 379 | -47.4% |
| VALU | 475 | 239 | -49.7% |
| SALU | 36 | 37 | +1 |
| VMEM instructions | 73 | 19 | -74.0% |
| SMEM instructions | 1 | 1 | unchanged |
| VMEM clauses | 17 | 5 | -70.6% |
| SMEM clauses | 1 | 1 | unchanged |
| static `s_waitcnt` | 39 | 18 | -53.8% |
| `ds_load` | 5 | 5 | unchanged |
| `ds_store` | 2 | 2 | unchanged |
| `v_perm_b32` | 16 | 0 | -100% |
| `v_bfe` | 90 | 26 | -71.1% |
| `v_dot4_i32_iu8` | 8 | 8 | unchanged |
| branches | 6 | 6 | unchanged |
| ACO latency estimate | 15,925 | 10,975 | -31.1% |
| inverse-throughput estimate | 5,812 | 3,076 | -47.1% |

Static opcode detail is:

| final ACO opcode | baseline | q5w |
|---|---:|---:|
| `global_load_u8` | 69 | 5 |
| `global_load_b32` | 3 | 11 |
| `global_load_b128` | 0 | 2 |
| all `global_load_*` | 72 | 18 |
| `global_store_b32` | 1 | 1 |
| `ds_load_b64` | 3 | 3 |
| `ds_load_b32` | 1 | 1 |
| `ds_load_2addr_b32` | 1 | 1 |
| `ds_store_b32` | 1 | 1 |
| `ds_store_2addr_b32` | 1 | 1 |
| `v_perm_b32` | 16 | 0 |
| `v_bfe_i32` | 90 | 26 |
| `v_cndmask` | 34 | 2 |
| `v_lshl` | 10 | 26 |
| `v_lshr` | 5 | 29 |
| `v_and` | 13 | 21 |
| `v_or` | 8 | 0 |
| `v_add` | 176 | 72 |
| `v_mul` | 12 | 12 |
| `v_dot4_i32_iu8` | 8 | 8 |

The q5w shader has more explicit shifts because it extracts fields from words,
but the total unpack/assembly work and final code are much smaller.  Its
`global_load_b128`/`global_load_b32` stream is the packed qh/qs representation;
the five remaining byte loads are metadata, not a hidden duplicate weight
stream.  Both captures have the same activation dword loads, LDS operations,
dot count, output store, and no `ds_bpermute`.

The good signature is present: fewer weight transactions, fewer repack/bit
operations, fewer waits, unchanged activation LDS/dots, no VMEM explosion, no
branch growth, and zero spills.  The packed representation is visible in
final ACO as dword/b128 global loads and direct packed qh/qs assembly; it is
not inferred from GLSL source alone.

## Focused same-session real-shape A/B

The focused command was:

    env DS4_QWEN_Q5_Q8K_PACKED_WEIGHT_WORDS_BENCH_ONLY=1 \
        timeout 180s ./tests/test_qwen_vk_microbench

The harness interleaves the promoted packed-act baseline and q5w experiment in
one Vulkan session, with 5 warmups and 51 measured samples.  It uses the exact
`2560x6144`, ten-block, rows4/Wave32, `grid=1536x1` shape and a nontrivial CPU
reference exercising qh, qs, scales, and the correction arithmetic.

| path | host p50 | host p95 | host min | GPU p50 | GPU p95 | GPU min | max abs vs CPU reference |
|---|---:|---:|---:|---:|---:|---:|---:|
| promoted packed-act baseline | 0.174183 ms | 0.196283 ms | 0.156722 ms | 125.559 us | 136.139 us | 123.475 us | 0 |
| packed-act + q5w | 0.155352 ms | 0.304155 ms | 0.143222 ms | 106.082 us | 119.347 us | 103.637 us | 0 |

The GPU ratios are `0.844877` p50 and `0.876656` p95.  The experiment host
p95 is noisy and higher than baseline; GPU timestamps are the authority.  The
focused result is a real-shape GPU win with exact output parity and finite
outputs.

## Full-model A/B

The baseline run used the promoted packed-activation path with
`DS4_QWEN_EXPERIMENTAL_Q5_PACKED_WEIGHT_WORDS=0`; the experiment used the same
model, context, prompt, seed, and `-n 8` with the variable set to `1`.

Logs:

    /tmp/gdn-q5-second-pass-full-baseline-20260904.log
    /tmp/gdn-q5-second-pass-full-q5w-20260904.log
    /tmp/gdn-q5-second-pass-full-promoted-20260904.log

Stable token positions 2--7 gave these medians from Vulkan timestamps:

| path | baseline | q5w promoted | change |
|---|---:|---:|---:|
| GDN Q5, 70 dispatches | 166.08 us/dispatch = 11.63 ms | 140.28 us/dispatch = 9.81 ms | -1.81 ms/token (-15.6%) |
| QSA projection Q5, 12 dispatches | 248.25 us/dispatch = 2.98 ms | 206.04 us/dispatch = 2.47 ms | -0.51 ms/token |
| QSA output Q5, 12 dispatches | 136.60 us/dispatch = 1.64 ms | 103.48 us/dispatch = 1.24 ms | -0.40 ms/token |
| host profile total | 76.35 ms/token | 73.15 ms/token | -3.20 ms/token |
| secondary generation throughput | 13.39 t/s | 13.53 t/s | non-authoritative |

The GDN Q5 subtotal is the promotion gate and wins clearly.  The matching QSA
Q5 paths also improve, confirming that the result is attached to the shared
kernel rather than a fixture-only effect.

The final promoted run left the environment variable unset and reported the
production-default q5w shader, generated all 8 requested tokens, and exited
normally.

## Correctness and safety

* focused exact CPU reference: baseline max abs `0`, q5w max abs `0`;
* focused baseline-vs-experiment output difference: `0`;
* focused outputs: finite;
* q5w final ACO SGPR spills: `0`;
* q5w final ACO VGPR spills: `0`;
* full Vulkan parity with q5w enabled: `1956 checks, 0 failures`
  (`/tmp/gdn-q5-second-pass-full-parity-default-20260904.log` also passed
  with the selector unset);
* q5w full-model run: 8 tokens generated, no `GPUVM`, `DEVICE_LOST`, or
  application-reported device fault;
* filtered recent `dmesg` after the runs: no new amdgpu reset/fault record.

The full parity log also prints an existing diagnostic for a separate
`vk_flash_attn_split_spv` push-constant block containing a zero address, plus
an informational batch-vs-sequential difference.  The parity test still
passed all 1,956 checks, and neither diagnostic names or involves the Q5 q5w
pipeline.  No new GPU fault was observed for this experiment.

## Fresh promoted ranked GPU profile

The fresh default profile was run with the selector environment unset:

    env -u DS4_QWEN_EXPERIMENTAL_Q5_PACKED_WEIGHT_WORDS \
        DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_PROFILE=1 DS4_VK_TS=1 \
        timeout 240s ./ds4 --vulkan --raw \
        -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
        -c 64 --temp 0 --seed 42 -p Hello -n 8

The stable positions 2--7 had a median host profile total of `73.15 ms/token`.
The median Vulkan timestamp stage sum was `69.37 ms/token`; that sum is the
denominator for the percentages below.  The prior approximately 72 ms GPU
authority was measured before the q5w promotion.  Values are ranked by
per-token GPU timestamp contribution; `us/dispatch` is the corresponding
median dispatch timestamp.

| kernel/path | GPU ms/token | us/dispatch | dispatch count | % total GPU token |
|---|---:|---:|---:|---:|
| `attn_gdn / vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv` | 9.81 | 140.28 | 70 | 14.14% |
| `moe / vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv` | 8.43 | 175.56 | 48 | 12.15% |
| `attn_gdn / vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_spv` | 7.51 | 208.57 | 36 | 10.83% |
| `moe / vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act_spv` | 7.48 | 79.52 | 94 | 10.78% |
| `moe / vk_shared_gate_up_q5_k_swiglu_split_weights_spv` | 4.44 | 94.36 | 47 | 6.40% |
| `logits / vk_matvec_q4_k_q8_k_dp4_rows4_packed_act_spv` | 3.40 | 3,394 | 1 | 4.90% |
| `hc_attn / matvec_q8_0` | 3.18 | 33.10 | 96 | 4.58% |
| `hc_ffn / matvec_q8_0` | 3.16 | 32.95 | 96 | 4.56% |
| `moe / vk_matvec_f32_spv` | 2.52 | 26.27 | 96 | 3.63% |
| `qsa_proj / vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv` | 2.47 | 206.04 | 12 | 3.56% |
| `attn_gdn / vk_gdn_recurrence_decode_spv` | 2.20 | 60.84 | 36 | 3.17% |
| `hc_ffn / vk_rms_norm_spv` | 1.74 | 36.2 | 48 | 2.51% |
| `hc_attn / vk_rms_norm_spv` | 1.74 | 36.2 | 48 | 2.51% |
| `qsa_proj / vk_matvec_q6_k_rows4_spv` | 1.53 | 63.9 | 24 | 2.21% |
| `attn_gdn / vk_gdn_conv_decode_spv` | 1.49 | 41.36 | 36 | 2.15% |
| `attn_gdn / vk_matvec_q6_k_rows4_spv` | 1.49 | 744 | 2 | 2.15% |
| `qsa_out / vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv` | 1.24 | 103.48 | 12 | 1.79% |
| `moe / matvec_q8_0` | 0.79 | 16.5 | 48 | 1.14% |
| `hc_ffn / vk_matvec_f32_spv` | 0.75 | 15.6 | 48 | 1.08% |
| `hc_attn / vk_matvec_f32_spv` | 0.72 | 15.0 | 48 | 1.04% |
| `qsa_indexer / vk_matvec_bf16_spv` | 0.49 | 20.2 | 24 | 0.71% |
| `ple / matvec_q8_0` | 0.31 | 153.6 | 2 | 0.45% |
| `moe / vk_matvec_iq3_xxs_q8_k_selected_rows4_spv` | 0.27 | 136 | 2 | 0.39% |
| `attn_gdn / vk_gdn_recurrence_rms_spv` | 0.23 | 6.42 | 36 | 0.33% |
| `moe / vk_shared_gate_up_q6_k_swiglu_spv` | 0.19 | 190 | 1 | 0.27% |

The aggregate stage ranking at the same stable point was:

| stage | GPU ms/token | dispatches | % total GPU token |
|---|---:|---:|---:|
| `moe` | 24.79 | 768 | 35.7% |
| `attn_gdn` | 22.84 | 431 | 32.9% |
| `hc_ffn` | 5.78 | 384 | 8.3% |
| `hc_attn` | 5.76 | 384 | 8.3% |
| `qsa_proj` | 4.13 | 132 | 6.0% |
| `logits` | 3.41 | 4 | 4.9% |
| `qsa_out` | 1.26 | 36 | 1.8% |
| `qsa_indexer` | 0.53 | 72 | 0.8% |
| `ple` | 0.50 | 10 | 0.7% |
| all remaining stages | 0.31 | 105 | 0.4% |

The q5w path is still the largest individual path, but it is now the changed
and promoted path.  The largest remaining unmodified individual path is IQ4
at `8.43 ms/token`; the post-promotion profile therefore changes the next
optimization decision.

## Deferred shared-expert notes

The shared Q5 gate/up kernel is not considered exhausted, but neither of the
following was implemented here:

1. chunked/interleaved gate+up Q5 staging to preserve zero spills while
   recovering VOPD/dual-FMA use;
2. a later rows4 design to reuse the common F32 activation across multiple
   output rows.

These are deferred hypotheses only and are not part of the current promotion
decision.

## Exactly one recommended next target

`moe / vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv`

It is the largest remaining individual path not changed by this task at
`8.43 ms/token` (`48 x 175.56 us`, `12.15%` of the fresh GPU timestamp sum).
The next task should begin with a new final-ACO audit of that path and choose
one experiment from its actual remaining dataflow.  No IQ4 implementation was
started here.
