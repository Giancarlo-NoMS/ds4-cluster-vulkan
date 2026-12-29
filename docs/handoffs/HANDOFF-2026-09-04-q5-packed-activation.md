# Q5_K × Q8_K packed activation LDS — handoff

Date: 2026-09-04  
Device: AMD Radeon 780M Graphics / RADV PHOENIX / GFX1103

## Decision

`Q5_PACKED_ACTIVATION_LDS = CONFIRMED`

Promotion status: `PROMOTED_DEFAULT` for the supported Wave32/rows4/integer-dot
path.  The original rows4 shader remains available with:

`DS4_QWEN_EXPERIMENTAL_Q5_PACKED_ACTIVATION_LDS=0`

The failed activation-broadcast experiment remains separate and opt-in.  No
Q6 or IQ2 shader was changed in this task.

The packed activation representation is a real improvement in the production
shape.  It preserves the winning Q5 execution structure and reduces the
activation LDS allocation class, LDS traffic, repacking, and wait pressure.

## Exact real GDN dispatch

The Qwen4Exp GDN dimensions are `n_embd=2560`, `ssm_qk_head_count=16`,
`ssm_value_head_count=48`, and `ssm_state_size=128`.  The QKV/value projection
and gate projection therefore use:

| item | value |
|---|---:|
| input dimension | 2560 |
| output dimension | 6144 |
| tokens | 1 |
| Q8_K blocks | 10 |
| Q5 row size | 10 × 176 = 1760 B |
| weight span | 6144 × 1760 = 10,813,440 B |
| activation span | 10 × 292 = 2,920 B |
| output span | 6144 × 4 = 24,576 B |
| local size | 32 × 1 |
| rows per workgroup | 4 |
| lanes per row | 8 |
| grid | 1536 × 1 × 1 |
| push constants | 40 B, unchanged |
| subgroup requirement | Wave32 / clustered subgroup / integer dot4 |

The focused harness uses the same push-constant ABI, BDA weight and activation
buffers, dimensions, grid, local size, and default (`NULL`) specialization
selection.  It uses synthetic contents for exact reference, so its absolute
baseline is lower than the graph dispatch; its delta is the relevant isolated
comparison.  The production graph measures approximately 180.35 us for the
old kernel at this shape.

## Kernel change

The implementation is [the packed-activation shader](../../vulkan/shaders/vk_matvec_q5_k_q8_k_dp4_rows4_packed_act.comp),
registered in [the Vulkan selector](../../ds4_vulkan.c) and measured by [the
focused harness](../../tests/test_qwen_vk_microbench.c).

The old path does the following for each Q8_K block:

1. Each lane loads scalar `int8_t` activation bytes.
2. The bytes are sign-extended into `shared int sx_q[256]`.
3. The row cluster reloads those scalar values from LDS.
4. The consumer masks, shifts, and rebuilds a packed dot operand before
   `dotPacked4x8EXT`.

The new path keeps the same loop, barriers, row reuse, Q5 weight loads,
dequantization, clustered reduction, and output arithmetic, but changes only
the activation representation:

1. Each lane loads two aligned Q8_K `uint` words, covering all 256 bytes as 64
   packed dwords.
2. The words are stored in `shared uint sx_q_packed[64]`.
3. The consumer loads the group-aligned dword directly as the dot operand.
4. Only the four signed bytes needed for the Q5 `dmin` sum are extracted; the
   dot operand is not rebuilt from byte-sized LDS elements.

There is no subgroup shuffle/broadcast, `ds_bpermute`, zero-LDS path, new
prefetch depth, weight-width change, geometry change, Wave64 path, or Q8/Q5
layout change.  The packed shader still uses `dotPacked4x8EXT` and two
barriers per Q8_K block, as the baseline does.

## Fresh full-model profile

The steady-state command used the Qwen3.8-Flash-Next Q2_K_XL model, context
32768, `--think`, temperature 0, seed 42, the same prompt, and four generated
tokens.  Timestamps used a 10 ns period; each profile had 2326 dispatches and
1954 barriers.

The fresh baseline repeat (`...PACKED_ACTIVATION_LDS=0`) produced GPU stage
totals of 76.26 and 76.23 ms for the two steady tokens.  The packed opt-in run
produced 74.66, 74.70, and 74.77 ms.  Median comparison is 76.25 ms versus
74.70 ms, approximately 2.0% lower GPU time.  A post-promotion no-variable
run selected the packed pipeline and produced 75.23, 74.72, and 76.32 ms;
the last sample is normal run-to-run GPU variation, not a Q5 path regression.

The final no-variable profile below is the selection/profile cross-check.  Its
ranked histogram sums to 76.29 ms/token; rounded stage totals sum to about
76.32 ms.

### Ranked GPU paths

| kernel/path | GPU ms/token | us/dispatch | dispatch count | % total GPU token |
|---|---:|---:|---:|---:|
| GDN Q5 packed rows4 | 12.13 | 173.30 | 70 | 15.90% |
| routed IQ2 gate/up rows4 | 8.57 | 91.12 | 94 | 11.23% |
| routed IQ4 down rows4 PACKED | 8.44 | 175.74 | 48 | 11.06% |
| GDN Q6 × Q8_K rows4 | 7.97 | 221.49 | 36 | 10.45% |
| output/logits Q4 rows4 | 4.42 | 4422.00 | 1 | 5.79% |
| shared expert Q5 gate/up | 4.41 | 93.79 | 47 | 5.78% |
| HC attention Q8_0 matvec | 3.33 | 34.68 | 96 | 4.36% |
| HC FFN Q8_0 matvec | 3.31 | 34.50 | 96 | 4.34% |
| QSA projection Q5 packed rows4 | 3.16 | 263.61 | 12 | 4.14% |
| routed MoE F32 matvec | 2.70 | 28.14 | 96 | 3.54% |
| GDN recurrence decode | 2.35 | 65.26 | 36 | 3.08% |
| HC attention RMS norm | 1.75 | 36.40 | 48 | 2.29% |
| HC FFN RMS norm | 1.75 | 36.40 | 48 | 2.29% |
| QSA output Q5 packed rows4 | 1.69 | 141.16 | 12 | 2.22% |
| QSA projection Q6 rows4 | 1.54 | 64.23 | 24 | 2.02% |
| GDN convolution | 1.52 | 42.17 | 36 | 1.99% |
| GDN Q6 rows4 | 1.49 | 742.71 | 2 | 1.95% |
| routed MoE Q8_0 matvec | 0.84 | 17.55 | 48 | 1.10% |
| HC attention F32 matvec | 0.78 | 16.32 | 48 | 1.02% |
| HC FFN F32 matvec | 0.76 | 15.91 | 48 | 1.00% |
| QSA indexer BF16 matvec | 0.49 | 20.62 | 24 | 0.64% |
| router parallel select | 0.35 | 7.23 | 48 | 0.46% |
| PLE Q8_0 matvec | 0.31 | 156.84 | 2 | 0.41% |
| routed IQ3 rows4 | 0.27 | 136.02 | 2 | 0.35% |
| GDN recurrence RMS | 0.23 | 6.38 | 36 | 0.30% |
| QSA indexed attention | 0.22 | 17.97 | 12 | 0.29% |
| shared expert Q6 gate/up | 0.19 | 189.88 | 1 | 0.25% |

Stage totals provide the same ordering at the larger grouping level:

| stage | GPU ms/token | avg us/dispatch | dispatch count | % total |
|---|---:|---:|---:|---:|
| routed MoE | 26.09 | 33.97 | 768 | 34.2% |
| GDN | 25.82 | 59.91 | 431 | 33.8% |
| HC attention | 6.00 | 15.63 | 384 | 7.9% |
| HC FFN | 5.95 | 15.49 | 384 | 7.8% |
| QSA projections | 4.84 | 36.67 | 132 | 6.3% |
| output/logits | 4.45 | 1112.50 | 4 | 5.8% |
| QSA output | 1.72 | 47.78 | 36 | 2.2% |
| QSA indexer | 0.54 | 7.50 | 72 | 0.7% |
| PLE | 0.51 | 51.00 | 10 | 0.7% |
| QSA attention | 0.22 | 9.17 | 24 | 0.3% |
| output HC | 0.11 | 15.71 | 7 | 0.1% |
| QSA select | 0.04 | 1.67 | 24 | 0.1% |
| HC combine | 0.03 | 0.63 | 48 | 0.0% |

Answer to the bottleneck question: the largest aggregate stage is now routed
MoE at 26.09 ms/token, narrowly ahead of GDN at 25.82 ms/token.  The largest
individual kernel is still the GDN Q5 path, now at 12.13 ms/token; its
activation change is therefore useful, but IQ4 is no longer the next target.
Among the major unmodified routed paths, IQ2 is 8.57 ms and IQ4 is 8.44 ms.
No IQ4 LUT/constant experiment was started after this profile.

### Q5 full-model comparison

| run | selector | steady GPU token samples | median GPU | GDN Q5 | QSA Q5 | generation |
|---|---|---:|---:|---:|---:|---:|
| prior authority | old rows4 default | 76.48 ms | 76.48 ms | 180.35 us | 269.92 us | 13.64 t/s |
| fresh baseline | `...=0` | 76.26, 76.23 ms | 76.25 ms | 179.52 us | 269.57 us | 13.67 t/s |
| packed | opt-in | 74.66, 74.70, 74.77 ms | 74.70 ms | 164.35 us | 246.35 us | 13.36 t/s |
| post-promotion | no variable | 75.23, 74.72, 76.32 ms | 75.23 ms | 173.30 us | 263.61 us | 13.50 t/s |

Generation throughput is secondary and noisy.  The authoritative Q5 timestamp
totals improve in both GDN and QSA uses of the shared kernel.

## Focused same-session A/B benchmark

The harness runs 51 measured iterations after five warmups and interleaves
baseline then packed in one process and timestamp pool.  It first repeats the
old `2560→640` continuity fixture, then runs the exact real GDN shape
`2560→6144` with grid `160×1` and `1536×1`, respectively.  Both variants use
the same synthetic exact reference: every Q5 low nibble is 1, Q8 bytes repeat
`-6..6`, and the expected output is `-180`.

| shape | variant | host p50 / p95 / min (us) | GPU p50 / p95 / min (us) | max_abs | result |
|---|---|---:|---:|---:|---|
| 2560×640 | baseline | 54.611 / 57.521 / 48.831 | 22.403 / 23.084 / 21.922 | 0 | reference |
| 2560×640 | packed | 53.151 / 56.221 / 47.661 | 21.160 / 21.681 / 20.719 | 0 | WIN |
| 2560×6144 real GDN | baseline | 188.585 / 248.877 / 179.035 | 138.944 / 140.347 / 136.259 | 0 | reference |
| 2560×6144 real GDN | packed | 176.714 / 235.306 / 162.335 | 126.961 / 129.807 / 124.677 | 0 | WIN |

The real-shape focused p50 ratio is `0.913758` and p95 ratio is `0.924900`.
Its absolute baseline is below the production graph's approximately 180 us
because the focused fixture has no graph-specific state/cache and uses uniform
synthetic weights, but it is in the same dispatch-performance class rather
than the old 22 us small fixture class.  Logical weight throughput rises from
about 77.83 to 85.17 GB/s for the real shape.

## Final RADV/ACO comparison

The final capture used one internal execution repetition and is in
`/tmp/qwen-q5-packed-act-isa-20260904/`.  The authoritative files are:

- `Q5_Q8K_ROWS4_BASELINE_PACKED_ACT_AB_0000000000000000_exec0.stats.txt`
- `Q5_Q8K_ROWS4_BASELINE_PACKED_ACT_AB_0000000000000000_exec0.Assembly.txt`
- `Q5_Q8K_ROWS4_PACKED_ACT_AB_0000000000000000_exec0.stats.txt`
- `Q5_Q8K_ROWS4_PACKED_ACT_AB_0000000000000000_exec0.Assembly.txt`

| final ACO metric | baseline | packed activation |
|---|---:|---:|
| SGPR | 108 | 108 |
| VGPR | 64 | 64 |
| SGPR spills | 0 | 0 |
| VGPR spills | 0 | 0 |
| LDS allocation | 2048 B | 1024 B |
| code size | 4980 B | 4392 B |
| instructions | 799 | 720 |
| ACO latency | 17905 | 15925 |
| ACO inverse throughput | 6296 | 5812 |
| VALU | 511 | 475 |
| SALU | 36 | 36 |
| VMEM | 79 | 73 |
| SMEM | 1 | 1 |
| global loads | 78 | 72 |
| global stores | 1 | 1 |
| `s_waitcnt` | 52 | 39 |
| `ds_load` | 17 | 5 |
| `ds_store` | 9 | 2 |
| `v_perm_b32` | 32 | 16 |
| `ds_bpermute` | 0 | 0 |
| `v_dot4_i32` | 8 | 8 |

The packed final ISA therefore shows the intended representation reaching LDS:
two packed activation dword loads per lane, paired LDS dword stores, and a
packed dword LDS consumer.  It does not introduce duplicate weight loads; the
static global-load count decreases.  The remaining `v_perm_b32` operations are
in Q5 weight unpack/dequant work, not an activation broadcast path.  Code size,
instruction count, waits, LDS operations, and VMEM all improve while register
counts and dot count remain unchanged.

This is the opposite of the quarantined broadcast result: no
`ds_bpermute`, no doubled dot count, no wait explosion, no VMEM growth, and no
code-size growth.

## Correctness, parity, and safety

Passed:

- GLSL compilation and generated SPIR-V validation with `spirv-val --target-env
  vulkan1.3`;
- `make -B vulkan tests/test_vulkan_parity tests/test_qwen_vk_microbench -j8`;
- exact focused reference for both shapes, baseline and packed: `max_abs=0`,
  `max_diff=0`;
- isolated Q5 parity with packed selected: `12 checks, 0 failures`;
- full Vulkan parity with packed selected: `1956 checks, 0 failures`;
- post-promotion no-variable Q5 parity: `12 checks, 0 failures`;
- explicit baseline fallback parity (`...=0`): `12 checks, 0 failures`.

The full-parity guard initially refused to run, as required by the repository's
post-incident safety policy.  After the GTT pre-check reported 144 MiB, the
explicit `DS4_VK_ALLOW_FULL_PARITY=1` run completed successfully.  Focused,
full-parity, and full-model logs contain no `DEVICE_LOST`, GPUVM, device-fault,
or reset result.  The older kernel log contains a pre-existing fault from a
different `test_qwen_vk_mi` process; no new fault was emitted by this Q5 run.

## Llama.cpp gap and next bottleneck

IQ4 PACKED remains approximately 175–180 us in the DS4 production profile
versus approximately 98–99 us for real llama.cpp IQ4, or about a 1.8× gap.  The
Q5 activation result does not change that comparison, and IQ4 is not worth
resuming solely because it was the earlier bottleneck.

The Q6 rows4 source has the same Q8_K activation anti-pattern as the old Q5
source: `shared int sx_q[256]`, per-byte activation loads, scalar LDS stores and
reloads, and byte-to-packed-dot reconstruction.  It contributes 7.97 ms/token
in the fresh profile.  IQ2 also stages a scalar `shared int sx_q[256]`, but its
selected-expert and IQ2 code/weight staging is a different structure; it was
not modified or ported here.

### Exactly one recommended next implementation

Implement one opt-in `Q6_K × Q8_K` rows4 packed-activation LDS variant, using
the Q5 packed activation representation as the only data-path variable.  Keep
Q6 scheduling, weight loads, geometry, Wave32, Q8_K, and dotPacked unchanged;
promote it only after the same focused parity, final ACO, real-shape, and full
model gates.  No IQ2 or further IQ4 implementation is part of this handoff.
