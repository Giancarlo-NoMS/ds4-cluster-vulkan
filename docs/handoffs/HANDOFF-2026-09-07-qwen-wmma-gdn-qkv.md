# HANDOFF — Qwen WMMA GDN QKV/frontend

Date: 2026-09-07  
Scope: Qwen Vulkan, single node, prefill only  
Campaign: optimization stacking on the promoted GDN `ssm_out` WMMA path

## Executive verdict

The Q5_K × Q8_K GDN QKV/frontend WMMA implementation is numerically valid,
but it is not a performance win on the target Radeon 780M.  The final,
separate-partial implementation is retained as an experimental diagnostic
path and is rejected for promotion:

- exact microkernel parity at M=16, 32, 64, and 128;
- exact first-projection parity and exact final logits for the sibling-family
  run;
- actual integer WMMA instructions in final ACO ISA;
- QKV hot stage `781.908 -> 1137.853 ms` (`0.687x`, `+45.52%`);
- five-pair full-model prefill throughput `13.84 -> 13.57 tok/s`, an
  incremental `-1.951%` versus the current `ssm_out` winner.

The existing `ssm_out` implementation was not changed.  Both sides of every
A/B below enable `DS4_QWEN_EXPERIMENTAL_INT8_WMMA_GDN_SSM_OUT=1`.

## 0. Authority, controls, and validity

Control:

```text
DS4_QWEN_EXPERIMENTAL_INT8_WMMA_GDN_SSM_OUT=1
```

Candidate:

```text
DS4_QWEN_EXPERIMENTAL_INT8_WMMA_GDN_SSM_OUT=1
DS4_QWEN_EXPERIMENTAL_INT8_WMMA_GDN_QKV=1
DS4_QWEN_EXPERIMENTAL_INT8_WMMA_GDN_QKV_ALL=1
```

The five-pair A/B used the same 180-token prompt, Vulkan GPU-only executor,
and N=128 physical prefill batch.  The prompt is split into a first M=128
batch and a M=52 tail; only the first batch meets the WMMA gate.  Decode M=1
always remains on production.

All authority processes returned `rc=0`, completed the requested workload,
used Vulkan, and had no NaN, CPU fallback, GPUVM page fault, ring timeout,
GPU reset, `VK_ERROR_DEVICE_LOST`, or command-submission `ENOMEM`.  Before and
after kernel snapshots are in
[`model/qkv-finalab5-before.dmesg`](artifacts/qwen-wmma-gdn-qkv-20260907/model/qkv-finalab5-before.dmesg)
and
[`model/qkv-finalab5-after.dmesg`](artifacts/qwen-wmma-gdn-qkv-20260907/model/qkv-finalab5-after.dmesg).
The only new kernel text was the benign AMDGPU process-cleanup diagnostic
about VM memory statistics being non-zero at fini; no invalid-performance
fault signature was present.

## 1. Exact GDN QKV decomposition

The former approximately 782 ms range is not three independent Q/K/V GEMMs.
It is 36 calls to one fused tensor per recurrent layer:

| item | observed contract |
|---|---|
| tensor name | `blk.<layer>.attn_qkv.weight` |
| calls | 36, one per GDN layer |
| matrix | K=`2560`, N=`10240` |
| output split | Q=`2048` (16×128), K=`2048`, V=`6144` (48×128) |
| M | 128 in the authority first batch; M=52 tail |
| Q5 tensors | 35 layers: every layer except `blk.2` |
| Q6 tensor | `blk.2.attn_qkv.weight`; left on production |
| production kernel for Q5 | `vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w` |
| production QKV range | 781.908 ms in the fresh control profile |

The inventory was obtained from the actual GGUF tensor names/types, not from a
Q/K/V naming assumption.  The low-perturbation profile has a range timestamp
for the aggregate and a call count, but does not separately timestamp each of
the 36 dispatches.  The incompatible Q6 layer was never forced through the
Q5 kernel.

## 2. Production Q5_K × Q8_K mathematical contract

The authority production source is
[`vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w.comp`](../../vulkan/shaders/vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w.comp).

### Q5_K block

Each 256-value block is 176 bytes:

```text
offset 0..1    d      FP16
offset 2..3    dmin   FP16
offset 4..15   scales[12]
offset 16..47  qh[32]
offset 48..175 qs[128]
```

There are eight groups of 32 values.  For group `g`, the production unpack is

```text
g < 4:  s_g = scales[g] & 63
        m_g = scales[g+4] & 63

g >= 4: s_g = (scales[g+4] & 15) | ((scales[g-4] >> 6) << 4)
        m_g = (scales[g+4] >> 4) | ((scales[g]   >> 6) << 4)
```

The unsigned weight value is

```text
q5(g,j) = ((qs[(g/2)*32+j] >> ((g&1)*4)) & 0xf)
          | (((qh[j] >> g) & 1) << 4)       // 0..31
```

There is no signed `-16` offset in this contract.

### Q8_K activation block

The existing activation is the canonical 292-byte block:

```text
d       FP32
qs      256 signed int8 values
bsums   16 signed int16 values
```

For a Q5 group of 32 values, the production kernel obtains the signed Q8 sum
as `xsum = bsums[2*g] + bsums[2*g+1]`.  It therefore does not need to
reconstruct a second floating-point activation block.

### Exact production operation

For each Q5 group, the production integer dot is

```text
dot_g = sum(j=0..31, int32(q5(g,j)) * int32(q8(g,j)))
```

and the group contribution is evaluated at this semantic point:

```text
local_g = (f32(f16(d))    * f32(s_g) * f32(dot_g)
           - f32(f16(dmin))* f32(m_g) * f32(xsum_g))
          * f32(q8.d)
```

The Wave32 production reduction is the clustered eight-group tree, followed
by one F32 block contribution per 256-value block and an increasing-block
F32 accumulation into the output.  Preserving the Q5 scale grouping and the
affine minimum term is the numerical authority for this campaign.

## 3. Integer WMMA mapping

The new shader is
[`vk_qwen_int8_wmma_fused_q5_k_q8_k.comp`](../../vulkan/shaders/vk_qwen_int8_wmma_fused_q5_k_q8_k.comp).

- A is signed Q8 activation (`int8_t`), B is unsigned decoded Q5 (`uint8_t`),
  and C is an `int32` accumulator.
- Each operation is the exposed `16x16x16` subgroup cooperative matrix.
- A Q5 group has K=32, so the shader performs two K=16 WMMA partials and
  combines them in shared integer storage before applying that group's
  scale/min terms.
- One workgroup is 32 invocations (Wave32), with one 16×16 output tile.
- Q8 bytes are staged from the existing packed Q8_K layout into shared
  storage.  No Q8-to-FP16 conversion occurs.
- Eight group-local F32 terms are formed with the exact formula above, then a
  pairwise `(0+1)+(2+3) + (4+5)+(6+7)` tree matches the production clustered
  reduction before the block is added to the output accumulator.
- We explicitly rejected a fused two-part accumulator/store variant: it was
  faster in isolation but changed final logits.  The final authority shader is
  the separate-partial version documented here.

This is integer WMMA work plus the exact FP32 correction semantics, not FP16
weight materialization.

## 4. Repack and cache design

Repack is performed during engine/model initialization, before timed prefill.
For each compatible Q5 matrix:

```text
B       uint8 [K][N]             (decoded q5, WMMA row-major)
scale   uint8 [N][K/256][8]
minv    uint8 [N][K/256][8]
d       uint16 [N][K/256]        (original FP16 bits)
dmin    uint16 [N][K/256]        (original FP16 bits)
```

For K=2560, N=10240, ten Q5 blocks are present.  The exact byte accounting
per matrix is:

| component | bytes |
|---|---:|
| original packed Q5 source | 18,022,400 (17.1875 MiB) |
| decoded B | 26,214,400 |
| scale + min metadata | 1,638,400 |
| d + dmin metadata | 409,600 |
| persistent repacked total | 28,262,400 (26.9531 MiB) |

The all-compatible run cached 35 matrices: 989,184,000 bytes (943.36 MiB,
0.921 GiB).  The already-promoted 36-matrix Q6 `ssm_out` cache is 577.97 MiB
(0.564 GiB), so the combined WMMA cache is 1,521.33 MiB (1.486 GiB).
The startup admission line reports both caches explicitly.

Standalone synthetic cold preparation for one exact-shape matrix measured
924.198 ms in the microbench.  The real model all-sibling prewarm measured
8,077.514 ms total for 35 matrices (mean 230.786 ms, range 226.022–277.842
ms per matrix).  These costs are outside the timed prefill path and are not
hidden in the hot-kernel measurements.

## 5. Exact real-shape microbench

[`tests/test_qwen_int8_wmma_q5.c`](../../tests/test_qwen_int8_wmma_q5.c)
uses K=2560, N=10240, canonical Q5_K/Q8_K packing, five interleaved
production/candidate repetitions, and M=16/32/64/128:

| M | production p50 (ms) | candidate p50 (ms) | candidate speedup |
|---:|---:|---:|---:|
| 16 | 2.732 | 4.107 | 0.665x |
| 32 | 5.771 | 8.185 | 0.705x |
| 64 | 11.088 | 15.995 | 0.693x |
| 128 | 22.264 | 31.444 | 0.708x |

The candidate hot number is the complete one-dispatch WMMA plus correction
kernel.  The harness did not insert artificial barriers or split the shader,
so WMMA issue time and the scale/min epilogue are not independently
timestampable without changing the authority implementation; both are
included in the candidate p50.  Preparation/repack is the separate cost in
the previous section, and the p50 column is the total hot-kernel cost.

Artifact: [`microbench/final.log`](artifacts/qwen-wmma-gdn-qkv-20260907/microbench/final.log).

## 6. Microkernel numerical gate

Every tested M passed:

| comparison | max_abs | RMS | max_rel | nonfinite |
|---|---:|---:|---:|---:|
| production vs CPU reference | 0 | 0 | 0 | 0 |
| candidate vs CPU reference | 0 | 0 | 0 | 0 |
| candidate vs production | 0 | 0 | 0 | 0 |

The reference decodes the same Q5 ql/qh layout, Q5 scale/min packing, Q8
`bsums`, and FP32 correction point.  No relaxed tolerance was used.

## 7. Final ACO ISA and resources

The capture is from the final candidate pipeline, not just SPIR-V.  Assembly
contains two actual integer WMMA instructions, for example:

```text
v_wmma_i32_16x16x16_iu8 ... neg_lo:[1,0,0]
v_wmma_i32_16x16x16_iu8 ... neg_lo:[1,0,0]
```

The shader is Wave32 on a device exposing physical subgroup size 64 and a
pipeline subgroup size 32.  Final ACO statistics:

| resource | value |
|---|---:|
| SGPR | 108 |
| VGPR | 144 |
| spilled SGPR/VGPR | 0 / 0 |
| LDS | 14,336 bytes |
| scratch | 0 |
| subgroups per SIMD | 2 |
| code size | 11,176 bytes |
| instructions | 2,227 |
| VMEM / SMEM instructions | 112 / 4 |
| VMEM / SMEM clauses | 42 / 4 |
| VALU / SALU / VOPD | 809 / 664 / 37 |

The complete ACO IR, NIR, assembly, properties, and stats are in
[`isa/`](artifacts/qwen-wmma-gdn-qkv-20260907/isa/).

## 8. First-projection integration and sibling extension

The default `DS4_QWEN_EXPERIMENTAL_INT8_WMMA_GDN_QKV=1` selects only the
exact tensor name `blk.0.attn_qkv.weight`.  It requires Q5_K, two dimensions,
K=`n_embd` (2560), N=`2*qk_dim+value_dim` (10240), M at least the threshold
(128 in this run), and a multiple of 16.  A M=1 decode call cannot enter it.

The direct first-layer comparison against the production Q5 kernel was:

```text
M=128 K=2560 N=10240 max_abs=0 max_rel=0 rms=0 nonfinite=0
```

After that gate passed, `DS4_QWEN_EXPERIMENTAL_INT8_WMMA_GDN_QKV_ALL=1`
extended the same implementation to all 35 Q5 siblings.  `blk.2` remained
on the production Q6 path.  No second kernel family or incompatible tensor
was introduced.

## 9. Model correctness and trajectory

The all-compatible candidate completed the full 180-token prompt with no
state corruption or NaN.  Against the control logits:

```text
max_abs = 0
RMS     = 0
nonfinite = 0
argmax  = 4277 in both paths
```

The greedy continuation (temperature 0, seed 42, eight generated tokens)
was identical; the captured tail is `---` followed by `The report also records
the hardware`.  Control and candidate logs are in
[`model/qkv-greedy-control.out`](artifacts/qwen-wmma-gdn-qkv-20260907/model/qkv-greedy-control.out)
and
[`model/qkv-greedy-candidate.out`](artifacts/qwen-wmma-gdn-qkv-20260907/model/qkv-greedy-candidate.out).

## 10. GPU-stage A/B with `ssm_out` fixed ON

The first physical M=128 batch is the authority range.  Values are GPU ms;
the candidate/control column is included to make the incremental baseline
explicit.

| stage | control: ssm WMMA ON + QKV production | candidate: ssm WMMA ON + QKV WMMA | delta |
|---|---:|---:|---:|
| total GPU | 5992.661 | 6327.588 | +334.927 (+5.589%) |
| GDN total | 1996.473 | 2326.570 | +330.097 (+16.534%) |
| QKV/frontend | 781.908 | 1137.853 | +355.945 (+45.523%, 0.687x) |
| ssm_out total | 306.588 | 306.837 | +0.249 (+0.081%) |
| ssm_out WMMA subrange | 304.059 | 304.301 | +0.242 (+0.080%) |
| MoE total | 2796.568 | 2796.508 | -0.060 (-0.002%) |
| recurrence | 343.574 | 344.008 | +0.434 (+0.126%) |
| control projections | 473.412 | 446.851 | -26.561 (-5.611%) |
| convolution | 89.960 | 89.991 | +0.031 (+0.034%) |

The unchanged `ssm_out` subrange and MoE/recurrence controls show that the
existing win stayed enabled; the total regression is attributable to the QKV
candidate and normal range noise.

Artifacts: [`model/qkv-control-profile.log`](artifacts/qwen-wmma-gdn-qkv-20260907/model/qkv-control-profile.log) and [`model/qkv-final-profile.log`](artifacts/qwen-wmma-gdn-qkv-20260907/model/qkv-final-profile.log).

## 11. Five-pair full-model A/B (N=128)

Runs were interleaved `control, candidate, ...`, all with the fixed ssm_out
flag.  The values below are prefill throughput in tok/s.

| side | min | p50 | max | mean | standard deviation |
|---|---:|---:|---:|---:|---:|
| control | 13.74 | 13.81 | 14.03 | 13.84 | 0.100 |
| candidate | 13.47 | 13.61 | 13.63 | 13.57 | 0.064 |

The measured incremental throughput is `13.57/13.84 - 1 = -1.951%` (the
reciprocal mean-latency increase is approximately `+1.990%`).  All ten runs
returned `rc=0` and completed the prompt.  N=512 was not pursued after the
N=128 candidate regression; no decode A/B was enabled.

## 12. Incremental versus cumulative gain and sanity check

These gains must not be conflated:

| comparison | result | status |
|---|---:|---|
| current ssm_out-WMMA control → QKV-WMMA candidate | `-1.951%` prefill throughput | measured incremental; regression |
| original production → current ssm_out-WMMA control | `+4.595%` prefill throughput, `-6.742%` total GPU | prior authority |
| original production → candidate, arithmetic composition only | about `+2.55%` throughput | estimate, not independently rerun |

The prior `ssm_out` result remains the production comparison authority.  The
QKV candidate does not stack a second win on it.

The QKV range was 12.19% of total GPU time.  A 0.687x candidate predicts an
approximately several-percent whole-model regression, and the observed
`+5.589%` total GPU delta is consistent with that Amdahl sanity check.  Even a
perfect 2x acceleration of this isolated 12.19% stage could only reduce total
GPU time by about 6.1%; the measured candidate is not evidence for any larger
claim.

## 13. Failure classification and promotion decision

Classification of the failed performance gate:

- **A — repack too expensive:** not the hot-path cause; repack is persistent
  and outside prefill, although the 8.078 s all-sibling startup cost and
  0.921 GiB cache are material.
- **B — WMMA/tile utilization:** primary cause.  The real shape is tile-legal,
  but each Q5 group requires two K=16 operations, shared partial traffic,
  barriers, and only one 16×16 output tile per workgroup; this loses to the
  specialized four-row integer-dot production kernel.
- **C — scale/min epilogue:** contributing cause.  Eight affine corrections
  and the exact reduction tree remain in the same dispatch and cannot be
  amortized away by the WMMA partials.
- **D — numerical contract:** disproved; all measured outputs are exact.
- **E — target too small:** disproved; K/N and M=128 are the real large
  production geometry.
- **F — compiler/ISA:** disproved; final ACO contains `v_wmma_i32_16x16x16_iu8`
  with no spills.

Promotion rule result: **reject QKV WMMA promotion**.  The experimental flags
remain opt-in for reproducibility, with production fallback and no change to
decode or the promoted ssm_out path.

## 14. Exactly one next recommendation

Target the **GDN control projections** in the next campaign, preserving the
current ssm_out WMMA path as the fixed control and deriving their mixed
Q5_K/Q6_K × Q8_K contracts independently before implementation.

