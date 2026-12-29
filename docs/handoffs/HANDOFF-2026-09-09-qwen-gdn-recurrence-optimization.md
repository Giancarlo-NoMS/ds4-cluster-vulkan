# HANDOFF-2026-09-09 — Qwen GDN recurrence optimization

Status: **validated and promoted to the normal Qwen prefill path**.  This
checkpoint is sufficient to resume after a host shutdown.  The final campaign
decision is the four-column Q/K tile-reuse recurrence path; the previous
one-column persistent shard remains available with
`DS4_QWEN_EXPERIMENTAL_GDN_RECURRENCE_COL4=0`.

## Production authority and validity

All measurements kept the existing wins enabled: ssm_out Q6_K×Q8_K INT8-WMMA,
QSA aligned batching, IQ3 rows4, IQ2 decode-reuse, IQ4 transient INT8-WMMA,
shared Q5 batch decode-reuse, and F32 router rows4.  The ssm_out WMMA leaf was
present in every run (`~304 ms`; the integer-cache initialization message and
production selector are in the logs).

The fresh pre-change N=128 control was rc=0, EOG, 4,570.736 GPU ms and
26.19 tok/s.  The promoted default smoke was rc=0, 4,331.062 GPU ms and
27.61 tok/s.  The rollback smoke with
`DS4_QWEN_EXPERIMENTAL_GDN_RECURRENCE_COL4=0` was rc=0 and used the old shard
(344.754 ms recurrence, 4,574.519 GPU ms).

Before/after kernel-log snapshots were taken for the profile, dispatch probe,
all ten N=128 A/B runs, all ten N=512 A/B runs, coverage, state traces, and
promotion smoke.  `diff` of each before/after pair has no new amdgpu fault,
GPUVM page fault, ring timeout/reset, DEVICE_LOST, or submission ENOMEM.  Old
unrelated kernel messages present in the historical `dmesg` buffer are not
new deltas.

Artifacts are under
`docs/handoffs/artifacts/qwen-gdn-recurrence-20260909/`; the temporary build
logs were copied to its `tmp/` directory before shutdown.

## Current production profile (N=128)

The low-perturbation profile used stable leaf ranges (not the nested
`batch_attn_gdn` envelope):

| leaf | GPU ms | % of total |
|---|---:|---:|
| total GPU | 4,570.736 | 100 |
| GDN QKV | 781.674 | 17.10 |
| GDN control projection | 472.817 | 10.34 |
| QSA total | 760.674 | 16.64 |
| routed IQ2 gate/up | 534.644 | 11.70 |
| routed IQ4 down | 508.462 | 11.12 |
| shared expert total | 364.212 | 7.97 |
| GDN recurrence | **343.739** | **7.52** |
| GDN ssm_out aggregate | 306.589 | 6.71 |
| GDN ssm_out INT8-WMMA body | 304.068 | 6.65 |
| GDN convolution | 89.953 | 1.97 |
| router total | 85.650 | 1.87 |

The source profile is
`artifacts/qwen-gdn-recurrence-20260909/profile/current-default-n128.log`.
The 1,995.810 ms `batch_attn_gdn` value is an envelope and is not used as an
additive recurrence number.

## Exact recurrence decomposition

For each of 36 recurrent layers and one physical M=128 batch, the normal
prefill path records exactly three GPU dispatches:

1. `vk_gdn_norm_prepass_spv`: in-place Q/K normalization and q·k dot;
2. `vk_gdn_recurrence_prefill_spv`: one Wave32 column-shard workgroup per
   `(value_head, value_column)`, state resident in VGPRs through all 128
   tokens;
3. `vk_gdn_recurrence_rms_spv`: RMS/norm/z-gate epilogue.

The dispatch histogram is 36 calls each: prepass 1.20 ms, shard 331.94 ms,
RMS 9.66 ms, totaling 343.74 ms.  The whole command stream is 8,565
dispatches/8,157 barriers for both paths; recurrence is not paying one host
dispatch per token.

The source is `vulkan/shaders/vk_gdn_recurrence_common.glsl` and
`vulkan/shaders/vk_gdn_recurrence_prefill.comp`, wired by
`qwen_vulkan_gdn_recurrence_batch()` in `ds4.c` and `gdn_fase3_common()` in
`ds4_vulkan.c`.

### Mathematical/state contract

Model profile: 36 recurrent layers, 16 Q/K heads, 48 value heads, key/state
dimension 128, value dimension 128 per value head, inner value width 6,144.
The state is column-major per value head, `S[head][column][row]`.

Q and K are normalized in the prepass.  For value head `h`, q/k head
`h % 16`, token `t`, and value column `c`:

```text
prediction[t,c] = sum_r decay[t,h] * S[t-1,h,r,c] * k[t,h,r]
delta[t,c]      = (v[t,h,c] - prediction[t,c]) * beta[t,h]
S[t,h,r,c]      = decay[t,h] * S[t-1,h,r,c] + k[t,h,r] * delta[t,c]
core[t,h,c]     = (sum_r decay[t,h] * S[t-1,h,r,c] * q[t,h,r]
                    + qk_dot[t,h] * delta[t,c]) / sqrt(128)
```

The following RMS/gate dispatch computes `core * rms(core) * norm * sigmoid(z)`
with the production epsilon.  Decay is the coefficient shader's
`exp(a_log*softplus(alpha+dt_bias))`; beta is `sigmoid(beta_logits)`.  Token
order is strict.  Only the state update depends on `S[t-1]`; different value
columns are independent and can share the same Q/K tile.

### State and traffic accounting

One layer state is `48*128*128*4 = 3,145,728` bytes (3.00 MiB).  All 36
layers are 113,246,208 bytes (~108 MiB).  The current and candidate paths
both read and write each layer state once per physical batch: 6,291,456 bytes
per layer, 226,492,416 bytes (~216 MiB) for all 36 layers.  There is no
per-token state round trip.

The actual bottleneck is duplicated normalized Q/K traffic across columns.
The old 6,144 workgroups each reload 128-token Q/K vectors; for K=128 this is
about 805,306,368 bytes (768 MiB) of Q+K loads per layer.  The candidate uses
1,536 workgroups and shares four columns, reducing that estimate to about
201,326,592 bytes (192 MiB) per layer, a 4x reduction.  V/core/state traffic
remains semantically unchanged.

## Current ACO authority and bottleneck classification

Current shard ACO (`isa/vk_gdn_recurrence_prefill_spv...stats.txt`): Wave32,
SGPR 108, VGPR 64, LDS 0, scratch 0, spills 0, 379 instructions, 1,956-byte
code, VMEM 17, VALU 144, SALU 92, VOPD 8, 16 subgroups/SIMD.  Assembly shows
repeated scalar Q/K global loads inside the token loop.

Conclusion: the recurrence is already persistent; dispatch/barrier overhead
and state round-trips are not the main cost.  The dominant mechanism is
repeated Q/K global-memory traffic and the associated per-column address/load
work (with arithmetic as a secondary cost).

## Selected architecture: four-column Q/K tile reuse

`vulkan/shaders/vk_gdn_recurrence_prefill_col4.comp` launches 128 local
invocations (four Wave32 waves).  A workgroup owns four columns of one value
head.  Wave 0 loads normalized Q/K, decay, beta, and qk-dot for four
consecutive tokens into 5,120 bytes of transient LDS; all four waves consume
that tile in the original token order, then a barrier protects the next tile.
Each wave keeps its state column in the same four VGPR values and writes state
once at the end.  The production API selects it for prefill batches divisible
by four; M=1/decode and awkward tails use the old path.

No quantization, weight, GGUF, persistent cache, or recurrence equation was
changed.  No WMMA is involved; this is a graph/workgroup/memory-reuse
optimization.

## Exact-shape microbench and A/B authority

### N=128 (five interleaved pairs)

| metric | control, old shard | candidate, col4 | change |
|---|---:|---:|---:|
| recurrence leaf mean | 343.887 ms | 102.335 ms | 3.360x, -70.242% |
| total GPU mean | 4,572.104 ms | 4,330.853 ms | -5.277% |
| prefill mean | 4,888.14 ms | 4,649.83 ms | -4.875% |
| throughput mean | 26.186 tok/s | 27.528 tok/s | **+5.125%** |
| throughput SD | 0.070 | 0.062 | — |

Per-pair total-GPU reductions were 5.276%, 5.286%, 5.319%, 5.214%, and
5.288%.  The ssm_out WMMA body remained 303.923–304.135 ms; QKV/control,
MoE, QSA, and convolution leaves stayed within run noise.

### N=512 (four physical M=128 batches, five interleaved pairs)

| metric | control | candidate | change |
|---|---:|---:|---:|
| prefill mean | 20,393.56 ms | 19,420.49 ms | -4.772% |
| throughput mean | 25.106 tok/s | 26.364 tok/s | **+5.011%** |
| throughput SD | 0.034 | 0.054 | — |
| recurrence sum of four leaf windows | 1,375.282 ms | 410.399 ms | -70.159% |

The low-perturbation total marker is a per-window/cumulative profiler value
whose nested physical-batch windows are not additive; the final-window means
were 5,413.913 ms control and 5,169.899 ms candidate.  End-to-end prefill
time and the leaf recurrence windows are the N=512 authorities.  The per-batch
recurrence values are stable at approximately 343–345 ms versus 102–103 ms.

The exact N=512 logs are in `artifacts/.../ab-n512/`.

## Final ACO/resource comparison

Candidate shard ACO (`isa-col4/vk_gdn_recurrence_prefill_col4_spv...stats.txt`):
Wave32, SGPR 108, VGPR 64, LDS 5,120 B, scratch 0, spills 0, 871
instructions, 4,536-byte code, VMEM 22, VALU 336, SALU 203, VOPD 24, 16
subgroups/SIMD.  Assembly contains `s_barrier` and global loads but no
`v_wmma_*` (expected for this architecture).  The extra instructions/LDS are
more than repaid by 4x fewer column workgroups and 4x less Q/K reload traffic;
occupancy did not collapse.

## Numerical and state gates

- N=128 final-logit JSON: 248,336 numeric values, max_abs=0, RMS=0,
  nonzero differences=0.
- N=512 final-logit JSON: 248,336 numeric values, max_abs=0, RMS=0,
  nonzero differences=0.
- Both paths ended with the same EOG token (`248046`, `<|im_end|>`) and the
  same greedy trajectory; all runs were finite.
- Diagnostic state hashing read recurrent state layers 0, 18, and 35 at every
  N=512 boundary.  All four boundaries (0–128, 128–256, 256–384, 384–512)
  matched bit-for-bit between control and candidate.  The last recurrent
  output buffer hash also matched at all four boundaries.  The trace logs are
  in `artifacts/.../state-n512-output/`.

## Promotion decision

The candidate passed the >1.10x hard gate by a wide margin, exact microkernel
and model parity, N=128 and N=512 authority, state-boundary checks, and fault
checks.  It adds only 5,120 bytes transient LDS per recurrence workgroup and
no persistent model memory.  It is therefore **promoted as the default
Qwen prefill recurrence path**.  The old persistent one-column implementation
is retained only as rollback/debug via:

```text
DS4_QWEN_EXPERIMENTAL_GDN_RECURRENCE_COL4=0
```

The promotion smoke and rollback smoke are in `artifacts/.../promotion/`.

## Future Q4_K_XL portability

The recurrence executes after QKV/control preparation and consumes F32 Q/K/V,
decay/beta, and the resident F32 state.  It does not inspect GGUF quantized
weight bytes or Q2-specific layouts.  The col4 execution can therefore be
reused unchanged if future Q4_K_XL weights feed the same GDN recurrence
contract.

## Resume checklist

1. Run `git status --short` and keep the existing broad worktree changes; the
   recurrence files added/changed in this campaign are `ds4.c`, `ds4_gpu.h`,
   `ds4_vulkan.c`, `Makefile`, `vulkan/shaders/vk_gdn_recurrence_prefill_col4.comp`,
   and its generated SPIR-V header.
2. Verify `make vulkan -j2` and the default log contains
   `Qwen GDN recurrence col4 path active`.
3. If desired, rerun N=128/N=512 using the exact prompts in
   `tests/qwen_iq2_decode_reuse_prompt128.txt` and
   `tests/qwen_iq2_decode_reuse_prompt512.txt`.
4. The next campaign should be selected from a fresh current-production leaf
   profile; do not reopen this recurrence architecture or already rejected
   Q5 WMMA branches.

## Exactly one next recommendation

**Freeze this promoted recurrence path and begin the next optimization only
after a fresh leaf profile of the remaining current-production stages.**
