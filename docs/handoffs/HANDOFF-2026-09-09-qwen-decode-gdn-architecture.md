# HANDOFF — Qwen M=1 GDN architecture decomposition

Date: 2026-09-09  
Scope: single-node Qwen Vulkan steady-state decode, `M=1` only.

## Executive result

The current decode stack was measured with all previously promoted defaults
enabled.  Prefill selectors remain unchanged.  At the primary context-2048
frontier, the new aggregate GDN leaves total approximately **22.42 ms/token**:

| GDN leaf | GPU ms/token | share of the 101.235-ms GPU leaf sum |
|---|---:|---:|
| QKV projection | 7.300 | 7.21% |
| `ssm_out` Q6_K x Q8_K | 6.616 | 6.53% |
| control/gate projection | 4.042 | 3.99% |
| recurrence (prepass + decode + RMS/gate) | 2.878 | 2.84% |
| causal convolution | 1.528 | 1.51% |
| input Q8_K preparation | 0.056 | 0.06% |
| coefficient transform | 0.002 | ~0.00% |

The largest new target is therefore QKV, but its obvious activation-reuse
opportunity is already present: one Q8_K input is produced once and passed to
QKV, gate, alpha, and beta.  The exact source path and GPU marker show only
0.056 ms/token for this shared preparation.  The four projections still need
independent weight streams, and the current rows4 packed-word kernels already
stage the activation block in LDS per workgroup.  A fused QKV diagnostic could
only remove a small preparation/barrier component without also changing the
weight traversal architecture.  It does not meet the required 1.10x kernel or
2% whole-decode opportunity gate.

The existing M1 `ssm_out` Q6 packed-weight path and Q5 control path are already
the current production kernels.  Their exact-shape microbenchmarks are
bit-identical and faster than their prior packed-activation predecessors; no
new candidate was found that justifies re-opening those paths.  The M1
recurrence is already persistent (one state load/store per layer dispatch),
and the stable leaf is just below the 3-ms conditional target threshold.

**Decision: NO-GO for a new GDN M1 implementation.**  No model A/B or default
promotion was run because no candidate survived the ceiling gate.  Production
code remains unchanged apart from low-perturbation diagnostic markers.  The
single next recommendation is to profile **HC attention + FFN** as the next
decode target (approximately 11–12 ms/token and quantization-independent).

## 1. Validity and artifacts

The diagnostic build completed with `make vulkan -j2`.  The dedicated
context-2048 profile returned `rc=0`; the split profile also returned `rc=0`
and no new kernel-log fault signature.  Before/after snapshots and all
microbench logs are in:

```text
docs/handoffs/artifacts/qwen-decode-gdn-architecture-20260909/
```

Relevant files:

```text
m1-ctx2048.csv
m1-ctx2048.log
m1-ctx2048-split.csv
m1-ctx2048-split.log
q5-m1-packed-act-ab.log
q5-m1-packed-weight-ab.log
q6-m1-packed-act-ab.log
q6-m1-packed-weight-ab.log
isa/*gdn*.stats.txt
isa/*q5w*.stats.txt
isa/*q6w*.stats.txt
```

The interrupted long sweep is not used as an authority for its unfinished
8192 cleanup.  The 8192 value below is the previously completed clean decode
authority.  The invalid 137-token QSA diagnostic runs remain excluded.

## 2. Current decode authority

Each run completed prefill, excluded the first generated token, and measured
31 steady greedy tokens.  The fresh partial sweep supplied 128/512 points and
the dedicated 2048 run supplied the primary point.  The clean 8192 point is
carried from the previous decode handoff.

| context frontier | steady tok/s | steady ms/token | authority |
|---:|---:|---:|---|
| 128 | 10.13 | 98.72 | fresh `current-context-sweep.csv` |
| 512 | 11.30 | 88.50 | fresh `current-context-sweep.csv` |
| 2048 | 8.43 | 118.62 | fresh dedicated `m1-ctx2048.csv` |
| 8192 | 9.32 | 107.30 | prior clean decode authority |

These are baseline/control values for this campaign, not a candidate A/B.
The normal current stack stayed active: QSA compact K/V hybrid, M1 routed
rows4 kernels, QSA/prefill defaults, GDN recurrence decode, and M1 `ssm_out`
fallback.

## 3. M1 selector audit

The source selectors were cross-checked with the runtime startup/path lines and
the captured shader names.

| GDN operation | M1 selector | prefill-only path not selected |
|---|---|---|
| QKV, 35 Q5 layers | `vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv` | Q5 WMMA QKV guard is false at `M=1` |
| QKV, `blk.2` Q6 layer | `vk_matvec_q6_k_rows4_spv` (F32 activation) | Q6 x Q8 experimental M1 control route is off |
| control gate, 35 Q5 layers | `vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv` | no Q5 WMMA retry |
| control gate, `blk.2` Q6 layer | `vk_matvec_q6_k_rows4_spv` | Q6 x Q8 control experiment is not selected |
| alpha/beta | `vk_matvec_f32_spv` | no quantized activation contract |
| causal convolution | `vk_gdn_conv_decode_spv` | batched convolution is not selected for M1 |
| coefficient transform | `vk_gdn_coefficients_spv` | — |
| recurrence prepass | `vk_gdn_norm_prepass_spv` | — |
| recurrence shard | `vk_gdn_recurrence_decode_spv` | `vk_gdn_recurrence_prefill_spv`/`col4` require `n_tokens>1` |
| recurrence epilogue | `vk_gdn_recurrence_rms_spv` | — |
| `ssm_out`, all 36 Q6 layers | `vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w_spv` | prefill INT8-WMMA guard is false for M1 |

The log explicitly contains `vk_gdn_recurrence_decode_spv`, the Q5/Q6 packed
rows4 paths, and `Qwen GDN ssm_out Q6_K x Q8_K default path active`.  No CPU
fallback was reported.

## 4. Exact M1 GDN graph

For one recurrent layer the device path is:

```text
GPU input
  -> one shared Q8_K quantization (2560 values)
  -> QKV projection (Q/K/V concatenated)
  -> control gate, alpha, beta projections
  -> causal conv1d + SiLU + history commit
  -> decay/beta coefficient transform
  -> norm prepass (Q/K normalization and q·k)
  -> recurrent state update and core output
  -> RMS/norm/z-gate epilogue
  -> ssm_out projection
```

The input norm/residual work surrounding the GDN block is outside this GDN
frontend marker; the marker begins at the GDN input/quantization island.  The
M1 recurrence helper records three dispatches: one prepass, one decode shard,
and one RMS/gate epilogue.  The frontend contains the shared quantizer, four
projection calls, convolution, and coefficients.  Thus the minimum known
GDN body is seven frontend dispatches, three recurrence dispatches, and one
output projection per recurrent layer.  The context-2048 host profile reports
431 GDN-family dispatches and 287 barriers over 36 layers; the extra count is
the surrounding executor/glue and command edges, so it is not treated as an
additive per-leaf cost.

The output/gating split is explicit in the shader graph: the recurrence leaf
contains the RMS, `ssm_norm`, and `sigmoid(z)` epilogue, while the `ssm_out`
leaf contains only the Q6 projection.  Residual addition and the next block's
normalization are executor-level work outside these GDN markers; they were not
given a separate timestamp because doing so would perturb the M1 command
stream.

The profile's total command stream was 2,373 dispatches and 2,001 barriers at
context 2048.  This is evidence for graph accounting only; GPU milliseconds
remain the target authority.

## 5. Tensor and quant-contract inventory

The inventory is from `artifacts/qwen-decode-20260909/gguf-names.txt` and the
runtime selectors.  Matrix dimensions use the GGUF convention `[K,N]`.

| tensor/family | layers | weight | input at M1 | K x N | logical bytes per layer | total family bytes |
|---|---:|---|---|---:|---:|---:|
| `attn_qkv.weight` | 35 | Q5_K | Q8_K | 2560 x 10240 | 18,022,400 | 630,784,000 |
| `attn_qkv.weight` (`blk.2`) | 1 | Q6_K | F32 | 2560 x 10240 | 51,609,600 | 51,609,600 |
| `attn_gate.weight` | 35 | Q5_K | Q8_K | 2560 x 6144 | 10,813,440 | 378,470,400 |
| `attn_gate.weight` (`blk.2`) | 1 | Q6_K | F32 | 2560 x 6144 | 30,965,760 | 30,965,760 |
| `ssm_alpha.weight` | 36 | F32 | F32 | 2560 x 48 | 491,520 | 17,694,720 |
| `ssm_beta.weight` | 36 | F32 | F32 | 2560 x 48 | 491,520 | 17,694,720 |
| `ssm_conv1d.weight` | 36 | F32 | F32 QKV | 4 x 10240 | 163,840 | 5,898,240 |
| `ssm_out.weight` | 36 | Q6_K | Q8_K | 6144 x 2560 | 12,902,400 | 464,486,400 |

The Q5 row is `10 * 176 = 1,760` bytes and the Q6 row is `24 * 210 = 5,040`
bytes.  Q8_K input preparation for K=2560 is ten 292-byte blocks (2,920 B);
the Q6 `ssm_out` input is twenty-four blocks (7,008 B).  QKV output is 10,240
F32 values (40,960 B) per layer/token, split into Q/K (2,048 values each) and
V (6,144 values).  The convolution has width four and three-token history.

The measured logical packed-byte rates are diagnostic, not physical DRAM
bandwidth:

| family | bytes across 36 layers | measured leaf | logical rate |
|---|---:|---:|---:|
| QKV (Q5 plus one Q6) | 682.394 MB | 7.300 ms | ~93.5 GB/s |
| control gate (Q5 plus one Q6) | 409.436 MB | 4.032 ms | ~101.5 GB/s |
| `ssm_out` Q6 | 464.486 MB | 6.616 ms | ~70.2 GB/s |

The rates do not prove external-memory saturation: cache residency, decode,
integer dot scheduling, and command dependencies are mixed into each leaf.

## 6. Exact recurrence/state contract

The current source is `vulkan/shaders/vk_gdn_recurrence_common.glsl`,
`vk_gdn_recurrence_decode.comp`, `vk_gdn_norm_prepass.comp`,
`vk_gdn_recurrence_rms.comp`, and `vk_gdn_coefficients.comp`.

Model dimensions are 36 recurrent layers, 16 Q/K heads, 48 value heads,
`key_dim=value_dim=128`, and value width 6,144.  GPU state is F32 and is
stored column-major per value head, `state[head][column][row]`; the CPU bridge
uses a row-major oracle only at explicit fallback/snapshot edges.  One layer is

```text
48 * 128 * 128 * 4 = 3,145,728 bytes (3.00 MiB)
```

and all recurrent layers occupy 113,246,208 bytes (108 MiB).  The GPU state
stays resident during normal executor decode.

For value head `h`, column `c`, token `t`, with `qk_head=h mod 16`, the exact
recurrence is:

```text
prediction[t,c] = sum_r decay[t,h] * S[t-1,h,r,c] * k[t,h,r]
qdot[t,c]       = sum_r decay[t,h] * S[t-1,h,r,c] * q[t,h,r]
delta[t,c]      = (v[t,h,c] - prediction[t,c]) * beta[t,h]
S[t,h,r,c]      = decay[t,h] * S[t-1,h,r,c] + k[t,h,r] * delta[t,c]
core[t,h,c]     = (qdot[t,c] + qk_dot[t,qk_head] * delta[t,c]) / sqrt(128)
```

The coefficient shader computes:

```text
decay = exp(ssm_a[h] * stable_softplus(alpha[t,h] + ssm_dt[h]))
beta  = stable_sigmoid(beta_logits[t,h])
```

The RMS/gate epilogue computes

```text
inv_rms = 1 / sqrt(sum_c core[t,h,c]^2 / 128 + eps)
out[t,h,c] = core[t,h,c] * inv_rms * ssm_norm[c] * sigmoid(z[t,h,c])
```

Only the state update is strictly token-causal.  At M1 the decode shader
loads its owned state shard once, performs the one token update in VGPRs, and
writes it once.  It does not round-trip the full state once per internal
operation.

## 7. Recurrence traffic and dispatch accounting

Per layer, state read plus write is 6,291,456 B.  Across 36 layers this is
226,492,416 B/token, giving approximately 78.7 GB/s of logical state traffic
at the 2.878-ms recurrence marker.  In the decode shard, 6,144 column
workgroups each read one 128-element Q vector and one 128-element K vector;
that is another approximately 6,291,456 B/layer of logical Q/K loads.  V,
decay, beta, qk-dot, and core traffic are small by comparison.

For one layer, the exact recurrence dispatch geometry is:

| dispatch | workgroups | local size | purpose |
|---|---:|---:|---|
| norm prepass | 16 | 32 | Q/K norms, qk-dot, in-place normalization |
| decode shard | 6,144 (`48*128`) | 32 | one state column per workgroup |
| RMS/gate | 48 | 32 | per-value-head RMS and output gate |

This explains why the recurrence is not a token-level host scheduling problem
at M1.  Its remaining opportunity is state/Q/K traffic and arithmetic, but the
measured 2.878 ms leaf is below the campaign's preferred high-upside target.

## 8. Current final ACO authority

The ISA capture was made from the real context-2048 Vulkan run on RADV GFX1103.
No M1 candidate shader was built, so the following are production authorities.

| shader | Wave | SGPR | VGPR | LDS | scratch/spills | instr/code | VMEM | VALU | SALU | VOPD |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| Q5 rows4 packed words | 32 | 108 | 64 | 1024 B | 0 / 0 | 379 / 2,140 B | 19 | 239 | 37 | 4 |
| Q6 rows4 packed words | 32 | 108 | 64 | 1024 B | 0 / 0 | 648 / 3,460 B | 44 | 334 | 64 | 7 |
| Q6 rows4 F32 control | 32 | 108 | 256 | 1024 B | 0 / 0 | 2,429 / 14,036 B | 114 | 929 | 721 | 32 |
| GDN norm prepass | 32 | 108 | 48 | 1024 B | 0 / 0 | 472 / 2,440 B | 21 | 189 | 48 | 21 |
| GDN decode shard | 32 | 108 | 64 | 0 B | 0 / 0 | 379 / 1,956 B | 17 | 144 | 92 | 8 |
| GDN RMS/gate | 32 | 108 | 16 | 1024 B | 0 / 0 | 112 / 564 B | 5 | 40 | 35 | 3 |
| GDN convolution | 32 | 108 | 16 | 0 B | 0 / 0 | 241 / 1,072 B | 5 | 12 | 118 | 1 |
| GDN coefficients | 64 local invocations | 108 | 32 | 0 B | 0 / 0 | 94 / 484 B | 6 | 52 | 8 | 3 |

The first row in the table is the Q5 capture; the Q6 row is the same
resource line from the Q6 packed-word capture.  Both are Wave32 rows4,
clustered-8 integer-dot kernels with four output rows and eight lanes per
row.  The M1 Q6/Q5 paths contain dot4/unpack logic, not `v_wmma_*`.  The
prefill WMMA shader is not selected for M1.

The Q6 F32 control layer is visibly more expensive in resource terms (256
VGPR and 2,429 instructions), but it is only one layer and is included in the
4.04-ms control marker.  No spill or scratch was observed in any material
shader.

## 9. Exact-shape production microbench evidence

These are diagnostic A/Bs of the current M1 projection architecture, not new
model candidates.  Each used five warmups and 51 timed samples on real GDN
shapes, with exact output comparison.

| contract/shape | comparison | GPU p50 (ms) | GPU p95 (ms) | ratio | max_abs |
|---|---|---:|---:|---:|---:|
| Q5_K x Q8_K, 2560x6144, M1 | packed activation baseline -> packed q5 words | 0.126039 -> 0.104238 | 0.127202 -> 0.104919 | 0.8270x time (1.149x faster) | 0 |
| Q6_K x Q8_K, 6144x2560, M1 | packed activation baseline -> packed q6 words | 0.209037 -> 0.181866 | 0.212404 -> 0.184390 | 0.8700x time (1.149x faster) | 0 |
| Q5_K x Q8_K, 2560x6144, M1 | older un-packed -> packed activation | 0.139225 -> 0.127763 | 0.144434 -> 0.131330 | 0.9177x time | 0 |
| Q6_K x Q8_K, 6144x2560, M1 | older un-packed -> packed activation | 0.223144 -> 0.208797 | 0.224266 -> 0.209678 | 0.9357x time | 0 |

The q5/q6 packed-word implementations are the current production path, not a
candidate awaiting promotion.  They explain why a new “better packed” M1
projection needs a fresh hypothesis rather than a selector flip.

For the selected target's exact production shape, QKV is `M=1, K=2560,
N=10240` for 35 Q5 layers (plus one Q6 layer).  The aggregate marker is the
exact real-shape measurement: 7.300 ms/token.  Since the only safe activation
reuse transformation is already selected in the production graph, there is no
distinct candidate dispatch to compare at `N=10240`; the hard gate stops before
an integration microbench.  The 2560x6144 Q5 benchmark above is retained only
as a direct shader-contract witness for the same rows4 packed-word body.

## 10. QKV activation-reuse ceiling and selected target

**Selected diagnostic target:** QKV activation-reuse/fused scheduling.

The exact current source path in `qwen_vulkan_gdn_frontend()` computes
`pre_q8_k` once, then passes that same device tensor to `attn_qkv`,
`attn_gate`, `ssm_alpha`, and `ssm_beta` through
`qwen_vulkan_gdn_matvec_tensor_prequant()`.  It also enables the audited
projection no-barrier edge for the independent downstream projections.  At
context 2048, the aggregate marker is:

| component | calls | GPU ms/token |
|---|---:|---:|
| shared Q8_K input preparation | 36 | 0.056 |
| QKV body | 36 | 7.300 |
| control total | 36 | 4.042 |
| gate subrange | 36 | 4.032 |
| alpha subrange | 36 | 0.002 |
| beta subrange | 36 | 0.002 |

This is a measured dataflow ceiling, not a new production shader: eliminate
the already-shared input quantizer and its remaining command edge without
redesigning the four independent weight streams.  The maximum measured recoverable work is only
0.056 ms/token, or roughly 0.055% of the established 101.235-ms GPU leaf sum;
even an unrealistically perfect removal is far below the required 2% decode
opportunity (~2.02 ms/token).  A multi-projection shader would still have to
read all QKV and gate weights and would add register/address pressure.  No
fusion implementation was integrated because this measured ceiling fails the
hard gate before kernel work.

The current Q5 shader independently stages each Q8_K block in 1 KiB LDS and
uses four rows per Wave32.  This means a future QKV fused shader could only
attack repeated activation block loads across separate projection workgroups;
for scale, the Q5 QKV body has 2,560 workgroups/layer and therefore an upper
bound of about 6.55 MB of Q8_K block reads/layer; the Q5 gate body has 1,536
workgroups and about 3.93 MB/layer.  These are logical cache-line reads, not
DRAM measurements.  The source does not show a way to remove the 682 MB of
logical QKV weight bytes.  That is a different, high-risk weight-stream
fusion campaign and is not justified by the measured input-preparation
ceiling in this handoff.

## 11. Other GDN opportunities and ranking

| target | measured ms/token | candidate evidence | projected whole-decode opportunity | decision |
|---|---:|---|---:|---|
| QKV activation reuse/fusion | 7.300 body (+0.056 prep) | prep already shared; no new exact candidate | <0.1% from measured ceiling | **selected diagnostic, NO-GO** |
| `ssm_out` Q6 M1 | 6.616 | q6 packed-word path already 1.149x over prior packed-act, exact | no new measured headroom | frozen |
| control gate | 4.042 | q5 packed-word production; one Q6 F32 outlier | no new candidate | frozen |
| recurrence | 2.878 | already persistent state load/store; decode shader exact | below preferred >=3-ms target; no ceiling run justified | defer |
| convolution | 1.528 | small causal width-4 F32 shader | <2% unless >1.3x, not measured | defer |
| alpha/beta/coefficients | <0.01 combined | tiny | negligible | reject |

The GDN leaf sum is approximately 22.42 ms/token, around 22.1% of the
101.235-ms GPU leaf sum.  The QKV leaf is the only one large enough to be an
obvious first target, but its safe reuse dimension is already consumed by the
current implementation.

## 12. Correctness and integration status

No new GDN candidate was integrated, so there is no candidate trajectory A/B
to report.  The diagnostic projection microbenches all reported finite output,
`max_abs=0`, and exact equality between each baseline and packed-word variant.
The existing production stack remains the validated trajectory authority from
the previous decode handoffs; no selector, state, or quantization behavior was
changed in this campaign.

Because the candidate failed the measured ceiling before implementation, the
following are intentionally **not run**:

- model-level 8/32-token candidate trajectory A/B;
- five-pair decode A/B at 128/512/2048/8192;
- default promotion or rollback flag for a new GDN path;
- a new prefill A/B beyond the successful existing defaults.

Running those would violate the microbench-first gate and would not produce
useful evidence.

## 13. Prefill and Q4_K_XL impact

Only diagnostic markers were added for this campaign; `make vulkan -j2`
passed.  The prefill selectors are unchanged: recurrence col4 remains
prefill-only, ssm_out WMMA remains aligned-batch-only, and all current QSA/MoE
defaults remain active.  No prefill regression was introduced by the marker
instrumentation.

The findings separate cleanly:

- Q5/Q6 packed-word projection shaders are quant-contract-specific;
- one shared activation quantization and no-barrier projection scheduling are
  execution-graph concepts that can transfer to Q4_K_XL if its activation
  contract matches;
- recurrence state layout, norm/prepass, causal convolution, and coefficient
  transforms are entirely post-projection and independent of GGUF weight
  format, so they are portable to Q4_K_XL;
- the rejected QKV fusion idea would need to be retested for any future weight
  format and should not be called a Q4_K_XL-ready optimization.

## 14. Final decision and one next recommendation

**GDN M1 architecture campaign: NO-GO for integration.**  Keep the current
M1 Q5/Q6 packed rows4 projections, decode recurrence, convolution, and Q6
`ssm_out` path exactly as production.  Do not force prefill WMMA or col4 into
M1 and do not reopen the rejected routed-MoE/QSA branches.

**Exactly one next recommendation:** begin a fresh M1 **HC attention + FFN**
decomposition and exact-shape target search.  It is the next remaining
approximately 11–12-ms/token, context-independent stage and is less tied to
the current Q2 quantization than another GDN projection rewrite.
