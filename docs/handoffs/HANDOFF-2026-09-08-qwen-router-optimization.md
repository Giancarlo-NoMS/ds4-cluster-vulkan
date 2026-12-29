# HANDOFF-2026-09-08 — Qwen router/select optimization

## Resultado

The router F32 projection was the only material router/select consumer.  A
same-precision, M_TILE=4 batch-specialized kernel reduced the measured router
projection from about 280 ms to 83 ms at the real `M=128,K=2560,N=512` shape.
The selected IDs, routing weights, router logits, final logits, and greedy
trajectory were bit-identical at N=128 and across all four N=128 physical
batches of N=512.

The path is now the normal Qwen prefill default.  The previous implementation
remains available with:

```text
DS4_QWEN_EXPERIMENTAL_ROUTER_F32_BATCH=0
```

This campaign kept all existing wins enabled: GDN ssm_out INT8-WMMA, aligned
QSA batching, IQ3 rows4, IQ2 decode-reuse, IQ4 transient INT8-WMMA, and shared
Q5 batch decode-reuse.

## 1. ssm_out marker sanity

The suspicious historical `~747 ms` ssm_out number was not a valid authority
for the current production path.  The selector helper was still opt-in in the
build that produced that report, so an unset environment selected the old DP4
path.  The helper was changed so unset/default selects WMMA and an explicit
`DS4_QWEN_EXPERIMENTAL_INT8_WMMA_GDN_SSM_OUT=0` is the rollback.

The corrected N=128 run shows:

| Range | Calls | GPU ms |
|---|---:|---:|
| `batch_gdn_ssm_out` (aggregate) | 36 | 306.477 |
| `batch_gdn_ssm_out_int8_wmma` (leaf/body) | 36 | 303.946 |

The dispatch histogram contains `qwen_int8_wmma_fused_q6_k_q8_k` (36 calls,
about 304 ms) and no old ssm_out DP4 body.  The ACO capture contains the actual
WMMA pipeline.  Thus the optimized ssm_out win is active; the current leaf is
the authority, not the old 747 ms marker.

Evidence: [corrected baseline](artifacts/qwen-router-20260908/baseline/current-default-n128.log), [baseline dmesg before](artifacts/qwen-router-20260908/baseline/dmesg-before-n128.txt), [baseline dmesg after](artifacts/qwen-router-20260908/baseline/dmesg-after-n128.txt).

## 2. Current production baseline before router promotion

The low-perturbation corrected profile with the old router projection and all
other production wins enabled measured:

| Metric | Value |
|---|---:|
| total GPU | 4,765.155 ms (single profile) |
| router/select | 283.192 ms |
| router projection | 281.017 ms |
| router select (top-k + softmax) | 2.168 ms |
| ssm_out WMMA body | 304.074 ms |
| prefill | 25.20 tok/s |

The five-pair control mean used for the authority A/B was 4,774.536 ms and
25.258 tok/s.  The small difference is normal run-to-run timing noise from the
low-perturbation profile.  The profile also showed IQ2 533.978 ms, IQ4 down
508.227 ms, shared expert 363.863 ms, QSA batched projection 428.634 ms, and
QSA total about 760 ms.

## 3. Router/select decomposition

The aggregate ranges were added around one projection and one selector command
island per layer; no per-dispatch timestamps were inserted.

| Component | Calls/layers | GPU ms | % total GPU |
|---|---:|---:|---:|
| router/select total | 48 | 283.192 | 5.92% |
| F32 router projection | 48 | 281.017 | 5.87% |
| top-k + normalized routing weights | 48 | 2.168 | 0.05% |

The selector shader is one combined dispatch, so top-k, tie handling, and
softmax are intentionally reported as one leaf.  Splitting it further would
add dispatch/marker perturbation without affecting target ranking.

The exact profile is in [current-default-n128-marker.log](artifacts/qwen-router-20260908/profile/current-default-n128-marker.log), with [before](artifacts/qwen-router-20260908/profile/dmesg-before-marker-n128.txt) and [after](artifacts/qwen-router-20260908/profile/dmesg-after-marker-n128.txt) kernel snapshots.

## 4. Exact router contract

The repeated tensor is `blk.<layer>.ffn_gate_inp.weight`, F32, row-major
`2560 x 512`; all 48 Qwen layers use this contract.  The input is F32
`[M,2560]`, with the authority workload `M=128`; output logits are F32
`[M,512]`.  There is no Qwen router bias tensor in the GGUF inventory.

For each token, the score is the direct F32 dot product against each expert
row.  The selector chooses `top_k=10` scores, orders ties by the lower expert
ID, and computes stable selected-weight softmax as
`exp(score - max_selected) / sum(exp(score - max_selected))`.  Selected IDs
are `uint32`; selected routing weights are F32.  Those IDs and weights drive
the expert rowlist, so any ID divergence is a hard failure.

The source contract is implemented by `ds4_gpu_qwen_moe_batch_tensor()` and
`vk_qwen_router_select_parallel.comp`; the tensor inventory records
`qwen4exp.embedding_length=2560`, `expert_count=512`, and
`expert_used_count=10`.

## 5. Existing production kernel and target choice

The old `vk_matvec_f32.comp` is Wave32, `local_size_x=32`, one output/token
workgroup.  Each lane streams one F32 input and weight vector and performs a
subgroup reduction.  At M=128, the same weight rows are reloaded independently
for every token, making projection the clear target.  The selector is only
2.168 ms and was not changed.

The target therefore passed the first decision gate: F32 projection was well
above 200 ms and represented 5.87% of total GPU time.  Top-k/select was not
selected as the optimization family.

## 6. Candidate architecture

`vk_matvec_f32_rows4.comp` keeps the exact F32 arithmetic and row-major model
bytes while making four token rows share one output-column weight tile:

```text
one workgroup = one output column + four token rows
local_size_x = 128 (four Wave32 subgroups)
load 32 vec4 weight words once into shared memory
barrier
each subgroup computes one token-row dot
subgroup reduction and F32 store
```

The shader uses a 512-byte logical weight tile (`shared vec4[32]`); RADV
allocates 1,024 bytes of LDS including alignment/compiler allocation.  The
dispatch is `(N, ceil(M/4), 1)`.  The normal scalar kernel remains the tail/
fallback for unsupported dimensions and for explicit `...ROUTER_F32_BATCH=0`.

No FP16/BF16 conversion, approximate routing, prepack, persistent cache, or
GGUF/artifact change was used.  A separate prepacked ceiling was unnecessary:
the existing row-major layout is directly consumed by the rows4 shader.

## 7. Exact-shape hot-kernel microbench gate

The following five clean interleaved pairs were measured at the exact real
`M=128,K=2560,N=512` projection.  These are aggregate GPU leaf timings from
the unpromoted candidate and its production control; the model graph and all
other kernels were identical.

### N=128 (48 router calls)

| Metric | Control mean (p50) | Candidate mean (p50) | Candidate/control |
|---|---:|---:|---:|
| projection GPU ms | 280.715 (280.622) | 83.731 (83.705) | 3.354x |
| router total GPU ms | 282.892 (282.799) | 85.909 (85.884) | 3.293x |
| selector GPU ms | 2.170 (2.170) | 2.171 (2.171) | 0.999x |

The candidate is far above the 1.10x hard stop and above the strong 1.30x
criterion.

### N=512 (four physical M=128 batches)

| Metric | Control mean (p50) | Candidate mean (p50) | Candidate/control |
|---|---:|---:|---:|
| final projection GPU ms | 279.839 (279.703) | 83.339 (83.369) | 3.358x |
| final router total GPU ms | 282.011 (281.875) | 85.513 (85.543) | 3.298x |
| final selector GPU ms | 2.166 (2.166) | 2.167 (2.167) | 1.000x |

Per-batch router projection remained approximately 83.3–83.5 ms in all four
candidate batches; the changing expert distribution does not affect this
dense router projection geometry.

Artifacts: [N=128 A/B](artifacts/qwen-router-20260908/ab), [N=512 A/B](artifacts/qwen-router-20260908/ab-n512).

## 8. Final RADV/ACO authority

The final candidate capture is
[vk_matvec_f32_rows4 stats](artifacts/qwen-router-20260908/isa-candidate/vk_matvec_f32_rows4_spv_0000000000000000_exec0.stats.txt)
and [assembly](artifacts/qwen-router-20260908/isa-candidate/vk_matvec_f32_rows4_spv_0000000000000000_exec0.Assembly.txt).

| Resource | Old F32 | Rows4 F32 |
|---|---:|---:|
| Wave | Wave32 | Wave32 |
| SGPR | 108 | 108 |
| VGPR | 64 | 64 |
| LDS | 0 B | 1,024 B allocated |
| scratch/spills | 0 / 0 | 0 / 0 |
| subgroups/SIMD | 16 | 16 |
| instructions | 107 | 127 |
| code size | 580 B | 656 B |
| VMEM | 5 | 5 |
| VALU | 46 | 52 |
| SALU | 26 | 28 |
| VOPD | 2 | 2 |
| estimated inverse throughput | 415 cycles | 301 cycles |

The assembly contains `global_load_b128`, `ds_store_b128`, a barrier,
`ds_load_b64`, and `v_fmac_f32_e32` instructions.  It is an F32 batch kernel,
not a WMMA path; no `v_wmma_*` instruction is expected or claimed.  The old
shader capture is
[vk_matvec_f32 stats](artifacts/qwen-router-20260908/isa-candidate/vk_matvec_f32_spv_0000000000000000_exec0.stats.txt).

## 9. Numerical and semantic gate

The N=128 witness dump compared 65,536 router logits, 1,280 selected IDs, and
1,280 routing weights:

```text
logits:   max_abs=0, RMS=0, nonfinite=0
weights:  max_abs=0, RMS=0, nonfinite=0
selected: neq=0
```

For N=512, all four physical batches were dumped and compared.  Each batch
had 65,536 logits and 1,280 slots with `max_abs=0`, `RMS=0`, no nonfinite
values, and `selected neq=0`.

The final N=512 logits JSON contained 248,320 finite values and was
bit-identical between control and candidate (`max_abs=0`, `RMS=0`, `neq=0`).
Both selected argmax token 248046 and stopped with the same greedy EOG token.
The final N=128 logits JSON was independently rerun after promotion and was
also bit-identical over 248,320 finite values (`max_abs=0`, `RMS=0`, `neq=0`),
with argmax 248046 and the same EOG.  The JSONs are
[N=128 control](artifacts/qwen-router-20260908/n128-control.logits.json),
[N=128 default](artifacts/qwen-router-20260908/n128-default.logits.json),
[N=512 control](artifacts/qwen-router-20260908/n512-control-flat.logits.json),
and [N=512 default](artifacts/qwen-router-20260908/n512-candidate-flat.logits.json).
All other witness files are under [the router artifact directory](artifacts/qwen-router-20260908).

## 10. Five-pair full-model A/B

### N=128

| Metric | Control mean | Candidate mean | Incremental change |
|---|---:|---:|---:|
| prefill throughput | 25.258 tok/s | 26.202 tok/s | **+3.737%** |
| total GPU | 4,774.536 ms | 4,578.795 ms | **-4.100%** |
| router total | 282.892 ms | 85.909 ms | -69.632% |
| router projection | 280.715 ms | 83.731 ms | -70.172% |

Control/candidate standard deviations for total GPU were 2.293/3.461 ms;
throughput SDs were 0.0487/0.0804 tok/s.  All ten runs completed with rc=0.

### N=512

| Metric | Control mean | Candidate mean | Incremental change |
|---|---:|---:|---:|
| prefill throughput | 24.148 tok/s | 25.080 tok/s | **+3.860%** |
| final total GPU | 5,617.663 ms | 5,418.738 ms | **-3.541%** |
| final router total | 282.011 ms | 85.513 ms | -69.678% |
| final router projection | 279.839 ms | 83.339 ms | -70.219% |

Total-GPU SDs were 7.133/7.787 ms; throughput SDs were 0.0130/0.0381
tok/s.  The four physical batches completed in every run.  The post-promotion
default smoke measured 25.03 tok/s and final cumulative GPU 5,427.252 ms,
with the production-default activation message present.

## 11. Fault and execution validity

All five N=128 control/candidate and five N=512 control/candidate authority
runs returned rc=0, completed the requested workload, and reported the Vulkan
GPU-only executor.  Before/after dmesg snapshots for every pair contain no
GPUVM fault, ring timeout, GPU reset, DEVICE_LOST, or submission ENOMEM.  No
NaN/nonfinite router or final-logit values were observed.

## 12. Promotion decision

**PROMOTED.**  This is a same-F32 execution/layout optimization with:

- exact router logits, IDs, weights, final logits, and greedy trajectory;
- no model-artifact change, repack, or persistent memory cost;
- 3.35x exact-shape projection speedup;
- reproducible positive N=128 and N=512 full-model gains;
- no decode change or GPU fault.

`qwen_vk_router_f32_batch_enabled()` now defaults to true for the supported
512-expert/2560-input prefill contract and selects the rows4 shader when
`n_tokens >= 4`.  `DS4_QWEN_EXPERIMENTAL_ROUTER_F32_BATCH=0` selects the old
one-row path for rollback/debug.  M=1/decode and unsupported geometries remain
on the existing production kernel.

The measured incremental gain over the current pre-router production stack is
4.10% total GPU / 3.74% N=128 throughput and 3.54% total GPU / 3.86% N=512
throughput.  These are incremental router gains with all previous ssm_out,
QSA, IQ3, IQ2, IQ4, and shared-expert wins held fixed.

## Exactly one next recommendation

**Start a fresh GDN recurrence leaf decomposition and target the largest
recurrence subcomponent; do not reopen router work or any rejected Q5 path.**
