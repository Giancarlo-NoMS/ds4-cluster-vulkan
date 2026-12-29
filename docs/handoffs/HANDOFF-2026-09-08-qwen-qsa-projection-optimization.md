# HANDOFF — Qwen QSA batched projection optimization

Date: 2026-09-08  
Scope: single-node Qwen Vulkan prefill, physical batch `M=128` unless stated.

## Executive result

The previously validated QSA graph rewrite is now the normal aligned Qwen
prefill path. The token-wise implementation remains the automatic fallback.
The production gate is unchanged: non-hybrid cache, `16 <= M <= 128`, and
`M % 16 == 0`. Decode (`M=1`), hybrid cache, and awkward tails remain
token-wise.

The compact productionization matrix passed: all runs returned `rc=0`, logits
were exactly equal to the token-wise control, and no new GPU fault signature
appeared in before/after kernel-log snapshots. The existing batching authority
is therefore frozen for this campaign:

- `+2.9595%` incremental full-model prefill throughput over the ssm_out-WMMA
  control;
- `-17.662%` QSA GPU time in the prior authority profile;
- no decode change and exact promoted logits/selector behavior.

The remaining batched projection range was decomposed. `attn_q` is the only
projection large enough to justify a focused experiment: Q5_K x Q8_K,
`M=128, N=12288, K=2560`, `308.992 ms` (`5.327%` of total GPU). A
batch-specialized eight-row DP4 kernel preserved the exact Q5 arithmetic but
lost the exact-shape gate: mean p50 speedup was only `1.00217x` (`+0.217%`).
Per the hard rule, it was not integrated into the model and no candidate
model A/B was run.

Both sides of every measurement in this handoff keep:

```text
DS4_QWEN_EXPERIMENTAL_INT8_WMMA_GDN_SSM_OUT=1
QSA batching enabled (default; use DS4_QWEN_QSA_BATCHED=0 for control/fallback)
```

## 0. Productionization of QSA batching

`qwen_vulkan_qsa_batched_enabled()` now selects the aligned path by default.
`DS4_QWEN_QSA_BATCHED=0` is the explicit token-wise escape hatch; the legacy
`DS4_QWEN_EXPERIMENTAL_QSA_BATCHED=0` value is also honored for debugging.
No width gate was broadened and no hybrid-cache behavior was changed.

The regression matrix compared the default path with
`DS4_QWEN_QSA_BATCHED=0` (ssm_out WMMA stayed on in both cases):

| workload | batching behavior | parity | rc/fault result |
|---|---|---|---|
| `N=16` | one aligned batch | exact logits, argmax equal | `rc=0`, no delta |
| `N=32` | one aligned batch | exact | `rc=0`, no delta |
| `N=64` | one aligned batch | exact | `rc=0`, no delta |
| `N=128` | one aligned batch | exact | `rc=0`, no delta |
| `N=127` | token-wise awkward-width fallback | exact | `rc=0`, no delta |
| `N=240` | `128` batched + `112` fallback tail | exact | `rc=0`, no delta |
| `N=1040` | aligned `128` chunks, including the `1024` boundary | exact | `rc=0`, no delta |

The exact logits comparison used the dumped final logits for every pair:
`max_abs=0`, `RMS=0`, equal argmax, and zero nonfinite values. The default
logs explicitly report “batched prefill path active by default”; the `N=127`
and `N=240` logs confirm that unsupported widths are not forced through the
batched graph. Artifacts are under
`docs/handoffs/artifacts/qwen-qsa-projection-optimization-20260908/prod-matrix/`.

The final post-build `N=128` default/fallback pair (artifacts in
`docs/handoffs/artifacts/qwen-qsa-projection-optimization-20260908/final-regression-v2/`)
also returned `rc=0` with
`max_abs=0`, `RMS=0`, equal argmax (`8029`), and `nonfinite=0`.

## 1. Current QSA graph and causality

For one QSA layer, the batched frontend consumes the mixed hidden tensor
`batch_hc_mixed_gpu` (`M=128, K=2560`, F32). The graph is:

1. attention Q/gate projection: Q5_K weights, Q8_K activation staging,
   `N=12288`; split into Q and gate;
2. Q RMSNorm and Q RoPE;
3. attention K projection: Q6_K x F32, `N=512`, then K norm and RoPE;
4. attention V projection: Q6_K x F32, `N=512`, followed by BF16 V-cache
   conversion/write;
5. indexer Q and K projections: BF16 x F32, `N=512` and `N=128`, followed by
   norm/RoPE and raw/packed index-cache writes;
6. causal selector and indexed attention;
7. sigmoid/gate multiply and QSA output projection: Q5_K x Q8_K,
   `K=6144, N=2560`.

The production selector uses `vk_qwen_qsa_select`; the ordered attention
consumer is the BF16 indexed-attention shader family (`vk_qwen_attention_indexed`
and its exact online-softmax specialization). These are deliberately listed
as ordered consumers rather than treated as independent batched matmuls.

The causality classification is:

| class | operations | implementation status |
|---|---|---|
| A — fully batchable | Q/K/V and indexer frontend matmuls; Q split; RMSNorm; activation staging; per-row output projection; gate/sigmoid elementwise work | batched `X[M,K]`/`Y[M,N]` path |
| B — batchable with position metadata | RoPE, K/V cache writes, raw index cache writes, token-to-cache offsets | batched kernels carry position/cache offsets |
| C — prefix-dependent | selected-block construction, selector visibility, indexed attention over the causal prefix | remains ordered and uses the causal prefix/cache state |
| D — strictly sequential state effects | the token-order portions of selector/attention and cache state advancement | not rewritten into an unconstrained GEMM |

Thus batching removes repeated projection/normalization dispatches without
changing selected IDs or attention visibility. It does not claim that the
whole QSA attention algorithm is independent across tokens.

Per layer at `M=128`, the host profile records 11 frontend projection/cache
dispatches (12 layers = 132 dispatches, 108 barriers), six indexer dispatches
(72/72), and three output dispatches (36/36). The ordered attention portion
uses 6144 dispatches and 6144 barriers across 12 layers. The host counters are
diagnostic; GPU milliseconds below are the performance authority.

## 2. Low-perturbation GPU decomposition

The fine profile is `fine-n128-v2.log` with total Qwen GPU-stage time
`5800.930 ms`. QSA totals `757.952 ms` (`13.065%` of total). Values below are
GPU timestamps, not host enqueue time.

### Projection (`426.063 ms`, `7.345%` total, `56.212%` QSA)

| component | contract / shape | current Vulkan kernel | calls/layer | GPU ms | % total | % QSA | aggregate dispatch/barrier |
|---|---|---|---:|---:|---:|---:|---:|
| `attn_q` | Q5_K x Q8_K, `M=128,N=12288,K=2560`; Q8 quant + packed rows4 DP4 | `q8_k_quantize` + `vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w` | 12 | 308.992 | 5.327% | 40.767% | 24 / 24 |
| Q/gate split | F32 row split | `vk_qwen_split_q_gate` | 12 | 1.297 | 0.022% | 0.171% | 12 / 12 |
| Q RMSNorm | F32 per head | `vk_rms_norm` | 12 | 0.950 | 0.016% | 0.125% | 12 / 12 |
| Q RoPE | F32, position-indexed | `vk_qwen_rope_multi` | 12 | 0.650 | 0.011% | 0.086% | 12 / 12 |
| `attn_k` | Q6_K x F32, `M=128,N=512,K=2560` | `ds4_gpu_matmul_q6_k_notiled_tensor` / Q6 rows4 | 12 | 56.965 | 0.982% | 7.516% | 12 / 0 |
| K RMSNorm | F32 per head | `vk_rms_norm` | 12 | 0.114 | 0.002% | 0.015% | 12 / 12 |
| K RoPE | F32, position-indexed | `vk_qwen_rope_multi` | 12 | 0.060 | 0.001% | 0.008% | 12 / 12 |
| `attn_v` | Q6_K x F32, `M=128,N=512,K=2560` | `ds4_gpu_matmul_q6_k_notiled_tensor` / Q6 rows4 | 12 | 56.945 | 0.982% | 7.513% | 12 / 0 |
| K cache write | BF16 cache conversion/write | `ds4_gpu_qwen_f32_to_packed_rows` | 12 | 0.039 | 0.001% | 0.005% | 12 / 12 |
| V cache write | BF16 cache conversion/write | `ds4_gpu_qwen_f32_to_packed_rows` | 12 | 0.046 | 0.001% | 0.006% | 12 / 12 |

The `attn_q` marker intentionally encloses both the Q8_K activation quantizer
and the Q5 matvec; they are one projection-family target for this campaign.
The small difference between the component sum and the aggregate is timestamp
rounding (`426.058` vs `426.063 ms`).

### Indexer (`36.959 ms`, `0.637%` total)

| component | contract / shape | current Vulkan kernel | calls/layer | GPU ms | % total | % QSA | aggregate dispatch/barrier |
|---|---|---|---:|---:|---:|---:|---:|
| indexer Q projection | BF16 x F32, `M=128,N=512,K=2560` | `vk_matvec_bf16` | 12 | 34.424 | 0.593% | 4.542% | 12 / 12 |
| indexer K projection | BF16 x F32, `M=128,N=128,K=2560` | `vk_matvec_bf16` | 12 | 2.259 | 0.039% | 0.298% | 12 / 12 |
| raw index copy | F32 copy | `ds4_gpu_tensor_copy_device` | 12 | 0.019 | 0.000% | 0.003% | no counted dispatch |
| indexer Q norm | F32 | `vk_rms_norm` | 12 | 0.077 | 0.001% | 0.010% | 12 / 12 |
| indexer K norm | F32 | `vk_rms_norm` | 12 | 0.056 | 0.001% | 0.007% | 12 / 12 |
| indexer Q RoPE | position-indexed | `vk_qwen_rope_multi` | 12 | 0.039 | 0.001% | 0.005% | 12 / 12 |
| indexer K RoPE | position-indexed | `vk_qwen_rope_multi` | 12 | 0.039 | 0.001% | 0.005% | 12 / 12 |
| index cache write | packed/cache write | `ds4_gpu_qwen_f32_to_packed_rows` | 12 | 0.021 | 0.000% | 0.003% | no counted dispatch |
| raw index cache write | F32 cache write | `ds4_gpu_tensor_copy_device` | 12 | 0.020 | 0.000% | 0.003% | no counted dispatch |

### Output (`149.206 ms`, `2.572%` total)

| component | contract / shape | current Vulkan kernel | calls/layer | GPU ms | % total | % QSA | aggregate dispatch/barrier |
|---|---|---|---:|---:|---:|---:|---:|
| sigmoid/gate multiply | F32 elementwise | `vk_qwen_sigmoid_mul` | 12 | 0.947 | 0.016% | 0.125% | 12 / 12 |
| `attn_output` projection | Q5_K x Q8_K, `M=128,N=2560,K=6144` | `q8_k_quantize` + `vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w` | 12 | 148.257 | 2.556% | 19.560% | 24 / 24 |

No material separate GPU range was found for output packing/glue; the
aggregate differs from the two named components only by timestamp rounding
(`149.204` vs `149.206 ms`).

## 3. Attention-regression check

Three clean fallback/batched profiles were rerun with ssm_out WMMA fixed on.
The indexed-attention increase is reproducible:

| path | attention GPU ms (mean ± sd) | total GPU ms (mean ± sd) |
|---|---:|---:|
| token-wise QSA | `135.904 ± 0.044` | `5966.763` |
| batched QSA | `146.219 ± 0.564` | `5804.554` |

This is `+7.59%` for the attention range, while total GPU is still `-2.72%`.
The result is not a single warm/cold outlier. The profile does not isolate a
trivial barrier-only fix: the batched path changes cache/layout production and
ordered selector/attention scheduling. Attention was therefore not redesigned
in this projection campaign; the reproducible increase is documented as a
remaining scheduling/cache interaction. Artifacts are in
`artifacts/.../attention-regression/`.

## 4. Target ranking and selection

| target | GPU ms | % total | regularity / risk | decision |
|---|---:|---:|---|---|
| `attn_q` Q5_K x Q8_K | 308.992 | 5.327% | regular `M=128`; exact Q5 semantics; prior Q5-WMMA architecture closed | select |
| `attn_output` Q5_K x Q8_K | 148.257 | 2.556% | regular, but below preferred 4% target | second |
| `attn_k` Q6_K x F32 | 56.965 | 0.982% | activation-contract change would be required for Q8/WMMA | do not select |
| `attn_v` Q6_K x F32 | 56.945 | 0.982% | same risk as K | do not select |
| indexer Q BF16 x F32 | 34.424 | 0.593% | too small for a dedicated first campaign | do not select |

`attn_q` is the only target above approximately 5% of total GPU and is
therefore the single selected projection family. No Q5 WMMA retry was made.

## 5. Production Q5 contract and candidate architecture

The production shader is
`vulkan/shaders/vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w.comp`, Wave32,
rows4, using `dotPacked4x8EXT`.

The exact contract is:

- each Q5_K block covers 256 weights and stores FP16 `d`/`dmin`, 12 packed
  scale/min bytes, eight packed `qh` words, and 32 packed `qs` words;
- eight groups of 32 values reconstruct an unsigned Q5 value as four low bits
  from `qs` plus one high bit from `qh` (`0..31`);
- each Q8_K activation block supplies an F32 `d` and signed int8 activation
  bytes staged as packed dwords in LDS; the production shader does not use the
  optional `bsums` array because it computes the signed byte sum directly;
- scale/min unpacking follows the Q5_K 12-byte bit layout exactly; for each
  group the integer DP4 produces `weighted = sum(q5 * q8)` and the signed
  activation sum is `xsum = sum(q8)`;
- per group/block correction is exactly
  `(d_q5 * scale * weighted - dmin_q5 * min * xsum) * d_q8`, where the Q5
  half values are converted to F32 at this same epilogue point;
- group partials reduce with an 8-lane clustered subgroup add, then the
  sublane-zero accumulator emits F32 in token-major output layout.

The candidate
`vulkan/shaders/vk_matvec_q5_k_q8_k_dp4_rows8_packed_act_q5w.comp` kept that
contract byte-for-byte in the arithmetic. It used two Wave32 subgroups
(local size 64), eight output rows per workgroup, and staged one Q8 packed
block for eight rows rather than four. It did not materialize FP16 weights or
activations and did not change Q5 scale/min semantics. It was exposed only to
the dedicated benchmark through the additional
`DS4_QWEN_QSA_ATTN_Q_ROWS8_BENCH_ONLY=1` guard; no model execution can select
it through the experimental variable alone.

## 6. Exact-shape microbench gate

The benchmark uses the real `attn_q` shape (`K=2560, N=12288, M=128`), actual
packed Q5/Q8 layouts, identical warmup and dispatch overhead, and five clean
process repetitions per side. Full logs and before/after dmesg snapshots are
under `artifacts/.../microbench-v2/`.

| path | p50 mean (ms) | p95 mean (ms) | min mean (ms) | exact result |
|---|---:|---:|---:|---|
| production rows4 | 26.324615 | 26.699274 | 25.886324 | `max_abs=0`, `RMS=0`, `nonfinite=0` |
| candidate rows8 | 26.267614 | 26.626359 | 25.805803 | `max_abs=0`, `RMS=0`, `nonfinite=0` |

The candidate/control p50 ratio is `26.324615 / 26.267614 = 1.00217x`
(`+0.217%`). Every one of the ten process runs returned `rc=0` and
`status=PASS`; dmesg before/after comparison found no new GPUVM fault, page
fault, ring timeout, reset, device-loss, or submission-ENOMEM signature.

The hard gate is `>1.10x`. This candidate is below it, so it is rejected
before model integration. There is no valid candidate full-model A/B, no
candidate QSA-stage profile, and no reason to create a resident cache for it.

## 7. ACO/ISA and resources

The current production rows4 Q5 DP4 authority is the captured ACO artifact
`docs/handoffs/artifacts/hc-q8-rows2-aco/`:

| resource | production rows4 value |
|---|---:|
| wave | Wave32, subgroup size 32 |
| SGPR / VGPR | 108 / 64 |
| LDS | 1024 B |
| scratch / spill | 0 / 0 |
| code / instructions | 2140 B / 379 |
| VMEM / SMEM | 19 / 1 |
| VALU / SALU / VOPD | 239 / 37 / 4 |

Its final assembly contains `v_dot4_i32_iu8` and LDS loads/stores, as expected
for the production integer-DP4 path. It is not WMMA and has no
`v_wmma_*` instruction. The rows8 candidate compiled and ran in the exact
microbench, but the hard stop occurred before an authority model pipeline
capture; therefore no candidate ACO/resource numbers are used to justify
promotion.

## 8. Model integration and A/B status

Only the QSA batching rewrite was integrated and promoted. The rejected rows8
projection was not integrated, so the required projection-candidate sequence
(selected projection, all layers, final logits, greedy continuation, GPU A/B,
five interleaved pairs) is intentionally **N/A** under the hard-stop rule.

The current winner authority remains the prior five-pair interleaved result
with ssm_out WMMA on:

| path | mean prefill ms | mean GPU ms | throughput |
|---|---:|---:|---:|
| token-wise QSA control | 6143.696 | 5960.853 | baseline for this campaign |
| batched QSA winner | 5967.102 | 5802.863 | `+2.9595%` tok/s, `-2.8744%` prefill ms |

The batched winner preserved exact logits (`max_abs=0`, `RMS=0`, no
nonfinite), equal argmax and greedy continuation in the prior authority run.
The new productionization matrix above confirms that the same path is now the
default without changing this contract.

## 9. Memory and load-time cost

QSA batching adds no persistent quantized-weight cache and no repack. The
benchmark-only rows8 fixture allocated approximately 21,626,880 B of
synthetic Q5 weights, 373,760 B of Q8 activation and 6,291,456 B of output;
these allocations are released with the microbench and are not resident model
memory. The promoted QSA workspace remains the existing approximately
18.875 MiB scratch allocation. There is no new production load-time cost from
the rejected projection candidate.

## 10. Promotion/rejection decision

- **QSA batching:** promote/freeze as the default aligned Qwen prefill path;
  retain `DS4_QWEN_QSA_BATCHED=0` as the explicit fallback.
- **QSA projection rows8 candidate:** reject. It is numerically exact but only
  `1.00217x` at the exact real shape, below the `1.10x` gate. It must not be
  integrated or enabled by default.

The cumulative gain estimate from the already-authoritative ssm_out-WMMA and
QSA-batching wins is approximately
`(1.04595 * 1.029595 - 1) = +7.6905%` versus the original non-WMMA,
non-batched production baseline. This is a compounded estimate, not a new
single-run authority measurement.

## 11. Exactly one next recommendation

Prioritize a separate QSA attention/scheduling investigation of the measured
`+7.59%` batched indexed-attention cost (cache layout and ordered
selector/barrier placement); do not retry this Q5 rows8 or the rejected Q5
WMMA architecture in the next projection step.
