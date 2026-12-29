# HANDOFF-2026-09-10 — Qwen M=1 post-QSA differential rerank

Status: diagnostic campaign complete. No model-path production change was made.

The QSA tiled compact-K/V path remains the production default. Prefill remains
frozen. This handoff supersedes the pre-QSA differential ranking; old llama
perf-logger family timings are retained only as directional history.

## 1. Executive result

The fresh fixed-token authority is:

| context | ds4 ms/token | ds4 tok/s | llama.cpp ms/token | llama.cpp tok/s | ds4/llama | excess |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 73.964 | 13.52 | 55.235 | 18.105 | 74.68% | 18.730 ms |
| 512 | 74.906 | 13.35 | 56.078 | 17.832 | 74.86% | 18.829 ms |
| 2048 | 78.864 | 12.68 | 57.561 | 17.373 | 72.99% | 21.303 ms |
| 8192 | 79.554 | 12.57 | 62.589 | 15.977 | 78.67% | 16.966 ms |

The broad gap is still present at short context, but is smaller than the old
post-QSA estimate at the primary frontier: about 21.3 ms/token at ctx2048.
The isolated ctx8192 run completed after the earlier memory-pressure incident;
it is valid and is not mixed with the incomplete first attempt.

No individual operator has a clean, apples-to-apples measured excess of at
least 3 ms/token in this campaign. IQ2 is at native parity. Real-GGUF IQ4
retains a directional ~2.24 ms/token opportunity, but its native side is host
graph timing and uses a synthetic activation, so it is not strong enough to
authorize another IQ4 kernel campaign. QSA is now ~13.1 ms/token in the fresh
ds4 coarse profile, but a dense llama comparison remains a different contract.

The next campaign is therefore exactly one structural campaign:

> **Qwen M=1 GDN/HC fusion and materialization differential.**
> First obtain clean native minimal-graph timings for llama's fused GDN/HC
> islands against ds4's separate stages; then choose the smallest measured
> stage island. Do not implement a kernel before that truth table exists.

This is a graph/fusion target, not permission to combine GDN and HC changes in
one production A/B.

## 2. Authority, methodology, and validity

The fixed-token authority used `ds4-bench` with token ID 54767, completed
prefill, 32 generated iterations, first generated iteration excluded, and 31
steady iterations. Sampling was bypassed while KV/recurrent state advanced.
The llama helper used the same injected token ID and synchronized each steady
iteration. The llama ctx512 helper reports `prompt_tokens=516` rather than the
ds4 512-token prefix; this tokenizer/BOS mismatch is documented and is the only
unavoidable context-frontier mismatch in that row.

The normal-generation runs are supplementary only: one clean deterministic ds4
run was collected at each of 128/512/2048. They were not used to replace the
fixed-token cross-runtime table.

An attempted concurrent ctx8192/helper run caused global memory pressure and an
OOM kill while both large processes were resident. It was not treated as GPU
performance evidence. The final isolated ds4 and llama ctx8192 runs completed
with rc=0; their before/after kernel-log snapshots contain no GPUVM fault, ring
timeout, GPU reset, or `VK_ERROR_DEVICE_LOST`.

Artifacts and raw logs are in:

`docs/handoffs/artifacts/qwen-post-qsa-differential-rerank-20260910/`

The diagnostic helper sources used in this campaign are `tools/qwen_native_mul_mat_id_truth.cpp`
and the existing `tests/test_qwen_vk_microbench.c`; neither was wired into the
normal model selector.

## 3. Fresh normal-generation ds4 result

These are one-run supplementary measurements, not the fixed-token authority:

| context | ds4 tok/s | ds4 ms/token |
|---:|---:|---:|
| 128 | 10.26 | 97.47 |
| 512 | 10.29 | 97.18 |
| 2048 | 12.15 | 82.30 |

The normal path includes its ordinary greedy/sampling boundary and therefore is
not compared directly with the fixed-token table.

## 4. Fresh ds4 GPU decomposition

The profile used coarse Vulkan timestamps and aggregate stage markers. It is
low-perturbation target discovery, not whole-token throughput authority. The
closed marker sum is intentionally not treated as additive wall time: HC,
shared-expert, residual, and other stages are not all represented, and one
control marker (`control_gate`) is nested inside the outer control marker.

The following table uses only the non-nested outer markers and groups related
stages. Percentages use the latest fixed-token wall authority for that context.

### ctx128

| family | aggregate GPU ms/token | share of fixed wall |
|---|---:|---:|
| GDN: QKV + control + convolution + recurrence + ssm_out | 22.334 | 30.2% |
| routed MoE: IQ4 down + IQ2 gate + IQ2 up + router | 18.520 | 25.0% |
| QSA: projection + indexer + select + tiled consumer + output | 6.684 | 9.0% |
| remaining/uncovered (HC, shared, residual, other, timing boundaries) | not closed | not additive |

Largest individual fresh leaves were IQ4 down 8.446 ms, GDN QKV 7.314 ms,
GDN ssm_out 6.608 ms, QSA projection 4.192 ms, IQ2 gate 4.177 ms, and GDN
control 4.020 ms. The coarse closed marker total was 47.958 ms against a
profiled wall of about 76.32 ms; the difference is coverage, not a CPU claim.

### ctx2048

| family | aggregate GPU ms/token | share of fixed wall |
|---|---:|---:|
| GDN: QKV + control + convolution + recurrence + ssm_out | 22.518 | 28.6% |
| routed MoE: IQ4 down + IQ2 gate + IQ2 up + router | 18.508 | 23.5% |
| QSA: projection + gather/indexer + select + tiled consumer + output | 13.059 | 16.6% |
| remaining/uncovered (HC, shared, residual, other, timing boundaries) | not closed | not additive |

The major leaves were IQ4 down 8.441 ms, GDN QKV 7.352 ms, GDN ssm_out
6.623 ms, QSA tiled attention 6.542 ms, QSA projection 4.213 ms, IQ2 gate
4.178 ms, and GDN control 4.115 ms. The coarse closed marker total was
54.504 ms against a profiled wall of about 93.24 ms; again this is partial
timestamp coverage, not a residual CPU measurement.

The current ds4 dispatch/barrier counts are approximately 2337/1965 at ctx128
and 2385/2013 at ctx2048, one primary command buffer, one submission, and one
completion wait in the normal executor.

## 5. Wall/GPU/host reconciliation

The fresh profile runs are visibly perturbed (about 76.32 ms and 93.24 ms wall)
and are not authority throughput runs. The fixed-token authority is the
non-profiled wall: 73.964 ms at ctx128 and 78.864 ms at ctx2048.

The previous low-overhead executor measurements remain the best host bounds:

| category | measured bound |
|---|---:|
| command recording | ~1.72 ms/token |
| dynamic PLE preparation | ~1.18 ms/token average |
| `vkQueueSubmit` CPU cost | ~0.03 ms/token |
| queue wait | approximately GPU completion, not CPU overhead |

The old local llama Vulkan counter run had about 3956 dispatches, 42 submits,
42 command buffers, and roughly 2703 synchronization calls at ctx128; it had
the same dispatch count, 42 submits, and roughly 2748 synchronization calls at
ctx2048. A standalone GFX1103 no-op/barrier probe measured approximately
0.49 us/dispatch without a barrier, 1.51 us/dispatch with a barrier, and about
1 us for an isolated barrier. Even a pessimistic ~2 ms device-side barrier
budget cannot account for an 18--21 ms cross-runtime gap. Raw command count is
therefore not the next target.

## 6. Mathematical multiplicity and extra-work audit

The existing trace agrees across ds4 and llama at the model-graph level:

| operation | expected/observed per token |
|---|---:|
| full-attention/QSA layers | 12 |
| GDN layers | 36 |
| routed layers/router executions | 48/48 |
| selected experts per routed layer | 10 |
| IQ2 gate/up projection calls | 47 pairs = 94 |
| IQ3 projection calls | 1 pair = 2 |
| IQ4 down projections | 48 |
| shared-expert branch | 48 |
| final logits | 1 |

No duplicate expert application, extra branch, or accidental multiplicity was
found. The remaining structural concern is not “ds4 computes the model twice”;
it is how many stage boundaries and materialized intermediates are used.

## 7. Native llama structural map

Clean native M=1 IQ2 truth is already closed: ds4 body is about 0.0872 ms per
projection versus llama about 0.0930 ms. It is not a candidate.

For GDN, local llama source inspection shows a real M=1 fused path. In
`src/models/delta-net-base.cpp`, the one-token builder adds a fused
`GATED_DELTA_NET`/attention-recurrent node. In `llama-context.cpp`, the runtime
enables `fused_gdn_ar` and `fused_gdn_ch`. The Vulkan backend registers native
`gated_delta_net_f32_d16/d32/d64/d128` pipelines and dispatches the fused state
operation with q/k/v/g/beta/state/destination resources in one backend island.

For HC, `deepseek4.cpp` builds fused pre/combine/post nodes and
`llama-context.cpp` resolves those fused HC capabilities. The local Metal Qwen
oracle also has a specialized `dsv4_hc_split_sinkhorn` kernel with a fused
vectorized Sinkhorn path. This is structural evidence, not throughput evidence.

The ds4 source/profile boundary currently exposes separate GDN input
quantization, QKV, control/alpha/beta, convolution, coefficient, recurrence,
and ssm_out markers; HC mix/combine and FFN boundaries are also separate. No
clean native minimal GDN/HC timing was available in this campaign, so the
structural evidence has not yet been converted into milliseconds.

## 8. Real-GGUF IQ4 validity check

The real-byte check extracted `blk.0.ffn_down_exps.weight` from the loaded
split GGUF. The tensor is 512 experts × 2560 output columns × 20 IQ4 blocks per
row, with 18 bytes/block. The authority slice contains all 512 experts for the
10 real selected IDs `[341,247,412,230,232,76,253,352,210,235]`; its SHA-256 is
`f0ef976d4ae8f3d4c4fbb5f5592423c46a40d2228cbfa300b605f25735d9656a`.

The activation fixture is synthetic F32 of the exact logical shape. Real GGUF
weight bytes and real selected IDs are used; a real routed intermediate
activation capture was not available. Native llama uses the actual M=1 selector
`mul_mat_vec_id_iq4_nl_f32`; ds4 uses the production IQ4_NL × Q8_0 rows4 path.

| path | p50 | p95 | timing boundary |
|---|---:|---:|---|
| ds4 complete F32→Q8_0→IQ4 output | 0.181585 ms | 0.182787 ms | Vulkan GPU timestamp |
| ds4 body | 0.180022 ms | 0.182106 ms | Vulkan GPU timestamp |
| llama native IQ4 | 0.135000 ms | 0.372000 ms | host `ggml_backend_graph_compute` |

The native run used 10 warmups/101 samples with the logger disabled. It had
real external weights/IDs, synthetic activation, and no nonfinite output. The
complete p50 directional ratio is 1.345x and projects
`(0.181585-0.135000)*48 = 2.236 ms/token`; body-only projection is 2.161
ms/token. Because the boundaries and activation provenance differ, this is a
medium-confidence directional opportunity, not a production gate. No new IQ4
shader was written.

## 9. QSA residual analysis

The compact selected-list counts remain approximately 129 at ctx128, 513 at
ctx512, 2049 at ctx2048, and the cap 2051 at ctx8192. Thus ctx2048 is nearly a
dense selected list. The fresh ds4 QSA group at ctx2048 is:

| component | GPU ms/token |
|---|---:|
| QSA projection | 4.213 |
| gather/indexer | 0.595 |
| select | 0.411 |
| tiled consumer | 6.542 |
| QSA output | 1.298 |
| total coarse QSA group | 13.059 |

At ctx128 the analogous group is 6.684 ms. The current tiled consumer is an
exact production path and remains frozen. A direct comparison with llama's
dense FlashAttention was not performed here because it differs in cache
representation and execution contract. Therefore QSA is not promoted as the
next target merely from its absolute ds4 time; a new QSA campaign would need a
fair selected≈dense comparison showing at least 3--4 ms recoverable.

## 10. Clean cross-runtime truth table

This table deliberately excludes old perturbative perf-logger values from the
authority columns.

| family/contract | ds4 current | llama clean/native | ratio or status | projected excess | boundary confidence | Q4_K_XL portability |
|---|---:|---:|---|---:|---|---|
| IQ2_XS M=1 projection | ~0.0872 ms body | ~0.0930 ms | ds4 slightly faster | none | high native parity | low/medium |
| IQ4_NL M=1 down | 0.181585 ms complete | 0.135000 ms p50 | 1.345x | ~2.236 ms/token | medium: host-vs-GPU and synthetic activation | low |
| GDN QKV | 7.352 ms fresh ds4 | unresolved native fused boundary | not comparable yet | unresolved | low | high |
| GDN ssm_out | 6.623 ms fresh ds4 | unresolved native boundary | not comparable yet | unresolved | low | medium/high |
| GDN control | 4.115 ms fresh ds4 | unresolved native fused boundary | not comparable yet | unresolved | low | high |
| GDN recurrence | 2.905 ms fresh ds4 | likely inside fused GDN-AR | unresolved | unresolved | low | high |
| HC attention/FFN | not closed in fresh profile; old directional ~11.5 | fused support present, time unresolved | not comparable yet | unresolved | low | high |
| shared expert | old directional ~4.4 | unresolved | not comparable yet | unresolved | low | high/medium |
| QSA selected attention group | 13.059 coarse group | dense path is different contract | not comparable | unresolved | low/medium | high if shape retained |
| logits | old directional ~3.4 | not measured cleanly | unresolved | unresolved | low | high |

The old logger estimate of a ~6.3 ms routed quantized excess is corrected:
clean IQ2 removes it, while real-GGUF IQ4 supports only ~2.24 ms directionally.

## 11. Structural-versus-kernel classification

* IQ2: same operator, no ds4 kernel disadvantage in clean M=1 authority.
* IQ4: possible same-operator vector-kernel difference, but timing boundary
  and activation provenance prevent a production decision.
* GDN: likely fusion/materialization difference. Llama's M=1 path has a fused
  GDN-AR backend island; ds4 exposes separate projections, convolution,
  control, recurrence, and output stages. Exact overlap and arithmetic still
  require measurement.
* HC: likely fusion/materialization difference. Llama has fused HC pre/combine/
  post graph nodes and Metal has a specialized Sinkhorn kernel; ds4 has
  separate boundaries. Exact gain is unresolved.
* QSA: execution-engine difference was already addressed by the promoted tiled
  compact-K/V path; any remaining excess is not yet fair-comparison evidence.
* Dispatch/barrier count: not a sufficient explanation; the device ceiling is
  only a few milliseconds under pessimistic assumptions.
* Extra mathematical work: not found.

## 12. Remaining-gap accounting

At ctx2048 the current fixed-token gap is approximately 21.303 ms/token, with
the llama prompt-frontier caveat noted above. A defensible accounting is:

| bucket | status | amount |
|---|---|---:|
| validated same-contract routed excess | IQ2 none; IQ4 directional only | 0--2.24 ms |
| QSA residual | current ds4 cost known; fair llama excess unknown | unresolved |
| GDN/HC fusion/materialization | source evidence strong; native timing absent | unresolved, potentially dominant |
| host command construction/submit | measured small | ~1.7--2.9 ms bounds |
| raw dispatch/barrier front-end | standalone upper-bound | ~2 ms scale, not 20 ms |
| unexplained residual | after non-overlapping claims | roughly 15--21 ms |

The numbers are intentionally ranges: fresh GPU markers do not cover every
stage and nested markers cannot be summed as independent work. It would be
incorrect to assign the entire residual to CPU overhead or to IQ4.

## 13. Updated opportunity ranking

Sorted by currently supported absolute excess, not by ds4-local hotspot size:

| candidate | supported excess | evidence | Q4_K_XL portability | action |
|---|---:|---|---|---|
| GDN/HC fusion/materialization differential | not yet timed; structurally high-upside | native llama fused nodes + ds4 separate islands | high | next campaign |
| IQ4_NL exact parity | ~2.16--2.24 ms directional | real GGUF/IDs, synthetic activation, host-vs-GPU boundary | low | do not implement yet |
| QSA residual architecture | unknown; current group 13.059 ms | selected≈dense at ctx2048, but contracts differ | high | frozen pending fair ceiling |
| GDN individual projection | 4.1--7.4 ms ds4 leaves | no clean native counterpart yet | high | measure inside fusion campaign |
| HC | old directional ~11.5 total | no fresh leaf closure; fused llama/Metal structure | high | measure inside fusion campaign |
| shared expert | old directional ~4.4 | no clean native truth | medium/high | defer |
| logits | old directional ~3.4 | no clean native truth | high | defer |
| IQ2 | no excess | clean parity | low/medium | closed |

## 14. Production decision

No production selector or shader was changed in this campaign. QSA tiled
compact-K/V stays default. IQ2 stays closed. IQ4 is not promoted because its
real-GGUF result is below the preferred ≥3 ms target and still has a timing /
activation boundary mismatch. Prefill selectors are unchanged.

## 15. Exactly one next recommendation

Run **Qwen M=1 GDN/HC fusion + materialization differential**.

Diagnostic order:

1. Build clean minimal llama Vulkan graphs for the fused M=1 GDN-AR island and
   the fused HC pre/combine/post islands, without the perturbative perf logger.
2. Instrument the corresponding ds4 stage islands with coarse GPU timestamps,
   preserving shared activation preparation and avoiding nested double counts.
3. Compare complete stage boundaries and materialized bytes, then choose the
   single smallest island with at least 3 ms/token validated opportunity.

Do not combine a GDN and HC production rewrite, do not reopen IQ2/QSA branches,
and do not implement anything until that native truth table exists.
