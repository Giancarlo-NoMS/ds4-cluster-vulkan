# HANDOFF — 2026-09-10 — Qwen M=1 GDN/HC audit and minimal-graph truth

Status: audit complete. Only env-gated diagnostic timestamp markers were added.
No production selector, shader, graph, or numerics path was changed.

This handoff tests the GDN/HC hypothesis raised by
[HANDOFF-2026-09-10-qwen-post-qsa-differential-rerank.md](HANDOFF-2026-09-10-qwen-post-qsa-differential-rerank.md)
against direct measurement. **The hypothesis is not confirmed.** The GDN/HC
fusion/materialization campaign recommended there should be closed as NO-GO
and the re-opened evidence points elsewhere.

## 1. Executive result

1. A fresh ctx512 fixed-token decode profile with new HC/shared/logits/embed/
   PLE GPU stage markers closes **71.36 ms of the 74.91 ms authoritative
   decode wall (≈95 %)**. The ds4 decode is GPU-execution-bound; host
   recording and submit overhead are small. The previous coarse profile
   measured only 54.5 ms of GPU leaves because HC, shared expert, logits
   and PLE had no GPU timestamps at all.

2. At ctx512 the measured decode budget is:

   | family | GPU ms/token | share |
   |---|---:|---:|
   | GDN (QKV + control + conv + coeff + recurrence + ssm_out) | 22.43 | 31.4 % |
   | routed MoE (down/gate/up/router/quant/reduce) | 18.84 | 26.4 % |
   | HC (97 mixers + 96 combines + output mixer) | 12.19 | 17.1 % |
   | QSA (proj + indexer + select + attention + out) | 8.14 | 11.4 % |
   | shared expert | 5.90 | 8.3 % |
   | logits | 3.39 | 4.8 % |
   | PLE | 0.51 | 0.7 % |
   | embed | 0.004 | ~0 % |
   | **total closed** | **71.36** | **100 %** |

   GDN + HC together are 34.6 ms/token (48 %), so the original suspicion is
   quantitatively reasonable *as a budget share*. The question is whether the
   cross-engine differential is there — and it is not.

3. A new native llama.cpp minimal-graph truth table (201-sample p50, real
   quant contracts, same host `ggml_backend_graph_compute` boundary used by
   the previous campaign) shows ds4 is at **parity or faster** on every
   GDN/HC island except one:

   | island | ds4 GPU (in-graph) | llama native host p50 | raw ds4/llama |
   |---|---:|---:|---:|
   | GDN QKV Q5_K 2560×10240 | 0.2027 ms | 0.202 ms | 1.00× |
   | GDN gate Q5_K 2560×6144 | 0.1124 ms | 0.135 ms | 0.83× (ds4 faster) |
   | GDN `ssm_out` Q6_K 6144×2560 | 0.1845 ms | 0.153 ms | **1.21×** |
   | GDN recurrence island (ds4 prepass+decode+rms vs llama l2×2+fused GDN+gated rms) | 0.0804 ms | 0.124 ms | 0.65× (ds4 faster) |
   | HC full mixer Q8_0 (14 ops) | 0.1244 ms | 0.144 ms | 0.86× (ds4 faster) |

4. The structural premise of the previous handoff is wrong on the llama side:
   current llama.cpp `src/models/qwen4exp.cpp` contains **zero**
   `add_fused_node` calls. The fused `LLM_FUSED_OP_DSV4_HC_PRE/POST` nodes at
   `src/models/deepseek4.cpp:302/423` belong to DeepSeek-V4, not qwen4exp.
   qwen4exp HC is built from 14 plain ggml ops and the backend splits it into
   ~6 submissions per M=1 call. There is no fused HC island to catch up to.
   qwen4exp GDN *does* use the fused `GATED_DELTA_NET` op
   (`src/models/delta-net-base.cpp:373`), but ds4's 3-dispatch recurrence
   island (norm prepass + column-shard decode + RMS/gate) is measured faster
   than llama's 7-op island.

5. The one robust cross-engine GDN/HC deficit is the **Q6_K `ssm_out`
   kernel**: 1.13 ms/token raw, up to ≈2.7 ms/token if the llama host
   boundary (~0.04–0.05 ms) is subtracted. This is the same shape/quant
   contract on both sides.
   **Resolved (2026-09-10):** the ds4 Q6_K `ssm_out` now uses direct Q8_K
   activation reads with the q6 adjustment folded into the Q8_K bsum,
   bit-identical to the previous kernel (microbench 1.105× at [6144→2560],
   in-graph 6.64 → 6.00 ms/token).  See
   [HANDOFF-2026-09-10-qwen-q6-direct-act.md](HANDOFF-2026-09-10-qwen-q6-direct-act.md).

6. The audit did find real, locally recoverable inefficiencies inside ds4's
   GDN/HC that are **kernel-geometry problems, not fusion problems**:
   - `batch_hc_norm` = 3.73 ms/token (31 % of HC) because `vk_rms_norm.comp`
     runs one 32-lane wave per row (`local_size_x = 32`, 4 workgroups for
     HC) while llama's Vulkan RMSNorm uses 512 lanes/row.
   - `batch_gdn_m1_conv` = 1.53 ms/token because
     `vk_gdn_conv_decode.comp` declares `local_size_x = 1` and is dispatched
     with 10 240 single-lane workgroups (one wave per channel).
   - `batch_hc_tail` = 1.64 ms/token for the 2560-wide reduce plus the
     10240×4 F32 inject matvec (4 workgroups, 80 vec4 iterations/lane).
   - HC down/up matvecs are at 108/102 GB/s in the standalone microbench and
     are not a target; HC recurrence and QKV/control are at or above llama.
   **Resolved (2026-09-10):** the conv item became the wide 128-lane geometry
   ([HANDOFF-2026-09-10-qwen-gdn-conv-wide.md](HANDOFF-2026-09-10-qwen-gdn-conv-wide.md))
   and the norm/tail items became the 256-lane two-stage geometry
   ([HANDOFF-2026-09-10-qwen-hc-norm-tail-wide.md](HANDOFF-2026-09-10-qwen-hc-norm-tail-wide.md));
   the reconstruct hypothesis was measured and discarded (~1.6 µs/mixer).

7. Net conclusion: the ≈19–21 ms cross-runtime gap is **not** in GDN/HC
   fusion/materialization. Under the strict raw convention ds4's entire
   measured GDN+HC budget (34.6 ms, including convolution and coefficients)
   is already *below* the sum of llama's native equivalents (≈36.0 ms,
   excluding llama's own conv/coefficient ops); under a boundary-corrected
   convention the
   recoverable GDN/HC excess is at most ≈7.6 ms and mostly in one kernel.
   The remaining gap must be re-ranked toward QSA (8.1 ms at ctx512,
   13.1 ms at ctx2048, vs llama dense FlashAttention ~0.7–1.3 ms in the old
   logger), the shared expert (5.9 ms at ≈33 GB/s) and routed-MoE kernel
   throughput.

## 2. Authority, method, and validity

Fixed-token authority contract (identical to the previous handoff):

```
DS4_BENCH_FIXED_TOKEN_ID=54767 DS4_QWEN_GPU_PROFILE=1 DS4_QWEN_PROFILE=1 \
  ./ds4-bench -m .../Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  --prompt-file tests/qwen_iq2_decode_reuse_prompt512.txt \
  --ctx-start 512 --ctx-max 512 --gen-tokens 32
```

Result: `ctx_tokens=512 prefill=29.05 tps gen_steady=10.90 tps`, `rc=0`.
The profiled wall is inflated by host-side profile bookkeeping (99.8 ms
tokens); the GPU stage sum is stable at 71.2–72.1 ms and is the quantity
used here. The non-profiled authority for the same contract is 74.91 ms.
No GPUVM fault, ring timeout, reset, or `VK_ERROR_DEVICE_LOST` appears in the
before/after kernel snapshots.

Diagnostic markers added in `ds4.c` (all gated by `DS4_QWEN_GPU_PROFILE`,
all inside the `batch_*` coarse-marker namespace):

- whole mixer: `batch_hc_attn`, `batch_hc_ffn`, `batch_output_hc`;
- nested: `batch_hc_norm`, `batch_hc_down`, `batch_hc_low`, `batch_hc_up`,
  `batch_hc_tail`;
- combine: `batch_hc_combine_attn`, `batch_hc_combine_ffn`;
- `batch_moe_shared_total`, `batch_logits`, `batch_embed`, `batch_ple`.

Known instrumentation limit: the timestamp query pool holds 65 536 pairs.
The instrumented token now allocates ≈1 533 pairs, so a profile run of more
than ~40 steady decode tokens silently loses the tail of the table
(`capacity exhausted; remaining stages untimed`). The ctx512 32-token run
used here is inside the limit.

Native llama truth: `tools/qwen_native_gdn_hc_truth.cpp` (new, diagnostic;
not in the production selector), compiled with the recorded native-truth
build line against `/home/terminator/llama.cpp/build/bin`. It builds one
minimal ggml graph per contract and reports host p50/p95 over 201 samples
with `GGML_VK_PERF_LOGGER` off. Boundary calibration: a 1-op graph costs
0.038–0.052 ms and a 14-op elementwise chain costs 0.056 ms, so the
graph-compute record/submit/wait boundary is a roughly fixed 0.04–0.05 ms
per `ggml_backend_graph_compute` call. Raw numbers are used in §1.3 for
consistency with the previous campaign; §7 quantifies the sensitivity.

Raw evidence is indexed in
[`artifacts/qwen-gdn-hc-audit-20260910/`](artifacts/qwen-gdn-hc-audit-20260910/).

## 3. ds4 GDN measurement

Per-layer leaves at ctx512 (36 GDN layers; the marker names are the existing
M=1 marks plus the new ones):

| leaf | total ms | per layer µs | notes |
|---|---:|---:|---|
| QKV Q5_K (35) + Q6_K (1) | 7.297 | 202.7 | 682.4 MB → 93.5 GB/s |
| `ssm_out` Q6_K × Q8_K | 6.643 | 184.5 | 464.5 MB → 69.9 GB/s |
| control gate Q5_K 2560→6144 | 4.046 | 112.4 | 409.4 MB → 101.2 GB/s |
| recurrence (prepass+decode+rms) | 2.894 | 80.4 | 226.5 MB state R+W → 78 GB/s |
| causal convolution | 1.529 | 42.5 | 10 240 single-lane workgroups |
| shared input Q8_K quant | 0.053 | 1.5 | shared by 4 projections |
| coefficient transform | 0.001 | ~0 | F32 A_log/dt_bias from GGUF map |
| **GDN total** | **22.43** | 623.1 | |

Observations:

- QKV is at native parity (0.2027 vs 0.202 ms) and its per-byte rate matches
  the best measured ds4 projection rate. Control is *faster* than llama's
  native equivalent.
- `ssm_out` is the only GDN kernel with a cross-engine deficit. The Q6 packed
  rows4 DP4 kernel is 25 % below the Q5 kernel's own byte rate on the same
  machine (69.9 vs 93.5 GB/s). The Q6 `ssm_out` activation contract on ds4 is
  Q8_K, on llama it is F32; the weight stream (12.90 MB/layer) dominates both.
- The recurrence is bounded by the 108 MiB FP32 state read+write, ≈78 GB/s,
  and is already faster than llama's full recurrence island (0.0804 vs
  0.124 ms). The prepass computes the `q·k` term that ds4's two-reduction
  algebra needs; llama's fused shader computes the output directly from the
  updated state with one reduction plus separate `l2_norm` dispatches. The
  net result favors ds4.
- The convolution is wave-throughput-bound, not byte-bound: one invocation
  owns one channel, so the dispatch is `channels` workgroups ×
  `local_size_x = 1`, i.e. 10 240 mostly-empty waves per layer.

## 4. ds4 HC measurement

New GPU-marked HC budget at ctx512:

| stage | total ms | count | per call µs |
|---|---:|---:|---:|
| `batch_hc_attn` (whole mixer) | 5.978 | 48 | 124.5 |
| `batch_hc_ffn` (whole mixer) | 5.979 | 48 | 124.6 |
| `batch_output_hc` | 0.110 | 1 | 110 |
| `batch_hc_combine_attn` | 0.062 | 48 | 1.3 |
| `batch_hc_combine_ffn` | 0.064 | 48 | 1.3 |
| **HC total** | **12.19** | 97 mixers | 124.4 |

Nested breakdown of the 97 mixers (sum 12.04 ms):

| nested stage | total ms | per call µs | content |
|---|---:|---:|---|
| `batch_hc_norm` | 3.725 | 38.4 | 4×2560 RMSNorm + 10240 Q8_0 reconstruct |
| `batch_hc_down` | 3.170 | 32.7 | Q8_0 10240→320 matvec |
| `batch_hc_up` | 3.310 | 34.1 | Q8_0 320→10240 matvec |
| `batch_hc_low` | 0.192 | 2.0 | silu/scale + 320 Q8_0 reconstruct |
| `batch_hc_tail` | 1.643 | 16.9 | 2560-wide reduce + 10240×4 F32 inject matvec |

The two big matvecs measure 66.8 µs/mixer in-graph, matching the standalone
HC microbench (32.3 + 34.1 µs, 108/102 GB/s). The remaining 57.6 µs/mixer
is six small dispatches plus the barriers between them. `batch_hc_norm`
alone is as expensive as a 3.48 MB matvec for 120 KB of actual traffic.
Source: `ds4.c:58245` (`qwen_vulkan_hc_mix_device`, 8 dispatches/mixer) and
`ds4_vulkan.c:5996` (`rms_norm_common` dispatches exactly `rows` workgroups
of 32 lanes).

## 5. Native llama truth and structural audit

llama qwen4exp as of the local master (`/home/terminator/llama.cpp`):

| aspect | qwen4exp llama | ds4 |
|---|---|---|
| HC fusion | **none** — `build_hc_mix`/`build_hc_combine` are plain ops (`src/models/qwen4exp.cpp:266`), 14 ops/M=1 mixer, ~6 backend submissions; `add_fused_node` count in the file is 0 | 8 dispatches, deliberate Q8_0 activation quantize+reconstruct round-trip to mirror the ds4 CPU oracle |
| HC RMSNorm | one workgroup per row with `BLOCK_SIZE = 512` (`vulkan-shaders/rms_norm.comp:33`), grid `{ne1,ne2,ne3}` | one 32-lane wave per row (`vk_rms_norm.comp:28`), grid `{rows}` |
| GDN recurrence | fused `GATED_DELTA_NET` + 2 `l2_norm` + gated RMS/sigmoid/mul = 7 ops/island | norm prepass + decode shard + RMS/gate = 3 dispatches |
| GDN projections | dense `mul_mat` Q5_K/Q6_K with F32 activations | shared Q8_K prequant + DP4 rows4/packed kernels |
| barriers | selective, backend-scheduled; independent ops can overlap | full barrier after almost every dispatch (≈1 989 barriers / 2 361 dispatches at ctx512) |

The last row matters more than node fusion: ds4's executor serializes every
small dispatch behind a pipeline barrier, so a 2-workgroup elementwise op
pays a full launch/drain latency. That is why 6 glue dispatches cost
57.6 µs/mixer. llama's backend can overlap independent ops, which is why its
14-op HC graph is only ~0.144 ms at the host boundary despite the larger op
count.

## 6. Where the measured GDN/HC cost actually goes

1. **Fundamental weight traffic (not recoverable by fusion).** GDN
   projections alone stream 1.556 GB/token (QKV 682 MB + gate 409 MB +
   `ssm_out` 464 MB) and HC streams 691 MB/token. At the *best measured ds4
   rate* (93.5–101 GB/s) that is 15.6 + 6.9 = 22.5 ms. ds4 measures 18.0 +
   6.5 = 24.5 ms for those projections. llama reads exactly the same bytes
   from the same GGUF; there is no cross-engine byte advantage to capture.
2. **Fixed dispatch/barrier latency in HC glue.** ≈5.6 ms/token (norm +
   tail). Fixable only by removing dispatches (fuse norm+quantize, fuse
   reduce+inject) or widening the tiny grids, not by matching llama.
3. **GDN convolution wave waste.** ≈1.2–1.4 ms/token recoverable by giving
   the shader a 32-lane workgroup.
4. **Q6 `ssm_out` kernel throughput.** 1.13 ms/token raw (up to 2.7 ms
   boundary-corrected) versus llama's native Q6 kernel.
5. **Everything else in GDN/HC** (recurrence, QKV, control, HC down/up) is at
   or above the llama native equivalent and should be left alone.

## 7. Boundary-methodology warning (affects prior "parity" claims)

The previous campaign compared ds4 **GPU timestamp intervals** against llama
**host `ggml_backend_graph_compute`** times. The llama boundary includes a
fixed 0.04–0.05 ms record/submit/wait cost per call. For the small M=1
islands that is 15–40 % of the reported number, and it biases every
cross-runtime ratio in llama's favor. Two consequences:

- The "clean native IQ2 parity" closure (ds4 0.0872 vs llama 0.0930 ms) is a
  raw-vs-raw tie; with the boundary removed, llama's native IQ2 kernel is
  materially faster on the same bytes (≈1.2–1.8× depending on the boundary
  estimate). The MoE parity conclusion should be re-examined before it is
  treated as closed.
- Conversely, ds4's in-graph numbers include per-dispatch barrier drain and
  its own profiling cost, so the raw-raw convention is not biased only one
  way. The two effects partially cancel. For this audit the raw table in §1.3
  is the primary authority and the boundary-corrected estimates in §1.5/§6
  are labelled as ranges.

`tools/qwen_native_gdn_hc_truth.cpp` makes the boundary measurable (noop /
noop7 / noop14 modes) so future truth tables can report both conventions.

## 8. Revised opportunity ranking

| candidate | measured excess | evidence | portability to Q4_K_XL | action |
|---|---:|---|---|---|
| QSA same-contract consumer differential | current 13.06 ms at ctx2048; dense llama `FLASH_ATTN_EXT` ~0.7–1.3 ms in the old logger | fresh GPU budget; selected list ≈ dense at ctx2048 | high | **re-open with a fair same-cache contract measurement** |
| HC glue (`norm` + `tail`) | 5.6 ms budget; ≈3–4 ms plausibly recoverable locally | in-graph nested timestamps; RMS geometry vs llama 512-lane RMS | high | candidate after the fair QSA gate |
| shared expert | 5.90 ms at ≈33 GB/s | fresh GPU budget; no clean native truth yet | medium/high | measure native ceiling before touching |
| Q6 `ssm_out` kernel | 1.13–2.7 ms | same-contract native truth | high | isolated kernel campaign |
| routed MoE | raw excess re-opened by the boundary caveat | native truth needs re-run with boundary calibration | low/medium | re-measure before any kernel work |
| GDN conv geometry | ≈1.2–1.4 ms | `local_size_x = 1`, 10 240 waves | high | low-risk local fix |
| HC down/up matvecs, GDN QKV/control/recurrence, logits | none / at roofline | native truth + byte rates | high | do not touch |

The previous "≈15–21 ms unexplained residual after non-overlapping claims"
still exists, but this audit removes GDN/HC fusion from the explanation set:
after the five items above, the remaining residual is dominated by QSA and
MoE/shared kernel throughput, not by GDN/HC materialization.

## 9. Production decision

- No production selector, shader, graph, or numerics path changed.
- QSA tiled compact-K/V remains the default, prefill unchanged.
- Diagnostic GPU markers from this audit stay in `ds4.c` (env-gated); they are
  the only source of the HC/shared/logits GPU times used above.
- `DS4_QWEN_EXPERIMENTAL_HC_Q8_ROWS2` stays off; the fresh microbench again
  shows rows2 is a loss (1.05–1.08× slower GPU p50 on both HC shapes).

## 10. Exactly one next recommendation

**Replace the GDN/HC fusion campaign with a same-contract QSA consumer
differential.** Specifically, build one native llama FlashAttention graph at
the exact QSA geometry (24 Q heads / 2 KV heads / head dim 256, BF16 K/V,
n_kv = 2048+1) and compare it against ds4's
`batch_qsa_attention` GPU marker on the nearly-dense ctx2048 selected list,
with both boundaries calibrated (noop baseline for llama, GPU timestamps for
ds4). Authorize a QSA consumer kernel campaign only if that measurement shows
at least 3–4 ms/token recoverable.

X (rejected) — do not implement a fused GDN or HC graph node: the native
truth shows ds4's recurrence island is already faster than llama's fused
island, and llama's qwen4exp HC is not fused at all.

X (deferred, local only) — the HC norm/tail and GDN conv geometry fixes are
real but should follow the QSA gate; they are worth ≈3–5 ms/token combined
and do not need a cross-engine target to justify a later low-risk kernel A/B.

Update (same day): the recommended QSA differential was executed; see
[HANDOFF-2026-09-10-qwen-qsa-consumer-differential.md](HANDOFF-2026-09-10-qwen-qsa-consumer-differential.md).
Result **GO**: the ds4 consumer is 2.95–3.0× slower than the same-contract
llama FA at ctx2048, with 3.76–4.70 ms/token recoverable (12 layers).  The
resulting split-K consumer was implemented and promoted
([HANDOFF-2026-09-10-qwen-qsa-splitk-campaign.md](HANDOFF-2026-09-10-qwen-qsa-splitk-campaign.md)).
The deferred HC norm/tail, GDN conv and Q6 `ssm_out` items are now scheduled
with evidence and gates in
[HANDOFF-2026-09-10-qwen-next-session-backlog.md](HANDOFF-2026-09-10-qwen-next-session-backlog.md).
