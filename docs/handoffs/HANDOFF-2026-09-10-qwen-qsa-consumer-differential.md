# HANDOFF — 2026-09-10 — Qwen M=1 QSA consumer differential

Status: diagnostic campaign complete. **GO** for a QSA consumer kernel
campaign. No production selector, shader, graph, or numerics path changed.

This is the execution of the single next recommendation of
[HANDOFF-2026-09-10-qwen-gdn-hc-audit.md](HANDOFF-2026-09-10-qwen-gdn-hc-audit.md)
and it supersedes the QSA branch of
[HANDOFF-2026-09-10-qwen-post-qsa-differential-rerank.md](HANDOFF-2026-09-10-qwen-post-qsa-differential-rerank.md)
only for the consumer opportunity gate: the fair same-contract measurement
the previous handoff asked for now exists and passes the ≥3–4 ms threshold.

## 1. Executive result

At the primary ctx2048 frontier the ds4 QSA full-attention marker is
6.601 ms/token.  With a new nested marker the split is:

| component | ds4 GPU ms/token | per layer |
|---|---:|---:|
| selected-K/V compact gather | 0.920 | 0.0767 |
| tiled compact attention body | 5.664 | 0.4720 |
| f16 output round (+ marker glue) | ≈0.017 | ≈0.0014 |
| `batch_qsa_attention` total | 6.601 | 0.5501 |

The native llama.cpp `ggml_flash_attn_ext` for the exact same geometry
(F32 Q [256,1,24,1], BF16 K/V [256,2049,2,1], head_dim 256, scale 1/√256,
F32 accumulate, F16 mask) takes **≈0.16 ms/layer** at the host
`ggml_backend_graph_compute` boundary, whose calibrated floor is 0.04–0.05 ms
(masked BF16: 0.157 and 0.160 in two independent sessions; maskless BF16
0.151/0.162; F16 0.114–0.117).  The BF16 p50 has ≈±0.005 ms session jitter;
the decision below uses the conservative 0.160 value.

Same-contract ratios:

| comparison | ds4/llama (raw) |
|---|---:|
| attention body only | **2.95–3.01×** |
| gather + body | **3.43–3.50×** |

Projected recovery at ctx2048 (12 QSA layers):

| scope | raw | boundary-corrected |
|---|---:|---:|
| consumer only | **3.76–3.80 ms/token** | 4.3–4.4 ms/token |
| consumer + gather | **4.67–4.70 ms/token** | 5.2–5.3 ms/token |

The consumer is the first cross-engine differential to clear the 3–4 ms
authorization gate with an apples-to-apples contract.  Root cause shape:
ds4 runs 2 workgroups (one per KV head) × 12 waves with a serial 2049-slot
online-softmax loop, one subgroup reduction and one softmax rescale per
slot, scalar BF16 unpack + FMA; there is no split-K and no matrix-core use.
llama's FA is one `FLASH_ATTN_EXT` node (perf-logger trace) whose shader
uses a tiled score/softmax/PV structure; on this device the source selects
`FA_SCALAR` for BF16 K/V because RADV PHOENIX reports no shader-bf16 /
coopmat-bf16 support (`bf16: 0` in the ggml device line, `matrix cores:
KHR_coopmat`), while F16 K/V can reach the `FA_COOPMAT1` path (host p50
0.114 vs 0.160 ms/layer).  The BF16 `FA_SCALAR` kernel is therefore the fair
same-dtype reference, and it is still 3–4× faster than the ds4 consumer.

## 2. Authority, method, and validity

ds4 fixed-token profile (same contract as the previous campaigns):

```
DS4_BENCH_FIXED_TOKEN_ID=54767 DS4_QWEN_GPU_PROFILE=1 DS4_QWEN_PROFILE=1 \
  ./ds4-bench -m .../Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 --ctx-max 2048 --gen-tokens 8
```

`rc=0`, `gen_steady=10.14 tok/s`; steady GPU closed total 76.5–76.8 ms versus
the 78.864 ms non-profiled fixed-token authority at ctx2048 (≈97 % coverage).
The run log confirms the production QSA path:

```
Qwen QSA cache mode=kv-bf16 k_f16=0 v_f16=0 k_bf16=1 v_bf16=1 hybrid=0 hot_window=0
QSA compact selected-K/V decode path active by default for BF16 24Q/2KV/256
QSA tiled compact M=1 production path active (12Q/2KV LDS tile, threshold=2)
```

New diagnostic marker: `batch_qsa_gather` and `batch_qsa_consumer` nested
inside `batch_qsa_attention` around the compact gather and the attention
body (env-gated; no behavior change).

llama side: `tools/qwen_native_gdn_hc_truth.cpp`, new `qsa`/`qsa_mask` modes.
The mask is F16 because both `ggml_flash_attn_ext` (ggml.c assert) and the
Vulkan `supports_op` path (`src[3]->type == GGML_TYPE_F16`) require it; the
F32 requirement applies to `src[4]` (sinks), not the mask.  llama's qwen4exp
graph also builds the KQ mask as F16 when flash attention is enabled.  llama.cpp Vulkan does **not** implement the `n_kv_max` sparse-mask
shortcut (no reference in `ggml-vulkan.cpp` or any FA shader), so the real
graph runs a dense FA over n_kv with the sparse mask; at ctx2048 the QSA
selected list is already ~dense (2049 cells), which makes this exactly the
same work as the compact consumer.  The measured BF16 masked number is the
authority (≈0.16 ms/layer; see §1 for the session range).

Every Vulkan run in this campaign was preceded by
`scripts/vk-session-snapshot.sh <file> "<label>" -- <command>` (new machine
safety protocol): the snapshots record date/uptime/kernel, memory, GPU sysfs,
`vulkaninfo`, display session, resident GPU processes, build hashes, existing
GPU-fault signatures, and recovery notes.  No run produced a GPUVM fault,
ring timeout, reset, or `VK_ERROR_DEVICE_LOST`.

Raw evidence: [`artifacts/qwen-qsa-consumer-differential-20260910/`](artifacts/qwen-qsa-consumer-differential-20260910/).

## 3. Why the comparison is fair

| aspect | ds4 production | llama qwen4exp |
|---|---|---|
| Q heads / KV heads / head dim | 24 / 2 / 256 | 24 / 2 / 256 |
| M | 1 | 1 |
| K/V storage | BF16 cache, gathered to a compact list | BF16 cache, dense with F16 sparse mask |
| entries attended at ctx2048 | 2049 selected | 2049 dense (selected ≈ dense) |
| mask cost | 0 (selection already applied) | all-visible mask, Vulkan ignores `n_kv_max` sparsity |
| output | F32 + f16 round | F32 |
| math | online softmax, per-slot subgroup reduce | tiled FA, split-K, KHR_coopmat |

The only real contract differences are the *layout* (compact gathered vs dense
masked) and the *implementation*, not the arithmetic or depth.  The gather is
measured separately (0.920 ms) so the body comparison is isolated.

## 4. Campaign plan (if the promotion path is taken)

Exactly one campaign: **QSA consumer rewrite**, 12 layers, decode M=1 only.
Prefill, selector, indexer, and projections stay frozen.

- **Phase 1 — split-K tiled compact consumer (no matrix cores).**
  Split the 2049 selected slots across multiple workgroups per KV head
  (target ≥6 splits), each producing partial `(m, l, O)` online-softmax
  state, plus one small reduce pass over the splits.  Reuses the existing
  LDS BF16 tile staging.  Expected: the critical path drops by the split
  factor; microbench target ≥1.5× on the exact shape.
- **Phase 2 — matrix-core score/PV consumer.**
  Because the RADV PHOENIX device has KHR_coopmat but no coopmat-bf16 (see
  §1), this phase has two options: (a) keep BF16 and target the FA_SCALAR
  structure with better tiling/ILP; or (b) convert BF16→F16 while writing
  the compact K/V buffer (the gather already owns that write) and use F16
  `KHR_coopmat` score/PV with F32 accumulate.  Option (b) must prove the
  BF16→F16 conversion is safe for the cache value range (F16 has a smaller
  exponent) and inside the existing max_abs/RMS tolerance.  Expected:
  ≥2.5–3× on the body (≤1.9–2.3 ms/token for 12 layers).  This is the phase
  that targets the full 3.8 ms.
- **Phase 3 (optional) — gather elimination.**
  Index the consumer directly into the BF16 cache with the selected list,
  removing the 0.920 ms gather.  Only if it does not regress cache access
  patterns or the large-context (ctx8192, cap 2051) case.
- **Out of scope:** two-pass vs online selector changes, QSA projection,
  indexer, selector, `batch_qsa_out`, prefill, and any MoE/GDN/HC change.

Promotion gates (campaign convention):

1. exact-shape microbench ≥1.10× over the production body (target ≥1.5×) and
   ≥3 ms/token projected whole-token gain;
2. fixed-token A/B, 5 pairs at ctx128/512/2048, gen 32, first iteration
   excluded, identical greedy token stream;
3. max_abs / RMS within the existing QSA promotion tolerance and no
   non-finite output, including the ctx8192 cap-2051 case;
4. no prefill regression (prefill QSA selectors untouched);
5. explicit env rollback (`DS4_QWEN_EXPERIMENTAL_QSA_*` / production knob)
   and no default change until the A/B is green;
6. Q4_K_XL portability: the consumer is weight-quantization independent
   (BF16 cache, no GGUF weights), so it ports without rework.

## 5. Production decision

No production selector or shader was changed.  QSA tiled compact-K/V remains
the default.  The new `batch_qsa_gather` / `batch_qsa_consumer` markers stay
in `ds4.c` (env-gated) so future consumer A/Bs report both numbers.

## 6. Next action

Authorize Phase 1 (split-K tiled compact consumer).  Do not start with a
matrix-core rewrite before the split-K microbench shows whether most of the
gap is on the serial critical path (split-K alone may already recover
1.5–2×); do not touch any other family in that campaign.

Update (same day): Phase 1 was executed and **promoted to the production
default**.  See
[HANDOFF-2026-09-10-qwen-qsa-splitk-campaign.md](HANDOFF-2026-09-10-qwen-qsa-splitk-campaign.md).
Result: body 4.77× / combined 3.11× at 2049 slots and +5.9–6.3% end-to-end at
ctx2048/8192.  The split-K merge is not bit-identical to the sequential
consumer, so promotion rests on an explicit numerical-equivalence policy
(max_abs ≤ 2.8e-07; ≤ 4/6144 attention values per layer differ by one F16
ULP after the production round; deterministic argmax tie-breaks documented
on a 2-prompt × 4-context matrix).  `DS4_QWEN_QSA_SPLITK=0` restores the
bit-exact tiled consumer.
