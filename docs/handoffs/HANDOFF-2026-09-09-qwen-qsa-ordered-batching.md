# HANDOFF — Qwen QSA ordered selector/attention batching

Date: 2026-09-09  
Scope: single-node Qwen Vulkan prefill; physical prefill batch `M=128`.

## Executive result

The QSA ordered selector/attention graph is a real graph-level win and is now
the normal aligned-prefill path.  It gives each token an independent selected
list, batches selector work, consumes those lists in token-major indexed online
attention, and batches the existing F16 output round.  The old interleaved
single-list graph remains available with:

```text
DS4_QWEN_EXPERIMENTAL_QSA_ORDERED_BATCH=0
```

The implementation preserves the existing selector and online-softmax
arithmetic.  It is exact on the selected-list witnesses and final logits at
N=128 and N=512, survives all five interleaved pairs at both sizes, and has no
new kernel-log fault/reset/device-lost/ENOMEM delta.

All current production wins remained enabled in every comparison:

- GDN `ssm_out` INT8-WMMA;
- GDN recurrence `col4`;
- aligned QSA frontend batching;
- routed IQ3 rows4, IQ2 decode-reuse, IQ4 transient WMMA;
- shared Q5 batch decode-reuse;
- F32 router rows4.

The clean pre-campaign authority was `27.57 tok/s` and `4325.904 ms` total
GPU at N=128 (`26.40 tok/s` at N=512).  The interleaved A/B runs below keep
the low-perturbation profiling and timestamp instrumentation enabled, so their
absolute GPU windows are higher; paired deltas and end-to-end throughput are
the authority for this campaign.

Artifacts are under
[`artifacts/qsa-ordered-20260909`](artifacts/qsa-ordered-20260909), including
the exact-prompt A/B logs, dmesg snapshots, logits, traces, and final RADV
pipeline capture.

## 1. Current ordered graph and causality

The current QSA layer source is
`qwen_vulkan_full_attention_batch_device()` in `ds4.c`.  Its frontend already
produces Q/K/V and indexer rows at the physical batch width, then writes:

1. packed K/V cache rows for the physical batch;
2. packed index cache rows;
3. raw F32 index-cache rows.

The old ordered tail then repeated the following token loop:

```text
for token t:
    selector(q_t, raw_cache[0:position+t+1]) -> one reusable selected list
    indexed online attention(q_t, selected list, causal prefix)
    F16 output round
```

The selected-list element is a 32-bit raw index-cache cell ID.  The model
contract is `indexer_top_k=2048`, compression ratio `4`, so the fixed storage
capacity is `2048 + 4 - 1 = 2051` IDs.  The selected count is a 32-bit value;
for this model it is `min(position+t+1, 2051)`.  Attention reads the selected
IDs/count and BF16 K/V cache, and writes one `24 x 256` F32 output row per
token.  The final output round is the existing in-place F32-to-F16-semantic
rounding operation.

The source confirms that after the physical-batch cache writes, the ordered
portion has no token-to-token data dependency.  Token `t` differs only by its
query row, absolute position, causal visible-prefix `n_kv=position+t+1`,
selected-list row/count, and output row.  Each attention workgroup retains an
independent online `(m,l,O)` state; no softmax state is shared across tokens.

QSA has 48 model layers and `full_attention_interval=4`, hence 12 QSA layers.
The current production attention contract is `n_q=24`, `n_kv_head=2`,
`head_dim=256`, BF16 K/V (`key_type=value_type=2`).

## 2. Per-token selected storage

The new persistent scratch is allocated once per QSA executor scratch object,
not once per model layer:

| buffer | N=128, context 256 | layout |
|---|---:|---|
| selected IDs | 1,050,112 B | `[token][2051]` `u32` |
| selected count | 512 B | `[token]` `u32` |
| selector scores | 131,072 B | `[token][context]` F32 |
| total | 1,181,696 B (`1.13 MiB`) | reusable across 12 QSA layers |

At `context=1024`, the same N=128 physical scratch uses 524,288 B for the
score matrix (the selected/count sizes are unchanged).  The production memory
trace reports `scratch/token=1.04 MiB` for this contract; no model-weight
cache, repack, or persistent artifact representation was added.

## 3. Batched selector implementation and exactness

`vulkan/shaders/vk_qwen_qsa_select_batch.comp` uses a `(block,token)` grid:

- local size 128;
- one workgroup still owns one compression block;
- the Y grid carries independent tokens;
- each score row has a fixed context stride;
- cells beyond `position+token+1` are written as `-INF`;
- the existing deterministic `topk_block` pipeline consumes all token rows.

The arithmetic is the production selector arithmetic: mean pooling over each
4-cell raw block, RMS normalization, the model indexer norm, text MRoPE at the
block's first raw cell, four indexer-head dot products with subgroup reduction,
nonnegative head scores, and the same fixed top-k ordering.

An isolated selector-only run was also exercised before full attention
batching: selector GPU time was `0.50 ms` with 24 dispatches, while the old
attention/round tail remained token-wise (`3072` dispatches).  This diagnostic
was not promoted separately; it established the selector's independent
addressing and exactness.

Witness comparison at N=128 covered all 12 QSA layers and all 128 tokens:

```text
control trace lines   1536
candidate trace lines 1536
normalized cmp         rc=0
```

The N=512 witness covered QSA layers 3 and 7 for all 512 tokens across all
four physical batches:

```text
control trace lines   1024
candidate trace lines 1024
normalized cmp         rc=0
```

At layer 3 the candidate selected counts at absolute positions
`127,128,255,256,383,384,511` were respectively
`128,129,256,257,384,385,512`, proving the causal prefix grows at each batch
boundary rather than exposing future cache rows.

## 4. Token-major indexed attention and output round

`vulkan/shaders/vk_qwen_attention_indexed_online_batch.comp` maps one
workgroup to `(query_head, token)` with local size 32.  It uses token-major
query/output strides and the token's selected row/count.  Each workgroup
loads BF16 K/V, converts to F32 at the existing point, traverses selected IDs
in their existing order, and performs the same online:

```text
new_m = max(m, score)
alpha = exp(m - new_m)
beta  = exp(score - new_m)
l     = alpha*l + beta
O     = alpha*O + beta*V
```

The `1/sqrt(256)` scale, head mapping (`24` query heads over `2` KV heads),
causal selected count, and final `O/l` normalization are unchanged.  After
all tokens complete, one existing `vk_qwen_f16_round_spv` dispatch rounds the
whole `[M,24,256]` output tensor in place.

No GQA2, score-LDS, approximate-softmax, FP16-accumulator, or alternate
attention arithmetic was introduced.

## 5. Dispatch/barrier reduction and exact M=128 GPU range

The old N=128 ordered tail reported 6,144 dispatches and 6,144 barriers per
physical batch.  The candidate reports 48 dispatches and 48 barriers for the
ordered selector/attention/round graph (24 selector-related, 12 attention, 12
round).  Whole-batch host profile counts changed from `8565/8157` to
`2469/2061` dispatches/barriers; these totals include the rest of the QSA/GDN
graph and are not used as GPU-time authority.

Five interleaved exact-128-token pairs used the flattened prompt
`/tmp/qwen-qsa-ordered-prompt128b.txt` (`processing 128 input tokens`).
The GPU leaf timestamp and end-to-end summaries are:

| metric | control: old interleaved | candidate: ordered batch |
|---|---:|---:|
| prefill throughput mean | 27.658 tok/s | 28.646 tok/s |
| throughput p50 | 27.63 tok/s | 28.68 tok/s |
| throughput min–max | 27.55–27.81 | 28.46–28.75 |
| throughput SD | 0.0926 | 0.1073 |
| total GPU mean | 4597.316 ms | 4445.636 ms |
| total GPU p50 | 4601.09 ms | 4439.24 ms |
| total GPU min–max | 4571.29–4615.22 | 4434.08–4468.19 |
| total GPU SD | 16.55 ms | 12.60 ms |

This is `+3.57%` end-to-end throughput and `-3.30%` total GPU over the current
ordered-path control.  The throughput-derived prefill means are approximately
`4627.96 ms -> 4468.34 ms`.

The low-perturbation GPU leaf authority for the ordered tail averaged:

| leaf | control mean | candidate mean |
|---|---:|---:|
| selector + attention + round | 140.60 ms | 10.71 ms |
| dispatches in this leaf | 6144 | 48 |

The candidate leaf breakdown in a representative pair was selector `0.50 ms`,
indexed attention `9.67 ms`, and round `0.53 ms`.  The old control's
`qsa_batch_attention` leaf was `142.08 ms` in the same pair.  The leaf result
comfortably exceeds the required projected whole-GPU opportunity: the saved
ordered work is about 130 ms, while the observed total-GPU reduction is about
152 ms (`3.30%`).

## 6. ACO/ISA authority

Final RADV pipeline-executable captures are in
`artifacts/qsa-ordered-20260909/isa/dump/`.  Both new shaders are Wave32 with
no spills or scratch.  Actual assembly contains ordinary `global_load_*` and
VALU/SALU instructions; this is a scheduling optimization, not a WMMA path.

| shader | SGPR | VGPR | LDS | scratch | instr | code | VMEM | SMEM | VALU | SALU | VOPD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vk_qwen_qsa_select_batch_spv` | 108 | 64 | 1024 B | 0 | 495 | 2492 B | 19 | 22 | 129 | 136 | 8 |
| old `vk_qwen_qsa_select_spv` | 108 | 64 | 1024 B | 0 | 371 | 1828 B | 13 | 12 | 119 | 83 | 3 |
| `vk_qwen_attention_indexed_online_batch_spv` | 108 | 64 | 0 | 0 | 1185 | 6212 B | 48 | 40 | 483 | 202 | 18 |
| old `vk_qwen_attention_indexed_online_spv` | 108 | 64 | 0 | 0 | 1153 | 6048 B | 48 | 37 | 483 | 184 | 18 |

The batched attention shader keeps the proven `108/64`, zero-LDS, zero-spill
resource envelope.  Its modest instruction/code increase buys a 128-token
grid without an occupancy collapse.  No `v_wmma_*` instruction is expected or
required for this campaign.

## 7. Numerical and model correctness

N=128 logits:

```text
control SHA256   4edcc292c59335b1e5c7c98b290e438489096363aa724031903ebbc8c0806dfa
candidate SHA256 4edcc292c59335b1e5c7c98b290e438489096363aa724031903ebbc8c0806dfa
cmp              rc=0
```

The default-path smoke after productionization produced the same N=128 logits
hash and `rc=0`.  N=512 logits were dumped from exact 512-token prompts:

```text
control SHA256   487924c827e4417e675d379e63fffb6c22ddbaae007f3a7f0ff248741efd9c87
candidate SHA256 487924c827e4417e675d379e63fffb6c22ddbaae007f3a7f0ff248741efd9c87
cmp              rc=0
```

Both workloads had identical greedy continuation (`alpha` for the one-token
generation), identical selected IDs/counts in the witnesses, and no
nonfinite output.  The exact N=512 prompt was verified with the tokenizer as
512 IDs; all A/B logs contain `processing 512 input tokens` and four
`pos=0,128,256,384` physical-batch profiles.

## 8. N=512 multi-batch authority

Five interleaved pairs used the exact flattened 512-token prompt
`/tmp/qwen-qsa-ordered-prompt512c.txt`, context 1024, and completed all four
physical batches with `rc=0`.

| metric | control | candidate |
|---|---:|---:|
| throughput mean | 26.378 tok/s | 29.504 tok/s |
| throughput p50 | 26.38 tok/s | 29.50 tok/s |
| throughput min–max | 26.30–26.43 | 29.47–29.55 |
| throughput SD | 0.0445 | 0.0265 |
| sequential per-batch profile sum mean* | 19380.50 ms | 17327.21 ms |
| profile-sum SD | 34.39 ms | 18.37 ms |

`*` The profile sum is included only as a diagnostic because the campaign
authority for N=512 is end-to-end throughput; no overlapping windows were
added.  The throughput-derived prefill means are approximately `19410.11 ms`
and `17353.58 ms`, respectively.  The multi-batch result is `+11.85%`
throughput.  Representative ordered-tail GPU sums grow with the causal
context as expected (candidate attention remains token-major and independent
per token); no future-cache visibility was observed.

Per-batch host profiles for the first candidate authority were:

```text
pos=0   n=128  total=4478.60 ms  disp=2469 barr=2061
pos=128 n=128  total=4254.89 ms  disp=2469 barr=2061
pos=256 n=128  total=4295.85 ms  disp=2481 barr=2073
pos=384 n=128  total=4309.89 ms  disp=2481 barr=2073
```

The default-path N=512 smoke after promotion again completed all four windows
with `rc=0`, selected the production ordered path without an environment
override, and had no relevant kernel-log delta.

## 9. Validity and promotion

Every authority run completed the requested workload with `rc=0`, Vulkan GPU
execution, finite output, and no CPU fallback signature.  Before/after dmesg
diffs for all ten N=128 A/B runs, all ten N=512 A/B runs, both N=512 logits
witnesses, and the default promotion smokes contain no new GPUVM fault, ring
timeout, GPU reset, `VK_ERROR_DEVICE_LOST`, or command-submission ENOMEM.

The path is same-format and scheduling-only: no GGUF change, no quantization
change, no persistent decoded representation, and only about 1.13 MiB of
reusable N=128 selected scratch.  The exactness, N=128/N=512 performance, and
causal-boundary gates all pass.  Therefore the ordered selector/attention path
is **promoted to the default aligned Qwen prefill path**.  The old graph is
retained only behind `DS4_QWEN_EXPERIMENTAL_QSA_ORDERED_BATCH=0` for rollback
and diagnostics; awkward widths, decode, and hybrid cache behavior remain on
their existing fallback paths.

## 10. Q4_K_XL portability

The optimization depends on the QSA graph contract (raw index cache, selected
cell IDs, BF16 K/V cache, 24Q/2KV/256 attention geometry), not on routed Q2
weight formats or GGUF expert layout.  It does not touch GDN/MoE weights or
quantized projection arithmetic.  It should therefore transfer unchanged to
Q4_K_XL as long as that model retains the same causal selected-list and cache
interfaces; only the frontend/cache producer remains format-specific.

## 11. Exactly one next recommendation

**Freeze this default and move to a fresh current-production profile for the
next largest remaining stage; do not retune the proven online attention shader
or reopen Q5 WMMA/GQA2.**
