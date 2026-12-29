# HANDOFF — Qwen QSA prefill batching

Date: 2026-09-08  
Scope: Qwen Vulkan, single node, prefill only  
GPU: AMD Radeon 780M / RADV PHOENIX / GFX1103  
Model: Qwen3.8-Flash-Next UD-Q2_K_XL, three GGUF shards

## Executive result

The first QSA batching rewrite is **correct and profitable as an experimental
opt-in**. It keeps the existing GDN `ssm_out` INT8-WMMA winner on both sides,
does not change decode, and does not add a QSA WMMA kernel.

```text
DS4_QWEN_EXPERIMENTAL_INT8_WMMA_GDN_SSM_OUT=1  # fixed control
DS4_QWEN_EXPERIMENTAL_QSA_BATCHED=1            # candidate opt-in
```

The final candidate gate is deliberately conservative:

```text
QSA batch path: 16 <= M <= 128, M % 16 == 0, non-hybrid cache only
M=1/decode and awkward tails: existing token-wise production path
```

This gate is material. An exploratory batched `M=127` run showed a
deterministic projection drift (`max_abs=0.462973`); the final code leaves
that shape on the production path, where it is exactly identical. `M=128`
is exact and is the current physical prefill batch.

The final five-pair `N=128` A/B, measured by the internal prefill profiler
with the final gate, produced:

```text
control mean      6,143.696 ms   20.8344 tok/s
candidate mean    5,967.102 ms   21.4509 tok/s
incremental      -2.8744% ms      +2.9595% tok/s
```

All five final-logit comparisons were exact (`max_abs=0`, `RMS=0`, no
nonfinite values, same temperature-0 one-step greedy continuation,
argmax `8029/8029`). A separate `N=240` run, physically
split as `M=128 + M=112` (the second batch falls back because it is not
16-row aligned), was also exact. This is a batching promotion, not a WMMA
promotion.

## 0. Authority and validity

The primary control was the current production QSA graph with the promoted
`ssm_out` path enabled:

```text
DS4_QWEN_EXPERIMENTAL_INT8_WMMA_GDN_SSM_OUT=1
DS4_QWEN_EXPERIMENTAL_QSA_BATCHED unset/0
```

The candidate added only `DS4_QWEN_EXPERIMENTAL_QSA_BATCHED=1`. QKV WMMA,
GDN-control WMMA, the rejected Q5 WMMA path, MoE, recurrence, convolution,
and the promoted `ssm_out` implementation were unchanged.

The authority profile used the low-perturbation markers already present in the
executor:

```text
DS4_QWEN_EXPERIMENTAL_INT8_WMMA_GDN_SSM_OUT=1
DS4_QWEN_GPU_PROFILE=1
DS4_QWEN_PROFILE=1
DS4_QWEN_VULKAN_PREFILL_CHUNK=128
./ds4 --vulkan --raw -m Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 512 -p "$PROMPT" -n 1 --temp 0 --seed 42
```

The run logs report the Vulkan GPU-only executor. Every final `N=128` A/B
run returned `rc=0` and completed all 128 input tokens. The candidate logs
contain no CPU fallback, NaN, `VK_ERROR_DEVICE_LOST`, command-submission
`ENOMEM`, ring-timeout, GPUVM page-fault, or AMDGPU reset signature. Before
and after snapshots are in
[`artifacts/qwen-qsa-batching-20260908/`](artifacts/qwen-qsa-batching-20260908/).

The final snapshots also contain unrelated host BTRFS checksum warnings and
ordinary firewall messages; no GPU fault/reset signature was added by these
runs. They are recorded rather than silently removed from the evidence.

The final Vulkan build was rebuilt with `make -j2 vulkan` and returned `rc=0`.
The only diagnostics are existing unused-function/parentheses warnings and
the intentional unused variables in the scalar diagnostic branch.

## 1. Exact current QSA graph

QSA/full-attention blocks are `3, 7, 11, ..., 47`: 12 layers out of 48.
The model contract used by the executor is:

| property | value |
|---|---:|
| model hidden width | 2,560 |
| query heads / KV heads | 24 / 2 |
| head dimension | 256 |
| query width | 6,144 (`24*256`) |
| KV width | 512 (`2*256`) |
| indexer heads / dimension | 4 / 128 |
| indexer Q/K widths | 512 / 128 |
| selector top-k / compression ratio | 2,048 / 4 |
| maximum selected width | 2,051 (`2048+4-1`) |
| K/V cache | BF16 / BF16 in the authority run |
| raw index cache | FP32 |
| physical prefill batch | 128 |

For one token in the old graph, one QSA layer performs the following ordered
work:

```text
HC/GDN mixed row [2560] F32
  -> attn_q Q5_K [K=2560,N=12288], production Q8_K activation staging
  -> split [Q, gate], each Q row is [24,256]
  -> per-head Q RMSNorm + position-dependent RoPE

same input row
  -> attn_k Q6_K [K=2560,N=512], scalar production Q6_K x F32 route
  -> K RMSNorm + RoPE
  -> BF16 K cache row at position p

same input row
  -> attn_v Q6_K [K=2560,N=512], scalar production Q6_K x F32 route
  -> BF16 V cache row at position p

same input row
  -> indexer.q_proj BF16 [K=2560,N=512] -> Q index rows [4,128]
  -> indexer.k_proj BF16 [K=2560,N=128] -> raw K index row [128]
  -> indexer Q/K RMSNorm + position-dependent RoPE
  -> raw FP32 index-cache row (packed index cache is also maintained)

prefix cache through p
  -> block mean/top-k selector, n_kv=p+1, n_selected=min(n_kv,2051)
  -> selected block/cell IDs
  -> indexed attention over BF16 K/V selected rows
  -> existing exact online-softmax BF16 attention specialization
  -> existing F16 round
  -> sigmoid(gate) * attention output
  -> attn_output Q5_K [K=6144,N=2560], production Q8_K activation staging
  -> output row consumed by the downstream residual graph
```

The GGUF tensor inventory for `blk.3` and its siblings is in
[`artifacts/qwen-wmma-gdn-control-20260907/gguf-inventory.log`](artifacts/qwen-wmma-gdn-control-20260907/gguf-inventory.log).
The weight dimensions above are `[K,N]`, as reported by the inventory.

In the production executor, the full-attention node is called once per token
for every QSA layer. At `M=128`, this gives 1,536 calls each for projection,
indexer, selector, attention, and output (`12 layers * 128 tokens`). Cache
writes are position-specific and the selector sees only the causal prefix.

## 2. Causality classification

| operation | class | reason |
|---|---|---|
| Q/K/V dense projections | A/B | row-independent; K/V rows receive position offsets only at cache write/RoPE |
| Q split, gate split, RMSNorm | A | independent per row/head |
| Q/K/indexer RoPE | B | independent arithmetic, but each row uses `position+t` |
| BF16 K/V and raw index-cache writes | B | independent destination rows, position metadata required |
| indexer Q/K projections and norms | A/B | dense rows are independent; RoPE/cache position is per row |
| selector | C | token `t` can see only cache prefix through `position+t` and overwrites selected scratch |
| indexed attention | C | consumes the selector result for that same token; must remain ordered |
| attention F16 round | B/C | mathematically row-independent, kept inside the ordered attention loop |
| sigmoid gate and output projection | A | row-independent after the ordered attention results |
| hybrid ring-cache demotion | D for this implementation | row wrap needs per-row metadata; candidate explicitly rejects hybrid mode |

There is no QSA recurrence state analogous to GDN recurrence. The only
cross-token dependency is causal visibility of cache rows and the reuse of
the selector/attention scratch buffers. The first implementation therefore
batches A/B work and leaves C work in a token-position loop. No host readback
is needed in the normal path; readbacks occur only when an explicit trace
environment variable is enabled.

## 3. Batched graph and selected first family

The selected first family is the complete row-independent QSA frontend/output
around the existing selector and indexed-attention kernels. It is one graph
rewrite applied to all 12 sibling QSA layers, not a new quantization family:

```text
old:  for t in M:
        Q/K/V projection -> norms/RoPE/cache
        indexer projection -> norms/RoPE/cache
        select(prefix t) -> attention(t)
        gate -> output projection

new:  Q/K/V projection for X[M,2560]
     split/norm/RoPE for token-major rows
     contiguous BF16 K/V cache writes for M rows
     indexer Q/K projection for X[M,2560]
     norm/RoPE/raw-cache writes for M rows
     for t in M in causal order:
         select(prefix position+t)
         attention(t), F16 round
     sigmoid/gate and output projection for M rows
```

The implementation is
[`qwen_vulkan_full_attention_batch_device`](../../ds4.c:62098) and its
executor branch is at [`ds4.c`](../../ds4.c:64122). The candidate uses the
existing production matvec, RMSNorm, RoPE, cache conversion, selector, and
indexed-attention implementations. New row-capable glue is limited to:

- token-major Q/gate split;
- token-major sigmoid-times-attention;
- token-major F32-to-F16/BF16 packing;
- persistent batch scratch buffers and their Vulkan declarations.

The Q6 K/V rows deliberately use the new non-tiled wrapper
`ds4_gpu_matmul_q6_k_notiled_tensor` so a batched row does not silently take a
different Q6 F32 reduction order from scalar production. No QSA weight is
repacked, no FP16 weight materialization is introduced, and no WMMA operation
is present in this campaign.

The experimental path is disabled for a hybrid ring cache and for all
unsupported physical widths. Decode (`M=1`) always remains on the existing
production node.

## 4. Projection inventory and effective shapes

The following table is the exact first-projection inventory for one QSA layer.
The “activation” column describes the production route selected by the
current executor, not a hypothetical future WMMA representation.

| tensor | calls/layer at M=128 | weight | activation/accumulation | M / N / K | old production node | batched treatment |
|---|---:|---|---|---:|---|---|
| `attn_q.weight` | 128 | Q5_K | Q8_K staging, FP32 output | 128 / 12288 / 2560 | Qwen Q5 matvec | one row-batched matvec, then split |
| `attn_k.weight` | 128 | Q6_K | F32 input, FP32 output | 128 / 512 / 2560 | Q6_K F32 rows4 scalar contract | one non-tiled-contract batched matvec |
| `attn_v.weight` | 128 | Q6_K | F32 input, FP32 output | 128 / 512 / 2560 | Q6_K F32 rows4 scalar contract | one non-tiled-contract batched matvec |
| `indexer.q_proj.weight` | 128 | BF16 | F32 input/output | 128 / 512 / 2560 | existing dense F32/BF16 matvec | one batched dense matvec |
| `indexer.k_proj.weight` | 128 | BF16 | F32 input/output | 128 / 128 / 2560 | existing dense F32/BF16 matvec | one batched dense matvec |
| `attn_output.weight` | 128 | Q5_K | Q8_K staging, FP32 output | 128 / 2560 / 6144 | Qwen Q5 matvec | one row-batched matvec |

The Q/K/indexer norms and RoPE operate on the corresponding row counts:
`M*24` Q rows, `M*2` K/V rows, `M*4` indexer-Q rows, and `M` indexer-K
rows. Selector and attention remain `M` ordered operations; this is why the
candidate reduces graph overhead without claiming that the whole QSA layer is
a single dense GEMM.

## 5. Focused numerical gate

The final-gate focused matrix used the same model, raw `alpha` prompts,
temperature 0, seed 42, and direct control/candidate logits comparison.
The complete machine-readable summary is
[`qsa-focused-matrix.tsv`](artifacts/qwen-qsa-batching-20260908/qsa-focused-matrix.tsv).

| M | final path | max_abs | RMS | nonfinite | result |
|---:|---|---:|---:|---:|---|
| 1 | production fallback/decode gate | 0 | 0 | 0 | exact identity |
| 2 | production fallback | 0 | 0 | 0 | exact identity |
| 15 | production fallback | 0 | 0 | 0 | exact identity |
| 16 | batched | 0 | 0 | 0 | exact after warmed control repeat |
| 17 | production fallback | 0 | 0 | 0 | exact identity |
| 31 | production fallback | 0 | 0 | 0 | exact identity |
| 32 | batched | 0 | 0 | 0 | exact |
| 64 | batched | 0 | 0 | 0 | exact |
| 127 | production fallback | 0 | 0 | 0 | exact identity |
| 128 | batched | 0 | 0 | 0 | exact |

For auditability, the exploratory pre-gate `M=127` batched run was not
discarded: it was `max_abs=0.462973`, `RMS=0.0922324`, with the same argmax,
so it forced the final aligned-width guard. The final `M=127` candidate is
the production path and is exact. The exploratory batched `M=31` run was
also exact, but it is no longer selected by the final gate because the
aligned-width contract is intentionally narrower.

An initial cold control occasionally differed from its own warmed rerun
(for example, the first M=16 control differed by `max_abs=0.707988`; the
control rerun and candidate were exact). The same pattern occurred in one
cold 293-token control. Those pairs were rejected as authority evidence
because control-vs-control was not stable; all final conclusions use warmed
repeated controls. The candidate itself was deterministic in the repeats.

The all-layer trace audit covered all 12 QSA layers (`3,7,...,47`) and
positions spanning the 127/128 boundary. Selected IDs and QSA output sums
were equal at every traced position. The raw trace logs are
[`qsa-alltrace-control.log`](artifacts/qwen-qsa-batching-20260908/qsa-alltrace-control.log)
and [`qsa-alltrace-candidate.log`](artifacts/qwen-qsa-batching-20260908/qsa-alltrace-candidate.log).

## 6. Position and boundary tests

The production prompt naturally crossed positions 127/128. The trace showed
identical selected lists at both sides of the boundary. Additional final-gate
logit runs crossed every requested long-context boundary:

| boundary | workload | result |
|---|---:|---|
| 127/128 | `N=240` | exact, `max_abs=0`, `RMS=0` |
| 255/256 | `N=272` | exact, `max_abs=0`, `RMS=0` |
| 511/512 | `N=528` | exact, `max_abs=0`, `RMS=0` |
| 1023/1024 | `N=1040` | exact, `max_abs=0`, `RMS=0` |
| 2047/2048 | `N=2088` | exact, `max_abs=0`, `RMS=0` |

The `N=240` run is physically `M=128 + M=112`; the second batch falls back
because it is not 16-row aligned. The longer runs use aligned `M=128`
batches plus a final fallback tail where required. Their control/candidate
JSON and logs are in the QSA batching artifact directory.

The selector always receives `n_kv=position+t+1`; it is never given the full
physical batch width as visible context. Cache addresses are based on
`position+t`, and the ordered loop prevents token `t+1` from overwriting the
selected scratch used by token `t`.

## 7. GPU work and dispatch reduction

The following is the low-perturbation first-`M=128` profile from the
293-token synthetic authority prompt. It uses the same fixed `ssm_out` winner
on both sides; the profile logs are
[`qsa-batching-control.log`](artifacts/qwen-qsa-batching-20260908/qsa-batching-control.log)
and [`qsa-batching-candidate.log`](artifacts/qwen-qsa-batching-20260908/qsa-batching-candidate.log).

| first physical batch | control: production QSA | candidate: batched QSA | delta |
|---|---:|---:|---:|
| total GPU | 5,998.163 ms | 5,837.503 ms | -2.678% |
| outer QSA GPU | 923.258 ms | 760.188 ms | -17.662% |
| QSA projection | 534.398 ms | 425.971 ms | -20.290% |
| QSA indexer | 73.652 ms | 36.990 ms | -49.777% |
| QSA attention | 138.756 ms | 148.086 ms | +6.724% |
| QSA output | 164.661 ms | 149.138 ms | -9.427% |
| QSA select | 10.083 ms | folded into ordered batch-attention marker | not separately marked |
| GDN `ssm_out` | 306.665 ms | 306.915 ms | +0.082% |
| MoE | 2,800.380 ms | 2,802.143 ms | +0.063% |
| GDN recurrence | 343.251 ms | 342.980 ms | -0.079% |

The attention increase is expected: selector and indexed attention still run
in causal token order. The win comes from removing repeated projection,
normalization, cache-pack, gate, and output graph boundaries.

Host profile and dispatch/barrier evidence for that same first batch:

| metric | control | candidate | delta |
|---|---:|---:|---:|
| batch host total | 7,428.87 ms | 7,304.70 ms | -1.67% |
| total dispatches | 38,949 | 8,469 | -78.26% |
| total barriers | 33,957 | 8,061 | -76.26% |
| QSA projection calls | 1,536 | 12 | one per layer |
| QSA indexer calls | 1,536 | 12 | one per layer |
| QSA output calls | 1,536 | 12 | one per layer |
| selector/attention semantic iterations | 1,536 | 1,536 | intentionally unchanged |

Dispatch count is not the promotion authority; the measured GPU milliseconds
and full-model A/B below are. The dispatch reduction is included to prove
that the graph rewrite actually removed the repeated token-wise boundaries.

## 8. Final full-model A/B (`N=128`)

The final five interleaved pairs used the final aligned-width gate and kept
`ssm_out` WMMA ON in every run. These are internal prefill-profiler values,
not process-startup wall times. The raw records are
[`qsa-final-n128-profile.tsv`](artifacts/qwen-qsa-batching-20260908/qsa-final-n128-profile.tsv);
the per-run profile logs are in the same artifact directory.

| side | min ms | p50 ms | max ms | mean ms | sample SD | mean tok/s | mean GPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| control: ssm_out ON, QSA production | 6,135.210 | 6,141.040 | 6,157.440 | 6,143.696 | 8.397 | 20.8344 | 5,960.853 |
| candidate: ssm_out ON, QSA batched | 5,952.310 | 5,972.280 | 5,973.960 | 5,967.102 | 9.077 | 21.4509 | 5,802.863 |

The incremental candidate gain is `-2.8744%` mean prefill ms and `+2.9595%`
mean prefill tok/s. All five profile pairs returned `rc=0`. A separate set
of five same-build `N=128` logits pairs is stored as
[`qsa-final-n128-timings.tsv`](artifacts/qwen-qsa-batching-20260908/qsa-final-n128-timings.tsv)
and its per-run logits; all five comparisons were exact (`max_abs=0`,
`RMS=0`, no NaN, same temperature-0 one-step greedy continuation and
argmax). The `N=240` multi-batch correctness artifacts are
[`qsa-final-n240-control.json`](artifacts/qwen-qsa-batching-20260908/qsa-final-n240-control.json)
and [`qsa-final-n240-candidate.json`](artifacts/qwen-qsa-batching-20260908/qsa-final-n240-candidate.json).

## 9. Amdahl sanity check

QSA was approximately 15.3% of first-batch GPU time in the control profile.
A 17.7% reduction of that stage predicts a whole-GPU reduction near
`0.153*0.177 = 2.7%`, matching the observed `2.678%` first-batch GPU delta.
The final five-pair internal profile measured `-2.874%` full-prefill host time
and `-2.650%` mean GPU time. This is the expected scale for a structural
optimization of a roughly 15% stage, not an implausible 20–50% whole-model
claim.

## 10. Resident memory and load-time cost

At the default physical capacity (`batch_cap=128`), the new token-major QSA
intermediates occupy:

```text
batch_qsa_full_q_proj       6,291,456 B
batch_qsa_q + gate/out/gated 12,582,912 B
batch_qsa_k + v               524,288 B
batch_qsa_index_q             262,144 B
batch_qsa_index_k + raw       131,072 B
total                        19,791,872 B = 18.875 MiB
```

These are persistent session scratch allocations, not per-prefill
allocations. There is no QSA weight repack, no added GGUF artifact, no
FP16-weight cache, and no repack work in the timed prefill path. The existing
Q6 `ssm_out` cache remains the only WMMA weight cache. The candidate adds no
decode allocation or decode behavior.

## 11. WMMA follow-up status (separate decision)

Batching is now proven correct/profitable, so batched shapes are visible for
a future WMMA campaign. No WMMA kernel was implemented or integrated here;
there is therefore no exact-shape WMMA microbench, no new final ACO ISA, and
no WMMA promotion decision in this handoff.

The ranking is:

1. `indexer.q_proj`: BF16 weight, `M=128,N=512,K=2560`; largest dense
   batched QSA candidate, but its F32 activation contract must be measured
   before any conversion is accepted.
2. `indexer.k_proj`: BF16 weight, `M=128,N=128,K=2560`; same family, smaller
   work.
3. `attn_k`/`attn_v`: Q6_K, `M=128,N=512,K=2560`, but Q6_K × F32 rather than
   the proven Q6_K × Q8_K `ssm_out` contract; do not force the old WMMA path.
4. `attn_q` and `attn_output`: Q5_K × Q8_K and explicitly excluded by the
   rejected Q5 WMMA campaign.

The final ACO/ISA requirement is intentionally **N/A** for this handoff:
there is no new `v_wmma_*` candidate to capture. The existing `ssm_out`
WMMA implementation was not modified.

## 12. Promotion decision

### QSA batching

**PROMOTE as experimental opt-in only.** The graph rewrite is exact on the
final supported widths, exact at the model level for `N=128` and the tested
multi-batch `N=240`, lowers QSA GPU time and dispatch/barrier work, produces a
reproducible incremental full-model gain, preserves the `ssm_out` control,
and leaves decode unchanged. Keep the aligned-width fallback until a
separate tail kernel proves `M=127` and other awkward widths.

### QSA WMMA

**NOT RUN / NOT PROMOTED.** Batching and WMMA remain independent decisions.
The next campaign must hard-stop on the exact-shape microbench before model
integration.

## 13. Cumulative versus incremental gain

The authoritative incremental result of this campaign is measured against the
current `ssm_out` winner:

```text
QSA batching over ssm_out-WMMA control: +2.9595% tok/s (N=128)
```

The preceding `ssm_out` campaign measured `+4.595%` full-model prefill
against the original non-WMMA production baseline. That original-baseline
run was not repeated here. A simple compounded estimate would be about
`+7.69%`, but it is not a new authority measurement and must not be confused
with the `+2.9595%` incremental result above.

## 14. Exactly one next recommendation

**Run one exact-shape WMMA microbench for batched `indexer.q_proj`
(`M=128,N=512,K=2560`, BF16 weight) with `ssm_out` WMMA still ON, and stop
without integration if speedup is `<=1.10x` or if the numerical contract is
not exact.**
