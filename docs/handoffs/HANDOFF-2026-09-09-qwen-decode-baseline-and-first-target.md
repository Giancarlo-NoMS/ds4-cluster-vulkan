# HANDOFF — Qwen single-token decode baseline and first target

Date: 2026-09-09
Scope: single-node Qwen Vulkan decode (`M=1`), steady-state generation only.

## Executive result

The prefill stack was not changed.  This campaign measured generation after a
completed prefix, with the first generated token excluded from the steady-state
rate.  The exact frontier positions were `128`, `512`, `2048`, and `8192`, and
each frontier generated 32 greedy tokens (`31` steady-state samples).  The
benchmark returned `rc=0` and the Vulkan executor remained GPU-only.

The measured steady-state decode authority is:

| context frontier | steady tok/s | steady ms/token | first-token ms (excluded) | host profile p50 ms/token | GPU leaf-sum mean ms/token* |
|---:|---:|---:|---:|---:|---:|
| 128 | 10.38 | 96.34 | 106.984 | 96.96 | 71.711 |
| 512 | 11.50 | 86.96 | 98.201 | 86.51 | 76.803 |
| 2048 | 8.82 | 113.38 | 126.297 | 114.37 | 101.235 |
| 8192 | 9.32 | 107.30 | 106.281 | 105.89 | 101.532 |

`*` The GPU leaf sum is the sum of reported leaf timestamp values used for
stage ranking.  It is deliberately not treated as an additive wall-time
model: queue waits, host preparation, and marker/submit semantics make it
differ from the per-token wall profile.

The 31 steady profile samples also give the requested distribution (the
throughput columns are the inverse of each per-token profile sample; the CSV
`gen_steady_tps` remains the end-to-end throughput authority):

| context | wall min/p50/max (ms) | wall mean ± SD (ms) | inverse tok/s min/p50/max | inverse tok/s mean ± SD |
|---:|---:|---:|---:|---:|
| 128 | 84.35 / 96.96 / 106.89 | 96.765 ± 4.850 | 9.355 / 10.314 / 11.855 | 10.334 ± 0.518 |
| 512 | 82.08 / 86.51 / 98.12 | 87.252 ± 3.183 | 10.192 / 11.559 / 12.183 | 11.461 ± 0.418 |
| 2048 | 105.51 / 114.37 / 126.11 | 113.608 ± 5.048 | 7.930 / 8.744 / 9.478 | 8.802 ± 0.391 |
| 8192 | 105.55 / 105.89 / 114.75 | 107.199 ± 3.066 | 8.715 / 9.444 / 9.474 | 9.328 ± 0.267 |

The queue submit itself is only `0.03–0.05 ms/token`.  Subtracting the
reported leaf sum from the host profile gives a non-additive residual of about
`25.1`, `10.4`, `12.4`, and `5.7 ms` at the four frontiers respectively; it is
reported as a residual/upper bound for host and scheduling work, not as a
measured standalone CPU-overhead kernel.

The first decode target is **QSA indexed online attention at long context**.
It is the only leaf that grows from `2.318 ms` at context 128 to about
`32.44 ms` at contexts 2048/8192, reaching approximately `32%` of the measured
GPU leaf sum.  At context 512 it is already `8.411 ms` / `10.95%` of the leaf
sum.  This is a decode-specific target; the prefill ordered-batching path is
not selected at `M=1`.

No candidate was integrated in this campaign.  The existing PIPE2 and online
GQA2 alternatives were previously rejected/quarantined and are not reopened.
The current production online shader remains unchanged.  The next campaign
must build one new M=1 K/V traversal hypothesis and clear the exact-shape
microbench gate before any model A/B.

All artifacts are under
[`artifacts/qwen-decode-20260909`](artifacts/qwen-decode-20260909).

## 1. Steady-state decode methodology

The authority command was:

```text
DS4_QWEN_PROFILE=1 DS4_VK_TS=1 DS4_VK_COUNT_DISPATCHES=1 \
DS4_VK_TIME_SUBMIT=1 timeout 1800 ./ds4-bench --vulkan \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/\
Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  --prompt-file speed-bench/promessi_sposi.txt \
  --ctx-start 128 --ctx-max 8192 --ctx-alloc 8257 \
  --step-mul 4 --gen-tokens 32 \
  --csv docs/handoffs/artifacts/qwen-decode-20260909/context-sweep.csv
```

The tool completed prefill before each frontier, then entered greedy
temperature-zero generation.  The CSV `gen_steady_tokens=31` is the authority
sample count; `gen_first_ms` is reported separately and is not mixed into
steady-state throughput.  The log verifies the generated positions:

```text
128..159, 512..543, 2048..2079, 8192..8223
```

The benchmark was run with all current production defaults enabled.  The
historical invalid `reprofile-current/qsa-online-ab/` runs that produced a
137-token prompt were not used.

The build was refreshed with `make vulkan -j2`; compilation and linking
completed successfully.  The compiler emitted only pre-existing unused-function
and parentheses warnings.

## 2. Current decode production-selector audit

The following table is from the current selectors and the decode path in
`ds4.c`/`ds4_vulkan.c`, cross-checked against the runtime path-selection lines
and shader histogram in `context-sweep.log`.

| optimization | prefill condition | `M=1` selected path | active in decode? |
|---|---|---|---|
| GDN `ssm_out` INT8-WMMA | Q6_K contract, `n_tokens >= 128`, aligned 16-row tiles; `ds4.c:53131` | `vk_matvec_q6_k_rows4_spv` (M1 DP4); WMMA guard is false | **no** |
| GDN recurrence col4 | `n_tokens > 1` in `ds4_vulkan.c:7430` | `vk_gdn_recurrence_decode_spv` | **no** |
| QSA frontend batching | `16 <= n_tokens <= 128`, multiple of 16, non-hybrid; `ds4.c:62395` | `qwen_vulkan_full_attention_device()` token path | **no** |
| QSA ordered selector/attention batching | same aligned gate plus 24Q/2KV/256 BF16; `ds4.c:62485` | one reusable `qsa_selected_gpu`, selector then online attention per token | **no** |
| routed IQ3 rows4 | IQ3_XXS selected-row contract, no M threshold | selected IQ3 rows4 shader | **yes** |
| routed IQ2 decode-reuse | exact prefill contract and `n_tokens >= 16`; `ds4_vulkan.c:4835` | selected IQ2 rows4 packed-activation path | **no** |
| routed IQ4 transient WMMA | exact contract and `n_tokens >= 16`; `ds4_vulkan.c:4852` | selected IQ4 rows4 packed dot4 path | **no** |
| shared Q5 batch reuse | `16 <= n_tokens <= 128`, `n_tokens % 4 == 0`; `ds4.c:56138` | `vk_shared_gate_up_q5_k_swiglu_split_weights_spv` | **no** |
| router F32 rows4 | `n_tokens >= 4`, 2560->512 exact batch contract; `ds4_vulkan.c:521` | `vk_matvec_f32_spv`, then device parallel top-10 selector | **no** |

The runtime log confirms the intended M=1 fallbacks, including:

```text
vk_gdn_recurrence_decode_spv
vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act_spv
vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv
vk_shared_gate_up_q5_k_swiglu_split_weights_spv
vk_matvec_f32_spv
vk_qwen_attention_indexed_online_spv
```

The router is device-resident in this executor (`512-expert top-10` and
selected bodies remain on device); no host router readback was inserted in the
authority run.  The normal non-executor bridge still has a CPU top-k/readback
fallback, but it is not the measured path here.

## 3. Current QSA graph and exact decode contract

Qwen4Exp has 48 layers and `full_attention_interval=4`, so there are 12 QSA
layers.  The model metadata and `ds4_qwen4exp.c` agree on:

```text
query heads       24
KV heads          2
head dimension    256
indexer heads     4
indexer head dim  128
nominal top-k     2048
compression       4 raw cells/block
selected cap      2048 + 4 - 1 = 2051
cache             BF16 K and BF16 V
```

For one generated token at absolute position `p`:

```text
n_kv       = p + 1
n_selected = min(n_kv, 2051)
```

`qwen_vulkan_full_attention_device()` first produces the current Q/K/V and
index rows, writes the cache row, runs the exact selector into one reusable
selected-list scratch buffer, executes the proven indexed online shader, and
rounds the output.  At `M=1`, token `t` does not share the selected buffer with
another in-flight token, so there is no batching opportunity from the prefill
ordered graph.  Causal clipping is represented by `n_kv` and must remain exact.

The online shader has one independent `(m,l,O)` state per query-head
workgroup.  It reads the selected IDs in order, loads BF16 K/V, converts to
F32 at the existing point, performs the existing online softmax update, and
writes the `24 x 256` output.  No shared softmax state is used across heads or
tokens.

## 4. Decode GPU decomposition

The stable 31-token timestamp averages are below.  Percentages use the sum of
the measured leaves at that context; they are for ranking, not a replacement
for end-to-end wall time.

| leaf | ctx 128 ms (%sum) | ctx 512 ms (%sum) | ctx 2048 ms (%sum) | ctx 8192 ms (%sum) |
|---|---:|---:|---:|---:|
| routed MoE total | 24.891 (34.7%) | 24.747 (32.2%) | 24.795 (24.5%) | 24.751 (24.4%) |
| GDN / other recurrent (`attn_gdn`) | 22.598 (31.5%) | 21.968 (28.6%) | 22.030 (21.8%) | 21.884 (21.6%) |
| HC attention + FFN | 11.745 (16.4%) | 11.549 (15.0%) | 11.578 (11.4%) | 11.518 (11.3%) |
| QSA indexed online attention + round | 2.318 (3.2%) | 8.411 (11.0%) | 32.463 (32.1%) | 32.435 (31.9%) |
| QSA frontend projections | 4.153 (5.8%) | 4.134 (5.4%) | 4.128 (4.1%) | 4.137 (4.1%) |
| final logits | 3.424 (4.8%) | 3.399 (4.4%) | 3.405 (3.4%) | 3.401 (3.3%) |
| QSA output | 1.277 (1.8%) | 1.271 (1.7%) | 1.285 (1.3%) | 1.282 (1.3%) |
| QSA indexer | 0.513 (0.7%) | 0.512 (0.7%) | 0.511 (0.5%) | 0.510 (0.5%) |
| QSA selector | 0.090 (0.1%) | 0.169 (0.2%) | 0.358 (0.4%) | 0.975 (1.0%) |

The QSA online values are the current production shader only.  The focused
baseline samples (31 steady tokens) have these p50 values:

| context | selected count | online attention p50 | selector p50 |
|---:|---:|---:|---:|
| 128 | 129 | 2.31 ms | 0.09 ms |
| 512 | 513 | 8.39 ms | 0.17 ms |
| 2048 | 2049 | 32.47 ms | 0.36 ms |
| 8192 | 2051 (capped) | 32.43 ms | 0.98 ms |

The attention cost follows the selected-list length until the 2051 cap; the
selector continues to inspect the growing raw index prefix.  This is the
context-sensitive decode hotspot that prefill profiles could not reveal.

## 5. Dispatch, barrier, and submission accounting

For one steady generated token, the host profile reports:

| context | total dispatches | barriers | host profile mean | host p50 |
|---:|---:|---:|---:|---:|
| 128 | 2325 | 1953 | 96.765 ms | 96.96 ms |
| 512 | 2349 | 1977 | 87.252 ms | 86.51 ms |
| 2048 | 2373 | 2001 | 113.608 ms | 114.37 ms |
| 8192 | 2397 | 2025 | 107.199 ms | 105.89 ms |

The representative context-512 window breaks down as:

| family | aggregate dispatches | aggregate barriers | notes |
|---|---:|---:|---|
| routed MoE | 768 | 672 | 48 layer calls; selected IQ2/IQ4, shared, router, reduction |
| GDN | 431 | 287 | 36 decode recurrence layers plus projections/conv/epilogues |
| QSA total leaves | 288 | 252 | 12 layers: frontend, indexer, selector, online attention, round, output |
| all remaining stages | 838 | 762 | HC, PLE, logits, embedding, residual/glue |

At context 8192 the QSA selector grows to 96 timestamped dispatches and the
QSA aggregate becomes 360 dispatches/324 barriers; the online shader remains
12 invocations plus the output-round work.  The queue-submit cost is only about
`0.03–0.05 ms` in the steady windows; the large `wait` is the completed GPU
work, not a CPU submission delay.  Therefore a dispatch-count reduction is not
by itself a target—the indexed attention leaf must fall materially.

## 6. Memory-traffic accounting (diagnostic lower bounds)

The values below are model-byte touches if every selected body is fetched once;
they are not a claim that the cache hierarchy actually fetches every byte from
external DRAM.  They are useful for comparing M=1's lack of cross-token reuse.

| family | contract and calculation | approximate bytes/token |
|---|---|---:|
| routed IQ2 gate/up | IQ2_XS row `10 * 74 = 740 B`; `2 * 640` rows/expert, 10 selected experts, 47 layers | 445.2 MB (424.6 MiB) |
| routed IQ4 down | IQ4_NL row `20 * 18 = 360 B`; `2560` rows/expert, 10 experts, 47 layers | 433.2 MB (413.1 MiB) |
| shared Q5 gate/up | Q5_K row `10 * 176 = 1760 B`; two `640`-wide matrices, 47 layers | 105.9 MB (101.0 MiB) |
| shared Q8_0 down | Q8_0 row `20 * 34 = 680 B`; `2560` rows, 47 layers | 81.8 MB (78.0 MiB) |
| router F32 | `2560 * 512 * 4 B`, 48 layers | 251.7 MB (240.0 MiB) |
| QSA BF16 K/V, ctx 2048 | `12 * 2049 * 2 * 256 * 2 B * 2 (K,V)` | 50.4 MB (48.0 MiB) |
| QSA BF16 K/V, cap 2051 | same with selected cap | 50.4 MB (48.1 MiB) |
| raw QSA index cache, ctx 2048 | `12 * 2049 * 128 * 4 B` | 12.6 MB (12.0 MiB) |
| raw QSA index cache, ctx 8192 | `12 * 8193 * 128 * 4 B` | 50.3 MB (48.0 MiB) |

The unique-weight lower bound already exceeds 1.3 GB/token before GDN and QSA
projection weights.  At roughly 0.09–0.11 s/token this does not prove external
bandwidth saturation on the Radeon 780M; the observed work also contains
indirection, decode, reduction, and thousands of synchronization points.  The
important decode distinction is that the large-M prefill reuse paths are not
eligible: most routed experts have one row in this path.

## 7. Context-scaling classification

| stage | 128 → 512 | 512 → 2048 | 2048 → 8192 | classification |
|---|---:|---:|---:|---|
| QSA online attention | 2.318 → 8.411 ms | 8.411 → 32.463 ms | 32.463 → 32.435 ms | `O(min(n_kv,2051))`, then capped |
| QSA selector | 0.090 → 0.169 ms | 0.169 → 0.358 ms | 0.358 → 0.975 ms | grows with raw prefix/block count |
| QSA indexer frontend | 0.513 → 0.512 ms | 0.512 → 0.511 ms | 0.511 → 0.510 ms | `O(1)` per token |
| QSA projections/output | approximately constant | approximately constant | approximately constant | `O(1)` model-weight work |
| routed MoE | 24.891 → 24.747 ms | approximately constant | approximately constant | `O(1)` with context |
| GDN | 22.598 → 21.968 ms | approximately constant | approximately constant | recurrent update is `O(1)` per token |
| HC attention/FFN | approximately constant | approximately constant | approximately constant | `O(1)` per token |
| logits | approximately constant | approximately constant | approximately constant | `O(1)` |

The long-context QSA attention leaf is therefore not a marker artifact: its
12 online shader invocations grow from about 0.17–0.21 ms each at context 128
to about 2.70 ms each at context 2048/8192, in proportion to the selected
list.

## 8. Decode hotspot ranking and Amdahl opportunity

The ranking below uses the measured GPU leaf time, not prefill milliseconds.
The opportunity column is deliberately a bound/decision aid, not a claimed
speedup.

| target | measured share | context sensitivity | candidate opportunity | risk / portability |
|---|---:|---|---|---|
| QSA indexed online attention | 11.0% at 512; 32.0% at 2048/8192 | grows with selected K/V rows, caps at 2051 | a 1.5x stage reduction would remove roughly 5.5% of the leaf sum at ctx512 or 10.7% at ctx2048; requires a new exact M1 traversal | **first target**; graph/cache-level and likely Q4_K_XL reusable |
| routed MoE (IQ2/IQ4 + shared) | 24–35% | `O(1)` context, M1 selected experts | even a 1.3x aggregate improvement is potentially 7–9% of leaf sum, but requires a new single-row expert architecture | mixed Q2-specific formats; high implementation risk |
| GDN decode projections/recurrence | 22–32% | `O(1)` context | substantial theoretical Amdahl share, but current M1 kernels are already specialized and stateful | recurrence/quant contracts; partly reusable, but not a safe first target |
| HC attention + FFN | 11–16% | `O(1)` context | regular Q8/F32 kernels, but no measured superior M1 candidate | architecture-level and Q4 reusable; medium risk |
| QSA projections | 4–6% | `O(1)` context | below preferred 10% decode share; prefill WMMA/Q5 branches are closed | Q5-specific; not first |
| logits | 3–5% | `O(1)` | too small for a complex rewrite | Q4-specific output path |

The first target satisfies the campaign's `>=10%` preference at useful
contexts and is the only stage whose measured cost changes by an order of
magnitude with context.  A short-context-only optimization of IQ2/IQ4 would
not address this new dominant regime.

## 9. Current QSA ACO authority

The actual production decode shader is
`vk_qwen_attention_indexed_online_spv`, captured in
`artifacts/qsa-online-softmax-20260905/`:

| resource | value |
|---|---:|
| Wave | Wave32 (subgroup size 32) |
| SGPR / VGPR | 108 / 64 |
| LDS / scratch | 0 B / 0 B |
| spills | 0 |
| instructions | 1153 |
| code size | 6048 B |
| VMEM / SMEM | 48 / 37 |
| VALU / SALU / VOPD | 483 / 184 / 18 |
| resident subgroups/SIMD | 16 |

The current shader already has an excellent occupancy/resource envelope.  No
new candidate shader was built in this campaign, so there is no new ACO or
`v_wmma_*` claim.  The current M1 histogram confirms this shader, not the
prefill batch shader, is the long-context authority.

Previously rejected alternatives are intentionally not used as candidates:

- online GQA2 changes the one-head arithmetic/ownership and is closed;
- PIPE2 lookahead was captured and lost the exact selected-slot microbench,
  with more loads/instructions and no useful wait hiding;
- the prefill ordered-batching shader requires `M>=16` and cannot serve M1.

## 10. Exact M=1 baseline microbench

The context sweep itself is an exact real-shape production microbench: the
online shader ran 31 steady repetitions at each selected count.  Its p50 was:

| `n_selected` | real position/context | production online p50 | repetitions | output status |
|---:|---:|---:|---:|---|
| 129 | position 128 | 2.31 ms | 31 | finite; greedy run completed |
| 513 | position 512 | 8.39 ms | 31 | finite; greedy run completed |
| 2049 | position 2048 | 32.47 ms | 31 | finite; greedy run completed |
| 2051 | position 8192 (cap) | 32.43 ms | 31 | finite; greedy run completed |

No production-vs-candidate microbench was run because the only existing
alternatives are closed/rejected and no new decode hypothesis was implemented.
This is an intentional hard stop, not a missing measurement: integrating a
known-losing PIPE2/GQA2 variant would violate the campaign rules.  The next
QSA campaign must create one new candidate, measure these exact four shapes
with at least five clean repetitions, and reject it at `<=1.10x` before any
model run.

## 11. Correctness and validity

This was a baseline-only campaign, so no candidate trajectory gate was
required.  The benchmark completed all requested generation at all four
frontiers with finite outputs and deterministic greedy sampling.  The logs
contain no CPU fallback, `VK_ERROR_DEVICE_LOST`, GPU reset, ring timeout,
GPUVM page-fault, or submission-ENOMEM signature.

The before/after kernel-log diff adds only the normal teardown line:

```text
amdgpu ... VM memory stats for proc ds4-bench ... is non-zero when fini
```

No fault/reset line accompanies it; it is retained in the artifact for audit.
There was no model or shader source change in this campaign.

## 12. MTP / speculative decoding feasibility

The three-shard GGUF inventory was checked with
`tests/qwen4exp_gguf_inventory --metadata --names`.  It reports the Qwen4Exp
metadata (`48` layers, `512` experts, top-10, 24Q/2KV/256) but no `mtp.*`,
`draft.*`, or next-token-head tensor names and no MTP metadata keys.  The ds4
loader has generic MTP/DSpark detection (`ds4.c:3156`, `model_dspark_summary`)
and legacy `--mtp` support for other model families, but this Qwen GGUF does
not expose the required auxiliary tensors.  No MTP runtime graph was added.

MTP remains a possible future campaign only with a separate support GGUF or
new artifact.  It would need draft-head loading, candidate verification,
accept/reject state handling, additional model bytes, and a trajectory harness;
it must not be mixed with the first M1 kernel A/B.

## 13. Q4_K_XL portability

The selected first target is QSA graph/cache/attention scheduling over BF16
K/V and exact selector metadata.  It does not depend on IQ2, IQ3, IQ4, Q5, or
Q6 weight bytes.  A future Q4_K_XL model with the same QSA tensor geometry can
reuse the target architecture unchanged; only the Q/K/V frontend projection
kernels and cache population may differ.  This is preferable to a routed IQ2
or IQ4 single-row format rewrite whose benefit would be Q2-specific.

## 14. Promotion / rejection decision

There is no new production candidate to promote.  The current prefill and M1
defaults remain frozen.  The QSA indexed-online target is **selected for the
next decode campaign**, but this campaign deliberately stops before coding:

1. context scaling proves the target is large enough;
2. the proven online shader already has good occupancy;
3. GQA2/PIPE2 are not valid shortcuts;
4. any new candidate must preserve one independent online state per query head
   and exact selected traversal/causal limits;
5. the candidate must first win the exact M1 microbench and project at least
   2% whole-decode improvement.

## 15. Exactly one next recommendation

**Implement one decode-only QSA indexed-online K/V traversal candidate that
keeps the existing one-query-head/Wave32 `(m,l,O)` arithmetic and BF16 ABI,
but changes only the per-head K/V load scheduling (for example, a verified
vector/coalesced tile-load form).**

Benchmark it at the real `n_selected={129,513,2049,2051}` points with five
clean repetitions and exact output comparison.  Do not use GQA2, score-LDS,
PIPE2 lookahead, approximate softmax, or FP16 accumulation.  If it is not
`>1.10x` at the useful long-context points or does not project `>=2%` whole
decode gain, close this branch and re-rank M1 routed MoE versus GDN decode.
