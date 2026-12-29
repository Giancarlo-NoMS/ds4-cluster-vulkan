# HANDOFF 2026-09-13 — Qwen prefill: oracle round 3

Status: **two promotions (QSA indexer BF16 token tile, bit-exact; IQ4 down
transient INT8-WMMA threshold 16 -> 8, bit-exact), two architectural campaigns
conclusively closed (maskless KQ: not applicable; predequant BF16 shadow:
dominated by the existing transient INT8 WMMA), and the large-batch question
answered against FULLCHUNK.**  Zero GPU faults; one model-resident process at
a time; every Vulkan run bracketed by `scripts/vk-session-snapshot.sh`.

Artifacts: `docs/audits/artifacts/qwen-oracle-round3-20260913/` (+ round-2
dir for baselines).  Plan entry: `plan_qwen.md` §143.25.

## 1. Fresh starting profile (same session, before round-3 changes)

chunk M=128 ctx2048, promoted round-2 defaults (`moe-th-moeth4` /
`ab-bf16-off1.log`):

| stage | ms/chunk | | stage | ms/chunk |
|---|---:|---|---|---:|
| **TOTAL GPU** | **2257–2262** | | `batch_attn_qsa` | 171.8 |
| `batch_moe` | 1337.0 | | — idx q_proj (BF16) | 34.9 |
| — down (IQ4_NL) | 674.4 | | — idx k_proj (BF16) | 2.26 |
| — gate/up (IQ2/IQ3) | 557.9 | | — batched indexer | 37.5 |
| — router + shared | 100.4 | | HC mixers attn+ffn | 195.1 |
| `batch_attn_gdn` | 530.8 | | HC combines | 9.9 |
| — qkv / ssm_out / control / recurrence | 180.9 / 131.0 / 109.9 / 102.6 | | PLE GPU | 7.3 |

Authority (story ctx2048, fixed token, 32 gen): **53.80 / 53.84 t/s**,
decode 15.5–15.8.  Host overhead ~5–8% per chunk.

## 2. Phase 1 — QSA indexer BF16 token tile (PROMOTED, bit-exact)

Problem: `indexer.q_proj` BF16 [2560→512] and `indexer.k_proj` [2560→128]
fell through to `ds4_gpu_matmul_bf16_tensor`, one wave per (row, token):
every BF16 weight row re-read from DRAM once per token (113 GB/s effective
weight bandwidth at M=128).

Shader `vulkan/shaders/vk_matvec_bf16_tiled.comp` — adaptation of the proven
`vk_matvec_f16_tiled.comp` to BF16 weights, with `TR`/`RR` specialization
constants.  Per (row, token) the accumulation is identical to the generic
kernel (same lane→K mapping, same `dot(bf16x4, xvec4)` order over 128-wide
groups, same scalar tail, same `subgroupAdd(32)`), so the output is
bit-identical by construction.

Exact-shape island [2560→512] M=128 (`island-bf16-tiled.log`):

| geometry | ms | speedup | exact |
|---|---:|---:|---|
| generic (control) | 2.9625 | 1.00× | — |
| **RR=4 TR=8 (default)** | **0.5095** | **5.82×** | 65536/65536, max_abs=0 |
| RR=4 TR=16 | 0.5321 | 5.57× | max_abs=0 |
| RR=2 TR=16 | 0.6462 | 4.59× | max_abs=0 |
| RR=2 TR=32 | 0.7104 | 4.17× | max_abs=0 |
| RR=1 TR=32 | 0.8848 | 3.35× | max_abs=0 |
| RR=2 TR=64 | 1.8057 | 1.64× | max_abs=0 |

Whole-model interleaved A/B (ctx2048, `ab-bf16-off{1,2}` vs `on{1,2}`):

| stage | off | on |
|---|---:|---:|
| `batch_qsa_idx_q_proj` | 34.99 / 34.85 | **4.96 / 4.86** |
| `batch_qsa_idx_k_proj` | 2.26 | 1.15 |
| `batch_qsa_batched_indexer` | 37.5 | **6.4** |
| `batch_attn_qsa` | 172.0 | **140.2** |
| TOTAL GPU | 2258–2262 | **2222.6–2226.8** |
| prefill t/s | 53.73 / 53.80 | **54.36 / 54.32** |

Correctness: greedy argmax stream byte-identical to the round-2 baseline at
ctx2048 and ctx8192 (`bf16-greedy2k.log`, `bf16-greedy8k.log`); decode
unchanged; rc=0; zero faults.  Rollback `DS4_QWEN_BF16_TILED=0`, geometry
`_RR`/`_TR`, report line names the active tile.

Post-promotion reprofile (`ab-bf16-on1.log`): TOTAL 2222.6 ms; `batch_moe`
1334.1 (down 673.3, gate/up 555.7), GDN 529.7, QSA 140.2, HC mixers 195.6,
combines 9.9, shared 70.8.

## 3. Phase 2 — maskless KQ audit: NOT APPLICABLE (closed)

Searched the production graph, not names:

* `ds4.c` Qwen region 63300–66200: **zero** occurrences of `mask`.
* Qwen attention/selector/indexer shaders (`vk_qwen_attention_indexed_online_batch_h4`,
  `vk_qwen_qsa_select_batch`, the opt-in dense WMMA candidate): **zero**.
* The only "masking" is a store-side predicate in
  `vk_indexer_scores_batch.comp`: cells with
  `comp >= (pos0 + t + 1)/ratio` are stored as −INF in the model's own
  indexer score matrix `[n_tokens][n_comp]`.  That matrix is required model
  computation (lightning indexer), not a KQ mask.
* The attention consumer iterates `selected[token][slot]` bounded by
  `counts[token]`; it never re-checks causality because the selector already
  excluded invisible cells.

Verdict: ds4 materializes no dense causal/KQ mask; nothing to remove.  No
implementation, no measurement.

## 4. Phase 3A — predequant BF16/F16 shadow economic curve (CLOSED, dominated)

Island `island-predequant.log`: routed down shape [640→2560] IQ4_NL, one
expert, 900 KiB IQ4 weights, 3200 KiB BF16 shadow, `m_e` sweep.  Conversion
kernel `vk_qwen_iq4_nl_dequant_bf16.comp` (one invocation per block, RNE).

| m_e | control dense IQ4×Q8_0 | dequant | BF16 GEMM | total | vs dense | conv GB/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.1871 | 0.0717 | 0.0607 | 0.1169 | 1.60× | 58.5 |
| 2 | 0.3243 | 0.0760 | 0.1028 | 0.1442 | 2.25× | 55.3 |
| 4 | 0.5958 | 0.0758 | 0.1606 | 0.2001 | 2.98× | 55.4 |
| 8 | 1.1424 | 0.0758 | 0.0881 | 0.1370 | 8.34× | 55.4 |
| 16 | 2.2773 | 0.0758 | 0.1354 | 0.1736 | 13.1× | 55.4 |
| 32 | 4.4610 | 0.0759 | 0.2007 | 0.2478 | 18.0× | 55.3 |
| 64 | 9.1741 | 0.0785 | 0.3331 | 0.3706 | 24.8× | 53.5 |
| 128 | 17.9126 | 0.0829 | 0.5992 | 0.6564 | 27.3× | 50.7 |

That control is the **dense** IQ4_NL×Q8_0 kernel, i.e. a strawman.  The real
competitor is the production path: `qwen_moe_iq4_small_pipeline` rows16
grouped for small experts plus **transient INT8-WMMA** for m_e ≥ 16
(threshold 16), which transiently dequantizes inside the GEMM and never
materializes a shadow.  The existing island `island-transient-wmma.log`
measures both at the same shape:

| m_e | production grouped p50 | transient INT8 WMMA p50 | speedup |
|---:|---:|---:|---:|
| 8 | 0.1263 | 0.1139 | 1.11× |
| 16 | 0.2377 | 0.1149 | 2.07× |
| 32 | 0.4605 | 0.1539 | 2.99× |
| 64 | 0.9153 | 0.2603 | 3.52× |
| 128 | 1.8284 | 0.4709 | 3.88× |

**Verdict: the materialized BF16 shadow loses at every m_e** (total
0.137/0.174/0.248/0.656 vs 0.114/0.115/0.154/0.471 at m_e = 8/16/32/128),
and no FP16 variant can recover the 3.2 MiB/expert shadow traffic plus a
separate conversion pass on a part whose FMA BF16 path already trails the
in-kernel INT8 matrix path.  No real-graph wiring, no cache design: Phase
3B/3C are not justified.  This is the same conclusion the oracle reached for
a different reason (their sparse path broke even because dense WMMA was
fast) — on GFX1103 the existing transient dequant is the better
architecture.

## 5. Phase 3B/3C — real-graph predequant: NOT REACHED (not justified)

Documented above.  No bounded-shadow cache was built; no threshold was
wired.

## 6. Phase 4/5 — HC glue: audited, deferred (not rejected)

Dataflow per mixer call (2/layer, 96/chunk at M=128, hc_dim=10240):

1. `batch_hc_norm` rms_norm over 4×2560 streams → F32 [128×10240] (19.3 ms).
2. Q8_0 staging/reconstruct for the down GEMM (inside `hc_attn_q8_down`
   31.5 ms).
3. `batch_hc_down` [10240→320] Q8 token tile (63.6 ms) → rank-320.
4. `batch_hc_low` silu_scale + Q8 reconstruct (0.6 ms).
5. `batch_hc_up` [320→10240] Q8 token tile (95.5 ms) → F32 wide 5.24 MiB.
6. `batch_hc_tail` reduce_rows over the 4 streams (norm×sigmoid(up), 17.9 ms)
   reads 2×5.24 MiB and writes 1.31 MiB.
7. `hc_combine_*` residual combine (9.9 ms).

* E2 (up epilogue + tail) requires one workgroup to own all four stream rows
  for a given `d`; the promoted up GEMM's rows are stream-major
  (`row = stream*n_embd + d`), so rows 2560 apart are different workgroups.
  Fusing means re-interleaving the up weight rows (`row = d*n_hc + stream`)
  — a one-time weight permutation plus an `RR`/`TR` re-justification, i.e.
  beyond the "epilogue only, preserve RR/TR" scope.  Deferred.
* E1 (combine + residual + rms_norm) is scope-clean (one fused pass over the
  2560-wide residual) but the visible ceiling is ~20–30 ms/chunk (≤1.3%);
  it is the recommended next experiment's fallback, not this session's.
* Precision/stream audit (Phase 5): the wide F32 norm/up buffers are
  *consumed as F32* by the tail and combine kernels; there is no existing
  16-bit copy to reuse, so a BF16/F16 stream is an explicit numerical
  contract change with no transparent removal.  Not pursued.

## 7. Precision-contract changes, separated

| change | type | status |
|---|---|---|
| BF16 indexer token tile | **bit-exact** (max_abs=0, 65536/65536; greedy identical) | promoted |
| IQ4_NL→BF16 shadow + BF16 GEMM | explicit numerical contract (BF16 rounds each F32 dequantized weight; F32 activations instead of Q8_0) | **rejected** (dominated) |

No other precision was changed.  Decode path untouched.

## 8. Final ACO for promoted kernels (RADV/ACO)

`isa-bf16/`:

| resource | `qwen_bf16_tiled` RR=4 TR=8 (promoted) | `vk_matvec_bf16` (control) | `vk_qwen_iq4_nl_dequant_bf16` |
|---|---:|---:|---:|
| SGPR / VGPR | 108 / **64** | 108 / 64 | 108 / 64 |
| spilled SGPR / VGPR | 0 / 0 | 0 / 0 | 0 / 0 |
| LDS | 0 B | 0 B | 0 B |
| subgroups/SIMD | 16 | 16 | 16 |
| code size / instructions | 8348 B / 1720 | 572 B / — | 2968 B / 506 |
| VALU / SALU | 622 / 579 | — | 342 / — |
| VMEM | 49 | — | 26 |

The tile keeps 32 accumulators + 4 weight vec4s inside 64 VGPRs at full
occupancy; the win is purely work-decomposition (weight row read once per
8-token tile instead of once per token).

## 9. Same-session whole-prefill A/B (promotion)

* interleaved ctx2048 with stage profile, 2×2:
  `53.73 / 53.80` (off) vs `54.36 / 54.32` (on);
  `batch_attn_qsa` 172.0 → 140.2 ms; TOTAL GPU 2258–2262 → 2222.6–2226.8.
* greedy argmax, no fixed token, 32 gen: ctx2048 and ctx8192 streams
  byte-identical to round-2 baselines.
* rc=0, workload complete, finite output, no CPU fallback, zero faults.

## 10. Rejected candidates as evidence

| candidate | evidence | verdict |
|---|---|---|
| predequant BF16 shadow GEMM | curve §4 vs transient INT8-WMMA island | dominated at every m_e |
| maskless KQ candidate | §3: no mask exists | not applicable |
| large batch as throughput lever | ctx4096: M128 52.85, FC512 46.13, FC1024 47.62 t/s | rejected; M=128 stays production |
| HC E1/E2 fusion | §6 scope analysis | deferred, not rejected |
| HC 16-bit streams | §6 Phase 5 | no transparent removal |

## 11. dmesg / GPU safety

* 14 preflight snapshots in the round-3 dir; all `dmesg-post-*.txt` empty
  (0 GPUVM/ring-timeout/device-lost/reset lines).
* rc=0 and complete workload on every run; model loads ~90 s, no OOM;
  no concurrent model processes.
* The only machine incident of the campaign remains the round-2 crash
  (two concurrent analysis runs); round-2 `RECOVERY-NOTES.md` documents it.

## 12. Updated oracle applicability matrix

| external technique | status |
|---|---|
| lazy direct reader (PLE) | **DONE** (round 2; +25 t/s) |
| tiled gated delta-net recurrence + DPP | **ALREADY EQUIVALENT** (state resident per chunk; DPP variant bit-identical but ≤2% ceiling) |
| sparse attention break-even / prefer dense | **STILL OPEN above ctx≈8192; NOT APPLICABLE below it** (selection is complete ≤8192) |
| bf16 WMMA predequant shadow | **REJECTED** (round 3; transient INT8 WMMA dominates) |
| KQ mask guard / maskless path | **NOT APPLICABLE** (no mask materialized) |
| fused HC combine + residual + rms-norm | **STILL OPEN** (E1 spec in §6) |
| fused gate GEMM + stream mix | **STILL OPEN** (requires up-row re-interleave) |
| bf16 streams end-to-end | **STILL OPEN** (explicit contract; no free removal) |
| indexer ReLU + per-head sum fusion | **ALREADY EQUIVALENT** (`vk_indexer_scores_batch` computes `Σ_h relu(dot)·w` in one pass) |
| MoE weighted reduction + shared merge | **PARTIAL** (down reduce 7.3 ms + shared combine 2.8 ms already separate kernels) |
| depthwise conv + vectorized get_rows / mean-of-four | **PARTIAL/LOW** (PLE is now a host pread reader; GDN conv 5.4 ms) |
| WMMA indexer / MMQ compaction / transposed concat | **REJECTED previously** |
| TOP_K tie correctness | **NOT AUDITED** (correctness only, no perf value) |
| BF16 token tile for narrow projections | **NEW, DONE** (this session; 5.8× exact) |

## 13. Promotions after the §13 recommendation: IQ4 down transient WMMA threshold 16 -> 8

The recommendation below was executed in the same session.  Fresh chunk128
histogram: 26.4% of routed rows sit in m_e 8-15, which threshold 16 left on
the grouped rows16 path.  Exact-shape island (`island-transient-wmma2.log`):
transient INT8 WMMA is 1.094x at m_e=8, 2.07x at 16, 3.00x at 32, 3.88x at
128, `max_abs=0` at every m_e.  Interleaved real-graph A/B at ctx2048
(16/8/16/8, stage profile):

| stage | th16 | th8 |
|---|---:|---:|
| `batch_moe_down` | 674.4 / 674.9 ms | **617.7 / 617.4** |
| `batch_moe` | 1336.6 / 1337.0 | **1280.6 / 1280.4** |
| TOTAL GPU | 2225.8 / 2227.2 | **2171.0 / 2171.4** |
| authority ctx2048 | 54.71 / 54.64 | **55.98 / 55.93** |

Correctness: in-graph `DS4_QWEN_IQ4_TRANSIENT_WMMA_COMPARE=1` at threshold 8
reports `bytes=13107200 neq=0 max_abs=0 rms=0` (the split is bit-exact vs the
grouped-only producer); greedy ctx2048 stream byte-identical.  Default is now
8 (`DS4_QWEN_MOE_IQ4_TRANSIENT_WMMA_THRESHOLD`, range 8..64); rollbacks
`DS4_QWEN_MOE_IQ4_TRANSIENT_WMMA=0` (pure grouped) or `..._THRESHOLD=16`.
Final same-session authority with both round-3 defaults: **55.83 t/s** (th16
rollback 54.53), FC1024 ctx4096 **47.82** t/s.  Net round-3 gain over the
round-2 authority (53.80): **+3.8%**.  The m_e 4-7 bucket (23.1% of rows) was
left on grouped: the island speedup at m_e=8 is already at the 1.10 hard-stop,
so the lower boundary is closed by evidence.

## 14. Exactly ONE next recommendation (updated)

**CORRECTED 2026-09-13 (see `HANDOFF-2026-09-13-qwen-gdn-projection-truth.md`):
the audit disproved this premise.  The table below mixed TFLOP/s (QSA row)
with MAC/s (GDN rows); MAC-normalized all three run at 667–753 GMAC/s
(1.34–1.51 TFLOP/s), i.e. the same FMA-bound rate.  No GDN-specific
defect exists and the ~90–100 ms opportunity does not exist.  The corrected
recommendation is HC E2 (see §14 of the truth handoff).**

Evidence from the promoted-default profile:

| projection | shape | ms/chunk (36 or 12 layers) | MAC rate (as reported, mixed units) |
|---|---:|---:|---:|
| GDN qkv (Q5_K×Q8_K) | [2560→10240] ×128 tok | 180.9 / 36 = 5.02 | ~0.67 TMAC/s |
| GDN z/attn_gate (Q5_K×Q8_K) | [2560→6144] ×128 tok | 96.2 / 36 = 2.67 | ~0.75 TMAC/s |
| QSA attn_q (Q5_K×Q8_K) | [2560→12288] ×128 tok | 66.8 / 12 = 5.57 | ~1.44 (actually TFLOP/s) |

The three are the same weight family and the same token-tiled GEMM lineage
(the round-2 P0 promotion took qkv 769→181 and z 462→107), yet the GDN pair
runs at half the rate.  A shared cause (different activation prequant path,
wrong toktile selector branch, destination-layout copy, or dispatch geometry)
could be worth ~90–100 ms/chunk (~4–5%) — larger than every remaining HC/MoE
glue item.  This is an **audit first**: dump the selected pipeline for each of
the three calls at M=128 (`DS4_QWEN_GEOMETRY_TRACE`/path stats), compare the
ACO stats and grid, then build at most one island for the mismatching piece.

Closed in the same pass (evidence, no implementation):

* **HC E1 (combine + residual + rms_norm fusion) — CLOSED, below noise.**
  The fused pass would eliminate one 5.24 MiB read per mixer (96 per chunk);
  the combined traffic drops from 22.3 MiB to 17.0 MiB per mixer, i.e.
  ~5–10 ms/chunk (~0.2–0.5%) plus one dispatch — under the 1.10× exact-shape
  gate and under run-to-run spread.  Not implemented.
* **HC E2 (up epilogue + tail/mix) — unchanged:** needs the one-time up
  weight row re-interleave (`row = d*n_hc + stream`) before an `RR`/`TR`
  re-justification; still open, second in line after the GDN audit.
* **GDN DPP reduction, indexer relu+sum, PLE mean-of-four, MoE reduce+shared
  merge:** already equivalent or ≤2 ms ceilings (round-3 §12).
