# HANDOFF 2026-09-13 — Qwen prefill: oracle round 2 (PLE / QSA Q6 / MoE threshold)

Status: **three production promotions in this session; machine crashed mid-campaign
and was recovered from the artifact trail.**  Zero GPU faults.  The external
strix-halo oracle's three largest techniques were audited against ds4/GFX1103;
one (lazy direct reader) applied directly, one (tiled recurrence) was already
implemented differently, and one (sparse break-even) has a different economics
here because ds4's selection is complete at the tested contexts.

Artifacts: `docs/audits/artifacts/qwen-oracle-round2-20260913/` (README indexes;
`RECOVERY-NOTES.md` records the crash point).

## 0. Promotion summary

| # | change | rollback | chunk128 ctx2048 authority | stage effect |
|---|---|---|---|---|
| 1 | PLE direct reader (`pread` worker pool, default ON) | `DS4_QWEN_PLE_DIRECT_READER=0` | 38.3–41.7 → **48.0** t/s | PLE first acquire 3210→66 ms; FC1024 10431→278 ms; `majflt` 1831→0 |
| 2 | QSA `attn_k`/`attn_v` Q6_K token-tiled F32 rows4 | `DS4_QWEN_QSA_Q6_TILED=0` | 48.0 → **49.7** t/s | k 56.9→10.9, v 57.0→10.8, `batch_qsa_batched_proj` 183.9→91.8 ms/chunk |
| 3 | MoE IQ2 decode-reuse threshold 16 → 4 | `DS4_QWEN_MOE_IQ2_DECODE_REUSE=0`; tuning `..._THRESHOLD` | 49.7 → **53.8** t/s | `batch_moe_gate_up` 773.5→557.9 ms/chunk; total GPU 2564→2257 ms |

Final same-session authority A/B (story ctx2048, fixed token, 32 gen):
promoted defaults **53.80 / 53.84 t/s**, threshold-16 rollback **49.51**,
decode unchanged (15.50–15.84).  FC1024 ctx4096: 41.36 (pre-campaign) →
46.84 (PLE+Q6) → **47.60** t/s (promoted defaults).

Total vs the session-start authority of ~38.3 t/s: **+40%**, of which
+25 points from PLE, +4 from QSA Q6, +8 from MoE threshold.

> **LAW (operator): before EVERY Vulkan test on this machine, run
> `scripts/vk-session-snapshot.sh OUT [LABEL] [-- cmd...]`.**  Every run in
> this session was bracketed by a preflight snapshot and a post-run
> `dmesg` fault grep; all preflight/post files live in the artifact dir.
> The 2026-09-13 crash happened when two model-resident processes were
> launched in parallel (both `moe-analysis-*.log` are 0 bytes, same 12:29
> timestamp); never run two model processes concurrently.

## 1. Fresh whole-prefill profile (promoted defaults)

Chunk M=128, story ctx2048, `DS4_QWEN_GPU_PROFILE=1` (`moe-th-moeth4.log`,
median chunk GPU 2257 ms, 2385 timestamp pairs closed, 0 unavailable):

| stage | ms/chunk | % | note |
|---|---:|---:|---|
| `batch_moe` | 1337.0 | 59.2 | |
| — `batch_moe_down` (IQ4_NL R16B) | 674.4 | 29.9 | unchanged |
| — `batch_moe_gate_up` (IQ2 524.1 + IQ3 33.8) | 557.9 | 24.7 | was 773.5 |
| — router + shared | 100.4 | 4.4 | |
| `batch_attn_gdn` | 530.8 | 23.5 | qkv 180.9, ssm_out 131.0, control 109.9, recurrence 102.6, conv 5.4 |
| `batch_attn_qsa` | 171.5 | 7.6 | proj 91.8 (q 66.8, **k 10.9, v 10.8**, idx_q 34.7, idx_k 2.3), indexer 37.2, attention+out ~42 |
| HC mixers `attn`+`ffn` | 195.1 | 8.6 | norm 19.3, down 63.6, up 95.5, tail 17.9 |
| HC combines | 9.9 | 0.4 | attn 4.9 + ffn 5.0 |
| shared expert total | 71.1 | 3.2 | gate_up 51.3, down 16.2 |
| PLE GPU | 7.3 | 0.3 | host acquire no longer dominant |
| router | 26.2 | 1.2 | |

Whole-chunk host overhead after the PLE fix is ~150–250 ms (5–8%) late in
ctx2048; the first chunk is still 5593 ms wall vs 2564 GPU only because of
page-cache/PLE warmup.

FC1024 ctx4096 coarse profile is unusable for totals (timestamp pool
overflow: `TOTAL closed=65535`), but `batch_moe_gate_up` counts 43 samples
and 3506 ms; that path is diagnostic (`invalid as default`).

## 2. External oracle applicability matrix (pwilkin/strix-halo, gfx1151)

Authority: ROCm/gfx1151, 256 GB/s, bf16 WMMA 59 TFLOPS; ours is
RADV/GFX1103, ~107 GB/s measured stream read, cooperative-matrix shapes
16×16×16 present.  Their contribution figures are from the journey page arms.

| external technique | their value | ds4 status / verdict |
|---|---|---|
| **Lazy direct reader** (`--lazy-mode on-direct`, pread pool) | 233.7→395.6 t/s (1.69×) | **APPLIED AND PROMOTED.** ds4's PLE mmap had the identical failure (1831/6579 major faults, 3.2/10.4 s first acquire). Bounded 8-thread pread pool, default ON. |
| **Sparse attention is break-even vs dense** (indexer+topk cancels savings; dense D=256 WMMA is exact) | 0.98–1.01× (sparse on vs off at depth 0/40k/140k) | **PARTIALLY TRANSFERS.** ds4 `indexer_top_k=2048`, `compress_ratio=4` → for ctx≤8192 the selector sees ≤2048 compressed rows and effectively selects all causal keys; the indexer (37.2 ms/chunk) is 1.6% of GPU vs the external's 12 layers × 80 strips. Dense would only be a *different function* above ctx≈8192 (selection is model-defined), so do **not** retire sparse without a C0/C2 campaign. |
| **Tiled gated delta-net recurrence + DPP/permlanex16** | largest single step (2.37×) | **ALREADY IMPLEMENTED, differently.** ds4 prefill col4 keeps the state shard in VGPRs across the whole chunk + 4-token LDS tile + `subgroupAdd(32)`; state is 1R+1W per chunk, not per token. Recurrence is 102.6 ms/chunk (4.5%). Remaining idea (DPP instead of subgroup reduce) is bit-identical per the oracle but ceiling ≤2%. |
| **bf16 WMMA predequant GEMM** (dequant once, cache shadow, native GEMM) | a top-3 step; WMMA 2× f32 roof | **UNTESTED for a predequant shadow** (the rejected ds4 WMMA work was exact-quant Q5/attention/HC, a different architecture). GFX1103 has 16×16×16 coopmat but 1/4 the WMMA throughput class; reuse must cover the dequant cost. Campaign G; only at large m_e. |
| **Fused HC combine + residual + rms-norm** | 372.2→393.9 (1.058×) | **NOT DONE.** ds4 chunks 19.3 norm + 9.9 combine + 17.9 tail ≈ 47 ms (2.1%). Candidate E1. |
| **Fused gate GEMM + stream mix** | 393.9→413.6 (1.05×) | **NOT DONE.** ds4's HC up GEMM + tail mix are separate dispatches; candidate E2 (epilogue of the proven token tile, not a GEMM re-tune). |
| **bf16 streams end-to-end** | 413.6→417.9 (1.01×) | Not applicable as-is; ds4 already stores QSA K/V as F16/BF16 options; wide HC F32 is a numerical-contract change (E3). |
| **Small fusions** (gated rms-norm, indexer relu-sum, MoE reduction + shared merge) | 417.9→438.9 (1.05×) | Mostly present in ds4: MoE down reduce 7.3 ms, shared combine 2.8 ms. Indexer relu+sum is batched (37.2 ms); low ceiling. |
| **Depthwise conv1d + vectorized get_rows (mean-of-four)** | 438.9→499.5 (1.14×) | ds4 PLE get_rows is now a host pread reader; GDN conv 5.4 ms. Mean-of-four fusion absent; low ceiling. |
| WMMA lightning indexer / MMQ compaction / transposed-concat tile | neutral, kept off | ds4 equivalents were tested and rejected; do-not-retake list still stands. |
| TOP_K tie handling | correctness, −1.9% | Not audited in ds4; not a perf item. |

Cross-cutting: their 256 GB/s vs our ~107 GB/s makes **every
weight/activation-traffic reduction worth ~2.4× more** here, and makes
compute-bound WMMA work relatively less attractive.  The two wins promoted
today were both traffic reductions (fault removal; weight re-read removal).

## 3. Campaign A — GDN state-traffic / reduction audit (CLOSED, equivalence)

Production prefill recurrence (`vk_gdn_recurrence_prefill_col4.comp`, default
when `n_tokens % 4 == 0`; base `vk_gdn_recurrence_prefill.comp` otherwise):

* dispatch: one 128-thread workgroup (4 waves × 32 lanes) per
  `(value_head, 4-column tile)`, grid 1536/layer; `key_dim=value_dim=128`,
  `qk_heads=16`, `value_heads=48`.
* **state residency:** shard `[4][row/32]` in VGPRs; loaded once at dispatch
  start and stored once at the end → **1R+1W per chunk, zero per-token state
  traffic**.  The pre-Fase-3 per-token loop (2R+1W) cost ~288 ms per 75-token
  chunk; current whole recurrence is 102.6 ms for 36 layers.
* token tile: 4 tokens staged through LDS (`q_tile`,`k_tile`,`decay`,`beta`,
  `qk`), two barriers per 4-token block, producer = wave 0.
* reduction: two `subgroupAdd(32)` per token (prediction, q·S); 4 FMAs/lane;
  arithmetic order is the decode shader's (common GLSL include).
* VGPR/LDS: no spills reported for the col4 path; recurrence = 4.5% of GPU.

Verdict: the oracle's "state round-trips per token" hypothesis is **false in
current ds4**.  Token tiling beyond 4 is an LDS/barrier trade with ≤2% total
ceiling; do not pursue without new evidence.

## 4. Campaign B — PLE page-fault / I/O audit (PROMOTED)

| measurement | mmap (production before) | direct reader |
|---|---:|---:|
| chunk128 #1 acquire | 3210 ms, 1831 majflt | 66 ms, 0 majflt |
| chunk128 steady | 40–130 ms | 2–22 ms |
| FC1024 #1 acquire | 10431 ms, 6579 majflt | 278 ms, 0 majflt |
| ctx2048 authority (2 runs) | 41.72 / 38.32 t/s | 48.05 / 47.75 t/s |
| FC1024 ctx4096 | 41.36 t/s | 46.84 t/s |

Fast-decode-only control (`DS4_QWEN_PLE_FAST_DECODE=1`, still mmap) kept the
major faults and the ~3 s first acquire → the win is the explicit read, not
the row decode.  Rows read: chunk128 2048 rows × 90 B one-hot; FC1024 16384
rows.  Semantics unchanged: same row order, same IQ4_NL low/high-half
dequant, `DS4_QWEN_PLE_VERIFY=1` byte check implemented; greedy stream
unchanged.  Rollback `DS4_QWEN_PLE_DIRECT_READER=0`, threads
`DS4_QWEN_PLE_READER_THREADS` (default 8).

## 5. Campaign C — QSA sparse-vs-dense accounting (C1 done, C2 not justified yet)

C0 semantic contract (from `ds4_qwen4exp.c` + GGUF):
`n_attention_head=24`, `n_attention_head_kv=2`, `head_dim=256` (GQA 12:1),
`n_indexer_head=4`, `indexer_head_dim=128`, `indexer_top_k=2048`,
`indexer_compress_ratio=4`, `full_attention_interval=4` (12 QSA layers).
Indexer selection is part of the model (trained weights present), so dense
attention is **not** an exact replacement above the point where the causal
compressed-KV count exceeds top_k (≈ctx 8192).  At ctx ≤ 8192 the two
coincide in selected set; the campaign's benchmark contexts are ≤8192, so a
dense D=256 kernel would measure the *same computation* — but it would not
be a valid production replacement at longer context.

C1 current complete QSA cost with promoted defaults (M=128, per chunk of 12
layers): total 171.5 ms = projections 91.8 + indexer 37.2 + attention/out
~42.5.  Projections: q 66.8 (Q5_K 12288, token-tiled), k 10.9 + v 10.8
(Q6_K 512, now token-tiled — was 57+57), idx_q 34.7 (BF16 512, generic
`ds4_gpu_matmul_bf16_tensor` — **the next measured target**), idx_k 2.3.
Dispatch multiplicity per chunk: proj 132, indexer 72, selector 24–48,
attention 48–72, out 36 → ~300–350 QSA dispatches of the whole-chunk 2385.
The token-order selector/attention loop still exists by contract (token t may
only see cache through position pos+t), but the projection/cache/output rows
are batched.

Verdict: sparse machinery is 22% of QSA (37.2/171.5) and the projections are
the cost.  Dense-D=256 (C2) is deferred: its only defensible headroom is
replacing the ~42 ms attention consumer, and it is invalid >8192.  C3 is not
justified while the indexer is this cheap.

## 6. Campaign D — large-batch host/runtime accounting

* chunk128 ctx2048: wall 2710–2743 ms vs GPU 2520–2700 ms late chunks
  (~5–8% host); before the PLE fix the same chunk was 4160–5594 ms wall,
  with the PLE acquisition alone accounting for 1600–3210 ms plus fault
  handler time.
* FC1024 ctx4096 pre-PLE: submit gaps avg 1741–1862 ms, cum-max 22550 ms
  (`docs/audits/artifacts/qwen-prefill-20260912/ds4-fc1024-ts.log`).
* FC1024 ctx4096 promoted defaults: **47.60 t/s** (41.36 pre-campaign);
  timestamp pool overflows at 65535 pairs, so the coarse GPU table cannot
  total.  A non-perturbative FC512/FC1024 host accounting is still the open
  measurement (see §13).
* M sweep (analysis runs, analysis overhead present): 44.30 (M=512) /
  46.37 (M=1024) t/s at ctx4096.
* Production chunk128 is now faster than FC1024 (53.8 vs 47.6), so the
  remaining large-batch plateau is **not** primarily PLE anymore.

## 7. Campaign F — routed IQ2 m_e histogram (COMPLETE)

| M | routed rows | m_e≥16 | m_e≥32 | m_e≥64 | max m_e | mean nonzero |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 61 440 | 34.9% | 17.9% | 5.5% | 109 | 5.8 |
| 512 | 1 966 080 | 76.0% | 53.2% | 29.1% | ~490 | ~15.5 |
| 1024 | 1 966 080 | 88.2% | 74.5% | 51.5% | ~960 | ~27 |

M=256 is not reachable (`PREFILL_CHUNK` ≤128, `FULLCHUNK_CHUNK` ≥512).
Production branch: IQ2 decode-reuse kernel for m_e ≥ threshold, grouped dot4
below.  The 2026-09-08 island measured the reuse kernel **bit-exact
(max_abs=0)** at every m_e with 1.31× (m_e=2), 1.68× (4), 1.97× (8), 2.3×
(≥32), 0.99× at m_e=1; threshold 16 was chosen when the row distribution had
73% of rows at m_e≥16.  Today's fresh chunk128 histogram has only 34.9%
there, so **threshold 16 was stale**: same-session A/B at M=128 moved
gate/up 773.5→651.1 (th8) →557.9 (th4) ms; authority 49.65→51.78 (th8)
→53.72 (th4) t/s.  Greedy stream unchanged (bit-exact dataflow).  New
default threshold = 4 (env range now 4..64).  The residual m_e 1–3 group is
15.6% of rows and bounded by the 0.99× m_e=1 island; leave it.

## 8. Campaign E — HC glue materialization map (audit only)

Per mixer call (2 per layer, 96/chunk), n_tok=128, hc_dim=10240, rank=320:

1. `batch_hc_norm` — rms_norm over 4×2560 streams → F32 [128×10240] global
   (5.24 MB write, 19.3 ms/97 counts).
2. `batch_hc_norm_q8` / reconstruct — F32→Q8_0 staging for the GEMM
   (1.48 MB write+read, inside `batch_hc_attn_q8_down` 31.5 ms).
3. `batch_hc_down` [10240→320] Q8_0 token tile (63.6 ms) → F32 rank-320.
4. `batch_hc_low` silu_scale → F32 then Q8_0 reconstruct (0.6 ms staged).
5. `batch_hc_up` [320→10240] Q8_0 token tile (95.5 ms) → F32 wide [128×10240]
   (5.24 MB write + 5.24 MB read by the tail).
6. `batch_hc_tail` reduce_rows over 4 streams → 2560-wide + inject matmul
   (17.9 ms).
7. `batch_hc_combine_attn/ffn` residual combine (9.9 ms).

The wide F32 buffers at steps 1/3/5 are written then immediately re-read by
the next dispatch; steps 6+7 are separate dispatches over the same rows.
E1 (combine+residual+norm fusion) and E2 (up epilogue + sigmoid/mix) are
viable and were **not** attempted; expected ceiling ~20–30 ms/chunk (1%).

## 9. Island candidates, promotions and rejections

Promoted (with evidence in the artifact dir):
1. PLE direct reader — §4.
2. QSA Q6_K k/v token-tiled F32 — §11; island error witness:
   exact 10887/65536, max_abs 2.93e-3, RMS 5.34e-4, max_rel 4.59e-3,
   mean_rel 1.23e-6 (`island-qsa-q6-error.log`).
3. MoE IQ2 threshold 4 — §7, bit-exact.

Rejected / closed without a run:
* `DS4_QWEN_PLE_FAST_DECODE=1` alone (keeps mmap) — 2967 ms first acquire,
  majflt 1697 → direct reader is the mechanism.
* GDN token-tile sweep (>4) — audit closed, state already resident.
* QSA dense D=256 (C2) — invalid semantic contract above ctx≈8192; no
  headroom case built.
* HC glue fusions — not run (candidate, not rejected).
* MoE tile_m / rows16 / staged / IQ4 R16 — not revisited; do-not-retake list
  respected.

## 10. RADV/ACO authority for the promoted kernels

Captured with `DS4_VK_CAPTURE_INTERNAL_REPS=1 DS4_VK_DUMP_DIR=...`
(`isa-qsa-q6/`, 24 files, 3.4 MB):

| resource | `vk_matvec_q6_k_rows4` (control) | `vk_matvec_q6_k_tiled_r4` (promoted) |
|---|---:|---:|
| SGPR / VGPR | 108 / **256** | 108 / 128 |
| spilled SGPR / VGPR | 0 / 0 | 406 / 0 |
| LDS | 1024 B | 0 B |
| subgroups/SIMD | 4 | 8 |
| code size / instructions | 14036 B / — | 60008 B / 11678 |
| VALU / SALU / VOPD | — | 4666 / 4190 / 195 |

The control's 256 VGPRs (4 subgroups/SIMD) explain why it was L2/re-read
bound; the promoted kernel trades instruction count and SGPR spilling for
half the register footprint and reuse of weights/activation across 16
tokens.  The MoE threshold change selects an already-captured ISA (see
`HANDOFF-2026-09-08-qwen-moe-iq2-decode-reuse.md` §9, max_abs=0, 128 VGPR,
4096 B LDS).  The PLE reader is host-only.

## 11. Same-session whole-prefill A/B per promotion

| promotion | runs | prefill t/s |
|---|---|---|
| QSA Q6 tiled | off1/on1/off2/on2 (ctx2048, profile) | 48.08 / 49.74 / 48.02 / 49.72 |
| MoE threshold | th16 / th8 / th16b / th4 / th4b | 49.67 / 52.06 / 49.63 / 53.79 / 53.65 |
| final (defaults vs th16 rollback) | ctx2048 | 53.80 / 49.51 |
| FC1024 | base / promoted | 41.36 / 46.83 / 47.60 |

Greedy argmax stream (no fixed token, 32 gen) byte-identical for: Q6 tiled
at ctx2048 and ctx8192, threshold 8 and threshold 4 at ctx2048.  Fixed-token
trajectory matrix story/security × 128/512/2048/8192 with promoted defaults:
all contexts improved (story 49.8/52.2/49.1/45.8; security 50.0/49.0/47.7/45.2),
rc=0.  (Note: with `DS4_BENCH_FIXED_TOKEN_ID` the decoded text is forced and
is a performance-determinism device, not a numerical witness — the greedy
runs are the witness.)

## 12. dmesg / GPU safety evidence

* Every run bracketed by `scripts/vk-session-snapshot.sh`
  (`preflight-*.txt`) and a post-run `dmesg | grep
  gpuvm|ring timeout|device lost|gpu reset|amdgpu.*(error|fault|reset)`
  (`dmesg-post-*.txt`).  **All post files: 0 fault lines.**
* rc=0, complete workload, finite output on every run.
* GTT at boot 88 GiB (`90112M of GTT memory ready`), `pages_limit=-1`,
  MemAvailable ~90 GiB; no OOM.
* The 2026-09-13 crash: previous boot journal is not persistent
  (`journalctl -b -1` empty), so no driver backtrace exists.  Evidence
  points at two concurrent model-resident processes
  (`moe-analysis-m128.log` and `moe-analysis-m256.log` both 0 bytes at
  12:29).  Recovery notes and the resume sequence are in `RECOVERY-NOTES.md`.

## 13. Exactly ONE next recommended experiment

**Token-tile the QSA indexer `q_proj` (BF16 [2560→512]) with the same
weight-decode/hoist family that won twice today.**  Measured cost 34.7 ms
per chunk (12 layers, 2.9 ms/layer) because BF16 falls through
`qwen_vulkan_gdn_matvec_tensor` to the generic `ds4_gpu_matmul_bf16_tensor`
path; k/v were 57 ms each and dropped to ~11 ms with the tiled F32 rows4
kernel (5.2×).  Expected: 34.7 → ~8–12 ms/chunk (≈+1.1–1.5% prefill),
bit-exact if the tiled kernel reproduces the generic kernel's reduction
tree; otherwise the same island/greedy witness protocol as §9/§11.

First step is an exact-shape island ([2560→512] BF16 × F32, M=128, generic
vs tiled) plus the 4-point trajectory matrix and the ctx2048/ctx8192 greedy
stream.  Do not bundle it with the HC glue fusions.

Open question to schedule after that (not the recommendation): FC1024 is
still 47.6 t/s vs 53.8 at chunk128 with the same promoted defaults; the
timestamp pool overflow prevents a coarse FC GPU total, so the next
large-batch step is a non-perturbative host/GPU accounting at FC512/FC1024
(Campaign D) before any further full-chunk work.
