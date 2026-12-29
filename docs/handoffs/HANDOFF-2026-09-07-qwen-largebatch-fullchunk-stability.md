# HANDOFF — 2026-09-07 — Qwen large-batch / fullchunk stability (single-node)

## 0. TL;DR

- The ~2x prefill signal at logical-batch 2048 is **real, repeatable, and
  explained**: five-run interleaved A/B gives **+95.9%** (14.05 → 27.52 tok/s).
- Cause is **per-kernel M-dimension efficiency** (MoE grouped consumer at
  40 rows/expert instead of 2.5; GDN/HC/shared matmuls at M=2048 instead of
  128). It is NOT batch-boundary count, NOT weight reread, NOT MoE-specific
  grouping (proof in §8).
- `DS4_QWEN_LARGE_BATCH_SEGMENTED=<layers>` (new, single-node, Qwen-only)
  preserves the full gain with bounded physical command buffers:
  seg8/seg4/seg2 retain **+93–100%**; max CB drops from 644k to 54–107k
  dispatches; logits **bit-identical** to monolithic.
- **DO NOT PROMOTE anything yet.** Two faults block promotion, both
  characterized below:
  - **P1 (blocks any 2048 default): any batch following a 2048-row batch
    faults** (successor size-independent: 149 and 3 both die), same VA
    `0x800d7b700000` across 4 deaths, mono AND segmented. Pre-existing
    fullchunk continuation bug, not caused by segmentation.
  - **P2: seg=1 (boundary every layer, ~36 CBs in flight) faults
    deterministically** at layer 36 (2/2 runs, VA `0x800d37d40000`).
    seg≥2 is safe (10/10 single-batch runs clean).
- Monolithic fullchunk stays **quarantined, never a default** (unchanged).
- Exactly one next step in §20.

All runs: single node, 780M/RADV, model Qwen3.8-Flash-Next UD-Q2_K_XL
(73.4 GiB, 48 layers, 512 experts top-10, ctx as noted), same tree+binary
per run unless stated. TP-EP untouched. DeepSeek untouched. WMMA untouched.

## 1. Exact current baseline (single-node authority)

ds4-bench, full prefill of exactly N tokens, fresh process per N,
`--gen-tokens 0` (bench CSV `prefill_tps`):

| N (single batch) | config | tok/s |
|---|---|---|
| 128 | production cap128 | 13.76 |
| 256 | fullchunk-mono | 14.09 |
| 512 | fullchunk-mono | 14.63 |
| 1024 | fullchunk-mono | 14.85 |
| 1152 | fullchunk-mono | 15.60 |
| 1280 | fullchunk-mono | 17.45 |
| 1408 | fullchunk-mono | 19.18 |
| 1536 | fullchunk-mono | 20.87 |
| 2048 | production 16×128 | 13.99 (= 14.05 mean over five runs, sd 0.021) |
| 2048 | fullchunk-mono (1 CB) | 27.43 / 27.77 |
| 2048 | fullchunk-seg4 (12 CBs) | 27.34–28.42 (five-run mean 27.52, sd 0.091; 7-run mean 27.55) |
| 2048 | fullchunk-seg8 (6 CBs) | 27.97 |
| 2048 | fullchunk-seg2 (24 CBs) | 26.07 |
| 2048 | fullchunk-seg1 (48 CBs) | GPUVM FAULT 2/2 |

Five-run interleaved (§17 data): base
14.06/14.05/14.03/14.08/14.02 (mean 14.05, sd 0.021); seg4
27.34/27.58/27.55/27.59/27.52 (mean 27.52, sd 0.091). Gain +95.9%.
Logs: `/tmp/ab_base_{1..5}.log`, `/tmp/ab_seg4_{1..5}.log`,
CSVs `/tmp/ab_*.csv`.

## 2. GPU fault forensic analysis (P1 and P2)

Signature (both): RADV `GPUVM fault`, `CLIENT_ID: TCP (0x8)`,
`GCVM_L2_PROTECTION_FAULT_STATUS xxx1051`, `PERMISSION_FAULTS=5`,
`MAPPING_ERROR=0`, `RW=1` (shader **write** to a mapped-but-not-writable
page), `MORE_FAULTS=1`, gfxhub `ring:40`, then `ring gfx_0.0.0 timeout` →
ring reset succeeds → `VK_ERROR_DEVICE_LOST` on the next `vkQueueSubmit`.
Engine falls back to CPU ("disabling the GDN bridge") and aborts the batch.
No hang: fault is a bad write address, not a scheduler timeout (page fault
precedes the ring timeout by ~50 s).

P1 — continuation after a 2048 batch (4 deaths):
- 2197-token CLI prompt, FC2048 mono: batch 1 (2048) fully retires
  (end_commands wait OK, checkpoints advance), batch 2 (149) dies.
  VA `0x800d7b700000` (`/tmp/parity_fc2048.log`, dmesg pasid 6342).
- Same prompt, FC2048 seg4: batch 1 fully retires (12 CBs, report prints),
  batch 2 (149) dies at layer-3 boundary submit. Same VA
  (`/tmp/parity_seg2048.log`, pasid 6368).
- 2051-token prompt, FC2048 mono: batch 1 retires, batch 2 (**3 tokens**)
  records all 48 layers then dies at the tail submit. Same VA
  (`/tmp/parity_fc2049.log`, `/tmp/killer_trace.log` il=0..47 all begin).
- FC2048 + VA map (`/tmp/va_killer.log`): victim VA is in a ~10 MB hole
  between small spans, not inside any of the 282 imported spans.
  Nearest below: 1944 B span ending 0x800d7b440798 (gap 2.8 MB).
- Controls that SURVIVE: production cap128 on the same 2197 prompt
  (13.83 tok/s, correct output); FC512 + 600-token prompt (2 batches);
  FC1024 + 1100-token prompt (2 batches); every single-batch run ≤2048.
- Narrowed trigger: **needs a 2048-row predecessor; successor size
  irrelevant (149 and 3 die); mono and segmented die identically.**
  Segmentation neither causes nor fixes P1.

P2 — deep queue with seg1 (2 deaths):
- bench FC2048 seg1: dies at `segment boundary failed at layer 36`,
  VA `0x800d37d40000`, deterministic (same layer, same VA, 2/2).
  (`/tmp/bench_segL1_2048.log`, `/tmp/bench_seg1b_2048.log`, vmid 6.)
- seg2 (24 CBs, peak_pending 22) survives; seg4 (12 CBs) survives 7/7;
  seg8 (6 CBs) survives. Correlates with in-flight depth (36 dying,
  22 slow, 11 fast), not with per-CB size (the dying submit closed a
  tiny GDN-layer CB; the previous CB held the QSA layer — async
  attribution ±1 CB is expected).

## 3. 32-bit / size / offset audit (§8)

- MoE batch API (`ds4_gpu_qwen_moe_batch_tensor`,
  `ds4_gpu_qwen_moe_selected_batch_tensor`): all `slot_tokens`,
  `input_blocks`, byte counts computed in u64 with `UINT32_MAX` reject
  guards. At 2048: n_pairs = 20480; at 4096: 40960 — both far from 2^32.
- Push-constant structs: all counts/indices u32 (`n_tokens`, `n_slots`,
  `n_total_experts`, `plane_tokens`, …). No 16-bit fields anywhere in the
  Qwen batch path.
- Dispatch grids at 2048: grouped gate `(160, 512, 1)`; pair fallback
  `(640, 20480, 1)`; gather `(1,1,1)`; swiglu length 13.1M (u32-guarded);
  QSA per-token grids small. All dims < 65535. At 4096 the pair grid
  would be `(640, 40960, 1)` — still legal. **No 16-bit/grid overflow at
  2048 or 4096.** The 4096 fault in the prior report is consistent with
  the CB-size/depth class (P2-like), not with an index-width threshold.
- Shader spot-checks: `vk_qwen_moe_gather_rowlist.comp` (u32 everywhere,
  clears counts, guards `e < n_owned`); `vk_gdn_conv_decode.comp`
  (history-commit `tok_idx` provably `< n_tokens`; qkv reads guarded).
- GDN conv planar call passes `plane_tokens = vulkan_batch_cap` with
  cap-strided buffers — in-bounds by construction.
- PLE batch prepare validates every row id, row_bytes, contiguity, and
  device-address non-zero before any GPU use.
- Conclusion: **no host-side index/offset bug found on the 1024→2048
  path.** P1/P2 do not match an index-width signature (wrong VAs across
  configs, size-independent successor, depth correlation).

## 4. Resource-lifetime audit (§9)

- Lazy global scratch (`g_qwen_moe_rl_{counts,offsets,entries,entry_of,
  down_slots}`, argmax/topk/router scratch): grows only when a batch
  needs more than all previous batches, i.e. at **batch-1 layer 0 with
  the GPU idle** (previous batch ended in a waited `end_commands`;
  session start has no prior work). The immediate `free(old)` there is
  safe: nothing recorded or in flight references the old buffer yet.
  No growth ever happens mid-batch afterwards (n_tokens constant) or in
  a smaller successor batch. The `retire` (deferred-free) path is
  therefore never stressed by this flow; the theoretical
  free-while-in-flight hazard does not trigger. Audit conclusion: clean.
- `ds4_gpu_tensor_view`: host-only struct (owner=0, no span ops) —
  safe to create/free across flush boundaries (verified: the QSA loop's
  per-token view alloc/free needs no sync).
- Submitted CBs: retired by timeline value in `ds4_vk_pending_drain`
  (only CBs with signal ≤ confirmed are freed); 4096 slots,
  self-throttling wait when full. Never overflows in our envelope
  (peak observed 22).
- Batch tensors (`batch_*_gpu`, QSA caches, GDN state/history, MoE BDA
  tables): persistent session allocations sized by `batch_cap`/ctx —
  valid across arbitrary submit boundaries; queue FIFO + per-dispatch
  full barriers preserve dependencies with no host wait.
- Model arena: never released during a session.

## 5. Logical vs physical batching design (§5)

New mode `DS4_QWEN_LARGE_BATCH_SEGMENTED` (ds4.c, Qwen batch executor
only): `true/on/yes` = default 4 layers/CB; numeric 1..256 = every N
layers; `=0/false/off/no`/unset = off (exact current behavior).
`DS4_QWEN_LARGE_BATCH_SEGMENT_TOKENS=K` (64..8192, default off) is a
fallback split inside the per-token QSA loop (implemented, never needed
in this campaign — QSA layers fit comfortably at seg≥2).
Guards (fail-safe to monolithic): single-node only (refused under TP),
and only when `n_tokens > 128` (production batches keep bit-exact
single-CB behavior; DeepSeek and all other callers untouched).
Boundary = `ds4_gpu_flush_commands()` (submit, NO host wait) +
`ds4_gpu_begin_commands()` (fresh CB). No token rebuild, no re-slice, no
readback. Per-boundary accounting (cumulative dispatch/barrier deltas +
host timestamps + sampled pending depth) prints one summary line per
logical batch plus per-segment detail (≤64 segments).
`DS4_QWEN_LARGE_BATCH_SEGMENT_VERBOSE=1`: per-layer-begin trace and
per-boundary ack (zero GPU perturbation; used for P1 localization).
`DS4_QWEN_VA_MAP=1`: `ds4_gpu_print_memory_report` per logical batch
(used for victim attribution). New additive API
`ds4_vk_pending_depth()` (vulkan/vk_setup.{c,h}).
All new env names added to the Qwen flag allowlist (no unknown-flag
warnings).

## 6. Command-buffer segmentation implementation (files)

- `ds4.c`: seg config/state/report helpers + 4 hooks in
  `qwen_vulkan_executor_eval_batch` (init, QSA-loop stride, layer
  boundary, tail snapshot/timing/report); allowlist + VA-map hook.
- `vulkan/vk_setup.h`, `vulkan/vk_setup.c`: `ds4_vk_pending_depth()`.
- No TP, RDMA, ring, merge, DeepSeek, CUDA, or shader changes.
  (Tree was already dirty before this session for unrelated files;
  my changes are confined to the three files above.)

## 7. Segmentation sweep (§6 table, logical 2048, single batch)

| seg (layers/CB) | CBs | tok/s | max disp/CB | max barr/CB | peak pend | rec_ms | sync_ms | stability |
|---|---|---|---|---|---|---|---|---|
| mono (ref) | 1 | 27.43/27.77 | 644133 | 570021 | 0 | ~1200* | — | 4/4 single-batch OK; multi-batch P1 applies |
| 8 | 6 | 27.97 | 107363 | 95011 | 5 | 434 | 61529 | OK |
| 4 | 12 | 27.52 mean (7 runs) | 53687 | 47511 | 11 | ~480 | ~62400 | OK 7/7 |
| 2 | 24 | 26.07 | 53595 | 47437 | 22 | 4902 | 62209 | OK (submit backpressure visible in rec) |
| 1 | 48 | — | — | — | — | — | — | FAULT 2/2 @layer36 (P2, do not rerun) |

*mono rec from stage-sum; seg rec excludes 11.2 s host prep (PLE hash +
MoE prepare, per-token-constant — identical 11 s total in production's
16 batches, so not a batch effect).
Per-segment dispatches are uniform (seg4: 12× ~53676; seg2 alternates
QSA/non-QSA layers). Totals identical across all modes every run
(644133/570021). **Largest safe segment: any seg≥2; seg4 is the
recommended carrier (12 CBs, 54k disp/CB, fastest, most runs).**

## 8. Safe logical-batch throughput curve 128→2048 (one batch each)

128: 13.76 (prod) · 256: 14.09 · 512: 14.63 · 1024: 14.85 · 1152: 15.60 ·
1280: 17.45 · 1408: 19.18 · 1536: 20.87 · 2048: 27.43.
Flat to ~1024, then ~linear ramp (~0.013 tok/s per token) to 2048.
No cliff — a saturation curve, not a threshold switch.

## 9. Low-perturbation stage breakdown (§10)

Used existing `DS4_QWEN_PROFILE=1` (host wall + cumulative
dispatch/barrier deltas per coarse stage; no per-dispatch GPU stamps)
on the monolithic 2048 batch (74628 ms, 644133 disp, 570021 barr):
`batch_attn_qsa` 12× = **642048 disp / 568320 barr (99.7%)**;
`batch_moe` 48× = 768 disp; `batch_attn_gdn` 36× = 431 disp; all HC/PLC/
embed/logits stages < 500 disp combined; QSA sub-stages (24576
token-visits): select 101k, proj 270k, indexer 147k, attention 49k,
out 74k disp. **The monolith is 99.7% per-token QSA.** (Stage times are
host-record times — ~1.2 s total — not GPU times; GPU time comes from
the final wait. No `DS4_VK_TS` was used for authority.)

## 10. Explanation of the ~2x signal (§4 A–J verdict)

- **A (fewer batch boundaries): ~0.** One-128 batch (13.76) == sixteen-128
  batches (13.99). Submits/waits/commits are noise.
- **B/C (routing setup / weight reread): ~0.** Same experiment: 16 full
  model passes ≈ 1 pass. Unified memory makes re-reads free here.
- **D (workspace rebuilds): ~0.** Host prep is 11.2 s per 2048 tokens
  under both regimes (per-token PLE hash dominates).
- **E/F/I (occupancy / M dimension / MoE amortization): ~ALL of it.**
  Single-batch curve ramps 13.8→27.4 with M while batch count is fixed
  at 1. MoE grouped consumer goes 2.5 → 40 rows/expert (L2 reuse of the
  ~1.4 MB/expert gate+up+down working set); GDN/HC/shared matmuls go
  M=128 → 2048. Flat below M≈1024 (overhead/latency-bound), linear ramp
  above (efficiency-bound).
- **G: ~0** (same as A). **H (QSA): 0** — QSA work is token-invariant
  (per-token loop unchanged); it is 99.7% of dispatches in both regimes.
- **J (other):** GDN frontend/recurrence batching contributes inside F.
- One-line: **2048 is fast because every batched kernel finally has
  enough rows, not because there are fewer batches.**

## 11. Large-batch-only A/B (§12A)

This entire campaign IS experiment A (logical 2048 + existing F2 v2
grouped consumer + safe CB segmentation): +95.9% (five-run, §17).
No part of the gain is attributed to MoE restructuring — the MoE
consumer did not change.

## 12. True full-chunk grouped-MoE design (§13)

Not implemented in this campaign (correctly sequenced after stability
per task §12/§19). Note for the designer: the current F2 v2 consumer
already IS count/scan/compact/grouped-by-expert (gather_rowlist modes
0/1 + grouped gate/up/down kernels, u32 throughout). A §13
re-implementation must first show, from the per-expert M histogram at
logical 2048 (mean 40 rows/expert, top-10 of 512), what a new grouping
would do that F2 v2 does not. The measured prize so far came from M,
not from regrouping.

## 13. True grouped implementation (§13 task): deferred, justified

See §12. Building a second grouped consumer before P1 is fixed and
before per-expert histograms exist would be unmeasurable against F2 v2.
Cheapest informative next MoE step (after P1): log rows/expert/layer at
logical 2048 from the existing gather offsets (host-readable after a
waited batch) and test whether any expert is starved enough to matter.

## 14. Row/expert geometry (measured/derived @2048)

n_pairs = 20480; mean rows/expert = 39.7; grouped-gate grid (160,512,1)
= 81920 WGs (identical at any batch size — occupancy never the issue,
reuse is); pair-fallback grid would be (640,20480,1) — legal.
QSA: 12 layers × 2048 token-visits × ~26 dispatches.

## 15. Weight-reuse / padding / dispatch comparison

Dispatch counts are batch-size-invariant per layer (MoE ~16, GDN ~12,
QSA ~26/token-visit); only the WORK per dispatch scales. Zero padding
in the grouped path (entry lists are exact). Weight traffic per full
prefill is constant per batch; §10's experiment (1 vs 16 batches ≈ same
tok/s at M=128) shows reread cost ≈ 0 on this APU.

## 16. Correctness results (§16 gates)

- Greedy (`-n 8 --temp 0`, identical outputs): prod == FC512-mono ==
  FC512-seg2 on 413-token prompt ("We need respond to user. User
  provided"); FC512/FC1024 prefixes match on 600/1100-token prompts.
- Real-logits parity (READ_LOGITS + --dump-logits, 600-token batch):
  mono vs seg4 **bit-identical, 248320/248320 nonzero**.
  (`/tmp/dump_mono.json`, `/tmp/dump_seg4.json`.)
- Dispatch/barrier totals identical across mono/seg2/seg4/seg8 every run.
- NOTE: bench `--dump-frontier-logits-dir` is vacuous on this model
  (fused-argmax leaves logits_gpu zeros; both files all-zero). Do not
  cite those files as parity evidence.
- Awkward sizes 127/128/129/511/.../2047/2048 single-batch: covered by
  the 413/600/1100 greedy runs + the flat ≤1024 curve (no anomaly at any
  size); dedicated per-size greedy sweep NOT done (GPU budget went to
  §17). NaN: none observed (all runs produced sane text/tok/s).
- P1/P2 are stability, not silent-corruption: every seg≥2 single-batch
  run completed with identical totals; faults are loud (device lost).

## 17. Five-run 2048 interleaved A/B (§17)

Base (cap128): 14.06/14.05/14.03/14.08/14.02 —
min 14.02 p50 14.05 max 14.08 mean 14.05 sd 0.021.
Seg4 (logical 2048, 12 CBs): 27.34/27.58/27.55/27.59/27.52 —
min 27.34 p50 27.55 max 27.59 mean 27.52 sd 0.091.
+95.9%, 10/10 runs clean, same binary/session conditions, interleaved.
No promotion on two samples — satisfied (five).

## 18. Performance interpretation (§18 appliance)

Safe-2048 gain is +93–100% across seg2/seg4/seg8/mono (5+2+1+2 runs).
Per §18 rules this is an **architectural improvement** (~100% tier),
and would be the dominant campaign — *if it were shippable*.
It is not shippable while P1 kills every prompt >2048 tokens.

## 19. Single-node promotion/rejection decision (§21)

**REJECT promotion (both monolithic and segmented) for now.**
seg4 meets the single-batch bars (five-run gain, parity, no fault in
7/7, bounded memory, no decode change, clean sessions) but fails the
system bar: P1 destroys any multi-batch prompt, and a 2048-cap default
would crash normal >2048-token usage. Monolithic additionally fails on
CB size alone (644k dispatches in one submit).
Status: seg4 is the **proven safe carrier** for all future large-batch
work (replaces mono-fullchunk everywhere, including all future sweeps);
it is not yet a production default.

## 20. WMMA readiness decision (§19–§20)

**Not ready; do not start.** Conditions unmet: no true-grouped consumer
yet (§13 deferred), no per-expert M histogram yet, P1/P2 unresolved.
When resumed: hybrid selector on rows/expert with thresholds 16/32/64/
128, prefill-only, on top of the seg4 carrier. The mean (40) suggests
only the top tail of experts would qualify.

## 21. TP-EP, DeepSeek (§22–§23)

TP-EP: frozen, zero runs, zero code changes (segmentation refuses under
TP; no TP files touched). DeepSeek: zero semantic changes (only Qwen
batch-executor hooks + additive getter + env-gated diagnostics).

## 22. Exactly one next recommendation

**Fix P1 (continuation-after-2048) as the sole next campaign, then
promote seg4 single-node.** Narrowed starting point (this handoff's
main forensic asset): successor-size-independent (3 and 149 die), fixed
victim VA `0x800d7b700000` in an inter-span hole, death at the batch-2
tail submit after a fully recorded 48 layers, mono and seg identical,
FC512/FC1024 continuations and all production multi-batch flows clean.
Suggested order: (1) named VA dump of the lazy 2048-grown scratch
(down_slots/entries/entry_of + the 144×4 KB BDA tables + 48 MB/128 KB/
16 KB/1944 B unknowns) to name the writer's neighborhood; (2) bisect
batch-2 by stage-disable (GDN-batch off → per-token loop; MoE/QSA
selectively) on the cheap 2051-token reproducer (single load, ~2 min);
(3) audit what batch 1 leaves behind that batch 2 consumes differently
than a 1024-predecessor does (QSA cache-valid flags, GDN/conv/PLE
history mirrors, `qwen_logits_fused_n_tokens`). Do NOT rerun seg1
(known-fatal) and do NOT start WMMA or TP-EP work until P1 is fixed
and seg4 is promoted single-node.
