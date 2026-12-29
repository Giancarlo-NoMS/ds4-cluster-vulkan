# HANDOFF — Qwen Vulkan first-decode divergence (2026-09-17, updated)

Scope: resolve the Qwen MTP zero-acceptance per
`docs/audits/AUDIT-2026-09-17-qwen-mtp-pre-phase8.md`.  **Root cause chain is
now demonstrated: the Vulkan target diverges at the first single-token decode
after a prefill; the MTP predictor is downstream of that corruption.  Phase 8
remains PAUSED; no optimization or production change was made.**

## 1. Executive result

* With/without MTP, single-node and EP, ds4 Vulkan degenerates from the
  **second generated token** on the coding fixture.  ds4 CPU and llama.cpp
  (same target shards, same token IDs, temp 0, seed 42) stay coherent.
* The frozen baseline goldens (`enso-single.stdout`, `ep-enso.stdout` =
  `szzzzz...`) are the same degenerate family, so the frozen baseline is not
  model-correct ground truth and the bug predates the MTP work.
* The prompt/head is fine: all runtimes agree on token 1 (`5236` = "Do").
* A **fresh single-call prefill of the full sequence is correct**: Vulkan
  prefill of `prompt + "Do"` (95 tokens) yields `4045` = llama.cpp, both with
  the default batched QSA and with `DS4_QWEN_QSA_BATCHED=0` (per-row QSA).
* Anything that advances the state in a **second command-submit** is wrong: a
  token `eval` after the prefill and even `DS4_QWEN_VULKAN_PREFILL_CHUNK=1`
  (95 one-token calls) degenerate.  The per-token QSA function itself is
  therefore not the bug; the **state handoff between calls/submits** is.

## 2. Evidence table (all runs guarded, drained, no faults)

| Runtime / mode | First generated IDs | Verdict |
|---|---|---|
| llama.cpp build 10774 CPU, target-only | `5236 4045 958 47812 62 18185 466 59828` | coherent (`Do NOT use inet_pton...`) |
| ds4 `--cpu` | `5236 524 2830 866` | coherent (`Do not include any`) |
| ds4 `--vulkan` no MTP | `5236 82 275 1199 82 82 82 82 ...` | degenerate loop |
| ds4 `--vulkan` with predictor (`DS4_MTP_SPEC_DISABLE=1`) | identical to no-MTP | predictor does not cause it |
| ds4 Vulkan EP (phase-8 `coding-off`) | identical garbage | not EP-specific |
| ds4 Vulkan fresh prefill 95 tok (batch QSA) | `4045` | **correct** |
| ds4 Vulkan fresh prefill 95 tok (`DS4_QWEN_QSA_BATCHED=0`) | `4045` | per-row QSA correct in a single call |
| ds4 Vulkan prefill `chunk=1` then decode | `5236 82 275 275` | call boundary is broken |
| ds4 Vulkan `--decode-consistency 1` | `max_abs=19.81` at 4045; live top1=82 "s"@7.92 (flat), fresh top1=4045 " NOT"@20.29 (sharp) | state consumed by decode wrong |
| state-diff live-decode vs fresh-prefill (test prefix, pos 27/27) | `gdn=DIFF conv=DIFF ple=DIFF qsa_k=DIFF qsa_v=DIFF idx_raw=DIFF idx_blk=DIFF ple_host=match qsa_len=match top1=82/9419 max_abs=12.79` | host metadata OK; **all device state diverges** |
| MTP predictor ranks (fresh state n=26) | target P0 rank 119 in predictor; d1 rank 236 in target; degrades to ~200k once the target loops | predictor is not random; it is fed corrupted context |

Notes:
* ds4 CPU vs llama.cpp differ at token 2 (`524` vs `4045`) although both are
  coherent; likely precision (F32 vs F16 KV/quantized CPU kernels) or a second
  subtle CPU-path difference.  Secondary; do not conflate with the Vulkan bug.
* The MTP head oracle limitation stands
  (`HANDOFF-2026-09-17-qwen-mtp-semantics-llama-oracle-stop.md`): llama.cpp
  cannot load the compact MTP head; llama.cpp is used here only as a
  **target** oracle, which works.

## 3. Diagnostic tooling added (uncommitted, test hooks only)

* `ds4_test_session_qsa_state_hash()` (`ds4.c`): hashes visible QSA K/V cache
  rows, indexer raw/block caches, host PLE history and QSA lengths.
  Declaration in `ds4.h` next to `ds4_test_session_mtp_state_hash()`.
* `tests/test_qwen_mtp_session.c`:
  * `DS4_QWEN_STATE_DIFF=1` → live-decode vs fresh-prefill state differential
    (`qwen mtp state-diff: ...`); add `DS4_QWEN_STATE_DIFF_ONLY=1` to exit
    right after it (fast, avoids the flaky long phases).
  * `DS4_QWEN_MTP_SEMANTICS=1` → 24-position draft/target rank + alignment
    trajectory (`qwen mtp semantics: ...`).
* Env knobs used for bisection: `DS4_QWEN_QSA_BATCHED`,
  `DS4_QWEN_QSA_COMPACT_KV`, `DS4_VK_F16_TILED`, `DS4_QWEN_GDN_CONV_WIDE`,
  `DS4_QWEN_HC_WIDE_NORM/INJECT`, `DS4_QWEN_VULKAN_PREFILL_CHUNK`,
  `DS4_QWEN_Q6_DIRECT_ACT`, `DS4_QWEN_EXPERIMENTAL_MOE_ROWLISTS`.  None of
  them restores coherence at the decode (they only change the garbage).

## 4. Narrowed hypotheses

1. **Call/submit-boundary state inconsistency (primary).**  One-call prefill is
   correct; any second submit reading the persisted caches is wrong.  Candidate
   carriers: QSA hot/cold hybrid cache (`x->qsa_kv_hybrid`,
   `qsa_hot_window`, `qsa_cold_capacity`), QSA batch cache write/read layout,
   GDN batch recurrence/history, or a device buffer whose contents are only
   valid within the submit that produced them (missing barrier/flush).
2. **Batch-QSA path with `n_tokens=1`** (chunk=1 default uses it if
   `qwen_vulkan_qsa_batched_enabled(x,1)` is true): the next decisive test is
   `DS4_QWEN_QSA_BATCHED=0 DS4_QWEN_VULKAN_PREFILL_CHUNK=1` — if that is
   coherent, the batch QSA per-call state write is the culprit; if it still
   fails, the GDN batch recurrence or another per-call state is.
3. Lower probability: graph/command-buffer reuse leaving a stale binding,
   or the hybrid hot→cold migration happening only on a later call.

## 5. Next experiments (ranked, all under guard + drain)

1. `DS4_QWEN_QSA_BATCHED=0 DS4_QWEN_VULKAN_PREFILL_CHUNK=1 ./ds4 --vulkan ...
   -n 4` (expect `5236 524/4045...` if H2 is right).
2. Compare device state after a **1-token call** vs a 1-token fresh prefill
   using `ds4_test_session_qsa_state_hash` (adapt the state-diff to a short
   prompt) to isolate which cache diverges first.
3. Per-layer first divergence: dump per-layer HC residual hashes (or `R`)
   for the first decode vs a fresh prefill of the same sequence; the first
   differing layer (GDN vs QSA) identifies the family.
4. Read `qwen_vulkan_full_attention_device`'s hybrid/hot-cold handling at the
   call boundary (`x->qsa_kv_hybrid`, `qsa_hot_window`,
   `qsa_cold_capacity`) and the batch attention's cache commits; check
   whether the hot F32 rows are re-read after a new submit.
5. Inspect the batch GDN recurrence (`qwen_vulkan_gdn_recurrence_batch`) for
   per-call state assumptions.

## 6. Constraints / protocol

* Always `drain_local.sh 62000` then `scripts/vk-test-guard.sh` for GPU runs;
  one model process per node; check dmesg.
* Do not resume Phase 8/performance work, do not optimize, do not retune the
  frozen matrix.
* After the fix: regenerate a correct frozen baseline (verify first ~32
  greedy tokens against llama.cpp), rerun the MTP truth harness, then Phase 8.

## 7. Artifacts and hashes

Artifacts: `docs/handoffs/artifacts/qwen-mtp-semantics-20260917/` — llama
target oracle logs, ds4 CPU/Vulkan logs, `decode-consistency-vulkan.log`,
`state-diff-extended.log`, `fresh95-perrow-qsa.log`, `vk-prefill-chunk1.log`,
`vk-bisect-summary.log`, `mtp-semantics-{single,trajectory}.log`, guard
snapshots.

| File | SHA256 (first 16) |
|---|---|
| `ds4.c` (with diagnostics) | `906ea62ebe8f8e1c` |
| `ds4.h` | `8840b7a66e042e1d` |
| `tests/test_qwen_mtp_session.c` | `233baae380bb0994` |
| `ds4` binary used for the CLI runs | `d577953f6fe81f2d` |
| llama.cpp oracle | commit `159b741427337a2e9a58b08121001545d66b5825`, build 10774 |
