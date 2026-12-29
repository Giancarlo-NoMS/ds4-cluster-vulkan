# HANDOFF — Qwen MTP Phase 7b (EP M-row verifier), 2026-09-17

Executed plan: `plan_mtp.md` §7.2 and §11 phase 7b.  Phase 7a built the
versioned EP transaction transport (BEGIN/READY/RESULT/COMMIT/ACK) and left
it fail-closed.  Phase 7b wires the real M-row target verify into that
transport on **both ranks**, drives it from the leader's MTP cycle and
restores each rank's own B_c.  The public `--mtp` path stays fail-closed; the
EP pair is reachable only through the test-only `--qwen-mtp-internal` flag.

## 1. Result

| Gate | Result |
|---|---|
| EP transaction carries the real verify (no model-unit framing hack) | pass: leader BEGIN→READY, local M-row pass on both ranks, RESULT merge, COMMIT→ACK, both restore their own B_c |
| Exactly one FFN exchange per layer per cycle | pass: trace `gates_this_cycle=48` for every cycle at all M (2,3,5) |
| Zero draft gates | pass: draft is leader-only predictor work; the 48-gate delta accounts for the whole cycle |
| M=2..5 rows in one gate payload | pass: cycle traces m=2/3/5, tail clamps m to remaining output; one `qwen_vulkan_moe_tp_exchange_batch` per layer |
| Greedy stream identical to the frozen EP baseline | pass: K=1 enso N=8 == OFF ID-for-ID; K=4 enso N=64 **byte-identical** to `goldens/ep-enso.stdout` |
| Multi-accept / partial commit on EP | pass (forced candidates): `A=1 c=2 m=3` (worker restores B_2), `A=2 c=3 m=3` (full), frontier advances n→n+c |
| Single-node regressions unchanged | pass: full suite, forced single-node TP executor, MTP-OFF session, protocol test all green |
| Public `--mtp` fail-closed | pass (unchanged): the engine still refuses `--mtp` without `--qwen-mtp-internal` |

Not claimed here: real-predictor acceptance (this prompt's proposals were
rejected at every position, so the K sweep carries no gain), the full
§10 matrix (2k/8k, N=128/256), K=3, the product CLI/server integration,
sampling/stochastic modes, reduced-vocab heads.  Those are phase 8.

## 2. Implementation

### 2.1 `ds4.c`

* **Target transaction banks are rank-agnostic.**  `qwen_mtp_tx_clear/
  capture_bank/restore_bank/install_head/start` now take `qwen_mtp_tx *`
  instead of the leader-only `qwen_mtp_session`.
* **`qwen_mtp_tx_verify_run(tx, s, v, m, install_global_heads, …)`** is the
  shared M-row pass: unchanged phase-6a capture contract, but it now also
  stores `tx->local_argmax/local_value` so a rank can send its half-vocab
  candidate before the merge.  `install_global_heads=false` is the EP path.
* **Worker side (implemented in `ds4.c`, declared in `ds4_tp.h`):**
  `ds4_session_qwen_mtp_worker_frontier/verify/commit`.  Verify checks the
  local frontier == BEGIN.n, lazily allocates the worker's own B_c banks
  (`qwen_mtp_tx`), runs the exact M-row pass and offsets the rank-1 half
  argmax to global vocabulary.  Commit restores B_c (or keeps the live B_M),
  publishes `v[0..c-1]` into the worker checkpoint and installs the head in
  the same global space the ordinary EP eval uses.  The transaction banks
  are freed with the session.
* **Leader EP driver `qwen_mtp_tx_verify_batch_ep()`:** lazily initialises
  `q->qwen_tx` (`session_id`, max_m=5, policies, vocab split, anchor
  `committed_n`), sends BEGIN, runs the local half, waits for RESULT, merges
  with `ds4_tp_argmax_merge_half` (ties to rank 0 = lowest global id) and
  fills the transaction heads.  Any local failure still drains the worker
  RESULT and closes with an ABORT commit (`qwen_mtp_tx_ep_abort`), so the
  peer is never left waiting.
* **`qwen_mtp_session_k_cycle()`:** the phase-7a EP refusal is gone.  The
  cycle picks the EP driver when `ds4_gpu_tp_is_active()`, otherwise the
  phase-6a batch pass / serial oracle unchanged.  On EP, COMMIT_PREFIX is
  sent only after acceptance/select/repair, and the leader publishes after
  COMMIT_ACK.  Abort paths close the peer transaction first.
* **Gate sequencing:** `ds4_tp_qwen_leader_begin()` advances the operation
  counter before BEGIN is on the wire; the worker advances its own before it
  runs the verify, so both ranks see the same op_id/seq for the 48 per-layer
  gates (one per-token slot set per cycle).  A worker that rejects BEGIN
  makes the leader mark the pair failed instead of continuing desynced.
* **Test-only knobs:** `DS4_QWEN_TRACE_MTP=1` prints one line per EP cycle
  (local/peer/merged, gates this cycle, A/c/pending) plus per-cycle worker
  lines; `DS4_QWEN_MTP_FORCE_TOKENS=list` overrides predictor proposals in
  `ds4_session_qwen_mtp_spec_cycle` for adversarial A=0..K coverage.
* **`ds4_engine_mtp_draft_tokens()`** now returns the configured draft count
  for a ready Qwen predictor, which arms the CLI/server speculative branch
  (only reachable with the internal flag).
* The engine-create guard that refused TP+`--mtp` is relaxed only when
  `qwen_mtp_internal` is set.

### 2.2 `ds4_tp.c` / `ds4_tp.h`

* `ds4_tp_qwen_commit_local_fn` callback added; the worker transaction
  applies the retained prefix **before** sending COMMIT_ACK (a failing
  callback turns the ACK into ERR_STATE).
* `ds4_tp_qwen_worker_transaction_pre()` variant takes an already-decoded
  BEGIN; the `DS4_TP_FRAME_QWEN_VERIFY_BEGIN` payload is decoded by
  `ds4_tp_recv_command` into the new `ds4_tp_command.qwen_begin` field.
* `ds4_tp_worker_run` handles BEGIN before any generic command branch, owns
  a per-session `ds4_tp_qwen_tx`, anchors `committed_n` at the first
  transaction and serves the transaction with the ds4.c callbacks.

### 2.3 `ds4_cli.c`

* Hidden `--qwen-mtp-internal` flag (test-only; not in `--help`).
* Qwen MTP pending handling in both generation loops: the session head
  installed by the MTP cycle is used for the next iteration instead of
  re-sampling stale logits (the missing integration that made an MTP run
  print blank text and re-send the same first token).  `DS4_QWEN_TRACE_MTP`
  also logs the accepted greedy IDs.

### 2.4 Tooling

* `scripts/vk-test-guard.sh` — mandatory wrapper for Vulkan runs: session
  snapshot first, 1 Hz GTT/MemAvailable sampling to `*.memlog`, SIGTERM/
  SIGKILL of the test process group before memory exhaustion, post-run dmesg
  block.  `GTT_LIMIT_GIB` (64) / `MEM_FLOOR_MIB` (6000) overridable.
* `scripts/run_mtp_ep_7b.sh` — phase-7b pair runner: drains TTM on both
  ranks, copies/hashes the exact binary to the worker, runs the leader under
  the guard with the internal predictor, starts the worker without it,
  streams worker dmesg/telemetry and pulls the worker log.
* `tests/test_tp_verify_protocol.c` gains a real commit callback so the
  restore-before-ACK ordering is covered CPU-only.

## 3. Evidence

All artifacts under
`docs/handoffs/artifacts/qwen-mtp-phase7b-20260917/` unless noted.

| Run | Command / env | Result |
|---|---|---|
| Framing + commit callback | `make test-tp-verify-protocol && ./tests/test_tp_verify_protocol` | `ALL OK (TCP framing, no model, no GPU)`, commit calls == cycles |
| Forced single-node TP executor | `DS4_QWEN_MTP_VERIFY_TP=1 tests/test_qwen_mtp_session …` under the guard | all phase gates green, `ok (prime_ms=135.02 steps=50)`; GTT 51 GiB, no faults (`vk-guard-forced-tp-after-refactor.txt`) |
| Single-node full suite (after final code) | guard + `test_qwen_mtp_session` | `phase4 cycles ok`, `phase5 K sweep ok`, `phase6b qualified=0x5`, `phase6b-all K sweep ok`, `ok (prime_ms=117.05)`; GTT 51 GiB, MemAvailable min 35 GiB (`vk-guard-regression-session2.txt`) |
| MTP-OFF control | guard + `test_qwen4exp_vulkan_session` | all probes `max_abs=0` (`vk-guard-regression-off.txt`) |
| EP K=1 parity | `N=8 K=1 run_mtp_ep_7b.sh` with `DS4_QWEN_TRACE_MTP=1` | ON IDs `271,82,89×6` == OFF IDs; both print `szzzzzz`; 8 cycles, `gates_this_cycle=48` each |
| EP K=4 golden | `N=64 K=4` | 64 cycles × 48 gates, M=5→3→2, output **byte-identical** to `goldens/ep-enso.stdout` (63 bytes) |
| EP partial commit | `N=16 K=2 DS4_QWEN_MTP_FORCE_TOKENS=82,12345` | cycle 1 `A=1 c=2 m=3`, worker commit c=2 (B_2 restore), n 21→23, output prefix of golden |
| EP full accept | `N=16 K=2 DS4_QWEN_MTP_FORCE_TOKENS=82,89` | cycle 1 `A=2 c=3 m=3`, worker commit c=3, n 21→24, output prefix of golden |

Memory during the EP runs: leader GTT peak 30 GiB, MemAvailable min
≈59.5 GiB; worker GTT peak ≈27.8 GB, MemAvailable min ≈19 GiB.  Worker
dmesg clean; leader dmesg clean apart from the pre-existing 11:55 incident
lines.  One FFN fragment per gate follows structurally from the negotiated
fast cap (M·10,240 B ≤ 51,200 B at M=5 vs the 64-row cap); the 48-gate delta
per cycle is measured.

## 4. Crash incident and prevention (2026-09-17 11:55)

The lost session crashed Xorg/xfwm4 with `amdgpu: Not enough memory for
command submission!` during the forced single-node run; details in
`HANDOFF-2026-09-17-qwen-mtp-phase7b-recovery.md`.  Root cause is now
confirmed: the TTM **GPUReclaim** pool does not drain after a ds4 exit
(31.8 GiB retained here) and the next model load then exhausts real RAM.
The CPU-side proof: with GPUReclaim at 31.8 GiB the single-node admission
control refused startup (MemAvailable 58.2 GiB < planned 57.2 + 4.0 margin);
after `drain_local.sh 62000` (MemAvailable 75.1 GiB) the same run completed.

Protocol from now on for every Vulkan/GPU run:

1. `scripts/vk-session-snapshot.sh` first (done automatically by the guard).
2. Drain both ranks when a previous model run existed
   (`drain_local.sh 62000`, `drain_worker.sh 38000`); the 7b runner does it.
3. Run under `scripts/vk-test-guard.sh` (snapshot + GTT/RAM watchdog +
   post-run dmesg).  Do not run unguarded.
4. One model process per node; check dmesg on both ranks.

## 5. Hashes (worktree at this handoff)

| File | SHA256 (first 16) |
|---|---|
| `ds4.c` | `e73a1b8649c35a25` |
| `ds4_tp.c` | `856fb7d03cb99b93` |
| `ds4_tp.h` | `6e79f666f5769c4e` |
| `ds4_cli.c` | `12c636d8beef4ba3` |
| `tests/test_tp_verify_protocol.c` | `d38fbc14a579e96b` |
| `ds4` (Vulkan binary) | `69db465b74580e02` |
| `tests/test_qwen_mtp_session` (binary) | rebuilt after the final `ds4.c` edits |

## 6. Phase 8 boundary / open items

1. **Real acceptance**: on the enso prompt every predictor proposal was
   rejected (A=0 at K=1 and K=4), so MTP is a throughput loss there
   (2.68 t/s at K=4 vs 16.3 t/s OFF).  Run the §10 frozen matrix and report
   per-cell acceptance honestly; keep default-OFF if no cell wins.
2. **K=3** not run; K=2 and K=4 covered partial/full acceptance paths.
3. **Product integration**: CLI/server sampling, stop policy, sampling
   logits on EP, session save/load with EP, REWIND/epoch re-anchoring of the
   worker transaction (currently the next BEGIN after a rewind would fail
   ERR_N; the common prefill→decode path does not rewind).
4. **Performance**: overlap the local verify with the peer RESULT wait;
   measure gates/output and exposed wait per the §12 template.
5. Public `--mtp` must stay fail-closed (and default-OFF) until phase 8
   qualifies a repeatable net gain.
