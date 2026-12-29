# HANDOFF — Qwen MTP Phase 7b (EP M-row verifier) — RECOVERY CHECKPOINT, 2026-09-17

> **SUPERSEDED by `HANDOFF-2026-09-17-qwen-mtp-phase7b-ep-verifier.md`.** This
> file is kept as the incident/evidence record of the 11:55 desktop crash and
> the state recovered from the lost pi session; the phase-7b implementation,
> validation and prevention protocol are in the final handoff above.

Recovered work state after the 11:55 video-session crash during phase 7b
bring-up.  This file records exactly what exists in the worktree, what was
already proven, why the desktop died, and the next unfinished steps.  Read
together with `HANDOFF-2026-09-17-qwen-mtp-phase7a-ep-transport.md`.

## 1. What was already implemented in this (lost) session

Phase 7b partial, all in `ds4.c` on top of the 7a tree:

1. `g_qwen_moe_suppress_exchange` (file-static bool) and the guard in
   `qwen_moe_tensor()` so the per-token FFN exchange can be suppressed while
   an M-row band accumulates local routed+shared partials.
2. `qwen_vulkan_moe_verify_rows()` — exact per-row decode MoE arithmetic
   (same `qwen_moe_tensor()` chain as decode, exchange suppressed), each row
   copied into its slot of `x->batch_moe_out_gpu`, then **one**
   `qwen_vulkan_moe_tp_exchange_batch()` for the whole M-row band.  On a
   single rank the exchange is a no-op, so it is bit-identical to the per-row
   loop (that is how it was qualified).
3. `qwen_vulkan_executor_eval_verify_tp()` — the phase 6a exact per-row
   traversal with all-row R/argmax capture, prefix-bank capture and local
   half-vocab head when the vocab split is active.  Entry chosen in
   `qwen_vulkan_executor_eval_verify()`: EP active **or**
   `DS4_QWEN_MTP_VERIFY_TP=1` forces it single-node for differential testing.
4. Named hashes at the recovery point (worktree, no commit):
   * `ds4.c` = `aba66f873b3691a93522413a64f23743ba8306844ea56812c8f0034db3284b89`
   * `ds4_tp.c` = `3c4377bdf51eca0dc7850bcbe0ddb3115f2a444425df4f3d75074127ac376506` (7a, unchanged)
   * `ds4_tp.h` = `69ec2aefb3f6e7d016f575aefce552daa67078632375110982047f6fead27189` (7a, unchanged)
   * `ds4_cli.c` = `711441b7916eac590cdeacd63b7acd2445f47400767a78cb48d778b96177ad5e` (7a, unchanged)
   * `tests/test_tp_verify_protocol.c` = `27de618118aac015f18840f2940f72d73efebd13ea941655963ae714b52a0d96` (7a, unchanged)
   * `tests/test_qwen_mtp_session` binary = `fac483195eaaf5b0b19071f148941a4f38dfba51665b64c90d5f805d8a0f8c58`

Not yet done (was the next work item): extract the target transaction banks
so the worker rank can hold its own B_c, wire `QWEN_VERIFY_BEGIN` into
`ds4_tp_worker_run`, and drive BEGIN/RESULT/COMMIT from the leader's
`qwen_mtp_session_k_cycle()` (which still fail-closes under EP).

## 2. Evidence recovered from the crashed run

Command (launched 11:53:50, log survived the desktop crash because the test
process kept running after Xorg died):

```
DS4_QWEN_MTP_FILE=…/mtp-Qwen3.8-Flash-Next-Q8_0.gguf \
DS4_QWEN_MTP_VERIFY_TP=1 \
./tests/test_qwen_mtp_session …/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf
```

Full log `/tmp/phase7b_verify_tp.log` (also copy kept at
`docs/handoffs/artifacts/phase7b-20260917/phase7b_verify_tp.log`).  Result:
exit 0 with **every** phase gate green:

* `phase3 …`, `phase4 …`, `phase5 K sweep ok`
* `phase6b qualified=0x5`, `phase6b-all K sweep ok`
* `ok (prime_ms=124.63 steps=50)`

The phase-6b M-row timings differ from the non-forced 6b run (M=5
`row_ms=333.280` vs `330.833`; M=2 `132.800` vs `131.535`), confirming the
forced TP executor was the one actually measured.  So the M-row one-exchange
executor is functionally qualified single-rank at the recovery point.
Missing from this run: a GTT sampler (none was started), hence no clean peak
number for the TP path.

## 3. The crash: cause and evidence

`dmesg -T`:

```
[qui set 17 11:55:29 2026] amdgpu 0000:0f:00.0: [drm] *ERROR* Not enough memory for command submission!
[qui set 17 11:55:29 2026] amdgpu 0000:0f:00.0: [drm] *ERROR* Not enough memory for command submission!
[qui set 17 11:55:30 2026] amdgpu … VM memory stats for proc xfwm4(1005) … is non-zero when fini
[qui set 17 11:55:30 2026] amdgpu … VM memory stats for proc Xorg(866) … is non-zero when fini
```

No GPUVM fault, no ring timeout, no DEVICE_LOST, no OOM-killer message: this
is a **system/GTT allocation failure**, not a bad command.  Xorg/xfwm4 were
the processes whose command submission failed, so the window manager died
and took the pi session with it; the test process survived and wrote its log
until 11:59:34.

Machine budget: 91 GiB RAM + 94 GiB swap, GTT total 88 GiB
(`mem_info_gtt_total = 94489280512`).  The frozen model shards are 73.5 GiB
on disk and the MTP predictor is 3.85 GiB.  Successful 6b runs sampled
during the test peaked at 51.25–51.46 GiB GTT (samples:
`/tmp/phase7a_gtt_samples*.txt`); the pool drops back between processes.
The crashed run had neither page-cache nor swap headroom sampled, so the
most likely reading is RAM/swap exhaustion (mapped model + GTT shmem +
predictor + desktop) rather than a new 7b leak.  Treat it as a hard
environment limit: GPU runs must be monitored, not assumed safe.

## 4. Prevention protocol (mandatory for Vulkan runs from now on)

1. Always run `scripts/vk-session-snapshot.sh <out> "<label>" -- <cmd…>`
   immediately before the GPU command (already the plan §10 rule).
2. New: wrap authoritative runs in `scripts/vk-test-guard.sh`, which runs
   the snapshot, samples `mem_info_gtt_used` + `MemAvailable` once per
   second, kills the test (TERM then KILL) before GTT/RAM exhaustion can
   take the desktop, and records the post-run dmesg.
3. One model process per node; drain the worker with the existing
   `drain_worker.sh` before the pair starts.
4. Keep the GTT sampler running for every GPU qualification run and report
   the measured peak with the evidence.

## 5. Next step (phase 7b continuation)

1. Factor `qwen_mtp_tx` bank helpers to take the `qwen_mtp_tx *` directly so
   the worker can own an independent transaction (`qwen_mtp_tx` currently
   lives inside the leader-only `struct qwen_mtp_session`).
2. Add a worker-side verify/commit context in `ds4_session` and exported
   helpers:
   * verify: local frontier == `begin->n`, start tx, capture B_0, run
     `qwen_vulkan_executor_eval_verify_tp()` with bank capture, fill rows
     (rank-1 argmax offset to global for the vocab-split merge);
   * commit: restore B_c (never replay), publish `v[0..c-1]` to the local
     checkpoint, install the head, clear tx; ACK only after restore.
3. Add a commit callback to `ds4_tp_qwen_worker_transaction()` (internal API
   only) so the restore happens before `COMMIT_ACK`.
4. Wire `DS4_TP_FRAME_QWEN_VERIFY_BEGIN` into `ds4_tp_worker_run` before any
   generic command branch.
5. Leader: drive `ds4_tp_qwen_leader_begin/result/commit`, merge the local
   and worker half-vocab rows with `ds4_tp_argmax_merge_half()` (ties to
   rank 0), then reuse the existing acceptance/select/repair path.  Local
   verify failure must still drain the worker RESULT and send an ABORT
   commit; never leave the worker waiting on the control socket.
6. Remove the EP fail-closed guard in `qwen_mtp_session_k_cycle()` only when
   the whole cycle is wired and the K=1 EP oracle passes; K2..4 afterwards.
7. Trace exactly 48 verify gates/cycle, one FFN fragment per gate, zero
   draft gates, and restore without full-model replay.
