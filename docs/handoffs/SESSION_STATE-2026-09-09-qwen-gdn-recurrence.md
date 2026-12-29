# Session checkpoint — 2026-09-09 Qwen GDN recurrence

Resume from:
`docs/handoffs/HANDOFF-2026-09-09-qwen-gdn-recurrence-optimization.md`

Current code/build state:

- `make vulkan -j2` passed after the default-promotion and state-trace edits.
- The four-column Q/K tile-reuse recurrence path is now default for aligned
  prefill (`n_tokens > 1`, `n_tokens % 4 == 0`).
- Rollback/debug: `DS4_QWEN_EXPERIMENTAL_GDN_RECURRENCE_COL4=0`.
- Diagnostic state hashes: `DS4_QWEN_GDN_STATE_TRACE=1`; leave unset for
  normal performance runs.
- The previous production path is not deleted.

Validated authority:

- N=128 five pairs: 4,572.104 -> 4,330.853 mean GPU ms; 26.186 ->
  27.528 tok/s; +5.125% throughput.
- N=512 five pairs: 20,393.56 -> 19,420.49 mean prefill ms; 25.106 ->
  26.364 tok/s; +5.011% throughput.
- Exact logits and state hashes at N=512 boundaries 128/256/384/512.
- No new kernel-log GPU fault/reset deltas.

Saved artifacts:

`docs/handoffs/artifacts/qwen-gdn-recurrence-20260909/`

- `profile/` — fresh current control profile.
- `dispatch/` — old-shard dispatch histogram and dmesg snapshots.
- `probe/` — initial col4 profile and dmesg snapshots.
- `isa/` and `isa-col4/` — final ACO captures.
- `ab-n128/`, `ab-n512/` — five interleaved pairs and dmesg snapshots.
- `coverage/` — N=512 per-physical-batch expert analysis (reference only).
- `parity/`, `parity-n512/` — final-logit comparisons.
- `state-n512/`, `state-n512-output/` — state/output boundary hashes.
- `promotion/` — default and rollback smoke.
- `tmp/` — copied `/tmp/qwen-gdn-*.log` build logs.

No more experiment is required for this campaign.  On resume, verify status,
optionally run `git diff --check` on the campaign files, and use the final
handoff's single recommendation.
