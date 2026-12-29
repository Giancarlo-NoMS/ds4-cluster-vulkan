# HANDOFF — Qwen MTP Phase 4 (rollback/lifecycle completion), 2026-09-17

Executed plan: `plan_mtp.md` §4, §5.1, §5.2 and §11 phase 4, on top of the
Phase 3 transaction/K=1 oracle.  This phase closes the session lifecycle:
matching-prefix continuation rebuilds/re-primes the predictor, reset/
invalidate/rewind/load always leave a coherent frontier, the versioned Qwen
payload gains an optional predictor block, and the frontend stop policy is a
callback the transaction applies **before** finalize.  Public `--mtp` is
still fail-closed; this is diagnostic infrastructure, not promotion.

## 0. Baseline continuity

Phase 3 worktree hashes were re-verified before any edit
(`ds4.c 0236404b…`, `ds4.h 312ca767…`, `tests/test_qwen_mtp_session.c
67820ce3…`, binary `ds4 ed09fdd6…`), and the full Phase 3 session evidence
was reproduced unchanged.  Files touched this phase: `ds4.c`, `ds4.h`,
`tests/test_qwen_mtp_session.c`.  `ds4_qwen4exp.c/.h`, `Makefile` and the
target/predictor artifacts are untouched.

## 1. Architecture

### 1.1 Lifecycle predicate, rebuild and re-prime

* `qwen_mtp_session_frontier_ok(q, target_pos)` = `!failed && !needs_repair
  && carry_valid && primed_len == carry_pos && primed_len + 1 == target_pos`.
* `qwen4exp_session_sync` only takes the matching-prefix fast path when the
  predictor is absent, at a finalized frontier, or in `needs_repair` (the
  Phase 2C no-op: the target continues, drafting stays disabled).  An
  **unprimed or misaligned** predictor forces a full rebuild from token 0,
  which replays the retained prefix and primes the predictor from real target
  residuals — the plan's "mark MTP unprimed and rebuild from tokens" cost.
* `ds4_session_rewind` now primes during the replay (both token-only and
  batch rebuild paths) instead of leaving the predictor stale.  After a
  rewind the predictor sits at `pos-1` with the carry at `pos-1`.
* `ds4_session_load_payload` resets the predictor up front; reset/invalidate
  already funnel through `qwen4exp_reset_session_state`, which resets the
  transaction and the predictor together.

### 1.2 Session spec wrapper and frontend retain callback

* New public callback type in `ds4.h`:
  `typedef int (*ds4_spec_retain_fn)(void *ud, const uint32_t *tokens,
  uint32_t n);`.  It receives the verified candidate block and returns the
  retained count, which may only truncate.  The session applies EOG and the
  caller's output limit first, then the callback; a negative return aborts the
  transaction.  This is the exact `verify -> choose prefix -> finalize ->
  emit` split from §5.2, so a guard that fires inside the block leaves no
  hidden committed suffix.
* `ds4_session_qwen_mtp_spec_cycle` wraps one K=1 cycle; the public
  `ds4_session_eval_speculative_argmax` now branches to it **before** the
  generic `ds4_session_is_cpu` prologue (which would otherwise evaluate
  `first_token` twice).  The CLI reaches this path only when drafting is
  enabled, which stays false for public Qwen MTP; the CLI-side shadow
  think-repeat guard is therefore deferred to phase 8 with the callback API
  already in place.
* `qwen_mtp_session_k1_cycle` checks the session cancel callback before
  drafting: a cancelled cycle performs no target mutation, no draft and no
  checkpoint publication.

### 1.3 Predictor payload block (backward-compatible append)

The Qwen payload keeps header version `DS4_SESSION_PAYLOAD_VERSION = 2`; a
block is appended after the target QSA K/V payload when the predictor is
attached and at a finalized frontier.  Layout (`QMP1`, LE):

| Field | Size |
|---|---:|
| magic `QMP1`, version, flags, primed_len, carry_pos, pending argmax, pending value | 7 × u32 |
| carry R (10240 F32) | 40,960 B |
| K cache rows 0..primed_len-1 (512 F32 each) | primed × 2048 B |
| V cache rows 0..primed_len-1 | primed × 2048 B |
| raw indexer rows 0..primed_len-1 (128 F32 each) | primed × 512 B |

At the test frontier (n=26, primed=25) the block is **156,188 bytes**
(measured).  Only the live prefix is stored; future rows are overwritten by
the next step.  The transaction banks are never serialized, and
`ds4_session_save_payload` refuses an in-flight transaction.

* Old payloads (no block) load unchanged; the predictor is marked unprimed
  and the next matching-prefix sync rebuilds/re-primes.
* New payloads load into MTP-on sessions by restoring the block; a session
  without a predictor consumes and discards the block, so payloads remain
  portable between MTP-on and MTP-off.
* A new payload read by an old binary fails on trailing bytes (forward
  incompatibility only; the old→new direction is preserved).

## 2. Evidence (real target + real predictor)

```
$ DS4_QWEN_MTP_FILE=<mtp> ./tests/test_qwen_mtp_session <shard1>
qwen mtp session: phase4 cycles ok pos=29
qwen mtp session: phase4 guard/cancel ok
qwen mtp session: phase4 lifecycle ok
qwen mtp session: phase4 payload block bytes=156188
qwen mtp session: phase4 payload continuation max_abs=0
qwen mtp session: phase4 payload load ok
qwen mtp session: phase4 legacy payload ok
qwen mtp session: ok (prime_ms=127.63 steps=50)
```

All Phase 2C/3 evidence is unchanged in the same run (`repair oracle c2=1
max_abs=6.2e-4`, `repair2 oracle max_abs=4.3e-4`, chain
`[760,1156,369,9859]`, `gates=0`).  Phase 4 scenarios:

| Scenario | Result |
|---|---|
| 3 consecutive K=1 spec cycles via the session wrapper (second one output-limited to 1) against the MTP-off control | frontiers/positions bit-exact after every cycle, `pos=29` |
| public `ds4_session_eval_speculative_argmax` branch | consumes `first_token` once, mirrors the control frontier |
| retain callback truncating a forced full hit to 1 row / 0 rows | state hash equals control after 0/1 rows; no hidden suffix |
| guard callback consuming d1 | state hash equals control after `[b,d1]`, c=2 |
| cancellation before the draft | cycle refused, frontier hash unchanged at n |
| explicit predictor reset + matching-prefix sync | full rebuild, `primed=carry=n-1` |
| invalidate + matching-prefix sync | full rebuild, `primed=carry=n-1` |
| matching-prefix continuation to 28 tokens | predictor primed to 27 with carry 27 |
| in-flight transaction snapshot save | refused |
| snapshot roundtrip with predictor block | loaded predictor `primed=carry=25`, continuation `max_abs=0` vs the saved session |
| legacy payload (block truncated) | loads, predictor unprimed, spec cycle refused, sync rebuilds/re-primes |
| block-bearing payload into an MTP-off session | block skipped, checkpoint at n, continuation runs |

## 3. Exit gates (plan §11 phase 4)

| Gate | Result |
|---|---|
| Repeated cycles | pass (3-cycle loop + public wrapper) |
| Stop/limit truncation | pass (EOG/limit in the cycle, callback truncation, no hidden suffix) |
| Reset/invalidate/continuation | pass (rebuild + re-prime, frontier exact) |
| Save/load | pass (predictor block, legacy payloads, MTP-off portability, in-flight refusal) |
| EOS/guard | pass (EOG at b/d1 in phase 3; guard callback consumed/excluded cases) |
| Restore cost independent of context | by construction: `qwen_mtp_tx_restore_bank` copies fixed GDN/conv/PLE banks; QSA is prefix-only and never copied; `qwen_mtp_tx_select` metadata is O(layers) |
| No rejected/hidden token leaks | pass; only `v[0..c-1]` reach the checkpoint |
| Cancellation recovers | pass (pre-draft check; abort restores B_0) |
| Public `--mtp` fail-closed | pass (CLI exit 1, `--inspect` unchanged, MTP-OFF control green) |

Deliberately deferred to phase 5/8: K=2..4 recursion (banks already
preallocated for M≤5) and the CLI shadow think-repeat guard wiring, which
needs the public promotion path.

## 4. Regression suite

Green: `test-qwen4exp-{hc,qsa,output,moe,state,profile,mtp-ref}`,
`test-qwen-heads-partition`, `test-qwen-mtp-loader` (sparse + real CPU + GPU
fixed-input), `test-qwen4exp-vulkan-session` (MTP-OFF lifecycle,
`max_abs=0`).  `make vulkan-incremental -j16` is warning-clean for the new
code.  Public CLI checks unchanged:

```
$ ./ds4 --inspect --cpu -m <shard1> --mtp <mtp>
qwen-mtp: block=48 tensors=34 payload=3.84 GiB ratio=4 K=1 M=2 tokenizer=identity
$ ./ds4 --cpu -m <shard1> --mtp <mtp> -p hi -n 1
ds4: Qwen MTP runtime is not implemented yet (loader phase); ...
exit=1
```

## 5. Memory and dmesg

Full Phase 4 session test wall **1m40s** (Phase 3 was 1m10s; the extra time is
the payload/lifecycle rebuilds).  `mem_info_gtt_used` max sampled (1 s
interval) **54,766,067,712 B (51.0 GiB)**; GTT returns to baseline after the
process exits.  Target selective arena 46.62 GiB + predictor 3.85 GiB.
Zero `GPUVM`/`DEVICE_LOST`/ring-timeout/amdgpu-fault matches across all runs
in this session.

## 6. Hashes (this session, worktree)

| File | SHA256 |
|---|---|
| `ds4.c` | `1d8eb48a7394cf08eb96ce2b00acd60b3fae6abce1190a1db889da6860869ccc` |
| `ds4.h` | `5fd653e952d54a6593b8a62dd2741760c4589af3b0fb867da27d9fc4190498b0` |
| `ds4_qwen4exp.c` | `b74bf52c38b6b240fbeddffaa92ede8f2b704a86f381e3725240927b622a2067` (unchanged) |
| `ds4_qwen4exp.h` | `c2d52b6f2282fce22e9485c21c83a28bcff462509c524af6fbef9ec02de4d87a` (unchanged) |
| `tests/test_qwen_mtp_session.c` | `c86f3334f0ebdd5c286526cbae91c75ed7a77c5a01f30cc852da88556416302e` |
| `tests/test_qwen4exp_state.c` | `24b43ac2490406acaacac6f9f00fedab7ee75cc5333ca9194f997c4a9d672984` (unchanged) |
| `Makefile` | `ac3766d241a783dd03d3fcb54c7cf665a6e2333343b7d5e1f1f4a6d6ffe2f3dd` (unchanged) |
| `ds4` (Vulkan binary) | `8b4aa3eba15d9ffd4d5ca10e2c8cf93af0b7737caee5fa2c25922c0c911a8b26` |

## 7. Next: phase 5 boundary

> **Delivered 2026-09-17:** phase 5 (K=2/3/4 recursive serial oracle, every
> A=0..K against the MTP-off control and the CPU repair oracle) is complete;
> see `HANDOFF-2026-09-17-qwen-mtp-phase5-k-oracle.md`.  The text below is
> the historical boundary statement from the Phase 4 session.

Phase 5 extends the same transaction to K=2/3/4: recursive proposal buffers
(already allocated for M≤5), teacher-forced repair of rows
`n..n+c-2` (the loop in `qwen_mtp_session_repair` already handles `c>2`), and
depth-specific tests for every accepted prefix `A=0..K` plus capacity
shortening near the context/output tail.  The predictor payload block is
depth-independent (it stores only the committed prefix), so no payload format
change is expected.  Phase 6a (M-row batched verify) remains the dependency
for the mature verifier; nothing here starts it.
