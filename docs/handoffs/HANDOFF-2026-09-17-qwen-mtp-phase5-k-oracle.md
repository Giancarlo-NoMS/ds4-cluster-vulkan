# HANDOFF — Qwen MTP Phase 5 (K=2/3/4 serial oracle), 2026-09-17

Executed plan: `plan_mtp.md` §3.1 (recursive proposals), §5 (acceptance
boundaries), §5.1 (predictor repair), §11 phase 5.  The Phase 3/4 transaction
and lifecycle are unchanged; this phase generalizes the cycle from K=1 to
K=2/3/4 and proves every accepted-prefix length against the serial target and
the CPU predictor oracle.  Public `--mtp` stays fail-closed.

## 0. Baseline continuity

Phase 4 worktree hashes were re-verified before edits (`ds4.c 1d8eb48a…`,
`ds4.h 5fd653e9…`, `tests/test_qwen_mtp_session.c c86f3334…`, binary
`ds4 8b4aa3eb…`), and the full Phase 4 session evidence was reproduced.
Files touched: `ds4.c`, `ds4.h`, `tests/test_qwen_mtp_session.c`.
`ds4_qwen4exp.c/.h`, `Makefile` and model artifacts are untouched.

## 1. Architecture

### 1.1 Recursive draft with stop-token termination

`qwen_mtp_session_draft_ex(q, support, w, b, K, stop_token, out_tokens,
out_n, err)` runs the existing single-block recursion and now:

* reports the actual number of proposals in `out_n`;
* stops **after** emitting a proposal equal to `stop_token` (the EOG row is
  kept in the candidate list so the target can accept or reject it, but no
  later proposal is conditioned on consuming it);
* keeps `primed_len = carry_pos + made`, `carry_valid=false`,
  `needs_repair=true` as before.

`qwen_mtp_session_draft` remains a K-only wrapper (`stop_token=-1`), so the
Phase 2C/3 recursive chain tests are unchanged.

### 1.2 General K cycle

`qwen_mtp_session_k_cycle(s, b, K, forced, eos, max_output, retain, ud,
out_c, out_tokens[5], out_pending, out_pending_head_valid, …)`:

1. validates the primed frontier and the target position (`n`);
2. caps K with `qwen_mtp_cycle_k_cap`: `min(configured, banks-1,
   ctx - n - 1, max_output-1)`; `max_output <= 1` keeps exactly one proposal
   row so the first-proposal row stays materialized and the policy can still
   truncate to 0; no room for `b+1` returns 0 (ordinary decode);
3. drafts K candidates (natural, stop-aware) or uses a caller-forced
   candidate list while still advancing the predictor with the natural draft
   (`forced` mode);
4. starts the transaction and serially verifies `M = K_use + 1` rows
   `v = [b, d1..dK_use]`, capturing B_1..B_{M-1}, the R rows and per-row
   heads;
5. computes `A =` longest prefix with `v[i+1] == argmax(P_i)` (lowest-ID
   argmax) and `c_accept = 1 + A`;
6. applies EOG/output-limit/frontend-callback truncation;
7. `tx_select(c)`, then §5.1 repair with the true R rows and retained
   tokens (loop already supports `c` up to 5);
8. publishes exactly `v[0..c-1]` and returns `pending = argmax(P_{c-1})`.

`qwen_mtp_session_k1_cycle` is kept as a thin K=1 compatibility wrapper for
the phase 3/4 tests.  The session wrapper
`ds4_session_qwen_mtp_spec_cycle` now takes K from the engine
(`--qwen-mtp-k`, default 1) instead of hardcoding K=1.

### 1.3 Test surface

New hooks: `ds4_test_session_mtp_k_cycle` (forced candidate list, 5-token
output) and `ds4_test_mtp_cycle_k_cap` (pure capacity policy).  The session
test engine now opens with `qwen_mtp_k=4` so the full M=5 bank set exists;
the public path is unaffected.

## 2. Evidence (real target + real predictor)

Full session test: **3m06s**, exit 0.  Capacity/policy matrix plus the
K×A sweep (measured values, `max_abs` = CPU-oracle vs repaired GPU next
proposal):

| K | A | c = 1+A | oracle top1 | max_abs |
|---:|---:|---:|---:|---:|
| 2 | 0 | 1 | 32/32 | 1.42e-3 |
| 2 | 1 | 2 | 1235/1235 | 1.41e-3 |
| 2 | 2 | 3 | 26/26 | 6.2e-4 |
| 3 | 0 | 1 | 32/32 | 1.42e-3 |
| 3 | 1 | 2 | 1235/1235 | 1.41e-3 |
| 3 | 2 | 3 | 26/26 | 6.2e-4 |
| 3 | 3 | 4 | 26/26 | 4.3e-4 |
| 4 | 0 | 1 | 32/32 | 1.42e-3 |
| 4 | 1 | 2 | 1235/1235 | 1.41e-3 |
| 4 | 2 | 3 | 26/26 | 6.2e-4 |
| 4 | 3 | 4 | 26/26 | 4.3e-4 |
| 4 | 4 | 5 | 26/26 | 6.7e-4 |

For every case the test also requires: retained tokens equal `v[0..c-1]`,
tested position `n+c`, GDN/conv/PLE state hash bit-equal to the MTP-off
control after the same rows, pending head equal to the control argmax, and
the repaired predictor producing the same next proposal as the CPU oracle
replayed from the transaction's true residual rows (gate 0.02; worst
measured 1.42e-3).  All previous phase evidence is in the same run
(`phase3 repair`, `phase4 cycles/lifecycle/payload`).  Dense sweep line:

```
qwen mtp session: phase5 K sweep ok
```

## 3. Exit gates (plan §11 phase 5)

| Gate | Result |
|---|---|
| Proposal recursion K=2/3/4 | pass (`draft_ex`), recursive chain K=1..4 still matches the CPU oracle in the Phase 2B tier |
| Every A=0..K matches serial target | pass (table; every c exact) |
| Teacher-forced draft repair for every A | pass (GPU next proposal == CPU oracle on true R rows, 12/12) |
| Full acceptance does not retain guessed streams | pass (A=K cases: repair replaces all K recursive rows before the next draft) |
| Banks/capacity handling | pass (`qwen_mtp_cycle_k_cap` matrix; M capped at 5; context tail returns 0) |
| Stop proposing after a stop token | implemented in `draft_ex`; positional EOG truncation covered by the multi-row policy matrix (natural drafts on this prompt never emit EOG) |
| Context tails shorten M | pass (pure cap: `(4,60,64,-1)=3`, `(4,63,64,-1)=0`) |
| No hidden/rejected tokens | pass (checkpoint position == n+c after each case) |
| Public fail-closed | pass (CLI exit 1, `--inspect` K=1 M=2) |

Not done here (phase 6a): M-row **batched** verify.  The serial oracle still
costs up to M full target passes per cycle; that is the diagnostic reference
the batched verifier must match.

## 4. Regression suite

Green: `test-qwen4exp-{hc,qsa,output,moe,state,profile,mtp-ref}`,
`test-qwen-heads-partition`, `test-qwen-mtp-loader` (sparse + real CPU + GPU
fixed-input), `test-qwen4exp-vulkan-session` (MTP-OFF, `max_abs=0`).
`make vulkan-incremental -j16` warning-clean for the new code.  Public CLI
checks unchanged (exit 1 fail-closed, inspect ok).

## 5. Memory and dmesg

`mem_info_gtt_used` max sampled (1 s) during the full run
**55,412,666,368 B (51.6 GiB)** with the M=5 bank set; GTT returns to
baseline after exit.  Zero `GPUVM`/`DEVICE_LOST`/ring-timeout/amdgpu-fault
matches.

## 6. Hashes (this session, worktree)

| File | SHA256 |
|---|---|
| `ds4.c` | `d792b00895915ca93aa3bc04529e397938c0da31f23107c3a7f51a2fe373e132` |
| `ds4.h` | `41592309cf5d650e419ecc5e2407f8b02e7380dec9b1f8af774ad3e6c1bf664c` |
| `ds4_qwen4exp.c` | `b74bf52c38b6b240fbeddffaa92ede8f2b704a86f381e3725240927b622a2067` (unchanged) |
| `ds4_qwen4exp.h` | `c2d52b6f2282fce22e9485c21c83a28bcff462509c524af6fbef9ec02de4d87a` (unchanged) |
| `tests/test_qwen_mtp_session.c` | `97c383243375c260cd3e143524f2e8cf30ab344089c7f527a868c86dc2c6828c` |
| `tests/test_qwen4exp_state.c` | `24b43ac2490406acaacac6f9f00fedab7ee75cc5333ca9194f997c4a9d672984` (unchanged) |
| `Makefile` | `ac3766d241a783dd03d3fcb54c7cf665a6e2333343b7d5e1f1f4a6d6ffe2f3dd` (unchanged) |
| `ds4` (Vulkan binary) | `c9e6a16b3ae2ceea385ef9c4ae9eee1fce1f19565627072f2189a7ac89c0d902` |

## 7. Next: phase 6a boundary

> **Delivered 2026-09-17:** phase 6a (single-node M-row VERIFY pass, all-row
> capture, prefix banks, deferred commit, transaction/cycle integration) is
> complete; see `HANDOFF-2026-09-17-qwen-mtp-phase6a-verify.md`.  The text
> below is the historical boundary statement from the Phase 5 session.

Phase 6a replaces the M serial full-model target calls with one M-row target
VERIFY pass: execution purpose, all-row head/R capture, deferred metadata
commit, GDN/PLE prefix snapshots, per-row QSA and one FFN exchange per layer.
The phase-5 sweep is the exactness oracle for that work: for every K and A,
the batched result must match the states/hashes measured here.  EP protocol
(7a/7b) and product promotion (8) remain out of scope; public `--mtp` stays
fail-closed.
