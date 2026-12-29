# HANDOFF — Qwen MTP: group-batch verify A/B is a negative result (2026-09-18)

Scope: `plan_mtp.md` §11 phase 8 / §12 promotion gate on the corrected
decoder (`HANDOFF-2026-09-18-qwen-vulkan-first-decode-fix.md`).  This closes
the "batched small-M verify (group-batch VERIFY pass with replay)" lever
opened by `HANDOFF-2026-09-18-qwen-mtp-phase8-first-results.md` §4 item 1.

## 1. Headline

The group-batch verify + prefix-replay tier was implemented, A/B tested and
**removed**.  It fails on both required axes:

* **not exact**: the group (`eval_batch`) path diverges from the M=1 decode
  path at the **first verify row** of the first cycle (per-row argmax 524 vs
  batch argmax 4045 after the same pending token 5236), and at K≥2 the greedy
  trajectory deterministically stops at EOG after 21 tokens;
* **not faster**: even ignoring exactness, the full-batch verify costs
  0–8% less per row than the exact phase-6a verifier (M=2 is *slower*), i.e.
  ≈ one decode pass per row, and its partial-acceptance replay adds a second
  batch (~78 ms/cycle).

The exact tier is unchanged and still byte-identical to MTP-OFF.  Single-node
phase 8 therefore cannot be promoted through this route: at M≤5 a 512-expert
top-10 MoE gives ~1.05 expert selections per expert, so batched verify rows
cannot amortize expert weight reads, which is exactly what the measurements
show.  Keep MTP default OFF.

## 2. What was implemented and measured

`ds4.c`, 2026-09-18 ~21:49 (measurement binary `ds4` =
`4d756a27096c43a5…`):

* `DS4_QWEN_MTP_VERIFY_BATCH_REPLAY=1` selected a new
  `qwen_mtp_tx_verify_batch_replay()` that ran the M verify rows through
  `qwen_vulkan_executor_eval_batch()` (the prefill group executor) with a new
  all-row `qwen_verify_output` contract (per-row logits + argmax + R rows),
  kept only B_0, and on partial acceptance restored B_0 and replayed the
  retained prefix through the same executor (`qwen_mtp_tx_select_replay()`).
* a single-node `qwen-mtp-cycle:` trace was added next to the EP trace,
  emitting `m/A/c/tier/draft_ms/verify_ms/repair_ms/total_ms` per cycle.

Then the tier was **removed again** in this change (post-removal binary
`ds4` = `42fd1c3a48a869de…`): the flag, both transaction helpers, the
`tx->replay` field, the `eval_batch` all-row `vout` contract and the
`eval_batch` `vout` parameter are gone.  The `qwen-mtp-cycle` trace stays.

## 3. Tier timing sweep (single node, coding fixture, N=256)

`run_verify_tier_trace.sh`, one guard/snapshot for the whole sweep;
medians over all cycles of each run.

Exact phase-6a tier (default):

| K | M | cycles | ΣA | tokens/cycle | draft ms | verify ms | repair ms | total ms | verify ms/row | t/s | output |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 2 | 138 | 118 | 1.855 | 10.64 | 142.93 | 3.18 | 159.25 | 71.5 | 11.76 | = MTP-OFF |
| 2 | 3 | 104 | 152 | 2.462 | 23.65 | 210.28 | 5.99 | 241.47 | 70.1 | 10.26 | = MTP-OFF |
| 3 | 4 |  87 | 169 | 2.943 | 35.97 | 277.83 | 8.61 | 323.38 | 69.5 |  9.17 | = MTP-OFF |
| 4 | 5 |  75 | 181 | 3.413 | 46.41 | 344.59 | 10.54 | 402.42 | 68.9 |  8.52 | = MTP-OFF |

Replay tier (`DS4_QWEN_MTP_VERIFY_BATCH_REPLAY=1`):

| K | M | cycles | ΣA | stop | draft ms | verify ms | repair ms | total ms | verify ms/row | t/s | output |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | 2 | 137 | 120 | limit | 10.79 | 146.91 |  3.30 | 163.87 | 73.5 | 10.58 | diverges |
| 2 | 3 |  11 |  10 | EOG@21 | 23.96 | 208.18 | 77.85 | 312.83 | 69.4 | 6.48 | diverges |
| 3 | 4 |  10 |  11 | EOG@21 | 32.87 | 260.73 | 78.21 | 377.28 | 65.2 | 5.43 | diverges |
| 4 | 5 |  10 |  11 | EOG@21 | 48.31 | 317.12 | 78.55 | 453.01 | 63.4 | 4.39 | diverges |

Decode MTP-OFF on the same fixture = 67.8 ms/token (14.76 t/s).  `repair_ms`
for replay K≥2 includes the second replay batch; the K=1 `repair_ms` is
low only because 120/137 cycles were fully accepted (`c == M`, no replay).

The earlier A/B (`run_replay_ab.sh`) reproduces the same picture:
replay-k1 10.80 t/s vs strict-k1 11.64 t/s; strict-k1 stdout is
byte-identical to `mtp-off.stdout`, replay-k1 differs, replay-k4 EOGs at 21
tokens at 4.37 t/s (reproduced at 4.39 t/s by the sweep).

## 4. First divergence

Same prompt/prefill, same binary, env only:

```
strict : ntok=2 5236 524      ->  ntok=1 958     -> ...
replay : ntok=1 5236          ->  ntok=2 4045 958 -> ...
```

The first verify of pending token 5236 produces head argmax 524 in the M=1
path and 4045 in the group batch path.  There is no earlier state
difference: the prefill and priming are shared.  This is the known
unqualified batch primitive, not a transaction/select bug:

* phase 6b differential (`regression2.log`, `post-remove-mtp.log`):
  `hc`, `ple`, `conv` pass exact; `moe` fails
  (`R_max=1.1719923`, `logits_max=2.73361051`, `bank_mismatch=4`, `pass=0`);
  `all` fails the same way; `qualified=0xd`.
* `HANDOFF-2026-09-18-qwen-mtp-phase8-first-results.md` §4 item 2 already
  isolated the layer-0 MoE delta at 8.5e-4.
* the group executor also selects prefill kernels for QSA/GDN
  recurrence/HC outside the per-primitive qualification that plan §6
  requires; running it as the verifier skips all of it.

## 5. Why batching cannot amortize at M≤5

The measured per-row verify cost is flat at decode cost (68.9–73.5 ms vs
67.8 ms/token decode) for both tiers.  For the routed MoE: 512 experts,
top-10, M=5 rows = 50 selections; expected distinct experts
`512·(1 − (1 − 1/512)^50) ≈ 47.5`, i.e. ≈1.05 selections per expert, so no
expert weight read is shared across rows.  Prefill's 28.5 ms/token needs
M=64 (≈1.75 selections/expert plus batched QSA/GDN); that reuse does not
extrapolate to M=5.

Upper bounds with the *measured exact* tier (median costs; OFF = 67.8
ms/output):

| K | M | perfect-acceptance cycle ms | ms/output (real draft) | ms/output (free draft) |
|---|---:|---:|---:|---:|
| 1 | 2 | 156.75 | 78.4 | 73.1 |
| 2 | 3 | 239.92 | 80.0 | 72.1 |
| 3 | 4 | 322.41 | 80.6 | 71.6 |
| 4 | 5 | 401.54 | 80.3 | 71.0 |

Every bound is above 67.8: even 100% acceptance plus a zero-cost draft would
still lose.  Granting the replay tier exactness and its best measured row
cost (M=5, 63.4 ms/row) plus a free draft gives (317.12+10.54)/5 = 65.5
ms/output — a ~3% win under three false assumptions.  The reduced-vocabulary
draft (roadmap item 6) cannot change the conclusion either.

## 6. Decision and next steps

* The replay tier is removed from the tree; `DS4_QWEN_MTP_VERIFY_BATCH_REPLAY`
  no longer exists.  `run_replay_ab.sh` in the artifact directory is
  historical: with the flag gone its "replay" cells silently run the exact
  tier.
* Phase 8 single-node promotion is a documented negative result; MTP stays
  default OFF.  Further single-node kernel work on the roadmap (exact
  small-M MoE, snapshot-capable recurrence, small-M QSA) can only recover
  the 0–8% gap measured between the inexact group executor and the exact
  tier, so it is not justified by throughput.
* EP has the same single-node verifier arithmetic on each rank; its phase-8
  K cells (9.45 t/s at K=4 vs OFF 14.45) are already far above OFF and the
  batched exchange amortization does not change the verify cost.  No EP
  promotion either.

Post-removal validation (all under `vk-test-guard`):

* `tests/test_qwen4exp_vulkan_session`: rc=0;
* `tests/test_qwen_mtp_session` with `DS4_QWEN_MTP_FILE`: rc=0, zero FAIL,
  `phase6b qualification ok`, `ok (prime_ms=122.07 steps=50)`;
* CLI K=1 coding N=256 on the rebuilt binary: stdout byte-identical to
  `mtp-off.stdout`, 11.69 t/s, 138 `qwen-mtp-cycle` lines.

## 7. Artifacts

`docs/handoffs/artifacts/qwen-vulkan-decode-20260918/`:

* `run_verify_tier_trace.sh`, `tier-exact-k{1..4}.*`, `tier-replay-k{1..4}.*`,
  `tier-trace-snap.txt{,.postrun,.memlog,.gtt_peak,.mem_min}`;
* earlier A/B: `run_replay_ab.sh`, `replay-k1.*`, `replay-k4.*`,
  `strict-k1.*`, `replay-ab-snap.txt{,.postrun,.memlog,...}`;
* post-removal: `post-remove-regression.log`,
  `post-remove-regression-snap.txt*`, `post-remove-mtp.log`,
  `post-remove-mtp-snap.txt*`, `post-remove-k1.{stdout,log}`,
  `post-remove-k1-snap.txt*`.

## 8. Hashes

| Item | SHA256 (first 16) |
|---|---|
| `ds4` measurement binary (A/B + tier sweep) | `4d756a27096c43a5` |
| `ds4` post-removal binary | `42fd1c3a48a869de` |
| `ds4.c` post-removal | `69c980cbc8f1b500` |
| `tests/test_qwen_mtp_session` post-removal | `93cb1e0a3ef947cc` |
| `run_verify_tier_trace.sh` | `04c3f060b98e19a5` |
| `run_replay_ab.sh` | `f66742c289d87ec5` |
