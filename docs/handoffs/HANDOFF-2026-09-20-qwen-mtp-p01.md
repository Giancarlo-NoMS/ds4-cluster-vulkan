# HANDOFF — Qwen MTP P0.1 + P3.4 closed: disabled-mode fix, corrected matrix, TTFT accounting, cache-only prime (2026-09-20)

## 1. State to trust

| Item | SHA256 (first 16) |
|---|---|
| `ds4` | `b5bca3b36a098a11` |
| `ds4.c` | `39cbf0ff42fdcd7a` |
| `ds4.h` | `e02526609eb737aa` |
| `ds4_cli.c` | `f34b0779c168f8b9` |
| `tests/test_qwen_mtp_session` | `610005bafe1061cb` |

`ds4` includes: P0.1 disabled-mode fix, TTFT accounting accessor and
`ds4: mtp-accounting:` line, P0.2 monotonic single-node cycle id, and P3.4
cache-only teacher forcing for prime/repair.  Qualification on this binary:
rc=0, zero FAIL, `qualified=0x3d`, four m2 differentials
(`phase6b m2 head-exact/hc/share/conv`) `pass=1`, `ok (prime_ms=42.32
steps=50)` (`/tmp/p34-qual.log`, guard exit 0, no GPU faults); the entire
test output is byte-identical to the full-step build except the
`prime_ms` counter.

## 2. P0.1 — what was done

### 2.1 Disabled mode no longer pays the prime (`DS4_MTP_SPEC_DISABLE=1`)

`ds4.c`:

1. `struct qwen_mtp_session` gains `bool spec_disabled`, resolved once in
   `qwen_mtp_session_create` from `DS4_MTP_SPEC_DISABLE` (env present ⇒
   disabled, matching the CLI/server guards).
2. `qwen_mtp_session_prime_rows` returns `true` immediately when
   `spec_disabled`, before reading any target residual, before the tape copy
   and before any GPU dispatch.  This **central** guard covers all five call
   sites (`qwen4exp_cpu_eval_token`, both `qwen4exp_session_sync` prefill
   paths, and both `ds4_session_rewind` rebuild paths — the audit listed only
   the first three, but the rewind paths paid the same cost).
3. `qwen4exp_session_sync` treats a disabled predictor as prefix-reusable so
   multi-turn prefix reuse matches pure OFF.
4. `qwen_mtp_payload_read` discards a predictor block on a disabled session,
   exactly like the no-predictor path.
5. CPU fallback no longer refuses a disabled predictor (no non-primed draft
   is possible).

### 2.2 Single-node coding fixture (94-token prompt, N=128, promoted envs)

| mode | prefill t/s | generation t/s | ratio | stdout |
|---|---:|---:|---:|---|
| pure OFF (no `--mtp`) | 37.40 | 15.345 | 1.000 | `0ab348b7…` |
| disabled (`--mtp` + DISABLE) | 37.09 | 15.295 | **0.997** | `0ab348b7…` |
| ON | 34.59 | 16.68 | **1.087** | `0ab348b7…` |

Before the fix the teacher-forcing OFF was 14.60/14.55 t/s (prefill ~34.4);
disabled is now indistinguishable from pure OFF and ON is unchanged.  The
corrected single-node coding ratio is **1.087–1.096×**, matching the audit
correction.

Artifacts: `docs/handoffs/artifacts/qwen-mtp-p01-20260920/SUMMARY-single-node.md`,
`p01-{offpure,offdis,on}-r{1,2}.*`, `p01-acc-coding-*`.

### 2.3 Corrected EP matrix (pure OFF vs paired ON, same binary)

All 14 cells ran with the P0.1 binary `b29c37e0…` (same build as the
single-node cells), OFF first / ON last in reverse order, every leader under
the guard, same binary hash in every manifest, zero guard/dmesg faults.

| fixture | ctx / N | OFF pre | ON pre | OFF gen | ON gen | **gen ratio** | E[c] | stop | exact |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| coding | 4096 / 128 | 46.31 | 42.02 | 15.92 | 17.60 | **1.106×** | 1.939 | limit 128 | golden |
| enso | 4096 / 64 | 27.85 | 26.76 | 15.92 | 14.38 | **0.903×** | 1.561 | limit 64 | golden |
| instruction | 4096 / 128 | 28.27 | 26.92 | 15.84 | 17.15 | **1.083×** | 1.855 | limit 128 | golden |
| 2k | 4096 / 128 | 63.62 | 49.66 | 15.73 | 15.13 | **0.962×** | 1.803 | limit 128 | golden |
| 2k | 4096 / 256 | 64.16 | 49.53 | 15.81 | 15.25 | **0.965×** | 1.816 | limit 256 | ON==OFF |
| 8k-gen | 9216 / 128 | 60.16 | 43.11 | 15.39 | 12.84 | **0.834×** | 1.571 | eog @22 | golden |
| 8k-gen | 9216 / 256 | 60.19 | 43.05 | 15.63 | 12.23 | **0.782×** | 1.571 | eog @22 | ON==OFF |

Every stripped stdout matches the corrected pre-MTP goldens (`967af811…`
coding, `5093c24a…` enso, `c3a8e6eb…` instruction, `cad717e7…` ep-2k,
`74f8374b…` ep-8k-gen) or its paired OFF.  E[c] reproduces the 2026-09-19
matrix exactly (ON path unchanged).

Artifacts: `docs/handoffs/artifacts/qwen-mtp-p01-ep-20260920/SUMMARY-EP.md`,
`p01-ep-{coding,enso,instr,2k128,2k256,8k128,8k256}-{offpure,on}-*`,
`campaign.log`, `campaign-on.log`, `analyze_p01_ep.py`.

### 2.4 TTFT / prime accounting

New public accessor `ds4_session_qwen_mtp_prime_stats()` (declared outside
`DS4_TEST_HOOKS`) plus an env-gated CLI line
(`DS4_QWEN_TRACE_MTP=1`):

```
ds4: mtp-accounting: predictor=1 prime_ms=9162.6 prime_steps=2040 prefill_s=47.679 ttft_s=47.865 prompt_tokens=2025 generated=38
```

Single-node results (`fb389e59…` build; disabled and pure OFF byte-identical
on all fixtures):

| fixture | tokens | OFF TTFT s | ON TTFT s | Δ TTFT | prefill-only prime |
|---|---:|---:|---:|---:|---:|
| coding | 94 | 2.507 | 2.963 | **+0.46 s (+18%)** | ~3.0 ms/step |
| 2k | 2025 | 38.682 | 47.865 | **+9.18 s (+24%)** | ~4.4 ms/step |
| 8k-gen | 8024 | 159.846 | 211.659 | **+51.8 s (+32%)** | ~6.4 ms/step |

`prime_ms` (host dispatch wall) matches the prefill delta within 2% at 2k/8k,
so the accumulator is trustworthy for attribution.  It includes decode
repair steps (`prime_steps` > prefill tokens: e.g. 8k 8031 = 8023 prefill +
8 repair), so use the prefill wall difference for the TTFT split.

## 3. Promotion verdict (restated, item 4)

* **MTP stays default-OFF / opt-in.**  Against the pure OFF the only
  positive cells are short-prompt 128-token generation: EP coding 1.106×,
  instruction 1.083× (single-node coding 1.087–1.096×).  The +10% product
  target is met there, but not on enso (0.903×), 2k (0.962/0.965×) or 8k
  (0.834/0.782×).
* The 8k cells are worse than the old matrix claimed (0.886×): the true
  generation ratio is 0.78–0.83× because the pure OFF no longer pays ~8 ms
  per ordinary decode token.  The prime adds ~52 s of TTFT before the first
  token and EOG truncates at 22 tokens.
* K stays 1 (marginal verify row 124–134 ms/token).  Public `--mtp` stays
  fail-closed until a long-context win and a deterministic profitability
  policy exist.
* `DS4_MTP_SPEC_DISABLE=1` is now a valid no-prime OFF for measurement, but
  `MTP_OFF=1` (no predictor at all) remains the independent oracle.

## 4. Next work (priority order)

0. **P0.2 single-node cycle id — done.**  `qwen_mtp_session_k_cycle` now
   increments `q->qwen_cycle` per attempted cycle (EOG boundaries do not
   consume an id), so `qwen-mtp-cycle:` prints `cycle=1..N` instead of
   `cycle=0`; verified `cycle=1..68` on the coding ON run.  The remaining
   P0.4 executor-tier/fallback fields are still open.
1. **P3.4 — closed as cache-only teacher forcing.**  During teacher
   forcing the predictor's attention output, FFN/MoE and head are dead; only
   `k_cache`/`v_cache`/`index_raw` rows persist.  `mtp_gpu_prime_step` now
   writes only those rows; prime −83…−88 %, TTFT overhead on 2k/8k down to
   4–8 % (was 24–32 %), coding ratio 1.130×, repair −63…−80 % per cycle.
   Exactness: qualification output byte-identical to the full step except
   `prime_ms`; all goldens unchanged.  A/B opt-out
   `DS4_QWEN_MTP_PRIME_FULL_STEP=1`.  Details:
   `docs/handoffs/artifacts/qwen-mtp-p34-20260920/SUMMARY-P34.md`.
   EP 2k-128 confirmed (prefill 49.66→60.20, gen 0.962×→0.994×); the EP
   coding cell was interrupted by the worker hard hang (§6).
2. **Adaptive profitability policy (K=0 fallback)** — now the top open
   item: with TTFT fixed, the remaining 2k/8k deficit is the verify-cycle
   economics (≈120 ms/cycle, E[c]≈1.6–1.8, EOG truncation).  E[c] alone does
   not separate 2k (1.803, loses) from coding (1.939, wins); the budget
   mixes prompt length, output budget and acceptance.  Count the policy
   cost, keep validation deterministic, keep the coding cells positive.
3. **Verify-cycle cost** (draft/verify/repair shares) drives the 2k/8k
   cells; the prime is no longer the blocker.
4. **P3.3 requantized compact head** (small, ~0.3–0.5 ms/cycle).
5. **P0.4 instrumentation** — executor tier/fallback fields.
6. Lower priority: P4.2 selector sharing, P1.2/P1.4 only if K>1 ever wins.

## 5. Measurement protocol notes / gotchas

* EP runs: `scripts/run_mtp_ep_7b.sh <label> <prompt> [extra]`,
  `PCT=50 CTX=… N=… K=1 MTP_OFF=1`, `DS4_EP7B_ART=<dir>`, `TPENV=…`.  The
  script drains TTM on both ranks, syncs/hashes the binary, runs the leader
  under the guard and streams worker dmesg/telemetry.  `MTP_OFF=1` omits
  `--mtp` entirely.
* Detach long campaigns with `setsid nohup … &` and poll; a guard/leader
  started in the background by a foreground tool call can outlive the call.
  Never `pkill -f <pattern>` where the pattern matches the invoking shell.
* The machine / cluster was clean for the P0.1 campaigns: worker up,
  `watchdog`-style telemetry zero worker-down events, all 14 EP cells
  (`b29c37e0…`) and all 15 single-node guard postruns exit 0 with no GPU
  faults.  Only the known UFW BLOCK dmesg noise appears.
* **Worker hard hang at the end of the P3.4 confirmation** (2026-09-20
  ~14:02): the EP 2k-128 ON cell (cache-only prime) completed 71 clean
  cycles with the same binary/policy, then the EP coding-ON cell aborted at
  cycle 2, layer 0 gate 1 with `timeout waiting Qwen fast RDMA gate seq
  145` and the TCP fallback failed; the worker became unreachable (`No route
  to host`; telemetry `sleep: Input/output error` then server timeout) and
  is still down as of this handoff.  Captured worker dmesg shows only
  ordinary USB events; no kernel fault lines were streamed before the link
  dropped.  Failed artifacts preserved as
  `docs/handoffs/artifacts/qwen-mtp-p34-20260920/FAILED-worker-hang-p34-ep-coding-on-*`.
  This is the same hang class as 2026-09-19 (worker unreachable, no fault
  lines).  **Next session: power-cycle the worker, capture
  `journalctl -b -1 -k` before doing anything else, then re-run EP coding
  ON with `b5bca3b3…`.**  The cache-only prime runs leader-side only and
  cannot hang the worker; the single-node exactness gate and the EP 2k cell
  are unaffected.
* Build protocol unchanged: `make vulkan-shaders && make vulkan-incremental
  -j1 && make tests/test_qwen_mtp_session -j1`; verify
  `build/vulkan/obj/ds4_mtp_test_hooks.o` is newer than `ds4.c` after every
  edit (it is not rebuilt by `vulkan-incremental`).
* Reference stdout: coding N=128 `0ab348b773787abd9340b0105fdebcfb`; EP
  goldens in
  `docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/baseline-pre-mtp-20260918-corrected/goldens/`.
