# PROMPT — resume: Qwen MTP remaining work (2026-09-20)

Self-contained continuation prompt for a fresh session.  The MTP campaign is
functional and bit-exact on both single-node and EP, the +10% product target
is met on coding-like workloads, and the official EP matrix has been run —
but a measurement correction found at the end of 2026-09-19 changes the
priority order.  Read this file top to bottom before touching code.

## 1. State to trust

**Binaries (rebuild and confirm before trusting):**

| Item | SHA256 (first 16) |
|---|---|
| `ds4` | `808cbe73cb1ab46c` |
| `ds4.c` | `1629a939c6c469b2` |
| `ds4_vulkan.c` | `2563d3f7ed7e995b` |
| `ds4_gpu.h` | `56744de063d7ca74` |

The current `ds4` includes: P1 small-M band (TM=2 HC/Q5/Q6/Q4/QSA, deferred
ssm_out), P2 direct state banks, P3.1 device draft-MoE reduction, P3.2
compact shortlist head, P4 QSA projections in band, P4.3b routed union pair
batch (opt-in, measured neutral), and P5 EP band verifier + per-rank direct
banks + K=1 policy.

**Promoted measurement policy (single-node):**

```bash
DS4_QWEN_MTP_STATE_BANKS=1
DS4_QWEN_MTP_VERIFY_BATCHED=full-exact   # hc+ple+conv+share+head
DS4_QWEN_Q4_TM2=1 DS4_QWEN_HC_TM2=1 DS4_QWEN_Q5_TM2=1 DS4_QWEN_Q6_TM2=1
DS4_QWEN_GDN_SSM_OUT_BATCH=1
DS4_QWEN_QSA_PROJ_BATCH=1 DS4_QWEN_QSA_OUT_BATCH=1
DS4_QWEN_Q6_F32_TM2=1
DS4_QWEN_MTP_HEAD_TOPK=47149
DS4_QWEN_MTP_MOE_DEVICE=1
# DS4_QWEN_MOE_PAIR_BATCH is NOT enabled (recorded neutral/negative)
```

**Promoted EP policy:** the same MTP/draft envs plus the EP base
(`DS4_VK_MEM_NO_DEVICE_LOCAL=1 DS4_QWEN_EXPERT_MODE=ep
DS4_QWEN_RDMA_FAST_MAX_ROWS=64 DS4_QWEN_RDMA_FAST_RING=4`) and
`DS4_QWEN_TRACE_MTP=1`.  The EP band is selected by
`DS4_QWEN_MTP_VERIFY_BATCHED=full-exact` on **both** ranks; unset it to fall
back to the phase-7b per-row TP executor.  See
`docs/handoffs/HANDOFF-2026-09-19-qwen-mtp-p5-ep-band.md`.

**Key results (do not re-derive):**

* Single-node coding fixture N=128: paired ON **16.63/16.67 t/s** vs OFF
  **14.60/14.55** = **1.142×** (stdout byte-identical `0ab348b7…`).
* EP coding fixture N=128: ON **18.01/18.22 t/s** vs TF-OFF 15.14/15.27;
  K=2/3/4 = 12.88/11.66/10.87 (E[c]=1.94, marginal verify row 124–134
  ms/token → K=1).
* Official EP matrix (18 cells, all outputs exact vs paired OFF and vs the
  corrected pre-MTP goldens): see
  `docs/handoffs/artifacts/qwen-mtp-p5-matrix-20260919/MATRIX-SUMMARY.md`.
* **Measurement correction (top priority for tomorrow):** the
  `DS4_MTP_SPEC_DISABLE=1` OFF still loads and primes the predictor
  (`qwen4exp_cpu_eval_token` + prefill batch call
  `qwen_mtp_session_prime_rows` whenever `s->qwen_mtp` exists).  The true
  pre-MTP control (no `--mtp`) is much faster:
  * 2k-128 pure OFF **15.80 t/s / prefill 64.2 t/s** vs TF-OFF 13.95/48.9
    and ON 15.21 → corrected 2k ratio **0.963×**.
  * coding-128 single-node pure OFF **15.20 t/s** vs ON 16.65 → corrected
    **1.096×**.
  * The prime costs ~5 ms per prefill token and ~8 ms per ordinary decode
    token.
* The EP matrix had one worker hard hang on the first direct-bank run
  (30 clean cycles, then unreachable; no kernel fault lines).  After a
  power-cycle, 2/2 direct-bank runs and all 18 matrix cells were clean with
  `watchdog.log` zero worker-down events.  Keep the watchdog and note the
  incident when reporting.

**Artifacts:**

* `docs/audits/artifacts/qwen-mtp-performance-20260917/` — single-node
  `statebanks-*`, `paired-*`, `pairb-*`, `tk-k47149.stdout`.
* `docs/handoffs/artifacts/qwen-mtp-p5-20260919/` — EP smoke/sweep/band
  runs.
* `docs/handoffs/artifacts/qwen-mtp-p5-matrix-20260919/` — official matrix
  + `m2k-128-offpure-*` + `MATRIX-SUMMARY.md`.

**Reference stdout (must stay byte-identical while optimizing):**

* coding N=128: md5 `0ab348b773787abd9340b0105fdebcfb`
* coding N=32: md5 `19358a84b77c3c75d161622e8816a691`
* EP goldens (corrected 2026-09-18):
  `baseline-pre-mtp-20260918-corrected/goldens/` (`ep-2k` `cad717e7…`,
  `ep-8k-gen` `74f8374b…`, `ep-enso` `5093c24a…`, `ep-instruction`
  `c3a8e6eb…`).

## 2. Remaining work, in priority order

### 2.1 P0.1 — pure-OFF control, prime accounting, disabled-mode fix

This is the gating item: all promotion numbers must be recomputed against the
true OFF.

1. **Skip the prime when speculation is disabled.**  `DS4_MTP_SPEC_DISABLE=1`
   must not pay teacher forcing.  Guard the `qwen_mtp_session_prime_rows`
   calls in `qwen4exp_cpu_eval_token` and both prefill paths (ds4.c ~75438,
   ~75734, ~75777) with the disable env/session flag (add a `spec_disabled`
   field resolved once from `DS4_MTP_SPEC_DISABLE`).  Verify the OFF stdout
   stays byte-identical and the OFF rate rises toward the pure OFF.
2. **Re-run the official matrix OFF cells pure** (`MTP_OFF=1` in
   `scripts/run_mtp_ep_7b.sh`, added 2026-09-19; it omits `--mtp` entirely):
   coding, enso, instruction, 2k-128/256, 8k-gen-128/256.  Recompute the
   ratios against the pure OFF; the 2k cell is already known to be 0.963×.
3. **TTFT / `mtp_prefill_ms` accounting** (plan §9): record the prime wall
   separately from target prefill, plus first-token latency, with and
   without the predictor.  The 8k prime is the likely TTFT regression.
4. Only after (1)–(3): restate the promotion verdict.  Current expectation:
   MTP stays default-OFF/opt-in, positive only on coding-like short-prompt
   128-token workloads.

### 2.2 P3.4 — batched teacher forcing for prime/repair

The prefill prime is one `mtp_gpu_step_core` per token (no head,
`want_logits=false`); at 8k that is a large TTFT cost.  Batch the
teacher-forced prime over known tokens (multi-token predictor step, causal
caches) and keep the repair path exact.  Gate: prime carry/outputs identical
to the per-token prime on fixed inputs; TTFT improvement measured on 2k/8k;
no change to the target trajectory.

### 2.3 Adaptive profitability policy (K=0 fallback)

The audit P5 requires a deterministic policy, and the corrected matrix shows
negative workloads.  Define a cheap gate that picks K=1 only when the
expected cycle cost beats the pure OFF ms/token (candidates: prompt length /
output budget, draft top-1 margin, recent acceptance).  A policy that always
picks K=0 is not a solution; it must keep the positive coding cells.  Count
the policy cost itself and keep the validation deterministic.

### 2.4 P3.3 — requantized compact head (small)

Q6_K/Q4_K compact head rows (~0.3–0.5 ms).  Needs a host Q8_0 dequantizer +
Q6_K quantizer and a device-tensor Q6_K matvec entry (reuse
`q6_k_f32_impl` with the compact tensor as the map).  Only worth it after
2.1–2.3.

### 2.5 P0.2 / P0.4 — instrumentation polish

* Monotonic cycle id in single-node `qwen-mtp-cycle` traces (still
  `cycle=0`); EP already prints real cycles.
* `verify_effective_policy` field: record the executor tier, primitive flags,
  fallback reason and M per pass (audit P0.4).

### 2.6 Lower priority / gated

* P4.2 selector/attention read sharing (evaluate only if the profile shows
  it).
* P1.2 TM=4/tail for M=3..5 and P1.4 shared down multi-token: only if K>1
  ever becomes the policy (currently K=1 wins on every measured cell).
* Product integration (CLI/server wrappers, sampling/stochastic, public
  `--mtp`): gated on a corrected net win across the official matrix; public
  `--mtp` stays fail-closed until then.

## 3. Measurement protocol (do not skip)

* One model process per machine; always run under
  `scripts/vk-test-guard.sh SNAP LABEL -- <cmd>` and keep the snapshot.
* EP runs: `scripts/run_mtp_ep_7b.sh <label> <prompt> [extra]`, env
  `PCT=50 CTX=... N=... K=1 DS4_EP7B_ART=<dir> TPENV="..."`.  It drains TTM on
  both ranks, syncs/hashes the binary to the worker, runs the leader under
  the guard and streams worker dmesg/telemetry.  `MTP_OFF=1` omits the
  predictor entirely (pure OFF).
* Before any local model run, drain the TTM GPUReclaim pool:
  `docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/drain_local.sh 62000`
  (a retained pool blocks the single-node admission control).
* `DS4_QWEN_PROFILE=1` / `DS4_QWEN_GPU_PROFILE=1` cost ~10% throughput; use
  them for stage attribution, never for authority numbers.  Cycle
  attribution: `DS4_QWEN_TRACE_MTP=1` and parse `qwen-mtp-cycle:` /
  `qwen-mtp-ep-cycle:`.
* EP authority: paired OFF/ON, ≥3 alternations for the key cells, EOG/stop
  reasons, generated counts, TTFT; EP is its own oracle (single and EP
  numerical paths differ by design).
* Keep the worker watchdog and, if the worker hangs, preserve the previous
  boot's journal (`journalctl -b -1 -k`) before power-cycling.

## 4. Build and qualification protocol

```bash
make vulkan-shaders && make vulkan-incremental -j1 && make tests/test_qwen_mtp_session -j1
stat -c '%y %n' ds4.c build/vulkan/obj/ds4_mtp_test_hooks.o tests/test_qwen_mtp_session
```

The test binary is **not** rebuilt by `vulkan-incremental`; verify object
order after every `ds4.c` edit.  Full single-node gate (promoted envs):

```bash
scripts/vk-test-guard.sh /tmp/snap.txt "qual" -- bash -c \
 'DS4_QWEN_MTP_HEAD_TOPK=47149 DS4_QWEN_MTP_MOE_DEVICE=1 \
  DS4_QWEN_Q6_F32_TM2=1 DS4_QWEN_QSA_PROJ_BATCH=1 DS4_QWEN_QSA_OUT_BATCH=1 \
  DS4_QWEN_Q5_TM2=1 DS4_QWEN_Q6_TM2=1 DS4_QWEN_Q4_TM2=1 DS4_QWEN_HC_TM2=1 \
  DS4_QWEN_GDN_SSM_OUT_BATCH=1 DS4_QWEN_MTP_STATE_BANKS=1 \
  timeout 2400 ./tests/test_qwen_mtp_session "$M"'
```

Require rc=0, zero FAIL, `qualified=0x3d`, and the four m2 differentials
(`phase6b m2 head-exact/hc/share/conv`) `pass=1`.  Any kernel/policy change
must also keep the reference stdout byte-identical.

## 5. Infrastructure notes / gotchas

* Negative results already recorded — do not retry blindly: MoE router band
  pre-pass, P4.3b routed union pair batch (L2 already serves the duplicated
  experts; +1.5 ms/cycle), PLE uncompressed sidecar, `posix_fadvise`, >8 PLE
  reader threads, Q6 F32 TM=2 (marginal).
* `DS4_QWEN_MTP_STATE_BANKS` is opt-in; the EP direct-bank path passed 2/2
  clean runs after one worker hang, so re-validate if the machine shows any
  instability.
* EP state: `scripts/run_mtp_ep_7b.sh` requires the worker at 10.10.10.2
  (`root`, RDMA `rocep1s0f0`, gid 4) and the model at
  `/home/giancarlo/ai_models/...`.  `MTP_OFF=1` was added 2026-09-19.
* The 8k-gen fixture stops at EOG after 22 tokens; do not read its t/s as a
  generation-rate regression alone — it is a short-output workload.
* Artifacts for every run: leader/worker logs, manifest (binary hash + env),
  guard snapshot; keep them under the run's `DS4_EP7B_ART` directory.
