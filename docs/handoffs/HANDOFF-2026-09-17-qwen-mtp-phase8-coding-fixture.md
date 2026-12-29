# HANDOFF — Qwen MTP Phase 8 supplementary coding fixture (2026-09-17)

Scope: a single fixed coding-generation fixture added as a
**favorable-workload MTP diagnostic**, run EP OFF/K=1..4 and one single-node
K=1 cross-check.  This is *not* the official Phase 8 matrix and does not
change the promotion decision: that still requires the frozen short/code/2k/8k
matrix from `plan_mtp.md` §10/§12.  The frozen baseline artifacts were not
touched.

Related: `HANDOFF-2026-09-17-qwen-mtp-phase7b-ep-verifier.md` (EP verifier
implementation), `HANDOFF-2026-09-17-qwen-mtp-phase7b-recovery.md` (crash /
prevention protocol).

## 1. Fixture (fixed before results, never tuned)

* `docs/handoffs/artifacts/qwen-mtp-phase8-20260917/prompt-ipv4.txt`
* SHA256 `119d5e864aefa89d255037591a7c158b574c6261799536fcf3fe014837810e8c`
* Content: `int parse_ipv4(const char *s, uint32_t *out)` C-implementation
  task (dotted-decimal, reject malformed/octets>255/trailing chars, network
  byte order, no `inet_pton`/`sscanf`), "Output only the C implementation."
* Run parameters: EP pct=50, ctx=4096, **N=256, temp=0, seed=42**, same
  binary/env as the frozen EP baseline.  OFF = same run with
  `DS4_MTP_SPEC_DISABLE=1` (predictor loaded, speculative cycle disabled).

## 2. Commands

```
# EP pair sweep (OFF + K=1..4), artifacts in the phase-8 dir
scripts/run_mtp_ep_coding_sweep.sh

# report (summary + acceptance histogram + per-cycle detail)
python3 scripts/analyze_mtp_ep_coding.py \
    docs/handoffs/artifacts/qwen-mtp-phase8-20260917

# single-node K=1 cross-check (after drain_local.sh 62000)
scripts/vk-test-guard.sh <snap> "single-node coding K=1" -- \
  env DS4_QWEN_TRACE_MTP=1 ./ds4 --vulkan --raw -m <model> \
  --prompt-file .../prompt-ipv4.txt -c 4096 -n 256 --temp 0 --seed 42 \
  --mtp <mtp.gguf> --qwen-mtp-internal --qwen-mtp-k 1 --mtp-draft 2
```

All cells ran under `scripts/vk-test-guard.sh`; the EP runner drains both
ranks first.  Leader GTT peak 30 GiB, MemAvailable min ≈58.7 GiB; worker
dmesg GPU faults 0; every cell exit 0.

## 3. Results (EP)

| cell | tok/s | proposed | accepted | acc/verify | emitted/verify | verify cycles | gates EP/token | draft ms | repair ms | verify ms | ms/token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OFF | **14.72** | 0 | 0 | 0.000 | 0.000 | 0 | — | — | — | — | 67.9 |
| K=1 | 6.29 | 256 | 0 | 0.000 | 1.000 | 256 | 48.0 (48.4 c/ prefill) | 3005.8 | 675.8 | 35382.7 | 158.9 |
| K=2 | 4.31 | 510 | 0 | 0.000 | 1.000 | 256 | 48.0 (48.4) | 6166.3 | 684.8 | 50872.1 | 231.8 |
| K=3 | 3.31 | 763 | 0 | 0.000 | 1.000 | 256 | 48.0 (48.4) | 9083.1 | 701.7 | 65945.5 | 302.1 |
| K=4 | 2.66 | 1015 | 0 | 0.000 | 1.000 | 256 | 48.0 (48.4) | 12372.3 | 704.7 | 81397.0 | 375.6 |

* Acceptance depth histogram: `A=0` for all 256 cycles at every K
  (2544 proposals total, 0 accepted).
* Output/stop parity: token IDs, rendered text and stop
  (`reason=limit token=none generated=256 think=high`) identical to the
  MTP-OFF greedy run in every K cell.
* Gate accounting: one FFN exchange per layer per cycle (48/cycle) for every
  M; the M rows travel in one payload.  Runtime dumps: `fast=12336` OFF vs
  `fast=12384` K=1..4 (256 cycles × 48 + prefill); bytes/gate grow with M
  (24,052 B at K=1 → 54,177 B at K=4).

Single-node K=1 cross-check: exit 0, 6.66 t/s, 256 cycles all `ntok=1`
(no acceptance), GTT 50 GiB, MemAvailable min 38.8 GiB, no faults.

## 4. Interpretation

1. **Not an MTP-positive workload with the current predictor**: zero
   acceptance, so MTP is pure overhead (14.72 t/s OFF vs 6.29/4.31/3.31/2.66).
2. **Even 100% acceptance would still lose here**: `total_ms/(K+1)` =
   79.4/77.3/75.5/75.1 ms/token (12.6–13.3 t/s at K=1..4), all below the
   67.9 ms/token OFF decode.  The M-row exact verify scales ~linearly with M
   (138/199/258/318 ms per cycle); batching only amortizes the per-layer
   exchange.
3. **The EP transaction is not the problem**: exact EP-vs-EP parity, 48
   gates/cycle, zero draft gates, and the phase-7b forced-acceptance runs
   (`A=1 c=2 m=3`, `A=2 c=3 m=3`) already exercised partial/full commits.
   The single-node cross-check shows the same zero acceptance, so this is a
   predictor property (quality/priming), not the EP path.
4. Caveat recorded for honesty: under the frozen `--raw` pipeline the output
   is degenerate token salad (not literal C code) on this model; the fixture
   was kept exactly as archived per the no-tuning instruction.

Consequence: before any default-ON decision, Phase 8 needs either a much
cheaper M-row verify (kernel-level row batching / qualified band tier /
fused rows) or demonstrated high predictor acceptance large enough to clear
the remaining gap — plus the official frozen matrix.  Public `--mtp` remains
fail-closed and default-OFF.

## 5. Artifacts

All under `docs/handoffs/artifacts/qwen-mtp-phase8-20260917/`:

* `prompt-ipv4.txt` — fixed fixture.
* `coding-sweep-report.md` — auto-generated summary + per-cycle detail
  (draft/verify/repair/commit/total ms for all 256 cycles × 5 cells).
* `coding-sweep-findings.md` — analysis, single-node cross-check,
  consequence for Phase 8.
* `coding-{off,k1,k2,k3,k4}-*` — leader/worker logs, stdouts, manifests,
  guard snapshots (`*.memlog`, `*.postrun`), worker telemetry/dmesg.
* `p8_sweep.log`, `run_mtp_ep_coding_sweep.sh`, `analyze_mtp_ep_coding.py`.
* `vk-guard-single-k1.txt{.postrun}` — single-node cross-check.

### Hashes

| File | SHA256 |
|---|---|
| `prompt-ipv4.txt` | `119d5e864aefa89d255037591a7c158b574c6261799536fcf3fe014837810e8c` |
| `ds4` binary (all cells) | `d577953f6fe81f2dc08b7f787939535adf2c8239aa32986433091b552773374b` |
| `ds4.c` | `58c3277f09824cc534b660e3c71d074a912e10704fd749c6cc6c953479ec3a43` |
| `ds4_cli.c` | `12c636d8beef4ba328aefca7e0a264c3c4652601b2b35c7d2a05a4c07ad5b612` |
| `ds4_tp.c` | `856fb7d03cb99b939897781ebaee913f5f636b4e721d32141a9f89d0d1d0c2c4` |
| `ds4_tp.h` | `6e79f666f5769c4ea3cf6e96b063ed9bcdaaefc2d2640d35a124d8683f3df658` |
| `run_mtp_ep_coding_sweep.sh` | `3061e791757897447bf3dbf3f7ec6a1d20f0d1c8b3ed5b3b95a822d8aeaa562c` |
| `analyze_mtp_ep_coding.py` | `7c1bd09aafb74fcc1810d6c3997aa0f7cf8a118bdb9f23179790a1b566e5ecfb` |

## 6. Next step

Run the official frozen short/code/2k/8k matrix (plan §10.1 item 7 / §12)
with the same paired OFF/ON methodology; report per-cell acceptance even
when it is zero.  The supplementary coding fixture can be added to the
report as a diagnostic only, with the zero-acceptance finding above.
