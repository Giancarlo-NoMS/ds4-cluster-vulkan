# HANDOFF — Qwen MTP P5: EP band verifier + direct banks + K policy (2026-09-19)

Executes the audit P5 items on the EP pair: port the qualified small-M band
primitives into the EP verifier, enable the P2 direct state banks per rank,
measure the K-depth policy with the fixed predictor, and keep the
one-FFN-exchange-per-layer contract.

## 1. Result

| cell (EP, coding fixture, N=128, temp=0, seed=42) | t/s | ms/token | E[c] | verify ms/cycle |
|---|---:|---:|---:|---:|
| OFF 1 (`DS4_MTP_SPEC_DISABLE=1`) | 15.14 | 66.06 | — | — |
| OFF 2 | 15.27 | 65.49 | — | — |
| K=1 band (no direct banks) | 16.25 | 61.54 | 1.9394 | 107.99 |
| K=1 band + direct banks | **18.01 / 18.22** | 55.53 / 54.88 | 1.9394 | 98.53 / 97.00 |
| K=2 band | 12.88 | 77.62 | 2.6122 | 182.23 |
| K=3 band | 11.66 | 85.74 | 3.0476 | 235.03 |
| K=4 band | 10.87 | 92.01 | 3.5556 | 293.29 |

* EP MTP K=1 with direct banks is **1.191× the EP OFF decode**
  (18.115 / 15.205); the phase-7b per-row verifier was 13.54 t/s (0.89×).
* Every K=1..4 output is **byte-identical to the EP OFF greedy run** after
  stripping the guard lines (md5 `967af8117f8761f9…`), so the verifier stays
  exact at every depth and with the direct banks.
* `gates_this_cycle=48` in every cycle of every cell (one FFN exchange per
  layer, zero draft gates).
* K=1 is the clear K-policy winner: the marginal cost of an extra verify row
  is 124–134 ms/token, far above the current ~55 ms/token.

The previous zero-acceptance EP result (phase 8 coding sweep) was a predictor
bug fixed on 2026-09-18 (the M=1 GDN recurrence prepass loop); with the fixed
decoder the EP predictor accepts 62/66 K=1 proposals (E[c]=1.94).

## 2. Implementation

### 2.1 Band executor under EP (`qwen_vulkan_executor_eval_verify_band`)

* The single-node rejection is gone.  With a band policy set, both ranks run
  the same band tier; every dense primitive (PLE, HC mix/combine, GDN
  frontend/recurrence/ssm_out, QSA projections/attention/output) is
  rank-local and replicated.
* The MoE step gains an EP branch that takes precedence over
  `pol->moe`/`pol->share`: `qwen_vulkan_moe_verify_rows` runs the exact local
  per-row routed+shared chain and then exactly one
  `qwen_vulkan_moe_tp_exchange_batch` per layer for the whole band.  The
  exchange submits the recorded producer and reopens the command buffer; the
  band's batched HC FFN combine continues in that buffer, so the pass keeps
  one exchange per layer (48/cycle) and no target replay.
* The EP head mirrors the phase 7b TP executor: with the negotiated vocab
  split each rank computes only its half (`qwen_vulkan_output_half_view`) and
  the argmax indexes the local half; the transaction merge
  (`ds4_tp_argmax_merge_half`) compares the two halves in global space.  The
  TM=2 full-vocab head and the Q4 TM=2 A/B diagnostic stay single-node.
* Pre-validation for the EP branch (`batch_moe_out`, `hc_mixed`, `moe_out`,
  `moe_selected/weights`) runs before the command buffer, as required by the
  strict-dispatch contract.

### 2.2 P2 direct banks under EP (`DS4_QWEN_MTP_STATE_BANKS=1`)

Each rank owns its own `qwen_mtp_tx` banks; the exchange never touches the
GDN state.  The worker commit path was extended: for `c == m_rows` it
installs B_M's conv/PLE histories and repoints the live state view to
`dst_bank[c]` (host metadata is already at B_M from the verify pass); for
`c < m_rows` it restores the prefix metadata/histories and repoints.  The
leader's `select(c)` already had the same handling.  Measured effect:
verify 108.0 → 97.0–98.5 ms/cycle (−9%), i.e. the per-row state copies are
gone on EP as well.

**Incident (recorded):** the first direct-bank EP run hard-hung the worker
after 30 clean cycles (RDMA fast-gate timeout, then the worker host became
unreachable; the previous boot's journal ends at worker start with no kernel
fault lines).  The worker was power-cycled and two subsequent direct-bank
runs completed cleanly (18.01 / 18.22 t/s, 66/66 commits, stdout exact).  The
cause was not attributable from the available logs; the path stays opt-in and
should pass the official matrix before any default-on decision.

### 2.3 Commit-overlap evaluation (not implemented)

The audit's later optimization (send COMMIT_PREFIX before the leader repair
and wait for the ACK before publishing) was measured instead of implemented:
mean `commit_ms` over the K=1 runs is 0.4–0.6 ms/cycle, so the overlap can
save at most ~0.5 ms of ~55 ms/token and is not worth the transaction
ordering risk.

## 3. K policy

Marginal analysis from the measured cells:

| step | ΔE[c] | Δtotal ms/cycle | marginal ms/token | verdict |
|---|---:|---:|---:|---|
| K=1 baseline | — | — | 55.5 | best |
| 1→2 | +0.673 | +83.4 | 124 | reject |
| 2→3 | +0.435 | +58.5 | 134 | reject |
| 3→4 | +0.508 | +65.9 | 130 | reject |

Policy: **K=1** on EP for this workload.  The verify scales with M while the
draft is cheap; deeper K only pays if the verify per row drops far below the
decode rate or survival grows sharply.

## 3b. Official EP matrix (plan §10, 2026-09-19)

Run after the P5 implementation with the promoted policy on both ranks; OFF
is the same binary with `DS4_MTP_SPEC_DISABLE=1`.

| Fixture | ctx / N | OFF t/s | ON t/s | ratio | E[c] | stop | golden |
|---|---|---:|---:|---:|---:|---|---|
| enso | 4096 / 64 | 15.18 | 14.21 | 0.936× | 1.561 | limit 64 | ok |
| instruction | 4096 / 128 | 15.04 | 17.23 | 1.146× | 1.855 | limit 128 | ok |
| 2k (3 alternations) | 4096 / 128 | 13.91/13.98/14.01 | 15.07/15.26/15.29 | 1.089× | 1.803 | limit 128 | ok |
| 2k | 4096 / 256 | 13.89 | 15.26 | 1.099× | 1.816 | limit 256 | ON==OFF |
| 8k-gen (2 alternations) | 9216 / 128 | 13.74/13.76 | 12.12/12.32 | 0.889× | 1.571 | **eog @22** | ok |
| 8k-gen | 9216 / 256 | 13.69 | 12.13 | 0.886× | 1.571 | **eog @22** | ON==OFF |
| coding fixture | 4096 / 128 | 15.14/15.27 | 18.01/18.22 | **1.191×** | 1.939 | limit 128 | ok |

Every ON cell is byte-identical to its paired OFF and to the corrected
pre-MTP EP golden; stop reasons and generated counts match, including the
8k `eog` at 22 tokens.  The watchdog recorded zero worker-down events across
all 18 cells.

**Verdict:** MTP is workload-dependent.  Positive on coding (+19%),
instruction (+15%) and 2k (+9–10%); negative on enso (−6.4%, short output
cannot amortize the cycle overhead) and 8k-gen (−11%, acceptance drops to
1.57 and verify/draft grow with context).  Per `plan_mtp.md` §12 the
regression blocks default-ON: **MTP stays default-OFF/opt-in** and the EP
band + direct-bank verifier remains the measurement tier.  K stays 1.
Full table: `docs/handoffs/artifacts/qwen-mtp-p5-matrix-20260919/MATRIX-SUMMARY.md`.

**Correction (found after the matrix):** the `DS4_MTP_SPEC_DISABLE=1` OFF
still primes the predictor, so the ratios above are inflated.  Against the
true pre-MTP control (`MTP_OFF=1`, no `--mtp`): 2k-128 is **0.963×**
(pure OFF 15.80 t/s / prefill 64.2) and coding-128 single-node is
**1.096×** (pure OFF 15.20).  The prime costs ~5 ms/prefill token and ~8
ms/ordinary decode token.  Recompute the verdict against the pure OFF and
make the disabled mode skip the prime (see
`docs/handoffs/PROMPT-2026-09-20-qwen-mtp-remaining.md`).

## 4. Exactness and gates

* EP ON vs EP OFF stdout byte-identical in all cells (stripped guard lines),
  matching the phase 7b EP-vs-EP oracle rule (EP is its own oracle; single
  and EP numerical paths differ by design).
* Band-under-EP vs phase-7b per-row EP: N=8 smoke outputs byte-identical
  (`063de04b46e8ab0b`), confirming the dense port is bit-exact on EP.
* 48 FFN exchanges per cycle, zero draft gates, `m=2..5` rows in one payload
  (phase 7b contract preserved).
* Single-node regression after the EP branches: `full-exact` + state banks
  CLI N=32 stdout byte-identical to `final-b.stdout` (15.83 t/s).

## 5. Promoted EP policy for measurements

```bash
DS4_VK_MEM_NO_DEVICE_LOCAL=1 DS4_QWEN_EXPERT_MODE=ep \
DS4_QWEN_RDMA_FAST_MAX_ROWS=64 DS4_QWEN_RDMA_FAST_RING=4 \
DS4_QWEN_EFFECTIVE_TRACE=1 DS4_QWEN_TRACE_MTP=1 \
DS4_QWEN_MTP_HEAD_TOPK=47149 DS4_QWEN_MTP_MOE_DEVICE=1 \
DS4_QWEN_MTP_VERIFY_BATCHED=full-exact DS4_QWEN_MTP_STATE_BANKS=1 \
DS4_QWEN_Q4_TM2=1 DS4_QWEN_HC_TM2=1 DS4_QWEN_Q5_TM2=1 \
DS4_QWEN_Q6_TM2=1 DS4_QWEN_GDN_SSM_OUT_BATCH=1 \
DS4_QWEN_QSA_PROJ_BATCH=1 DS4_QWEN_QSA_OUT_BATCH=1
```

## 6. Hashes (final binary)

| Item | SHA256 (first 16) |
|---|---|
| `ds4` | `808cbe73cb1ab46c` (used by the confirmation runs) |
| `ds4.c` | `1629a939c6c469b2` |
| `ds4_vulkan.c` | `2563d3f7ed7e995b` |
| `ds4_gpu.h` | `56744de063d7ca74` |

## 7. Evidence and repro

Artifacts in `docs/handoffs/artifacts/qwen-mtp-p5-20260919/`:
`p5-smoke-k1-*` (per-row EP smoke), `p5-band-smoke-k1-*`,
`p5-off-n128-*`, `p5-off2-n128-*`, `p5-band-k{1,2,3,4}-n128-*`,
`p5-band-banks-k1-n128-*` (incident run), `p5-band-banks2-k1-n128-*`,
`p5-band-banks3-k1-n128-*`, each with leader/worker logs, manifest
(binary hash + env) and guard snapshot.

```bash
ART=docs/handoffs/artifacts/qwen-mtp-p5-20260919
P=docs/handoffs/artifacts/qwen-mtp-phase8-20260917/prompt-ipv4.txt
TP="<promoted EP policy above>"
PCT=50 CTX=4096 N=128 K=1 DS4_EP7B_ART=$ART TPENV="$TP" \
  scripts/run_mtp_ep_7b.sh <label> "$P"
```

## 8. Next steps

1. Official EP matrix (`plan_mtp.md` §10/§12): 2k/8k prompts, N=256, three
   paired OFF/ON alternations, EOG/stop reasons and TTFT, plus a worker
   watchdog that preserves the previous boot's journal, before any
   default-ON decision.
2. Keep `--qwen-mtp-internal` fail-closed until that matrix passes.
3. The EP band path is selected purely by `DS4_QWEN_MTP_VERIFY_BATCHED`
   (both ranks); unset it to fall back to the phase 7b per-row TP executor.
   `DS4_QWEN_MTP_STATE_BANKS` remains opt-in.
