# HANDOFF — Qwen MTP Phase 6a (single-node M-row VERIFY pass), 2026-09-17

Executed plan: `plan_mtp.md` §6 and §11 phase 6a, single-node leg.  This adds
the `VERIFY` execution purpose with one layer-major M=2..5 target traversal,
all-row residual/head capture, per-prefix device banks and deferred commit,
and wires the MTP transaction/cycle to it.  Public `--mtp` stays fail-closed.

## 0. Baseline continuity

Phase 5 worktree hashes were re-verified before edits, and the full Phase 5
session evidence (K sweep, repair oracle, payload) is reproduced in the same
run as the new phase-6a checks.  Files touched: `ds4.c`, `ds4.h`,
`ds4_qwen4exp.c`, `ds4_qwen4exp.h`, `tests/test_qwen_mtp_session.c`.
`Makefile`, `ds4_qwen4exp` weights and the frozen target/defaults are
unchanged.  The final tree was re-validated end-to-end after the integration
(see §2): every earlier phase gate is green in the same run.

## 1. Architecture

### 1.1 VERIFY executor

`qwen_vulkan_executor_eval_verify(s, tokens, M, qwen_verify_output *vout)`
performs **one layer-major traversal** over the M=2..5 rows:

* per-row embedding into a per-row residual store (`batch_residual_gpu`
  acts as the `[M][hc_dim]` hidden band);
* for each target layer and each row: PLE (single-row prepare with the
  committed history plus the preceding candidates) then the decode HC
  attention mixer, attention (QSA per row or GDN), HC combine, HC FFN mixer,
  MoE and HC combine — exactly the decode primitives;
* after each row's GDN update: copy the live GDN recurrent state layer slice
  and conv-history layer slice into `B_(t+1)`;
* after each row's PLE device call: copy the live PLE conv history into
  `B_(t+1)`;
* capture all-row R (post-FFN residual) and run one head matvec + argmax per
  row into the verify result buffers;
* never commit a target token.  QSA caches stay append-only: the visible
  prefix is enforced by the restored position, the dirty tail is
  inaccessible and overwritten by the next pass.

QSA uses the proven per-row `qwen_vulkan_full_attention_device` path (M<16
already selected it in the batch executor).  The initial tier deliberately
does **not** batch the row-dependent primitives: the differential test
measured batch HC/MoE/GDN-conv/PLE logits up to ~2.4 absolute away from the
decode path on the same input, which plan §6 classifies as "use the existing
M=1 primitive for those rows inside that layer".  Qualifying those kernels is
phase 6b.

### 1.2 Transaction integration

`qwen_mtp_tx_verify_batch(q, s, v, M, err)` maps the transaction banks into
`qwen_verify_output` (`B_0` conv/PLE start banks, `B_1..B_(M-1)` capture
slots, R/argmax/logits scratch) and calls the verify executor, then:

* copies each row's R into `tx->R[r]` and the per-row argmax/winning logit
  into `tx->head[r]`;
* computes the CPU metadata shadow for every strict prefix by committing the
  candidate prefix from a saved base shadow (position, PLE ring, QSA
  lengths) and restoring it;
* leaves the live CPU metadata at `B_M` (all M tokens committed) so it
  matches the live device state; `tx_select(c<M)` restores the earlier bank.
  `qwen_mtp_tx_select` is unchanged and still restores by device copy only.

`qwen_mtp_session_k_cycle` uses the batch verify by default when single-node,
`M <= QWEN_VERIFY_MAX_ROWS` and the verify scratch exists; the serial
`tx_row` loop remains the fallback and the A/B control
(`DS4_QWEN_MTP_SERIAL_VERIFY=1`).

### 1.3 PLE shadow correctness fix

`ds4_qwen4exp_state_shadow` now carries the PLE n-gram **ring contents**
(`ple_history[31]`), not just `ple_history_len`.  A temporary commit shifts
the ring; restoring only the length left stale entries for the next sequence
of commits, which corrupted the PLE hash of the second and later rows of a
verify pass (and the bank `B_c` PLE history).  Capture/restore are in
`ds4_qwen4exp.c`; the state unit test covers the ring rollback.

## 2. Evidence (real target + real predictor)

Full session test: **3m19s**, exit 0.  Phase-6a specific lines:

```
qwen mtp session: phase3 hit1 verify row0 vs P0 max_abs=0 top=82/82
qwen mtp session: phase3 hit1 verify row1 vs P1 max_abs=0 top=83/83
qwen mtp session: phase4 cyc=0 b=271 tok=271 row0 vs ref max_abs=0 top=82/82
qwen mtp session: phase4 cyc=1 b=82  tok=82  row0 vs ref max_abs=0 top=83/83
qwen mtp session: phase4 cyc=2 b=83  tok=83  row0 vs ref max_abs=0 top=77/77
qwen mtp session: phase4 cycles ok pos=29
qwen mtp session: phase5 K sweep ok
qwen mtp session: ok (prime_ms=133.57 steps=50)
```

* Every batch-verify row compared against the MTP-off decode control is
  **bit-exact** (max_abs=0) for the phase 3 forced hit and for all three
  phase 4 cycles.
* Phase 3 `B_2` GDN/conv/PLE state hashes are identical to the control and
  the position matches after the live-CPU commit fix.
* The full K=2/3/4 × A=0..K sweep is unchanged (12/12; CPU predictor oracle
  max_abs 4.3e-4..1.4e-3), so the batch-verify path reproduces the serial
  transaction's accepted prefixes and repaired predictor.
* The serial control (`DS4_QWEN_MTP_SERIAL_VERIFY=1`) passes the same phase-4
  cycles, confirming the batch path does not change semantics.
* Differential finding feeding 6b (first batch attempt, before the per-row
  fallback): batch HC/MoE/GDN/PLE logits diverged from decode by max_abs
  1.19 (row 0) and 2.38 (row 1) on the same input; the per-row tier is
  therefore the required 6a correctness tier, not an optimization.

## 3. Exit gates (plan §11 phase 6a, single-node correctness)

| Gate | Result |
|---|---|
| One layer-major M=2..5 pass, no M whole-model calls | pass (`qwen_vulkan_executor_eval_verify`; no row ever re-enters the whole graph) |
| M=2..5 vs serial for all rows | pass (bit-exact heads/R in phases 3/4; phase 5 sweep matches) |
| All B_c prefix banks | pass; GDN state/conv and PLE history captured per row, QSA prefix by position |
| QSA proven per-row layer path | pass (`qwen_vulkan_full_attention_device`, `n_kv = pos+t+1`) |
| Deferred commit | pass; the executor commits nothing, the transaction installs the selected prefix |
| Predictor repair unchanged | pass (phase 5 oracle comparison) |
| Public fail-closed | pass (CLI exit 1; `--inspect` K=1 M=2) |
| EP | out of scope here (phase 7); the verify executor refuses `ds4_gpu_tp_is_active()` |

Not claimed here: small-M throughput.  The per-row tier does the same target
work as the serial oracle; 6b must qualify batched HC/MoE/GDN/PLE (and a
snapshot-capable recurrence) before any performance claim, then measure
M=2..5 verify cost vs M serial rows and prefix-bank bandwidth.

## 4. Regression suite

Green: `test-qwen4exp-{hc,qsa,output,moe,state,profile,mtp-ref}`,
`test-qwen-heads-partition`, `test-qwen-mtp-loader` (sparse + real CPU + GPU
fixed-input), `test-qwen4exp-vulkan-session` (MTP-OFF lifecycle,
`max_abs=0`).  `make vulkan-incremental -j16` warning-clean for the new code.
Public CLI unchanged (fail-closed exit 1, inspect ok).

## 5. Memory and dmesg

`mem_info_gtt_used` max sampled (1 s) during the full run
**55,706,656,768 B (51.9 GiB)**; GTT returns to baseline after exit.  Zero
`GPUVM`/`DEVICE_LOST`/ring-timeout/amdgpu-fault matches.

## 6. Hashes (this session, worktree)

| File | SHA256 |
|---|---|
| `ds4.c` | `2702e57ace2fb73d2d1b952e3f0adb7ac14b8d393cd3999acddb651d256fe732` |
| `ds4.h` | `d8f14eab5d40adb03d703b2d4b4d12303d012be76bac1eb54dadd9b81e0c4725` |
| `ds4_qwen4exp.c` | `dc417b883cdd5b4d3e1ebcccf05640bf1c12f9fe36b4e28ef1da1249da553a8c` |
| `ds4_qwen4exp.h` | `a195a665eb0f154455d9d82f7719a0d2fd1cccda46bca1cb21680b30570b7531` |
| `tests/test_qwen_mtp_session.c` | `c88623598389fa16af55db15b2bf3ba68e8be85750a56fb16cb5eb1cd10281ab` |
| `tests/test_qwen4exp_state.c` | `24b43ac2490406acaacac6f9f00fedab7ee75cc5333ca9194f997c4a9d672984` (unchanged) |
| `Makefile` | `ac3766d241a783dd03d3fcb54c7cf665a6e2333343b7d5e1f1f4a6d6ffe2f3dd` (unchanged) |
| `ds4` (Vulkan binary) | `ae3096416f6223e295bcf69ea5af1093e9f0d76a372aa673ae3e23973ea8a9f2` |

## 7. Next: phase 6b boundary

> **Delivered 2026-09-17:** phase 6b (per-primitive batched qualification,
> strict dispatch policy, band tier, M=2..5 measurement) is complete; see
> `HANDOFF-2026-09-17-qwen-mtp-phase6b-qualify.md`.  HC and PLE batch are
> bit-exact and opt-in; MoE and GDN conv diverge from the M=1 arithmetic and
> stay on the per-row fallback.  The measured band-tier gain is only ~2–3%,
> so the exact per-row tier remains the default and the batched tier stays
> OFF.  The text below is the historical boundary statement.

Qualify batched primitives one at a time with the phase-5/6a differential
harness (all-row logits/R, routes, state and KV vs the M=1 control), starting
with the row-independent HC and dense/MoE, then GDN conv; add a
snapshot-capable recurrence that preserves decode arithmetic, and only then
measure M=2..5 verify cost vs M serial rows and prefix-bank bandwidth.
EP (7a/7b) and product promotion (8) remain out of scope; `--mtp` stays
fail-closed.
