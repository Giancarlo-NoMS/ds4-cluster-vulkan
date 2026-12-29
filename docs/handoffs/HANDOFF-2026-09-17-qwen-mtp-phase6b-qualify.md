# HANDOFF — Qwen MTP Phase 6b (single-node primitive qualification), 2026-09-17

Executed plan: `plan_mtp.md` §6, §11 phase 6b and §12, single-node leg.
Phase 6a's exact per-row M-row VERIFY pass is unchanged and remains the
default.  This phase adds an **opt-in band tier** with per-primitive batched
dispatch, qualifies each primitive against the M=1 decode arithmetic with a
differential harness, gates the primitives that do not pass back to the
per-row fallback, and measures the M=2..5 verify cost.  The measured speedup
is ~2–3% at best, so the batched tier stays **OFF by default** (break-even
not reached); public `--mtp` stays fail-closed.

## 0. Baseline continuity

The worktree hashes from the 6a handoff were re-verified before edits, and
the full 6a session evidence was reproduced in the same run (`max_abs=0`
verify rows, phase 4 cycles, phase 5 K sweep).  Files touched: `ds4.c`,
`ds4.h`, `tests/test_qwen_mtp_session.c`.  `ds4_qwen4exp.c/.h`, `Makefile`,
target weights/quantization and prefill kernel defaults are unchanged.

## 1. Architecture

### 1.1 Band tier and strict per-primitive policy

`qwen_vulkan_executor_eval_verify` keeps the exact 6a per-row implementation
as the default.  A policy (`qwen_verify_batch_policy`) selects a second
executor, `qwen_vulkan_executor_eval_verify_band`, which keeps all M rows in
the token-major band buffers and dispatches each row-independent primitive
once for the whole band when its flag is set:

| Flag | Primitive | Result |
|---|---|---|
| `band` | force band tier with all primitives per-row (control) | bit-exact |
| `hc` | HC attention/FFN/output mix + combine | **qualified (bit-exact)** |
| `moe` | routed + shared MoE | gated to per-row |
| `ple` | PLE prepare/device | **qualified (bit-exact)** |
| `conv` | GDN frontend + causal conv | gated to per-row |

Unflagged primitives run through the exact M=1 device kernels on row
views/copies, so the harness attributes any divergence to one primitive.
The policy is resolved from `DS4_QWEN_MTP_VERIFY_BATCHED` (test/diagnostic
knob: `band,hc,moe,ple,conv,all`) or from the test-only override
(`ds4_test_session_mtp_verify_policy`).  The default policy is empty and
the production `ds4` binary never enables the band tier.

Strict dispatch (plan §6): every requested batched primitive is
pre-validated before recording; a batched call that fails after a
state-mutating dispatch already entered the command buffer aborts the
transaction (`tx->failed`, caller aborts to B_0) instead of double-dispatching
the per-row fallback.

### 1.2 Prefix banks in the band tier

The result contract (`qwen_verify_output`: all-row R, per-row
argmax/logits, B_1..B_(M-1)) is identical to 6a.  State-mutating captures:

* **GDN recurrent state**: still captured per row after the row's
  recurrence (the recurrence stays per-row in every qualified
  configuration).
* **GDN conv history** (`conv`): the batched frontend updates the live
  history to B_M; B_1..B_(M-1) are rebuilt from the B_0 start bank plus the
  raw chronological QKV rows with the exact conv history shift
  (`qwen_verify_history_prefix_copy`).  Never from nonlinear convolved
  outputs.
* **PLE conv history** (`ple`): same reconstruction from the B_0 start bank
  plus the batched normalized rows.

### 1.3 HC inject exactness fix

The HC mix batch previously computed the four inject scalars with the
generic batched F32 matmul, while the M=1 device mixer selects a 256-lane
wide inject kernel for `in_dim=10240, out_dim=4, n_tok=1`.  The measured
inject delta was 1e-6..4e-6 and amplified across 48 layers into the earlier
6a fully-batched divergence.  The band tier now runs the inject as one M=1
dispatch per row (`exact_m1_inject`); the prefill default keeps the batched
kernel unchanged.  With this fix the HC primitive is bit-exact (`mixed_max=0,
inject_max=0` for attention, FFN and output mixers).

### 1.4 GDN conv and MoE findings

* The batched GDN **frontend** (QKV/z/alpha/beta, conv) was verified
  bit-exact against the chronological per-row frontends with a temporary
  diagnostic hook (`qkv/conv/z/decay/beta max_abs=0`).  However, the
  row-offset recurrence path diverges from the chronological per-row
  recurrence, and the full band run with `conv` enabled diverges by
  `R_max≈11.9` / `logits_max≈16.5`.  The `conv` flag is therefore gated to
  the per-row frontend+recurrence; the recurrence is never batched in the
  qualified tier.
* The routed+shared **MoE** batch uses production prefill kernels (batch
  router, rows4/token-tiled experts) that are not bit-equal to the decode
  kernels.  Measured at M=5: `R_max=0.493`, `logits_max=1.109`,
  `top_mismatch=3/5`, all four prefix-bank hashes differ, and the
  selected-ID route hash differs over 240 layer/row records.  The `moe`
  flag is gated to per-row.

## 2. Differential harness (test-only)

`tests/test_qwen_mtp_session.c` phase 6b, fixed candidate block
`[271,82,83,77,77]` at the frozen prefix:

1. Runs the exact 6a per-row verify and captures all-row R, per-row
   logits/argmax and every B_c bank hash.
2. Re-runs from the same B_0 with exactly one flag on (plus a
   `band-allperrow` control that must be bit-identical to 6a) and compares
   R `max_abs`/RMS, logits `max_abs`/RMS, top-1, argmax and bank hashes.
3. Compares the MoE selected-ID route hash (band all-per-row vs MoE-batched)
   through a test-only trace.
4. Times M=2..5 per-row vs the qualified band tier and records
   `snapshot_bytes`.
5. Repeats the full K=2/3/4 × A=0..K sweep on the qualified flags
   (`phase6b-all`), requiring the same retained prefixes, state hashes and
   CPU-oracle predictor repair as phase 5.

Primitive-level HC hooks (`ds4_test_session_mtp_qualify_hc_mix`) run the
batched and M=1 mixers on identical synthetic rows and report both outputs.

## 3. Evidence (real target + real predictor)

Full session test (default path + phase 6b): **~6–8m**, exit 0.  All 6a and
earlier gates are green in the same run (`phase3 hit1 verify row0/1 vs
P0/P1 max_abs=0`, `phase4 cycles ok pos=29`, `phase5 K sweep ok`,
`phase6b-all K sweep ok`, `ok (prime_ms=127.33 steps=50)`).

Phase 6b specific lines (measured):

```
qwen mtp session: phase6b hcprim=attn mixed_max=0 inject_max=0
qwen mtp session: phase6b hcprim=ffn mixed_max=0 inject_max=0
qwen mtp session: phase6b hcprim=output mixed_max=0 inject_max=0
qwen mtp session: phase6b candidates=[271,82,83,77,77]
qwen mtp session: phase6b prim=band-allperrow R_max=0 ... pass=1
qwen mtp session: phase6b prim=hc             R_max=0 ... pass=1
qwen mtp session: phase6b prim=moe            R_max=0.49335444 ... pass=0
qwen mtp session: phase6b prim=ple            R_max=0 ... pass=1
qwen mtp session: phase6b prim=conv           R_max=11.9167823 ... pass=0
qwen mtp session: phase6b prim=all            R_max=11.8346488 ... pass=0
qwen mtp session: phase6b qualified=0x5
qwen mtp session: phase6b routes rows=240/240 hash=67bd3acbd029c48e/baed55e54954d0e6 differ
qwen mtp session: phase6b M=2 verify row_ms=131.396 band_ms=129.244 serial_ms=137.204 ratio=1.02x snapshot_row=118038528 snapshot_band=118038528 rows=2
qwen mtp session: phase6b M=3 verify row_ms=198.671 band_ms=193.976 serial_ms=203.566 ratio=1.02x snapshot_row=236077056 snapshot_band=236077056 rows=3
qwen mtp session: phase6b M=4 verify row_ms=268.255 band_ms=256.897 serial_ms=270.222 ratio=1.04x snapshot_row=354115584 snapshot_band=354115584 rows=4
qwen mtp session: phase6b M=5 verify row_ms=330.676 band_ms=319.872 serial_ms=337.011 ratio=1.03x snapshot_row=472154112 snapshot_band=472154112 rows=5
```

* Qualified tier: `hc|ple = 0x5`.  `phase6b-all` sweep 12/12 matches the
  serial oracle (CPU predictor `max_abs` 4.3e-4..1.4e-3, unchanged from
  phase 5).
* Prefix-bank bytes are exactly `(M-1) × 112.57 MiB` (GDN state 108 MiB +
  GDN conv 4.22 MiB + PLE 0.35 MiB), matching the plan §2.4 budget.
* Verify cost: `row_ms` is the 6a layer-major per-row tier, `band_ms` the
  qualified band tier (`hc|ple`) and `serial_ms` the M full one-token target
  evals (`tx_row`).  The band tier is 1.02–1.04× faster than the exact
  per-row tier and 1.05–1.06× faster than the serial oracle (≈2–11 ms per
  verify at M=2..5).  The verify remains dominated by the per-row
  QSA/GDN/MoE work; no throughput promotion is justified.

## 4. Exit gates (plan §11 phase 6b, single-node)

| Gate | Result |
|---|---|
| Differential harness per primitive (R/logits/argmax/banks) | pass (HC, PLE bit-exact; MoE, conv measured and gated) |
| Strict dispatch policy, no double mutation fallback | pass (pre-validation + transaction abort on batched failure) |
| Snapshot-capable recurrence preserving decode arithmetic | not enabled: the row-offset recurrence path diverges from the chronological per-row recurrence; 6a per-row loop retained and recorded |
| Small-M kernel selection in VERIFY | pass (opt-in policy; HC/PLE batched, MoE/conv per-row) |
| Default remains exact | pass (empty policy → unchanged 6a; all earlier phase gates green) |
| Qualified K sweep with draft+repair+verify+rollback | pass (`phase6b-all`, flags=0x5, 12/12 vs serial oracle) |
| No speedup → record break-even, keep OFF | pass: ~2–3% max; batched tier opt-in only |
| Public `--mtp` fail-closed | pass (CLI exit 1; `--inspect` K=1 M=2 unchanged) |
| EP out of scope | the verify executor still refuses `ds4_gpu_tp_is_active()` |

Not claimed here: EP verification (7a/7b), product promotion (8), stochastic
acceptance (§8).  No target quantization/kernel default was changed; the
prefill HC inject keeps its batched kernel.

## 5. Regression suite and controls

Green in this session: `test-qwen4exp-{hc,qsa,output,moe,state,profile,
mtp-ref}`, `test-qwen-heads-partition`, `test-qwen-mtp-loader` (sparse +
real CPU + real GPU fixed-input, worst chain `max_abs=0.00738`),
`test_qwen4exp_vulkan_session` (MTP-OFF control, `max_abs=0`, exit 0),
`DS4_QWEN_MTP_SERIAL_VERIFY=1` control (see §7), public CLI exit 1 and
`--inspect` output unchanged.

## 6. Memory and dmesg

`mem_info_gtt_used` sampled during the full run peaked at
**55,349,211,136 B (51.5 GiB)** with the M=5 bank set; GTT returns to
baseline (~0.5 GiB) after exit.  Zero new `GPUVM`/`DEVICE_LOST`/ring-timeout
matches during the final authoritative run.  For completeness: a temporary
primitive-level GDN diagnostic hook (since removed from the tree) triggered
one `gfxhub` page-fault burst and a gfx ring reset at 23:13–23:14; the ring
recovered, the hook was deleted, and the final authoritative runs (23:19
onward) are clean.  The band executor's `conv` path itself was exercised in
full runs without faults.

## 7. Serial A/B control

`DS4_QWEN_MTP_SERIAL_VERIFY=1` forces the serial `tx_row` verify in
`qwen_mtp_session_k_cycle`.  The control run is green: `phase5 K sweep ok`,
`phase6b qualified=0x5`, `phase6b-all K sweep ok`, `ok (prime_ms=134.91
steps=50)`.  Note: in serial mode the verify executor never runs, so the
phase 3 `verify rowN vs PN` diagnostic (which reads the 6a
`batch_verify_logits_gpu` scratch) prints stale data; it is a diagnostic,
not a gate.  The gated phase 3 checks (cycle result, retained prefix, state
hash, §5.1 oracle repair) all pass, and the phase 4/5/6b gates are
identical to the default run.

## 8. Hashes (this session, worktree)

| File | SHA256 |
|---|---|
| `ds4.c` | `877fb45340795239a3a8e3ff0e991357fd2a7c5c309cb3e7ae24bd030eb1b92f` |
| `ds4.h` | `dd31e4d547a324d9f4592f7bf0aa303c3f6c9cb3f3dcfbe14274f72116c2ed8c` |
| `ds4_qwen4exp.c` | `dc417b883cdd5b4d3e1ebcccf05640bf1c12f9fe36b4e28ef1da1249da553a8c` (unchanged) |
| `ds4_qwen4exp.h` | `a195a665eb0f154455d9d82f7719a0d2fd1cccda46bca1cb21680b30570b7531` (unchanged) |
| `tests/test_qwen_mtp_session.c` | `16045065f6bf09c343be5f5de53b0b2f1d93a7fba3f38266f650d2a71ba23d20` |
| `tests/test_qwen4exp_state.c` | `24b43ac2490406acaacac6f9f00fedab7ee75cc5333ca9194f997c4a9d672984` (unchanged) |
| `Makefile` | `ac3766d241a783dd03d3fcb54c7cf665a6e2333343b7d5e1f1f4a6d6ffe2f3dd` (unchanged) |
| `ds4` (Vulkan binary) | `44d5a51f2f1b06aa494fb20f4c4365af6a81b1e611161d3ce1f097fb1b9f974d` |

## 9. Next: phase 7a boundary

Single-node qualification is closed: HC/PLE batched primitives are exact but
the total verify gain is ~2–3%, so the batched tier stays an opt-in
diagnostic and the exact per-row tier remains the default.  EP protocol
(7a/7b) may start from the phase 6a single-node correctness tier; if the EP
verifier later needs the band tier, only the qualified `hc`/`ple` flags are
candidates, and the MoE/conv divergence must be re-measured per rank
(EP's oracle is its own M=1 execution, not single-node bit equality).
Product promotion (phase 8) still requires a repeatable net gain on the
frozen single/EP matrix.
