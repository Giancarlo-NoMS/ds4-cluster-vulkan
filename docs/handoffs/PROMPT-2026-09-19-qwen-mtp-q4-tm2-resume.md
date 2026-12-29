# PROMPT — resume: Qwen MTP Q4_K TM=2 head (2026-09-19)

> **STATUS 2026-09-19: CLOSED.**  The blocking contradiction was a stale
> test binary (rebuild order documented in
> `HANDOFF-2026-09-19-qwen-mtp-q4-tm2-closure-hc-tm2.md`), and the next
> family (HC Q8_0 TM=2 down/up) is implemented, bit-exact and measured.
> Continue from that handoff; the prelude items below are preserved for
> the record only.

Self-contained continuation prompt.  Read in this order:

1. `docs/audits/AUDIT-2026-09-17-qwen-mtp-performance-recovery.md`
2. `docs/handoffs/HANDOFF-2026-09-18-qwen-mtp-q4-tm2-head.md` (this work)
3. `docs/handoffs/HANDOFF-2026-09-18-qwen-mtp-verify-family-profile.md`
4. `plan_mtp.md` top update blocks

## State to trust

* The exact band tier (`DS4_QWEN_MTP_VERIFY_BATCHED=hc,ple,conv`) and the
  new head tier (`head-exact`, bit 16 = head) are byte-identical to the
  MTP-OFF/exact trajectory on the CLI coding fixture.
* The dedicated TM=2 Q4_K head kernel
  (`vulkan/shaders/vk_matvec_q4_k_q8_k_tm2.comp`, compiled to
  `vk_matvec_q4_k_q8_k_tm2_spv`) is reached only through
  `ds4_gpu_matmul_q4_k_q8_k_tm2_tensor` ← `qwen_vulkan_gdn_matvec_head_tm2_tensor`
  ← the `pol->head` branch of `eval_verify_band`.  `DS4_QWEN_Q4_TM2=1`
  enables it; it is inert otherwise.
* Measured (M=2, K=1, N=32, GPU coarse profile): head GEMV
  `vf_head_mv` 7.055 ms → 5.290/5.307 ms (two repeat runs), whole verify
  GPU 124.01 → 122.45/122.50 ms.  CLI stdout byte-identical, `stop=limit`.
* Kernel A/B on captured real inputs (`DS4_QWEN_Q4_TM2_AB=1`):
  `bad=0/248320 max_abs=0` on rows 0 and 1.
* Open contradiction: `tests/test_qwen_mtp_session` with
  `DS4_QWEN_Q4_TM2=1` prints
  `phase6b m2 head-exact R_max=0 logits_max=10.304842 top_mismatch=1
  argmax_mismatch=1 pass=0` and exits with the failure message, while the
  CLI and the A/B are exact.  The same line passed when the kernel still
  had the `q_shift` bug, so the differential's result is not yet trusted.
* The full `tests/test_qwen_mtp_session` with TM2 off (default, rows4
  batch head) passes rc=0 with the new M=2 differential
  (`tm2-default-check.log`), so the tree is safe to continue from.
* Do not run the full Phase-8 matrix for this microkernel.

## First action (blocking)

Classify the M=2 differential failure with the A/B enabled inside the same
test run:

```bash
cd /home/terminator/ds4
M=<Qwen3.8-Flash-Next shard 00001>
export DS4_QWEN_MTP_FILE=<mtp-Qwen3.8-Flash-Next-Q8_0.gguf>
scripts/vk-test-guard.sh /tmp/q4tm2-resume-snap.txt "TM2 m2 classification" -- \
  bash -c 'DS4_QWEN_Q4_TM2=1 DS4_QWEN_Q4_TM2_AB=1 timeout 2400 \
    ./tests/test_qwen_mtp_session '"$M"''
```

Interpretation:

* `qwen-mtp-q4tm2-ab: ... bad=0` for both rows and the differential still
  fails → fix the test differential (state/policy ordering, or the
  comparison buffers), keep the kernel.
* `bad>0` on a row → the kernel has an input-dependent defect.  Dump the
  failing row's `batch_hc_mixed_gpu` band and the Q8_K activation, reduce to
  a synthetic fixture, and debug the `qw`/`xbits` indexing against the rows4
  kernel for that exact input.  Do not proceed to TM=3..5 until bit-exact.

## After it is closed

1. Re-run the full `tests/test_qwen_mtp_session` with `DS4_QWEN_Q4_TM2=1`
   and require rc=0, zero FAIL, `phase6b m2 head-exact pass=1`.
2. Only then continue the audit sequence with the same protocol
   (dedicated kernel + policy bit + phase6b differential + CLI parity +
   GPU stage A/B):
   - HC Q8_0 TM=2 (up/down only; keep HC inject on the exact M=1 path);
   - separate shared expert from routed MoE (routed stays exact M=1);
   - Q5/Q6 GDN QKV/control TM=2;
   - ssm_out out of the per-row recurrence.
3. Budget: K=1 +10% needs V ≤ 97.9 ms/cycle; the band tier is at 122.45 ms,
   so ≈24.5 ms remain.  Debit every measured family saving from that number.
4. Hard stop rule from the operator: if a family's TM=2 does not produce a
   clear repeatable saving, record it and move to the next higher-value
   family instead of polishing deeper tiles.

## Infrastructure notes

* Build with `make vulkan-incremental -j1`; the phony `vulkan-shaders`
  prerequisite can relink `ds4` before a later identical rebuild of
  `ds4_vulkan.o`, so after building verify which object/binary was actually
  used (compare `stat` and, when in doubt, rebuild once more serially).
* One model process per machine; always run under `scripts/vk-test-guard.sh`
  and keep the snapshot next to the logs.
* Artifacts from 2026-09-18 live in
  `docs/audits/artifacts/qwen-mtp-performance-20260917/`
  (`fin-*`, `p5-*`, `tm2-*`).
