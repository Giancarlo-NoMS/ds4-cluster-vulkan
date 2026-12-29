# PROMPT — resume: Qwen MTP optimization, remaining items (2026-09-19)

Self-contained continuation prompt for a fresh session.  The MTP verifier and
predictor optimization campaign is mid-flight: everything below the "State to
trust" line is qualified and bit-exact, and the remaining work is listed in
priority order.

Read in this order:

1. `docs/handoffs/HANDOFF-2026-09-19-qwen-mtp-q4-tm2-closure-hc-tm2.md`
   (sections 2b–2l are the implementation log; section 6 is the P0–P5 status
   table; section 4 is the budget).
2. `docs/audits/AUDIT-2026-09-17-qwen-mtp-performance-recovery.md` §4.3, §6
   (P2/P3/P4 definitions) and §2.1 (expert-reuse histogram).
3. `plan_mtp.md` top update block (2026-09-19).

## State to trust

All optimizations are **default-OFF** and opt-in through env switches.  The
promoted policy for measurements is:

```bash
DS4_QWEN_MTP_VERIFY_BATCHED=full-exact        # hc+ple+conv+share+head
DS4_QWEN_Q4_TM2=1                             # target head Q4_K TM=2
DS4_QWEN_HC_TM2=1                             # HC Q8_0 down/up TM=2
DS4_QWEN_Q5_TM2=1                             # GDN frontend Q5_K TM=2
DS4_QWEN_Q6_TM2=1                             # ssm_out Q6_K TM=2
DS4_QWEN_GDN_SSM_OUT_BATCH=1                  # defer ssm_out out of recurrence
DS4_QWEN_QSA_PROJ_BATCH=1                     # QSA frontend projections in band
DS4_QWEN_QSA_OUT_BATCH=1                      # QSA output projection deferred
DS4_QWEN_Q6_F32_TM2=1                         # marginal (keep or drop, see §2h)
DS4_QWEN_MTP_HEAD_TOPK=47149                  # compact predictor head
DS4_QWEN_MTP_MOE_DEVICE=1                     # device draft MoE reduction
```

Current binary state (rebuild and confirm before trusting):

| Item | SHA256 (first 16) |
|---|---|
| `ds4` | `6885b11beba9040c` |
| `tests/test_qwen_mtp_session` | `de62536f1389fb31` |
| `ds4.c` | `5a2110e20e7c6302` |
| `ds4_vulkan.c` | `3453acc9ceb80d17` |
| `ds4_gpu.h` | `1b921232ac4e3607` |

**Reference stdout (must stay byte-identical while optimizing):**

* N=128 coding fixture, promoted policy: md5
  `0ab348b773787abd9340b0105fdebcfb` (`docs/audits/artifacts/qwen-mtp-performance-20260917/tk-k47149.stdout`)
* N=32: md5 `19358a84b77c3c75d161622e8816a691` (`final-b.stdout`)

**Current measured position (clean, no profiler envs):**

* MTP-ON: **15.5–15.6 t/s** (`draft_ms ≈ 5.3–5.8`, `verify_ms ≈ 109.7`,
  cycle ≈ 120.3–121.3 ms, E[c] = 1.882).
* MTP-OFF baseline: **14.76 t/s** (67.75 ms/token, audit).
* Net: **1.05–1.06×** — first real win; the +10% target needs ≈16.2 t/s
  (61.6 ms/token), i.e. **≈2.4 ms/token (~4.5 ms/cycle) remain**.
* GPU verifier band: 123.2–125.2 → 99.3–100.3 ms, all bit-exact.

## Measurement protocol (do not skip)

* One model process per machine; always run under
  `scripts/vk-test-guard.sh SNAP LABEL -- <cmd>` and keep the snapshot.
* **`DS4_QWEN_PROFILE=1`/`DS4_QWEN_GPU_PROFILE=1` cost ~10% throughput** (host
  wall 121 vs 109.7 ms).  Use them for stage attribution, never for authority
  throughput.  For cycle attribution use `DS4_QWEN_TRACE_MTP=1` and parse
  `qwen-mtp-cycle:` lines (draft_ms/verify_ms/repair_ms/total_ms/A/c).
* Model paths:
  * target: `/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf`
  * MTP: `/home/terminator/ai_models/Qwen3.8-Flash-Next/mtp-Qwen3.8-Flash-Next-Q8_0.gguf`
  * fixture: `docs/handoffs/artifacts/qwen-mtp-phase8-20260917/prompt-ipv4.txt`
* CLI cell (N=128):

```bash
cd /home/terminator/ds4
M=/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf
MTP=/home/terminator/ai_models/Qwen3.8-Flash-Next/mtp-Qwen3.8-Flash-Next-Q8_0.gguf
export DS4_QWEN_MTP_FILE="$MTP"
DS4_QWEN_TRACE_MTP=1 \
DS4_QWEN_MTP_VERIFY_BATCHED=full-exact DS4_QWEN_Q4_TM2=1 DS4_QWEN_HC_TM2=1 \
DS4_QWEN_Q5_TM2=1 DS4_QWEN_Q6_TM2=1 DS4_QWEN_GDN_SSM_OUT_BATCH=1 \
DS4_QWEN_QSA_PROJ_BATCH=1 DS4_QWEN_QSA_OUT_BATCH=1 DS4_QWEN_Q6_F32_TM2=1 \
DS4_QWEN_MTP_HEAD_TOPK=47149 DS4_QWEN_MTP_MOE_DEVICE=1 \
  ./ds4 --vulkan --raw -m "$M" --prompt-file <fixture> -c 4096 -n 128 \
    --temp 0 --seed 42 --mtp "$MTP" --qwen-mtp-internal \
    --qwen-mtp-k 1 --mtp-draft 2
```

## Build and qualification protocol

```bash
make vulkan-shaders && make vulkan-incremental -j1 && make tests/test_qwen_mtp_session -j1
stat -c '%y %n' ds4.c build/vulkan/obj/ds4_mtp_test_hooks.o tests/test_qwen_mtp_session
```

The test binary is **not** rebuilt by `vulkan-incremental`; a stale
`ds4_mtp_test_hooks.o` already produced one false failure.  Verify object
order after every `ds4.c` edit.

Qualification gate (full suite, promoted envs, under the guard):

```bash
scripts/vk-test-guard.sh /tmp/snap.txt "qual" -- bash -c \
 'DS4_QWEN_MTP_HEAD_TOPK=47149 DS4_QWEN_MTP_MOE_DEVICE=1 \
  DS4_QWEN_Q6_F32_TM2=1 DS4_QWEN_QSA_PROJ_BATCH=1 DS4_QWEN_QSA_OUT_BATCH=1 \
  DS4_QWEN_Q5_TM2=1 DS4_QWEN_Q6_TM2=1 DS4_QWEN_Q4_TM2=1 DS4_QWEN_HC_TM2=1 \
  DS4_QWEN_GDN_SSM_OUT_BATCH=1 timeout 2400 ./tests/test_qwen_mtp_session '"$M"''
```

Require rc=0, zero FAIL, `qualified=0x3d`, and the four m2 differentials
(`phase6b m2 head-exact/hc/share/conv`) `pass=1`.  Any kernel/policy change
must also keep the reference stdout byte-identical.

## Remaining work, in priority order

1. **P4.3b routed MoE `m_e=2` specialization** (best newly identified verifier
   win, ~3–6 ms/cycle).  The histogram (`DS4_QWEN_MTP_EXPERT_HIST=1`,
   `expert-hist.log`) measured, over 1680 (cycle, layer) groups at M=2:
   mean distinct 16.355 vs uniform 19.805, 6123 experts selected by both rows
   (~3.65/layer), 85.8% of groups with overlap, max m_e = 2.  Design
   constraints from the audit §P4/§2.1: keep `m_e=1` experts on the exact M=1
   kernel and arithmetic; do not force WMMA/16-row padding; measure rowlist
   and empty-workgroup overhead; the routed chain must stay bit-exact per row
   (`phase6b m2 share`/raw per-row differentials are the gate).  Start by
   finding the first difference of the existing batched routed chain on a
   fixed input (router logits → IDs/weights → gate/up → SwiGLU → down →
   weighted sum), then build compact rowlists + 2-row kernels per quant
   (IQ2_XS/IQ4_NL/IQ3_XXS).  Router in band was measured negative — do not
   retry it.
2. **P2 recurrence snapshots + selectable banks** (~2–5 ms/cycle).  Audit
   §4.3: step 1 make the GDN recurrence emit B1..BM directly (remove the band
   `vout->gdn_state[t+1]` copies); step 2 selectable banks by index, removing
   the B0 capture and the restore copy in `qwen_mtp_tx_*`.  Preserve B0 on
   failure/cancel, every Bc exact, save/load and continuation.
3. **P3.3 requantized compact head** (Q6_K/Q4_K compact rows; ~0.3–0.5 ms)
   and **P3.4 batched teacher forcing** (prime/repair; needs a multi-token
   predictor step; prime already records in one command buffer).
4. **PLE random-I/O floor** (~5.6 ms/cycle): the PLE table is 26.8 GiB on
   btrfs zstd:1; 1→8 reader threads helped (9.16→5.6 ms) but the uncompressed
   sidecar and `posix_fadvise` were neutral.  Only revisit with io_uring or a
   different storage layout; document before spending time.
5. **P5 (TP-EP) is out of scope** for this single-node campaign; do not start
   it without an explicit instruction.

## Infrastructure notes / gotchas

* No new TM=2 family with a clear saving remains; the hard-stop rule applies:
  measure, record negatives, move on.
* Negative results already recorded (do not retry blindly): MoE router band
  pre-pass, PLE uncompressed sidecar, `posix_fadvise`, >8 PLE reader threads,
  Q6 F32 TM=2 (marginal).
* `make vulkan-incremental` always relinks (phony `vulkan-shaders`); hashes
  are stable, but verify the binary used for a measurement.
* Artifacts live in
  `docs/audits/artifacts/qwen-mtp-performance-20260917/`
  (`tk-*`, `moed-*`, `head-qual*`, `final-qual*`, `expert-hist.*`).
* The audit's budget/authority procedure (paired OFF/ON, ≥3 alternations,
  EOG/stop reasons, TTFT) still applies for the final +10% campaign; the
  current proof is the verifier cycle plus CLI parity on the coding fixture.
