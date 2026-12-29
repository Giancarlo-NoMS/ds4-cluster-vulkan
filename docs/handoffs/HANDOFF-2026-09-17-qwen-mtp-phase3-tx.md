# HANDOFF — Qwen MTP Phase 3 (Qwen transaction + K=1 serial oracle), 2026-09-17

Executed plan: `plan_mtp.md` §4, §5, §5.1, §5.2 and §11 phase 3.  This is a
**diagnostic serial oracle**, not a performance promotion and not the public
generation path.  It adds the Qwen target transaction API, preallocated device
banks, the K=1 greedy cycle with stop/limit policy, and the §5.1 predictor
repair that replaces the Phase 2C `needs_repair` placeholder.

## 0. Baseline continuity

Pre-session worktree hashes (Phase 2C handoff) were re-verified before any
edit; the pre-edit Phase 2C session evidence was reproduced exactly:

* `ds4.c 3e264f0fd9526ad61367549746e71f5e257bbcdc1ce7cd4a3d79765ab102e47d`
* `ds4.h 228091e1aa1b83f2c9cd80e0f557f45c9be967848c7fe11a9a94b61b3a6b63cd`
* `tests/test_qwen_mtp_session.c b5c10ec5250a5b01933012b7ae255b18551770a5be363f37bea941ef5fa20f66`
* binary `ds4 22e3d4a61103e0eb90c55bd0747d172701b4edcfec517d460c508fe2cd54f5cc`
* MTP GGUF `cd87e5d1a4dadaeed63e35929f3b2f28d13e081b4cd32e00f2835095ec09351e` (4,137,429,120 B)

Files touched this phase: `ds4.c`, `ds4.h`, `ds4_qwen4exp.c`,
`ds4_qwen4exp.h`, `tests/test_qwen_mtp_session.c`,
`tests/test_qwen4exp_state.c`.  `Makefile` is unchanged (the Phase 2C test
target already covers the extended session test).  Target weights,
quantization and kernel defaults are untouched.

## 1. Architecture

### 1.1 Qwen transaction API (`ds4.c`, Vulkan guard)

`struct qwen_mtp_tx` lives inside the per-session `qwen_mtp_session` and is
preallocated with the session (`qwen_mtp_tx_alloc`, `M = qwen_mtp_k + 1`,
clamped to 5 banks).  The API is:

| Call | Behavior |
|---|---|
| `qwen_mtp_tx_start` | snapshots B_0 (device state + CPU shadow + start head) and records `start_pos` |
| `qwen_mtp_tx_row` | serial verify of one row through `qwen_vulkan_executor_eval_token`; captures R_r device residual, the row head P_r (`argmax/value/valid`) and, for strict prefixes, bank B_{r+1} |
| `qwen_mtp_tx_select(c)` | installs B_c by device copy plus CPU shadow restore, installs head P_{c-1} (or the start head for c=0) |
| `qwen_mtp_tx_abort` | restore B_0 and the start head, clear the transaction |
| `qwen_mtp_tx_end` | clears the active flag; banks/R stay readable for diagnostics until the next start |

The verifier uses the ordinary one-token graph, so the CPU state position and
PLE history advance normally between rows, but the **public session
checkpoint is never touched** and `qwen_mtp_session_prime_rows` is not called
(the transaction is the only consumer).  On failure the transaction is marked
failed and abort restores B_0 before returning.

### 1.2 Device banks and CPU metadata shadow

Per bank: device copies of

* `gdn_state_gpu` (36 × 48 × 128 × 128 F32 = 108 MiB),
* `gdn_conv_history_gpu` (36 × 3 × 10240 F32 = 4.22 MiB),
* `ple_conv_history_gpu` (3 × 3 × 10240 F32 = 0.35 MiB),
* one R row (10240 F32 = 40 KiB),

plus an explicit CPU shadow: position, PLE history ring
(`ple_history_view`), QSA lengths (`qsa_lengths_view`) and the head
descriptor.  No pointer/alias swapping is ever used; restore is device
`vkCmdCopyBuffer` ordered after pending work.  New small API in
`ds4_qwen4exp.c/.h`: `ds4_qwen4exp_state_shadow_capture/restore`,
`ds4_qwen4exp_state_ple_history_view`, `ds4_qwen4exp_state_qsa_lengths_view`.

### 1.3 QSA prefix rule

Target QSA K/V and index caches are absolute-row append.  Rolling back to B_c
only restores position/lengths: rows `>= c` stay physically dirty but
invisible (selector/attention use `n_kv = position+1`) and are overwritten by
the next eval at that position.  No device copy is needed for them, matching
plan §4's prefix rule.

### 1.4 K=1 greedy cycle

`qwen_mtp_session_k1_cycle`:

1. idle boundary: `b == eos` publishes nothing, drafts nothing, leaves the
   predictor at n-1;
2. materializes the first proposal row `D_{n-1}(R_{n-1}, b)` (always, even for
   a forced candidate, because the repair in §5.1 assumes row n-1 is valid);
3. starts the transaction and serial-verifies `v = [b, d1]` (two full target
   passes, matching the serial reference cost model);
4. `A = 1` iff `argmax(P_0) == d1` (lowest-ID argmax); applies
   `qwen_mtp_block_retain`: EOG at b truncates to 0, EOG at d1 truncates to 1,
   caller `max_output` truncates further;
5. `tx_select(c)`, then the §5.1 repair, then publishes exactly `v[0..c-1]`
   into the session checkpoint and returns the pending token
   `argmax(P_{c-1})` (start head for c=0).  Rejected rows never reach the
   checkpoint.

`qwen_mtp_block_retain` is pure and unit-tested exhaustively (accept,
reject, EOG at b/d1, limit 0/1/5).

### 1.5 Predictor repair (§5.1)

`qwen_mtp_session_repair(q, n, c, tokens)` with the transaction's true target
residuals:

* `c=0`: restore the pre-draft frontier (committed n-1, carry R_{n-1}); no
  residual needed;
* `c=1`: truncate to n (row n-1 was written from true R_{n-1} and known b),
  carry R_n;
* `c>=2`: truncate to n, teacher-force rows `n..n+c-2` with `(R_i, v[i+1])`
  and no head, then carry `R_{n+c-1}`.

After repair `primed_len == carry_pos == target_pos - 1`, `needs_repair` is
cleared, and the next cycle drafts from the repaired state.  A repair failure
is sticky (`q->failed`), matching the Phase 2C failure policy.

### 1.6 Test surface (`DS4_TEST_HOOKS` only)

New hooks in `ds4.h`/`ds4.c`: `ds4_test_session_mtp_tx_{start,row,select,
abort,end,state,head}`, `ds4_test_session_mtp_repair`,
`ds4_test_session_mtp_commit`, `ds4_test_session_mtp_k1_cycle`,
`ds4_test_session_mtp_state_hash`, `ds4_test_session_mtp_read_tx_residual`,
`ds4_test_mtp_block_retain`.  The public `--mtp` path is unchanged:
`qwen_mtp_internal` is still test-only and the CLI exits 1 with the loader
refusal.  `--inspect` remains the public surface.

## 2. Evidence (this machine, real target + real predictor)

Target: `Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf` (3 shards,
selective arena 46.62 GiB) and MTP
`mtp-Qwen3.8-Flash-Next-Q8_0.gguf` (sha256 `cd87e5d1…`).

```
$ DS4_QWEN_MTP_FILE=<mtp> ./tests/test_qwen_mtp_session <shard1>
qwen mtp session: prompt=26 extended=28 prefill_chunk=4
qwen mtp session: target-only invariance max_abs=0
qwen mtp session: primed=25 carry=25,1 tape=26 failed=0 repair=0 prime_ms=68.57 steps=25
qwen mtp session: real d1=760 (b=271) draft_ms=10.39 gates=0
qwen mtp session: post-draft continuation max_abs=0
qwen mtp session: real-primed vs tape-primed d1=760/760 logits_max_abs=0
qwen mtp session: GPU vs CPU oracle d1 max_abs=0.000621914864 top1=760/760
qwen mtp session: chain GPU=[760,1156,369,9859] CPU=[760,1156,369,9859] last_logits_max_abs=0.00163125992
qwen mtp session: phase3 b=271 pos=26 eos=248046
qwen mtp session: phase3 repair oracle c2=1 d1=26/26 max_abs=0.000622421503
qwen mtp session: phase3 repair2 oracle d1=26/26 max_abs=0.000428676605
qwen mtp session: ok (prime_ms=132.50 steps=50)
```

Phase 3 scenarios (all inside the same test run):

| Scenario | Check | Result |
|---|---|---|
| policy matrix | pure retain helper, 9 cases (incl. EOG b/d1, limit 0/1/5) | pass |
| idle EOG (b=eos) | c=0, position n, state hash == control B_0, predictor n-1 | pass |
| cancel before verify | `tx_start`+abort → B_0 bit-exact, predictor n-1 | pass |
| cancel after verify | draft + two rows + abort + repair(0) → B_0, predictor n-1 | pass |
| first rejection (c=1) | lower-level `select(1)` → state hash == control after b; continuation probe d1 logs max_abs ≤ 2e-4 | pass |
| full hit (c=2) | forced cycle1 → state hash == control after [b,d1]; pending == argmax(P_1) | pass |
| chain re-arm | natural cycle2 after repair runs and its acceptance matches the control target (`c2=1`, `d1=26/26`) | pass |
| §5.1 repair | CPU oracle primed with the tape + cycle1 true R and pend → next proposal `d1=26/26`, `max_abs=6.2e-4` (<0.01) | pass |
| two-row repair | forced full hit on cycle2: repair rows n+2/n+3 → oracle `d1=26/26`, `max_abs=4.3e-4` | pass |
| EOG at d1 | cycle retains c=1, position n+1, state hash == control after b | pass |
| output limit | forced hit with `max_output=1` retains c=1, position n+1, pending == target argmax | pass |

State hashes cover full GDN recurrent state (108 MiB), GDN conv history
(4.2 MiB) and PLE conv history (0.35 MiB) per bank; comparisons are bit-exact
(`a[0..2]` equal).  Continuation probes compare target logits
(`max_abs <= 2e-4`; measured 0 since the restored state is bit-identical) and
the post-probe state hash.

CPU-side shadow unit test added to `tests/test_qwen4exp_state.c`: capture/
restore across an EOS commit (position 2→3→2, PLE ring {7,11} restored),
invalid-shadow rejection (position past context, history past capacity).

## 3. Exit gates (plan §11 phase 3)

| Gate | Result |
|---|---|
| Qwen transaction start/select/finalize/abort with preallocated device banks (no `ds4_session_rewind`) | pass; `ds4_session_rewind` is untouched and not used by the cycle |
| Snapshot/restore of S_n and B_1: GDN recurrent/conv, PLE conv, QSA prefix rule, lengths, head | pass; bit-exact hashes for B_0/B_1/B_2 |
| K=1 cycle: b → d1 → serial target verify → B_1 on miss / B_2 live on accept | pass; lower-level and cycle paths both covered |
| Compare with MTP-OFF: logits, frontier, continuation | pass (`max_abs=0` in the probes; state hashes equal) |
| §5.1 repair replaces `needs_repair`; predictor committed = pos−1, carry at last R; c=1 no catch-up | pass; GPU vs CPU oracle on true residuals |
| Stop/frontend semantics: publish only the retained block; no rejected token; K=1 rejection/accept/EOS/limit | pass; EOG policy pure helper + checkpoint assertions (no callback exists until phase 4) |
| Tests: serial vs transaction per B_c; idle/miss/hit; cancellation before/after verify; chain re-armed | pass (table above) |
| MTP-OFF control green | `test_qwen4exp_vulkan_session` exit 0, `max_abs=0` on all four probes |
| Non-goals respected | no batched M-row verify, no EP changes, no stochastic sampling, no kernel/quant changes; public `--mtp` fail-closed; zero target/EP gates during draft/verify (`gates=0`) |

## 4. Regression suite

Green: `test-qwen4exp-{hc,qsa,output,moe,state,profile,mtp-ref}`,
`test-qwen-heads-partition`, `test-qwen-mtp-loader` (sparse fixture; real
artifact CPU tier; GPU fixed-input tier, worst chain `max_abs=0.00738`),
`test-qwen4exp-vulkan-session` (MTP-OFF lifecycle).  `make
vulkan-incremental -j16` builds with no new warnings (the pre-existing
`model_warm_weights_sharded` warning and the `DS4_NO_GPU` bit-rot are
unchanged).  CLI checks:

```
$ ./ds4 --inspect --cpu -m <shard1> --mtp <mtp>
qwen-mtp: block=48 tensors=34 payload=3.84 GiB ratio=4 K=1 M=2 tokenizer=identity
$ ./ds4 --cpu -m <shard1> --mtp <mtp> -p hi -n 1
ds4: Qwen MTP runtime is not implemented yet (loader phase); ...
exit=1
$ ./ds4 --inspect --cpu -m <shard1> | grep -c qwen-mtp
0
```

## 5. Memory and dmesg

Admission log for the session test: target selective arena 46.62 GiB (from a
73.45 GiB file, 3 ranges) + MTP arena 3.85 GiB; planned 57.19 GiB with
MemAvailable 88.05 GiB at admission.  `mem_info_gtt_used` sampled every
0.25 s during the full Phase 3 run: max **54,413,295,616 B (50.68 GiB)**;
`mem_info_gtt_total` 94,489,280,512 B.  After the run GTT returns to
~0.32 GB.  `dmesg`: zero `GPUVM`/`DEVICE_LOST`/ring-timeout/amdgpu-fault
matches across the five runs in this session.  Session wall 69 s
(Phase 2C was 34 s; the extra time is the ~10 rewind/re-prime resets and the
full-state hash readbacks).

## 6. Hashes (this session, worktree)

| File | SHA256 |
|---|---|
| `ds4.c` | `0236404b498fe5917c843f0dfa107431364c99edddea2d4327dc12634e8e4df5` |
| `ds4.h` | `312ca76778f68f1c7e47d810f27764b2a9b6795bcc5e6f887564c51506e076f7` |
| `ds4_qwen4exp.c` | `b74bf52c38b6b240fbeddffaa92ede8f2b704a86f381e3725240927b622a2067` |
| `ds4_qwen4exp.h` | `c2d52b6f2282fce22e9485c21c83a28bcff462509c524af6fbef9ec02de4d87a` |
| `tests/test_qwen_mtp_session.c` | `67820ce380d54f3a98c0cca37a826508ca1e9c00eb01c13f9d86ad1518497b9f` |
| `tests/test_qwen4exp_state.c` | `24b43ac2490406acaacac6f9f00fedab7ee75cc5333ca9194f997c4a9d672984` |
| `Makefile` | `ac3766d241a783dd03d3fcb54c7cf665a6e2333343b7d5e1f1f4a6d6ffe2f3dd` (unchanged) |
| `ds4` (Vulkan binary) | `ed09fdd6de21753926075e89813e70f7a1ac2d51f724a128cde686d8236f00c7` |

## 7. Next: phase 4 boundary

> **Delivered 2026-09-17:** phase 4 (lifecycle completion: sync/rewind/load
> re-prime, spec wrapper + retain callback, predictor payload block,
> in-flight save refusal, cancellation) is complete; see
> `HANDOFF-2026-09-17-qwen-mtp-phase4-lifecycle.md`.  The text below is the
> historical boundary statement from the Phase 3 session.

Nothing in this change wires the transaction into the CLI/server generation
loop; `--mtp` stays fail-closed, and the serial oracle is test/internal-only.
The next plan phase ("Rollback/lifecycle complete") must:

* route Qwen session callers through the same contract (verify → retained
  prefix → finalize → emit), including the provisional-frontend shadow and
  think-mode guard;
* cover reset/invalidate/save/load/continuation/re-prime with the pending
  token explicitly represented;
* keep the phase-3 repair as the only predictor suffix fix-up;
* then phase 5 extends the same transaction to K=2..4 (banks already
  preallocated for M≤5).

Open items carried forward: the selector tie/determinism tests at the
2047/2048/2051 boundaries; `qwen_mtp_tx_select` currently has no fused
multi-prefix verifier (phase 6a).
