# HANDOFF — Qwen Vulkan first-decode divergence: ROOT CAUSE FIXED (2026-09-18)

Scope: resolve `PROMPT-2026-09-18-qwen-vulkan-first-decode-resume.md` (the
Vulkan target diverging at the first single-token decode after a prefill, and
the resulting MTP zero acceptance).  The structural root cause was found,
fixed, and the MTP predictor went from 0/2544 accepted proposals to
118/138 at K=1 on the frozen coding fixture, with byte-identical output.
Phase 8 is unblocked; the remaining known deltas are recorded at the end.

## 1. Executive result

* **Root cause:** the M=1 GDN decode recurrence
  (`qwen_vulkan_gdn_recurrence`) split the value-head space into blocks even
  when the dense value-head split is OFF.  Each block called the fused
  `ds4_gpu_qwen_gdn_decode_tensor`, which starts with
  `vk_gdn_norm_prepass.comp`; that shader normalizes Q/K **in place**.  With
  48 value heads and 16 Q/K heads the loop ran 3 blocks, so Q/K were
  normalized 2–3 times and every block consumed the first block's `z` slice
  (`x->gdn_z_gpu` was passed unshifted).  Single-token decode therefore
  corrupted the GDN state stream while the batch prefill (one call, 48
  heads) and the CPU path stayed correct.
* **Symptom chain (before):** first decode after any prefill degenerated to
  `82 275 82 82...`; fresh prefill of the same sequence was correct;
  `--decode-consistency` `max_abs=19.81`; every device state hash `DIFF`;
  MTP acceptance 0 everywhere.
* **Fix:** when the value-head split is off
  (`value_head_offset == 0 && owned_value_heads == value_heads`) advance all
  value heads in **one** decode dispatch, exactly like the batch recurrence.
  One condition + comment in `qwen_vulkan_gdn_recurrence` (`ds4.c`).
* **After:** decode is coherent; the ipv4 fixture produces
  `5236 524 958 47812 62 18185 466 59828 ...` (matches ds4 CPU from token 2
  and llama.cpp from token 3; the token-2 `524` vs `4045` is the previously
  documented ds4-vs-llama precision difference).  MTP single-node K=1 on the
  coding fixture is **byte-identical** to the MTP-OFF run, with 118/138
  proposals accepted (was 0).

## 2. Evidence chain (all guarded, one model process per node)

### 2.1 Which path is broken

| Probe | Result |
|---|---|
| `--vulkan` default, ipv4, `-n 4` | `5236 82 275 1199` (degenerate) |
| `DS4_QWEN_QSA_BATCHED=0 DS4_QWEN_VULKAN_PREFILL_CHUNK=1` | `5236 82 275 275` — QSA batch with M=1 is not involved |
| `DS4_QWEN_VULKAN_EXECUTOR_TOKEN_ONLY=1` (prefill through `eval_token`) | first token already wrong (`77 77 80 77`) — **the decode executor is broken by itself**, not the batch→token handoff |
| fresh single-call prefill of prompt+token (`eval_batch`) | correct (`4045`) |

`qwen_vulkan_qsa_batched_enabled` returns false below 16 tokens, so the
chunk=1/`QSA_BATCHED=0` hypothesis from the previous handoff is ruled out:
with `n_tokens=1` both chunked prefill and decode already take the token-wise
QSA path.

### 2.2 First divergent layer (new `DS4_QWEN_LAYER_TRACE` hook)

The state-diff test (`DS4_QWEN_STATE_DIFF_ONLY=1`) was extended with a
session-owned per-layer HC residual trace; live (batch prefill + `eval_token`)
vs fresh (batch prefill + batch row) gave:

```
entry-state: gdn=match conv=match ple=match qsa_k=match ... pos=26/26
state-diff:  gdn=DIFF conv=DIFF ple=DIFF ... top1=82/9419 max_abs=12.79
layer-diff:  first_diff=0
layer 48 (embed)    match
layer 49 (hc_attn)  match
layer 50 (gdn blk)  DIFF   <- first divergence, layer 0 GDN
```

Refined sub-stage trace of layer 0 (raw max_abs, before the fix):

| slot | stage | live vs fresh |
|---|---|---|
| 48 | embedding residual | 0 (exact) |
| 49 | HC attention mixed | 0 |
| 55 | GDN QKV projection (pre-conv) | 0 |
| 56 | GDN conv Q output | 1.8e-7 (noise) |
| 57 | GDN z gate | 0 |
| 58 | GDN decay | 0 |
| 59 | GDN beta | 0 |
| 60 | GDN recurrent output | **9.53** |
| 61 | GDN state (first 40 KiB) | 0 |
| 50 | GDN block output (ssm_out) | **1.07** |

Identical inputs (QKV exact), identical coefficients, identical post-token
state sample, but a 9.5 difference in the recurrent output: the two callers
of the same kernel were configured differently.  Reading
`vk_gdn_norm_prepass.comp` confirmed the in-place Q/K normalization, and the
block loop confirmed the missing `z` offset and the repeated prepass.

### 2.3 After the fix

```
entry-state: all match
state-diff:  top1=9419/9419 max_abs=1.569 (was 12.79); hashes still DIFF
layer 0 sub-stages: 48..52 match exactly
slot 53 (MoE out): 8.5e-4   <- residual known M=1-vs-batch MoE delta
slot 0 (end of layer 0 residual): tiny delta
CLI ipv4 -n 8: 5236 524 958 47812 62 18185 466 59828 (coherent)
--decode-consistency: max_abs=3.53 (was 19.81), live top1=524 " not" @20.31,
fresh top1=4045 " NOT" @20.29 (near-tie, both coherent)
```

## 3. Fix

`ds4.c`, `qwen_vulkan_gdn_recurrence` (M=1 path):

```c
    const bool full_value_heads = value_head_offset == 0u &&
                                  owned_value_heads == value_heads;
    const uint32_t heads_per_block = full_value_heads
        ? owned_value_heads
        : (owned_value_heads < qk_heads ? owned_value_heads : qk_heads);
    const uint32_t head_blocks = owned_value_heads / heads_per_block;
```

With `head_blocks == 1` the existing branches select the full
state/out/v/decay/beta tensors and the full Q/K views; the kernel then runs
once with `value_heads = 48`, bit-identical to the batch recurrence's M=1
row.

**Not changed:** the TP value-head split block loop keeps its current
behavior (dense GDN TP stays OFF per `plan_mtp.md`); it has the same
repeated-prepass/unshifted-z defect and will need its own repair before that
experimental path can be qualified.  No production defaults, quantization,
weights or prompts were touched.

## 4. Validation

### 4.1 Target

| Run | Command | Result |
|---|---|---|
| ipv4 `-n 8` | guarded `./ds4 --vulkan --raw ...` | `5236 524 958 47812 62 18185 466 59828` |
| ipv4 `-n 32` | idem `-n 32` | coherent C-task continuation, matches ds4 CPU from token 2 |
| decode-consistency | `--decode-consistency 1` | `max_abs=3.53`, both paths coherent (residual MoE delta) |
| state-diff | `tests/test_qwen_mtp_session` STATE_DIFF_ONLY | layer 0 no longer structurally corrupt; residual `max_abs=1.569` |

### 4.2 MTP basic coding test (single node, `prompt-ipv4.txt`, N=256, temp 0)

```
./ds4 --vulkan --raw -m <target> --prompt-file prompt-ipv4.txt -c 4096
     -n 256 --temp 0 --seed 42 --mtp <mtp.gguf> --qwen-mtp-internal
     --qwen-mtp-k 1 --mtp-draft 2
```

* MTP-OFF and K=1 stdout are **byte-identical** (999 bytes, coherent C-task
  prose; stop reason `limit`, `generated=256` on both).
* K=1 cycles: 138 (`ntok=2`: 118, `ntok=1`: 20) → **118/138 proposals
  accepted**, versus 0/256 cycles in the phase-8 handoff.
* Speed: OFF 14.76 t/s vs K=1 11.71 t/s at this K with the current
  reference-tier verifier — acceptance is real, performance work is now the
  phase-8 subject.

## 5. Residual known deltas (not the fixed bug)

1. **MoE M=1 vs batch kernel delta.**  `qwen_moe_tensor` (device router) and
   `ds4_gpu_qwen_moe_batch_tensor` differ by ~8.5e-4 per layer at the same
   input/state (known phase-6b qualification gap: `top_mismatch`, different
   expert ties).  It is the sole remaining live-vs-fresh difference and
   explains the 3.53-logit `--decode-consistency` residual; the argmax family
   stays coherent and matches ds4 CPU.  Phase 6b must qualify or unify this
   before the MTP VERIFY tier can claim bit-exact prefix restoration.
2. **TP GDN value-head split block loop** (see §3, OFF by default).
3. ds4 vs llama.cpp token 2 (`524` vs `4045`) is the pre-existing F32/F16
   precision difference; ds4 CPU and ds4 Vulkan now agree on it.

## 6. New diagnostic hooks (env-gated, no-op by default)

* `DS4_QWEN_LAYER_TRACE=1` — both executors copy one HC residual row per
  layer into a session-owned 64-slot buffer; the batch executor records the
  last physical row.
* Layer-0 sub-stage slots: embedding, HC-attn, GDN QKV/convQ/z/decay/beta/
  recurrent-out/state, block-out, combine-attn, HC-FFN, MoE, combine-FFN.
* `ds4_test_session_layer_trace_hash()` / `_read()` + state-diff
  entry-state control and layer dump (`DS4_QWEN_LAYER_TRACE_DUMP`,
  `DS4_QWEN_LAYER_TRACE_FULL`).

## 7. Artifacts

`docs/handoffs/artifacts/qwen-vulkan-decode-20260918/`:

* `run_probe.sh` + `baseline.*`, `qsabatched0-chunk1.*`, `token-only.*` —
  path-isolation probes.
* `layer-diff{,2..7}*.log` + `layer-diff-fixed.log` — first-divergence
  bisection and post-fix comparison.
* `run_validate.sh` + `fixed-n8.*`, `fixed-n32.*`,
  `fixed-decode-consistency.*`.
* `run_mtp_coding_basic.sh` + `mtp-off.*`, `mtp-k1.*` — MTP basic test.
* guard snapshots `*-snap.txt{,.memlog,.postrun}`.

## 8. Hashes (worktree after the fix)

| File | SHA256 (first 16) |
|---|---|
| `ds4.c` | `cffc472e5760cf5d` |
| `ds4.h` | `ae7b9a5fa1a8072c` |
| `tests/test_qwen_mtp_session.c` | `93f88f89cc56ffac` |
| `ds4` (Vulkan) | `f24e03995dce37c4` |
| `tests/test_qwen_mtp_session` | `76c947f13b09d373` |
| llama.cpp oracle | `159b74142`, build 10774 (unchanged) |

## 9. Next steps

1. Regression suites (`tests/test_qwen4exp_vulkan_session`,
   full `tests/test_qwen_mtp_session`) under the guard.
2. Regenerate the frozen pre-MTP baseline goldens on the corrected decoder
   (first ~32 tokens checked against llama.cpp) before any phase-8
   measurement.
3. Phase 8 per `plan_mtp.md` §11/§12: regenerated frozen matrix, paired
   OFF/ON runs, single and EP, K=1..4.  Public `--mtp` stays fail-closed and
   default-OFF until the matrix shows a repeatable net win.
