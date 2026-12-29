# HANDOFF — Qwen MTP Phase 2A (CPU component oracle), 2026-09-17

Executed plan: `plan_mtp.md` §3 (predictor graph and token alignment) and
§11 phase 2, first tier (`reference helpers in ds4_qwen4exp.c/.h`).  This is a
CPU-only oracle plus tests.  No Vulkan graph, no GPU dispatch, no session
runtime and no target execution path changed.

## 0. Baseline continuity

Phase 1 (loader) is unchanged in behavior.  The post-review fix in this
session makes `qwen_mtp_support_candidate()` require
`nextn_predict_layers != 0` (warning fix, explicit-zero rejection) and adds
the `nextn_predict_layers=2` binder-rejection test case; see
`HANDOFF-2026-09-17-qwen-mtp-loader.md`.

The pinned upstream reference `ccea7688276a9da8fc1453b13dad3e5c1c044ce2`
was fetched into the local object store for audit.  It is reference-only:
neither its graph layout, hardcoded depth, state swapping nor target kernel
choices were ported, per plan §1.1.

## 1. New CPU oracle (`ds4_qwen4exp.c/.h`)

### 1.1 Public surface

* `ds4_qwen4exp_mtp_tensor_kind` — the 34 predictor tensors in the same
  order as the production loader spec (`g_qwen_mtp_specs` in `ds4.c`).
* `ds4_qwen4exp_mtp_dtype` (Q8_0 / F32 / BF16) and
  `ds4_qwen4exp_mtp_tensor` (raw GGUF payload pointer + byte size + dtype).
* `ds4_qwen4exp_mtp_config` + `ds4_qwen4exp_default_mtp_config()` — the
  frozen profile (E=2560, HC=4, rank=320, 24/2 heads × 256, 64 rotary,
  4×128 indexer, 512 experts top-10, ff=640, eps=1e-6).  Default
  `context_length=9216`, never the GGUF's 262144 maximum (plan §2.4).
* `ds4_qwen4exp_mtp_state_create/free/reset/position` — predictor-only
  state: committed length plus its own QSA K/V cache, raw F32 indexer key
  cache and selected-cell scratch.
* `ds4_qwen4exp_mtp_step_f32()` — one teacher-forced or recursive step.
* `ds4_qwen4exp_mtp_argmax()` — lowest-token-id tie break.
* Low-level parity helpers shared with future fixed-input GPU tests:
  `ds4_qwen4exp_mtp_row_f32()`, `ds4_qwen4exp_mtp_matvec_rows_f32()`,
  `ds4_qwen4exp_rms_norm_weight_f32()`.

Raw payloads are validated once per step against every dimension, byte size
and dtype before any arithmetic; rows are dequantized on demand so the
3.84 GiB weight set is never materialized.

### 1.2 Semantics encoded (plan §3)

1. Embedding row `token_embd[x_{i+1}]`, RMSNorm with `nextn.enorm`.
2. Flattened (all `HC*E = 10240`) RMSNorm of `R_i` with `nextn.hnorm`.
3. `eh_proj` as concatenated `[W_e | W_h]`: `e_proj = W_e e_norm` once, then
   `R'_s = e_proj + W_h h_norm[s]` per stream.
4. HC attention mixer, predictor QSA on its own cache slot, HC combine.
   QSA follows the local executor contract: per-head Q/gate split from the
   interleaved `attn_q`, per-head weighted RMSNorm, NEOX text RoPE at one
   scalar position, raw F32 indexer cache, mean-pool → RMSNorm → RoPE at the
   block's first cell, rectified head sum, `min(n_kv, top_k+ratio-1)`
   deterministic selection, `1/sqrt(head_dim)` attention, the raw attention
   result materialized through F16 **before** the sigmoid gate (local
   executor order, corrected during phase 2B), then the output projection.
5. HC FFN mixer, global router over 512 logits with score-descending /
   expert-id-ascending top-10, softmax restricted to the selected logits
   (routed scale 1.0), Q8 selected experts and the Q8 shared expert with
   `sigmoid(gate_inp_shexp * x)`.
6. `nextn.hc_head_norm/down/up` collapse all four streams without inject,
   then the predictor's own Q8 `output.weight`.  No GDN recurrence and no
   PLE anywhere in the block.

`R` must be the 10240-element post-FFN residual, not the collapsed 2560
head input (plan §3).  The committed state length advances only after a
successful step.

## 2. Tests

`tests/test_qwen4exp_mtp_ref.c` + `make test-qwen4exp-mtp-ref` (CPU only,
links `ds4_qwen4exp.o`):

```
qwen4exp mtp ref: Q8_0 row decode ok
qwen4exp mtp ref: BF16/F32 row decode ok
qwen4exp mtp ref: matvec rows ok
qwen4exp mtp ref: weighted RMSNorm ok
qwen4exp mtp ref: default config ok
qwen4exp mtp ref: zero-weight step/argmax/determinism ok
qwen4exp mtp ref: crafted step matches public oracle ok
qwen4exp mtp ref: rejection and capacity guards ok
qwen4exp mtp ref: ok
```

The crafted test zeroes every non-identity path and verifies the full graph
composition against the public RMSNorm oracle: `hn = rms(R)`,
`rprime = hn` (W_e zero / W_h identity), attention and MoE zero leave the
residual unchanged, head collapse is `mean_s(rms(hn_s))*0.5`, and the output
head is an identity map.  This exercises eh_proj splitting, HC mix/combine,
QSA/MoE bypass, head collapse and the Q8 output together, not just plumbing.

### 2.1 Real-artifact fixed-input golden

`ds4_test_qwen_mtp_ref_step()` (`ds4.c`, `DS4_TEST_HOOKS`) binds the real
support GGUF, packs the bound tensors into the oracle view and runs one step
at a caller-chosen position/context without any GPU or session:

```
$ DS4_QWEN_MTP_FILE=<mtp.gguf> DS4_QWEN_MTP_TARGET=<shard1> \
  DS4_QWEN_MTP_REF_OUT=/tmp/mtp_ref_dump.bin ./tests/test_qwen_mtp_loader
...
qwen-mtp loader: real predictor step ok (argmax=9707)
qwen-mtp loader: ok
```

`DS4_QWEN_MTP_REF_OUT` writes a little-endian diagnostic dump
(`uint32[4] = {magic, version=1, n_vocab, hc_dim}` then `logits[n_vocab]` and
`streams[hc_dim]`) for the later fixed-input GPU comparison.  The test also
runs the step twice and requires bit-identical logits, and checks that every
logit and stream value is finite.  Wall time on this machine: ~0.45 s for two
mmaps plus two steps over the 3.84 GiB file (page cache warm).

### 2.2 GPU fixed-input oracle (phase 2B)

`ds4_test_qwen_mtp_gpu_step()` (`ds4.c`, `DS4_TEST_HOOKS` under the Vulkan
guard) imports the support GGUF as its own tensor-aligned arena
(`ds4_gpu_set_model_map_spans`, 34 ranges) and executes the plan §3 graph
with existing primitives:

* embedding `ds4_gpu_embed_token_q8_0_tensor`; weighted RMSNorm via
  `ds4_gpu_rms_norm_weight_tensor` / `_full_rows_tensor`;
* `eh_proj` as two half-k `ds4_gpu_matmul_q8_0_kslice_tensor` projections
  plus `ds4_gpu_add_tensor`, matching the CPU oracle's F32 sum order;
* HC mixers through the same primitives as `qwen_vulkan_hc_mix_device`, but
  with the predictor's Q8_0 inject via `ds4_gpu_matmul_q8_0_tensor` and
  without the target's activation Q8 round-trip (the oracle is F32);
* predictor QSA: `ds4_gpu_split_q_gate_tensor`, per-head RMSNorm, NEOX RoPE,
  QK/V projections, raw F32 index cache, the model-faithful raw-cell
  selector `ds4_gpu_qwen_qsa_select_model_tensor` (pool + norm + block-first
  RoPE on device), `ds4_gpu_qwen_attention_indexed_tensor`, the F16 boundary,
  `ds4_gpu_qwen_sigmoid_mul_tensor`, output projection;
* MoE: device router + host readback/top-10, selected experts through Q8
  matvec + `ds4_gpu_swiglu_tensor`, host accumulation, shared expert;
* head collapse (no inject) + Q8 output matmul.

The context is persistent (`qwen_mtp_gpu_ctx`), so repeated calls reuse the
3.84 GiB arena and advance the QSA caches in place.  A persistent CPU oracle
context (`ds4_test_qwen_mtp_ref_open/run/close`) drives the comparison.

Evidence (real artifact, ctx=64, `DS4_QWEN_MTP_GPU=1`):

```
qwen-mtp loader: GPU vs CPU logits max_abs=5.46575e-05 rms=9.60868e-06 top1=9707/9707
qwen-mtp loader: GPU vs CPU streams max_abs=3.03984e-05 rms=2.94053e-06
...
qwen-mtp loader: seq step 0 logits max_abs=7.53403e-05 streams=1.75238e-05 top1=4977/4977
qwen-mtp loader: seq step 1 logits max_abs=0.000745296 streams=0.000154316 top1=318/318
...
qwen-mtp loader: seq step 7 logits max_abs=0.00085187 streams=0.00023564 top1=220/220
qwen-mtp loader: GPU sequence matches the CPU oracle (worst max_abs=0.00101662)
qwen-mtp loader: ok
```

The 8-step sequence feeds synthetic residuals and varying tokens to both
predictors, so it covers n_kv 1..8, multi-block selection and per-position
RoPE; it is a cache/position differential, not target-induced teacher
forcing (that needs real target R capture, phase 2C).  Declared fixed-input
tolerance is **0.01** on logits (10× the measured worst) plus exact top-1
agreement; streams are reported but not gated.  A wrong selector/route/head
or a gate-order regression breaks the top-1/tolerance immediately.

Recursive proposal chain (plan §3.1), closed loop, K=1..4:

```
qwen-mtp loader: chain K=1 drafts=2935 worst_logits_max_abs=2.09808e-05
qwen-mtp loader: chain K=2 drafts=710,23862 worst_logits_max_abs=0.000792503
qwen-mtp loader: chain K=3 drafts=1777,220,16 worst_logits_max_abs=0.00427914
qwen-mtp loader: chain K=4 drafts=328,46636,84203,58 worst_logits_max_abs=0.00738001
qwen-mtp loader: recursive draft chain matches the CPU oracle
```

Each side consumes its own feedback and argmax, so the chain also tests the
recursion loop.  Draft tokens match exactly at every depth; the logits
difference compounds ~2× per recursive depth (F32 vs double accumulation)
and is bounded at 0.02 for the chain (draft equality is the hard gate).
This is the "recursive 2/3/4-step draft" validation item from plan §10.1.

Resource notes for the full GPU test process (CPU oracle mmaps + GPU arena):
peak RSS 4.94 GiB, wall 2.7 s, no amdgpu GPUVM fault/DEVICE_LOST in dmesg.
The arena registration is one 3.84 GiB span set (logs once; the persistent
context prevents a second copy on repeated calls).

Regression checks re-run green: `test-qwen4exp-hc`, `test-qwen4exp-qsa`,
`test-qwen4exp-output`, `test-qwen-heads-partition`,
`test-qwen4exp-profile`, `test-qwen4exp-state`, `test-qwen4exp-moe`,
`test-qwen-mtp-loader` (sparse fixture, real artifact CPU and the full GPU
tier with `DS4_QWEN_MTP_GPU=1`).  `make vulkan-incremental` builds clean; the
new oracle is ASAN/UBSAN clean.  Note: `make test-qwen4exp-loader` still
fails to build its `ds4_cpu_test_hooks.o` on the documented pre-existing
`DS4_NO_GPU` bit-rot, unrelated to this change.

## 3. Phase 2C delivered — target integration

### 3.1 Architecture

* **R capture.** The executor already leaves the post-FFN four-stream
  residual in `x->hc_residual_gpu` (decode) and `x->batch_residual_gpu`
  (prefill batch, `[n_tokens][n_streams][n_embd]`) at the exact graph point
  before the target output HC mixer (`qwen_vulkan_hc_mix_*`), and the residual
  buffers are not reused by the tail.  `ds4_session_sync` (both the batch and
  the token-only prefill loops) and the decode wrapper `qwen4exp_cpu_eval_token`
  call the predictor immediately after each target evaluation, while the
  residual is still live; no extra copy is needed for the step and the
  predictor keeps its own session-owned `carry` tensor, so later scratch
  reuse cannot destroy the value.
* **Priming.** `qwen_mtp_session_prime_rows()` teacher-forces one target batch
  and keeps the predictor exactly one row behind the target: the previous
  row's carry is consumed with the batch's first token, in-batch rows consume
  their in-chunk successor, and the last row becomes the new carry.  Across
  chunks and one-token tails this yields `primed_len == target_len - 1` and
  `carry_pos == target_len - 1`.  Alignment is checked on every call
  (`row_start` must equal `carry_pos+1` or `primed_len`); a gap fails closed.
  Priming runs with `want_logits=false`, so the expensive head is never
  executed during teacher forcing.  `prime_ms`/`prime_steps` accumulate host
  dispatch wall separately for TTFT accounting.
* **Ownership.** `qwen_mtp_engine_bind()` registers the support GGUF as its
  own tensor-aligned arena (34 ranges) only for the leader/single node and
  only under the internal flag; `ds4_session_create()` attaches one
  `qwen_mtp_session` per session (scratch caches, carry, feedback).  Workers
  return before opening the model and the attach path also refuses a
  non-leader rank.  `qwen4exp_reset_session_state()` resets the predictor with
  the target frontier on reset/rewind/load.  Predictor execution calls only
  local `ds4_gpu_*` primitives, never the target TP/EP helpers.
* **Fail-closed.** The public `--mtp` path still refuses to create a runnable
  engine (generation does not consume drafts yet); only
  `ds4_engine_options.qwen_mtp_internal` (never set by the CLI) enables the
  arena/session.  If the Vulkan executor is unavailable for a session that
  owns a predictor, evaluation refuses rather than running the target with a
  stale predictor.
* **Post-draft state.** A completed draft leaves recursive predictor rows
  that only phase 5 repairs.  Phase 2C marks `needs_repair`: further priming
  calls no-op so the target keeps running, and drafts refuse until an explicit
  reset/host re-prime.  This is the deliberate Phase 3 boundary.

### 3.2 Evidence — `tests/test_qwen_mtp_session.c`

Real 3-shard Qwen target + real MTP support GGUF, ctx=64,
`prefill_chunk=4`, prompt 26 tokens (multiple chunks + a tail):

```
$ DS4_QWEN_MODEL=<shard1> DS4_QWEN_MTP_FILE=<mtp> make test-qwen-mtp-session
qwen mtp session: prompt=26 extended=28 prefill_chunk=4
qwen mtp session: target-only invariance max_abs=0
qwen mtp session: primed=25 carry=25,1 tape=26 failed=0 repair=0 prime_ms=68.71 steps=25
qwen mtp session: real d1=760 (b=271) draft_ms=11.60 gates=0
qwen mtp session: post-draft continuation max_abs=0
qwen mtp session: real-primed vs tape-primed d1=760/760 logits_max_abs=0
qwen mtp session: GPU vs CPU oracle d1 max_abs=0.000621914864 top1=760/760
qwen mtp session: chain GPU=[760,1156,369,9859] CPU=[760,1156,369,9859] last_logits_max_abs=0.00163125992
qwen mtp session: ok (prime_ms=133.79 steps=50)
```

### 3.3 Exit-gate status

| Gate | Result |
|---|---|
| target-only MTP-OFF behavior unchanged | control vs predictor session `max_abs=0`; existing `test-qwen4exp-vulkan-session` lifecycle still 0 |
| R capture at the correct graph point | pre-output-HC residual captured in both executor paths; draft from real R matches the tape/oracle |
| long-context priming across chunk boundaries | 26 tokens / chunk 4 (6 full + 2-token tail) → `primed=25`, `carry=25`, no gap |
| committed position/alignment | `primed == carry_pos == n-1`; one-token tails carry the previous R forward |
| real target draft vs oracle | d1 top1 760/760, logits `max_abs=6.2e-4` (< 0.01 contract) |
| recursive K=1..4 from real state | GPU drafts exact `[760,1156,369,9859]`, last logits `max_abs=1.6e-3` (< 0.02) |
| draft mutates no target state | post-draft continuation `max_abs=0` with the predictor still attached |
| EP worker: no predictor / zero gates | production bind guard unit-tested (`ds4_test_qwen_mtp_worker_guard`, no map/no ready); both draft hooks assert `gates_before == gates_after` (0).  A full two-node EP run is deferred to the EP phase |
| memory / dmesg | session test peak RSS 41 GiB (GPU arenas live in GTT, peak GTT ~83 GiB), wall 32 s; dmesg shows no new amdgpu fault/GPUVM/DEVICE_LOST; GTT back to 0.14 GiB |
| public fail-closed | CLI `--mtp` still exits with the loader-phase refusal; `qwen_mtp_internal` is test-only |

Regression: `test-qwen4exp-{hc,qsa,output,state,moe,mtp-ref}`,
`test-qwen-heads-partition`, `test-qwen-mtp-loader` (sparse, real CPU and
GPU fixed-input tiers), `test-qwen4exp-vulkan-session` all green;
`make vulkan-incremental` clean.  The pre-existing `DS4_NO_GPU`
`ds4_cpu.o`/`ds4_cpu_test_hooks.o` bit-rot is unchanged and unrelated.

### 3.4 Next: phase 3 boundary (do not start here)

> **Delivered 2026-09-17:** phase 3 (Qwen transaction API + K=1 serial
> oracle + §5.1 predictor repair) is complete; see
> `HANDOFF-2026-09-17-qwen-mtp-phase3-tx.md`.  The text below is the
> historical boundary statement from the Phase 2C session.

The next plan phase is the K=1 serial target oracle with a Qwen transaction
API: start/prefix banks, `PREFILL / DECODE / VERIFY` purpose, and rollback to
B_0/B_1, plus the phase 5.1 predictor repair that replaces `needs_repair`.
Nothing in this change starts transaction/rollback/verify work.

Open decisions carried forward: the predictor attention output keeps the F16
pre-gate boundary (oracle and GPU agree today); the device-selector
tie/determinism contract at the 2047/2048/2051 boundaries still needs the
dedicated boundary tests.

## 4. Hashes (this session, worktree)

| File | SHA256 |
|---|---|
| `ds4.c` | `3e264f0fd9526ad61367549746e71f5e257bbcdc1ce7cd4a3d79765ab102e47d` |
| `ds4.h` | `228091e1aa1b83f2c9cd80e0f557f45c9be967848c7fe11a9a94b61b3a6b63cd` |
| `ds4_qwen4exp.c` | `adcc631d7e8015a678cda8a929a827b25dea614019dc791805810c093faae724` |
| `ds4_qwen4exp.h` | `d78bf65ce32e6a518c23aca685145f5c0fd9c13cc3096b5cc838351862383f6b` |
| `Makefile` | `ac3766d241a783dd03d3fcb54c7cf665a6e2333343b7d5e1f1f4a6d6ffe2f3dd` |
| `tests/test_qwen_mtp_loader.c` | `a37a6224ffbce1e3d299b8f02b67ec365962ee3103ca6d0bea57ab901d0a0403` |
| `tests/test_qwen_mtp_session.c` | `b5c10ec5250a5b01933012b7ae255b18551770a5be363f37bea941ef5fa20f66` |
| `tests/test_qwen4exp_mtp_ref.c` | `8a70a319407a91e5a7337301f95ecdafc73953edf2c986ac73c25c91d52de2f5` |
| `ds4` (Vulkan binary) | `22e3d4a61103e0eb90c55bd0747d172701b4edcfec517d460c508fe2cd54f5cc` |
