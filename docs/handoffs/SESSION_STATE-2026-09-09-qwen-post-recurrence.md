# Session state — Qwen after recurrence promotion

Date: 2026-09-09

## Completed

- Confirmed default GDN recurrence `col4` selection in
  `docs/handoffs/artifacts/qwen-gdn-recurrence-20260909/reprofile-current/n128.log`
  and `n512.log`.
- Confirmed the real GDN `ssm_out` WMMA leaf at `304.196 ms` (N=128); the
  previous ~747 ms value is an envelope/marker interpretation issue.
- Captured clean current-production N=128 and supporting N=512 profiles with
  all production wins enabled.
- Created
  `docs/handoffs/HANDOFF-2026-09-09-qwen-post-recurrence-profile.md`.
- Rebuilt with `make vulkan -j2` successfully (rc=0).
- Completed the QSA ordered selector/attention batching campaign; see
  `docs/handoffs/HANDOFF-2026-09-09-qwen-qsa-ordered-batching.md`.
- Promoted ordered selector/attention batching to the default aligned Qwen
  prefill path.  Rollback/debug is
  `DS4_QWEN_EXPERIMENTAL_QSA_ORDERED_BATCH=0`.

## Current authority

- N=128: `27.57 tok/s`, `4325.904 ms` GPU.
- N=512: `26.40 tok/s`; use end-to-end throughput, not overlapping per-window
  markers, as the multi-batch authority.
- Largest leaves: GDN QKV `781.061 ms`, QSA envelope `760.317 ms`, IQ2
  `534.344 ms`, IQ4 `507.744 ms`, GDN control `472.741 ms`.
- QSA ordered selector+attention marker: `148.278 ms`, `6144` dispatches and
  `6144` barriers per N=128 physical batch. The marker includes selector,
  indexed online attention, and F16 round.
- Ordered campaign authority: N=128 `27.658 -> 28.646 tok/s` (+3.57%) and
  `4597.316 -> 4445.636 ms` total GPU (-3.30%) across five interleaved pairs;
  N=512 `26.378 -> 29.504 tok/s` (+11.85%) across four physical batches.
- Selected-list traces and final logits were exact at N=128 and N=512; the
  new default uses approximately 1.13 MiB reusable selected scratch at
  context 256.

## Invalid diagnostic runs

`reprofile-current/qsa-online-ab/` contains two non-authority attempts:

- without `--raw`, the prompt became 137 tokens and used token-wise/awkward
  execution;
- one fallback startup was refused after arena allocation reduced
  `MemAvailable`.

Do not use their throughput or GPU timing as evidence. The clean `n128.log`
and `n512.log` remain authoritative.

## Exactly next action

Freeze the ordered QSA path and start a fresh current-production profile for
the next largest remaining stage; do not retune the proven online attention
shader or reopen Q5 WMMA/GQA2.
