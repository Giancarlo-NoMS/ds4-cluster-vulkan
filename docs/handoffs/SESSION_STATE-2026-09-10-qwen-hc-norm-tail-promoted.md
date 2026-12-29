# Session checkpoint — HC norm/tail wide geometry promoted; Item B closed

Date: 2026-09-10
Workspace: `/home/terminator/ds4`

## Campaign state

Item B of the next-session backlog (HC norm/tail geometry) is **promoted to
the production default** and verified.  The detailed record is
`docs/handoffs/HANDOFF-2026-09-10-qwen-hc-norm-tail-wide.md`; the only
remaining backlog item is D (GDN `ssm_out` Q6_K).

Promoted path: 256-lane two-stage reduction for the 2560-wide
learned-weight RMSNorm rows and for the HC inject F32 matvec.  Q8_0
reconstructs and the two HC Q8_0 matvecs were measured and left untouched
(reconstructs ~1.6 µs/mixer; the matvecs run at ~105 GB/s).

Fixed-token ctx2048 (token 54767, 32 generated, 31 steady):

- control (narrow norm/inject): 13.78 tok/s / 72.6 ms per steady token;
- wide: **14.64 tok/s / 68.3 ms** (+6.2%, ~4.3 ms/token);
- promoted default verification: 14.65 tok/s / prefill 23.79;
  rollback (`HC_WIDE_NORM=0 HC_WIDE_INJECT=0`): 13.77 tok/s / prefill 23.76.

In-graph (ctx2048): `batch_hc_norm` 3.73 → 0.75 ms/token (~4.9×),
`batch_hc_tail` 1.64 → 0.36 ms/token (~4.6×).

## Source changes already present

- New `vulkan/shaders/vk_rms_norm_wide.comp` and
  `vulkan/shaders/vk_matvec_f32_hc_inject.comp`.
- `ds4_vulkan.c`: `ds4_vk_qwen_hc_wide_env_enabled()` (default enabled) and
  shape-gated pipeline selection in `rms_norm_common()` and
  `ds4_gpu_matmul_f32_tensor()`; both keep the narrow shaders as rollback.
- `Makefile`: shader/header entries.
- `tests/test_qwen_vk_microbench.c`: `bench_hc_mixer()`
  (`DS4_QWEN_HC_MIXER_BENCH_ONLY=1`) with per-stage timestamps and a
  4-variant A/B (base, wide norm, wide inject, both) plus output deltas.

## Controls

| purpose | switch |
|---|---|
| rollback of the wide RMSNorm | `DS4_QWEN_HC_WIDE_NORM=0` |
| rollback of the wide inject | `DS4_QWEN_HC_WIDE_INJECT=0` |

## Gate evidence

- Island: rms 5.85×, inject 4.27×, whole mixer 1.55×, projected
  4.3 ms/token; `mixed_max_delta=0`, `inject_max_delta=2.18e-11`.
- HC parity: 15 checks / 0 failures (wide envs and promoted default);
  PLE Vulkan reference green with the wide norm.
- Fixed-token A/B + promotion proof + rollback proof: rc=0, identical
  trajectories, prefill unchanged, zero GPU faults; every run preceded by
  `scripts/vk-session-snapshot.sh`.

## Build checks

- `make vulkan -j8`: rc=0.
- `make tests/test_qwen_vk_microbench -j8`: rc=0.
- `make tests/test_vulkan_parity tests/test_qwen4exp_vulkan_ple -j8`: rc=0.

## Artifacts

`docs/handoffs/artifacts/qwen-hc-norm-tail-20260910/`:
`hc-mixer-stage-budget.txt`, `hc-wide-variants.txt`,
`ds4-ctx2048-hc-wide.{csv,log}`,
`ds4-fixed-ctx2048-hc-{control,wide}.{csv,log}`,
`parity-hc-{wide,default}.log`, `ple-wide.log`,
`ds4-promotion-{default,rollback}-ctx2048.{csv,log}`,
`session-before-*.txt`, `dmesg-after-all-runs.txt`, `README.md`.

## Resume checklist

1. Read `HANDOFF-2026-09-10-qwen-next-session-backlog.md` (Items A, B and C
   are closed; start at **Item D: GDN `ssm_out` Q6_K kernel**).
2. Use the mandatory pre-run session snapshot
   (`scripts/vk-session-snapshot.sh`) and keep fixed-token A/B + correctness
   as promotion gates (one model process at a time).
3. Do not reopen QSA split-K/raw, GDN conv, HC wide norm/tail, GDN
   QKV/control/recurrence, or prefill selectors.
