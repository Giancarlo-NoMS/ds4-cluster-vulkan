# Session state — Qwen M=1 routed-MoE fusion ceilings

Date: 2026-09-09

## Completed

- Fresh context-2048 M=1 profile captured with the current production stack;
  the clean multi-context control remains 10.35/11.38/9.75/9.76 tok/s at
  contexts 128/512/2048/8192.
- Added diagnostic M1 aggregate GPU markers for router, input quantization,
  gate, up, SwiGLU, mid quantization, down, and reduction.  Markers are
  enabled only by `DS4_QWEN_GPU_PROFILE=1`.
- Confirmed the safe graph/materialization ceiling is only about 0.707 ms per
  token (under 1% of total decode), so a persistent scheduler is not justified.
- Added benchmark-only IQ2/IQ4 rows8 and rows16 shaders while preserving the
  production 8-lane/output rows4 arithmetic.
- Ran exact M1 multi-wave microbenches with 5 warmups/51 samples:
  - IQ2 rows8 1.006449x, rows16 1.022110x;
  - IQ4 rows8 1.073529x, rows16 1.084002x;
  - every candidate exact and finite; no GPU-log delta.
- Reused the prior exact gate/up fusion A/B: fused v2 20.76 ms vs split
  15.85 ms; fusion rejected.
- `make vulkan -j2` and `make tests/test_qwen_vk_microbench -j2` completed
  without errors (warnings only).

## Production status

No runtime selector changed.  IQ2/IQ4 rows4 remain the normal M1 decode
paths.  The fused path remains behind its existing diagnostic environment
variable.  Prefill is frozen.

## Artifacts

See [`HANDOFF-2026-09-09-qwen-decode-moe-fusion-ceilings.md`](HANDOFF-2026-09-09-qwen-decode-moe-fusion-ceilings.md)
and [`artifacts/qwen-decode-moe-fusion-ceilings-20260909`](artifacts/qwen-decode-moe-fusion-ceilings-20260909).

## Next action

Close routed-MoE M1 work and profile GDN M1 architecture (recurrence,
projection, and state traffic).  Do not reopen rows1/rows2, IQ2 predecode,
QSA PIPE2/GQA2, or the rejected fusion/multi-wave paths.
