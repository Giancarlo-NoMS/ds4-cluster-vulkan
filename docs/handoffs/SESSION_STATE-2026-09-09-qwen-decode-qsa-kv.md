# Session state — Qwen decode QSA K/V traversal

Date: 2026-09-09

## Completed

- Built and measured the exact M=1 compact-K/V diagnostic at selected counts
  129, 513, 2049, and 2051 using real production selected lists.
- Added exact BF16 selected-K/V gather and compact online-attention shaders,
  with reusable session scratch (8,400,896 bytes total).
- Validated direct vs compact and direct vs gather+compact with zero numerical
  error and no nonfinite outputs.
- Integrated the threshold-1024 hybrid, completed five-pair decode A/B at
  contexts 512, 2048, and 8192, and validated an identical deterministic
  trajectory at context 2048.
- Made the hybrid the normal decode selection. Rollback/debug:
  `DS4_QWEN_QSA_COMPACT_KV=0` (legacy experimental variable also disables it).
- `make vulkan -j2` passed after the default-selection change.

## Authority results

| context | control tok/s mean | candidate tok/s mean | incremental |
|---:|---:|---:|---:|
| 512 | 11.548 | 11.532 | -0.14% (direct-path control) |
| 2048 | 9.060 | 9.878 | +9.03% |
| 8192 | 9.386 | 9.798 | +4.39% |

Trajectory text at context 2048 is identical for both 8 and 32 generated
tokens. The 32-token continuation begins:
`iche a fronte l'una dell'altra, ne risultava una terza risposta trionfante`.

## Artifacts

- Handoff: `docs/handoffs/HANDOFF-2026-09-09-qwen-decode-qsa-kv-traversal.md`
- All campaign artifacts:
  `docs/handoffs/artifacts/qwen-decode-qsa-kv-20260909/`
- A/B logs and CSVs:
  `docs/handoffs/artifacts/qwen-decode-qsa-kv-20260909/ab/`
- ACO capture:
  `docs/handoffs/artifacts/qwen-decode-qsa-kv-20260909/aco/`

The 8192 dmesg diff has no GPU reset/fault/device-lost/ring/ENOMEM event. It
does contain an unrelated BTRFS checksum warning; investigate host storage
before treating future very-long authority runs as clean.

## Exactly next action

Move to the decode routed-MoE single-row hotspot (about 24.8 ms/token) after a
short production smoke/regression check. Keep QSA compact-K/V enabled by
default and do not reopen PIPE2, GQA2, score-LDS, approximate softmax, or FP16
accumulation.
