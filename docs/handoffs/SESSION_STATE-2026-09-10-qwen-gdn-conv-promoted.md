# Session checkpoint — GDN conv wide geometry promoted; Item C closed

Date: 2026-09-10
Workspace: `/home/terminator/ds4`

## Campaign state

Item C of the next-session backlog (GDN causal convolution geometry) is
**promoted to the production default** and verified.  The detailed record is
`docs/handoffs/HANDOFF-2026-09-10-qwen-gdn-conv-wide.md`; the remaining items
(B, D) stay in `docs/handoffs/HANDOFF-2026-09-10-qwen-next-session-backlog.md`.

Promoted path: `vk_gdn_conv_decode_wide.comp` (one lane per channel in a
128-lane workgroup) replaces the one-single-lane-workgroup-per-channel
geometry for decode, planar prefill and PLE conv.  Output and committed
history are bit-identical to the old geometry.

Fixed-token ctx2048 (token 54767, 32 generated, 31 steady):

- control (base geometry): 13.51 tok/s / 74.02 ms per steady token,
  prefill 23.02 tps;
- wide: **13.78 tok/s / 72.57 ms** (+2.0%, ~1.45 ms/token), prefill 23.77;
- promoted default verification: 13.80 tok/s / prefill 23.66;
  rollback (`GDN_CONV_WIDE=0`): 13.53 tok/s / prefill 23.37.

In-graph (ctx2048): `batch_gdn_m1_conv` 1.525–1.529 → 0.162–0.169 ms/token
(~9.3×); planar `batch_gdn_conv` 89.9 → 5.36 (cumulative over prefill).

## Source changes already present

- New `vulkan/shaders/vk_gdn_conv_decode_wide.comp`
  (retains `vk_gdn_conv_decode.comp` as the rollback pipeline).
- `ds4_vulkan.c`: `ds4_vk_qwen_gdn_conv_wide_requested()` (default enabled)
  and pipeline/grid selection in `ds4_gpu_qwen_gdn_conv_tensor_common()`.
- `Makefile`: shader source/header/SPV lists + `vulkan-shaders` check.
- `tests/test_qwen_vk_microbench.c`: `bench_gdn_conv_geometry()` island
  (`DS4_QWEN_GDN_CONV_BENCH_ONLY=1`) with timestamped A/B and byte-exact
  output/history witness.

## Controls

| purpose | switch |
|---|---|
| rollback to the per-channel geometry | `DS4_QWEN_GDN_CONV_WIDE=0` |

## Gate evidence

- Island: decode 10240 10.25×, PLE 2560 4.93×, planar t8 15.58×;
  `out_mismatch=0` and `hist_mismatch=0` in all three shapes.
- Parity `DS4_VK_QWEN_GDN_CONV_ONLY=1`: 26 checks / 0 failures with and
  without `DS4_QWEN_GDN_CONV_WIDE=1`.
- Fixed-token A/B + promotion proof + rollback proof: rc=0, zero GPU faults;
  every run preceded by `scripts/vk-session-snapshot.sh`.

## Build checks

- `make vulkan -j8`: rc=0.
- `make tests/test_qwen_vk_microbench -j8`: rc=0.
- `make tests/test_vulkan_parity -j8`: rc=0.

## Artifacts

`docs/handoffs/artifacts/qwen-gdn-conv-wide-20260910/`:
`gdn-conv-geometry.txt`, `ds4-ctx2048-wide-conv.{csv,log}`,
`ds4-fixed-ctx2048-conv-{control,wide}.{csv,log}`,
`parity-conv-{base,wide}.log`,
`ds4-promotion-{default,rollback}-ctx2048.{csv,log}`,
`session-before-*.txt`, `dmesg-after-all-runs.txt`, `README.md`.

## Resume checklist

1. Read `HANDOFF-2026-09-10-qwen-next-session-backlog.md` (Items A and C are
   closed; start at **Item B: HC norm/tail geometry**, then D).
2. Use the mandatory pre-run session snapshot
   (`scripts/vk-session-snapshot.sh`) and keep fixed-token A/B + correctness
   as promotion gates (one model process at a time).
3. Do not reopen QSA split-K/raw, GDN conv, GDN QKV/control/recurrence, or
   prefill selectors.
