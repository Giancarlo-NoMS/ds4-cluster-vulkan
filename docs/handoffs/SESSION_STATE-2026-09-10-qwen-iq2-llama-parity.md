# Session state — Qwen M=1 IQ2 llama.cpp parity

Date: 2026-09-10

## Completed

- Reconstructed local llama.cpp `matmul_id_subgroup_iq2_xs_f32_f16acc_aligned_m`.
- Confirmed one expert per `WorkGroupID.z`; no ten-expert cross-workgroup tile.
- Captured llama Wave64/f16acc/WMMA ACO and ds4 rows4 ACO.
- Built one benchmark-only Wave64/LDS/INT8-WMMA ds4 candidate.
- Exact-shape `K=2560, N=640, ten experts`, 5 warmups + 51 samples:
  - ds4 rows4: 0.087446 ms p50 / 0.088248 p95
  - candidate: 0.595011 ms p50 / 0.597736 p95
  - candidate/control: 0.1470x; finite, exact witness on final regenerated SPIR-V.
- `make tests/test_qwen_vk_microbench -j2`: rc=0.
- `make vulkan -j2`: rc=0.
- Before/after dmesg snapshots show no new GPU fault/reset/timeout.
- No production selector or prefill path changed.

## Decision

IQ2 parity candidate is **NO-GO**. Do not tune rows geometry, add another
WMMA variant, or integrate this shader. QSA tiled compact remains the M=1
default.

## Required handoff

`docs/handoffs/HANDOFF-2026-09-10-qwen-iq2-llama-kernel-parity.md`

Raw logs and ACO are under:

`docs/handoffs/artifacts/qwen-iq2-llama-parity-20260910/`

## Exactly one next recommendation

Begin a separate **routed IQ4_NL M=1 llama.cpp execution-engine parity
diagnostic**, after a fresh unperturbed same-contract measurement. Keep IQ2,
QSA, GDN, HC, prefill, TP/RDMA, MTP and DSpark frozen.
