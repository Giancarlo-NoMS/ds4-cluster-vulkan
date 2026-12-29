# Session state — Qwen M=1 routed-MoE skinny-GEMV

Date: 2026-09-09

- Campaign handoff: `HANDOFF-2026-09-09-qwen-decode-moe-skinny-gemv.md`.
- Prefill is frozen; QSA compact-K/V remains production default.
- Clean post-QSA decode authority: 10.38 / 11.50 / 8.82 / 9.32 tok/s at
  contexts 128 / 512 / 2048 / 8192.
- M1 routed-MoE outer leaf: approximately 24.75 ms/token.
- IQ2 rows4 packed is 0.087206 ms p50 for ten M_e=1 slots; rows2 is 41.351729
  ms and rows1 is 0.149805 ms. Exact output parity, no integration.
- IQ4 rows4 packed is 0.179742 ms p50; rows2 is 0.451257 ms and rows1 is
  0.705621 ms. Exact output parity, no integration.
- Initial IQ4 rows2 probe faulted due diagnostic indexing/null-base bugs; fixed
  rerun completed rc=0 with no GPU fault delta. Faulted run is invalid evidence
  and preserved under `artifacts/qwen-decode-moe-skinny-gemv-20260909/`.
- Current production selectors were not changed. No decode A/B or prefill A/B
  was justified after the hard microbench stop.
- `make vulkan -j2` completed successfully (warnings only).
- Exactly one next recommendation: benchmark a persistent M1 routed-expert
  scheduler that reduces rowlist/input-preparation/launch barriers while
  retaining rows4 arithmetic.
