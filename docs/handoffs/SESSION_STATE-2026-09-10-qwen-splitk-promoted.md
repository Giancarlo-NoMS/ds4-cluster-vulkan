# Session checkpoint — Qwen M=1 QSA split-K promoted; next backlog staged

Date: 2026-09-10
Workspace: `/home/terminator/ds4`

## Campaign state

The QSA M=1 split-K compact consumer is **promoted to the production
default** and verified.  The detailed record is
`docs/handoffs/HANDOFF-2026-09-10-qwen-qsa-splitk-campaign.md`; the follow-up
work is specified in
`docs/handoffs/HANDOFF-2026-09-10-qwen-next-session-backlog.md`.

New decode authority at ctx2048 (fixed token 54767, 32 generated, 31 steady):
**13.33 tok/s / 75.02 ms/token** (pre-promotion control 12.59 tok/s /
79.43 ms).  Producer: `batch_qsa_consumer` 5.664 → 1.210 ms/token; the
gather (`batch_qsa_gather`) is now 0.920 ms.

## Source changes already present

- `vulkan/shaders/vk_qwen_attention_indexed_tiled_compact_splitk.comp` and
  `..._splitk_reduce.comp`: stage-1 partials + stage-2 merge.
- `ds4_vulkan.c` / `ds4_gpu.h`: split-K dispatch wrappers and pipeline
  registration.
- `ds4.c`: `qwen_vulkan_qsa_splitk_splits()` default-enabled (8 splits) in
  the compact branch; session scratch `qsa_split_o_gpu`/`qsa_split_ml_gpu`
  (≤16 splits); `QWEN_QSA_SPLITK_MAX`.
- `Makefile`: new shader sources/headers/SPVs plus the previously missing
  `tiled_compact` entries.
- `tests/test_qwen_vk_microbench.c`: `bench_qsa_splitk()` with timestamped
  baseline/split-K A/B and post-F16-round correctness.
- `docs/AGENT.md`: the documented numerical-equivalence exception and its
  rollback.

## Controls

| purpose | switch |
|---|---|
| rollback to the bit-exact tiled consumer | `DS4_QWEN_QSA_SPLITK=0` |
| explicit split count | `DS4_QWEN_QSA_SPLITK=2..16` |
| compatibility alias | `DS4_QWEN_EXPERIMENTAL_QSA_SPLITK` |
| older compact fallback | `DS4_QWEN_QSA_TILED_COMPACT=0` |

## Build checks

- `make vulkan -j8`: rc=0.
- `make tests/test_qwen_vk_microbench -j8`: rc=0.
- Promotion proof (default, no env) and rollback proof
  (`DS4_QWEN_QSA_SPLITK=0`) both rc=0 with the expected selector lines and
  13.33 / 12.40 tok/s at ctx2048.

## Promotion evidence

- Microbench 2049 selected: tiled 0.4616 ms → split-K 0.0968 ms (4.77×);
  gather+split-K 0.1742 vs gather+tiled 0.5409 (3.11×).
- Numerical policy: max_abs ≤ 2.8e-07, RMS ≤ 6.9e-08, ≤ 4/6144 attention
  values per layer differ by one F16 ULP after the production round, zero
  non-finite.
- Trajectory matrix (2 prompts × 128/512/2048/8192 × 32 tokens): 6/8
  byte-identical; story/ctx512 and security/ctx8192 are deterministic argmax
  tie-breaks.
- Prefill unchanged; no GPUVM fault, ring timeout, reset or
  `VK_ERROR_DEVICE_LOST` in any run.

## Artifacts

`docs/handoffs/artifacts/qwen-qsa-consumer-differential-20260910/`:
`splitk-microbench*.txt`, `matrix-{story,security}-{baseline,splitk}.*`,
`ds4-fixed-ctx2048-{baseline-matched,splitk}.csv`,
`ds4-promotion-{default,rollback}-ctx2048.*`, `traj-*`, `session-before-*.txt`.

## Resume checklist

1. Read `HANDOFF-2026-09-10-qwen-next-session-backlog.md`.
2. Start with **Item A: QSA selected-K/V gather elimination** (~0.9 ms,
   no numerics change), using `bench_qsa_splitk` with direct variants and the
   real selected lists.
3. Then **Item C: GDN conv geometry** (~1.2 ms, expected bit-exact), then
   **Item B: HC norm/tail** (~2–3 ms), then **Item D: Q6 `ssm_out`**
   (1.1–2.7 ms).
4. Use the mandatory pre-run session snapshot (`scripts/vk-session-snapshot.sh`)
   and keep fixed-token A/B + correctness as promotion gates.
5. Do not reopen QSA projection/indexer/selector/out, the split-K policy, GDN
   QKV/control/recurrence, or prefill selectors.
