# Session checkpoint — QSA gather eliminated (raw split-K promoted); Item A closed

Date: 2026-09-10
Workspace: `/home/terminator/ds4`

## Campaign state

Item A of the next-session backlog (QSA selected-K/V gather elimination) is
**promoted to the production default** and verified.  The detailed record is
`docs/handoffs/HANDOFF-2026-09-10-qwen-qsa-gather-direct.md`; the remaining
items (C, B, D) stay in
`docs/handoffs/HANDOFF-2026-09-10-qwen-next-session-backlog.md`.

Promoted path: split-K stage-1 reads the raw packed-BF16 cache through
`selected[]`; `batch_qsa_gather` is skipped.  Partial outputs are
bit-identical to the promoted gather+compact path, so the split-K numerical
policy is unchanged.

Fixed-token ctx2048 (token 54767, 32 generated, 31 steady):

- control (gather+compact): 13.40 tok/s / 74.63 ms per steady token;
- raw split-K: **13.57 tok/s / 73.69 ms** (+1.3%, ~0.94 ms/token);
- promoted default verification: 13.54–13.55 tok/s; rollback (`SPLITK_RAW=0`):
  13.42 tok/s.

In-graph profile: `batch_qsa_gather` absent; `batch_qsa_attention`
2.15 → 1.30 ms/token; `batch_qsa_consumer` 1.21 → 1.29 ms/token (net
~0.85 ms/token saved).

## Source changes already present

- New `vulkan/shaders/vk_qwen_attention_indexed_tiled_raw_splitk.comp`.
- `ds4_vulkan.c` / `ds4_gpu.h`: raw stage-1 wrapper + pipeline registration.
- `ds4.c`: `qwen_vulkan_qsa_splitk_raw_requested()`, default enabled; the
  production selector skips the gather and dispatches raw stage-1.
- `Makefile`: shader source/header/SPV lists + `vulkan-shaders` check.
- `tests/test_qwen_vk_microbench.c`: `bench_qsa_splitk()` with 4 real
  selected lists (129/513/2049/2051), 5th raw variant, bit-exact
  raw-vs-gather witness.

## Controls

| purpose | switch |
|---|---|
| rollback to gather+compact split-K | `DS4_QWEN_QSA_SPLITK_RAW=0` |
| compatibility alias | `DS4_QWEN_EXPERIMENTAL_QSA_SPLITK_RAW` |
| rollback to the bit-exact tiled consumer | `DS4_QWEN_QSA_SPLITK=0` |
| explicit split count | `DS4_QWEN_QSA_SPLITK=2..16` |
| older compact fallback | `DS4_QWEN_QSA_TILED_COMPACT=0` |

## Gate evidence

- Microbench with real lists: 2049 raw p50 0.1056 ms vs gather+splitK
  0.1792 ms (**1.70×**, gate >=1.25× and <=0.13 ms); 513 1.56×; 2051
  (ctx8192 locality, raw_rows=8193) 1.18× (gate >=1.10×).
- `raw_mismatch=0/6144` on every case; `worst_max_abs=2.384e-07`
  (limit 2.8e-07); `worst_rms=6.409e-08`; zero non-finite.
- No GPUVM fault, ring timeout, reset or `VK_ERROR_DEVICE_LOST` in any run;
  every run preceded by `scripts/vk-session-snapshot.sh`.

## Build checks

- `make vulkan -j8`: rc=0.
- `make tests/test_qwen_vk_microbench -j8`: rc=0.

## Artifacts

`docs/handoffs/artifacts/qwen-qsa-gather-direct-20260910/`:
`splitk-raw-microbench-real.txt`, `ds4-fixed-ctx2048-{control,raw}.{csv,log}`,
`ds4-ctx2048-raw.{csv,log}`,
`ds4-promotion-{default,rollback}-ctx2048.{csv,log}`,
`session-before-*.txt`, `README.md`.

## Resume checklist

1. Read `HANDOFF-2026-09-10-qwen-next-session-backlog.md` (Item A is closed;
   start at **Item C: GDN conv geometry**, then B, then D).
2. Use the mandatory pre-run session snapshot
   (`scripts/vk-session-snapshot.sh`) and keep fixed-token A/B + correctness
   as promotion gates (one model process at a time).
3. Do not reopen QSA projection/indexer/selector/out, the split-K/raw policy,
   GDN QKV/control/recurrence, or prefill selectors.
