# HANDOFF — 2026-09-10 — QSA selected-K/V gather elimination (raw split-K)

Status: **promoted to production default**.  The M=1 QSA compact consumer now
reads the selected K/V rows directly from the raw packed-BF16 cache through
`selected[]`; the `batch_qsa_gather` dispatch is skipped whenever the split-K
consumer is active.  The change is bit-identical to the promoted
gather+split-K path, so the split-K numerical policy (max_abs <= 2.8e-07) is
unchanged.

- Predecessor: [HANDOFF-2026-09-10-qwen-qsa-splitk-campaign.md](HANDOFF-2026-09-10-qwen-qsa-splitk-campaign.md)
  (split-K consumer promoted).
- Backlog item: Item A of
  [HANDOFF-2026-09-10-qwen-next-session-backlog.md](HANDOFF-2026-09-10-qwen-next-session-backlog.md).
- Compact checkpoint:
  [SESSION_STATE-2026-09-10-qwen-gather-direct-promoted.md](SESSION_STATE-2026-09-10-qwen-gather-direct-promoted.md).

## 1. What changed

The gather copied each selected cache row pair into compact scratch
(`[selected_slot][KV head][head_dim]`, ~2.1 MB read + ~2.1 MB write at
ctx2048); the split-K stage-1 then read the same bytes again.  The new
stage-1 shader addresses each slot row in the raw cache:

```
raw_slot = selected[absolute_slot]
src      = (raw_slot * n_head_kv + kv_head) * WORDS_PER_ROW + word
```

The per-slot arithmetic, tile order and online-softmax order are identical
to `vk_qwen_attention_indexed_tiled_compact_splitk.comp`; only the tile
source changes, so the partials and the stage-2 merge output are
bit-identical to gather+split-K (witnessed below).

### Source

- `vulkan/shaders/vk_qwen_attention_indexed_tiled_raw_splitk.comp` (new;
  stage-1 partials from raw K/V through `selected[]`).
- `ds4_vulkan.c` / `ds4_gpu.h`:
  `ds4_gpu_qwen_attention_indexed_tiled_raw_splitk_tensor()` wrapper and
  pipeline registration.  The promoted compact wrapper and the reduce shader
  are untouched.
- `ds4.c`: `qwen_vulkan_qsa_splitk_raw_requested()` (enabled by default) and
  the production selector: when the raw path is active the
  `batch_qsa_gather` dispatch is skipped and stage-1 consumes `key_view` /
  `value_view` / `qsa_selected_gpu` directly.
- `Makefile`: new shader source, SPV header, SPV artifact and
  `vulkan-shaders` existence check.
- `tests/test_qwen_vk_microbench.c`: `bench_qsa_splitk()` now loads the four
  captured real selected lists (129/513/2049/2051), runs a fifth variant
  (raw split-K, no gather) and checks raw-vs-gather bit-exactness.

## 2. Microbench gate (real selected lists)

Command:

```
DS4_QWEN_QSA_SPLITK_BENCH_ONLY=1 DS4_QWEN_QSA_SPLITK_SPLITS=8 \
  ./tests/test_qwen_vk_microbench
```

`QSA_SPLITK_INPUT ... real_lists=yes cases=4`; the 2051 list reaches raw row
8192 (`raw_rows=8193`), i.e. the ctx8192 scattered-locality case.

| selected | gather+splitK p50 | raw p50 | direct speedup | raw vs gather |
|---:|---:|---:|---:|---:|
| 129 | 0.019557 ms | 0.014948 ms | 1.35× | bit-exact |
| 513 | 0.051618 ms | 0.033143 ms | **1.56×** | bit-exact |
| 2049 | 0.179221 ms | 0.105641 ms | **1.70×** | bit-exact |
| 2051 (raw_rows=8193) | 0.438633 ms | 0.370264 ms | **1.18×** | bit-exact |

- Backlog gate: >=1.25× at 2049 and >=1.10× at 513/2051 with real lists,
  direct p50 <= 0.13 ms at 2049.  **All pass.**
- `raw_mismatch=0/6144` in every case (`raw_exact_all=yes`).
- Split-K policy vs tiled: `worst_max_abs=2.384e-07` (limit 2.8e-07),
  `worst_rms=6.409e-08`, `f16_mismatch <= 6/6144`, zero non-finite.

## 3. In-graph profile (ctx2048, fixed token 54767, gen=8)

```
DS4_BENCH_FIXED_TOKEN_ID=54767 DS4_QWEN_GPU_PROFILE=1 DS4_QWEN_PROFILE=1 \
  DS4_QWEN_QSA_SPLITK_RAW=1 ./ds4-bench -m <Q2_K_XL> \
  --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 --ctx-max 2048 --gen-tokens 8
```

| marker | before (gather+splitK) | after (raw splitK) |
|---|---:|---:|
| `batch_qsa_gather` | 0.926 ms/token | **absent** |
| `batch_qsa_consumer` | 1.210–1.215 ms/token | 1.282–1.293 ms/token |
| `batch_qsa_attention` | 2.145–2.159 ms/token | 1.297–1.309 ms/token |

The consumer pays ~+0.075 ms/token for the scattered tile loads; net QSA
saving ~0.85 ms/token at ctx2048 (12 full-attention layers).

## 4. Fixed-token authority (ctx2048, 32 gen, 31 steady)

| run | gen_steady_tps | steady ms/token |
|---|---:|---:|
| control (gather+compact) | 13.40 | 74.63 |
| raw split-K (`SPLITK_RAW=1`) | **13.57** | **73.69** |

Delta: +0.17 tok/s (+1.3%), ~0.94 ms/token, consistent with the in-graph
budget.  `gen_first_ms` is noisier (88.6 vs 93.9 ms) and is not the
authority.

## 5. Promotion verification

```
default (no env) ctx2048:
  ds4: QSA split-K compact M=1 production path active (splits=8; ...)
  ds4: QSA split-K raw-cache M=1 production path active (selected-K/V
       gather skipped; set DS4_QWEN_QSA_SPLITK_RAW=0 to roll back)
  gen_steady_tps=13.54-13.55 (two runs, final binary)

DS4_QWEN_QSA_SPLITK_RAW=0 ctx2048:
  ds4: QSA split-K compact M=1 production path active (splits=8; ...)
  (no raw-cache line; gather restored)
  gen_steady_tps=13.42
```

Every Vulkan run was preceded by `scripts/vk-session-snapshot.sh`; no run
produced a GPUVM fault, ring timeout, reset or `VK_ERROR_DEVICE_LOST`.

## 6. Controls

| purpose | switch |
|---|---|
| rollback to gather+compact split-K | `DS4_QWEN_QSA_SPLITK_RAW=0` |
| compatibility alias | `DS4_QWEN_EXPERIMENTAL_QSA_SPLITK_RAW` |
| rollback to the bit-exact tiled consumer | `DS4_QWEN_QSA_SPLITK=0` |
| explicit split count | `DS4_QWEN_QSA_SPLITK=2..16` |
| older compact fallback | `DS4_QWEN_QSA_TILED_COMPACT=0` |

The raw path activates only when the compact split-K path activates
(24Q/2KV/256 BF16, `n_selected >= 32`, splits > 0); otherwise the selector
is unchanged.

## 7. Residual risk

- Long-context selected IDs are scattered over the raw cache.  The captured
  2051 list (ctx8192, raw_rows=8193) still wins 1.18× in the microbench and
  the in-graph ctx2048 run is green.  An optional ctx8192 fixed-token A/B
  was not run; the microbench list covers that locality but a trajectory
  spot-check remains cheap if anything looks off.
- The bit-exact raw-vs-gather witness is checked in the microbench; the
  fixed-token A/B and the profile run are the production witnesses.

## 8. Reproduce

```
# microbench (all four real cases)
DS4_QWEN_QSA_SPLITK_BENCH_ONLY=1 DS4_QWEN_QSA_SPLITK_SPLITS=8 \
  ./tests/test_qwen_vk_microbench

# raw fixed-token A/B
DS4_BENCH_FIXED_TOKEN_ID=54767 [DS4_QWEN_QSA_SPLITK_RAW=1] ./ds4-bench \
  -m <Q2_K_XL shard 1> --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 --ctx-max 2048 --gen-tokens 32

# profile (<=8 gen tokens: 65536 timestamp-pair pool)
DS4_BENCH_FIXED_TOKEN_ID=54767 DS4_QWEN_GPU_PROFILE=1 DS4_QWEN_PROFILE=1 \
  DS4_QWEN_QSA_SPLITK_RAW=1 ./ds4-bench ... --gen-tokens 8
```

## 9. Artifacts

`docs/handoffs/artifacts/qwen-qsa-gather-direct-20260910/`:
`splitk-raw-microbench-real.txt`, `ds4-fixed-ctx2048-{control,raw}.{csv,log}`,
`ds4-ctx2048-raw.{csv,log}` (in-graph profile),
`ds4-promotion-{default,rollback}-ctx2048.{csv,log}`,
`session-before-*.txt` (every run).

## 10. Continuation

Remaining backlog order (Items A and C closed):
1. **Item B** — HC norm/tail geometry (~2–3 ms/token);
2. **Item D** — GDN `ssm_out` Q6_K kernel (1.1–2.7 ms/token).

Item C (GDN conv wide geometry) is recorded in
[HANDOFF-2026-09-10-qwen-gdn-conv-wide.md](HANDOFF-2026-09-10-qwen-gdn-conv-wide.md).
See [HANDOFF-2026-09-10-qwen-next-session-backlog.md](HANDOFF-2026-09-10-qwen-next-session-backlog.md)
§§2 and 4–5 for files, gates and risks.
