# HANDOFF — 2026-09-12 — Qwen router F32 token-tiled GEMM (backlog #1)

Status: **promoted to production default**.  The router projection was the
cheapest remaining dense target of
[AUDIT-2026-09-12-qwen-prefill-vs-llama.md](../audits/AUDIT-2026-09-12-qwen-prefill-vs-llama.md)
(83,5 ms/chunk, 12,6× behind llama.cpp at the same M=128).  The token-tiled
F32 GEMM keeps the exact rows4 arithmetic and cuts the stage to
23,9 ms/chunk (3,5×), saving **~59,6 ms/chunk**.

## 1. What changed

One new shader:

- `vulkan/shaders/vk_matvec_f32_toktile.comp`

It preserves the production rows4 arithmetic exactly:

- same per-lane K mapping (lane `l` accumulates `base + 4*l .. base + 4*l + 3`
  with `base` increasing in steps of 128) and the same `vec4` dot;
- same `subgroupAdd(32)` reduction tree per output element;
- same scalar tail (`main_end + lane`, step 32) and output layout.

Three specialization constants change only the work decomposition:

| constant | id | meaning | production |
|---|---:|---|---|
| `TM` | 0 | tokens per workgroup | 8 (<256 tokens), 16 (≥256) |
| `R` | 1 | output rows per subgroup | 4 |
| `LDS_X` | 2 | stage the activation tile in LDS | 1 |

Grid: `(ceil(out_dim/(4*R)), ceil(n_tok/TM))`.  For the router shape
(`in_dim=2560, out_dim=512`) at M=128, one workgroup covers 16 rows × 8
tokens: each weight `vec4` is loaded once for 8 tokens (weight DRAM traffic
128/8 = 16 reads of the 5,12 MiB matrix instead of 32) and each activation
`vec4` once for 4 rows, with the tile shared by the four subgroups through
LDS (the rows4 path re-read every activation from global once per row).

Wiring:

- `ds4_vulkan.c`: `qwen_f32_toktile_pipeline(tm, r, lds_x)` (spec-constant
  pipeline, cache-safe) and the dispatch branch in
  `ds4_gpu_matmul_f32_rows4_tensor`, prefill-only (`n_tok >= 16`); the router
  executor call site is unchanged.
- `ds4.c`: allowlist entries for the tuning knobs.
- `Makefile`: SRCS/HEADERS entries; microbench dependency.
- `ds4_gpu.h`: the `ds4_gpu_matmul_f32_rows4_tensor` contract comment now
  documents the token-tiled specialization.

## 2. Island (`[2560 → 512]`, `DS4_QWEN_ROUTER_F32_TOKTILE_BENCH_ONLY=1`)

Baseline: production `vk_matvec_f32_rows4` (1 row-workgroup × 4 token
subgroups).  Candidate: `vk_matvec_f32_toktile`.  The fixture uses small
integers, so the exact sum is order-independent: `max_diff = 0`,
`base_err = tile_err = 0` at every tested geometry and M=16..512.

p50 ms (GPU) and speedup vs rows4:

| M | rows4 | (R=4,TM=8,LDS) | (R=4,TM=16,LDS) | (R=8,TM=8,LDS) |
|---:|---:|---:|---:|---:|
| 16 | 0,2214 | 0,1088 (**2,03×**) | 0,1203 (1,84×) | 0,0906 (2,44×) |
| 32 | 0,4388 | 0,1573 (**2,79×**) | 0,1670 (2,63×) | 0,1829 (2,40×) |
| 64 | 0,8500 | 0,2421 (**3,51×**) | 0,3091 (2,75×) | 0,2955 (2,88×) |
| 128 | 1,7166 | 0,5121 (**3,35×**) | 0,5874 (2,92×) | 0,5282 (3,25×) |
| 256 | 3,4138 | 1,2141 (2,81×) | 1,1353 (3,01×) | 1,0530 (**3,24×**) |
| 512 | 6,8351 | 2,6774 (2,55×) | 2,1914 (**3,12×**) | 2,5382 (2,69×) |

The `(R,TM)` sweep also measured the no-LDS variants and the rejected
geometries: R=1/TM=32 alone reaches only 175 GMAC/s (activation reads
4× duplicated, L2-bound) and `(4,32)`/`(8,16)` (128 accumulators) collapse
to ~45 GMAC/s from register pressure/spills.  `(4,8,LDS)` is the M=128
sweet spot (327 GMAC/s); `(4,16,LDS)` takes over from 256 tokens.

ISA of the production `(4,8,LDS=1)` pipeline (RADV/ACO, dump in the
artifacts): VGPRs=64, spills=0, LDS=4096 B/workgroup, 16 subgroups/SIMD.

## 3. In-graph profile (story ctx2048, fixed token 54767, gen 8)

Median GPU ms per 128-token chunk, `DS4_QWEN_GPU_PROFILE=1`:

| stage | before | after | delta |
|---|---:|---:|---:|
| `batch_moe_router_projection` (F32) | 83,453 | **23,874** | **−59,579** |
| `batch_moe_router` (whole stage) | 85,738 | **26,159** | −59,579 |
| `batch_moe` (parent) | 1622,909 | 1563,670 | −59,238 |

Every other stage is unchanged within noise (all deltas ≤ 0,8 ms), and
`batch_moe_router_select` stays at 2,28 ms.

## 4. Authority A/B (story ctx2048, 32 gen, 31 steady)

| configuration | prefill t/s | gen steady t/s |
|---|---:|---:|
| rows4 rollback (`DS4_QWEN_EXPERIMENTAL_ROUTER_F32_TOKTILE=0`) | 37,24 | 15,56 |
| **token-tiled default (no env)** | **37,86** (+1,67%) | 15,55 |
| token-tiled default, confirmation rep | 37,89 | 15,54 |

Session-start authority with the three promoted defaults was 37,38 t/s;
the new default is 37,86 (+1,28% on top).  Decode M=1 is untouched (the
path is gated at `n_tok >= 16`).

## 5. Correctness witnesses

- **Island bit-exactness**: `max_diff=0` vs rows4 and `base_err=tile_err=0`
  vs the exact integer reference for every M=16..512 and every
  `(R,TM,LDS)` combination (48 geometry points).
- **Trajectory matrix** (story/security × 128/512/2048/8192, 32 greedy
  tokens, `--show-output`): decoded text **byte-identical** to
  `matrix-{story,security}-iq4r16b.log` (the promoted triple-default
  baseline).  Incremental prefill t/s, before → after:
  story 22,15→22,81 / 30,28→30,40 / 42,14→**42,98** / 42,09→**43,00**;
  security 22,56→22,92 / 29,76→29,83 / 39,51→**40,15** / 41,36→**42,26**.
- **Smoke ctx128**: text identical and the production-path message present.
- **Large batch**: `FULLCHUNK=1 CHUNK=1024` at ctx4096 (TM=16 selector)
  runs at 40,90 t/s with `batch_moe_router_projection` 170,8 ms per
  1024-token chunk (43 calls in the printed window), no fault.
- Zero `amdgpu` fault/reset/timeout and GPUVM counter during the campaign.

## 6. Controls

| purpose | switch |
|---|---|
| roll back to the rows4 baseline | `DS4_QWEN_EXPERIMENTAL_ROUTER_F32_TOKTILE=0` |
| tokens per workgroup | `DS4_QWEN_ROUTER_F32_TM` (default 8, 16 from 256 tokens) |
| rows per subgroup | `DS4_QWEN_ROUTER_F32_R` (default 4) |
| LDS activation tile | `DS4_QWEN_ROUTER_F32_LDS` (default 1) |
| roll back to the scalar one-row path | `DS4_QWEN_EXPERIMENTAL_ROUTER_F32_BATCH=0` |

## 7. Reproduce

```bash
# island sweep (R/TM/LDS), fast (seconds)
DS4_QWEN_ROUTER_F32_TOKTILE_BENCH_ONLY=1 ./tests/test_qwen_vk_microbench
DS4_QWEN_ROUTER_F32_TOKTILE_BENCH_ONLY=1 \
  DS4_QWEN_ROUTER_F32_R=4 DS4_QWEN_ROUTER_F32_TM=8 \
  DS4_QWEN_ROUTER_F32_LDS=1 ./tests/test_qwen_vk_microbench

# authority A/B
DS4_BENCH_FIXED_TOKEN_ID=54767 ./ds4-bench -m <shard1> \
  --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 --ctx-max 2048 --gen-tokens 32 --csv <file>.csv
DS4_QWEN_EXPERIMENTAL_ROUTER_F32_TOKTILE=0 ...   # rows4 control

# trajectory matrix
DS4_BENCH_FIXED_TOKEN_ID=54767 ./ds4-bench -m <shard1> \
  --prompt-file tests/long_context_<story|security>_prompt.txt \
  --ctx-start 128 --ctx-max 8192 --step-mul 4 --gen-tokens 32 --show-output
```

## 8. Artifacts

`docs/audits/artifacts/qwen-router-f32-20260912/` (README indexes):

- `island-router-f32-{sweep,rtm-sweep,rtmlds-sweep}.log` — the three island
  campaigns (R=1 TM sweep; R/TM; final R/TM/LDS with the production
  geometries).
- `island-router-f32-production.log` — the frozen production geometry
  `(4,8,LDS=1)` re-measured (0,5169 ms / 324,6 GMAC/s at M=128, 3,31×,
  `max_diff=0`).
- `isa-toktile-r4-tm8-lds1.{stats,Assembly}.txt` — ACO stats/ISA of the
  production pipeline (VGPRs=64, no spills, LDS=4096 B).
- `baseline-profile.log`, `routertoktile-profile.log` — in-graph stage
  profiles (before/after).
- `routertoktile-ctx2048.{csv,log}`, `routerrows4-ctx2048.{csv,log}` —
  authority A/B (`routertoktile-ctx2048-rep2` is the confirmation rep:
  37,89 t/s / 15,54).
- `matrix-{story,security}-routertoktile.log` — trajectory matrix.
- `smoke-routertoktile-ctx128.log`, `fc1024-routertoktile-profile.log` —
  smoke + large-batch witness.

## 9. Follow-ups

Backlog after this promotion (from
[SESSION_STATE-2026-09-12-qwen-prefill.md](SESSION_STATE-2026-09-12-qwen-prefill.md)):

1. **HC** (~249 ms/chunk, attn+ffn) — llama ~146 ms at the same M; measure
   the Q8_0 [10240↔320] pair before choosing a geometry.
2. **MoE gate/up IQ2** (775 ms) — the three tested geometries did not win;
   the real path is batch 512–1024, which is host-bound and blocked by the
   P1 continuation fault.
3. The remaining dense candidates are small now; the router is 0,85% of the
   chunk.  QSA k/v projections (~57 ms each) and the shared path are next.
