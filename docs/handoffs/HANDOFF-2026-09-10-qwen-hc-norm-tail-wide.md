# HANDOFF — 2026-09-10 — HC norm/tail wide geometry

Status: **promoted to production default**.  The 2560-wide learned-weight
RMSNorm rows and the HC inject F32 matvec moved from a single 32-lane wave
per row to a 256-lane workgroup with a two-stage (subgroup + LDS) reduction.
The first stage probe showed the audit's reconstruct hypothesis was wrong:
the Q8_0 activation reconstructs cost ~1.6 µs/mixer; the real costs were the
RMSNorm (36.6 µs) and the inject (18.1 µs) geometries.

- Predecessor: [HANDOFF-2026-09-10-qwen-gdn-conv-wide.md](HANDOFF-2026-09-10-qwen-gdn-conv-wide.md)
  (Item C promoted).
- Backlog item: Item B of
  [HANDOFF-2026-09-10-qwen-next-session-backlog.md](HANDOFF-2026-09-10-qwen-next-session-backlog.md).
- Compact checkpoint:
  [SESSION_STATE-2026-09-10-qwen-hc-norm-tail-promoted.md](SESSION_STATE-2026-09-10-qwen-hc-norm-tail-promoted.md).

## 1. Stage budget measured first

`DS4_QWEN_HC_MIXER_BENCH_ONLY=1 ./tests/test_qwen_vk_microbench` replays the
resident M=1 HC mixer with one GPU timestamp pair per stage (n_embd=2560,
n_hc=4, hc_dim=10240, low_rank=320):

| stage | p50 µs/mixer |
|---|---:|
| rms (4×2560) | **36.55** |
| recon_norm (10240) | 1.64 |
| down Q8_0 (10240→320) | 32.66 |
| silu | 1.00 |
| recon_low (320) | 1.00 |
| up Q8_0 (320→10240) | 33.74 |
| reduce | 1.92 |
| inject F32 (4×10240) | **18.15** |
| whole mixer | 126.84 |

The two Q8_0 matvecs are ~105 GB/s and were left untouched; the
reconstructs are negligible.

## 2. What changed

- `vulkan/shaders/vk_rms_norm_wide.comp` (new): 256 lanes/row, per-lane
  strided sum, warp partials in LDS, warp-0 final reduce, then the same
  weight addressing as `vk_rms_norm.comp`.
- `vulkan/shaders/vk_matvec_f32_hc_inject.comp` (new): 256 lanes per
  (output row, token), vec4 tiles, same two-stage reduction.
- Both keep the narrow shaders' push-constant ABI and dispatch grid, so
  `rms_norm_common()` and `ds4_gpu_matmul_f32_tensor()` only swap the
  pipeline.
- Selection is shape-gated: wide RMSNorm only for
  `has_w && weight_per_row && n == 2560` (M=1 HC/PLE and grouped/batch HC/PLE
  rows); wide inject only for `in_dim=10240, out_dim=4, n_tok=1`.
- `Makefile`: new shader/header entries.

## 3. Island A/B (4 variants, same process)

| variant | rms p50 | inject p50 | whole p50 | speedup |
|---|---:|---:|---:|---:|
| 0 base | 36.55 µs | 18.15 µs | 0.12684 ms | 1.000× |
| 1 wide norm | **6.25 µs** | 18.20 µs | 0.09642 ms | 1.315× |
| 2 wide inject | 36.67 µs | **4.25 µs** | 0.11229 ms | 1.130× |
| 3 both | 6.29 µs | 4.25 µs | **0.08200 ms** | **1.547×** |

Gates: norm ≥1.5× → **5.85×**; tail (reduce+inject 20.1 → 6.2 µs) ≥1.3× →
**3.2×**; whole mixer ≥1.2× → **1.55×**; projected ≥2 ms/token → **4.3**.
`mixed_max_delta = 0`; `inject_max_delta = 2.18e-11` (last-ULP F32, the wide
reduction tree changes the sum order).

## 4. In-graph profile (ctx2048, fixed token 54767, gen=8)

| marker (97 mixers) | before | after |
|---|---:|---:|
| `batch_hc_norm` | 3.726–3.759 ms/token | **0.742–0.759 ms/token (~4.9×)** |
| `batch_hc_tail` | 1.639–1.674 ms/token | **0.355–0.364 ms/token (~4.6×)** |

## 5. Correctness

- `DS4_VK_QWEN_HC_ONLY=1 ./tests/test_vulkan_parity`: **15 checks,
  0 failures** with the wide envs and again with the promoted default.
- `DS4_QWEN_HC_WIDE_NORM=1 ./tests/test_qwen4exp_vulkan_ple`: green
  (0 fail/error/mismatch lines), covering the other 2560-wide RMS user.
- Fixed-token ctx2048 (32 gen, 31 steady): control 13.78 tok/s → wide
  **14.64 tok/s** (+6.2%, ~4.3 ms/token); generated trajectories identical;
  prefill 23.78 → 23.80 tps.

## 6. Promotion verification

```
default (no env):
  ds4: HC wide RMSNorm production path active (256-lane rows; ...)
  ds4: HC wide inject production path active (256-lane rows; ...)
  prefill_tps=23.79 gen_steady_tps=14.65

DS4_QWEN_HC_WIDE_NORM=0 DS4_QWEN_HC_WIDE_INJECT=0:
  (no wide lines; narrow pipelines)
  prefill_tps=23.76 gen_steady_tps=13.77
```

Every Vulkan run was preceded by `scripts/vk-session-snapshot.sh`; no run
produced a GPUVM fault, ring timeout, reset or `VK_ERROR_DEVICE_LOST`.

## 7. Controls

| purpose | switch |
|---|---|
| rollback of the wide RMSNorm | `DS4_QWEN_HC_WIDE_NORM=0` |
| rollback of the wide inject | `DS4_QWEN_HC_WIDE_INJECT=0` |

## 8. Numerics note

This is a documented last-ULP deviation from the previous narrow reduction
trees: the observed inject delta is 2.18e-11 and the RMS change did not move
the mixer `mixed` output on the island fixture.  HC/PLE parity and the
fixed-token trajectory are the accepted witnesses; if a future campaign
needs bit-exact HC, the two env switches restore the narrow pipelines.

## 9. Reproduce

```
# stage budget and 4-variant A/B
DS4_QWEN_HC_MIXER_BENCH_ONLY=1 ./tests/test_qwen_vk_microbench

# HC parity (wide default)
DS4_VK_QWEN_HC_ONLY=1 ./tests/test_vulkan_parity

# PLE reference (wide norm)
DS4_QWEN_HC_WIDE_NORM=1 ./tests/test_qwen4exp_vulkan_ple

# fixed-token A/B
DS4_BENCH_FIXED_TOKEN_ID=54767 [DS4_QWEN_HC_WIDE_NORM=1 DS4_QWEN_HC_WIDE_INJECT=1] \
  ./ds4-bench -m <Q2_K_XL shard 1> --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 --ctx-max 2048 --gen-tokens 32 --show-output
```

## 10. Artifacts

`docs/handoffs/artifacts/qwen-hc-norm-tail-20260910/`:
`hc-mixer-stage-budget.txt`, `hc-wide-variants.txt`,
`ds4-ctx2048-hc-wide.{csv,log}`,
`ds4-fixed-ctx2048-hc-{control,wide}.{csv,log}`,
`parity-hc-wide.log`, `parity-hc-default.log`, `ple-wide.log`,
`ds4-promotion-{default,rollback}-ctx2048.{csv,log}`,
`session-before-*.txt`, `dmesg-after-all-runs.txt`, `README.md`.

## 11. Continuation

Remaining backlog order (Items A, B and C closed):
1. **Item D** — GDN `ssm_out` Q6_K kernel (1.1–2.7 ms/token).

See [HANDOFF-2026-09-10-qwen-next-session-backlog.md](HANDOFF-2026-09-10-qwen-next-session-backlog.md)
§4 for files, gates and risks.
