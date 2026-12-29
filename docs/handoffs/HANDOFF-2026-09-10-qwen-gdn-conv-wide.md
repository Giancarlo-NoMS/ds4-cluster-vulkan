# HANDOFF — 2026-09-10 — GDN causal convolution wide geometry

Status: **promoted to production default**.  `vk_gdn_conv_decode.comp`
declared `local_size_x = 1` and was dispatched as one single-lane workgroup
per channel (10 240 workgroups for the SSM conv); the new
`vk_gdn_conv_decode_wide.comp` puts one lane per channel inside a 128-lane
workgroup (`ceil(channels/128)` workgroups).  Channel work is independent
and there are no barriers, so the output and the committed history are
bit-identical to the per-channel geometry.

- Predecessor: [HANDOFF-2026-09-10-qwen-qsa-gather-direct.md](HANDOFF-2026-09-10-qwen-qsa-gather-direct.md)
  (Item A promoted).
- Backlog item: Item C of
  [HANDOFF-2026-09-10-qwen-next-session-backlog.md](HANDOFF-2026-09-10-qwen-next-session-backlog.md).
- Compact checkpoint:
  [SESSION_STATE-2026-09-10-qwen-gdn-conv-promoted.md](SESSION_STATE-2026-09-10-qwen-gdn-conv-promoted.md).

## 1. What changed

Same arithmetic, tap order, `silu` and history commit order as
`vk_gdn_conv_decode.comp`; only the invocation mapping changed:

```
channel = gl_WorkGroupID.x * 128 + gl_LocalInvocationID.x   (guard >= channels)
grid    = ceil(channels / 128)
```

The same shader serves the M=1 decode path (`qk_channels == 0`), the
planar/batch prefill path (`qk_channels != 0`) and the PLE conv, so all three
benefit; the per-channel destination plane addressing is untouched.

### Source

- `vulkan/shaders/vk_gdn_conv_decode_wide.comp` (new).
- `ds4_vulkan.c`: `ds4_vk_qwen_gdn_conv_wide_requested()` (enabled by
  default) and `ds4_gpu_qwen_gdn_conv_tensor_common()` selecting the
  pipeline and grid; the legacy shader remains the rollback path.
- `Makefile`: source, SPV header, SPV artifact and `vulkan-shaders` check.
- `tests/test_qwen_vk_microbench.c`: new `bench_gdn_conv_geometry()` island
  (`DS4_QWEN_GDN_CONV_BENCH_ONLY=1`) with interleaved timestamped A/B and a
  byte-exact output/history witness.

## 2. Island gate (exact shapes, GPU timestamps)

```
DS4_QWEN_GDN_CONV_BENCH_ONLY=1 ./tests/test_qwen_vk_microbench
```

| shape | base p50 | wide p50 | speedup | bit-exact |
|---|---:|---:|---:|---:|
| decode 10240ch, 1 tok | 0.042721 ms | 0.004168 ms | **10.25×** | out 0/10240, hist 0/30720 |
| decode 2560ch (PLE) | 0.011662 ms | 0.002364 ms | **4.93×** | out 0/2560, hist 0/7680 |
| planar 10240ch, 8 tok | 0.169843 ms | 0.010901 ms | **15.58×** | out 0/81920, hist 0/30720 |

`max_delta = 0` for output and history in every shape (byte comparisons).
The base p95 (0.0629 ms for decode 10240) versus wide p95 (0.0125 ms) shows
the workgroup launch overhead that the wide geometry removes.

## 3. In-graph profile (ctx2048, fixed token 54767, gen=8)

```
DS4_BENCH_FIXED_TOKEN_ID=54767 DS4_QWEN_GPU_PROFILE=1 DS4_QWEN_PROFILE=1 \
  DS4_QWEN_GDN_CONV_WIDE=1 ./ds4-bench -m <Q2_K_XL> \
  --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 --ctx-max 2048 --gen-tokens 8
```

| marker (36 calls) | base | wide |
|---|---:|---:|
| `batch_gdn_m1_conv` (decode) | 1.525–1.529 ms/token | **0.162–0.169 ms/token (~9.3×)** |
| `batch_gdn_conv` (planar/batch, cumulative over prefill) | 89.86–89.97 | 5.355–5.394 |

The decode delta alone is ~1.36 ms/token; the planar prefill conv also drops
~16.8×.

## 4. Correctness and prefill

- `DS4_VK_QWEN_GDN_CONV_ONLY=1 ./tests/test_vulkan_parity`:
  **26 checks, 0 failures** with the base geometry and with
  `DS4_QWEN_GDN_CONV_WIDE=1`.
- Fixed-token ctx2048 (32 gen, 31 steady), same session:

| run | prefill tps | gen_steady tps | steady ms/token |
|---|---:|---:|---:|
| control (base geometry) | 23.02 | 13.51 | 74.02 |
| wide (`GDN_CONV_WIDE=1`) | **23.77** | **13.78** | **72.57** |

Delta: +0.27 tok/s (+2.0%), ~1.45 ms/token; prefill +3.3%, no regression.

## 5. Promotion verification

```
default (no env) ctx2048:
  ds4: GDN conv wide production path active (one lane per channel in
       128-lane workgroups; set DS4_QWEN_GDN_CONV_WIDE=0 to roll back)
  prefill_tps=23.66 gen_steady_tps=13.80

DS4_QWEN_GDN_CONV_WIDE=0 ctx2048:
  (no wide line; per-channel geometry)
  prefill_tps=23.37 gen_steady_tps=13.53
```

Every Vulkan run was preceded by `scripts/vk-session-snapshot.sh`; no run
produced a GPUVM fault, ring timeout, reset or `VK_ERROR_DEVICE_LOST`.

## 6. Controls

| purpose | switch |
|---|---|
| rollback to the per-channel geometry | `DS4_QWEN_GDN_CONV_WIDE=0` |

## 7. Residual risk

- The wide pipeline is now the only path exercised in production; the
  retained `vk_gdn_conv_decode.comp` is the rollback.  The parity test and
  the island cover `channels = 2560/10240`, `n_tokens = 1/8` and the planar
  plane layout; the LDS-free shader has no cross-channel state, so no other
  shape-specific behavior is expected.
- Prefill smoke was the 2048-token fixed-token prefill; a longer batch
  run was not re-measured, but `batch_gdn_conv` dropped ~16.8× and
  `prefill_tps` improved in both A/B and promotion runs.

## 8. Reproduce

```
# island (interleaved A/B + bit-exact witness)
DS4_QWEN_GDN_CONV_BENCH_ONLY=1 ./tests/test_qwen_vk_microbench

# conv parity, both geometries
DS4_VK_QWEN_GDN_CONV_ONLY=1 ./tests/test_vulkan_parity
DS4_VK_QWEN_GDN_CONV_ONLY=1 DS4_QWEN_GDN_CONV_WIDE=1 ./tests/test_vulkan_parity

# fixed-token A/B
DS4_BENCH_FIXED_TOKEN_ID=54767 [DS4_QWEN_GDN_CONV_WIDE=1] ./ds4-bench \
  -m <Q2_K_XL shard 1> --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 --ctx-max 2048 --gen-tokens 32
```

## 9. Artifacts

`docs/handoffs/artifacts/qwen-gdn-conv-wide-20260910/`:
`gdn-conv-geometry.txt`, `ds4-ctx2048-wide-conv.{csv,log}`,
`ds4-fixed-ctx2048-conv-{control,wide}.{csv,log}`,
`parity-conv-{base,wide}.log`,
`ds4-promotion-{default,rollback}-ctx2048.{csv,log}`,
`session-before-*.txt`, `dmesg-after-all-runs.txt`, `README.md`.

## 10. Continuation

Remaining backlog order (Items A, B and C closed):
1. **Item D** — GDN `ssm_out` Q6_K kernel (1.1–2.7 ms/token).

Item B (HC norm/tail wide geometry) is recorded in
[HANDOFF-2026-09-10-qwen-hc-norm-tail-wide.md](HANDOFF-2026-09-10-qwen-hc-norm-tail-wide.md).
See [HANDOFF-2026-09-10-qwen-next-session-backlog.md](HANDOFF-2026-09-10-qwen-next-session-backlog.md)
§4 for the remaining item.
