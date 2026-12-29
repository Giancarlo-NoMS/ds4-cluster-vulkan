# HANDOFF — 2026-09-10 — Q6_K ssm_out direct-activation bsum kernel

Status: **promoted to production default**.  The GDN `ssm_out` Q6_K × Q8_K
matvec now reads the Q8_K activation block directly from the global buffer
(no LDS staging, no barriers) and folds the `q - 32` adjustment into the Q8_K
`bsums` of the 16-value group.  The kernel is **bit-identical** to the
previous packed-activation q6w kernel: `direct_vs_words = 0` on the
microbench and identical fixed-token trajectories.

- Predecessor: [HANDOFF-2026-09-10-qwen-hc-norm-tail-wide.md](HANDOFF-2026-09-10-qwen-hc-norm-tail-wide.md)
  (Item B promoted).
- Backlog item: Item D of
  [HANDOFF-2026-09-10-qwen-next-session-backlog.md](HANDOFF-2026-09-10-qwen-next-session-backlog.md).
- Compact checkpoint:
  [SESSION_STATE-2026-09-10-qwen-backlog-complete.md](SESSION_STATE-2026-09-10-qwen-backlog-complete.md).

## 1. Baseline (exact production shape [6144→2560], M=1)

`DS4_QWEN_Q6_Q8K_PACKED_WEIGHT_WORDS_BENCH_ONLY=1` (GPU p50, 12.9 MB weights):

| kernel | p50 | GB/s |
|---|---:|---:|
| packed_act (non-word) | 0.208837 ms | 61.8 |
| q6w (previous production) | 0.182066 ms | 70.9 |
| **direct-activation bsum** | **0.164753 ms** | **78.3** |

## 2. What changed

`vulkan/shaders/vk_matvec_q6_k_q8_k_dp4_rows4_q6w_direct2.comp` (new),
selected by `qwen_vk_q6_direct_act_enabled()` in
`ds4_gpu_matmul_q6_k_q8_k_tensor()` (rows4/Q8_K path only; the prefill WMMA
path is untouched):

- the Q8_K block is read directly from the global buffer instead of being
  staged into LDS, removing the two barriers per block; at M=1 the four row
  clusters share the block and the repeated dwords are L1 hits;
- `sum((q_i - 32)*x_i) = sum(q_i*x_i) - 32*bsum` with the Q8_K `bsum` of
  the 16-value group.  This is an exact integer identity, so it removes the
  per-byte `q - 32` reconstruction without changing the result;
- scales are hoisted per 16-value half and applied once per block.

Artifacts also contain the intermediate barrier-only variant
(`..._q6w_direct.comp`, 1.06× at the production shape), kept for reference.

## 3. Microbench gate

| shape | q6w p50 | direct p50 | speedup | bit-exact |
|---|---:|---:|---:|---:|
| [6144→2560] production | 0.182066 ms | **0.164753 ms** | **1.105×** | yes (`direct_vs_words=0`) |
| [2560→6144] control | 0.179180 ms | 0.168560 ms | 1.063× | yes |

Gate (≥1.10× at [6144,2560]): **pass**; the control shape is bit-exact with
no regression.  Fixture note: the bench fixture originally left the Q8_K
`bsums` zeroed, which made the first direct2 run fail correctness
(`direct_max_abs=3232`); the fixture now fills `bsums[g] = sum of the 16
quants`, matching the production quantizer
(`vk_qwen_q8_k_quantize.comp`).

## 4. In-graph profile (ctx2048, fixed token 54767, gen=8)

| marker (36 layers) | before | after |
|---|---:|---:|
| `batch_gdn_m1_ssm_out` | 6.623–6.644 ms/token | **5.994–6.030 ms/token (~1.10×)** |

## 5. Correctness

- `DS4_VK_QWEN_Q6_Q8_ONLY=1 ./tests/test_vulkan_parity`: **10 checks,
  0 failures** with the direct kernel and again with the promoted default.
- `DS4_VK_QWEN_GDN_ONLY=1 ./tests/test_vulkan_parity`: **17 checks,
  0 failures** with the direct kernel.
- Fixed-token ctx2048 (32 gen, 31 steady): control 14.61 tok/s → direct
  **14.75 tok/s**; generated trajectory identical; prefill 23.77 → 23.79 tps.

## 6. Promotion verification

```
default (no env):
  ds4: Qwen Q6_K x Q8_K rows4 direct-activation bsum path active (set
       DS4_QWEN_Q6_DIRECT_ACT=0 to roll back)
  gen_steady_tps=14.74

DS4_QWEN_Q6_DIRECT_ACT=0:
  (no direct line; packed-activation q6w kernel)
  gen_steady_tps=14.61
```

Every Vulkan run was preceded by `scripts/vk-session-snapshot.sh`; no run
produced a GPUVM fault, ring timeout, reset or `VK_ERROR_DEVICE_LOST`.

## 7. Controls

| purpose | switch |
|---|---|
| rollback to the packed-activation q6w kernel | `DS4_QWEN_Q6_DIRECT_ACT=0` |
| rollback of q6w to the packed-act baseline | `DS4_QWEN_EXPERIMENTAL_Q6_PACKED_WEIGHT_WORDS=0` |

No numerical exception: the kernel is bit-identical, so no AGENT.md
exception entry was added.

## 8. Reproduce

```
# exact-shape A/B (production and control)
DS4_QWEN_Q6_Q8K_PACKED_WEIGHT_WORDS_BENCH_ONLY=1 ./tests/test_qwen_vk_microbench
DS4_QWEN_Q6_Q8K_PACKED_WEIGHT_WORDS_BENCH_ONLY=1 \
  DS4_QWEN_Q6_BENCH_IN=2560 DS4_QWEN_Q6_BENCH_OUT=6144 \
  ./tests/test_qwen_vk_microbench

# parity
DS4_VK_QWEN_Q6_Q8_ONLY=1 ./tests/test_vulkan_parity
DS4_VK_QWEN_GDN_ONLY=1 ./tests/test_vulkan_parity

# fixed-token A/B
DS4_BENCH_FIXED_TOKEN_ID=54767 [DS4_QWEN_Q6_DIRECT_ACT=1] ./ds4-bench \
  -m <Q2_K_XL shard 1> --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 --ctx-max 2048 --gen-tokens 32 --show-output
```

## 9. Artifacts

`docs/handoffs/artifacts/qwen-q6-ssm-out-20260910/`:
`q6-words-baseline.txt`, `q6-direct-6144x2560.txt`,
`q6-direct-2560x6144.txt`, `q6-direct2-6144x2560.txt`,
`q6-direct2-2560x6144.txt`, `ds4-ctx2048-q6-direct.{csv,log}`,
`ds4-fixed-ctx2048-q6-{control,direct}.{csv,log}`,
`parity-q6-q8-{direct,default}.log`, `parity-gdn-{direct,default}.log`,
`ds4-promotion-{default,rollback}-ctx2048.{csv,log}`,
`session-before-*.txt`, `dmesg-after-all-runs.txt`, `README.md`.

## 10. Continuation

The 2026-09-10 next-session backlog (Items A–D) is now **fully closed**.
See [SESSION_STATE-2026-09-10-qwen-backlog-complete.md](SESSION_STATE-2026-09-10-qwen-backlog-complete.md)
for the cumulative result and the open ends that were explicitly deferred
(shared expert, routed-MoE re-measurement, logits frozen).
