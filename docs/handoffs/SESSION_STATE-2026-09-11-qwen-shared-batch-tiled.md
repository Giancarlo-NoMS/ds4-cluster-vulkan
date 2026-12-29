# Session checkpoint — 2026-09-11 — Qwen shared-expert prefill: batch tiled + four-row kernels

Date: 2026-09-11
Workspace: `/home/terminator/ds4`
Status: **two items promoted and verified; nothing in flight.**  The session
closed the top open item from the 2026-09-10 checkpoint (§9.1, shared-expert
batch/prefill gate/up) and then the follow-up kernel-geometry item.

## 1. Where we stopped

Two bit-exact prefill changes are now production defaults:

1. **Batch tiled routing** (`DS4_QWEN_SHARED_BATCH_TILED`, on): for
   `n_tokens >= 32` the shared Q5_K/Q6_K gate/up uses the token-tiled F32
   matvecs + SwiGLU instead of the fused row-per-token (Q6) / Q5
   `M_TILE=4` kernels (which re-read the weights per token tile).
2. **Four-row tiled kernels** (`DS4_QWEN_TILED_R4`, on): the tiled F32
   matvecs compute 4 output rows x 16 tokens per wave instead of 2 x 32,
   halving the redundant L2 activation traffic.

- Current authority at ctx2048 (fixed token 54767, 32 gen, 31 steady,
  `tests/long_context_story_prompt.txt`): **prefill 25.22 tok/s /
  gen_steady 15.50 tok/s**.  Session start (2026-09-10 authority):
  23.76 / 15.36.
- Shared gate/up prefill stage: `batch_moe_shared_gate_up`
  **339.6 -> 70.9 (batch tiled) -> 51.3 ms** per M=128 chunk
  (**6.62x** total); `batch_moe_shared_total` 364.3 -> 95.8 -> 76.2.
  Decode M=1 unchanged (~1.53 ms/token, Q8_K chain).
- Model note: the shared gate/up is mixed 47 layers Q5_K + 1 layer Q6_K
  (blk.2); the 2026-09-10 audit's "Q6_K" label was wrong.

## 2. Campaign results

| step | evidence | record |
|---|---|---|
| model type audit | 94 Q5_K + 2 Q6_K `ffn_{gate,up}_shexp` tensors | this file §1 |
| batch tiled routing | island bit-exact M>=32; in-graph 339.6 -> 70.9 ms/chunk (4.79x); fixed-token 23.73 -> 25.00; matrix + greedy identical | `HANDOFF-2026-09-11-qwen-shared-batch-tiled.md` |
| four-row tiled kernels | island Q5 1.33-1.45x, Q6 2.2-2.4x, max_abs 0; in-graph 70.8 -> 51.3 (1.38x); fixed-token 25.07 -> 25.22; greedy identical; 8x8 variant measured 0.69-0.76x and deleted | `HANDOFF-2026-09-11-qwen-tiled-rows4.md` |
| routed MoE re-measurement (noop + chain fit) | native bodies IQ2 0.052 vs ds4 0.087 (1.67x), IQ4 0.0945 vs 0.180 (1.90x); ~7.4 ms/token directional; IQ2 parity conclusion was a boundary artifact | `HANDOFF-2026-09-11-qwen-routed-moe-native-truth.md` |

## 3. Source changes in the tree

- `ds4.c`: `qwen_vulkan_moe_shared_batch_tiled_enabled()` (batch fused-branch
  guard, default on for `n_tokens >= 32`), one-time path report, env
  allowlist additions.
- `ds4_vulkan.c`: include/warmup entries for the two new r4 SPIR-V modules;
  `ds4_vk_tiled_r4_enabled()` + `ds4_vk_matvec_k_tiled_r4_dispatch()`;
  r4 selection in `ds4_gpu_matmul_q5_k_tensor()` /
  `ds4_gpu_matmul_q6_k_tensor()`; `matvec_k_f32_common()` gained the
  `tiled_r4` argument.
- New shaders (both default-wired):
  `vulkan/shaders/vk_matvec_q5_k_tiled_r4.comp`,
  `vulkan/shaders/vk_matvec_q6_k_tiled_r4.comp`.
- `tests/test_qwen_vk_microbench.c`: `bench_shared_gate_up_batch_geometry()`
  (batch fused/tiled/reuse crossover) and `bench_matvec_tiled_rows4()`
  (2-row vs 4-row, Q5/Q6).
- `Makefile`: shader source/SPV header/SPV lists for the two new shaders.

## 4. Correctness witnesses

- Batch tiled: island bit-exact at M>=32, greedy ctx2048 identical,
  fixed-token story/security matrix at ctx 128/512/2048/8192 identical.
- Four-row: island `max_abs = 0` for Q5 and Q6 at every size; greedy ctx2048
  identical to the 2-row run.
- No GPU fault signature in any run (`dmesg-after-all-runs.txt` clean).

## 5. Promoted / rollback switches

| path | default | rollback |
|---|---|---|
| Shared Q5/Q6 batch gate/up token-tiled (>=32 tokens) | on | `DS4_QWEN_SHARED_BATCH_TILED=0` -> fused Q5 M_TILE=4 / Q6 row |
| Four-row tiled F32 matvecs (Q5_K/Q6_K) | on | `DS4_QWEN_TILED_R4=0` -> 2-row/32-token |
| Global fused/non-fused shared gate/up selector | fused off for >=32 | `DS4_QWEN_VULKAN_MOE_SHARED_QK_FUSED=0` |
| Q5 M_TILE=4 batch reuse (<32 tokens) | on | `DS4_QWEN_SHARED_Q5_BATCH_REUSE=0` |
| M=1 Q8_K shared gate/up | on | `DS4_QWEN_SHARED_Q8K_GATE_UP=0` |
| Tiled path entirely | on | `DS4_VK_K_TILED=0` |

(The full 2026-09-10 rollback table still applies to the A-E paths.)

## 6. Build and run cookbook

```
make vulkan -j8
make tests/test_qwen_vk_microbench -j8

# MANDATORY before every Vulkan run
scripts/vk-session-snapshot.sh <artifact-file> "<label>" -- <command>
# after the run: capture dmesg and diff the GPU-fault signatures

# fixed-token authority
DS4_BENCH_FIXED_TOKEN_ID=54767 ./ds4-bench -m <Q2_K_XL shard 1> \
  --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 --ctx-max 2048 --gen-tokens 32 --csv <file>.csv

# profile (keep <= 8 gen tokens)
DS4_BENCH_FIXED_TOKEN_ID=54767 DS4_QWEN_GPU_PROFILE=1 DS4_QWEN_PROFILE=1 \
  ./ds4-bench ... --gen-tokens 8

# islands
DS4_QWEN_SHARED_BATCH_GEOM_BENCH_ONLY=1 \
  [DS4_QWEN_SHARED_BATCH_GEOM_TYPE=q5] ./tests/test_qwen_vk_microbench
DS4_QWEN_TILED_ROWS4_BENCH_ONLY=1 \
  [DS4_QWEN_TILED_ROWS4_TYPE=q6] ./tests/test_qwen_vk_microbench
```

Model: `/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf`.
Never run two model-resident processes concurrently.

## 7. Session timeline (one line per step)

1. Reconciled the audit's in-graph numbers with a new island; found the
   profile's fused path was the Q5 `M_TILE=4` kernel, not Q6.
2. Dumped the GGUF tensor types: 47 Q5_K + 1 Q6_K shared layers.
3. Generalized the batch selector to Q5+Q6; island -> profile -> fixed-token
   -> greedy + matrix; promoted.
4. Measured the tiled kernel cost model (ACO stats; x re-read, not weight
   traffic), built the 4-row/16-token variant, measured 1.33-1.45x (Q5) and
   2.2-2.4x (Q6), promoted bit-exactly; discarded the 8x8 variant.

## 8. Open items for the next session (prioritized)

1. **Routed MoE native kernels (bit-exact architecture)**: the noop/chain
   re-measurement closed the old item (native bodies 1.67x/1.90x faster than
   the ds4 rows4 kernels; ~7.4 ms/token directional).  An IQ4 F32 native kernel
   is validated (island 0.1096 vs 0.1798 ms; +2.4 % fixed-token; +3.0 % decode
   TOTAL) but **rejected as default**: the F32 activation flips 5/8 greedy
   matrix continuations (QSA precedent: 6/8 identical), so it stays opt-in via
   `DS4_QWEN_IQ4_NATIVE=1`.  A bit-exact native architecture was built and is
   exactly correct (`diff_values=0` over 25,600 outputs) but slower
   (0.2469 vs 0.1796 ms, 0.73x): the production packed kernel is tighter, so
   the family is closed unless a product decision accepts the F32 change.
   Evidence and plan:
   `HANDOFF-2026-09-11-qwen-routed-moe-native-truth.md` §7 and §7.1.
2. **Deeper shared GEMM** (optional): the r4 kernel still re-reads x
   `out_dim/4` times; an LDS-staged or 16-row tile could go beyond 1.4x, but
   the stage is now ~51 ms of a ~4.3 s chunk - lower priority than the MoE.
   Also: delete or fix the quarantined interleaved-nibble F32 IQ4 shaders
   (`W32_K1/K2/K4/K4_R2/W64_DIRECT`), which are wrong for GGUF and now make
   `DS4_QWEN_IQ4_WAVE32_BENCH_ONLY` return rc=1 by design.
3. **Optional witness strengthening for the M=1 Q8_K shared gate/up**:
   `DS4_QWEN_VULKAN_MOE_SHARED_CHECK` is skipped in the executor path; a
   CPU-input check run or an island with the production fixtures would add an
   absolute max_abs number.
4. **Optional residual Item A check**: ctx8192 trajectory spot-check with the
   raw split-K default (microbench already covers the 2051-list locality).
5. **Frozen**: QSA projection/indexer/select (~5.2 ms/token), logits
   (3.40 ms at ~105 GB/s), GDN QKV/control/recurrence, HC down/up.

## 9. Resume checklist

1. Read this file, then the handoff of the item you resume:
   [batch tiled](HANDOFF-2026-09-11-qwen-shared-batch-tiled.md),
   [four-row tiled](HANDOFF-2026-09-11-qwen-tiled-rows4.md).
2. `git status` is noisy (large uncommitted worktree is normal here); this
   session's changes are the files listed in §3 (all uncommitted).
3. Before the first GPU command: `make vulkan -j8` and take a session
   snapshot; one model process at a time.
4. Use the island -> profile -> fixed-token A/B -> trajectory gate order;
   keep profiles at `--gen-tokens 8`.
5. On regression, the env rollback of the corresponding item is the first
   diagnostic step (§5).
