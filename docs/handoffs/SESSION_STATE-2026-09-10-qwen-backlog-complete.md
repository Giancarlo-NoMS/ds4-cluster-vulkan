# Session checkpoint — 2026-09-10 — Qwen decode campaign final state (Items A–E)

Date: 2026-09-10
Workspace: `/home/terminator/ds4`
Status: **all campaigns promoted and verified; nothing in flight.**  The
next session can start from the open items in §9.

## 1. Where we stopped

The last action was the promotion of the shared-expert Q8_K gate/up path
(Item E): default run `gen_steady=15.36 tok/s`, rollback
(`DS4_QWEN_SHARED_Q8K_GATE_UP=0`) `14.66 tok/s`, parity/trajectory gates
green, zero GPU faults.  After that only documentation was written (no
binary changes), so the tree is consistent with the evidence.

- Current authority at ctx2048 (fixed token 54767, 32 generated, 31 steady,
  `tests/long_context_story_prompt.txt`): **15.36 tok/s / 65.1 ms/token**
  (prefill 23.76 tps).
- Session start control (before Item A): 12.59 tok/s / 79.43 ms.  The
  session moved the token rate **+22 %**.
- All promoted paths are default-on; every one has an env `=0` rollback
  (§6).  No uncommitted experimental default is active.

## 2. Campaign results

| item | change | key evidence | record |
|---|---|---|---|
| split-K (pre-session) | QSA M=1 split-K compact consumer, 8 splits | body 4.77×; 13.33 tok/s authority | `HANDOFF-2026-09-10-qwen-qsa-splitk-campaign.md` |
| **A** | QSA selected-K/V gather eliminated (raw split-K stage-1 reads `selected[]`) | 1.70× at 2049 real list, 1.18× at ctx8192 locality; bit-exact; +1.3 % fixed-token | `HANDOFF-2026-09-10-qwen-qsa-gather-direct.md` |
| **C** | GDN conv wide 128-lane geometry (decode + planar + PLE) | 10.25× decode, 4.93× PLE, 15.58× planar; bit-exact; +2.0 % | `HANDOFF-2026-09-10-qwen-gdn-conv-wide.md` |
| **B** | HC/PLE 2560-wide RMSNorm + HC inject 256-lane two-stage reduction | rms 5.85×, inject 4.27×, mixer 1.55×; last-ULP documented; +6.2 % | `HANDOFF-2026-09-10-qwen-hc-norm-tail-wide.md` |
| **D** | Q6_K `ssm_out` direct Q8_K activation + bsum-folded q6 | 1.105× at [6144→2560]; bit-exact; +1.0 % | `HANDOFF-2026-09-10-qwen-q6-direct-act.md` |
| **E** | Shared-expert gate/up Q8_K activation chain (audit → promotion) | island 3.99×; shared total 2.13×; int8 tolerance documented; +4.8 %; trajectories byte-identical | audit: `HANDOFF-2026-09-10-qwen-shared-expert-audit.md`; promotion: `HANDOFF-2026-09-10-qwen-shared-q8k-gate-up.md` |

### Cumulative fixed-token curve (ctx2048)

| stage | gen_steady tps | steady ms/token |
|---|---:|---:|
| split-K authority (session start) | 13.33 | 75.02 |
| + A (gather-direct) | 13.55 | 73.8 |
| + C (conv wide) | 13.80 | 72.5 |
| + B (HC wide) | 14.65 | 68.3 |
| + D (Q6 direct) | 14.74 | 67.8 |
| + E (shared Q8_K) | **15.36** | **65.1** |

### Main in-graph stage drops

| marker | before | after |
|---|---:|---:|
| `batch_qsa_attention` | 2.15 ms/token | 1.30 |
| `batch_gdn_m1_conv` | 1.53 ms/token | 0.165 |
| `batch_hc_norm` | 3.73 ms/token | 0.75 |
| `batch_hc_tail` | 1.64 ms/token | 0.36 |
| `batch_gdn_m1_ssm_out` | 6.64 ms/token | 6.00 |
| `batch_moe_shared_gate_up` | 4.61 ms/token | 1.54 |
| `batch_moe_shared_total` | 5.89 ms/token | 2.75 |

## 3. Correctness witnesses used

- **Bit-exact vs predecessor**: A (raw vs gather+split-K), C (wide vs
  per-channel), D (direct vs packed-act q6w).
- **Documented tolerance deviations**: B (last-ULP: inject max_abs 2.18e-11)
  and E (int8 activation: gate/up relative RMS ~0.56 %).  Both listed in
  `docs/AGENT.md` with rollbacks and handoff pointers.
- **Parity gates** (all green): HC 15/0; PLE reference test; Q6_K×Q8_K 10/0;
  GDN decode 17/0; GDN conv 26/0.
- **Trajectories**: E byte-identical on story and security at
  ctx 128/512/2048/8192; A/D identity on their fixed-token 32-token runs.

## 4. Current source changes in the tree

New shaders (all wired; only the noted experimental ones are unused):

- `vulkan/shaders/vk_qwen_attention_indexed_tiled_raw_splitk.comp` — A, default.
- `vulkan/shaders/vk_gdn_conv_decode_wide.comp` — C, default.
- `vulkan/shaders/vk_rms_norm_wide.comp` — B, default for 2560-wide learned rows.
- `vulkan/shaders/vk_matvec_f32_hc_inject.comp` — B, default for the inject shape.
- `vulkan/shaders/vk_matvec_q6_k_q8_k_dp4_rows4_q6w_direct.comp` — D intermediate, unused.
- `vulkan/shaders/vk_matvec_q6_k_q8_k_dp4_rows4_q6w_direct2.comp` — D, default for Q6×Q8.
- `vulkan/shaders/vk_shared_gate_up_q6_k_swiglu_q6w.comp` — experimental, unused.
- `vulkan/shaders/vk_shared_gate_up_q6_k_swiglu_q6w_lds.comp` — experimental
  (only when `DS4_QWEN_SHARED_Q6W_GATE_UP=1`, not promoted).

Modified:

- `ds4.c`: A/C/B/D/E selectors and default flips; Q8_K shared M=1 branch
  (reuses `x->qwen_q8_k_gpu`); M=1 shared sub-stage markers
  (`batch_moe_shared_{router,gate_up,mid_quant,down}`); env allowlist.
- `ds4_vulkan.c`: wrappers/pipeline registrations for the new shaders,
  shape-gated selection, one-time path reports.
- `Makefile`: shader source/SPV header/SPV lists + `vulkan-shaders` checks.
- `tests/test_qwen_vk_microbench.c`: `bench_qsa_splitk` (real selected lists
  129/513/2049/2051 + raw variant), `bench_gdn_conv_geometry`,
  `bench_hc_mixer` (per-stage budget + 4-variant A/B), Q6 packed-weight bench
  (3 variants + shape override envs), `bench_shared_q8k` and the Q8_K
  bsum-aware fixture.
- `docs/AGENT.md`, `plan_qwen.md`, the handoffs/session states/artifacts.

## 5. Build and run cookbook

```
make vulkan -j8
make tests/test_qwen_vk_microbench tests/test_vulkan_parity -j8

# MANDATORY before every Vulkan run (driver-hang/recovery protocol):
scripts/vk-session-snapshot.sh <artifact-file> "<label>" -- <command>
# after the run: capture dmesg and diff the GPU-fault signatures

# fixed-token authority
DS4_BENCH_FIXED_TOKEN_ID=54767 ./ds4-bench -m <Q2_K_XL shard 1> \
  --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 --ctx-max 2048 --gen-tokens 32 --csv <file>.csv

# profile (keep <= 8 gen tokens: 65536 timestamp-pair pool)
DS4_BENCH_FIXED_TOKEN_ID=54767 DS4_QWEN_GPU_PROFILE=1 DS4_QWEN_PROFILE=1 \
  ./ds4-bench ... --gen-tokens 8

# islands
DS4_QWEN_QSA_SPLITK_BENCH_ONLY=1 DS4_QWEN_QSA_SPLITK_SPLITS=8 ./tests/test_qwen_vk_microbench
DS4_QWEN_GDN_CONV_BENCH_ONLY=1 ./tests/test_qwen_vk_microbench
DS4_QWEN_HC_MIXER_BENCH_ONLY=1 ./tests/test_qwen_vk_microbench
DS4_QWEN_SHARED_Q8K_BENCH_ONLY=1 ./tests/test_qwen_vk_microbench
DS4_QWEN_Q6_Q8K_PACKED_WEIGHT_WORDS_BENCH_ONLY=1 \
  [DS4_QWEN_Q6_BENCH_IN=2560 DS4_QWEN_Q6_BENCH_OUT=640] ./tests/test_qwen_vk_microbench

# parity gates
DS4_VK_QWEN_HC_ONLY=1 ./tests/test_vulkan_parity
DS4_VK_QWEN_Q6_Q8_ONLY=1 ./tests/test_vulkan_parity
DS4_VK_QWEN_GDN_ONLY=1 ./tests/test_vulkan_parity
DS4_VK_QWEN_GDN_CONV_ONLY=1 ./tests/test_vulkan_parity
DS4_QWEN_HC_WIDE_NORM=1 ./tests/test_qwen4exp_vulkan_ple
```

Model: `/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf`.
Never run two model-resident processes concurrently.

## 6. Promoted defaults and rollbacks

| path | default switch | rollback |
|---|---|---|
| QSA split-K raw cache (gather skipped) | `DS4_QWEN_QSA_SPLITK_RAW` (on) | `=0` → gather+compact |
| QSA split-K merge | `DS4_QWEN_QSA_SPLITK=8` | `DS4_QWEN_QSA_SPLITK=0` → bit-exact tiled |
| GDN conv wide geometry | `DS4_QWEN_GDN_CONV_WIDE` (on) | `=0` → per-channel |
| HC/PLE wide RMSNorm | `DS4_QWEN_HC_WIDE_NORM` (on) | `=0` → 32-lane |
| HC wide inject | `DS4_QWEN_HC_WIDE_INJECT` (on) | `=0` → 32-lane |
| Q6_K direct-activation bsum (ssm_out) | `DS4_QWEN_Q6_DIRECT_ACT` (on) | `=0` → packed-act q6w |
| Shared gate/up Q8_K chain | `DS4_QWEN_SHARED_Q8K_GATE_UP` (on) | `=0` → fused F32 |
| Shared q6w experimental (unused) | `DS4_QWEN_SHARED_Q6W_GATE_UP` (off) | — |
| Batch shared non-fused (not changed) | `DS4_QWEN_VULKAN_MOE_SHARED_QK_FUSED` (on=fused) | `=0` → non-fused |

## 7. Artifacts

- `docs/handoffs/artifacts/qwen-qsa-gather-direct-20260910/`
- `docs/handoffs/artifacts/qwen-gdn-conv-wide-20260910/`
- `docs/handoffs/artifacts/qwen-hc-norm-tail-20260910/`
- `docs/handoffs/artifacts/qwen-q6-ssm-out-20260910/`
- `docs/handoffs/artifacts/qwen-shared-expert-20260910/` (audit + Item E)

Each directory has a README index, per-run session snapshots and a
`dmesg-after-all-runs.txt` (no GPUVM fault, ring timeout, reset or
`VK_ERROR_DEVICE_LOST` in any run).

## 8. Session timeline (one line per item)

1. Item A: new raw-cache split-K stage-1 + gather skip → promoted.
2. Item C: wide GDN conv → promoted.
3. Item B: wide HC/PLE norm + inject → promoted.
4. Item D: direct-activation bsum Q6_K ssm_out → promoted.
5. Shared-expert audit: stage markers + three experiments (not promoted).
6. Item E: Q8_K shared gate/up chain → promoted.

## 9. Open items for tomorrow (prioritized)

1. **Prefill/batch shared expert**: the fused batch path measured ~4.8×
   slower than the non-fused rows4+swiglu at ctx2048 (cumulative 338 vs
   70.6).  Flipping that default affects prefill and needs its own gated
   campaign (microbench → profile → fixed-token → trajectories).
   Reference numbers in `HANDOFF-2026-09-10-qwen-shared-expert-audit.md` §5.
2. **Routed MoE re-measurement**: the "IQ2 native parity" conclusion was
   measured at mismatched boundaries; re-measure with
   `tools/qwen_native_gdn_hc_truth.cpp --op noop|noop7|noop14` calibration
   before reopening.  IQ4_NL down keeps a directional 1.1–2.2 ms/token
   opportunity.
3. **Optional witness strengthening for E**: `DS4_QWEN_VULKAN_MOE_SHARED_CHECK`
   is skipped in the executor path because the CPU `input`/`x->moe_out`
   pair is unavailable; a CPU-input check run (or an island with the exact
   production fixtures) would add an absolute max_abs number to the
   trajectory witness.
4. **Optional residual Item A check**: a ctx8192 trajectory spot-check with
   the raw split-K default (the 2051-list microbench already covers the
   locality, but a real trajectory at 8192 was not re-run after A).
5. **Frozen**: QSA projection/indexer/select (≈5.2 ms/token), logits
   (3.40 ms at ≈105 GB/s), GDN QKV/control/recurrence and HC down/up — do
   not reopen without a new measurement.

## 10. Resume checklist

1. Read this file, then the handoff of the item you resume (links in §2).
2. `git status` is noisy (a large uncommitted worktree is normal in this
   repo); the session's changes are the files listed in §4.
3. Before the first GPU command: `make vulkan -j8` and take the session
   snapshot (`scripts/vk-session-snapshot.sh`); one model process at a time.
4. Use fixed-token A/B + trajectories as promotion gates; keep profiles at
   `--gen-tokens 8`.
5. If something regresses, the env rollback of the corresponding item is
   the first diagnostic step (§6).
