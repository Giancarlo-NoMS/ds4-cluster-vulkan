# HANDOFF — 2026-09-10 — Qwen next-session backlog (QSA gather, HC glue, GDN conv, Q6 ssm_out)

Status: **complete.**  All four items — A (QSA gather elimination), B (HC
norm/tail wide geometry), C (GDN conv wide geometry) and D (Q6 `ssm_out`
direct activation) — were implemented and promoted on 2026-09-10.  See
[HANDOFF-2026-09-10-qwen-qsa-gather-direct.md](HANDOFF-2026-09-10-qwen-qsa-gather-direct.md),
[HANDOFF-2026-09-10-qwen-hc-norm-tail-wide.md](HANDOFF-2026-09-10-qwen-hc-norm-tail-wide.md),
[HANDOFF-2026-09-10-qwen-gdn-conv-wide.md](HANDOFF-2026-09-10-qwen-gdn-conv-wide.md)
and [HANDOFF-2026-09-10-qwen-q6-direct-act.md](HANDOFF-2026-09-10-qwen-q6-direct-act.md).
The M=1 QSA split-K consumer was promoted to the production default earlier
the same day
([HANDOFF-2026-09-10-qwen-qsa-splitk-campaign.md](HANDOFF-2026-09-10-qwen-qsa-splitk-campaign.md)).
This document specifies the next four local optimization items with the
evidence already measured, the candidate approaches, the exact files, the
promotion gates and the risks.  It is written so a later session can start
from the top without re-deriving context.

## 0. Where the session left off

- Production default now: QSA M=1 split-K raw-cache consumer (8 splits); the
  selected-K/V gather is skipped and stage-1 reads the raw BF16 cache through
  `selected[]` (bit-identical to gather+split-K).
  - `DS4_QWEN_QSA_SPLITK_RAW=0` (or `false`/`off`/`no`) → gather+compact path.
  - `DS4_QWEN_QSA_SPLITK=0` (or `false`/`off`) → bit-exact tiled consumer.
  - `DS4_QWEN_QSA_SPLITK=N` (2..16) → explicit split count.
  - `DS4_QWEN_EXPERIMENTAL_QSA_SPLITK` remains a compatibility alias.
  - `DS4_QWEN_EXPERIMENTAL_QSA_SPLITK` remains a compatibility alias.
- GDN conv (decode, planar prefill and PLE) now uses the wide geometry: one
  lane per channel in 128-lane workgroups instead of one single-lane
  workgroup per channel.  Output and committed history are bit-identical.
  Rollback: `DS4_QWEN_GDN_CONV_WIDE=0`.
- HC/PLE 2560-wide RMSNorm and the HC inject F32 matvec use the 256-lane
  two-stage reduction (documented last-ULP deviation; HC parity 15/0, PLE
  reference green, fixed-token trajectory identical).  Rollbacks:
  `DS4_QWEN_HC_WIDE_NORM=0` and `DS4_QWEN_HC_WIDE_INJECT=0`.
- Q6_K `ssm_out` now reads the Q8_K activation directly (no LDS/barriers)
  and folds the q6 adjustment into the Q8_K bsum; bit-identical to the
  packed-activation q6w kernel.  Rollback: `DS4_QWEN_Q6_DIRECT_ACT=0`.
- New decode authority at ctx2048 (fixed token 54767, 32 gen, 31 steady,
  `tests/long_context_story_prompt.txt`): **14.74 tok/s (67.8 ms/token)**,
  the four promoted defaults together (prefill 23.79 tps).  Same-session
  evidence: Q6 A/B 14.61 → 14.75; the pre-promotion control was 12.59 tok/s
  (79.43 ms).  See
  [SESSION_STATE-2026-09-10-qwen-backlog-complete.md](SESSION_STATE-2026-09-10-qwen-backlog-complete.md)
  for the cumulative table.
- Split-K numerical policy: max_abs ≤ 2.8e-07 vs the bit-exact consumer;
  ≤ 4/6144 attention values per layer differ by one F16 ULP after the
  production round; deterministic argmax tie-breaks allowed (6/8 frontier
  continuations byte-identical on the 2-prompt × 4-context matrix).
- All previous handoffs remain valid.  The GDN/HC audit
  ([HANDOFF-2026-09-10-qwen-gdn-hc-audit.md](HANDOFF-2026-09-10-qwen-gdn-hc-audit.md))
  contains the per-stage GPU budget this backlog refers to.

### Build and run protocol (mandatory)

```
make vulkan -j8                      # engine
make tests/test_qwen_vk_microbench -j8
# before EVERY Vulkan run:
scripts/vk-session-snapshot.sh <artifact-file> "<label>" -- <command>
# after the run: capture dmesg and diff the GPU-fault signatures
```

- Never run two model-resident processes concurrently (OOM history).
- Coarse GPU timestamp pool holds 65536 pairs; the current decode profile
  allocates ≈1557 pairs/token, so keep profile runs at `--gen-tokens 8`
  (longer runs silently lose the tail of the table).
- Profiling inflates the wall with host bookkeeping; use the fixed-token
  non-profiled run for throughput authority and the GPU markers for stage
  attribution.
- Native llama comparisons must use the noop-calibrated boundary
  (`tools/qwen_native_gdn_hc_truth.cpp --op noop|noop7|noop14`); the raw
  `ggml_backend_graph_compute` boundary is 0.04–0.05 ms.

### Baseline budget (ctx512 profile, split-K active)

| family | GPU ms/token |
|---|---:|
| GDN total | 22.43 |
| routed MoE | 18.84 |
| HC total | 12.19 |
| QSA total | ≈7.8 (gather 0.92 + consumer ≈0.38 + proj 4.23 + out 1.30 + indexer 0.59 + select 0.41) |
| shared expert | 5.90 |
| logits | 3.40 |
| PLE | 0.51 |

## 1. Item A (DONE — promoted) — QSA selected-K/V gather elimination

**Status: closed 2026-09-10.**  Implemented as a raw-cache split-K stage-1
shader (reads `selected[]` + raw BF16 K/V; gather skipped), bit-identical to
gather+split-K.  Microbench with real lists: 1.70× at 2049 (0.1792 →
0.1056 ms), 1.56× at 513, 1.18× at 2051 (ctx8192 locality), `raw_mismatch`
0/6144.  In-graph `batch_qsa_gather` absent, attention 2.15 → 1.30 ms/token.
Fixed-token ctx2048: 13.40 → 13.57 tok/s.  Rollback
`DS4_QWEN_QSA_SPLITK_RAW=0`.  Full record:
[HANDOFF-2026-09-10-qwen-qsa-gather-direct.md](HANDOFF-2026-09-10-qwen-qsa-gather-direct.md).

The section below preserves the pre-implementation plan for reference.

**Current cost.** `batch_qsa_gather` = 0.920 ms/token at ctx2048
(77.4 µs/layer).  The promoted consumer is 1.210 ms/token and the gather is
now the second-largest QSA component after the projection (4.2 ms).

**What it does.** `ds4_gpu_qwen_attention_selected_kv_gather_tensor()`
(`ds4_vulkan.c`, shader `vk_qwen_attention_selected_kv_gather.comp`) copies
each selected cache row pair into compact buffers laid out
`[selected_slot][KV head][head_dim]`, so the consumer can stage 16-slot LDS
tiles with contiguous reads.  The gather reads ≈2.1 MB, writes ≈2.1 MB, and
the consumer then reads the same 2.1 MB again.

**Candidate.** A "direct" split-K shader that stages each LDS tile from the
raw BF16 cache through the `selected[]` index list instead of the compact
buffer (`raw_k[(selected[abs_slot]*n_head_kv + kv_head)*WORDS_PER_ROW + word]`).
Skip the gather dispatch for the decode consumer when the direct kernel is
selected; keep the compact path as fallback.  The per-slot arithmetic and
tile order stay identical, so the split-K partials are the same values as the
promoted gather+split-K path and the existing numerical policy carries over.

**Files.**
- `vulkan/shaders/vk_qwen_attention_indexed_tiled_compact_splitk.comp` —
  add a raw-cache variant (separate shader or a spec-constant RAW mode; the
  codebase already uses spec constants, e.g. Q8 `LOAD_MODE`).
- `ds4_vulkan.c` — wrapper carrying `raw_k`/`raw_v`/`selected`; pipeline
  registration; keep the compact wrapper.
- `ds4.c` — selector: when direct is active, skip
  `ds4_gpu_qwen_attention_selected_kv_gather_tensor` and pass the cache views.
- `tests/test_qwen_vk_microbench.c` — extend `bench_qsa_splitk()` with
  direct variants (it already has gather+tiled / gather+split-K and
  timestamp pools).
- `Makefile` — shader lists if a new source is added.

**Gate.** Exact-shape microbench: direct split-K (no gather) p50 ≤ 0.13 ms at
2049 selected (current gather+split-K = 0.1742 ms; ≥1.25×) and ≥1.10× at
513/2051 with **real selected lists**
(`DS4_QWEN_QSA_REAL_SELECTED_FILE`, captured list at
`artifacts/qwen-decode-qsa-kv-20260909/selected-real.txt`); in-graph profile
shows `batch_qsa_gather` absent and `batch_qsa_attention` smaller; fixed-token
A/B; correctness within the promoted policy.

**Risk.** Long-context selected lists (cap 2051) are not contiguous; the
scattered cache loads could cost more than the saved copy at ctx8192.  Measure
at 2049/2051 with real lists before flipping the selector; keep the compact
path as the rollback (`DS4_QWEN_QSA_GATHER=0`-style env).

## 2. Item B (DONE — promoted) — HC norm/tail kernel geometry

**Status: closed 2026-09-10.**  Stage probe showed the audit's reconstruct
hypothesis was wrong (both reconstructs ~1.6 µs/mixer); the real costs were
RMSNorm (36.6 µs) and the inject (18.1 µs).  Implemented as two 256-lane
two-stage shaders: `vk_rms_norm_wide.comp` (5.85×) and
`vk_matvec_f32_hc_inject.comp` (4.27×); whole mixer 1.55×, projected
4.3 ms/token.  In-graph `batch_hc_norm` 3.73 → 0.75 and `batch_hc_tail`
1.64 → 0.36 ms/token; fixed-token 13.78 → 14.64 tok/s; HC parity 15/0,
PLE reference green.  Last-ULP deviation documented; rollbacks
`DS4_QWEN_HC_WIDE_NORM=0` / `DS4_QWEN_HC_WIDE_INJECT=0`.  Full record:
[HANDOFF-2026-09-10-qwen-hc-norm-tail-wide.md](HANDOFF-2026-09-10-qwen-hc-norm-tail-wide.md).

The section below preserves the pre-implementation plan for reference.

**Current cost** (97 mixers = 48 attn + 48 ffn + output):
- `batch_hc_norm` = 3.725 ms/token (38.4 µs/mixer): 4×2560 RMSNorm +
  10240-value Q8_0 reconstruct.
- `batch_hc_tail` = 1.643 ms/token (16.9 µs/mixer): 2560-wide reduce + F32
  10240×4 inject matvec.
- The two big Q8_0 matvecs are at 108/102 GB/s and are not a target.

**Root cause.** Both are latency-bound tiny grids:
- `rms_norm_common()` (`ds4_vulkan.c:5996`) dispatches exactly `rows`
  workgroups; `vk_rms_norm.comp` uses one 32-lane wave per row (4 waves for
  HC).  llama's Vulkan RMSNorm uses `BLOCK_SIZE = 512` lanes/row with an LDS
  reduction.
- `ds4_gpu_matmul_f32_tensor()` dispatches `out_dim` workgroups (4 for the
  inject) of 32 lanes; each lane runs 80 sequential vec4 loads.

**Candidates.**
1. Wide RMSNorm variant (128–256 lanes/row, two-stage LDS reduction) selected
   by shape for large `n`; keep the 32-lane path for small rows.  This kernel
   is shared with QSA/GDN/MoE norms, so either scope the new path strictly to
   the HC shape or validate the other users.
2. Fuse the Q8_0 reconstruct into the down matvec (a Q8_0-activation ×
   Q8_0-weight kernel), or fuse RMS + quantize, removing one dispatch and
   40 KB R/W.  The fused kernel must reproduce the `vk_qwen_q8_reconstruct`
   quantization exactly (F16 RNE scale, absmax/127) or it changes the
   CPU-oracle parity the HC path was validated against.
3. Fuse reduce + inject into one dispatch, or compute the 4 inject outputs
   with one workgroup using a subgroup reduction instead of 4 waves × 80
   serial vec4 loads.

**Files.** `vulkan/shaders/vk_rms_norm.comp`, `ds4_vulkan.c:rms_norm_common`,
`vulkan/shaders/vk_qwen_q8_reconstruct.comp`, `vulkan/shaders/vk_qwen_hc_reduce.comp`,
`ds4_vulkan.c` inject dispatch, `ds4.c:qwen_vulkan_hc_mix_device`
(ds4.c:58245), and a new microbench island mode (the existing
`DS4_QWEN_HC_Q8_ROWS2_BENCH_ONLY` covers only the matvecs).

**Gate.** Microbench island A/B: norm ≥1.5×, tail ≥1.3×, whole mixer ≥1.2×,
projected ≥2 ms/token; in-graph `batch_hc_norm`/`batch_hc_tail` drop; HC
correctness within the existing tolerance; no regression for other RMS users
(run the GDN/PLE/QSA reference tests); fixed-token A/B.

**Expected.** norm 3.7 → 1.5–2.5 ms, tail 1.6 → 0.8–1.1 ms; HC total
12.2 → ≈9–10 ms; net ≈2–3 ms/token.

## 3. Item C (DONE — promoted) — GDN causal convolution geometry

**Status: closed 2026-09-10.**  Implemented as a wide shader (one lane per
channel in a 128-lane workgroup; `ceil(channels/128)` workgroups) used by
decode, planar prefill and PLE conv; output and committed history are
bit-identical.  Island: decode 10240 0.0427 → 0.00417 ms (10.25×), PLE 4.93×,
planar t8 15.58×, zero byte mismatches.  In-graph `batch_gdn_m1_conv`
1.53 → 0.165 ms/token; fixed-token 13.51 → 13.78 tok/s; parity 26/0 in both
geometries.  Rollback `DS4_QWEN_GDN_CONV_WIDE=0`.  Full record:
[HANDOFF-2026-09-10-qwen-gdn-conv-wide.md](HANDOFF-2026-09-10-qwen-gdn-conv-wide.md).

The section below preserves the pre-implementation plan for reference.

**Current cost.** `batch_gdn_m1_conv` = 1.529 ms/token (42.5 µs/layer).
`vk_gdn_conv_decode.comp` declares `local_size_x = 1` and is dispatched with
`channels` = 10240 workgroups, i.e. 10240 single-lane waves per layer; the
work is only 4 taps × 10240 channels.

**Candidate.** One lane per channel inside a 32/64/128-lane workgroup
(grid `channels/local_size`), or vectorize taps per lane.  Each channel is
independent and the tap order can stay exactly the same, so the output should
be bit-identical to the current path.  Handle the history commit loop with the
same lane decomposition (`source = h + n_tokens`).

**Files.** `vulkan/shaders/vk_gdn_conv_decode.comp`,
`ds4_vulkan.c:ds4_gpu_qwen_gdn_conv_tensor_common` (dispatch at
`ds4_vulkan.c:7579`), `tests/test_qwen4exp_gdn` (CPU parity),
`tests/test_qwen_vk_microbench.c` (optional exact-shape mode).

**Gate.** In-graph `batch_gdn_m1_conv` ≥1.10× (target ≥3×); conv output
bit-identical per channel; prefill unchanged — the same shader serves the
planar/batch path (`ds4_gpu_qwen_gdn_conv_planar_tensor`,
`qk_channels`/`plane_tokens` handling), so validate a prefill smoke; GDN
reference test; fixed-token A/B.

**Expected.** 1.53 → ≈0.2–0.5 ms; net ≈1.0–1.3 ms/token.

## 4. Item D (DONE — promoted) — GDN `ssm_out` Q6_K kernel

**Status: closed 2026-09-10.**  Implemented as a direct-activation kernel
(no LDS staging/barriers, q6 adjustment folded into the Q8_K `bsum`),
bit-identical to the packed-activation q6w kernel.  Microbench [6144→2560]:
0.1821 → 0.1648 ms (1.105×); control [2560→6144] 1.063×.  In-graph
`batch_gdn_m1_ssm_out` 6.64 → 6.00 ms/token; fixed-token 14.61 → 14.75
tok/s; Q6×Q8 parity 10/0 and GDN parity 17/0.  Rollback
`DS4_QWEN_Q6_DIRECT_ACT=0`.  Full record:
[HANDOFF-2026-09-10-qwen-q6-direct-act.md](HANDOFF-2026-09-10-qwen-q6-direct-act.md).

The section below preserves the pre-implementation plan for reference.

**Current cost.** `batch_gdn_m1_ssm_out` = 6.643 ms/token (184.5 µs/layer);
464.5 MB/token → **69.9 GB/s**, while the Q5_K QKV kernel on the same machine
runs at 93.5 GB/s.  The same-contract llama native Q6_K [6144,2560] graph is
0.153 ms host p50 (~0.108–0.124 ms net of the calibrated boundary) versus ds4
0.1845 ms, i.e. **1.13–2.7 ms/token** directional excess.

**Candidate.** A new Q6_K × Q8_K variant that raises the byte rate toward the
Q5 kernel: better DP4 packing/word reuse or a dequant-FMA structure; the
current production kernel is the packed-words rows4 path selected by
`qwen_vulkan_gdn_matvec_tensor_ex()` (`ds4.c`) for `q6_q8_output`.  Keep the
Q8_K activation contract (do not silently switch to F32); the GDN path is
tolerance-gated, not bit-exact, but the existing promoted Q6 output path must
remain the reference.

**Files.** new `vulkan/shaders/vk_matvec_q6_k_q8_k_*.comp`,
`ds4_vulkan.c` selector/wrapper, `tests/test_qwen_vk_microbench.c`
(`DS4_QWEN_Q6_Q8K_PACKED_WEIGHT_WORDS_BENCH_ONLY` is the current baseline
mode), `ds4.c` selector gate, Makefile shader lists.

**Gate.** Exact-shape microbench ≥1.10× vs the current packed-words kernel at
[6144,2560] (and the [2560,6144] control shape); in-graph
`batch_gdn_m1_ssm_out` drop; fixed-token A/B; GDN reference test and
max_abs/RMS within the GDN tolerance; no prefill regression (the ssm_out
WMMA path is prefill-only and must stay untouched).

**Expected.** 1.13–2.7 ms/token.

## 5. Ordering and budget

All four backlog items are closed.  The deferred items (§6) are the
remaining measured opportunities; the shared expert is the largest anomaly
outside the closed set.

One item per campaign: microbench → in-graph marker → fixed-token A/B →
promote with an env rollback only if green; update the corresponding handoff.

## 6. Deferred (not in this backlog)

- **Shared expert** — **promoted** as the Q8_K gate/up activation chain
  (gate_up 4.61 → 1.54 ms/token, 2.13× on the shared total, fixed-token
  14.66 → 15.37 tok/s, byte-identical 2-prompt × 4-context trajectories;
  int8 activation tolerance documented).  Audit + discarded experiments in
  [HANDOFF-2026-09-10-qwen-shared-expert-audit.md](HANDOFF-2026-09-10-qwen-shared-expert-audit.md);
  promotion in
  [HANDOFF-2026-09-10-qwen-shared-q8k-gate-up.md](HANDOFF-2026-09-10-qwen-shared-q8k-gate-up.md).
  Remaining follow-up: the batch/prefill fused shared path measured ~4.8×
  slower than non-fused — separate gated campaign.
- **Routed MoE**: the "IQ2 native parity" conclusion was measured at
  mismatched boundaries; re-measure with `qwen_native_gdn_hc_truth` noop
  calibration before reopening.  IQ4_NL down keeps a directional 1.1–2.2 ms
  opportunity.
- **QSA projection/indexer/select** (≈5.2 ms/token combined) — frozen.
- **Logits** 3.40 ms at ≈105 GB/s — at roofline, do not touch.
- **GDN QKV/control/recurrence, HC down/up** — at or above same-contract
  llama; do not reopen.

## 7. Anti-goals

- Do not change the promoted split-K numerics policy or the QSA
  projection/indexer/selector/out contracts in these four items.
- Do not force prefill WMMA/col4 into M=1.
- Do not run two model processes concurrently; always take the session
  snapshot before a Vulkan run.
- Do not promote on microbench alone: the fixed-token A/B and the
  per-item correctness witness are required.

## 8. Reference

- Per-stage evidence: `HANDOFF-2026-09-10-qwen-gdn-hc-audit.md` §3/§4/§6.
- QSA consumer differential and split-K promotion:
  `HANDOFF-2026-09-10-qwen-qsa-consumer-differential.md`,
  `HANDOFF-2026-09-10-qwen-qsa-splitk-campaign.md`.
- Native llama truth harness: `tools/qwen_native_gdn_hc_truth.cpp`
  (qkv/gate/ssm_out/hc/gdn/qsa modes, noop boundary calibration).
- QSA split-K microbench: `tests/test_qwen_vk_microbench.c::bench_qsa_splitk`.
- Artifacts: `docs/handoffs/artifacts/qwen-gdn-hc-audit-20260910/`,
  `docs/handoffs/artifacts/qwen-qsa-consumer-differential-20260910/`.
