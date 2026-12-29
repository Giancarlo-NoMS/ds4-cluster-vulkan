# Qwen3.8-Flash-Next MTP on Vulkan: implementation plan

Status: design only, audited 2026-09-16 against the worktree frozen by the
**2026-09-17 pre-MTP baseline**. No runtime changes or GPU experiments were
performed for this plan. This document supersedes the old MTP prerequisites
in `plan_qwen.md`; it does not reopen any closed target optimization campaign.

> **Update 2026-09-18 (first-decode root cause fixed).**  The pre-phase-8
> blocker was the M=1 GDN decode recurrence (`qwen_vulkan_gdn_recurrence`)
> re-running the in-place Q/K RMS prepass in a value-head block loop and
> passing the full `z` pointer to every block.  One-line condition fix; the
> MTP basic coding test went from 0/256 cycles accepted to **118/138
> proposals accepted** at K=1 single node, with MTP-OFF/K=1 stdout
> byte-identical.  Evidence, bisection and residual deltas:
> `docs/handoffs/HANDOFF-2026-09-18-qwen-vulkan-first-decode-fix.md`.
> **Phase 8 is unblocked.**  Remaining known gap before bit-exact VERIFY:
> the M=1-vs-batch MoE kernel/route delta (~8.5e-4/layer; §11 phase 6b).
> The frozen pre-MTP baseline must be regenerated on the corrected decoder
> before phase-8 measurements (§10.1 item 7).
>
> **Phase 8 first results (2026-09-18).**  Coding fixture N=256: single
> K=1 118/138 accepted / 11.71 t/s (OFF 14.76), K=4 181/75 / 8.47 t/s;
> EP K=1 120/136 / 11.73 t/s (OFF 14.45), K=4 186/70 / 9.45 t/s; every
> cell byte-identical to its MTP-OFF control.  The qualified phase-6b band
> tier gives only 1–3%; the verifier is still ≈ M full decode passes
> (67.8 ms/token decode, M=5 verify 326 ms).  §12 promotion is therefore
> gated on the batched small-M verify (group-batch VERIFY pass with replay,
> then snapshot-capable recurrence) and an M=1-equivalent batched MoE.
> Measurements and the ranked kernel roadmap:
> `docs/handoffs/HANDOFF-2026-09-18-qwen-mtp-phase8-first-results.md`.
> Corrected goldens are regenerated under
> `baseline-pre-mtp-20260918-corrected/` (FREEZE.txt + 8 single/EP cells,
> coherent outputs, corrected binary `f24e03995dce37c4…` on both ranks).
>
> **Update 2026-09-18 (batch-verify lever closed, negative).**  The
> group-batch VERIFY pass with prefix replay was implemented, A/B tested and
> removed.  It diverges from the M=1 path on the first verify row (524 vs
> 4045) and K≥2 stops at EOG after 21 tokens; even ignoring exactness it is
> only 0–8% faster per verify row (M=2 146.9 ms vs 142.9 ms; M=5 317.1 ms vs
> 344.6 ms) and the partial-acceptance replay adds ~78 ms/cycle.  At M≤5 the
> 512-expert top-10 MoE gives ≈1.05 selections/expert, so batched rows cannot
> amortize expert weight reads; the exact tier's 68.9–73.5 ms/row ≈ decode
> (67.8 ms/token), and perfect acceptance with a free draft still gives
> 71–73 ms/output.  Single-node phase 8 stays default-OFF; the batched
> small-M kernel roadmap items are not justified by throughput.  Evidence:
> `docs/handoffs/HANDOFF-2026-09-18-qwen-mtp-batch-verify-negative.md`.
>
> **Update 2026-09-18 (lever reopened with measurement).**  The
> `AUDIT-2026-09-17-qwen-mtp-performance-recovery.md` showed the rejected
> experiment exercised the prefill group executor, not a per-primitive
> small-M verifier.  The band executor was instrumented and GPU-profiled:
> at M=2 the exact qualified verify is 123.5 ms GPU / 136 ms host, split
> routed MoE 36.9%, QSA+recurrence 26.6%, GDN frontend+HC attn 24.2%, head
> 5.8%, HC FFN 5.8%, PLE 0.5%.  The dense families still dispatch
> per-token kernels at M=2..5 (the token tiles start at 8/16/32), so they
> scale linearly; TM=2..5 tile variants, shared/routed separation and ssm_out
> banding are the reopened first implementation steps.  Profile evidence:
> `docs/handoffs/HANDOFF-2026-09-18-qwen-mtp-verify-family-profile.md` and
> `docs/audits/artifacts/qwen-mtp-performance-20260917/verify_family_profile.json`.
>
> **Update 2026-09-18 (Q4_K TM=2 head, first small-M kernel).**  A dedicated
> two-token Q4_K x Q8_K kernel for the exact target head is in tree behind
> `DS4_QWEN_Q4_TM2` + the `head-exact` verify policy: per-row arithmetic and
> cluster reduction copied from the M=1 rows4 packed-act kernel, one weight
> load reused by both token columns.  CLI stdout is byte-identical to the
> exact tier (repeatable) and the kernel A/B on real bands reports
> 0/248320 differing logits on both rows.  Head GEMV 7.055 → 5.29 ms and
> whole verify 124.0 → 122.45 ms GPU per M=2 window (≈1.56 ms/cycle).
> Open: the new `phase6b m2 head-exact` differential failed once
> (`logits_max=10.3`, 1 top mismatch) against the A/B evidence; classify it
> before TM=3..5 work.  Evidence:
> `docs/handoffs/HANDOFF-2026-09-18-qwen-mtp-q4-tm2-head.md`; resume prompt:
> `docs/handoffs/PROMPT-2026-09-19-qwen-mtp-q4-tm2-resume.md`.
>
> **Update 2026-09-19 (Q4_K TM=2 head contradiction closed; HC Q8_0 TM=2).**
> The open `phase6b m2 head-exact` failure was a **stale test binary**: the
> test target had not been rebuilt after the final `ds4.c`/SPIR-V edits, so
> it contained an older `ds4_mtp_test_hooks.o`; with
> `make vulkan-shaders && make vulkan-incremental -j1 && make
> tests/test_qwen_mtp_session -j1` the full suite passes with
> `DS4_QWEN_Q4_TM2=1` (rc=0, `m2 head-exact pass=1`, 71 A/B lines all
> `bad=0/248320`) and the relinked `ds4` is byte-identical
> (`4f6c17f68d356aa2`).  The second small-M family is implemented: a
> dedicated two-token **Q8_0 HC down/up** kernel
> (`vk_matvec_q8_0_tm2.comp`, explicit entry
> `ds4_gpu_matmul_q8_0_tm2_tensor`, env `DS4_QWEN_HC_TM2=1`, inject still
> exact M=1).  Phase6b has a new isolated **M=2 hc** differential (pass),
> CLI stdout is byte-identical across five cells, and the GPU profile shows
> `batch_hc_down` −1.7…−2.1 ms, `batch_hc_up` −1.4…−1.6 ms and the whole
> verify 122.49 → **119.40 ms** on the head-TM2 tier (≈21.5 ms left to the
> K=1 +10% budget).  One transient pre-kernel `target-only invariance`
> flake was observed and recorded.  The next family (P1.1) is also done:
> a `share` verify policy keeps the **routed MoE exact M=1 per row** and
> runs the **shared expert once for the whole band** with the M=1 Q8_K
> gate/up contract (`qwen_moe_tensor_routed_only` +
> `qwen_vulkan_moe_shared_batch(..., m1_exact)`); phase6b has `share-exact`
> M=5 and `m2 share` differentials (both pass, `qualified=0x3d`), CLI
> stdout is byte-identical, `vf_moe` drops 2.0 ms and the full exact tier
> (`full-exact`: share+HC+head TM=2) measures **116.68 ms** (≈18.8 ms
> left).  The next family is also done: a dedicated **Q5_K × Q8_K TM=2**
> tile for the GDN frontend QKV/control projections
> (`vk_matvec_q5_k_q8_k_tm2.comp`, env `DS4_QWEN_Q5_TM2`, band-only
> explicit entry, isolated `m2 conv` differential pass), byte-identical
> stdout, `batch_gdn_qkv_projection` 14.2 → 10.1 ms, `attn_gate_q5` 7.0 →
> 4.4 ms, `vf_dense1` −6.7 ms; the full tier with all three TM=2 switches
> measures **109.84 ms**.  The **P1.3 ssm_out split** is also done: the
> band keeps the exact per-row decode recurrence and defers the ssm_out
> projection to one small-M chain (`DS4_QWEN_GDN_SSM_OUT_BATCH=1`) with a
> dedicated **Q6_K × Q8_K TM=2** tile (`DS4_QWEN_Q6_TM2=1`); isolated
> `m2 conv` differential passes, stdout byte-identical,
> `batch_gdn_recurrence` 18.2 → 5.9 ms + batched `batch_gdn_ssm_out`
> 5.8 ms, `vf_attn` −6.5 ms; the full tier (`full-exact` + four switches)
> measures **103.3–103.7 ms** (≈5.8 ms left to the K=1 +10% budget).
> The **QSA frontend projection pre-pass** (`DS4_QWEN_QSA_PROJ_BATCH=1`,
> audit P4 first step) is also done: the band runs the five QSA projections
> once (attn_q Q5_K TM=2; Q6_K/BF16 batched) while the per-row node keeps
> split/norm/RoPE, cache writes, selector and attention; isolated `m2 conv`
> differential passes, stdout byte-identical, `vf_attn` −3.2 ms, full tier
> **100.3–101.0 ms** (≈2.4–3.1 ms left).  The **QSA output projection** is
> also deferred to one batched chain (`DS4_QWEN_QSA_OUT_BATCH=1`,
> `batch_qsa_out` 2.6 → 0.06 ms, `vf_attn` −1.7 ms); with all six switches
> the full tier measures **99.5–100.1 ms**, i.e. the K=1 +10% verifier
> budget (97.9 ms) is reached within run dispersion (~0.6 ms), everything
> bit-exact.  A MoE **router band pre-pass** was also implemented and
> qualified bit-exact (`DS4_QWEN_MOE_ROUTER_BATCH=1`) but measured
> **negative** (per-row F32 rows4 dispatches already run at ~110 GB/s; the
> shared-LDS tile is slower per byte), so it stays opt-in/inert — recorded
> per the hard-stop rule.  A **Q6_K x F32 TM=2** tile
> (`DS4_QWEN_Q6_F32_TM2=1`, QSA attn_k/v + the single GDN Q6 gate) is also
> bit-exact but marginal (−0.13 ms on the gate, ≈−0.18 ms total), likewise
> opt-in.  Final GPU tier: **99.3–100.3 ms** vs the 97.9 ms budget.  A host-side
> find closed a large hidden cost: the PLE table (26.8 GiB IQ4_NL) lives on a
> **btrfs zstd:1** filesystem and every cold row `pread` decompressed a 128 KB
> extent; `qwen_ple_read_rows_direct` now uses its worker pool for small
> batches too (1 → 8 threads), `vf_pleprep` 9.16 → 5.6 ms/window, cycle
> −2.9 ms, generation 13.40 → 13.70 t/s, prefill +10%.  Follow-ups: an
> uncompressed 26.8 GiB sidecar and `posix_fadvise(WILLNEED)` prefetch were
> **neutral** — the residual is btrfs random-4K latency (~0.26 ms/read), not
> zstd decompression (file removed after measurement).  Honest end-to-end
> position: MTP-OFF 14.76 t/s vs MTP-ON 13.7–14.1 t/s (≈0.93–0.96×); the
> +10% target needs ≤109.5 ms/cycle and the cycle is ~129.7 ms (verify host
> 112.1, draft 11.6, repair 2.8, E[c]=1.778).  Remaining debits: PLE
> random-I/O ~5.6, draft head 675 MB ~7, verify host residual ~7.  The next
> real lever was the predictor head: a **compact shortlist head**
> (`DS4_QWEN_MTP_HEAD_TOPK`, device-resident Q8_0 rows + id map) is now done
> — stdout byte-identical across K=32k/47149/65536/131072/full, acceptance
> intact (E[c] 1.910→1.882), draft 11.8 → 4.9–5.5 ms, best 14.22 t/s
> (0.96× OFF; was 0.93×).  Still ≈8.7 ms/token (~16 ms/cycle) short of
> +10%; remaining debits are the PLE random-I/O floor, the draft residual
> and the verify host/dispatch overhead.  **P4.3 is done** (`DS4_QWEN_MTP_EXPERT_HIST=1`): over
> 1680 (cycle,layer) groups at M=2 the two candidate rows share **3.65 routed
> experts per layer on average** (mean distinct 16.36 vs uniform 19.81; 85.8%
> of groups overlap) — 18× the uniform estimate used by the earlier negative
> handoff.  A routed `m_e=2` specialization is now the largest identified
> verifier opportunity (up to ~5-6 ms/cycle before overhead), keeping `m_e=1`
> experts on the exact M=1 path.  **P3.1 (device MoE reduction) is also done**
> (`DS4_QWEN_MTP_MOE_DEVICE=1`, new `vk_mtp_moe_reduce.comp`): draft −0.4 ms,
> stdout identical, full suite rc=0.  **Clean measurement (no profiler
> envs): MTP ON 15.5–15.6 t/s vs OFF 14.76 = 1.05–1.06×**, a net win for the
> first time; the profiler envs themselves cost ~10%.  The +10% target needs
> ≈16.2 t/s; ≈4.5 ms/cycle remain (PLE I/O floor, routed m_e=2, P2 state
> copies).  Evidence:
> `docs/handoffs/HANDOFF-2026-09-19-qwen-mtp-q4-tm2-closure-hc-tm2.md` §2k/§2l.
>
> **Update 2026-09-19 (P2 direct state banks reach the +10% target; P4.3b
> pair batch recorded neutral).**  `DS4_QWEN_MTP_STATE_BANKS=1` implements the
> audit P2: the verify band's recurrence now runs **once per recurrent layer
> for the whole band** and writes `B_1..B_M` straight from registers into
> `m_rows+1` selectable destination banks
> (`vk_gdn_recurrence_snap.comp` + `ds4_gpu_qwen_gdn_recurrence_snap_tensor`);
> `qwen_mtp_tx_select(c)` switches the live state by **view repointing**
> (no B0 capture, no per-row state copies, no restore copy; only the small
> conv/PLE histories and host metadata move).  `snapshot_band=0` in the
> phase6b timing sweep and the full suite is rc=0 with `qualified=0x3d` and
> every M=2..5 differential bit-exact; CLI stdout byte-identical.  Paired
> OFF/ON (N=128, no profilers): OFF 14.60/14.55 t/s, ON **16.63/16.67 t/s**
> (E[c]=1.8824, 60.0 ms/token) = **1.142× (+14.2%)**, i.e. the +10% product
> target is met.  The P4.3b routed union batch (`DS4_QWEN_MOE_PAIR_BATCH=1`,
> device union rowlist + two-token IQ2_XS/IQ3_XXS pair kernels) is bit-exact
> (`m2 share R_max=0`) but **neutral/negative** in the clean A/B (120.93 vs
> 119.43 ms/cycle): the ~3.65 duplicated experts/layer were already
> L2-resident and only the weight decode is saved, which the extra dispatches
> eat — recorded per the hard-stop rule and left opt-in/inert.  P3.3/P3.4 and
> the PLE io_uring floor are documented as deferred with rationale.  Evidence:
> `docs/handoffs/HANDOFF-2026-09-19-qwen-mtp-state-banks-pairbatch.md`;
> artifacts `statebanks-*`, `paired-*`, `pairb-*`.
>
> **Update 2026-09-19 (P5 EP band verifier + direct banks + K policy).**  The
> qualified small-M band tier now runs on the EP pair: the single-node
> rejection in `qwen_vulkan_executor_eval_verify_band` is gone, the MoE step
> takes an EP branch (`qwen_vulkan_moe_verify_rows`: exact local per-row
> routed+shared chain plus exactly one `qwen_vulkan_moe_tp_exchange_batch` per
> layer for the whole band), and the head mirrors the phase 7b vocab split
> (per-rank half view + transaction merge).  P2 direct banks
> (`DS4_QWEN_MTP_STATE_BANKS=1`) also work per rank (worker commit repoints
> `dst_bank[c]`), cutting EP verify 108 → 97–98.5 ms/cycle.  EP coding fixture
> N=128: OFF 15.14/15.27 t/s, **K=1 band + direct banks 18.01/18.22 t/s
> (1.191×)** with E[c]=1.939, and every K=1..4 output byte-identical to EP
> OFF; K=2/3/4 fall to 12.88/11.66/10.87 because the marginal verify row
> costs 124–134 ms/token, so the EP K policy is K=1.  Gates stay at 48 FFN
> exchanges/cycle and zero draft gates.  The audit's commit-overlap
> optimization was measured (0.4–0.6 ms/cycle mean) and deliberately not
> implemented.  Incident recorded: the first direct-bank EP run hard-hung the
> worker after 30 clean cycles (no kernel fault lines); after a power cycle
> two direct-bank runs were clean, so the path stays opt-in pending the
> official matrix.  Evidence:
> `docs/handoffs/HANDOFF-2026-09-19-qwen-mtp-p5-ep-band.md`; artifacts
> `docs/handoffs/artifacts/qwen-mtp-p5-20260919/`.
>
> **Update 2026-09-19 (official EP matrix — promotion verdict).**  All 18
> paired cells (coding, enso, instruction, 2k-128/256, 8k-gen-128/256) ran
> with the promoted policy on both ranks; every ON cell is byte-identical to
> its paired OFF and to the corrected pre-MTP EP golden, with the 8k EOG at
> 22 tokens reproduced and zero worker-down events.  Measured ratios:
> coding **+19.1%**, instruction **+14.6%**, 2k-128 **+8.9%**, 2k-256
> **+9.9%**, enso (64-token output) **−6.4%**, 8k-gen **−11%**.  The 8k loss
> is acceptance (E[c] 1.57) plus verify/draft growth with context; the enso
> loss is the per-cycle overhead on a short output.  Per §12 the workload
> regression blocks default-ON, so **MTP stays default-OFF/opt-in** and the
> EP band + direct-bank verifier remains the measurement tier; K stays 1.
> Summary: `docs/handoffs/artifacts/qwen-mtp-p5-matrix-20260919/MATRIX-SUMMARY.md`.
>
> **Correction 2026-09-19 (teacher-forcing OFF inflated the matrix).**  The
> `DS4_MTP_SPEC_DISABLE=1` OFF still loads and primes the predictor (audit
> §4.5): `qwen4exp_cpu_eval_token` and the prefill batch call
> `qwen_mtp_session_prime_rows` whenever a predictor exists.  The true
> pre-MTP control (no `--mtp`, runner `MTP_OFF=1`) is much faster: 2k-128
> **15.80 t/s / prefill 64.2 t/s** vs TF-OFF 13.95/48.9 and ON 15.21 →
> corrected 2k ratio **0.963×**; coding-128 single-node pure OFF **15.20**
> vs ON 16.65 → corrected **1.096×**.  The prime costs ~5 ms per prefill
> token and ~8 ms per ordinary decode token.  Therefore the promotion
> verdict must be recomputed against the pure OFF, and the disabled mode
> must stop paying the prime (P0.1).  Next-session prompt:
> `docs/handoffs/PROMPT-2026-09-20-qwen-mtp-remaining.md`.

## 1. Architecture decision and authority

Implement a separate, leader-local Q8_0 predictor, then a **layer-major,
transactional target verifier with M = K + 1 rows**. Preserve a target state
checkpoint for every possible committed prefix. In EP, each rank evaluates
all M target rows through one layer before proceeding to the next layer;
routed experts and split shared expert contribute to **one FFN exchange per
layer for the entire batch**. Prefix commit is local state restoration, with
one leader decision shared by both ranks, and no target replay in the mature
hot path. MTP stays additive and default-OFF.

K means the number of speculative proposals, excluding the known target
token starting the cycle. Thus K=3 means M=4; do not copy Metal's `depth=3`
label, which means three verify rows and only two proposals.

Authoritative local documents:

- [Official baseline](docs/handoffs/BASELINE-2026-09-17-pre-mtp.md).
- [Latest session](docs/handoffs/SESSION_STATE-2026-09-17-qwen-fast-ring-staging.md)
  and [staging handoff](docs/handoffs/HANDOFF-2026-09-17-qwen-fast-ring-staging.md).
- [Boundary accounting](docs/handoffs/HANDOFF-2026-09-17-qwen-distributed-boundary-latency.md).

Keep target EP 50/50, shared split ON, vocab split ON, fast ring 4,
FAST_MAX_ROWS=64, WC/MOVNTDQA staging ON, and GTT-only
`DS4_VK_MEM_NO_DEVICE_LOCAL=1`. Dense QSA/GDN TP stays OFF, TP-expert stays
frozen, and target weights/quantization and production kernel defaults stay
unchanged. No reduced-vocabulary MTP in the initial milestones.

The baseline binary is
`412b5f7afc02bde6cf7e4e28d4faad7875d4e698bd269a4bd4c45d9150c148b3`;
preserve `ds4.pre-mtp-baseline.bak`. HEAD is
`c50e4d40e1b5896e818b8ad5d68d5265b0e24a6b`; the uncommitted worktree,
not HEAD alone, is the implementation reference. Audited file SHA256s:

| File | SHA256 |
|---|---|
| `ds4.c` | `e452b0f63302bead85bca95c5bd2595b99722c7a79592bd2c792717f02b8eb45` |
| `ds4_vulkan.c` | `832fc29dd3ce4d63afda7221914f44236900bdc89c3093fd2d245a266b5975e7` |
| `ds4_tp.c` | `04f7ce24f5b3dc549848c2f7f866f084df5c6833e1ef71b8be9b43d707023b84` |
| `ds4_qwen4exp.c` | `453d1f674e57d672d95244d2e09d30022a78d1861f5d3823feb2da10b56b156d` |
| `ds4_qwen4exp.h` | `da299cec8a1f7e7d88f5256c9442eaae5e6a8ac7e7d01d741885cd8313240a5d` |
| `ds4_cli.c` | `387918c57722bf7597e8b88d71e9f866ff492c218092b17f2e32e6b8c47acd8e` |

### 1.1 Online reference audit

[antirez/ds4 PR #991](https://github.com/antirez/ds4/pull/991) was merged;
audit the pinned PR head `ccea7688276a9da8fc1453b13dad3e5c1c044ce2`, not its
deleted/previously force-pushed branch. Merge commit:
`f06d3ebd52942ed1fa400dcc4c74fa1dea38359e`.

Relevant [pinned ds4.c](https://github.com/antirez/ds4/blob/ccea7688276a9da8fc1453b13dad3e5c1c044ce2/ds4.c)
symbols are `weights_bind_qwen4_layer`, `qwen4_ref_mtp`,
`qwen4_graph_mtp_steps`, `qwen4_graph_mtp_chain_step`,
`qwen4_graph_state_copy_set`, `qwen4_graph_state_swap[2]`, and
`ds4_session_qwen4_spec_cycle`. They establish stream feedback before the
final HC mixer, separate predictor cache position, teacher-forced cache
repair, and recurrent/PLE prefix snapshots. Its special three-row verifier
uses narrower attention sub-batches for numerical consistency. Do not port
its graph layout, hardcoded depth, state swapping, or target kernel choices.
The [Metal bindings](https://github.com/antirez/ds4/blob/ccea7688276a9da8fc1453b13dad3e5c1c044ce2/ds4_metal.m)
expose predictor staging and stream combination separately.

[local-llm #158](https://github.com/evanwtf/local-llm/issues/158) is a warning
about reference provenance and measurement: architecture spellings changed,
published MTP comparisons were not consistently paired, and ordinary
sampling acceptance could change output distribution. Its historical
open-PR status is superseded by the merge above. Adopt neither its throughput
numbers nor the reference's opportunistic stochastic acceptance as a local
correctness claim.

Cross-check: [vLLM predictor source](https://github.com/vllm-project/vllm/blob/main/vllm/models/qwen4_exp/nvidia/mtp.py)
independently uses a full-attention predictor, disables PLE there, normalizes
the flattened HC hidden input, and returns both collapsed head input and
unmixed multi-stream feedback. It also has optional index sharing; this plan
does not adopt that optimization. Upstream `main` is corroboration only;
the pinned Metal source plus supplied GGUF and local target define this plan.

## 2. GGUF inventory, compatibility and loader

File:
`/home/terminator/ai_models/Qwen3.8-Flash-Next/mtp-Qwen3.8-Flash-Next-Q8_0.gguf`.
Measured SHA256:
`cd87e5d1a4dadaeed63e35929f3b2f28d13e081b4cd32e00f2835095ec09351e`.
GGUF v3; **34 tensors, 51 metadata entries, 4,137,429,120 file bytes**.
Directory ends at 10,946,670; data starts at 10,946,688 (32-byte alignment).
Tensor payload is **4,126,482,432 bytes = 3.843086 GiB**:
21 Q8_0, 11 F32, 2 BF16. The filename does not mean every tensor is Q8_0.
Inventory reproduced with existing `tests/qwen4exp_gguf_inventory --metadata
--names`; metadata values and tokenizer equality additionally read directly
from the GGUF header without model execution.

### 2.1 Exact graph metadata

All keys below have prefix `qwen4exp.`. Scalars are UINT32 unless noted.

| Key | Value |
|---|---|
| `block_count`; `nextn_predict_layers` | 49; 1 |
| `context_length`; `embedding_length` | 262144; 2560 |
| `attention.head_count`; `attention.head_count_kv` | 24; 2 |
| `attention.key_length`; `attention.value_length` | 256; 256 |
| `rope.dimension_count` | 64 |
| `rope.dimension_sections` | INT32 array `[11,11,10,0]` |
| `rope.freq_base` | FLOAT32 10000000 |
| `attention.layer_norm_rms_epsilon` | FLOAT32 1e-6 |
| `expert_count`; `expert_used_count` | 512; 10 |
| `expert_feed_forward_length`; `expert_shared_feed_forward_length` | 640; 640 |
| `hyper_connection.count`; `hyper_connection.low_rank` | 4; 320 |
| `ssm.conv_kernel`; `ssm.state_size`; `ssm.group_count` | 4; 128; 16 |
| `ssm.time_step_rank`; `ssm.inner_size` | 48; 6144 |
| `full_attention_interval` | 4 |
| `attention.indexer.head_count`; `attention.indexer.key_length`; `attention.indexer.top_k` | 4; 128; 2048 |
| `attention.compress_ratios` | INT32 array, 49 entries: `[0,0,0,4]` repeated 12 times, then `0` |

`general.architecture="qwen4exp"`, `general.type="model"`,
`general.name="Ckpt_Q38"`, `general.size_label="512x1.4B"`,
`general.file_type=7`, `general.quantization_version=2`.
`general.sampling.top_k=20`, `.top_p≈0.95`, `.temp=1`; these are metadata,
not permission to override the target sampler. Remaining descriptive keys:
`general.license="other"`, `general.license.name="qwen-community-1.0"`,
`general.license.link="LICENSE"`, `general.tags=["image-text-to-text"]`.

Tokenizer keys: `tokenizer.ggml.model="gpt2"`, `.pre="qwen35"`,
`.tokens` STRING[248320], `.token_type` INT32[248320],
`.merges` STRING[247587], `.eos_token_id=248046`,
`.padding_token_id=248044`, `.bos_token_id=248044`, `.add_bos_token=false`.
These arrays and scalar values compare **exactly equal** with the target's
first shard. `tokenizer.chat_template` is present but differs; retain the
target's tokenizer/chat template. MTP has no PLE metadata or PLE tensors.

Target is the existing three-shard `Qwen3.8-Flash-Next-UD-Q2_K_XL` model.
All shared graph fields match; expected differences are target block_count=48,
no nextn metadata, and 48 compress entries. Do not require descriptive names,
file quant type or chat templates to match. This is structural/token-ID
compatibility, not a claim that independently quantized embedding/head
payloads are identical. Use the supplied predictor embedding and head.

**Important exception:** the trailing compress entry is zero, but `blk.48`
contains QSA attention/indexer tensors and no GDN tensors. Never select its
layer kind with the target's `(il+1)%4` predicate or interpret this entry as
an SSM layer. The predictor graph contract is explicit QSA, ratio 4 as in the
pinned reference, using its own indexer weights. Validate the 48-entry target
prefix and this known standalone-export tail separately; report the effective
predictor ratio. This exception must be scoped to the supplied standalone
profile, not generalized to arbitrary zero-ratio layers.

### 2.2 Exact tensor directory

Dimensions are GGUF `ne[0], ne[1], ne[2]` (input dimension first), not C
row-major shape notation. Q8_0 storage is 34 bytes per 32 elements; norms
are direct GGUF scale weights, with no additional `+1` at execution.

| Tensor | GGUF dimensions | Type | Payload bytes |
|---|---|---|---:|
| `output.weight` | `2560x248320` | Q8_0 | 675,430,400 |
| `token_embd.weight` | `2560x248320` | Q8_0 | 675,430,400 |
| `blk.48.attn_k.weight` | `2560x512` | Q8_0 | 1,392,640 |
| `blk.48.attn_k_norm.weight` | `256` | F32 | 1,024 |
| `blk.48.attn_output.weight` | `6144x2560` | Q8_0 | 16,711,680 |
| `blk.48.attn_q.weight` | `2560x12288` | Q8_0 | 33,423,360 |
| `blk.48.attn_q_norm.weight` | `256` | F32 | 1,024 |
| `blk.48.attn_v.weight` | `2560x512` | Q8_0 | 1,392,640 |
| `blk.48.ffn_down_exps.weight` | `640x2560x512` | Q8_0 | 891,289,600 |
| `blk.48.ffn_down_shexp.weight` | `640x2560` | Q8_0 | 1,740,800 |
| `blk.48.ffn_gate_exps.weight` | `2560x640x512` | Q8_0 | 891,289,600 |
| `blk.48.ffn_gate_inp.weight` | `2560x512` | F32 | 5,242,880 |
| `blk.48.ffn_gate_inp_shexp.weight` | `2560` | F32 | 10,240 |
| `blk.48.ffn_gate_shexp.weight` | `2560x640` | Q8_0 | 1,740,800 |
| `blk.48.ffn_up_exps.weight` | `2560x640x512` | Q8_0 | 891,289,600 |
| `blk.48.ffn_up_shexp.weight` | `2560x640` | Q8_0 | 1,740,800 |
| `blk.48.hc_attn_down.weight` | `10240x320` | Q8_0 | 3,481,600 |
| `blk.48.hc_attn_inject.weight` | `10240x4` | Q8_0 | 43,520 |
| `blk.48.hc_attn_norm.weight` | `10240` | F32 | 40,960 |
| `blk.48.hc_attn_up.weight` | `320x10240` | Q8_0 | 3,481,600 |
| `blk.48.hc_ffn_down.weight` | `10240x320` | Q8_0 | 3,481,600 |
| `blk.48.hc_ffn_inject.weight` | `10240x4` | Q8_0 | 43,520 |
| `blk.48.hc_ffn_norm.weight` | `10240` | F32 | 40,960 |
| `blk.48.hc_ffn_up.weight` | `320x10240` | Q8_0 | 3,481,600 |
| `blk.48.indexer.k_norm.weight` | `128` | F32 | 512 |
| `blk.48.indexer.k_proj.weight` | `2560x128` | BF16 | 655,360 |
| `blk.48.indexer.q_norm.weight` | `128` | F32 | 512 |
| `blk.48.indexer.q_proj.weight` | `2560x512` | BF16 | 2,621,440 |
| `blk.48.nextn.eh_proj.weight` | `5120x2560` | Q8_0 | 13,926,400 |
| `blk.48.nextn.enorm.weight` | `2560` | F32 | 10,240 |
| `blk.48.nextn.hc_head_down.weight` | `10240x320` | Q8_0 | 3,481,600 |
| `blk.48.nextn.hc_head_norm.weight` | `10240` | F32 | 40,960 |
| `blk.48.nextn.hc_head_up.weight` | `320x10240` | Q8_0 | 3,481,600 |
| `blk.48.nextn.hnorm.weight` | `10240` | F32 | 40,960 |

### 2.3 Loader and ownership changes

1. Add a distinct `DS4_SUPPORT_QWEN_MTP` kind, a Qwen MTP weights binder and
   explicit predictor profile, independent of `ds4_qwen4exp_weights.layer[48]`.
   Keep the target profile at 48 layers. Parse the support GGUF without
   mutating `g_ds4_shape` or invoking target `qwen4exp` validation (which
   requires block_count=48 and target PLE). Extend `support_model_detect`,
   engine support loading/closing, and memory accounting in `ds4.c`.
2. Validate every tensor above: exact name/dim/type, unique names, finite
   scalar norms/router values as appropriate, byte range/overflow/alignment,
   quant block divisibility, and complete tokenizer ID identity. Error on
   missing nextn tensors, wrong base dimensions or unexpected block ID.
   Recognize predictor-only embedding/output as distinct from target tensors.
3. Reuse `--mtp PATH` for explicit activation and add a Qwen-scoped
   `--qwen-mtp-k 1|2|3|4` option (default 1 when explicitly enabled during
   bring-up; K=0/off without `--mtp`). Update `ds4.h`, CLI/options/help and
   `ds4_engine_mtp_draft_tokens` consistently: public cycle capacity is K+1.
   An explicitly requested unsupported combination fails at startup; no
   silent CPU fallback or silently ignored MTP. Initial stochastic requests
   are refused for enabled MTP until §8 ships; ordinary target-only sampling
   stays available. Do not repurpose GLM/DSpark flags.
4. Map the support tensor spans through the Vulkan anonymous/GTT model arena,
   with its own file descriptor and address identity. `ds4_gpu_register_support_map`
   alone only tags a map; it does not load tensor spans. Reuse the support
   mapping lifecycle, then restore the target map/FD for target operations.
   Validate that the largest expert tensor (891,289,600 bytes) never crosses
   an unaddressable arena chunk. No target placement/quantization changes.
5. Q8 embedding entry points already exist (`ds4_gpu_embed_token_q8_0_tensor`,
   `ds4_gpu_embed_tokens_q8_0_tensor`). The current target batch gate demands
   Q5_K embedding; give the predictor its own embedding dispatch. Generic
   Q8_0 matmul, BF16 projection and F32 primitives can be reused.
6. Current Qwen routed MoE only accepts IQ2_XS/IQ3_XXS gate/up plus IQ4_NL
   down; shared fast paths are also target-specific. Add a small predictor
   Q8_0 selected-expert path, using global top-10 routing, all 512 experts,
   Q8_0 gate/up/down and a full Q8_0 shared expert. First oracle may read the
   512 router logits and dispatch 10 existing Q8 matvec views; mature path
   keeps selected IDs/weights and Q8 expert addressing on device. No full
   expert dequantization. Do not route this through target EP ownership.
7. Predictor execution carries an explicit `local/full` ownership context.
   Several `qwen_vulkan_*` helpers consult global TP state, and the generic
   support-map bypass in `ds4_vulkan.c` covers only specific MoE entry points.
   Merely tagging the map does not bypass every target split/helper. Never
   temporarily turn global TP off around draft execution: the gate service
   thread shares those globals. Assert zero target gates during leader draft.

### 2.4 Incremental memory budget

| Allocation | Budget |
|---|---:|
| Predictor tensor arena, no full dequantized copy | 3.8431 GiB |
| Its embedding + output within that arena | 2 × 675,430,400 B |
| Its routed gate/up/down within that arena | 3 × 891,289,600 B |
| Predictor K/V cache, BF16, per context row | 2 × 512 × 2 = 2048 B |
| Predictor index raw F32 + normalized F32 per row | 128 × (4+4) = 1024 B |
| Predictor total persistent cache at ctx=9216 | 27 MiB (3072 B/row) |
| Predictor total persistent cache at ctx=262144 | 768 MiB; allocation still follows requested ctx |
| One target GDN recurrent snapshot, 36×48×128×128 F32 | 108 MiB |
| One target GDN convolution snapshot, 36×3×10240 F32 | 4.21875 MiB |
| One target PLE convolution snapshot, 9×10240 F32 | 0.3515625 MiB |
| One complete recurrent/conv bank | 112.5703125 MiB |
| M=5: start + four intermediate banks; final state stays live | 562.8515625 MiB |
| Five target final HC residual rows, 5×10240 F32 | 200 KiB |
| Five full target logits rows, 5×248320 F32 | 4,966,400 B (half on each EP rank) |

Additional predictor activations, route tables and token/transaction metadata
are bounded by K≤4; inventory their exact allocation sizes at loader-only
bring-up. A prefill residual chunk at single cap 128 is 5 MiB, normally a
view of existing batch residual storage. Budget an initial **≤4.6 GiB extra
resident GTT on leader/single and ≤0.6 GiB on worker** at ctx≤9216, subject
to measured allocator rounding/workspace needs. This is a planning budget,
not a memory measurement. File-backed page cache may transiently add another
~3.85 GiB; report RSS/PSS and MemAvailable separately from GTT to avoid
double counting unified memory. Avoid redundant host full-KV snapshots.

Baseline worker has only ~18 GiB minimum MemAvailable and ~26 GiB GTT;
leader ~58–62 GiB available. Leader-local draft therefore avoids spending
another ~4 GiB on the constrained worker. Do not allocate context=262144
just because that is the GGUF maximum.

## 3. Predictor graph and token alignment

Let target state `S_n` contain exactly tokens `x[0..n-1]`. `R_i` is the
**10240-element, four-stream residual after target layer 47 FFN combine**
for input token `x_i`, before the target output HC mixer. Preserve R on
device; the collapsed 2560-element head input or logits cannot substitute.

Define `D_i(R_i, x_{i+1})` as predictor input at logical/RoPE index i. It
writes its own cache row i and predicts `x_{i+2}`. This index convention
matches the pinned graph; token embedding is shifted by one while the
hidden stream retains index i. Text RoPE uses the same scalar position for
all sections. No vision state is introduced in this phase.

Exact one-step operations (E=2560, H=4, epsilon=1e-6):

1. Read Q8_0 `token_embd.weight[x_{i+1}]` from the predictor file into e.
   Apply weighted RMSNorm over E using `nextn.enorm`.
2. Apply weighted RMSNorm over **all H×E=10240 elements together** to R_i,
   using `nextn.hnorm`. This differs from the per-stream HC mixer norm.
3. Interpret `nextn.eh_proj` as concatenated `[W_e | W_h]`, output E.
   Compute `e_proj = W_e e_norm` once; for each stream s compute
   `R'_s = e_proj + W_h h_norm[s]`. To start, express as five 5120-wide
   projection rows `[e_norm,0]` and `[0,h_norm[s]]`, then broadcast-add.
   Keep both halves in the original Q8_0 layout; do not flatten streams
   into one incompatible 12800-wide projection or repeat a collapsed hidden.
4. Existing HC attention mixer over R', then predictor QSA: Q projection
   12288 contains Q+gate for 24 heads; K/V are 2×256. Split Q/gate with
   the current per-head layout, RMSNorm Q/K by 256, apply 64-channel text
   RoPE, write only predictor KV. BF16 indexer q/k projections, raw index
   keys, norm/RoPE/ratio-4 pooling and top-k use the local QSA contract.
   Visible prefix is exactly predictor rows ≤i. Apply attention scale
   `1/sqrt(256)`, sigmoid output gate and 6144→2560 output projection.
5. HC attention residual combine; HC FFN mixer; global router 512→top10
   with deterministic score/id tie order and softmax of selected logits;
   sum the ten SwiGLU expert outputs, plus sigmoid(shared-router) times
   shared SwiGLU output; HC FFN residual combine. Preserve the resulting
   four streams as predictor feedback. Use routed scale 1.0, as in the
   Qwen selected softmax/reduction (no DeepSeek routing scale).
6. Predictor `nextn.hc_head_norm/down/up` collapse those four streams,
   without inject, then its own `output.weight` projects all 248320 logits.
   Greedy argmax tie goes to the lowest token ID. No `output_norm.weight`
   exists here. Do not use target Q4_K fused argmax for this Q8_0 head.

The MTP block has **no GDN recurrence and no PLE**. Its state is its own
QSA/indexer caches plus position and the feedback stream. Reuse small HC,
norm/RoPE and matmul primitives; parameterize QSA cache slot explicitly.
Passing layer=48 into the target helper produces qsa_slot=12 outside the
12 target cache slots. Give the predictor slot 0 in its separate cache.

### 3.1 Priming and recursive proposals

After target prefill to n, teacher-force D_i with `(R_i,x_{i+1})` for
i=0..n-2, leaving predictor committed length **n-1**. Consume each target
prefill chunk's final residual rows before scratch reuse; carry the last
R/token alignment across chunk boundaries and handle the one-token tail.
No predictor head is needed during priming. Count this cost in TTFT.
One-token prompt needs no predictor priming. Initial one-step tests can use
an empty predictor cache at the beginning of a fixed-token sequence, but
production long-context drafting must not silently start from an empty cache.

At S_n obtain a known target token b from the valid target logits. Produce:

- d1 from D_(n-1)(R_(n-1), b);
- d2 from D_n(predictor feedback from step 1, d1);
- d3/d4 by the same recursive rule, using the same single learned block.

K learned layers are not required. Recursive feedback is proposal-only;
it never replaces target R. Retain d[1..K], their parent chain and (later)
proposal distributions. Stop proposing after a stop token; shorten the
actual K for output/context capacity rather than padding with fake tokens.

After target acceptance, discard recursive predictor rows and teacher-force
the newly committed prefix using true target residuals (§5). This repair
can batch predictor rows without computing intermediate heads, but it is
still a real draft cost. Do not exclude it from the performance denominator.

## 4. Complete state transaction contract

The existing `ds4_qwen4exp_state` is a CPU container. Its checkpoint helpers
serialize GDN state, GDN conv, raw index keys, lengths, tokens and PLE state;
they do **not** alone capture live device KV or a current GPU state mirror.
Full session payload save synchronizes via
`qwen_vulkan_executor_sync_cpu_state` and writes KV separately. It is a
validation oracle, not the per-cycle hot checkpoint.

Public `ds4_session_rewind` resets Qwen state and rebuilds the entire kept
prefix; it cannot serve speculative rollback at 8k. Add a Qwen transaction
API with start, retained-prefix selection, finalize and abort, using
preallocated device banks. The CPU metadata shadow must be explicit.

| State | Owner and current location | Checkpoint / commit / rollback rule |
|---|---|---|
| GDN recurrent S | `gdn_state_gpu`, 36 per-layer views, F32 | Save start; capture each possible row prefix; install selected bank exactly, never invert recurrence |
| GDN causal conv | `gdn_conv_history_gpu/views`, 3×10240 per layer | Capture post-row histories of raw projected QKV; restore selected prefix, not convolved output |
| PLE conv | `ple_conv_history_gpu`, 9×10240 | Snapshot post-row normalized/gated vectors; dilation=3, kernel=4; restore alongside GDN |
| Target QSA K/V | `qsa_cache_k/v_gpu/views`, 12 layers | BF16 production is absolute-row append: retain prefix and reduce visible end; tail can remain physically dirty but must be inaccessible and overwritten before reuse |
| Target raw indexer keys | `qsa_index_raw_cache_gpu/views`, F32 | Same prefix rule; all pooling must use row-specific visible end |
| Normalized indexer cache | `qsa_index_cache_gpu/views`, F32 in default `kv-bf16` mode | Preserve live prefix, invalidate tail; capture/restore layer-valid flags; honor actual cache type in snapshots |
| QSA lengths | CPU `qsa_lengths`, state position; GPU calls use explicit `position+1` | Store committed end separately from verify end; synchronize CPU mirror lengths on commit/save; never use max speculative end for earlier rows |
| QSA selector scores/lists/compact K/V/split-K partials | `qsa_scores/selected/compact_*/split_*`, batch selections | Scratch only; recompute at new frontier; no reuse keyed only by old position; no persistent pooled-block cache in current Vulkan target |
| Hybrid hot/cold cache option | ring hot K/V, demoted cold cells | Initial MTP supports frozen non-hybrid BF16 only. Refuse hybrid at startup; future support requires journaling overwritten hot slots AND cold demotions, not truncation alone |
| Token state | CPU `tokens`, `position`, `ple_history`, `ple_history_len` | Shadow until decision, then call commit only on retained inputs in order; PLE reset sentinel 248044 differs from EOG 248046 |
| Session state | `checkpoint.v/len/valid`, committed pos | Append only retained target inputs; all three lengths agree at public boundaries; no provisional token callback or checkpoint publication |
| Target final hidden | single `hc_residual_gpu`, batch residual ping-pong | Keep start R and every final row R until decision/repair; retain R of last consumed input; separate ownership from reusable scratch |
| Target head result | `s->logits`, `qwen_vulkan_argmax/value/valid`, `qwen_logits_fused`, fused row count, split-ready | Preserve start head, keep per-row head descriptors; install last retained row and its lazy materialization source; invalidate stale scratch flags |
| Predictor cache and feedback | new MTP session state | Separate committed/proposal end, parent IDs, R feedback, K/proposal buffers; roll back recursive suffix and rebuild with true target R |
| Sampling | target/draft RNGs, sampler history/probabilities | Separate streams; save transaction start target RNG, advance only decisions used by retained output; future-row verification must not sample |
| Frontend | generated count, think-repeat history, stop status, chat tokens, printer/output | Only retained output advances these; guard operates in exact baseline order before transaction finalization |
| EP control | session ID, transaction ID, eval_seq, gate sequence, ring slots, arrival/release timelines | Semantic prefix rolls back; transport sequences/timelines NEVER roll back. Drain both ranks before restoring/reusing buffers |
| Profiling/adaptation | proposed/accepted counters, timings, acceptance window | Count attempted work even on rejection; do not pretend wasted work disappeared. Any adaptive K state updates once at finalize |

Cache geometry/type, immutable weights, BDA tables and capacity are not
speculative state. Derived BDA tables must have distinct target/predictor
ownership and be rebuilt if an allocation moves. No allocation/free or
capacity growth is allowed while a transaction or gate references a view.

### 4.1 Checkpoint timing and prefix capture

Before the first predictor proposal, finish the prior public operation,
retain S_n metadata/logits/R and predictor length n-1. Record device start
copies ordered after prior GPU work and before target verify mutation.
No host readback is needed for the recurrent copies. The predictor may run
before the target start copy because its state is disjoint; both belong to
the same transaction ID.

For verification inputs `v=[b,d1,...,dK]`, bank B_c denotes exact target
state after consuming c rows, c=0..M. B_0 is the start checkpoint, B_M is
the live final state, and B_1..B_(M-1) hold intermediate recurrent/conv
states. For each layer independently, capture its state after row c-1.
Layer-major capture assembles complete B_c without running the whole model
again: causality means later rows never affect earlier rows at that layer.

Bring-up captures these banks with per-row recurrent/conv calls and device
copies inside each layer. Mature verifier adds an M≤5 snapshot-capable
GDN recurrence dispatch, preserving the current decode arithmetic, writing
each prefix's register state to its bank. The current persistent prefill
shader stores only the last state: a copy after that dispatch cannot recover
intermediate prefixes. Capture conv/PLE history similarly, either during
their chronological kernels or by copying the correct suffix of saved
history + raw QKV / PLE normalized batch rows. Never reconstruct history
from nonlinear convolved outputs. Keep start banks for abort and frontend
truncation even when all proposals accept.

State restore initially uses device copies to stable live buffers; avoid
pointer swapping until every alias/view and in-flight use is accounted for.
Defer metadata changes and bank release until GPU completion. Any failure
after mutation aborts to B_0 only after queued work/gates drain; device loss
invalidates the session rather than continuing with unverifiable state.

## 5. Greedy cycle and exact acceptance boundaries

The internal verifier takes `(session, transaction, start_pos=n, v, M,
mode=VERIFY)` and returns all M head results plus retained residual rows and
prefix banks. It must **not** call the public session eval M times or commit
all rows like today's prefill routine. Introduce an execution purpose
`PREFILL / DECODE / VERIFY` and explicit result requirements; normal prefill
keeps last-row-only logits and existing commit behavior.

At S_n, b is the known greedy target choice for position n. A verify input
row j produces distribution/logits P_j for the token **after** v[j]. Thus
P_0 checks d1, P_1 checks d2, ..., P_(K-1) checks dK; P_K supplies the next
ordinary target token on full acceptance. b is not checked against P_0.

Let A be the longest prefix of proposals satisfying
`d_i = argmax(P_(i-1))`, with lowest-ID ties, stopping at the first miss.
Set c=1+A. Resolve exactly as follows:

| Outcome | Target state to install | Public consumed/output block | Next pending target token |
|---|---|---|---|
| Reject d1 | B_1, pos=n+1 | b | argmax(P_0) |
| Accept A, reject d_(A+1), 0<A<K | B_(1+A), pos=n+1+A | b,d1..dA | argmax(P_A) |
| Accept all K | B_M, pos=n+M | b,d1..dK | argmax(P_K) |
| Abort before publication | B_0, pos=n | none | original b/head remains valid |

The correction/bonus is **pending**, not yet consumed or returned in this
block. It becomes b of the next cycle. This matches the existing
`eval_speculative_argmax(first_token,...)` input-consumption convention and
gives 1+A outputs per steady cycle without an extra target pass. Do not
emit a bonus and forget it still needs target evaluation, nor evaluate it
twice. Separate API names/fields for consumed inputs and pending output.

All logits after the first rejection are invalid conditionals for the
correct continuation; discard them. Selection of B_c must also select R of
row c-1, the head descriptor P_(c-1), and metadata at n+c. B_0 handles c=0
if cancellation or a stop decision discards the entire cycle.

### 5.1 Predictor repair after c target inputs

Before drafting, predictor rows <n-1 are teacher-forced and committed.
The first proposal wrote row n-1 from true R_(n-1) and known b, so retain it
whenever b is retained. Recursive rows n onward used guessed streams and
must be replaced **even on full acceptance**.

For c≥1, truncate predictor visible length to n, then teacher-force rows
i=n..n+c-2 using verified R_i and the retained successor token x_(i+1).
The predictor committed length is now n+c-1, exactly one behind target
pos n+c. Keep R_(n+c-1) for the next first proposal with its next b.
If c=1 there are no catch-up rows. If c=0 restore predictor length n-1.
Regenerate all selectors for overwritten predictor suffixes. No target
cache writes are permitted during this repair. An optimization can fuse
catch-up with next first proposal only after b is fixed and only with the
same positions and distributions.

### 5.2 Output, stop and lifecycle semantics

The frontend currently evaluates a speculative block before iterating its
tokens for EOS/repeat guard. It can therefore leave session state beyond
what was printed. Fix this for Qwen MTP with a **provisional verified block**:
the owner applies the existing stop/guard policy to a shadow frontend
history, selects final retained count c, and only then finalizes the
transaction and publishes output. An alternative public wrapper may accept
a stop-policy callback; the semantic split must remain verify → choose
prefix → finalize → emit. Keep banks until this choice is complete.

- Cap M by remaining output limit and context room before recording. Near
  the end use smaller K or ordinary decode. Never let speculative padding
  mutate state. An accepted EOG is a boundary decision, not visible text;
  exclude its row from the committed consumed prefix under the baseline
  stop convention. A guessed EOG rejected by target must not stop output.
- Preserve the CLI's exact raw/chat printing and think-mode checks, including
  the current ordering around the last token/limit. Mirror
  `cli_qwen_think_repeat_push` on a shadow guard; commit through the token
  that triggers the guard if baseline consumed it, and discard later rows.
  Tests compare stop token, reason, output count, state position and bytes.
- Ordinary output-limit termination may leave the last visible token
  unevaluated in the baseline CLI. Represent that token explicitly as pending
  at the public boundary, or use the corresponding B_(c-1); continuation
  must evaluate it once. Do not conflate printed length with evaluated length.
- Reset/invalidate drops both target and predictor state and pending tokens.
  Continuation with matching token prefix reuses both frontiers. Edited or
  shorter history follows the existing target rebuild policy outside the hot
  loop, and re-primes the predictor from target residuals.
- Session save is allowed only at a finalized frontier. Extend the versioned
  Qwen payload with predictor identity, position/cache, last target R and
  pending-token/head metadata. Older payloads remain loadable: MTP can be
  marked unprimed and explicitly rebuilt from tokens at the next operation;
  account that as restore/re-prime cost. Do not claim fast continuation from
  an old payload with no final R. Do not serialize in-flight transaction banks.
- Interrupt/cancel before finalize publishes nothing new, restores B_0 if
  healthy, and leaves both ranks synchronized. After finalize, preserve the
  committed frontier and emit only the agreed block. API callbacks/server
  queues must never receive rejected tokens. Scope initial CLI bring-up to
  raw/chat, then route all Qwen session callers through the same contract.

## 6. Batched target verification audit and implementation

**Finding:** the current batch graph can preserve M rows until each EP
boundary. It cannot yet be used directly as a speculative verifier. It
unconditionally commits all input metadata, emits only the last row's head,
has no per-prefix device snapshots and chooses kernels by prefill width.

Source map (line numbers refer to the audited worktree; symbols are stable):

| Subsystem | Existing source / fact | Required verify behavior and gate |
|---|---|---|
| Executor | `ds4.c:qwen_vulkan_executor_eval_batch` (~67552), layer-major loop | Add VERIFY purpose, all-row output/hidden capture and deferred metadata commit; retain one logical batch M=2..5 |
| GDN frontend | `qwen_vulkan_gdn_frontend_batch` (~60292): batched QKV/z/alpha/beta, planar Q/K/V | Verify each row against decode; `plane_tokens` is workspace capacity, not actual M. Preserve existing quantization and stride; capture raw conv histories |
| GDN recurrence | `qwen_vulkan_gdn_recurrence_batch` (~61077), `vk_gdn_recurrence_common.glsl`, prefill/decode/col4 shaders | Causal serial update is valid with existing state. Snapshot each prefix. M=4 activates col4 today: verify must select the proven decode-compatible recurrence until col4 plus snapshots passes exact tests |
| QSA | `qwen_vulkan_qsa_batched_enabled` (~64533) requires M≥16, M≤128 and multiple of 16 | M=2..5 currently runs `qwen_vulkan_full_attention_device` once per row inside the layer. Keep that initial path; n_kv=n+j+1 for row j, never n+M. No whole-model row loop |
| QSA indexer | raw F32 cache; `vk_qwen_qsa_select.comp` pools visible cells, normalizes/rotates blocks | Future rows must not enter partial compression blocks or top-k. Test all n mod 4; selected count=min(n_kv,2051), local deterministic raw-cell order. No need to snapshot score scratch |
| QSA attention precision | scalar decode uses selected compact/tiled/split-K paths depending on depth, BF16 K/V | Retain decode path at each true row depth; test at path thresholds and 2048/2051 boundaries. Do not force the aligned prefill selector or WMMA to fit small M |
| Routed MoE | `qwen_vulkan_moe_batch` (~58098) calls `ds4_gpu_qwen_moe_batch_tensor`; target IQ quants only | Router/selected IDs/softmax per row, then all M local outputs, then one exchange. Verify arithmetic vs each mode's M=1 path; grouping order cannot change routing/ties |
| Shared expert | `qwen_vulkan_moe_shared_batch`; split folded before exchange (~58202) | All M shared partials stay in the same FFN payload. No extra shared gate. Test rank scaling and no duplicated contribution |
| HC | `qwen_vulkan_hc_mix_batch` and `_combine_batch`, rows shaders | Independent rows; preserve per-stream RMSNorm, activation Q8 reconstruction, residual ping-pong and injection layout. Save final multi-stream rows before scratch reuse |
| PLE | `qwen_vulkan_ple_prepare_batch`, `_device_batch` (~63728,63962) | Hash each candidate from committed history + preceding candidates; convolution causal at dilation 3; per-prefix histories required; all rows loaded/staged before recording |
| Output/vocab | batch tail creates `last_output` view (~67860), one argmax; lazy split fetch is one row | Head for every actual row, row argmax for greedy; vectorize local candidates and peer transfer. Keep full per-row logits or immutable head-input descriptors for sampling/debug |
| Mutation | batch tail calls `state_commit_token` for all rows (~67978) | Remove that behavior only in VERIFY mode. CPU metadata is committed from chosen prefix, not from speculative end |
| EP | `qwen_vulkan_moe_tp_exchange_batch` (~62382) publishes `M*2560*4` bytes | Preserve one exchange at each of 48 layers; commands resume with the release-timeline wait before merge/HC consumer |

Small-M acceptance requires numerical qualification, not merely causal
correctness. For a fixed prefix compare each verify row with serial **M=1
production target** logits, hidden, routes, state and KV. Single target and
EP target already have different golden trajectories; EP's oracle is its
own M=1 execution, not single-node bit equality.

If a batched row-dependent primitive differs, use the existing M=1 primitive
for those rows **inside that layer**, keeping M-row MoE outputs until the
single layer gate. This fallback may reduce local arithmetic speedup but
retains synchronization amortization. It is not equivalent to K independent
full-model target calls. Dispatch batching of kernels and batching of EP
exchanges are distinct requirements. Any double-dispatch fallback after a
state-mutating kernel was already recorded is forbidden: validate eligibility
before mutation; otherwise abort the transaction.

Initial correctness tier: GDN conv/recurrence per row with prefix snapshots,
QSA per row, HC/dense/MoE batched only where differential tests pass. Mature
tier: snapshot-capable serial-in-kernel recurrence, qualified small-M dense,
HC and MoE, then optional small-M QSA kernels. No padding to M=16, new
quantization, or unrelated kernel optimization is needed for correctness.

All-row greedy head can initially dispatch the existing head once per row
without a host wait between rows, then perform one readback of M candidates.
Qualification against target M=1 controls must include fused Q4_K argmax
versus materialized-logit paths and lowest-ID ties. Persistent verify head
buffers must not be overwritten by the predictor's Q8_0 head. Add a
row-addressed lazy-logits handle `(transaction,row,valid_width)` so sampling
and debugging cannot materialize the last unrelated scratch row.

## 7. Two-node EP protocol and draft placement

### 7.1 Placement decision

| Option | State / communication / memory consequence | Decision |
|---|---|---|
| A. Predictor only on leader | Full 3.843 GiB weights and private cache on leader; worker waits between target verifications; no draft network or hidden transfer | Initial and intended default |
| B. Predictor replicated | Adds ~4 GiB to worker, duplicate draft work; leader still decides acceptance, and target residuals may differ numerically by rank | No initial benefit; measure only if a specific overlap design needs it |
| C. Distributed predictor | New expert/shared/head splits and draft gates for every sequential proposal; leader/worker target ownership cannot be blindly reused | Defer; requires measured leader draft bottleneck and clear net win |

Worker needs **target prefix banks**, even with A; its GDN/PLE cannot be
restored from the leader's state. Both ranks independently store their own
state after each verify row. Rank-local numerical differences are preserved.

### 7.2 Protocol changes

Existing `DS4_TP_FRAME_VERIFY`, `VERIFY_STEP`, `VERIFY_COMMIT` and
`ds4_session_tp_spec_cycle` serve DSpark/legacy graph state and replay.
Their presence is not Qwen support. Add Qwen-specific, version-negotiated
messages/handler or an explicitly versioned family payload; do not change
legacy frame interpretation. Branch Qwen before the generic
`ds4_session_is_cpu` fallback (Qwen Vulkan currently uses that session family).

Define the following wire contract with bounded lengths and transaction IDs:

1. **Capability/hello:** Qwen verify ABI version, target identity and frozen
   execution options, supported M≤5, prefix-bank support, cache precision,
   shared/vocab split and fast limits. Worker advertises target-verify support
   without loading the MTP file; predictor fingerprint is leader session
   metadata. Reject incompatible peers before any GPU work.
2. **BEGIN_VERIFY:** session ID, monotonic cycle ID, committed position n,
   actual M, full input list `[b,d1..dK]`, requested output mode and execution
   policy ID. Worker validates n against its committed length and reserves
   banks/scratch, replying READY or an error. Neither side may begin gates
   before both are ready. Once qualified this READY can be amortized only
   through a proven failure-safe protocol.
3. Both run the same target VERIFY schedule, layer 0..47. At each layer:
   replicated HC and QSA/GDN → owned routed experts + shared partial for
   **all M rows** → one FFN gate → local+peer merge → HC combine. No ATTN
   gates because dense TP is OFF. At M≤5 payload ≤51,200 bytes, below both
   FAST_MAX_ROWS=64 and 1 MiB; one fragment per gate.
4. **VERIFY_RESULT:** after all target gates and the head finish, worker
   sends M `(global_argmax_id,F32_value)` pairs in one frame for greedy
   (8M bytes plus framing), tagged by cycle/row count. Leader merges each
   with its local half using the existing tie rule. The worker then waits
   in the transaction handler, not the ordinary one-row logits loop.
5. Leader chooses A and applies the frontend stop policy to obtain retained
   c. **COMMIT_PREFIX:** `(cycle,n,M,c,stop/pending disposition)`;
   both restore B_c if needed, truncate visible cache/frontiers, install the
   selected row head and commit c token IDs. Include checksum/position in
   diagnostic builds. Worker replies **COMMIT_ACK** after device restore
   and metadata installation. Only then does leader publish output, release
   banks and start another operation. c=M retains live state, c=0 aborts.
6. Leader repairs the predictor from retained R rows and prepares the next
   proposals. No worker operation is needed for draft or repair. The worker
   remains at the agreed target frontier until the next command.

For stochastic support, extend VERIFY_RESULT with a bounded M-half-logit
transfer or a transaction-row logits request that is serviced **inside**
the verify handler. Current lazy `LOGITS_REQUEST` expects the normal control
loop; injecting it during verify would reproduce the documented bad-frame
failure. Transfer all M halves once initially; optimize later. A 124160-F32
half-row is 496640 bytes; M=5 requires bounded framing, not an oversized
single legacy frame. Count these bytes separately from FFN gates.

RDMA fast ring, slab registration, WC staging, timeline release waits and
merge remain unchanged. `gate_seq`, ring recv slots, transport/eval/cycle
sequences are monotonic attempted work counters; prefix rejection cannot
reuse sequence numbers or undo completed sends. Carry semantic committed
position separately. If either rank fails before READY, abort cleanly;
after gates start, transport failure invalidates both sessions and tears down
the pair. No one-rank replay or attempt to continue a broken ring. Bank
restoration waits for all submitted work and service-thread releases.

### 7.3 Quantitative model and required evidence

Let V=verify cycles, P=proposals, A_total=accepted proposals,
G=actual emitted output tokens, R=replayed **target rows**,
and `a=E[A per verify]`. Away from stops, G/V=1+a.
All formulas use actual ragged M and exclude prefill in decode metrics.

- Mature target FFN gates: **48V** per rank (one logical bilateral exchange,
  not 96); wire has one message each direction per gate. Per output token:
  `48V/G≈48/(1+a)`. Per accepted proposal: `48V/A_total≈48/a`, undefined
  if none accept. These denominators must never be conflated.
- Average rows/exchange: `sum(M_v)/V`; constant K yields K+1. Bytes/gate
  per rank: `10240*M_v` payload; bilateral payload double that. Useful rows
  per exchange: `(V+A_total)/V`. Report wasted verified rows separately.
- Sequential reference/rollback implementation costs `48*(sum(M_v)+R)`
  gates if every row uses a complete target call; batched verify with
  replay costs `48*(V+R)`. It does not meet the mature target until R=0.
- Let W_v be exposed distributed wait in a verify cycle, including the
  chosen control barriers and head handoff. Then wait/output=`sum(W_v)/G`,
  wait/accepted-proposal=`sum(W_v)/A_total`. Measure on leader's local clock;
  do not sum leader+worker waits or subtract timestamps across hosts.

Full acceptance ideal, **not a throughput prediction**:

| K | M | Gates/output | Gates/accepted proposal | Rows/gate | Payload/gate/rank |
|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 24 | 48 | 2 | 20 KiB |
| 2 | 3 | 16 | 24 | 3 | 30 KiB |
| 3 | 4 | 12 | 16 | 4 | 40 KiB |
| 4 | 5 | 9.6 | 12 | 5 | 50 KiB |

At K=3 and a measured a=2, the expectation is 16 gates/output and
24 gates/accepted proposal. With zero accepted proposals it is still
48 gates/output, but four rows of work and draft cost: likely a loss.
If independent conditional accept probability were p, illustrative
`a=p+p²+...+p^K`; use measured survival counts per depth instead of assuming
independence. Aggregate acceptance alone is insufficient to recover a.

Baseline decode is ~63–67 ms/output. The boundary handoffs show that most
service arrival wait is **GPU producer time**, not removable communication;
after WC staging the remaining transport is already small. Therefore fewer
gates do not imply proportional tok/s gains. For each K require
`(draft_chain + predictor_repair + verify + snapshot/restore + control)/
(1+a) < measured target-only ms/output`. Measure W(M) at M=2..5; do not
scale the 1-row transport p50 linearly or reuse pre-WC 56 µs as current truth.

## 8. Acceptance beyond greedy

Ship greedy correctness first. Do not accept a draft because its target
probability is merely high, because it is in top-k, or because it equals
target argmax while the request uses stochastic sampling.

Later, for each proposal d_i sampled from distribution q_i, form target p_i
from verify row i-1 **after the same target temperature/top-k/top-p/min-p,
penalties and masks as ordinary sampling at that prefix**. Accept with
`min(1,p_i(d_i)/q_i(d_i))`. At the first rejection sample the pending
correction from normalized `max(p_i-q_i,0)` over the entire vocabulary;
discard later proposals. On full acceptance sample pending bonus from P_K.
b was already sampled from the target at S_n. The state frontier and
pending-correction convention remain those of §5.

The initial exact stochastic extension can retain greedy draft proposals:
q_i is a point mass at d_i, accept with p_i(d_i); on rejection sample p_i
conditioned on token≠d_i. This is distribution-correct and avoids storing
full q rows. For sampled drafts store or reproducibly reconstruct all q_i
used to draw them, normalized after draft truncation/masks. Do not substitute
the target distribution for q_i or use unnormalized raw logits in the ratio.

Use separate RNG streams for proposal sampling and target/acceptance draws;
only leader owns acceptance RNG in EP. Define zero-probability and near-zero
residual handling in double precision, deterministic ties and finite checks.
History-dependent processors run on committed history + accepted prefix;
discard their speculative copies after rejection. Stochastic token sequences
need not match the target-only output for the same seed because the draw
schedule changes. Validate distribution equality statistically and state
continuation deterministically with fixed sampled token tapes. A true
numerical divergence between verify and M=1 target probabilities is a target
graph correctness issue, not cured by the acceptance formula.

Use toy categorical exhaustive cases (q=p, disjoint supports, point mass,
top-k/top-p truncation), then many-seed short continuations and aggregate
confidence intervals. Greedy goldens remain exact at temperature zero.
Never implement the Metal opportunistic acceptance policy as the default.

## 9. Instrumentation contract

Add low-overhead aggregate counters in a Qwen MTP session stats structure;
one summary per request, optional buffered per-cycle records. Keep target
profile and transport audit costs out of authority A/B runs. Record actual
K/M and mode, not just configured maximum.

| Counter/timing | Definition |
|---|---|
| `cycles`, `proposed_tokens`, `accepted_proposals` | Draft proposals exclude b; accepted proposals stop at first rejection |
| `accepted_emitted_proposals` | Accepted proposals surviving EOS/frontend truncation; separate from raw verifier acceptance |
| `acceptance_ratio` | accepted_proposals / proposed_tokens |
| `accepted_proposals_per_verify` | accepted_proposals / cycles |
| `committed_tokens_per_verify`, `output_tokens_per_verify` | Includes b, excludes pending bonus; actual stop behavior can reduce these |
| `accept_depth[0..K]`, survival counts, first-reject index | Distinguish acceptance-depth distribution from aggregate ratio |
| `draft_ms` | Chain + teacher-forced repair + predictor head + waits; also break out those components |
| `mtp_prefill_ms`, re-prime ms | Separate TTFT/restore cost, never hidden in target prefill rate |
| `checkpoint_ms`, `snapshot_bytes` | Start/prefix bank work; timestamps/bytes include recurrent copies and bank writes |
| `verify_ms` | Whole M-row target completion, all-row head and head exchange; also record GPU stages diagnostically |
| `rollback_ms`, `rollback_count`, `rollback_bytes` | Prefix restore/truncation to ready frontier; full accept normally has no restore |
| `target_passes`, `target_rows`, `target_replay_rows` | Pass=one full logical target traversal; track separately from rows and primitive dispatches |
| `target_passes_per_output`, `ms_per_output`, final `tok_s` | Actual wall and emitted token denominator, with stops/limits recorded |
| `memory_peak`, minimum MemAvailable, faults | Per rank; split weights, caches, banks, scratch, host staging |
| EP `gates`, `fragments`, `rows`, `payload_bytes`, `wire_bytes` | Tag prefill/decode/verify/replay and cycle/layer; report per rank plus logical pair count |
| EP `rows_per_gate`, `bytes_per_gate`, `gates_per_accepted`, `gates_per_output` | Both accepted-proposal and output denominators, undefined ratios explicit |
| EP `distributed_wait_per_accepted`, `/output` | Exposed release/peer/control wait, not total service-thread cycle |
| EP draft idle, READY/RESULT/COMMIT/ACK time and bytes | Make new cycle-control costs visible; do not label worker draft-idle as wire latency |

Use existing GPU stage marks/path counters and `ds4_tp_qwen_big_gate_stats_get`.
Adapt the frozen `parse_gate_subphase.py` for cycle IDs/M and use T4→T5 as
producer arrival, T5→T11 as transport/release, with audit-print time separated.
Record overlap explicitly; don't add overlapping host recording and GPU
execution intervals. Profile start snapshot, per-row bank stores, restore and
predictor repair, which may be material on shared DDR5. No per-gate stderr
prints in throughput authority runs. Verify gate count=48 per full M-row
target pass and zero draft gates in diagnostic traces before claiming EP gain.

## 10. Validation matrix and frozen controls

Use the original artifact directory, without modifying any files in it:

`docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/baseline-pre-mtp-20260917/`

| Fixture | Tokens | ctx / output limit | Required modes |
|---|---:|---|---|
| `prompt-enso.txt` | 21 | 4096 / 64 | Single, EP |
| `prompt-instruction.txt` | 23 | 4096 / 128 | Single, EP |
| `prompt-2k.txt` | 2025 | 4096 / 128 and 256 | Single, EP |
| `prompt-8k-gen.txt` | 8024 | 9216 / 128 and 256 | Single, EP |
| `prompt-8k.txt` | 8008 | 9216 / 128 | Single, EP; immediate EOG control |

Reuse corresponding `goldens/*stdout` and baseline runner manifests for the
exact N/ctx. N=128 and N=256 do not always share a golden; preserve per-mode,
per-limit stop/count checks. The baseline's single/EP mismatch is known;
do not compare EP MTP against a single golden. Baseline frozen 2k generation
is ~14.8–14.9 single / 15.1–15.2 EP; 8k generating is ~14.8 / 14.94.
These historical values locate the control, not replace contemporaneous A/B.

### 10.1 Tests in increasing cost

1. **Header/loader only:** inventory all 34 tensors and metadata; wrong
   shape/type, missing tensor, duplicate name, truncated payload, mismatch
   tokenizer, unsupported block/compress tail, and wrong target family all
   fail explicitly. No GPU inference. Load+unload with MTP disabled allocates
   no MTP state and preserves existing behavior.
2. **Component oracle:** CPU F32/dequantized one-block reference using the
   supplied Q8 weights, then GPU fixed-input comparisons at embedding,
   two norms, e/h projection, HC, QSA, routes, shared/routed, final streams
   and logits. Reuse `ds4_qwen4exp_*_f32` references. Compare 1-step and
   recursive 2/3/4-step draft, and sequential versus batched teacher repair.
   Quantized GPU numerical tolerance must be declared per primitive from
   the existing Qwen conventions; record max_abs/RMS/top1 margin. Do not
   require an external Metal binary with different target quants to match.
3. **State oracle:** for n and candidate list, generate serial target traces,
   saving state after each prefix; separately run verifier and select every
   B_c. Compare GDN and convolution banks, PLE histories/hash rows, visible
   KV/index keys, positions, head validity and next-token continuation.
   GPU-to-GPU copies/restores and serial snapshot variants must be bit-exact.
   For newly batched arithmetic require M=1-equivalent results on the strict
   path; log per-component differences before changing any tolerance.
4. **Adversarial acceptance:** use injected candidate lists obtained from
   target oracle, then corrupt exactly the desired draft position. This
   forces A=0, A=1, ..., A=K, independent of real MTP quality. Do not force
   acceptance of incorrect tokens. Include full acceptance, first rejection,
   late rejection and repeated cycles alternating both. For every c, append
   fixed subsequent tokens and compare fresh/retained target execution.
5. **Boundary cases:** n mod 4=0..3; cache/selector threshold crossings
   2047..2052; small-M QSA path thresholds; PLE dilation/history wrap and
   token 248044; ctx−M through ctx−1; prompt length 1 and prefill chunk tails;
   K reduced at output limit; long prefix plus repeated speculative rejection.
6. **Lifecycle:** reset, invalidate, rewind, matching continuation, edited
   prompt, save/load, re-prime from old payload, cancellation before/after
   verify, allocation failure before recording, EOS at each proposal index,
   rejected EOS, immediate EOG, think-repeat guard firing inside the block,
   maximum output inside a fully accepted block. Assert no invisible committed
   suffix after frontend truncation and no duplicate pending-token eval.
7. **Whole-model greedy:** frozen matrix K=1,2,3,4 against each mode's
   golden and contemporaneous MTP-OFF control. Compare output IDs/bytes,
   stop reason/count/token, and a post-run continuation from the frontier.
8. **EP-specific:** READY rejection, mismatched position/cycle/M/ABI, duplicate
   or stale commit, invalid c, mid-gate error, result/logit framing, consecutive
   partial commits, transport sequence monotonicity, zero draft gates and
   48 verify gates. Compare per-row routing digests/merged FFN in diagnostic
   runs; exercise TCP once for protocol correctness, RDMA for authority.

Extend `tests/test_qwen4exp_state.c`, `test_qwen4exp_vulkan_session.c`,
`test_qwen4exp_gdn.c`, `test_qwen4exp_vulkan_qsa_select.c`,
`test_qwen4exp_hc.c`, `test_qwen4exp_moe.c`, `test_qwen4exp_output.c`,
and `test_tp_verify_protocol.c`; add dedicated MTP loader/graph/transaction
test targets rather than hiding full-model runs in CPU unit tests. Keep
production quants and prompt formatting throughout.

For authority Vulkan runs: source/binary/config **snapshot first** using
`scripts/vk-session-snapshot.sh`; verify one resident model process per node,
pair drained before loading; monitor memory and take dmesg before/after on
both ranks. Stop on GPUVM faults, ring timeout/reset, DEVICE_LOST, ENOMEM,
CPU fallback or nonfinite output. Faulted runs are invalid, never performance
evidence. Reproduce a golden failure on the paired MTP-OFF control before
classifying known baseline flakiness; do not loosen the golden automatically.

## 11. Implementation phases and STOP/GO gates

Each phase is a separate reviewable change. The file names below are intended
work items, not code added by this document. Single-node is the first
correctness oracle throughout phases 0–6. Initial serial speculation is
temporary diagnostic scaffolding and is never a performance promotion.

| Phase | Files / subsystems | Invariant and validation | Performance test | STOP condition | Next dependency |
|---|---|---|---|---|---|
| 0. Freeze and inventory | `tests/qwen4exp_gguf_inventory.c`, new MTP fixture/manifest, baseline references | Reproduce §2 SHA/metadata; archive source diff/hashes, prompts/configs outside frozen directory | None; no model resident | Model/source drift or missing golden; resolve before inference | Loader |
| 1. Loader only | `ds4.c` support detection/binding/open/close, `ds4.h`, help/options, Makefile, loader tests | Load 34 tensors without changing target shape/weights; malformed cases fail; no MTP allocations when OFF | Startup/import time and per-rank allocation ledger only | Missing/incompatible tensor or unsupported ownership, unintended target split change, memory budget cannot fit | One-step graph |
| 2. One draft step | new Qwen MTP graph/helpers in `ds4.c`, reference helpers in `ds4_qwen4exp.c/.h`, `ds4_gpu.h`, `ds4_vulkan.c`, narrowly scoped shaders/SPV | Correct R capture, flattened hnorm, e/h projection, local Q8 experts, own QSA/head; fixed-input CPU/GPU checks and long-context teacher forcing | One-step and priming/head costs; no speedup claim | Off-by-one position, wrong cache layer, any target state mutation by draft, Q8 path falls to CPU | Transaction state |
| 3. K=1 serial target oracle | Qwen transaction metadata/API, device bank allocation/copies, session generation branch, state/session tests | Save S_n, propose one token, serial verify, restore B_1 on miss; full/first-reject cases plus continuation equal OFF | Snapshot/restore micro-timing and bytes, target pass count | Rewind uses whole prefix, missing PLE/KV/head state, frontend count differs | Repeated rollback |
| 4. Rollback/lifecycle complete | session reset/rewind/payload, `ds4_cli.c`, server/session callers, transaction tests | Repeated cycles, stop/limit truncation, reset/save/load/continuation/EOS/guard all retain correct frontier | Restore cost independent of context for recurrent banks; cache truncation O(layers), not O(context) | Any rejected/hidden token leaks, stale logits, cancellation cannot recover | General K |
| 5. K=2/3/4 serial oracle | proposal recursion, teacher repair, bank/capacity handling, MTP tests | Every A=0..K matches serial target and teacher-forced draft; context tails shorten M | Depth-specific draft and repair costs, no product timing claim | Full acceptance incorrectly retains guessed predictor streams, capacities depend on hardcoded depth 2/3 | Batched verify |
| 6a. M-row target verify correctness | `qwen_vulkan_executor_eval_batch` purpose/result contract, all-row logits/R, snapshot APIs, GDN/PLE capture shaders, `vulkan/shaders/gen_spv.sh` and declarations/stubs | M=2..5 vs serial for all rows and all B_c; QSA uses proven per-row layer path; deferred commit | M=2..5 verify cost vs M serial rows; prefix-bank bandwidth | Any target trajectory drift, future-row leak, hidden M1 whole-model loop; remain on diagnostic oracle | Efficient prefix banks |
| 6b. Single-node qualification | snapshot-capable recurrence/common math, small-M kernel selection, strict dispatch policy; unchanged target-only defaults | Frozen single goldens for K1..4; prefix checks bit-exact on strict path; no double mutation fallback | Full single K sweep with draft/repair/verify/rollback and target OFF | No correct batch variant: do not start EP; no speedup: record break-even, retain OFF | EP protocol correctness |
| 7a. EP transaction transport | `ds4_tp.c/.h`, `ds4.c` worker/leader handlers, `ds4.h`, `test_tp_verify_protocol.c` | Versioned READY/VERIFY_RESULT/COMMIT_ACK; no model unit framing tests; Qwen dispatch never enters DSpark state handler | Control RTT/cycle only | Old peer accepted, deadlock on logits, sequence rewound, unbounded frame | EP full graph |
| 7b. EP M-row verifier | Qwen batch executor, row vocab results, per-rank state banks, existing `ds4_vulkan.c` gate audit | K1 first, then K2..4; EP's own goldens; 48 gates/cycle, rows=M, one fragment, zero draft gates; shared/vocab ON | EP K sweep and wait accounting, no throughput authority with audit enabled | Per-row EP exchanges, replay in production path, split drift, memory/fault issue or stale peer frontier | Product/performance campaign |
| 8. Product/performance decision | CLI/server wrappers, runners/parsers/docs; no unrelated target changes | Full matrix and lifecycle tests pass, MTP OFF unchanged, reproducible paired controls | §12, single and EP, fixed K then optional deterministic policy | Any correctness regression; no reliable win means keep feature OFF and report it | Optional stochastic extension |
| 9. Exact stochastic | common sampler/probability helpers, Qwen cycle, per-row split-logit protocol, sampling tests | §8 distribution checks, leader-only RNG, continuation and stop semantics | Matched sampled workloads; include full-vocab transfer and q storage | Distribution mismatch, approximate acceptance or inconsistent processors | Mature optional feature; later reduced vocab requires separate plan |

Phase 6b can add fused prefix writes only after per-row snapshot correctness;
it is a scoped implementation requirement, not a license to retune unrelated
prefill kernels. If fused writes are slower, retain the correct per-layer
row loop and measure the remaining batching benefit. EP adoption requires
prefix restore without full-model replay, regardless of local kernel choice.

## 12. Performance campaign and promotion decision

Spark work motivates MTP3, useful outputs per verification and synchronization
amortization; it does not set the optimum on this system. The
[single-Spark recipe](https://github.com/madeye/qwen38-flash-next-on-dgx-spark)
reports MTP3 with different quants, cache precision, reduced draft vocabulary
and hardware. Take the K sweep and batching ideas; leave its reduced-vocab,
BF16 recurrent-state change and absolute throughput outside this milestone.
Keep a future head interface accepting an optional token-ID map, but implement
only identity/full-vocabulary mapping now.

After all correctness gates, run K=1,2,3,4 independently on single and EP,
using the frozen short/code/2k/8k-generating matrix. Use paired contemporary
OFF/ON runs with the same candidate binary, plus frozen baseline binary
control to detect OFF regressions. At least three paired runs per cell,
alternate order, record every failure/outlier and warmup policy. Avoid
concurrent resident binaries. Keep seed=42/temp=0 for the primary campaign.
Report actual stop-limited generated counts; do not call a 47-token guard
termination a 256-token decode run. Immediate-EOG fixture validates behavior
but cannot provide decode throughput.

Required per-cell report template (fill from runs, no guessed measurements):

| Mode / prompt / N / K / actual M | acceptance | accepted proposals/verify | emitted tokens/verify | draft+repair ms/cycle | verify ms/cycle | checkpoint ms/cycle | rollback ms/cycle | ms/output | tok/s |
|---|---|---|---|---|---|---|---|---|---|
| single or EP; K=1 | measured | measured | measured | measured | measured | measured | measured | measured | measured |
| single or EP; K=2 | measured | measured | measured | measured | measured | measured | measured | measured | measured |
| single or EP; K=3 | measured | measured | measured | measured | measured | measured | measured | measured | measured |
| single or EP; K=4 | measured | measured | measured | measured | measured | measured | measured | measured | measured |

For EP append gates/output, gates/accepted proposal, rows/gate, bytes/gate,
fragments/gate, exposed wait/output and /accepted proposal, control/head
bytes/time, and worker memory minimum. Report median paired speed ratio and
run spread, output/stop parity, TTFT with MTP priming, p50/p95 output latency
(batched delivery is bursty), peak memory and dmesg status. Separate warm
continuation from cold prefill. Include rollback frequency and cost even if
full acceptance is common.

Choose fixed K per mode from correct paired measurements, minimizing total
ms/output across the required workloads, not maximizing acceptance ratio.
K=3 is a required trial, not a preselected winner. Promotion to an optional
supported path requires a repeatable net gain on generating 2k/8k cases,
no unexplained golden regressions and bounded memory. A default-ON decision
is outside this plan: keep default-OFF even after successful qualification.
If a workload loses, report it and keep K=0 available. A later adaptive policy
must be deterministic in correctness runs and count its own decision costs;
do not use timing-sensitive depth changes while diagnosing parity.

## 13. Intended mature architecture

### SINGLE NODE

1. Load unchanged target and explicit predictor; preallocate M≤5 transaction
   banks/workspaces. Target prefill commits S_n; predictor teacher priming
   commits D_(n-1); keep target R_(n-1) and valid next-token head.
2. Select pending b from the target. Begin transaction at S_n/D_(n-1),
   checkpoint metadata/start banks, run K predictor steps with private cache
   and own full-vocab Q8 head. Target state remains untouched by proposals.
3. Execute one layer-major M-row target VERIFY. GDN/PLE capture prefix banks;
   QSA sees its row-causal prefix; preserve all final R rows/head results.
   Synchronize once at the verification result boundary as required for
   acceptance (local dispatch barriers still apply inside the graph).
4. Select accepted prefix and frontend stop boundary; install B_c and the
   matching head/R/token histories. Only finalized output reaches the user.
   Rejected target cache suffix is inaccessible; next evaluation overwrites it.
5. Repair predictor rows with true retained R, restore the one-row lag, retain
   correction/bonus as next pending b, release transaction banks, repeat.
   No full-context snapshot/readback or target replay in the normal cycle.

### TWO-NODE EP + MTP

1. Both ranks load the unchanged EP target, shared/vocab splits and GTT
   policy. Each owns full replicated recurrent/QSA/PLE state and its own
   prefix banks. Only leader loads the Q8 predictor and primes it from its
   target residuals. Both target frontiers equal n.
2. Leader drafts privately; worker waits at target frontier. Leader sends
   BEGIN_VERIFY(n,M,tokens,cycle), both validate readiness and retain B_0.
3. Both execute the same 48-layer M-row graph. **Synchronization boundary per
   layer:** publish `[M,2560]` routed+shared partial → Vulkan arrival timeline
   → existing WC/RDMA fast-ring exchange → release timeline → row-wise sum
   → HC consumer. Exactly one FFN gate per layer, no dense gate and no draft
   gate. Internal row-serial GDN/QSA does not split this exchange.
4. Each computes all M half-vocab results. **Result boundary:** worker sends
   one bounded row-result set; leader merges, verifies acceptance and applies
   stop policy. **Commit boundary:** leader broadcasts retained c; both
   restore their B_c, install metadata/head, drain restore work, worker ACKs.
   Transport timelines/sequences remain monotonic across rejected cycles.
5. Leader publishes only finalized tokens and repairs the private predictor;
   both target ranks now agree at n+c. Next cycle begins from the pending
   correction/bonus, with one batched target verification amortizing 48
   exchanges across 1+A useful tokens. This is the synchronization reduction
   to prove in traces and then measure in paired product runs.
