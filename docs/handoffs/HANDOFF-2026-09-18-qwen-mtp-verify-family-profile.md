# HANDOFF — Qwen MTP: verify-band GPU family profile (2026-09-18)

Executes step 1 of
`docs/audits/AUDIT-2026-09-17-qwen-mtp-performance-recovery.md` §8 on the
exact verify base the audit selected (`qwen_vulkan_executor_eval_verify_band`),
without touching target arithmetic, defaults or the routed-MoE M=1 contract.
This supersedes the "0–8% ceiling" reading of
`HANDOFF-2026-09-18-qwen-mtp-batch-verify-negative.md`: that experiment
tested the prefill group executor, not the per-primitive band executor with
small-M families.

## 1. Instrumentation added (diagnostic, opt-in)

* `ds4.c` band executor (`eval_verify_band`): one `vf_*` host/GPU stage pair
  per family per layer — `vf_prep`, `vf_moeprep`, `vf_shadow`, `vf_pleprep`,
  `vf_embed`, `vf_ple`, `vf_dense1` (HC attn + GDN frontend),
  `vf_attn` (QSA/recurrence per row), `vf_dense2` (HC combine attn + HC FFN),
  `vf_moe`, `vf_tail` (HC FFN combine), `vf_head`.
* `ds4.c` `qwen_mtp_tx_verify_run`: the executor call is wrapped in
  `ds4_qwen_profile_token_begin/end`, so with `DS4_QWEN_PROFILE=1` every MTP
  cycle prints its stage table and the coarse GPU report.
* `vulkan/vk_pipeline.c`: `ds4_qwen_gpu_stage_coarse_name()` now accepts the
  `vf_` prefix in addition to `batch_`, enabling `DS4_QWEN_GPU_PROFILE=1`
  timestamps for the verify families.

All of it is inert without the existing profile envs; the exact tier output
is unchanged (phase suites and CLI parity re-run, see §5).

## 2. Measurement protocol

Coding fixture `prompt-ipv4.txt`, N=32, temp 0, seed 42, single node,
`DS4_QWEN_MTP_VERIFY_BATCHED=hc,ple,conv` (the phase-6b qualified exact
policy), `DS4_QWEN_PROFILE=1 DS4_QWEN_GPU_PROFILE=1 DS4_QWEN_TRACE_MTP=1`,
under `scripts/vk-test-guard.sh`.  Logs: `profile-gpu-k{1,2}.log`,
aggregated by `profile_summary.py` into `verify_family_profile.json`
(artifact dir `docs/audits/artifacts/qwen-mtp-performance-20260917/`).
The coarse report is emitted once per verify window; `vf_*` entries are
top-level and additive, the `batch_*` child markers can nest and are only
indicative.

## 3. Result: where the exact verify time goes

GPU time per verify window (means over 18/14 windows):

| family | K=1 (M=2) | share | K=2 (M=3) | share |
|---|---:|---:|---:|---:|
| `vf_moe` (routed M=1 + shared) | 45.61 ms | 36.9% | 66.71 ms | 36.8% |
| `vf_attn` (QSA + GDN recurrence) | 32.92 ms | 26.6% | 49.24 ms | 27.2% |
| `vf_dense1` (HC attn + GDN frontend) | 29.94 ms | 24.2% | 43.54 ms | 24.0% |
| `vf_head` (output Q4_K per row) | 7.21 ms | 5.8% | 10.54 ms | 5.8% |
| `vf_dense2` (HC combine + HC FFN) | 7.11 ms | 5.8% | 10.00 ms | 5.5% |
| `vf_ple` (batched PLE) | 0.67 ms | 0.5% | 0.97 ms | 0.5% |
| `vf_tail` (HC FFN combine) | 0.09 ms | 0.1% | 0.10 ms | 0.1% |
| **GPU total** | **123.5 ms** | | **181.1 ms** | |

Host wall of the same executor window: 136.1 ms (K=1) / 196.4 ms (K=2);
the gap to the GPU sum (~12 ms) is host dispatch/readback.  `vf_prep` (host)
splits into `vf_pleprep` = 3.68 ms/cycle, `vf_moeprep` = 0.00 ms (the BDA
cache works) and `vf_shadow` = 0.00 ms.

Child markers (K=1, indicative): `batch_gdn_recurrence` 18.2,
`batch_moe_m1_down` 17.6, `batch_gdn_qkv_projection` 14.3,
`batch_moe_m1_gate` 8.7, `batch_qsa_proj` 8.6,
`batch_gdn_control_projection` 8.2, `batch_gdn_control_attn_gate` 8.2,
`batch_moe_m1_up` 7.5, `batch_hc_up` 6.6, `batch_hc_down` 5.7,
`batch_moe_shared_total` 5.5, `batch_moe_m1_router` 4.6 ms.

Key facts for the budget:

* routed MoE is the single largest family and stays M=1 exact: ~20 ms/row
  (39 ms at M=2, 61 ms at M=3 minus shared).  It is the hard floor.
* every "batch" dense call is already issued once per layer, but its child
  markers count 2×/3× per layer (one per row): the kernels selected at
  M=2..5 are still the traditional per-token paths.  `batch_gdn_qkv_projection`
  14.3 → 20.9 ms (+6.6) and `batch_hc_up` 6.6 → 9.7 ms (+3.1) scale with M.
* the Q4_K head calls `qwen_vulkan_gdn_matvec_tensor(..., 1, ...)` per row.
  `ds4_gpu_matmul_q4_k_q8_k_tensor` uses the token-tiled kernel only for
  `n_tok >= 8`, so moving the head to one M-row call buys nothing today;
  it needs a small-M tile.
* shared expert is only 5.5 ms at M=2 and is the one routed-adjacent piece
  that can be batched independently of the exact routed chain.

## 4. Reopened targets (per audit §8)

The audit's K=1 +10% budget needs V ≈ 97.9 ms against the previous 141.4 ms
default-tier measurement; the band policy already measures 123.5 ms GPU /
136 ms host.  The amortizable dense families at M=2 sum to ~78 ms
(GDN frontend + control ~27 ms, QSA ~12.5, HC ~15, head ~7, shared ~5.5,
recurrence/ssm_out share of 18 ms).  Ranked next steps:

1. **TM=2..5 variants of the token-tiled kernels** for GDN QKV/control
   (Q5/Q6), HC up/down (Q8_0), shared and the Q4_K head, with per-row
   bit-exactness qualification and the real cost measured against M GEMVs.
   This is the first implementation work; no threshold lowering without it.
2. **Separate shared from routed** in the band policy (the audit's P1.1):
   keep routed `qwen_moe_tensor` M=1 per row, run
   `qwen_vulkan_moe_shared_batch` for the band, one FFN exchange per layer.
3. **ssm_out out of the per-row recurrence**: produce the whole band of
   cores, then one small-M projection (audit P1.3).
4. **Small-M QSA** projections/consumer for the 12 full-attention layers.
5. **PLE prepare** host cost (3.7 ms/cycle) is a P3 item once the GPU
   families are reduced.

## 5. Validation of this change

* `make vulkan-incremental` clean.
* `tests/test_qwen_mtp_session` (default exact tier): rc=0, zero FAIL,
  `phase6b qualification ok`, `ok (prime_ms=…)` — the added stage calls do
  not perturb the strict path.
* With the policy env, the band profile logs show the exact same verify
  outputs in the test suite; CLI parity will be re-run with the first kernel
  change, not for instrumentation-only edits.

## 6. Artifacts and hashes

Artifact dir `docs/audits/artifacts/qwen-mtp-performance-20260917/`:
`profile_summary.py`, `verify_family_profile.json`,
`profile-gpu-k{1,2}.{log,stdout}` and their `profile-gpu-snap.txt*`;
`profile-band-k{1,2}.*` (host-only first pass) and `profile-split-k1.*`.

| Item | SHA256 (first 16) |
|---|---|
| `ds4` (instrumented) | `9cf2c0bb9b002073` |
| `ds4.c` | `d03e37c41aadeba7` |
| `vulkan/vk_pipeline.c` | `7f988aa1c770b91f` |
| `ds4_vulkan.c` (unchanged) | `832fc29dd3ce4d63` |

Reproduce:

```bash
DS4_QWEN_MTP_VERIFY_BATCHED=hc,ple,conv DS4_QWEN_PROFILE=1 \
DS4_QWEN_GPU_PROFILE=1 DS4_QWEN_TRACE_MTP=1 \
./ds4 --vulkan --raw -m <model> --prompt-file <coding> -c 4096 -n 32 \
  --temp 0 --seed 42 --mtp <mtp> --qwen-mtp-internal --qwen-mtp-k 1 --mtp-draft 2
python3 docs/audits/artifacts/qwen-mtp-performance-20260917/profile_summary.py
```
