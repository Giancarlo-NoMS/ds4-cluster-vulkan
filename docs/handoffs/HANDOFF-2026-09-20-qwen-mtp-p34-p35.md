# HANDOFF — Qwen MTP P3.4 (cache-only prime) + P3.5 (adaptive K=0 policy), 2026-09-20

## 1. State to trust

| Item | SHA256 (first 16) |
|---|---|
| `ds4` | `2fda7e66672d85e6` |
| `ds4.c` | `d4e8ee1d1b3cbb73` |
| `ds4.h` | `4fab0d90daa99232` |
| `ds4_cli.c` | `520d1148d0d8330a` |
| `tests/test_qwen_mtp_session` | `4ed271e5bb075a79` |

`ds4` contains, on top of the P0.1 state
(`HANDOFF-2026-09-20-qwen-mtp-p01.md`):

* P3.4 cache-only teacher forcing (`mtp_gpu_prime_step`; prime/repair writes
  only `k_cache`/`v_cache`/`index_raw`).  A/B opt-out
  `DS4_QWEN_MTP_PRIME_FULL_STEP=1`.
* P0.2 monotonic single-node `qwen-mtp-cycle:` ids.
* P3.5 adaptive profitability (`DS4_QWEN_MTP_AUTO=1`) with the long-prompt
  gate and the cumulative/trend fallback.

Qualification on this binary: rc=0, zero FAIL, `qualified=0x3d`, four m2
differentials `pass=1` `R_max=0`, `ok (prime_ms=42.31 steps=50)`.  The
qualification output is byte-identical to the full-step build except the
`prime_ms` counter itself.

## 2. Worker hard hang (2026-09-19 ~13:55:47)

Evidence in
`docs/handoffs/artifacts/qwen-mtp-p34-20260920/hang-journal/EVIDENCE.md`:
captured `journalctl -b -1 -k` (kernel entries end 10:53:06), the full
journal (last line 13:55:47: the leader's SSH session opening for the coding
cell), and the failed run artifacts.  No amdgpu/mlx5/OOM/I-O/panic lines;
`/usr/bin/sleep` failed with `EIO` and the host stopped answering before the
leader's RDMA gate 145 timeout.  Same class as the 2026-09-19 matrix hang.
The worker was power-cycled at 14:12; the EP campaign then ran 6/6 cells
clean and the hang did not reproduce.  If it returns: power-cycle, capture
`journalctl -b -1 -k` + `journalctl -b -1` before any test (the user has a
test idea).

## 3. P3.4 — cache-only prime/repair

During teacher forcing the predictor's query/index-query projections,
selector, attention, output projection, HC combines, FFN/MoE and head are
dead: every later prime reads the target residual and the next draft
recomputes its own block from the carry.  `mtp_gpu_prime_step` now writes
only the three persistent cache rows.

Single-node A/B (same binary `b5bca3b3`):

| fixture | prime full | prime cache-only | TTFT full | TTFT cache-only | repair full | repair cache-only |
|---|---:|---:|---:|---:|---:|---:|
| coding | 395 ms | **128 ms** | 2.963 s | **2.684 s** | 2.73 ms/cyc | **1.01 ms/cyc** |
| 2k | 9259 ms | **1569 ms** | 47.982 s | **40.378 s** | 5.69 | **1.15** |
| 8k | 51491 ms | **6205 ms** | 211.253 s | **166.071 s** | 5.26 | **1.09** |

EP essential matrix (`b5bca3b3`, pure OFF `MTP_OFF=1` pairs, K=1,
`full-exact` band + direct banks, all goldens byte-identical):

| cell | OFF pre | ON pre | OFF gen | ON gen | **ratio** | E[c] | verify | draft | repair | commit | cycle ms | prime ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| coding | 46.47 | 46.01 | 15.91 | 18.37 | **1.155×** | 1.939 | 97.9 | 5.1 | 1.20 | 0.52 | 105.6 | 140 |
| 2k | 63.92 | 61.11 | 15.84 | 16.13 | **1.018×** | 1.803 | 99.9 | 9.4 | 1.10 | 0.50 | 111.7 | 1832 |
| 8k-gen | 60.19 | 57.31 | 15.33 | 12.98 | **0.847×** | 1.571 | 107.2 | 11.5 | 0.90 | 0.51 | 121.0 | 7020 |

Before P3.4 the same cells were 1.106× / 0.962× / 0.834× with TTFT +0.2 /
+9.2 / +51.8 s.  The prime is no longer a TTFT blocker; the residual 8k
deficit is EOG at 22 tokens plus E[c]=1.57.  Details:
`qwen-mtp-p34-20260920/SUMMARY-P34.md`,
`qwen-mtp-p34-ep-20260920/SUMMARY-EP-P34.md`.

## 4. P3.5 — adaptive profitability / K=0 fallback

`DS4_QWEN_MTP_AUTO=1` (opt-in).  No target-only sampling is interleaved with
the MTP path (the band/single-row mix is not bit-stable on near ties at 8k).

1. **Long-prompt gate**: prompt > 4096 tokens sets the sticky fallback at the
   first sync, before any prime; the session then runs the pure OFF path
   exactly (`prime_ms=0`, `cycles=0`).
2. **Observed-cost policy**: target-only cost estimated from the M-row
   verify (`verify_ms / m_rows × 1.25`, measured band→single factor
   1.21–1.28, 0.5 EMA); speculative cost is the cumulative
   `Σcycle_ms/Σtokens` after the first cycle plus an 8-cycle trend window.
   Fallback when `cum > target×1.25` (extreme), `cum > target×1.03`
   (absolute) or `win8 > cum×1.10` (trend, falling acceptance).

Validation on `2fda7e66`:

| fixture | pure OFF gen | MTP gen | **AUTO gen** | AUTO decision | AUTO vs OFF | AUTO golden |
|---|---:|---:|---:|---|---:|---|
| coding 128 | 15.33 | 17.72 | **17.66 / 17.53** | keep (cum 56.2/56.7 vs target 62.1) | **1.152× / 1.144×** | `0ab348b7…` |
| 2k-128 | 14.90 | 14.39 | **14.55** | fallback cycle 20 (trend) | 0.977× | `6f58ba7b…` |
| 8k-128 | 14.85 | 13.25 | **14.76** | prompt gate, prime 0 | 0.994× | `7c9dbd2c…` |

Policy cost: coding AUTO ≈0.3–1.1 % below the MTP-only run.  Worst case
improves from −10.8 % (8k always-on) / −3.4 % (2k) to **−0.6 % / −2.3 %**,
while the coding gain (+13…+16 %) is retained.  Details:
`qwen-mtp-p35-20260920/SUMMARY-AUTO.md`.

## 5. Verify-cycle breakdown by context

Single-node M=2 verify band, 48 layers, `DS4_QWEN_PROFILE=1
DS4_QWEN_GPU_PROFILE=1` (coarse GPU stage timestamps).  Per-table GPU ms
(total over all verify tables / table count):

| stage | coding | 2k | 8k | reading |
|---|---:|---:|---:|---|
| `vf_moe` (routed + shared MoE) | 43.5 | 43.6 | 43.6 | flat; **dominant** (42 % of the band) |
| `vf_dense1` (HC attention mix) | 21.5 | 21.5 | 21.5 | flat |
| `vf_attn` (QSA attention family) | 19.3 | 22.1 | 23.2 | +20 % from coding to 8k |
| `vf_dense2` (HC FFN mix) | 5.6 | 5.6 | 5.6 | flat |
| `vf_head` + `vf_head_mv` | 10.6 | 10.6 | 10.6 | flat |
| `vf_ple` | 0.7 | 0.7 | 0.7 | flat |
| `vf_tail`/`vf_outhc`/`vf_R` | 0.2 | 0.2 | 0.2 | flat |
| **verify band total** | **101.3** | **104.4** | **105.3** | +4 % coding→8k |

Conclusion: the verify pass does **not** grow with context; it is a flat
~101–105 ms M=2 pass dominated by the routed MoE (43.6 ms) and the HC mixes
(27 ms), with the QSA selector/attention at ~19–23 ms (+4 ms from 4k to 8k).
The per-token regression is therefore an **acceptance** problem: E[c] falls
1.94 → 1.80 → 1.57 (coding → 2k → 8k) while the cycle stays ~105–110 ms
(ms/token 54 → 62 → 77).  The EP cycle trace adds only `commit≈0.5 ms` and
`draft 5→11 ms`; repair is 0.9–1.2 ms after P3.4.  Kernel work should target
the verify MoE/HC (or K/acceptance policy), not the selector.

The host-wall tables agree on the total but attribute only ~4–15 ms to named
stages: the rest is wait/sync (EP gate exchange, readbacks), i.e. the band
is GPU-bound and the transport is mostly hidden inside `verify_ms`.

Artifacts: `qwen-mtp-p35-20260920/analyze_gpu_profile.py`,
`p35-gputs-{coding,2k,8k}.log`.

## 6. Recommendation

* Keep public `--mtp` fail-closed; for the internal path, `DS4_QWEN_MTP_AUTO`
  is the mode to promote when product integration happens: it keeps the
  coding win, guarantees long prompts take the exact OFF path with zero
  prime cost, and bounds the 2k-type regression to ~−2 %.
* MTP always-on without the policy is **not** a safe default (8k −11 %).
* K stays 1.

## 7. Next work

1. Verify-cycle cost: the band is flat ~101–105 ms dominated by the routed
   MoE (43.6 ms/table) and HC mixes (~27 ms).  Any further MTP gain at long
   context must come from acceptance (K/draft quality) or from the verify
   MoE/HC, not from the selector; instrument the EP gate-exchange stalls
   inside `verify_ms` before kernel work.
2. P3.3 requantized compact head (small); P0.4 executor-tier fields.
3. Re-run the full 14-cell EP matrix with `AUTO=1` once the policy is
   promoted, to replace the corrected matrix with an AUTO matrix.
