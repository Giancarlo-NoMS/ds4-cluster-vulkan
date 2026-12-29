# HANDOFF — 2026-09-16 — E4c.1: Qwen GDN compact-local ssm_out truth island

**Key question answered:** E4c was **not** killed by dense-GDN partitioning
itself, and **not** by the half-K execution representation — the current
Q6_K kslice already runs at half-K speed. E4c was killed by the **per-layer
distributed reduction/glue cost** (~0.17 ms/layer ≈ 6.2 ms/token), which
exceeds the halved compute it saves (~3.0 ms/token). A physically compact
local weight representation does not change that: it is exactly as fast as
the current kslice.

## 1. Executive verdict

**NO-GO** for distributed GDN (ssm_out and recurrence) as the primary next
scaling strategy. One reduction per layer per token is inherent to the
ssm_out split, and its measured exposed cost is above the continuation
threshold (§6). The recurrence-only variant has the same structural need
(full-row reconstruction before ssm_out) and is therefore also closed as a
production idea; it stays documented as a future experiment only.

## 2. Compact Q6_K layout and byte proof

- Production: Q6_K row = 24 blocks × 210 B = 5040 B (K=6144); block =
  `ql[128] qh[64] scales[16] d(f16)`.
- Rank ownership (contiguous 24/24 value heads): rank 0 blocks 0..11,
  rank 1 blocks 12..23. K_local = 3072 = 12 × 256 (block-aligned).
- Compact row: **exact 210-byte block copy**, no dequant/requant, no
  repack; row stride 2520 B = 12 × 210.
- Proof (island, `PROOF compact_blocks_copy`): `rank0_bad=0 rank1_bad=0`
  over all 2560 rows, `row_bytes_local=2520 row_bytes_full=5040`.

## 3. Q8_K local/full block-equivalence proof

GPU Q8_K quantizer run on the full 6144 F32 vector and on the two local
3072 halves; readback compared byte-wise:
`PROOF q8k_block_equivalence rank0=1 rank1=1 (blocks_local=12 bytes=3504)`.
The rank's 12 local blocks are byte-identical to the corresponding blocks
of the full quantization — the block-aligned boundary assumption holds.

## 4. Numerical reconstruction

| comparison | max_abs | max_rel | RMS | rel_RMS | nonfinite |
|---|---:|---:|---:|---:|---:|
| compact partials (r0+r1) vs FULL | 9.766e-03 | 2.042e-05 | 1.355e-03 | 8.518e-08 | 0 |
| current kslice partials vs FULL | 9.766e-03 | — | — | — | 0 |
| GPU FULL vs CPU double (8 rows) | — | 1.649e-07 | — | — | — |

Both split representations produce the same reconstruction error (fp
re-association only). `compact_determinism bit_identical=1` (repeat
dispatch byte-identical).

## 5. FULL vs KSLICE vs COMPACT timing (interleaved, same session)

Method: 6 warmups + 41 samples per path, interleaved round-robin so drift
hits all candidates equally; each sample = 36 dispatches in one command
buffer, submitted and waited. `ms/36` is the projected 36-layer GDN cost.

| path | pipeline | p50 ms/36 | p95 | min | per-dispatch |
|---|---|---:|---:|---:|---:|
| A FULL (K=6144) | `vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w` | 6.3659 | 6.5644 | 6.0982 | 0.176830 ms |
| B KSLICE r0 (K window 3072) | `q6_k_q8_k_kslice_rows4_q6w_direct2` | 3.3591 | 3.6509 | 3.1631 | 0.093309 ms |
| B KSLICE r1 | idem | 3.3446 | 3.6520 | 3.1765 | 0.092905 ms |
| C COMPACT r0 (compact K=3072) | `vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w` | 3.3264 | 3.6585 | 3.1858 | 0.092399 ms |
| C COMPACT r1 | idem | 3.3571 | 3.6039 | 3.1550 | 0.093253 ms |

**Local half-K advantage is real and fully delivered by the existing
kslice**: FULL 0.1768 ms → KSLICE 0.0931 ms (1.90×), COMPACT 0.0928 ms
(1.91×). Compact vs kslice = **equal within noise**. The representation was
never the problem.

Rank0/rank1 packs are timing-equivalent (0.0924 vs 0.0933 ms), so pack data
does not affect the verdict.

## 6. Performance hard gates and the real exposed reduction

**Gate #1 (local body):** PASSED by the compact body (1.91× vs full) — but
it is not faster than the current kslice, so it cannot rescue E4c.

**Real exposed dense reduction cost (Phase 2, from the E4c model run with
the real pair/transport contract, `v64-e4c-dense` vs `v63-e4c-control`,
kernels by GPU coarse timestamps):**

| GDN stage (36 layers) | control | E4c split | Δ |
|---|---:|---:|---:|
| qkv | 7.41 ms | 7.40 ms | ~0 |
| control | 4.10 | 4.07 | ~0 |
| recurrence | 3.42 | 1.19 | −2.23 |
| ssm_out (stage incl. quantize + kslice + gate + add) | 6.13 | **9.51** | **+3.38** |
| **GDN block total** | **21.06** | **22.17** | **+1.11** |

Local compute for the split ssm_out is 3.35 ms/36 (island, §5), so the
**exposed** part of the stage is 9.51 − 3.35 ≈ **6.16 ms/token**
(≈0.171 ms/layer: quantization + one gate round trip + wait + add + an
extra command-buffer boundary).

**Gate #2:** local 3.33 + exposed 6.16 = **9.49 ms/token**, far above the
≤5.0 "interesting" and ≤4.5 "strong" continuation thresholds. → **NO-GO.**

**Independent corroboration of the gate cost:** the E1 EP profile measured
the MoE stage at 25.2 ms/token (p50) against ~18.5 ms of kernels for 48
gates → ~0.14 ms per gate of exposed cost, matching the ~0.171 ms/layer
attributed here for the dense gate. Two independent measurements of the
same transport contract agree, so the attribution is not a profiling
artifact.

**Combined recurrence + ssm_out budget (measured, not projected):**
recurrence −2.23, ssm_out +3.38 → **net −1.11 ms/token**. Even the
zero-overhead ceiling (recurrence −2.23, ssm_out kernel −2.99) would be
+5.2 ms/token, but it requires a free reduction, which the contract does not
provide.

## 7. Final ACO / resource report

Captured with `DS4_VK_CAPTURE_INTERNAL_REPS=1 DS4_VK_CAPTURE_IR=1`
(RADV GFX1103), artifacts in `/tmp/e4c1-isa` (session-local; summary here).

| candidate | shader/pipeline | K/N/M | wave | SGPR | VGPR | LDS | spills | scratch | code |
|---|---|---|---|---|---|---|---|---|---|
| FULL | `vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w` | 6144/2560/1 | 32 (rows4, cluster 8) | 108 | 64 | 1024 B | 0/0 | 0 | 3460 B |
| KSLICE | `q6_k_q8_k_kslice_rows4_q6w_direct2` | window 3072/2560/1 | 32 (rows4) | 108 | 64 | 0 B | 0/0 | 0 | 3132 B |
| COMPACT | same as FULL (production pipeline; only the weight pointer and `in_dim=3072` change) | 3072/2560/1 | 32 | 108 | 64 | 1024 B | 0/0 | 0 | 3460 B |

The compact candidate is **the production kernel unmodified** — the only
change is half the weight bytes and half the inner-loop block trips, which
is precisely why it lands at half the time. No occupancy, spill, or LDS
difference exists to explain a loss; there is no loss.

## 8. Safety / fault status

- `scripts/vk-session-snapshot.sh` before the island runs
  (`e4c1-snap-before-island.txt`).
- Island and model runs rc=0; no GPUVM fault, ring timeout/reset,
  DEVICE_LOST, submission ENOMEM, CPU fallback, nonfinite output, or
  incomplete workload. dmesg clean across the window.
- No model-resident process ran concurrently with the island.
- No default changed; the compact entry is experimental and unused by the
  engine; `DS4_QWEN_DENSE_GDN_SPLIT` remains opt-in/off.

## 9. What this means for the earlier E4c conclusion

E4c's loss is now fully attributed: **the kernel is fine (1.9× local
half-K), the reduction is not**. The reference's worry that the "half-K
kslice is inefficient at M=1" is disproven — it matches a production
compact kernel exactly. Conversely, the hope that a compact representation
would make the split profitable is also disproven, because the cost is not
in the weight traversal.

## 10. Exactly one next recommendation

Move to the **QSA-head ownership island** (12 query heads + the matching
1 KV head per rank; local Q/K/V/gate/attention/cache/output contribution;
selector/indexer replicated initially; one reconstruction before HC
combine). Rationale: it is the only remaining dense candidate whose gate
budget is **3× smaller** (12 QSA layers/token vs 36 GDN layers), so the
measured ~0.17 ms/layer gate costs ~2.0 ms/token against a QSA block of
~10 ms/token — the only dense region where the reduction may pay for
itself. Measure the local body and the exposed gate BEFORE integrating;
if the gate again dominates, the prerequisite is amortizing the dense
gate, not splitting more blocks. Do not implement the QSA work here.

## Artifacts

- Island: `tests/test_q6_compact_ssm_out.c` (target
  `make test-q6-compact-ssm-out`), log `/tmp/e4c1-island.log`.
- Engine experimental entry: `ds4_gpu_matmul_q6_k_q8_k_compact_tensor`
  (+ `matvec_k_q8_common_addr` refactor) — opt-in, no production caller.
- ISA: `/tmp/e4c1-isa` (pipeline stats/ACO/NIR).
- Model A/B used for the exposed-gate numbers: `v63-e4c-control`,
  `v64-e4c-dense` in
  `docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/`.
