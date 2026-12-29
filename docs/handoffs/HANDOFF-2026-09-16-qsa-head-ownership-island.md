# HANDOFF — 2026-09-16 — QSA head-ownership truth island

**Final answer:** full QSA head ownership (12Q + 1 KV per rank) does put real
compute behind one distributed boundary — the local body saves **2,91
ms/token** across the 12 QSA layers (island, ~2k selected) — but the measured
distributed reconstruction costs **1,48 ms/token** (12 gates on the real
pair), leaving a net **+1,43 ms/token (~2,1% of the 68,5 ms token)**. That is
below the "meaningful whole-token opportunity" bar after executor/integration
overhead. **NO-GO for integration.**

Per the campaign's own decision rule, conventional per-layer dense TP for M=1
is now **CLOSED** on the current transport/executor. The next prerequisite is
**distributed-boundary amortization / latency reduction** (profile and attack
the ~0,12–0,17 ms per-gate exposed cost), not another dense split. Do not start
an HC split.

## 1. Executive GO / NO-GO

**NO-GO.** Budget: local saving 2,91 ms − gate 1,48 ms = **+1,43 ms/token**
(2,1%). The island also showed the attention body itself scales poorly
(only −27% for half the heads, §6), and the historical output-only split
already measured net-negative (0,93 ms/token) on the real pair.

## 2. Exact QSA graph and ownership map

Per QSA decode token (12 layers, M=1), device stages in production order:

| stage | marker | content |
|---|---|---|
| projections+KV | `batch_qsa_proj` | attn_q matvec `[2560→12288]` (Q+gate interleaved), split_q_gate, q RMSNorm(24 heads), q MRoPE; attn_k `[2560→512]`, k norm (2 KV), k MRoPE; attn_v `[2560→512]`; KV cache BF16 write |
| indexer | `batch_qsa_indexer` | indexer_q `[2560→512]`, indexer_k `[2560→128]`, norms, MRoPE, raw+packed index cache writes |
| selector | `batch_qsa_select` | top-k over the raw index cache (`n_kv` → `n_selected ≤ 2051`) |
| attention | `batch_qsa_attention` | split-K raw-cache stage 1 (8 splits) + stage 2 reduce; `f16_round` |
| out | `batch_qsa_out` | sigmoid gate (`attn_gated`), attn_output Q5_K `[6144→2560]` |
| HC combine | (outside) | consumes the reconstructed `[2560]` |

Ownership (verified in code and proven by the island):

```
Q heads [0,12)   -> KV head 0   (rank0)   Q/gate rows [0,3072)
Q heads [12,24)  -> KV head 1   (rank1)   Q/gate rows [3072,6144)
K/V rows: rank0 = KV head 0 (rows [0,256)); rank1 = KV head 1 ([256,512))
attn_output: Q5_K [6144 -> 2560], K-split 3072/3072 by head group
```

The GQA ratio is 12 in both views (24/2 and 12/1), which is why the
production attention shader structure (12 waves per KV head) fits the local
body without reshaping.

## 3. Tensor / layout inventory (Phase 0)

| tensor | weight | input | shape (K→N) | layout notes |
|---|---|---|---|---|
| attn_q.weight | Q5_K | Q8_K | 2560 → 12288 | head-major `[24][2][256]` (Q,gate interleaved per head); contiguous 12-head rows |
| attn_k.weight | Q6_K | F32 | 2560 → 512 | `[2][256]`, contiguous per KV head |
| attn_v.weight | Q6_K | F32 | 2560 → 512 | idem |
| attn_q_norm / attn_k_norm | F32 | — | 256 each | per-head broadcast |
| KV cache (k/v) | BF16 packed | — | `[ctx][2][256]` | `(cell*n_head_kv+kv_head)*256` |
| attn_output.weight | Q5_K | Q8_K | 6144 → 2560 | K = 24 heads × 256; contiguous half-K per rank |
| indexer q/k | Q5_K / Q6_K | Q8_K / F32 | 2560→512 / 2560→128 | replicated |
| index raw cache | F32 | — | `[ctx][128]` | replicated (selector input) |

Physical local packs needed: **none** for the attention; the Q/K/V/output
slices are contiguous row ranges. The island used compact copies only to
emulate the per-rank row ranges in one arena (byte-exact row copies).

## 4. Q/K/V/cache ownership proof

The island (`tests/test_qsa_head_ownership.c`, `make
test-qsa-head-ownership`) runs the **production split-K raw attention**
(stage 1 + reduce) at `(24Q, 2KV)` and at `(12Q, 1KV)` over
host-built deterministic BF16 caches where
`full[row] = KV0 || KV1`, `local0[row] = KV0`, `local1[row] = KV1`:

```
PROOF kv_fixture_bytes rank0=1 rank1=1
PROOF attention_ownership sel=64   rank0_max_abs=0.000e+00 rank1_max_abs=0.000e+00
PROOF attention_ownership sel=512  rank0_max_abs=0.000e+00 rank1_max_abs=0.000e+00
PROOF attention_ownership sel=2017 rank0_max_abs=0.000e+00 rank1_max_abs=0.000e+00
```

**Bit-exact**: the local (12Q, 1KV) attention output equals the full
(24Q, 2KV) output's head slice for both ranks at all tested selected counts.
Query-head→KV mapping, causal/selected semantics and output ordering are
therefore proven. (The only island-side enabler was relaxing the hard
`n_head==24 && n_head_kv==2` guard in the splitk shader/wrapper to
`n_head % n_head_kv == 0` with `wave < n_head/n_head_kv`; `(24,2)` dispatches
are byte-identical to before.)

## 5. Numerical reconstruction

attn_output partials (Q5_K k-window 3072 per rank) vs the full projection:

```
NUM attn_output max_abs=2.930e-03 max_rel=5.668e-05 rms=6.323e-04
    rel_rms=9.064e-08 nonfinite=0
```

`partial0 + partial1` reconstructs the full output within the operator
contract (fp re-association only).

## 6. FULL vs rank0/rank1 local body timing

Island, interleaved sampling (4 warmups + 25 samples, each = 12 layers),
production kernels, ms per 12 QSA layers = ms/token:

| component | full | rank0 | rank1 | saving |
|---|---:|---:|---:|---:|
| q_proj (Q5_K q5w rows4) | 2,524 | 1,312 | 1,321 | **+1,203** |
| kv_proj (Q6_K F32) | 1,663 | 0,933 | 0,928 | **+0,731** |
| q_norm_rope | 0,158 | 0,146 | 0,147 | +0,012 |
| k_norm_rope | 0,127 | 0,128 | 0,128 | −0,001 |
| kv_cache_write (BF16) | 0,077 | 0,076 | 0,076 | +0,001 |
| attention (splitk+reduce) | 1,344 | 0,974 | 0,981 | **+0,363** |
| epilogue (f16_round+gate) | 0,085 | 0,079 | 0,079 | +0,006 |
| out_proj (Q5_K full vs kslice) | 1,319 | 0,720 | 0,720 | **+0,598** |
| **split subtotal** | **7,297** | | | **+2,913** |
| indexer+selector (replicated) | 1,035 | — | — | — |
| **TOTAL** | **8,332** | **5,420** | | **+2,913 ms/token** |

- Selected-count sensitivity of the saving: 64 → +2,584; 512 → +3,555;
  2017 → +2,913; 2051 → (same order). The budget is ~2,6–3,0 ms/token
  across contexts.
- The island's FULL total (8,33 ms/token) matches the engine's QSA block
  profile (~8,0–9,4 ms/token), so the local fixture is representative.
- **Attention scaling finding:** halving the heads/KV saves only 27%
  (1,344 → 0,974), not 50%. The splitk grid is `n_head_kv × n_splits`
  (16 → 8 workgroups) with 12 waves per KV head; per-WG work is unchanged
  and the GPU has ~6 CUs, so the local dispatch loses parallelism and the
  redundant per-wave K reads per KV group are unchanged. This is a measured
  structural limit, not "TP overhead".
- The projections and the output k-window scale at 52–55% as expected.

## 7. Real exposed gate cost (Phase 2, real pair)

Measured on the production pair (EP+shared+vocab, RDMA fast, N=64,
`DS4_QWEN_PROFILE=1`, 2 runs per arm) using the existing, already-audited
`DS4_QWEN_TP_ATTN_SPLIT=1` path, which adds exactly **one ATTN gate per QSA
layer** (12/token) and nothing else new:

| arm | p50 ms/token (2 runs) |
|---|---|
| control (replicated attn_output) | 67,54 / 67,86 (m 67,70) |
| +attn_output split (12 gates) | 68,53 / 68,73 (m 68,63) |

**Net measured cost of 12 gates: +0,93 ms/token.** The split also saves
~0,55 ms of attn_output compute (full matvec 0,110 ms/layer → kslice
0,060 + quantize), so the **gross exposed gate+glue cost is ≈1,48
ms/token ≈ 0,123 ms/gate** — consistent with the E1 MoE per-gate
measurement (~0,14 ms).

## 8. Net 12-layer budget

```
local body saving (island)          +2,913 ms/token
real exposed gate cost (12 gates)   -1,480 ms/token
--------------------------------------------------
net                                 +1,433 ms/token  (~2,1% of 68,5 ms)
```

Gate #1 (local saving vs boundary budget): 2,91 vs 1,48 → only ~2,0×, not a
comfortable margin. Gate #2 (clear net win): +2,1% is inside the "1–3% local
win" region the campaign explicitly rejects, before any executor/integration
overhead (local cache ownership, decode-only cache updates, checkpoint
semantics, potential prefill interplay).

## 9. ACO / resource report

Captured with `DS4_VK_CAPTURE_INTERNAL_REPS=1 DS4_VK_CAPTURE_IR=1`
(artifacts in the campaign artifact dir under `qsa-isa/`). The local bodies
reuse the **same production pipelines** — no new kernels, only local shapes
and (for the attention) the relaxed guard.

| pipeline | shape | WG geometry | SGPR | VGPR | LDS | spills | code |
|---|---|---|---|---|---|---|---|
| `vk_qwen_attention_indexed_tiled_raw_splitk` | 24Q/2KV and 12Q/1KV, 256 | `n_head_kv×8` WG × 12 waves | 108 | 80 | 16 KB | 0 | 3524 B |
| `...tiled_compact_splitk_reduce` | 24 / 12 heads | one WG per head | 108 | 16 | 1 KB | 0 | 4188 B |
| `vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w` | 2560→12288 / 6144 | rows4 (out/4 WGs) | 108 | 64 | 1 KB | 0 | 2140 B |
| `vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w` | attn_output 6144→2560 | rows4 | 108 | 64 | 1 KB | 0 | 3460 B |
| `vk_matvec_q6_k_rows4` (k/v F32) | 2560→512 / 256 | rows4 | — | — | — | — | — |

No occupancy regression is possible from a shape change (same kernel, fewer
WGs). The attention's poor local scaling is explained by the grid structure
above, not by resources.

## 9b. Process note (binaries)

The v65 gate A/B ran with the leader on `bc9e9c063e5d6306` (guard relaxation
+ island) and the worker still on `01be2e1325082e5b`; the two binaries are
**behaviorally identical for every production path** (the only engine change
is accepting additional attention head counts; the production `(24,2)` dispatch
is byte-identical), so the gate measurement stands. The worker has since been
synced to `bc9e9c063e5d6306`. Future runs must sync before the snapshot step.

## 10. Safety / fault status

- `scripts/vk-session-snapshot.sh` before the island and the pair runs.
- Island `RESULT=PASS` (all proofs); pair 4/4 rc=0; no GPUVM fault, ring
  timeout/reset, DEVICE_LOST, submission ENOMEM, CPU fallback, nonfinite
  output or incomplete workload. dmesg clean across the window.
- No two model-resident processes ran concurrently.
- No production default changed; the guard relaxation is behavior-identical
  for the production `(24,2)` call sites; no QSA split was integrated.

## 11. Exactly one next recommendation

**Profile and attack the distributed-boundary exposed cost** (~0,12–0,17 ms
per gate; 60 gates/token total across MoE 48 + QSA 12 in the current pair).
Rank candidates by measured microseconds removed per boundary: producer
completion, service-thread wakeup/scheduling, staging copies, RDMA
post/completion, peer arrival imbalance, release timeline, merge dispatch,
command-buffer boundary, consumer start. One architecture worth evaluating
after that measurement: let the mandatory HC combine consume
`local_partial + peer_partial` directly instead of materializing a standalone
merged tensor first (only if the dataflow allows it without changing the
mathematical boundary). **Do not implement the QSA split or an HC split in
this task.**

## Artifacts

- Island: `tests/test_qsa_head_ownership.c` (`make test-qsa-head-ownership`),
  log `docs/handoffs/artifacts/.../v4-20260912/qsa-island.log`.
- ISA: `.../v4-20260912/qsa-isa/` (raw splitk, reduce, q5w/q6w).
- Pair gate A/B: `v65-qsa-gate-{0,1}-r{1,2}` in the same artifact dir.
- Phase 0 audit + budget: `plan_qwen.md` §143.62.
