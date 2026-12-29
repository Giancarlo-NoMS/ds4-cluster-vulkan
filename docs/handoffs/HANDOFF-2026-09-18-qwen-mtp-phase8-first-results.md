# HANDOFF — Qwen MTP Phase 8: first post-fix results + optimization roadmap (2026-09-18)

Scope: `plan_mtp.md` §11 phase 8 on the corrected decoder
(`HANDOFF-2026-09-18-qwen-vulkan-first-decode-fix.md`).  All runs guarded,
one model process per node, coding fixture `prompt-ipv4.txt` (SHA256
`119d5e86…`), N=256, ctx=4096, temp 0, seed 42, same binary both ranks
(`ds4` = `f24e03995dce37c4`).

## 1. Headline

The first-decode fix restored **real predictor acceptance** and the MTP
trajectory is now exactly the target greedy trajectory in every cell:

* single node: K=1 118/138 accepted proposals, stdout byte-identical to OFF;
* EP: K=1 120/136 accepted, K=4 186/70, output text identical to OFF in all
  four K cells;
* MTP is still slower than OFF because the M-row verifier is still the
  phase-6a **per-row** tier (≈ M full decode passes).  That is now the
  optimization target, not a correctness problem.

## 2. Measured results (coding fixture, N=256)

### Single node

| K | cycles | accepted | acc/verify | t/s | output vs OFF |
|---|---:|---:|---:|---:|---|
| OFF | — | — | — | **14.76** | — |
| 1 | 138 | 118 | 0.855 | 11.71 | byte-identical |
| 2 | 104 | 152 | 1.462 | 10.22 | byte-identical |
| 3 | 87 | 169 | 1.943 | 9.16 | byte-identical |
| 4 | 75 | 181 | 2.413 | 8.47 | byte-identical |

### EP (pct=50, fast rows 64 / ring 4, WC staging)

| K | cycles | accepted | acc/verify | t/s | output vs OFF |
|---|---:|---:|---:|---:|---|
| OFF | — | — | — | **14.45** | — |
| 1 | 136 | 120 | 0.882 | 11.73 | identical text |
| 2 | 98 | 158 | 1.612 | 11.26 | identical text |
| 3 | 83 | 173 | 2.084 | 9.76 | identical text |
| 4 | 70 | 186 | 2.657 | 9.45 | identical text |

The EP `--qwen-mtp-k` single-node-equivalent acceptance is higher than the
old phase-7b/8 zeros because the target no longer corrupts its own state.
Every K cell emits the same 256 tokens and the same rendered text as the
contemporaneous MTP-OFF control (the only stdout difference is the guard's
own trailing postrun line).

### Phase-6b rank tier (single, K=1 K=4)

| verify policy | K | t/s | output |
|---|---:|---:|---|
| default per-row | 1 | 11.71 | reference |
| `hc,ple,conv` (qualified 0xd) | 1 | 11.83 | identical |
| `all` high band | 1 | 10.88 | identical |
| `hc,ple,conv` | 4 | 8.73 | identical |

The qualified tier buys ≤1% (K=1) / ~3% (K=4); the all-band tier is
*slower* at M=2.  Consistent with the phase-6b timing: M=2 verify
row 130.9 ms vs band 126.7 ms, M=5 row 325.9 ms vs band 314.1 ms (≈1.04x).
The heavy per-row primitives (MoE, GDN recurrence, QSA, prefix snapshots)
remain unbatched.

## 3. Where the MTP cycle time goes (single node)

Decode OFF = 14.76 t/s = **67.8 ms/token**.  The phase-6a verifier is
essentially M × decode: M=2 ≈ 131 ms, M=5 ≈ 326 ms (snapshot bytes
118,038,528 B ≈ 112.6 MiB per intermediate bank).

K=1 cycle ≈ 158 ms: draft ≈ 12 ms, verify ≈ 136 ms, select/repair ≈ 6 ms,
commit ≈ 3 ms.  Break-even at K=1 (A=0.855) needs
`cycle < 1.855 × 67.8 = 126 ms`; the verifier alone is 136 ms.

The **draft** is bandwidth-bound, not CPU-bound: the predictor head is Q8_0
`output.weight` 248,320 × 2,560 = **675 MB of weights per proposal**
(≈90% of the ~12 ms/proposal); the audit's CPU router/argmax round-trips are
worth ~1 ms/cycle and do not fix the 644 MiB/proposal.

## 4. Optimization roadmap (measured priorities)

1. **Batched small-M verify (the lever).**  Phase 6a already has the
   VERIFY result contract; the fastest intermediate step is to run the
   existing group-batch executor as the verify pass (all M rows, per-row
   R/heads, deferred metadata commit) and, on partial acceptance, replay the
   retained prefix from B_0 through the same batch path (plan §7.3 R>0
   tier).  Prefill runs at ≈28.5 ms/token vs 67.8 decode, so M-row verify
   could drop ~2x; the mature tier then removes replay with
   snapshot-capable recurrence.
2. **Exact small-M MoE.**  Required before the band tier can include MoE:
   phase 6b now shows routing is fine (`top_mismatch=0`,
   `argmax_mismatch=0`) but the batched selected chain still differs
   (`R_max=1.17`, `logits_max=2.73` after 48 layers, `bank_mismatch=4`);
   the isolated layer-0 MoE output differs by 8.5e-4 between
   `qwen_moe_tensor` and `ds4_gpu_qwen_moe_batch_tensor` at identical
   input/state.  Treat this as the first kernel task: per-row-identical
   Q8_K activation/reduction and shared combine.
3. **Snapshot-capable multi-row GDN recurrence** (`col4` plus per-prefix
   register state) to batch the recurrence and capture B_c without M
   recurrence passes.
4. **Small-M QSA** for the 12 full-attention layers (batch
   projection/norm/RoPE, per-row selector as in prefill).
5. **Predictor device-side router/top-k/argmax** — removes host round-trips
   (~1 ms/cycle) and is a clean follow-up after 1–3; it will not change the
   644 MiB/proposal head bandwidth.
6. **Reduced-vocabulary draft head** — the only way to cut the draft itself;
   explicitly outside the initial milestones (plan §12) and needs its own
   plan/provenance.

## 5. Corrected baseline

The pre-MTP frozen goldens were produced by the broken decoder
(`z`/`szzzz` degenerate stops).  The corrected baseline is **complete** at
`baseline-pre-mtp-20260918-corrected/`: FREEZE.txt + goldens for all 8
cells (single + EP × enso N=64, instruction N=128, 2k N=128, 8k-gen
N=128), generated on both ranks with `f24e03995dce37c4…`.  All outputs are
coherent (ENSO text, Fibonacci instruction, 2k/8k prose), and the 2k/8k
generating cells now stop cleanly at EOG (`1,026` cases).  The 2026-09-17
goldens remain archived for history only.  Phase-8 promotion still
requires the paired frozen matrix per plan §10/§12.

## 6. Artifacts

`docs/handoffs/artifacts/qwen-vulkan-decode-20260918/`:

* single: `mtp-off.*`, `mtp-k{1,2,3,4}.*`, `run_phase8_single_k.sh`;
* EP: `coding-{off,k1,k2,k3,k4}-*`, `run_mtp_ep_coding_sweep.sh` driver
  (via `DS4_EP_ART`);
* verify tiers: `mtp-tier-*`, `run_verify_tier.sh`;
* fix/validation evidence from the companion handoff.

## 7. Hashes

| File | SHA256 (first 16) |
|---|---|
| `ds4` | `f24e03995dce37c4` |
| `ds4.c` | `cffc472e5760cf5d` |
| `tests/test_qwen_mtp_session` | `76c947f13b09d373` |

## 8. Follow-up: roadmap item 1 was tested and closed negative (2026-09-18)

The group-batch VERIFY pass with prefix replay from §4 item 1 was implemented
and A/B tested the same day.  It is not exact (first verify row diverges,
K≥2 EOGs at 21 tokens) and not faster (0–8% per verify row; replay adds
~78 ms/cycle on partial acceptance).  The tier was removed again; single-node
phase 8 stays default-OFF.  Full evidence and the perfect-acceptance bounds:
`HANDOFF-2026-09-18-qwen-mtp-batch-verify-negative.md`.
