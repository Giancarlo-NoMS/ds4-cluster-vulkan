# HANDOFF — Qwen MTP: P2 direct state banks reach the +10% target; P4.3b pair batch neutral (2026-09-19)

Continues `PROMPT-2026-09-19-qwen-mtp-optimization-remaining.md`.  Two
remaining items were implemented and qualified this session:

1. **P2 direct recurrence snapshots + selectable banks** (`DS4_QWEN_MTP_STATE_BANKS=1`):
   the verify band writes `B_1..B_M` straight from the recurrence registers
   into distinct destination banks and `select(c)` switches the live state by
   view repointing, eliminating the B0 capture, the per-row state copies and
   the restore copy.  Measured **−6.25 ms/cycle** (119.43 → 113.18 ms,
   N=128), stdout byte-identical, all phase6b differentials bit-exact.
2. **P4.3b routed `m_e=2` union batch** (`DS4_QWEN_MOE_PAIR_BATCH=1`): the
   full device union rowlist + two-token IQ2_XS/IQ3_XXS pair kernels are
   implemented and **bit-exact**, but the A/B is **neutral/negative**; the
   duplicate weight bytes are already served by L2 and the extra dispatches
   cost more than the saved weight decode.  Recorded per the hard-stop rule;
   opt-in/inert, not in the promoted policy.

**Paired OFF/ON campaign (N=128, coding fixture, `DS4_QWEN_TRACE_MTP=1`,
no profiler envs):**

| cell | t/s | ms/token | E[c] | stdout md5 |
|---|---:|---:|---:|---|
| OFF 1 | 14.60 | 68.5 | — | `0ab348b7…` |
| ON 1 (state banks) | **16.63** | 60.12 | 1.8824 | `0ab348b7…` |
| OFF 2 | 14.55 | 68.7 | — | `0ab348b7…` |
| ON 2 (state banks) | **16.67** | 59.99 | 1.8824 | `0ab348b7…` |

Speedup = 16.65 / 14.575 = **1.142× (+14.2%)**, above the audit's +10% product
target (≈16.2 t/s / 61.6 ms/token).  All four cells are byte-identical to
`tk-k47149.stdout`.

## 1. P2 — direct recurrence snapshots + selectable banks

### Contract

* `DS4_QWEN_MTP_STATE_BANKS=1` opts in.  The direct contract is used only
  when the resolved verify policy is band+conv+ple, the deferred ssm_out
  batch is enabled, `M ≥ 2`, and no TP peer is active; otherwise every path
  falls back to the previous copy semantics unchanged.
* Banks are preallocated as `m_rows + 1` device state tensors
  (`QWEN_MTP_TX_MAX_BANKS` raised 5 → 6; `m_rows ≤ 5` still).
* At `qwen_mtp_tx_start` the destination for each prefix `c = 1..M` is the
  `c`-th bank index different from the current live bank; `live_bank == m_rows`
  means the scratch tensor is live.  `shadow[]`, `ple_history[]` and
  `qsa_lengths[]` keep the per-prefix CPU metadata; only the 108 MiB GDN state
  stops being copied.
* The band's recurrence pre-pass runs **once per recurrent layer for the whole
  band** with `n_tokens = M`: the new shard kernel loads `B_0` from the live
  view, advances the tokens in registers and stores each prefix directly into
  its destination bank (`B_1..B_{M-1}`) and the final `B_M` into its own
  destination (not the live tensor).
* `select(c)` installs the destination bank by repointing
  `x->gdn_state_views[layer]` (plain view structs, allocation-free), copies
  only the small conv/PLE history banks and restores the host metadata.
  `c == 0` leaves the live state untouched (rows never wrote it).
  `c == M` installs the B_M conv/PLE histories; the host metadata is already
  at B_M from the verify pass.
* Save/load and the GDN boundary hash use `gdn_state_live_gpu`; session reset
  repoints the views back to the scratch and clears `gdn_state_live_bank`.

### Pieces

| Piece | Location |
|---|---|
| Snapshot shard kernel (same common include, extra `state_out` + `snaps[4]`) | `vulkan/shaders/vk_gdn_recurrence_snap.comp` |
| Push-constant tail kept at 128 B (`DS4_VK_MAX_PUSH`) by dropping `n_snaps` | `ds4_vulkan.c: ds4_vk_qwen_gdn_snap_args` |
| Launcher + `gdn_fase3_common` snap branch | `ds4_gpu_qwen_gdn_recurrence_snap_tensor` |
| Band pre-pass + copy suppression + `bank_prefix_rows` (B_M history) | `qwen_vulkan_gdn_recurrence_snapshot_batch`, band loop |
| Bank destinations, select/abort/reset, live view helper | `qwen_mtp_tx_*`, `qwen_gdn_state_set_live` |
| Env switch | `DS4_QWEN_MTP_STATE_BANKS=1` (default OFF) |

### Exactness evidence

`statebanks-qual.log` (`DS4_QWEN_MTP_STATE_BANKS=1` + all promoted kernels):
rc=0, zero FAIL, `qualified=0x3d`, every M=2..5 differential bit-exact:

* `phase6b prim=all R_max=0 … bank_mismatch=0 pass=1` (direct banks at M=5)
* `phase6b prim=head-exact`, `prim=share-exact` pass=1
* `phase6b m2 head-exact/hc/share/conv` all `R_max=0 logits_max=0`
* `phase6b M=2 verify row_ms=130.19 band_ms=98.36 ratio=1.32x
  snapshot_row=118038528 snapshot_band=0 rows=2` — **zero snapshot bytes**
  confirms the copies are gone.
* CLI stdout byte-identical across the paired campaign (4/4 cells).

The transient `target-only invariance` flake recorded in the previous handoff
did not reproduce (0 in this run).

## 2. P4.3b — routed union batch (m_e=2), recorded neutral

Implemented exactly as designed in the audit:

* device union-list builder `vk_qwen_moe_union_list.comp` (m1 sentinel table +
  compact `{expert,row0,slot0,row1,slot1}` pairs + atomic count);
* `vk_matvec_iq2_xs_q8_k_pair_rows4.comp` and
  `vk_matvec_iq3_xxs_q8_k_pair_rows4.comp`: verbatim per-row arithmetic of the
  production selected rows4 kernels with a second token accumulator, one
  weight block load for the two rows;
* `qwen_vulkan_moe_routed_pair_batch()` in the band `share` branch: exact
  per-row F32 router + device top-k into the batch tables, one union build,
  m1 selected rows4 per row, one pair launch per gate/up matrix, SwiGLU, Q8_0,
  exact per-row IQ4_NL down and per-row weighted reduction into
  `batch_moe_out_gpu`; shared expert unchanged.
* Env `DS4_QWEN_MOE_PAIR_BATCH=1`, default OFF.

**Exactness:** `pairb-qual.log` rc=0, `qualified=0x3d`, `m2 share R_max=0
logits_max=0 pass=1` (the pair path activates at M=2), stdout byte-identical.

**Performance (N=128, clean):** pair ON mean cycle 120.93 ms vs 119.43 ms
baseline → **+1.5 ms/cycle slower** (15.56 vs 15.76 t/s).  The GPU coarse
profile total is a wash (2290.1 vs 2295.7 ms over the run), i.e. the GPU work
is neutral and the loss is dispatch/host.  Explanation: the ~3.65 duplicated
experts per layer (P4.3 histogram) were already L2-resident on the second row;
only the weight *decode* is saved, and the extra union build + pair launches
eat it.  Same conclusion as the recorded negative router pre-pass.  Kept
opt-in/inert; not in the promoted policy.

## 3. P3.3 / P3.4 / PLE status (deferred, with rationale)

* **P3.3 requantized compact head** (~0.3–0.5 ms expected): not implemented.
  There is no host Q8_0 dequantizer/Q6_K quantizer in the tree and no
  device-tensor Q6_K matvec entry; adding them is a new quantizer + kernel
  surface for a sub-millisecond gain.  The compact head is already 127.6 MiB
  and the draft is ~5.3 ms; the +10% target is met without it.
* **P3.4 batched teacher forcing**: not implemented.  At K=1 the repair runs
  `c-1 ∈ {0,1}` predictor steps and prime already records in one command
  buffer; batching needs a multi-token predictor step (per-position QSA
  caches + HC + MoE), i.e. a new predictor graph for a sub-millisecond
  per-cycle gain.  Re-evaluate only with K≥2 as the product policy.
* **PLE random-I/O floor** (~5.6 ms/cycle): not revisited.  The recorded
  negatives stand (uncompressed sidecar neutral, `posix_fadvise` neutral,
  >8 reader threads neutral; residual is btrfs random-4K latency on this
  NVMe, not zstd).  liburing is available, but the 8-thread pread pool
  already issues the same 32 reads concurrently; io_uring cannot beat the
  device-level floor and was therefore not attempted.

## 4. Hashes (this session's final binary)

| Item | SHA256 (first 16) |
|---|---|
| `ds4` | `99f58b03ba14869e` |
| `tests/test_qwen_mtp_session` | `630de87c445af0a3` |
| `ds4.c` | `6a4811ab5281b176` |
| `ds4_vulkan.c` | `2563d3f7ed7e995b` |
| `ds4_gpu.h` | `56744de063d7ca74` |

Artifacts in `docs/audits/artifacts/qwen-mtp-performance-20260917/`:
`statebanks-qual.log` + `snap-p2h.txt*`, `statebanks-perf.{log,stdout}` +
`snap-p2-perf.txt*`, `statebanks-baseline.{log,stdout}`,
`paired-{off1,on1,off2,on2}.{log,stdout}`,
`pairb-qual.log`, `pairb-perf.{log,stdout}`, `pairb-prof-{off,on}.log` +
snapshots.

## 5. Promoted policy for measurements (updated)

```bash
DS4_QWEN_MTP_STATE_BANKS=1                      # P2 direct banks (new)
DS4_QWEN_MTP_VERIFY_BATCHED=full-exact          # hc+ple+conv+share+head
DS4_QWEN_Q4_TM2=1
DS4_QWEN_HC_TM2=1
DS4_QWEN_Q5_TM2=1
DS4_QWEN_Q6_TM2=1
DS4_QWEN_GDN_SSM_OUT_BATCH=1
DS4_QWEN_QSA_PROJ_BATCH=1
DS4_QWEN_QSA_OUT_BATCH=1
DS4_QWEN_Q6_F32_TM2=1
DS4_QWEN_MTP_HEAD_TOPK=47149
DS4_QWEN_MTP_MOE_DEVICE=1
# DS4_QWEN_MOE_PAIR_BATCH is NOT enabled (recorded neutral/negative)
```

Reproduce the paired campaign:

```bash
M=/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf
MTP=/home/terminator/ai_models/Qwen3.8-Flash-Next/mtp-Qwen3.8-Flash-Next-Q8_0.gguf
P=docs/handoffs/artifacts/qwen-mtp-phase8-20260917/prompt-ipv4.txt
export DS4_QWEN_MTP_FILE="$MTP"
# ON: promoted policy + DS4_QWEN_MTP_STATE_BANKS=1
# OFF: same command + DS4_MTP_SPEC_DISABLE=1
```

## 6. Next steps

1. **P5 (TP-EP) is out of scope for this campaign and was not started.**
2. Re-evaluate P3.4 only when K≥2 becomes the product policy; P3.3 only if a
   future target needs the last ~0.5 ms.
3. The EP verifier must port the direct-bank contract after P5 is authorized
   (single-node only today; `qwen_mtp_tx_start` disables direct banks with an
   active TP peer).
