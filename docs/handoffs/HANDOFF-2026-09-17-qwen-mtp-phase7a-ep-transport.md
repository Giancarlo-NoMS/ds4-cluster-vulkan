# HANDOFF — Qwen MTP Phase 7a (EP transaction transport), 2026-09-17

Executed plan: `plan_mtp.md` §7.2 and §11 phase 7a.  This phase adds the
versioned Qwen MTP EP transaction transport (capability/hello ABI,
BEGIN_VERIFY/READY/VERIFY_RESULT/COMMIT_PREFIX/COMMIT_ACK) with CPU-only
framing tests over TCP loopback.  It is transport/protocol only: the M-row
EP target graph, prefix banks per rank and the real leader cycle are **phase
7b**.  Public `--mtp` stays fail-closed.

## 0. Baseline continuity

The 6b worktree hashes were re-verified before any edit (all matched the
`HANDOFF-2026-09-17-qwen-mtp-phase6b-qualify.md` table, including `ds4.c
877fb453…`, `ds4_tp.c 04f7ce24…`, `ds4_tp.h def4bbc1…`,
`tests/test_tp_verify_protocol.c bee38bcd…`).  The full single-node MTP suite
was reproduced on the frozen tree before implementing (`phase5 K sweep ok`,
`phase6b qualified=0x5`, `ok (prime_ms=…)`).

Files touched: `ds4_tp.c`, `ds4_tp.h`, `ds4.c` (two fail-closed guards),
`ds4_cli.c` (hello identity defaults), `tests/test_tp_verify_protocol.c`,
`tests/logits_dump.c` (hello identity defaults).  `ds4.h`,
`ds4_qwen4exp.c/.h`, `Makefile`, `tests/test_qwen_mtp_session.c`,
`tests/test_qwen4exp_state.c`, target weights/quantization and prefill kernel
defaults are byte-identical to 6b (see §6).

## 1. Architecture

### 1.1 Versioned hello capability negotiation

`DS4_TP_PROTOCOL_VERSION` is bumped 10 → 11.  The fixed hello gains six
Qwen fields:

* `qwen_mtp_abi` — phase-7a verify ABI (`DS4_TP_QWEN_MTP_ABI_V1 = 1`);
* `qwen_verify_caps` — frozen execution options: `TARGET_VERIFY`,
  `PREFIX_BANKS`, `KV_APPEND`, `BF16_CACHE`, `SHARED_SPLIT`, `VOCAB_SPLIT`,
  `FAST_RING`;
* `qwen_verify_policies` — supported execution-policy bits (`EXACT_M1`,
  `BAND_HC_PLE`);
* `qwen_max_m` — supported verify rows (5; contract requires 2..5 and
  `max_verify_rows >= qwen_max_m`);
* `qwen_fast_rows` / `qwen_fast_ring` — the negotiated
  `ds4_tp_qwen_fast_limits()` snapshot, so a one-sided ring size cannot
  desync the fast receive slots.

`tp_hello_contract_valid()` requires the exact ABI, the target-verify and
prefix-bank capabilities and at least the exact-policy bit for every Qwen
pair; `tp_hello_exchange()` rejects any peer whose ABI/capability/policy/
max-M/FAST snapshot differs (**"old peer accepted" and "unbounded frame"
stop conditions are closed here, before any GPU work**, since create runs
before engine bind).

`ds4_tp_identity_qwen_verify_defaults()` is the single fill point, called by
the leader identity (`ds4_cli.c`), the worker identity
(`ds4_tp_worker_run`) and the offline `tests/logits_dump.c` helper.  The
worker advertises target-verify support without loading the MTP GGUF; the
predictor fingerprint travels as leader session metadata inside BEGIN
(§1.3), and the worker rejects a fingerprint change mid-session.

### 1.2 New frame family, legacy frames untouched

Five new frame types were added (`DS4_TP_FRAME_QWEN_VERIFY_BEGIN/READY/
RESULT/COMMIT/ACK = 21..25`).  They are a separate, versioned family:
`DS4_TP_FRAME_VERIFY`, `VERIFY_STEP` and `VERIFY_COMMIT` keep their exact
DSpark/legacy semantics and wire format.  In addition,
`ds4_session_tp_spec_cycle()` now refuses a Qwen session outright
("legacy DSpark VERIFY frame received for a Qwen session"), so Qwen dispatch
can never enter the DSpark state handler even if a leader mis-sends one.

### 1.3 Wire contract

All messages are fixed-size and exactly framed on the control socket; the
receive path compares both frame type and byte count against the expected
struct and treats any mismatch as a hard protocol error (no length-driven
allocation, no data-plane gate, no GPU access).  Every message is tagged by
`session_id`; BEGIN also carries `cycle`, `n`, actual `m`, `mode`, `policy`,
`predictor_fingerprint` and the full bounded list `v=[b,d1..dK]`.

| Frame | Direction | Content |
|---|---|---|
| `QWEN_VERIFY_BEGIN` | leader → worker | session, cycle, n, m, mode, policy, predictor fingerprint, tokens[5] |
| `QWEN_VERIFY_READY` | worker → leader | session, cycle, n, m, status, max_m, accepted policy |
| `QWEN_VERIFY_RESULT` | worker → leader | session, cycle, n, m, count, flags, `rows[m] = (global argmax, F32 value)` |
| `QWEN_VERIFY_COMMIT` | leader → worker | session, cycle, n, m, c, stop/pending/abort disposition, pending token |
| `QWEN_VERIFY_ACK` | worker → leader | session, cycle, n, c, status |

`READY` status is one of the `DS4_TP_QWEN_STATUS_*` codes (`ERR_ABI`,
`ERR_STATE`, `ERR_N`, `ERR_M`, `ERR_MODE`, `ERR_POLICY`, `ERR_TOKEN`,
`ERR_BUSY`, …).  A rejected BEGIN sends READY with that status and never
opens the transaction; the leader aborts without a commit.

`VERIFY_RESULT` is one frame for the whole greedy set (8 bytes/row + framing,
so ≤ 40 bytes of rows at M=5).  A mid-gate failure sends
`RESULT_FLAG_ERROR` with `count=0`; the only legal close is an explicit
`c=0`/`ABORT` commit, which the worker ACKs without touching the frontier.
After the result the worker waits for `COMMIT_PREFIX` **in the transaction
handler**, never in the ordinary one-row logits loop (the helpers touch only
the control socket).

`COMMIT_PREFIX` validates session/cycle/n/M, `c ≤ M`, the disposition mask
and pending-token consistency.  The worker applies `c` only after a valid
commit: `committed_n = n + c` (0 = abort, M = live state), sends
`COMMIT_ACK`, and only then is the leader allowed to publish output
(7b/8).  `last_cycle` is a monotonic **attempted-work counter on both
ranks**: a rejected BEGIN still consumes its cycle, and a cycle at or below
`last_cycle` is rejected (**"sequence rewound" stop condition closed**).
`committed_n` advances only through a validated commit.

### 1.4 Layered API (`ds4_tp.h`)

* low-level: `ds4_tp_qwen_send_/recv_begin|ready|result|commit|ack`;
* pure: `ds4_tp_qwen_validate_begin/commit` (no mutation);
* leader: `ds4_tp_qwen_leader_begin/result/commit` (BEGIN→READY,
  RESULT, COMMIT→ACK);
* worker: `ds4_tp_qwen_worker_transaction(tp, tx, verify_cb, ud, …)` serving
  exactly one BEGIN→READY→RESULT→COMMIT→ACK cycle.  `verify_cb` is the 7b
  plug point: it must fill the rank's M local row candidates from the local
  M-row target verify or return 0 for a mid-gate error.

### 1.5 EP fail-closed guard

`qwen_mtp_session_k_cycle()` now refuses when `ds4_gpu_tp_is_active()`:
the serial single-node verifier would run target rows locally while the
worker sits in its command loop, so EP MTP stays refused until 7b supplies
the shared verifier.  No draft, transaction start or target mutation happens
on that path.

## 2. Evidence (real runs, final tree)

### 2.1 Protocol test (CPU, no model, TCP loopback)

`make test-tp-verify-protocol` → exit 0:

```
qwen-tx: happy cycles=3 tgates=0 avg_ms=0.067 frontier=29
qwen-tx: mid-gate error abort ok
qwen-tx validation: matrix ok
verify-protocol: ALL OK (TCP framing, no model, no GPU)
```

Coverage: legacy verify-step regression; hello defaults accepted; hello
`max_m` mismatch rejected on both ranks; unsupported ABI rejected; three
consecutive cycles with partial commits (c=2, c=1+STOP, c=0+ABORT) checking
the frontier after each; mid-gate error → error RESULT → ABORT commit → OK
ACK with frontier unchanged; pure validation matrix (ABI, flags, session,
busy, M low/high, n, cycle-zero/stale, mode, policy, token, c>m,
disposition bits, abort-with-c, pending consistency, pending token,
duplicate/stale commit); `ds4_tp_qwen_big_gate_stats` stay zero across the
transaction (zero data-plane gates; the 48-verify-gate requirement is a 7b
graph property).  Measured control cost: **0.067–0.078 ms per full cycle**
over TCP loopback (test-only; RDMA authority is 7b/8).

### 2.2 Single-node regression (unchanged paths)

| Run | Result |
|---|---|
| `test_qwen_mtp_session` (default, full suite) | exit 0: `phase4 cycles ok pos=29`, `phase5 K sweep ok`, `phase6b qualified=0x5`, `phase6b-all K sweep ok`, `ok (prime_ms=123.10 steps=50)` |
| same with `DS4_QWEN_MTP_SERIAL_VERIFY=1` | exit 0: same gates, `ok (prime_ms=117.50 steps=50)` |
| `test_qwen4exp_vulkan_session` (MTP-OFF) | exit 0, `max_abs=0` on all four probes |
| `test_qwen_mtp_loader` (CPU + GPU tiers) | exit 0; real artifact 34 tensors / 4,126,482,432 B; chain K=4 worst `logits_max_abs=0.00738` |
| component suite (`profile`, `hc`, `mtp-ref`, `moe`, `qsa`, `output`, `state`, `heads-partition`) | all exit 0 |
| public CLI `--inspect --cpu --mtp` | `qwen-mtp: block=48 tensors=34 payload=3.84 GiB ratio=4 K=1 M=2 tokenizer=identity` |
| public CLI `--cpu --mtp -p hi -n 1` | loader-phase refusal, exit 1 (fail-closed preserved) |

`mem_info_gtt_used` peak during the final full session run: **51.46 GiB**,
returning to baseline after exit.  `dmesg`: zero `GPUVM` / `DEVICE_LOST` /
ring-timeout / amdgpu-fault matches.

## 3. Exit gates (plan §11 phase 7a)

| Gate | Result |
|---|---|
| Versioned READY/VERIFY_RESULT/COMMIT_ACK | pass (ABI v1, frame family 21..25, exact-size framing) |
| Capability/hello: ABI, target identity, frozen options, M≤5, banks, cache, shared/vocab, FAST limits | pass (hello v11 contract + equality; identity defaults helper; 7b still owns the actual graph options) |
| Worker advertises target-verify without MTP file | pass (`ds4_tp_worker_run` identity; predictor fingerprint is leader BEGIN metadata) |
| Reject incompatible peers before GPU work | pass (hello runs before bind; mismatch/ABI tests) |
| BEGIN_VERIFY: session/cycle/n/M/tokens/mode/policy | pass (bounded struct; n vs committed, cycle monotonic, token range, fingerprint) |
| READY or error; no gates before both ready | pass (READY status; worker opens only on OK) |
| VERIFY_RESULT M pairs in one frame, worker waits in transaction handler | pass (one frame; control-socket-only helper; mid-gate error path) |
| COMMIT_PREFIX + COMMIT_ACK, c=M live / c=0 abort | pass (validation, frontier update only after ACK, abort no-op frontier) |
| No model unit framing tests | pass (`tests/test_tp_verify_protocol.c`, TCP only) |
| Qwen dispatch never enters DSpark state handler | pass (new frame family + `ds4_session_tp_spec_cycle` Qwen guard) |
| Stops: old peer, logits deadlock, sequence rewind, unbounded frame | all closed (hello v11/ABI, control-only path, monotonic cycle/frontier, exact-size decode) |
| EP MTP fail-closed until 7b | pass (`qwen_mtp_session_k_cycle` guard) |
| Public `--mtp` fail-closed | pass |

Not claimed here: the EP M-row target graph, per-rank prefix banks, the
48-gates/cycle trace, one-fragment FFN payload and the leader MTP cycle
integration.  Those are phase 7b; the transport callback
(`ds4_tp_qwen_verify_local_fn`) and the leader helpers are the intended plug
points.

## 4. Regression suite

Green in this session: `test-tp-verify-protocol`, `test-qwen-mtp-session`
(default + serial control), `test-qwen4exp-vulkan-session`, `test-qwen-mtp-loader`
(CPU and GPU tiers), `test-qwen4exp-{profile,hc,mtp-ref,moe,qsa,output,state}`,
`test-qwen-heads-partition`, `make vulkan-incremental -j16` (only the
pre-existing warnings: `_mm_stream_load_si128` const, `model_warm_weights_sharded`
unused, `ds4.c` format/unused locals, `ds4_vulkan.c` parentheses).

## 5. Memory and dmesg

Final default session run: GTT peak **51.46 GiB** (6b: 51.5 GiB); process
exits to ~0.5 GiB.  Zero `GPUVM`/`DEVICE_LOST`/ring-timeout/amdgpu-fault
matches.  The protocol test never initializes Vulkan or allocates a slab.

## 6. Hashes (this session, worktree)

| File | SHA256 |
|---|---|
| `ds4.c` | `ebc4e904abe47bfc8ee70a9f15b2b4bb3c1abbb2f70e7a3ec44325600764e293` |
| `ds4_tp.c` | `3c4377bdf51eca0dc7850bcbe0ddb3115f2a444425df4f3d75074127ac376506` |
| `ds4_tp.h` | `69ec2aefb3f6e7d016f575aefce552daa67078632375110982047f6fead27189` |
| `ds4_cli.c` | `711441b7916eac590cdeacd63b7acd2445f47400767a78cb48d778b96177ad5e` |
| `tests/test_tp_verify_protocol.c` | `27de618118aac015f18840f2940f72d73efebd13ea941655963ae714b52a0d96` |
| `tests/logits_dump.c` | `254a71a37687184d62d6e3710d9c2b3efc852fddc42dac4b0653b3ca932f6659` |
| `ds4` (Vulkan binary) | `b180b6b8ae51571cb16fd4c258e490dbe4f8c015f9d95fd9844e689db4fceb7c` |
| `ds4.h` | `dd31e4d547a324d9f4592f7bf0aa303c3f6c9cb3f3dcfbe14274f72116c2ed8c` (unchanged) |
| `ds4_qwen4exp.c` | `dc417b883cdd5b4d3e1ebcccf05640bf1c12f9fe36b4e28ef1da1249da553a8c` (unchanged) |
| `ds4_qwen4exp.h` | `a195a665eb0f154455d9d82f7719a0d2fd1cccda46bca1cb21680b30570b7531` (unchanged) |
| `Makefile` | `ac3766d241a783dd03d3fcb54c7cf665a6e2333343b7d5e1f1f4a6d6ffe2f3dd` (unchanged) |
| `tests/test_qwen_mtp_session.c` | `16045065f6bf09c343be5f5de53b0b2f1d93a7fba3f38266f650d2a71ba23d20` (unchanged) |
| `tests/test_qwen4exp_state.c` | `24b43ac2490406acaacac6f9f00fedab7ee75cc5333ca9194f997c4a9d672984` (unchanged) |

## 7. Next: phase 7b boundary

Phase 7b fills the transport with the EP full graph:

1. Worker: init `ds4_tp_qwen_tx` from `s->tp_session_id`, `n =
   checkpoint.len`, the negotiated policy/M/FAST limits, then serve one
   transaction with a `ds4_tp_qwen_verify_local_fn` that runs the rank-local
   M-row target VERIFY (phase 6a exact tier first, 6b `hc|ple` only after a
   per-rank re-measurement; `moe`/`conv` stay per-row until re-qualified).
   Wire `DS4_TP_FRAME_QWEN_VERIFY_BEGIN` into `ds4_tp_worker_run` (decode +
   hand off to the transaction handler before any generic branch), and
   remove the legacy-VERIFY Qwen guard only if the family split is proven.
2. Leader: run the same 48-layer schedule with one FFN gate per layer for all
   M rows (≤51,200 B, one fragment), receive the worker rows, merge with
   `ds4_tp_argmax_merge_half`, apply the frontend stop policy, send
   COMMIT_PREFIX and publish only after COMMIT_ACK.
3. Both ranks restore their own B_c (never replay), with QSA prefix-only
   rollback; K1 first, then K2..4 on each mode's own goldens; trace exactly
   48 verify gates/cycle, one fragment per gate and **zero draft gates**.
4. Remove the `qwen_mtp_session_k_cycle` EP guard only when the leader cycle
   drives the transaction path end to end and the EP oracle is the rank's own
   M=1 execution (not single-node bit equality).

A/B notes for 7b: the transport test itself (`test-tp-verify-protocol`) is
the only CPU/GPU-free gate for this framing and must stay green; RDMA
authority runs remain on the frozen baseline runner, one model process per
node.
