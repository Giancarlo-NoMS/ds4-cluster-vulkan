# HANDOFF — Qwen TP-EP final RDMA optimization

Date: 2026-09-06  
Status: **promoted and frozen for distributed execution**

## 1. Executive result

The integrated Qwen RDMA regression was an implementation problem, not a
RoCE-bandwidth problem.  Decode gates were still doing a TCP header exchange
before each RDMA payload and were posting the receive only after that barrier.
That made the RC QP pay a per-gate control/scheduling delay and, when the TCP
barrier was removed without a receive window, exposed RNR/polling retries.

The Qwen-only fix is now promoted:

* the existing per-gate header (all session/epoch/operation/sequence/route
  guards) is sent together with the 10,240-byte decode vector in one registered
  RC `IBV_WR_SEND` message;
* a persistent receive ring is posted eight gates ahead (`DS4_QWEN_RDMA_FAST_RING`
  accepts 2/4/8/16; default 8);
* the old TCP-assisted RDMA path remains an explicit rollback with
  `DS4_QWEN_RDMA_FAST_GATE=0`;
* prefill messages larger than one routed vector retain the old guarded TCP
  header + RDMA payload path.

The current five-cycle interleaved authority is:

| mode | generation min / p50 / max (t/s) | p50 host ms/token | prefill p50 (t/s) |
|---|---:|---:|---:|
| Qwen world=1 | 9.90 / **10.11** / 13.70 | 98.91 | 11.43 |
| Qwen TP-EP TCP | 11.26 / **11.29** / 11.73 | 88.57 | 12.98 |
| Qwen TP-EP RDMA, promoted fast gate | 11.47 / **11.57** / 11.76 | 86.43 | 13.03 |

RDMA is 2.48% faster than TCP (2.14 ms/token lower) and 14.4% faster than
the matched world-1 p50.  This crosses the TP-EP success criterion and leaves
no measured TP-specific penalty requiring another networking change.

## 2. Binaries and test identity

The final Vulkan binary is identical on both ranks:

```text
leader ./ds4                         SHA-256 8316c17e6b4788db66512a07881e5babd87c012636919e3364a50c5ac9cc5755
worker /home/giancarlo/ds4/ds4      SHA-256 8316c17e6b4788db66512a07881e5babd87c012636919e3364a50c5ac9cc5755
```

Model: `Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf`, context 32768,
seed 42, temperature 0, grouped default, expert split 50/50, RDMA device
`rocep1s0f0`, GID index 4, TCP port 50052.  The five-cycle matrix used the
same ENSO prompt and 32 generated tokens, interleaved world1 → TCP → RDMA.

The distributed invocation was the production form (no fast-gate export after
promotion; `DS4_QWEN_RDMA_FAST_GATE=0` is rollback only):

```text
leader: ./ds4 --vulkan --raw --role coordinator --tensor-parallel \
  --listen 10.10.10.1 50052 --transport rdma --rdma-device rocep1s0f0 \
  --rdma-gid-index 4 --tp-expert-percent 50 -m <QWEN-00001.gguf> \
  -p '<ENSO prompt>' -c 32768 -n 32 --temp 0 --seed 42
worker: ./ds4 --vulkan --raw --role worker --tensor-parallel \
  --coordinator 10.10.10.1 50052 --transport rdma --rdma-device rocep1s0f0 \
  --rdma-gid-index 4 --tp-expert-percent 50 -m <QWEN-00001.gguf> \
  -c 32768 --seed 42
```

The preceding same-binary ring A/B (before default promotion) was:

```text
legacy RDMA: 10.52, 10.34, 10.34, 10.71, 11.16 t/s (p50 10.52)
ring-8 fast: 11.77, 11.42, 11.77, 11.62, 11.49 t/s (p50 11.62)
```

## 3. Hardware, topology, and IRQ state

Both nodes are Ryzen 7 8700G, one NUMA node, eight physical cores and sixteen
logical CPUs (CPUs 0–7 are the first SMT threads; 8–15 are their siblings).
The link is ConnectX-4/`mlx5_core` on `enp1s0f0np0`, 25 Gb/s RoCE.  Leader
driver was 7.1.2-3-cachyos and worker 7.2.0-1-cachyos; firmware was
14.32.1010.  RX RPS masks were `0000`; TX XPS was one queue per CPU.  The
mlx5 completion IRQs were distributed over CPUs 1–15 (primary IRQs on CPU0).
No system-wide IRQ, RPS, XPS, governor, or NIC tuning was changed.

## 4. Service-thread scheduling and affinity experiment

The service thread is `ds4_vk_tp_service_thread`.  With
`DS4_TP_SERVICE_TRACE=1` it reports its Linux TID, CPU, thread CPU time, and
voluntary/involuntary context switches.  The unpinned diagnostic run reported
leader service CPU 11, 75.851 ms thread CPU, 771 voluntary and 12 involuntary
context switches.  The worker reported 63.623 ms, 738, and 11 respectively.

One isolated experiment restricted the model process to CPUs 0–6 and moved
only the TP service thread to physical CPU7 using
`DS4_TP_SERVICE_CPU=7`.  The leader service thread reported CPU7, 77.235 ms,
781 voluntary and 4 involuntary switches; the worker reported 66.506 ms,
755 and 6.  On the same four-token diagnostic workload, generation changed
from 14.75 to 14.22 t/s.  Arrival-wait distributions were effectively the
same (unpinned p50/p95/p99/max 0.4/3.2/4.803/12.2 ms; pinned
0.4/3.3/4.567/12.0 ms).  This is noise, not a reproducible RDMA win, so no
affinity is hard-coded.  The affinity code is diagnostic-only and inert unless
the environment variable is present.

## 5. GPU-done → service observation

The low-perturbation service trace measured the host timeline arrival wait for
240 gates: p50 0.4 ms, p95 3.2 ms, p99 4.803 ms, max 12.2 ms.  The pinned run
was p50 0.4, p95 3.3, p99 4.567, max 12.0 ms.  These are host wait spans,
not an absolute GPU timestamp.

The targeted Vulkan timestamp attempt was kept separate from production
telemetry.  The driver returned no valid four-marker tuple (`gpu_ts=0`) in
that run, and the heavy timestamp run became synchronization-sensitive at a
large prefill gate; it is therefore **invalid as a performance authority**.
The prior valid targeted sample remains the only GPU-duration authority:
producer GPU work was approximately 0.24 ms/gate.  No claim is made that the
remaining host wait is pure scheduler time.

## 6. Exact RDMA protocol before and after

### Legacy successful Qwen decode gate

```text
producer timeline reaches service thread
rank A TCP send(header)  ───────────────► rank B
rank A ◄────────────── TCP receive(header) rank B
validate magic/layer/gate/seq/session/epoch/op/proposal/route digest
stage 10,240 B into registered slab
post one RDMA RECV, post one signaled RDMA SEND
poll CQ until SEND and RECV completion
fast-status success (no success-side TCP status round trip)
signal Vulkan release timeline
```

### Promoted Qwen decode gate

```text
producer timeline reaches service thread
pre-post current + seven future RC receives in the persistent ring
build the same guarded header followed by the 10,240 B vector
one registered-SGE IBV_WR_SEND (signaled)
poll CQ; validate WC status, exact byte length, and the full header
copy the vector to the Qwen input location
observe peer abort state and signal the Vulkan release timeline
```

No TCP header or TCP status message is on the successful 10-KiB decode
critical path.  Both ranks negotiate the Qwen hello bit; a UC QP is refused
for this framing.  If a round fails, both ranks enter the existing guarded
abort/status path, disable RDMA for the session, and repeat the same gate over
the old TCP fallback.

### Header metadata classification

`ds4_tp_gate_header` carries `magic`, `layer`, `gate`, `seq`, `session_id`,
`epoch`, `op_id`, `proposal_id`, and `route_digest` (56 bytes in this build).
Session/epoch/op are stable over portions of a session but are retained as
per-gate guards; layer/gate/sequence and Qwen route digest are required per
gate.  Payload length is not trusted from a peer field: the expected message
size is fixed locally and `ibv_wc.byte_len` must equal header plus exactly
10,240 bytes.  A route digest of zero is rejected for Qwen.  No guard was
removed as part of the fast path.

## 7. Verbs and socket measurements

The current exact-size registered-slab harness ran 48 sequential 10,240-byte
operations three times per transport with persistent buffers.  Its synthetic
identity is non-Qwen, so it retains the legacy guarded TCP header; it is a
lower-bound/control measurement, not the promoted Qwen framing:

| transport | median of run p50 | median of run p95 | operations/run |
|---|---:|---:|---:|
| TCP | 0.014 ms/message | 0.022 ms/message | 48 |
| RDMA SEND/RECV | **0.012 ms/message** | **0.012 ms/message** | 48 |

This confirms that the registered-slab transport control is not the model
bottleneck (individual runs vary by scheduler noise; a single pair produced
0.017/0.012 ms).  The previous 2-MiB bulk control also remained green.

The actual header+payload verbs measurement is the in-situ Qwen audit below:
336 sequential 10-KiB decode operations used one contiguous 56-byte header plus
payload SGE, with no TCP calls.  That is the production-equivalent
SEND/RECV microbench; a separate WRITE_WITH_IMM implementation was deliberately
not added.

On a real Qwen run with 8 generated tokens (336 exact 10-KiB decode gates):

| metric | legacy TCP-assisted RDMA | promoted fast gate |
|---|---:|---:|
| TCP sends / gate | 1 | **0** |
| TCP receives / gate | 1 or 2 | **0** |
| RDMA SENDs / gate | 1 | 1 |
| RDMA receive posts | 1 | first gate 8, then 1 |
| CQ work completions | 2 | 2 |
| CQ wall p50 | 0.0865 ms | **0.004 ms** |
| CQ CPU p50 | 0.085 ms | **0.004 ms** |
| RDMA header time | 0.009 ms (socket path) | **0** |

The large legacy `ibv_poll_cq` iteration count (p50 127, p95 436) was caused
by the receive being posted after the TCP barrier.  The ring removes that
ordering dependency; the first fast gate posts eight receives to prevent RC
RNR, and subsequent gates maintain one slot of look-ahead.

`ibv_reg_mr` and `ibv_dereg_mr` remain once per attach/shutdown.  No per-gate
registration was found.  All sends remain signaled; a WRITE_WITH_IMM or
unsignaled-CQ sweep was not implemented because the measured fast path already
beats TCP and the remaining CQ cost is 0.004 ms/gate.  Introducing a new
remote-address/immediate-data contract would add failure modes without a
measured end-to-end need.

The GPU host-visible partial is still copied into the persistent anonymous
registered slab before SEND (and copied out on receive).  The earlier measured
staging baseline was about 0.024 ms/gate, roughly 1.15 ms/token; it is not the
source of the former 10-ms RDMA regression, so the allocator/zero-copy design
was intentionally left untouched.

## 8. Receive-ring sweep

The first no-ring implementation was rejected: same-binary RDMA p50 fell to
9.11 t/s and the CQ poll count grew to hundreds per gate from RC RNR retries.
The ring experiment produced (n=24 exploratory runs):

| ring | generation t/s |
|---:|---:|
| 2 | 12.15 |
| 4 | 11.63 |
| 8 | **11.58** |
| 16 | 11.67 |

Three paired ring-2/ring-8 runs gave p50 11.44/11.57 t/s.  Ring 8 is the
promoted default because it preserves look-ahead margin without an unbounded
queue; `DS4_QWEN_RDMA_FAST_RING=2|4|8|16` remains available for diagnostics.

## 9. Busy-polling and signaling decisions

No full-core busy-poll or spin-then-sleep variant was promoted.  The service
thread already performs a driver timeline wait followed by a bounded CQ poll,
and the affinity A/B showed no latency reduction.  No unsignaled SEND variant
was promoted: every gate remains failure-visible through a signaled SEND and
RECV completion.  This leaves error detection and fallback semantics identical
to the known-good transport.

## 10. End-to-end and stage evidence

The end-to-end matrix is the performance authority.  The promoted fast path
removes the previous integrated RDMA penalty: current RDMA is 86.43 ms/token
p50 versus TCP 88.57 ms/token p50.  The old asynchronous audit measured a
roughly +10.4 ms/token RDMA MoE delta; the matched ring-8 A/B removes that
direction and yields the 2.14 ms/token RDMA advantage above.

`DS4_QWEN_PROFILE=1` was attempted as a coarse stage cross-check.  Its command
buffer splitting is not lightweight on this driver: the promoted run failed
prefill synchronization, so that diagnostic is explicitly invalid for
throughput.  Its partial output showed the expected MoE dominance (642.9 ms
over 48 profiled prefill gates, 46.5% of the profiled batch), but it is not used
to claim a production stage speedup.  The valid transport audit and matched
end-to-end A/B are used instead.

## 11. Correctness, fallback, and safety

Passed:

* promoted fast versus rollback (`DS4_QWEN_RDMA_FAST_GATE=0`) full logits dump:
  byte-identical JSON, SHA-256
  `3dcb1f8573d38aaf1a82edb2bf96e37e53c7fd32c7413191545119df14ca9e73`;
* normal Qwen TCP and RDMA sessions, no desync, NaN, CPU fallback, or gate
  mismatch;
* `DS4_TP_RDMA_FAIL=1` on both Qwen ranks: the fast round failed loudly,
  both ranks disabled RDMA, and the same operation completed over TCP;
* `tests/test_tp_rdma_bulk` (including 48×10-KiB and injected fallback) and
  `tests/test_vk_tp`: all green;
* the diagnostic no-network/profile modes remain opt-in and are never selected
  by the production path.

## 12. DeepSeek non-regression

DeepSeek was run after the final source change with the existing row-gate path,
RDMA, 65/35 expert split, context 64, and two generated tokens.  It completed
with 11.54 t/s prefill and 22.06 t/s generation; row-gate rounds were
0.003–0.006 ms and all guards passed.  The prior valid control was 21.03 t/s
generation.  No DeepSeek model-path function, ownership rule, gate schedule,
merge policy, or transport framing was changed.

The Qwen flag is selected by `DS4_TP_MODEL_FAMILY_QWEN4_EXP` during hello.  A
non-Qwen peer never advertises `DS4_TP_HELLO_QWEN_FAST_GATE`, so DeepSeek
continues to use its original row-gate implementation.  The existing protocol
and Vulkan TP tests also pass.

## 13. Source modification map

Current-campaign functions:

| function | classification | purpose |
|---|---|---|
| `tp_hello_exchange` | shared helper, Qwen branch only | negotiate the Qwen fast bit; default-on for Qwen, `=0` rollback |
| `tp_qwen_fast_ring_size` | QWEN_ONLY | bounded 2/4/8/16 ring selector |
| `tp_rdma_qwen_fast_post_recv` | QWEN_ONLY | persistent registered receive posting |
| `tp_rdma_qwen_fast_gate_exchange` | QWEN_ONLY | guarded header+payload RC SEND/RECV |
| `ds4_tp_big_gate_exchange` | shared entry, Qwen exact-vector branch only | dispatch fast decode or unchanged legacy path |
| `ds4_vk_tp_service_thread` | shared diagnostic instrumentation only | optional service affinity/CPU/context-switch trace; default behavior unchanged |

`DEEPSEEK_PATH` modifications: **0**.  The worktree contains older unrelated
optimization changes; the table above is the set touched for this campaign.

## 14. Final TP decision

The promoted Qwen RDMA path is stable, deterministic, faster than TCP, and
faster than the matched world-1 p50.  The remaining distributed overhead is not
a positive TP penalty at end-to-end decode (86.43 ms/token versus 98.91 ms/token
world1 p50).  The residual 0.004 ms/gate CQ work and ordinary producer/merge
GPU scheduling are below the campaign’s stop threshold and are not worth a
new transport redesign.

**FREEZE TP-EP: YES.**  Keep the fast Qwen gate and its TCP rollback; do not
continue networking work in the next optimization campaign.

## 15. Exactly one next recommendation

Resume Qwen kernel/prefill optimization (WMMA/cooperative-matrix and full-chunk
grouped-MoE work) with TP-EP held fixed as the distributed control.
