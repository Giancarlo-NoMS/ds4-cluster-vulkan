# Handoff — Qwen TP-EP gate-boundary second-pass root-cause audit

Date: 2026-09-06

## Executive result

This second pass resumed after the Vulkan environment was reset. It added only
conditional gate telemetry and diagnostic harnesses; no production TP-EP
algorithm, transport protocol, model graph, kernel, quantization, world size,
MTP, or ownership change was made.

The clean five-run A/B still shows a Qwen RDMA decode penalty, but the new
fine-grained gate trace does **not** reproduce that penalty inside the Qwen
gate boundary:

| clean control | decode p50 | host ms/token p50 |
|---|---:|---:|
| Qwen TCP 50/50 | 7.43 t/s | 134.59 |
| Qwen RDMA 50/50 | 6.90 t/s | 144.93 |
| RDMA − TCP | — | **+10.34** |

For the final 48-gate steady-state trace, the measured boundary was instead
35.60 ms/token TCP versus 32.01 ms/token RDMA (mean), with p50 25.32 versus
24.14 ms/token. The per-layer Qwen phase trace also had essentially equal
exchange time (0.7965 versus 0.7907 ms/gate). Therefore the former
18.05 ms/token “RDMA fence residual” is not a stable production fact and must
not be carried forward as an RDMA gate cost.

The largest concrete measured operation in the boundary is the host wait for
the merge submission to complete (`vkWaitSemaphores` on the merge timeline):
about 0.74 ms/gate TCP and 0.66 ms/gate RDMA in the steady trace, multiplied
by 48 gates. It includes GPU merge execution because targeted GPU timestamp
queries were deliberately not enabled after the earlier driver-loss event.
It is a real common serialization cost, but it is not yet proven removable and
does not explain the clean RDMA-over-TCP total-token gap.

The primary decision-tree classification for this pass is **H — multiple
contributors / the clean whole-token delta is not localized to one measured
gate operation**. Within the gate itself, C (Vulkan timeline/command-buffer
serialization) is the dominant common cost. No optimization was implemented.

## 1. Binaries and exact test identity

| artifact | SHA-256 | use |
|---|---|---|
| `./ds4` (leader) and `/home/giancarlo/ds4/ds4` (worker) | `8ba24b3843d5c70e0a6fa0a6c5ddd87980f9bdd15c26d9095f58f36b0cb77f80` | current diagnostic build, synchronized on both nodes |
| `tests/test_tp_rdma_bulk` | `dbfa1154f923eabfa0adc9fdf3645e3ae805ba550554fb493b73c769069017da` | current raw-transport harness |
| clean five-run controls | `fef9278f198ad4920c8137eb253596364de65b6164fd15f2ebdf483b27dee410` | controls were run with all gate/stage tracing unset; the later changes only add work when audit variables are enabled |
| previous heavy timing build | `4118bb8d0f848304a82f6414a3835ef63a28eeb613bb7453a96c3fb61eff24e1` | historical profile only; not used as current authority |

Build and synchronization:

```sh
make -B vulkan tests/test_tp_rdma_bulk -j2
rsync -a --partial -c ./ds4 root@10.10.10.2:/home/giancarlo/ds4/ds4
```

The final build completed with warnings only. No `ds4` process remained on
either node after the runs.

Primary evidence files are `/tmp/audit-boundary-clean-{tcp,rdma}-leader-run1`
through `run5`, `/tmp/audit-boundary-steady-{tcp,rdma}-leader.log` plus their
`worker-copy` files, `/tmp/audit-boundary-phase-{tcp,rdma}-leader.log` plus
their worker copies, `/tmp/audit-boundary-empty3-{none,tcp,rdma}-{leader,worker}.log`,
`/tmp/audit-boundary-real-current-rdma-{leader,worker}.log`, and
`/tmp/audit-boundary-raw-current-{tcp,rdma}-run1` through `run5`.

The production control configuration was:

```text
model: Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf
prompt: "Explique brevemente o sistema ENSO, El Niño, La Niña e neutralidade."
context: 32768       seed: 42       generated: 32
world: 2             split: 50/50   grouped prefill: default
port: 50052          RDMA: rocep1s0f0, GID index 4
```

The short diagnostic harness used the same model/context/seed and prompt
`Explique o ENSO em duas frases.`; only its final 48 gates are used in the
empty-gate tables below.

## 2. Hardware and topology

- Leader: AMD Ryzen 7 8700G, 16 logical CPUs, one NUMA node, 96 GiB physical
  (about 91 GiB reported); AMD Radeon 780M integrated GPU, RADV PHOENIX.
- Worker: same CPU/GPU class, one NUMA node, 48 GiB physical (about 46 GiB
  reported).
- Dedicated network: leader `10.10.10.1`, worker `10.10.10.2`,
  `enp1s0f0np0`, 25 Gb/s, MTU 9000.
- RoCE device: `rocep1s0f0`, `PORT_ACTIVE`, `LINK_UP`, GID index 4, IB MTU
  4096.
- No third rank; all tests are world size 2.

## 3. Clean low-instrumentation controls

The five runs per mode used the exact production command line, grouped default,
`c32768`, seed 42, 50/50 split, and `-n32`. The old heavy stage profiler,
dispatch counter, and timestamp/count instrumentation were disabled. Every
run reached `generation stop`, and no transport error, digest error, NaN, or
desynchronization appeared in the leader/worker logs.

| mode | prefill min / p50 / max (t/s) | decode min / p50 / max (t/s) | host ms/token min / p50 / max |
|---|---:|---:|---:|
| world=1 reference (previous clean control) | 11.09 p50 (reference) | 9.91 p50 | 100.91 p50 (reference) |
| Qwen TCP, 5 runs | 12.69 / 12.88 / 13.01 | 7.40 / **7.43** / 7.54 | 132.63 / **134.59** / 135.14 |
| Qwen RDMA, 5 runs | 12.45 / 12.84 / 13.27 | 6.72 / **6.90** / 7.22 | 138.50 / **144.93** / 148.81 |

The p50 decode gap is 10.34 ms/token in this low-instrumentation control.
The earlier heavy-instrumentation authority (146.62 TCP versus 164.67 RDMA)
is retained only as historical context; it is not used as the second-pass
measurement.

The prefill result is close because grouped rows amortize the fixed boundary:
the observed grouped payloads are 16 rows (163,840 B) and 5 rows (51,200 B),
whereas decode exposes one 10,240 B gate in each of 48 layers. The Qwen router
and local expert work dominate the grouped prefill layer time; decode repeats
the boundary 48 times. This explains the different sensitivity without
claiming a raw RDMA wire disadvantage.

## 4. Exact active Qwen call chain

The active single-token chain is:

```text
qwen_moe_tensor (ds4.c:~59928)
  -> qwen_vulkan_moe_router
  -> qwen_moe_route_cpu (top-k/remap/weights/route digest)
  -> qwen_vulkan_moe_experts (records local routed expert work)
  -> qwen_vulkan_moe_tp_exchange (ds4.c:59530)
  -> ds4_gpu_tp_big_gate_encode_ex
  -> ds4_vk_tp_big_gate_kick_gate / ds4_vk_gate_kick
       vkEndCommandBuffer (producer)
       vkQueueSubmit (producer; signal arrival timeline)
       enqueue request to TP service thread
  -> TP service thread (ds4_vulkan.c:1368)
       vkGetSemaphoreCounterValue + vkWaitSemaphores(arrival timeline)
       ds4_tp_big_gate_exchange
         TCP: header send/receive, payload send/receive, cache flush
         RDMA: pre-post receive, decode-window drain, slab copies,
               ibv_post_send/recv, CQ polling, copy-out, no status RTT on RC
       vkGetSemaphoreCounterValue + vkSignalSemaphore(release timeline)
  -> ds4_gpu_begin_commands (merge command buffer)
  -> ds4_gpu_add_tensor (local partial + peer partial)
  -> ds4_vk_submit_cb(true)
       vkEndCommandBuffer (merge)
       vkQueueSubmit (merge; waits on release timeline)
       vkGetSemaphoreCounterValue + vkWaitSemaphores (merge completion)
  -> next layer command recording
```

The `encode_ex` wait is intentionally non-blocking in the stream-ordered
implementation (`ds4_gpu_tp_big_gate_wait` returns after queueing). Therefore
the merge command buffer can begin recording before the transport callback has
set T11. The GPU queue wait on the release timeline is the ordering mechanism;
the overlap is real and is why T0..T20 rows cannot be added as independent
serial durations.

The grouped path (`qwen_vulkan_moe_tp_exchange_batch`) follows the same chain
with `rows=16` or `rows=5` and a larger token-major payload. The RDMA and TCP
branches differ only inside `ds4_tp_big_gate_exchange`; route digest, session,
epoch, operation, and merge guards are shared.

## 5. T0..T20 trace definition and status

The `DS4_QWEN_GATE_AUDIT=1` line contains one record per gate on both ranks.
All times are `CLOCK_MONOTONIC` milliseconds; service-thread writes are
protected by the audit mutex.

| mark | implementation meaning |
|---|---|
| T0 | enter Qwen exchange, after route digest/metadata |
| T1 | producer `vkEndCommandBuffer` returned |
| T2 | producer `vkQueueSubmit` about to be called |
| T3 | producer `vkQueueSubmit` returned |
| T4 | service thread begins arrival-timeline wait |
| T5 | arrival timeline satisfied; producer source is complete |
| T6 | source partial is declared visible to the transport |
| T7 | transport preparation begins |
| T8 | transport payload/header posting begins |
| T9 | local transport completion (payload is locally available) |
| T10 | peer completion/status condition satisfied |
| T11 | remote partial ready for merge |
| T12 | merge command buffer begin/reopen returned |
| T13 | merge recording finalized (`vkEndCommandBuffer`) |
| T14 | merge `vkQueueSubmit` about to be called |
| T15 | merge `vkQueueSubmit` returned |
| T16 | merge completion wait begins |
| T17 | merge completion observed |
| T18 | next command buffer is ready (currently marked with T12 because the
       merge CB is the next CB; this is intentionally an overlap marker) |
| T19 | next useful work marker; current implementation records it after merge
       completion, so it is not used as an additive duration |
| T20 | exit exchange |

The targeted GPU timestamp pair requested for producer/merge was **not
inserted** in this pass. The existing full timestamp profiler perturbs the
driver and a prior attempt ended in `VK_ERROR_DEVICE_LOST`; it was kept off
for the clean A/B. Consequently T4–T5 and T16–T17 are measured host/driver
wait spans and are not falsely labeled as pure GPU compute.

## 6. Vulkan synchronization inventory

Counts below are from the final 48 real Qwen decode gates. The audit counter
inside the T0..T20 window sees one merge `vkBeginCommandBuffer`; the producer
begin happened before T0. The actual lifecycle therefore has two one-time
primary command buffers per gate.

| operation | calls/gate | calls/token (48 gates) | TCP vs RDMA | measured time |
|---|---:|---:|---|---|
| `vkQueueSubmit` | 2 | 96 | identical | submit call spans are ~0.001–0.002 ms; no submit-count delta |
| `vkEndCommandBuffer` | 2 | 96 | identical | sub-millisecond, below the gate waits |
| `vkBeginCommandBuffer` | 2 actual (1 inside T0..T20) | 96 | identical | sub-millisecond |
| `vkGetSemaphoreCounterValue` | 3 | 144 | identical | about 0.005 ms/call in the audit |
| `vkWaitSemaphores` | 2 | 96 | identical | producer wait ~0.31 ms/gate; merge wait ~0.66–0.74 ms/gate in the steady real trace |
| `vkSignalSemaphore` | 1 | 48 | identical | about 0.002 ms/call |
| `vkWaitForFences` / `vkGetFenceStatus` / `vkResetFences` | 0 | 0 | none | NOT PRESENT |
| `vkQueueWaitIdle` / `vkDeviceWaitIdle` | 0 | 0 | none | NOT PRESENT |
| `vkQueueSubmit2` | 0 | 0 | none | NOT PRESENT |
| `vkResetCommandBuffer` / `vkResetCommandPool` | 0 | 0 | none | NOT PRESENT; one-time CBs are allocated and retired |
| `vkFlushMappedMemoryRanges` / `vkInvalidateMappedMemoryRanges` | 0 | 0 | none | NOT PRESENT |

The historical same-token heavy counter (kept off for this pass) observed
2,325 dispatches and 1,953 barriers, or averages of 48.44 dispatches and
40.69 barriers per Qwen layer gate. The minimal boundary audit does not add a
per-command barrier counter and does not use those values to manufacture a
transport residual.

## 7. Command-buffer lifecycle

For every Qwen layer gate:

1. The producer CB was already open while local routed expert commands were
   recorded.
2. The gate ends and submits that CB once, signaling the arrival timeline.
3. The merge CB is allocated/begun once, records the partial add, ends and
   submits once with a timeline wait.
4. The host waits for the merge timeline before the next layer proceeds.

There is no third “resume” submit after merge. The next layer records into a
new one-time CB and eventually becomes the next producer submit. TCP and RDMA
use exactly the same two-submit/two-end lifecycle; RDMA does not add a Vulkan
submit or a fence. Command-pool/descriptor state is not reset per gate by a
reset call; the current code allocates one-time primary CBs and retires them
through the timeline pending list.

## 8. Real empty-Qwen-gate harness

`DS4_QWEN_EMPTY_GATE=1` keeps the real Qwen router, route digest, producer
submit, service thread, timeline signals, merge command, and 10,240-byte gate,
but replaces routed expert computation with a deterministic zero F32 vector.
It prints `INVALID correctness diagnostic` and is impossible to activate
without the explicit variable. Its output must never be used as inference
correctness evidence.

The final 48 gates of the current-hash `-n1` runs are:

| mode/rank | producer wait mean/p50 | transport prep mean/p50 | payload mean/p50 | peer mean/p50 | merge wait mean/p50 | T0→T20 mean/p50 |
|---|---:|---:|---:|---:|---:|---:|
| no network / leader | 0.0648 / 0.0590 | 0 / 0 | 0 / 0 | 0 / 0 | 0.1492 / 0.1320 | 0.1542 / 0.1365 |
| no network / worker | 0.0566 / 0.0590 | 0 / 0 | 0 / 0 | 0 / 0 | 0.1557 / 0.1685 | 0.1601 / 0.1720 |
| TCP / leader | 0.0632 / 0.0600 | 0.1066 / 0.0100 | 0.0409 / 0.0430 | 0.0234 / 0.0230 | 0.3435 / 0.2340 | 0.3486 / 0.2395 |
| TCP / worker | 0.0595 / 0.0590 | 0.0949 / 0.0670 | 0.0430 / 0.0410 | 0.0194 / 0.0175 | 0.3534 / 0.4055 | 0.3586 / 0.4090 |
| RDMA / leader | 0.0631 / 0.0595 | 0.1061 / 0.0125 | 0.1052 / 0.0535 | 0.0001 / 0 | 0.3821 / 0.2320 | 0.3876 / 0.2380 |
| RDMA / worker | 0.0602 / 0.0600 | 0.1437 / 0.0785 | 0.1014 / 0.0450 | 0.0001 / 0 | 0.4330 / 0.3535 | 0.4381 / 0.3635 |

Multiplying the leader means by 48 gives the waterfall:

| real gate harness | ms/token (mean) | increment over no-network |
|---|---:|---:|
| no network | 7.40 | — |
| TCP | 16.74 | +9.33 |
| RDMA | 18.60 | +11.20 |
| RDMA − TCP | +1.87 | integrated-mode difference |

The median waterfall is 6.55, 11.50, and 11.42 ms/token respectively. The
mean RDMA excess is driven by scheduling/header outliers; it is not the
10.34-ms clean production gap.

## 9. No-network real-gate control

`DS4_TP_AUDIT_NO_NETWORK=1` removes only the TCP/RDMA callback and peer wait
inside the service thread. Producer arrival, release signal, merge submit,
and command-buffer lifecycle remain real. It is also explicitly marked
`INVALID correctness diagnostic` and never becomes a default.

The no-network leader result is 0.1542 ms/gate mean, 0.1365 ms/gate p50,
7.40 ms/token over 48 gates. This is the measured lower bound for the real
Qwen boundary on the current run; it is not a raw transport benchmark.

## 10. Raw transport lower bound

The current `tests/test_tp_rdma_bulk` binary ran five repetitions for each
transport with persistent buffers, exactly 48 sequential messages, and exactly
10,240 bytes/message. Every repetition reported `ALL OK` on both ranks.

| transport | rank 0 median of five run summaries (avg / p50 / p95 ms/message) | rank 1 median |
|---|---:|---:|
| TCP | 0.018 / 0.017 / 0.022 | 0.018 / 0.017 / 0.022 |
| RDMA | 0.014 / 0.013 / 0.014 | 0.014 / 0.013 / 0.014 |

The raw RDMA path is about 0.004 ms/message faster at the median (roughly
0.19 ms/token over 48 messages). The integrated Qwen difference therefore
does not originate from the isolated 10-KiB wire operation.

## 11. RDMA WR/CQ/poll audit

In the real current-hash Qwen run (`-n1`, final 48 gates, leader):

- `ibv_reg_mr`: once when the TP slab is attached (`ds4_tp_attach_slab`),
  not per gate; `ibv_dereg_mr`: once at TP close.
- `ibv_post_send`: 1/gate; `ibv_post_recv`: 1/gate for the 10-KiB decode
  payload; both are signaled/paired as shown by the two CQEs/gate.
- CQ polling: 14.73 calls/gate in this run, 0.0114 ms wall and 0.0112 ms
  thread CPU per gate, or 0.55 ms/token of CQ-call time. The earlier long
  steady trace measured 199.75 polls/gate and 0.00975 ms wall/gate; the
  iteration count varies with when completions become visible, while the
  elapsed cost remains small.
- `rdma_copy_ms`: 0.02398 ms/gate (send staging plus receive copy-out),
  1.15 ms/token. This is the Qwen integrated path (`direct=0`), not the raw
  harness (`direct=1`).
- `rdma_post_ms`, `rdma_prepare_ms`, `rdma_drain_ms`, and `rdma_sync_ms` were
  below the displayed 0.001 ms/gate in successful RC gates.
- `rdma_header_ms` includes the TCP control header handshake. Successful RC
  gates still show exactly one TCP send and one TCP receive for that header;
  the fast-status path emits no per-gate TCP status RTT (`rdma_sync_ms=0`).

The CQ wall and thread-CPU numbers are close, and there is no multi-millisecond
CPU spin. The service thread does alternate GPU timeline wait → verbs poll →
host timeline signal, but the measured CQ polling itself is sub-millisecond per
gate.

## 12. TCP control/syscall audit

For a 10,240-byte Qwen big gate, the successful TCP path uses the same header
guards plus payload stream:

- leader steady trace: approximately 2 `send` calls, 3 `recv` calls, and one
  conditional `poll` per gate (the exact recv/poll count rises when the
  non-blocking socket is not immediately ready);
- `TCP_NODELAY` is enabled; socket buffers are 4 MiB;
- header and payload are not silently omitted, and the route/session/epoch/op
  guards are checked on every header;
- the receive lands in the host-visible destination partial and then executes
  `_mm_clflush` per cache line plus `_mm_sfence` before the GPU release;
- measured TCP syscall time is about 0.05 ms send + 0.01 ms receive per gate;
  `tcp_flush_ms` is below 0.001 ms/gate (formatted as 0.000 in the logs).

RDMA does not eliminate the header/control exchange: one TCP header send and
one TCP header receive remain in every successful RDMA big gate. It does
eliminate the status round trip on the RC fast path.

## 13. Exact memory and staging topology

The Qwen routed partial is `n_embd=2560`, F32, hence 10,240 bytes.

```text
Qwen TCP
  GPU routed expert writes
    -> driver-allocated HOST_VISIBLE | HOST_COHERENT mapped tensor
    -> TCP send directly from that mapped pointer
  TCP receive
    -> driver-allocated HOST_VISIBLE | HOST_COHERENT peer partial
    -> clflush/sfence (CPU visibility)
    -> GPU merge command reads the same mapped allocation

Qwen RDMA
  GPU routed expert writes
    -> driver-allocated HOST_VISIBLE | HOST_COHERENT routed tensor
    -> memcpy to anonymous, 2-MiB-aligned, no-THP userptr TP slab
    -> slab is imported into Vulkan and persistently registered with ibv_reg_mr
    -> NIC SEND/RECV
  RDMA receive
    -> persistent registered slab receive region
    -> memcpy to the driver-allocated HOST_VISIBLE peer partial
    -> GPU merge command reads the peer partial after the release timeline
```

Vulkan driver memory selection prefers `DEVICE_LOCAL | HOST_VISIBLE |
HOST_COHERENT` on this UMA system and falls back to HOST_VISIBLE|HOST_COHERENT.
The RDMA slab is deliberately anonymous userptr memory because registering the
driver TTM arena fails; it is small and persistent. There is no per-gate
`ibv_reg_mr`/`dereg_mr` and no hidden CPU expert fallback.

## 14. Cache-flush and mapped-memory audit

The active Qwen gate path contains no calls to
`vkFlushMappedMemoryRanges` or `vkInvalidateMappedMemoryRanges`; the selected
Vulkan memory is HOST_COHERENT. The only explicit cache operation is the TCP
receive `_mm_clflush` + `_mm_sfence`. Its measured cost is below the 1-µs
display precision per 10-KiB gate and therefore below 0.05 ms/token for 48
gates. RDMA uses the NIC DMA slab and does not call the TCP flush routine.

The verbs path uses release/acquire C11 fences around posting/consuming the
registered slab, but no additional Vulkan cache flush is hidden there.

## 15. Minimal 48-layer decomposition and rank histogram

The final 48-layer `DS4_QWEN_TP_EP_TRACE=1` sample (same prompt, grouped
disabled only for the causal single-token path) produced:

| Qwen phase, mean ms/gate | TCP | RDMA |
|---|---:|---:|
| router | 0.1522 | 0.1541 |
| host route/remap | 0.0225 | 0.0224 |
| local routed expert | 0.0186 | 0.0198 |
| exchange function | 0.7965 | 0.7907 |
| total Qwen MoE phase | 0.9898 | 0.9870 |

The phase totals differ by only -0.13 ms/token in favor of RDMA, while the
clean whole-token A/B differs by +10.34 ms/token. This is the evidence that
the current clean regression is not a measured RDMA gate operation.

Arrival-wait histogram for the final 48 decode gates (milliseconds,
`T4→T5`):

| transport/rank | <0.25 | 0.25–0.50 | 0.50–1.00 | >1.00 | mean |
|---|---:|---:|---:|---:|---:|
| TCP leader | 4 | 44 | 0 | 0 | 0.3124 |
| TCP worker | 2 | 45 | 1 | 0 | 0.3260 |
| RDMA leader | 3 | 44 | 1 | 0 | 0.3175 |
| RDMA worker | 3 | 45 | 0 | 0 | 0.3176 |

There is no rank-arrival imbalance large enough to explain the clean 10.34
ms/token delta.

## 16. Concrete gate accounting

The table uses the final 48-gate steady trace. Rows are measured spans; they
are intentionally **not summed as independent serial costs**, because T12–T13
merge recording overlaps the service-thread transport (T12 is often earlier
than T11). The final T0→T20 row is the measured critical-path wall time and
has zero unexplained remainder inside the instrumented boundary.

| measured operation | TCP ms/gate mean (×48) | RDMA ms/gate mean (×48) |
|---|---:|---:|
| producer arrival/timeline wait, T4→T5 | 0.3124 (**14.995**) | 0.3175 (**15.239**) |
| transport preparation/header, T7→T8 | 0.2303 (**11.053**) | 0.1700 (**8.162**) |
| payload/CQ completion, T8→T9 | 0.0426 (**2.044**) | 0.0576 (**2.766**) |
| peer/status completion, T9→T10 | 0.0206 (**0.990**) | 0.0001 (**0.007**) |
| remote-ready handoff, T10→T11 | 0.0116 (**0.558**) | 0.0097 (**0.463**) |
| merge command recording/submit calls | <0.003 (**<0.15**) | <0.003 (**<0.15**) |
| merge host/timeline completion, T16→T17 | 0.7366 (**35.356**) | 0.6620 (**31.774**) |
| **measured gate boundary, T0→T20** | **0.7417 (35.601)** | **0.6670 (32.014)** |

The common Vulkan boundary is therefore concrete: two submits and two end
calls per gate, with the largest wall span being the merge completion wait.
The RDMA-specific measured additions are staging (~1.15–1.21 ms/token in the
real trace), CQ call time (~0.54 ms/token in the current short run), and the
TCP header control exchange. Raw RDMA is still faster than raw TCP.

For the full clean token, the current fine trace accounts for the entire
instrumented exchange boundary but not every non-MoE model stage. The
10.34-ms clean total-token delta is therefore classified as **not localized**,
not silently assigned to “fence residual.” Assigning it to a gate operation
would contradict the measured T0→T20 and phase A/B data.

## 17. Dominant concrete call and decision

The first concrete call by measured gate wall time is the merge-side
`vkWaitSemaphores`/timeline completion span (T16→T17): 0.7366 ms/gate TCP and
0.6620 ms/gate RDMA in the steady trace, 35.36 and 31.77 ms/token as a
48-gate multiplier. It is the largest common serialization span, but GPU
timestamps are required before deciding whether it is device execution,
driver scheduling, or removable host waiting.

Decision-tree classification for the current clean RDMA-over-TCP regression:

**H — multiple contributors / not localized to one gate operation.**

Measured exclusions:

- A (raw small-message latency): excluded; RDMA is faster in the raw 48×10-KiB
  test.
- B (memcpy): measured ~1.15 ms/token in integrated RDMA, too small and not a
  TCP-vs-RDMA explanation by itself.
- D (rank imbalance): excluded by the arrival histogram.
- F (control round trip): successful RC gates have no status RTT; the header is
  measured and included, but its p50 is small and its mean is outlier-sensitive.
- G (gate granularity): 48 gates/token is the multiplier, not a proven root
  operation; it was not changed.

## 18. Optimization decision

No optimization was implemented. In particular, the following were not
changed: ownership, TP partition, RDMA/TCP semantics, QSA/GDN, expert kernels,
quantization, grouped prefill, world size, MTP, speculative execution, or
command-buffer structure. There is no post-change A/B table because there was
no production change.

## 19. Correctness and safety

Production clean controls retained the route digest and session/epoch/op
guards, exact routed partial merge, and the existing no-CPU-fallback behavior.
All raw transport runs passed payload checks on both ranks. Empty-gate and
no-network runs print explicit invalid-diagnostic warnings and are never
enabled by default. No final run showed digest divergence, NaN, desync, or
transport fallback.

DeepSeek fine-grained data was **not available in this pass**. The historical
valid DeepSeek RDMA control remains in the previous handoff (11.20 t/s decode;
row-gate round about 0.01229 ms), but a fresh large-arena attempt hit
`VK_ERROR_DEVICE_LOST` before connection and is excluded. It does not block
the Qwen conclusion, and filesystem/SSD investigation is out of scope here.

## 20. Exactly one next recommendation

After a clean driver reset, add only a targeted Vulkan timestamp pair around
the producer routed-expert completion and the merge command, then repeat one
TCP/RDMA A/B with the current minimal gate trace. This is the single remaining
measurement needed to split the 0.31/0.32-ms producer waits and 0.66/0.74-ms
merge waits into GPU execution versus host/driver scheduling before selecting
any optimization.
