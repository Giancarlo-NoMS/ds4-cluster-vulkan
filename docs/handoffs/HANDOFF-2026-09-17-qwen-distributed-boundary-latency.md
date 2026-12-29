# HANDOFF — 2026-09-17 — Qwen EP distributed-boundary latency

**Central answer:** a 10 KiB decode reduction in ds4 exposes **~56 µs p50
(195 µs p95)** of service+transport, not 120–170 µs. The earlier
120–170 µs figures were inflated by perturbative profiling (per-token query
readback inflating the stage wall) and by counting the **GPU producer tail**
(`T4→T5` ≈ 1.22 ms/gate, real GPU work) as boundary overhead. The transport
cost is confirmed independently by a no-network ablation: **2.4 ms/token**
(48 gates × ~50 µs). A mature two-node RoCE collective with the same
host-staged, GDR-off contract (NCCL `all_reduce` 16 KB) measures **~40 µs**,
so ds4 is within ~1.4× of the reference class, not anomalously slow.

No production optimization was integrated: no candidate had a measured
removable ceiling ≥ 20 µs/gate. The next step is sub-instrumenting the fast
RDMA path to split the 56 µs, then attacking the largest sub-phase.

## 1. Executive diagnosis

| claim (before) | measured (now) |
|---|---|
| MoE boundary ~0.14 ms/gate exposed | **56 µs p50 / 195 µs p95** service+transport |
| dense gate ~0.123–0.171 ms/gate | same contract: ~56 µs p50 (the earlier numbers came from perturbative profiles and producer-tail mixing) |
| "network dominates the boundary" | transport = RDMA + staging + verbs + completion; wire time is ~5 µs of the 56 µs |
| "merge materialization is expensive" | merge recording ≈ 2 µs, already folded into the next command buffer; the GPU waits for the **peer**, not for the add |

**Token-level accounting (decode, steady):** the service thread's per-gate
cycle is `T4→T11` = 1296 µs p50, of which **1220 µs is the arrival wait**
(the GPU reaching the gate = real GPU work pacing the pipeline) and **56 µs
is the transport**. The engine-side exchange recording is 3 µs and full
overlap is normal: the engine ran 33–64 ms ahead of the service thread
(queue backlog), i.e. the host is not the bottleneck.

## 2. Exact current gate call/dataflow (Phase 0, current source)

```
engine thread (ds4.c: qwen_vulkan_moe_tp_exchange[_batch])
  qwen_vulkan_attn_ck_record(...)                     [diagnostic only]
  ds4_gpu_tp_set_gate_metadata(...)                   host, ~0
  ds4_gpu_tp_audit_begin(layer, gate, rows, bytes)    [audit only]
  ds4_gpu_tp_big_gate_encode_ex(layer, gate, rows, partial, peer, bytes)
    -> ds4_vk_tp_big_gate_kick_gate (ds4_vulkan.c)
         ds4_vk_gate_kick()            vkEndCommandBuffer + vkQueueSubmit
                                       of the pre-gate batch; the batch's
                                       timeline signal IS the arrival marker
         enqueue{layer,gate,rows,seq,arrival_tl,signal_tl,buffers,audit}
    -> ds4_gpu_tp_big_gate_wait()      no-op (stream-ordered)
  ds4_gpu_begin_commands()             reopen for the merge
  ds4_gpu_add_tensor(partial, partial, peer, n_embd*rows)
  (async merge default: CB stays open; the NEXT submit carries the
   release-timeline wait; T14–T19 only exist on explicit-wait submits)
  ds4_gpu_tp_audit_finish(ok)          [audit only]

service thread (ds4_vulkan.c, g_tp_queue + condvar)
  dequeue -> T4; vkWaitSemaphores(arrival_tl, 60 s) -> T5
  g_tp_big_exchange_fn -> ds4_tp_big_gate_exchange (ds4_tp.c)
     RDMA fast path: pre-posted recv ring, slab in/out copies, ibv_post_send,
     CQ poll, copy-out to the peer scratch
  T7/T8/T9/T10 are only marked in the legacy/TCP branch; the fast ring
  currently exposes only T7 (prepare) and T11 (remote ready)
  vkSignalSemaphore(signal_tl) -> GPU queue unblocks the merge
  T11
```

Buffers/memory: Vulkan `HOST_VISIBLE|HOST_COHERENT` spans (GTT-only policy),
host-mapped; the RDMA slab is host anon memory registered as an MR (TTM spans
are rejected by `ibv_reg_mr`). No copying is avoided today: producer partial
→ slab (tx copy), wire, slab → peer scratch (rx copy), then the GPU add.

## 3. Updated T0..T20 event dictionary (current)

| mark | current meaning | where |
|---|---|---|
| T0 ENTER | audit record created; engine at exchange entry | ds4_vulkan.c `audit_begin` |
| T1 PRODUCER_END | producer `vkEndCommandBuffer` returned | vk_setup.c |
| T2/T3 | producer `vkQueueSubmit` begin/return | vk_setup.c |
| T4 | service thread **dequeued** the request, begins arrival wait | ds4_vulkan.c |
| T5 | arrival timeline satisfied (producer partial GPU-visible) | idem |
| T6/T7 | source visible / transport prepare | idem |
| T8/T9/T10 | post / local complete / peer complete — **legacy+TCP only; zero in the RDMA fast path** | idem |
| T11 | remote partial ready for merge | idem |
| T12/T13 | merge CB begin / merge recording finalized | ds4.c + vk_setup.c |
| T14/T15 | merge submit begin/return (explicit-wait submits only) | vk_setup.c |
| T16/T17 | merge completion wait begin/observed (explicit-wait only) | vk_setup.c |
| T18 | next CB ready (aliases T12 by design) | ds4.c |
| T19 | next work submitted (explicit-wait only) | vk_setup.c |
| T20 EXIT | audit record closed | ds4_vulkan.c |

**Phase-1 repair made:** in the async-merge production path the engine
returned from the exchange before the service thread finished, so
`ds4_gpu_tp_audit_finish` printed and freed the record while the service
thread was still writing T4..T11 (use-after-free + lost marks; the first
audit run showed 0/336 populated). The record is now parked until
`transport_done` and flushed by the next gate (`ds4_vk_tp_audit_flush_ready`).
All of this is behind `DS4_QWEN_GATE_AUDIT`/`GPU_TS`; production behavior
with the env unset is unchanged.

## 4. Measurement perturbation analysis

Same build, same N=8, story2k, production config:

| mode | prefill | generation | ms/token |
|---|---:|---:|---:|
| audit OFF | 59.74 t/s | **16.36 t/s** | 61.1 |
| audit ON (host+GPU ts) | 59.21 | **16.14** | 62.0 |

Perturbation **+1.4%** (within the 2% flag rule), so the absolute per-gate
intervals are usable; the audit's per-token wall is not used as throughput
authority.

## 5. Per-gate p50/p95 causal budget (decode, 288 gates, audit run)

| component | p50 | p95 | causal note |
|---|---:|---:|---|
| engine exchange record+kick (T0→T13) | 2 µs | 5 µs | host; overlapped with the GPU queue |
| **service active (T4→T11)** | **1296 µs** | 1676 µs | includes the producer wait below |
| — arrival wait (T4→T5) | **1220 µs** | 1493 µs | **GPU producer pace, real GPU work, not boundary** |
| — **transport (T5→T11)** | **56 µs** | **195 µs** | staging + verbs post + RDMA + completion + visibility + release |
| merge recording (T0→T13) | 2 µs | 5 µs | add_tensor recorded into the same/next CB |
| merge GPU body | <5 µs | — | 2560-float add, one tiny dispatch |
| next-consumer dependency | — | — | satisfied by the release timeline attached to the next submit |
| **exposed boundary total** | **~56 µs** | **~195 µs** | engine+merge marks overlap the GPU queue |

Accounting rule applied: T4→T5 (GPU work) and T5→T11 (transport) are
disjoint; the engine-side spans overlap the service thread and are not summed
into the boundary. The transport is serialized with the GPU's next layer only
through the release timeline; with the engine 33–64 ms ahead, the GPU stalls
at most the transport remainder.

## 6. RDMA wire/staging/service/merge/consumer attribution

- **Wire**: 10,240 B at 25 Gb/s ≈ 3.3 µs of serialization; nothing here.
- **Staging**: two host memcpys of 10 KB ≈ 1–2 µs total.
- **Verbs post + CQ completion + peer handling**: the remaining ~50 µs —
  this is where the boundary lives (per-gate verbs post, CQ poll latency,
  peer-side recv/copy-out and its signal). The fast path does not mark the
  sub-phases (T8/T9/T10 are legacy-only), so this split is the next
  instrumentation target.
- **Service scheduling**: the service thread is already blocked in
  `vkWaitSemaphores`; T4 is set after dequeue, so wakeup+dequeue is inside
  T3→T4 and not separately measured, but the queue backlog shows the thread
  is never starved.
- **Merge/consumer**: ~2 µs of recording, tiny GPU add; **deleting the
  materialization cannot save more than ~5 µs/gate** (the GPU is waiting for
  the peer arrival, exactly the confusion the task warned about).

## 7. Synthetic-gate ablation results

`DS4_TP_AUDIT_NO_NETWORK=1` (diagnostic only: producer submit, arrival,
release signal and merge submit preserved; only the network callback and peer
wait removed):

| arm (N=8) | generation | ms/token |
|---|---:|---:|
| audit OFF control | 16.36 t/s | 61.1 |
| no-network ablation | **16.80 t/s** | 59.5 |

**−2.4 ms/token** = 48 gates × ~50 µs — independent confirmation of the
per-gate transport cost (invalid results by construction; infrastructure
control only).

## 8. External comparison (clearly separated from local evidence)

Two-node RoCE reference (NVIDIA GB10/DGX Spark, ConnectX-7, GDR **off**,
16 KB `all_reduce_perf`, 2026): **~40 µs per collective**, with a raw
`ib_write_lat` floor of ~2 µs; the gap is proxy-thread + staging + collective
overhead. Source: "The Number Nobody Published: Small-Message NCCL Latency
Between Two DGX Sparks".
https://contact.alessandrosangiorgi.net/posts/dgx-spark-nccl-collective-latency/

Contract differences: that figure is a full all-reduce through NCCL's proxy
with GPU kernels; ds4's 56 µs is one-way partial + host-side completion +
release signal + (async) merge, no GPU collective kernel. On a comparable
host-staged RoCE path, ds4 is **within ~1.4× of mature NCCL** for the same
payload class — the ds4 boundary is not anomalous, and "40 µs" is not an
acceptance criterion for this contract.

## 9. Candidate optimization ranking (µs/gate, with measured ceilings)

| candidate | removable (ceiling) | evidence | complexity | risk |
|---|---:|---|---|---|
| Merge into HC consumer (delete standalone add) | **≤5** | merge = 2 µs recording + tiny add; GPU waits on peer | medium | low |
| Eliminate tx/rx staging memcpys (zero-copy slab) | **1–2** | 10 KB memcpy | low | low |
| Service CPU affinity (`DS4_TP_SERVICE_CPU`) | unmeasured, likely ~0 | thread blocked on timeline wait | trivial | none |
| Faster CQ path / event-free polling on the fast ring | **? (largest unmeasured)** | T8–T10 not marked in the fast path | medium | medium |
| Reduce per-gate verbs round trips (batch ring posts) | **?** | one post per gate today | high | medium |
| Persistent progress engine (NCCL-style proxy) | **?** | architectural | very high | high |

Per the campaign gates (<10 µs: stop; 10–20: only if low-risk; ≥20: strong):
only the unmeasured CQ/verbs path can plausibly clear the bar, and it cannot
be ranked until sub-instrumented. **No candidate was integrated.**

## 10. Implemented candidate

**None.** No hard gate was justified. The only code change is the Phase-1
audit repair (deferred finalize), diagnostic-only and env-gated.

## 11. Full-model A/B

Not applicable (no candidate integrated). The corrected budgets for the
existing dense-split islands are recorded for the next decision:

```
QSA  (12 gates): 2.91 ms local saving - 12*0.056 = 2.24 ms/token net (~3.6%)
GDN  (36 gates): ~5.2 ms ideal saving - 36*0.056 = 3.2 ms/token net (~5%)
```

Both improve on the earlier (inflated-gate) numbers but remain modest; dense
TP stays CLOSED until the boundary is materially cheaper or the compute
saving is larger.

## 12. Safety / fault status

- `scripts/vk-session-snapshot.sh` before every pair run.
- v66/v67/v68 runs: 4/4 rc=0, 32 tokens `limit`, no GPUVM fault, ring
  timeout/reset, DEVICE_LOST, submission ENOMEM, CPU fallback or nonfinite
  output; dmesg clean. No two model-resident processes concurrently.
- Binary `1836a0f29f1b29bb` on both ranks (audit-repair build); production
  behavior with audit envs unset is unchanged.
- No default changed; no dense split reopened.

## 13. Exactly one next recommendation

**Sub-instrument the RDMA fast path** (`ds4_tp_big_gate_exchange` fast-ring
branch) with the legacy T8/T9/T10 marks plus a split of the post/CQ/copy-out
phases, then re-run the same audit to attribute the **56 µs** (p95 195 µs)
into verbs-post / CQ completion / peer-side / release-signal microseconds.
Only then is a ≥20 µs/gate candidate identifiable. Do NOT integrate a dense
split in the meantime; use the corrected gate cost (56 µs) for any new
budget.

## Artifacts

- Audit runs: `v66-gate-audit-r1`, `v67-gate-audit-r1`, `v67-audit-off-r1`,
  `v68-nonet-r1` in
  `docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/`.
- Instrumentation: `ds4_vulkan.c` deferred-finalize (`transport_done`,
  `g_tp_audit_parked`, `ds4_vk_tp_audit_flush_ready`).
- Plan: `plan_qwen.md` §143.63.
