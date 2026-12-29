# Handoff — Qwen vs DeepSeek TP-EP synchronization and Qwen fix

Date: 2026-09-06  
Scope: second-pass synchronization comparison and one Qwen-only optimization.

## Executive result

The regression was not the RDMA wire. Qwen was closing, submitting, and
host-waiting a merge command buffer after every one of its 48 decode gates.
DeepSeek uses the same stream-ordered timeline mechanism but leaves the
continuation in the GPU queue: the remote partial is consumed by the next
GPU operation and the CPU waits only at a real readback/token boundary.

The first Qwen-only fix ports that synchronization principle without touching
DeepSeek model code or TP ownership:

```text
Qwen before:
  producer submit -> transport -> merge submit -> host merge wait -> next layer

Qwen after:
  producer submit -> transport -> merge recorded with timeline dependency
                  -> next legal GPU work recorded -> wait only at a true CPU
                     dependency (router readback/final token boundary)
```

`DS4_QWEN_ASYNC_MERGE` is now enabled by default only in the Qwen
single-token TP-EP path. `DS4_QWEN_ASYNC_MERGE=0` is an explicit rollback to
the old synchronous behavior. Grouped prefill and DeepSeek retain their old
behavior.

With `c32768`, 50/50 split, the five-run decode medians were:

| path | production/synchronous | Qwen asynchronous continuation |
|---|---:|---:|
| Qwen TCP | 8.21 t/s (121.8 ms/token) | **12.26 t/s (81.6 ms/token)** |
| Qwen RDMA | 7.73 t/s (129.4 ms/token) | **11.11 t/s (90.0 ms/token)** |

The short exact-logits A/B produced byte-identical JSON. All 20 Qwen A/B
processes completed without a transport error, digest failure, desync, NaN,
or CPU fallback. A final DeepSeek RDMA smoke with the final binary completed
normally (21.70 t/s generation, every row gate `ok=1`).

The remaining RDMA-over-TCP whole-token difference is outside the raw wire and
is measured in the coarse integrated MoE stage (+10.4 ms/token in the paired
macro trace). It is not changed in this task.

## 1. Exact artifacts and test identity

- Git base: `c50e4d40e1b5896e818b8ad5d68d5265b0e24a6b`.
- The worktree was already dirty before this task (588 paths); the source
  classification below refers only to symbols changed for this audit/fix.
- Final Vulkan binary (leader and worker):
  `051fa991ba7345b467029a6649ffa35eaca43a874933e06c261f3ef556dccbb6`.
- Final raw RDMA test binary:
  `d57e4dfeeec2a1e1734a3a2b7108110edd3adc011c94516a93a72042f0e07062`.
- The worker copy was verified with the same SHA-256.
- Build: `make -B vulkan -j2` (warnings only).

Qwen model:

```text
leader: /home/terminator/ai_models/Qwen3.8-Flash-Next/
        Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf
worker: /home/giancarlo/ai_models/Qwen3.8-Flash-Next/
        Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf
```

DeepSeek control model:

```text
/home/{terminator,giancarlo}/ai_models/Deepseek-v4-U2-GGUF/
DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix/
DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix.gguf
```

The distributed command line used `--transport tcp` or `--transport rdma`,
RDMA device `rocep1s0f0`, GID index `4`, port `50052`, `--tp-expert-percent
50`, seed `42`, prompt `Explique brevemente o sistema ENSO, El Niño, La Niña e
neutralidade.`, `c32768`, and grouped prefill default. A/B runs generated
eight tokens; the exact-logits correctness pair generated four tokens at
`c128` to keep the dump small.

Evidence logs are in `/tmp/qwen_{sync2,async2,tcp_sync2,tcp_async2}_*`,
`/tmp/qwen_gpu_ts2_*`, `/tmp/qwen_gpu_ts_tcp2_*`,
`/tmp/qwen_macro_{tcp,rdma}_*`, `/tmp/qwen_default_*`,
`/tmp/qwen_correct_{sync,async}.*`, and
`/tmp/deepseek_guard_final_*`.

## 2. Hardware and topology

- Leader: Ryzen 7 8700G, 96 GiB, Radeon 780M/RADV PHOENIX.
- Worker: same CPU/GPU class, 48 GiB.
- Leader/worker addresses: `10.10.10.1` / `10.10.10.2`.
- Dedicated 25 Gb/s link, MTU 9000; RoCE `rocep1s0f0`, port active, GID 4.
- World size remained exactly two; no third rank or partition change.

## 3. Active Qwen call chain

The decode path observed in the source and logs is:

```text
qwen_vulkan_executor_eval_token
  -> qwen_vulkan_hc_mix_device / GDN or QSA
  -> qwen_moe_tensor
       -> qwen_vulkan_moe_router
       -> qwen_moe_route_cpu (top-k, remap, route digest)
       -> qwen_vulkan_moe_experts
            -> local routed expert command recording
            -> qwen_vulkan_moe_tp_exchange
  -> ds4_gpu_tp_big_gate_encode_ex
       -> ds4_vk_tp_big_gate_kick_gate
       -> ds4_vk_gate_kick
            -> vkEndCommandBuffer (producer)
            -> vkQueueSubmit (arrival timeline signal)
            -> enqueue request to TP service thread
  -> TP service thread
       -> wait for arrival timeline
       -> TCP or RDMA exchange
       -> signal release timeline
  -> ds4_gpu_begin_commands (merge continuation)
  -> ds4_gpu_add_tensor(local_partial, peer_partial)
  -> old default: ds4_gpu_end_commands
       -> vkEndCommandBuffer
       -> vkQueueSubmit(waiting on release timeline)
       -> host wait for merge completion
  -> qwen_vulkan_hc_combine_device and next layer
```

The transport request retains the existing session, epoch, operation,
proposal, route-digest, and peer-completion guards. TCP and RDMA differ only
inside the exchange service; the Qwen merge expression is the same.

The new Qwen branch stops before the old `ds4_gpu_end_commands()` call. The
merge add and the following HC/router work remain in the active command
buffer. `ds4_vk_submit_cb` still carries the release-timeline wait, so the
GPU dependency is not removed. A later host readback (the Qwen router reads
GPU logits) or the final token boundary submits/waits before CPU consumption.

## 4. Active DeepSeek call chain

The Vulkan DeepSeek decode still enters the historically named
`metal_graph_encode_decode_layer_phase` function. The active TP-EP branches
are:

```text
metal_graph_encode_decode_layer_phase
  -> local attention partial
  -> ds4_gpu_tp_gate_encode(layer, DS4_TP_GATE_ATTN)
       -> ds4_vk_gate_kick (producer end + one submit)
       -> TP service thread / TCP or RDMA
       -> release timeline signal
  -> ds4_gpu_add_tensor or HC expand using tp_out/tp_in directly
  -> local shared/routed FFN work
  -> ds4_gpu_tp_gate_encode(layer, DS4_TP_GATE_FFN)
       -> ds4_vk_gate_kick (producer end + one submit)
       -> TP service thread / release timeline
  -> ds4_gpu_add_tensor or HC expand using the remote partial directly
  -> outer layer/token command boundary
       -> ds4_gpu_end_commands only when the graph reaches a real boundary
```

`ds4_gpu_tp_gate_encode()` deliberately does not host-wait. The gate kick
ends/submits the producer, while the next GPU submit carries the release
timeline wait. DeepSeek has no Qwen-style immediate `merge submit + host wait`
after each gate. The remote partial feeds the next HC/add operation directly
on the GPU; there is no CPU vector merge. The service thread can wait on the
arrival timeline and perform transport without waking the main model thread
for every gate.

The final DeepSeek source path was not selected by RDMA/world-size/model-generic
conditions; no DeepSeek branch was changed.

## 5. Required Qwen vs DeepSeek structural table

| property | Qwen TP-EP | DeepSeek TP-EP |
|---|---|---|
| layers | 48 | 43 in the control model |
| gates/token | **48** (one routed FFN gate/layer) | **86** (ATTN + FFN per layer) |
| gate primitive | `big_gate` output-vector exchange | row gate |
| payload | 2,560 F32 = **10,240 B/gate** | 4,096 F32 = **16,384 B/gate** in the observed row trace |
| local producer | routed Qwen expert result | attention/FFN partial |
| producer CB close | yes, at gate kick | yes, at gate kick |
| producer submit | one/gate | one/gate |
| producer host wait | service-thread arrival timeline; old path then waited again at merge | service-thread arrival timeline; no main-thread merge wait |
| merge | GPU add of local + peer routed vector | GPU add/HC expand consumes `tp_out`/`tp_in` directly |
| separate merge CB | **yes before this fix** | no per-gate merge CB |
| host wait after merge | **yes before this fix** | no per-gate host wait |
| next layer begins after | old path: merge wait; new path: queue-ordered continuation | queued GPU dependency / outer boundary |
| submits/gate | 2 before fix; one producer plus an open continuation after fix | one producer plus continuation |
| main-thread waits/gate | 2 boundary waits before fix; no immediate merge wait after fix | no immediate merge wait |
| observed transport round | raw 10 KiB: TCP ~0.017 ms, RDMA ~0.013 ms | row trace RDMA commonly 0.003–0.004 ms |

This is why “DeepSeek has no synchronization” would be wrong. Both paths use
timeline synchronization; DeepSeek amortizes it by keeping the GPU dependency
in the stream instead of forcing a CPU-visible completion after every gate.

## 6. Minimal GPU timestamp and host-boundary results

The dedicated query pool is enabled only by `DS4_QWEN_GATE_GPU_TS=1`; the
older full dispatch profiler was not enabled. The final 48 single-row decode
gates were selected from each rank's trace (`rows=1`, last 48 records).

Leader results (mean and p50/p95 where useful):

| measurement | TCP | RDMA |
|---|---:|---:|
| producer GPU p50 / p95 | 0.236 / 0.287 ms/gate | 0.245 / 0.296 ms/gate |
| producer host `T4→T5` p50 / p95 | 0.326 / 0.377 ms | 0.336 / 0.383 ms |
| merge GPU p50 / p95 | 0.0010 / 0.0020 ms | 0.0019 / 0.0021 ms |
| merge host `T16→T17` p50 / p95 | 0.555 / 0.832 ms | 0.891 / 1.188 ms |
| mean merge host span ×48 | **37.42 ms/token** | **45.77 ms/token** |
| mean producer GPU ×48 | 11.28 ms/token | 11.56 ms/token |
| merge GPU ×48 | 0.067 ms/token | 0.077 ms/token |

The `T16→T17` value is a host-visible timeline completion span. It includes
GPU scheduling/execution and driver queue latency; it is not mislabeled as
pure CPU overhead. The query result proves that the arithmetic add itself is
tiny relative to the span. The worker RDMA trace had a larger mean merge span
(2.15 ms/gate) than the leader in that run, documenting rank/service
asymmetry; the optimization removes the repeated main-thread wait on both
ranks but does not redesign service scheduling.

### T0..T20 definitions used by the trace

| mark | actual event |
|---|---|
| T0 | enter Qwen exchange after route metadata |
| T1 | producer `vkEndCommandBuffer` returned |
| T2/T3 | producer `vkQueueSubmit` begin/return |
| T4/T5 | service-thread arrival wait begin/satisfied |
| T6 | source partial declared transport-visible |
| T7/T8 | transport preparation/post begin |
| T9 | local transport completion |
| T10/T11 | peer completion and remote partial ready |
| T12 | merge CB begin/reopen returned |
| T13 | merge recording finalized |
| T14/T15 | merge submit begin/return |
| T16/T17 | merge completion wait begin/observed |
| T18 | next command buffer ready marker |
| T19 | next useful work marker (overlap marker, not additive) |
| T20 | exchange return |

## 7. Synchronization inventory and lifecycle

Before the Qwen fix, the real single-token gate emitted:

```text
vkQueueSubmit                 2/gate  = 96/token
vkEndCommandBuffer            2/gate  = 96/token
vkBeginCommandBuffer         2/gate  = 96/token (one producer begin is before T0)
vkGetSemaphoreCounterValue   3/gate  = 144/token
vkWaitSemaphores              2/gate  = 96/token
vkSignalSemaphore             1/gate  = 48/token
vkWaitForFences/GetFenceStatus/ResetFences = 0
vkQueueWaitIdle/DeviceWaitIdle             = 0
vkQueueSubmit2                               = 0
vkResetCommandBuffer/CommandPool            = 0 in this path
vkFlushMappedMemoryRanges/Invalidate        = 0
```

The two submits were the producer submit and the separate merge submit. The
second submit's host completion wait was the avoidable synchronization
boundary. After the Qwen fix, the merge is recorded into an already active
continuation; the next producer kick or a true CPU readback submits it with
the same timeline dependency. No semaphore, route digest, session, epoch,
or peer-completion guard was removed.

## 8. Why DeepSeek scales and Qwen did not

The architectural difference is not “row gate versus big gate” by itself:

1. DeepSeek's row partial has a consumer immediately available in the same
   stream (HC/add or the next layer's GPU work). A timeline release is enough;
   the model thread does not need the value yet.
2. Qwen's old wrapper treated the remote routed vector as if the CPU needed a
   completed GPU merge immediately. `ds4_gpu_end_commands()` submitted and
   waited after every one of 48 layers, even though the next HC/router work
   could be recorded with the release-timeline dependency.
3. The Qwen arithmetic merge is only ~0.001–0.002 ms/gate, while the old
   host-visible completion span is ~0.78–0.95 ms/gate. Multiplying that
   boundary by 48 explains the distributed loss; the raw 10 KiB wire is two
   orders of magnitude smaller.

Transferable mechanism: **stream-ordered continuation with a timeline wait,
and host synchronization deferred until the first actual CPU readback**.

Not transferable: DeepSeek's row ownership, attention/FFN gate schedule,
payload dimensions, HC tensor layout, vocab split, or its direct `tp_in` /
`tp_out` semantics. No Qwen expert ownership, transport protocol, quantization,
kernel, gate granularity, world size, MTP, or model graph was changed.

## 9. Qwen optimization implementation

Changed Qwen-only function: `qwen_vulkan_moe_tp_exchange`.

The old code unconditionally called `ds4_gpu_end_commands()` after
`ds4_gpu_add_tensor`. The new policy calls it only when the explicit rollback
is selected. With the default policy:

```c
DS4_QWEN_ASYNC_MERGE unset  -> asynchronous continuation (new default)
DS4_QWEN_ASYNC_MERGE=1      -> asynchronous continuation
DS4_QWEN_ASYNC_MERGE=0      -> old synchronous merge submit/wait
```

The grouped path `qwen_vulkan_moe_tp_exchange_batch` is unchanged and remains
synchronous. The Qwen router still performs its required host-side readback;
that readback submits/waits before reading the merged hidden state. Therefore
the optimization moves a wait across independent command recording; it does
not let a router consume stale data.

The CPU-merge alternative was not implemented because the asynchronous GPU
continuation was structurally valid and produced a large, reproducible gain.

## 10. Qwen A/B matrix

Five runs per cell used the same model, prompt, seed, `c32768`, 50/50 split,
grouped default, and eight generated tokens. “Sync” means the pre-promotion
binary where the variable was unset (old default), or the explicit
`DS4_QWEN_ASYNC_MERGE=0` correctness control. “Async” means `=1`.

| mode | min t/s | p50 t/s | max t/s | p50 host ms/token |
|---|---:|---:|---:|---:|
| TCP sync | 8.17 | 8.21 | 8.23 | 121.8 |
| TCP async | 12.14 | **12.26** | 12.33 | **81.6** |
| RDMA sync | 7.53 | 7.73 | 7.92 | 129.4 |
| RDMA async | 8.64 | **11.11** | 11.61 | **90.0** |

The first RDMA async run was a warm-up outlier at 8.64 t/s; the remaining
four were 10.37–11.61 t/s. Every run reached the requested generation limit.
The final default (unset variable) smoke reported 10.26 t/s RDMA and 12.11
t/s TCP, confirming that the promoted selector is active on both nodes.

World-1 remains outside the Qwen TP exchange and therefore does not select the
new branch. A final local smoke completed at 15.20 t/s; the historical clean
world-1 authority remains 9.91 t/s at the longer production control length,
so the short smoke is not used as a new p50.

## 11. Correctness and safety

- Exact Qwen A/B: `/tmp/qwen_correct_sync.json` and
  `/tmp/qwen_correct_async.json` are both 3,132,819 bytes and have identical
  SHA-256 `3dcb1f8573d38aaf1a82edb2bf96e37e53c7fd32c7413191545119df14ca9e73`.
- The visible greedy continuation and stop reason were identical (`O **EN`,
  `generation stop reason=limit`, four-token dump).
- All 20 distributed Qwen A/B runs ended with worker `leader finished`; no
  desync, route-digest failure, NaN, silent CPU fallback, or Vulkan device
  loss appeared.
- Existing route digest, session/epoch/op guards, exact partial add order,
  and peer completion/status handling remain in force.
- Diagnostic GPU timestamps are opt-in and not enabled in production.

The raw transport control and Vulkan TP smoke also passed:

```text
tests/test_tp_rdma_bulk: ALL OK (3 rounds, RDMA multi-round)
tests/test_vk_tp: ALL OK (TCP loopback, row gates)
```

`tests/test_vulkan_parity` was blocked by its existing full-parity GTT safety
guard (not by a mismatch or device error); the guard deliberately refused to
run while GTT remained 352 MiB.

## 12. DeepSeek before/after non-regression

The final binary was run with the existing DeepSeek RDMA command
(`DS4_TP_RDMA_RC=1`, `DS4_TP_GATE_TRACE=1`, `c64`, `n2`, `tp-expert-percent
65`). The preceding binary, before the final Qwen-default selector change,
used the same command and model.

| DeepSeek binary | prefill | generation | result |
|---|---:|---:|---|
| pre-promotion diagnostic binary `bbad9720…` | 6.70 t/s | 20.95 t/s | all row gates OK |
| final binary `051fa991…` | 6.63 t/s | **21.70 t/s** | all row gates OK |

The final trace observed 86 row gates over the two-token run (43 layers × 2),
with RDMA rounds normally 0.003–0.004 ms and no fallback/desync. No Qwen
selector is consulted by DeepSeek, and DeepSeek does not call
`qwen_vulkan_moe_tp_exchange`.

## 13. Remaining RDMA delta (coarse macro trace)

The lightweight `DS4_QWEN_PROFILE=1` pair was deliberately coarse and is not
used to claim GPU-kernel timing. Steady decode token samples were:

| stage (ms/token) | TCP samples | RDMA samples | mean delta |
|---|---:|---:|---:|
| total | 153.42, 134.91, 136.85 | 159.03, 150.06, 150.61 | **+11.50 ms** |
| `moe` (48 gates) | 86.78, 67.50, 70.16 | 91.00, 81.92, 82.72 | **+10.40 ms** |
| non-MoE remainder | 66.64, 67.41, 66.69 | 68.03, 68.14, 67.89 | +1.09 ms |

The raw 10 KiB transport lower bound is still TCP ~0.017 ms/message versus
RDMA ~0.013 ms/message. The targeted producer GPU spans are also nearly equal.
Thus the remaining whole-token difference is in the integrated Qwen MoE
stage (service-thread/queue interaction is still inside that coarse bucket),
not a raw RDMA payload penalty. No affinity or transport rewrite was attempted
in this task.

## 14. Modified-function protection map

This map is limited to the symbols changed for this audit; unrelated dirty
worktree changes from earlier handoffs are not attributed to this task.

| symbol | classification | effect on DeepSeek |
|---|---|---|
| `qwen_vulkan_tp_async_merge_enabled` | **QWEN_ONLY** | none; Qwen selector only |
| `qwen_vulkan_moe_tp_exchange` | **QWEN_ONLY** | not called by DeepSeek |
| Qwen calls to `ds4_gpu_tp_audit_gpu_prepare/mark*` | **QWEN_ONLY diagnostic** | no calls from DeepSeek |
| `ds4_gpu_tp_audit_*` | SHARED TP diagnostic | inert unless Qwen audit env is set; no protocol semantics |
| `ds4_vk_gate_kick` marker call | SHARED TP diagnostic | timestamp marker checks the Qwen audit env and is a no-op otherwise |
| `ds4_vk_gate_ts_*`, Vulkan query-pool cleanup | SHARED diagnostic | query pool is created only for `DS4_QWEN_GATE_GPU_TS=1` |
| DeepSeek `metal_graph_encode_decode_layer_phase`, row-gate schedule, transport, merge | **DEEPSEEK_PATH: 0 semantic modifications** | preserved |

No change selects the candidate merely because RDMA, Vulkan, world=2, or MoE
is active. The Qwen model-family call site is the selector. DeepSeek protocol
tests, the final RDMA smoke, and before/after throughput show no material
regression.

## 15. Promotion decision

**Qwen: PROMOTED as the default single-token TP-EP synchronization policy.**

**DeepSeek: unchanged production/control path.**

The rollback is explicit and local:

```sh
DS4_QWEN_ASYNC_MERGE=0 ./ds4 ...   # old synchronous Qwen gate boundary
```

No CPU merge, MTP, 6800 XT, gate coalescing, quantization, QSA/GDN kernel,
expert ownership, transport protocol, or world-size change was bundled with
the fix.

## Exactly one next recommendation

Run one interleaved `c32768`, 32-token TCP/RDMA macro trace with pinned main,
TP-service, and NIC-IRQ CPUs to split the remaining measured **+10.4 ms/token
inside the integrated MoE stage**; do not stack another optimization until
that residual is assigned to a concrete thread or queue operation.
