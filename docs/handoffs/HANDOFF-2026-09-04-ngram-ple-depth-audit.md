# HANDOFF-2026-09-04 — Qwen4Exp PLE/n-gram depth-scaling audit

Date: 2026-09-04  
Model: Qwen3.8-Flash-Next UD-Q2_K_XL, three GGUF shards  
GPU: AMD Radeon 780M / RADV PHOENIX / GFX1103  
Scope: host-side PLE predecessor resolution and PLE table access only

## Executive result

The DS4 Qwen4Exp PLE predecessor path is **already bounded by state**, with no
context-sized scan. It does not scan token history,
KV cells, used cells, or sequence IDs. It reads a fixed rolling history of
`ngram_size - 1` tokens. With the production configuration (`ngram=3`, eight
heads per n-gram), each decode token performs exactly two predecessor queries
and, after warm-up, examines exactly two history entries.

Classification:

```text
QWEN4EXP_PLE_PREDECESSOR_LOOKUP = A
    already indexed / no meaningful context-sized scan
```

No predecessor index was implemented. An ordered `(sequence, position)` map
would add state and rollback semantics to a path that has no sequences or
position holes, while the measured predecessor work is approximately
`0.07–0.15 us/token`. The PLE host preparation, including row-address
formation, is normally approximately `6.4–11.4 us/token` and is flat from
4k through 32k. The PLE GPU work is also flat at approximately
`0.48–0.50 ms/token`.

The short-context profile therefore did not hide an O(context) PLE scan. At
long context, total GPU time rises from approximately `123.7` to `127.6
ms/token`, but that increase is full-attention/QSA work; the PLE component
does not grow. The host-minus-GPU gap remains approximately `4 ms/token`.

The exactly one next task is the queued **HC-specific Wave32 rows2
activation-reuse prototype for `matvec_q8_0`**. It is not implemented here.

## 1. Current DS4 dataflow

The production path is a single sequential Qwen session:

```text
committed token / current position
    -> ds4_qwen4exp_state::ple_history[0..ngram-2]
    -> direct predecessor reads
    -> n-gram hash with the three GGUF multipliers
    -> 8 bigram row indices + 8 trigram row indices
    -> native GGUF per_layer_token_embd.weight row addresses
    -> 16 BDA addresses uploaded to a small GPU tensor
    -> GPU IQ4_NL gather/dequant, 16 x 160 F32 values
    -> Q8 projection, norms, gate/mix, convolution, residual add
```

The relevant state has a full sequential `tokens` array for checkpoint
serialization, but the hot PLE lookup does not search that array. It uses the
separate `ple_history` array, whose capacity is exactly `ngram_size - 1`.
The implementation is visible in
[`ds4_qwen4exp.c`](../../ds4_qwen4exp.c:1491),
[`ds4_qwen4exp.c`](../../ds4_qwen4exp.c:1797), and
[`ds4_qwen4exp.c`](../../ds4_qwen4exp.c:1926).

For the model in this audit:

| item | production value |
|---|---:|
| `ple.ngram_size` | 3 |
| `ple.heads_per_ngram` | 8 |
| predecessor slots | 2 (`s=1`, `s=2`) |
| output row heads | 16 |
| bigram heads | 8 |
| trigram heads | 8 |
| PLE embedding row dimension | 160 |
| PLE table rows | 320,001,536 |
| IQ4_NL blocks per row | 5 |
| native row size | 90 bytes (`5 x 18`) |
| rows addressed per token | 16 |
| logical gathered F32 bytes/token | 10,240 |

`state_ple_hash_next_profile()` constructs `context[0]` from the current
token. For `s=1..2`, it either inserts EOS or reads
`ple_history[ple_history_len-s]`. It then computes the n-gram hashes and
maps each hash to `mixed % head_vocab_size + head_offset`. The predecessor
and hash loops do not depend on the context length.

`state_commit_token()` appends to the sequential position, clears history on
the configured EOS token, and otherwise appends or shifts the two-entry
rolling window. Batch prefill copies only that bounded history to a local
array and advances the same bounded window for each supplied token; it does
not rebuild a context-sized lookup structure.

## 2. Explicit scan and complexity answers

| question | DS4 answer |
|---|---|
| scan token history? | No; direct reads from at most two rolling-history entries. |
| scan KV/state cells? | No. PLE is not implemented as a KV-cell lookup. |
| scan all used cells once/token or ubatch? | No. |
| iterate possible sequences for each cell? | No sequence/cell abstraction exists in this Qwen PLE state. |
| predecessor complexity | `O(min(ngram-1, history_len))`; `O(1)` versus context in this model. |
| hash/index construction | `O((ngram-1) * heads_per_ngram)` with fixed production constants. |
| temporary `(seq,pos)->token` rebuild? | No. `context[32]`/batch `history[32]` are bounded temporaries, not context indexes. |
| ordered position index already present? | No PLE index is needed; the only relevant state is the sequential rolling window. |

The path is therefore not the class addressed by llama.cpp's former
cell/sequence scans. It is a bounded rolling n-gram implementation, not a
linear predecessor search.

## 3. Holes, duplicates, rollback, and sequence semantics

Qwen4Exp's PLE state is intentionally different from a general paged KV
cache:

- Positions are strictly sequential (`position++`). Position holes and
  duplicate positions are not representable in this state. Duplicate token
  *values* are valid and are consumed normally by the rolling history.
- There are no PLE sequence IDs, cell remove/add operations, or sequence-copy
  operations. Separate DS4 sessions own separate Qwen states, so session
  isolation is by state ownership rather than a cell index.
- There is no PLE-specific context-shift index. When a session is rewound,
  `ds4_session_rewind()` resets the architecture state and replays the
  retained token prefix, including PLE history. See
  [`ds4.c`](../../ds4.c:80889).
- Checkpoint load restores the serialized Qwen position, rolling history,
  GDN state, PLE convolution history, and other mutable buffers after config,
  size, and checksum validation. Vulkan QSA cache validity is invalidated and
  repopulated from the restored prefix. See
  [`ds4_qwen4exp.c`](../../ds4_qwen4exp.c:2253) and
  [`ds4.c`](../../ds4.c:58970).
- Recurrent GDN state is architecture state beside PLE, not a predecessor
  cell map. `ds4_session_invalidate()` clears it and PLE together.
- Qwen's normal executor does not use the DeepSeek/GLM multi-sequence MTP
  cell lookup. MTP draft validity is cleared on invalidation/rewind; no
  additional PLE predecessor index is required.

The Vulkan session lifecycle gate exercised checkpoint restore, stale-prefix
extension, explicit invalidate, and rewind; each compared with a fresh
control session at `max_abs=0`.

## 4. PLE table storage and access

The GGUF metadata identifies the PLE table as
`per_layer_token_embd.weight`, with shape `[160, 320001536]` and IQ4_NL
storage. Five 18-byte IQ4_NL blocks give 90 bytes/row:

```text
320,001,536 rows x 90 bytes = 28,800,138,240 bytes = 26.82 GiB
```

The table is file-backed through the GGUF mapping and remains lazy. DS4
deliberately excludes it from both the CPU `POSIX_MADV_WILLNEED` pass and the
model warm-page pass; see
[`ds4.c`](../../ds4.c:2571) and
[`ds4.c`](../../ds4.c:3710). The Vulkan path does not copy the entire PLE
table into the model arena. It calculates BDA addresses into the mapped
model span, uploads only 16 64-bit row bases (`128` bytes), and lets the
`vk_qwen_ple_gather_iq4_nl_spv` kernel read/dequantize the native rows. The
address preparation is in [`ds4.c`](../../ds4.c:59677); the gather and
projections are in [`ds4.c`](../../ds4.c:59775).

Per decode token, the normal Vulkan path requests 16 rows: eight bigram rows
and eight trigram rows. It does not sort or deduplicate them before the GPU
gather. The hash modulo ranges are approximately 20 million rows per head
and the requested rows therefore have no guaranteed page or cache locality;
there is no maintained locality index. A duplicate row caused by a hash
collision would remain duplicated in the 16-row request.

The CPU fallback, used only if the Vulkan BDA gather is rejected or fails,
calls `qwen_tensor_row_copy()` for each selected row and performs native
dequantization while touching the mapped payload; see
[`ds4.c`](../../ds4.c:57543). The production Vulkan runs used the GPU gather
path, so host preparation did not dereference the 26.82 GiB payload.

The current profiler has no RADV/AMD GPU page-fault counter or per-row page
fault telemetry. Consequently, it is not valid to claim that lazy table
pages are resident from these runs. What is observable is that the table
remains excluded from warm/prefetch, the GPU BDA path completed, and the
depth sweep and parity runs reported no `GPUVM`, `DEVICE_LOST`, or device
fault. A future table-layout/I/O investigation would need hardware/driver
fault counters; it is explicitly outside this predecessor audit.

## 5. Profile-only instrumentation

The instrumentation is enabled by `DS4_QWEN_PLE_PROFILE=1` or the existing
`DS4_QWEN_PROFILE=1`. With timing disabled, the normal path does not take
clock readings, allocate profile buffers, or change the lookup result.

| quantity | measurement point | meaning |
|---|---|---|
| predecessor resolution | `state_ple_hash_next_profile()` around the `s=1..ngram-1` loop | direct history-read time, query count, and entries examined |
| n-gram key/index | same function around hash/modulo/head loop | hash and row-index construction |
| PLE row lookup | `qwen_vulkan_ple_prepare()` around row layout checks and address arithmetic | row validation and BDA address formation; not payload read time |
| address upload | `ds4_gpu_tensor_write()` for row bases | 16-address host-to-device control upload |
| row dequant/copy | Vulkan stage `ple_gather_dequant` around `vk_qwen_ple_gather_iq4_nl_spv` | native IQ4_NL row gather/dequant GPU timestamp |
| PLE GPU work | timestamp histogram stages `ple` + `ple_gather_dequant` | all PLE GPU kernels, including projections/norm/conv |
| host token | Qwen profile interval starts before PLE preparation | host executor/control wall time; the external benchmark also includes its sampling loop |
| total Vulkan token | histogram immediately preceding each `qwen profile token` line | sum of the main token command's per-kernel GPU timestamps |

The GPU parser uses the histogram immediately before the token profile line.
The later `vk ts stage totals` block can describe a following synchronization
or prefill batch and must not be associated with that token.

For the production Vulkan path, the PLE host line is emitted as:

```text
predecessor, key_index, row_lookup, address_write, prepare, host_breakdown,
rows, predecessor_queries, history_entries
```

The CPU fallback's row dequant/copy is not on the production path; it is
identified separately in the table above rather than conflated with host
preparation.

## 6. Context-depth sweep

The sweep used the same model and greedy workload (`temperature=0`, seed 42),
`speed-bench/promessi_sposi.txt`, Vulkan prefill auto-chunking, and unchanged
GPU kernel configuration. It advanced through 4k increments and measured four
decode tokens at each frontier:

```text
DS4_QWEN_PROFILE=1 DS4_QWEN_PLE_PROFILE=1 DS4_VK_TS=1 \
DS4_VK_COUNT_DISPATCHES=1 DS4_VK_TIME_SUBMIT=0 \
./ds4-bench --vulkan \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/\
Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  --prompt-file speed-bench/promessi_sposi.txt \
  --ctx-start 4096 --ctx-max 32768 --ctx-alloc 32773 \
  --step-incr 4096 --gen-tokens 4 --csv /tmp/qwen-ngram-depth.csv
```

The table uses the three steady tokens after the frontier token. `host
ms/token` is the benchmark's steady decode time (`1000 / gen_steady_tps`);
the directly printed Qwen host profile agrees within measurement noise. The
0 row is a separate `-c64 -p Hello -n3` continuity run, so it is labeled
approximate. `ngram/PLE host` is `host_breakdown` (predecessor + key/index +
row-address lookup + address upload), not the GPU stage.

| depth | generation t/s (all / steady) | host ms/token | summed GPU ms/token | host - GPU ms | predecessor us | ngram/PLE host us | PLE GPU ms | predecessor queries | history entries/lookup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0, c64 Hello | 13.72 / — | 73.25 | 69.64 | 3.61 | 0.070 | 6.370 | 0.500 | 2 | 2 |
| 4k | 7.05 / 7.83 | 127.71 | 123.72 | 3.99 | 0.153 | 8.860 | 0.497 | 2 | 2 |
| 8k | 7.49 / 7.76 | 128.87 | 124.93 | 3.94 | 0.080 | 7.393 | 0.493 | 2 | 2 |
| 16k | 6.77 / 7.72 | 129.53 | 125.59 | 3.94 | 0.083 | 8.204 | 0.480 | 2 | 2 |
| 24k | 6.52 / 7.63 | 131.06 | 126.83 | 4.23 | 0.093 | 8.513 | 0.493 | 2 | 2 |
| 32k | 6.55 / 7.59 | 131.75 | 127.62 | 4.13 | 0.110 | 7.860 | 0.487 | 2 | 2 |

The complete sweep also recorded 12k, 20k, and 28k frontiers in the CSV
artifact. All 32 decode tokens printed the same structural counts: 16 rows,
two predecessor queries, and two history entries. A few isolated tens of
microseconds in the hash timer at frontier boundaries are timer jitter, not
a depth trend; steady tokens remain bounded.

The measured answer to the critical question is therefore **no**: host-side
PLE predecessor cost does not grow materially with context while GPU token
time remains flat. Total GPU time is not flat because QSA full attention grows
with its context-dependent work. PLE host and PLE GPU remain flat.

## 7. Long-context ranked GPU snapshot

At the last steady 32k token, the main timestamp histogram summed to
`127.52 ms/token`. The top paths were:

| rank | stage / shader path | GPU ms/token | share |
|---:|---|---:|---:|
| 1 | `qsa_attention / vk_qwen_attention_indexed_mixed_spv` | 55.85 | 43.8% |
| 2 | `attn_gdn / vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv` | 9.80 | 7.7% |
| 3 | `moe / vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv` | 8.42 | 6.6% |
| 4 | `moe / vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act_spv` | 7.47 | 5.9% |
| 5 | `attn_gdn / vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w_spv` | 6.53 | 5.1% |
| 6 | `moe / vk_shared_gate_up_q5_k_swiglu_split_weights_spv` | 4.44 | 3.5% |
| 7 | `logits / vk_matvec_q4_k_q8_k_dp4_rows4_packed_act_spv` | 3.37 | 2.6% |
| 8 | `hc_attn / matvec_q8_0` | 3.19 | 2.5% |
| 9 | `hc_ffn / matvec_q8_0` | 3.16 | 2.5% |
| 10 | `moe / vk_matvec_f32_spv` | 2.50 | 2.0% |

The 32k stage totals were approximately: QSA attention `55.86 ms`, routed
MoE `24.78 ms`, GDN `21.81 ms`, HC attention `5.79 ms`, and HC FFN `5.78 ms`.
This is contextual evidence only; it does not turn the PLE audit into a new
kernel task.

## 8. Comparison with llama.cpp work

The upstream issues are relevant as motivation, but their data model is not
the DS4 Qwen PLE data model:

| upstream work | problem/technique | applicability to DS4 |
|---|---|---|
| [llama.cpp #28011](https://github.com/ggml-org/llama.cpp/pull/28011) | Avoids scanning every possible sequence for every cell by stopping after all sequences belonging to a cell are seen. | Not applicable: DS4 has no cell-to-sequence scan. |
| [llama.cpp #28040](https://github.com/ggml-org/llama.cpp/pull/28040) | Uses an ordered per-sequence `(position, cell)` index and predecessor lookup via `upper_bound`; updates it on cell mutation and handles duplicate positions. | Not applicable without inventing sequence/cell semantics that Qwen PLE does not have. |
| [llama.cpp #27992](https://github.com/ggml-org/llama.cpp/pull/27992) | Historical indexed prototype and long-context evidence for an O(used-cell) predecessor bottleneck. | Useful as performance evidence, not a DS4 implementation template. |

The upstream changes explain why a short-context test can miss a true linear
scan, but DS4's direct rolling-history implementation is already the
constant-time alternative for this architecture.

## 9. Correctness, safety, and validation

Completed after the final rebuild:

```text
make -B vulkan -j8                                  PASS
make -B tests/test_qwen4exp_vulkan_ple \
         tests/test_qwen4exp_vulkan_session \
         tests/test_vulkan_parity -j8                PASS
make test-qwen4exp-ple test-qwen4exp-state          PASS
./tests/test_qwen4exp_vulkan_ple                    PASS
./tests/test_qwen4exp_vulkan_session MODEL           PASS
Vulkan parity                                        1956 checks, 0 failures
```

The Vulkan session lifecycle comparisons were:

```text
pre-load       max_abs=0
post-load      max_abs=0
post-invalidate max_abs=0
post-rewind    max_abs=0
```

The same `Hello`, seed-42, temperature-zero output was run with profile off
and profile on. Both returned zero and their stdout SHA-256 was identical:

```text
ba2d67abf70e3eb08fa75efa04521c417c9fb5a1b2900bbb54178ef51acd005a
```

The 32k depth run completed all eight frontiers and 32 decode tokens with
return code zero. No `GPUVM`, `DEVICE_LOST`, device fault, or lookup mismatch
was reported. There was no indexed A/B because the audit did not justify or
implement an index; the profile-on/off stream comparison is the relevant
instrumentation regression gate.

## 10. Artifacts and status

The raw sweep, corrected per-token histograms, short profile, state/Vulkan
tests, and profile-on/off stream comparison are in
[`artifacts/ngram-ple-depth-20260904/`](artifacts/ngram-ple-depth-20260904/):

- `qwen-ngram-depth.csv`
- `qwen-ngram-depth-profile.log`
- `qwen-ngram-short-profile.log`
- `qwen-ngram-vulkan-ple.log`
- `qwen-ngram-vulkan-session.log`
- `qwen-ngram-vulkan-parity.log`
- `qwen-ngram-stream-off.*` and `qwen-ngram-stream-on.*`

No indexed predecessor implementation, table-layout rewrite, or HC rows2
shader was added in this task.

## Final decision

```text
DS4 Qwen4Exp PLE predecessor path = CLASS A
indexed implementation             = NOT JUSTIFIED / NOT IMPLEMENTED
PLE depth-scaling issue             = DISPROVEN
```

Exactly one recommendation:

```text
Implement and benchmark the queued HC-specific Wave32 rows2
activation-reuse prototype for matvec_q8_0.
```
