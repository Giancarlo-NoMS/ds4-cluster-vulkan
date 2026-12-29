# HANDOFF — Qwen M=1 llama.cpp baseline and executor-gap analysis

Date: 2026-09-09  
Scope: single-node Qwen Vulkan steady-state decode, M=1. Prefill was not
changed.

## Executive result

A matched-equivalent local llama.cpp reference was finally obtained using the
same GGUF, Radeon 780M, Vulkan backend, -ngl 999, and the same context
frontiers. llama.cpp is materially faster, but the ratio is broadly flat
(56.5%–64.3%) rather than diverging monotonically with context. The result
does not point to one missing long-context attention kernel; it points to broad
executor/kernel-stack efficiency differences.

| context | ds4 tok/s | ds4 ms/token | llama.cpp tok/s | llama.cpp ms/token | ds4 / llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 128 | 10.27 | 97.37 | 17.594 | 56.84 | 58.4% |
| 512 | 11.21 | 89.21 | 17.441 | 57.34 | 64.3% |
| 2048 | 9.66 | 103.52 | 17.087 | 58.53 | 56.5% |
| 8192 | 9.69 | 103.20 | 15.763 | 63.44 | 61.5% |

The ds4 measurements are the current production stack, with QSA compact-K/V
enabled at long context and all prior prefill/decode wins left enabled. All
authority runs completed with rc=0, finite output, Vulkan execution, and no
new GPUVM fault, ring timeout, reset, device loss, or submission ENOMEM.

The Qwen-specialized ds4 executor does not enter the generic decode-graph
capture/replay implementation. Setting DS4_VK_DECODE_GRAPHS=1 therefore
produced the same 2,385 dispatches, 2,013 barriers, and essentially identical
throughput as eager execution. This is a no-op diagnostic, not a replay win.

Measured command recording is approximately 1.72 ms/token and dynamic PLE
preparation approximately 1.18 ms/token; submit itself is approximately
0.03 ms. The practical record-avoidance ceiling is below 2% of the
approximately 100-ms ds4 token, well below the 5% graph target. Queue wait is
GPU completion time and is not CPU overhead.

The IQ4_NL x Q8_1 backlog is closed for this Q2 model. The exact IQ4_NL
contract is symmetric and does not consume Q8_1's additional sum term; ds4 has
no exact IQ4 x Q8_1 production selector or shader. Constructing a synthetic
Q8_1 benchmark would not be an exact production-contract test, so no invalid
microbenchmark was promoted or used as evidence.

Decision: make no production change in this campaign. Close the
executor/replay branch and select exactly one next campaign:
decompose and optimize HC attention + FFN (approximately 11–12 ms/token,
architecture-level and portable to future Q4_K_XL execution).

## 1. Validity and artifacts

The diagnostic build was the existing current build; no production source or
selector was modified. Prefill remains frozen. Artifacts are in:

    docs/handoffs/artifacts/qwen-decode-llamacpp-executor-gap-20260909/

Important files:

    llama-bench-help.txt
    llama-bench-contexts-r5.csv
    llama-bench-contexts-r5.err
    llama-r1/ctx{128,512,2048,8192}-r{1..5}.csv
    ds4-ctx128.csv / ds4-ctx128.log
    ds4-ctx512.csv / ds4-ctx512.log
    ds4-ctx2048.csv / ds4-ctx2048.log
    ds4-ctx8192.csv / ds4-ctx8192.log
    graph-eager-ctx2048.csv / graph-eager-ctx2048.log
    graph-replay-ctx2048.csv / graph-replay-ctx2048.log
    perf-ds4-ctx512.log

Kernel-log snapshots before and after each ds4/llama authority run are stored
beside those files. No GPU fault/reset delta was present. /usr/bin/perf is not
installed on this image; the CPU evidence below comes from the existing
low-perturbation in-code timers rather than a sampling profiler.

## 2. Exact llama.cpp decode methodology

The supported llama-bench options were read from --help and the local
tools/llama-bench/llama-bench.cpp. The decode benchmark command was:

    env LD_LIBRARY_PATH=/home/terminator/llama.cpp/build/bin timeout 1200s \
      /home/terminator/llama.cpp/build/bin/llama-bench \
      -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
      -ngl 999 -p 0 -n 32 -d 128,512,2048,8192 \
      -b 512 -ub 512 -r 5 --no-warmup -o csv

-p 0 -n 32 -d <context> is the local tool's prompt-depth/decode mode: it
fills the requested depth and then measures token generation. The CSV contains
five repetitions per depth. The avg_ts values are:

| context | avg tok/s | stddev tok/s | avg ns/token | stddev ns/token |
|---:|---:|---:|---:|---:|
| 128 | 17.594296 | 0.091448 | 1,818,810,518 | 9,442,962 |
| 512 | 17.440538 | 0.076674 | 1,834,834,025 | 8,039,211 |
| 2048 | 17.086647 | 0.052270 | 1,872,821,449 | 5,737,325 |
| 8192 | 15.763491 | 0.103369 | 2,030,077,155 | 13,345,724 |

llama.cpp reports Vulkan device AMD Radeon 780M Graphics (RADV PHOENIX),
Vulkan backend, n_gpu_layers=999, n_batch=512, n_ubatch=512, F16 KV
(type_k=f16,type_v=f16), and one sequence. The local build is commit
159b74142, build 10774.

The llama-bench generator uses its benchmark token sequence rather than ds4's
greedy model-sampled continuation. It also uses F16 KV whereas ds4's QSA path
uses its production BF16/compact-KV representation. These are recorded
methodology differences; the table is therefore called a
matched-equivalent local reference, not a bit-identical trajectory comparison.
Prefill and the first generated token are excluded by the benchmark mode;
tokenizer and sampling are not included.

For the requested distribution view, the same command was repeated five times
with -r 1 per context. Those runs are supplementary (the four-context -r 5
invocation above remains the primary matched table) and show the following
steady-rate distribution:

| context | min tok/s | p50 tok/s | max tok/s | mean tok/s | SD tok/s |
|---:|---:|---:|---:|---:|---:|
| 128 | 17.301428 | 17.410658 | 17.544707 | 17.407220 | 0.085644 |
| 512 | 17.177420 | 17.241534 | 17.426027 | 17.269336 | 0.086462 |
| 2048 | 16.753080 | 16.855859 | 16.986824 | 16.850795 | 0.088289 |
| 8192 | 15.616409 | 15.620683 | 15.679757 | 15.637723 | 0.025268 |

The small offset between this auxiliary five-process sample and the primary
-r 5 aggregate is normal run-to-run scheduling/thermal variation; it does not
change the gap-shape conclusion.

## 3. ds4 matched-equivalent sweep

The ds4 command used a completed prefix, 32 requested generated tokens, the
first generated token excluded, and 31 steady samples:

    DS4_QWEN_PROFILE=1 DS4_VK_TS=1 DS4_VK_COUNT_DISPATCHES=1 DS4_VK_TIME_SUBMIT=1 \
      timeout 360s ./ds4-bench --vulkan -m <same GGUF> \
      --prompt-file speed-bench/promessi_sposi.txt \
      --ctx-start <ctx> --ctx-max <ctx> --ctx-alloc $((ctx+33)) \
      --step-mul 4 --gen-tokens 32 --csv <output.csv>

The CSV rows verify exact context and 31 steady samples. The first-token column
is not used for decode throughput. No CPU fallback or nonfinite output was
reported.

The ds4 steady-token distributions from the corresponding profile logs are:

| context | min ms/token | p50 ms/token | max ms/token | mean ms/token | SD ms/token |
|---:|---:|---:|---:|---:|---:|
| 128 | 86.16 | 98.34 | 109.36 | 97.305 | 5.379 |
| 512 | 82.84 | 88.88 | 97.74 | 89.128 | 3.499 |
| 2048 | 99.74 | 101.09 | 113.65 | 103.399 | 4.473 |
| 8192 | 100.91 | 101.30 | 111.23 | 103.142 | 3.704 |

## 4. Gap-shape interpretation

The ratio stays between 56.5% and 64.3%, with no monotonic deterioration as
context grows. ds4's absolute QSA cost does grow and then plateaus under its
compact-K/V hybrid, while llama.cpp's decode cost grows more gently, but the
main difference is already present at context 128. This is inconsistent with
selecting another long-context QSA kernel as the first response. It is more
consistent with a broad combination of model-kernel and execution efficiency,
including different quantized operator coverage and graph scheduling.

## 5. Current ds4 GPU and dispatch authority

At context 2048 the stable leaf GPU timestamp sums were approximately:

| leaf | GPU ms/token | share of ~95.59-ms leaf timestamp coverage |
|---|---:|---:|
| QSA attention (compact online body + gather) | 27.04 | 28.3% |
| routed MoE | 24.78 | 25.9% |
| GDN | 21.93 | 22.9% |
| HC FFN | 5.79 | 6.1% |
| HC attention | 5.72 | 6.0% |
| QSA projection | 4.14 | 4.3% |
| logits | 3.41 | 3.6% |
| QSA output | 1.29 | 1.3% |
| QSA indexer/select | 0.87 | 0.9% |

The leaf sum is timestamp coverage, not a second wall-time authority. The same
run reports approximately 103.52 ms/token from the steady CSV and approximately
101 ms in the aggregate profile marker; overlapping/nested markers and command
timing explain the difference.

Dispatch and barrier counts per steady token are:

| context | dispatches | barriers |
|---:|---:|---:|
| 128 | 2,325 | 1,953 |
| 512 | 2,349 | 1,977 |
| 2048 | 2,385 | 2,013 |
| 8192 | 2,409 | 2,037 |

At context 2048, the major stage counts are approximately MoE 768/672,
GDN 431/287, HC attention 384/336, HC FFN 384/336, QSA graph 348/372
(context-dependent compact branch), QSA projection 132/108, indexer 72/60,
selector 72/72, output 36/36, HC combine 48/48, embedding 2/2, and logits
4/4 (dispatch/barrier). The Qwen path uses one primary command buffer and one
queue submission plus one completion wait per generated token; no secondary
command buffer is used in this path.

ds4_vk_dispatch binds a cached pipeline, pushes constants, and dispatches; the
shared Vulkan pipeline layout is push-constant/BDA based, so steady
descriptor-set binds and dynamic offsets are zero. Pipeline binds and push
constant updates are approximately one each per dispatch. Pipeline objects are
cached by the existing g_pipes table after warm-up.

## 6. Host-side M1 latency decomposition

The current low-perturbation timers at the context-2048 frontier report:

| category | measured value | interpretation |
|---|---:|---|
| PLE/rowlist host preparation | ~1.18 ms | dynamic selected-expert bookkeeping before command recording |
| GPU command recording/API calls | ~1.72 ms | stage-level recording total after begin_commands |
| vkQueueSubmit CPU cost | ~0.03 ms | not a material gap |
| queue wait | ~97.5–97.8 ms | GPU completion wait, not CPU work |
| steady wall token | ~100–103.5 ms | measurement envelope, depending on instrumentation |

The 1.72-ms recording and 1.18-ms PLE values are not added to the 95.59-ms
GPU timestamp sum as if they were guaranteed non-overlapping: stage markers,
timestamp queries, and the queue wait have different boundaries. A safe
non-overlapping conclusion is that approximately 1.7 ms/token of host command
construction is measured, while the queue wait is device execution/dependency
time. A deliberately loose upper bound that also removes all dynamic PLE work
is about 2.9 ms/token, but that is not a legal static replay target because
PLE, cache addresses, recurrent state, router IDs, and QSA metadata change each
token.

The shell time -p experiment is not used as token evidence: it included model
load and prefill. No system perf binary was available, so no sampling profile
is claimed.

## 7. Command-buffer architecture audit

The Qwen specialized evaluator (qwen_vulkan_executor_eval_token in ds4.c)
performs dynamic PLE/MoE preparation, begins a fresh primary command buffer,
records all model stages, ends the buffer, submits it, waits for GPU
completion, and reads the selected output. The generic
ds4_gpu_decode_graph_begin/end code exists in ds4_vulkan.c and is used by the
generic graph executor, but the Qwen specialized path does not call it.
DS4_VK_DECODE_GRAPHS=1 is consequently inert for this workload.

    stage/island | topology | changing data/arguments | replay assessment
    embed | fixed | token index, output pointer | topology reusable, data dynamic
    HC attention/FFN | fixed | residual/current-token BDA and output | candidate static island, state/output dynamic
    GDN | fixed | token position, conv history, recurrent state addresses | state read/write prevents whole-block replay
    router/select | fixed shape | logits, IDs, weights | data-dependent outputs
    routed MoE | fixed 48-layer/top-10 topology | selected IDs, expert bases, Q8 activations/output pointers | topology reusable, metadata dynamic
    QSA projection/cache | fixed shape | cache position, KV writes, selected IDs/counts | dynamic cache/context metadata
    QSA attention | branch depends on selected count/context | compact gather and n_kv | not one fixed stream across all tokens
    logits | fixed shape | residual and output/argmax pointers | small static island

This supports partial stage caching in a future executor campaign, but not a
blind whole-graph replay. It also means descriptor caching is not the missing
35–45 ms: ds4 has no hot-path descriptor updates to remove.

## 8. Replay-ceiling diagnostic

The benchmark compared the current Qwen executor under its normal environment
with DS4_VK_DECODE_GRAPHS=1 DS4_VK_DEBUG_DG=1. Both runs used the same
prepared context-2048 state and 128 generated iterations (127 steady samples):

| mode | steady tok/s | dispatches | barriers | mean submit | mean queue wait |
|---|---:|---:|---:|---:|---:|
| eager control | 9.88 | 2,385 | 2,013 | 0.0327 ms | 97.504 ms |
| “replay” env | 9.89 | 2,385 | 2,013 | 0.0304 ms | 97.476 ms |

The last 100 waits were used for mean/p50/min/max/SD summaries. There were no
DG capture/replay lines and no command-count reduction. This is not a valid
production replay implementation; it is evidence that the existing flag does
not reach the Qwen executor. It also gives no measurable wall or GPU win.

The host timers bound the attainable benefit: avoiding only command recording
is about 1.72 ms/token (roughly 1.7% of the 100-ms token). Removing dynamic
PLE as well would be a loose ~2.9-ms bound, but is not a legal replay because
the selected expert/cache/state arguments are dynamic. Therefore the realistic
graph/replay opportunity is below the campaign's 2% integration gate and far
below the 5% target. The graph/replay branch is closed.

## 9. Barrier dependency audit

ds4_vk_dispatch inserts a full shader barrier before each dispatch unless an
explicit no-barrier path is selected. Many of the 2,013 barriers carry true
producer/consumer dependencies: quantized activations feed projections, router
outputs feed rowlists, recurrent state is read then written, and cache writes
precede QSA reads. The source also permits narrower/no-barrier edges, but this
campaign did not find a correctness-safe benchmark reduction that could be
measured without changing graph semantics.

Barrier count is diagnostic only. No barriers were deleted speculatively, and
no barrier-reduced number is used as performance evidence. The stable GPU leaf
profile—not the raw count—is the authority.

## 10. Pipeline and descriptor cache audit

The Vulkan layout in vulkan/vk_pipeline.h is a shared push-constant-only layout
with buffer-device-address pointers. The steady Qwen path performs no
descriptor-set bind/update/allocation and no dynamic-offset update. It does
bind a cached pipeline and push constants for each dispatch. g_pipes lazily
caches pipeline objects, and warm-up has already populated the material Qwen
pipelines. Consequently pipeline/descriptor cache work cannot plausibly
explain the observed tens of milliseconds. The only measured executor-side
candidate is command recording itself, already bounded above.

## 11. Relevant llama.cpp structural observations

The local llama.cpp Vulkan source was inspected only for targeted structural
hypotheses, not copied or used as a performance claim. It reuses primary
command buffers (use_counter/in_use), updates per-op descriptor sets, pushes
constants, and dispatches through ggml_vk_dispatch_pipeline. Its graph builder
splits submissions by node/flop thresholds (max_nodes_per_submit) and can
overlap command-list construction with asynchronous GPU work.

These differences are plausible explanations for part of the gap, but the local
measurement does not isolate their benefit. llama.cpp's descriptor updates are
not evidence that ds4 should add descriptors: ds4 already uses BDA/push
constants and has zero hot-path descriptor binds. The measured matched table,
not source similarity, remains authority.

## 12. IQ4_NL x Q8_1 sanity audit

The exact current routed-down contract is IQ4_NL weights x Q8_0 activation,
M_e=1, 10 selected experts, K=640, N=2560, rows4. IQ4_NL uses one FP16
activation scale and the symmetric 16-entry codebook; its block term is:

    f32(f16(weight_d)) * f32(f16(activation_d)) *
      sum_j(int32(codebook[q4[j]]) * int32(q8[j]))

Q8_1 stores f16vec2 ds (d and s=d*sum(qs)) plus 32 int8 values. The
additional s term is useful for affine/min-style quant contracts, but it is not
consumed by symmetric IQ4_NL. It would add metadata without removing any IQ4
codebook work.

The ds4 shader tree contains no exact IQ4_NL x Q8_1 selector/kernel. The local
llama.cpp selector likewise does not offer Q8_1 pipelines for IQ2/IQ3/IQ4; its
Q8_1 combinations are limited to legacy/K/IQ1 families. Therefore there is no
valid exact candidate to run for the requested five-warmup/51-sample authority
test. A synthetic conversion would change the execution contract and would not
answer the production question. Status is:

NOT APPLICABLE / CLOSED. Do not integrate Q8_1 for IQ4_NL. Preserve this
result as a future Q5_1/Q4_K_XL note only; do not generalize it to affine
formats without a new exact contract.

## 13. Best-effort non-overlapping latency budget

The available measurements support the following bounded budget for a steady
context-2048 token:

| bucket | evidence | non-overlap interpretation |
|---|---|---|
| device execution/dependencies | ~95.6 ms timestamp leaf coverage; ~97.5 ms queue wait | dominant GPU/device time |
| host PLE preparation | ~1.18 ms | dynamic work before command recording |
| host command recording | ~1.72 ms | Vulkan API/stage recording |
| submit | ~0.03 ms | CPU queue-submit cost |
| sampling/logits/other API residual | bounded remainder | not separately isolated in this run |

Because the queue wait overlaps command completion and timestamp coverage has
different boundaries, these values are presented as bounds/ranges, not summed
to fake precision. There is no evidence for a hidden 10–20-ms CPU-only gap; the
measured GPU/device work dominates.

## 14. Updated whole-project opportunity table

| candidate | measured/estimated cost | recoverable ceiling | projected whole-decode gain | Q4_K_XL portability | action |
|---|---:|---:|---:|---|---|
| whole-executor replay | ~1.72 ms host record; ~2.9 ms loose with PLE | ~1.7% realistic, no-op measured | <2% | graph-level | close |
| redundant barrier reduction | 2,013 barriers | not measured safely | unknown; no evidence | graph-level | do not delete speculatively |
| descriptor/pipeline caching | zero descriptor updates; cached pipelines | negligible measured opportunity | <<1% | graph-level | close as primary target |
| HC attention + FFN | ~11.51 ms GPU at ctx2048 | not yet measured | potentially >=2% | high | next target |
| remaining routed MoE | ~24.78 ms | prior graph/geometry/fusion no-go | no new evidence | mixed | closed for now |
| remaining GDN | ~21.93 ms | prior M1 candidate no-go | no new evidence | mixed/high | closed for now |
| QSA | ~33.8 ms including projection/attention/output | compact-K/V already promoted | no new hypothesis | high | frozen |
| IQ4_NL x Q8_1 | current Q8_0 path | not applicable; selector absent, sum unused | 0 | low/Q2-specific | permanently close |

The HC row is an opportunity estimate, not an implementation result. It is
selected because the graph ceiling is below 2%, Q8_1 is closed, and HC is a
large, context-independent, quantization-portable remaining family.

## 15. Production changes and regression status

No production code, default selector, model artifact, quantization, prefill
path, QSA path, GDN path, or routed-MoE path was changed. Consequently no new
production A/B or prefill regression is required for this measurement-only
campaign. Existing current defaults remain the authority.

## 16. Exactly one next recommendation

Next campaign: Qwen M=1 HC attention + FFN decomposition and first target.

Start with low-perturbation HC leaf decomposition and exact M1 tensor/ACO
inventory. Select one HC family only after measuring attention, FFN, staging,
and synchronization. Do not implement executor replay, Q8_1 IQ4, or another
closed routed/GDN branch before that measurement.
