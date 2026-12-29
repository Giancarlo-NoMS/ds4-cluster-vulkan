# HANDOFF — Qwen M=1 ds4 vs llama.cpp operator-differential GPU profile

Date: 2026-09-09  
Scope: Qwen single-token generation on Radeon 780M / Vulkan. This campaign is
diagnostic only. No model kernel or production selector was changed.

## Executive result

The cross-runtime experiment confirms a real device-side gap, not a sampling,
fixed-token, KV-format, or simple host-command problem.

* A fixed-token decode removes the generated-trajectory difference and still
  leaves ds4 at 58–73% of llama.cpp for the measured contexts.
* llama.cpp's steady M=1 graph uses **more** Vulkan dispatches and syncs than
  ds4 in the instrumented builds, yet completes faster. Raw dispatch/barrier
  count therefore cannot be the explanation for the 35–45 ms/token gap.
* The model graph multiplicity matches: 48 routed layers, 12 full-attention
  layers, 36 GDN layers, top-10 routing, and the major tensor shapes agree.
  No accidental duplicate full-model branch was found.
* F16 versus BF16 KV does not explain the gap: the llama.cpp BF16 diagnostic is
  within noise at context 128 and is slightly slower at 2048.
* The largest directional family differential is QSA attention: ds4's indexed
  selected-K/V online path is about 27 ms/token at context 2048, while local
  llama.cpp's FlashAttention path is about 0.72 ms/token in its low-overhead
  operator logger. This is not an apples-to-apples arithmetic contract (dense
  F16 cache/FlashAttention versus selected BF16 cache/online softmax), so it is
  a diagnostic observation rather than a direct kernel promotion target.
* The largest **same quantized routed-MoE contract** is the combined
  `IQ2_XS + IQ3_XXS + IQ4_NL MUL_MAT_ID` family. At context 2048 ds4 spends
  about 16.16 ms in these bodies versus about 9.85 ms in llama.cpp's matching
  graph nodes, a directional excess of about 6.3 ms/token before surrounding
  MoE glue. llama.cpp uses `*_matmul_id_subgroup` kernels with substantial LDS
  staging; ds4 uses specialized Wave32 rows4 kernels with 64 VGPR and little
  or no staged activation state.
* A standalone GFX1103 dispatch/barrier probe bounds approximately 1.0 us per
  full compute barrier and about 0.49 us per no-barrier dispatch in a trivial
  workload. Even using ~2,000 ds4 barriers, this is only an approximately
  2 ms upper bound and cannot explain a 40 ms differential.

Decision: make no production change in this campaign. Close the generic
executor/barrier explanation and select exactly one next campaign:

> **Routed-MoE exact-contract kernel-parity campaign:** compare and redesign
> the `MUL_MAT_ID` IQ2_XS/IQ3_XXS/IQ4_NL M=1 path against the local llama.cpp
> subgroup implementation, beginning with a matched single-family IQ2/IQ4
> microbenchmark and final ISA comparison. Do not reopen the rejected rows1,
> rows2, multi-wave, or gate/up-fusion hypotheses without a new measured
> hypothesis.

This target is selected by absolute cross-runtime excess, not by ds4 stage
size alone. QSA remains the largest *contract/path* difference, but its dense
FlashAttention versus sparse selected-online semantics must be resolved as a
separate contract question before a fair port is attempted.

## 1. Validity, scope, and artifacts

The current production defaults remained enabled: QSA compact-K/V hybrid,
GDN ssm_out WMMA when selected by the prefill/M>1 contract, recurrence col4
where selected, routed IQ3 rows4, routed IQ2 decode-reuse for eligible shapes,
routed IQ4 transient WMMA for eligible shapes, shared Q5 reuse, and F32 router
rows4. M=1 fallback selectors were not replaced.

Diagnostic artifacts are in:

    docs/handoffs/artifacts/qwen-ds4-vs-llama-operator-differential-20260910/

Important files include the fixed-token ds4/llama logs and CSVs, llama command
counters, llama perf-logger family blocks, local llama ACO captures, the clean
barrier-only device probe, and before/after kernel-log snapshots. The earlier
executor-gap artifacts remain in:

    docs/handoffs/artifacts/qwen-decode-llamacpp-executor-gap-20260909/

All completed authority processes used Vulkan GPU execution and returned rc=0,
finite output, and no new GPUVM page fault, ring timeout, reset,
`VK_ERROR_DEVICE_LOST`, or submission ENOMEM. A first all-sections run of the
legacy `tests/test_vk_microbench` later faulted in an unrelated optional
attention section; that run is explicitly invalid. The barrier-only rerun
exited before that section, returned rc=0, and is the only device-probe result
used below.

The local ds4 build was rechecked with:

    make vulkan -j2

The only ds4 source additions for this campaign are diagnostic fixed-token
selection in `ds4_bench.c` and an environment-gated early exit in
`tests/test_vk_microbench.c`. Local llama.cpp also contains diagnostic command
counters and the fixed-token harness; neither changes normal model execution.

## 2. Exact llama.cpp decode semantics

The supported `llama-bench` options were read from the local help and source,
not guessed. In `tools/llama-bench/llama-bench.cpp`, `-p 0 -n 32 -d CTX`
enters depth-then-generation mode. The benchmark prompt/decode sequence is
synthetic: prompt-depth tokens are populated from its benchmark generator and
decode iterations inject benchmark token IDs, call `llama_decode`, synchronize,
and do not run a normal sampling loop. This is why a fixed-token ds4 harness
was added before family comparisons.

The custom local harness is:

    tools/qwen_llama_fixed_token_decode.cpp

It uses the same GGUF, Vulkan backend, one sequence, `n_batch=n_ubatch=512`,
and `n_ctx=CTX+N+1`; it injects token ID 54767 (`fortawesome`) after a
completed prefix, synchronizes each M=1 decode, excludes the first generated
iteration, and reports steady timings. It has an optional
`QWEN_LLAMA_KV_BF16=1` mode. The ds4 diagnostic uses
`DS4_BENCH_FIXED_TOKEN_ID=54767`, still advances KV/recurrent state, and
disables sampling/argmax only for this benchmark.

The fixed-token test removes the most important methodological difference. It
does not claim identical input tensors after the first step across different
runtimes; it does ensure that both execute a complete M=1 graph with the same
injected token and no sampling work.

The original multi-run local reference was also obtained with the supported
decode form (after reading `llama-bench --help`):

    env LD_LIBRARY_PATH=/home/terminator/llama.cpp/build/bin \
      /home/terminator/llama.cpp/build/bin/llama-bench \
      -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
      -ngl 999 -p 0 -n 32 -d 128,512,2048,8192 \
      -b 512 -ub 512 -r 5 --no-warmup -o csv

`-p 0 -n 32 -d` is token-generation mode in this local source; it is not a
prompt-only measurement. The fixed-token harness is the authority for the
differential table below, while the command above provides the five-run
matched-equivalent reference.

## 3. Fixed-token ds4 versus llama.cpp

The following is one clean diagnostic sweep with 31 steady iterations where
available. Latency is the reciprocal of the reported steady rate.

| context | ds4 fixed tok/s | ds4 ms/token | llama fixed tok/s | llama ms/token | ds4/llama | excess ms/token |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 13.27 | 75.36 | 18.1026 | 55.24 | 73.3% | 20.12 |
| 512 | 12.38 | 80.78 | 17.9129 | 55.83 | 69.1% | 24.95 |
| 2048 | 10.05 | 99.50 | 17.3717 | 57.56 | 57.9% | 41.94 |
| 8192 | unavailable | unavailable | not repeated in fixed harness | — | — | — |

The attempted ds4 fixed-token 8192 run stopped during initialization/repack and
left only a header CSV; it is not authority and is not used to fabricate a
fixed-token long-context number. The previous non-fixed matched-equivalent
8192 authority remains useful as a context-shape check: ds4 9.69 tok/s versus
llama.cpp 15.763 tok/s (61.5%).

The fixed-token result is decisive: the broad gap exists at context 128, and
at 2048 it is larger, so generated sampling/trajectory behavior is not the
primary cause. The fixed ds4 values are not mixed with the older noisy
non-fixed wall-time rows; each table is internally method-consistent.

## 4. KV-format audit

The normal llama.cpp reference uses F16 K/V. ds4's production QSA cache is
BF16, with compact selected K/V at long context. The custom llama harness was
run with BF16 K/V at contexts 128 and 2048 using the locally supported ggml
type configuration:

| context | llama F16 KV ms/token | llama BF16 KV ms/token | BF16 change |
|---:|---:|---:|---:|
| 128 | 55.2207 | 55.2205 | ~0.0% |
| 2048 | 57.5649 | 57.9305 | +0.64% (slower) |

This is a supplementary llama diagnostic, not a new ds4 cache implementation.
It rules out “F16 versus BF16 alone” as the explanation for the broad short-
context gap. The much larger QSA difference is execution layout/algorithm:
llama's dense FlashAttention path versus ds4's exact selected-list online
attention, not merely the two-byte cache element type.

## 5. Vulkan command counts and structural comparison

### ds4

The Qwen-specialized M=1 path records one primary command buffer, submits once,
and waits once per token. Current counters are approximately:

| context | dispatches/token | barriers/token | command buffers | submissions | waits |
|---:|---:|---:|---:|---:|---:|
| 128 | 2,325 | 1,953 | 1 | 1 | 1 |
| 2048 | 2,385 | 2,013 | 1 | 1 | 1 |

The path uses push-constant/BDA layouts; after pipeline warm-up it has no
per-dispatch descriptor-set update. Pipeline binds and push-constant updates
are approximately one each per dispatch.

### llama.cpp

The local ggml-Vulkan diagnostic counters reset at each graph compute and print
`vk_dispatches`, `vk_submits`, `vk_cmd_buffers`, and `vk_sync`:

| context | steady graph | dispatches | submits | command buffers | sync calls |
|---:|---:|---:|---:|---:|---:|
| 128 | M=1 | 3,956 | 42 | 42 | ~2,703 |
| 2048 | M=1 | 3,956 | 42 | 42 | ~2,748 |

The llama graph is split at the local `max_nodes_per_submit=100` policy; the
diagnostic trace shows approximately 7,950 graph nodes and 42 command-buffer
submissions for this graph. Each llama dispatch goes through
`ggml_vk_dispatch_pipeline`: descriptor update, push constants, pipeline bind,
descriptor bind, and dispatch. These are structural observations, not a claim
that each operation costs the same as a ds4 operation.

The faster runtime therefore has more dispatches and more synchronization calls
in this measurement. Command count by itself is falsified as the dominant
explanation. It remains possible that particular barrier masks or work
granularity are inefficient, but the separate device ceiling in Section 16
puts a hard bound on the simple count hypothesis.

## 6. Mathematical execution multiplicity audit

The local llama graph trace (`llama-trace-fixed-ctx128.log` and its 2048
counterpart) reports Qwen metadata: 48 blocks, 12 full-attention layers
(`full_attention_interval=4`), 36 GDN layers, 512 experts, top-10 routing,
expert FFN 640, shared FFN 640, and Q/K/V head counts 24/2. The ds4 source and
leaf profile expose the same topology.

| mathematical family | expected model count/token | ds4 observed | llama observed | result |
|---|---:|---:|---:|---|
| full-attention/QSA layers | 12 | 12 | 12 | match |
| GDN layers | 36 | 36 | 36 | match |
| routed layers | 48 | 48 | 48 | match |
| router projections | 48 | 48 (plus selector leaves) | 48 | match |
| selected experts/layer | 10 | top-10 | 10 | match |
| IQ2 gate/up | 47 IQ2 projection pairs | 47 pairs (94 leaf calls) | 47 `MUL_MAT_ID_VEC` pairs | match |
| IQ3 gate/up | 1 IQ3 pair (2 leaves) | 2 | 1 paired graph node | match |
| IQ4 routed down | 48 | 48 | 48 `MUL_MAT_ID_MUL` | match |
| shared expert | 48-layer graph branch | 48-layer branch | 48-layer branch | match |
| final logits | 1 | 1 | 1 | match |

The apparent ds4 94 IQ2 calls is the expected two projections in 47 layers,
not duplicated work. The IQ3 family is one quantized layer with two projection
passes. No extra full-width model branch, duplicate routed application, or
unexpected expert count was found.

Representative exact graph contracts from the llama trace are:

| operation | weights | activation/graph input | output shape |
|---|---|---|---|
| routed gate/up | IQ2_XS, 512 experts | f32 logical input, quantized inside each backend | `[640,10,1]` per projection |
| routed down | IQ4_NL, 512 experts | ten routed intermediate rows | `[2560,10,1]` |
| router | F32 | `[2560,1]` | `[512,1]` |

The ds4 selectors use their exact Q8_K/Q8_0 packed activation contracts for
these same model tensors. Differences are execution representation, not graph
multiplicity.

## 7. Accidental-extra-work audit

The following were checked against source, graph trace, and leaf counts:

* No duplicate QKV/GDN layer branch was found.
* No duplicate full router projection was found; selector and normalization
  are separate expected work.
* Top-10 expert count and routed down count agree.
* Shared expert work is present in both runtimes and is not accidentally
  counted as routed expert work in the ds4 leaf table.
* ds4's selected-K/V gather and compact scratch are real extra execution
  relative to llama's dense FlashAttention path, but they implement a
  different selected-cache contract; this is an algorithm/path difference,
  not an accidental duplicate copy.
* Quantization and output materialization stages differ in fusion boundaries,
  but no duplicated full projection was demonstrated.

Conclusion: there is no confirmed graph-construction correctness/performance
bug that outranks operator differential work. If a future audit finds a
projection applied twice, it should supersede kernel work immediately.

## 8. llama.cpp profiling capability and perturbation

The local ggml-Vulkan build already exposes a low-overhead timing logger:

    GGML_VK_PERF_LOGGER=1
    GGML_VK_PERF_LOGGER_CONCURRENT=1

It emits pipeline/op names, shapes, counts, and elapsed GPU ranges. Pipeline
capture is available with:

    GGML_VK_CAPTURE_IR=1
    GGML_VK_CAPTURE_DIR=<directory>
    GGML_VK_CAPTURE_FILTER=<pipeline substring>

The custom Vulkan counters are gated by `LLAMA_DS4_TRACE=1`. No per-dispatch
printf was used.

The perf logger is useful for family attribution but is too perturbative for
whole-token authority: at context 128 it changed the fixed-token steady time
from 55.24 ms to approximately 63.37 ms (+14.7%); at 2048 it changed 57.56 ms
to approximately 64.28 ms (+11.7%). It therefore fails the <=2% authority
gate and is reported as directional family timing only. The uninstrumented
fixed-token table remains the throughput authority.

No `/usr/bin/perf` binary is present on this image, so no sampling CPU profile
is claimed. Existing in-code timers show command recording ~1.72 ms/token,
dynamic PLE preparation ~1.18 ms/token, and queue-submit CPU cost ~0.03
ms/token; queue wait is GPU completion and is not CPU overhead.

## 9. Graph-node classifier and operator histogram

The llama graph trace maps node ownership by tensor shape/name rather than the
generic pipeline name. The relevant histogram for one steady context-2048 M=1
iteration is:

| llama pipeline/operator family | calls | reported aggregate |
|---|---:|---:|
| `FLASH_ATTN_EXT` (QSA) | 12 | 0.717 ms |
| `MUL_MAT_ID_MUL iq4_nl` routed down | 48 | 4.740 ms |
| `MUL_MAT_ID_VEC iq2_xs` gate/up pairs | 47 paired nodes | 4.981 ms |
| `MUL_MAT_ID_VEC iq3_xxs` gate/up | 1 paired node | 0.125 ms |
| F32 router `MUL_MAT_VEC m=512,k=2560` | 48 | 2.328 ms |
| top-k/early softmax | 48 + 12 | ~0.59 ms including listed selection nodes |
| GATED_DELTA_NET and associated GDN graph nodes | 36 | ~2.3 ms for the named fused op, plus projections |
| Q5/Q6/Q8 dense families | many | see raw perf block; fused across GDN/HC/shared branches |

The complete raw block is preserved at:

    .../llama-perf-ctx2048-steady3.txt

The corresponding ds4 context-2048 leaf histogram is:

| ds4 family | GPU ms/token |
|---|---:|
| QSA indexed online + selected-K/V gather | 27.04 |
| routed MoE | 24.78 |
| GDN total | 21.93 |
| HC attention | 5.72 |
| HC FFN | 5.79 |
| QSA projection | 4.14 |
| logits | 3.41 |
| QSA output/indexer/select | 2.16 |

The ds4 raw histogram is in the previous gap artifact and its current profile
log. For example, at 2048 it reports QSA body 12 x 2.176 ms plus gather,
IQ4 down 48 x 0.175 ms, IQ2 94 x 0.0795 ms, GDN Q5 attention projections
approximately 9.86 ms, GDN Q6 ssm_out approximately 6.55 ms, and shared Q5
gate/up approximately 4.44 ms.

## 10. Cross-runtime family differential (directional GPU timings)

The llama values in this section are low-overhead-family logger values, not
unperturbed whole-token timings. Fused graph nodes make some family boundaries
non-additive, so ranges/lower bounds are used deliberately.

### Context 128

| family | ds4 GPU ms | llama diagnostic GPU ms | ds4 excess / interpretation |
|---|---:|---:|---:|
| QSA/full attention + selector | ~2.62 | ~0.18–0.25 | ~2.4 ms; small-context path difference |
| routed MoE quantized projections | ~25.10 | ~9.90 | ~15.2 ms directional |
| router/select | ~2.7 | ~2.55 | ~0.2 ms |
| GDN | ~23.12 | ~8–12 | ~11–15 ms interval; llama fuses nodes |
| HC attention + FFN | ~11.88 | ~8–10 | ~2–4 ms interval |
| logits/output/other | remaining | fused in generic graph | not isolated exactly |

### Context 2048

| family | ds4 GPU ms | llama diagnostic GPU ms | ds4 excess / interpretation |
|---|---:|---:|---:|
| QSA/full attention + selector | 27.04 | ~1.25 (0.717 FlashAttention + selector/get-rows) | ~25.8 ms directional; largest path difference |
| routed MoE quantized projections + router/select | 24.78 | ~12.4 (9.846 quantized ID matmuls + ~2.33 router + selection) | ~12.4 ms |
| GDN | 21.93 | ~15–18 interval | ~4–7 ms; fused `GATED_DELTA_NET`/dense nodes |
| HC attention + FFN | 11.51 | ~8–10 interval | ~1.5–3.5 ms |
| logits | 3.41 | not independently exposed; part of generic graph | likely small, not authority |
| other/unclassified | timestamp residual | fused graph residual | must not be double-counted |

The central conclusion is robust even though the logger does not provide a
perfect additive partition: QSA and routed MoE together explain the dominant
absolute differential, while the fixed-token whole gap remains about 41.9
ms/token. A conservative accounting attributes roughly 36–42 ms of that gap
to QSA, routed-MoE, GDN, and HC differential ranges; the remaining ~0–6 ms is
unclassified/fusion-boundary residual, not an excuse to invent precision.

At context 128, QSA is small but routed MoE and GDN already provide a broad
~25 ms directional excess. This is why a purely long-context attention fix
cannot close the ordinary decode gap.

## 11. Exact tensor-contract mapping and selected microbenchmark

The selected next family is the routed `MUL_MAT_ID` suite. This is the cleanest
large differential with equal model bytes and equal expert multiplicity.

| contract | ds4 production path | llama.cpp path | ds4 timing | llama timing | directional ratio |
|---|---|---|---:|---:|---:|
| IQ2_XS, gate/up, K=2560,N=640, 47 pairs | `vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act` | `matmul_id_subgroup_iq2_xs_f32_f16acc_aligned_m` | ~7.47 ms | ~4.981 ms | ds4 ~1.50x |
| IQ3_XXS, gate/up, K=2560,N=640, 1 pair | selected IQ3 rows4 path | `matmul_id_subgroup_iq3_xxs_f32_f16acc_aligned_m` | ~0.27 ms | ~0.125 ms | ds4 ~2.2x |
| IQ4_NL, down, K=640,N=2560, 48 calls | `vk_matvec_iq4_nl_q8_0_selected_rows4_packed` | `matmul_id_subgroup_iq4_nl_f32_f16acc_aligned_m` | ~8.42 ms | ~4.740 ms | ds4 ~1.78x |
| combined exact quantized routed suite | all above | all above | ~16.16 ms | ~9.846 ms | ~1.64x |

These are matched production-shape family microbench results from one
context-2048 M=1 graph: ds4 values come from the steady authority histogram,
and the llama values come from three steady iterations in the logger-captured
run. The llama logger run perturbs whole-token throughput by >5%, so these are
diagnostic/operator-ranking measurements, not promotion A/B authority; a
future implementation must repeat the selected contract with an unperturbed
five-warmup/51-sample harness.

Both runtimes consume the same GGUF quantized model tensors and execute the
same expert shapes/counts. Their activation staging and accumulation contracts
are not bit-identical: ds4 explicitly prepares Q8_K/Q8_0 rows, while llama's
ggml graph presents logical F32 inputs and performs its backend quantization/
accumulation internally. Consequently a cross-runtime `max_abs=0` output
claim is not meaningful for this diagnostic. The ds4 production kernels have
already passed their own exact model-path witnesses; this campaign does not
change that claim.

The selected family therefore passes the differential opportunity threshold
(about 6.3 ms/token, 6.3% of a ~100 ms ds4 token) but still requires a new
same-contract, same-activation microbenchmark before any implementation.

## 12. Final ISA/ACO comparison

### ds4 current M=1 kernels

The final captures are in the QSA/M1 ACO artifact set. Representative values:

| kernel | wave/subgroups | SGPR | VGPR | LDS | scratch | inst/code | VMEM/SMEM | VALU | SALU | VOPD |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IQ2 rows4 packed activation | Wave32 / 16 SIMD resident | 108 | 64 | 1,024 B | 0 | 593 / 3,588 B | 19 / 11 | 343 | 87 | 10 |
| IQ4 rows4 packed | Wave32 / 16 SIMD resident | 108 | 64 | 1,024 B | 0 | 482 / 2,552 B | 19 / 14 | 176 | 136 | 12 |
| ds4 indexed online QSA (reference) | Wave32 / 16 | 108 | 64 | 0 | 0 | ~1,153 / 6,048 B | 48 / 37 | 483 | 184 | 18 |

The rows4 ownership is four output rows with eight lanes/output and clustered
reductions. This geometry is production authority for M=1; earlier rows1/rows2
and multi-wave experiments are closed.

### llama.cpp routed subgroup kernels

Captured final RADV/ACO properties:

| kernel | SGPR | VGPR | LDS | scratch | resident subgroups/SIMD | inst/code | VMEM/SMEM | VALU | SALU | VOPD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `matmul_id_subgroup_iq2_xs...` (Wave64) | 108 | 128 | 16,384 B | 0 | 8 | 2,846 / 15,372 B | 81 / 103 | 1,373 | 334 | 0 |
| `matmul_id_subgroup_iq3_xxs...` (Wave64) | 108 | 128 | 13,312 B | 0 | 8 | 2,959 / 15,880 B | 85 / 103 | 1,458 | 336 | 0 |
| `matmul_id_subgroup_iq4_nl...` (Wave64) | 108 | 96 | 12,288 B | 0 | 10 | 2,975 / 15,904 B | 79 / 103 | 1,419 | 347 | 0 |

All three llama MoE ACO captures contain repeated cooperative-matrix
instructions (`v_wmma_*`) and subgroup/LDS staging in the final IR. The exact
ISA is preserved in:

    .../llama-isa-moe/*ACO_IR.txt
    .../llama-isa-moe/*Assembly.txt

The llama FlashAttention capture is separate and contains a 64-wide subgroup,
18,432 B LDS, 80 VGPR, 3,749 instructions, and actual `v_wmma_f32_16x16x16_*`
and `v_wmma_f16_16x16x16_*` instructions. It is evidence for the QSA path
difference, not a direct substitute for ds4's selected-online arithmetic.

The measured structural difference for routed MoE is therefore not simply
“llama has more occupancy”: llama uses fewer resident subgroups but explicitly
stages a larger expert/activation tile and performs substantially more work in
one `MUL_MAT_ID` dispatch. ds4's rows4 shader has excellent occupancy and no
spill, but its specialized M=1 path does not use the same tiled subgroup/LDS
execution. The next campaign should determine which part of that difference
(LDS staging, multi-expert grouping, load width, dot scheduling, or decode
reuse) accounts for the 1.5–1.8x exact-family ratio. It must not assume one
cause from source intuition.

For QSA, the ISA evidence is stronger but the contract differs: llama's
FlashAttention is matrix/LDS based, while ds4's online indexed shader is
Wave32/no-LDS and keeps one independent online-softmax state per head.

## 13. Why llama.cpp is faster: evidence-based classification

| possible reason | evidence | status |
|---|---|---|
| fewer dispatches | llama has more steady dispatches | rejected as primary cause |
| fewer barriers | llama has more sync calls in counters | rejected as count-only cause |
| less host work | ds4 command/PLE bound ~2.9 ms | too small for 20–45 ms gap |
| less mathematical work | multiplicity table matches | no extra-work bug found |
| better QSA execution | FlashAttention, LDS, WMMA; ~25 ms directional gap | strong, contract differs |
| better routed-MoE execution | subgroup/LDS `MUL_MAT_ID`; ~6.3 ms exact-suite excess | strong, same model quant family |
| KV element type | llama BF16 diagnostic no faster | rejected as broad explanation |
| less synchronization in device | trivial barrier ceiling ~2 ms | cannot explain broad gap alone |
| broad kernel-stack quality | fixed gap at ctx128 and several families directional | likely background factor |

The correct next question is not “which ds4 leaf is largest?” but “which exact
operator contract has the largest measured ds4 excess and a feasible fair
comparison?” The routed `MUL_MAT_ID` suite is the first such contract that
meets that requirement.

## 14. Device dispatch/barrier ceiling

The clean env-gated barrier-only probe was:

    DS4_VK_MICROBENCH_BARRIER_ONLY=1 ./tests/test_vk_microbench

Output (five representative measurements):

| sequence | measured GPU time |
|---|---:|
| one dispatch + barrier | 21.04 us (engine path) |
| two dispatch + barrier | 15.35 us/dispatch |
| two dispatch, no barrier | 9.37 us/dispatch |
| 64 dispatch + barrier | 1.51 us/dispatch |
| 64 dispatch, no barrier | 0.49 us/dispatch |
| isolated barrier component | ~1.00 us |

The short-sequence numbers include fixed timestamp/engine effects; the 64-way
sequence is a more useful amortized bound. At approximately 2,013 ds4
barriers, an intentionally pessimistic independent-barrier sum is ~2.0 ms. At
2,385 no-barrier dispatches the comparable trivial bound is ~1.2 ms. These are
not model timings and must not be added to leaf ranges, but they close the
hypothesis that count alone hides 20–40 ms.

The first all-sections microbench run faulted in a later optional attention
test and is excluded. No production authority run was based on it, and the
isolated barrier rerun showed no new fault/reset delta.

## 15. Logits sanity comparison

ds4's context-2048 logits leaf is approximately 3.41 ms/token. The llama
perf logger does not expose a clean standalone final-vocabulary node in this
Qwen graph; final output work is fused with generic `MUL`, `ADD`, `SCALE`,
`SET_ROWS`, and the graph's last projection nodes. The trace confirms one final
logits operation in both runtimes, and neither graph shows an extra full model
logits branch. Therefore logits is not selected as the differential target:
its exact llama value is not isolated, and its maximum plausible contribution
is materially below the QSA/MoE excess.

## 16. Best-effort non-overlapping latency budget

The following budget is deliberately expressed as bounds, because ds4 leaf
timestamps overlap/nest and llama family logger ranges are fused:

| category | ctx2048 estimate | interpretation |
|---|---:|---|
| completed GPU/dependency wall | ~57.6 ms llama, ~99.5 ms fixed ds4 | authority wall times |
| QSA differential | ~25–26 ms | directional, different attention contract |
| routed-MoE differential | ~12 ms total including router/select; ~6.3 ms quantized ID suite | exact-contract family opportunity |
| GDN differential | ~4–7 ms | fused llama graph interval |
| HC differential | ~1.5–3.5 ms | fused llama graph interval |
| measured ds4 host preparation/recording | <=2.9 ms loose upper bound | not GPU wait; not enough for gap |
| submit CPU | ~0.03 ms | negligible |
| unclassified/fusion boundary residual | ~0–6 ms | do not assign without instrumentation |

The family ranges overlap at fusion boundaries and are not summed as a new
latency authority. They explain the order of magnitude of the 41.9-ms fixed
gap without asserting false per-family precision. The broad low-context gap
and the exact MoE differential remain after removing fixed-token and KV-format
confounders.

## 17. Updated opportunity ranking

Sorted by absolute ds4 excess, with contract/risk explicitly visible:

| target | ds4 ms/token | llama diagnostic ms/token | excess | same mathematical work? | Q4_K_XL portability | next action |
|---|---:|---:|---:|---:|---|---|
| QSA indexed attention versus FlashAttention | ~27.04 | ~1.25 incl selector | ~25.8 | no: sparse selected BF16 online vs dense F16 FlashAttention | graph/attention concept reusable, arithmetic not directly | defer until a fair selected-KV contract is defined |
| routed `MUL_MAT_ID` IQ2/IQ3/IQ4 suite | ~16.16 body | ~9.85 | ~6.3 | yes in model bytes/shapes/counts; activation backend differs | quant-specific kernel, subgroup scheduling reusable | **select next** |
| GDN projection/recurrent family | ~21.93 | ~15–18 interval | ~4–7 | partly; llama fuses graph nodes | mostly architecture-level | re-rank after MoE parity |
| HC attention + FFN | ~11.51 | ~8–10 interval | ~1.5–3.5 | likely, but logger fusion unresolved | high | not next while larger exact gap exists |
| logits | ~3.41 | not isolated | unknown/small | likely | high | sanity only |
| device dispatch/barrier count | count ~2k | llama count higher | <=~2 ceiling | n/a | high | closed as primary explanation |
| host graph/recording | ~2.9 upper bound | not comparable | <=~2.9 | n/a | high | closed as primary explanation |
| IQ4_NL×Q8_1 | no exact selector | — | no valid candidate | no | Q8_1 lesson may matter to Q5_1 | permanently close for Q2 IQ4 |

## 18. Exactly one next production campaign

**Selected target:** routed-MoE exact-contract kernel parity for the
`MUL_MAT_ID` IQ2_XS/IQ3_XXS/IQ4_NL family at M=1.

The next campaign should begin with one contract at a time (IQ2 first because
it contributes ~7.47 ms/token and has 47 paired layers), using the actual
selected expert shape and bytes. It should compare ds4's Q8_K/Q8_0 activation
contract with llama's backend staging explicitly, then test one measured
architectural difference from the ACO evidence (subgroup/LDS tile or grouped
expert scheduling). It must not silently revive rows1/rows2, multi-wave, or
gate/up fusion. A candidate must pass exact ds4 arithmetic/trajectory checks,
an unperturbed >1.10x exact-shape microbench, and >=2% whole-decode projected
gain before integration.

No production optimization is promoted by this handoff. QSA's larger
directional differential should be revisited only after the selected-KV versus
FlashAttention semantic contract is made directly comparable.

## 19. Q4_K_XL portability

* Command-count, graph multiplicity, profiling, and duplicate-work findings
  are architecture-level and transfer directly.
* QSA selected-KV versus dense FlashAttention is graph/attention-level, but
  cache representation and online-softmax semantics are current-model
  specific.
* The routed subgroup/LDS scheduling lesson is reusable in principle, but the
  IQ2/IQ3/IQ4 decode code is quant-format-specific. Future Q4_K_XL kernels
  require a separate arithmetic contract and must not inherit constants or
  codebook assumptions.
* The device barrier ceiling and fixed-token methodology are hardware/runtime
  diagnostics and remain useful for any future model.

## 20. MTP/TP-EP policy

No MTP, speculative decoding, TP-EP, RDMA, DSpark, GGUF change, or persistent
expanded quantized artifact was introduced. The order remains: make ordinary
M=1 competitive, reach the 90–95% llama.cpp goal, freeze the single-node
baseline, then consider TP-EP and MTP.
