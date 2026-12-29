# HANDOFF-2026-09-04 — QSA GQA2 K/V reuse

Date: 2026-09-04
Model: Qwen3.8-Flash-Next UD-Q2_K_XL, three GGUF shards
GPU: AMD Radeon 780M / RADV PHOENIX / GFX1103
Production shader: vk_qwen_attention_indexed_mixed_spv

## Executive result

The first GQA query-head grouping experiment is DISPROVEN as a performance
optimization. GQA2 is numerically exact, and final ACO proves that the
selected K/V loads are genuinely shared by two independent query-head
computations. However, the second independent score cache raises LDS from
9,216 to 17,408 bytes per workgroup and reduces resident subgroups/SIMD from
4 to 2. That resource loss outweighs the K/V transaction reduction.

    QSA_GQA2 = DISPROVEN (performance)
    promotion = NO
    production = vk_qwen_attention_indexed_mixed_spv, one query head/WG
    GQA2      = quarantined opt-in/debug path only
    GQA4      = NOT IMPLEMENTED; performance gate did not open

At the saturated focused point of 2,051 selected positions, GPU p50 was
4,662.419 us for the baseline pair of 24 single-head workgroups and 4,892.576
us for GQA2's 12 two-head workgroups: +4.94%. Every selected-count point
tested lost. No full-model GQA2 timing A/B was run after that decisive gate;
the production profiles below are controls with GQA2 disabled.

No other kernel family was changed or optimized in this task.

## Production GQA/query-head mapping

The Qwen4Exp attention configuration is:

| parameter | value |
|---|---:|
| query heads | 24 |
| KV heads | 2 |
| query heads per KV head | 12 |
| head dimension | 256 |
| QSA/full-attention layers | 12 |
| selected cap | 2,051 positions |
| subgroup / local size | Wave32 / 32 |
| production indexed-attention grid | 24 WGs/layer |
| indexed-attention dispatches | 12/layer/token |
| indexed-attention WGs | 288/token |
| cache format in this experiment | BF16 K and BF16 V |

Query heads 0–11 use KV head 0 and heads 12–23 use KV head 1. The GQA2
pairs are therefore:

    KV 0: (Q0,Q1), (Q2,Q3), (Q4,Q5), (Q6,Q7), (Q8,Q9), (Q10,Q11)
    KV 1: (Q12,Q13), (Q14,Q15), (Q16,Q17), (Q18,Q19), (Q20,Q21), (Q22,Q23)

The selected-only attention path has 24 query-head workgroups per layer. It
does not iterate the full KV context or apply a full-context mask. At the
long-context frontier, each head visits the same 2,051 selected slots; the
12 heads belonging to one KV head independently revisit the same cache rows.

## Baseline per-head dataflow

The production shader is
[vk_qwen_attention_indexed_mixed.comp](../../vulkan/shaders/vk_qwen_attention_indexed_mixed.comp).
For each query head and each selected slot it performs:

    Q[head, 256] F32
      -> selected[slot] U32
      -> (selected cell, KV head) address calculation
      -> scattered BF16 K loads from the KV cache
      -> BF16-to-F32 conversion and F32 dot/FMA accumulation
      -> subgroupAdd / reduction
      -> one score in score_cache[slot]

After the K/score pass, the workgroup computes the maximum and normalization
factor, then performs a second selected-slot loop:

    score_cache[slot]
      -> softmax weight
      -> scattered BF16 V load
      -> F32 value accumulation
      -> one output vector [256]

The one-head shader owns one shared float score_cache[2051], or 8,204 raw
bytes rounded by RADV to a 9,216-byte allocation. K and V are direct indexed
global loads. The hot ACO schedule remains latency-sensitive: representative
K/V loads are followed by s_waitcnt vmcnt(0) after only roughly 2–7 useful
instructions, then BF16 conversion and FMA work. This is selected-slot
scattered access, not hidden full-context work.

The current production shader does not use v_dot4_i32; its BF16 attention
math is expressed as F32 FMA. The reductions are subgroup arithmetic lowered
to DPP/permutation operations.

## GQA2 design and implementation

The quarantined shader is
[vk_qwen_attention_indexed_gqa2.comp](../../vulkan/shaders/vk_qwen_attention_indexed_gqa2.comp).
Its wrapper is
[ds4_gpu_qwen_attention_indexed_gqa2_tensor()](../../ds4_vulkan.c:7421),
and its production selector is in
[qwen_vulkan_full_attention_device()](../../ds4.c:60654).

The opt-in variable is:

    DS4_QWEN_EXPERIMENTAL_QSA_GQA2=1

The wrapper accepts only the production BF16 configuration
24Q/2KV/head_dim=256, with an even query-head count and 1–2,051 selected
positions. The useful push-constant fields and descriptor ordering remain
the same as the production mixed wrapper; the C-side structure is naturally
88 bytes because of the 8-byte alignment of buffer references, while the
GLSL payload still contains 84 useful bytes. No production ABI or cache
format changed.

One GQA2 workgroup maps WG.x to head0=2*WG.x and head1=head0+1. It maintains
independent qv0/qv1, score maxima, score arrays, softmax totals, and output
accumulators. The only intended sharing is the common selected slot/KV
stream:

    selected[slot] -> cell and KV address once
    K[slot, shared KV head] -> dot(Q0,K) and dot(Q1,K)
    V[slot, shared KV head] -> softmax0*V and softmax1*V

The shader has two explicit score arrays. They are not aliased:

    shared float score_cache0[2051];
    shared float score_cache1[2051];

This preserves exact independent softmax semantics. There is no subgroup
shuffle/broadcast, ds_bpermute, K/V format change, gather, prefetch change,
Wave64 path, or top-k change.

## Final RADV/ACO comparison

The fresh final-ACO artifacts are in
[artifacts/qsa-gqa-kv-reuse-20260904/](artifacts/qsa-gqa-kv-reuse-20260904/).
The production and GQA2 captures were taken in the same capture session from
the final build, before interpreting benchmark timings.

| final ACO metric | production, one Q head/WG | GQA2, two Q heads/WG | delta |
|---|---:|---:|---:|
| SGPR | 108 | 108 | 0 |
| VGPR | 256 | 256 | 0 |
| spilled SGPR/VGPR | 0 / 0 | 0 / 0 | 0 |
| LDS allocation | 9,216 B | 17,408 B | +88.9% |
| scratch | 0 B | 0 B | 0 |
| subgroups/SIMD | 4 | 2 | -50.0% |
| code size | 3,552 B | 4,792 B | +34.9% |
| instructions | 723 | 879 | +21.6% |
| VALU | 272 | 376 | +38.2% |
| SALU | 149 | 152 | +2.0% |
| VMEM instructions/clauses | 27 / 27 | 36 / 35 | +9 / +8 |
| SMEM instructions/clauses | 19 / 17 | 19 / 18 | 0 / +1 |
| static s_waitcnt total | 51 | 46 | -5 |
| dependency-counter waits | 5 | 5 | 0 |
| regular memory waits | 46 | 41 | -5 |
| branches | 76 | 77 | +1 |
| copies | 70 | 81 | +11 |
| VOPD | 1 | 22 | +21 |
| ACO latency estimate | 22,078 | 9,426 | not predictive of GPU time |
| ACO inverse-throughput estimate | 11,039 | 9,426 | not predictive of GPU time |

The lower ACO latency estimate for GQA2 must not be used as a promotion
signal. The measured GPU timestamp is authoritative, and the timestamp is
slower at every selected count.

### Operation counts and data-path interpretation

Assembly counts are static counts for one compiled workgroup. For a fair
two-head comparison, the production column is two independent production
workgroups and GQA2 is one workgroup:

| operation, per two query heads | production ×2 | GQA2 one WG | interpretation |
|---|---:|---:|---|
| global_load_b32, total static | 52 | 34 | 18 fewer loads |
| query-load stream | 16 | 16 | Q remains independent |
| K-load stream, logical | 16 | 8 | one K stream is shared |
| V-load stream, logical | 16 | 8 | one V stream is shared |
| selected/control loads | 4 | 2 | common slot/control work |
| global_store_b32 | 2 | 2 | one output per head |
| ds_load_b32 | 4 | 4 | two independent score arrays |
| ds_store_b32 | 2 | 2 | two independent score arrays |
| VMEM clauses | 54 | 35 | less transaction issue, but fewer resident WGs |
| regular s_waitcnt | 92 | 41 | not enough to compensate LDS/occupancy |
| v_permlanex16_b32 | 4 | 4 | reduction count remains per head |
| FMA instructions | 16 | 14 | FMA math remains approximately doubled semantically |
| v_bfe | 0 | 0 | no bit-field path |
| v_dot4_i32 | 0 | 0 | this is F32 BF16 attention, not integer dot |
| ds_bpermute | 0 | 0 | no hidden broadcast network |

The K/V stream counts are the logical unrolled dataflow; the total static
global-load count is the directly countable ACO value. The assembly shows
the GQA2 query loads first, then one K load sequence feeding both score
accumulators, and one V load sequence feeding both output accumulators. The
GQA2 source places kval[8] outside both dot products and const float v
outside both value accumulations; ACO retains that structure. The
34-versus-52 total-load comparison is the independent final-ISA proof that
this is not just two old loops placed sequentially in one workgroup.

There are two independent exponent/softmax paths in the production-pair
comparison and four in GQA2 at the source/ACO level, as required. The extra
score LDS traffic and synchronization state are therefore semantically
necessary for exact GQA2; silently sharing one score vector would not be a
valid optimization.

### Load-to-consumer scheduling

Both shaders retain the same short scattered-load shape. In the GQA2
assembly, representative K loads around the first K loop are followed by
branch/control instructions and s_waitcnt vmcnt(0) within roughly 2–7
instructions; the V loop has the same pattern. GQA2 does not create a
selected-slot prefetch window or a second outstanding K/V batch. It reduces
the number of K/V streams but adds the second score state, extra FMA/reduction
work, and a lower resident-subgroup count. The remaining issue is therefore
resource/occupancy pressure mixed with scattered indexed-load latency, not a
failure of source-level K/V reuse.

### ACO operation audit

| item | production | GQA2 |
|---|---:|---:|
| BF16 K/V global loads | global_load_b32 stream | same opcode, one shared stream per pair |
| selected-index loads | one per selected slot/head path | one per selected slot/pair path |
| activation loads | none; Q is the query tensor | none; Q0 and Q1 remain independent |
| weight loads | none; cache K/V are the data source | none |
| LDS | one score cache | two score caches |
| v_perm/permutation | 2 v_permlanex16_b32 | 4 v_permlanex16_b32 |
| v_bfe_b32 | 0 | 0 |
| dot operations | 0 | 0 |
| source barrier | score cache phase barrier | same barrier, two arrays |
| literal s_barrier in final text | 0 observed | 0 observed |

No duplicated hidden weight path, branch ladder, dynamic shuffle, or spill was
introduced. The bad signature is instead the high LDS footprint and the
resulting Subgroups per SIMD=2.

## Focused same-session selected-count sweep

The benchmark is in
[tests/test_qwen_vk_microbench.c](../../tests/test_qwen_vk_microbench.c:4208)
and
[qsa-gqa2-focused-ab.log](artifacts/qsa-gqa-kv-reuse-20260904/qsa-gqa2-focused-ab.log).
It interleaves baseline and GQA2 in one Vulkan session, uses five warmups and
51 timestamped samples, and compares both outputs against an exact BF16 CPU
reference and against each other.

The focused shape is 24Q × 2KV × head_dim=256, Wave32/local size 32, with
baseline grid 24 and GQA2 grid 12. At 512 or more selected slots it uses
n_kv=4097 and 2,051 selected slots at the saturated point. The real 32k
model has n_kv=32769; that larger span does not enter the selected-only
attention loop, whose dynamic work is controlled by n_selected, and the
focused harness uses the same BF16 row layout and selected-slot execution
shape. The allocated K and V buffers are 4,195,328 bytes each; for the
1/65-slot cases the active n_kv is 65 while the allocation remains the
maximum fixture size.

| selected | baseline GPU p50/p95/min (us) | GQA2 GPU p50/p95/min (us) | baseline host p50 (ms) | GQA2 host p50 (ms) | GQA2 GPU ratio | result |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 3.607 / 5.290 / 3.487 | 3.927 / 5.370 / 3.807 | 0.034170 | 0.034121 | 1.088889 | LOSS |
| 65 | 115.580 / 116.061 / 114.778 | 123.635 / 124.356 / 121.230 | 0.165372 | 0.173362 | 1.069695 | LOSS |
| 512 | 1,019.818 / 1,023.465 / 1,011.802 | 1,077.006 / 1,082.817 / 1,068.470 | 1.071865 | 1.130606 | 1.056077 | LOSS |
| 1,024 | 2,040.757 / 2,046.448 / 2,030.939 | 2,148.642 / 2,171.125 / 2,136.980 | 2.125820 | 2.236282 | 1.052865 | LOSS |
| 2,051 | 4,662.419 / 4,787.136 / 4,639.736 | 4,892.576 / 4,998.457 / 4,871.937 | 4.782217 | 5.049111 | 1.049364 | LOSS |

At the production-saturated point, the candidate is 230.157 us slower per
focused dispatch, or approximately 4.94% slower. The p95 is also worse:
4,998.457 versus 4,787.136 us (+4.42%). The expected 2x reduction in
workgroup count did not turn into a timing win because each remaining
workgroup consumes twice the score LDS and only two subgroups can reside on a
SIMD.

All five rows reported correct=yes, finite=yes, and pair_max_abs=0. The
largest reference error was 1.86264515e-8 at 1,024 selected positions.

## Correctness, parity, and safety

- make vulkan tests/test_qwen_vk_microbench tests/test_qwen4exp_vulkan_attention tests/test_vulkan_parity -j8: PASS. Only pre-existing compiler warnings were emitted.
- spirv-val --target-env vulkan1.3 vulkan/shaders/spv/vk_qwen_attention_indexed_gqa2.spv: PASS.
- Isolated indexed-attention matrix: GQA2 BF16 ref max_abs=2.98023224e-8, pair max_abs=0; all existing F32/F16/mixed cases also passed.
- Focused selected counts 1, 65, 512, 1,024, and 2,051: exact CPU reference and finite-output checks passed for baseline and GQA2; baseline-versus-GQA2 maximum difference was zero.
- The focused coverage exercises both KV groups because all 24 query heads are computed and the pair mapping covers Q0–Q11 and Q12–Q23. It also covers selected=1 and the production cap.
- The existing temperature-0 graph stream was run once with production and once with GQA2 enabled. Four generated IDs were identical: 0, 1165, 3849, 13293. The dumped JSON files are byte-identical with SHA-256 fdc7a182746024ad8f4ae5040ec55fea73fdecd92206afb382e9d6b44eabfc0d.
- Checkpoint/rewind/invalidate state code was not changed. No full-model GQA2 timing run was started after the focused performance gate failed, so no new opt-in long-context state-cycle claim is made.
- The broad tests/test_vulkan_parity invocation was blocked by the existing GTT safety guard at approximately 309–311 MiB; it was not overridden. The unchanged production path retains the previous complete result of 1,956 checks and 0 failures.
- Correct GQA2 focused and stream runs produced no GPUVM, DEVICE_LOST, device-fault, or validation-error marker.

Safety note: one earlier command accidentally omitted
DS4_QWEN_QSA_GQA2_BENCH_ONLY=1 and entered the default broad microbench. That
unrelated known 1-GiB fixture path caused a DEVICE_LOST/GPUVM reset before any
GQA2 dispatch. It is not attributed to GQA2; all correctly isolated GQA2 runs
completed without a fault. The incident is retained in the work log and is
why the final focused command explicitly selects the GQA2-only branch.

Evidence files:

- [qsa-gqa2-attention-matrix.log](artifacts/qsa-gqa-kv-reuse-20260904/qsa-gqa2-attention-matrix.log)
- [qsa-gqa2-vulkan-parity.log](artifacts/qsa-gqa-kv-reuse-20260904/qsa-gqa2-vulkan-parity.log)
- [qsa-gqa2-stream-baseline.json](artifacts/qsa-gqa-kv-reuse-20260904/qsa-gqa2-stream-baseline.json)
- [qsa-gqa2-stream-gqa2.json](artifacts/qsa-gqa-kv-reuse-20260904/qsa-gqa2-stream-gqa2.json)

## Promotion decision

The candidate satisfies the numerical and resource safety gates for the
isolated path: exact output, zero spills, zero scratch, valid SPIR-V, and no
fault in correctly isolated execution. It fails the decisive performance
gate at every selected count, including the production cap. It is therefore
not promoted:

    DS4_QWEN_EXPERIMENTAL_QSA_GQA2=0  # production/default
    DS4_QWEN_EXPERIMENTAL_QSA_GQA2=1  # quarantined reproducibility path

GQA4 was not compiled or benchmarked. The GQA2 gate was required before
opening it, and it closed. A four-head version would further multiply the
independent score state (roughly 32.8 KiB raw score arrays before allocation
effects), so trying it without a new way to avoid the LDS/occupancy collapse
would not be a controlled continuation of this experiment.

## Full-model production profiles after classification

Because GQA2 lost the focused real-shape gate, the following are fresh
production controls with DS4_QWEN_EXPERIMENTAL_QSA_GQA2=0; they are not
baseline-versus-GQA2 full-model A/B measurements. The c64 run completed
fresh, and the 4k run completed fresh. A new 32k prefill attempt was stopped
before reaching the frontier because the benchmark was replaying the full
prefill in 128-token batches and had reached only approximately 2.3k/32k
after about ten minutes. The 32k row below is the last complete production
control from the preceding QSA audit; the production shader and selector were
unchanged, so it remains the authoritative 32k comparison point.

### Short context, c64

Stable decode host time was 71.97–72.58 ms/token; the final sample was 72.26
ms/token and generation reported 13.94 t/s. The summed GPU stages were about
68.4 ms/token. Representative ranked stages:

| rank | stage/path | GPU ms/token | approximate share | dispatches/token |
|---:|---|---:|---:|---:|
| 1 | routed MoE | 24.80 | 36.3% | 768 |
| 2 | GDN aggregate | 21.90 | 32.0% | 431 |
| 3 | HC FFN | 5.79 | 8.5% | 384 |
| 4 | HC attention | 5.77 | 8.4% | 384 |
| 5 | QSA Q/K/V projection+cache | 4.14 | 6.1% | 132 |
| 6 | logits | 3.40 | 5.0% | 4 |
| 7 | QSA output projection | 1.27 | 1.9% | 36 |
| 8 | QSA indexer | 0.52 | 0.8% | 72 |
| 9 | PLE | 0.50 | 0.7% | 9 |
| 10 | QSA indexed attention | 0.18 | 0.3% | 12 main |

The fresh control is in
[production-profile-c64.log](artifacts/qsa-gqa-kv-reuse-20260904/production-profile-c64.log).

### Intermediate context, 4k

At the 4,096-token frontier, the steady decode host samples were 127.46,
128.59, 127.79 ms/token after the first-frontier outlier; generation steady
throughput was 7.81 t/s. Summed GPU stages were approximately 123.7–123.8
ms/token.

| rank | stage/path | GPU ms/token | approximate share | dispatches/token |
|---:|---|---:|---:|---:|
| 1 | QSA indexed attention | 55.07 | 44.5% | 12 main / 24 stage |
| 2 | routed MoE | 24.78 | 20.0% | 768 |
| 3 | GDN aggregate | 21.86 | 17.7% | 431 |
| 4 | HC FFN | 5.76 | 4.7% | 384 |
| 5 | HC attention | 5.73 | 4.6% | 384 |
| 6 | QSA Q/K/V projection+cache | 4.12 | 3.3% | 132 |
| 7 | logits | 3.45 | 2.8% | 4 |
| 8 | QSA output projection | 1.28 | 1.0% | 36 |
| 9 | QSA selector/top-k | 0.56 | 0.5% | 84 |
| 10 | QSA indexer | 0.52 | 0.4% | 72 |

The indexed attention histogram was 12 × 4,588.38 us, or 55.06 ms/token.
Evidence is in
[production-profile-4k.log](artifacts/qsa-gqa-kv-reuse-20260904/production-profile-4k.log)
and
[production-profile-4k.csv](artifacts/qsa-gqa-kv-reuse-20260904/production-profile-4k.csv).

### Saturated long context, 32k production control

The complete prior control at 32k measured total GPU timestamp 127.62 ms/token,
host 131.75 ms/token, generation 7.59 t/s, and QSA indexed attention 55.85
ms/token. The selected cap was 2,051 with n_kv=32,769, 12 indexed main
dispatches, 24 workgroups/layer, and 12 QSA layers. The complete source and
artifacts are in
[HANDOFF-2026-09-04-qsa-long-context-gather.md](HANDOFF-2026-09-04-qsa-long-context-gather.md).

| rank | stage/path | GPU ms/token | approximate share | dispatches/token |
|---:|---|---:|---:|---:|
| 1 | QSA indexed attention | 55.85 | 43.8% | 12 main / 24 stage |
| 2 | routed MoE | 24.76 | 19.4% | 768 |
| 3 | GDN aggregate | 21.83 | 17.1% | 431 |
| 4 | HC FFN | 5.79 | 4.5% | 384 |
| 5 | HC attention | 5.78 | 4.5% | 384 |
| 6 | QSA Q/K/V projection+cache | 4.13 | 3.2% | 132 |
| 7 | QSA selection/top-k | 3.57 | 2.8% | 120 |
| 8 | logits | 3.40 | 2.7% | 4 |
| 9 | QSA output projection | 1.28 | 1.0% | 36 |
| 10 | QSA indexer | 0.52 | 0.4% | 72 |

The 32k row is a production control, not a claimed fresh post-GQA2 run. It
is sufficient for the post-classification ranking because GQA2 is disabled
and no production QSA shader changed.

## Interpretation

The architectural hypothesis was partly validated and performance-rejected:

1. The same selected K/V value is genuinely consumed by both query heads.
2. K and V logical load streams halve per pair; query loads and independent
   score/softmax/output math remain separate.
3. The score arrays cannot be combined without changing attention semantics.
4. The resulting LDS footprint reaches 17,408 bytes and ACO reports only two
   subgroups/SIMD versus four for production.
5. That resource/occupancy loss, plus extra issue and FMA/reduction work,
   dominates the saved scattered K/V transactions on this GPU.

This is not a case where lowering failed to preserve reuse. It is a case
where preserving exact per-head state makes the two-head workgroup too large
for the current QSA shader geometry. GQA4 is consequently not justified by
this result and was not attempted.

## Exactly one next recommendation

Implement one quarantined QSA selected-slot indexed-load latency-hiding
prototype. Keep the selected-only algorithm, BF16 cache, Wave32, one query
head/workgroup, and independent softmax state; change only the K/V loop
scheduling so multiple selected-slot addresses/loads are outstanding before
the consuming vmcnt(0) wait, if final ACO can preserve correct slot order and
avoid extra duplication. The recommendation is driven by the remaining
proven hot-loop signature—scattered BF16 global_load_b32 followed by a
2–7-instruction load-to-wait distance—and does not reopen GQA2/GQA4 or any
other family.
