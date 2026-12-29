# Qwen M=1 QSA tiled compact-K/V productionization

Date: 2026-09-10  
Device: AMD Radeon 780M / GFX1103, RADV Vulkan  
Model: Qwen3.8-Flash-Next UD-Q2_K_XL  
Status: **GO — promoted as the normal M=1 QSA consumer**

This campaign productionized the already-proven exact tiled compact-K/V
consumer. It did not add WMMA or change the online-softmax arithmetic. The
working-tree source and all raw logs are preserved with the campaign artifacts:

`docs/handoffs/artifacts/qwen-qsa-tiled-production-20260909/`

The session checkpoint is
`docs/handoffs/SESSION_STATE-2026-09-10-qwen-qsa-tiled-production.md`.

## 1. Diagnostic authority recap

The diagnostic candidate used the existing exact selected-list compact BF16 K/V
gather, then changed only the consumer execution engine:

```text
selected IDs
  -> compact BF16 K/V gather (unchanged)
  -> two LDS tiled workgroups
  -> existing per-query-head online softmax
  -> existing output round
```

The QSA geometry is 24 query heads, 2 KV heads, head dimension 256, hence 12
query heads share each KV head. Each workgroup has 384 threads (12 Wave32s),
one independent `(m,l,O)` state per query head, and `TILE_SLOTS=16`. A tile has
8192 B of K and 8192 B of V in LDS, for 16384 B total.

The gain is K/V tile reuse across the twelve query heads sharing a KV head. It
is not a matrix instruction or a changed reduction order.

## 2. Production integration audit

The runtime selector is in `ds4.c` and is gated to the real M=1 QSA contract:

```c
n_head == 24 && n_head_kv == 2 && head_dim == 256 &&
n_selected >= tiled_threshold && n_selected <= 2051
```

The default `DS4_QWEN_QSA_TILED_COMPACT_THRESHOLD` is 2. Explicit values from
1 through 2051 are accepted. An explicit
`DS4_QWEN_QSA_COMPACT_KV_THRESHOLD` still overrides the lower-level compact
gate. The tiled path is M=1-only; the prefill selector is unchanged.

The compact scratch is session-owned and reused. At the cap of 2051 entries:

| allocation | bytes |
|---|---:|
| compact K, both KV heads | 2,100,224 |
| compact V, both KV heads | 2,100,224 |
| K+V total | 4,200,448 (~4.01 MiB) |

There is no per-token model-weight allocation, CPU readback, diagnostic timestamp
dependency, or post-warmup shader compilation. The candidate adds no persistent
decoded model artifact. The existing gather remains part of every production
timing comparison.

The production marker is emitted once:

```text
QSA tiled compact M=1 production path active (12Q/2KV LDS tile, threshold=2;
set DS4_QWEN_QSA_TILED_COMPACT=0 to roll back)
```

Build validation: `make vulkan -j2` returned rc=0; the log is
`make-vulkan-production.log`. The microbenchmark target also rebuilt with rc=0
after the exact gather witness was added.

## 3. Short-list crossover

The crossover benchmark used the exact production buffer geometry and measured
complete `gather + tiled consumer`, not just the tiled shader. Values below are
GPU p50 milliseconds; `speedup` is direct divided by the complete tiled stage.
All synthetic points had zero output error.

| selected | direct | tiled consumer | gather+tiled | speedup |
|---:|---:|---:|---:|---:|
|1|0.003006|0.001964|0.003086|0.974x|
|2|0.004489|0.002124|0.003366|1.333x|
|4|0.006893|0.002405|0.003607|1.911x|
|8|0.012103|0.003126|0.004408|2.745x|
|16|0.023084|0.004769|0.006332|3.646x|
|32|0.044204|0.008216|0.010219|4.325x|
|64|0.086965|0.015189|0.018235|4.769x|
|96|0.127041|0.022763|0.027051|4.696x|
|128|0.175894|0.030097|0.035788|4.915x|
|129|0.170324|0.030778|0.036309|4.691x|
|192|0.262940|0.043362|0.051378|5.118x|
|256|0.350546|0.058311|0.068771|5.097x|
|384|0.503396|0.085643|0.099830|5.043x|
|512|0.699850|0.113776|0.133614|5.238x|
|513|0.672237|0.114618|0.133774|5.025x|
|768|1.005110|0.172929|0.201623|4.985x|
|1024|1.368681|0.226470|0.264863|5.167x|
|1536|2.036990|0.338884|0.396433|5.138x|
|2049|2.682777|0.452099|0.527001|5.091x|
|2051|2.684420|0.452500|0.526921|5.095x|

Selected=1 is the only direct winner and the difference is within fixed launch
noise. Selected>=2 consistently favors tiled execution. The final production
threshold is therefore **2**, replacing the old 1024 threshold.

## 4. Real selected-list exact witness

The witness used captured production selected lists at 129, 513, 2049, and
2051, not fabricated sequential IDs. It compared selected order, K/V bytes,
and the consumer output.

| selected | direct p50 (ms) | compact p50 (ms) | tiled p50 (ms) | gather+tiled p50 (ms) | combined speedup | max_abs | RMS | K mismatch | V mismatch |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|129|0.172167|0.139786|0.031700|0.038112|4.517x|0|0|0|0|
|513|0.672357|0.543833|0.117704|0.137261|4.898x|0|0|0|0|
|2049|2.701012|2.169923|0.464723|0.547280|4.935x|0|0|0|0|
|2051|2.712193|2.171686|0.464763|0.549203|4.938x|0|0|0|0|

This preserves BF16 bits, selected order, BF16-to-F32 conversion points, online
max/sum/output update order, and final F32 layout exactly.

## 5. Selector and rollback behavior

With defaults unset:

```text
n_selected < 2:  direct indexed online consumer
n_selected >= 2: exact compact gather + tiled compact consumer
```

For rollback/debug:

```text
DS4_QWEN_QSA_TILED_COMPACT=0
```

restores the previous validated compact/direct selector, including its default
compact threshold of 1024 when no explicit lower-level override is present.
`DS4_QWEN_QSA_COMPACT_KV=0` remains the lower-level compact-path bypass and is
not the normal rollback switch.

## 6. Full numerical witness and trajectory

At threshold-1, threshold, threshold+1, 129, 513, 2049, and 2051 the
microbenchmark reported zero max absolute error, zero RMS error, zero
nonfinite values, and zero gathered-K/V mismatches.

Full model control/candidate `--show-output` witnesses were run at contexts 128,
512, 2048, and 8192. Each generated 32-token sequence matched exactly between
control and candidate; the observed text witness was
`"!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"`. The 32-token run includes the required
first eight tokens. No router/QSA selected-list or output divergence was seen.

The tiled consumer does not own recurrent state and does not alter cache
contents; exact downstream trajectory equality is the state-invariance witness.

## 7. Five-pair full-model A/B

Each context used five interleaved control/candidate pairs, completed prefill,
first generated token excluded, 32 generated tokens, and 31 steady samples.
The values are min/p50/max/mean/SD in tok/s.

| context | control | candidate | mean gain |
|---:|---|---|---:|
|128|10.270 / 10.490 / 10.520 / 10.420 / 0.107|10.470 / 10.650 / 10.730 / 10.634 / 0.095|+2.05%|
|512|11.480 / 11.510 / 11.580 / 11.526 / 0.035|12.460 / 12.480 / 12.500 / 12.482 / 0.013|+8.30%|
|2048|9.810 / 10.160 / 10.200 / 10.038 / 0.183|12.360 / 12.890 / 12.910 / 12.784 / 0.212|+27.35%|
|8192|10.140 / 10.150 / 10.150 / 10.146 / 0.0049|12.740 / 12.800 / 12.810 / 12.792 / 0.026|+26.08%|

The candidate is positive at every required context. The largest gains occur
where the selected list is at or near the 2051 cap, as predicted by the
consumer ceiling.

## 8. Low-perturbation QSA leaf authority

The ctx2048 profile used aggregate stage timestamps, separate from throughput
authority. Dispatch and barrier counts were unchanged at 2385 and 2013.

| stage | control | candidate |
|---|---:|---:|
|QSA compact/gather|~0.89 ms|~0.90–0.91 ms|
|QSA compact consumer|~26.06 ms|—|
|QSA tiled consumer|—|~5.44 ms|
|QSA attention stage|~26.96 ms|~6.34–6.36 ms|
|whole profiled token|~98.96 ms|~78.33–78.52 ms|

The observed QSA stage saving is about 20.6 ms/token, consistent with the
standalone `(2.251 - 0.544) * 12 ~= 20.48 ms/token` projection. No launch-count
change is being credited for this result.

## 9. Fixed-token ds4/llama.cpp update

The fixed-token harness injects token 54767, advances the full KV/state graph,
and bypasses sampling. The llama values are the prior local Vulkan authority;
the new ds4 values use the production tiled selector.

| context | old ds4 tok/s | new ds4 tok/s | llama tok/s | new ds4 ms/token | llama ms/token | new ds4/llama | excess ms/token |
|---:|---:|---:|---:|---:|---:|---:|---:|
|128|13.27|13.76|18.1026|72.674|55.241|76.01%|17.434|
|512|12.38|13.67|17.9129|73.153|55.826|76.31%|17.327|
|2048|10.05|12.83|17.3717|77.942|57.565|73.86%|20.377|
|8192|unavailable|12.61|15.763*|79.302|63.440*|80.00%|15.862|

`*` The llama 8192 value is the previous non-fixed local Vulkan reference,
because the fixed-token llama harness was not repeated there. The new ds4
8192 fixed-token row is valid and was completed after resuming the session.
Fixed-token artifacts are `fixed-tiled-ctx*.{log,csv}` and their dmesg
snapshots.

At ctx2048 the tiled path closes roughly 21.6 ms/token of the old ds4-to-llama
excess (99.50 -> 77.94 ms/token), leaving about 20.38 ms/token. It does not
close the entire cross-runtime gap, which is expected: this campaign targeted
only QSA.

## 10. Final production ACO

The production capture is in `aco-production/`.

| shader | Wave | SGPR | VGPR | LDS | scratch | spills | subgroups/SIMD | instructions | code |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|tiled compact consumer|32|108|80|16384 B|0|0|12|510|2788 B|
|selected K/V gather|32|108|16|0|0|0|16|84|384 B|
|rollback compact consumer|32|108|64|0|0|0|16|739|3780 B|

Tiled consumer counts are VMEM 30, VALU 250, SALU 64, VOPD 38, with nine VMEM
clauses and no WMMA instructions. The resource change is the intentional 16 KiB
LDS tile and VGPR80; there are no spills or scratch allocation. The output
arithmetic was not changed.

## 11. Stress, validity, and prefill regression

The long stress run generated 256 tokens at ctx2048 with the tiled path enabled:
rc=0, 12.89 steady tok/s, finite completion, and no allocation growth observed.

Prefill smoke ran ctx128 and ctx512 with `gen_tokens=0`, rc=0. The logs confirm
the existing causal batched prefill and ordered selector/attention paths remain
selected; the M=1 tiled marker is absent. No prefill source selector was changed.

Before/after dmesg snapshots exist for crossover, exact witness, full A/B,
trajectory, ACO, stress, prefill, and fixed-token runs. There was no GPUVM page
fault, ring timeout, amdgpu reset, VK_ERROR_DEVICE_LOST, or submission ENOMEM.
The broad full-A/B dmesg diff contains unrelated UFW/BTRFS/Xorg scheduler noise;
it is not a GPU fault attributed to this change.

## 12. Promotion decision

All promotion gates passed:

- exact microkernel and gathered K/V witness;
- identical 8/32-token trajectories;
- rc=0 and fault-free Vulkan execution;
- positive five-pair A/B at 128, 512, 2048, and 8192;
- >=10% whole-decode gain at ctx2048 and ctx8192;
- no meaningful short-context regression;
- no prefill regression;
- only session scratch/LDS changes, no persistent model-memory expansion.

Therefore the tiled compact consumer is **the normal M=1 production default**.
The previous compact/direct selector remains available only through the rollback
flag for diagnostics.

## 13. Updated differential ranking

This is a directional post-promotion ranking. The prior llama family numbers
were instrumented directional measurements, not apples-to-apples authority for
the selected compact contract.

| family | new ds4 ms/token | prior llama directional ms/token | estimated excess | interpretation |
|---|---:|---:|---:|---|
|QSA attention|~6.34|~1.25|~5.1|large residual, but contracts differ (selected compact vs dense FlashAttention)|
|routed IQ2_XS gate/up|~7.47|~4.98|~2.49|same-model directional quant family; complete-path parity remains clean target|
|routed IQ4_NL down|~8.42|~4.74|~3.68|same-model directional family; not selected before IQ2 parity|
|GDN|~21.9 total|~17–18 directional|~4–7|mixed projection/state contracts|
|HC attention+FFN|~11.5|~8–10 directional|~1.5–3.5|not the largest validated differential|
|other/logits|small|—|small|not priority|

The QSA residual is near the 5-ms boundary but the comparison is not a fair
same-contract proof for a second rewrite. The clean next cross-runtime target is
the routed IQ2 contract, where the same GGUF weights, K/N shape, and selected
expert multiplicity can be compared end-to-end.

## 14. Exactly one next recommendation

Run a **fair routed IQ2_XS kernel-parity campaign**: reconstruct the local
llama.cpp subgroup/LDS/WMMA execution and compare complete F32-activation-to-
output paths against ds4's IQ2 rows4 path. Do not add WMMA to QSA in this
campaign and do not reopen the tiled QSA threshold.

