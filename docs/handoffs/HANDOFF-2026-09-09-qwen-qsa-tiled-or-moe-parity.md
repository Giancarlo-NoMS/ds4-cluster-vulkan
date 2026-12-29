# Handoff — Qwen M=1 QSA tiled selected-KV ceiling

Date: 2026-09-09  
Scope: steady-state single-token decode on Radeon 780M / GFX1103. Prefill and
all existing production defaults remain frozen.

## Executive result

Stage A was executed. A benchmark-only tiled selected-KV consumer was built
over the existing exact compact-KV representation. It keeps one independent
Wave32 online-softmax state per query head, but makes one workgroup own one KV
head and all twelve query heads mapped to that KV head. Sixteen selected K/V
slots are staged once in LDS and consumed by the twelve waves.

The real-list ceiling is decisive. At 2051 selected rows the clean standalone
microbench measured:

```text
current compact consumer             2.171766 ms
tiled consumer                       0.464082 ms
gather + current compact             2.251197 ms
gather + tiled                       0.544234 ms
combined speedup                     4.952651x
```

The exact tiled output is bit-identical to the current compact consumer
(`max_abs=0`, `RMS=0`, no nonfinite values). The current compact-KV gather is
included in the production opportunity calculation. With twelve QSA layers,
the 2051-row result projects approximately:

```text
(2.251197 - 0.544234) ms/layer * 12 = 20.48 ms/token
```

This is well above the required 5 ms/token continuation gate and the 2%
whole-decode gate. Stage B (routed IQ2 parity) was therefore not started.
No production default was changed: the tiled path is still explicitly
diagnostic/opt-in pending a separate productionization campaign.

## 1. Differential authority and scope

The preceding fixed-token cross-runtime authority at context 2048 was:

| runtime | ms/token | tok/s |
|---|---:|---:|
| ds4 | 99.50 | 10.05 |
| llama.cpp | 57.56 | 17.37 |
| excess | 41.94 | — |

The largest directional ds4 leaf was selected QSA attention (~27 ms/token),
but llama.cpp's ~0.717 ms FlashAttention body is not an apples-to-apples
contract: llama consumes dense cache with a different execution engine while
ds4 consumes an ordered sparse selected list. This campaign therefore tested
one fair ds4 contract first: the same compact selected K/V buffers, selected
count, Q values, head mapping, and output shape, with only the consumer
execution architecture changed.

The diagnostic changes are gated by `DS4_QWEN_QSA_TILED_COMPACT=1` (and the
microbench-only path). The normal compact consumer remains the authority.

## 2. Current compact selected-KV contract

The QSA decode contract is 12 layers, 24 query heads, 2 KV heads,
`head_dim=256`, BF16 K/V, and one independent online `(m,l,O)` state per query
head. Twelve query heads map to each KV head:

```text
kv_head = query_head / 12
compact[slot][kv_head][d] = raw[selected[slot]][kv_head][d]
```

The gather is a byte-preserving reorder in exact selector order. It does not
requantize or materialize FP16/FP32. Each K or V row is 512 bytes. At 2051
selected rows, each compact K or V buffer is 4,200,448 bytes (4.01 MiB); the
reusable K+V pair is 8,400,896 bytes (8.01 MiB).

The compact consumer retains the production BF16-to-F32 conversion points,
selected traversal order, online max/sum/output update order, and output
rounding. It replaces selected-cell address reconstruction with contiguous
slot addressing.

## 3. llama.cpp FlashAttention geometry inspected locally

The local source is:

```text
/home/terminator/llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_cm1.comp
/home/terminator/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp
```

For this Qwen decode shape, the cooperative-matrix-1 tuning selects:

| item | llama.cpp path |
|---|---|
| wave/subgroup | Wave64 |
| workgroup | 256 threads, 4 subgroups |
| matrix tile | `MatBr=16`, `MatBc=16` |
| block shape | 16 rows × 64 K/V columns |
| row split | 4 |
| K/V handling | LDS staging or aligned direct loads, depending on path |
| arithmetic | blockwise softmax plus cooperative QK and PV products |
| matrix ISA | `v_wmma_f32_16x16x16_f16` is present |
| ACO LDS | 18,432 B |
| ACO registers | 108 SGPR / 80 VGPR |
| ACO occupancy | 12 subgroups/SIMD |

The llama shader stages Q/K/V or loads aligned tiles, computes QK in matrix
tiles, performs blockwise max/sum updates, then computes the weighted V product
with a second cooperative matrix multiply. This geometry relies on dense
contiguous cache rows and is not itself a fair selected-list benchmark. Its
relevant lesson is execution-engine reuse across query rows and tiled LDS/
matrix work, not a directly transferable timing target.

## 4. Fair selected-KV tiled architecture

The candidate shader is
`vulkan/shaders/vk_qwen_attention_indexed_tiled_compact.comp`.

It dispatches two workgroups, one for each KV head. Each workgroup has 384
threads (12 Wave32s); wave `w` owns query head
`kv_head*12+w`. For each 16-slot tile:

1. all 384 lanes load the compact K and V rows once into LDS;
2. a barrier makes the tile visible to every mapped query-head wave;
3. each wave traverses the selected slots in the original order;
4. each wave independently updates its own online `(m,l,O)` state;
5. the final F32 output is written at the original query-head offset.

This is deliberately not GQA2: no two heads share a softmax state, and no
query-head arithmetic is combined. It is also not a dense-cache substitute;
it reads exactly `n_selected` compact slots. The candidate is tiled/LDS/GQA
reuse-first. No WMMA instruction was emitted because the candidate preserves
the proven serial online-softmax association; forcing a matrix operation into
that state update would change the tested arithmetic without being required
to answer the ceiling question.

## 5. LDS and resource derivation

For `TILE_SLOTS=16`, `head_dim=256`, and packed BF16 words:

```text
words per row        = 256 / 2 = 128
K tile               = 16 * 128 * 4 = 8192 B
V tile               = 16 * 128 * 4 = 8192 B
total LDS            = 16384 B
```

The 12 waves reuse that tile; weight/cache bytes are not falsely counted as
reused across different selected rows. The reuse is specifically the same
compact K/V tile consumed by the twelve query heads mapped to one KV head.

## 6. Real selected-list microbench

The harness used the captured production selector lists in
`docs/handoffs/artifacts/qwen-decode-qsa-kv-20260909/selected-real.txt`, with
five warmups and 51 clean samples per case. The 2051 case has raw `max_id=8192`
and therefore a larger raw benchmark allocation; compact bytes and the active
selected count remain exactly 2051 rows.

| selected | direct indexed p50 | compact p50 | tiled p50 | gather+tiled p50 | tiled vs compact | gather+tiled vs direct |
|---:|---:|---:|---:|---:|---:|---:|
| 129 | 0.170324 | 0.137662 | 0.030778 | 0.036149 | 5.534x | 4.712x |
| 513 | 0.672438 | 0.543994 | 0.117664 | 0.137060 | 5.715x | 4.906x |
| 2049 | 2.701252 | 2.168480 | 0.463561 | 0.545076 | 5.827x | 4.956x |
| 2051 | 2.695401 | 2.171766 | 0.464082 | 0.544234 | 5.808x | 4.953x |

The comparison includes a separate gather-only dispatch and, for the combined
number, adds gather time to the tiled consumer. The current production
compact path at the same counts is gather plus compact, not the raw direct
indexed path. At 2051, gather+compact is 2.251197 ms versus 0.544234 ms for
gather+tiled.

## 7. Numerical and causal witness

All four real selected counts reported `max_abs=0`, `RMS=0`, and zero
nonfinite values for both compact and tiled output comparisons. The selected
order and count are unchanged.

The integrated diagnostic was exercised at context 2048 with the real QSA
graph. Control and tiled traces matched selected lists and QSA layer witnesses
(layers 3 and 7):

```text
layer 3: qsa_sum=93.1689, block_sum=-5.88413
layer 7: qsa_sum=86.7843, block_sum=1.40687
```

Both normal and diagnostic runs completed with `rc=0`; the deterministic
continuation was identical (`iche a fronte l'una dell'altra` in the short
witness). These are correctness witnesses, not a production A/B claim.

## 8. Final RADV/ACO authority

Capture directory:
`docs/handoffs/artifacts/qwen-qsa-tiled-or-moe-parity-20260910/aco-tiled/`.

| shader | Wave | SGPR | VGPR | LDS | scratch | spills | subgroups/SIMD | instr | VMEM | VALU | SALU | VOPD | code |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| current compact consumer | 32 | 108 | 64 | 0 | 0 | 0 | 16 | 739 | 32 | 343 | 133 | 14 | 3780 B |
| tiled compact consumer | 32 | 108 | 80 | 16384 | 0 | 0 | 12 | 510 | 30 | 250 | 64 | 38 | 2788 B |
| selected-K/V gather | 32 | 108 | 16 | 0 | 0 | 0 | 16 | 84 | 4 | 19 | 37 | 0 | 384 B |

The tiled candidate spends 16 KiB LDS and 16 additional VGPRs and reduces
resident subgroups from 16 to 12, but has no scratch, spills, or device fault.
Its ACO contains no WMMA; this is an LDS/GQA sharing ceiling. The current
compact shader has no LDS and retains the occupancy-friendly 108/64 profile.

## 9. Full-model support profile and projected opportunity

The low-perturbation context-2048 control profile measured approximately
`26.05 ms` for twelve compact consumers plus `0.91 ms` for twelve gathers
(~26.96 ms QSA attention stage). The corresponding diagnostic profile measured
`5.81 ms` for twelve tiled consumers plus `1.06 ms` for gathers (~6.87 ms).
Repeated profile runs were ~6.5–6.9 ms for the candidate because timestamped
full-model runs have normal variation; the clean standalone microbench is the
performance authority.

Using the clean 2051 numbers, the projected whole-token saving is ~20.48
ms/token. Against the fixed-token ds4 authority of ~99.50 ms/token at context
2048, that is ~20.6% lower device-time budget before any additional graph or
round effects. It comfortably exceeds the campaign requirement of at least
5 ms/token and the >=2% whole-decode opportunity gate.

## 10. Stage-A decision

**GO for a separate productionization campaign.** Stage A clears both hard
gates:

- combined long-context speedup: ~4.95x at 2051;
- projected twelve-layer saving: ~20.48 ms/token;
- exact standalone outputs and matching graph witnesses;
- no new kernel-log fault/reset/device-lost/ENOMEM delta;
- no persistent model expansion or GGUF change.

Stage B routed IQ2 parity was not run, as required by the ordered gate. The
tiled shader remains diagnostic/opt-in and is not claimed as the current
production default.

## 11. Validity and artifacts

`make tests/test_qwen_vk_microbench -j2` completed with `rc=0`. All authority
diagnostics used the Vulkan GPU path and completed with `rc=0`. Before/after
`dmesg` diffs for the clean microbench and model diagnostics contain no new
GPUVM fault, ring timeout, reset, `VK_ERROR_DEVICE_LOST`, or submission
`ENOMEM`; pre-existing unrelated kernel-log lines were not attributed to
these runs.

Primary artifacts:

```text
docs/handoffs/artifacts/qwen-qsa-tiled-or-moe-parity-20260910/
  qsa-tiled-microbench-clean.stdout
  qsa-tiled-microbench-clean.stderr
  ds4-control-profile-ctx2048.log
  ds4-tiled-ctx2048.log
  ds4-control-trace-ctx2048.log
  ds4-tiled-trace-ctx2048.log
  aco-tiled/
```

## Exactly one next recommendation

Run a separate **production selected-KV tiled/WMMA attention implementation**
campaign. Start from this 12Q/2KV LDS candidate, then define the production
numerical policy, validate all short/long selected-count thresholds and
8/32-token trajectories, run N=128/N=512 prefill regressions, and only then
perform a default-promotion A/B. Keep the current compact online consumer as
the rollback path.
