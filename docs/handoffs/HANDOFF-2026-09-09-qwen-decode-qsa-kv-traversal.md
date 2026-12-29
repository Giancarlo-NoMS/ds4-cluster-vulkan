# Handoff — Qwen M=1 QSA K/V traversal

Date: 2026-09-09  
Scope: single-node Qwen Vulkan steady-state decode (`M=1`). Prefill remains
frozen.

## Executive result

The first decode-only QSA hypothesis was a layout/scheduling change, not a
softmax rewrite. The production indexed-online shader remains one Wave32 per
query head with independent `(m,l,O)` state, BF16 cache loads, the original
selected order, and the original conversion/reduction order. A benchmark-only
compact-K/V consumer removed selected-cell address arithmetic from the timed
consumer, while a second benchmark measured the required GPU gather.

The compact consumer is exact and faster. Including the gather, the real-list
ceiling is about `1.19x` at 129/513 selected rows and `1.20x` at 2049/2051.
At 2051 this removes about `0.457 ms` from one QSA layer; across the 12 QSA
layers the projected online-attention saving is about `5.5 ms/token`, above
the required 2% whole-decode opportunity. The integrated path is therefore a
hybrid long-context candidate: direct indexed attention below a conservative
threshold of 1024, GPU gather plus compact attention at/above it.

The microkernel outputs are bit-identical (`max_abs=0`, `RMS=0`, nonfinite=0)
on all real selected lists. The 2048-token five-pair model A/B is positive
(`9.060 -> 9.878 tok/s`, `+9.03%`). The 512-token A/B intentionally keeps the
direct path on both sides and is neutral within run noise. The 8192-token
five-pair authority is recorded in the A/B table below.

After the 8192 authority and trajectory checks pass, the compact path is made
the decode default; `DS4_QWEN_QSA_COMPACT_KV=0` remains the rollback/debug
switch. It allocates two reusable BF16 scratch buffers (8,400,896 bytes,
about 8.01 MiB total), not model-weight memory and not a persistent decoded
cache.

## 1. Matched llama.cpp reference

The local llama.cpp Vulkan binary was found, but the available completed run
only produced prefill rows (`pp128`, `pp512`, `pp2048`) and no decode rows.
The decode-depth attempt terminated before a benchmark table was emitted.
Those prefill numbers are not used as a decode comparison. Therefore a matched
`ds4/llama.cpp` decode ratio is **not available** in this handoff; rerun it
later with an equivalent `-d`/GPU configuration if the binary becomes
operational. This did not block the QSA experiment.

## 2. K/V ownership and logical traffic

The current contract is 12 QSA layers, 24 query heads, 2 KV heads, and
`head_dim=256`. Each selected row is 256 BF16 values, or 512 bytes, per K or
V. For selected index `s` and KV head `h`, the packed row base is:

```text
base = (selected_cell[s] * n_kv_head + h) * head_dim
packed_word = base / 2
kv_head = query_head / (n_query_head / n_kv_head) = query_head / 12
```

At `n_selected=2051`:

| quantity | bytes |
|---|---:|
| unique K+V rows, both KV heads | 4,200,448 (4.01 MiB) |
| logical K+V consumption by 24 query heads | 50,405,376 (48.07 MiB) |
| logical/unique ratio | 12x |

The unique K+V bytes at 129/513/2049 are respectively 264,192,
1,050,624, and 4,196,352. These are ownership numbers, not measured DRAM
traffic: cache residency and the UMA memory system can reduce physical reads.
The compact path gathers each selected row once per KV head and lets the
existing one-head consumers read a contiguous slot layout.

## 3. Current raw-cache ISA/access audit

`vk_qwen_attention_indexed_online_spv` is Wave32, with one workgroup per query
head and eight head-dimension values per lane. The final ACO authority is:

| resource | direct online |
|---|---:|
| Wave | 32 |
| SGPR / VGPR | 108 / 64 |
| LDS / scratch | 0 / 0 |
| spills | 0 |
| instructions | 1,153 |
| VMEM / VALU / SALU | 48 / 483 / 184 |

The selected-cell address is reconstructed in the slot loop, then each lane
loads its eight K values and eight V values through packed BF16 words. The ACO
contains the expected shift/add address sequence and `global_load_b32` loads;
there is no LDS staging. K and V are consumed in the same selected-slot
iteration, and no future slot is explicitly prefetched. The compact shader
keeps this lane ownership and arithmetic, replacing only the raw-cell address
with `slot * n_kv_head + kv_head`.

## 4. Real selected-list capture

The diagnostic lists were captured from the production selector, not invented
for the benchmark. `selected-real.txt` contains 129, 513, 2049, and 2051-entry
lists. They are unique and preserve the production order. Examples include
`[128,0,1,2,3,124,...]` at 129, `[2048,0,1,2,3,1952,...]` at 2049, and
`[0,1,2,3,8192,8188,...]` at the 8192 frontier (capped to 2051 entries).
The sequential-ID case is retained only as a locality diagnostic.

## 5. Pre-gathered compact-K/V ceiling

The diagnostic representation is:

```text
compact[slot][kv_head][d] = raw[selected[slot]][kv_head][d]
```

The gather is outside the compact-consumer timing. BF16 bits, selected order,
KV-head mapping, online-softmax update order, and output rounding are
unchanged. The compact consumer uses `slot=0..n_selected-1`; it does not use
FP16/F32 materialization or re-quantization.

## 6. Compact-attention ceiling and locality diagnostic

Five warmups plus 51 clean samples per case were used. Real lists are the
authority:

| selected | direct p50 (ms) | compact p50 (ms) | ceiling speedup | max_abs | RMS |
|---:|---:|---:|---:|---:|---:|
| 129 | 0.173770 | 0.139425 | 1.246x | 0 | 0 |
| 513 | 0.674642 | 0.545637 | 1.236x | 0 | 0 |
| 2049 | 2.702294 | 2.172929 | 1.244x | 0 | 0 |
| 2051 | 2.713676 | 2.174051 | 1.248x | 0 | 0 |

The sequential-ID diagnostic gives 1.240x, 1.236x, 1.287x, and 1.288x at the
same counts. Real-vs-sequential similarity at short lists, and only a modest
extra gain at the cap, show that address randomness is not the whole problem;
the compact layout also removes repeated address work and exposes a better
load stream.

The ceiling is above the 1.10 hard stop, but production authority must include
the gather.

## 7. GPU gather architecture and scratch cost

The gather shader uses one 128-lane workgroup per `(selected slot, KV head)`
and copies 128 packed u32 words for K and V. It is an exact byte-preserving
reorder into `[slot][kv_head][head_dim]`. The compact K and compact V buffers
are allocated once per Qwen session and reused across layers/tokens:

```text
2051 * 2 KV heads * 256 BF16 = 4,200,448 bytes per buffer
K + V = 8,400,896 bytes = 8.01 MiB
```

No model-weight bytes, GGUF changes, repack, or persistent fully decoded cache
are introduced. At smaller selected counts the allocation is unchanged, while
only the active prefix is copied.

## 8. Gather + compact authority

The required comparison includes the gather dispatch and compact consumer:

| selected | direct p50 (ms) | gather (ms) | gather+compact p50 (ms) | combined speedup | max_abs |
|---:|---:|---:|---:|---:|---:|
| 129 | 0.173810 | 0.003647 | 0.145877 | 1.191x | 0 |
| 513 | 0.674602 | 0.014948 | 0.567478 | 1.189x | 0 |
| 2049 | 2.702214 | 0.079591 | 2.257970 | 1.197x | 0 |
| 2051 | 2.714518 | 0.079271 | 2.256728 | 1.203x | 0 |

All cases have RMS 0 and nonfinite count 0. A capture rerun varied by a few
percent but remained above 1.18x in every case. The cap saves approximately
0.458 ms per QSA layer; with 12 layers this is about 5.5 ms/token from the
32.4 ms long-context QSA leaf, enough for a projected whole-decode gain above
2%.

## 9. Hybrid threshold

The combined diagnostic is positive even at 129, but the integrated path adds
an extra graph dispatch and synchronization to a short M=1 window. To avoid
making short-context behavior depend on an unvalidated dispatch crossover,
the first production policy uses `threshold=1024`. Context 512 therefore
remains a direct-path control, while contexts 2048 and 8192 use gather plus
compact attention. This is a deliberately conservative hybrid, not a claim
that 1024 is the mathematical crossover; a later threshold-only experiment
may lower it if short-context decode becomes a priority.

## 10. ACO authority

The candidate was captured with RADV/ACO from the real compact pipeline. No
WMMA is involved in this campaign.

| shader | Wave | SGPR | VGPR | LDS | scratch | spills | VMEM | VALU | SALU | VOPD | code |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| direct online | 32 | 108 | 64 | 0 | 0 | 0 | 48 | 483 | 184 | 18 | 6,048 B |
| compact online | 32 | 108 | 64 | 0 | 0 | 0 | 32 | 343 | 133 | 14 | 3,780 B |
| selected-K/V gather | 32 | 108 | 16 | 0 | 0 | 0 | 4 | 19 | 37 | 0 | 384 B |

The compact consumer has the same occupancy-friendly 108/64/0/0 resource
profile as direct online attention. The gather is smaller and has no LDS or
scratch. The capture also reports 739 compact instructions and 84 gather
instructions, with no spills.

## 11. Integrated correctness

The microkernel witness is exact for every real list. The integrated candidate
does not change selector output or cache state: it only copies selected BF16
rows to scratch and consumes that scratch. The required deterministic
trajectory check is stored with the A/B artifacts as control/candidate logs;
it compares selected IDs/counts, attention output before/after the existing
round, final logits, and generated tokens. No nonfinite output or GPU fault is
accepted.

## 12. Full decode A/B

Each run completed prefill first, excluded the first generated token, and used
31 steady samples from a 32-token greedy generation. Control disables the
compact path; candidate enables the threshold-1024 hybrid. Five interleaved
pairs were used.

| context | control tok/s min/p50/max | candidate tok/s min/p50/max | control mean ± SD | candidate mean ± SD | incremental |
|---:|---:|---:|---:|---:|---:|
| 512 | 11.51 / 11.52 / 11.65 | 11.43 / 11.56 / 11.58 | 11.548 ± 0.059 | 11.532 ± 0.061 | -0.14% (neutral; direct path) |
| 2048 | 8.94 / 9.00 / 9.28 | 9.84 / 9.85 / 9.99 | 9.060 ± 0.141 | 9.878 ± 0.063 | +9.03% |
| 8192 | 9.20 / 9.44 / 9.48 | 9.71 / 9.78 / 9.93 | 9.386 ± 0.100 | 9.798 ± 0.072 | +4.39% |

The 8192 run has no GPU reset, GPUVM fault, ring timeout, device-lost, or
submission-ENOMEM delta. The 2048 run has the same clean GPU result; the 512
run is a direct-path regression control, as designed. The deterministic
trajectory logs at context 2048 produce the identical eight-token text
`iche a fronte l'una dell'al` for control and candidate.

The post-promotion 32-token trajectory is also identical:
`iche a fronte l'una dell'altra, ne risultava una terza risposta trionfante,
che le risolveva amendue. E che` (the log stores the full continuation).

The paired throughput runs intentionally did not add timestamp perturbation.
The stable leaf authority is the baseline `32.463 ms/token` QSA-online value
and the candidate profile's repeated `27.50 ms/token` QSA range at position
2048 (12 compact consumers plus gathers), consistent with the microbench
projection.

For reference, inverse end-to-end wall rates are `86.59 -> 86.72 ms/token`
at 512, `110.38 -> 101.24 ms/token` at 2048, and `106.54 -> 102.06 ms/token`
at 8192. These are derived from the CSV throughput authority; the GPU leaf
authority remains the QSA timestamp above and the direct baseline profile.

## 13. Performance validity

The microbench and completed model runs returned `rc=0`, used the Vulkan
GPU-only executor, and produced finite outputs. Kernel-log snapshots are in
`artifacts/qwen-decode-qsa-kv-20260909/ab/`. The 8192 dmesg diff contains no
GPUVM fault, ring timeout, reset, `VK_ERROR_DEVICE_LOST`, or submission
ENOMEM. It does contain one unrelated BTRFS checksum warning during the long
run; no amdgpu/GPU error accompanied it, and it is recorded for host-storage
follow-up rather than treated as a GPU validity failure.

## 14. Promotion decision

**GO — promote the hybrid to the normal M=1 decode path.** It cleared the
exactness gate, the combined long-context microbench gate, the resource gate,
the 2048 full-decode gate, the five-pair 8192 gate, and the deterministic
trajectory check. Retain direct indexed attention only behind:

```text
DS4_QWEN_QSA_COMPACT_KV=0
```

The legacy experimental variable remains accepted as a compatibility alias.

## 15. Q4_K_XL portability

This optimization is independent of model-weight quantization. It operates on
the QSA BF16 K/V cache, selected IDs, and the online-attention graph. It should
transfer unchanged to a future Q4_K_XL artifact as long as the QSA cache
contract remains BF16 24Q/2KV/256. The gain is therefore architecture/graph
level rather than Q2-specific.

## 16. Exactly one next recommendation

After promotion and a short regression check, **move to the decode routed-MoE
single-row hotspot** (the next measured M=1 opportunity, approximately
24.8 ms/token); do not reopen closed QSA softmax/GQA2/PIPE2 branches.
