# HANDOFF-2026-09-08 — Qwen routed IQ4_NL producer architecture

Date: 2026-09-08  
Device: AMD Radeon 780M / RADV GFX1103, Wave32  
Scope: single-node Qwen Vulkan prefill

## 1. Decision

The producer-store audit did not find a safe, material store-only win. The
`partials` store is not consumed by the normal single-node rowlist reduction,
but is consumed by TP-EP and retained/required by the legacy selected path. A
benchmark-only no-`partials` variant was essentially identical to production.

The predecoded INT8-WMMA ceiling was strongly positive, so the transient
IQ4_NL decode-to-INT8 plus INT8-WMMA producer was implemented and validated.
It is now the normal Qwen prefill path for the exact routed-down contract:

```text
default:  IQ4_NL transient INT8-WMMA for M_e >= 16,
          existing grouped IQ4 dot4 for M_e < 16
rollback: DS4_QWEN_MOE_IQ4_TRANSIENT_WMMA=0
threshold A/B: DS4_QWEN_MOE_IQ4_TRANSIENT_WMMA_THRESHOLD=16..64
```

The promotion is same-format and transient: the GGUF bytes, quantization,
decode path, persistent model representation, and decode/M=1 path are
unchanged. The old grouped producer remains available as an explicit rollback
and diagnostic path.

The fixed production stack in every authority comparison was:

- GDN `ssm_out` Q6_K x Q8_K INT8-WMMA;
- aligned QSA batching;
- IQ3_XXS rows4;
- IQ2_XS decode-reuse, threshold 16, tile 32;
- current IQ4_NL grouped down for control, transient IQ4 WMMA hybrid for
  candidate;
- all other stages unchanged.

The candidate is a real win. The low-perturbation N=128 GPU profile moved
`5711.497 -> 5413.192 ms` (`-5.2229%`), with IQ4 down moving
`806.355 -> 508.471 ms` (`-36.9420%`). Five-pair end-to-end throughput was
`21.238 -> 22.366 tok/s` (`+5.3112%`) at N=128 and
`20.554 -> 21.562 tok/s` (`+4.9042%`) at the exact four-batch N=512 workload.
Both model comparisons were exact at the logits checked.

## 2. Validity and authority rules

All authority processes completed with `rc=0`, completed the requested
workload, used Vulkan, and produced finite output. The authority logs contain
no CPU-fallback, `VK_ERROR_DEVICE_LOST`, GPUVM-fault, ring-timeout, submission
`ENOMEM`, or newly introduced amdgpu-reset lines in the before/after dmesg
diffs. Historical reset lines present in both snapshots were not attributed to
these runs. The exact N=512 correctness window also contains an unrelated BTRFS
checksum warning after the run; it is a host filesystem warning, not a GPU
fault, and is recorded rather than hidden.

Relevant evidence is under
[`artifacts/qwen-moe-iq4-wmma-20260908/`](artifacts/qwen-moe-iq4-wmma-20260908/):

- [`profile/control-n128-gpu.log`](artifacts/qwen-moe-iq4-wmma-20260908/profile/control-n128-gpu.log)
- [`profile/candidate-n128-gpu.log`](artifacts/qwen-moe-iq4-wmma-20260908/profile/candidate-n128-gpu.log)
- [`ab/n128b-1-control.log`](artifacts/qwen-moe-iq4-wmma-20260908/ab/n128b-1-control.log)
- [`ab/n512p-1-candidate.log`](artifacts/qwen-moe-iq4-wmma-20260908/ab/n512p-1-candidate.log)
- [`ab/n512proper-correctness-control.log`](artifacts/qwen-moe-iq4-wmma-20260908/ab/n512proper-correctness-control.log)
- [`ab/n512proper-correctness-candidate.log`](artifacts/qwen-moe-iq4-wmma-20260908/ab/n512proper-correctness-candidate.log)
- [`microbench/predecoded-wmma.log`](artifacts/qwen-moe-iq4-wmma-20260908/microbench/predecoded-wmma.log)
- [`microbench/transient-direct.log`](artifacts/qwen-moe-iq4-wmma-20260908/microbench/transient-direct.log)
- [`microbench/rowlist.log`](artifacts/qwen-moe-iq4-wmma-20260908/microbench/rowlist.log)
- [`microbench/store-audit.log`](artifacts/qwen-moe-iq4-wmma-20260908/microbench/store-audit.log)

## 3. Producer buffer and consumer audit

The grouped and transient producers use the same ABI and write the same two
intermediate layouts:

| buffer | layout | writer | normal single-node consumer | TP-EP / legacy consumer | decision |
|---|---|---|---|---|---|
| `down_slots` (`g_qwen_moe_rl_down_slots`) | `f32[entry][out_dim]`, entry-major | grouped or transient down producer | `ds4_vk_qwen_moe_down_rowlist` reduction mode 1 reads it, applies routing weights, and writes token-major output | also the rowlist reduction source | required |
| `partials` (`batch_moe_partials_gpu` / caller tensor) | `f32[token][slot][out_dim]`, token-major | both producers currently write it | not read by the ordinary local rowlist reduction | `qwen_vulkan_moe_tp_exchange_batch` exchanges it through the TP-EP big gate; legacy selected paths and parity harnesses consume it | retain in the general path |
| final routed output | `f32[token][out_dim]` | reduction | next model stage | TP-EP merge target | required |

The normal single-node path therefore has a compatibility/diagnostic
`partials` write that is not locally consumed, but it cannot be deleted from
the generic producer without changing TP-EP semantics and the legacy path.
The transient producer intentionally preserves both layouts.

At physical M=128, top-10 routing, the store sizes per routed layer are:

```text
down_slots: 1280 * 2560 * 4 = 13,107,200 bytes
partials:   1280 * 2560 * 4 = 13,107,200 bytes
```

## 4. Store-only upper-bound probes

The benchmark-only harness (`DS4_QWEN_IQ4_STORE_AUDIT_BENCH_ONLY=1`) used the
real `K=640,N=2560` contract, five warmups, and 51 GPU samples per M. The
no-`partials` shader preserved the full `down_slots` output and was compared
bit-for-bit. The minimum-store shader writes only a checksum and is not a
semantic/model path.

| M | normal p50 (ms) | no `partials` p50 (ms) | no-store speedup | minimum-store p50 (ms) | invalid upper-bound speedup | no-store parity |
|---:|---:|---:|---:|---:|---:|---|
| 16 | 0.238573 | 0.238333 | 1.0010x | 0.237090 | 1.0063x | exact |
| 32 | 0.462479 | 0.461918 | 1.0012x | 0.459593 | 1.0063x | exact |
| 64 | 0.919106 | 0.918906 | 1.0002x | 0.914257 | 1.0053x | exact |
| 128 | 1.838213 | 1.838092 | 1.0001x | 1.828675 | 1.0052x | exact |

The no-`partials` result is below measurement significance for the whole
producer. Even the semantically invalid minimum-store upper bound is only
about 0.52% of this isolated producer, roughly 0.07% of the total GPU sum.
It does not meet the 0.5% whole-GPU store-candidate gate. No store-only change
was promoted and the WMMA A/B does not combine with a store optimization.

## 5. Exact IQ4_NL x Q8_0 arithmetic contract

The routed down shape is `[M_e,640] x [640,2560]`, with IQ4_NL weights,
Q8_0 activations, and F32 output. Each IQ4_NL K=32 block is 18 bytes:

```text
uint16 d;       // original FP16 weight scale
uint8  qs[16];  // two 4-bit indexes per byte
```

The exact codebook used by production is:

```text
{-127, -104, -83, -65, -49, -35, -22, -10,
     1,   13,  25,  38,  53,  69,  89, 113}
```

Each Q8_0 activation K=32 block is 34 bytes (`uint16 d` plus 32 signed
int8 `qs`). For one K=32 block:

```text
dot_b = sum(j=0..31, int32(codebook[q4[j]]) * int32(q8[j]))
block_term = f32(f16(weight_d)) *
             f32(f16(activation_d)) *
             f32(dot_b)
```

Blocks are accumulated in ascending K-block order. There is no Q5-style
minimum/affine correction and no per-subgroup scale. The transient path keeps
one scale product for the complete K=32 block, not one scale per K=16 WMMA
half. It does not requantize, materialize FP16 weights, or alter the GGUF
representation.

## 6. Predecoded INT8-WMMA ceiling

The first matrix-engine question was isolated from transient decode. The
benchmark-only representation decodes every IQ4 codebook index outside the
timed dispatch into signed int8 values and retains the original FP16 block
scales. The timed kernel then performs two 16x16x16 INT8 WMMA operations per
K=32 block, adds their INT32 results, applies the one block scale product, and
accumulates F32 in the production order.

This representation is diagnostic only:

| quantity | value |
|---|---:|
| original IQ4 bytes (`N=2560`, 20 blocks/row) | 921,600 B |
| decoded int8 values plus FP16 scales | 1,740,800 B |
| temporary expansion | 1.889x |
| host preparation (outside GPU timing) | about 1.724 ms |
| persistent model/cache bytes | 0 |

Five warmups and 51 clean GPU samples were used. All candidate outputs were
exact (`max_abs=0`, `RMS=0`, `nonfinite=0`):

| M_e | compressed production p50 (ms) | predecoded INT8-WMMA p50 (ms) | speedup |
|---:|---:|---:|---:|
| 8 | 0.124677 | 0.053261 | 2.3409x |
| 16 | 0.234285 | 0.053502 | 4.3790x |
| 32 | 0.462158 | 0.069452 | 6.6544x |
| 64 | 0.918746 | 0.132652 | 6.9260x |
| 128 | 1.835848 | 0.255245 | 7.1925x |

This is far above the `1.20x` ceiling gate at every useful M and justified the
transient decode-plus-WMMA implementation. It is not itself a production
representation.

## 7. Predecoded-WMMA final ACO authority

The final RADV/ACO capture is in
[`isa/predecoded/`](artifacts/qwen-moe-iq4-wmma-20260908/isa/predecoded/).
The assembly contains real `v_wmma_i32_16x16x16_iu8` instructions. The
`iu8` form is the emitted instruction encoding; signed int8 operands are
represented by the instruction's negate modifiers, preserving the signed
contract.

| resource | predecoded INT8-WMMA |
|---|---:|
| Wave | Wave32 |
| SGPR / VGPR | 108 / 64 |
| LDS | 2,048 B |
| scratch / spills | 0 / 0 |
| subgroups per SIMD | 16 |
| code size | 5,632 B |
| instructions | 1,030 |
| VMEM / VALU / SALU / VOPD | 88 / 379 / 240 / 4 |

## 8. Transient IQ4 -> INT8 -> WMMA architecture

The real candidate is `vk_qwen_int8_wmma_iq4_transient_rowlist.comp`:

```text
compressed IQ4_NL global weights
        -> one 16-column x K=32 tile
        -> exact codebook decode into 512 B LDS int8 tile
        -> indirect Q8_0 activation tile for up to 16 routed rows
        -> WMMA K=16 half 0 + WMMA K=16 half 1
        -> INT32 full-K32 dot
        -> one FP16 weight scale * one FP16 activation scale
        -> ascending FP32 accumulation
        -> existing down_slots and partials layouts
```

The primary geometry is `M_TILE=16`, `N_TILE=16`, `K_TILE=32`. A workgroup
owns `(expert, output tile, M tile)`: x selects the 16 output columns, y the
expert, and z the 16 indirect row positions. The decoded weight tile and the
activation tile are transient LDS data; no full decoded expert is retained.
The final candidate uses 2,048 B LDS, including the decoded tile and staging,
and has no spill.

The dispatch uses private high-bit filters in the existing grouped ABI:

```text
0x80000000 | threshold: transient WMMA only for M_e >= threshold
0x40000000 | threshold: grouped dot4 only for M_e < threshold
```

The default threshold is 16. Experts below 16 remain on grouped dot4. A
non-multiple-of-16 large expert is processed by a masked final WMMA tile;
invalid rows are zero-filled and no invalid output is written. Decode/M=1
never enters this prefill-only branch.

The direct exact-shape transient diagnostic (one dense expert, no rowlist
indirection) measured:

| M_e | production p50 (ms) | transient WMMA p50 (ms) | speedup | max_abs / RMS |
|---:|---:|---:|---:|---|
| 8 | 0.126200 | 0.113816 | 1.1088x | 0 / 0 |
| 16 | 0.238734 | 0.115459 | 2.0677x | 0 / 0 |
| 32 | 0.462399 | 0.153492 | 3.0125x | 0 / 0 |
| 64 | 0.919026 | 0.260214 | 3.5318x | 0 / 0 |
| 128 | 1.836289 | 0.471095 | 3.8979x | 0 / 0 |

The exact rowlist producer comparison, including indirect selected rows and
both output stores, measured:

| M_e | grouped p50 (ms) | rowlist WMMA p50 (ms) | speedup | max_abs / RMS |
|---:|---:|---:|---:|---|
| 16 | 0.237692 | 0.125959 | 1.8871x | 0 / 0 |
| 32 | 0.460635 | 0.170123 | 2.7077x | 0 / 0 |
| 64 | 0.915139 | 0.289350 | 3.1627x | 0 / 0 |
| 128 | 1.828875 | 0.524717 | 3.4855x | 0 / 0 |

The second capture was consistent (`M16=1.8901x`, `M32=2.7118x`,
`M64=3.1656x`, `M128=3.4804x`). Thus the candidate clears the hard `>1.10x`
gate at the selected crossover and is strongly positive at the useful real
sizes. The M=8 point is intentionally left on grouped dot4.

## 9. Transient rowlist final ACO/resources

The integrated rowlist capture is in
[`isa/rowlist/`](artifacts/qwen-moe-iq4-wmma-20260908/isa/rowlist/). The
candidate assembly contains two real
`v_wmma_i32_16x16x16_iu8` instructions per K=32 block. The grouped comparator
has no WMMA.

| resource | grouped comparator | transient rowlist candidate |
|---|---:|---:|
| Wave | Wave32 | Wave32 |
| SGPR / VGPR | 108 / 64 | 108 / 48 |
| LDS | 1,024 B | 2,048 B |
| scratch / spills | 0 / 0 | 0 / 0 |
| subgroups per SIMD | 16 | 16 |
| code size | 1,896 B | 14,468 B |
| instructions | 371 | 2,489 |
| VMEM / SMEM | 15 / 10 | 149 / 47 |
| VALU / SALU / VOPD | 117 / 106 / 3 | 1,051 / 417 / 5 |

The larger candidate code and instruction count do not collapse occupancy:
both captures retain 16 subgroups/SIMD, no scratch, and no spills. The measured
GPU timestamps, not the source or SPIR-V cooperative-matrix intent, are the
authority.

## 10. Real M_e coverage and Amdahl estimate

The exact N=512 prompt was verified to tokenize to 512 and executes four full
physical M=128 batches. Selected-ID analysis (not included in timed authority
streams) reported:

| physical batch | routed rows | IQ2 rows | experts M_e >= 16 | rows M_e >= 16 | coverage | max M_e | mean nonzero M_e |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 61,440 | 60,160 | 1,102 | 46,782 | 76.143% | 128 | 13.380 |
| 2 | 61,440 | 60,160 | 1,142 | 46,538 | 75.745% | 128 | 12.973 |
| 3 | 61,440 | 60,160 | 1,125 | 45,646 | 74.294% | 128 | 12.244 |
| 4 | 61,440 | 60,160 | 1,135 | 44,629 | 72.638% | 128 | 11.181 |

Coverage falls as context advances but remains substantial in all four
batches. It is measured row coverage, not an expert-count proxy. The exact
integrated N=128 profile gives the corresponding stage-level authority:

| range | control grouped (ms) | candidate hybrid (ms) | delta |
|---|---:|---:|---:|
| total coarse GPU | 5,711.497 | 5,413.192 | -5.2229% |
| routed MoE total | 2,232.221 | 2,301.004 | +3.0808% |
| IQ4 down outer | 806.355 | 508.471 | -36.9420% |
| IQ4 down matmul | 798.907 | 501.121 | -37.2742% |
| IQ4 weighted reduction | 7.441 | 7.343 | -1.32% |
| IQ2 gate/up | 534.670 | 534.615 | control |
| IQ3 gate/up | 33.759 | 33.749 | control |
| QSA total | 760.421 | 760.021 | control |
| GDN ssm_out | 747.074 | 747.658 | control |

The routed-MoE outer range is noisier because the additional split producer
dispatches and surrounding scheduling move other work; the selected IQ4
producer and total GPU ranges are the authority for this target. The candidate
adds 48 producer dispatches and 48 barriers (one additional large/small split
per routed layer), but the 298 ms total-GPU reduction remains after that cost.
The measured `806.355 -> 508.471 ms` target reduction is consistent with the
rough `14.1% * 36.9% ~= 5.2%` Amdahl expectation.

## 11. Model integration and flags

The integration is gated to the exact prefill contract
`expert_mid_dim=640`, `out_dim=2560`, and `n_tokens>=16`. It uses the existing
rowlist entries, offsets, Q8_0 mid buffer, output layout, and reduction. No
CPU readback or persistent repack is introduced.

The normal default is selected when the variable is absent. The rollback path
is explicit:

```text
DS4_QWEN_MOE_IQ4_TRANSIENT_WMMA=0
```

The legacy `DS4_QWEN_EXPERIMENTAL_MOE_IQ4_TRANSIENT_WMMA` spelling remains an
accepted compatibility alias. `DS4_QWEN_MOE_IQ4_TRANSIENT_WMMA_THRESHOLD` can
select 16 through 64 for controlled A/B work; no threshold sweep is needed
for normal use. `DS4_QWEN_IQ4_TRANSIENT_WMMA_COMPARE=1` is diagnostic-only,
adds a grouped rerun/readback, and was not enabled for performance authority.

The production plumbing is in [`ds4_vulkan.c`](../../ds4_vulkan.c), with the
large-expert filter in
[`vk_qwen_moe_grouped_iq4_nl.comp`](../../vulkan/shaders/vk_qwen_moe_grouped_iq4_nl.comp)
and the transient producer in
[`vk_qwen_int8_wmma_iq4_transient_rowlist.comp`](../../vulkan/shaders/vk_qwen_int8_wmma_iq4_transient_rowlist.comp).
The exact-shape harness and store/ceiling probes are in
[`test_qwen_vk_microbench.c`](../../tests/test_qwen_vk_microbench.c).

## 12. Numerical and semantic gate

The sequence passed at every level:

- predecoded ceiling: exact output for M=8,16,32,64,128;
- direct transient WMMA: `max_abs=0`, `RMS=0`, zero nonfinite values;
- indirect rowlist producer: exact `down_slots` and `partials` for all tested
  M values;
- N=128 default versus forced old grouped: byte-identical logits, argmax
  token `248046`, and the same greedy stop (`<|im_end|>`, generated=0);
- N=512 exact prompt: byte-identical logits (`max_abs=0`, `RMS=0`,
  nonfinite=0), argmax token `9197` (`" delta"`), and the same greedy
  continuation (`" delta"`, generated=1 under the one-token limit);
- no routing-ID, routing-weight, cache, or state-corruption evidence.

The N=128 and N=512 JSON correctness artifacts are:

- `/tmp/qwen-iq4-wmma-default.json` and
  `/tmp/qwen-iq4-wmma-forced-old.json` (N=128 smoke);
- `/tmp/qwen-iq4-wmma-n512proper-control.json` and
  `/tmp/qwen-iq4-wmma-n512proper-candidate.json` (N=512 exact prompt).

## 13. N=128 five-pair A/B authority

The interleaved runs in `ab/n128b-{1..5}-{control,candidate}.log` used the
current grouped IQ4 producer as control and the same build with transient
WMMA enabled as candidate. All ten runs completed successfully.

| side | tok/s samples | min | p50 | max | mean | sample SD | mean prefill ms |
|---|---|---:|---:|---:|---:|---:|---:|
| control | 21.10, 21.24, 21.25, 21.27, 21.33 | 21.10 | 21.25 | 21.33 | 21.238 | 0.084676 | 6,026.933 |
| candidate | 22.34, 22.32, 22.41, 22.36, 22.40 | 22.32 | 22.36 | 22.41 | 22.366 | 0.038471 | 5,722.972 |

Incremental candidate gain over the current grouped-IQ4 authority:

```text
throughput: +5.3112345%
prefill wall: -5.043378%
```

## 14. N=512 five-pair A/B authority

The `n512p-*` workload is the exact 512-token prompt and therefore exercises
four physical M=128 batches. All ten runs completed successfully.

| side | tok/s samples | min | p50 | max | mean | sample SD | mean prefill ms |
|---|---|---:|---:|---:|---:|---:|---:|
| control | 20.51, 20.59, 20.56, 20.56, 20.55 | 20.51 | 20.56 | 20.59 | 20.554 | 0.028810 | 24,909.993 |
| candidate | 21.50, 21.59, 21.57, 21.57, 21.58 | 21.50 | 21.57 | 21.59 | 21.562 | 0.035637 | 23,745.478 |

Incremental candidate gain over the current grouped-IQ4 authority:

```text
throughput: +4.9041549%
prefill wall: -4.674891%
```

The candidate remains positive despite changing expert distributions across
the four physical batches; it does not rely on a single favorable routing
sample.

## 15. Incremental and cumulative gains

The authority comparison for this campaign is always current production with
all earlier wins and grouped IQ4 versus that same stack with transient IQ4
WMMA. The measured incremental gains are therefore:

| workload | incremental throughput | incremental GPU evidence |
|---|---:|---:|
| N=128 | +5.3112% | total GPU -5.2229%; IQ4 down -36.9420% |
| N=512 | +4.9042% | positive four-batch result; exact logits |

For context only, the directly measured historical no-ssm/no-QSA baseline was
`19.4464 tok/s` and `6410.421 ms` GPU at N=128. Comparing the new N=128 mean
`22.366 tok/s` and the profiled `5413.192 ms` against those historical values
gives a cross-campaign cumulative comparison of approximately `+15.0136%`
throughput and `-15.5564%` GPU. This is labeled contextual rather than a new
interleaved baseline because that old stack was measured in the earlier
campaign. The incremental numbers above are the authority for this campaign.

Memory and load-time cost are zero for persistent representation: no GGUF
change, no full decoded cache, no repack, and no load-time conversion. The
transient candidate uses 2,048 B LDS per workgroup. The 1,740,800-byte
predecoded representation and 1.724 ms preparation belong only to the
benchmark ceiling and are not resident or timed in production.

## 16. Promotion/rejection

- **Producer store removal:** rejected as a standalone optimization. The
  semantically legal no-`partials` probe is approximately 1.000x and cannot
  clear the whole-GPU gate; the minimum-store probe is not semantically valid.
- **Predecoded INT8-WMMA:** diagnostic ceiling passed by a wide margin; it
  justified transient engineering but is not a persistent representation.
- **Transient IQ4_NL INT8-WMMA:** promoted to the normal prefill default.
  It is exact, same-format, fault-free, positive at N=128 and N=512, has no
  persistent memory cost, and clears the exact-shape microbench gate.
- **Old grouped IQ4 dot4:** retained only behind
  `DS4_QWEN_MOE_IQ4_TRANSIENT_WMMA=0` for rollback/debugging.

## 17. Exactly one next recommendation

Reprofile the remaining routed-MoE stages with this IQ4 default active and
start the next campaign on the largest remaining shared-expert projection
family; keep all current defaults fixed and do not build another Q2-specific
IQ4 variant.
