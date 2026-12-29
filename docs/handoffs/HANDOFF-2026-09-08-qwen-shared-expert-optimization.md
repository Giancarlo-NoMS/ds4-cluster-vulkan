# HANDOFF-2026-09-08 — Qwen shared-expert dense optimization

Date: 2026-09-08  
Device: AMD Radeon 780M / RADV GFX1103, Wave32  
Scope: single-node Qwen Vulkan prefill

## 1. Decision

The shared Q5_K gate/up family had a large, regular dense shape and repeated
the same Q5 decode for every token row.  A batch-specialized decode-reuse
shader was implemented, validated, and promoted to the normal prefill path.

```text
Q5_K shared gate/up, regular prefill:
    M_TILE=4, four Wave32 subgroups, transient LDS decode reuse
    default when 16 <= M <= 128 and M % 4 == 0
    decode/M=1 and unsupported tails remain on the old fused shader

rollback/debug:
    DS4_QWEN_SHARED_Q5_BATCH_REUSE=0
```

The candidate keeps the original GGUF bytes, Q5 arithmetic, F32 activation
contract, output layout, and SwiGLU semantics.  It has no persistent decoded
cache, repack, artifact change, or load-time conversion.  It is not a WMMA
kernel: the Q5/F32 contract is handled by a decode-reuse DP/F32 shader because
the previously rejected Q5 WMMA path is not reopened.

The current production stack on both sides of every comparison was:

- GDN `ssm_out` INT8-WMMA;
- QSA aligned batching;
- IQ3_XXS rows4;
- IQ2_XS decode-reuse, threshold 16, tile 32;
- IQ4_NL transient INT8-WMMA, threshold 16;
- existing routed/shared paths except for the one selected Q5 shared target.

The artifact and all run logs are in
[`artifacts/qwen-shared-expert-20260908/`](artifacts/qwen-shared-expert-20260908/).

## 2. Validity and direct current baseline

All authority processes completed with `rc=0`, completed the requested
prefill, used Vulkan, and produced finite output.  The before/after dmesg
diffs for the five N=128 pairs, five exact-N=512 pairs, smoke runs, and
microbenchmark contain no new GPUVM fault, ring timeout, amdgpu reset,
`VK_ERROR_DEVICE_LOST`, or submission `ENOMEM`.  The exact-N=512 correctness
candidate snapshot also contains an unrelated host BTRFS checksum warning;
it is not a GPU event and is recorded rather than attributed to the shader.

The clean N=128 control before this campaign's change was:

| metric | current production before shared candidate |
|---|---:|
| prefill | 22.44 tok/s |
| total GPU | 5409.470 ms |
| shared gate/up | 543.281 ms (10.04% of total) |
| shared total | 568.251 ms |

Evidence: [`baseline/current-n128-profile.log`](artifacts/qwen-shared-expert-20260908/baseline/current-n128-profile.log).

After promotion, a no-environment-variable N=128 smoke used the new default:

| metric | promoted default |
|---|---:|
| prefill | 23.17 tok/s |
| total GPU | 5211.026 ms |
| shared gate/up | 339.472 ms |
| shared total | 364.395 ms |

The old path remains selectable with `DS4_QWEN_SHARED_Q5_BATCH_REUSE=0` and
gave 5413.445 ms in the paired fallback smoke.  The default log explicitly
reports “production prefill default”; the flag is now in the Qwen allowlist.

## 3. Routed-MoE marker audit

`batch_moe` is an outer GPU timestamp around the routed body and the shared
body.  `batch_moe_shared_total` is nested inside it.  The timestamp code in
`vulkan/vk_pipeline.c` assigns a parent at begin and excludes nested records
from `TOTAL`, while still reporting every named range.  Therefore the outer
range is useful as a diagnostic envelope but is not an additive leaf for
Amdahl accounting.  Command-buffer segmentation and waits can also move the
outer boundary without changing the selected leaf work.

The source locations are `vulkan/vk_pipeline.c:728-818` (nested timestamp
records and non-overlapping `TOTAL`) and `ds4.c:64424-64442` (the `batch_moe`
and `batch_moe_shared_total` nesting).  This explains the earlier apparently
counterintuitive outer-marker movement.  This campaign ranks targets with
stable leaf ranges plus total GPU time; the outer marker is retained only as
diagnostic context.

For the N=128 A/B, the outer marker moved 1934.388 -> 1730.818 ms in one
representative pair.  The selected leaf moved 543.376 -> 339.566 ms and the
total GPU moved 5411.178 -> 5208.541 ms.  The leaf and total are the authority.

## 4. Clean production reprofile

The promoted N=128 profile is shown below; percentages are relative to the
closed top-level GPU total (nested names are not summed into `TOTAL`).

| leaf/stage | GPU ms | % total | calls/layers |
|---|---:|---:|---:|
| GDN QKV projection | 782.579 | 15.02% | 36 |
| QSA total | 761.188 | 14.61% | 12 |
| GDN `ssm_out` | 747.010 | 14.34% | 36 |
| routed IQ2 gate/up | 534.452 | 10.26% | 47 |
| routed down | 508.071 | 9.75% | 48 |
| GDN control projection | 472.888 | 9.07% | 36 |
| QSA batched projection | 426.046 | 8.18% | 12 |
| shared total | 364.395 | 6.99% | 48 |
| GDN recurrence | 343.799 | 6.60% | 36 |
| shared Q5 gate/up target | 339.472 | 6.51% | 47 Q5 + 1 Q6 |
| routed router | 283.179 | 5.43% | 48 |
| **TOTAL** | **5211.026** | **100%** | 1804 closed pairs |

Supporting artifact: [`ab/production-default-n128.log`](artifacts/qwen-shared-expert-20260908/ab/production-default-n128.log).

The exact-N=512 default smoke exercises four full physical M=128 batches and
closed at 6275.894 ms for its final profile window.  The five-pair authority
below sums the four per-batch timestamp windows rather than treating one
physical-batch range as the whole prompt.

## 5. Shared-expert decomposition and tensor inventory

The GGUF inventory and runtime selector show `n_embd=2560` and shared FFN
width `640`:

| component | layers/calls | weight | activation | shape at M=128 | production GPU cost |
|---|---:|---|---|---|---:|
| shared router | 48 | F32 vector, 2560 | F32 | `128x2560 -> 128x1` | 0.468 ms |
| shared gate/up (Q5) | 47 | Q5_K, `2560x640` | F32 | `[128,2560] x [2560,640]` | 521.89 ms |
| shared gate/up (Q6) | 1 | Q6_K, `2560x640` | F32 | same geometry | 21.38 ms |
| fused SwiGLU | fused into gate/up | — | F32 | `640` intermediate | included above |
| shared mid quant/reconstruct | 48 | — | F32 -> Q8_0 staging | `128x640` | 0.228 ms |
| shared down | 48 | Q8_0, `640x2560` | Q8_0 | `[128,640] x [640,2560]` | 21.457 ms |
| weighted combine | 48 | — | F32 | token-major `2560` | 2.805 ms |
| **shared total** | **48** | mixed | mixed | — | **568.251 ms** |

The Q5 and Q6 gate/up calls use the existing fused gate/up+SwiGLU interface.
The Q5 production shader is
`vk_shared_gate_up_q5_k_swiglu_split_weights_spv`; it launches one Wave32
workgroup per output row/token and reloads/decode-prepares the Q5 block for
each token row.  The Q6 layer remains on
`vk_shared_gate_up_q6_k_swiglu_spv`.  The Q8_0 down path and its batch-local
Q8_0 activation staging are unchanged.

The coarse host profile intentionally keeps the command stream unsplit at this
granularity: the enclosing `batch_moe` records 864 dispatches and 720 barriers
for one N=128 run.  The kernel histogram still identifies the shared calls
directly (47 Q5 gate/up dispatches, one Q6 gate/up dispatch, 48 shared-down
dispatches); the shared router/quant/combine dispatches are included in the
same outer command island and are not assigned artificial per-leaf barrier
counts.

The 47 Q5 matrices dominate the target; Q6 is only 21.38 ms (0.40% of total)
and is deliberately not changed.

## 6. Store/materialization audit

The fused gate/up ABI has compatibility `gate` and `up` output buffers plus
the consumed `mid` buffer.  The normal single-node batch graph consumes
`mid`; source search shows no downstream read of the separate gate/up buffers
in the fused path.  They are retained for the old split path and legacy/TP
compatibility.  The audit switch `DS4_QWEN_SHARED_GATE_UP_STORE=0` suppresses
only those compatibility stores and leaves `mid` and the mathematical result
unchanged.

Five interleaved N=128 store-only pairs (old shared path, no decode-reuse)
gave:

| mode | shared gate/up mean | total GPU mean | throughput mean |
|---|---:|---:|---:|
| stores on | 543.172 ms | 5416.553 ms | 22.362 tok/s |
| stores off | 542.791 ms | 5412.437 ms | 22.396 tok/s |

The projected whole-GPU effect is about 0.08%, below the 0.5% store gate.
Store elision was rejected as an independent optimization and was not mixed
into the promoted candidate; the diagnostic switch remains default-on.

## 7. Exact Q5_K/F32 arithmetic contract

Each selected shared Q5 matrix has `K=2560`, `N=640`, ten Q5_K blocks per
output row.  A 256-value block is 176 bytes:

```text
uint16 d, dmin;
uint8  scales[12];
uint8  qh[32];
uint8  qs[128];
```

The eight groups of 32 values reconstruct the five-bit code from the low
`qs` nibble and the corresponding `qh` bit.  Q5 scale/min fields are
reconstructed with the production low-six-bit and packed high-bit rules;
there is no Q6 assumption and no Q8 activation conversion.  For group `g`:

```text
dg  = f32(f16(d))    * f32(decoded_scale[g])
dmn = f32(f16(dmin)) * f32(decoded_min[g])
term(j) = (dg * f32(q5[j]) - dmn) * x[j]
```

`x` is the original F32 activation.  Gate and up sums accumulate in FP32 in
ascending K-block order, subgroup-reduce with the existing Wave32 operation,
and apply the same fused SiLU(gate)*up epilogue.  The candidate changes only
where the decoded integer q5 values and group coefficients live while a
workgroup processes four token rows.

## 8. Selected architecture

The new shader is
`vulkan/shaders/vk_shared_gate_up_q5_k_swiglu_batch.comp` (generated SPIR-V
is checked in under `vulkan/shaders/spv/`).  Its geometry is:

```text
local_size = 32 x 4 x 1
one workgroup = one output row x four token rows
M_TILE = 4
grid = N x (M/4) x 1
```

The first Wave32 subgroup loads the compressed gate and up blocks, reconstructs
all 256 q5 values and eight scale/min pairs into transient LDS, then a barrier
lets the other three subgroups reuse that decoded tile.  Each K=256 block has
a reuse barrier; each subgroup reads its own F32 activation row.  The exact
`d/dmin` correction and FP32 epilogue are unchanged.  Gate/up compatibility
stores remain enabled by default; only `mid` is consumed by the normal shared
down path.

No persistent cache, repack, GGUF change, or extra resident model bytes were
introduced.  The diagnostic microbench's two Q5 matrices occupy 2,252,800
compressed bytes (1,126,400 bytes per matrix); the model path reads those same
bytes.  The shader's declared payload is 2,176 bytes, while final ACO allocates
3,072 bytes LDS per workgroup.  This 3 KiB transient allocation is the only
candidate-specific memory cost.

## 9. Exact-shape microbenchmark gate

The benchmark uses the real shared Q5 contract `M=128,N=640,K=2560`, ten
blocks per row, production Q5 packing, and five warmups plus 51 clean samples.
Preparation of the synthetic model map occurs outside the timed dispatch; no
production repack is involved.

| path | host p50 | GPU p50 | GPU p95 |
|---|---:|---:|---:|
| current split-row production | 11.107544 ms | 11.107544 ms | 11.110230 ms |
| M_TILE=4 decode-reuse | 6.735197 ms | 6.735197 ms | 6.739084 ms |

The measured speedup is **1.649x**, `max_abs=0`, `RMS=0`, and
`nonfinite=0`.  This exceeds the `>1.10x` hard gate and the `>1.30x`
strong-target threshold.  Evidence:
[`microbench/shared-q5-batch-reuse-isa.log`](artifacts/qwen-shared-expert-20260908/microbench/shared-q5-batch-reuse-isa.log).

## 10. Final RADV/ACO authority

The final capture is under
[`isa/`](artifacts/qwen-shared-expert-20260908/isa/).  This candidate is DP/F32
and therefore correctly has no `v_wmma_*` instructions; the campaign does not
claim cooperative-matrix emission for Q5.

| resource | old Q5 split | M_TILE=4 decode-reuse |
|---|---:|---:|
| wave | Wave32 | Wave32 |
| SGPR / VGPR | 108 / 64 | 108 / 64 |
| SGPR spill metadata | 0 | 2 |
| VGPR spills | 0 | 0 |
| LDS | 0 B | 3072 B |
| scratch | 0 B | 0 B |
| subgroups/SIMD | 16 | 16 |
| instructions | 2196 | 2300 |
| code size | 10720 B | 11376 B |
| VMEM / SMEM | 5 / 14 | 5 / 14 |
| VALU / SALU / VOPD | 633 / 998 / 4 | 666 / 1011 / 13 |

The ACO metadata reports two SGPR spills for the candidate, but final
assembly has no scratch allocation or spill load/store sequence.  Occupancy
remained adequate and the measured GPU result, not source/SPIR-V intent, is
the authority.

## 11. N=128 correctness and five-pair A/B

The control was the old Q5 split shader with all other production wins on.  The
candidate selected only the Q5 decode-reuse path.  All ten processes returned
`rc=0`; every run ended at the same greedy EOG token `248046`.

| N=128 | min | p50 | max | mean | sample SD |
|---|---:|---:|---:|---:|---:|
| control tok/s | 22.37 | 22.43 | 22.45 | 22.414 | 0.036 |
| candidate tok/s | 23.09 | 23.16 | 23.27 | 23.172 | 0.068 |
| control GPU ms | 5407.751 | 5411.326 | 5415.383 | 5412.167 | 3.190 |
| candidate GPU ms | 5206.485 | 5208.541 | 5219.138 | 5210.082 | 5.166 |

Incremental result over the current production control:

```text
throughput: +3.3818%
total GPU:  -3.7339%
shared gate/up: 543.191 -> 339.429 ms (-37.5119%)
```

Mean prefill inferred from the reported tok/s is approximately 5710.7 ->
5523.9 ms.  The independent logits smoke was byte-identical:
`sha256=d248ac2a42905f6fb23145fa3089b7a1c9bd2a132e13bbaa7709dc95b083e928`
on both sides (`cmp=0`).

## 12. Exact N=512 multi-batch authority

The N=512 prompt was corrected to 511 whitespace-separated words plus the
model's initial token; tokenization was verified as exactly 512.  This avoids
using the earlier 509-token support run as authority.  Each process executed
four complete physical M=128 batches, so no awkward tail used the old shader.

GPU totals below are the sum of the four closed physical-batch timestamp
windows in each process.

| N=512 | min | p50 | max | mean | sample SD |
|---|---:|---:|---:|---:|---:|
| control tok/s | 21.54 | 21.57 | 21.57 | 21.558 | 0.016 |
| candidate tok/s | 22.30 | 22.33 | 22.33 | 22.318 | 0.016 |
| control GPU ms (4 batches) | 23324.639 | 23330.229 | 23338.449 | 23332.181 | 5.889 |
| candidate GPU ms (4 batches) | 22510.091 | 22512.830 | 22524.233 | 22516.175 | 6.204 |

Incremental result:

```text
throughput: +3.5254%
total GPU:  -3.4973%
shared gate/up: 2172.856 -> 1357.715 ms (-37.5147%)
```

Mean prefill inferred from rounded throughput is approximately 23749.9 ->
22941.1 ms.  The exact-N=512 logits files are byte-identical:

- [`correctness/exact512-control.logits.json`](artifacts/qwen-shared-expert-20260908/correctness/exact512-control.logits.json)
- [`correctness/exact512-candidate.logits.json`](artifacts/qwen-shared-expert-20260908/correctness/exact512-candidate.logits.json)

Both have SHA-256
`505ce70c31b719760ff7d541a914cce39e618cd9503b54e8ef608759e97ba7fa` and
`cmp=0`.  The five A/B processes all produced the same EOG token and no
nonfinite output.

## 13. Amdahl consistency and target ranking

The N=128 five-pair shared leaf reduction is 203.761 ms, while total GPU
reduction is 202.085 ms; N=512 aggregate shared reduction is 815.141 ms and
total reduction is 816.006 ms.  The small difference at N=128 is within the
coarse-marker/queue noise, and N=512 reconciles closely.

| candidate | measured GPU share | measured opportunity | risk/decision |
|---|---:|---:|---|
| Q5 shared gate/up decode reuse | 543.281 ms / 10.04% before change | 1.649x exact microbench; regular M=128 | selected and promoted |
| Q6 shared gate/up | 21.38 ms / 0.40% | one layer; too small | leave unchanged |
| shared Q8_0 down | 21.457 ms / 0.40% | no >2% whole-GPU case | leave unchanged |
| shared router | 0.468 ms / 0.01% | negligible | reject |
| shared combine | 2.805 ms / 0.05% | negligible | reject |
| gate/up compatibility-store removal | <0.5% projected total | 0.08% measured upper bound | reject, diagnostic only |

The selected target comfortably exceeds the required projected 2% whole-GPU
opportunity and produced a measured 3.38–3.53% incremental throughput gain.

## 14. Promotion status

**PROMOTED.**  The Q5 M_TILE=4 decode-reuse path is now default for its exact
regular-prefill contract.  It is same-format, exact at microkernel and model
logits, stable at N=128 and exact N=512 multi-batch, fault-free, and has no
persistent memory/artifact cost.  `DS4_QWEN_SHARED_Q5_BATCH_REUSE=0` retains
the old split-row implementation as rollback/debug.  Q6 shared gate/up, Q8_0
shared down, routed IQ4, IQ2, IQ3, QSA, and GDN paths were not changed.

## 15. Incremental and historical context

The authoritative campaign result is incremental over the immediately
preceding production stack: +3.3818% N=128 and +3.5254% exact N=512
throughput.  For context only, the historical no-ssm/no-QSA N=128 reference
was 19.4464 tok/s and 6410.421 ms GPU; comparing it with the new 23.172 tok/s
and 5210.082 ms is approximately +19.16% throughput and -18.72% GPU.  That is
cross-campaign context, not the primary A/B control.

## 16. Exactly one next recommendation

**Freeze the shared Q5 default and begin a fresh low-perturbation decomposition
of the remaining router/select leaf; do not reopen Q5 WMMA or retune this
shared path.**
