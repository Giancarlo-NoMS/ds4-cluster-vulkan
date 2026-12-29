# HANDOFF-2026-09-04 — QSA long-context attention audit

Date: 2026-09-04  
Model: Qwen3.8-Flash-Next UD-Q2_K_XL, three GGUF shards  
GPU: AMD Radeon 780M / RADV PHOENIX / GFX1103  
Current production path: `vk_qwen_attention_indexed_mixed_spv`  

## Executive decision

The compact-gather hypothesis is **not justified** by the DS4 implementation.
The production attention shader already consumes only the selected list. It
does not iterate the full KV context and apply a mask. At `n_kv >= 2051`, the
attention loop is capped at 2051 selected positions; the increase from 4k to
32k is instead visible in the selector/top-k path.

```text
QSA attention architecture = selected-only direct indexed K/V
QSA long-context classification = B + D
    B: scattered/indexed K/V access over selected positions
    D: attention FMA/reduction work, repeated across GQA query heads
full-context masked attention = DISPROVEN
compact GPU gather          = NOT JUSTIFIED / NOT IMPLEMENTED
DS4_QWEN_EXPERIMENTAL_QSA_GATHER=1 = no implementation exists
```

The one next implementation is the queued **HC-specific Wave32 rows2
activation-reuse prototype for `matvec_q8_0`**. No HC shader was changed in
this task.

## 1. Exact production architecture

The fixed Qwen4Exp profile is recorded in
[`ds4_qwen4exp.c`](../../ds4_qwen4exp.c:10):

| parameter | value |
|---|---:|
| transformer layers | 48 |
| hidden width | 2560 |
| query heads / KV heads | 24 / 2 |
| attention head dimension | 256 |
| full-attention interval | 4 |
| full-attention/QSA layers | 12 |
| indexer heads × key dimension | 4 × 128 |
| configured `indexer_top_k` | 2048 |
| compression ratio | 4 |
| effective selected cap | `2048 + 4 - 1 = 2051` |

The fresh runtime audit reported:

```text
Qwen QSA cache mode=kv-bf16
k_f16=0 v_f16=0 k_bf16=1 v_bf16=1 hybrid=0
index_f16=0 index_bf16=0
```

For each of the 12 full-attention layers, the resident executor performs:

```text
input [2560]
  -> Q projection [24,256] F32
  -> Q norm/RoPE
  -> K projection [2,256] F32 -> BF16 cache [n_kv,2,256]
  -> V projection [2,256] F32 -> BF16 cache [n_kv,2,256]
  -> indexer Q [4,128] and raw index-K cache [n_kv,128]
  -> device selector and deterministic top-k
  -> selected[n_selected] U32
  -> indexed mixed attention
  -> F16 round
  -> sigmoid gate and output projection [6144] -> [2560]
```

The dispatch dataflow is implemented in
[`qwen_vulkan_full_attention_device()`](../../ds4.c:60180), including the
selected cap at lines 60194–60197, selection at lines 60554–60569, and the
packed BF16 attention call at lines 60570–60608.

The important tensor shapes are:

| tensor | production shape/type | role |
|---|---|---|
| QSA query | `[24,256]` F32 | one query per query head |
| indexer query | `[4,128]` F32 | QSA score query |
| raw index keys | `[n_kv,128]` F32 | selector input |
| K cache | `[n_kv,2,256]` BF16 | two KV heads |
| V cache | `[n_kv,2,256]` BF16 | two KV heads |
| scores | `[n_kv]` F32 | one score per raw cell after block selection |
| selected | `[n_selected]` U32 | direct cell indices |
| attention output | `[24,256]` F32, then F16-rounded | input to gate/output projection |

The main attention shader is dispatched with grid `(24,1,1)` and local size
32. It therefore launches 24 Wave32 workgroups per QSA layer and 288
attention workgroups per decode token. The `qsa_attention` profiler stage
counts 24 dispatches because it includes 12 indexed-attention dispatches and
12 `vk_qwen_f16_round_spv` dispatches; the indexed mixed shader itself is
dispatched 12 times per token.

## 2. Selection and physical K/V work

The model selector first mean-pools four raw index cells per compression
block, normalizes/rotates the pooled key, and writes the score for each live
cell. Its grid is `ceil(n_kv / 4)` workgroups per QSA layer, as shown in
[`vk_qwen_qsa_select.comp`](../../vulkan/shaders/vk_qwen_qsa_select.comp:38)
and the wrapper at [`ds4_vulkan.c`](../../ds4_vulkan.c:7083).

The top-k implementation receives `n_comp=n_kv`. Its block sort and merge
geometry is in [`ds4_vulkan.c`](../../ds4_vulkan.c:6943): block sorting uses a
specialized `NTH` up to 128 for the long rows, and the merge passes consume
the whole score row. This is the part that remains proportional to `n_kv`.

The resident attention wrapper passes `n_selected` and the selected BDA
directly to the shader. The shader push constants contain no `n_kv`; the
wrapper uses it for span validation, while the hot loops use
`pc.n_selected`. The relevant call and ABI are in
[`ds4_gpu_qwen_attention_indexed_packed_tensor()`](../../ds4_vulkan.c:7310).

The audit counts below distinguish distinct cache rows from repeated
query-head visits. `K rows` and `V rows` are distinct cache rows per QSA
layer (`2 KV heads × n_selected`). `slot iterations` are the actual selected
loop visits per layer (`24 query heads × n_selected`); the same KV row is
therefore revisited by 12 query-head workgroups under GQA.

| frontier | `n_kv` | `n_selected` | selector blocks/layer | distinct K rows/layer | distinct V rows/layer | query-head slot iterations/layer | attention WGs/token |
|---:|---:|---:|---:|---:|---:|---:|---:|
| short, pos 2 | 3 | 3 | 1 | 6 | 6 | 72 | 288 |
| c64, pos 64 | 65 | 65 | 17 | 130 | 130 | 1,560 | 288 |
| 4k | 4,097 | 2,051 | 1,025 | 4,102 | 4,102 | 49,224 | 288 |
| 8k | 8,193 | 2,051 | 2,049 | 4,102 | 4,102 | 49,224 | 288 |
| 16k | 16,385 | 2,051 | 4,097 | 4,102 | 4,102 | 49,224 | 288 |
| 24k | 24,577 | 2,051 | 6,145 | 4,102 | 4,102 | 49,224 | 288 |
| 32k | 32,769 | 2,051 | 8,193 | 4,102 | 4,102 | 49,224 | 288 |

Thus the answer to “does the attention shader still process full `n_kv`?”
is no. It reads the selected cells directly. It performs random/scattered
BDA loads for those selected cell indices, with no pre-gathered contiguous
K/V buffer and no full-context mask.

## 3. Depth sweep and scaling result

The sweep reused the n-gram/PLE benchmark infrastructure, the same model and
greedy workload, and unchanged Vulkan kernel configuration. The raw profile
is in
[`qsa-depth-sweep-profile.log`](artifacts/qsa-long-context-gather-20260904/qsa-depth-sweep-profile.log),
with the benchmark CSV in
[`qsa-depth-sweep.csv`](artifacts/qsa-long-context-gather-20260904/qsa-depth-sweep.csv).
The long rows below use the steady decode token at each frontier.

`K/V prep` is the BF16 cache-pack subset of `qsa_proj`: 24
`vk_qwen_f32_to_f16_spv` dispatches are approximately 0.01–0.02 ms/token.
The larger `Q/K/V proj+cache` column includes the Q5/Q6 projections, norms,
RoPE, and those cache writes; the existing profiler does not expose cache
pack as a separate stage.

| depth | `n_kv` | selected | total GPU ms/token | host ms/token | host−GPU | indexer | top-k/select | Q/K/V proj+cache | K/V BF16 pack subset | attention | output projection |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| c64 frontier | 65 | 65 | ~69.70 | 73.77 | ~4.07 | ~0.52 | ~0.07 | 4.14 | ~0.01 | 1.43 | 1.25 |
| 4k | 4,097 | 2,051 | 123.72 | 127.71 | 3.99 | ~0.50 | 0.55 | 4.12 | ~0.01 | 55.04 | 1.29 |
| 8k | 8,193 | 2,051 | 124.93 | 128.87 | 3.94 | ~0.51 | 0.94 | 4.12 | ~0.01 | 55.37 | 1.28 |
| 16k | 16,385 | 2,051 | 125.59 | 129.53 | 3.94 | ~0.51 | 1.36 | 4.15 | ~0.01 | 55.57 | 1.28 |
| 24k | 24,577 | 2,051 | 126.83 | 131.06 | 4.23 | ~0.52 | 2.26 | 4.15 | ~0.01 | 55.53 | 1.29 |
| 32k | 32,769 | 2,051 | 127.62 | 131.75 | 4.13 | ~0.52 | 3.57 | 4.13 | ~0.01 | 55.85 | 1.28 |

The corresponding steady generation rates were 13.56 t/s at the fresh c64
frontier, then 7.83, 7.76, 7.72, 7.63, and 7.59 t/s at 4k, 8k, 16k, 24k,
and 32k respectively. The c64 `Hello` continuity run measured 13.72 t/s.

The workgroup counts are also separable from the stage dispatch counts. The
indexed attention launches 288 workgroups/token at every depth. The selector
launches `12 × ceil(n_kv/4)` workgroups/token: 12, 204, 12,300, 24,588,
49,164, 73,740, and 98,316 for short, c64, 4k, 8k, 16k, 24k, and 32k.
For the long rows the top-k block sort uses `12 × ceil(n_kv/128)`
workgroups/token (396, 780, 1,548, 2,316, and 3,084 from 4k through 32k);
the merge grids follow the `nm` loop in `ds4_vulkan.c:7003-7026` and are
included in the `qsa_select` timestamp. The stage counts are dispatch calls,
not workgroup counts: 24 selection dispatches at c64 and 120 at the long
frontiers.

For continuity, the separate short `Hello` run at position 2 measured
approximately 69.64 GPU ms/token and 73.25 host ms/token; its attention
component was approximately 0.08 ms for three selected positions.

The scaling is unambiguous:

1. From three to 65 selected positions, attention grows to about 1.43 ms.
2. From 65 to 2,051 selected positions, attention grows to about 55 ms.
3. Once the 2,051 cap is reached at roughly 2k context, attention remains
   approximately flat through 32k.
4. Selector/top-k time continues to grow with `n_kv`, from about 0.55 ms at
   4k to 3.57 ms at 32k.

Therefore the 4k→32k increase is primarily the `n_kv`-scaled selector/top-k
work plus small noise, not hidden full-context work inside attention. The
large absolute 32k QSA attention cost is selected-count work, not an
avoidable scan of the remaining 30k positions.

## 4. Gather tradeoff estimate

At the production cap, one selected token position contains two KV heads ×
256 BF16 values:

| quantity | bytes |
|---|---:|
| one K cache row for one selected position (`2×256` BF16) | 1,024 |
| one V cache row for one selected position | 1,024 |
| K+V compact row for one selected position | 2,048 |
| compact K per QSA layer, 2,051 selected positions | 2,100,224 |
| compact V per QSA layer | 2,100,224 |
| compact K+V scratch per QSA layer | 4,200,448 |
| same scratch volume over all 12 QSA layers if retained simultaneously | 50,405,376 |

The current attention geometry does not share a gathered row across the 12
query heads that map to each KV head. Its logical BF16 reads are therefore,
per QSA layer, approximately:

```text
K: 24 query heads × 2,051 × 256 values × 2 B = 25,202,688 B
V: 24 query heads × 2,051 × 256 values × 2 B = 25,202,688 B
K+V: 50,405,376 B/layer, or 604,864,512 B over 12 layers
```

Those are logical load bytes; actual cache-line transactions and cache hits
were not measured, so this is not a bandwidth claim.

A hypothetical fused K/V gather would add one GPU dispatch per QSA layer and
write 4.20 MB/layer. Separate K and V gathers would require two dispatches
per layer. The unchanged attention kernel would then still revisit the
compact data for every query head, so the gather would add a write and would
not remove the selected-count FMA work. It could improve locality, but only
if the saved cost of scattered BDA transactions exceeded that extra movement.

There is no algorithmic gather break-even depth in the current path: both
4k and 32k already use 2,051 selected positions. At 4k and above, a gather
can change only the constant access locality, not the `O(n_selected)` loop
count or the GQA repetition. Hardware cache/transaction counters would be
needed to establish that constant-factor break-even. Since the audit
condition for a full-context gather is false, no gather candidate was built.

## 5. Final RADV/ACO audit

Fresh capture files are in
[`artifacts/qsa-long-context-gather-20260904/`](artifacts/qsa-long-context-gather-20260904/),
including the authoritative
[`Assembly.txt`](artifacts/qsa-long-context-gather-20260904/vk_qwen_attention_indexed_mixed_spv_0000000000000000_exec0.Assembly.txt),
[`ACO_IR.txt`](artifacts/qsa-long-context-gather-20260904/vk_qwen_attention_indexed_mixed_spv_0000000000000000_exec0.ACO_IR.txt),
and [`stats.txt`](artifacts/qsa-long-context-gather-20260904/vk_qwen_attention_indexed_mixed_spv_0000000000000000_exec0.stats.txt).

The production mixed pipeline is Wave32/local32 with no runtime-selected
specialization change for the BF16 case:

| ACO/RADV metric | value |
|---|---:|
| SGPR | 108 |
| VGPR | 256 |
| spilled SGPR / VGPR | 0 / 0 |
| code size | 3,552 B |
| LDS | 9,216 B/WG |
| scratch | 0 B |
| subgroups/SIMD | 4 |
| instructions | 723 |
| copies | 70 |
| branches | 76 |
| VALU / SALU | 272 / 149 |
| VMEM / SMEM | 27 / 19 |
| VMEM / SMEM clauses | 27 / 17 |
| VOPD | 1 |
| `s_waitcnt` / `s_waitcnt_depctr` | 46 / 5 |
| `global_load_b32` static opcodes | 26 |
| `global_load_b64`, `global_load_b128` | 0 / 0 |
| `s_load_b32` / `s_load_b64` | 14 / 5 |
| `ds_load_b32` / `ds_store_b32` | 2 / 1 |
| `v_perm_b32` / `v_bfe_u32` | 0 / 0 |
| `v_permlanex16_b32` | 2 |
| `v_dot4_i32*` | 0 |
| `v_add_f32_dpp` | 8 |
| `v_fmac_f32` static opcodes | 8 |
| literal `s_barrier` | 0 |

The SPIR-V source contains a control barrier after the score loop; RADV/ACO
represents the ordering with the LDS operations and waits rather than a
literal `s_barrier` instruction in this dump. The 9,216-byte LDS allocation
is the score cache (`2051 × 4` bytes, rounded); K/V data is not staged in LDS.

### Data-path interpretation

| path | final ISA evidence |
|---|---|
| QSA query | eight F32 `global_load_b32` templates per lane at shader entry; no Q LDS round-trip |
| selected index | scalar `s_load_b32` in the slot loop because the slot is uniform across the wave |
| K/V cache | direct BDA `global_load_b32` for BF16 pairs; no compact K/V buffer |
| BF16 conversion | production type-2 branch uses shifts/masks (`v_lshrrev_b32`, `v_lshlrev_b32`); alternate F16/F32 paths remain in the dynamic-type shader |
| score reduction | subgroup/DPP F32 reduction, score stored to `score_cache` with `ds_store_b32` |
| normalization | LDS `ds_load_b32` of score cache, one control barrier, F32 exp/sum |
| value accumulation | second selected loop directly loads V and uses `v_fmac_f32` |
| integer dot | none; this is F32 query × BF16 K/V attention, not a `dotPacked` kernel |

The hot K loop has the following shape in the final assembly:

```text
s_load_b32       selected[slot]
address arithmetic for cell/KV-head/lane
global_load_b32  BF16 K pair
s_waitcnt        vmcnt(0)
BF16 bit conversion / F32 multiply
v_fmac_f32       score accumulator
```

The value loop is analogous:

```text
ds_load_b32      score_cache[slot]
address arithmetic for cell/KV-head/lane
global_load_b32  BF16 V pair
s_waitcnt        vmcnt(0)
s_waitcnt_depctr
v_fmac_f32       value accumulator
```

Representative load-to-consumer distances are short: after the address
calculation and dynamic type branch, a K/V `global_load_b32` reaches
`s_waitcnt vmcnt(0)` after roughly 2–7 instructions and then reaches the
FMA after only the conversion/multiply path. The slot address depends on the
selected index, so the loop exposes a serial indexed-load dependency. There
is no evidence of a large full-context loop, but there is limited independent
work between an indexed load and its consumer.

The `v_permlanex16_b32` and DPP instructions are reduction operations, not
weight/activation repacking. There are no `v_perm_b32`, `v_bfe_u32`, integer
dot, or K/V LDS materialization instructions. The remaining cost is therefore
best described as **scattered selected-only K/V access plus repeated F32 FMA
and reduction work**, with the independent `n_kv`-scaled selector as a
separate long-context cost. No DRAM saturation claim is made without hardware
counters.

## 6. Why no compact-gather experiment was implemented

The requested gather experiment is conditional on the current attention doing
substantial work over more positions than top-k. The final shader and runtime
audit falsify that premise:

- `n_selected` is 3, 65, or 2,051 at the measured frontiers, exactly matching
  the selected-only loop bound.
- The attention shader has no mask and no `n_kv` loop bound.
- Every selected slot is used directly to form the K/V BDA address.
- Attention is ~55 ms at both 4k and 32k, while `n_kv` increases eightfold.
- Only selector/top-k time grows materially over that range.

Building a gather here would be a different locality/data-movement
experiment, not the requested full-context-to-top-k compaction test. It would
also risk adding 12–24 dispatches and approximately 4.20 MB of K/V movement
per QSA layer without removing the 24-head repeated attention work. It is
therefore quarantined before implementation rather than measured as a blind
candidate.

No production candidate, A/B timestamp, or promotion decision exists for
`DS4_QWEN_EXPERIMENTAL_QSA_GATHER`; the existing indexed attention remains the
only path and fallback.

## 7. Correctness, safety, and validation

The current indexed attention path passed the focused Vulkan attention matrix
test after the fresh capture:

```text
f32_max_abs       = 2.98023224e-08
f16_max_abs       = 2.98023224e-08
k32_v16          = 4.47034836e-08
k16_v32          = 4.47034836e-08
bf16             = 2.98023224e-08
hybrid           = 2.98023224e-08
```

The full Vulkan parity test also passed:

```text
Vulkan parity: 1956 checks, 0 failures
```

The short audit run and the complete 4k→32k depth sweep returned zero. No
`GPUVM`, `DEVICE_LOST`, device fault, or validation error was reported. The
existing Qwen session lifecycle checks (checkpoint load, invalidate, and
rewind) remain at `max_abs=0`; this task changed no cache mutation or
selection semantics. The profile-only stream comparison remains byte-for-
byte identical:

```text
temperature-0 stdout SHA-256:
ba2d67abf70e3eb08fa75efa04521c417c9fb5a1b2900bbb54178ef51acd005a
```

There is no gather variant, so gathered-row byte comparison, selected-list
A/B identity comparison, gather duplicate tests, and gather-specific
checkpoint/rewind tests are not applicable. The existing top-k network uses a
deterministic total order and emits distinct source indices; no duplicate
selected-cell case is introduced by this audit.

## 8. Ranked profiles after the audit

No GPU implementation changed, so these are baseline production snapshots at
the two relevant context regimes. The fresh c64 audit profile is in
[`qsa-short-audit-20260904.err`](artifacts/qsa-long-context-gather-20260904/qsa-short-audit-20260904.err);
the 32k steady histogram is in the depth-sweep artifact.

### Short/c64, approximately 69.7 GPU ms/token

| rank | stage | GPU ms/token | share | dispatches/token |
|---:|---|---:|---:|---:|
| 1 | routed MoE (`moe`) | 24.77 | 35.5% | 768 |
| 2 | GDN (`attn_gdn`) | 21.89 | 31.4% | 431 |
| 3 | HC FFN | 5.78 | 8.3% | 384 |
| 4 | HC attention | 5.77 | 8.3% | 384 |
| 5 | QSA Q/K/V projection+cache | 4.14 | 5.9% | 132 |
| 6 | logits | 3.40 | 4.9% | 4 |
| 7 | QSA indexed attention + F16 round | 1.44 | 2.1% | 24 |
| 8 | QSA output projection | 1.27 | 1.8% | 36 |
| 9 | QSA indexer | 0.52 | 0.7% | 72 |
| 10 | PLE | 0.51 | 0.7% | 9 |

The short profile is dominated by routed MoE and GDN, not QSA. QSA becomes
the dominant stage only once selected attention is saturated at long context.

### 32k, approximately 127.6 GPU ms/token

| rank | stage | GPU ms/token | share | dispatches/token |
|---:|---|---:|---:|---:|
| 1 | QSA indexed attention (`vk_qwen_attention_indexed_mixed_spv`) | 55.85 | 43.8% | 24 stage / 12 main |
| 2 | routed MoE | 24.76 | 19.4% | 768 |
| 3 | GDN | 21.83 | 17.1% | 431 |
| 4 | HC FFN | 5.79 | 4.5% | 384 |
| 5 | HC attention | 5.78 | 4.5% | 384 |
| 6 | QSA Q/K/V projection+cache | 4.13 | 3.2% | 132 |
| 7 | QSA selection/top-k | 3.57 | 2.8% | 120 |
| 8 | logits | 3.40 | 2.7% | 4 |
| 9 | QSA output projection | 1.28 | 1.0% | 36 |
| 10 | QSA indexer | 0.52 | 0.4% | 72 |

The long-context ranking changes because selected-only QSA attention grows
until its 2051 cap, while the other major paths stay approximately flat.
This does not imply that the attention shader is doing full-context work.

## 9. Final status and exactly one next recommendation

```text
QSA_FULL_CONTEXT_ATTENTION = DISPROVEN
QSA_SELECTED_ONLY_DIRECT_KV = CONFIRMED
QSA_GATHER_EXPERIMENT = NOT JUSTIFIED / NOT IMPLEMENTED
QSA_LONG_CONTEXT_BOTTLENECK = B+D mixed
```

The QSA-specific local-gather hypothesis is exhausted for this task. A future
QSA architectural investigation would need to target the proven constant
cost—selected-index address generation, scattered K/V transaction locality,
or reuse of each KV row across the 12 GQA query heads—rather than “removing a
full-context mask.” No such experiment is implemented here.

Exactly one next implementation:

```text
Implement and benchmark the queued HC-specific Wave32 rows2
activation-reuse prototype for matvec_q8_0.
```
