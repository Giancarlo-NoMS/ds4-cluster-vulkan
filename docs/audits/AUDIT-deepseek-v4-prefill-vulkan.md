# DeepSeek V4 Flash Vulkan prefill performance audit

Audit date: 2026-09-20. Scope: the current working tree, resident-model DeepSeek V4 Flash prefill, including the shared implementation used by TP-EP. This is a source and existing-evidence audit. No inference, benchmark, shader compilation, kernel implementation, branch creation, or code modification was performed.

## Executive summary

The best targets are **exact sparse/windowed attention traversal, genuine multi-token expert execution, compressor dispatch/submission granularity, and the remaining dense/HC execution gaps**. Increasing the prefill chunk alone is not the first fix.

The source establishes several distinctions that materially change the optimization plan:

1. **DeepSeek does not have Qwen's default 128-token physical chunk policy.** Flash defaults to a full short prompt and a 4096-token cap for long prompts. Nevertheless, routed gate/up and down still execute with **one token row per expert calculation**, even when hundreds of rows select the same expert within a chunk.
2. **The default MoE is two dispatches, not thousands of host-launched expert GEMMs.** Its inefficiency is millions of small workgroups, repeated weight decoding, repeated activation loads, and no explicit cross-token reuse. The optional DeepSeek rowlist path exists, but it still computes one routed entry at a time. Expert-major ordering is not equivalent to a token-tiled GEMM or a guaranteed single DRAM read per expert.
3. **Attention visits keys it already knows are masked.** The default shader loads and half-rounds K, computes the dot product and reduction, and only then applies causal/window/top-k masking. Indexed attention sorts selected IDs, materializes a dense mask, and calls that same dense traversal. This is a high-confidence, COMMON opportunity, especially beyond the ratio-4 top-k threshold.
4. **There is no repeated Q8 activation quantization in the current DeepSeek expert path.** It consumes FP32 X and FP32 weighted SwiGLU intermediates. Qwen IQ2_XS × Q8_K and IQ4_NL integer-dot/WMMA results are useful design lessons, not drop-in kernels or speedup predictions for IQ2_XXS × FP32 and Q2_K × FP32.
5. **Generic FP16 and Q8 dense projections already have token tiling.** A recommendation to add generic FP16 tiling is stale. However, the default HC folded-RMS path goes through an **untiled FP16×FP16 matvec**, and the grouped attention output projection retains an older tile. Some Qwen Q8 improvements already affect DeepSeek through shared APIs; other Qwen-specific routes do not.
6. **Compressor finalization is only partly batched.** RoPE is dispatched once per emitted compressed row. Buffer fills also submit pending command buffers. A nominal whole-prefill graph is therefore not necessarily one Vulkan submission.
7. **Q4 is not currently supported by this DeepSeek Vulkan routed entry point.** `ds4_vk_routed_moe_impl` explicitly accepts only gate type 16 / down type 10. Existing Qwen Q4 dense kernels do not remove the need for DeepSeek Q4_K expert kernels. Build scheduling, shape bucketing, ownership, attention and runtime improvements around quantization-independent contracts first.

There is no current-tree, uninstrumented GFX1103 stage profile or DeepSeek routing histogram established by this audit. Rankings below reflect code structure plus explicitly historical measurements. They are not claims of current throughput or measured end-to-end speedups.

## Evidence, identity, and notation

The checkout has extensive pre-existing tracked and untracked changes. HEAD is `c50e4d40e1b5896e818b8ad5d68d5265b0e24a6b`; HEAD alone does **not** identify the audited code. These source hashes identify the principal files read:

| File | SHA-256 |
|---|---|
| `ds4.c` | `7084bac9d767c8f06ccf62f4375b6a5739ff0560be688267f8b33b2f0eeb5648` |
| `ds4_vulkan.c` | `27e2c427dc3932e6ed59776c9308233a348cc3c6736e32c8947b2ccb41194f65` |
| `ds4_metal.m` | `dbc87a49562aca913557be90deb3591eb5d1072f7f0e22be9925c5729c4e5e65` |
| `vulkan/vk_pipeline.c` | `ccc691f9cde3a5de01d9ba0144f428762f79afc853662714f63af50dde05c92e` |
| `vulkan/vk_setup.c` | `de88e1aec0055bf69cde74a7221493c7bc09bcebee6b8e7177d03e343001344a` |

The local `ds4flash.gguf` symlink points to `DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix.gguf` under `/home/terminator/ai_models/Deepseek-v4-U2-GGUF/`. Its GGUF v3 metadata and tensor directory were read directly, without reading all weights or executing the model. All 43 layers have IQ2_XXS gate/up and Q2_K down. This verifies the local artifact's tensor contract, not byte identity with a particular remote release. [download_model.sh](../../download_model.sh) names the future Flash Q4 artifact with Q4K experts, F16 HC/compressor/indexer and Q8 attention/shared/output. That Q4 file was not inspected; confirm its actual tensor directory when acquired.

The findings concern host and shader source. The existing executable and embedded SPIR-V were not rebuilt or certified as matching every modified source. A future measurement must record the executable/SPIR-V provenance and effective environment selections.

Notation: `B` is physical token rows in this layer invocation; `m_e` is the number of its selected rows belonging to expert `e`. GEMM notation is `[M,K] × [K,N] → [M,N]`, irrespective of GGUF's stored dimension ordering. `C` is available compressed rows; `C_new` is newly emitted rows. Dispatch counts below are per layer/invocation, unless stated otherwise; workgroup counts are distinct from dispatch counts. Default means no diagnostic/experimental environment override and no graph dumps.

Portability labels:

- **COMMON** — architecture/runtime work expected to transfer essentially unchanged to the specified Q4 artifact.
- **Q2-SPECIFIC** — work specific to IQ2_XXS or Q2_K encoding/arithmetic.
- **Q4-REIMPLEMENTATION** — idea transfers, but the Q4_K decoder/kernel needs separate implementation and validation.
- **UNCERTAIN** — usefulness or transfer needs measurement or an unverified numerical/hardware assumption.

### Verified Flash shapes

| Quantity | Value / layout |
|---|---|
| Layers / hidden / vocabulary | 43 / 4096 / 129280 |
| HC | Four 4096-wide streams; flattened width 16384; 24 mixing outputs; 20 Sinkhorn iterations |
| Q / KV | 64 query heads × 512; one shared 512-wide KV row; rotary tail 64 |
| Q low rank / output low rank | 1024 / 8 groups × 1024 |
| Routed experts | 256, top-6, intermediate 2048, scale 1.5 |
| Shared expert | One, intermediate 2048 |
| Raw attention window | 128 |
| Compression | 3 uncompressed layers (0, 1, 42); 20 ratio-4 layers; 20 ratio-128 layers |
| Indexer, ratio-4 layers | 64 × 128 query components; top-512 compressed rows |
| Hash router layers | First three layers; token-to-expert table `[6,129280]` |

## Current prefill execution graph

The `metal_graph_*` names in [ds4.c](../../ds4.c) are shared GPU graph orchestration, not evidence that Metal kernels execute on Vulkan.

```text
tokenized input / checkpoint suffix
  → session prefill or generation prefill entry
  → ds4_prefill_cap_for_prompt / graph workspace allocation
  → metal_graph_prefill_chunked[_range] or prefill_raw_swa
  → metal_graph_prefill_layer_major(B, pos0)
      upload token IDs; embed and replicate into four HC streams
      for each of 43 layers:
        metal_graph_encode_layer_batch
          attention_batch:
            HC RMS + projection → Sinkhorn/collapse/weighted norm
            Q_a, KV projections → fused Q/KV RMS
            Q_b → head RMS + RoPE
            KV RoPE → FP8-value round trip → raw-cache store
            compressor projections / pool / state / norm / RoPE
            ratio-4 indexer projections / QAT / compressed index state
            optional indexer score + top-k
            raw/static-mixed/indexed attention
            inverse RoPE → grouped output_a → output_b
            optional TP attention exchange
            HC expand + residual
          ffn_batch:
            HC RMS + projection → Sinkhorn/collapse/weighted norm
            router projection → probabilities → hash/top-k → weights
            routed gate/up + weighted/clamped SwiGLU → down/sum6
            shared gate + up → SwiGLU → down
            optional TP FFN exchange/combine
            HC expand/add/residual
          swap HC buffer pointers
      optional last-row output HC collapse → output norm → vocab logits
      submit/wait; copy logits to host
  → next physical chunk, preserving KV/compressor state
```

Source anchors: `ds4.c:15230` cap selection; `:30923` embedding; `:31297` attention; `:33118` FFN; `:33743` layer; `:37671` layer-major executor; `:38469` chunk loop; `:90009` session allocation; `:91970` onward session prefill callers. Streaming, prefix capture, imatrix and tiny suffixes have alternate routes; they must not be silently mixed into a resident fresh-prefill profile.

### Physical chunk versus effective M

`ds4_prefill_cap_for_prompt` honors the explicit requested chunk, then `DS4_METAL_PREFILL_CHUNK`; otherwise a long Flash prompt is capped at 4096. A diagnostic generation graph sizes from prompt length, while a session graph sizes its capacity from context length. Actual `B` is still the remaining input bounded by capacity. Qwen's separate chunk policy does not set this value.

The raw ring capacity is `align_up(min(ctx, 128 + prefill_cap),256)`, capped at 8192 and subsequently bounded by context in allocation; `DS4_METAL_GRAPH_RAW_CAP` can override it. Resumed range prefill caps chunks by raw capacity and may shorten a chunk to the next prefill-cap boundary. Unaligned compressor chunks can use per-token replay/update fallbacks. These are additional reasons to report `pos0`, actual `B`, alignment, and prefix state, not just prompt length.

Dense/shared stages see `M=B` (or a TP subset). Expert stages see **kernel M=1** in the default and optional DeepSeek rowlist paths. The available grouped M is `m_e`, currently unexploited explicitly. Increasing B adds available reuse but does not by itself change this kernel contract.

## Stage-by-stage bottleneck audit

### 1. Input, embedding and output logits

Call chain: `metal_graph_upload_prompt_tokens` → `metal_graph_upload_prompt_embeddings_hc` → CPU embedding or `ds4_gpu_embed_tokens_hc_tensor`. The embedding table is FP16 `[129280,4096]`; the HC activation is FP32 `[B,4,4096]`.

Below the default GPU threshold of 512 rows, the CPU allocates the complete HC array, converts each embedding, copies it four times, and uploads 65536 bytes per token (`65536*B` bytes total). Above the threshold, Vulkan allocates a separate `[B,4096]` FP32 scratch, dispatches FP16 row gather (32 threads/WG) and HC repeat (256 threads/WG), then retires the scratch until completion. These are two dispatches, not a fused gather-to-four-streams operation. Separate storage avoids an existing alias/lifetime hazard; removing it requires a genuinely fused producer, not reinstating an overlapping view.

The output head normally runs on **only the last row** of a chunk when logits are requested. It performs six dispatches: plain RMS `[1,16384]`, FP16 projection `(M,N,K)=(1,4,16384)`, output HC weights, HC weighted sum to 4096, weighted RMS, and Q8_0 vocabulary projection `(1,129280,4096)`. The dense kernels and RMS use Wave32; output HC weights use a two-thread WG, and HC weighted sum is a 256-thread elementwise grid. Logits readback copies 517120 bytes after GPU completion. TP can split vocabulary rows. The chunk loop requests intermediate chunk logits when a progress callback is present; this can add output-head work even though only final logits are ultimately needed.

**Likely limits:** CPU allocation/conversion/copy for short inputs; bandwidth and materialization for GPU embedding; weight bandwidth and insufficient M for the single-row vocabulary head. Q8 output weights occupy 562626560 bytes. This is a per-request/chunk boundary cost, not a 43-layer cost.

**Targets:** fused GPU embedding/HC repeat and retuned crossover; avoid unused intermediate logits; persistent embedding scratch where needed. **COMMON.** Keep this below repeated layer work unless host profiles show otherwise. Source: `ds4.c:30891–30980`, `:28266`, `:38544`; `ds4_vulkan.c:16335`.

### 2. HyperConnection pre/post and normalization

Each attention and FFN half-layer calls `metal_graph_hc_rms_scale_project`, then fused split/weighted sum/norm, and eventually HC expand. Thus these costs occur **86 times per physical chunk**.

| Operation | Shape, dispatch and geometry | Materialization / likely limit |
|---|---|---|
| HC normalized projection | `(M,N,K)=(B,24,16384)`, FP16 weights | Default Vulkan folded API is two dispatches: `vk_rms_norm_f16`, grid B, 32 threads; then `vk_matvec_f16x16`, grid `(24,B)`, 32 threads. Writes/reads `[B,16384]` FP16 scratch. **No token tile in this matvec.** Activation bandwidth, weight reload/decode-to-float, small N and wave reduction are candidates. |
| Split + collapse + weighted RMS | `[B,24]` mix plus `[B,4,4096]` residual → split, `[B,4096]` current and normalized rows | One 256-thread WG/token; ~16 KiB `row_shmem` plus small arrays. Thread 0 computes the 4×4 Sinkhorn iterations, then a barrier releases the group. Serial scalar ALU, LDS-limited occupancy and residual traffic. |
| HC expand/residual | Branch result `[B,4096]` + residual `[B,4,4096]` + split coefficients | One 256-thread grid over `B*4096` elements for HC=4; each invocation handles the streams. Attention uses expand; FFN normally uses expand-add to include routed/shared results. Bandwidth and coefficient reuse. |

The default fused split/collapse/norm already avoids a separate global normalization pass. The reference environment path splits these into more operations. The folded HC projection's half rounding is part of the current numerical path: using generic tiled FP16×FP32 multiplication is not automatically an equivalent replacement.

**Targets:** token-tile the FP16×FP16 HC projection or restructure RMS-scale projection while preserving its rounding; distribute the tiny mixing work across lanes if it improves occupancy; reduce unused current-row writes where consumers permit. **COMMON**, including the current Q4 artifact contract. Bigger workgroups/LDS are **UNCERTAIN** without ISA and occupancy evidence. Source: `ds4.c:30980`, `:31412`, `:33166`; `ds4_vulkan.c:9745`, `:12785`, `:12891`; shaders [HC fused norm](../../vulkan/shaders/vk_hc_split_weighted_sum_norm.comp), [FP16×FP16](../../vulkan/shaders/vk_matvec_f16x16.comp).

### 3. Dense attention projections and Q/KV preparation

The verified artifact uses Q8_0 weights and FP32 activations for Q_a, KV, Q_b, output_a and output_b. There is **no Q8 activation packing dispatch** in `matvec_q8_0_common_ex`.

| Projection | Effective `(M,N,K)` | Current dispatch / geometry |
|---|---|---|
| Q_a | `(B,1024,4096)` | One generic Q8 dispatch |
| KV | `(B,512,4096)` | One generic Q8 dispatch, same input as Q_a but separate execution |
| Q_b | `(B,32768,1024)` | One generic Q8 dispatch; TP can use `M=B_rank` |
| Indexer Q, ratio 4 | `(B,8192,1024)` **FP16** | One generic FP16 dispatch; not the Q8 dual path on this artifact |
| Output_a | Eight independent `(B,1024,4096)` products | One grouped Q8 dispatch: Wave32, 2 output rows × 32 tokens, grid `(512,ceil(B/32),8)` |
| Output_b | `(B,4096,8192)` | One generic Q8 dispatch; `[B,8192]` low-rank intermediate |

For generic Q8 and `M>=32`, the current shared API first selects `vk_matvec_q8_0_toktile`: one Wave32 per `(RR output rows, TR tokens)`, defaults `(RR,TR)=(5,12)` when K≥N and `(3,16)` otherwise. The weight decode is outside the token loop. This is a Qwen-developed optimization **already reachable by DeepSeek**, despite its Qwen-named environment variables/logging. Disabling it exposes the older 2×32 tile; M<32 uses the row/token matvec. `DS4_VK_Q8_TILED=0` alone does not disable the newer selector. Output_a and the dual API have separate selectors.

Generic FP16 also uses a 2-output-row × 32-token Wave32 tile at M≥32. Do not conflate it with HC's untiled FP16×FP16 route. The Q8 Q+indexer-Q dual API exists, but its call-site requires both weights to be Q8; the verified indexer Q is FP16, so that fusion is inactive here.

Q/KV preparation after projection consists of fused Q_a/KV weighted RMS (one dispatch, grid `(B,2)`, 128-thread workgroups), head RMS+RoPE (**two dispatches** behind `ds4_gpu_head_rms_norm_rope_tail_tensor:14517`, each a Wave32 WG per query head/token), KV RoPE (one Wave32 WG per KV row), FP8-value round trip (one 64-thread WG/token), and a raw-cache store (256-thread copy grid). The head helper calls ordinary RMS followed by RoPE; the presence of a fused shader elsewhere does not make this entry point fused. The FP8 operation rounds non-rotary values but leaves **FP32 storage**. Q and heads each occupy `[B,32768]` FP32; each costs 128 KiB/token of capacity. Inverse head RoPE adds another dispatch before output_a.

The fused Q_b-to-half/head-RMS/RoPE API attempted by the graph is a Vulkan stub; the live fallback above matters. Output_a already consumes token/group layout directly: `group_tmp` and `low_tmp` parameters are unused by the Vulkan batch implementation, so adding a transpose-elimination campaign here would miss the actual path.

**Likely limits:** a mix of weight/activation bandwidth, Q8 conversion ALU, large register tiles, reduction throughput and occupancy. Dense M is adequate on large chunks; tuning RR/TR can trade weight reuse against register pressure. **COMMON** for the specified Q4 artifact, whose attention weights remain Q8. Cooperative-matrix/WMMA dense work is plausible here but **UNCERTAIN** until the exact DeepSeek shapes, precision contract, staging cost and current device capability are measured. Source: `ds4_vulkan.c:3218–3314`, `:9529`, `:3575`, `:14630`; [Q8 token tile](../../vulkan/shaders/vk_matvec_q8_0_toktile.comp), [grouped Q8 tile](../../vulkan/shaders/vk_matvec_q8_0_groups_tiled.comp).

### 4. Compressor and indexer preparation

Ratio-4 attention compression projects the normalized hidden rows into KV and scores, each `(B,1024,4096)` FP16, then pools overlapping state into 512-wide rows. Ratio-128 uses `(B,512,4096)` for each projection. The ratio-4 indexer has a second compressor: two `(B,256,4096)` FP16 projections, pooled to 128-wide rows. Indexer head weights are `(B,64,4096)` FP16; indexer Q is `(B,8192,1024)` FP16, followed by RoPE and QAT. FP16 model weights do not imply FP16 resident caches: Vulkan keeps compressed attention and index rows in FP32 here.

`ds4_gpu_matmul_f16_pair_tensor` invokes the ordinary matmul twice; its name does not denote one fused dispatch. Each projection is already token-tiled at B≥32.

Fresh compressor execution: two buffer fills for state KV/scores; zero to two set-row dispatches depending on ratio/remainder; one pool dispatch, grid `(ceil(head_dim/256),C_new)` with 256-thread WGs; one weighted RMS dispatch; **C_new separate RoPE dispatches**, each one 32-thread WG for a single compressed row; and one optional FP8 round-trip dispatch for attention compression. Index compression is followed by QAT, with 128-thread WGs. Aligned nonzero chunks use batch/replay helpers; unaligned chunks/prefix capture can fall back to a CPU encoding loop of per-token updates and emitted-row finalization.

Indexer QAT is a 128-element Walsh-Hadamard transform followed by a per-32-element, power-of-two-scaled E2M1 FP4 round trip, with FP32 storage. It operates once on each produced query/index row in these paths; it is distinct from a packed Q8 expert input. Its butterfly/reduction barriers and quantization arithmetic are genuine activation-preparation costs, but removing the transform or its rounding would change model semantics. Likewise attention FP8-value rounding and attention's half-rounded consumption are not interchangeable with an integer-dot activation format.

For a fresh aligned B=1024 chunk, the compressor RoPE loops alone encode:

`20*(1024/4)*2 + 20*(1024/128) = 10400 dispatches`.

The factor two is attention plus indexer compressor on ratio-4 layers. At B=4096 the corresponding count is **41600**. These are source-derived counts, not measured timings, and exclude ordinary Q/KV/head RoPE, other dispatches and submission overhead. A batched strided-position RoPE would reduce these compressor calls to 60 per chunk in this regime. Fusing norm/RoPE/rounding could go further, but is not necessary to remove the host loop.

`ds4_gpu_tensor_fill_f32` submits the active CB with `wait=false` before recording `vkCmdFillBuffer`. Consequently the two state fills in each fresh compressor can split the graph twice. There are 60 compressor instances across the 43 layers for this model; up to roughly 120 such submission boundaries are structurally possible in a fresh chunk, depending on pending work. This is not 120 mandatory CPU waits: the implementation retires asynchronous CBs, and later waits complete them.

**Likely limits:** dense projection cost plus disproportionate CPU encoding/dispatch/submission overhead in the finalization tail; state replay and allocation/view management on unaligned chunks. **COMMON**. The highest-confidence small-scope runtime campaign is batching finalization and recording safe fills in the existing command stream. Source: `ds4.c:31836–32450`; `ds4_vulkan.c:12220–12533`, especially `ds4_vk_comp_prefill_finish:12317` and `ds4_gpu_tensor_fill_f32:2366`.

### 5. Indexer scores and top-k

On fresh ratio-4 prefill, `C=floor(B/4)` and top-k is needed only when C>512: the first fresh threshold is **B≥2052**, not B=2048. Resumed chunks depend on accumulated C, not just chunk length. Indexer state/projections still exist before this threshold because later tokens/decode need that state.

`ds4_gpu_indexer_scores_prefill_tensor` / `...decode_batch_tensor` → `ds4_vk_indexer_scores_batch_impl` computes `[B,C]` FP32 scores from query `[B,64,128]`, index keys `[C,128]`, and per-head weights `[B,64]`. One dispatch tiles 8 tokens × 32 compressed rows with **128 threads**, 20 KiB FP32 LDS arrays for Q/K tiles, and a serial loop over 64 heads. Default staging is half-rounded; quality mode changes this. This is not a single plain GEMM: headwise ReLU and weighted head reduction intervene.

Top-k uses `ds4_gpu_indexer_topk_tensor`: block bitonic sort with the largest selected power-of-two thread count up to 256, then merge dispatches as needed. For C≥256 and top_k=512: `npr=ceil(C/256)`, retained width is C, and merges double the initial 256-wide runs until the width is covered. C=1024 needs one block-sort dispatch plus two merges. Temporary indices use up to `2*B*C*4` bytes. Scores alone use `B*C*4` bytes.

**Likely limits:** indexer ALU, LDS/occupancy, serial head accumulation; sorting/barriers and materialized `[B,C]` arrays for top-k. Current scalar dot loops do not inherit Metal's matrix execution merely by sharing an 8×32 tile shape. **COMMON** opportunities include better head/token distribution and more selective top-k. A matrix-based score implementation is **UNCERTAIN** because it must preserve headwise ReLU/weighting and precision; directly porting Qwen's four-head QSA is inappropriate.

### 6. Attention consumption: the leading COMMON target

All main batch variants eventually reach `ds4_vk_attn_prefill_common`. Default `vk_attn_prefill.comp` dispatches `(B,64,1)` with **one 32-thread WG per (query,head)**. Each lane holds 16 query components and 16 output accumulators; it serially traverses `n_kv+C` keys, computes a subgroup dot reduction, online max/sum updates and output accumulation. Q/K/V are consumed half-rounded, accumulated in FP32, and include per-head attention sinks.

This is M=1 per workgroup over 512-dimensional QK and value operations, despite the large global B. All 64 heads share the same KV rows, but independent workgroups do not explicitly stage/reuse them. Vector loads exist already; scalarizing the diagnosis to “needs wider loads” misses the larger issue.

**Exact avoidable work:** raw key load and dot happen before checking causal/window eligibility. Compressed key load and dot happen before checking the selected-row mask or compressed causal limit. Even masked iterations execute the running-softmax update logic; only the V accumulation is skipped after the score becomes effectively negative infinity.

For a fresh raw-only B≥128 layer, the shader visits `B²` raw keys per head, whereas the number of valid window entries is:

`S_raw = 128*B - 128*127/2`.

Thus the raw-key traversal/QK iteration ratio is **8.53× at B=1024** and **32.50× at B=4096**. This bounds removable raw-loop work, **not whole-kernel or application speedup**. Valid V work remains, compiler scheduling matters, and mixed attention also consumes compressed keys. For a raw+compressed layer the valid average raw count is `S_raw/B`, plus the causally available compressed rows (capped at 512 selected entries for indexed ratio-4 attention).

Indexed attention currently adds **three dispatches** after top-k: ascending ID sort (256-thread WG/token), dense mask initialization to negative infinity, and selected-entry zero scatter (both 256-thread grids), followed by the same attention shader over **all C** rows. `ds4_gpu_dsv4_topk_mask_tensor:13879` is a two-dispatch helper. The sort is not used to directly gather only selected rows. At long context, direct ascending selected-ID traversal would change compressed consumption from C candidate dots to at most 512 per query/head, avoid the `[B,C]` mask, and retain deterministic ascending valid-row order. Preserve causal selection, invalid/tied IDs, raw-ring translation, absolute positions, sink semantics and half rounding. Avoid assuming that skipping every masked iteration is bitwise identical around initial all-masked states; validate the state transition explicitly.

Optional `DS4_VK_ATTN_PREFILL_TILED` selects a 256-thread, 16-query × one-head tile, two queries per Wave32. It is not the default. `DS4_VK_ATTN_SKIP_TAU` selects a separate approximate block-skip route; that is not required for exact eligibility pruning and should not be the first campaign.

**Likely limits:** needless QK/rounding ALU, serial key dependency latency, register occupancy, redundant KV loads across queries/heads, plus bandwidth. For longer contexts, dense masked traversal is a direct algorithmic inefficiency. **COMMON.** First prune exact impossible keys and consume selected IDs; then assess head/query tiling, pipelining, split-key reduction and WMMA with current GFX1103 measurements. The latter can change reduction order and require extra scratch/dispatches. Source: `ds4_vulkan.c:14745–14812`, `:15105–15218`; [attention shader](../../vulkan/shaders/vk_attn_prefill.comp).

### 7. Router and selection

`metal_graph_encode_layer_ffn_batch` → FP16 router projection `(B,256,4096)` → `ds4_gpu_router_select_batch_tensor`. The router uses generic FP16 tiling at B≥32; Qwen's dedicated F32 512-expert router does not execute here.

For ordinary biased routing, selection is four dispatches: softplus-sqrt probabilities (256 threads, vec4 processing), bias-add (256 threads), top-k block sort (256 threads/token for exactly 256 experts, **no merge pass**), and normalized/scaled weights. Including projection gives five dispatches. For the first three hash layers, bias/sort is replaced by hash finalization: probabilities, 256-thread hash-finalize WG/token, then weights, plus projection. Logits/probabilities remain necessary to obtain route weights even with hash-selected IDs.

The weight kernel has **local_size_x=6**, a six-value LDS array and barrier; thread 0 sums and writes the six normalized weights. This preserves a tiny Metal-style threadgroup but uses only six lanes of a Wave32. Hash finalize likewise does very little work across its 256 threads. Bias uses its own `[B,256]` scratch; logits and probabilities are separately materialized.

**Likely limits:** dispatch/materialization overhead and underfilled waves, with some dense projection bandwidth. Selection stays on GPU; there is no mandatory router readback or CPU sort. **COMMON** targets: batch/fuse probability, bias selection and weights with exact tie order and the sqrt-softplus, normalization floor and scale contract; preserve hash routing. Expected absolute value is secondary to attention/MoE until measured. Source: `ds4.c:33238–33282`; `ds4_vulkan.c:13130–13308`; [router weights](../../vulkan/shaders/vk_router_weights.comp), [top-k](../../vulkan/shaders/vk_topk_block.comp).

### 8. Routed MoE gate/up/down

Call chain: `metal_graph_encode_layer_ffn_batch` → `ds4_gpu_routed_moe_batch_tensor` → `ds4_vk_routed_moe_impl`. No host expert loop in the normal resident batch path; GPU `selected[B,6]` resolves expert addresses. TP uses contiguous owned expert ranges and rebased resident addresses.

| Stage | Actual operation | Default geometry / dispatches |
|---|---|---|
| Gate/up | Per selected row: two `(1,2048,4096)` IQ2_XXS × FP32 products | One fused pair/SwiGLU dispatch, grid `(256,B,6)`, 64 threads = two Wave32 groups, 4 output channels per wave / 8 per WG |
| SwiGLU/weight | Clamp and SiLU/gate×up×route weight | Fused into pair epilogue; writes FP32 gate, up and mid `[B,6,2048]` |
| Down + sum6 | Six `(1,4096,2048)` Q2_K × FP32 products, summed to `[B,4096]` | One dispatch, grid `(512,B,1)`, 64 threads, 8 output channels/WG; slots loop **inside** the WG and one final subgroup reduction |

At B=1024 this is 1,572,864 pair WGs plus 524,288 down WGs **per layer**, but only two dispatches. B=4096 multiplies these by four. The default pair is OT-3 (`DS4_VK_MOE_LOAD_MODE=4`): 32-bit halves/bitfield extraction of the IQ2 lookup table and unrolled code. Sum6 keeps its Q2_K decoder. Both already use Wave32; simply requesting Wave32 is not a new optimization.

The pair loads a 32-float activation chunk per lane and shares it across four output channels and gate/up calculations, then decodes each weight row. Across output tiles/experts the same token activation is loaded again. Down loads the weighted intermediate, recomputes its Q2_K affine-correction sums, decodes weights, and loops over six slots. Weight decode is repeated for every routed token. Gate/up loads are scalar 16-bit block-field reads; the activation mapping gives adjacent lanes separate chunks rather than adjacent scalar elements. Wider/coalesced layouts deserve inspection, but historical wide-load and LDS experiments did not establish a universal win.

The default pair writes gate/up diagnostics unconditionally, although normal downstream math consumes mid, not those matrices. Each costs `B*6*2048*4` bytes; together they write **96 KiB/token/layer**, or 96 MiB at B=1024. The allocated routed-down `[B,6,4096]` scratch is not used by fused default sum6; it is still required by the generic API validation/allocation. Releasing unnecessary capacity and removing unnecessary writes are different changes.

**Likely limits:** compressed-weight traffic, IQ2 lookup/sign/scale decode ALU, Q2 affine decode, activation rereads, register pressure, and kernel M=1. There is ample global work at large B; “insufficient M” here means insufficient *reuse per workgroup*, not necessarily too few scheduled waves. Current register counts/occupancy need ISA, not inference from array sizes alone.

**Targets:** quant-independent grouped descriptors and actual token tiles (**COMMON** scheduler); IQ2_XXS/Q2_K decode-once kernels (**Q4-REIMPLEMENTATION** overall); decoder-specific bit/LUT tuning (**Q2-SPECIFIC**); removing unused gate/up stores and routing scratch lifetime cleanup (**COMMON**). Activations should initially retain the FP32 arithmetic contract. Packed Q8 activation reuse is **UNCERTAIN** as a performance/numerical proposal here, not the elimination of an existing repeated quantization.

### 9. Existing expert-major rowlists: what they do and do not solve

`DS4_VK_MOE_ROWLISTS=1` is opt-in, B≥2, up to 256 owned experts, and excluded by the LDS pair option. It performs a device fill, two 256-thread **single-workgroup** count/scan/scatter dispatches, a pair dispatch, a down-partial dispatch, then a slot-order combine: **five compute dispatches plus a fill**, versus two compute dispatches in the default path.

The histogram is implicit in `offsets[e+1]-offsets[e]`; `counts` becomes a scatter cursor. Entries contain token, slot, local expert and weight; `entry_of` maps back to token/slot. Pair and down use 64-thread WGs and 16 output channels per wave (32/WG), grids `(64,6B)` and `(128,6B)`. They still compute **one token entry** per WG. Sorting entries cannot hoist decode out of a token loop that does not exist.

This path reduces activation reloads through wider output tiles and may improve cache locality across adjacent entries. It cannot guarantee one expert read from DRAM: workgroup execution order/cache residency are not contractual, and a full gate/up or down matrix may exceed useful cache capacity. TP still launches the **6B upper-bound grid**, with early-outs beyond `offsets[n_owned]`; “no dead workgroups” in the comment is not literally true of the dispatch. Default TP also has whole-workgroup ownership skips, not necessarily divergent per-lane expert branches.

Down partials add `6B*4096*4` bytes of scratch, plus write/read traffic, and change reduction association from per-lane slot accumulation then subgroup reduction to per-entry reduction then slot sum. Pair's wider output tile also increases live accumulators. These costs must be included in any rowlist comparison. The scratch allocation for `entry_of` is made only when null rather than grown by a tracked capacity; counts/offsets similarly depend on initial ownership. Before extending chunk/ownership variability, explicitly review those capacities/lifetimes. This audit makes no claim that the current fixed-capacity use triggers an overflow.

Sources: `ds4_vulkan.c:13533–13738`; [gather](../../vulkan/shaders/vk_moe_gather_rowlist.comp), [rowlist pair](../../vulkan/shaders/vk_moe_pair_swiglu_ot3_rowlist.comp), [rowlist down](../../vulkan/shaders/vk_moe_sum6_rowlist.comp). The correct next step is to use grouping to create **multi-entry tiles**, not to reimplement a rowlist pre-pass that already exists.

### 10. Shared expert

The FFN macro emits gate `(B,2048,4096)`, up `(B,2048,4096)`, SwiGLU `[B,2048]`, and down `(B,4096,2048)`: **four dispatches**, three Q8_0 matmuls and a 256-thread elementwise activation kernel. Generic Q8 token tiles apply to all three. Gate and up consume the same normalized hidden row but are separate dispatches and materialize separate FP32 outputs. Shared-down-to-half is a Vulkan stub, so the current path writes FP32 `[B,4096]` and combines it in HC expand-add. TP row-splits shared rows where eligible and folds each row into exactly one local routed partial.

**Likely limits:** Q8 conversion and dense GEMM throughput, activation traffic, register occupancy, redundant input passes and intermediate writes. No Qwen-style learned shared gate should be introduced: this is a different model contract.

**Targets:** fused gate/up with shared X preparation and SwiGLU epilogue; preserve full-M token tiling; potentially fuse down with the existing residual/HC consumer if that does not destroy dense reuse. **COMMON** because shared weights remain Q8 in the intended Q4 artifact. Gate/up fusion saves at most one duplicate input preparation/pass plus two intermediate matrices; it does not halve the weight bytes or all arithmetic. Source: `ds4.c:33355–33418`, `:33641–33727`.

### 11. Host, command buffers, temporary storage and synchronization

The ordinary Vulkan pipeline getter requests subgroup size 32 through subgroup-size control; some Qwen-specific APIs explicitly request 64. The DeepSeek kernels here are the Wave32 family. A reported device default of Wave64 is not proof these shaders run Wave64. [vk_pipeline.c](../../vulkan/vk_pipeline.c): ordinary creation around line 100, explicit subgroup variants around 262.

`ds4_vk_dispatch` emits a coarse `ALL_COMMANDS` memory-write → memory-read/write barrier before almost every dispatch; host writes get a separate visibility barrier. This serializes independent operations such as separate projection outputs. A no-barrier helper exists, but most DeepSeek calls use the conservative default. Removing an independent barrier is useful only after checking shared scratch and transfer/TP hazards. Reducing thousands of tiny operations is a stronger first hypothesis than globally weakening barriers.

A useful source-derived dispatch ledger for a resident, uncompressed, non-hash layer at B≥32 is: attention HC pre 3; Q_a/KV/Q_b 3; Q/KV RMS 1; head RMS/RoPE 2; KV RoPE/FP8/store 3; attention 1; inverse RoPE 1; output_a/output_b 2; attention HC post 1; FFN HC pre 3; router projection/selection 5; routed MoE 2; shared expert 4; FFN HC post 1: **32 compute dispatches**. A hash layer removes one. Compression/indexer add their own projections, state/pool/finalization and selection operations, with the C_new RoPE loops dominating the count at large B. This ledger excludes TP, diagnostics, warmup, embedding, output logits, transfers and asynchronous fill-induced submissions; it must not be treated as a universal per-layer trace count.

`metal_graph_prefill_layer_major` forces layer command splits for TP, streaming, stage profiling, throttling, imatrix, B>2048, or a display-progress callback when B≥32. `ds4_gpu_end_commands` submits and waits. In eligible solo cases the host encodes all layers before the final wait, but buffer fills can still submit portions asynchronously. Debug tensor reads and profiling boundaries can add waits; they must be excluded from an authority timing or accounted for separately.

Tensor read/write/host-copy APIs drain active pending GPU work before `memcpy`/`memmove`; `tensor_copy_device` records a device transfer instead. The resident routed path does not inherently copy router IDs to CPU. CPU embedding and final logits are real CPU/GPU boundaries; streaming selected-expert residency can add route readbacks but is a separate mode. Host time also includes tensor-view allocation/free, compressor count arrays, pipeline lookup/first compile, shader recording, scratch growth/retirement, model registration/page residency and TP service scheduling.

Large B has a substantial workspace cost. At B=4096, **each** Q or heads FP32 tensor is 512 MiB; each HC tensor is 256 MiB; routed gate/up/mid are 192 MiB each; routed-down scratch is 384 MiB. Several HC states coexist. Optional rowlist down slots add another 384 MiB. At context 32768, the graph's allocated indexer score and comp-mask arrays scale as `prefill_cap*comp_cap*4` (about 128 MiB each for cap 4096 and comp_cap≈8192), even though per-layer valid C differs. The indexed wrapper can allocate another mask; top-k has its own scratch. These are capacity examples, not a complete peak memory measurement.

**Targets:** batch compressor finalization; safe in-CB fills; reuse correctly sized scratch; remove dead buffers/stores; fuse small producer/consumer operations; only then tune barrier scope and overlap. **COMMON.** More memory on 96+96 GB nodes improves residency headroom but does not increase memory bandwidth or make a large tile automatically efficient. A fully expanded FP16 expert set would be 12 GiB **per layer** (three matrices × 256 experts), so persistent full-model dequantization is inappropriate; bounded tiles/transient representations are the relevant design space.

### 12. TP-EP constraints on the same path

For eligible zero-prefix chunks above the split minimum (normally 32), attention Q_a and KV/compressor/indexer remain replicated; Q_b onward can split query rows. This means Q_a must not be counted as halved. Shared expert rows split similarly. Routed MoE instead uses **expert ownership across all B token rows**. Each expert retains its original m_e on its owning rank; splitting the expert set does not halve m_e. Rank imbalance depends on weighted route frequency and kernel cost, not just the percentage of experts owned.

The attention gate exchanges row halves after output projection; the FFN gate exchanges/combines full-row routed partials, with shared rows included once. For balanced eligible prefill, per-rank outgoing payloads are approximately `B/2*4096*4` and `B*4096*4` per layer, respectively, before padding/protocol effects. At B=4096 this is 32+64 MiB per layer per rank. No wire time is inferred without the actual transport/link measurement. Nonzero-prefix attention need not take the same row split; inspect the predicates before projecting pair speedup from fresh-prefill results.

Vulkan's gate service uses CPU-visible buffers, producer timeline completion, transport and release timelines. `ds4_gpu_tp_big_gate_wait` attaches ordering to subsequent submission rather than simply blocking the encoding thread there; the forced layer-end completion wait remains. Tiny `tp_batch_rows==B` mode can issue routed work per row and a batch gate instead of the normal large-batch path. A future expert scheduler must preserve rebased addressing, absent ownership, deterministic slot combine, and failure propagation. It must not wait on GPU readback just to discover work sizes.

**Targets:** compact owned multi-row work tiles, workload-aware partitioning, and only where profiling warrants it dense partition/overlap changes. Scheduler/ownership work is **COMMON**. Quantized expert arithmetic remains **Q4-REIMPLEMENTATION**. Pair speedup is bounded by the slower rank at each dependent stage, replicated work, and communication; do not assume 2×.

## MoE rows/expert and effective-M analysis

### What can be established without a new run

There is no measured DeepSeek per-layer route histogram in the evidence used here. The table below is an **analytical uniform-routing null model**, not a model observation. Assume each token selects six distinct experts uniformly and selections are independent between tokens. For one expert:

`m_e ~ Binomial(B,6/256)`, `E[m_e]=6B/256`,
`E[active experts]=256*(1-(1-6/256)^B)`.

| B | Mean rows/expert | Expected active experts | Expected singleton experts | Expected experts with ≥2 rows |
|---:|---:|---:|---:|---:|
| 32 | 0.75 | 136.15 | 92.05 | 44.10 |
| 64 | 1.50 | 199.89 | 86.19 | 113.70 |
| 128 | 3.00 | 243.70 | 37.78 | 205.92 |
| 256 | 6.00 | 255.41 | 3.63 | 251.78 |
| 350 | 8.20 | 255.94 | 0.53 | 255.40 |
| 512 | 12.00 | 256.00 | 0.02 | 255.98 |
| 1024 | 24.00 | ≈256 | ≈0 | ≈256 |
| 2048 | 48.00 | ≈256 | ≈0 | ≈256 |
| 4096 | 96.00 | ≈256 | ≈0 | ≈256 |

Real routes can be skewed and correlated; hash layers in particular inherit repeated-token structure. Hot experts can have useful M even at B=128 while many cold experts stay tiny. Conversely, a large average does not guarantee high occupancy in every expert tile. The needed histogram has both **expert counts and routed-row-weighted counts** in bins 0, 1, 2–3, 4–7, 8–15, 16–31, 32–63, 64+, by layer/chunk/rank, with max/p50/p90 and tile padding utilization. Average alone is not a sufficient dispatch policy.

### Answer to the granularity question

For deliberately small B=32–128 chunks, there are indeed few rows per expert on average, and fixed 16/32-row expert GEMMs would waste substantial tail work. Hybrid tiny-row and grouped-tile paths are appropriate candidates. For typical B=512–4096 DeepSeek chunks, available rows per expert are already substantial. **The immediate restriction is that the current kernels do not group those rows computationally.** They retain a matvec-style execution strategy regardless of B. Optional rowlists improve ordering but do not increase per-WG token M.

Increasing effective M should first mean grouping the tokens already present in a layer. Increasing physical B later can reduce weight/setup cost per input token, but also grows Q/HC/scratch, dense masks, the current attention's wasted raw scans, host RoPE dispatch count, and residency pressure. This explains why “raise B” is not an isolated recommendation. Processing multiple MoE microtiles from a larger attention batch is feasible in principle; accumulating across independent chunk/layer boundaries is not a free reorder because attention state and next-layer dependencies constrain it.

### Structural byte and arithmetic ceilings

Each expert has three 4096×2048-equivalent matrices. IQ2_XXS uses 66 bytes/256 weights and Q2_K 84 bytes/256 weights:

- Gate+up: `2*4096*2048*66/256 = 4325376` bytes.
- Down: `2048*4096*84/256 = 2752512` bytes.
- Total: **7077888 bytes = 6.75 MiB per expert**.
- With all three matrices Q4_K at 144 bytes/256 weights: **14155776 bytes = 13.5 MiB**, exactly twice this expert-byte total.

The current logical compressed-weight load volume, before cache effects, is approximately `6B*7077888` bytes/layer. For B=350 this is **14.864 GB/layer**, about **639.133 GB over 43 layers**. Reading each of 256 experts once would be **1.812 GB/layer**, about **77.913 GB/chunk**, a ratio of ~8.2. At B=1024 the analogous ratio is 24. These are logical load/reuse ceilings, not measured DRAM traffic. Tiles of T tokens only reduce weight-load/decode instances toward `sum_e ceil(m_e/T)` matrix equivalents; they do not read each expert just once unless its rows fit the reuse extent. Cache effects may already reduce baseline DRAM traffic.

The nominal FP multiply-add work is `2*3*4096*2048 = 50.33 million FLOPs` per selected expert-row, excluding decode and epilogues. Without reuse, compressed-weight-only arithmetic intensity is ~7.11 FLOP/byte for Q2 and ~3.56 for Q4. With T full rows per tile it could scale roughly with T until activation/output/LDS traffic and execution constraints dominate. These intensities are explanatory bounds, not a roofline prediction for decoder-heavy kernels.

Given measured effective bandwidth `BW`, the appropriate byte-bound lower limit is `bytes/BW`; given measured FP throughput, arithmetic gives another lower limit. No current GFX1103 BW or sustained kernel throughput was measured here, so no absolute millisecond ceiling is assigned. Whole-prefill gain must use the measured stage fraction `f`: stage speedup `s` gives at most `1/((1-f)+f/s)` under an otherwise unchanged schedule.

Activation preparation can be amortized in two ways: reuse existing FP32 tiles across output channels/experts, and, if a new packed representation is justified, prepare X once per token and mid once per routed row rather than once per output tile. The second changes today's contract and requires a quantified rounding/error policy. Weight decode can be amortized without that activation quantization change through token tiles and bounded decoded weight staging.

## Vulkan vs Metal structural differences worth investigating

The current Metal reference is more evolved than a uniform “direct-port” description suggests. Its API names are useful for mapping semantics, not assuming identical implementation.

| Area | Vulkan source today | Actual Metal reference / implication |
|---|---|---|
| Routed prefill | Pair GEMV + sum6 at every B; optional one-entry rowlists | `ds4_metal.m:40670` enables mapped grouped matmul at B≥32 when supported. `metal/moe.metal:8244` fused pair uses **64 output channels × 32 token rows × K-step 32**, shared activation/decoded weight tiles and `simdgroup_multiply_accumulate`. This is real cross-token reuse missing in Vulkan. |
| Fused routed pair | FP32 activation and intermediate; two Wave32 groups | Metal grouped path can use half intermediate and matrix arithmetic; pair fusion has TP ownership restrictions. Copy its scheduler concept, not its precision/ownership assumptions or tile size. |
| IQ2 LUT | Constant-table lookup/32-bit bitfield extraction in OT-3 | Vulkan already removed the older Metal-style per-WG LUT staging. Reintroducing large LDS just because Metal uses it is not a justified campaign. |
| Dense FP16/Q8 | Explicit register token tiles; HC folded projection still GEMV-like | Metal selects batch matrix paths and, where available, newer TensorOps paths; these are not a portable AMD WMMA prescription. |
| Attention | One-wave/query/head scalar online loop; indexed path expands dense mask | Metal has distinct nonvector/vector/long/gathered FlashAttention encoders (`ds4_metal.m:26319–28039`). The raw nonvector path uses 8 query rows, 64-key blocks and 8 SIMDgroups (256 threads), grid `(ceil(B/8),64)`, with FP16 KV staging and mask/block preparation. `metal/flash_attn.metal` uses SIMDgroup matrix multiply and skips fully masked blocks before QK work. Compare total staging/mask cost as well as reuse; do not translate geometry alone. |
| Cache precision | Compressed caches FP32; half rounding in consumers | Apple uses FP16 compressed caches. Vulkan's prior F16 route is deliberately disabled after long-context correctness problems; restoring it needs dedicated validation, not only changing the macro. |
| HC | Two-pass folded RMS/projection plus 256-thread fused collapse | Apple-specific RMS-scale projection call in `metal_graph_hc_rms_scale_project`; Vulkan takes the separate FP16 scratch path. |
| Tiny router work | Six-thread weight WG and thread-0 sum; 256-thread hash WG | Retained tiny-task geometry poorly fills Wave32. Fuse or batch token tasks; expected gain must be measured. |
| Command structure | Coarse Vulkan barriers, fill-triggered submits, layer-end waits | Shared graph boundaries carry Metal-derived policy, but Vulkan CB/queue/timeline costs must be measured independently. API batching does not imply one dispatch or one submit. |

On GFX1103 the useful design question is **how much reuse fits without destroying active waves**. Larger RR/TR raises register demand; larger decoded/shared tiles consume LDS; matrix tiles need sufficient populated m_e. Use a hybrid scheduler, inspect actual generated ISA/VGPRs/spills/LDS, and measure with the model resident. Wider loads must honor 66-byte IQ2 and 84-byte Q2 block alignment. Q4_K has a different 144-byte block layout and affine correction, so it needs separate load/decode work. Do not estimate speed from nominal WMMA peak alone.

## Existing measurements and Qwen lessons

The historical [Phase-5 measurements](../measurements/MEASUREMENTS-2026-08-13-phase5.md), especially §§9.7–9.9, support the importance of reuse and the risks of occupancy changes, but do not describe this current tree or establish 780M timings:

| Historical evidence | What it supports | What it does not support |
|---|---|---|
| Corrected B=1024 profile after early Q8 tiling: attention 51.2 s, routed pair+sum6 30.4 s, output_a 15.5 s, FP16 9.4 s, tiled Q8 11.3 s; aggregate ~118.8 s | Attention and experts were major stages; earlier parser missed compound MoE names | Reusing these percentages after FP16/groups/Qwen-derived changes, or treating this as a current GFX1103 profile |
| Q8 token tile: historical 1024-token wall 151.7→118.7 s | Cross-token reuse produced an end-to-end gain in that configuration | Claiming another identical gain from work already implemented |
| Attention tile: microbench −22.5%, historical model attention −5.1%, wall −1.8% | Reuse estimates alone do not predict full-model results; register/residency effects matter | Proving all future attention tiling or exact sparse pruning is ineffective |
| Large-LDS MoE: historical 3.24 vs 11.19 tok/s regression | Staging can collapse occupancy; validate total costs | Rejecting all small tiles or decoded-weight reuse |

The same historical document contains an earlier incomplete profile and later corrections; the corrected table above is used. Historical interpretations of “latency-bound” and reclaim are hypotheses supported by those runs, not newly verified hardware counters. Frontier measurements in that document include a `--cuda` command and mixed historical context; they are not promoted to current Vulkan authority here.

Qwen's [IQ2 decode-reuse campaign](../handoffs/HANDOFF-2026-09-08-qwen-moe-iq2-decode-reuse.md) measured useful amortization at larger m_e for **IQ2_XS, K=2560, N=640, Q8_K activations**. Current `ds4_vulkan.c:6305` has since moved its default crossover to four rows, and its callers remain shape/type restricted. The inspected Qwen grouped/reuse shaders hoist decoding over token rows; that is the transferable mechanism. The exact decoder, thresholds, integer-dot path, Qwen histogram and historical speedups are not DeepSeek measurements. IQ2_XS is not IQ2_XXS; Qwen IQ4_NL down is not DeepSeek Q2_K or Q4_K down. Qwen recurrent/GDN optimizations have no matching stage in this DeepSeek graph.

### Measurement gaps to close before choosing kernel variants

This is a recommendation for a later campaign, not work executed by the audit. Establish an uninstrumented current-build baseline and low-perturbation GPU timestamps at actual B=128/512/1024/4096 (or deployment-relevant subsets), fresh and resumed contexts, solo and the relevant TP split. Capture effective paths/env, model types, physical chunks, per-layer routing histograms, dispatches/submits/waits, CPU encoding/idle gaps, memory pressure, shader resources and artifact provenance. Do not introduce per-stage completion waits into the authority run.

Reconcile wall time with GPU execution, host encoding and overlap; stage times cannot always be added to wall time. Existing `DS4_VK_TS`, dispatch counters and TP audit support should be checked for query capacity/completeness: compressor dispatch multiplicity makes profiler truncation a real concern. Record missing samples and perturbation. Distinguish fresh ratio-4 top-k activation, ring wrap, unaligned suffix fallback and progress-induced splitting. Do not borrow a Qwen histogram or use a synthetic uniform histogram as the policy authority.

## Q2→Q4 portability table

| Recommendation | Label | Q4 consequence |
|---|---|---|
| Exact window/causal bounds and direct selected-key attention | **COMMON** | Same architecture, keys, masks, head shape and cache semantics |
| Compressor strided-position batch finalization and safe fill recording | **COMMON** | Independent of expert weight encoding |
| Physical chunk/attention-batch/MoE-tile separation | **COMMON** | Same scheduling/dependency problem; optimum B must be retuned for memory footprint |
| Expert histogram, compact work tiles, per-m_e bucketing, ownership | **COMMON** | Descriptors/scheduling reusable; measured routes may differ with Q4 numerics |
| Token-tiled gate/up/down and decode-once/reuse-many implementation | **Q4-REIMPLEMENTATION** | Q4_K decoding/scales/min corrections and arithmetic need their own kernels |
| IQ2_XXS grid/sign/bit extraction, Q2_K affine sums and aligned loads | **Q2-SPECIFIC** | Do not budget this as investment in the Q4 decoder |
| Eliminate unused gate/up stores and redundant capacity | **COMMON** | Apply the same semantic liveness rules to Q4 kernels |
| HC FP16×FP16 tiling, shared Q8 fusion, dense Q8 tile tuning | **COMMON** | Target artifact retains these types; verify inventory before reusing binaries |
| Router fusion, exact hash/top-k semantics and token batching | **COMMON** | Same 256/top-6 architecture and FP16 router contract |
| Q8 activation packing/integer-dot experts | **UNCERTAIN** | New rounding path in DeepSeek; expert consumers additionally need Q4-specific math |
| WMMA/cooperative matrices | **UNCERTAIN** | Needs device/type/precision/tile proof; quantized expert integration is Q4-specific |
| FP16 compressed cache restoration | **COMMON** | Semantics transfer, but existing Vulkan correctness issue makes implementation high risk |
| Fine-grained barriers, scratch reuse, submit/progress policy | **COMMON** | Preserve transfers, host visibility and TP timelines |
| Larger chunks as a standalone speedup | **UNCERTAIN** | Q4 doubles expert bytes here; residency and attention costs may reverse the benefit |
| TP dense repartitioning / overlap | **COMMON** | Same graph dependencies and retained dense types; actual rank/link balance must be measured |

## Ranked optimization backlog

Impact is potential contribution to complete prefill, not a numerical forecast. Complexity/risk are relative engineering assessments. Confidence separates proof of the mechanism from uncertainty about its current wall-time share. Where expected payoff is comparable, COMMON work is preferred.

| Rank | Target / evidence | Expected impact | Complexity | Correctness risk | Q4 portability | Diagnosis confidence |
|---:|---|---|---|---|---|---|
| 1 | Exact attention window/causal pruning and selected-ID consumption; §6 | Very high potential for large B / long context; removes known useless dots and dense mask | Medium–high | Medium: ring, causal, sink, rounding/order | COMMON | High structural; current time share unmeasured |
| 2 | Genuine grouped expert token tiles and reuse, using existing B before raising it; §§8–9 | High potential across prefill, especially m_e≥4–16 | High | High: IQ2/Q2 math, reduction, ownership/tails | COMMON scheduler; Q4-REIMPLEMENTATION kernels | High lack-of-reuse diagnosis; crossover uncertain |
| 3 | Batched compressor finalization plus in-stream fill/submission policy; §4 | Medium–high host/dispatch benefit; tens of thousands of tiny calls removable | Low–medium | Medium: ratio overlap, state positions, ordering | COMMON | High counts; absolute timing uncertain |
| 4 | HC folded FP16×FP16 token tiling; dense/grouped-output tile tuning; §§2–3 | Medium, repeated 86 HC projections plus heavy dense work | Medium | Medium: half rounding/reduction/resources | COMMON | High selector evidence; speedup uncertain |
| 5 | Shared gate/up/SwiGLU fusion and routed intermediate liveness; §§8,10 | Medium bandwidth/dispatch/capacity benefit | Medium | Medium: epilogue/HC arithmetic and diagnostic behavior | COMMON | High extra passes/stores; net gain unmeasured |
| 6 | Decouple useful expert M from physical chunk and retune B after ranks 1–3 | Potentially high, but can regress before traversal/scheduler fixes | Medium–high | High: cache windows, scratch growth, prefix boundaries | COMMON design; UNCERTAIN optimum | High dependency diagnosis; optimum unknown |
| 7 | Router selection/weights fusion and better token packing; §7 | Low–medium overall; clear tiny-kernel overhead | Low–medium | Medium: hash, tie-breaking, normalization | COMMON | High geometry evidence; limited known share |
| 8 | Attention head/query tiles, pipelined loads, split-key or WMMA after exact pruning | Potentially high residual attention gain | High | High for changed reduction/precision | COMMON scheduling; UNCERTAIN kernel payoff | Medium; prior tile underperformed |
| 9 | TP owned-work compaction, measured route balancing, dense partition/overlap | Medium–high only for pair-limited runs | High | High: transport ordering/ownership/duplicate shared rows | COMMON | High replicated-work evidence; deployment-dependent |
| 10 | FP16 compressed-cache repair and precision-efficient attention input preparation | Medium capacity/bandwidth in long context | High given history | High: known previous long-context failures | COMMON | High storage evidence; benefit/correctness unproven |
| 11 | Barrier scope, persistent scratch/views, embedding crossover, unused chunk logits | Low–medium; can grow after major kernels improve | Low–medium | Medium for ordering/lifetimes | COMMON | High mechanisms; profile-driven priority |
| 12 | IQ2_XXS/Q2_K wider loads and decoder instruction tuning without scheduler change | Low–medium; finite value before Q4 | Medium | Medium: misalignment/decoder/compiler behavior | Q2-SPECIFIC | Medium; old variants are not proof on current 780M |
| 13 | Packed activations / integer-dot / expert WMMA as a new numerical path | Unknown, possibly high once m_e is usable | High | High: extra quantization and affine correction | UNCERTAIN; Q4-REIMPLEMENTATION consumers | Low for DeepSeek today |

For every campaign, use current supported semantics as the baseline and charge preparation, padding, materialization and combine costs to the candidate. Exact per-stage parity, full-layer/logit error, route stability, fresh/resumed state and TP ownership are distinct correctness checks. A microbench speedup alone is insufficient. These are acceptance criteria for later implementation work; this audit has not performed that work.

## Top 5 optimization campaigns to do first, in order

1. **Exact attention traversal campaign — COMMON.** Establish its current stage share, then eliminate out-of-window/future-key dots and consume ascending selected compressed IDs directly. Preserve raw-ring, compressor causality, sink and half-rounding semantics; defer approximate skipping and broad WMMA changes.
2. **Grouped routed-MoE reuse campaign — COMMON scheduling, Q4-REIMPLEMENTATION kernels.** Capture actual m_e histograms, create compact owned token tiles with a tiny-row fallback, and amortize IQ2_XXS/Q2_K weight decode across rows already in the chunk. Include metadata, tail padding and down-combine costs; make the scheduler ready for separate Q4_K consumers.
3. **Compressor batching and submission campaign — COMMON.** Replace per-compressed-row finalization with batch operations and avoid unnecessary CB boundaries for device fills, preserving ratio-4 overlap, ratio-128 state and unaligned/resumed behavior.
4. **Dense and HC geometry campaign — COMMON.** Address the untiled folded FP16×FP16 HC projection, then retune the actual DeepSeek Q8/grouped-output/FP16 shapes. Confirm which Qwen-derived tiles already execute; pursue matrix hardware only where total preparation and occupancy costs justify it.
5. **Shared expert and intermediate-memory campaign — COMMON.** Fuse shared gate/up/SwiGLU while retaining token reuse, remove unused routed gate/up stores and dead scratch capacity, and simplify producer/consumer materializations with verified lifetimes and TP shared-row ownership.
