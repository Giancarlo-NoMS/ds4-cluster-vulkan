# AUDIT — Qwen IQ4_NL final ISA gap: DS4 278 µs vs llama 98 µs

**Date:** 2026-09-03 (rev.3 — NUM_ROWS=4 distribution proven K-split/row-replicated with register reuse; 16-lanes/row withdrawn; per-row costs recomputed with reuse; rows4-pipelined PRIMARY, rows1_4blk BACKUP)
**Authority device:** Ryzen 7 8700G / Radeon 780M / GFX1103 / 12 CU / RADV PHOENIX Mesa 26.1.3-arch3.1 / Vulkan 1.4.350 / device 1.4.348 / Wave32 native, Wave64 allowed
**Model:** Qwen3.8-Flash-Next UD-Q2_K_XL (73.44 GiB, 512 experts top-10, 48 layers, gate/up 2560→640, down 640→2560)
**DS4 base:** `c50e4d40` + debug-only `VK_KHR_pipeline_executable_properties` capture instrumentation (env-gated, no shader changed)
**llama.cpp:** `159b74142` + debug-only capture patch (env-gated, `GGML_VK_CAPTURE_IR`, `pipelineExecutableInfo=TRUE` fix)
**Scope:** DATA COLLECTION AND ROOT-CAUSE ANALYSIS ONLY — no production/experimental matvec shader implemented in this task.

**What changed in rev.2 (vs the earlier draft of this same file):**

1. `PIPELINE_IDENTITY_PROVEN` for llama is now **YES with file tie** — real `mul_mat_vec_id_iq4_nl_f32` ISA dumped from a measured 1-token greedy decode, proxy `DS4 F32_W64` removed from all comparisons.
2. Added third pipeline: **fast DS4 dense Q4_K output matvec** (`vk_matvec_q4_k_q8_k_dp4_rows4`, ~76 GB/s) as internal control.
3. **Cache-line accounting rewritten**: simultaneous wave transactions separated from unique footprint; 360-B row = ~6 unique 64-B lines (not 25 DRAM lines); overfetch/DRAM-GB/s claims recomputed without counter-based saturation claims.
4. **Static vs dynamic instruction counts separated**: RADV `VMEM/VALU/SALU/Instructions` are static compiled-code counts; dynamic per-row estimates are now derived explicitly from loop bodies/unroll factors in the real ISA and labeled as estimates.
5. **Barrier count resolved to one number**: final ISA for all three pipelines contains **0 `s_barrier` instructions**; GLSL `barrier()`s are lowered to `s_waitcnt` scheduling (single-wave workgroups). Dynamic `s_barrier` per K=640 row = **0** everywhere. Previous 21/41 figures are withdrawn.
6. Root cause and next-experiment verdicts re-evaluated against the real llama ISA.

**What changed in rev.3 (this commit, same file):**

1. **NUM_ROWS=4 distribution confirmed from the captured NIR/ISA**: K-split / row-replicated (per-thread `temp[1][4]`, `subgroupAdd` per row over 64; ISA groups BB97–BB100 share one activation vector across 4 rows). The rev.2 “16 lanes/row” (naive 64/4 division) is **withdrawn** — threads are not partitioned by row.
2. **Per-row activation/VMEM recomputed with reuse**: llama activation 2560 B per expert-column shared 4 ways → **640 B/row (10 lines)** instead of 2560 B/row (40 lines); unique footprint **(A) ~11 vs (B) ~17** (was ~47); dynamic VMEM/row ~280 (40 wide + 240 narrow) vs ~35 narrow for DS4.
3. **Decision re-taken**: `rows1_4blk` DEMOTED to BACKUP (destroys certain 4× activation reuse for a contiguity gain the winner proves unnecessary); **rows4-pipelined int-dot PRIMARY** (preserves reuse + dot, adds issue width via descriptors and load→wait depth via K×2 unroll).

---

## 0. Executive — measured gap

| path | dispatch shape | slots | geometry | measured (same 780M, same GGUF) | logical weight payload |
|---|---|---|---|---|---|
| **DS4 promoted IQ4 CTRL** `vk_matvec_iq4_nl_q8_0_selected_rows4` | down 640→2560, grid 640×10 | 10 | 32 thr/WG, 4 rows/WG, 8 lanes/row, Wave32, Q8_0 + `dotPacked4x8` + LDS staging | **GPU p50 ~278 µs** (same-session microbench; E2E consistent) | 9.216 MB |
| **llama.cpp real IQ4** `mul_mat_vec_id_iq4_nl_f32` | down `m=2560 n=10 k=640 n_expert=512`, 48 dispatches in 1-token graphs | 10 ids | 64 thr/WG (NIR `workgroup_size 64,1,1`), subgroup 64, F32 direct, `buffer_load`-based, LDS-held dequant table, no `dot` | **~98–99 µs/dispatch** in true 1-token greedy decode (perf logger, see §2.2) | same 9.216 MB logical |
| **DS4 fast control** `vk_matvec_q4_k_q8_k_dp4_rows4` | output 2560→248320, 1 tok | 1 | 32 thr/WG, 4 rows/WG, 8 lanes/row, Wave32, Q8_K + packed dot, LDS 2048 | **~4.69 ms for 357.58 MB → ~76 GB/s** (microbench p50) | 357.58 MB |

Naive logical bandwidth (payload/time, counting each stored byte once):

* DS4 IQ4: 9.216 MB / 278 µs ≈ **33 GB/s**.
* llama IQ4: 9.216 MB / 98.5 µs ≈ **93–94 GB/s**.
* DS4 Q4 output: 357.58 MB / 4.69 ms ≈ **76 GB/s**.

These are **logical** rates, not DRAM rates (see §6 for why dividing by time without counters does not prove saturation). STREAM roof on this APU in the same session: READ ~106–110 GB/s, COPY ~97–98 GB/s.

Prior single-factor negatives still stand (all measured same-session): F32 alone lost, Wave64 alone lost, Wave32 one-row F32 K1/K2/K4/R2 lost, zero-LDS REG/HYB lost, Q8_1/`OpSDot` is not llama's IQ4 path (0 `OpSDot`, F32 fallback proven). Occupancy/VGPR/spills do not explain the losses (all Wave32 variants 64 VGPR/16 SIMD/0 spills).

---

## 1. Method — VK_KHR_pipeline_executable_properties (Plan A, succeeded)

Spec requirements: enable `VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR::pipelineExecutableInfo`, create pipelines with `VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR | VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR`, then query `vkGetPipelineExecutablePropertiesKHR` (name/description/subgroupSize/stages), `vkGetPipelineExecutableStatisticsKHR` (VGPR/SGPR/spills/Code/LDS/Scratch/Subgroups-per-SIMD/Instructions/VALU/SALU/VMEM/SMEM/VOPD/Latency/Inverse-Throughput/VMEM+SMEM clauses/Pre-Sched regs), and `vkGetPipelineExecutableInternalRepresentationsKHR` (NIR/ACO/Assembly, all `isText=1` on RADV 26.1.3).

### 1.1 DS4 instrumentation (debug-only, env-gated, no shader changed)

* `vulkan/vk_setup.h`: added `pfn_pipe_props`, `pfn_pipe_ir`, `capture_internal_reps`.
* `vulkan/vk_setup.c`: enumerate `VK_KHR_pipeline_executable_properties` early; chain `VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR` with `pipelineExecutableInfo=TRUE` into `VkPhysicalDeviceFeatures2`; after `vkCreateDevice` load all three function pointers and set `capture_internal_reps = getenv("DS4_VK_CAPTURE_INTERNAL_REPS")||getenv("DS4_VK_DUMP_ISA")||getenv("DS4_VK_CAPTURE_IR")`.
* `vulkan/vk_pipeline.c`: when capture enabled, set both CAPTURE flags and use `VK_NULL_HANDLE` cache (bypass persisted cache compiled without capture); after creation call `ds4_vk_dump_pipeline_capture()` writing `<name>_<hash>_exec<i>.{props,stats}.txt` + `<exec>.<IR-name>.txt` + `.desc.txt` to `/tmp/ds4-isa` (or `DS4_VK_DUMP_DIR`).
* Verified with standalone `/tmp/test_pipe_exec.c`: 1 executable, `subgroupSize 32`, 26 statistics, 3 IRs (NIR 21275 B, ACO 22511 B, Assembly 24105 B) for the CTRL SPIR-V.

### 1.2 llama.cpp instrumentation (debug-only, env-gated)

llama already advertised `VK_KHR_pipeline_executable_properties` but **never set `pep_features.pipelineExecutableInfo = VK_TRUE`** (default `VK_FALSE`), and only set `eCaptureStatisticsKHR` (never `eCaptureInternalRepresentationsKHR`). Patch (this audit, not upstream):

* Set `pep_features.pipelineExecutableInfo = VK_TRUE` when supported.
* When `GGML_VK_CAPTURE_IR` or `GGML_VK_DUMP_ISA` is set, OR `eCaptureInternalRepresentationsKHR` into both the plain and `Flags2` (64-bit-indexing) pipeline creates.
* After the existing statistics query in `ggml_vk_create_pipeline_func`, when capture env is set and `GGML_VK_CAPTURE_FILTER` (substring) matches or is unset: dump `getPipelineExecutablePropertiesKHR` → `<name>_exec<i>.props.txt` (now also logging `wg_denoms`), re-query statistics → `.stats.txt`, and query internal reps via the **raw C API** (`VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPipelineExecutableInternalRepresentationsKHR`, because this vulkan-hpp version exposes no vector wrapper for that call) with the standard size-query → alloc → fill protocol → `<name>_exec<i>.<sanitized-IR>.{txt,bin}` + `.desc.txt` into `/tmp/llama-isa` (or `GGML_VK_CAPTURE_DIR`). All `mkdir -p`, all behind env checks, all `try/catch`.

Build: `cmake --build build --target ggml-vulkan -j16 && cmake --build build -j16` (one pre-existing `std::copy` `-Wnonnull` warning in unrelated code, no new warnings from the patch).

### 1.3 What was dumped

* **DS4 full microbench with capture** → `/tmp/ds4-isa` (467 pipelines, warm-up + all Qwen shapes).
* **DS4 focused** (`/tmp/dump_iq4_ctrl`, `/tmp/dump_q4` with `VK_NULL_HANDLE` cache, correct `requiredSubgroupSize=32`):
  * `IQ4_CTRL_rows4` = `vk_matvec_iq4_nl_q8_0_selected_rows4.spv` → NIR 21275 B / ACO 22511 B / ASM 24105 B (`_tmp_ds4-isa_IQ4_CTRL_rows4_*`, also `_tmp_IQ4_CTRL_rows4_*` from the Q4 dump run — identical hash `1623798136`).
  * `Q4_FAST_rows4` = `vk_matvec_q4_k_q8_k_dp4_rows4.spv` → NIR 45508 B / ACO 39056 B / ASM 53788 B (`_tmp_Q4_FAST_rows4_*`, `/tmp/Q4_FAST_Assembly.txt`).
* **llama real** (`GGML_VK_CAPTURE_IR=1 GGML_VK_CAPTURE_DIR=/tmp/llama-isa GGML_VK_CAPTURE_FILTER=mul_mat_vec_id_iq4_nl_f32 GGML_VK_PIPELINE_STATS=mul_mat_vec_id_iq4_nl` + real decode, see §2.2):
  * `mul_mat_vec_id_iq4_nl_f32_exec0.{props,stats}.txt`, `.NIR_Shader_s_.txt` (279819 B), `.ACO_IR.txt` (203255 B), `.Assembly.txt` (310913 B) — copied to `docs/measurements/llama-isa-20260903/` with the identity trace log.
  * sha256 (this machine): ASM `1f71294f…`, stats `ab23c79d…`; DS4 CTRL ASM `4ea21303…`; Q4 ASM `65ff5838…`.

Plan B (`RADV_DEBUG=shaders`) and Plan C (binary disassembly) were not needed.

---

## 2. Pipeline identity proof

### 2.1 DS4 promoted IQ4 CTRL — PIPELINE_IDENTITY_PROVEN = YES

* SPIR-V: `vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4.spv` (from `vk_matvec_iq4_nl_q8_0_selected_rows4.comp`), `local_size 32,1,1`, `requiredSubgroupSize=32`, spec hash 0.
* Driver confirms `subgroupSize 32` (§3 table).
* Wrapper: `ds4_gpu_matmul_iq4_nl_q8_0_selected_bases_tensor` (`ds4_vulkan.c:3505`) → `ds4_vk_dispatch(pipeline, &args, sizeof(args), (out_dim+3)/4=640, slot_tokens=10, 1)`, grid 640×10. Microbench `bench_iq4_selected` and real `qwen_vulkan_moe_experts` (48 downs/token) share the same cache key (`spv` pointer + spec hash) → same `VkPipeline`. Microbench log shows `Qwen IQ4_NL selected rows4 Wave32 path active`; GPU timestamps bracket the same `ds4_vk_dispatch`. Stats match the earlier `DUMP_REGS` checkpoint (Code 1632, VGPR 64, SIMD 16). Decode-graph island replay does not cover this matvec (per-layer frame-`cb` dispatch), so no indirection.
* Focused dump compiles the exact SPIR-V with the exact subgroup size and reproduces those stats.

### 2.2 llama.cpp real IQ4 decode — PIPELINE_IDENTITY_PROVEN = YES

Run (same GGUF, same 780M, Vulkan, 1 sequence, greedy, no MTP/speculation):

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
GGML_VK_CAPTURE_IR=1 GGML_VK_CAPTURE_DIR=/tmp/llama-isa \
GGML_VK_CAPTURE_FILTER=mul_mat_vec_id_iq4_nl_f32 \
GGML_VK_PIPELINE_STATS=mul_mat_vec_id_iq4_nl \
GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_FREQUENCY=1 LLAMA_DS4_TRACE=1 \
./build/bin/llama-cli -m .../Qwen3.8-Flash-Next-UD-Q2_K_XL-*.gguf \
  -c 512 -p "Hello" -n 4 --temp 0 --seed 42 -ngl 999 \
  --no-display-prompt -st --reasoning off
```

Trace (saved as `docs/measurements/llama-isa-20260903/llama-trace-identity.log`, 1157 lines):

* `llama_decode() n_tokens=1` public calls; graphs 5/6/7 with `gtype=0 n_tokens=1 n_seq_tokens=1 n_seqs=1` — **true 1-token autoregressive decode** (graphs 1–4 are the 2/9/4-token prompt/prefill markers, graphs 5+ are decode).
* `MUL_MAT_ID dst.ne=[2560,10,1,1] type=f32 | src0(W).ne=[640,2560,512,1] type=iq4_nl | src1(X).ne=[640,10,1,1] type=f32 | src2(ids).ne=[10,1,1,1] type=i32` — down-projection dims for every layer; gate/up are `[640,10,1,1]`/`iq2_xs` in the same graphs.
* Perf logger on the same dispatches (same process, same run): `MUL_MAT_ID_MUL MUL_MAT_ID_VEC iq4_nl m=2560 n=10 k=640 n_expert=512: 48 x ~98–99 µs` (e.g. `48 x 98.809 µs`, `48 x 99.304 µs`, `48 x 98.246 µs`), `MUL_MAT_ID_VEC iq2_xs … 94 x ~54 µs`, dispatches/graph 3956. The dumped pipeline was created during this same model load and its name matches the timed dispatch label.
* Dumped pipeline: name **`mul_mat_vec_id_iq4_nl_f32`**, `subgroupSize 64` (props file), NIR `workgroup_size: 64, 1, 1`, `api_subgroup_size/max/min 64`, creation args `wg_denoms [4,1,1]` (logged in props: `wg_denoms: [4,1,1]`), i.e. 64-thread workgroups, 4 rows per WG by grid decomposition (NOT 64×4 threads — corrected from the previous draft which claimed 256-thread WGs). Specialization: `wg_size_subgroup=64, rm_iq=4` path (`DMMV_WG_SIZE_SUBGROUP`, `SHADER_REDUCTION_MODE_SUBGROUP`); `LDS 1024` (stats) with NIR `shared_size: 64` (table, see §4).
* The captured `Assembly` (310913 B) / `ACO IR` / `NIR` therefore correspond to the pipeline that executed the timed ~98 µs dispatches. No standalone approximation is used anywhere below.

**Result: PIPELINE_IDENTITY_PROVEN = YES for llama** (name + subgroup + workgroup + wg_denoms + dims + perf-logger timing + same-run dump).

### 2.3 DS4 fast control Q4_K output — PIPELINE_IDENTITY_PROVEN = YES

* SPIR-V: `vulkan/shaders/spv/vk_matvec_q4_k_q8_k_dp4_rows4.spv` (from `vk_matvec_q4_k_q8_k_dp4_rows4.comp`), `local 32,1,1`, Wave32.
* Wrapper: Q4_K×Q8_K output path (`out_dim=248320`), microbench `qwen Q4_K x Q8_K output 2560->248320 1 tok: p50 4.693 ms … 76.2 GB/s (357.58 MB)`.
* Focused dump with `requiredSubgroupSize=32` reproduces stats (Code 4164, VGPR 64, LDS 2048, SIMD 16) and 53 KB Assembly. Same SPIR-V/subgroup as the timed dispatch.

The quarantined `DS4 F32_W64` proxy is **no longer used** in any table below.

---

## 3. Resource table — three real pipelines

All numbers are RADV `vkGetPipelineExecutableStatisticsKHR` values (static, see §4 for why they are not dynamic counters). llama local size from NIR (`workgroup_size 64,1,1`); DS4 local sizes from GLSL.

| Resource | **(A) DS4 IQ4 CTRL slow** `vk_matvec_iq4_nl_q8_0_selected_rows4` | **(B) llama real IQ4** `mul_mat_vec_id_iq4_nl_f32` | **(C) DS4 Q4 fast** `vk_matvec_q4_k_q8_k_dp4_rows4` |
|---|---|---|---|
| source | `vk_matvec_iq4_nl_q8_0_selected_rows4.comp` | `mul_mat_vec.comp` + `mul_mat_vec_base.glsl` + `dequant_iq4_nl` (`-DDATA_A_IQ4_NL -DB_TYPE/D_TYPE=float`) | `vk_matvec_q4_k_q8_k_dp4_rows4.comp` |
| local size | 32,1,1 | **64,1,1** (NIR; `wg_denoms [4,1,1]`, i.e. 4 rows per WG by grid) | 32,1,1 |
| rows / WG | 4 (8 lanes/row, `cluster=lane>>3`; lanes partitioned by row) | **4 (all 64 threads collaborate on every row: K-split, row-replicated — per-thread `temp[NUM_COLS][NUM_ROWS]`, `subgroupAdd` per row over 64; see §4.1)** | 4 (8 lanes/row) |
| subgroup (driver) | 32 | **64** | 32 |
| VGPR / SGPR | 64 / 108 | **40 / 108** | 64 / 108 |
| spills VGPR/SGPR | 0 / 0 | 0 / 0 | 0 / 0 |
| LDS / WG | 1024 B | **1024 B** (see §4: dequant table, not activation staging) | 2048 B |
| scratch | 0 | 0 | 0 |
| code size | 1632 B | **21116 B** | 4164 B |
| instructions (static) | 311 | **4085** | 690 |
| branches (static) | 11 | **100** | 6 |
| VALU / SALU (static) | 119 / 73 | **2167 / 320** | 396 / 72 |
| VMEM / SMEM (static) | 12 / 10 | **204 / 67** | 42 / 1 |
| VMEM clause / SMEM clause | 7 / 10 | **61 / 67** | 14 / 1 |
| VOPD | 4 | 0 | 6 |
| latency / inverse-throughput (est.) | 10862 / 1358 | **30677 / 8946** | 11633 / 4567 |
| subgroups / SIMD | 16 | **24** | 16 |
| measured | ~278 µs (9.216 MB) | **~98–99 µs** (same 9.216 MB) | ~4.69 ms (357.58 MB, 76 GB/s) |

What the fast kernels share that the slow path lacks is **not** fewer static instructions (llama has 13× more instructions, 18× more VALU, 17× more VMEM statically) and **not** less LDS (llama ties CTRL at 1024 B; Q4 uses 2× more) and **not** occupancy class alone (CTRL and Q4 tie at 16 SIMD yet differ 33 vs 76 GB/s logical). The differences that survive are in §4–§6: **wide vector VMEM (`b128`), descriptor `buffer_load` vs BDA `global_load`, per-iteration FMA density, and LDS role**.

---

## 4. Hot-K-loop comparison from the real ISA (static vs dynamic separated)

**Method rule used throughout:** RADV `Instructions/VALU/SALU/VMEM/SMEM/Branches` count **static compiled instructions** (every instruction in the binary once, including prologue/epilogue and all unrolled copies). They must **not** be divided by trip count. Dynamic estimates below are obtained by (a) locating the loop backedge(s) and body line ranges in `Assembly`, (b) counting memory/ALU opcodes **inside the body**, (c) multiplying by the architectural trip count (DS4 CTRL 20 blocks/row; Q4 10 blocks/row of 256; llama 8-weight iterations, see below). All dynamic figures are labeled estimates.

### 4.1 Loop bodies and unroll factors (from final Assembly CFG)

* **(A) DS4 CTRL:** 23 BBs, 338 lines. One loop backedge `BB54 -(s_branch)→ BB13` spanning **265 lines** (lines 50–316). Header `BB13: s_cmp_ge_u32 s7,s1; s_cbranch_scc1 BB55` — trip count `blocks_per_row = in_dim/32 = 20`. No unrolling (one block per iteration). Inside the body two GLSL `barrier()`s are present as source but **no `s_barrier` was emitted** (count 0 over the whole binary); synchronization is `s_waitcnt lgkmcnt/vmcnt` around `ds_store/ds_load` (see §5). Prologue stages `s_expert`; epilogue does the single `global_store_b32` per row (4 stores per WG, one per cluster lane 0).
* **(C) DS4 Q4 fast:** 26 BBs, 716 lines. One loop backedge (≈line 690 `→BB1`, body ~676 lines). Trip count `blocks_per_row = in_dim/256 = 10` (256-wide Q4_K/Q8_K blocks). Body contains the `[[unroll]] j+=4` inner expansion: **8 `v_dot4` + 8×(FMA chain)** statically, i.e. one 256-wide block is fully unrolled inside the iteration (8 groups of 32). No `s_barrier` (0 total).
* **(B) llama real — NUM_ROWS=4 distribution (confirmed in captured NIR/ISA, this commit):** 159 BBs, 4247 lines, **six** loop backedges / 6 NIR `div loop {` regions. Provenance chain: create call (`ggml-vulkan.cpp:5555`) passes `wg_denoms {rm_iq,1,1}={4,1,1}` and spec `{wg_size_subgroup16, rm_iq}={64,4}` → shader `constant_id 0/1/2` = `BLOCK_SIZE=64 / NUM_ROWS=4` (`mul_mat_vec.comp:11,90-92`); NIR bakes `workgroup_size: 64,1,1`, `api_subgroup_size 64` (one subgroup per WG). Distribution mechanism (`mul_mat_vec.comp:45,71-92,141-157` + `mul_mat_vec_base.glsl:94-115`): `first_row = NUM_ROWS * (gl_WorkGroupID.x + …)` (4 consecutive rows per WG); per-thread `temp[NUM_COLS][NUM_ROWS]` = **4 accumulators per thread (one per row)**; `col = i*BLOCK_SIZE + K_PER_ITER*tid` with `K_PER_ITER=8` (quant path) — threads are **split over K, replicated over rows**; the `[[unroll]] for n in 0..num_rows` loop reuses the loaded activation vectors `bv0/bv1` for all 4 rows (`iter()`, lines 72–92); `reduce_result` does `subgroupAdd(temp[j][n])` **per (col,row) over all 64 threads**. So: **64 lanes collaborate on every row (NOT 16 lanes/row — the rev.2 “64/4” division was wrong because threads are not partitioned by row)**. ISA proof: the steady-state region contains unrolled 4-row groups `BB97/BB98/BB99/BB100` — BB97 issues `2× buffer_load_b128` (activation, 2×16 B = 8 floats) + row-0 weights (`2× u16 + 1× d16`) + `8× ds_load` + 8 FMA into accumulator `v1`, while BB98/99/100 issue **row-1/2/3 weights + 8 FMA each with ZERO `buffer_load_b128`** (measured census below), i.e. they reuse BB97’s activation registers `v12–v19` (per-row accumulators `v1/v2/v5/v21`). Region census over `BB31` (909 lines, the `num_rows=4` main path; `BB38`/`BB45` are the same pattern scaled exactly 4:2:1 = the `min(NUM_ROWS, stride_d-first_row)` tails in `main()`, never taken when `m=2560`): `b128=8, u16=32, d16=16, ds_load=128, fma/mul=144` = 4 activation groups × 4 rows × 8-weight units. Source-level trip for K=640: `num_iters = 640/(8*64) = 1, +1 (OOB tail, tid<16)` = 2 outer iterations with per-thread OOB masking (`lastiter`), executed through the ×2-unrolled + tail while-loops (`mul_mat_vec.comp:164-260`); the static totals (4085 instr, 204 VMEM, 2167 VALU) sum **all six versioned loops + tails + prologue** (table init `v_mov`+`ds_store_b32` at BB19, descriptor prologue BB24–BB31) — hence 13× CTRL static size does not mean 13× dynamic work. No `s_barrier` (0 total over 4247 lines).

### 4.2 VMEM — widths and roles (static opcode census over the whole binary)

| opcode class | (A) DS4 CTRL | (B) llama real | (C) DS4 Q4 fast |
|---|---|---|---|
| `global_load_*` | 7: `i8×1, u16×2, u8×4` (narrow BDA loads: weight `qs` bytes + `d` halves + Q8 staging) | **0** | 41: `b128×1, i8×8, u8×32` (BDA loads: 128-B Q4 payload chunks + byte nibbles) |
| `buffer_load_*` (descriptor) | 4× `b32` (**kvalues-table** loads via `s_getpc` base, not weights) | **222**: `b128×28, b32×26, d16_b16×56, u16×112` (weights + F32 activation, all descriptor) | 0 |
| `s_load_*` (scalar) | 10: `b32×6, b64×4` (push constants, `expert_bases`, Q8 `d`) | **108**: `b128×38, b256×3` + scalar args (descriptors, strides, `expert_id` table, scales) | 1× `b32` |
| `ds_load / ds_store` | 9 / 7 (`b32/b64`: `sx_q` activation + `sw_qs/sw_d` weight staging) | **448 / 1** (`b32`: **dequant-table lookups**, 8 per 8-weight iter; single table-init store at BB19) | 17 / 9 (`b32/b64/2addr`: 256-B Q8_K activation staging) |
| `s_clause` hints | 3 | **45** | 3 |

Roles:

* **(A)** weights/activation reach VALU **through LDS**: narrow `global_load` → `ds_store` → `ds_load`. The 4 `buffer_load_b32` are the constant-table (`kvalues`) path, not streaming weights.
* **(B)** weights/activation reach VALU **directly as vectors**: `buffer_load_b128` (16 B = 4 F32 activations **or** 32 IQ4 nibbles worth of `qs` halves) + `buffer_load_u16/d16_b16` (2-B scales/nibbles). LDS is **only the 16-entry dequant table** (NIR `shared_size: 64`; `ds_load` offsets `0x0b–0x1f` words; one `ds_store_b32` init; 448 static `ds_load` = 8 lookups × ~56 unrolled copies). No activation/weight staging in LDS.
* **(C)** weights stream as **wide BDA** (`global_load_b128` + byte nibbles for the 128-B `qs` payload), activation stages once per 256-wide block into 2048-B LDS (`ds_store_b32×9`), then 8 `v_dot4` consume it. Same LDS-staging family as (A) but with **32× wider weight granularity** (256 vs 32 weights per iteration) and correspondingly fewer iterations (10 vs 20).

### 4.3 ALU

* **(A)** per block per row: 4-nibble extract (`v_and/v_lshr/v_cndmask`), 4 table loads, pack (`v_perm/v_and_or/v_lshl_or`), **one `v_dot4_i32_iu8`** + DPP clustered reduction (`v_add_nc_u32_dpp ×3`), one `v_cvt_f32_i32` + `v_fma_mix`/`v_fmac` for scale. Static total 1 dot + 3 FMA (rest is address math).
* **(B)** per 8 weights × 1 row: nibble split (`v_and/v_bfe/v_lshr`, 4 bits each), `lshl ×2` to table index, 8 `ds_load` (table floats), `v_mul` (scale `d`) + **7 `v_fmac` + 1 `v_fma_mix`** (8 FMA, one per weight). Four such units (one per row: BB97→`v1`, BB98→`v2`, BB99→`v5`, BB100→`v21`) share **one** activation vector (BB97’s 2×`b128`); each thread holds its 4 units’ partials in `temp[1][4]` until the per-row `subgroupAdd`. Static 840 FMA-bearing ops = ~105 unrolled 8-FMA copies across the 6 versioned loops/tails. Zero `v_dot`.
* **(C)** per 256-wide block: nibble extract (`>>q_shift &15`), 8 `v_dot4` (one per 32-wide group) + `d*dot − minv*mn*xsum` FMA chain (26 FMA-bearing ops static), `v_perm ×31` for packing.

### 4.4 Waiting/stalls visible statically

* All three binaries use `s_waitcnt lgkmcnt(n)/vmcnt(n)` plus `s_delay_alu` and `s_waitcnt_depctr`; **none uses `s_barrier`**.
* **(A)** 23 `s_waitcnt` total; loop body interleaves `s_waitcnt lgkmcnt(0)` (after `s_load`/address math, before `ds_store`), `s_waitcnt vmcnt(0)` (after narrow `global_load`, before `ds_store`), and `s_waitcnt lgkmcnt(3/2/0)` + `s_waitcnt vmcnt(2/1/0)` (around table `buffer_load` + `v_perm` + `v_dot`). Typical gap between issue and wait is **2–6 instructions** — little independent arithmetic is scheduled between a load and its consumer (address math dominates).
* **(C)** 58 `s_waitcnt`; same pattern but with wider loads and 8140477616157072 dots per iteration amortizing the waits.
* **(B)** 272 `s_waitcnt` + **45 `s_clause`** (largest of the three). Hot iteration issues `buffer_load_b128×2` back-to-back (`s_clause 0x1`), then address math (`v_mul_lo_u32 ×18`, `v_add`), then `buffer_load_u16×2 + d16_b16` as a second clause (`s_clause 0x2`), then nibble ALU while VMEM is in flight (`s_waitcnt vmcnt(2)` → nibble `v_bfe/v_and` → `s_waitcnt vmcnt(1)` → more nibble ALU → `ds_load×8` → `s_waitcnt lgkmcnt(0)` → FMA chain → `s_waitcnt vmcnt(0)` before the final `v_fma_mix`). Each wait covers **8–12 independent VALU** (nibble + table-index math), vs 2–6 in (A). The compiler had 8-wide FMA chains to hide latency behind.

### 4.5 Dynamic estimates for one full K=640 output row (explicit method, estimates not counters)

| dynamic quantity | (A) DS4 CTRL (trip 20, 1 blk/iter, 4 rows/WG) | (B) llama real (4 rows/WG, K-split/row-replicated; steady-state unit = 4-row×8-weight group, 80 row-units/row over K=640) | (C) DS4 Q4 fast (trip 10, 1×256-blk/iter, 4 rows/WG) |
|---|---|---|---|
| VMEM (weight+act streaming) | ~7 narrow `global_load` per WG-iter (1 `i8` act-stage + 2 `u16` `d` + 4 `u8` `qs` in the 265-line body) ×20 iters = **~140 narrow loads per WG** → **~35 per row** (each ≤2 B; 4 table `buffer_load` per iter shared, LDS-resident `kvalues`) | per 4-row×8-weight group: 2 `b128` act (shared) + 4 rows × (2 `u16` + 1 `d16`) = 14 loads; ×20 groups per 640-K pass-set (BB31 pattern: 8 `b128` + 32 `u16` + 16 `d16` per 4-row×32-K pass) = **~1120 per WG → ~280 per row, of which ~40 are 16-B vectors** (the rest 2-B). I.e. **~8× more VMEM ops than (A) per row, but activation is vectorized where (A) is byte-wide** | ~4 wide `global_load` per WG-iter (`b128` + 3–4 byte groups covering 128-B `qs`) ×10 iters = **~40 wide loads per WG** → **~10 per row** (each 4–16 B) |
| LDS traffic | ~14 `ds_store`/`ds_load` per WG-iter (body census: 6 stores + 8 loads: 32-B act + 4×18-B weight staging) ×20 = **~280 per WG → ~70 per row** (all staging round-trips on the streaming path) | **~640 `ds_load` per row** (8 table lookups × 80 8-weight row-units; 64-B table, LDS-hit) + 1 init store per WG (amortized). **No activation/weight staging traffic** | ~2 `ds_store`+`ds_load` per WG-iter (256-B act tile) ×10 = **~20–26 LDS ops per WG** → **~5–7 per row** (amortized over 256 weights) |
| VALU (dequant+dot/FMA, excl. address) | ~1 dot + ~2 FMA + nibble/pack ALU per WG-iter (body: 1 `v_dot`, 3 FMA-bearing, 4 `v_perm`) ×20 = **~20 dots + ~40–60 FMAs per WG → ~5 dots + ~10–15 FMAs per row**, plus ~8 narrow ALU per row per block | **~640 FMAs per row** (80 8-weight row-units × 8) + ~3 nibble/table-index ALU per FMA (no dots) | ~8 dots + ~8 FMAs + ~40 nibble/pack ALU per WG-iter → **~80 dots + ~80 FMAs per row** (but each dot covers 4 weights vs (A)’s 4) |
| SALU (address/scales) | body SALU ≈ 73-static-class spread over 20 iters → **~60–80 per WG → ~15–20 per row** (18-B stride `lshl/mul/add`, `expert_bases` select) | ~6–8 per 8-weight row-unit (18-B `mul_lo_u32 ×18`, `add3`, `lshr` lane math) ×80 = **~500–640 per row** (more address work per weight — the price of per-lane block decomposition) | ~4–6 per WG-iter (256-B stride, `q4_k_scale_min`) ×10 = **~40–60 per WG** → **~10–15 per row** (cheapest address path: one 256-B stride per iter) |
| `s_waitcnt` executions | 18 per WG-iter (body census) ×20 = **~360 per WG → ~90 per row** (each covering ≤1 dot/FMA + narrow ALU) | ~6 per 8-weight row-unit ×80 = **~480 per row** (but each covers an 8-FMA chain + 8–12 ALU) | ~10–12 per WG-iter ×10 = **~100–120 per WG** → **~25–30 per row** |
| `s_barrier` executions | **0** | **0** | **0** |

Uncertainty is explicitly ±20–30% (branch-dependent `bases` vs `stride` path in (A); which of the 6 versioned llama loops the timed K=640 dispatch takes — the BB31 `num_rows=4` path dominates since `m=2560` is a multiple of 4). The ordering is robust: **(B) executes several× more VMEM/VALU/SALU operations per row than (A)** — its win cannot be “fewer instructions”.

---

## 5. Barrier count — resolved

* GLSL source counts: (A) 3 `barrier()` sites (1 prologue + 2 in-loop in the posted source; the loop body executes the 2 in-loop sites per iteration); (C) 2 sites (1 + 1); (B) 0 in the hot path (any `barrier` in llama’s file is table-init only).
* **Final ISA counts (`s_barrier` opcode, case-sensitive, over the full binary): (A) 0, (B) 0, (C) 0.** Verified by byte-exact search of the three `Assembly.txt` files (338 / 4247 / 716 lines respectively).
* Reason: all three workgroups are **single-wave** (32 or 64 threads, one wave). ACO lowers wave-local `barrier()` to `s_waitcnt lgkmcnt(0)` (+ scheduling) rather than a hardware `s_barrier`, because no cross-wave synchronization exists. The cost previously attributed to “21/41 barriers” is actually **LDS round-trip latency plus `s_waitcnt` stalls**, not barrier stalls.
* **One number used everywhere in this revision: dynamic `s_barrier` per K=640 row = 0 for all three pipelines.** The remaining synchronization costs are the `s_waitcnt` executions in §4.5 and the LDS store→load forwarding latency (several cycles per block, hidden only if independent ALU exists between them — §4.4 shows (B) has 8–12 such ALU vs (A)’s 2–6).

---

## 6. Lane → memory address map — corrected (transactions vs footprint separated)

Definitions used (kept separate everywhere below):

* **Simultaneous transactions**: distinct VMEM instructions issued by the live lanes of one wave in one logical step (what the memory pipeline must accept/queue together).
* **Unique footprint**: distinct 64-B cache lines covering the bytes the computation needs over the whole K=640 row (what L2/DRAM must ultimately supply, assuming no eviction). A 360-B contiguous extent is **⌈360/64⌉ = 6 unique lines** (7 if misaligned to straddle at either end), regardless of how many times lanes revisit them. Re-touching a resident line is an L0/L1 hit, not a new DRAM line.

L1/L2 line size on GFX1103: 64 B (L2; L0 vector cache line 64 B effective for these accesses). All counts below use 64 B.

### 6.1 (A) DS4 CTRL — 4 rows/WG, 8 lanes/row

* Activation (`Q8_0`, `xb = flat_id*20+block`): lanes 0–31 load `qs[0..31]` of one 34-B block → addresses `base+xb*34+2+lane`, 32 contiguous bytes → **1 unique line per block per WG**, shared by all 4 rows (SIMT broadcast after `ds_store`/`ds_load`). Footprint over 20 blocks: 20 lines per WG → **5 unique lines per row** (680 B/4 rows/64 B, shared).
* Weights (`IQ4_NL`, `row_block = row*20+block`, 18 B each): cluster *c* (row *R+c*) touches `base+(R+c)*360+block*18 … +17`. Per block step the wave issues **4 simultaneous narrow streams** (one per row, each 8 lanes × 2×`u8` + 1 lane `u16 d`), strided **360 B** apart — 4 distinct lines in the worst case (more precisely 4–5 counting straddle, see below). Over the whole row, however, one row’s 20 blocks occupy **one contiguous 360-B extent** → **6 unique lines per row** (7 if the row base is misaligned so the extent straddles; the 18-B internal straddle pattern — offsets mod 64 cycling `0,18,36,54,8,…`, ~25% of blocks crossing a 64-B boundary — affects **which** 6–7 lines, not the count: 20×18 B packed contiguously always fits in 6–7 lines).
* **Corrected numbers:** simultaneous **4 narrow transactions per block-step** (one per row); unique weight footprint **~6 (≈6–7 with misalignment) lines per row**; activation footprint **~5 lines per row (shared)**; combined unique **~11 lines per row**. The previous draft’s “25 lines per row / 100 per WG” counted the same 6 weight lines ~4× (once per block-step revisit) and is withdrawn.
* Efficiency: per block-step each row pulls 18 useful bytes through transactions that fetch 64-B lines: **18/64 ≈ 28% line utilization at the moment of touch**. Over the whole row the same 6 lines are revisited 20×, so the *footprint* efficiency is 360/(6×64) ≈ **94%** — but each revisit that misses in L0 (the wave streams 4 rows × 20 blocks = 1440 B through a 32-thread wave with LDS staging in between) risks re-fetching. Without L0/L1 counters we **do not claim** a DRAM rate; we state both facts: narrow simultaneous transactions + small unique footprint.

### 6.2 (B) llama real — 64 thr/WG, 4 rows/WG, K-split/row-replicated (NOT 16 lanes/row — corrected)

* Distribution (proven §4.1): all 64 threads collaborate on **every** row. Per-thread `temp[1][4]` + `subgroupAdd` per row over 64. There is no lane partition by row; the rev.2 “16 lanes/row” is withdrawn.
* Weights: one row’s 20 blocks are the same contiguous 360-B extent as (A) → **same 6 (≈6–7) unique lines per row**. Access shape per 8-weight row-unit: `2× u16 + 1× d16` narrow descriptor loads, with `col = i*BLOCK_SIZE + K_PER_ITER*tid` (`BLOCK_SIZE=64`, `K_PER_ITER=8`) spreading consecutive threads over consecutive K — i.e. **nearby**, not 360-B-strided. (Exact L2 coalescing width is hardware behavior, stated as capability, not count.)
* Activation (F32 direct, 640 floats = 2560 B per expert-column): per 4-row×8-weight group `2× buffer_load_b128` = 32 B contiguous, issued **once** (BB97) and reused by all 4 rows’ FMA chains (BB97–BB100, §4.1 ISA proof) → **4× register reuse**. Per-row cost with reuse: 2560/4 = **640 B/row = 10 unique lines per row** (not 40 — the rev.2 figure ignored reuse and is withdrawn). Per-WG footprint: 2560 B act + 4×360 B weights = 4000 B.
* Dequant table: 16 floats = 64 B = **1 unique line**, LDS-resident after the single init `ds_store` (NIR `shared_size: 64`; driver reports 1024 B allocation quantum — same 1024 as (A) despite different content, so LDS-byte parity is an allocation artifact, not a design similarity), then 8 `ds_load`/row-unit as LDS hits.
* **Corrected numbers:** simultaneous **~14 VMEM per 4-row×8-weight group** (2 wide act shared + 4 rows × 3 narrow weight); unique footprint **~6 weight + 10 activation (with 4× reuse) + 1 table ≈ 17 lines per row**. Comparison is now **(A) ~11 vs (B) ~17 unique lines per row** — same order of magnitude. The footprint-size argument against (A) is therefore **weaker than rev.2 stated**: (B) wins while touching only ~1.5× the lines, so the mechanism must be transaction shape + latency hiding (§4.4–4.5), not footprint.

### 6.3 (C) DS4 Q4 fast — 4 rows/WG, 8 lanes/row, 256-wide blocks

* Activation (`Q8_K`, 256 int8 + header per block): staged once per block into 2048-B LDS, shared by 4 rows → 10 blocks × ~260 B ≈ 2600 B per WG → **~10 unique lines per WG → ~2.5 per row**.
* Weights (`Q4_K`, 128-B `qs` + 16-B scales/header per 256-wide block): 10 contiguous ~144-B blocks ≈ 1440 B per row → **~23 unique lines per row**, fetched as `b128` + byte groups (wide simultaneous transactions, one 256-wide block per iteration shared across the wave’s 8 dots).
* Combined unique **~25 lines per row** — larger than (A)’s ~11, yet (C) reaches 76 GB/s logical. Footprint size alone does not predict speed.

### 6.4 Explicit answers (corrected)

*Are DS4’s four clusters generating four unrelated transactions?* **YES per block-step** (4 simultaneous narrow streams, 360-B stride). They do **not** generate 4× the unique footprint: all four rows’ extents are each 6-line contiguous runs, just far apart.
*Are llama’s lanes accessing contiguous/nearby weight data?* **YES for weights** (same 6-line extent, nearby per-step decomposition). Its activation accesses are contiguous 32-B halves per group, 10 unique lines per row **with 4× cross-row register reuse**.
*How many cache lines per wave per group-step?* (A) **~4 simultaneous narrow weight transactions + 1 activation line per block-step**; (B) **~14 VMEM (2 wide shared + 12 narrow) per 4-row×8-weight group**; (C) **~4–5 wide transactions per 256-wide block-step**.
*Unique footprint per K=640 row (with reuse):* **(A) ~11 (6 wt + ~5 act), (B) ~17 (6 wt + 10 act + 1 table), (C) ~25–26 (23 wt + ~2.5 act shared).** Overfetch at touch time is narrowest in (A) (≤2 B per narrow `global_load`); (B) amortizes activation with 16-B vectors shared 4 ways; (C) with 16–128-B vectors.
*Are DS4 loads serialized/under-filled?* “Serialized by barriers” is **withdrawn** (0 `s_barrier`); the true effect is **LDS store→load round-trips with 2–6 independent ALU between issue and wait** (§4.4), plus narrow issue width. “Under-filled” holds **per transaction** (≤2 B per narrow `global_load`) but **not per footprint** (94% packed over the row).
*Does the 18-B stride cause pathological fragmentation?* **No, not as a unique-footprint effect** (6–7 lines either way; ~25% of blocks cross a boundary but the extent still fits 6–7). Its cost is **transactional**: it forbids clean 4/8/16-B vectorization of `qs` without byte shuffling, which is why (A) issues byte/halfword loads while (B)/(C) issue `b128`.

**No DRAM-saturation claim is made**: without `L0/L1 hit`, `L2 hit`, `VMEM unit busy`, `VALU util` counters (unavailable in this environment — stated, not invented), logical GB/s is reported as observed time over counted payload bytes, and cache behavior above is address/ISA analysis, not measured hit rates.

---

## 7. Proposed Wave32 mapping re-evaluated (4 clusters × 4 consecutive K blocks, same row)

```
CURRENT: cluster c → row R+c, K block B            (4 rows × 1 block per step)
PROPOSED: cluster c → row R, K block B+c           (1 row × 4 blocks per step, 72 contiguous bytes)
K=640: 5 steps of 4 blocks (0–3, 4–7, …, 16–19).
```

* What the corrected ISA says for/against (with reuse accounted):
  * **For (transactional):** (A)’s per-step cost is 4 narrow simultaneous streams for 4 rows; proposed collapses to one row’s 72-B contiguous extent per step. This matches what the fast designs do per step: (C) one 256-wide contiguous payload; (B) 32-B activation halves + nearby weight halves per group.
  * **For (ALU preserved):** proposed keeps `dotPacked4x8` + Q8_0 (unlike the tested F32_K4 which lost with 12236-B code / 1427 VALU). Static size should resemble (A) (≈1.6–2.5 KB), not (B) (21 KB).
  * **Against/cost (decisive after the reuse correction):** cross-row Q8_0 activation sharing is **destroyed** — today 1 block’s 32 B serves 4 rows (170 B/row over K=640); proposed loads 4 blocks’ 128 B per step per row with no sharing (**680 B/row, 4× the activation traffic**, plus 4× the `sx_q` staging VMEM/LDS pressure). WG count ×4 (640→2560 per slot). Cross-cluster reduction becomes required. And crucially, (B) proves the remap is **unnecessary**: same 18-B strided layout, same 360-B row extent, no K-contiguity remapping — it wins with **vectors + chains + reuse intact**. Paying certain 4× activation traffic to fix a simultaneity pattern the winner doesn’t bother fixing is a bad trade.
  * **What the real llama ISA instead prescribes:** keep the 4-row sharing both winners use — (A)/(C) via LDS staging, (B) via per-thread multi-row accumulators + single shared vector load — while fixing the two proven deficits: **narrow issue width** (byte/halfword `global_load` → descriptor `buffer_load` vectors as in (B)/(C)) and **shallow load→wait cover** (2–6 ALU → K-unrolled chains as in (B)’s 8-FMA groups / (C)’s 8-dot groups).

```
4_CLUSTERS_4_CONSECUTIVE_K_BLOCKS = DEMOTED to BACKUP (was: PROMISING narrowed)

Reason: the reuse correction (§6.2) removes its premise. It trades certain
4× activation traffic (170→680 B/row) and 4× WG count for a contiguity gain
the real llama ISA proves unnecessary (same 18-B/360-B layout wins without
remap). Keep as fallback only if the primary below fails AND shows
weight-simultaneity (not latency cover) as the limiter.
```

---

## 8. Exact IQ4_NL block layout and decode comparison (unchanged facts, corrected costs)

Native block 18 B: `u16 d` @+0 (F16 scale via `unpackFloat2x16`), `u8 qs[16]` @+2, two nibbles per byte (`w[2i]=qs[i]&15` low, `w[2i+1]=qs[i]>>4` high), 32 weights via `kvalues[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}`, final `w = d*kvalues[nibble]`.

* **(A)** per block per row: 2 narrow `qs` bytes + `d` half staged via LDS; nibble extract over `value=sublane*4+k` (4/iter); 4 table `buffer_load`; pack to `qpack/xbits`; **1 `v_dot4` + DPP clustered-add over 8**; single FMA with `f16(sw_d)*f16(sx_d)`. Dynamic ≈ §4.5 row.
* **(B)** per 8 weights: 2 `u16` + 1 `d16` descriptor weight loads; `v_bfe/v_and` nibble split; `lshl×2` table index; **8 LDS table `ds_load`**; `v_mul` (d) + **8 chained `v_fmac/mix`** with F32 `buffer_load_b128` activations. Zero dots. Dynamic ≈ §4.5 row.
* **(C)** per 32 weights within a 256-block: `>>q_shift&15` nibble + `sx_q` LDS act; pack; **`v_dot4` per group (8 per 256-block)** + `d*dot − min*mn*xsum` FMAs.

Is llama’s decode “cheaper”? **No — it executes more per row** (§4.5: ~640 FMAs vs ~20 dots + ~40–60 FMAs; ~280 VMEM vs ~35 narrow + table loads; ~500+ SALU address ops vs ~15–20). Its per-transaction widths are larger (16-B act vectors shared 4 ways) and its per-wait ALU cover is deeper (8-FMA chains).

---

## 9. Root-cause classification (revised against real ISA)

| Finding | Verdict | Evidence / limit |
|---|---|---|
| DS4 CTRL ~278 µs vs llama ~98–99 µs per down dispatch (same payload, same GPU) | PROVEN | Same-session DS4 microbench GPU p50 + llama perf-logger `48 x ~98–99 µs` in 1-token graphs (§2) |
| Gap not explained by VGPR/spills/SIMD class | PROVEN | (A) 64/16/0, (C) 64/16/0 yet 33 vs 76 GB/s logical; (B) 40/24/0. Same Wave32 class spans 2.3× logical rate |
| F32 alone / Wave64 alone / Wave32-one-row alone / K4-ILP alone / Q8_1 explain the win | DISPROVEN (each) | Tested variants lost (§0); (B) is F32+Wave64 yet DS4’s own F32+Wave64 lost; (B) uses 0 dots |
| (A)’s 4 clusters issue 4 simultaneous narrow weight streams (360-B stride) per block-step | PROVEN | GLSL `row*20+block` + final ISA narrow `global_load` census + §6.1 |
| 18-B stride causes large unique-footprint fragmentation | DISPROVEN | 360-B extent = 6–7 unique lines regardless; straddle only selects which 6–7 (§6) |
| Dynamic `s_barrier` count (21 or 41) explains serialization | DISPROVEN | Final ISA: 0 `s_barrier` in all three binaries (§5); GLSL barriers lower to `s_waitcnt` |
| (A) pays LDS staging round-trips with shallow independent ALU between issue and wait | STRONGLY SUPPORTED | Loop-body inspection: 2–6 ALU between load and `s_waitcnt` + `ds_store→ds_load` per block (§4.4–4.5); no counters to prove stall fraction, hence not PROVEN |
| (B) wins via wider per-transaction vectors + deeper FMA chains hiding waits + intact 4× activation reuse, despite more total ops and larger footprint | STRONGLY SUPPORTED | `b128×28` + 8-FMA chains + 45 `s_clause` + 8–12 ALU per wait + BB97→BB98-100 register reuse (§4); larger footprint (~17 vs ~11) and higher static/dynamic counts rule out “fewer ops/lines” as the mechanism; without `VMEM-busy/VALU-util` counters the stall-hiding fraction stays SUPPORTED, not PROVEN |
| What (C) shares with (B) against (A): wide weight vectors per step + high FMA-per-wait density, not small footprint or fewer ops | STRONGLY SUPPORTED | (C): `b128` + 8 dots + 26 FMA static, trip 10, 76 GB/s at ~25 unique lines/row with *more* LDS than (A) (§3–§4, §6.3) |
| Outstanding-VMEM / coalescing / barrier-serialization as previously stated (“4× lines”, “28% vs 94% efficiency”, “21 barriers”) | DISPROVEN as stated; replaced by §4–§6 | Old claims divided static counts by trips and counted revisits as new lines; corrected above |
| rows4-pipelined int-dot (reuse-preserving, deeper cover) is the right next experiment | PROMISING (§7, §11 PRIMARY) | Preserves the 4× activation reuse both winners use; targets the proven deficits (narrow issue + shallow 2–6-ALU cover); bounded VGPR/grid risk; judged on load→wait distance + waits/row |
| rows1_4blk (1 row/WG, 4 consecutive K blocks) | BACKUP — demoted (§7) | Destroys certain 4× activation reuse (170→680 B/row) + 4× WGs for a contiguity gain (B) proves unnecessary on the identical 18-B/360-B layout |

---

## 10. Explicit answer (revised)

```
WHY_LLAMA_IQ4_IS_~3X_FASTER = "
Same payload (~9.2 MB logical), same GPU, ~2.8x time (278 vs ~98 us).
It is not fewer instructions, fewer lines, less LDS, or better occupancy:
llama executes MORE per row (~280 vs ~35 streaming VMEM ops, ~640 vs ~5 FMAs
equivalent dots, ~500 vs ~20 SALU address ops), touches SOMEWHAT more unique
lines per row (~17 vs ~11, extra F32 activation at 4× reuse), and reports the
SAME LDS bytes as DS4 (1024, an allocation quantum over a 64-B table vs real
staging) with LOWER VGPR (40 vs 64).

What differs in the real ISA:
(a) Transaction shape. DS4 issues 4 simultaneous narrow BDA global_loads per
block-step (one 18-B row-stream per cluster, 360-B stride, <=2 B each) then
round-trips them through LDS (ds_store->ds_load) with only 2-6 independent
ALU before s_waitcnt. Llama issues descriptor buffer_loads per 8-weight step
(2x16-B activation vectors + 3 narrow weight halves), indexes 8 table floats
from an LDS-resident 64-B dequant table, and fires an 8-deep FMA chain per
step (45 s_clause hints, 8-12 ALU per wait). DS4-Q4-fast, the internal control
at 76 GB/s, agrees: wide b128 weight vectors + 8 dots per step, not small
footprint (it touches ~25 lines/row with 2 KB LDS).
(b) Synchronization. All three final binaries contain ZERO s_barrier
instructions; GLSL barrier()s lower to s_waitcnt scheduling on these
single-wave workgroups. DS4's tax is LDS forwarding latency exposed by
shallow cover, not barrier stalls (21/41 figures withdrawn).
(c) The 18-byte stride is not a footprint pathology (360 B = 6-7 lines either
way). Its cost is vectorization: it forces DS4's byte/halfword issue while
llama/Q4 use 16-B vectors around it.

Hence 33 vs ~93 logical GB/s without any DRAM-saturation claim: DS4 keeps the
memory pipeline fed with narrow, LDS-dependent issues separated by short
waits; llama/Q4 keep it fed with wide, chain-covered issues. Counters
(L0/L1 hit, VMEM-busy, VALU-util) would be needed to convert this STRONGLY
SUPPORTED mechanism into PROVEN.
"
```

---

## 11. Decision: rows4-pipelined/int-dot PRIMARY, rows1_4blk BACKUP (NOT implemented)

**Primary: rows4-pipelined int-dot (`vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2`)** — keep everything proven: Wave32, **4 rows/WG** (activation reuse intact: 170 B/row), Q8_0 + `dotPacked4x8`, LDS staging layout, grid 640/slot, clustered-DPP reduction. Change only the K-loop:

* Unroll **K×2 blocks per iteration** (10 steps for K=640): issue both blocks’ loads up front (weight `qs`/`d` + `sx_q` staging for 2 blocks), then 2× (extract → pack → `v_dot4` → DPP `subgroupClusteredAdd`) with **two live `block_sum` per lane**, one FMA-scale each, accumulating 2 blocks per row per step. Optionally pipeline the staging (double-buffer `sx_q`/`sw_qs` ping-pong) so step *i+1*’s VMEM issues before step *i*’s `ds_load` consumers.
* Widen weight issue within the same mapping: descriptor `buffer_load` (`u16`→`dword`/`dwordx2`) for the per-cluster 16-B `qs` payload where alignment permits (mirrors (B)’s descriptor path and (C)’s `b128` habit); keep the `d` scalar path.
* Why this is the minimal justified step: it preserves the asset both fast designs keep (**4× activation reuse** — LDS-shared here as in (C), register-shared in (B)) and attacks exactly the two proven deficits — **narrow issue** (§4.2) and **shallow 2–6-ALU cover** (§4.4, now ~doubled per step with 2 dots + 2 reductions in flight). No WG-count change, no reduction change, no quantization change. VGPR risk is bounded (K×2 adds ~8–12 live VGPR over today’s 64; spill/occupancy gated by `DUMP_REGS`: must stay 64 VGPR / 0 spills / 16 SIMD; fall back to K×2-with-temporary-reuse if pressured).
* Judge by **load→wait distance + `s_waitcnt` executions per row** (target: ~2× independent ALU per wait, ≤2/3 the waits/row of CTRL) and same-session p50, not footprint. Gates: SPIR-V `OpSDot` present, `Workgroup ≤1024 B`; RADV `VGPR 64 / 0 spills / 16 SIMD`, code ≈2–3 KB; microbench p50 <0.90×CTRL with p95 sane; `EXPERT_ROUTER_REDUCE_ONLY 43/0` + `15480/0` bit-exact; `Hello -n 8` stream identical.

**Backup (demoted): `rows1_4blk`** — Wave32, 1 row/WG, 4 consecutive K blocks/step, Q8_0 + dot. Revisit only if the primary fails *and* profiles show weight-simultaneity (not cover depth) as the limiter. Known certain costs if revived: 4× activation traffic (170→680 B/row), 4× WG count, new cross-cluster reduction.

**Smallest probe (optional precursor, one-variable): address-width-only** — exact CTRL mapping, only swap per-lane byte `global_load`s for coalesced descriptor `buffer_load` per cluster (16-B `qs`). If p50 moves, issue-width is confirmed independent of unrolling; fold into the primary.

*No code for any of these was written in this task.*

---

## 12. Reproduction

```sh
# DS4 CTRL + Q4 fast focused dumps
cc -o /tmp/dump_q4 /tmp/dump_q4.c -lvulkan -lm
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json /tmp/dump_q4  # -> _tmp_Q4_FAST_rows4_*.txt, _tmp_IQ4_CTRL_rows4_*.txt
# DS4 full capture
rm -rf /tmp/ds4-isa && mkdir -p /tmp/ds4-isa
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json DS4_VK_CAPTURE_INTERNAL_REPS=1 DS4_VK_DUMP_DIR=/tmp/ds4-isa ./tests/test_qwen_vk_microbench

# llama real capture + identity trace (same run provokes both)
rm -rf /tmp/llama-isa && mkdir -p /tmp/llama-isa
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
GGML_VK_CAPTURE_IR=1 GGML_VK_CAPTURE_DIR=/tmp/llama-isa GGML_VK_CAPTURE_FILTER=mul_mat_vec_id_iq4_nl_f32 \
GGML_VK_PIPELINE_STATS=mul_mat_vec_id_iq4_nl \
GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_FREQUENCY=1 LLAMA_DS4_TRACE=1 \
./build/bin/llama-cli -m .../Qwen3.8-Flash-Next-UD-Q2_K_XL-*.gguf -c 512 -p "Hello" -n 4 \
  --temp 0 --seed 42 -ngl 999 --no-display-prompt -st --reasoning off 2>&1 | tee /tmp/llama-trace-identity.log
ls -lh /tmp/llama-isa/  # mul_mat_vec_id_iq4_nl_f32_exec0.{props,stats,NIR_Shader_s_,ACO_IR,Assembly}.txt
```

Driver check: `vulkaninfo --summary | grep -i pipeline.*executable` → `pipelineExecutableInfo = true`; `vulkaninfo | grep VK_KHR_pipeline_executable_properties`.

---

## 13. Artifact ledger

* This file (rev.3, in place).
* DS4 focused: `_tmp_ds4-isa_IQ4_CTRL_rows4_{Assembly,ACO_IR,NIR_Shader(s)}.txt` (24/22/21 KB, hash `1623798136`), `_tmp_Q4_FAST_rows4_*` (54/39/46 KB); `/tmp/dump_q4.c`, `/tmp/dump_iq4_ctrl.c`, `/tmp/ds4-isa/` (467-pipeline full capture).
* llama real: `docs/measurements/llama-isa-20260903/mul_mat_vec_id_iq4_nl_f32_exec0.{props.txt (subgroup 64, wg_denoms [4,1,1]), stats.txt (40/108/21116/1024/24/4085/2167/320/204/67), Assembly.txt (310913 B, 159 BBs, 0 s_barrier), ACO_IR.txt, NIR_Shader_s_.txt (workgroup 64,1,1, shared 64)}` + `llama-trace-identity.log` (1-token graphs 5–7, `48 x ~98–99 µs`, 3956 dispatches/graph). sha256: ASM `1f71294f…`, stats `ab23c79d…`.
* Patches (debug-only, env-gated, shaders untouched): DS4 `vulkan/vk_setup.{h,c}` + `vulkan/vk_pipeline.c`; llama `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (`pipelineExecutableInfo=TRUE`, capture flags, raw-C IR dump) on top of the pre-existing `LLAMA_DS4_TRACE` instrumentation.
* Mesa proof: `vulkaninfo --summary`, `mesa 26.1.3-arch3.1`.

*Central goal (revised): real ACO/RDNA ISA for the measured DS4 IQ4, llama IQ4, and fast DS4 Q4 kernels is in hand; the previous coalescing/barrier story is corrected to transaction-shape + chain-depth hiding (strongly supported, counters needed for proven); only then is the narrowed mapping experiment justified.*
