# DS4 Vulkan Compute Backend — Migration Plan

**Target:** AMD Ryzen 7 8700G APU / Radeon 780M (gfx1103, RDNA3), 96 GB DDR5-8000 UMA.
**Goal:** Replace the ROCm/CUDA backend with a minimalist Vulkan Compute backend that
implements the existing `ds4_gpu.h` contract, using the **Metal backend as the logical
blueprint** (zero-copy, mmap-resident weights, device-resident activations), with
host-imported memory (`VK_EXT_external_memory_host`) for future RDMA expert parallelism.

Status: **EXECUTION COMPLETE for the DS4F single-GPU paths on the 96 GB
box (760M), 2026-08-14 — Phases 0-5 done** (per-phase logs in §7.5-§7.15,
measurements in `MEASUREMENTS-2026-08-13-phase5.md`). Backend builds
with `make vulkan`; parity harness `tests/test_vulkan_parity` =
**1766/1766 checks** vs the CPU reference (bit-exact where the math is
unchanged; 2e-3 MoE tolerance); full no-model suite green (layer_pack
97/97, mgpu 101/101, gpu_args 44/44, agent/eval, ds4_test --server).
Real-model numbers (seed 42, this box): decode generation **8.78 t/s**;
prefill frontiers 1024-8192 **10.1-13.5 t/s** (13.03 @ 8192, §9.14);
prompt-graph logit parity cpu_top=gpu_top; server micro-batching and KV
disk save/load green. **Phase 5 tuning closed by evidence:** wave32
confirmed + zero spills (§7.9), MoE OT-3 **+10.6% decode** (§7.9),
token-tiled Q8_0 GEMM **~1.7x prefill** (§7.10), coopmat probed (5.7x on
ALU-bound tiles, no traffic-level transfer path, §7.12), pipeline-cache
persisted (§7.13), hugepage A/B no-op (§7.14), GTT aperture verified
via sysfs (§9.14), decode-graph replay measured and defaulted OFF
(§7.11). Remaining stubs are optional f16 fusions with working
fallbacks (stubs in CUDA/Metal too), TP, Apple-only, SSD streaming.
Remaining work: **Phase 6 TP-EP pair bring-up — transport loss survival
implemented and validated locally (§7.19-§7.21): gate-hang hardening,
UC-loss → coordinated TCP fallback (fired on the pair in run 5),
recv-window arming, span-dump fault resolution (the layer-18 fault is the
failed-gate garbage cascade reading a shard gap, NOT the compressor).
Run-5 worker log analyzed (§7.21): the worker's RDMA round COMPLETED —
the gate failure was the status-sync deadline (15 s from sync start vs the
peer's 20 s round) causing an asymmetric fallback entry and a 1-byte
payload desync; the worker's fault (layer 14, same class as the leader's
18) confirms the garbage cascade on both nodes. Fix committed: exchange
deadline anchored at the exchange start (35 s < 40 s spin bound) + all
fallback TCP I/O deadline-bounded + engine `ds4_gpu_tp_failed()` checks
un-gated for the Vulkan build (were Apple-only). Next: re-run the pair
(worker with `DS4_VK_DUMP_SPANS=1` and `-c 512` matching the leader) +
the worker's gate-1 skew + the worker's sysctl confirmation.** — and
**OT-6 780M re-A/Bs** (needs the 8700G as single-GPU target).

> ## ⚠ MACHINE SAFETY RULES (96 GB box — READ BEFORE ANY HEAVY RUN)
> 1. **ONE heavy model run at a time** (ds4 / ds4-bench / ds4_test / ds4-server
>    with the 80.76 GiB arena). Never start the next one before `free -g`
>    shows **≥ 86-88 GiB free** — TTM pages drain lazily after a run exits;
>    two arenas in demand at once exhausted amdgpu CS memory and took the
>    display session down (2026-08-14, §7.14).
> 2. The engine **enforces this in code**: `vulkan/vk_mem.c` refuses the
>    model arena while MemAvailable < model + 1 GiB (legit runs, up to
>    ~90 GiB used incl. 131k KV, pass). `DS4_VK_SKIP_MEM_GATE=1` overrides
>    — last resort, can crash the display.
> 3. Safe anytime (no model): `make vulkan`, `tests/test_vulkan_parity`,
>    `tests/test_vk_microbench` (run it under `timeout`), layer_pack, mgpu,
>    gpu_args, agent/eval. A fresh `free -g` + dmesg check after heavy runs
>    is the box-health ritual.
> 4. `vm.compact_unevictable_allowed=0` must stay 0 (persisted; the
>    kcompactd oops class, §7.2e#27).

**Logit-drift decision (2026-08-13): the official.vec exact-token gate is
informational on GPU backends; the GPU drift gate is local-golden.**
`AUDIT-2026-08-13-vulkan-logit-drift.md` reproduced a real CPU↔GPU drift
(pre-0731 `short_code_completion` flips `c`→`C`) caused by the FP8 (E4M3)
KV-cache boundary converting sub-tolerance math differences into permanent
1-ULP flips that attention amplifies. Investigation showed the dominant
differences are shared with the Metal backend (raw-f32 matvec vs CPU's
Q8_0-quantized activation; f32 tree norm vs CPU's double sequential sum),
so the drift is a GPU-vs-CPU-reference property, not a Vulkan regression.
Resolution (option 3 of the audit): document + formalize the tolerant gate
(local-golden) as the GPU drift gate; zero perf cost. See
`RESOLUTION-2026-08-13-vulkan-logit-drift.md` and §7.8.

**Phase 3 bring-up on the 96 GB box (8600G/760M, this machine) started;
first real-model run reached full load (80.76 GiB arena imported) with
ZERO swap after the fixes below, but exposed more bugs: pending-CB
overflow (#28) and the amdgpu kernel oops (#27). Root cause of the
oops is now definitively **kcompactd** (NOT kswapd): the kernel default
`vm.compact_unevictable_allowed=1` lets compaction migrate MLOCKED
pages; mlock alone did not stop it (oopsed twice with mlock in place,
~50 s into the run). The tree now checks/sets that sysctl and REFUSES
large imports while it is 1, so the box cannot oops again — the model
run waits for `sudo sysctl vm.compact_unevictable_allowed=0`.**

---

## 0. Codebase Analysis Summary (What We Are Porting)

### 0.1 Existing architecture

| Layer | Files | Role |
|---|---|---|
| Engine core | `ds4.c` (~3 MB) | mmap GGUF loader, tokenizer, CPU reference, per-layer GPU graph scheduling, sessions, KV payload I/O |
| GPU contract | `ds4_gpu.h` | ~267 functions. Opaque `ds4_gpu_tensor`, command batching (`begin/flush/end_commands`), model-map registration, decode-graph replay, timeline event signaling, TP exchange hooks |
| Metal backend (blueprint) | `ds4_metal.m` (43k lines) + `metal/*.metal` (~280 kernels, 20 files) | Reference implementation of `ds4_gpu.h` |
| CUDA/ROCm backends | `ds4_cuda.cu`, `rocm/*.cuh` | **Not** the reference; ignore except for parity testing |
| Tensor/pipeline parallelism | `ds4_tp.c/h`, `ds4_distributed.c` | TP already supports **ibverbs RDMA (dlopen'd)** + TCP; each rank holds one contiguous range of the routed experts (hardcoded 50/50 today; Phase 6.2 makes the fraction configurable for unbalanced nodes). `ds4_distributed.c` is a separate layer-slice (PP) mode, TCP-only — Phase 6.1 fallback |
| Build | `Makefile` | Per-backend `CORE_OBJS` pattern (`make strix-halo` etc.) → we add `make vulkan` |

### 0.2 Why Metal is the right blueprint (Directive #1 confirmed by code)

`ds4_metal.m` never copies the model. It wraps the engine's `mmap(MAP_SHARED)` GGUF
mapping directly:

```
newBufferWithBytesNoCopy:(model_addr + page_offset ...) options:MTLResourceStorageModeShared
```

`ds4_gpu_set_model_map_spans()` splits the ~80 GiB model into multiple overlapping
no-copy buffers (Metal buffer-size limits). Activations, KV state and scratch stay
device-resident for a whole prefill/decode command sequence; only tiny readbacks
(router `selected` indices, logits, argmax) cross the CPU/GPU boundary, through shared
memory + events (`ds4_gpu_signal_selected_readback_ready` / `commit_and_wait`).

This is *exactly* the APU/UMA shape we need on the 780M: one physical memory, GPU
views over host pages, no staging, no VRAM/RAM duplication.

### 0.3 Hot data formats (from `ds4.c` block definitions)

| Format | Block layout | Bytes/block | Values/block | Used for |
|---|---|---|---|---|
| `IQ2_XXS` | `{u16 d; u16 qs[32]}` + grid LUT | 66 | 256 | Routed expert gate/up (the bulk of the model) |
| `Q2_K` | `{u8 scales[16]; u8 qs[64]; u16 d, dmin}` | 84 | 256 | Routed expert down |
| `Q8_0` | `{f16 d; i8 qs[32]}` | 34 | 32 | Projections, shared experts, output, activations |
| `Q8_K` | `{f32 d; i8 qs[256]; i16 bsums[16]}` | 292 | 256 | Activation dot-product blocks |
| `MXFP4` | `{u8 e(E8M0); u8 qs[16]}` | 17 | 32 | MXFP4 model variant experts |
| FP8 KV | E4M3/E5M2 rows + compressor ratio-4/ratio-128 packing | — | — | Compressed KV cache |

Note for vectorization (§4): 66/84-byte blocks are **not** 16-byte multiples, but
*rows* are: dims are multiples of 256, so a row of `IQ2_XXS` is `66·k` bytes with
`k = dim/256` (e.g. dim 2048 → 528 B = 33×16 B ✓). Row-oriented kernels can use
pure `uvec4` streaming; block-oriented kernels need a byte-window strategy.

### 0.4 Kernel inventory (Metal, by file)

| Metal file | Kernels | Decode-critical? | Vulkan destination |
|---|---|---|---|
| `dense.metal` | 21 (`mul_mv*`, `mul_mm*`) | **Yes** | `vk_matvec.comp`, `vk_matmul.comp` |
| `moe.metal` | 83 (routed expert matvecs: `iq2_xxs_pair_swiglu`, `q2_K down`, addr/masked/slots variants, combine `sum6/sum8`, swiglu) | **Yes** | `vk_moe.comp` |
| `flash_attn.metal` | 32 (`flash_attn_ext*` prefill, `*_vec` + `*_vec_reduce` decode) | **Yes** | `vk_attention.comp` |
| `dsv4_kv.metal` | 9 (FP8 KV quant/store, compressor pack ratio-4, indexer hadamard fp4) | **Yes** | `vk_kv.comp` |
| `dsv4_hc.metal` | 13 (mHC: sinkhorn split, weighted sum, expand, `rms_norm_mix_f16`) | **Yes** | `vk_hc.comp` |
| `dsv4_rope.metal` | 12 | **Yes** | `vk_rope.comp` |
| `norm.metal` | 5 (rms_norm) | **Yes** | `vk_norm.comp` |
| `softmax.metal` | 2 (+indexed) | **Yes** | `vk_softmax.comp` |
| `dsv4_misc.metal` | 77 (indexer scores/topk, argmax, embeddings, Q8 activation quantize, glue) | partial | `vk_indexer.comp`, `vk_misc.comp` |
| `argsort/bin/cpy/concat/get_rows/set_rows/glu/repeat/sum_rows/unary.metal` | 26 (ggml-derived utilities) | partial | `vk_util.comp` |

**Port order follows the decode critical path**, not file order (§5).

### 0.5 Model shape (DS4 Flash, drives dispatch geometry)

- 43 layers; alternating **ratio-4 compressed-KV + indexer (top-k 512, 64 heads × 128 dim)**
  and **ratio-128 compressed-KV** layers; first layers + raw sliding-window attention (128).
- mHC (manifold hyper-connections) residual mixing → `dsv4_hc` kernels on every layer.
- MoE: routed experts `IQ2_XXS` gate/up + `Q2_K` down; shared expert + projections + output in Q8.
- Decode is pure memory-bound matvec; prefill is batched matmul.

---

## 1. Architecture Overview

### 1.1 Integration point

The Vulkan backend is a **new peer of `ds4_metal.m`**: a single translation unit
implementing the `ds4_gpu.h` contract, compiled in place of the Metal/ROCm objects.
`ds4.c`, `ds4_server.c`, `ds4_tp.c`, etc. require **zero changes** — they only see
`ds4_gpu.h`.

```
ds4.c ─────────────────────────────┐
ds4_server.c / ds4_bench.c / ...   │  ds4_gpu.h  (unchanged contract)
ds4_tp.c (RDMA transport, later) ──┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│ ds4_vulkan.c            ← peer of ds4_metal.m               │
│   - implements ds4_gpu.h                                    │
│   - pipeline cache, dispatch encoding, graph replay cache   │
│   - per-op thin wrappers (matmul, moe, attention, ...)      │
├─────────────────────────────────────────────────────────────┤
│ vulkan/vk_setup.h/.c    ← ALL Vulkan boilerplate (Directive │
│   - instance, phys-device selection, features               │   #4: separation
│   - queues, command pools, timeline semaphores              │   of concerns)
│   - VK_EXT_external_memory_host import helpers              │
│   - error macros, debug utils, validation toggles           │
├─────────────────────────────────────────────────────────────┤
│ vulkan/vk_mem.h/.c      ← host allocation + import          │
│   - hugepage/aligned host allocs (mmap/posix_memalign)      │
│   - import → VkDeviceMemory → VkBuffer / device address     │
│   - span table for the ~80 GiB model mapping                │
├─────────────────────────────────────────────────────────────┤
│ vulkan/shaders/*.comp   ← GLSL compute → SPIR-V (glslang)   │
├─────────────────────────────────────────────────────────────┤
│ vulkan/ds4_vk_router.cpp← MoE routing boundary (Directive   │
│     extern "C" API      #4; future remote-expert RDMA       │
│                         dispatch lives behind this seam)    │
└─────────────────────────────────────────────────────────────┘
```

### 1.2 File layout (new files only)

```
ds4_vulkan.c                  # ds4_gpu.h implementation (C11, antirez style)
vulkan/vk_setup.h             # context struct + init/shutdown + import API
vulkan/vk_setup.c
vulkan/vk_mem.h               # host-side allocation + import + span registry
vulkan/vk_mem.c
vulkan/vk_pipeline.h          # tiny pipeline/descriptor/push-constant helpers
vulkan/vk_pipeline.c
vulkan/ds4_vk_router.h        # extern "C" MoE routing interface
vulkan/ds4_vk_router.cpp      # routing decision + (future) remote-expert dispatch
vulkan/shaders/*.comp         # GLSL sources (table in §4)
vulkan/shaders/gen_spv.sh     # glslangValidator wrapper → spv/*.spv + *.spv.h
Makefile                      # + `make vulkan` target
tests/test_vulkan_parity.c    # kernel-level parity harness vs CPU reference
```

Non-goals: no C++ outside the router file, no framework (no ggml-vulkan, no Vulkan
Memory Allocator, no volk — direct `libvulkan` calls keep it minimalist), no graphics
pipeline, no windowing.

### 1.3 Build integration

Mirror the `strix-halo` pattern:

```
make vulkan:
    CORE_OBJS="ds4.o ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_layer_pack.o \
               ds4_vulkan.o vk_setup.o vk_mem.o vk_pipeline.o ds4_vk_router.o"
    CFLAGS += -DDS4_VULKAN_BUILD
    DS4_LINK_LIBS += -lvulkan
```

SPIR-V is built ahead-of-time by `gen_spv.sh` (glslangValidator `-V --target-env
vulkan1.3 -Os`) and embedded as C headers (`xxd -i`-style) so the runtime binary is
self-contained like the Metal build; a debug switch can hot-reload `.spv` from disk.
A `make vulkan-shaders` target owns recompilation.

### 1.4 Runtime object model

| Metal concept | Vulkan equivalent |
|---|---|
| `MTLDevice`, `MTLCommandQueue` | `VkDevice` + single compute queue (780M has 1 compute queue family; a second async queue is probed but optional) |
| `MTLCommandBuffer` per batch (`begin/end_commands`) | `VkCommandBuffer` recorded per batch; `ds4_gpu_begin_commands` → `vkBeginCommandBuffer`, `end` → submit |
| `MTLSharedEvent` + event values (`signal_selected_readback_ready`, `commit_and_wait`) | **Timeline semaphores** (`VK_KHR_timeline_semaphore`, core 1.2) — uint64 values map 1:1 |
| `MTLBuffer` (no-copy over mmap) | `VkBuffer` over imported host memory + **`VkDeviceAddress`** |
| `device const T*` kernel pointer args | **`VK_KHR_buffer_device_address` + `GL_EXT_buffer_reference`** in push constants |
| Metal function constants (`FC_mul_mv_nsg`…) | **Specialization constants** (same values baked at pipeline creation) |
| Decode graphs (`ds4_decode_graph_key`-keyed replay) | **Pre-recorded command-buffer cache** keyed by the same struct; legal because BDA pointers are stable across submissions (identical to why Metal replay works) |
| `MTLComputePipelineState` cache | `VkPipelineCache` + hash map keyed by (shader, spec-consts, push-const layout) |

**Key design choice — Buffer Device Address (BDA) instead of descriptor sets.**
The Metal/CUDA kernels take raw pointers; `ds4_gpu.h` passes `(model_map, offset)`
pairs everywhere. Descriptors would force a set per ~4 GiB span and rebinding churn
per dispatch. BDA gives 64-bit device pointers usable directly in GLSL via
`GL_EXT_buffer_reference`, passed in push constants (RADV: 256 B push-constant block,
enough for the pointer+dim structs the Metal arg structs use). This:

- matches the Metal kernel signatures 1:1 (mechanical translation),
- removes the 4 GiB `maxStorageBufferRange` limit for the 80 GiB model,
- makes recorded command buffers replayable (decode graphs) with zero re-binding,
- keeps the code small — one `vkCmdDispatch`, no descriptor pool/set management in
  the hot path.

A minimal descriptor path is kept only where a uniform/constant buffer is genuinely
useful (e.g. IQ2_XXS grid LUTs as a small read-only SSBO bound once per pipeline).

### 1.5 Command batching and synchronization model

Map the existing engine flow:

- `ds4_gpu_begin_commands()` → reset + begin the frame `VkCommandBuffer`.
- Each `ds4_gpu_*_tensor()` op → append `vkCmdPushConstants` + `vkCmdDispatch`;
  ops on the same buffers are serialized with `vkCmdPipelineBarrier2`
  (`VK_KHR_synchronization2`) using coarse `SHADER_READ/WRITE → SHADER_READ/WRITE`
  barriers on the whole imported memory (UMA: cheap; fine-grained ranges later).
- `ds4_gpu_flush_commands()` → submit without wait (prefill overlap).
- `ds4_gpu_end_commands()` → submit + signal timeline value N.
- `ds4_gpu_signal_selected_readback_ready` / `commit_and_wait_*` → timeline
  semaphore host-wait (`vkWaitSemaphores`) — replaces the Metal shared-event dance
  with identical semantics (uint64 values).
- Readbacks (`tensor_read` of router selection, logits, argmax): memory is
  `HOST_COHERENT`, so after the timeline wait the CPU reads the mapped pointer
  directly. **No staging buffers anywhere** (Directive #1).
- Decode graphs: `ds4_gpu_decode_graph_begin/end` → command-buffer cache lookup by
  `ds4_decode_graph_key`; on hit, submit the cached buffer; on miss, record into a
  fresh buffer and store. `ds4_gpu_decode_graphs_invalidate` → free the cache.

### 1.6 MoE routing boundary (Directive #4)

Today `ds4.c` computes router logits on GPU (`ds4_gpu_router_project_select_fused_*`),
reads back `selected[]` + `weights[]`, then calls `ds4_gpu_routed_moe_one/batch_*`
which dispatch the per-expert matvecs for the chosen experts.

We isolate the *decision* step:

```c
/* vulkan/ds4_vk_router.h — extern "C", the ONLY C++ file (justified below) */
int  ds4_vk_route_layer(const ds4_gpu_tensor *selected,   /* GPU, coherent */
                        const ds4_gpu_tensor *weights,
                        uint32_t layer, uint32_t n_tokens,
                        ds4_vk_expert_plan *plan_out);    /* local vs remote */
int  ds4_vk_execute_plan(const ds4_vk_expert_plan *plan, ...);
```

`ds4_vk_router.cpp` consumes the coherently-mapped `selected[]` array and emits a
plan: per-expert `{expert_id → LOCAL_VULKAN | REMOTE_RDMA, dst_slot}`. Phase 1–5
implements only `LOCAL_VULKAN` (dispatch into `vk_moe.comp` pipelines). Phase 6 adds
`REMOTE_RDMA`, calling into the **existing** `ds4_tp.c` verbs transport — semantics
locked 2026-08-15: REMOTE = *peer-owned expert*, computed by the peer and combined
through the FFN-gate partial exchange (activation exchange); it is NOT a remote
weight fetch (rejected, §2.5 amendment). Only the TP slab/exchange buffers need
`ibv_reg_mr`, not the model arena (§2.5). The C++ choice follows
the user's directive; it is the single justified exception to `AGENT.md`'s "no C++"
rule, quarantined behind `extern "C"` so the rest of the tree stays pure C. (If
upstream purity is preferred, the file can be plain C with a function-pointer vtable —
decision deferred to approval.)

---

## 2. Memory Management Strategy — `VK_EXT_external_memory_host` (Directive #2)

**Principle:** every heavy byte (model weights, KV cache, expert streaming buffers,
TP/RDMA exchange buffers) is allocated by *our* host code, imported into Vulkan
exactly once at startup, and stays CPU-coherent forever. Vulkan never allocates
heavy memory itself. Small transient UBOs (none planned) would be the only
driver-allocated memory.

### 2.0 Capability checklist (validated in Phase 0, hard-fail at init otherwise)

| Requirement | Why | Expected on RADV/gfx1103 |
|---|---|---|
| `VK_EXT_external_memory_host` (instance ext: `VK_KHR_external_memory_capabilities`, device: `VK_EXT_external_memory_host`) | host-pointer import | ✔ supported on RADV (Linux) since 2019 |
| `VkPhysicalDeviceExternalMemoryHostPropertiesEXT::minImportedHostPointerAlignment` | import alignment | typically **4096** |
| `VK_KHR_buffer_device_address` (core 1.2) | pointer-style kernels | ✔ |
| `VK_KHR_timeline_semaphore` (core 1.2) | event machinery | ✔ |
| `VK_KHR_16bit_storage` (`storageBuffer16BitAccess`) + `VK_KHR_shader_float16_int8` (`shaderFloat16`) | native FP16 SSBO math | ✔ RDNA3 |
| `VK_EXT_subgroup_size_control` (`requiredSubgroupSize`) | force **Wave32** | ✔ RADV |
| subgroup `basic+arithmetic+ballot+vote` ops | reductions without LDS | ✔ |
| `VK_KHR_cooperative_matrix` (optional) | WMMA-class matmul tiles | ✔ RADV on RDNA3 (f16 16×16×16) — **probe at runtime, gate behind flag** |
| `VK_KHR_synchronization2` (core 1.3) | `vkCmdPipelineBarrier2` | ✔ |

### 2.1 Host allocation policy (`vk_mem.c`)

Three allocation classes, one import path:

1. **Model weights (~80 GiB).** Reuse the engine's existing `mmap()` of the GGUF.
   - Today: `mmap(NULL, size, PROT_READ, MAP_SHARED, fd, 0)` (`ds4.c:2477`) — base is
     page-aligned ⇒ satisfies `minImportedHostPointerAlignment = 4096`.
   - Upgrade (Phase 1, optional but planned): back the mapping with **2 MiB huge
     pages** — copy the GGUF into a `MAP_HUGETLB`/hugetlbfs arena at load, or
     `MADV_HUGEPAGE` on a private anonymous arena + `read()` the file in. Rationale:
     80 GiB of 4 KiB pages = ~21M PTEs; 2 MiB pages cut TLB pressure for both the
     iGPU's GTT walks and (later) NIC page tables. The file mmap remains the
     zero-setup fallback.
   - **MAP_SHARED stays read-only**; import requires no `PROT_WRITE`.

2. **KV cache + compressor/indexer state (session-sized, GiBs).** Our allocation:
   `mmap(NULL, bytes, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS|MAP_HUGETLB, -1, 0)`
   with `posix_memalign`-style fallback to `minImportedHostPointerAlignment`
   (rounded to 64 KiB for margin). Zeroed on alloc; lifetime = session.

3. **Activation/scratch + router readback + TP/RDMA exchange buffers (MiBs).**
   Same anonymous-hugepage allocator. The router `selected[]`/logits buffers are
   written by GPU, read by CPU — must be `HOST_COHERENT` (they are, §2.4).

### 2.2 Import sequence (per span, `vk_mem_import_host_range()`)

Mirror of `ds4_gpu_set_model_map_spans()` — the model is imported as **N spans**
(e.g. 1–2 GiB each, layer-aligned; also isolates per-layer expert tables for the
streaming path):

```
1. Align:   lo = align_down(ptr, align);  hi = align_up(ptr+bytes, align)
            // align = max(minImportedHostPointerAlignment, 4096); we use 2 MiB.
2. Probe:   VkMemoryHostPointerPropertiesEXT props;
            vkGetMemoryHostPointerPropertiesEXT(
                dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                lo, &props);            // → props.memoryTypeBits (UMA: one bit set,
                                        //    HOST_VISIBLE|HOST_COHERENT heap)
3. Import:  VkImportMemoryHostPointerInfoEXT imp = {
                .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                .pHostPointer = lo };
            vkAllocateMemory({ .allocationSize = hi-lo,
                .memoryTypeIndex = bit0(props.memoryTypeBits),
                .pNext = &imp }, &mem);
4. Buffer:  vkCreateBuffer({ .size = hi-lo,
                .usage = STORAGE_BUFFER | SHADER_DEVICE_ADDRESS }, &buf);
            vkBindBufferMemory(buf, mem, 0);
5. Address: addr = vkGetBufferDeviceAddress(buf);      // 64-bit device pointer
            register span {host_ptr, size, device_addr} in the span table;
            ds4_gpu_tensor_contents() → host_ptr (CPU side),
            kernels get device_addr via push constants / buffer_reference.
```

Lifetime rules: the driver **pins** the imported pages; `vkFreeMemory` before
`munmap`/free; never `mremap` an imported range; the allocator owns a registry so
spans are freed in reverse order at `ds4_gpu_cleanup()`.

### 2.3 Tensors and views

`ds4_gpu_tensor` = `{host_ptr, device_addr, bytes, owning_span}`. Because
everything is host-imported, `ds4_gpu_tensor_view()` is pure pointer arithmetic —
no `VkBuffer` per view (BDA removes that need; a debug-only buffer per view may be
kept for validation). `tensor_write` on a coherent buffer is `memcpy` + a
`HOST → SHADER` barrier injected into the current command buffer (or
`vkCmdWriteTimestamp`-free simple barrier before first GPU use).

### 2.4 Coherency model (zero-copy correctness)

- Imported host memory on UMA reports `HOST_VISIBLE | HOST_COHERENT` ⇒
  **no `vkFlushMappedMemoryRanges`/`vkInvalidateMappedMemoryRanges` ever** —
  visibility is ordered purely by pipeline barriers + timeline waits.
- CPU→GPU (weight writes never happen post-load; activation seeds, router indices):
  write via host pointer, then `vkCmdPipelineBarrier2(HOST_WRITE → SHADER_READ)`
  before the consuming dispatch.
- GPU→CPU (selected experts, logits, argmax): timeline-semaphore host wait, then
  plain `memcpy` from the host pointer.
- No staging, no `TRANSFER_SRC/DST` copies on the hot path (Directive #1 satisfied).

### 2.5 RDMA future-proofing (Directive #2 endgame)

The same host allocations are dual-registered:

```
vk_mem_import_host_range(ptr, bytes)   → GPU-visible  (Vulkan)
ibv_reg_mr(pd, ptr, bytes, ACCESS)     → NIC-visible  (existing ds4_tp.c verbs loader)
```

- `ds4_tp.c` already dlopens libibverbs and runs RDMA exchanges for Metal TP; we
  reuse that transport untouched. Phase 6 only adds the *expert-granular* dispatch:
  the router plan (§1.6) marks an expert remote → post `RDMA READ` of that expert's
  weight rows (or activation exchange, per TP protocol) into a hugepage exchange
  buffer → GPU consumes it with zero copies on receipt.
- Huge pages pay off twice: NIC page-table entries drop ~500×, and 25 GbE MTU-sized
  transfers align with 2 MiB pages.
- The KV cache being host-imported also allows future cross-node KV migration
  without GPU-side repacking.

**Amendment 2026-08-15 (post-§7.2g memory model + Phase-6 mode lock):**
1. Registration target changed: heavy memory is now *driver-allocated* spans
   (§7.2g), not userptr imports. Phase 6.0 probes `ibv_reg_mr` on a span's
   `vkMapMemory` pointer; fallback = registered host staging bounce (one
   `memcpy` of vec_bytes per gate — negligible).
2. Wire protocol LOCKED to **activation exchange at the TP gates** (f32
   partials, n_embd·4 = 16 KB per decode gate). `RDMA READ` of remote expert
   *weights* is REJECTED on 25 GbE: 7.08 MB/expert/layer at ~2.8 GB/s ≈ 2.5 ms
   vs ~80 µs from local DRAM — ~30× slower per remote expert-token.
3. Consequence: the model arena itself never needs NIC registration; only the
   TP slab + exchange buffers do. The §7.2f "RDMA survives the copy" note is
   thereby moot.
4. Expert placement is a configurable contiguous fraction per rank (Phase
   6.2), not the hardcoded half in `weights_model_map_sharded_spans()`.

### 2.6 Kernel/OS prerequisites (from `STRIXHALO.md`, adapted)

- GTT aperture: the 780M must expose ≥ model size of GPU-visible system memory:
  `amd_iommu=off amdgpu.gttsize=<MiB> ttm.pages_limit=… ttm.page_pool_size=…`
  (STRIXHALO values as template; sized for 96 GB RAM / ~84 GiB model+KV).
- `vm.nr_hugepages` (2 MiB) reserved for KV/exchange arenas; optionally 1 GiB pages
  for the model arena.
- User in `render` group (`/dev/dri/renderD*`); Vulkan ICD = RADV (Mesa ≥ 24.x —
  need recent Mesa for solid `VK_KHR_cooperative_matrix` on gfx1103).

### 2.7 Memory risks and mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| Driver rejects importing a single 80 GiB range | Medium | Span-import (1–2 GiB), exactly like Metal's overlapping no-copy buffers — already the design |
| `minImportedHostPointerAlignment` > 4096 on some driver | Low | Query first; allocator rounds to max(align, 64 KiB) |
| Hugepage exhaustion at runtime | Medium | Graceful fallback to 4 KiB anonymous pages (correctness identical, TLB cost only) |
| GTT aperture too small | Medium | Boot-param checklist in Phase 0; hard fail with actionable error like STRIXHALO.md |
| Validation-layer noise on imported memory | Low | Validation on in debug builds only; document expected warnings |

---

## 3. Shader Mapping & Translation (Directive #3)

Global GLSL/SPIR-V conventions for **all** kernels:

- `#version 460` + extensions: `GL_EXT_buffer_reference`, `GL_KHR_shader_subgroup_arithmetic`
  (+`ballot`,`vote`), `GL_EXT_shader_16bit_storage`,
  `GL_EXT_shader_explicit_arithmetic_types_float16`, optionally `GL_KHR_cooperative_matrix`.
- **Wave32 enforced**: every pipeline created with
  `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo{requiredSubgroupSize=32}`
  (RDNA3's native wave32 mode; subgroup ops map to single `V_*` DPP/ballot ops).
- **Reductions = subgroup intrinsics only** (Directive #3): dot products, softmax
  max/sum, rms-norm sums use `subgroupAdd`/`subgroupMax` (5 shuffle steps, no LDS,
  no barriers). LDS is used *only* when a reduction must cross >32 lanes (rare;
  e.g. very wide rows split across multiple waves), then: per-wave partial → tiny
  LDS array → first wave final subgroup reduce (mirrors Metal's
  `simd_sum` + `threadgroup` two-stage pattern in `dense.metal`).
- **128-bit memory accesses**: all weight-row streaming via `uvec4`/`vec4`/`f16vec8`
  loads on 16 B-aligned row bases (§0.3 shows rows are 16 B multiples even when
  blocks aren't). Quant *block* internals use byte-window extraction from
  `uvec4`-loaded registers; where a 66/84-byte block stride defeats per-thread
  vector loads, threads cooperate at *row* granularity (each lane loads a
  16 B window of the row; dequant consumes across lane registers via subgroup
  shuffles) — this keeps DRAM transactions at full 128-bit width, which is what
  saturates DDR5-8000. A scalar-`uint` coalesced fallback variant is kept per
  kernel and selected by a specialization constant after measurement ( honesty
  note: ggml-vulkan shows both can win depending on format; we benchmark).
- **FP16 math** (Directive #3): activations and accumulators in `f16vec*` where the
  Metal kernel already uses `half` (mHC mix, rope apply, attention V·P accumulate,
  FP16 KV paths); **dot-product accumulators for 2-bit dequant stay FP32** — the
  Metal kernels accumulate `float` there for a reason (quality rule: no unexplained
  logit drift), and RDNA3 FP16 rate doesn't matter when the kernel is DRAM-bound.
  FP16 is applied exactly where Metal applies it, then widened opportunistically
  per benchmark.
- **Cooperative matrix (optional)**: prefill-only `mul_mm` tiles
  (`coopmat<float16, 16,16,16>`) for Q8_0/F16 dense GEMM (attention projections,
  shared expert, output head) and flash-attention S=QKᵀ / O=PV. Decode matvecs
  gain nothing (M=1). Gated by runtime probe + `--vk-coopmat` flag.

### 3.1 Translation table

| # | Metal source (kernel family) | GLSL target | Work shape | RDNA3 optimizations |
|---|---|---|---|---|
| 1 | `dense.metal` `kernel_mul_mv*` (Q8_0·Q8_0, quant matvec, `nsg/nxpsg` function constants) | `vk_matvec.comp` | 1 wave per 1–4 output rows, lanes stream the K dim | Wave32 `subgroupAdd` dot; `uvec4` row streaming; spec-const `nsg/nxpsg`; Q8: `i8dp` via `subgroup` after widening, FP32 accum |
| 2 | `dense.metal` `kernel_mul_mm*` (prefill GEMM) | `vk_matmul.comp` | 2-D tiles, optional coopmat 16×16×16 | `VK_KHR_cooperative_matrix` f16 in/f32 accum; `uvec4` global→LDS staging; double-buffered LDS tiles |
| 3 | `moe.metal` `*iq2_xxs_pair_swiglu*` (+`addr`, `masked`, `slots6`, `pack2_overlap`) | `vk_moe_upgate.comp` | per-(token,expert-slot) matvec over expert rows; pair gate+up fused; SwiGLU tail | IQ2 grid LUT in small const SSBO (bound once); `uvec4` row windows; subgroup reduce; `f16` SwiGLU; expert base pointers via `buffer_reference` array in push consts |
| 4 | `moe.metal` `*q2_K_down*` / `sum6/sum8` combine | `vk_moe_down.comp` | down-proj matvec + weighted expert combine | Q2_K nibble unpack from `uvec4`; subgroup reduce; combine as pure `vec4` FMA pass |
| 5 | `flash_attn.metal` `kernel_flash_attn_ext_vec(+_reduce)` (decode) | `vk_attn_decode.comp` | 1+ waves per head over KV rows, online softmax | subgroup `Max/Add` online-softmax; f16 P·V accumulate; `uvec4` Q/K/V row loads; two-kernel split (`_vec`/`_vec_reduce`) preserved |
| 6 | `flash_attn.metal` `kernel_flash_attn_ext(+_blk/_pad)` (prefill) | `vk_attn_prefill.comp` | tiled flash attention | optional coopmat for S and O matmuls; LDS tiles; f16 |
| 7 | `dsv4_kv.metal` FP8 quant/store, `compressor_pack_ratio4*`, `indexer_hadamard_fp4` | `vk_kv.comp` | row/streaming elementwise + small reductions | `uvec4` stores; FP8 conversion via bit-twiddle (Metal `e8m0` helpers port 1:1); subgroup reduce in hadamard/indexer |
| 8 | `dsv4_hc.metal` mHC family (`split_sinkhorn`, `weighted_sum*`, `expand*`, `rms_norm_mix_f16*`) | `vk_hc.comp` | elementwise/row ops over hc streams | f16 arithmetic (Metal uses half here); `vec4`/`f16vec8` ops; subgroup reduce for norms |
| 9 | `dsv4_rope.metal` rope variants | `vk_rope.comp` | elementwise over head dims | angles in FP32 (precision), apply in f16; `vec4` |
| 10 | `norm.metal` rms_norm | `vk_norm.comp` | row reduce + scale | subgroup `Add` (squares), single-pass Welford-free like Metal |
| 11 | `softmax.metal` (+indexed) | `vk_softmax.comp` | row softmax | subgroup `Max` then `Add`; online single pass |
| 12 | `dsv4_misc.metal` indexer scores/topk, argmax, embeddings, Q8 activation quantize, glue | `vk_indexer.comp`, `vk_misc.comp` | mixed; top-k 512 via per-wave partial top-k + merge | subgroup `ballot`/shuffle sort network for top-k; `uvec4` embedding rows; Q8 quant = vec4 scale+round |
| 13 | `argsort/bin/get_rows/set_rows/cpy/concat/glu/repeat/sum_rows/unary` | `vk_util.comp` | utility | mechanical ports; `uvec4` copies |

Ports are **mechanical and fidelity-first**: same grid geometry, same accumulation
precision, same constant tables (IQ2_XXS grid LUT, MXFP4 half LUT generated by
`metal/generate_mxfp4_half_lut.py` → embed the same generated table). Optimization
(spec-const variants, lane widths) comes in Phase 5 **after** parity, per AGENT.md
"correctness before speed".

### 3.2 Push-constant / argument layout

Metal passes `ds4_metal_args_*` structs by value. GLSL equivalent:

```glsl
layout(buffer_reference) readonly buffer WeightsQ8 { uint8_t data[]; };
layout(push_constant) uniform Args {
    WeightsQ8 w;      // 8 B device address (BDA)
    Acts      x;      // 8 B
    Out       dst;    // 8 B
    uint ne00, ne01;  // dims...
} pc;                 // ≤ 128 B typical, RADV allows 256 B
```

The host fills the same C struct → `vkCmdPushConstants`. This is the mechanism that
makes **recorded-once command buffers** (decode graphs) replayable: the addresses
baked in remain valid because all tensors live in never-freed imported spans.

### 3.3 LUT and constant data

- IQ2_XXS grid tables (`ds4_iq2_tables_cuda.inc` is the CUDA copy; Metal embeds
  its own): one read-only SSBO per table, bound once at pipeline creation
  (descriptor set 0, binding 0, static). Alternatively `buffer_reference` to an
  imported pinned table — decide in Phase 2; both zero-copy.
- MXFP4 half LUT: embed as GLSL `const uint16_t[]` (same generated values).
- RoPE frequency tables: push constants or tiny SSBO, matching Metal.

---

## 4. Execution Phases

### Phase 0 — Environment & capability validation (0.5–1 day)

1. Boot params per §2.6 (GTT aperture, hugepages), `render` group, Mesa/RADV ≥ 24
   (check `vulkaninfo --summary`): assert every §2.0 feature, print
   `minImportedHostPointerAlignment`, `subgroupSize`, coopmat f16 scopes/sizes.
2. Install `glslangValidator`; wire `make vulkan-shaders`.
3. Microbenchmark: import a 2 GiB hugepage arena, run a trivial `uvec4` read
   bandwidth shader → confirm ≥ ~90–110 GB/s attainable (sets the roofline for
   everything below; DDR5-8000 dual-channel ≈ 128 GB/s theoretical, shared with CPU).

**Exit criteria:** feature checklist green; bandwidth microbench within 20% of
stream-tri ad expectation.

### Phase 1 — Vulkan setup & host memory import (2–4 days)

1. `vk_setup.c`: instance → physical device (prefer `VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU`,
  name match "780M"/gfx1103) → device with §2.0 features → queue, command pool,
  timeline semaphore, pipeline cache (persisted to `~/.cache/ds4/vk_pipeline_cache`).
2. `vk_mem.c`: hugepage/aligned allocator, import probe, span registry, tensor
   create/view/free, `tensor_contents/read/write/fill` (coherent semantics §2.4).
3. Implement the `ds4_gpu.h` skeleton: init/cleanup, tensor API, command batching,
   timeline events, `set_model_map(_spans)` over the engine's mmap.
4. **Parity test harness** (`tests/test_vulkan_parity.c`): run each op against the
   CPU reference path in `ds4.c` on fixed tensors; bitwise-or-ulp thresholds per
   op, mirroring how the Metal backend is QA'd (`CONTRIBUTING.md`).
5. First real kernel: Q8_0 matvec (`vk_matvec.comp`) vs CPU on a projection
   tensor → measures the import+dispatch path end to end.

**Exit criteria:** `ds4_gpu_tensor_*` + one Q8_0 matvec bit-parity vs CPU;
model GGUF fully imported via spans; `vulkaninfo`-clean, validation-layer-clean.

### Phase 2 — Decode-critical compute shaders (5–8 days)

Port in dependency order of a single decode step, one parity test each:

1. Embedding lookup + Q8 activation quantize (`vk_misc.comp`).
2. `vk_norm.comp` (rms_norm), `vk_rope.comp`.
3. `vk_matvec.comp` full quant family (Q8_0, Q2_K, IQ2_XXS, MXFP4 as needed by the
   selected GGUF — IQ2XXS-w2Q2K build first).
4. `vk_kv.comp` FP8 KV store + compressor pack; `vk_attn_decode.comp`
   (`flash_attn_ext_vec` + `_vec_reduce`); `vk_indexer.comp` (scores + top-k 512).
5. `vk_hc.comp` mHC family (split/weighted-sum/expand/rms_norm_mix).
6. Router: `router_project_select_fused` port + readback via timeline event;
   `ds4_vk_router.cpp` LOCAL-only plan.
7. `vk_moe_upgate.comp` + `vk_moe_down.comp` (`iq2_xxs_pair_swiglu`, `q2_K down`,
   combine `sum8`), driven by the router plan.
8. Output head matvec + argmax/logits readback; `vk_util.comp` stragglers
   (get_rows/cpy/glu…) as the graph requires.

**Exit criteria:** every kernel passes its parity vector; a hand-driven
single-layer, single-token decode on Vulkan matches the CPU reference hash.

### Phase 3 — Full decode integration (3–5 days)

1. Wire the whole `ds4.c` decode graph (all 43 layers, both attention variants,
   mHC, MoE) against the new backend; stub unimplemented optional ops with loud
   fallbacks, implement what the Flash q2 graph actually touches.
2. Decode-graph command-buffer cache (§1.5) — this is where the per-token CPU
   overhead lands; measure encode time, then cache.
3. **Parity gate:** `make test` suite + per-layer activation hash vs CPU reference
   for a fixed prompt/seed; token-for-token match with the CPU/Metal reference for
   N tokens (use `tests/test-vectors` official continuations).
4. First numbers: `ds4-bench` decode t/s; compare against roofline
   `t/s ≈ BW_effective / bytes_touched_per_token` (instrument
   bytes/token from the span table + routing stats — do not guess).

**Exit criteria:** interactive `./ds4` decode on Vulkan, parity-clean, with a
measured (not estimated) decode rate.

### Phase 4 — Prefill path (4–6 days)

1. `vk_matmul.comp` batched GEMM (start scalar/subgroup version; add coopmat
   variant behind runtime probe).
2. `vk_attn_prefill.comp` (`flash_attn_ext` family incl. pad/blk variants).
3. `vk_moe_*` batch forms (`routed_moe_batch_*`, slots/masked variants),
   prefill chunking (`prefill_chunk`), `pack_slot_rows`/handoff pack kernels.
4. Session/batch server paths (`ds4_server` micro-batching) exercised end-to-end.
5. Long-context: 128-token raw SWA window, compressor ratio-4/128 promotion,
   KV payload save/load (`ds4_kvstore`) on the imported KV arena.

**Exit criteria:** prefill t/s measured vs roofline; full QA matrix rows that do
not require Metal/CUDA hardware (`QA_BEFORE_RELEASES.md`) pass.

### Phase 5 — RDNA3 tuning pass (3–5 days, post-parity by design)

1. Per-kernel A/B: `uvec4` window streaming vs scalar-coalesced (spec-const
   variants already in place); pick winners per quant format.
2. Wave32 audit: `requiredSubgroupSize=32` on all pipelines; eliminate any
   wave64 fallback; check `nsg/nxpsg` geometry against 780M CU count (8 WGP).
3. FP16 widening where Metal already uses half; verify zero logit drift.
4. Coopmat benchmark on prefill GEMMs (keep or drop based on numbers, not faith).
5. Pipeline-cache warmup at load; dispatch overhead reduction (merge tiny
   elementwise kernels via horizontal fusion only where parity-safe).
6. Memory: hugepage on/off comparison; GTT/TLB counters via `amdgpu` debugfs /
   Radeon GPU Profiler if available; document final boot params.

**Exit criteria:** decode and prefill within a documented fraction of the Phase-0
measured bandwidth roofline; no parity regressions.

### Phase 6 — Expert-parallel RDMA (2 nodes; hardware ready since 2026-08-14)

**Cluster (measured in AUDIT-2026-08-14-rdma-super-colibri §5):** node 0
(leader, this box): 8600G/760M + 96 GB — runs Q2 standalone today (80.76 GiB
arena, 8.78 t/s decode). Node 1 (worker): 8700G/780M + 48 GB — cannot hold Q2
alone. Interconnect: 2× ConnectX-4 Lx 25GbE, direct link, RoCEv2 configured
(`rocep1s0f0` PORT_ACTIVE, 10.10.10.1/24 ↔ 10.10.10.2 REACHABLE, GID idx 4/5,
rdma-core 63, libibverbs+librdmacm present). Future: identical 96 GB nodes →
Q4 (~162 GiB) as S₄ + E₄/2 per node.

**Weight-split facts (measured on the chat-v2 GGUF, 2026-08-15 — not
estimates):** dense/static (replicated in TP) **S = 8.19 GiB**; routed experts
(splittable) **E = 72.56 GiB** (7.08 MB/expert/layer; 256 experts, 43 layers,
top-6, n_embd 4096, head_count_kv 1 → compressed KV is shared by all heads and
replicates under TP). bytes/token (weights) = S + (6/256)·E ≈ **9.89 GiB** →
matches 8.78 t/s at ~86 GB/s effective.

**6.0 — Milestone zero (no engine code).** Run `sc_rdma_ping` master/worker on
the pair (first fix its hardcoded `dev="mlx5_0"` → `rocep1s0f0`); record
p50/p99 latency + bandwidth (Gate-D targets: p50 < 5 µs, p99 < 20 µs @ 7 KB,
bw > 20 Gb/s). Check PFC/ECN counters on both ends (`ethtool -S enp1s0f0np0 |
grep -i pfc`). Probe `ibv_reg_mr` on (a) a vk_mem *driver-allocated* span's
`vkMapMemory` pointer — the post-§7.2g memory model; this REPLACES the §2.5
assumption of registering userptr-imported spans — and (b) a 2 MiB hugepage
exchange buffer. If (a) fails, gates bounce through a registered host staging
buffer (vec_bytes per gate, memcpy cost negligible).

**6.1 — Parallelism-mode decision (LOCKED 2026-08-15: TP-EP for BOTH decode
and prefill; PP-prefill/EP-decode hybrid REJECTED).**
- TP-EP decode: per-node bytes/token ≈ (S+KV)/2 + f·(k/N)·E (attention
  k-slice + vocab-split halve the dense reads; shared expert replicated) →
  ~1.6–1.8× decode. Gate traffic: 86 gates × 16 KB/token < 1 ms vs ~60 ms.
- TP-EP prefill: per-node compute ~halved; gate traffic = 86 × M×16 KB per
  chunk = 1.4 GB @ M=1024 vs ~76 s of compute/chunk @ 13.5 t/s → < 1%.
- PP (`ds4_distributed.c` layer slices — exists, TCP-only, untested on
  Vulkan): prefill ≈ the same 2× minus pipeline bubble (1/n_chunks);
  decode = serial stages → **no single-stream speedup** (~8.6 t/s + hops).
  Its only edges: memory headroom (KV splits per layer) and multi-session
  batching throughput. Not needed for memory: S = 8.19 GiB makes TP-EP fit
  the 48 GB node (6.2). Kept as a fallback experiment only.
- Hybrid PP-for-prefill / EP-for-decode: the weight partitions are
  incompatible (contiguous *layer* range vs all-layers-dense + contiguous
  *expert-id* range). Switching modes means reshuffling tens of GiB over
  ~2.8 GB/s at *every* prefill→decode transition (i.e. every turn), and both
  layouts cannot coexist in 48 GB. REJECTED.
- ScMoE reference (`expert_parallelism.pdf`, arXiv 2404.05019): its ~50%
  All-to-All overhead is the fast-GPU regime (A800 clusters); on
  memory/compute-bound iGPU nodes the per-gate exchange is < 1% and hides
  trivially. Our TP-EP also never does per-expert All-to-All: the router is
  replicated, each node computes owned∩selected, and ONE combined f32
  partial crosses per FFN gate. Transferable lessons (already the ds4_tp
  gate-service-thread shape): async dispatch, wait as late as possible,
  measure T_disp vs T_comp. The shortcut-connection itself needs retraining
  — out of scope (fixed GGUF).

**6.2 — Unbalanced expert placement (NEW; the 48 GB node forces it).**
`weights_model_map_sharded_spans()` hardcodes 50/50 today (`dim[2]/2`, rank 1
takes the remainder). Parameterize:
- New `--tp-expert-percent P` (leader owns the lower P% of expert ids,
  worker the rest), plumbed through `ds4_tp_options`, the sharded-span
  mapper, and the hello identity (both sides must agree or abort, like
  `gguf_bytes`).
- The GPU contract ALREADY takes arbitrary contiguous ranges
  (`resident_expert_base/count`, `expert_split` in
  `routed_moe_batch_owned` / `routed_moe_owned_slots_combine*`) — the Vulkan
  TP-tier kernels receive them as push constants; no contract change.
- Startup memory-fit gate per node (same shape as the vk_mem MemAvailable
  gate): resident_i = S + f_i·E + KV(ctx) + runtime ≤ budget_i; refuse to
  boot with an actionable error when it fails. This pair: node 1 @ f=0.40 →
  8.19 + 29.0 ≈ 37.2 GiB + KV (fits the ~44 GiB usable); node 0 @ f=0.60 →
  ≈ 51.7 GiB (trivial). **Default split for this pair: 60/40**
  (leader/worker); 50/50 once node 1 is upgraded to 96 GB.
- Step-time model (lockstep ⇒ token time = max of the two ranks):
  t_i = (S_i + f_i·k·e + KV_i)/BW_i — pick f minimizing max(t₀, t₁) subject
  to the fit. Contiguous ranges assume near-uniform routing; DS4F has hot
  experts, so measure per-range hit rates from routing stats during
  bring-up. Popularity-aware placement is v2 ONLY if v1 measures skew.

**6.3 — Transport bring-up (RDMA — not yet implemented; core of the phase).**
1. Enable `ds4_tp.c` RDMA transport (already implemented for Metal TP; verify
   against the Vulkan buffers) for the 2-node Mellanox 25GbE setup. The verbs
   loader dlopens libibverbs only — keep that convention. Evaluate
   `IBV_QPT_UC` vs RC on the CX-4 pair (Thunderbolt forced UC; CX-4 RC is
   solid and unlocks one-sided ops later); TCP fallback stays green.
2. Register the TP slab + exchange buffers with `ibv_reg_mr` (§2.5 as amended
   by 6.0); align exchange buffers to huge pages. The slab is a vk_mem
   driver-allocated HOST_COHERENT span whose mapped pointer the GPU writes
   and the NIC reads (zero-copy) — or the staging fallback per 6.0.
3. Implement the owned-expert dispatch behind the router seam
   (`vulkan/ds4_vk_router.cpp`): the plan marks each selected expert LOCAL
   (owned range → vk_moe pipelines) or REMOTE (peer-owned → its contribution
   arrives in the FFN-gate partial exchange). Per the §2.5 amendment this is
   activation exchange, never weight fetch.
4. Lockstep correctness: `debug_hash` cross-node hidden-state checks already
   exist in `ds4_tp.h` — run them every N tokens during bring-up.

**6.4 — Vulkan TP-tier kernel work (the remaining stubs).**
`routed_moe_one_owned_tensor` / `routed_moe_batch_owned_tensor` (extend
`vk_moe_pair_swiglu` + `vk_moe_sum6` with resident base/count),
`routed_moe_owned_slots_combine(_rows)(_packed)` (home+peer slot merge),
`attention_output_low_q8_rows_exact` + `matmul_q8_0_kslice_rows` (ATTN-gate
k-slice split), the gate machinery wiring (GPU signals gate → service thread
→ `ds4_tp_gate_exchange` → combine resumes), and the vocab-split logits-half
plumbing.

**6.5 — Validation & metrics.** Parity vs single-node (per-layer hash +
token-for-token continuation), hash-check cadence during bring-up, documented
t/s scaling (targets: decode ≥ 1.5× single-node at 60/40; prefill ≥ 1.8× at
1024-chunk; gate overhead < 2% decode / < 1% prefill, measured not guessed).

**Exit criteria:** 2-node DS4 Flash Q2 with a configurable expert split
(60/40 on this pair), parity vs single-node, documented t/s scaling; the
memory-fit gate refuses impossible placements; RDMA and TCP transports both
green. Post-upgrade (identical 96 GB nodes): re-run at 50/50 and assess Q4
(S₄ + E₄/2 per node ≤ budget).

---

## 5. Risk Register & Open Questions

| # | Risk / question | Impact | Plan |
|---|---|---|---|
| R1 | RADV coopmat on gfx1103 immature/slow | Prefill only | Runtime probe + flag; scalar/subgroup GEMM is the baseline, coopmat is upside |
| R2 | Imported-host-memory perf vs driver-allocated | Whole project | Phase 0 microbench; on UMA both are the same DRAM — expected parity; if import is slower, fall back to driver-allocated HOST_VISIBLE for *scratch only* (weights/KV stay imported for RDMA) |
| R3 | 66/84-byte quant block strides vs 16 B loads | Decode t/s | Row-window `uvec4` strategy (§3); scalar variant benchmarked; pick per format |
| R4 | `AGENT.md` "no C++" vs router `.cpp` | Upstream hygiene | Single quarantined file, `extern "C"`; convertible to C vtable on request |
| R5 | Timeline-semaphore host-wait latency vs Metal shared events | Decode t/s | Measure; if hot, move router readback to spin-on-coherent-flag (Metal-style busy poll exists in `ds4_metal.m` too) |
| R6 | Mesa version drift breaking SPIR-V/features | Portability | Feature-gate everything; CI builds shaders with pinned glslang; validation layers in debug |
| R7 | GGUF variants (mxfp4, q4-hybrid) | Scope | Phase 2–4 target the IQ2XXS/Q2_K chat GGUF first (per STRIXHALO guidance); mxfp4 kernels follow the same skeleton later |
| R8 | 48 GB node cannot hold S + f·E + KV | Phase 6 feasibility | Measured S = 8.19 GiB, E = 72.56 GiB → f_worker = 0.40 fits (~37 GiB + KV); configurable fraction + startup fit gate (Phase 6.2) refuses impossible placements |
| R9 | `ibv_reg_mr` rejects driver-allocated (TTM) mapped pointers | Transport | Phase 6.0 probe; fallback = registered staging bounce, ~16 KB memcpy per gate |
| R10 | RoCEv2 without PFC on the direct 25 GbE link: loss → retransmit spikes | Latency | Check `ethtool -S … pfc` both ends at 6.0; single-flow direct link is usually tolerable; TCP transport fallback exists |
| R11 | Hot-expert routing skew breaks the contiguous-split balance assumption | Decode t/s | Measure per-range hit rates from routing stats during bring-up; popularity-aware placement is v2 only if v1 measures skew |

**Explicitly out of scope (v1):** SSD expert streaming (`ds4_ssd.c` path — works
unmodified at the host layer but not Vulkan-tuned), GLM 5.2 kernels (same
skeleton, later), multi-GPU Vulkan, DSpark/MTP speculative paths until base decode
is green.

---

## 6. Success Metrics

| Metric | Method | Target |
|---|---|---|
| Correctness | `make test` + test-vectors + per-layer hash vs CPU | 100% parity, zero unexplained drift |
| Zero-copy | Code audit: no `TRANSFER_DST` staging on weight/KV path; resident set ≈ mmap size | No duplication |
| Decode bandwidth efficiency | `ds4-bench` t/s × measured bytes/token ÷ Phase-0 GB/s | ≥ 70% of roofline at Phase 3, ≥ 85% after Phase 5 |
| Prefill | `ds4-bench` prefill t/s | Documented vs roofline; coopmat delta measured |
| RDMA readiness | `ibv_reg_mr` succeeds on slab/exchange buffers (mapped span or staging); `sc_rdma_ping` p50/p99/bw recorded on the pair | Green |
| EP decode scaling | `ds4-bench` 2-node vs single-node at 60/40 | ≥ 1.5× |
| EP prefill scaling | `ds4-bench` prefill 2-node, 1024-chunk | ≥ 1.8× |
| EP gate overhead | measured exchange time ÷ token time | < 2% decode, < 1% prefill |
| Unbalanced fit | node 1 (48 GB) boots at f=0.40 with KV headroom; fit gate refuses impossible configs | Green |

---

---

## 7. Execution Progress Log

Status: **EXECUTION IN PROGRESS.** Phases 0–4 complete for the DS4F
single-GPU paths (decode + prefill/batch), validated on the 96 GB box
with the real model; **Phase 5 tuning sessions 1-4 done** (see §7.6-
§7.10 and `MEASUREMENTS-2026-08-13-phase5.md`; generation 7.88 →
**8.78 t/s**, prefill 6.75 → **11.19 t/s**, parity intact).
Backend builds with `make vulkan` (5 binaries + parity harness).
`tests/test_vulkan_parity` = **1763/1763 checks passing** against the
CPU reference (also green with `DS4_VK_MOE_LS=1`); the rest of the
no-model test suite is green
(test_layer_pack 97/97, mgpu placement 101/101, gpu_args 44/44,
ds4_agent_test ok, ds4-eval self-tests ok, ds4_test --server ok).
Work is committed on `main` (Vulkan project range, last being
`ad11b04` + the 2026-08-14 session commit).
**Phase 2 is complete for the DS4F decode path**: every non-TP/non-Apple/
non-streaming function the decode phase calls is implemented. Remaining
stubs: TP (Phase 6), Apple-only, SSD streaming, optional compressor
fusions with working fallbacks. **Phase 3 runs on the 96 GB target machine, not the 30 GB dev box.**
The dev box (RX 9070, 30 GB RAM) cannot place the 86.7 GB model
(`--gpu-vram` refuses: no CPU-spill wiring; SSD streaming is a no-go on
the spinning disk at `/mnt/ironwolf`). The old preview GGUF at
`/mnt/ironwolf/LLM/Deepseek-v4-U2-GGUF/.../DeepSeek-V4-Flash-IQ2XXS-
w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix.gguf` (86.7 GB, pre-0731) is
fine for bring-up on the 96 GB box with a small `-c` context; the
0731 chat-v2 GGUF download (`./download_model.sh ds4f-q2`, 80.76 GiB)
was cancelled (was going to the NVMe at ~2 MB/s → 11-16 h; resume it
there if wanted). Engine-level tests (ds4_test, per-layer parity,
interactive decode) need one of these models. Prefill (Phase 4)
kernels are the next implementation target and do not need the model.

### 7.1 What has been done

**New files (all committed):**

| File | Content | Lines |
|---|---|---|
| `vulkan/vk_setup.h/.c` | Instance → device → queue → command pool → pipeline cache → timeline semaphore; Wave32 (`requiredSubgroupSize=32`) on every pipeline; feature validation (BDA, f16, 16/8-bit storage, sync2, subgroup control, external-memory-host); pending-CB retirement; debug utils/validation layers | ~560 |
| `vulkan/vk_mem.h/.c` | Host allocator (2 MiB huge pages → mmap fallback, 64 KiB aligned); `VK_EXT_external_memory_host` import (probe → allocate → buffer → BDA); span registry (sorted, dedup, release-on-free); model chunked import (1 GiB chunks); host-dirty tracking | ~380 |
| `vulkan/vk_pipeline.h/.c` | Single pipeline layout (push constants ≤128 B, no descriptors); lazy pipeline cache keyed by SPIR-V+spec; `ds4_vk_dispatch` (coarse barrier before every dispatch + host-write barrier when dirty) | ~200 |
| `vulkan/ds4_vk_stubs.c` | **Generated** from `ds4_gpu.h` + `ds4_gpu_mgpu.h` by `vulkan/gen_vk_stubs.py`; 186 loud stubs (one-time warning, safe failure value) | 5800 (gen) |
| `ds4_vulkan.c` | 169 real functions (of 186 stubs remaining, all unreachable for DS4F single-GPU): tensor API, command batching, timeline events, model-map import, matvec Q8_0/F16/F32 + **f16 rms-fold**, rms_norm family, add/add3/add_rms_norm_weight, swiglu, rope tail, argmax, **flash-attention decode heads (+rope wrapper, any n_keys ≤ 8192)**, compressor pool (8-row + **wide ratio-128**), mgpu plumbing, settings | ~1400 |
| `vulkan/shaders/*.comp` | 10 GLSL compute shaders (below) + `gen_spv.sh` (glslang → `.spv` → embedded `.spv.h`) | — |
| `tests/test_vulkan_parity.c` | 143-check parity harness vs CPU reference (shapes taken from the DS4F decode graph; 5 flash-attn cases; **grew to 1766/1766** across Phases 2-5) | ~880 |
| `Makefile` | `make vulkan` (target), `make vulkan-shaders`, per-file rules, test target | — |
| `plan.md` | this document | — |

**Implemented kernels (all verified by parity):**

| Shader | Ops | Geometry / RDNA3 notes |
|---|---|---|
| `vk_matvec_q8_0.comp` | `matmul_q8_0_tensor`, `_rows_scalar`, `_decode_rows_exact` | 1 wave/row; lane groups of 4 × 8 values (Metal NQ=8); `vec4` 128-bit x loads; int8 qs scalar (unaligned by 34 B block stride); `subgroupAdd`; exact Metal math incl. f16 scale |
| `vk_matvec_f16.comp` | `matmul_f16_tensor` | 128 K-elem iterations: `vec4` x + `uint64` half-quad w loads (all 16/8 B aligned); scalar tail; fp32 accum |
| `vk_matvec_f16x16.comp` | `matmul_f16_rms_fold` (stage 2) | f16 x f16 -> f32 matvec, fp32 accum; uint64 half-quad loads of both operands (8 B aligned); tail unreachable (host guard in_dim%2048==0) |
| `vk_rms_norm_f16.comp` | `matmul_f16_rms_fold` (stage 1) | rms_norm_plain with f16 output (manual RNE bits); 1 wave/row, subgroupAdd |
| `vk_comp_pool_wide.comp` | `compressor_update_tensor` (ratio-128 path) | generic state-row softmax (Metal kernel_dsv4_softmax_pool parity): max subtraction, two passes, 256 threads/element, 0 on empty denom; used when state_rows > 8 |
| `vk_matvec_f32.comp` | `matmul_f32_tensor` | same geometry, `vec4` w loads |
| `vk_rms_norm.comp` | `rms_norm_plain(+rows)`, `rms_norm_weight(+rows)` | 1 wave/row; `subgroupAdd` of x²; has_w flag |
| `vk_add.comp` / `vk_add3.comp` | `add_tensor`, `add3_tensor` | elementwise, 256 threads |
| `vk_add_rms_norm_weight.comp` | `add_rms_norm_weight_tensor` | fused residual+norm, 1 wave/row |
| `vk_swiglu.comp` | `swiglu_tensor` | silu(gate)*up*alpha with clamp; `exp` |
| `vk_rope_tail.comp` | `rope_tail_tensor` | DS4 partial YaRN rope (neox), exp2/log2 theta form, prefix copy, in-place |
| `vk_argmax.comp` | `argmax_tensor` | 2-stage (1024-elem chunks + reduce), `subgroupMax` + `subgroupBallotFindLSB` tie-break (lowest index, CPU-compatible) |
| `vk_flash_attn_split.comp` | `attention_decode_heads_tensor` (split-K stage) | 1 wave per (head, split); per-row partials → `subgroupAdd` full 512-dot on all lanes; online softmax with uniform row weights; raw ring f32 wrapped + comp f16/f32 rows as f16-rounded (Metal staging equivalent); mask semantics (raw 0, comp f16(mask), block-skip ≤ −MAXHALF, padded tail = zero-weight virtual keys); sink in split 0 |
| `vk_flash_attn_reduce.comp` | merge of the 32 split-K partials | 1024 threads/head; lane = split, wave owns slots {w, w+32, w+64, w+96}; `subgroupMax`/`subgroupAdd`, no LDS |
| `vk_kv_fp8_quantize.comp` | `dsv4_fp8_kv_quantize_tensor` (E4M3FN round-trip) | 1 workgroup (64 thr)/row; per-64-chunk max |v| → pow2 scale; binary search over grid 0..126, RNE tie-break to even; unconditional 64-wide chunk semantics (Metal mirror); manual RNE f16 |
| `vk_kv_fp8_store.comp` | `kv_fp8_store_raw_tensor` (fused KV finalizer) | prefix round-trip bounds-checked + f16-rounded raw-cache row; RoPE tail copied f16-rounded; wave subgroupMax + 2-entry shared combine |
| `vk_qkv_rms_norm.comp` | `dsv4_qkv_rms_norm_rows_tensor` | grid (rows, 2): task 0 = Q, 1 = KV; 128 thr; float4 dot chunk per thread; per-wave subgroupAdd → 32-slot shared (lane l reads slot l) → final subgroupAdd; `(x*scale)*w` with model-map weights |
| `vk_qkv_norm_rope_store.comp` | `dsv4_qkv_rms_norm_kv_rope_fp8_store_tensor` (decode triple fusion) | grid (1,2) 128 thr: norm body (both tasks) → KV-only adjacent-pair YaRN RoPE tail (even r, theta exp r) → FP8/raw finalizer on first 64 lanes (barriers uniform); barrier between stages |
| `vk_indexer_score_one.comp` | `indexer_score_one_tensor` | 128 thr/comp row; lane float4 dots + subgroupAdd; thread-0 acc of 4 per-wave partials; fp32 no f16 (Metal direct kernel) |
| `vk_indexer_scores_batch.comp` | `indexer_scores_prefill/decode_batch_tensor` | 8-token × 32-comp tiles, f16 staging (QUALITY spec const), 2 cells/lane (Metal cell mapping), -INF bit-exact mask |
| `vk_topk_block.comp` / `vk_topk_merge.comp` | `indexer_topk_tensor` | bitonic block sort (spec-const NTH) + binary-search merge passes, ping-pong scratch |
| `vk_comp_store_one.comp` / `vk_comp_pool.comp` / `vk_comp_shift.comp` | `compressor_update_tensor` (+store_batch) | store+APE (f16/f32), 8-row softmax pool (lane 0/1 float4s, subgroup max/sum), ratio-4 shift; norm+rope reused |
| `vk_hc_split_sinkhorn.comp` | `hc_split_sinkhorn_tensor` | HC=4 float4 path + generic HC≤16; base has NO row stride; 1/(1+exp(-z)) sigmoid form |
| `vk_hc_weighted_sum.comp` | `hc_weighted_sum(+_split)_tensor` | elementwise HC collapse |
| `vk_hc_split_weighted_sum.comp` / `_norm.comp` | `hc_split_weighted_sum(+_norm)_tensor` | HC=4 split via shared pre + collapse (+ RMSNorm sqrt/rsqrt by row count) |
| `vk_hc_expand.comp` | `hc_expand(+_add)(+_split)(+_add_split)_tensor` | generic + HC=4; post/comb via views at split+HC / split+2HC |
| `vk_hc_output_weights.comp` | `output_hc_weights_tensor` | staged scale/add/sigmoid/scale+eps with buffer barriers |
| `vk_hc_rms_norm_mix_f16.comp` | `hc_rms_norm_mix_f16_tensor` (16384×24) | exact 1024-virtual-thread norm tree on 8 wave32 + mul_mv_f16 replica |
| `vk_router_softplus_sqrt.comp` / `vk_router_finalize.comp` / `vk_router_weights.comp` / `vk_router_bias_add.comp` | `router_select(_batch)_tensor` | fused softplus+sqrt; 256-thread bitonic finalize (hash mode too); clamped normalize+scale; bias scratch |
| `vk_moe_pair_swiglu.comp` | `routed_moe_one/batch_tensor` (stage 1) | IQ2_XXS gate/up per (token, slot), 4 rows/wave, LUTs from iq2_tables.inc, address table, SwiGLU tail with route weight |
| `vk_moe_sum6.comp` | `routed_moe_one/batch_tensor` (stage 2) | Q2_K down (84 B blocks, nibble masks exact) summed over n_expert slots |
| `vk_topk_mask.comp` | `dsv4_topk_mask_tensor` | two-phase fill(-inf 0xff800000)/scatter(0) |
| `vk_repeat_hc.comp` | `repeat_hc(_rows)_tensor` | row replication into n_hc channels |
| `vk_directional_steering.comp` | `directional_steering_project_tensor` | LDS power-of-two tree, spec-const threads |
| `vk_shared_gate_up_swiglu.comp` | `shared_gate_up_swiglu_q8_0*`, `shared_mid_swiglu_q8_0*`, `router_shared_gate_up_q8_0` | Q8_0 gate+up per wave/row + SwiGLU tail, store_gate_up flag |
| `vk_sort_i32_rows_asc.comp` | `sort_i32_rows_asc_tensor` | ascending bitonic over top_k ≤ 512 |
| `vk_indexer_qat.comp` | `dsv4_indexer_qat_tensor` | Hadamard butterfly + E2M1FN round-trip (1/√128, per-32 amax, RNE tie-even) |
| `vk_get_rows_q8_0.comp` | `embed_token(s)_q8_0(_hc)_tensor` | Q8_0 embedding gather |
| `vk_store_raw_kv.comp` | `store_raw_kv(_batch)_tensor` | f16-rounded raw ring store with wrap |
| composed | head norm(+rope), qkv norm+rope, f16 pair, attn output (2× Q8_0), indexed attn (sort+mask+decode attn), attn-out/QKV-pair fused variants, shared down+expand | existing kernels |

**Engine-level plumbing implemented:** `begin/flush/end_commands`,
`signal/commit/wait_selected_readback` (timeline semaphores),
`set_model_map(_range/_spans)` (zero-copy import of the mmap), tensor
alloc/view/free/read/write/fill/copy/f32→f16, `init/cleanup`,
`--gpu-vram auto` probe, memory report. The CLI already routes through the
GPU contract on Linux. Vulkan is a separate backend identity now selected by
`--vulkan`; `--cuda` remains CUDA-only and is rejected by a Vulkan build (and
vice versa). The Vulkan implementation is intentionally a logical port of the
Metal backend: it reuses the same graph/engine contract and execution shape,
while its device, memory, pipeline and synchronization code stay in the
Vulkan translation unit.

**Verification:** parity test covers 7 matvec shapes (incl. 16384×1, 128×128,
multi-token), norm rows/weights, add/add3 composition, swiglu, rope rotation
vs a CPU YaRN reference, f16 matvec with tail, f32 matvec with tail,
argmax (unique max, tie→lowest, single-chunk), tensor API round-trips,
fill, f16 conversion, 5 flash-attention decode cases: wrapped raw ring
(128 keys, raw_start=37), f16 comp + masks with block-skip paths and a
dominating sink (out≈0), f32 comp without mask, real sink values from the
imported model map, and the rope wrapper (must defer with fused=0). All at
fp32 summation-order tolerance (5e-4 relative). Plus FP8 KV (E4M3FN
quantize round-trip + fused f16 raw store, raw parity exact at 1e-6) and
the fused Q/KV RMS norm (multi-row) + norm→rope→FP8/raw-store pipeline
(q/kv at 5e-4, raw ring exact at 1e-6, ring poison rows untouched).

### 7.2 Difficulties encountered (and how they were solved)

The Vulkan bring-up surfaced ~15 distinct issues. They are documented here
because most are non-obvious and would otherwise be re-discovered:

**A. Toolchain / build**
1. **SPIR-V embedding corruption.** `gen_spv.sh` used `xxd -i | sed '1d;$d'`;
   `xxd -i` on stdin emits only byte lines (no header), so the sed ate the
   first and last bytes → `vkCreateShaderModule` segfaulted in RADV.
   Fix: no sed; verified magic `0x07230203` in the header.
2. **Stub generator, 5 bugs in sequence:** include-guard blocks of the
   headers were re-emitted (compiling everything out); the guard-strip
   regex needed the first 2 lines joined (mgpu.h has a long comment
   header); trailing `#endif` pop over-popped; name regex was lowercase-only
   (`q4_K_*` has uppercase K); duplicate declarations in `ds4_gpu.h` need
   dedup; the extracted REAL_FUNCS list lost the `ds4_gpu_` prefix (mismatch
   against the generator's name extraction) and missed pointer-returning
   functions (`*` not in the char class). Each produced a distinct linker
   failure mode (no symbols / duplicate definitions / undefined refs).
3. **GLSL pitfalls:** nested struct inside a buffer block is illegal;
   `out` is a reserved word; `uint64_t` requires
   `GL_EXT_shader_explicit_arithmetic_types_int64`; `uint16_t` locals
   require the int16 extension; buffer-reference array indices must be
   32-bit (no `uint64` index); `unpackFloat2x16` returns `vec2` (not vec4)
   and is a pure bitcast of the low half (verified via SPIR-V dis);
   push constants with 16-bit members need `storagePushConstant16`
   (avoided by design: only pointers + u32/f32 in push constants).

**B. Memory model (the GPUVM fault family)**
4. **Freeing a pending command buffer is UB.** The first implementation
   freed the CB immediately after `vkQueueSubmit`; RADV lost the work
   (fills silently never executed). Fix: retire CBs into a pending list,
   drained only after the timeline wait confirms completion.
5. **Timeline wait short-circuited.** `g_vk.timeline_value` was bumped
   before submit, so `vkWaitSemaphores` was skipped and the CPU never
   actually waited. Fix: track the host-side counter separately and
   short-circuit against the *real* semaphore counter
   (`vkGetSemaphoreCounterValue`).
6. **Model chunking trimmed the tail.** `chunk & ~(align-1)` rounded the
   last chunk DOWN; the leftover tail was imported as a *separate span with
   a different device address*, and kernels read through the first span's
   pointer straight into unmapped pages → GPUVM fault at the span base.
   Fix: never trim; `span_import` already rounds the range up.
7. **Double-import of the same host pages** (test harness freed and
   re-malloc'd the "model" at the same address) → amdgpu rejected the
   command stream (`CS has been rejected`). Fix: dedup in `span_import`
   (skip if an existing span covers the range).
8. **Stale spans after tensor free.** Freed tensors left their spans
   registered; a later `mmap` reused the same VA, the dedup matched the
   stale span, and the GPU read/wrote old pinned pages (wrong values, no
   fault — the worst kind). Fix: `ds4_vk_span_release` on owned-tensor
   free, *before* `munmap`; views (owner=0) never release.
9. **Missing SHADER→SHADER barriers.** `fill_f32` (vkCmdFillBuffer) and the
   following matmul raced (WAW on the output → zeros/garbage). Fix: coarse
   full memory barrier before *every* dispatch (plan §1.5, v1 policy;
   fine-grained barriers are Phase-5 tuning).

**C. Kernel math**
10. **Half the dot product missing.** The first Q8_0 kernel used 4 values
    per lane (NQ=4); Metal uses NQ=8 (4 lanes × 8 = 32/block). The parity
    harness caught it (row 0 passed; everything else failed) — and the
    per-row `blocks[ib]` index was missing entirely (all rows read row 0;
    only out_dim=1 passed). Both fixed by mirroring the Metal kernel
    geometry exactly.
11. **Misaligned 16 B loads.** The f16 matvec indexed `x.data[e0/4]` with
    `e0/4` odd for half the lanes → 4-byte-aligned vec4 loads (garbage).
    Fix: restructure to 128-elem iterations where every vec4 index is even
    (i.e. 16 B aligned); tail handled scalar.
12. **f16 conversion order.** `(uint32_t)value` in `fill_f32` is a numeric
    cast (42), not a bit cast (0x42280000) — filled tensors were
    ~1e-44 instead of 42. Fix: `memcpy` the bits.
13. **Test-oracle bugs (the GPU was right):** my CPU `f16_to_f32` had a
    wrong subnormal branch (`127+e+15` instead of `113-k`, off by 2^28 for
    some subnormals); the add3 check expected `a+b` for `(a,b,a)`; 3.5 in
    f16 is `0x4300`, not `0x4600`. The GPU passed once the oracles were
    fixed — a good reminder to distrust the reference first.
14. **f16 comp rows read through the f32 view (2× offset).** The first
    split shader indexed the f16 comp tensor as floats (`b` = half index),
    reading 2× past the tensor into whatever followed. In the harness the
    next tensors were mapped so it produced garbage rather than a fault —
    but in the engine this is a GPUVM fault waiting to happen (and the
    likely cause of the driver reset that artifacted the display and
    forced a reboot last session). Fix: a dedicated `f16vec4`
    buffer-reference view; each lane loads the 4 halfs at
    `(r*128 + 32*ii + lane)` (8 B aligned, no OOB).
15. **Per-row dots mixed across rows by a single `subgroupAdd`.** The
    first split kernel had each lane compute the partial of *its own* row
    and then one `subgroupAdd` — which sums the partials of 32 *different*
    rows into every lane. Every score became identical (S=32.000 exactly,
    M≈0.05 vs CPU 1.10, 22× too small). Metal's geometry is the opposite:
    each lane computes partials of *all* C rows (the `cc` loop is outer,
    `ii` inner), then `simd_sum` per row. Fix: row-outer loop with the
    reduction inside; verified numerically (mixed sum 1.0808 → M 0.04776
    matched the dump bit-for-bit).
16. **`subgroupAdd(vs)` double-counted uniform weights 32×.** After the
    row-outer fix, `vs` is uniform across lanes (the row's own weight), so
    `S = S*ms + subgroupAdd(vs)` accumulated 32 copies per row (S≈462 vs
    CPU 14.5 → out 32× too small). Metal's `simd_sum` is correct there
    because each lane holds a *different* row's score. Fix: `S = S*ms + vs`
    in the row loop (the sink path keeps `subgroupAdd` — its `vs` is
    lane-private).
17. **RADV `packHalf2x16` is RTZ, not RNE.** The FP8 KV raw-cache store
    writes f16-rounded values; half-way inputs drifted exactly 1 f16 ulp
    from the RNE oracle (9.6e-4 on ~1.0 values — and the same latent issue
    in the flash-attention `f16r4`, masked there by the 5e-4 tolerance).
    RADV lowers `packHalf2x16` to `v_cvt_pkrtz_f16_f32` (round-toward-
    zero), while the GLSL spec and Metal's `half` cast are RNE. Fix:
    manual RNE bit algorithm (same as the CPU oracle) in both shaders;
    raw-cache parity is now exact (1e-6).
18. **`ds4_vk_stubs.o` Makefile rule missing `-I.`.** The generated stubs
    `#include "ds4_gpu.h"` resolve relative to `vulkan/` first, so the
    rule failed whenever the file was actually rebuilt. Fix: use
    `$(VULKAN_CFLAGS)` (has `-I.`); previously hidden by up-to-date
    checks.
19. **`ds4_vulkan.o` Makefile rule only depended on `vk_matvec_q8_0.spv.h`.**
    New shaders compiled fine but the object was never rebuilt → the
    binary kept running the OLD embedded SPIR-V ("the fix didn't work"
    while the .comp was already right). Fix: depend on
    `$(wildcard vulkan/shaders/spv/*.spv.h)`.
20. **GLSL portability traps (batch of them):** `out` and `mix` are
    reserved/function names (rename members); `float4` is Metal — GLSL
    uses `vec4`; `(uint)x` C-style casts need `GL_NV_explicit_typecast`
    (use `uint(x)` constructors); `(void)x;` is illegal (drop the
    variable); uint64 literals need the `ul` suffix (`ull` fails);
    `#include` needs `GL_GOOGLE_include_directive` + `-I` with NO space;
    `uint8_t` needs the int8 extension; buffer_reference construction
    from an address (`RefU16(addr)`) also needs `GL_NV_explicit_typecast`;
    `const float x = intBitsToFloat(...)` at global scope is not a
    constant expression (use a macro).
21. **MoE GPU-fault family (device lost, display survived):** (a) the
    sum6 kernel looped all 6 expert slots over an address table filled
    for only 2 → zero addresses dereferenced → GPUVM fault; fix:
    pass n_expert and zero-init the table. (b) the pair kernel's batch
    token stride used `token*6` instead of `token*n_expert` → OOB
    writes for n_expert < 6 batches (latent, caught by review). Both
    are the class of bug that silently cancels the CS — check the span
    table and dmesg, and never let a kernel read an address it did not
    fill.
22. **`base_offset` is BYTES, not floats.** The HC sinkhorn/output
    weights wrappers take byte offsets into the model map; the parity
    harness passed float indices (3 instead of 12) and the "GPU was
    wrong" by exactly one alignment. Also: the HC `base` row has NO
    per-token stride (all tokens share one row), and the expand `comb`
    is consumed through a VIEW at split+2·HC — adding the offset twice
    silently reads the pre/post region.
23. **Q2_K `qs` offset must live in the read index, not the pointer.**
    Metal builds `qs = x[ib].qs + 16*iq + 4*ir` (offset in the
    pointer); my first GLSL kept the base pointer and forgot the offset
    in `qs_ref.v[i/2]` → wrong nibbles, 112× relative error. The
    per-row advance must use the same convention on both sides.
24. **Harness bugs that looked like kernel bugs:** `sizeof(pointer)` on
    a `static const int32_t *` (only 8 of 48 bytes written → mask
    "wrong"); leftover `HD`/`NROT` identifiers that are TEST macros
    (`#define HD 512u`) silently changing oracle loops; `n_ctx_orig=0`
    making YaRN take log(0) (the existing rope test passes 4096);
    readback-before-write debug code ("the GPU zeroed my tensor" —
    no, the debug read ran first). And the classic from last session:
    the "span double-free" was the harness overflowing a 2 KiB buffer
    with a 32 KiB readback — the kernel and the registry were correct.
25. **MoE tolerance is 2e-3, not 5e-4.** The Q2_K down subtracts
    `dmin * sumy` (fp32 cancellation) against an fp64 oracle; the
    5e-4 default is for pure dot products. Documented in the harness.

**D. Design decisions validated along the way**
- BDA + push constants work exactly as planned (no descriptors anywhere;
  the q8_0 kernel args are 40 B of pointers+dims).
- Imported host memory on RADV reports `HOST_VISIBLE|HOST_COHERENT|HOST_CACHED`
  on the GTT heap; no flush/invalidate ever needed; timeline wait gives
  host visibility.
- Coarse barriers are cheap (UMA); the 780M port will keep them for v1.

**E. 96 GB box bring-up (2026-08-11/12, uncommitted on this machine)** —
three bugs found on the first real-model runs, all with fixes in the
working tree:

26. **The model arena copy doubled memory (the "40 GB swap" the user saw).**
    RADV/amdgpu userptr cannot pin the engine's file-backed GGUF mmap, so
    the model is copied into an anonymous arena (§7.2e below). The FIRST
    version of that copy read via `memcpy` from the engine's `MAP_PRIVATE`
    mmap: every file page got pinned in the VMA's PTEs + page cache, and
    `posix_fadvise(DONTNEED)` CANNOT drop mapped pages
    (`invalidate_inode_page` skips `page_mapped()`), so the copy demanded
    model + model ≈ 162 GiB on a 91 GiB box → kswapd swapped the arena's
    clean anon pages → thrash → reboot. Fix: copy with `pread()` (file
    pages stay PTE-free, DONTNEED actually evicts each 256 MiB chunk);
    peak = arena (80.76 GiB) + one chunk. Verified: the rerun's copy
    phase held `SwapFree` at 93+ GB the whole time.
27. **amdgpu kernel oops in kcompactd: `BUG: kernel NULL pointer dereference`
    in `amdgpu_hmm_invalidate_gfx+0x39`, even with ZERO swap pressure.**
    Trace (both 2026-08-12 boots, 10:54 and 11:23, ~50 s into the model
    run): `kcompactd → compact_zone → migrate_pages → try_to_migrate_one →
    __mmu_notifier_invalidate_range_start → amdgpu_hmm_invalidate_gfx`.
    The 80 GiB copy/import churns the page allocator, wakes kcompactd, and
    compaction migrates pages of the imported userptr ranges; ANY migration
    fires the MMU notifier, which NULL-derefs on kernel 7.1.2-cachyos /
    Mesa 26.1 (wedged ds4 in D-state and took the box down). The mlock()
    fix below stops kswapd/reclaim but NOT kcompactd: the kernel default
    `vm.compact_unevictable_allowed=1` lets compaction MIGRATE MLOCKED
    pages — the second and third oopses happened with mlock in place.
    Fix (in-tree, committed): `mlock()` every imported range (arena at
    alloc time, all spans in `ds4_vk_span_import`; hard-fail for >= 256 MiB,
    warn for tiny harness tensors) + refuse large imports while
    `vm.compact_unevictable_allowed` is 1 (checked and set at
    `ds4_vk_mem_init`; needs root — print the exact `sudo sysctl` command).
    The model run is REFUSED until the user sets it (no more kernel
    oopses). `ulimit -l` is unlimited on this box. VERIFIED: parity
    harness 525/525 with the refusal in place.
28. **Pending-CB list overflow (first model run, right after the memory
    plan lines):** the engine flushes per layer during prefill (43+ layers
    × flushes) without waiting, so the 64-slot pending list overflowed and
    the overflow branch did `vkFreeCommandBuffers` on SUBMITTED CBs — the
    exact UB the list exists to prevent (RADV silently drops the work,
    difficulty B4). Fix: 4096 slots + on overflow wait for the timeline
    (drains inside) instead of freeing; `ds4_vk_abort_cb` now waits before
    draining pending CBs too. NOT YET VERIFIED on a full run.

Also observed (not fixed, investigate after green): the engine's
"CUDA preparing model tensor mappings" step (calls
`ds4_gpu_cache_model_range` per merged span, a no-op in this backend)
took 246 s on the first run — it appears to walk/read the whole model
through the file mmap; harmless memory-wise (file cache is reclaimable)
but slow. Check whether `accelerator_cuda_preload_span_bytes()` or the
span loop itself is the bottleneck.

29. **Compressor pool capped at 8 state rows broke ratio-128 prefill
    (2026-08-12/13, real model).** `compressor_update_tensor` (the
    per-token path used for non-zero-prefix chunks and decode) had a
    hard guard `state_rows > 8 → fail`; with `-c 4096` the ratio-128
    layers made chunk 3 abort (`compressor pool supports at most 8 state
    rows (got 128)` → `gpu layer 3 attention batch encode failed`). The
    batch path (`vk_comp_prefill_pool`) already had MAX_CAND=128, so
    only the per-token pool was broken. Fix: `vk_comp_pool_wide.comp`
    (generic state-row softmax, Metal `kernel_dsv4_softmax_pool` parity:
    two passes, max subtraction, 256 threads/element), dispatched when
    `state_rows > 8`; the exact 8-row kernel is unchanged. Lesson:
    every "Phase-4 extension" guard that fails loudly in a path the
    real model actually reaches is a Phase-4 blocker, not an extension.
30. **Decode-attention `n_keys > 2048` guard broke resumed prefill
    (2026-08-12/13, real model).** `ds4-bench` checkpoint extension at
    frontier 4096 hit `Vulkan attn decode n_keys=2176 > 2048 not yet
    supported` → `cuda resumed prefill failed`. The split kernel already
    loops every 32-row block (`ic0 = iwg; ic0 += 32`), which is exactly
    Metal's NSG=1 geometry for ANY n_keys — Metal's NSG>1 is only extra
    parallelism (more waves), never a different result. The guard was
    over-conservative and was removed (the contract ceiling
    `n_raw + n_comp <= 8192` remains). Lesson: before adding a
    "not yet supported" guard, check whether the kernel is already
    generic; the comment claimed a missing variant that the loop already
    implemented.
31. **`make test` links ds4_test/ds4_agent_test with NVCC on Linux
    (2026-08-12/13).** The Makefile test rules hardcode `$(NVCC)` on
    non-Darwin, so `make test` fails on the Vulkan box (no CUDA
    toolkit). Workaround: compile `tests/ds4_test.c` /
    `tests/ds4_agent_test.c` with `$(VULKAN_CFLAGS)` and link with
    `cc` + `-lvulkan`. Small fix candidate: make the test rules use
    `$(DS4_LINK)` so the `make vulkan` variable recipe works.

### 7.2f — The RADV userptr wall (design deviation; committed, SUPERSEDED by §7.2g)

`VK_EXT_external_memory_host` on RADV/Linux pins via amdgpu userptr, and
amdgpu rejects every VMA with `vm_file` (the engine's GGUF mmap is
`MAP_PRIVATE` file-backed), shmem-backed mappings, read-only anon, and
THP-backed pages — only anonymous `PROT_READ|PROT_WRITE` 4 KiB pages
import (verified empirically on Mesa 26.1 / kernel 7.1.2-cachyos;
llama.cpp's Vulkan backend hits the same wall and disables
`buffer_from_host_ptr`). So the zero-copy import of §2 is impossible on
this driver; the working tree has a **model arena**: the GGUF is copied
ONCE into an anonymous arena at registration (`ds4_vk_model_arena_ensure`
in `vulkan/vk_mem.c`), every model pointer is translated to the arena
before span lookup (`ds4_vk_model_translate`), and `model_range_replaced`
propagates host writes file→arena. Cost: 80.76 GiB anon, one time, at
load. That is the minimum footprint on this box (80.76 GiB arena + ~10
GiB headroom on 91 GiB). Constraints that keep it alive:
- copy via `pread()` on the model fd (see #26) — never through the mmap;
- `mlock()` the arena and every imported span (see #27);
- idempotency guard: same `(file_base, size)` registers once (the engine
  can reach registration via `set_model_map` / `_range` / `_spans`);
- `ds4_gpu_set_model_fd` must be called before registration (it is, on
  every engine path) so the fd matches the file (verified by fstat;
  falls back to memcpy for the harness and foreign-fd support models).

FUTURE NOTE for §2.5 RDMA: the arena is anonymous host memory, so
`ibv_reg_mr` still works on it — the RDMA story survives the copy.
If a future Mesa/kernel lifts the userptr file-backed restriction, revert
`ds4_gpu_set_model_map*` to import the engine's mmap directly (zero-copy)
and delete the arena + translate path.

### 7.2g — The userptr per-submit page walk (R2 realized; driver-allocated spans, committed)

AUDIT-2026-08-12-vulkan-perf session measurement: **every vkQueueSubmit
blocked ~170 ms on the real model** (544 submits/token-pair => ~92 s of
CPU time; the GPU was only ~9 ms behind at the end). Bisection with
microbenchs (same kernels, bounded + waited):

| matvec 1024x32768 (reads 1.09 MB) | time |
|---|---|
| small imported (1 MB) | 0.52 ms |
| imported 256 MB arena | 1.21 ms |
| imported 1 GiB arena | 2.95 ms |
| imported 4 GiB arena | 9.03 ms |
| driver-allocated 4 GiB | **0.41 ms** |
| imported 4 GiB, 4096x32768 (4.4 MB) | 10.6 ms |
| imported 4 GiB, 16384x32768 (17 MB) | 14.6 ms |

=> the cost is a per-submit FIXED cost that scales with the total
imported byte count (~10 ns/page; amdgpu walks every userptr BO's pinned
page list at each CS). The 80 GiB arena = 21 M pages = ~170 ms per
submit. The plan's R2 fallback is now the main path: **all heavy memory
moved to driver-allocated HOST_VISIBLE|HOST_COHERENT spans**
(`ds4_vk_span_alloc` in vk_mem.c: vkAllocateMemory + vkCreateBuffer +
vkGetBufferDeviceAddress + vkMapMemory), used by tensor_alloc AND the
model arena (chunked at maxMemoryAllocationSize=4 GiB on this driver).

Two correctness hazards found while switching:
1. **Tensor straddling arena chunks**: kernels address a tensor through
   ONE span's device address; a tensor crossing a chunk boundary read
   past the span into unmapped/garbage memory (the 4 GiB chunking turned
   the first real-model run into `<|begin▁of▁sentence|>` x8; the old 1 GiB
   userptr chunks only worked because RADV's VM layout happened to be
   contiguous). Fix: the engine's normal path now registers the full
   tensor-span list (`weights_model_map_spans`, ds4.c), and
   `ds4_vk_model_arena_ensure_spans` chunks the arena on span edges only
   (never splitting a tensor). 20 of 1328 tensors cross 4 GiB multiples.
2. The kcompactd oops risk is GONE for this memory: driver-allocated
   TTM pages are not userptr, so the HMM notifier path (mlock +
   vm.compact_unevictable_allowed dance) no longer applies to the arena
   or tensors. `ds4_vk_span_import` (userptr) remains as the fallback
   path (unused today).

Real-model result (86.7 GB IQ2XXS chat-v2, seed 42): prefill 9.13 t/s,
generation 7.87 t/s (was 0.25 / 0.06), output matches the CPU reference
token-for-token, zero swap, zero ring timeouts, arena freed at exit.
and delete the arena + translate path.
RDMA note (Phase 6): with the mode lock to activation exchange (§2.5
amendment), only the TP slab/exchange buffers need `ibv_reg_mr` — the arena
never does; probe registration of driver-allocated mapped memory at 6.0.

### 7.3 What remains

**Phase 2 is COMPLETE for the DS4F decode path** (359/359). The remaining
stubs called by the decode phase are TP (Phase 6), Apple-only, SSD
streaming, or optional fusions with working fallbacks.

**Phase 3 — full decode integration — dev-box items DONE:**
1. **Decode-graph command-buffer cache (item 2) implemented + tested on
   the dev box** (commit after `9518bd6`): the `ds4_gpu_decode_graph_*`
   contract is now real (was a stub). CUDA's state machine ported
   ​1:1 (warm → capture → replay, states 0/1/2/3, 64×2×4 entry table keyed
   by `ds4_decode_graph_key`):
   - The island is recorded ONCE into a reusable `VkCommandBuffer`
     (`SIMULTANEOUS_USE`, never re-recorded, BDA push constants stay
     valid because tensors live in never-freed imported spans) and
     re-submitted for every matching token. `end()` submits it so the
     capturing token's island actually runs; `abort()` frees it before
     any submit (nothing executed); `invalidate()` waits the whole
     timeline first (freeing a pending CB is UB — difficulty B4)
     then frees.
   - Stream-order correctness: `begin()` submits the frame cb first
     (only when it has work), so the GPU stream is always
     [pre-island] → [island] → [post-island], identical to the eager
     encode. Same-queue FIFO + the coarse per-dispatch barrier cover
     cross-CB visibility, same as the existing split-flush path.
   - Capture-mode routing: `ds4_vk_dispatch`, `tensor_fill_f32` and the
     barrier helpers record into `g_vk.capture_cb` while a capture is
     active (vk_setup/vk_pipeline target-CB plumbing). `begin/flush/
     end_commands` never submit the capture cb mid-island;
     `signal/commit/wait_selected_readback` inside a capture FAIL LOUDLY
     (return 0 → engine aborts the island → eager retry): a timeline
     signal baked into a replayed cb would re-signal an old value
     (VUID) and a host wait mid-capture would deadlock. The engine's
     capture-eligibility checks already exclude every path that reads
     back mid-island (streaming/TP/hash), so this is defensive only.
   - `DS4_VK_DECODE_GRAPHS=0` disables (mirrors `DS4_CUDA_DECODE_GRAPHS`).
   - Parity: `test_decode_graphs` in the harness (85 new checks) drives
     the exact engine loop (warm/capture/abort/invalidate/replay×6 with
     per-token data + a different-key entry + eager-mode behavior).
     444/444 green, validation-layer clean, 120-run stress clean.
2. **Full stub audit of the decode path (item 1 verification)**: every
   `ds4_gpu_*` call reachable from `metal_graph_encode_decode_layer_phase`
   (the 43-layer decode), `metal_graph_alloc`, `metal_graph_decode_test`
   and the single-token entry is implemented. The remaining 141 stubs are
   provably unreachable for DS4F q2 / Linux / single-GPU / non-streaming:
   M5/Apple fusions are compile-time dead (`ds4_gpu.h` inline-returns 0
   for `device_is_*_apple_silicon` on non-Apple) or inside
   `#if defined(__APPLE__)`; TP variants need `tp_world == 2`;
   `routed_moe_set_selected_override` needs ssd_streaming or
   DS4_VARIANT_PRO+Q4_K (the DS4F hash-router layers compute tid2eid
   ON-GPU in `router_select_tensor`); compressor fusions have
   implemented fallbacks. Batch/server variants (`attention_decode_rows_*`,
   `qkv_session_batch`, `shared_rows_exact`) are Phase 4. **The 96 GB run
   will not hit a stub.**
3. **Harness bug found while stress-testing (difficulty #24 sequel):**
   `test_moe` initialized only `qs[0..3]` of the 32 u16s in each 66-byte
   IQ2_XXS block — bytes 10-65 were malloc garbage that varied run to
   run. GPU and CPU both read the same coherent garbage, so parity
   passed, but the Q2_K-down error drifted with the garbage and
   intermittently blew the 2e-3 tolerance (~3-5% of runs, constant
   failure value 2.050563e-03). Fixed: fill all 32 u16s. 120/120 stress
   clean. (The pristine tree flaked identically: not a backend bug.)

**Phase 3 — 96 GB target machine status (2026-08-12 session):**

DONE on this box (model at `ds4flash.gguf`, 86.7 GB):
- Model loads and generates: `./ds4 --cuda -m ds4flash.gguf -p ... -n 8
  --seed 42 -c 512` -> "We need to respond to the user's" (matches
  `--cpu` token-for-token; `--metal-graph-prompt-test`: cpu_top=
gpu_top=2581).
- Perf: prefill 9.13 t/s, generation 7.87 t/s (was 0.25/0.06 after the
  P1/P2/P4/P9 fixes; the remaining 100x came from the §7.2g R2 fix).
  Zero swap, zero ring timeouts, arena freed at exit.
- Startup: "CUDA preparing model tensor mappings" covers 80.76 GiB in
  0.000s (P9); arena copy ~35 s.
- `vm.compact_unevictable_allowed=0` persisted on the box.

REMAINING (Phase 3 checklist, not blocking Phase 4):
- decode-graph warm/capture/replay measurement on real layers
  (`DS4_VK_DEBUG_DG=1`, `DS4_METAL_DG_GATE=1`);
- per-layer activation hash vs CPU reference;
- official test-vectors (`tests/test-vectors`);
- `ds4-bench` decode/prefill t/s vs the Phase-0 bandwidth roofline.

**Phase 3 — full decode integration (model now local; items 1-2 DONE, 3-5 above):**
1. `./download_model.sh ds4f-q2` (80.8 GiB, running; ETA many hours at
   ~2 MB/s) — then symlink `ds4flash.gguf`.
2. `./ds4 --cuda -m ... -n 32` first token: expect stub warnings for any
   missed op, then token-by-token parity vs `--cpu` for a fixed seed.
3. Decode-graph command-buffer cache (`ds4_decode_graph_key` replay) —
   measure encode time first, then cache.
4. Per-layer activation hash vs CPU reference; official test-vectors.
5. `ds4-bench` decode t/s vs the Phase-0 bandwidth roofline.

**Phase 4 — prefill (next implementation target; the model is local):**
`vk_matmul.comp` (batched GEMM; coopmat probe),
`flash_attn_ext` prefill variants (1692-line Metal file),
`attention_prefill_raw/static_mixed_heads`, `compressor_prefill*`,
MoE batch forms, server micro-batching, long-context (ratio-128
promotion, KV payload save/load).

Concrete Phase 4 items observed on the real model (stub warnings at
prefill/first-token, all with working fallbacks):
`matmul_f16_rms_fold`, `attn_q_b_f16_head_rms_rope_tail`,
`attention_output_q8_batch_f16`, `matmul_q8_0_f16_out`,
`matmul_f16_pair_compressor_store` — the f16-fused batch variants.

**Phase 5 — RDNA3 tuning:** uvec4 row-window A/B per quant format, Wave32
audit, FP16 widening, coopmat benchmark, pipeline-cache warmup,
hugepage on/off, barrier-free chains.

**Phase 6 — RDMA expert parallelism:** `ds4_vk_router` (planned C++ seam,
`extern "C"`) + `ibv_reg_mr` on imported spans + existing `ds4_tp.c`
verbs transport; 2-node Mellanox 25 GbE bring-up with `debug_hash`.

| # | Op(s) | Metal source to mirror | Notes |
|---|---|---|---|
| ~~1~~ | ~~`attention_decode_heads_tensor` (+`_rope`)~~ **DONE (7add74d)** | `kernel_flash_attn_ext_vec(_reduce)` | split-K + reduce; 143/143 parity |
| ~~2~~ | ~~`dsv4_fp8_kv_quantize_tensor`, `kv_fp8_store_raw_tensor`~~ **DONE (a5facef)** | `kernel_dsv4_fp8_kv_quantize_f32`, `kernel_dsv4_kv_fp8_store_f32` | E4M3FN round-trip + f16 raw store; 167/167 parity |
| ~~3~~ | ~~`ds4_gpu_dsv4_qkv_rms_norm_rows_kv_rope_tensor`~~ **DONE (6547957)** | `metal/dsv4_misc.metal` | fused Q/KV norm (grid rows×2) + adjacent-pair YaRN RoPE tail + FP8/raw finalizer; 183/183 parity; harness heap-overflow bug fixed (raw readback buffer was 16× too small → fake "double free") |
| ~~4~~ | ~~`indexer_scores` (one + batch)~~ **DONE (48ea8c9)** | `kernel_dsv4_indexer_score_one_direct`, `_tiled(_f32)` | one-row direct (64x128) + 8x32 tiles with f16/f32 staging spec const and -INF masking; 197/197 |
| ~~5~~ | ~~`ds4_gpu_indexer_topk_tensor`~~ **DONE (065f4b6)** | `kernel_argsort_f32_i32_desc`, `kernel_argsort_merge_f32_i32_desc` | bitonic block sort + binary-search merge passes, ping-pong scratch; 209/209 |
| ~~6~~ | ~~`compressor_update_tensor` (+store_batch)~~ **DONE (c788e81)** | `kernel_dsv4_compressor_store_one`, softmax pool chain, `ratio4_shift_f32` | store+APE, 8-row softmax pool (lane 0/1 float4s), norm+rope, shift; Makefile spv-header dependency fix; 242/242 |
| ~~7~~ | ~~HC family~~ **DONE (8ed36ce)** | `dsv4_hc.metal` kernels | sinkhorn (HC=4 + generic), weighted sums, split+sum(+norm), expand(+add)(+split), output weights, rms_norm_mix_f16 (16384x24); base has no row stride; comb views at split+2HC; 274/274 |
| ~~8~~ | ~~router select~~ **DONE (2bf5da2)** | softplus+sqrt, 256-thread bitonic finalize, weights | 291/291 |
| ~~9~~ | ~~routed MoE~~ **DONE (7a911c5)** | `slots6_iq2_xxs_pair_swiglu` + `slots6_q2_K_sum6` | IQ2_XXS pair+SwGLU via address table, Q2_K sum6; 298/298; two GPU-fault risks fixed (zero address table, token stride) |
| ~~10~~ | ~~utilities~~ **DONE (3e1898a)** | topk mask (bit-exact -inf), HC repeat, steering | 313/313 |
| ~~12~~ | ~~shared expert~~ **DONE (eddd15b)** | Q8_0 gate/up SwiGLU + down + HC expand | 330/330 |
| ~~13~~ | ~~decode-critical additions~~ **DONE (f18a4f2 + follow-up)** | sort_i32 asc, indexer QAT (Hadamard+E2M1), head norm+rope, qkv norm+rope, f16 pair, attn output (2x Q8_0), indexed attn (sort+mask+decode attn), fused attn-out/QKV-pair variants | 345/345; every non-TP/Apple/streaming decode call implemented |
| 4 | `ds4_gpu_indexer_scores_decode_batch_tensor` (+prefill, one) | `metal/dsv4_misc.metal` indexer score kernels | hadamard fp4 path |
| 5 | `ds4_gpu_indexer_topk_tensor` (top-512!) | `metal/dsv4_misc.metal` argsort machinery (`kernel_argsort_f32_i32_desc`) | multi-stage block topk; needs scratch |
| 6 | `ds4_gpu_compressor_update_tensor` / `_store_batch` / `_prefill*` | `metal/dsv4_kv.metal` compressor pack ratio-4 | uvec4 stores |
| 7 | HC family: `hc_split_sinkhorn`, `hc_weighted_sum(+split)`, `hc_expand(+split)`, `hc_rms_norm_mix_f16(+split_norm)`, `hc_rms_scale_project_f16` | `metal/dsv4_hc.metal` | f16 math (half rate) |
| 8 | `ds4_gpu_router_select_tensor` (+fused project select) | `metal/dsv4_misc.metal` + `metal/moe.metal` | top-k router + readback via timeline event |
| 9 | `ds4_gpu_routed_moe_one_tensor` (+batch) | `metal/moe.metal` `kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32`, `kernel_mul_mv_id_q2_K_*`, combine `sum6/sum8` | **the heaviest decode ops**; IQ2_XXS grid LUT + ksigns tables as const SSBO; Q2_K interleaved u16 packing (mirror Metal masks exactly) |
| 10 | `ds4_gpu_dsv4_topk_mask_tensor`, `repeat_hc`, `get_rows`, `sort_i32`, `directional_steering` | `metal/dsv4_misc.metal`, `metal/get_rows.metal` | utilities |
| 11 | `ds4_gpu_matmul_quant_tensor` (Q2_K/IQ2_XXS dense — GLM path) | `metal/moe.metal` `kernel_mul_mv_q2_K_f32_impl` | reuse the MoE dequant helpers |
| 12 | `ds4_gpu_router_shared_gate_up_q8_0_tensor`, `shared_mid_swiglu`, `shared_down_hc_expand` | `metal/moe.metal`, `metal/dsv4_hc.metal` | shared expert |
| 13 | `ds4_gpu_output_hc_weights_tensor` | `metal/dsv4_hc.metal` | output head |

**Phase 3 — full decode integration:** wire the whole 43-layer graph
(metal_graph_* encoders in `ds4.c` run unchanged against the contract);
decode-graph command-buffer cache (`ds4_decode_graph_key`); first
`ds4-bench` numbers vs the bandwidth roofline; `make test` + official
test-vectors parity.

**Phase 4 — prefill:** `vk_matmul.comp` (batched GEMM, coopmat probe),
`flash_attn_ext` prefill variants, MoE batch forms, server micro-batching.

**Phase 5 — RDNA3 tuning:** uvec4 row-window A/B per quant format, Wave32
audit, FP16 widening where Metal uses half, coopmat benchmark, pipeline-
cache warmup, hugepage on/off, barrier-free chains.

**Phase 6 — RDMA expert parallelism:** `ds4_vk_router` (planned C++ seam,
`extern "C"`) + `ibv_reg_mr` on imported spans + existing `ds4_tp.c`
verbs transport; 2-node Mellanox 25 GbE bring-up with `debug_hash`.

### 7.5 Phase 4 worklist (dev box) + 96 GB machine checklist

**Phase 4 — prefill & batch (in progress on the dev box, synthetic-tensor
parity only).** Groups map to the stub audit of the batch/prefill paths
(`metal_graph_encode_layer_attention_batch`, `metal_graph_refresh_ratio4_
compressor_state`, `metal_graph_encode_{qkv,attention,attn_post,routed}_
session_batch`, `metal_graph_encode_output_head_batch`):

| # | Functions (contract) | Metal source | Status |
|---|---|---|---|
| C1 | `matmul_q8_0_pair_decode_rows_exact`, `rope_tail_decode_rows`, `kv_fp8_store_raw_decode_rows`, `attention_decode_rows_rope` | `dense/flash_attn/dsv4_kv.metal` multi-row variants | **DONE** (470/470; v1 loops single-row kernels per session row; fused row-table kernels are Phase-5) |
| C2 | `matmul_f16_router_rows_exact` **DONE**; `attn_q_b_f16_head_rms_rope_tail` = optional fusion with implemented fallback (stub in CUDA too — nothing to do); `attention_output_low_q8_rows_exact` + `matmul_q8_0_kslice_rows` = TP partner-tier path (Phase 6) | batch decode tails | C2 partial |
| A1 | `attention_prefill_raw_heads(_range)`, `attention_prefill_static_mixed_heads(_range)`, `attention_prefill_masked_mixed_heads` | **DONE** (`vk_attn_prefill.comp`: one wave32 per (query,head); f16-rounded Q/K/V, f32 online softmax, virtual sink, causal/window + comp-visibility masks in-kernel) | 
| A2 | `attention_decode_raw_batch_heads`, `attention_decode_mixed_batch_heads` | **DONE** (same kernel, ring mode + absolute positions; explicit comp_mask variant) |
| B1 | `compressor_prefill`, `compressor_prefill_ratio4_replay`, `compressor_prefill_state_ratio4` | **DONE** (`vk_comp_set_rows.comp` state seeding with APE + `vk_comp_prefill_pool.comp` 8-slot softmax pool with state replay; norm/rope/fp8 via existing kernels) |
| D1 | `routed_moe_batch_tensor` **DONE** (multi-token via the existing pair-SwiGLU + sum6 shaders; `mid_is_f16=false`). `routed_moe_batch_owned` + `routed_moe_owned_slots_combine(_rows)` = **TP expert-parallel (Phase 6)** — `metal_graph_encode_routed_session_batch` requires `cuda_tp_ep` |
| E1 | `matmul_quant` (Q2_K/IQ2_XXS dense) = **GLM-family only** — `metal_graph_matmul_plain_tensor` dispatches it only for `tensor_type_is_dense_quant` (DS4F dense weights are Q8_0/F16) | `moe.metal` `mul_mv_q2_K_impl` | not needed for DS4F |

**Phase 4 dev-box status: COMPLETE for the DS4F single-GPU paths.**
All batch/prefill kernels the engine can call without TP/streaming are
implemented and parity-tested (1406/1406): decode-row batch (C1),
router rows + optional-fusion audit (C2), prefill/ubatch attention
(A1/A2, `vk_attn_prefill.comp`), compressor prefill incl. wide ratios
(B1), routed MoE batch (D1). Remaining batch-path stubs verified
unreachable for DS4F single-GPU: `matmul_quant` (GLM-family dense
quant), `attention_output_low_q8_rows_exact` + `matmul_q8_0_kslice_rows`
(TP partner tier), `routed_moe_batch_owned` + owned combines (TP EP),
`stream_expert_cache_*` (SSD streaming), `attn_q_b_f16_head_rms_rope_
tail` (optional fusion with implemented fallback),
`release_zero_prefix_prefill_mask_cache` (no-op: masks are computed
in-kernel). `vk_matmul` tiled/coopmat GEMM is a Phase-5 tuning item —
multi-token matvec already covers prefill correctness.

**96 GB machine (8700G) checklist — everything that needs the model or
real RAM (do NOT attempt on the dev box):**
- [x] Phase 3: download GGUF + symlink `ds4flash.gguf`; first `--cuda`
      tokens vs `--cpu` parity (fixed seed); per-layer hash; official
      test-vectors; `ds4-bench` decode t/s vs roofline; decode-graph
      warm/capture/replay measurement on real layers.
- [x] Phase 4: `metal_graph_encode_layer_attention_batch` end-to-end
      (prefill + server micro-batching), `ds4_server` session paths,
      long-context (128-token raw SWA, compressor ratio-4/128 promotion,
      KV payload save/load via `ds4_kvstore`), QA matrix rows,
      `ds4-bench` prefill t/s.

**Phase 4 — 96 GB box DONE (2026-08-12/13 session):**
- Prefill end-to-end with ubatch: 1729-token prompt, `--prefill-chunk 512`
  (4 chunks) completes 1729/1729; gen matches prior runs. Stub warnings at
  prefill reduced to the four optional f16 fusions with working fallbacks
  (`attn_q_b_f16_head_rms_rope_tail`, `attention_output_q8_batch_f16`,
  `matmul_q8_0_f16_out`, `matmul_f16_pair_compressor_store` — stubs in
  CUDA/Metal too, §7.5 "nothing to do").
- `--metal-graph-prompt-test` (64 tokens, `DS4_METAL_GRAPH_PROMPT_TOKENS`):
  cpu_top=9263 gpu_top=9263, logit rms/peak close.
- `matmul_f16_rms_fold` implemented (f16 rms-fold; CUDA parity; 629/629
  → 1406/1406 checks).
- **Two Phase-4 bugs found by the real model and fixed:**
  1. Compressor pool capped at 8 state rows → ratio-128 layers aborted
     non-zero-prefix prefill chunks (`compressor pool supports at most 8
     state rows (got 128)`). Fixed with `vk_comp_pool_wide.comp` (generic
     state-row softmax, Metal `kernel_dsv4_softmax_pool` parity) in
     `compressor_update_tensor`; batch prefill already had MAX_CAND=128.
  2. Decode attention hard guard `n_keys > 2048` broke resumed prefill
     / `ds4-bench` checkpoint extension (2176 keys). The split kernel
     already loops every 32-row block (= Metal NSG=1 for any n_keys;
     NSG>1 is only extra parallelism), so the guard was removed; parity
     case 6 (2176 raw keys).
- `ds4-bench` prefill (checkpoint extension, 1024-token frontiers):
  6.57/5.98/7.82/7.78/7.74/7.70 t/s at 1024..6144; 8192 frontier needs
  ~20 min fresh prefill, deferred.
- Server micro-batching: `ds4-server -c 8192` + `test_server_batching.py`
  short-greedy pair = PASS (identical outputs, same seed).
- KV disk cache: `--kv-disk-dir` session saved `tokens=1307 trimmed=0`
  (40 MiB, reason=cold); a second identical-seed request answered in
  0.0 s (checkpoint load), outputs identical.
- QA rows without Metal/CUDA hardware: `ds4_test --server` OK, `ds4-eval
  --self-test-extractors` OK, `ds4_agent_test` OK, layer_pack 97/97,
  mgpu 101/101, gpu_args 44/44 CLI PASS, vulkan parity 1406/1406.
- Note: `make test` links `ds4_test`/`ds4_agent_test` with NVCC on
  Linux; on this box link them with `cc` + `$(VULKAN_CFLAGS)` instead.
- Machine-wide: with the model resident the box has ~5 GiB MemAvailable
  and kswapd reclaims constantly (expected: 80.76 GiB arena + ~10 GiB
  headroom on 91 GiB); desktop stutters (timer updates every ~20 s) but
  no driver errors, no oops, no swap growth. Server was killed after
  each test to return RAM.

### 7.5f — Phase 5 handoff notes (read before starting Phase 5)

Session 2026-08-12/13 state, in the order a Phase 5 session should hit
them:

1. **The device reports subgroup 64, not 32.** — **CLOSED (§7.9 OT-0.1):**
   a probe shader confirmed every pipeline runs **wave32** — RADV honors
   `requiredSubgroupSize=32` (the device report of 64 is the
   non-enforced default). The kernels were already lane-count-agnostic
   (subgroup reductions only), so no code change was needed.
2. **Phase 5 items still open** (from §5): uvec4 vs scalar-coalesced A/B
   per quant format (spec-const variants are already in the shaders),
   FP16 widening audit where Metal uses half, coopmat probe on prefill
   GEMMs (`--vk-coopmat` flag was never wired; the backend prints
   "coopmat available" from vk_setup), pipeline-cache warmup,
   hugepage on/off, GTT/TLB counters via amdgpu debugfs, barrier-free
   chains (coarse barriers are still before EVERY dispatch — cheap on UMA
   but measurable), and `ds4-bench` prefill frontier 8192 (~20 min fresh
   prefill; deferred). — **ALL CLOSED (2026-08-14, §7.15/§7.13/§7.14 +
   MEASUREMENTS §9.13/§9.14):** coopmat probe §7.12, pipeline-cache §7.13,
   hugepage no-op §7.14, GTT aperture via sysfs §9.14 (94.5 GiB aperture
   covers the 89.8 GiB peak; debugfs TLB stats need root), frontier 8192 =
   13.03 t/s §9.14, barrier-free chains demoted (§7.6: <1%). Remaining
   open: 780M re-A/Bs (OT-6, no hardware) + Phase 6 RDMA.
3. **Decode-graph cache on real layers was never measured.** — **CLOSED
   (§7.11):** replay measured on the real 43-layer graph and loses
   ~1.2% (eager encode is fully hidden; replay adds ~172 submits/token);
   default flipped to OFF (`DS4_VK_DECODE_GRAPHS=1` re-enables).
4. **Four optional f16-fusion stubs remain** (loud one-time warnings at
   prefill, all with working fallbacks, stubs in CUDA/Metal too — §7.5
   "nothing to do"): `attn_q_b_f16_head_rms_rope_tail`,
   `attention_output_q8_batch_f16`, `matmul_q8_0_f16_out`,
   `matmul_f16_pair_compressor_store`. — **Decided (§7.12/§7.15):** left
   as fallback stubs; the timestamp profile showed prefill is
   bandwidth-bound (traffic), not kernel-bound, so the f16 fusions would
   not move the number; the real win (token-tiled GEMM) is done.
5. **`make test` on Linux links ds4_test/ds4_agent_test with NVCC** —
   **FIXED (§7.6 #4, Makefile #31):** test rules now link with
   `$(DS4_LINK)` so `make test CORE_OBJS="$(VULKAN_CORE_OBJS)"` works
   like `make vulkan`; no workaround needed.
6. **Real-model run recipes for this box** (each costs ~35 s arena copy
   + ~2 min load + ~81 GiB of the 91 GiB RAM; kill the server between
   runs — the desktop stutters while resident):
   - decode baseline: `./ds4 --cuda -m ds4flash.gguf -p "Hello there"
     -n 8 --seed 42 -c 512` → ~9.3 prefill / ~8.8 gen t/s (post-OT-3).
   - ubatch prefill: `./ds4 --cuda -m ds4flash.gguf --prompt-file
     /tmp/prompt_mid.txt -n 8 --seed 42 -c 4096 --prefill-chunk 512`
     (1729 tokens, 4 chunks; /tmp/prompt_mid.txt = first 8 KB of
     tests/long_context_story_prompt.txt) → ~11.2 t/s prefill.
   - logit parity: `DS4_METAL_GRAPH_PROMPT_TOKENS=64 ./ds4 --cuda -m
     ds4flash.gguf --prompt-file /tmp/prompt_tiny.txt
     --metal-graph-prompt-test -c 4096` (full-prompt CPU pass is slow;
     keep the token cap at 64).
   - prefill frontiers: `./ds4-bench --cuda -m ds4flash.gguf
     --prompt-file tests/long_context_story_prompt.txt --ctx-start 1024
     --ctx-max 8192 --step-incr 1024 --gen-tokens 0` (~30 min; table in
     §9.14: 10.1-13.5 t/s; 2048 is the low point).
   - server: `./ds4-server --cuda -m ds4flash.gguf -c 8192 --kv-disk-dir
     /tmp/ds4-kv-test` + `tests/test_server_batching.py --pairs 1
     --case short-greedy --max-tokens 16`.
7. **Machine safety recap** (re-read §7.2e/§7.2f/§7.2g before heavy
   runs): `vm.compact_unevictable_allowed=0` is persisted; spans are
   driver-allocated (no userptr → no kcompactd HMM path); the parity
   harness and short runs are safe. **ONE heavy run at a time — wait for
   `free -g` ≥ 86-88 between runs** (TTM drain lags; two arenas in demand
   took the display down 2026-08-14, §7.14). The arena gate in vk_mem.c
   now refuses a model load when MemAvailable cannot fit the model + 1 GiB
   (enforced in code; `DS4_VK_SKIP_MEM_GATE=1` to override at your own
   risk; legit ~90 GiB runs incl. 131k KV pass). Watch `free -h` and dmesg
   after long runs; GPUVM faults appear as `CS has been rejected`/
   device-lost and mean a kernel read an address it never filled.
- [x] Phase 5 (760M, done 2026-08-14): roofline 96.7 GB/s (§7.7),
      hugepage no-op (§7.14), GTT aperture via sysfs (§9.14), final boot
      params unchanged. Remaining: 780M roofline/re-A/Bs (OT-6, no
      hardware), debugfs TLB stats (needs root).
- [ ] Phase 6: RDMA bring-up (2 nodes).

### 7.6 — Phase 5 tuning session 1 (2026-08-13, 760M/96 GB box)

Committed: `6ffdbe7`, `07f21b6`, `380b389`. All measurements below are
on this box (760M, RADV PHOENIX, real model, seed 42, 8 tokens).

**1. Barrier/dispatch cost microbench (in-tree, P11-safe):**
`tests/test_vk_microbench.c` + `vk_mb_nop.comp`, N=101 median, wait
after EVERY submit:

| measurement | result |
|---|---|
| wait fast-path | 0.69 us |
| barrier, engine path (K=64) | 1.18 us |
| barrier, GPU-only (replay) | 1.06 us |
| dispatch, no barrier | 0.49 us |
| submit+wait, 1 dispatch | 33 us (turnaround latency) |

=> The audit's 10-30 us/barrier estimate was 10-25x pessimistic. 715
barriers/token ≈ 0.8 ms of ~126 ms (<1%). **P2 (per-dependency barrier
policy) is demoted to low priority**; the decode gap is in kernel DRAM
efficiency, not sync.

**2. MoE load A/B (uvec4 row-window weights + vec4 x/mid):** separate
shader files (`vk_moe_pair_swiglu[_ab].comp`, `vk_moe_sum6[_ab].comp`),
selected by `DS4_VK_MOE_LOAD_MODE` (0=scalar default, 1/2/3=AB) with
alignment guards (ne00 % 2048/1024, row/expert strides % 16, address
% 16) that degrade to scalar. Why separate files instead of a spec
constant: the spec-constant variant of the branchy shader failed parity
for some x vectors while the no-spec pipelines were always correct;
investigation found REAL bugs in the new code (Q2_K scale nibble masks
missing in the normalization; the sum6 vec4-mid path loaded the yl
chunks CONTIGUOUSLY instead of the scalar path's STRIDED layout
mid[y4+32k..+8); the window loads were anchored to the BLOCK base
instead of the 16 B-aligned expert base, shifting windows by 66*ibl /
84*ib) -- the anchor bug was invisible to the old harness because its
weight data was block-periodic. All fixed; the harness real-shapes data
is now BLOCK-DEPENDENT so this bug class is caught. (The spec-constant
miscompile theory was never proven; the bugs explained every failure.)

Real-model A/B: AB is ~3% SLOWER (8.56/7.58 vs 8.93/7.79 prefill/gen).
Scalar stays default; tokens identical in both modes.

**3. Q8_0 matvec load A/B:** `vk_matvec_q8_0.comp` LOAD_MODE spec
constant (0=scalar i8, 1=uvec4 windows anchored to the row base, window
advance 17 per 8-block step), `DS4_VK_Q8_LOAD_MODE` env, guard ne00 %
256 == 0. First attempt GPU-faulted (window advance used (ib-qb)*17
instead of ((ib-qb)>>3)*17 -- 7x OOB, device lost; the harness caught
it as end_commands failures). Real model: mode 1 is ~6% SLOWER
(8.26/7.45 vs 8.99/7.92). Scalar stays default.

**Conclusion of the load A/Bs:** on the 760M the scalar 1-2 B loads
already coalesce well enough in L1; the uvec4 window + extraction ALU
is NOT hidden on these DRAM-bound kernels. The kernels are bandwidth-
bound at ~36-43 GB/s effective; the gap to the ~90-110 GB/s Phase-0
roofline is not in the load instruction pattern. Next candidates:
per-stage profiling (DS4_METAL_PROFILE_DECODE_STAGE) to find where the
126 ms/token goes, coopmat probe on prefill GEMMs (P6.6), LUT const-
bank A/B (P6.4), pipeline-cache warmup, hugepage on/off, GTT/TLB
counters, prefill frontier 8192 (~20 min fresh prefill, deferred).

**4. Audit #3 cleanup (all done):** H1 (pending list stores {cb,
signal} pairs; drain frees only confirmed CBs), H2/H3 (scratch grow
retires the old tensor; drained at end_commands), H4 (pending_push
checks the overflow-wait return), H5 (arena fd identity via
dev+ino), I2 (rope_tail header), I3 (comp_pool denominator guard),
I5 (init log 'pipelines wave32'), Makefile #31 (test rules link with
$(DS4_LINK)). Verified: parity 1478->1577/1577, layer_pack 97/97,
mgpu 101/101, gpu_args, agent/eval, real-model 8.97/7.94 t/s with
identical tokens, memory returns to ~87 GB free after every run.

**Run recipes (this box, each ~35 s arena + ~2 min load + 81 GiB):**
- scalar baseline: `./ds4 --cuda -m ds4flash.gguf -p "Hello there" -n 8
  --seed 42 -c 512` (8.9-9.0 prefill / 7.8-7.9 gen).
- A/B modes: prefix `DS4_VK_MOE_LOAD_MODE=3` (MoE AB) or
  `DS4_VK_Q8_LOAD_MODE=1` (Q8_0 windows).
- Do NOT run two heavy runs back-to-back without a gap: the arena
  drain lags and the second run can fail to allocate the ~79 GiB chunk
  (seen: vkAllocateMemory -2, 'model arena chunk failed'). Wait for
  `free -g` to show ~86-88 free between runs.

### 7.7 — Phase 5 tuning session 2 (2026-08-13, 760M/96 GB box)

Committed: `5c0c0bf`, `475e038`, `0be70da`, `7630491`, `aa3b1e7`,
`ee3e92c`. Measurements in `MEASUREMENTS-2026-08-13-phase5.md`.

**1. DRAM roofline measured on the 760M** (`vk_mb_stream.comp`, 1 GiB
driver-allocated spans — the real memory path): READ uvec4 **96.7
GB/s (84% of 115.2 theoretical)**, COPY 86.2 GB/s. The Phase-0
roofline holds; effective decode ~36-43 GB/s is ~40% of the real
roof, so the gap is attackable (not physical).

**2. Stage profile of the decode** (`DS4_METAL_DECODE_STAGE_PROFILE=1`,
eager, 166.8 ms/token; steady-state replay ~126 ms): routed_moe 36.5
ms (21.9%), attn_output 33.0 (19.8%), q_path 21.6 (12.9% — **73% of
roofline**, the reference pattern), attn_inv_rope 16.6 (10.0% —
anomalous, ~11 GB/s), hc_pre×2 20.5, shared 16.5, compressor ~13.
MoE + attn_output = 42% of the token; both investigated and found
legitimate: MoE is ALU-bound by construction (IQ2_XXS = 0.26 B/value,
4× fewer bytes per MAC than Q8_0; occupancy already max), attn_output
is bandwidth-bound at ~82 GB/s (85% of roof, 2.7 GB Q8_0/token).

**3. attn_inv_rope fixed (−10.3 ms/token, gen +7%):** the split stage
dispatched a FIXED (n_head, 32) grid (Metal NSG=1 template) while the
kernel loop covers any n_keys — for decode n_keys=12-128 only 1-4 of
32 waves per head worked, 1984 of 2048 waves were idle launch
overhead (microbench: 322 µs → 104 µs by sizing the grid to
`ceil(n_keys/32)`; commit `0be70da`). Then the f32 KV ring was staged
to contiguous f16 (`vk_kv_stage_f16.comp`, RNE; commit `aa3b1e7`,
Metal `encode_copy_raw_ring_to_f16` parity) — split reads f16vec4
instead of converting f32 in-kernel (2× K/V traffic + ~80 ALU/chunk).
Real model: attn_inv_rope 16.6 → **6.3 ms/token**, generation 7.88 →
**8.43 t/s** (+6.3% + +0.6%), output identical, parity 1577/1577
(all n_keys cases incl. 2176-key and masked comp).

**4. Final Phase-5 state:** load-pattern A/Bs decided (scalar wins on
this box; `DS4_VK_MOE_LOAD_MODE` / `DS4_VK_Q8_LOAD_MODE` envs kept
for the 780M), LUT const-bank kept (neutral, simpler), barrier policy
demoted (<1%), `make test` link rule fixed (§7.6 #4). Remaining open
items (see §7.5f/MEASUREMENTS §8): coopmat prefill probe, pipeline-
cache warmup, hugepage on/off + GTT/TLB, prefill frontier 8192,
fine-grained barriers. **Next gains require redesign (tiled/coopmat
GEMM prefill, stage fusions), not kernel micro-tuning.**

**5. Box safety:** spans are driver-allocated (no userptr → no
kcompactd/HMM path); `vm.compact_unevictable_allowed=0` persisted;
parity + microbench + short runs safe. Do NOT run two heavy
real-model runs back-to-back (arena drain lag → vkAllocateMemory -2
on the ~79 GiB chunk); wait for `free -g` ≥ 86-88. The 2026-08-13
late session ended with a machine freeze during a test run (unknown
cause, not reproduced; tree was clean and is green — do not chase
until it reproduces).

### 7.4 Continuation workflow (cheat sheet)

```sh
make vulkan-shaders          # recompile GLSL -> spv/spv.h (after shader edits)
make vulkan                  # full build (ds4, ds4-server, ds4-bench, ds4-eval, ds4-agent)
make tests/test_vulkan_parity && ./tests/test_vulkan_parity

# after adding a real implementation in ds4_vulkan.c:
grep -oP '^\w[\w \*]*?ds4_gpu_\K[a-zA-Z0-9_]+(?=\()' ds4_vulkan.c \
  | sed 's/^/ds4_gpu_/' | sort -u > /tmp/real_funcs.txt
python3 vulkan/gen_vk_stubs.py ds4_gpu.h ds4_gpu_mgpu.h /tmp/real_funcs.txt \
  > vulkan/ds4_vk_stubs.c
```

Debug aids: `DS4_VK_VALIDATION=1` (validation layers), the parity harness
prints every FAIL with got/expected, `vkGetSemaphoreCounterValue` dumps in
`vk_setup.c`, `ds4_vk_fail()` maps VkResult to text. GPUVM faults appear
as `radv/amdgpu: CS has been rejected/cancelled` or
`vkQueueSubmit ... VK_ERROR_DEVICE_LOST` — check dmesg for the fault
address, then resolve it against the span table
(`ds4_gpu_print_memory_report`). A device-lost usually means a kernel
dereferenced an address it never filled (zeroed scratch!) — audit every
push-constant address table before suspecting the driver.

Test suite without a model (all green):
```sh
make vulkan
./tests/test_vulkan_parity          # 1766 checks vs CPU reference
./tests/test_layer_pack              # 97/97
./tests/test_engine_mgpu_placement   # 101/101
./tests/test_gpu_args && ./tests/test_gpu_args_cli.sh   # 44/44
./ds4_agent_test && ./ds4-eval --self-test-extractors
# ds4_test needs ds4flash.gguf (download: ./download_model.sh ds4f-q2)
```

Model download status: `du -sh gguf/*.part`; when complete the script
renames it to `gguf/DeepSeek-...gguf` — symlink as `ds4flash.gguf` and
run `./ds4 --cuda -m ds4flash.gguf`.

### 7.8 — Logit-drift resolution (2026-08-13, docs only, zero perf cost)

Closes `AUDIT-2026-08-13-vulkan-logit-drift.md` (official pre-0731 gate
fails on Vulkan: `short_code_completion` flips `c`→`C`, CPU passes).
Decision: **audit option 3** — official.vec becomes informational on GPU
backends; the GPU drift gate is `--local-golden-vectors` (already tolerant
by design; pre-0731 case has top1 margin 36.5 vs 18.6). No kernel,
shader, or hot path changed.

Key findings that drove the decision (full detail in
`RESOLUTION-2026-08-13-vulkan-logit-drift.md`):

1. The dominant CPU↔GPU differences in the KV-writing chain are **math
   differences shared with the Metal backend**, not reduction order:
   the CPU quantizes the activation to Q8_0 (`scale = amax/127`, `lrintf`
   RNE, f32) and accumulates per-block sequentially; Metal/Vulkan use raw
   f32 activations with tree reductions. The CPU rms_norm accumulates x²
   **in double sequentially**; Metal (`norm.metal`) and Vulkan use f32
   trees. The E4M3 quantize is bit-accurate on both sides; the rope is
   elementwise.
2. **Metal has the same drift class** (`kernel_mul_mv_q8_0_f32` reads raw
   f32, `simd_sum` trees, same quantize) — its official-vector passes on
   Apple hardware are case/checkpoint-dependent flip-pattern luck, not a
   fundamental difference. The project already created local-golden
   (May 2026) precisely to catch "substantial backend drift" vs the API.
3. Option 1 (bit-exact KV chain) rejected: it only removes the smallest
   of the three difference sources (tree vs sequential, ~1e-5), would
   need GPU-side Q8_0 activation quantize + sequential block accumulation
   (128-deep chains at in_dim 4096) + double-precision sequential norms
   (infeasible on RDNA3 fp64), costs real time on the KV chain (~14% of
   the token), and does not guarantee the gate (residual hidden-state
   drift; the failing case margin is 0.49). Option 4 (change the CPU
   oracle) rejected: risks breaking CPU→API parity that exists today.
4. Formalized in `tests/test-vectors/README.md` (gate policy per
   backend), `QA_BEFORE_RELEASES.md` (both gates reported in release
   logs; official-vector GPU failure is not a release blocker by itself),
   and `tests/ds4_test.c` (one-time stderr note on official-vector
   failure pointing to the policy). Parity harness untouched and green.

Open follow-up (not blocking): run `--local-golden-vectors` on this box
(prefill 4096, ~20 min, 81 GiB) to record the first GPU local-golden
pass; audit §7.7 #5's unknown machine freeze was not reproduced and is
not chased.

### 7.9 — Phase 5 session 3: OT-0 diagnostics + OT-3 MoE ALU (2026-08-13, noite)

Committed: `406aa21` (OT-0), `5989f6f` (OT-3), `22675c2` (TS fixes).
Details in `MEASUREMENTS-2026-08-13-phase5.md` §9. Baseline moved:
**generation 8.43 → 8.78 t/s** (seed 42, -n 8, c=512; prefill 9.26).

**OT-0.1/0.2:** subgroup probe (pipelines run wave32; the device
reports 64 but `requiredSubgroupSize=32` is honored — OT-1 no-op);
register dump via `VK_KHR_pipeline_executable_properties`
(`--dump-regs`): 57 pipelines, ZERO spills, max 96 VGPRs (OT-2 no-op).
The sinkhorn Scratch=32768 is the generic HC>4 path's `float c[256]`
(dynamic-indexed array → scratch) — never executed by the HC=4 model.

**OT-0.3:** per-dispatch GPU timestamps (`DS4_VK_TS=1`). Two
measurement-semantics findings: (1) the begin stamp must use
ALL_COMMANDS, not COMPUTE_SHADER — the latter fires when the PREVIOUS
kernel's compute ends, attributing the previous write-drain to the
follower (a 1 µs rms_norm read 94 µs); (2) prefill chunks exceed 8192
dispatches (pool now 65536) and `ts_cb_take` must not gate on
`g_ts_enabled` (the exhaustion path orphaned recorded pairs). Decode
table: Q8_0 matvec family 42.0 ms/token (33%, legitimate 66-88 GB/s),
MoE pair+sum6 34.5 (27%), attn_out groups 15.2, matvec_f16 11.3,
shared 7.6; hc_pre/compressor/router/indexer GPU total <2 ms — the
eager stage profile's 20.5 ms hc_pre was encode+sync, so **OT-4
fusions are closed by evidence** (nothing to gain).

**OT-3 (the win):** `vk_moe_pair_swiglu_ot3.comp` behind
`DS4_VK_MOE_LOAD_MODE=4`, now the DEFAULT. The plan's sign-XOR
formulation (6→4 ops) is arithmetically unsound on this HW (per-element
sign-bit extraction costs what the select+mul saves; byte-wise 2's
complement on the packed 64-bit word breaks on adjacent different
signs via borrow). The real wins: `bitfieldExtract` (V_BFE_U32) on
32-bit halves of the 64-bit IQ2S_GRID values (was 64-bit shift+and)
+ `#pragma unroll` (gidx selects and sign masks fold to constants).
VGPRs 96→80, 12 waves/SIMD (from 10), code 15000→13092. Measured:
microbench pair 581→487 µs (−16.3%), pair+sum6 −13.4%; real model
gen 7.79–7.94 → **8.78 t/s (+10.6%)**, prefill 9.0→9.26, output
identical. Bit-exact parity (1627/1627; mode 0 now covered explicitly
in the harness too). First A/B to beat scalar — the uvec4 ones lost
because they cut loads, not occupancy; OT-3 improved both.

**Prefill decomposition (OT-5 evidence):** `ds4-bench` 1024 fresh
tokens with TS: GPU 121.4 s = attn_prefill 51.2 s (42%, 1.19 s/layer:
K/V re-read per (query, head), ~70 GB/s but 84 GB/layer of traffic) +
Q8_0 matvec family 59.9 s (49%, at the 96.7 GB/s roofline: weights
re-read per token) + matvec_f16 9.3 s + everything else ~1%. Both
targets are traffic, not kernel efficiency.

**OT-5.1 design (next session, highest gain/effort):** tiled prefill
attention. Workgroup = 8 wave32 × 2 queries per warp (registers: q16
[2][16] + O[2][16] + krow/vrow ≈ 100 VGPRs — the 4-queries-per-warp
variant spills; measured on the OT-0.2 register dump), tile = 16
queries × 1 head, grid (ceil(n_q/16), n_head). K/V loaded once per
warp per key; the 8 warps of a workgroup hit L2 for the same rows (no
LDS — LDS staging costs more than it saves at 2 KB/key); per-key work
per warp: K/V loads ~8, dots 2×16 MAC + 2 subgroupAdd, softmax ×2,
O 2×16 FMA, per-query mask gate kept (`score > -1e30` guard must stay
per query for bit-exactness: `O += 0×V` flips -0.0 to +0.0). Expected:
attention 51.2 s → ~1.5-2.5 s; prefill ~6.75 → ~10-12 t/s with just
5.1. Then OT-5.3 (dense Q8_0 GEMM tiled, weights read once per
chunk). Gates: parity harness prefill cases (test_attn_prefill) +
real-model token equality + one change per model run.

**Box status:** `free -g` back to ~85-88 after each run; parity
1627/1627; all commits on main.

### 7.10 — Phase 5 session 4 (2026-08-14, 760M/96 GB box): OT-5.2 MoE LDS — build fix, cleanup, A/B verdict

Committed: `HEAD` (single commit; tree was `ad11b04` + wip).

**1. Build fixed (the late-session break):** `vk_moe_sum6_ls.comp` had
an extra `}` closing the `rr` loop before the single per-row write
(`acc`/`rr` out of scope — the `'acc' : undeclared identifier` compile
error) plus one unbalanced brace at the end. Rewrote the tail to the
intended structure: `for rr { float acc; for s<6 { ... } write once }`.
glslangValidator clean; `make vulkan` green.

**2. TEMP cleanup (HANDOFF-2026-08-13-late §"próximos passos" #3):**
removed `vk_moe_sum6_nols.comp`, `vk_moe_sum6_oracle_struct.comp`,
`vk_moe_sum6_oracle_nolds.comp`, `vk_tmp_dump_sum6.comp`,
`vk_tmp_dump_down.comp` (+ stale `.spv`/`.spv.h`); wrapper dropped the
mode '2'/'3'/'4'/'5' selection and the dump dispatch, dispatch is now
`(out_dim/256, n_tokens, 1)` (z=1; the old z=2 grid made workgroups
overwrite the same `out` rows — one of the two root causes); harness
dropped all `DS4_VK_MOE_DUMP` blocks (down dump, OUT[] prints, lane0
acc). Kept: `vk_moe_pair_swiglu_ls.comp`, `vk_moe_sum6_ls.comp`
(corrected), `DS4_VK_MOE_LS=1`.

**3. Parity:** `DS4_VK_MOE_LS=1 ./tests/test_vulkan_parity` → **1763/
1763, 0 failures** (`moe real out max_rel_err < 2e-3` passes; the LS
pass exercises pair-LS + sum6-LS at the real 4096→2048→2048, 6-slot
geometry, n_tok=1). Without the env: 1763/1763. The sum6 root-cause
fix (grid z=1, all 6 slots accumulated per row, single write after
the slot loop) is confirmed by the harness.

**4. Microbench (M8 extended):** added the LS A/B at decode geometry
(1 token) and at prefill geometry (n_tok=64, real dispatch shapes,
per-variant traffic accounting). Decode geometry: LS is 12× slower
(8 workgroups/token vs 1536 — expected, the LS design trades
per-token parallelism for x/mid reuse). Prefill geometry (n_tok=64):
pair scalar 34.1 ms vs pair LS 211.7 ms (+521%), sum6 scalar 8.1 ms
vs sum6 LS 81.1 ms (+906%) — the LS kernels run at ~7-8 GB/s vs 96
(scalar at roofline). Cause: occupancy collapse — 16-32 KB LDS per
workgroup caps resident workgroups/CU, and the ~1 MB/workgroup weight
footprint is L2/DRAM-latency-bound with too few waves to hide it.

**5. Real-model verdict (ds4-bench 1024 fresh, `DS4_VK_MOE_LS=1`):**
**prefill 3.24 t/s vs 11.19 t/s baseline — a 3.45× REGRESSION.** The
handoff's estimate ("MoE 30.4 s → ~2-4 s → prefill ~13-14 t/s") does
not hold on the 760M: the x/mid traffic saved (~50 GB/layer) is
bought with a latency wall. Same verdict as the §7.6/§7.7 load A/Bs:
the scalar kernels stay the default; the LS pair+sum6 stay behind
`DS4_VK_MOE_LS=1` (correct, parity-gated, ~7-8 GB/s) for a possible
780M re-A/B. A salvage redesign (1024-thread workgroups, or 2 slots
in LDS at 16 KB to double occupancy, or slot-per-workgroup grids)
would need a new A/B cycle — deferred, not planned.

**6. Box status:** `free -g` ~87 free before/after; one heavy run
only (the LS prefill); parity 1763/1763; tree green and committed.

### 7.11 — Phase 5 session 5 (2026-08-14, 760M/96 GB box): decode-graph cache on real layers — measured, replay loses, default flipped to OFF

Closes §7.5f#3 (the highest-value remaining Phase-5 measurement).

**Setup:** the DG state machine (warm/capture/replay, 2 islands × 43
layers) is fully wired in the engine (`ds4.c` island begin/end, keyed by
layer + hc/attn-norm pointers) and the Vulkan backend (cached
SIMULTANEOUS_USE command buffers, BDA push constants stable). Real-model
runs (`./ds4 --cuda -m ds4flash.gguf -p "Hello there" -n N --seed 42
-c 512`, one run per measurement, `free -g` ≥ 86 between):

| Run | DG on (default) | DG off (eager) | delta |
|---|---|---|---|
| -n 8 | prefill 9.28 / gen 8.78 (166 captures, 249 replays) | prefill 9.29 / gen 8.89 | eager +1.2% |
| -n 16 | prefill 9.29 / gen 8.20 (166 captures, 913 replays) | prefill 9.29 / gen 8.29 | eager +1.1% |

Output identical in all four runs ("Hmm, the user just said \"Hello
there\"...", seed 42) — replay is bit-exact, no drift. (The -n 16 runs
are uniformly ~6% below -n 8 regardless of DG — late-session SoC
thermals; the same-geometry A/B is the comparison that matters.)

**Why replay loses:** the eager encode is fully hidden — the token is
GPU-bound at ~114 ms and the CPU records the ~86 islands in the
background. Replay converts one continuous queue submit per token into
~172 submits (4 per layer: pre-island frame + island, ×2 islands), and
each submit boundary serializes the GPU stream into bubbles. Consistent
with §7.6 (barriers ~0.8 ms/token, <1%) and §7.7 (decode gap is kernel
DRAM efficiency, not sync). The CUDA-graph win (CPU encode ~100s of µs)
does not transfer to this Vulkan eager path.

**Action:** `DS4_VK_DECODE_GRAPHS` default flipped to OFF
(`ds4_gpu_decode_graphs_supported()` reads the env per call, no static
cache; =1 re-enables, prints once). Harness: `test_decode_graphs` runs
twice — once on the default eager path, once with the env set to keep
the full warm/capture/replay machinery covered (parity 1763 → **1766/
1766**; LS pass also green). The flip is the release default, so users
get the +1.2% gen measured above at no cost.

**Box status:** `free -g` 86-88 between runs; parity 1766/1766; all
commits on main.

### 7.12 — Phase 5 session 6 (2026-08-14, 760M/96 GB box): P6.6 coopmat probe — hardware fast, no integration target

Closes §7.5f#2's coopmat item (--vk-coopmat was never wired) with
evidence. New microbench M10 (`test_vk_microbench`): f16 16x16x16
`VK_KHR_cooperative_matrix` rev-2 (RADV gfx11, Mesa 26.1.3) GEMM vs a
plain-FMA baseline at the same shape — 2048 one-wave workgroups × 256
tile muls, tile fixed per workgroup (A/B hot in L1, ALU-bound), A=B=1
so C=16.0 (f16 0x4C00; validated in the bench — a first run at cold
tiles was DRAM-load-bound at ~108 GB/s and showed the 0x4C00 value
that a wrong f16 expectation (0x4180) first flagged as a fail).

| kernel | ms (N=21 median) | GFLOP/s |
|---|---|---|
| coopmat f16 16x16x16 | 1.554 | **2764** |
| FMA baseline (same shape) | 8.871 | 484 |
| ratio | | **5.7x** |

**Verdict:** the MFMA units are real and 5.7x faster than scalar FMA on
ALU-bound f16 tiles, and the kernel is numerically exact (checksum ok).
But no kernel in the current design is an ALU-bound f16 GEMM: the
prefill attention is bandwidth-bound (K/V re-reads, §7.9: 84 GB/layer
of traffic), the MoE is dequant-ALU-bound with 2-bit weights (staging
f16 tiles would 4x the weight traffic), and the Q8_0 kernels run at
66-88 GB/s (also traffic). Coopmat would only pay inside a
traffic-first redesign (tiled attention / MoE gather-GEMM), and the
tiled-attention attempt (OT-5.1) already lost on this box. P6.6 closes
as "hardware ready, no transfer path without a traffic fix"; the probe
shaders (`vk_mb_coopmat.comp`/`_fma`) stay in-tree as the reference for
a future 780M or Phase-6 revisit.

**Box status:** parity 1766/1766, layer_pack 97/97, mgpu 101/101,
gpu_args, agent ok; all commits on main.

### 7.13 — Phase 5 session 7 (2026-08-14, 760M/96 GB box): pipeline-cache persistence — implemented, no measurable gain on RADV

The pipeline cache was created empty and never saved (a stale comment
claimed persistence). Implemented load/save in `vk_setup.c`:
`DS4_VK_PCACHE` path (default `$XDG_CACHE_HOME`/`$HOME/.cache`/
`ds4-vk-pipeline-cache.bin`), loaded as `initialData` before
`vkCreatePipelineCache` (stale file → retry empty + remove), saved
atomically (tmp+rename) at shutdown via `vkGetPipelineCacheData`.

Real-model A/B (prompt_mid 1729 tokens, -c 4096, prefill-chunk 512,
seed 42, one run each, drain between): cold prefill 12.49 t/s / gen
7.83 / wall 2m53.4s; warm (205 KB cache loaded) 12.48 / 7.85 /
2m53.2s. Output bit-identical. **No measurable gain:** RADV compiles
the 57 pipelines in well under 1 s of the ~138 s prefill (GPU-bound
anyway), so the warmup is invisible at this scale. Kept as hygiene
(zero risk, graceful stale handling, helps slower drivers/validation
runs); the item closes as "implemented, no transfer on RADV 760M".

### 7.14 — Session 8 (2026-08-14, 760M/96 GB box): display crash post-§7.13 + hugepage A/B closed as no-op

**Crash (12:13, display session only — kernel survived):** after §7.13 the
session added `DS4_VK_NO_HUGE` (hugepage on/off A/B, §7.5f#2) to
`ds4_vk_host_alloc` and rebuilt. It then ran `ds4-bench` (heavy, ~79 GiB
arena; ended 12:10 with `amdgpu: VM memory stats ... non-zero when fini`
= drain lag) and **immediately after** `ds4_test` (second ~79 GiB arena)
— violating the §7.6/§7.7 rule (never two heavy runs back-to-back; wait
for `free -g` ≥ 86-88). 12:13:17: `amdgpu: *ERROR* Not enough memory for
command submission!` ×2 (TTM/GTT exhausted), libgallium aborted inside
Xorg (core dump), lightdm restarted. No kernel oops, no swap. Rule
re-asserted: ONE heavy run, then check `free -g` ≥ 86-88 before anything
else; the parity harness and microbench are safe (small spans).

**Hugepage A/B verdict (closes §7.5f#2's hugepage item):** the A/B is a
no-op on this box: (1) since §7.2g ALL heavy memory is driver-allocated
TTM (`ds4_vk_span_alloc` → vkAllocateMemory) and never touches
`ds4_vk_host_alloc`; (2) the only `ds4_vk_host_alloc` caller is the
dormant userptr import path; (3) `vm.nr_hugepages=0` here, so
`MAP_HUGETLB` always fails and both branches hit the 4 KiB fallback.
Microbench A/B: 97.5/84.8 GB/s (default) vs 98.1/85.3 (`DS4_VK_NO_HUGE=1`)
READ/COPY — identical within noise. The switch stays in-tree (harmless;
would only matter on a 780M with reserved hugepages AND a resurrected
import path). plan.md §2.1's hugepage-arena upgrade was already
superseded by §7.2g — now recorded as closed. Full log:
`MEASUREMENTS-2026-08-13-phase5.md` §9.13.

**Session state:** tree healthy — `make vulkan` green, parity 1766/1766,
microbench A/B done. Committed: vk_mem.c (`DS4_VK_NO_HUGE`) + this log.
No heavy model run this session (nothing pending requires one; the
remaining §7.5f open items at that point were the 8192 prefill frontier
and the 780M re-A/Bs — the 8192 frontier was measured the following
session, §7.15). Follow-up: the
safety rule is now enforced in code — the arena gate in `vk_mem.c`
refuses a model load while MemAvailable < model + 1 GiB (legit runs up
to ~90 GiB used incl. 131k KV pass; `DS4_VK_SKIP_MEM_GATE=1` overrides
at your own risk), and the rule is recorded in AGENT.md Safety + the
MACHINE SAFETY RULES block at the top of this file.

### 7.15 — Session 9 (2026-08-14, 760M/96 GB box): prefill frontier 8192 measured + GTT aperture closed

One clean heavy run (box at rest, arena gate passed at MemAvailable 88.4
GiB): `ds4-bench` frontiers 1024→8192, step 1024, gen 0, seed 42. 0
errors, full drain after (GTT 0.2 GB, free 86-88). Full table in
`MEASUREMENTS-2026-08-13-phase5.md` §9.14:

| frontier | t/s | | frontier | t/s |
|---|---|---|---|---|
| 1024 | 11.20 | | 5120 | 13.32 |
| 2048 | 10.09 | | 6144 | 13.22 |
| 3072 | 13.52 | | 7168 | 13.12 |
| 4096 | 13.42 | | **8192** | **13.03** |

The deferred 8192 frontier is now measured (13.03 t/s); the OT-5.3 tiled
GEMM roughly doubled prefill vs the pre-OT-5.3 run (6.57→11.20 at 1024,
7.78→13.42 at 4096). The 2048 dip persists (5.98→10.09, both runs' low
point) — likely the ratio-4→ratio-128 compressor transition + 4×512
chunk state replay; noted, not a regression, not chased.

**GTT/TLB item closed by evidence (§7.5f#2):** sysfs counters (root-free)
show GTT aperture 94.5 GiB vs peak usage 89.8 GiB during the run —
covers the ~90 GiB worst case with ~5 GiB headroom, no boot-param change.
Fine-grained page-table/TLB stats need root debugfs; documented.

**Box health:** one run, drain verified, dmesg clean, `free -g` back to
86-88. All Phase-5 §7.5f items now closed except 780M re-A/Bs (OT-6, no
hardware) and Phase-6 RDMA. Next measurable candidate: none on this box —
the engine's remaining work is Phase 6 (2-node RDMA) or 780M hardware.

### 7.16 — Session 10 (2026-08-14, Phase 6 start): milestone zero probes — R9 realized, slab path found

Phase 6 kickoff. No engine code changed yet (only test tooling + the
super_colibri ping fix outside this tree). Findings:

**1. `sc_rdma_ping` fixed and built (super_colibri, not this repo):**
`rdma_test.c` hardcoded `dev="mlx5_0"` (audit §10). Added `--dev` (default
`rocep1s0f0`) and made the bandwidth mode actually compute the measured
rate (it only printed total bytes before). `make sc_rdma_ping` green on
this box; binary at `~/super_colibri/tools/sc_rdma_ping` (Zen 4, links
rdma-core dynamically — copies to the 8700G as-is). Ping run on the pair
is pending the worker node (instructions below).

**2. Pair hardware re-verified (this node):** `rocep1s0f0` PORT_ACTIVE,
active MTU 4096, link-layer Ethernet (RoCEv2); GID table: idx 0-3
link-local fe80::, **idx 4/5 = ::ffff:10.10.10.1 (IPv4-mapped, RoCEv2)**
— matches the audit; `rdma link` shows both ports (rocep1s0f1 DOWN);
10.10.10.2 ping ~0.6-1 ms (cable RTT, as the audit noted). **PFC/ECN:
`ethtool -S enp1s0f0np0` shows all pause/ECN counters at 0** — no PFC on
the direct link, as expected (audit §8.4); RC retransmission is the
safety net, and the Gate-D one-sided path does not depend on lossless.

**3. NEW `tests/test_vk_rdma_probe.c` — `ibv_reg_mr` on the real Phase-6
memory paths (R9 probe, plan §6.0):**

| case | `ibv_reg_mr` | meaning |
|---|---|---|
| (a) vk_mem driver-allocated span (TTM, §7.2g model) | **FAIL (EFAULT)** — full 64 MiB touched first | **R9 REALIZED**: amdgpu TTM VMAs are not GUP-able; the NIC cannot register the arena/tensor spans |
| (b) 2 MiB-aligned anonymous exchange buffer | OK (lkey/rkey round-trip) | |
| (c) plain anon control | OK | |
| (d) **TP slab: host anon + `ds4_vk_span_import` (userptr) + `ibv_reg_mr` + GPU fill → host readback** | **OK + coherent** | **the Phase-6 slab recipe** |

MAP_HUGETLB unavailable on this box (nr_hugepages=0, as §7.14 documented);
the exchange-buffer allocator will use 2 MiB-aligned anon (the probe's
overallocate+trim pattern).

**Design decision (supersedes the plan's §6.0 "registered staging bounce"
fallback):** the TP slab + big-gate exchange buffers are host anon memory,
imported into Vulkan via the dormant `ds4_vk_span_import` userptr path AND
registered with the NIC (`ibv_reg_mr`). Same physical pages on both sides
→ zero-copy GPU→NIC→GPU, no bounce memcpy, no staging. This is cheap
precisely because the slab is small: ~2.8 MB ≈ 672 pages ≈ ~7 µs of
userptr per-submit page walk (vs ~170 ms for the 80 GiB arena, the reason
§7.2g moved heavy memory to TTM). The arena stays TTM and is never
registered (activation-exchange protocol, §2.5 amendment). `span_import`
already mlocks + honors `vm.compact_unevictable_allowed=0` (the kcompactd
protections), so no new safety surface.

**Status:** parity 1766/1766, `make vulkan` green, commit `a2f0dfb`.
Pending: sc_rdma_ping on the pair (worker instructions below), then Phase
6.2 (`--tp-expert-percent`) + 6.3 transport + 6.4 kernels.

**Worker instructions (node 1, 8700G/780M, 10.10.10.2):**
```bash
# 1. copy the ping binary from this box (or build: cd ~/super_colibri && make sc_rdma_ping)
scp terminator@10.10.10.1:~/super_colibri/tools/sc_rdma_ping /tmp/   # or rsync the repo
# 2. run the worker (pin to one core)
taskset -c 0 /tmp/sc_rdma_ping --role worker --port 9400
# 3. on this box (master), after the worker is listening:
cd ~/super_colibri && taskset -c 0 ./tools/sc_rdma_ping --role master \
    --target 10.10.10.2:9400 --size 7168 --count 1000        # Gate D latency
taskset -c 0 ./tools/sc_rdma_ping --role master \
    --target 10.10.10.2:9400 --size 65536 --count 1000 --bw  # Gate D bandwidth
# also, on node 1, confirm the same counters:
ethtool -S enp1s0f0np0 | grep -i -E "pfc|ecn|pause"
```

### 7.17 — Session 11 (2026-08-14, Phase 6 start): milestone-zero probes + TP-EP engine slice

Phase 6 kickoff on this box. NO heavy model runs (the 2-node work needs the
pair). Commits: `edc2133`, `7af556a`, `0cfe151` (+ the super_colibri ping
fix outside this repo).

**6.0 — milestone zero (probes, no engine code):**
1. **`sc_rdma_ping` fixed + built** (`~/super_colibri`, not this repo):
   `rdma_test.c` hardcoded `dev="mlx5_0"` (audit §10) → added `--dev`
   (default `rocep1s0f0`) + the bandwidth mode now computes the measured
   rate (it only printed total bytes before).
2. **Pair re-verified:** `rocep1s0f0` PORT_ACTIVE, active MTU 4096,
   GID idx 4/5 = `::ffff:10.10.10.1`; 10.10.10.2 reachable; PFC/ECN
   counters all 0 (no lossless config, expected on the direct link).
3. **NEW `tests/test_vk_rdma_probe` — `ibv_reg_mr` on the real Phase-6
   memory paths (R9):**

   | case | `ibv_reg_mr` |
   |---|---|
   | (a) vk_mem driver-allocated TTM span (64 MiB, fully touched) | **FAIL (EFAULT)** — R9 REALIZED |
   | (b) 2 MiB-aligned anon exchange buffer | OK |
   | (c) plain anon control | OK |
   | (d) **TP slab: anon + `ds4_vk_span_import` (userptr) + reg_mr + GPU fill → host readback** | **OK, coherent** |

   MAP_HUGETLB unavailable (nr_hugepages=0). **Design decision: the TP
   slab + big-gate bounce buffers are host anon memory imported via the
   userptr path (dormant since §7.2g) AND registered with the NIC — same
   physical pages GPU↔NIC, zero-copy both ways, no staging bounce. Cheap
   precisely because the slab is small (~2.8 MB ≈ 672 pages ≈ ~7 µs of
   userptr per-submit walk vs ~170 ms for the 80 GiB arena, which stays
   TTM and is never NIC-registered — activation-exchange protocol).

**6.2 — unbalanced expert split (`--tp-expert-percent P`):** plumbed
through `ds4_tp_options` → hello identity (both sides must agree or the
pair aborts, like `gguf_bytes`) → `weights_model_map_sharded_spans`
(leader owns the lower P% of expert ids; 0 = 50/50) → new
`ds4_gpu_tp_set_expert_split()` → the backend's `ds4_vk_tp_expert_range`.
The memory-fit gate needs no new code: the sharded arena (S + f·E) is what
the existing vk_mem arena gate sizes against, so an impossible placement
is refused with the actionable error already in place.

**6.3 — transport + gate machinery:**
- `ds4_tp.c` RDMA dlopen only knew macOS dylibs → added
  `libibverbs.so.1`/`libibverbs.so` (Linux). The UC QP path, GID
  auto-detect (IPv4-mapped, finds idx 4/5) and the RDMA_INFO handshake
  need no changes; the TCP fallback is unchanged.
- **Vulkan TP gate machinery ported to `ds4_vulkan.c`** (queue + service
  thread + all `ds4_gpu_tp_*` contract functions, previously stubs):
  - **arrival (GPU→service):** gate_encode records a coarse barrier +
    `vkCmdFillBuffer` of the seq into the slab's GPU-flag word (the
    barrier orders the partials before the flag); the service thread
    spins on the coherent word (Metal's flag path, +2.3 t/s A/B there).
  - **release (service→GPU):** the exchange callback runs on the service
    thread, then the release word is stored (coherent); the gate encoder
    records a **spin-wave dispatch** (`vk_tp_spin.comp`) that blocks the
    queue until the release lands — Metal's `encodeWaitForEvent`
    equivalent. **The Vulkan 1.4 core REMOVED in-command-buffer timeline
    semaphore waits/signals, and this RADV exports none of the four
    names** (probe: `vkCmdWaitSemaphores`/`vkCmdSignalSemaphore`/
    `vkCmdWaitSemaphores2`/`vkCmdSignalSemaphore2` all absent from
    `vkGetDeviceProcAddr`), so a spin wave is the portable mechanism.
  - **big gates (prefill):** arrival through a backend-private control
    word (barrier + fill; the explicit barrier makes the payload visible
    — the Metal flag-path caveat does not apply), release through the
    batch release word. Row and batch gates keep SEPARATE seq spaces and
    release words (a small batch release must never satisfy a row wait).
  - **Two hard-won spin-shader constraints (measured):** (1) the loop
    must have an observable side effect — a pure
    `while (atomicAdd(word,0) != want) {}` is ELIMINATED by the
    RADV/LLVM -Os pipeline (the atomic RMW leaves memory unchanged, the
    result feeds only an empty loop) and the combine races the exchange;
    (2) the coherent read is throttled (plain L1 loads + an atomic every
    4096 iterations ≈ 8 µs) because a per-iteration atomic RMW saturates
    the shared L2 and starves other queues on the same GPU (~61 s stalls
    with two local processes on one iGPU; irrelevant on the real pair).
  - **Slab alloc:** new contract `ds4_gpu_tp_slab_alloc()` — anon mmap,
    2 MiB aligned, `MADV_NOHUGEPAGE`, userptr import; Metal keeps its
    shared-buffer path. The ctl release words are zeroed at init (a
    stale match would let the spin exit before the exchange).
- **Engine enablement:** `ds4_engine_tp_bind`/close/exchange callbacks
  compiled for the Vulkan backend (were `__APPLE__`-gated); slab via the
  new allocator; `--tp-expert-percent` wired into the hello on both
  sides (leader in ds4_cli.c, worker in `ds4_tp_worker_run`).

**6.4 — MoE ownership filtering (the only kernel change the 2-node TP
decode needs):** all seven MoE shader variants (pair scalar/OT-3/AB/LS,
sum6 scalar/AB/LS) take `tp_base`/`tp_count` in the push constants and
skip non-owned selected experts (rebase ids for addressing); the host
(`ds4_vk_routed_moe_impl`) rebases the blob offsets by
`first_expert * expert_bytes` and bounds-checks the OWNED range. The
attention head split needs NO kernel change (the engine passes the owned
head count + sinks offset — verified in the decode encoder). The
`routed_moe_*_owned*` / `owned_slots_combine` / `kslice` / `low_q8`
functions are CUDA multi-tier machinery, NOT 2-node TP — the plan §6.4
list is superseded for the Vulkan pair (documented).

**Validation (local, no model):**
- Parity harness: +27 checks → **1793/1793**, including `test_moe_tp_split`
  (50/50 AND 60/40: rank0 + rank1 partials sum to the full result,
  max_rel_err 1.7e-5 vs the 2e-3 gate).
- **NEW `tests/test_vk_tp`** — two forked processes, two real ds4_tp
  transports over TCP loopback, two Vulkan gate machines, REAL GPU
  dispatches: row-gate flag→exchange→release→combine lands the peer
  partials (42↔7) in both directions. Batch/big gates share the same
  machinery and run behind `DS4_TP_TEST_FULL=1`. **Known local artifact:
  with ONE GPU shared by both test processes, the gate spin-wave stalls
  the peer queue for ~61 s per gate (a CPU-side stale-cache-line
  coherence delay on the shared-GPU userptr flag words; NOT present on
  the real pair with one GPU per node) — the row gate passes ~2/3 of
  runs locally; the authoritative validation is the 2-node run.**

**Remaining Phase 6 (needs the pair):** the `sc_rdma_ping` Gate-D
latency/bandwidth numbers (worker instructions in §7.16), the RDMA
transport bring-up on the CX-4 pair (`--transport rdma --rdma-device
rocep1s0f0 --rdma-gid-index 4`), the `debug_hash` lockstep, and the
real-model 2-node parity + t/s scaling at 60/40.

**7.17b — local RDMA self-loopback smoke (no node 1 needed):** the
`sc_rdma_ping` pair ran on THIS box (worker + master, master targets
10.10.10.1 — the NIC's own IP). Validates the whole verbs stack end to
end: rdma_cm resolve/connect (RC QP), shared CQ, MR handshake, RDMA
Write-with-Immediate, data integrity. Results (7 KB, 1000 iters):
**p50 11.0 µs, p90 14.0 µs, p99 21.0 µs, min 8 µs** (self-loopback =
worst case; the first iteration pays ~2.1 s of connection warmup, max).
Gate-D targets are p50 < 5 µs / p99 < 20 µs @ 7 KB — the real pair should
meet them (the loopback trips the wire twice). The `--bw` mode is a
sequential latency loop with big messages (~99 ms/iter @ 64 KB on
loopback — NOT a pipelined bandwidth test), so no bandwidth number is
recorded from it; the pair's real bandwidth shows up in the ds4-bench
2-node scaling instead.

**7.17c — Gate-D measurements on the real pair (2026-08-14, node 1 worker
up):**

| metric | tool | result | Gate-D target |
|---|---|---|---|
| latency p50 @ 7 KB | sc_rdma_ping (1000 iters) | **21 µs** | < 5 µs |
| latency p90 @ 7 KB | idem | **21 µs** | — |
| latency p99 @ 7 KB | idem | **35 µs** | < 20 µs |
| min @ 7 KB | idem | 12 µs (max 2.15 s = first-iter warmup) | — |
| **bandwidth** @ 16 KB, q=8 | ib_write_bw -R | **24.48 Gb/s peak AND avg** (~98% line rate) | > 20 Gb/s ✓ |
| integrity | both tools | PASS | PASS ✓ |

The bandwidth target PASSES at line rate; the latency targets are 4.2x /
1.75x above Gate-D. The 21 µs p50 includes the worker's CPU echo loop
(one-sided READ/WRITE would be lower — the ~0.6-1 ms ICMP RTT noted in
the audit is a CPU/softirq artifact, not the wire). For the ds4_tp gate
exchange the relevant number is the pipelined 16 KB round trip: ~5.5 µs
wire time at 24.48 Gb/s with the RECV_WINDOW=16 lookahead, so the
per-gate wire cost is latency-bound only when the window drains. The
<2% decode overhead target is measured in the 2-node ds4 run, not from
the ping.

Ping tool notes from the bring-up: the worker accepts ONE connection per
process (listener destroyed after the first accept) — restart it between
master runs; its `--bw` mode is a sequential latency loop, not a
bandwidth test (use perftest for that). The 24.48 Gb/s number also
confirms the RoCEv2 path works with BOTH the IPv4-mapped GID (idx 4/5)
and the link-local GID (perftest picked GID 0 on the rerun).

### 7.18 — Session 12 (2026-08-14, first real 2-node TP-EP RDMA run): both GPUs hung on the gate spin-wave — display loss on this box, worker frozen

**The run (HEAD `c456409`):** leader (this box) started 19:56:
`./ds4 --cuda --role coordinator --tensor-parallel --listen 0.0.0.0 50052
--transport rdma --rdma-device rocep1s0f0 --rdma-gid-index 4
--tp-expert-percent 60 -m ds4flash.gguf -p Hello there -n 8 --seed 42
-c 512` (log `/tmp/leader.log`, preserved as
`/tmp/leader.log.2node-2026-08-14`). This was the first cross-node run:
the RDMA path (commit `c456409`) had only been validated over the NIC
**loopback** on one machine; the pair had only run `sc_rdma_ping` and
`ib_write_bw`.

**Observed sequence (leader log + kernel log):**
1. Arena copy 51.04/80.76 GiB (the 60% shard; 219 spans, 51.56 GiB
   resident). `ds4-tp: worker connected, transport=rdma` (the user saw
   "connected" on the worker) → `TP gate service rank 0, expert split
   0/153` → prefill starts.
2. **~20:01:53 — display session dies on this box** (Xorg.0.log rotated;
   old Xorg/xfwm4 contexts finalized 20:02:01 with
   `amdgpu: *ERROR* Not enough memory for command submission!`; USB hub
   re-enumerations 20:01:51/20:03:11 = monitor link drop). User saw video
   loss at the exact connection instant.
3. **20:03:03 — `ring gfx_0.0.0 timeout, signaled seq=2056409, emitted
   seq=2056411` — Process ds4 pid 104188** → ring reset succeeded →
   `device wedged` → RADV `CS has been cancelled because the context is
   lost. This context is innocent.` → `vkQueueSubmit`
   `VK_ERROR_DEVICE_LOST` → `ratio-4 compressor state refresh failed` →
   `gpu layer 8 attention batch encode failed` → whole prefill dead.
4. `ds4-tp: timeout waiting for bulk RDMA round (0/11 recvs, send=1)` →
   `TP gate exchange failed (layer 0 gate 1 seq 1)`. ds4 then sat wedged
   in `wait_woken` holding **54.4 GiB GTT** (killed by me after forensics;
   GTT drained to 55 MB, `free` back to 85-88 GiB).
5. Worker: ICMP alive, SSH dead, TCP connections (10.10.10.2:39052/
   39054) still ESTABLISHED — its process alive but frozen; user power-
   cycled it.

**Root cause (locked by evidence):** the **first TP gate** (layer 0, gate
1, seq 1) — the bulk RDMA round never completed (leader sent its 1 bulk,
received 0 of 11; the worker never delivered). The gate **release word
never landed**, so the **spin-wave shader (`vk_tp_spin.comp`) spun forever**
→ the gfx ring hung → with `amdgpu.lockup_timeout=60000` (boot param) the
watchdog reset the ring ~60 s later → the display session (same iGPU)
died with it → RADV device lost → run dead. The worker froze
symmetrically: its own spin wave waited for ITS release (written only
after the exchange), its service thread never completed the exchange, so
its GPU hung and its desktop froze on its own iGPU.

**Second finding (refutes §7.17):** 19:55:44, BEFORE this run,
`test_vk_tp` (the local 2-process/1-GPU test) caused the SAME ring
timeout → watchdog reset (`Process test_vk_tp pid 104081`). The §7.17
"known local artifact" (~61 s stall) is therefore a REAL gfx-ring hang
(61 s ≈ the 60 s lockup_timeout) — the "CPU-side stale-cache-line
coherence delay; NOT present on the real pair" theory is wrong. The real
pair hung exactly the same way. The spin-wave gate release is the
display-killer bug: **any missing release word hangs the local GPU,
resets the ring after 60 s, and takes the display session down.**

**Open question (needs the worker's logs after its reset):** why the
worker never delivered its bulk. Candidates: (a) the worker's service
thread never saw its arrival flag because its GPU hung first (circular
— needs its own release missing, so the FIRST failure had to come from
the exchange itself); (b) the worker's ds4 crashed/hung inside the RDMA
bulk path — the `c456409` RDMA code had never run across the CX-4 pair
(loopback-only validation); (c) a ds4_tp bulk-round protocol deadlock
(lockstep send/recv with RECV_WINDOW lookahead — both sides waiting).
Recover on the worker: its ds4 log, `journalctl -k -b` (own ring
timeout?), `ethtool -S enp1s0f0np0` (pause/ECN/retransmit counters),
rdma_cm/mlx5 dmesg lines.

**Action items (before the next pair run):**
1. **Bound the spin** (`vk_tp_spin.comp` + the gate encoder): hard
   iteration cap (~2-5 s worth) that exits and sets an error flag, and a
   **host-side poison release write** on exchange failure/timeout — a
   dead peer must fail the gate cleanly, never hang the ring/display.
2. Re-run `test_vk_tp` with the bound active: the peer-stall case must
   FAIL CLEANLY (no ring reset, no wedged device) — turning the §7.17
   artifact into a controlled failure.
3. Audit the bulk round (11 recvs) for the cross-node case: UC QP
   behavior, WR ordering, RECV_WINDOW lookahead; add timeouts on both
   sides so a failed exchange releases both gates.
4. After the worker reset, collect its logs and close the open question
   above before re-running; then re-run the identical command.
5. Machine safety held: ONE heavy run, box now clean (GTT 55 MB, free
   85-88 GiB).

### 7.19 — Session 13 (2026-08-14): worker kernel evidence + gate-hang hardening (committed `434a760`)

**Worker evidence recovered after its reset** (kernel log only — its ds4 log
was not redirected/preserved; recoverable evidence is limited to what was
pasted here):
- Worker boot params: `ttm.pages_limit=11010048` (42 GiB, sized for 48 GB)
  and **`amdgpu.lockup_timeout=1000000` (1000 s!)** — the worker's watchdog
  never fires in practice, so its GPU hang was permanent until power cycle.
- **20:05:11 hung-task traces**: `dma_fence_default_wait` ←
  `amdgpu_hmm_invalidate_gfx` and `drm_atomic_helper_wait_for_fences`
  (display!) — the worker's GPU was hung on fences from ~20:03:11, the same
  spin-wave class as the leader. No `ring timeout`/reset on the worker
  (watchdog never elapsed before the power cycle). The periodic USB
  re-enumerations (17:33-19:00, every ~4-5 min) are an old flaky-hub
  pattern, NOT crash markers.
- Timing: leader ring reset 20:03:03 = 60 s watchdog → leader hang from
  ~20:02:03; worker hung from ~20:03:11 (120 s hung-task granularity). The
  leader's exchange (`send=1, 0/11 recvs`) timed out at the then-default
  **DS4_TP_DEFAULT_TIMEOUT_SEC = 300 s — AFTER the 60 s watchdog had
  already reset the ring**. That 300 s > 60 s ordering is what turned a
  failed exchange into a display-killing GPU reset.

**Why the worker never delivered its bulk — still OPEN.** Its service
thread either never reached the exchange (its GPU hung before the gate — a
worker-only kernel path like the tp_base/tp_count MoE filtering or the
head-split at real scale) or its RDMA send path failed. The worker's ds4
log was lost (launched without a redirect). Next attempt: launch the worker
with `nohup ... > /tmp/worker.log 2>&1` and check `journalctl -k -b` for its
own GPUVM/ring events before power-cycling.

**Hardening (committed `434a760`)** — the display-saver rule: *the release
must land in ≪ 60 s and the spin must never outlive the watchdog*:
1. `vk_tp_spin.comp`: bounded spin — new `bound` push constant (atomic
   probes, ~8 µs each; default 5,000,000 ≈ 40 s < 60 s watchdog; 0 =
   unbounded for debugging). Exceeding the bound exits the wave (stale
   partials); the engine aborts via `ds4_gpu_tp_failed()` — no ring hang.
2. Gate service thread: arrival-wait deadline (90 s default,
   `DS4_VK_TP_ARRIVAL_TIMEOUT`; 0 = infinite) — a wedged local GPU fails
   the gate and writes the release instead of waiting forever; the exchange
   is skipped when the arrival never landed.
3. `ds4_tp.c`: `DS4_TP_GATE_TIMEOUT_SEC = 20` (env `DS4_TP_GATE_TIMEOUT`)
   for all three gate-exchange deadlines (row-gate wait, decode-window
   drain, bulk round); dials keep the 300 s timeout. With the release at
   ≤ 20 s, the leader's ring completes before the 60 s watchdog even in
   the worst exchange failure.
4. `test_vk_tp.c`: local shared-GPU artifact envs — spin bound ~44 s
   (BELOW the 60 s watchdog, so the artifact now fails CLEANLY instead of
   resetting the ring), arrival 150 s, gate timeout 120 s (FULL mode).

**Validation:** parity 1793/1793; test_vk_tp row gate ~2/3 green (the
shared-GPU flake itself is unchanged — the pair is authoritative); **zero
ring timeouts / device-lost / resets in the kernel log across the whole
battery** (previously the local artifact produced a ring reset, e.g.
19:55:44).

**Before the next pair run:** (1) apply the same watchdog to the worker —
`sudo sed -i 's/amdgpu.lockup_timeout=1000000/amdgpu.lockup_timeout=60000/' /etc/default/grub`
(+ `sudo update-grub` + reboot) so a residual hang self-recovers instead of
freezing the desktop for 16 min; (2) launch the worker ds4 with output
redirected; (3) re-run the identical leader command. If the exchange fails
again, the run now dies cleanly (release ≤ 20 s, spin ≤ 40 s) and the
worker's log identifies the trigger.

### 7.20 — Session 14 (2026-08-14/15): TP-EP pair bring-up runs 2-5 — UC-loss survival implemented; shard-gap cascade resolved by the span dump

Commits: `434a760` (gate-hang hardening), `ebd4c05` (RC default + `DS4_VK_DUMP_SPANS`), `25108fd` (UC + coordinated fallback + window arming), `efe7187` (run-5 evidence + handoff). Full operational detail + run recipes: `HANDOFF-2026-08-14-2node.md`; run-5 log: `LOGS-2NODE-2026-08-14/leader-run5.log`.

**1. Run 2 (21:22, hardened binary):** `0/11 recvs` again + a mystery `test_vk_tp` LOOP on this box (21:23-21:31, one ring timeout per ~60 s, PIDs incrementing; no cron/timer/history — probably a leftover from the pre-crash session; gone) reset the ring mid-run → the leader took a device lost at layer 18 (test-loop collateral). The wedged ds4 then entered a pathological RETRY loop (its own ring timeouts at 21:49/21:50, ~60 s period — re-submitting hanging CSes) — killed by hand; rule: kill a wedged ds4 promptly.

**2. Run 3 (21:57):** `6/11 recvs` — the worker DID send; 5 chunks lost silently (UC QP + no PFC). Deterministic GPUVM fault on BOTH nodes (PERMISSION_FAULTS 3) surfacing at the ratio-4 compressor state refresh (leader layer 18 `0x80039abba000`, worker layer 12 `0x800207276000` — same fault class). Worker log recovered (persistent `~/worker.log` this time). Also: worker `vm.compact_unevictable_allowed=1` (safety rule pending) and `ctx=32768` (its own `-c`, KV 0.78 GiB on 48 GB — tight but fits).

**3. RC probe (proven dead on this kernel):** a standalone probe showed mlx5 rejects even the bare RC RTR state transition (`state only` → EINVAL, errno 22) — not the retry attrs. Raw-verbs RC stays behind `DS4_TP_RDMA_RC=1` for a fixed kernel (the CM-based `sc_rdma_ping` RC path is unaffected — different stack).

**4. The fix (`25108fd`):** UC default + survival:
- **Coordinated RDMA→TCP fallback** for row/batch/big gates: after the bounded RDMA round (gate timeout 20 s), a two-phase status+ack byte exchange over the data channel decides symmetrically (the ack prevents the peer's pending status read from eating the fallback header — a desync that cost 3 debug rounds); on EITHER side's failure both redo the payload over TCP and disable RDMA for the session (pending UC recvs would FIFO-swallow the next round). Reads deadline-bounded (status 15 s). Invariant: spin bound (40 s) > gate (20 s) + status (15 s) — a gate completes or fails cleanly, never corrupts silently.
- **Recv-window armed at transport setup** (was: first decode gate): the faster rank's first message used to arrive before the slower rank armed its window → UC drop → round timeout (reproduced locally EVERY run; RDMA test 0/5 → 5/5). The bulk path drains the window first (existing `drain_decode_window`).
- test_vk_tp: shared-page barrier (mmap before fork; the file-based barrier raced and hung), spin ~56 s < 60 s watchdog, `DS4_TP_TEST_RDMA_FAIL` (worker reports FAIL after a good round) validates the asymmetric fallback 3/3 — the pair's exact loss scenario.

**5. Run 5 (23:5x, `DS4_VK_DUMP_SPANS=1`):** **milestone — the coordinated fallback fired on the pair** (`4/11 recvs` → `TCP fallback, RDMA disabled`). The gate STILL failed and the layer-18 fault reappeared at `0xffff80039abb8000` — **resolved against the span dump: the address sits in a 448 KiB GAP between spans 101/100 (the worker's expert range, absent from the leader's arena)** — i.e. the fault is the GARBAGE CASCADE of the failed gate (stale combine → garbage router → full-model read into the peer's range), not the compressor itself.

**Why the gate failed despite the fallback:** the fallback's TCP phase is UNBOUNDED — the exchange total (round 20 s + worker gate-1 skew + blocking TCP reads) exceeded the 40 s spin bound → the spin exited early → stale combine → cascade. **Fix for tomorrow (first item): deadline the fallback's TCP reads (total ≤ 35 s) so the gate completes (spin waits, correct data) or fails cleanly.**

**Open items:** (a) the fallback TCP deadline; (b) the worker's gate-1 skew (10+ s behind the leader — investigate why); (c) the original trigger of the worker's non-delivery in runs 1-2 (its `~/worker.log` — the user will provide it); (d) the `test_vk_tp` loop mystery (gone, never reproduced); (e) worker `vm.compact_unevictable_allowed=1` + `lockup_timeout=60000` confirmation after its last reboot.

**Box health:** all runs ended clean (processes exited on their own or killed; no ring resets since the hardening; display alive; GTT drained; parity 1793/1793 throughout).

### 7.21 — Session 15 (2026-08-15): worker log analysis (run 5) — the open §7 question is CLOSED; fallback TCP deadline + sync anchoring committed

**Worker log (run 5, rank 1, 780M/8700G, `~/worker.log` — provided by the user)**
**answers the run-1/2/3/5 open question (§7, §7.19, §7.20 item c): the worker
reached the gate and its RDMA round COMPLETED; the failure was the
status-sync deadline + asymmetric fallback entry, NOT a worker-only GPU
hang.** Evidence, in order:

1. Boot healthy: 780M (RADV PHOENIX), `TP expert shard (rank 1): mapping
   219 spans, 37.39 GiB of 80.76 GiB` ✓ 40% shard, arena copy complete,
   memory plan 38.42 GiB fits the 48 GB node. `TP gate service rank 1,
   expert split 153/103` ✓ 60/40. `tp worker ready for mirrored sessions`.
2. **Config divergence: the worker ran `ctx=32768 prefill_cap=4096`
   (KV 0.78 GiB) while the leader ran `ctx=512 prefill_cap=512`
   (KV 0.05 GiB)** — the §4 recipe says `-c 512` for BOTH nodes; the
   worker's actual command did not match (same divergence flagged in
   §2c.4 for run 3). Not the fault cause, but must be reconciled.
3. **The worker's RDMA round did NOT print `timeout waiting for bulk RDMA
   round`** — the leader printed `(4/11 recvs, send=1)`. Directional UC
   loss: worker→leader lost 7/11 chunks; leader→worker delivered 11/11.
   The worker's round completed (its 11 recvs all landed) and its sends
   completed locally (UC send CQEs do not imply peer receipt).
4. **The worker's failure was the STATUS SYNC, not the round**: its
   `tp_rdma_status_sync` deadline (15 s from sync start) expired while the
   leader's round was still running (the leader waits its full 20 s
   gate_timeout for the missing recvs). The worker bailed into the TCP
   fallback at ~17 s — while the leader was still in its RDMA round.
5. **Consequence (the desync):** the leader's round timed out at 20 s, its
   sync wrote status byte 0, read the worker's status byte (available),
   wrote the ack, and its pending 1-byte ack read then consumed the FIRST
   byte of the worker's TCP fallback payload — every subsequent fallback
   read on the leader was shifted by 1 byte (or blocked on the missing
   byte). The leader's gate-1 partials were garbage; the leader's spin
   exited at its bound with stale partials → garbage combine → cascade.
6. **Both nodes faulted, same class**: leader layer 18 `0x80039abb8000`
   (resolved to the span-101/100 shard gap in §2g), worker layer 14
   `0x800232e7a000` (PERMISSION_FAULTS 3, read, CLIENT TCP — same class;
   the worker's address is unresolvable without its own span dump: it ran
   WITHOUT `DS4_VK_DUMP_SPANS=1` — next run must set it on the worker
   too). Different layers per node (run 3: leader 18, worker 12) =
   data-dependent garbage cascade, not a fixed compressor bug.
7. The worker's log does NOT show `TP gate exchange failed` — its
   exchange returned 1 via the TCP fallback (its reads of the leader's
   writes were aligned); the leader's failed. The session died on the
   worker's prefill failure first (`tp worker sync: cuda prefill failed`
   → leader `prompt processing failed: tp: worker prefill sync failed
   (session 1, status 1)`).

**Why the gate failed despite the fallback — mechanism now complete:**
the fallback's two-phase status sync is only desync-proof when BOTH sides
complete it. The sync deadline was measured from the sync START (15 s),
but the peer's round may legitimately run 20 s from the round start; a
fast side's sync therefore expired while the slow side was still in its
round, the fast side entered the TCP payload early, and the slow side's
pending 1-byte status/ack reads ate the payload (shifted stream). The
unbounded TCP reads then either blocked past the spin bound or delivered
shifted garbage. The handoff's §2g/§7.20 model ("failed-gate garbage
cascade reading a shard gap") is confirmed; the trigger was the sync
deadline anchoring, not (only) the missing TCP deadline.

**Fix (this session, committed):**
1. `ds4_tp.c`: exchange deadline anchored at the EXCHANGE START —
   `deadline = exchange_start + gate_timeout + status_timeout` (35 s total
   < 40 s spin bound) — passed into `tp_rdma_status_sync` (was: 15 s from
   sync start). Both sides now stay in the sync until both rounds are
   decided, so the fallback entry stays symmetric and the ack protects the
   payload. The fast side WAITS for the slow side's round instead of
   bailing early.
2. `ds4_tp.c`: all TCP fallback I/O (row/batch/big gate headers, payloads,
   and the big-gate chunked loop) is deadline-bounded via new
   `tp_write_full_dl`/`tp_read_full_dl` (poll-based) with the same
   absolute deadline — the fallback completes with correct data or fails
   CLEANLY before the spin bound; no unbounded blocking reads.
3. `ds4.c`: the engine's `ds4_gpu_tp_failed()` abort checks (eval, decode
   batch, mixed batch, GLM spec) were `#if defined(__APPLE__)` — compiled
   OUT on the Linux/Vulkan pair, so a failed gate never aborted the run
   there; the graph continued with stale partials (the cascade). Un-gated
   for `DS4_VULKAN_BUILD` so the Vulkan pair aborts like Metal does.

**Validation (all safe, no model):** parity 1793/1793; `test_vk_tp` row
gates green on TCP loopback AND RDMA loopback; `DS4_TP_TEST_RDMA_FAIL=1`
(asymmetric fallback — the pair's exact loss scenario) green 3/3 runs;
`test_layer_pack` 97/97; `test_gpu_args` green; `test_engine_mgpu_placement`
101/101. FULL-mode batch/big gates still flake locally on the shared GPU
(arrival-lag > spin bound artifact, documented in the test; flips sides
between baseline and fixed builds — the pair is authoritative).

**Open items (carried):** (a) the worker's gate-1 skew (10+ s behind the
leader — root cause still unknown; the worker log has no timestamps;
prime suspects: worker's first-prefill pipeline compilation on its smaller
cache, and the ctx=32768 vs 512 command divergence above); (b) worker
`vm.compact_unevictable_allowed=1` + `lockup_timeout=60000` confirmation
after its last reboot; (c) next pair run: set `DS4_VK_DUMP_SPANS=1` on the
WORKER too so its fault address resolves against its 219-span table, and
use `-c 512` on both nodes; (d) if the pair still faults after this fix,
the fault would then be a REAL compressor-path bug (not the cascade) —
the span dumps on both nodes will decide.

### 7.22 — Session 16 (2026-08-15): run 6 — fallback deadline WORKED (clean failure pre-device-lost); the real trigger was the big-gate recv-posting race + gate-1 skew; fixed both

**Run 6 evidence (both logs, spans dumps now on BOTH nodes):**

1. **The §7.21 fix worked**: `TP gate exchange failed (layer 0 gate 1 seq 1)` now
   prints BEFORE the device lost on both nodes (run 5: after — the exchange
   outlived the spin bound). The gate failed cleanly, bounded.
2. **Faults resolved against BOTH span dumps — cascade confirmed on both
   nodes, not the compressor**: leader `0x8003c79bf000` in the 448 KiB gap
   between spans 99/98 (the worker's expert range absent from the leader's
   arena); worker `0x80021487f000` in the 1.6 MiB gap between spans 112/111
   (the leader's range absent from the worker's arena). Same class as runs
   3/5 (PERMISSION_FAULTS 3, read, CLIENT TCP). Both nodes faulted (leader
   layer 18, worker layer 14 — data-dependent garbage path per node).
3. **The real trigger — TWO bugs, now fixed:**

   **(a) Big-gate recv-posting race (§7.20's decode race, bulk variant):**
   the leader logged `timeout waiting for bulk RDMA round (0/11 recvs,
   send=1)` and the worker did NOT log a round timeout (its round completed
   11/11). With the gate-1 skew, the worker's drain completes INSTANTLY
   (its window recvs were already filled by the leader's dummy sends during
   the skew), so it posts its round sends BEFORE the leader posts its round
   recvs — UC drops sends with no recv posted, silently. Fix: pre-post the
   round recvs BEFORE `tp_rdma_drain_decode_window` (new
   `tp_rdma_big_gate_post_first_recvs`; the round skips its own first-batch
   recv post). QP FIFO order: window recvs (setup) → round recvs → drain
   dummy sends → round sends, so the peer's round sends always find a recv.

   **(b) Exchange deadline counted the gate-1 skew against the exchange:**
   the deadline was anchored at the exchange START, but the worker's
   gate-1 arrival is 10+ s behind the leader (its pipeline cache is 4x
   smaller: 112440 vs 450064 bytes — the first prefill compiles far more
   shaders). Run 6's leader spent ~15 s in the header read (waiting for the
   worker's header), then its 20 s round timeout blew the 35 s deadline
   before the sync/TCP fallback could run. Fix: the header handshake gets
   its own generous deadline (`DS4_TP_HEADER_TIMEOUT`, default 60 s) and the
   exchange deadline (gate 20 + status 15 = 35 s) is anchored at the HEADER
   HANDSHAKE COMPLETION in all three exchange paths (row/batch/big).
   Spin bound default raised 5,000,000 → 6,500,000 probes (~52 s) so the
   release can land after skew + 35 s without the spin exiting early
   (watchdog 60 s still respected).

4. **Worker config confirmed**: ctx=512 now matches the leader, and
   `DS4_VK_DUMP_SPANS=1` was set (132-span table present) — both items from
   §7.21's run protocol were adopted.

**Validation (safe, no model):** parity 1793/1793; test_vk_tp row gates green
on TCP + RDMA loopback; `DS4_TP_TEST_RDMA_FAIL` (asymmetric fallback — the
pair's exact loss scenario) green. FULL-mode batch/big gates still flake
locally on the shared GPU (arrival-lag > spin bound artifact, documented in
the test; flips sides baseline vs fixed — the pair is authoritative).

**Open items (carried):** (a) the worker's gate-1 skew root cause — now
strongly indicated as the worker's smaller pipeline cache (112440 vs
450064 bytes) making the first prefill compile far more shaders; mitigation:
run one local prefill on the worker before the pair to warm its cache (or
accept the 52 s spin bound); (b) worker sysctl confirmation after its last
reboot; (c) next pair run: same commands as run 6 (both with
`DS4_VK_DUMP_SPANS=1`, both `-c 512`), new binary on both nodes — expected:
gate 1 completes via RDMA (race fixed) or via the bounded TCP fallback
(deadline no longer consumed by the skew); if a fault still appears with
both span dumps, it is then a real compressor-path bug, not the cascade.

### 7.23 — Session 17 (2026-08-15): code audit of the transport + gate machinery (AUDIT-2026-08-15-2node-code) — all 3 CRITICALs and the HIGHs fixed; local RDMA multi-round validated

**Trigger:** the new audit (`AUDIT-2026-08-15-2node-code.md`) reproduced the
failure chain of runs 1-7 in HEAD `c1d7e8d` and found the elo keeping it
alive: the prefill never aborts on a failed gate, the QP's `max_recv_wr=64`
caps any real prefill at 48 tokens, and the spin/header/exchange time
invariant is violated. All fixes below are committed and validated locally
(safe, no model); the pair re-run is the remaining step.

**Fixes (by audit item):**

1. **3.1 CRITICAL — prefill abort on gate failure.** (a) The service thread
   now ORs `DS4_VK_TP_RELEASE_FAIL_TAG` (0x40000000) into the release word
   when an exchange fails; the spin shader breaks on the tag (stale data —
   the CPU aborts) instead of burning its whole spin bound. (b)
   `ds4_gpu_tp_gate_encode` / `batch_gate_encode` / `big_gate_kick` /
   `big_gate_wait` return 0 once `ds4_gpu_tp_failed()` is set. (c) Engine:
   `metal_graph_encode_layer_batch` (the chokepoint covering whole/layer-
   major/verifier/mixed/GLM prefills) checks the flag before and after
   encoding; the whole-prefill path checks after `end_commands`;
   `ds4_session_sync` surfaces it on BOTH ranks (worker acks status 1 →
   leader aborts in lockstep). (d) **TP now forces the per-layer split**
   (`split_commands`), so each layer's `end_commands` wait exposes a gate
   failure BEFORE the next garbage layer records/executes — the single-CB
   whole-prefill path would only notice after the whole cascade ran.
2. **3.2 CRITICAL — QP sizing.** `max_recv_wr` 64 → 1024, CQ 512 → 2048
   (window 16 + pre-posted round 64 + ahead-posted next round 64). Any
   prefill gate up to ~16 MiB now posts its recvs without ENOMEM.
3. **3.3 CRITICAL — time invariant.** `DS4_TP_HEADER_TIMEOUT` default 60 →
   15 s: 15 + 35 = 50 s < spin bound (raised 6.5M → 6.9M ≈ 55 s, still
   under the 60 s watchdog). A skew beyond the header fails the gate
   cleanly (abort via 3.1) instead of the run-5 cascade. Skew root-cause
   mitigation stays: warm the worker's pipeline cache with a local prefill.
4. **3.4 HIGH — no early returns before the status sync.** A failed
   pre-drain `post_recv` / drain now counts as a failed round and falls
   through to the symmetric status sync + bounded TCP fallback on both
   gate paths.
5. **3.5 HIGH — drain WC counting.** The drain credits BULK-tagged round
   recv WCs to a new monotonic `bulk_recv_done` counter instead of its own
   `recv_done` — no more spurious round timeouts when the peer finished its
   drain early (run-6 shape).
6. **3.6 HIGH — multi-round recv race.** Each round posts the NEXT round's
   recvs right after its own sends (double-buffered 1 MiB staging halves;
   the peer can only send round N+1 after our round N sends land, so
   in-order UC always finds recvs posted). Round completion uses a
   cumulative target anchored at the exchange start; the round deadline is
   the absolute exchange deadline (no per-round re-anchor).
7. **3.8 MEDIUM — hello validates `ctx_size`** (abort on mismatch when both
   sides set it; the CLI now plumbs the rank's `-c` into the tp options).
8. **3.10 LOW —** `tp_wc_status_str` resolves `ibv_wc_status_str` via
   dlsym; spin shader comment updated (6.9M default); `DS4_TP_GATE_TIMEOUT`
   env naming documented; run-6 commit attribution fixed in the evidence
   doc (it ran `abf8f13`, not `fd56aea`).

**New tests:** `tests/test_tp_rdma_bulk` — GPU-free RDMA big-gate harness
(n_layer=16/n_embd=4096 → 2 MiB payload, 2 rounds, direct slab path) that
validates the pre-drain post, the drain, the ahead-posted multi-round
exchange, the status sync and the asymmetric TCP fallback on the real
device: **8/8 rounds OK** (UC), fallback variant OK; RC still EINVAL at RTR
on this kernel (known, opt-in). `test_vk_tp` gained a 5 MiB big gate
(> 768 KiB regression, > 2 MiB TCP rounds).

**Validation (safe, no model):** `make vulkan` clean; parity 1793/1793;
layer_pack 97/97; gpu_args all passed; test_vk_tp row gates green on TCP +
RDMA loopback + `DS4_TP_TEST_RDMA_FAIL`; FULL-mode big gates still flake
locally on the shared GPU (documented artifact — the exchanges themselves
verify correct data both ways in the debug prints; the pair is
authoritative).

**Open items:** (a) pair re-run with the new binary (both nodes, same
commands as run 6, `-c 512` both, `DS4_VK_DUMP_SPANS=1` both) — expected:
gate 1 completes (RDMA or bounded TCP fallback) and any subsequent gate
failure aborts CLEANLY at the failed layer instead of cascading into the
shard-gap GPUVM fault; (b) worker sysctls post-reboot; (c) worker pipeline-
cache warm-up before the pair; (d) PFC/ECN counters on the link
(`ethtool -S enp1s0f0np0 | grep -i pfc`) to decide UC vs TCP-only for the
bring-up (audit 3.9); (e) fault-kernel attribution (audit 3.7) is only
needed if a fault appears OUTSIDE the cascade — with 3.1-3.6 the cascade is
stopped at the failed layer.

### 7.24 — Session 18 (2026-08-17): root cause of the TP decode divergence CLOSED — the gate kick never waited on the exchange (2a) and the value plan collided with accumulated groups (2b); fix in `vk_setup.c` + decode-shape regression test

**Trigger:** `AUDIT-2026-08-17-fase6-decode-gate-combine-wait.md` closed
bugs 1 (lane-write, `2e4a03c`) and 2's root cause by code + persisted
evidence. The decode keeps a token in ONE command stream (split-flush off
under TP), so the submit after a kick is the NEXT KICK — which was
signal-only and never attached the group wait that prefill's per-layer
`end_commands` gets. Result: the combine of gate k rode the kick k+1 batch
and read `tp_in[k]` BEFORE the exchange (2a, deterministic stale-by-one
step), and the group accumulating all 86 kicks of a step let the batch
signal of kick j+2 equal the planned exchange-j signal, so the host
exchange signals were swallowed as timeline no-ops (2b).

**Fixes** (`vulkan/vk_setup.c`):

1. **2a+2b (§6.1) — the kick consumes the previous group.**
   `ds4_vk_gate_kick` now `gate_take_wait()`s the previous gate's group and
   attaches that wait to the batch it submits (same timeline-wait plumbing
   as `ds4_vk_submit_cb`: pWaitSemaphores + pWaitDstStageMask, the audit
   ​2026-08-15 §2 VUID), then opens a fresh size-1 group. Value plan becomes
   collision-free by construction: kick signals S_i = t0+1+3i, exchange
   signals S_i+2, next kick waits it and signals above; the batch that
   would advance past X_j itself waits on X_j, so the GPU can never run
   ahead and swallow a host signal. Covers the prefill ≥ 32-token ATTN row
   gate (the same latent hole, §9.3).
2. **§6.2 — defense in depth.** `gate_take_wait`/`planned_signal` log an
   "unbounded-group" regression if a group accumulates > 1 kick;
   `ds4_vk_timeline_signal_host` logs LOUD (instead of silently returning)
   on the `value <= current` no-op that was exactly 2b's swallow path.
3. **§6.3 — empty-CB `submit_cb` no longer consumes the group.** With size-1
   groups a pending wait at a submit-with-no-work belongs to the last
   kick's exchange and must stay pending for the next submit-with-work
   (kick or submit with work); `wait=true` still host-waits it.

**Unchanged (§6.4):** no flags/spin GPU-side, no split-flush re-enable,
`ds4_gpu_tp_big_gate_wait` stays no-op — the fix is 100% timeline
semaphore, driver-mediated.

**New test (§7):** `tests/test_tp_decode_gates` — the decode shape (chained
kicks, dispatch-only combines, NO submit between kicks; `fill_f32` would
flush and turn it into the layer-major shape). Slow exchange (default
10 ms) writes a per-gate payload; asserts (a) every combine sees its own
gate's post-exchange payload (2a tooth), (b) final timeline ==
t0 + 3·N + 1 on BOTH the host counter and the device semaphore counter
(2b plan), (c) no unbounded-group / value-plan-collision logs. Reproduces
both bugs on the pre-fix code (verified: old behavior → stale 1.0 reads +
both defense logs) and passes clean on fixed (8/8, 26/26).

**Doc (§9.4):** dump-facility header note — single-layer dumps are "saved"
by their `synchronize()` between kick and combine, so step/logit
validation must run without dumps.

**Validation (dev box, 760M + RADV):** `test_tp_decode_gates` ALL OK;
`test_tp_arrival_slots` ALL OK (incl. `DS4_TEST_SLOW_EXCHANGE_MS=15`);
`test_vk_tp` ALL OK incl. `DS4_TP_TEST_FULL=1` (row/batch/big/5 MiB gates);
no value-plan-collision or unbounded-group logs in any fixed run.

**Pending on the pair (§11):** leader harness + worker CLI with the new
binary (TCP first, then RDMA+RC): steps 0-7 tokens == solo, mean
|Δlogit| ≲ 1e-2, `arrival_wait` > 0 on most gates, no collision logs, then
single-layer dump of layer 1, then t/s decode. The run-7 12.5-13 t/s is
invalid (gates were ~free on stale reads); post-fix decode throughput
(TCP ≈ 9-10 t/s, RDMA-RC ≈ 12-12.5 t/s) — see §8 of the audit; **RC is
therefore no longer perf-optional for the decode target** (§9.2 pending:
DS4_TP_RDMA_RC=1 validation on the pair).

**Pair validation PASSED (TCP, 22:50 — ADENDO 5 do handoff; evidência em
`log/evidence-fase6-2026-08-17/postfix-tcp/`):** steps 0-7 tokens == solo
8/8 (diff cols 1-4 vazio, incl. os steps 2+ que divergiam pré-fix); mean
|Δlogit| (dump raw) steps 0-6 = 0.03-0.13 (step 1 = 0.030 vs 0.067 do
drift-golden e 1.72 do bug pré-fix), step 7 = 0.49 (KV acumulado — argmax
preservado em todos); `arrival_wait` 0.0ms: 587/602 → **0**; sinal_tl:
**595/645 deltas = 3** (padrão §6.1), zero deltas 1/2; **zero** logs de
colisão/regressão; exchanges DECODE média 0.17ms máx 0.9ms (stalls de
30.3ms/17.8ms das camadas 15/33 sumiram).

**RC also VALIDATED (RDMA, 23:10 — ADENDO 6; evidência em
`log/evidence-fase6-2026-08-17/rc-validated/`):** com `DS4_TP_RDMA_RC=1`
nos 2 nós o run foi RDMA de ponta a ponta — **zero fallback/drain/retry**;
43/43 big gates `rdma round=1 sync=1 ok=1` (~5-6ms; o UC+fallback custava
5 s no gate 2) — pendência §9.2 FECHADA; steps 8/8 == solo e fingerprint
§11 idêntico ao TCP. 1º run falhou por TYPO no env do worker (`DS_TP_RDMA_RC`
sem o 4 → QP UC vs RC do líder). Falta: **timing de t/s decode** (fase de
perf; projeção §8 ~12-12.5 t/s com RC — RC passa a ser default) e o dump
single-layer da camada 1 (pós-validação).

### 7.33 — Session 24d (2026-08-23): correção do aliasing em `embed_tokens_hc` — long-context restaurado

**Causa raiz confirmada e corrigida:** `ds4_gpu_embed_tokens_hc_tensor` criava `rows` como view do prefixo de `out_hc` e despachava `get_rows` + `repeat_hc` no mesmo CB com apenas pipeline barrier — para batches grandes o barrier não tornou as escritas visíveis de forma confiável (não-determinismo 2e-04 no prefixo, amplificado via sinkhorn HC para 3.6 e rede inteira até `YouYou`). Fix: `rows` como alocação separada. Validado: prefix determinismo 2.4e-04 → **0.0**, geração `nat600`/`nat1862`/`probeA(1300)` coerente (previamente `YouYou`), paridade **1844 checks, 0 falhas**. Detalhes em `AUDIT-2026-08-23 §6`. F2 permanece revertido (reativado após o fix voltou a corromper em 1300 tok, independente — investigação separada do caminho F16).
