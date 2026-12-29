#ifndef DS4_VK_MEM_H
#define DS4_VK_MEM_H

/* vulkan/vk_mem.h — host-side allocation and VK_EXT_external_memory_host
 * import (Directive #2).
 *
 * All heavy memory (model weights, KV cache, activation/scratch tensors) is
 * allocated by host code and imported into Vulkan once. Vulkan never
 * allocates heavy memory itself. The same host pointers can later be
 * registered with ibv_reg_mr() for RDMA (ds4_tp.c), because the GPU and the
 * NIC then share the exact same physical pages (UMA + RoCE zero-copy).
 *
 * Imported memory is HOST_VISIBLE | HOST_COHERENT: no flush/invalidate is
 * ever needed; ordering is provided by pipeline barriers and timeline
 * semaphore waits.
 */

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

/* One imported host range. Sorted by host address; lookup is binary search
 * with containment (tensors inside a model span resolve to the span). */
typedef struct ds4_vk_span {
    void          *host;      /* aligned import base (host address) */
    uint64_t       bytes;     /* imported size */
    VkDeviceMemory mem;
    VkBuffer       buf;
    VkDeviceAddress addr;     /* device address of host (== buf address) */
    bool           is_model;  /* part of the engine model map (not owned) */
    bool           alias;     /* 1: shares mem/buf with a covering span
                                 (dedup re-import, B7); release must NOT
                                 destroy the shared VkDeviceMemory/VkBuffer */
    bool           driver;    /* 1: driver-allocated HOST_VISIBLE memory
                                 (vkAllocateMemory + vkMapMemory; release =
                                 unmap + free). 0: userptr import of host
                                 pages (release = vkFreeMemory only; the
                                 host allocation is caller-owned). */
} ds4_vk_span;

/* ---- driver-allocated spans ----
 *
 * Preferred allocation path on this driver: vkAllocateMemory on a
 * HOST_VISIBLE|HOST_COHERENT type (UMA: same DRAM as imported memory,
 * CPU-coherent via vkMapMemory). The VK_EXT_external_memory_host userptr
 * path is NOT used for large ranges anymore: amdgpu walks the pinned page
 * list of every userptr BO at every command submission (~10 ns/page
 * measured), so the 80 GiB arena cost ~170 ms per submit and decode was
 * submit-bound. Driver-allocated memory has no such per-submit walk.
 *
 * Returns the CPU mapping in *host_out and registers the span. */
int ds4_vk_span_alloc(void **host_out, uint64_t bytes, bool is_model);

/* 1 if the span backing `host` is driver-allocated (caller must NOT
 * munmap/free the host pointer; ds4_vk_span_release unmaps it). */
int ds4_vk_span_is_driver(const void *host);

/* ---- host allocator (huge pages first, mmap fallback) ---- */
void *ds4_vk_host_alloc(uint64_t bytes);
void  ds4_vk_host_free(void *ptr, uint64_t bytes);

/* ---- model arena (Linux/RADV: userptr cannot pin file-backed mmaps) ----
 * The engine's GGUF mmap is copied into an anonymous arena at registration;
 * every model pointer is translated to the arena before span lookup. */
void ds4_vk_model_arena_set_fd(int fd);
int  ds4_vk_model_arena_ensure(const void *file_base, uint64_t file_size);
int  ds4_vk_model_arena_ensure_spans(const void *file_base, uint64_t file_size,
                                     const uint64_t *offsets,
                                     const uint64_t *sizes, uint32_t count);
const void *ds4_vk_model_translate(const void *p);
int  ds4_vk_model_region_writable_source(const void *p);

/* Model region summary (TP arrival DIAG prints file_base/size/chunks to
 * decide whether a stray pointer fell inside the declared file range). */
typedef struct ds4_vk_model_region_info {
    const void *file_base;
    uint64_t size;
    uint32_t n_chunks;
} ds4_vk_model_region_info;
uint32_t ds4_vk_model_region_count(void);
int ds4_vk_model_region_at(uint32_t i, ds4_vk_model_region_info *out);

/* ---- import / registry ---- */
/* Import [host, host+bytes) into Vulkan. The range is aligned down/up to
 * minImportedHostPointerAlignment internally; alignment slack is accounted
 * in the span bytes. Returns nonzero on success. */
int ds4_vk_mem_init(void);
int ds4_vk_span_import(void *host, uint64_t bytes, bool is_model);
/* Import a model mapping, split into driver-friendly chunks (the model is
 * ~80 GiB; driver allocation limits are typically 1-2 GiB per object). */
/* Device address covering host_ptr (any pointer inside an imported span).
 * Returns 0 if host_ptr is not inside any imported span. */
VkDeviceAddress ds4_vk_addr_of(const void *host_ptr);
/* The span containing host_ptr (for buffer-level ops), or NULL. */
const ds4_vk_span *ds4_vk_span_find(const void *host_ptr);
/* Bytes of the imported span containing host_ptr, or 0. */
uint64_t ds4_vk_span_bytes_of(const void *host_ptr);
/* Free all imported spans (shutdown). */
void ds4_vk_spans_release(void);
/* Release the span whose aligned base matches host (tensor teardown).
 * Model spans are never released here (they live for the process). */
void ds4_vk_span_release(void *host);
/* Total imported bytes (memory report). */
uint64_t ds4_vk_spans_total_bytes(void);
uint32_t ds4_vk_spans_count(void);
/* Span at index i (memory report / debugging). */
const ds4_vk_span *ds4_vk_span_at(uint32_t i);

/* True when any host write happened since the last command-buffer barrier;
 * ds4_vulkan.c emits a HOST_WRITE->SHADER_READ barrier on the first dispatch
 * after a write. */
void ds4_vk_note_host_write(void);
bool ds4_vk_host_dirty(void);
void ds4_vk_host_dirty_clear(void);

#ifdef __cplusplus
}
#endif

#endif /* DS4_VK_MEM_H */
