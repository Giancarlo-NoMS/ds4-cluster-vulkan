#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <time.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "vk_setup.h"
#include "vk_mem.h"

/* VK_EXT_external_memory_host is a device extension: the probe function is
 * resolved dynamically (no static libvulkan export). */
static PFN_vkGetMemoryHostPointerPropertiesEXT
    pfn_get_memory_host_pointer_properties;

/* Imports at or above this size are the dangerous class: they are what
 * wake kcompactd, and a single migrated userptr page oopses this kernel.
 * Below it (harness tensors) the parity suite has run hundreds of times
 * without ever triggering the walker. */
#define DS4_VK_DANGER_IMPORT (256u << 20)

static int g_compact_unevictable_allowed = 1;

/* MemAvailable in bytes (reclaimable cache included) — the honest
 * "can the model fit" number at arena-registration time. */
static uint64_t mem_available_bytes(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return UINT64_MAX; /* unknown: never refuse */
    char line[256];
    uint64_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "MemAvailable: %llu kB", (unsigned long long *)&kb) == 1)
            break;
    }
    fclose(f);
    return kb ? kb * 1024 : UINT64_MAX;
}

static int sysctl_compact_unevictable_read(void) {
    FILE *f = fopen("/proc/sys/vm/compact_unevictable_allowed", "r");
    if (!f) return 1; /* unknown: assume the permissive kernel default */
    int v = 1;
    if (fscanf(f, "%d", &v) != 1) v = 1;
    fclose(f);
    return v;
}

static void sysctl_compact_unevictable_set_zero(void) {
    int fd = open("/proc/sys/vm/compact_unevictable_allowed", O_WRONLY);
    if (fd < 0) return;
    (void)write(fd, "0", 1);
    close(fd);
}

int ds4_vk_mem_init(void) {
    pfn_get_memory_host_pointer_properties =
        (PFN_vkGetMemoryHostPointerPropertiesEXT)
        vkGetDeviceProcAddr(g_vk.device,
                            "vkGetMemoryHostPointerPropertiesEXT");
    if (!pfn_get_memory_host_pointer_properties) return 0;

    /* vm.compact_unevictable_allowed=1 (the kernel default) lets kcompactd
     * MIGRATE mlocked pages; migrating any amdgpu userptr page fires the
     * HMM notifier, which NULL-derefs on kernel 7.1.2-cachyos
     * (amdgpu_hmm_invalidate_gfx+0x39) -- observed TWICE on this box with
     * mlock in place. Try to set it (needs root); while it stays 1, large
     * imports are refused so the box cannot oops again. */
    g_compact_unevictable_allowed = sysctl_compact_unevictable_read();
    if (g_compact_unevictable_allowed != 0) {
        sysctl_compact_unevictable_set_zero();
        g_compact_unevictable_allowed = sysctl_compact_unevictable_read();
    }
    if (g_compact_unevictable_allowed != 0) {
        fprintf(stderr,
                "ds4: WARNING: vm.compact_unevictable_allowed=1: kcompactd can "
                "migrate mlocked pages, and migrating any amdgpu userptr page "
                "oopses this kernel (amdgpu_hmm_invalidate_gfx, seen twice on "
                "this box). Large imports will be REFUSED until it is 0:\n"
                "    sudo sysctl vm.compact_unevictable_allowed=0\n"
                "    echo 'vm.compact_unevictable_allowed=0' | sudo tee "
                "/etc/sysctl.d/99-ds4.conf\n");
    }
    return 1;
}

/* ---- host allocator ---- */

/* 2 MiB huge pages first (TLB pressure matters for both the iGPU GTT walks
 * and future NIC page tables), then a plain anonymous mapping. 64 KiB
 * alignment trivially satisfies minImportedHostPointerAlignment (4 KiB on
 * RADV). */
#define DS4_VK_HUGE_PAGE 0x200000u
#define DS4_VK_ALLOC_ALIGN 0x10000u

void *ds4_vk_host_alloc(uint64_t bytes) {
    if (bytes == 0) return NULL;
    bytes = (bytes + DS4_VK_ALLOC_ALIGN - 1) & ~(uint64_t)(DS4_VK_ALLOC_ALIGN - 1);

    /* Hugepage A/B switch (plan.md §7.5f): DS4_VK_NO_HUGE=1 forces the
     * 4 KiB fallback. NOTE (2026-08-14, §7.14): a no-op on this box —
     * vm.nr_hugepages=0 so MAP_HUGETLB always fails anyway, and all
     * heavy memory is driver-allocated TTM since §7.2g (only the dormant
     * userptr import path reaches this allocator). Kept for a 780M with
     * reserved hugepages. */
    const char *no_huge = getenv("DS4_VK_NO_HUGE");
    const bool want_huge = !(no_huge && no_huge[0] && no_huge[0] != '0');
    void *ptr = want_huge
        ? mmap(NULL, bytes, PROT_READ | PROT_WRITE,
               MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0)
        : MAP_FAILED;
    if (ptr == MAP_FAILED) {
        /* Fallback: plain anonymous mapping (still aligned by construction,
         * since mmap returns page-aligned addresses and bytes is aligned). */
        ptr = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ptr == MAP_FAILED) {
            fprintf(stderr, "ds4: host alloc of %llu bytes failed\n",
                    (unsigned long long)bytes);
            return NULL;
        }
        /* THP is [always] on this box: khugepaged collapsing an imported
         * range would fire amdgpu's HMM notifier (kernel oops), and a
         * THP-backed range fails the userptr import anyway (vk_mem.c
         * header). Keep every imported allocation 4 KiB-faulted. */
        madvise(ptr, bytes, MADV_NOHUGEPAGE);
    }
    return ptr;
}

void ds4_vk_host_free(void *ptr, uint64_t bytes) {
    if (!ptr) return;
    if (bytes == 0) bytes = DS4_VK_ALLOC_ALIGN;
    bytes = (bytes + DS4_VK_ALLOC_ALIGN - 1) & ~(uint64_t)(DS4_VK_ALLOC_ALIGN - 1);
    munmap(ptr, bytes);
}

/* ---- model arena -------------------------------------------------------
 *
 * RADV/amdgpu userptr CANNOT pin file-backed mappings: the kernel rejects
 * every VMA with vm_file (shared or private), shmem-backed mappings, and
 * read-only anonymous mappings; it also rejects THP-backed pages (a
 * 2 MiB-aligned anonymous base faults as huge pages and fails the import).
 * Only anonymous PROT_READ|PROT_WRITE 4 KiB pages import successfully
 * (verified empirically on Mesa 26.1 / kernel 7.1.2-cachyos).
 *
 * The engine's GGUF mmap is therefore copied ONCE into an anonymous arena
 * at model-map registration (the plan's §2.1 hugepage-arena upgrade, minus
 * the huge pages), and every model pointer is translated to the arena
 * before span lookup. llama.cpp's Vulkan backend hits the same wall and
 * disables buffer_from_host_ptr entirely; it copies weights too.
 *
 * Memory discipline (this is what keeps an 80.8 GiB model on a 96 GB box
 * swap-free): the arena copy must NOT fault the engine's file mmap.
 * memcpy through the mapping pins every file page into the VMA's PTEs and
 * the page cache, and posix_fadvise(DONTNEED) cannot drop mapped pages
 * (invalidate_inode_page skips page_mapped()), so a mapped-page copy
 * demands model + model = ~162 GiB and the kernel swaps the arena --
 * wedging amdgpu's HMM userptr invalidation. pread() keeps the file pages
 * PTE-free, so DONTNEED evicts each 256 MiB chunk: peak = arena + chunk.
 *
 * The arena and every other imported range are mlock()ed: amdgpu's userptr
 * MMU notifier NULL-derefs on this kernel whenever kswapd reclaims a
 * userptr page (try_to_unmap_one -> __mmu_notifier_invalidate_range_start
 * -> amdgpu_hmm_invalidate_gfx+0x39), even with zero swap pressure.
 * Unevictable pages are never walked by the reclaimer, so the notifier
 * never fires for them.
 *
 * mlock is NOT enough by itself: kcompactd migrated a userptr page anyway
 * in the 2026-08-12 runs (oops at 10:54 and 11:23, ~50 s into the model
 * run, mlock already in place) because vm.compact_unevictable_allowed
 * defaults to 1, which lets compaction MIGRATE mlocked pages
 * (try_to_migrate_one -> __mmu_notifier_invalidate_range_start -> the same
 * amdgpu_hmm_invalidate_gfx NULL deref). The fix is that sysctl = 0:
 * checked (and set when possible) at ds4_vk_mem_init; large imports are
 * refused while it is still 1, so the box can never oops again.
 * ---------------------------------------------------------------------- */

#define DS4_VK_MODEL_ARENA_CHUNK (256u << 20)

typedef struct ds4_vk_model_chunk {
    void    *host;      /* driver-mapped host pointer (a registered span) */
    uint64_t size;
    uint64_t file_off;  /* offset of this chunk in the model file */
} ds4_vk_model_chunk;

typedef struct ds4_vk_model_region {
    ds4_vk_model_chunk *chunks; /* arena chunks (host pointers) in order */
    uint32_t            n_chunks;
    uint64_t            size;
    const void *file_base;  /* engine's GGUF mmap range */
    bool        pread_imported; /* 1: copied via pread from a model fd
                                   (engine file mmap: read-only source,
                                   engine can never write post-load);
                                   0: memcpy fallback (harness or foreign
                                   fd: host-writable source, range
                                   propagation needed on host writes) */
} ds4_vk_model_region;

static ds4_vk_model_region *g_model_regions;
static uint32_t g_n_model_regions, g_model_region_cap;
static int g_model_fd = -1;
static dev_t g_model_fd_dev;
static ino_t g_model_fd_ino;

void ds4_vk_model_arena_set_fd(int fd) {
    g_model_fd = fd;
    /* H5: record the fd's identity so the arena copy can verify the fd
     * really refers to the model file (a stale fd from a previous model
     * in the same process with a size >= this file's would otherwise
     * copy the wrong bytes -- the old check compared only st_size). */
    struct stat st;
    if (fd >= 0 && fstat(fd, &st) == 0) {
        g_model_fd_dev = st.st_dev;
        g_model_fd_ino = st.st_ino;
    } else {
        g_model_fd_dev = 0;
        g_model_fd_ino = 0;
    }
}

static void span_free_any(void *host);   /* defined in the import section */
static int ds4_vk_model_arena_ensure_impl(const void *file_base,
                                          uint64_t file_size,
                                          const uint64_t *offsets,
                                          const uint64_t *sizes,
                                          uint32_t count);

/* Arena chunk ranges. With a span list (engine tensor spans): boundaries
 * fall ONLY on span edges, so no tensor ever straddles two chunks (a
 * kernel addressing a tensor through one span's device address would
 * otherwise read past the span end into unmapped memory). Without spans
 * (parity harness): plain max_alloc_size chunks. */
typedef struct ds4_vk_arena_range {
    uint64_t off, end;
} ds4_vk_arena_range;

static int arena_ranges_make(const uint64_t *offsets, const uint64_t *sizes,
                             uint32_t count, uint64_t file_size,
                             uint64_t max_alloc,
                             ds4_vk_arena_range **out, uint32_t *n_out) {
    ds4_vk_arena_range *ranges = NULL;
    uint32_t n = 0, cap = 0;
    /* returns 0 on OOM */
#define RANGES_PUSH(offv, endv) do { \
        if (n == cap) { \
            cap = cap ? cap * 2 : 16; \
            ds4_vk_arena_range *nr = realloc(ranges, cap * sizeof(ranges[0])); \
            if (!nr) { free(ranges); return 0; } \
            ranges = nr; \
        } \
        ranges[n].off = (offv); \
        ranges[n].end = (endv); \
        n++; \
    } while (0)

    if (offsets && sizes && count > 0) {
        /* Sort by offset, merge overlaps, then group into max_alloc-sized
         * chunks on span boundaries only. */
        ds4_vk_arena_range *sp = calloc(count, sizeof(sp[0]));
        if (!sp) return 0;
        for (uint32_t i = 0; i < count; i++)
            sp[i] = (ds4_vk_arena_range){ .off = offsets[i],
                                          .end = offsets[i] + sizes[i] };
        /* insertion sort (count ~ hundreds) */
        for (uint32_t i = 1; i < count; i++) {
            ds4_vk_arena_range t = sp[i];
            int j = (int)i - 1;
            while (j >= 0 && sp[j].off > t.off) { sp[j + 1] = sp[j]; j--; }
            sp[j + 1] = t;
        }
        for (uint32_t i = 0; i < count; i++) {
            if (sp[i].end <= sp[i].off) continue;
            if (n > 0 && sp[i].off <= ranges[n - 1].end) {
                if (sp[i].end > ranges[n - 1].end)
                    ranges[n - 1].end = sp[i].end;
                continue;
            }
            RANGES_PUSH(sp[i].off, sp[i].end);
        }
        free(sp);
        /* group into chunks <= max_alloc, never splitting a span; the
         * chunk covers [off, end) including ONLY a small gap between its
         * spans (file layout alignment). A LARGE gap must NOT be covered:
         * under TP sharding the gaps are the peer's expert ranges (~1 GiB
         * per tensor blob), and merging through them balloons the arena to
         * the whole file — the 37.39 GiB worker shard copied 80.76 GiB and
         * the 48 GB node OOM-SIGKILLed the run (observed 2026-08-14). */
        const uint64_t gap_max = 64ull << 20; /* 64 MiB: layout slack */
        uint32_t n_in = n;
        uint32_t w = 0;
        for (uint32_t i = 0; i < n_in; i++) {
            if (w > 0 &&
                ranges[i].off - ranges[w - 1].end <= gap_max &&
                ranges[i].end - ranges[w - 1].off <= max_alloc) {
                ranges[w - 1].end = ranges[i].end;
            } else {
                if (w != i) ranges[w] = ranges[i];
                w++;
            }
        }
        n = w;
    } else {
        for (uint64_t off = 0; off < file_size; off += max_alloc) {
            uint64_t end = off + max_alloc;
            if (end > file_size) end = file_size;
            RANGES_PUSH(off, end);
        }
    }
#undef RANGES_PUSH
    *out = ranges;
    *n_out = n;
    return 1;
}

int ds4_vk_model_arena_ensure(const void *file_base, uint64_t file_size) {
    return ds4_vk_model_arena_ensure_impl(file_base, file_size, NULL, NULL, 0);
}

int ds4_vk_model_arena_ensure_spans(const void *file_base, uint64_t file_size,
                                    const uint64_t *offsets,
                                    const uint64_t *sizes, uint32_t count) {
    return ds4_vk_model_arena_ensure_impl(file_base, file_size, offsets,
                                          sizes, count);
}

static int ds4_vk_model_arena_ensure_impl(const void *file_base,
                                          uint64_t file_size,
                                          const uint64_t *offsets,
                                          const uint64_t *sizes,
                                          uint32_t count) {
    if (!file_base || file_size == 0) return 0;

    /* Idempotent: the engine can reach registration through several
     * contract entry points (set_model_map / _range / _spans); a second
     * full-size arena would double the ~81 GiB copy on a 96 GB box. */
    for (uint32_t i = 0; i < g_n_model_regions; i++) {
        if (g_model_regions[i].file_base == file_base &&
            g_model_regions[i].size == file_size)
            return 1;
    }

    /* Box-safety gate (plan.md §7.14, AGENT.md Safety): legitimate runs
     * A NEW arena cannot fit while a previous run's TTM pages are still
     * draining (they return lazily): that exact sequence exhausted amdgpu CS
     * memory and took the display session down. Refuse only when the arena
     * physically cannot fit (arena + 1 GiB slack); the engine-level gate also
     * accounts for KV, scratch, TP buffers, and a configurable system margin.
     * DS4_VK_SKIP_MEM_GATE=1 bypasses — last resort, can crash the display.
     *
     * Gate on the ARENA BYTES, not the file size: under TP sharding
     * (Phase 6) the worker registers only its owned spans (S + f·E ≈ 37
     * GiB on the 48 GB node at f=0.40) and the arena copies exactly
     * those; gating on the 80.76 GiB file would refuse a perfectly
     * fitting worker (observed on node 1: MemAvailable 44 GiB, shard
     * 37.39 GiB — refused with "need 81 GiB"). The span sum may double-
     * count overlaps (conservative, slightly overestimates). */
    uint64_t arena_bytes = file_size;
    if (offsets && sizes && count > 0) {
        arena_bytes = 0;
        for (uint32_t i = 0; i < count; i++) {
            if (sizes[i] == 0) continue;
            const uint64_t end = offsets[i] > file_size
                                     ? file_size
                                     : offsets[i] + sizes[i];
            if (end > offsets[i]) arena_bytes += end - offsets[i];
        }
    }
    if (arena_bytes >= (4ull << 30)) {
        const uint64_t avail = mem_available_bytes();
        if (avail != UINT64_MAX && avail < arena_bytes + (1ull << 30)) {
            const char *skip = getenv("DS4_VK_SKIP_MEM_GATE");
            if (!(skip && skip[0] && skip[0] != '0')) {
                fprintf(stderr,
                        "ds4: REFUSING model arena (%llu GiB): MemAvailable "
                        "is only %llu GiB (need %llu GiB). A previous heavy "
                        "run's GPU memory may still be draining. Retry after "
                        "the previous allocation has been released. "
                        "Override (dangerous, can crash the display): "
                        "DS4_VK_SKIP_MEM_GATE=1\n",
                        (unsigned long long)(arena_bytes >> 30),
                        (unsigned long long)(avail >> 30),
                        (unsigned long long)((arena_bytes + (1ull << 30)) >>
                                             30));
                return 0;
            }
            fprintf(stderr,
                    "ds4: WARNING: model arena memory gate overridden by "
                    "DS4_VK_SKIP_MEM_GATE=1 (can crash the display)\n");
        } else if (avail != UINT64_MAX &&
                   avail < arena_bytes + (4ull << 30)) {
            fprintf(stderr,
                    "ds4: WARNING: tight memory for the model arena "
                    "(MemAvailable %llu GiB, arena %llu GiB): expect constant "
                    "kswapd reclaim / desktop stutter during the run.\n",
                    (unsigned long long)(avail >> 30),
                    (unsigned long long)(arena_bytes >> 30));
        }
    }

    /* Driver-allocated arena (vk_mem.h): HOST_VISIBLE|HOST_COHERENT on
     * the UMA heap, chunked at maxMemoryAllocationSize with boundaries on
     * tensor-span edges only (no tensor straddles two chunks). No userptr
     * is involved, so the kcompactd/kswapd HMM-notifier oops path (and the
     * mlock + compact_unevictable_allowed dance) does not apply to this
     * memory. Driver allocation also avoids the per-submit userptr page
     * walk that made the old imported arena cost ~170 ms per
     * vkQueueSubmit (measured: 80 GiB userptr => 170 ms/submit vs
     * <1 ms driver-allocated). */
    uint64_t chunk_max = g_vk.max_alloc_size ? g_vk.max_alloc_size : (1ull << 30);
    ds4_vk_arena_range *ranges = NULL;
    uint32_t n_ranges = 0;
    if (!arena_ranges_make(offsets, sizes, count, file_size, chunk_max,
                           &ranges, &n_ranges) || n_ranges == 0) {
        fprintf(stderr, "ds4: model arena range computation failed\n");
        return 0;
    }
    uint64_t selected_bytes = 0;
    for (uint32_t r = 0; r < n_ranges; r++) {
        const uint64_t range_bytes = ranges[r].end - ranges[r].off;
        selected_bytes = selected_bytes > UINT64_MAX - range_bytes
            ? UINT64_MAX : selected_bytes + range_bytes;
    }
    fprintf(stderr,
            "ds4: Vulkan model arena spans: %.2f GiB selected "
            "(model file %.2f GiB, %u ranges)\n",
            (double)selected_bytes / 1073741824.0,
            (double)file_size / 1073741824.0,
            n_ranges);
    ds4_vk_model_chunk *chunks = calloc(n_ranges, sizeof(chunks[0]));
    if (!chunks) {
        fprintf(stderr, "ds4: model arena chunk table OOM\n");
        free(ranges);
        return 0;
    }
    uint32_t n_alloc = 0;
    for (uint32_t r = 0; r < n_ranges; r++) {
        const uint64_t n = ranges[r].end - ranges[r].off;
        void *host = NULL;
        if (!ds4_vk_span_alloc(&host, n, true)) {
            fprintf(stderr,
                    "ds4: model arena chunk at offset %llu (%llu bytes) "
                    "failed\n",
                    (unsigned long long)ranges[r].off, (unsigned long long)n);
            for (uint32_t i = 0; i < n_alloc; i++) span_free_any(chunks[i].host);
            free(chunks);
            free(ranges);
            return 0;
        }
        chunks[n_alloc].host = host;
        chunks[n_alloc].size = n;
        chunks[n_alloc].file_off = ranges[r].off;
        n_alloc++;
    }
    free(ranges);

    /* Copy in chunks, dropping the source file's page cache as we go so
     * arena + cache never coexist (80.8 GiB model on a 96 GB box).
     *
     * pread() when the fd matches this file (engine path): the file pages
     * never get PTEs, so DONTNEED evicts each chunk. memcpy fallback when
     * no fd is known (parity harness, or a support model file that is not
     * the registered g_model_fd -- detected via fstat). */
    uint64_t fd_size = 0;
    if (g_model_fd >= 0) {
        struct stat st;
        /* H5: the fd must be the SAME FILE as the mapping (dev+ino), not
         * merely a file with a size >= file_size (a stale fd from a
         * previous model would copy the wrong bytes). */
        if (fstat(g_model_fd, &st) == 0 &&
            st.st_dev == g_model_fd_dev && st.st_ino == g_model_fd_ino &&
            (uint64_t)st.st_size >= file_size)
            fd_size = (uint64_t)st.st_size;
    }
    const bool use_pread = fd_size != 0;

    uint64_t copied = 0;
    const uint64_t next_progress_step = 8ull << 30;
    uint64_t next_progress = next_progress_step;
    for (uint32_t c = 0; c < n_alloc; c++) {
        uint8_t *dst = (uint8_t *)chunks[c].host;
        const uint64_t g_off0 = chunks[c].file_off;
        uint64_t sub = 0;
        while (sub < chunks[c].size) {
            uint64_t n = chunks[c].size - sub;
            if (n > DS4_VK_MODEL_ARENA_CHUNK) n = DS4_VK_MODEL_ARENA_CHUNK;
            const uint64_t g_off = g_off0 + sub;
            if (use_pread) {
                uint64_t got = 0;
                while (got < n) {
                    const ssize_t r = pread(g_model_fd, dst + sub + got,
                                            (size_t)(n - got),
                                            (off_t)(g_off + got));
                    if (r <= 0) {
                        fprintf(stderr,
                                "ds4: model arena pread failed at %llu "
                                "(%zd)\n",
                                (unsigned long long)(g_off + got), r);
                        for (uint32_t i = 0; i < n_alloc; i++)
                            span_free_any(chunks[i].host);
                        free(chunks);
                        return 0;
                    }
                    got += (uint64_t)r;
                }
            } else {
                memcpy(dst + sub, (const uint8_t *)file_base + g_off, n);
            }
            if (g_model_fd >= 0)
                posix_fadvise(g_model_fd, (off_t)g_off, (off_t)n,
                              POSIX_FADV_DONTNEED);
            sub += n;
        }
        copied += chunks[c].size;
        if (copied >= next_progress && copied < selected_bytes) {
            fprintf(stderr,
                    "ds4: vulkan model arena copy: %.2f / %.2f GiB\n",
                    (double)copied / 1073741824.0,
                    (double)selected_bytes / 1073741824.0);
            fflush(stderr);
            next_progress += next_progress_step;
        }
    }

    /* GPU-side page touch (AUDIT-2026-08-15-fase6-stream-ordered §4):
     * the first GPU pass over a freshly reached range pays the
     * GPUVM/GTT page installation in a burst (measured 40-58 s per new
     * range on the pair — leader layer 10, worker layer 16 — inside the
     * gate arrival window and 2.5 s from the amdgpu watchdog). Touch
     * every 4 KiB page NOW (one 4 B read per page via vk_touch.comp):
     * the same cost, but at load time where no timeout exists. The cost
     * per chunk is logged so the mechanism can be measured (audit §4.3:
     * confirm or refute the hypothesis before trusting it fully). */
    for (uint32_t c = 0; c < n_alloc; c++) {
        const ds4_vk_span *s = ds4_vk_span_find(chunks[c].host);
        if (!s) {
            fprintf(stderr, "ds4: arena chunk %u span missing (touch)\n", c);
            for (uint32_t i = 0; i < n_alloc; i++) span_free_any(chunks[i].host);
            free(chunks);
            return 0;
        }
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        const int tok = ds4_vk_gpu_touch_range(s->addr, chunks[c].size);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        const double ms = (double)(t1.tv_sec - t0.tv_sec) * 1000.0 +
                          (double)(t1.tv_nsec - t0.tv_nsec) / 1e6;
        fprintf(stderr,
                "ds4: arena page touch chunk %u/%u (%llu MiB @ off %llu): "
                "%.1f ms %s\n",
                c + 1, n_alloc,
                (unsigned long long)(chunks[c].size >> 20),
                (unsigned long long)chunks[c].file_off, ms,
                tok ? "ok" : "FAILED");
        if (!tok) {
            for (uint32_t i = 0; i < n_alloc; i++) span_free_any(chunks[i].host);
            free(chunks);
            return 0;
        }
    }

    if (g_n_model_regions == g_model_region_cap) {
        uint32_t cap = g_model_region_cap ? g_model_region_cap * 2 : 4;
        ds4_vk_model_region *nr = realloc(g_model_regions,
                                          cap * sizeof(nr[0]));
        if (!nr) {
            fprintf(stderr, "ds4: model region registry OOM\n");
            for (uint32_t i = 0; i < n_alloc; i++) span_free_any(chunks[i].host);
            free(chunks);
            return 0;
        }
        g_model_regions = nr;
        g_model_region_cap = cap;
    }
    g_model_regions[g_n_model_regions++] = (ds4_vk_model_region){
        .chunks = chunks, .n_chunks = n_alloc, .size = file_size,
        .file_base = file_base, .pread_imported = use_pread };

    /* The copy is a CPU write into GPU-visible memory: the first dispatch
     * must emit a HOST_WRITE -> SHADER_READ barrier. */
    ds4_vk_note_host_write();
    return 1;
}

/* 1 if `p` lies inside a model region whose source was memcpy-imported
 * (host-writable source: later host writes need range propagation). 0 for
 * pread-imported regions (engine GGUF mmap is PROT_READ: the arena is
 * authoritative for the whole session; range-replaced queries must not
 * copy 80 GiB back and forth). */
int ds4_vk_model_region_writable_source(const void *p) {
    if (!p || g_n_model_regions == 0) return 0;
    const uintptr_t up = (uintptr_t)p;
    for (uint32_t i = 0; i < g_n_model_regions; i++) {
        const ds4_vk_model_region *r = &g_model_regions[i];
        const uintptr_t lo = (uintptr_t)r->file_base;
        if (up >= lo && up < lo + r->size)
            return r->pread_imported ? 0 : 1;
    }
    return 0;
}

/* ---- import / registry (declared here: translate needs g_spans) ---- */

static ds4_vk_span *g_spans;
static uint32_t g_n_spans, g_span_cap;

const void *ds4_vk_model_translate(const void *p) {
    if (!p || g_n_model_regions == 0) return p;
    /* AUDIT-2026-08-15-fase6 B1 (run 16): the file range [file_base,
     * file_base+size) is only DECLARED (the arena is copied with pread(),
     * the file pages never get PTEs), so an unrelated anonymous mapping
     * (the TP gate slab) can live inside it. Translating such a pointer
     * would rewrite it into the arena and the arrivals would land there
     * (runs 14-15) or, on a chunk gap, resolve to device address 0
     * (run 16: GPUVM fault at 0x00000000 on both nodes). Every pointer
     * already covered by a registered span is real memory (slab, ctl,
     * tensors, arena chunks) and must pass through UNTRANSLATED; only
     * pointers that are NOT in any span are candidates for the
     * file->arena mapping. Linear scan, NOT span_covering(): that calls
     * translate() and would recurse. */
    const uintptr_t up = (uintptr_t)p;
    /* Fast path: only pointers inside a DECLARED file range can need the
     * file->arena mapping; everything else is identity immediately. The
     * span scan below runs only for in-range pointers (the TP slab/ctl
     * land there under ASLR; the arena chunks never do). */
    uint32_t in_region = 0;
    for (uint32_t i = 0; i < g_n_model_regions; i++) {
        const uintptr_t lo = (uintptr_t)g_model_regions[i].file_base;
        if (up >= lo && up < lo + g_model_regions[i].size) {
            in_region = 1;
            break;
        }
    }
    if (!in_region) return p;
    for (uint32_t i = 0; i < g_n_spans; i++) {
        const ds4_vk_span *s = &g_spans[i];
        if (up >= (uintptr_t)s->host &&
            up < (uintptr_t)s->host + s->bytes)
            return p;
    }
    for (uint32_t i = 0; i < g_n_model_regions; i++) {
        const ds4_vk_model_region *r = &g_model_regions[i];
        const uintptr_t lo = (uintptr_t)r->file_base;
        if (up >= lo && up < lo + r->size) {
            const uintptr_t delta = up - lo;
            /* Chunks are consecutive file ranges; find the one holding
             * `delta` (n <= ~21 for the 80 GiB model at 4 GiB chunks). */
            for (uint32_t c = 0; c < r->n_chunks; c++) {
                if (delta < r->chunks[c].file_off) break;
                if (delta < r->chunks[c].file_off + r->chunks[c].size)
                    return (const void *)((uintptr_t)r->chunks[c].host +
                                          (delta - r->chunks[c].file_off));
            }
            return p;   /* gap outside all chunks (never addressed) */
        }
    }
    return p;
}

/* ---- import / registry ---- */

static bool g_host_dirty;

static void spans_ensure(uint32_t extra) {
    if (g_n_spans + extra <= g_span_cap) return;
    uint32_t cap = g_span_cap ? g_span_cap * 2 : 64;
    while (cap < g_n_spans + extra) cap *= 2;
    ds4_vk_span *ns = realloc(g_spans, cap * sizeof(ds4_vk_span));
    if (!ns) { fprintf(stderr, "ds4: span registry OOM\n"); exit(1); }
    g_spans = ns;
    g_span_cap = cap;
}

static int spans_cmp(const void *a, const void *b) {
    const ds4_vk_span *sa = a, *sb = b;
    if (sa->host < sb->host) return -1;
    if (sa->host > sb->host) return 1;
    return 0;
}

static void spans_insert_sorted(void) {
    qsort(g_spans, g_n_spans, sizeof(ds4_vk_span), spans_cmp);
}

/* Free a model span's GPU resources (failure path: the region is not yet
 * registered, so the is_model guard in ds4_vk_span_release does not
 * apply). */
static void span_free_any(void *host) {
    if (!host) return;
    for (uint32_t i = 0; i < g_n_spans; i++) {
        if ((uintptr_t)g_spans[i].host == (uintptr_t)host) {
            if (g_spans[i].alias) return; /* shared mem/buf: nothing to free */
            if (g_spans[i].driver)
                vkUnmapMemory(g_vk.device, g_spans[i].mem);
            vkDestroyBuffer(g_vk.device, g_spans[i].buf, NULL);
            vkFreeMemory(g_vk.device, g_spans[i].mem, NULL);
            g_spans[i] = g_spans[g_n_spans - 1];
            g_n_spans--;
            if (g_n_spans > 1) spans_insert_sorted();
            return;
        }
    }
}


int ds4_vk_span_alloc(void **host_out, uint64_t bytes, bool is_model) {
    if (!host_out || bytes == 0) return 0;
    if (g_vk.driver_mem_type == UINT32_MAX) {
        fprintf(stderr, "ds4: no driver-allocated memory type available\n");
        return 0;
    }

    VkMemoryAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = bytes;
    ai.memoryTypeIndex = g_vk.driver_mem_type;
    VkDeviceMemory mem;
    VkResult res = vkAllocateMemory(g_vk.device, &ai, NULL, &mem);
    if (res != VK_SUCCESS) {
        fprintf(stderr,
                "ds4: vkAllocateMemory (driver, %llu bytes) failed: %d\n",
                (unsigned long long)bytes, (int)res);
        return 0;
    }

    VkBufferCreateInfo bci = {0};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf;
    res = vkCreateBuffer(g_vk.device, &bci, NULL, &buf);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "ds4: vkCreateBuffer (driver) failed\n");
        vkFreeMemory(g_vk.device, mem, NULL);
        return 0;
    }
    res = vkBindBufferMemory(g_vk.device, buf, mem, 0);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "ds4: vkBindBufferMemory (driver) failed\n");
        vkDestroyBuffer(g_vk.device, buf, NULL);
        vkFreeMemory(g_vk.device, mem, NULL);
        return 0;
    }

    VkBufferDeviceAddressInfo bdai = {0};
    bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bdai.buffer = buf;
    VkDeviceAddress addr = vkGetBufferDeviceAddress(g_vk.device, &bdai);

    void *map = NULL;
    res = vkMapMemory(g_vk.device, mem, 0, VK_WHOLE_SIZE, 0, &map);
    if (res != VK_SUCCESS || !map) {
        fprintf(stderr, "ds4: vkMapMemory (driver, %llu bytes) failed\n",
                (unsigned long long)bytes);
        vkDestroyBuffer(g_vk.device, buf, NULL);
        vkFreeMemory(g_vk.device, mem, NULL);
        return 0;
    }

    spans_ensure(1);
    ds4_vk_span *s = &g_spans[g_n_spans++];
    memset(s, 0, sizeof(*s));
    s->host = map;
    s->bytes = bytes;
    s->mem = mem;
    s->buf = buf;
    s->addr = addr;
    s->is_model = is_model;
    s->driver = true;
    spans_insert_sorted();
    *host_out = map;
    return 1;
}

int ds4_vk_span_is_driver(const void *host) {
    if (!host) return 0;
    for (uint32_t i = 0; i < g_n_spans; i++) {
        const ds4_vk_span *s = &g_spans[i];
        const uintptr_t shi = (uintptr_t)s->host + s->bytes;
        if ((uintptr_t)s->host <= (uintptr_t)host &&
            (uintptr_t)host < shi)
            return s->driver ? 1 : 0;
    }
    return 0;
}

int ds4_vk_span_import(void *host, uint64_t bytes, bool is_model) {
    if (!host || bytes == 0) return 0;

    const uint64_t align = g_vk.min_host_import_align ? g_vk.min_host_import_align : 4096;
    uintptr_t lo = (uintptr_t)host & ~(uintptr_t)(align - 1);
    uintptr_t hi = ((uintptr_t)host + bytes + align - 1) & ~(uintptr_t)(align - 1);
    const uint64_t import_bytes = hi - lo;

    /* With vm.compact_unevictable_allowed=1, kcompactd can migrate mlocked
     * pages (the observed oops path). Refuse large imports while it is 1;
     * small ranges (harness tensors) are left alone -- they have never
     * triggered the walker, and they keep the parity suite runnable. */
    if (g_compact_unevictable_allowed != 0 && import_bytes >= DS4_VK_DANGER_IMPORT) {
        fprintf(stderr,
                "ds4: refusing %llu-byte import: "
                "vm.compact_unevictable_allowed=1 lets kcompactd migrate "
                "mlocked pages and oops the kernel (amdgpu_hmm_invalidate_gfx). "
                "Fix:\n"
                "    sudo sysctl vm.compact_unevictable_allowed=0\n",
                (unsigned long long)import_bytes);
        return 0;
    }

    /* mlock the range: amdgpu's userptr MMU notifier oopses the kernel if
     * kswapd ever reclaims a userptr page. Hard-fail for the model arena
     * and every large range (a reclaimable page is an oops waiting to
     * happen); only tiny tensors/scratch degrade to a warning. */
    if (mlock((void *)lo, (size_t)import_bytes) != 0) {
        if (is_model || import_bytes >= DS4_VK_DANGER_IMPORT) {
            fprintf(stderr,
                    "ds4: mlock(%p, %llu bytes) failed: %s; refusing import "
                    "(userptr + reclaim would oops the kernel)\n",
                    (void *)lo, (unsigned long long)import_bytes,
                    strerror(errno));
            return 0;
        }
        fprintf(stderr,
                "ds4: warning: mlock(%p, %llu bytes) failed: %s; this range "
                "stays reclaimable (kernel oops risk on kswapd)\n",
                (void *)lo, (unsigned long long)import_bytes, strerror(errno));
    }

    /* Dedup: if an existing span already covers this range (the engine or a
     * test may re-register the same model mapping, and importing the same
     * host pages twice makes amdgpu reject the command stream), register an
     * ALIAS span instead of skipping: a caller that imports a sub-range
     * (e.g. the TP slab) must find its OWN span on lookup, or the GPU
     * writes would be silently routed through the covering span (B7). The
     * alias shares the covering span's VkDeviceMemory/VkBuffer and gets the
     * covering span's device address rebased to its own host base, so
     * addr_of() resolves identically through either span. */
    for (uint32_t i = 0; i < g_n_spans; i++) {
        const ds4_vk_span *s = &g_spans[i];
        const uintptr_t shi = (uintptr_t)s->host + s->bytes;
        if ((uintptr_t)s->host <= lo && shi >= hi) {
            spans_ensure(1);
            ds4_vk_span *a = &g_spans[g_n_spans++];
            memset(a, 0, sizeof(*a));
            a->host = (void *)lo;
            a->bytes = import_bytes;
            a->mem = s->mem;
            a->buf = s->buf;
            a->addr = s->addr + (lo - (uintptr_t)s->host);
            a->is_model = is_model;
            a->alias = true;
            spans_insert_sorted();
            return 1;
        }
    }

    /* Imported memory must be host-visible + host-coherent. */
    VkMemoryHostPointerPropertiesEXT props = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT };
    VkResult res = pfn_get_memory_host_pointer_properties(
        g_vk.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
        (void *)lo, &props);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "ds4: vkGetMemoryHostPointerPropertiesEXT failed at %p (%llu bytes): %d\n",
                host, (unsigned long long)bytes, (int)res);
        return 0;
    }

    VkImportMemoryHostPointerInfoEXT imp = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
        .pHostPointer = (void *)lo };
    VkMemoryAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.pNext = &imp;
    ai.allocationSize = import_bytes;
    /* First bit of the memory types the driver reports for this pointer. */
    ai.memoryTypeIndex = (uint32_t)__builtin_ctz(props.memoryTypeBits);

    VkDeviceMemory mem;
    res = vkAllocateMemory(g_vk.device, &ai, NULL, &mem);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "ds4: vkAllocateMemory (host import) failed at %p (%llu bytes): %d (%s)\n",
                host, (unsigned long long)import_bytes, (int)res,
                res == VK_ERROR_OUT_OF_HOST_MEMORY ? "out of host memory" :
                res == VK_ERROR_OUT_OF_DEVICE_MEMORY ? "out of device memory" :
                res == VK_ERROR_INVALID_EXTERNAL_HANDLE ? "invalid external handle" :
                "error");
        return 0;
    }

    VkBufferCreateInfo bci = {0};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = import_bytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf;
    res = vkCreateBuffer(g_vk.device, &bci, NULL, &buf);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "ds4: vkCreateBuffer failed\n");
        vkFreeMemory(g_vk.device, mem, NULL);
        return 0;
    }
    res = vkBindBufferMemory(g_vk.device, buf, mem, 0);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "ds4: vkBindBufferMemory failed: %s\n",
                res == VK_ERROR_INVALID_EXTERNAL_HANDLE ? "invalid external handle" : "error");
        vkDestroyBuffer(g_vk.device, buf, NULL);
        vkFreeMemory(g_vk.device, mem, NULL);
        return 0;
    }

    VkBufferDeviceAddressInfo bdai = {0};
    bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bdai.buffer = buf;
    VkDeviceAddress addr = vkGetBufferDeviceAddress(g_vk.device, &bdai);

    spans_ensure(1);
    ds4_vk_span *s = &g_spans[g_n_spans++];
    memset(s, 0, sizeof(*s));
    s->host = (void *)lo;
    s->bytes = import_bytes;
    s->mem = mem;
    s->buf = buf;
    s->addr = addr;
    s->is_model = is_model;
    spans_insert_sorted();
    return 1;
}

/* ---- model region info (TP arrival DIAG, B3) ---- */

uint32_t ds4_vk_model_region_count(void) { return g_n_model_regions; }

int ds4_vk_model_region_at(uint32_t i, ds4_vk_model_region_info *out) {
    if (i >= g_n_model_regions || !out) return 0;
    const ds4_vk_model_region *r = &g_model_regions[i];
    out->file_base = r->file_base;
    out->size = r->size;
    out->n_chunks = r->n_chunks;
    return 1;
}

static const ds4_vk_span *span_covering(const void *host_ptr) {
    /* Model pointers (engine's GGUF mmap) resolve to the anonymous arena
     * copy; everything else resolves as-is. Idempotent: arena pointers are
     * never inside a file range. */
    host_ptr = ds4_vk_model_translate(host_ptr);
    const uintptr_t p = (uintptr_t)host_ptr;
    int lo = 0, hi = (int)g_n_spans - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        const ds4_vk_span *s = &g_spans[mid];
        const uintptr_t shi = (uintptr_t)s->host + s->bytes;
        if (p < (uintptr_t)s->host) hi = mid - 1;
        else if (p >= shi) lo = mid + 1;
        else return s;
    }
    return NULL;
}

const ds4_vk_span *ds4_vk_span_find(const void *host_ptr) {
    return span_covering(host_ptr);
}

VkDeviceAddress ds4_vk_addr_of(const void *host_ptr) {
    /* Translate BEFORE the delta computation: span_covering resolves model
     * pointers to the arena span internally, so the offset must be computed
     * from the translated pointer too (else addr = arena + (file-arena) =
     * garbage device address -> GPUVM fault). translate() is idempotent, so
     * the second translation inside span_covering is a no-op. */
    const void *tp = ds4_vk_model_translate(host_ptr);
    const ds4_vk_span *s = span_covering(tp);
    if (!s) return 0;
    return s->addr + ((uintptr_t)tp - (uintptr_t)s->host);
}

uint64_t ds4_vk_span_bytes_of(const void *host_ptr) {
    const void *tp = ds4_vk_model_translate(host_ptr);
    const ds4_vk_span *s = span_covering(tp);
    if (!s) return 0;
    return s->bytes - ((uintptr_t)tp - (uintptr_t)s->host);
}

void ds4_vk_spans_release(void) {
    for (uint32_t i = 0; i < g_n_spans; i++) {
        if (g_spans[i].alias) {
            g_spans[i].buf = NULL;
            g_spans[i].mem = NULL;
            g_spans[i].host = NULL;
            continue; /* mem/buf freed with the covering span */
        }
        if (g_spans[i].driver && g_spans[i].host)
            vkUnmapMemory(g_vk.device, g_spans[i].mem);
        vkDestroyBuffer(g_vk.device, g_spans[i].buf, NULL);
        vkFreeMemory(g_vk.device, g_spans[i].mem, NULL);
        g_spans[i].buf = NULL;
        g_spans[i].mem = NULL;
        g_spans[i].host = NULL;
    }
    g_n_spans = 0;
    /* Model arenas are driver-allocated spans (freed above) or imported
     * host copies (unpinned above); the region registry is just pointers. */
    for (uint32_t i = 0; i < g_n_model_regions; i++)
        free(g_model_regions[i].chunks);
    free(g_model_regions);
    g_model_regions = NULL;
    g_n_model_regions = 0;
    g_model_region_cap = 0;
    free(g_spans);
    g_spans = NULL;
    g_span_cap = 0;
}

void ds4_vk_span_release(void *host) {
    if (!host) return;
    for (uint32_t i = 0; i < g_n_spans; i++) {
        if ((uintptr_t)g_spans[i].host == (uintptr_t)host &&
            !g_spans[i].is_model && !g_spans[i].alias) {
            if (g_spans[i].driver)
                vkUnmapMemory(g_vk.device, g_spans[i].mem);
            vkDestroyBuffer(g_vk.device, g_spans[i].buf, NULL);
            vkFreeMemory(g_vk.device, g_spans[i].mem, NULL);
            /* swap-remove, then keep the array sorted */
            g_spans[i] = g_spans[g_n_spans - 1];
            g_n_spans--;
            if (g_n_spans > 1) spans_insert_sorted();
            return;
        }
    }
}

uint64_t ds4_vk_spans_total_bytes(void) {
    uint64_t total = 0;
    for (uint32_t i = 0; i < g_n_spans; i++) total += g_spans[i].bytes;
    return total;
}

uint32_t ds4_vk_spans_count(void) { return g_n_spans; }

const ds4_vk_span *ds4_vk_span_at(uint32_t i) {
    if (i >= g_n_spans) return NULL;
    return &g_spans[i];
}

void ds4_vk_note_host_write(void) { g_host_dirty = true; }
bool ds4_vk_host_dirty(void) { return g_host_dirty; }
void ds4_vk_host_dirty_clear(void) { g_host_dirty = false; }
