/* tests/test_vk_rdma_probe.c — Phase 6.0 milestone-zero probe (plan.md §6.0):
 *
 * Question R9: does ibv_reg_mr() accept the pointers the Phase-6 transport
 * actually uses?
 *
 *   (a) a vk_mem DRIVER-ALLOCATED span's vkMapMemory pointer (the post-
 *       §7.2g memory model: TTM pages from vkAllocateMemory on a
 *       HOST_VISIBLE|HOST_COHERENT type — NOT userptr imports);
 *   (b) a 2 MiB hugepage exchange buffer (MAP_HUGETLB when the pool has
 *       pages, else a 2 MiB-aligned anonymous mapping, the graceful
 *       fallback the exchange allocator will use);
 *   (c) control: plain 4 KiB-page anonymous memory.
 *
 * All three go through ibv_reg_mr on the active verbs device (rocep1s0f0 on
 * the DS4 pair). The Phase-6 wire protocol is activation exchange at the TP
 * gates (§2.5 amendment): only the TP slab + exchange buffers need NIC
 * registration, never the model arena — so (a)+(b) are exactly the target.
 *
 * Safe anytime: small spans, no model, no heavy run (P11 rules).
 *
 * Usage: tests/test_vk_rdma_probe [verbs-device]   (default rocep1s0f0)
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <errno.h>
#include <sys/mman.h>
#include <unistd.h>

#include "vulkan/vk_setup.h"
#include "vulkan/vk_mem.h"
#include "ds4_gpu_mgpu.h"
#include "ds4_gpu.h"

/* Header only (type definitions for lkey/rkey); the library is dlopen'd.
 * ds4_tp.c uses the same __has_include convention. */
#if __has_include(<infiniband/verbs.h>)
#include <infiniband/verbs.h>
#else
struct ibv_context;
struct ibv_pd;
struct ibv_mr { uint32_t lkey; uint32_t rkey; };
struct ibv_device;
#endif

/* Small dlopen'd verbs surface (project convention: no link-time RDMA
 * dependency; ds4_tp.c uses the same pattern). */
typedef struct {
    void *handle;
    struct ibv_device **(*get_device_list)(int *);
    void (*free_device_list)(struct ibv_device **);
    const char *(*get_device_name)(struct ibv_device *);
    struct ibv_context *(*open_device)(struct ibv_device *);
    int (*close_device)(struct ibv_context *);
    struct ibv_pd *(*alloc_pd)(struct ibv_context *);
    int (*dealloc_pd)(struct ibv_pd *);
    struct ibv_mr *(*reg_mr)(struct ibv_pd *, void *, size_t, int);
    int (*dereg_mr)(struct ibv_mr *);
} probe_verbs;

#define PROBE_SYM(field, name) \
    do { \
        v->field = (__typeof__(v->field))dlsym(v->handle, name); \
        if (!v->field) { fprintf(stderr, "probe: dlsym %s: %s\n", name, dlerror()); return 0; } \
    } while (0)

static int probe_verbs_load(probe_verbs *v) {
    memset(v, 0, sizeof(*v));
    v->handle = dlopen("libibverbs.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!v->handle) v->handle = dlopen("libibverbs.so", RTLD_NOW | RTLD_LOCAL);
    if (!v->handle) { fprintf(stderr, "probe: dlopen libibverbs: %s\n", dlerror()); return 0; }
    PROBE_SYM(get_device_list, "ibv_get_device_list");
    PROBE_SYM(free_device_list, "ibv_free_device_list");
    PROBE_SYM(get_device_name, "ibv_get_device_name");
    PROBE_SYM(open_device, "ibv_open_device");
    PROBE_SYM(close_device, "ibv_close_device");
    PROBE_SYM(alloc_pd, "ibv_alloc_pd");
    PROBE_SYM(dealloc_pd, "ibv_dealloc_pd");
    PROBE_SYM(reg_mr, "ibv_reg_mr");
    PROBE_SYM(dereg_mr, "ibv_dereg_mr");
    return 1;
}

#define MR_ACCESS (1 /*LOCAL_WRITE*/ | 2 /*REMOTE_WRITE*/ | 4 /*REMOTE_READ*/)

static int probe_one(probe_verbs *v, struct ibv_pd *pd, const char *label,
                     void *ptr, size_t bytes) {
    struct ibv_mr *mr = v->reg_mr(pd, ptr, bytes, MR_ACCESS);
    if (!mr) {
        printf("  %-44s ibv_reg_mr: FAIL (%s)\n", label, strerror(errno));
        return 0;
    }
    printf("  %-44s ibv_reg_mr: OK  (lkey=0x%x rkey=0x%x, %zu B @ %p)\n",
           label, mr->lkey, mr->rkey, bytes, ptr);
    /* Round-trip: the pages stay pinned while registered. */
    if (v->dereg_mr(mr) != 0) {
        printf("  %-44s ibv_dereg_mr: FAIL (%s)\n", label, strerror(errno));
        return 0;
    }
    return 1;
}

int main(int argc, char **argv) {
    const char *dev_want = argc > 1 ? argv[1] : "rocep1s0f0";

    probe_verbs v;
    if (!probe_verbs_load(&v)) return 1;

    /* Find the requested device with an ACTIVE port. */
    int num = 0;
    struct ibv_device **devs = v.get_device_list(&num);
    struct ibv_context *ctx = NULL;
    if (devs) {
        for (int i = 0; i < num; i++) {
            const char *name = v.get_device_name(devs[i]);
            if (strcmp(name, dev_want) != 0) continue;
            struct ibv_context *c = v.open_device(devs[i]);
            if (!c) continue;
            ctx = c;
            printf("probe: verbs device %s open\n", name);
            break;
        }
    }
    if (devs) v.free_device_list(devs);
    if (!ctx) {
        fprintf(stderr, "probe: device '%s' not found (ibv_devinfo to list)\n",
                dev_want);
        return 1;
    }
    struct ibv_pd *pd = v.alloc_pd(ctx);
    if (!pd) { fprintf(stderr, "probe: ibv_alloc_pd failed\n"); return 1; }

    int ok = 1;

    /* (a) vk_mem driver-allocated span — the R9 question. */
    if (ds4_gpu_init() && ds4_vk_mem_init()) {
        void *span = NULL;
        const uint64_t span_bytes = 64ull << 20; /* 64 MiB */
        if (ds4_vk_span_alloc(&span, span_bytes, false)) {
            memset(span, 0x5a, span_bytes); /* touch EVERY page: rules out a partial-fault artifact */
            printf("probe: vk_mem driver-allocated span: %zu B @ %p (device %s)\n",
                   (size_t)span_bytes, span, g_vk.device_name);
            ok &= probe_one(&v, pd, "driver-allocated vk span (TTM)", span,
                            span_bytes);
            ds4_vk_span_release(span);
        } else {
            printf("  driver-allocated span alloc: FAIL\n");
            ok = 0;
        }
    } else {
        printf("  Vulkan init failed; skipping driver-allocated span probe\n");
        ok = 0;
    }

    /* (b) exchange buffer: 2 MiB hugepage when the pool allows, else a
     *     2 MiB-aligned anonymous mapping (the graceful fallback). */
    {
        const size_t ex_bytes = 2u << 20;
        int got_huge = 0;
        void *ex = mmap(NULL, ex_bytes, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
        if (ex != MAP_FAILED) {
            got_huge = 1;
        } else {
            /* Aligned anon fallback: overallocate + trim to a 2 MiB
             * boundary (the allocator vk_mem will use). */
            void *raw = mmap(NULL, ex_bytes * 2, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (raw == MAP_FAILED) { printf("  exchange buf mmap: FAIL\n"); ok = 0; }
            else {
                uintptr_t a = (uintptr_t)raw;
                uintptr_t aligned = (a + ex_bytes - 1) & ~(uintptr_t)(ex_bytes - 1);
                void *lo = (void *)aligned;
                void *hi = (void *)(aligned + ex_bytes);
                if (lo != raw) munmap(raw, (size_t)((uintptr_t)lo - (uintptr_t)raw));
                if ((uintptr_t)hi < (uintptr_t)raw + ex_bytes * 2)
                    munmap(hi, (uintptr_t)raw + ex_bytes * 2 - (uintptr_t)hi);
                ex = lo;
            }
        }
        if (ex && ex != MAP_FAILED) {
            memset(ex, 0xa5, 4096);
            printf("probe: exchange buffer: %zu B @ %p (%s)\n", ex_bytes, ex,
                   got_huge ? "2 MiB HUGE page" : "2 MiB-aligned anon");
            ok &= probe_one(&v, pd, "exchange buffer (2 MiB)", ex, ex_bytes);
            munmap(ex, ex_bytes);
        }
    }

    /* (c) control: plain anonymous memory. */
    {
        const size_t ctl_bytes = 1u << 20;
        void *ctl = mmap(NULL, ctl_bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ctl == MAP_FAILED) { printf("  control mmap: FAIL\n"); ok = 0; }
        else {
            memset(ctl, 0x3c, 4096);
            ok &= probe_one(&v, pd, "control (plain anon)", ctl, ctl_bytes);
            munmap(ctl, ctl_bytes);
        }
    }

    /* (d) TP gate slab path (the Phase-6 design): host anon buffer imported
     * into Vulkan via userptr (ds4_vk_span_import — dormant since §7.2g but
     * alive) AND registered with the NIC. The slab is small (n_layer*2
     * gates * 16 KB vecs ~= 2.8 MB), so the userptr per-submit page-walk
     * cost is ~672 pages ~= 7 us — negligible — while the GPU and the NIC
     * share the SAME physical pages: zero-copy both ways, no bounce. */
    if (g_vk.device) {
        const size_t slab_bytes = 8u << 20; /* 8 MiB, > the real ~2.8 MiB */
        void *slab = mmap(NULL, slab_bytes, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (slab == MAP_FAILED) { printf("  slab mmap: FAIL\n"); ok = 0; }
        else {
            madvise(slab, slab_bytes, MADV_NOHUGEPAGE); /* import requires 4K anon */
            if (!ds4_vk_span_import(slab, slab_bytes, false)) {
                printf("  slab userptr import: FAIL\n");
                ok = 0;
            } else {
                printf("probe: TP slab buffer: %zu B @ %p (userptr import)\n",
                       slab_bytes, slab);
                ok &= probe_one(&v, pd, "TP slab (anon + userptr)", slab,
                                slab_bytes);
                /* GPU write through the imported span, host readback. */
                ds4_gpu_tensor t = { .ptr = slab, .bytes = slab_bytes,
                                     .owner = 0, .device_id = 0 };
                if (ds4_gpu_tensor_fill_f32(&t, 42.0f, 4096) &&
                    ds4_gpu_end_commands()) {
                    const float *got = ds4_gpu_tensor_contents(&t);
                    int good = 1;
                    for (int i = 0; i < 256; i++)
                        if (got[i] != 42.0f) { good = 0; break; }
                    printf("  slab GPU-fill -> host readback: %s\n",
                           good ? "OK (coherent, no flush)" : "FAIL");
                    ok &= good;
                } else {
                    printf("  slab GPU-fill dispatch: FAIL\n");
                    ok = 0;
                }
                ds4_vk_span_release(slab);
            }
            munmap(slab, slab_bytes);
        }
    }

    v.dealloc_pd(pd);
    v.close_device(ctx);
    ds4_vk_shutdown();

    printf("\nRESULT: %s\n", ok ? "PASS — ibv_reg_mr works on the Phase-6 memory paths"
                                : "FAIL — see per-case results above");
    return ok ? 0 : 1;
}
