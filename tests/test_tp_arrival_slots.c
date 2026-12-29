/* tests/test_tp_arrival_slots.c — per-slot arrival regression (Phase 6,
 * pair runs 14-15: big-gate arrivals for layers >= 2 never matched; the
 * slot-5 word held the LAST published arrival instead of the layer's own
 * seq, and the release spins exited on the arrivals).
 *
 * Single process, one rank, NO transport: the exchange callbacks are
 * no-ops that succeed, so the service thread writes the success release
 * and the multi-layer gate pipeline runs exactly like the layer-major
 * prefill encode path (separate command batches per layer, flush+sync
 * between layers, per-slot arrival flags in the userptr-imported slab).
 *
 * B10 (AUDIT-2026-08-15-fase6): the old test never registered a model
 * region, so g_n_model_regions == 0 and ds4_vk_model_translate() was
 * identity — the run-16 translate bug (B1) was never exercised. This
 * test registers a small FAKE model map FIRST (the arena is copied at
 * registration; the declared file range is then unmapped, exactly like
 * the real 80.76 GiB GGUF whose pages never get PTEs) and forces the TP
 * gate slab INTO that declared range with MAP_FIXED — the run-16
 * geometry, deterministically. With the B1 bug, translate(slab) rewrote
 * the slab into the arena and the arrivals landed there (runs 14-15) or
 * at device address 0 (run 16); with the fix every slab pointer is
 * identity and the arrivals land in the slab's own flag words.
 *
 * Checks: (a) ds4_vk_model_translate() is identity for slab pointers;
 * (b) ds4_vk_addr_of() resolves every slot to the slab's own span
 * (non-zero device address inside the slab span); (c) with the
 * stream-ordered timeline gates (AUDIT-2026-08-15) each layer's gate
 * must complete: the exchange callback fires exactly once with the
 * layer's seq after end_commands (the arrival is the pre-gate batch's
 * timeline signal; the combine side waits on the service thread's
 * signal).
 *
 * Usage: tests/test_tp_arrival_slots
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <sys/mman.h>

#include "ds4_gpu.h"
#include "ds4_gpu_mgpu.h"
#include "ds4_tp.h"
#include "../vulkan/vk_mem.h"

#define DEFAULT_LAYERS 6
#define DEFAULT_EMBD   64
#define TAG      0x80000000u
#define PAGE2M   0x200000u

/* Real-pair layout override (ds4flash: 43 layers, embd 4096) via env. */
static uint32_t cfg_layers = DEFAULT_LAYERS;
static uint32_t cfg_embd = DEFAULT_EMBD;

static int ok_xchg(void *ud, uint32_t layer, uint32_t gate, uint64_t seq) {
    (void)ud; (void)layer; (void)gate; (void)seq;
    return 1;
}
static int ok_batch(void *ud, uint32_t layer, uint32_t rows, uint64_t seq) {
    (void)ud; (void)layer; (void)rows; (void)seq;
    return 1;
}
static uint64_t g_big_calls;   /* stream-ordered: the exchange callback
                                      IS the arrival evidence */
static uint64_t g_big_last_seq;
/* §2.3 tooth (AUDIT-2026-08-15-fase6-stream-ordered §2.3): the value the
 * exchange callback writes into in[] — the combine side must observe it.
 * With DS4_TEST_SLOW_EXCHANGE_MS the write lands seconds after the
 * pre-gate batch, so a combine that does NOT wait on the service
 * thread's timeline signal (the missing si.waitSemaphoreCount bug)
 * reads the PRE-exchange value deterministically and the test FAILS. */
static float g_big_post_val = 1234.0f;
static int ok_big(void *ud, uint32_t layer, uint64_t seq,
                  const void *out, void *in, uint64_t bytes) {
    (void)ud; (void)layer; (void)out;
    g_big_calls++;
    g_big_last_seq = seq;
    /* Delayed-release repro (pair runs 18-20): with an instant exchange
     * the release always lands BEFORE the spin's first fetch, so the
     * spin exits at probe 0 and the CPU->GPU release path is never
     * exercised across a waiting spin. DS4_TEST_SLOW_EXCHANGE_MS makes
     * the release land seconds AFTER the spin started — the spin must
     * observe it via its coherent atomic reads (the L1-stale class that
     * burned the full bound on the pair). */
    const char *slow = getenv("DS4_TEST_SLOW_EXCHANGE_MS");
    if (slow && slow[0]) usleep((useconds_t)(atoi(slow) * 1000));
    /* Post-exchange payload: the service thread signals the combine side
     * only AFTER this callback returns (ds4_vulkan.c), so with the gate
     * wait attached to the combine batch's submit the GPU is guaranteed
     * to observe this write (HOST_COHERENT + timeline signal/wait). */
    if (in && bytes >= sizeof(float)) {
        const uint64_t nf = bytes / sizeof(float);
        float *f = (float *)in;
        for (uint64_t i = 0; i < nf; i++) f[i] = g_big_post_val;
    }
    return 1;
}

/* Mirror of ds4_gpu_tp_slab_alloc, but the anon mapping is FORCED to
 * `addr` with MAP_FIXED (the caller owns a hole there — the unmapped
 * declared model range). Returns the slab tensor (owner=1: tensor_free
 * releases the span and munmaps). */
static ds4_gpu_tensor *slab_alloc_fixed_at(void *addr, uint64_t bytes) {
    const uint64_t rounded =
        (bytes + PAGE2M - 1u) & ~(uint64_t)(PAGE2M - 1u);
    uint8_t *raw = mmap(addr, rounded + PAGE2M, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    if (raw == MAP_FAILED) return NULL;
    uint8_t *base = (uint8_t *)(((uintptr_t)raw + PAGE2M - 1u) &
                                ~(uintptr_t)(PAGE2M - 1u));
    if (base != raw) munmap(raw, (size_t)(base - raw));
    const uint8_t *map_end = raw + rounded + PAGE2M;
    if (base + rounded < map_end)
        munmap((void *)(base + rounded), (size_t)(map_end - (base + rounded)));
    /* userptr import requires 4 KiB anon pages (THP-backed ranges fail) */
    madvise(base, rounded, MADV_NOHUGEPAGE);
    if (!ds4_vk_span_import(base, rounded, false)) {
        munmap(base, rounded);
        return NULL;
    }
    ds4_gpu_tensor *t = calloc(1, sizeof(*t));
    if (!t) {
        ds4_vk_span_release(base);
        munmap(base, rounded);
        return NULL;
    }
    t->ptr = base;
    t->bytes = rounded;
    t->owner = 1; /* tensor_free releases the span AND munmaps */
    t->device_id = 0;
    return t;
}

/* 2 MiB-aligned anonymous buffer (fake model mapping source). */
static void *anon_alloc_2m(uint64_t *size_out) {
    uint64_t want = (*size_out + PAGE2M - 1u) & ~(uint64_t)(PAGE2M - 1u);
    uint8_t *raw = mmap(NULL, want + PAGE2M, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return NULL;
    uint8_t *base = (uint8_t *)(((uintptr_t)raw + PAGE2M - 1u) &
                                ~(uintptr_t)(PAGE2M - 1u));
    if (base != raw) munmap(raw, (size_t)(base - raw));
    const uint8_t *map_end = raw + want + PAGE2M;
    if (base + want < map_end)
        munmap((void *)(base + want), (size_t)(map_end - (base + want)));
    *size_out = want;
    return base;
}

int main(void) {
    const char *le = getenv("DS4_TEST_N_LAYER");
    const char *ee = getenv("DS4_TEST_N_EMBD");
    if (le) cfg_layers = (uint32_t)atoi(le);
    if (ee) cfg_embd = (uint32_t)atoi(ee);
    const uint32_t N_LAYERS = cfg_layers;
    const uint32_t N_EMBD = cfg_embd;

    setenv("DS4_VK_TP_SPIN_BOUND", "12000000000", 0); /* ~36-42 s */
    setenv("DS4_VK_TP_ARRIVAL_TIMEOUT", "10", 0);

    if (!ds4_gpu_init()) {
        fprintf(stderr, "arrival-slots: Vulkan init failed\n");
        return 1;
    }
    /* No transport needed: the exchange callbacks are no-ops. Compute the
     * slab layout exactly like ds4_tp_slab_layout (slots = n_layer*2). */
    const uint64_t vec = (uint64_t)N_EMBD * sizeof(float);
    const uint64_t slots = (uint64_t)N_LAYERS * 2u;
    const uint64_t flags_off =
        slots * vec * 2 +        /* out + in vectors */
        slots * 8 +              /* in flags */
        16 +                     /* token slot */
        slots * 8;               /* out flag staging */
    const uint64_t slab_bytes = ds4_tp_slab_bytes(N_LAYERS, N_EMBD);
    (void)vec;

    /* ---- B10: register a declared-but-unmapped model range FIRST, then
     * force the slab inside it (the run-16 geometry). ---- */
    uint64_t fake_size = slab_bytes;
    uint8_t *fake_base = anon_alloc_2m(&fake_size);
    if (!fake_base) {
        fprintf(stderr, "arrival-slots: fake model map alloc failed\n");
        return 1;
    }
    memset(fake_base, 0xAB, (size_t)fake_size); /* readable copy source */
    fprintf(stderr,
            "arrival-slots: registering fake model map %p +%llu "
            "(slab_bytes=%llu flags_off=%llu)\n",
            (void *)fake_base, (unsigned long long)fake_size,
            (unsigned long long)slab_bytes,
            (unsigned long long)flags_off);
    if (!ds4_gpu_set_model_map(fake_base, fake_size)) {
        fprintf(stderr, "arrival-slots: fake model map registration failed\n");
        return 1;
    }
    /* The declared range is now unmapped — the exact shape of the real
     * 80.76 GiB GGUF (pread-copied into the arena, no PTEs). */
    munmap(fake_base, fake_size);

    ds4_gpu_tensor *slab = slab_alloc_fixed_at(fake_base, slab_bytes);
    if (!slab) {
        fprintf(stderr, "arrival-slots: slab alloc at fake range failed\n");
        return 1;
    }
    if ((uintptr_t)slab->ptr != (uintptr_t)fake_base) {
        fprintf(stderr,
                "arrival-slots: slab landed at %p, expected the declared "
                "range base %p — MAP_FIXED did not take\n",
                slab->ptr, (void *)fake_base);
        return 1;
    }
    memset(slab->ptr, 0, slab_bytes);

    /* ---- B1/B10 assertions: translate identity + slab-span resolution
     * for every flag slot. With the pre-fix translate, slab pointers
     * inside the declared file range were rewritten into the arena (or to
     * a chunk gap), and addr_of() either returned an arena address (runs
     * 14-15) or 0 (run 16: GPUVM fault at 0x00000000). ---- */
    int rc = 0;
    if (ds4_vk_model_translate(slab->ptr) != slab->ptr) {
        fprintf(stderr,
                "arrival-slots: FAIL translate(slab %p) = %p (expected "
                "identity — B1 regression!)\n",
                slab->ptr, ds4_vk_model_translate(slab->ptr));
        rc = 1;
    }
    const ds4_vk_span *slab_span = ds4_vk_span_find(slab->ptr);
    if (!slab_span) {
        fprintf(stderr, "arrival-slots: FAIL no span covers the slab\n");
        rc = 1;
    } else {
        fprintf(stderr,
                "arrival-slots: slab span host=%p bytes=%llu dev=0x%llx\n",
                slab_span->host, (unsigned long long)slab_span->bytes,
                (unsigned long long)slab_span->addr);
    }
    for (uint32_t l = 0; l < N_LAYERS; l++) {
        const uint32_t slot = l * 2u + 1u;
        const void *flag_host =
            (uint8_t *)slab->ptr + flags_off + (uint64_t)slot * 4u;
        const VkDeviceAddress slot_dev = ds4_vk_addr_of(flag_host);
        if (slot_dev == 0) {
            fprintf(stderr,
                    "arrival-slots: FAIL addr_of(flags[%u]) = 0 (run-16 "
                    "fault class — B1/B6 regression!)\n",
                    slot);
            rc = 1;
        } else if (slab_span &&
                   (slot_dev < slab_span->addr ||
                    slot_dev >= slab_span->addr + slab_span->bytes)) {
            fprintf(stderr,
                    "arrival-slots: FAIL addr_of(flags[%u]) = 0x%llx is "
                    "OUTSIDE the slab span [0x%llx, 0x%llx) — arrivals "
                    "would land in another span (run-14/15 class!)\n",
                    slot, (unsigned long long)slot_dev,
                    (unsigned long long)slab_span->addr,
                    (unsigned long long)(slab_span->addr +
                                         slab_span->bytes));
            rc = 1;
        } else {
            fprintf(stderr,
                    "arrival-slots: layer %u slot %u dev_addr=0x%llx %s\n",
                    l, slot, (unsigned long long)slot_dev,
                    slot_dev == slab_span->addr + flags_off + slot * 4u
                        ? "OK" : "(unexpected offset)");
        }
        if (ds4_vk_model_translate(flag_host) != flag_host) {
            fprintf(stderr,
                    "arrival-slots: FAIL translate(flags[%u] %p) != "
                    "identity\n",
                    slot, flag_host);
            rc = 1;
        }
    }

    if (!ds4_gpu_tp_init(0, slab, flags_off, ok_xchg, NULL)) {
        fprintf(stderr, "arrival-slots: tp init failed\n");
        return 1;
    }
    ds4_gpu_tp_set_batch_exchange(ok_batch);
    ds4_gpu_tp_set_big_exchange(ok_big);

    /* Span-array growth stress: ds4_gpu_tp_init caches the slab span, and
     * the span registry array reallocs as tensors are allocated — a
     * POINTER into the array dangles after the first growth (observed on
     * the pair: 134 spans at tp-init, 709 at the first gate encode; the
     * cached host read freed memory and the arrival addr resolved to 0).
     * Allocate enough spans to force several reallocs (capacity doubles
     * from 64), then run the gates: the slab span copy must survive. */
    enum { N_STRESS = 300 };
    ds4_gpu_tensor *stress[N_STRESS];
    uint32_t n_stress = 0;
    for (uint32_t i = 0; i < N_STRESS; i++) {
        ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(64u);
        if (!t) break;
        stress[n_stress++] = t;
    }
    if (n_stress < 128) {
        fprintf(stderr,
                "arrival-slots: span-growth stress allocated only %u "
                "tensors — realloc may not have moved the registry; "
                "test weaker than intended\n",
                n_stress);
    }
    fprintf(stderr, "arrival-slots: span-growth stress: %u tensors\n",
            n_stress);

    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(vec);
    ds4_gpu_tensor *in = ds4_gpu_tensor_alloc(vec);
    ds4_gpu_tensor *zero = ds4_gpu_tensor_alloc(vec);
    ds4_gpu_tensor *observed = ds4_gpu_tensor_alloc(vec);
    if (!out || !in || !zero || !observed) {
        fprintf(stderr, "arrival-slots: bounce alloc failed\n");
        return 1;
    }

    /* §2.3 tooth: the pre-exchange value the combine reads when the gate
     * wait is missing. Written by the host before the batch — visible
     * through the HOST_WRITE->SHADER_READ barrier the dispatch emits
     * (host-dirty), so the pre-fix behavior is DETERMINISTIC (the combine
     * batch runs immediately and reads 1.0f, never racing the callback). */
    static float pre_buf[4096];
    for (uint32_t i = 0; i < N_EMBD; i++) pre_buf[i] = 1.0f;

    /* Stream-ordered gates (AUDIT-2026-08-15): there are no flag words —
     * the arrival is the pre-gate batch's timeline signal and the combine
     * batch waits on the service thread's signal. The evidence per gate
     * is (a) the exchange callback firing once with the layer's seq after
     * end_commands and (b) the combine-side kernel observing the value
     * the callback wrote into in[] — the wait tooth (§2.3). */
    const char *gap_env = getenv("DS4_TEST_GAP_S");
    if (gap_env && gap_env[0]) {
        fprintf(stderr,
                "arrival-slots: idle-gap repro (DS4_TEST_GAP_S=%s): "
                "sleeping before layer 2 — the pair's leader idles ~65 s "
                "waiting for the worker hello (HANDOFF §5.6: GPU idle gaps "
                "correlate with ring stalls/device lost)\n",
                gap_env);
        sleep((unsigned)atoi(gap_env));
    }
    for (uint32_t l = 0; l < N_LAYERS; l++) {
        const uint64_t calls_before = g_big_calls;
        if (!ds4_gpu_tensor_write(in, 0, pre_buf, vec)) {
            fprintf(stderr, "arrival-slots: pre-exchange write l%u failed\n", l);
            rc = 1; break;
        }
        if (!ds4_gpu_begin_commands()) {
            fprintf(stderr, "arrival-slots: begin l%u failed\n", l);
            rc = 1; break;
        }
        if (!ds4_gpu_tensor_fill_f32(out, (float)(l + 1), N_EMBD)) {
            fprintf(stderr, "arrival-slots: fill l%u failed\n", l);
            rc = 1; break;
        }
        if (ds4_gpu_tp_big_gate_encode(l, 1, out, in, vec) == 0) {
            fprintf(stderr, "arrival-slots: big gate encode l%u failed\n", l);
            rc = 1; break;
        }
        /* Combine-side kernels AFTER the kick: the stream-ordered gate
         * releases the NEXT submit (this batch) on the service thread's
         * signal, so end_commands below waits for the exchange. Without
         * work after the kick the batch is empty, nothing is submitted,
         * and the pending gate wait is never attached (the engine always
         * has the combine kernels here). observed = in + zero — with the
         * wait it must equal the post-exchange value; without it (audit
         * §2) it equals the pre-exchange 1.0f. */
        if (!ds4_gpu_tensor_fill_f32(zero, 0.0f, N_EMBD)) {
            fprintf(stderr, "arrival-slots: zero fill l%u failed\n", l);
            rc = 1; break;
        }
        if (!ds4_gpu_add_tensor(observed, in, zero, N_EMBD)) {
            fprintf(stderr, "arrival-slots: combine add l%u failed\n", l);
            rc = 1; break;
        }
        if (!ds4_gpu_end_commands()) {
            fprintf(stderr, "arrival-slots: end/sync l%u failed\n", l);
            rc = 1; break;
        }
        const uint64_t got_calls = g_big_calls - calls_before;
        const uint64_t want_seq = l + 1u;
        float obs0 = 0.0f;
        if (!ds4_gpu_tensor_read(observed, 0, &obs0, sizeof(obs0))) {
            fprintf(stderr, "arrival-slots: observed read l%u failed\n", l);
            rc = 1; break;
        }
        const int tooth_ok = (obs0 == g_big_post_val);
        fprintf(stderr,
                "arrival-slots: layer %u exchange_calls=%llu last_seq=%llu "
                "want_seq=%llu combine_saw=%.1f (post-exchange=%.1f) %s\n",
                l, (unsigned long long)got_calls,
                (unsigned long long)g_big_last_seq,
                (unsigned long long)want_seq,
                (double)obs0, (double)g_big_post_val,
                got_calls == 1 && g_big_last_seq == want_seq && tooth_ok
                    ? "OK" : "MISMATCH");
        if (got_calls != 1 || g_big_last_seq != want_seq || !tooth_ok) rc = 1;
    }

    ds4_gpu_tensor_free(out);
    ds4_gpu_tensor_free(in);
    ds4_gpu_tensor_free(zero);
    ds4_gpu_tensor_free(observed);
    for (uint32_t i = 0; i < n_stress; i++) ds4_gpu_tensor_free(stress[i]);
    ds4_gpu_tp_shutdown();
    fprintf(stderr, "arrival-slots: %s\n", rc ? "FAILED" : "ALL OK");
    return rc;
}
