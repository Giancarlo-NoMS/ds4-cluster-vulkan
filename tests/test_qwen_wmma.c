/* test_qwen_wmma.c — isolated, fail-closed RDNA3 cooperative-matrix
 * prefill probe.
 *
 * This test intentionally does not open a model and does not enter the Qwen
 * executor.  It uses persistent HOST_VISIBLE|HOST_COHERENT Vulkan spans,
 * one dispatch per timed sample, and a fresh host wait after every submit.
 * The two shaders implement the same padded row-major FP16 x FP16 -> FP32
 * GEMM geometry:
 *
 *   A: [M x K]  B: [K x N]  C: [M x N]
 *
 * The data pattern is separable with exactly representable FP16 integers,
 * allowing a complete CPU reference without an O(M*N*K) host calculation.
 * This is a measurement/validation tool only; it is not a production Qwen
 * selector and it never touches decode, TP, RDMA, or DeepSeek paths.
 */

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "vulkan/vk_setup.h"
#include "vulkan/vk_mem.h"
#include "vulkan/vk_pipeline.h"

#include "vulkan/shaders/spv/vk_qwen_wmma_fma.spv.h"
#include "vulkan/shaders/spv/vk_qwen_wmma_coopmat.spv.h"

enum {
    TILE = 16,
    REPS = 5,
};

typedef struct wmma_pc {
    uint64_t a;
    uint64_t b;
    uint64_t c;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t mp;
    uint32_t np;
    uint32_t kp;
} wmma_pc;

_Static_assert(sizeof(wmma_pc) == 48,
               "WMMA push constants must match std430 layout");

typedef struct wmma_shape {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    const char *name;
} wmma_shape;

typedef struct wmma_stats {
    double min_ms;
    double p50_ms;
    double max_ms;
    double mean_ms;
    double sd_ms;
} wmma_stats;

typedef struct wmma_error {
    double max_abs;
    double max_rel;
    double rms;
    uint64_t count;
    int ok;
} wmma_error;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int cmp_double(const void *a, const void *b) {
    const double x = *(const double *)a;
    const double y = *(const double *)b;
    return (x > y) - (x < y);
}

static wmma_stats summarize(const double *samples, size_t n) {
    double sorted[REPS];
    double sum = 0.0;
    double min_ms = HUGE_VAL;
    double max_ms = 0.0;
    for (size_t i = 0; i < n; i++) {
        sorted[i] = samples[i];
        sum += samples[i];
        if (samples[i] < min_ms) min_ms = samples[i];
        if (samples[i] > max_ms) max_ms = samples[i];
    }
    qsort(sorted, n, sizeof(sorted[0]), cmp_double);
    const double mean = sum / (double)n;
    double ss = 0.0;
    for (size_t i = 0; i < n; i++) {
        const double d = samples[i] - mean;
        ss += d * d;
    }
    wmma_stats out = {
        .min_ms = min_ms,
        .p50_ms = sorted[n / 2],
        .max_ms = max_ms,
        .mean_ms = mean,
        .sd_ms = sqrt(ss / (double)n),
    };
    return out;
}

/* All generated matrix entries are small integers and therefore exactly
 * representable in binary16. */
static uint16_t half_from_small_int(int x) {
    if (x == 0) return 0;
    const uint16_t sign = x < 0 ? 0x8000u : 0u;
    const unsigned ax = (unsigned)(x < 0 ? -x : x);
    const unsigned e = 31u - (unsigned)__builtin_clz(ax);
    const uint16_t exp = (uint16_t)((e + 15u) << 10);
    const uint16_t frac = (uint16_t)((ax - (1u << e)) << (10u - e));
    return (uint16_t)(sign | exp | frac);
}

static int a_row_term(uint32_t r) {
    return (int)(r % 17u) - 8;
}

static int a_col_term(uint32_t k) {
    return (int)(k % 13u) - 6;
}

static int b_row_term(uint32_t k) {
    return (int)(k % 11u) - 5;
}

static int b_col_term(uint32_t c) {
    return (int)(c % 19u) - 9;
}

static int round_tile(uint32_t x) {
    return (int)((x + TILE - 1u) / TILE) * TILE;
}

static void fill_case(uint16_t *a, uint16_t *b, float *c,
                      uint32_t m, uint32_t n, uint32_t k,
                      uint32_t mp, uint32_t np, uint32_t kp) {
    for (uint32_t r = 0; r < mp; r++) {
        for (uint32_t kk = 0; kk < kp; kk++) {
            const int value = (r < m && kk < k) ?
                a_row_term(r) + a_col_term(kk) : 0;
            a[(uint64_t)r * kp + kk] = half_from_small_int(value);
        }
    }
    for (uint32_t kk = 0; kk < kp; kk++) {
        for (uint32_t col = 0; col < np; col++) {
            const int value = (kk < k && col < n) ?
                b_row_term(kk) + b_col_term(col) : 0;
            b[(uint64_t)kk * np + col] = half_from_small_int(value);
        }
    }
    memset(c, 0, (size_t)((uint64_t)mp * np * sizeof(*c)));
}

static wmma_error check_output(const float *c, uint32_t m, uint32_t n,
                               uint32_t k, uint32_t np) {
    int64_t sum_a = 0;
    int64_t sum_b = 0;
    int64_t dot_ab = 0;
    for (uint32_t kk = 0; kk < k; kk++) {
        const int av = a_col_term(kk);
        const int bv = b_row_term(kk);
        sum_a += av;
        sum_b += bv;
        dot_ab += (int64_t)av * bv;
    }

    double max_abs = 0.0;
    double max_rel = 0.0;
    double sum_sq = 0.0;
    uint64_t count = 0;
    int ok = 1;
    for (uint32_t r = 0; r < m; r++) {
        const int ar = a_row_term(r);
        for (uint32_t col = 0; col < n; col++) {
            const int bc = b_col_term(col);
            const double expected =
                (double)ar * (double)sum_b +
                (double)ar * (double)k * (double)bc +
                (double)dot_ab +
                (double)bc * (double)sum_a;
            const double got = c[(uint64_t)r * np + col];
            const double abs_err = isfinite(got) ? fabs(got - expected) : HUGE_VAL;
            const double rel_err = abs_err /
                fmax(fabs(expected), 1.0e-6);
            if (!isfinite(got) || abs_err > max_abs) max_abs = abs_err;
            if (!isfinite(got) || rel_err > max_rel) max_rel = rel_err;
            sum_sq += abs_err * abs_err;
            /* Cooperative implementations may accumulate the same FP32
             * products in a different order. Use the same scale-aware
             * tolerance as the existing Qwen numerical gates; it is tight
             * enough to reject indexing/format errors but does not reject
             * ordinary FP32 reduction-order noise. */
            const double tolerance =
                2.0e-4 * (1.0 + fabs(expected));
            if (!isfinite(got) || abs_err > tolerance)
                ok = 0;
            count++;
        }
    }
    wmma_error out = {
        .max_abs = max_abs,
        .max_rel = max_rel,
        .rms = count ? sqrt(sum_sq / (double)count) : 0.0,
        .count = count,
        .ok = ok,
    };
    return out;
}

static int submit_one(VkPipeline pipeline, const wmma_pc *pc,
                      uint32_t gx, uint32_t gy) {
    if (!pipeline || !pc) return 0;
    if (!ds4_vk_begin_cb()) {
        fprintf(stderr, "qwen-wmma: ds4_vk_begin_cb failed\n");
        return 0;
    }
    if (!ds4_vk_dispatch(pipeline, pc, sizeof(*pc), gx, gy, 1u)) {
        fprintf(stderr, "qwen-wmma: dispatch recording failed\n");
        ds4_vk_abort_cb();
        return 0;
    }
    if (!ds4_vk_submit_cb(true)) {
        fprintf(stderr, "qwen-wmma: submit/wait failed\n");
        ds4_vk_abort_cb();
        return 0;
    }
    return 1;
}

static int run_case(const wmma_shape *shape, VkPipeline fma,
                    VkPipeline coop) {
    const uint32_t m = shape->m;
    const uint32_t n = shape->n;
    const uint32_t k = shape->k;
    const uint32_t mp = (uint32_t)round_tile(m);
    const uint32_t np = (uint32_t)round_tile(n);
    const uint32_t kp = (uint32_t)round_tile(k);
    const uint64_t a_elems = (uint64_t)mp * kp;
    const uint64_t b_elems = (uint64_t)kp * np;
    const uint64_t c_elems = (uint64_t)mp * np;
    void *a_host = NULL;
    void *b_host = NULL;
    void *c_host = NULL;
    int ok = 0;

    if (a_elems > SIZE_MAX / sizeof(uint16_t) ||
        b_elems > SIZE_MAX / sizeof(uint16_t) ||
        c_elems > SIZE_MAX / sizeof(float)) {
        fprintf(stderr, "qwen-wmma: %s size overflow\n", shape->name);
        goto done;
    }
    if (!ds4_vk_span_alloc(&a_host, a_elems * sizeof(uint16_t), false) ||
        !ds4_vk_span_alloc(&b_host, b_elems * sizeof(uint16_t), false) ||
        !ds4_vk_span_alloc(&c_host, c_elems * sizeof(float), false)) {
        fprintf(stderr, "qwen-wmma: %s persistent allocation failed\n",
                shape->name);
        goto done;
    }
    fill_case((uint16_t *)a_host, (uint16_t *)b_host, (float *)c_host,
              m, n, k, mp, np, kp);
    ds4_vk_note_host_write();

    wmma_pc pc = {
        .a = ds4_vk_addr_of(a_host),
        .b = ds4_vk_addr_of(b_host),
        .c = ds4_vk_addr_of(c_host),
        .m = m, .n = n, .k = k,
        .mp = mp, .np = np, .kp = kp,
    };
    if (!pc.a || !pc.b || !pc.c) {
        fprintf(stderr, "qwen-wmma: %s BDA lookup failed\n", shape->name);
        goto done;
    }
    const uint32_t gx = np / TILE;
    const uint32_t gy = mp / TILE;

    /* Warm each pipeline once before collecting samples. */
    if (!submit_one(fma, &pc, gx, gy) || !submit_one(coop, &pc, gx, gy))
        goto done;

    double fma_ms[REPS] = {0};
    double coop_ms[REPS] = {0};
    for (int i = 0; i < REPS; i++) {
        /* Interleave in both orders so a single warm/cool trend cannot be
         * mistaken for a matrix-core speedup. */
        const int coop_first = (i & 1) != 0;
        double t0 = now_ms();
        if (coop_first) {
            if (!submit_one(coop, &pc, gx, gy)) goto done;
        } else {
            if (!submit_one(fma, &pc, gx, gy)) goto done;
        }
        double elapsed = now_ms() - t0;
        if (coop_first) coop_ms[i] = elapsed;
        else fma_ms[i] = elapsed;

        t0 = now_ms();
        if (coop_first) {
            if (!submit_one(fma, &pc, gx, gy)) goto done;
        } else {
            if (!submit_one(coop, &pc, gx, gy)) goto done;
        }
        elapsed = now_ms() - t0;
        if (coop_first) fma_ms[i] = elapsed;
        else coop_ms[i] = elapsed;
    }

    /* A separate correctness pass makes both outputs authoritative and does
     * not contaminate either timing array. */
    if (!submit_one(fma, &pc, gx, gy)) goto done;
    const wmma_error fma_err = check_output((const float *)c_host,
                                            m, n, k, np);
    if (!submit_one(coop, &pc, gx, gy)) goto done;
    const wmma_error coop_err = check_output((const float *)c_host,
                                             m, n, k, np);

    const wmma_stats fs = summarize(fma_ms, REPS);
    const wmma_stats cs = summarize(coop_ms, REPS);
    const double logical_flops = 2.0 * (double)m * n * k;
    const double padded_flops = 2.0 * (double)mp * np * kp;
    const double fma_gflop = logical_flops / fs.p50_ms / 1.0e6;
    const double coop_gflop = logical_flops / cs.p50_ms / 1.0e6;
    const double speedup = fs.p50_ms / cs.p50_ms;
    const double utilization = logical_flops / padded_flops;
    printf("WMMA_CASE name=%s M=%u N=%u K=%u padded=%ux%ux%u "
           "util=%.4f FMA_ms[min/p50/max/mean/sd]=%.3f/%.3f/%.3f/%.3f/%.3f "
           "WMMA_ms[min/p50/max/mean/sd]=%.3f/%.3f/%.3f/%.3f/%.3f "
           "FMA_GFLOP=%.2f WMMA_GFLOP=%.2f speedup=%.3fx\n",
           shape->name, m, n, k, mp, np, kp, utilization,
           fs.min_ms, fs.p50_ms, fs.max_ms, fs.mean_ms, fs.sd_ms,
           cs.min_ms, cs.p50_ms, cs.max_ms, cs.mean_ms, cs.sd_ms,
           fma_gflop, coop_gflop, speedup);
    printf("WMMA_CORRECT name=%s path=FMA max_abs=%.9g max_rel=%.9g "
           "rms=%.9g elements=%" PRIu64 " result=%s\n",
           shape->name, fma_err.max_abs, fma_err.max_rel, fma_err.rms,
           fma_err.count, fma_err.ok ? "PASS" : "FAIL");
    printf("WMMA_CORRECT name=%s path=COOPMAT max_abs=%.9g max_rel=%.9g "
           "rms=%.9g elements=%" PRIu64 " result=%s\n",
           shape->name, coop_err.max_abs, coop_err.max_rel, coop_err.rms,
           coop_err.count, coop_err.ok ? "PASS" : "FAIL");
    if (!fma_err.ok || !coop_err.ok) {
        fprintf(stderr, "qwen-wmma: %s correctness gate failed\n", shape->name);
        goto done;
    }
    ok = 1;

done:
    if (a_host) ds4_vk_span_release(a_host);
    if (b_host) ds4_vk_span_release(b_host);
    if (c_host) ds4_vk_span_release(c_host);
    return ok;
}

static const char *component_name(VkComponentTypeKHR type) {
    switch (type) {
        case VK_COMPONENT_TYPE_FLOAT16_KHR: return "FLOAT16";
        case VK_COMPONENT_TYPE_FLOAT32_KHR: return "FLOAT32";
        case VK_COMPONENT_TYPE_FLOAT64_KHR: return "FLOAT64";
        case VK_COMPONENT_TYPE_SINT8_KHR: return "SINT8";
        case VK_COMPONENT_TYPE_SINT16_KHR: return "SINT16";
        case VK_COMPONENT_TYPE_SINT32_KHR: return "SINT32";
        case VK_COMPONENT_TYPE_SINT64_KHR: return "SINT64";
        case VK_COMPONENT_TYPE_UINT8_KHR: return "UINT8";
        case VK_COMPONENT_TYPE_UINT16_KHR: return "UINT16";
        case VK_COMPONENT_TYPE_UINT32_KHR: return "UINT32";
        case VK_COMPONENT_TYPE_UINT64_KHR: return "UINT64";
        default: return "UNKNOWN";
    }
}

static const char *scope_name(VkScopeKHR scope) {
    switch (scope) {
        case VK_SCOPE_DEVICE_KHR: return "DEVICE";
        case VK_SCOPE_WORKGROUP_KHR: return "WORKGROUP";
        case VK_SCOPE_SUBGROUP_KHR: return "SUBGROUP";
        case VK_SCOPE_QUEUE_FAMILY_KHR: return "QUEUE_FAMILY";
        default: return "UNKNOWN";
    }
}

static int dump_coopmat_properties(void) {
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR fn =
        (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
        vkGetInstanceProcAddr(g_vk.instance,
                              "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    if (!fn) {
        fprintf(stderr, "qwen-wmma: cooperative-matrix query entry point missing\n");
        return 0;
    }
    uint32_t count = 0;
    VkResult res = fn(g_vk.phys, &count, NULL);
    if (res != VK_SUCCESS || count == 0) {
        fprintf(stderr, "qwen-wmma: cooperative-matrix property query failed "
                        "res=%d count=%u\n", (int)res, count);
        return 0;
    }
    VkCooperativeMatrixPropertiesKHR *props =
        calloc(count, sizeof(*props));
    if (!props) return 0;
    for (uint32_t i = 0; i < count; i++) {
        props[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
    }
    res = fn(g_vk.phys, &count, props);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "qwen-wmma: cooperative-matrix property fetch failed "
                        "res=%d\n", (int)res);
        free(props);
        return 0;
    }
    printf("WMMA_DEVICE name=%s api=0x%08x driver_subgroup=%u "
           "pipeline_subgroup=%u has_coopmat=%u properties=%u\n",
           g_vk.device_name, g_vk.api_version, g_vk.subgroup_size,
           g_vk.pipeline_subgroup_size, g_vk.has_coopmat ? 1u : 0u, count);
    for (uint32_t i = 0; i < count; i++) {
        const VkCooperativeMatrixPropertiesKHR *p = &props[i];
        printf("WMMA_PROPERTY index=%u M=%u N=%u K=%u A=%s(%u) B=%s(%u) "
               "C=%s(%u) Result=%s(%u) scope=%s(%u) saturating=%u\n",
               i, p->MSize, p->NSize, p->KSize,
               component_name(p->AType), (unsigned)p->AType,
               component_name(p->BType), (unsigned)p->BType,
               component_name(p->CType), (unsigned)p->CType,
               component_name(p->ResultType), (unsigned)p->ResultType,
               scope_name(p->scope), (unsigned)p->scope,
               p->saturatingAccumulation ? 1u : 0u);
    }
    free(props);
    return 1;
}

static uint32_t max_m_from_env(void) {
    const char *s = getenv("DS4_QWEN_WMMA_MAX_M");
    if (!s || !s[0]) return 1024u;
    errno = 0;
    char *end = NULL;
    unsigned long v = strtoul(s, &end, 10);
    if (errno || end == s || *end != '\0' || v == 0 || v > 4096u) {
        fprintf(stderr, "qwen-wmma: invalid DS4_QWEN_WMMA_MAX_M=%s\n", s);
        return 0;
    }
    return (uint32_t)v;
}

int main(void) {
    const uint32_t max_m = max_m_from_env();
    if (!max_m) return 2;
    if (!ds4_vk_init()) {
        fprintf(stderr, "qwen-wmma: ds4_vk_init failed\n");
        return 1;
    }

    int rc = 1;
    if (!g_vk.has_coopmat || !dump_coopmat_properties()) {
        fprintf(stderr, "qwen-wmma: no usable cooperative-matrix runtime\n");
        goto cleanup;
    }
    VkPipeline fma = ds4_vk_pipeline_get_named(
        vk_qwen_wmma_fma_spv, vk_qwen_wmma_fma_spv_len, NULL,
        "qwen_wmma_fma");
    VkPipeline coop = ds4_vk_pipeline_get_named(
        vk_qwen_wmma_coopmat_spv, vk_qwen_wmma_coopmat_spv_len, NULL,
        "qwen_wmma_coopmat");
    if (!fma || !coop) {
        fprintf(stderr, "qwen-wmma: pipeline creation failed\n");
        goto cleanup;
    }

    static const wmma_shape shapes[] = {
        {  16,  2560,  2560, "qwen_hidden_16" },
        {  17,  2560,  2560, "qwen_hidden_17_edge" },
        {  32,  2560,  2560, "qwen_hidden_32" },
        {  33,  2560,  2560, "qwen_hidden_33_edge" },
        {  64,  2560,  2560, "qwen_hidden_64" },
        {  65,  2560,  2560, "qwen_hidden_65_edge" },
        { 128,  2560,  2560, "qwen_hidden_128" },
        { 129,  2560,  2560, "qwen_hidden_129_edge" },
        { 256,  2560,  2560, "qwen_hidden_256" },
        { 257,  2560,  2560, "qwen_hidden_257_edge" },
        { 512,  2560,  2560, "qwen_hidden_512" },
        {1024,  2560,  2560, "qwen_hidden_1024" },
        { 128,  2560,   640, "qwen_shared_down_k640_128" },
        { 128, 10240,  2560, "qwen_shared_gate_up_128" },
        { 128,  2560, 10240, "qwen_shared_down_128" },
    };
    const size_t n_shapes = sizeof(shapes) / sizeof(shapes[0]);
    size_t ran = 0;
    for (size_t i = 0; i < n_shapes; i++) {
        if (shapes[i].m > max_m) continue;
        if (!run_case(&shapes[i], fma, coop)) goto cleanup;
        ran++;
    }
    if (!ran) {
        fprintf(stderr, "qwen-wmma: no shape selected for max M=%u\n", max_m);
        goto cleanup;
    }
    ds4_vk_pipeline_dump_regs();
    printf("WMMA_RESULT PASS shapes=%zu max_m=%u reps=%u\n",
           ran, max_m, REPS);
    rc = 0;

cleanup:
    ds4_vk_spans_release();
    ds4_vk_shutdown();
    return rc;
}
