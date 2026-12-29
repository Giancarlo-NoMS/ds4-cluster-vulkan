/* test_qwen_int8_wmma.c — isolated Q8_0 integer cooperative-matrix probe.
 *
 * This is deliberately separate from the Qwen executor.  It compares the
 * current production Q8_0/F32 kernel with the rejected FP16-WMMA route (a
 * reference only) and a new quantization-preserving path:
 *
 *   Q8 activation + Q8_0 weight
 *       -> INT8 WMMA, two K=16 operations per Q8 block
 *       -> INT32 per-block partials
 *       -> FP32 block-scale epilogue
 *
 * The weight is repacked once into a small signed-int8 [K][N] matrix.  No
 * FP16 weight materialization is used by the candidate.  The test uses
 * persistent Vulkan allocations, known Q8 blocks, exact integer partial
 * checks, and five interleaved repetitions for each reported component.
 */

#include <errno.h>
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ds4_gpu.h"
#include "vulkan/vk_mem.h"
#include "vulkan/vk_pipeline.h"
#include "vulkan/vk_setup.h"

#include "vulkan/shaders/spv/vk_qwen_int8_wmma.spv.h"
#include "vulkan/shaders/spv/vk_qwen_int8_wmma_epilogue.spv.h"
#include "vulkan/shaders/spv/vk_qwen_int8_wmma_fused.spv.h"
#include "vulkan/shaders/spv/vk_qwen_int8_wmma_fused_q8.spv.h"
#include "vulkan/shaders/spv/vk_qwen_int8_wmma_fused_q8_compat.spv.h"

enum { TILE = 16, Q8_BLOCK = 32, REPS = 5 };

typedef struct {
    uint16_t d;
    int8_t qs[Q8_BLOCK];
} q8_block;

_Static_assert(sizeof(q8_block) == 34, "Q8_0 block ABI");

typedef struct {
    uint32_t m, n, k;
    const char *name;
} int8_shape;

typedef struct {
    double min_ms, p50_ms, max_ms, mean_ms, sd_ms;
} timing;

typedef struct {
    double max_abs, max_rel, rms;
    uint64_t count;
    int ok;
} error_stats;

typedef struct {
    uint64_t a, b, partial;
    uint32_t m, n, k, mp, np, kp, blocks;
} int8_wmma_pc;

typedef struct {
    uint64_t partial, a_scale, b_scale, dst;
    uint32_t m, n, mp, np, blocks;
} int8_epilogue_pc;

typedef struct {
    uint64_t a, b, a_scale, b_scale, dst;
    uint32_t m, n, k, mp, np, kp, blocks;
} int8_fused_pc;

typedef struct {
    uint64_t a, b, b_scale, dst;
    uint32_t m, n, k, mp, np, kp, blocks;
} int8_fused_q8_pc;

_Static_assert(sizeof(int8_wmma_pc) == 56,
               "INT8 WMMA push constants must match std430 layout");
_Static_assert(sizeof(int8_epilogue_pc) == 56,
               "INT8 epilogue push constants must match std430 layout");
_Static_assert(sizeof(int8_fused_pc) == 72,
               "INT8 fused push constants must match std430 layout");
_Static_assert(sizeof(int8_fused_q8_pc) == 64,
               "Q8-native INT8 fused push constants must match std430 layout");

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

static timing summarize(const double *samples) {
    double sorted[REPS];
    double sum = 0.0, ss = 0.0;
    double min_ms = HUGE_VAL, max_ms = 0.0;
    for (int i = 0; i < REPS; i++) {
        sorted[i] = samples[i];
        sum += samples[i];
        if (samples[i] < min_ms) min_ms = samples[i];
        if (samples[i] > max_ms) max_ms = samples[i];
    }
    qsort(sorted, REPS, sizeof(sorted[0]), cmp_double);
    const double mean = sum / (double)REPS;
    for (int i = 0; i < REPS; i++) {
        const double d = samples[i] - mean;
        ss += d * d;
    }
    timing out = {
        .min_ms = min_ms,
        .p50_ms = sorted[REPS / 2],
        .max_ms = max_ms,
        .mean_ms = mean,
        .sd_ms = sqrt(ss / (double)REPS),
    };
    return out;
}

static float f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16u;
    const uint32_t exp = ((uint32_t)h >> 10u) & 0x1fu;
    const uint32_t frac = (uint32_t)h & 0x3ffu;
    uint32_t bits;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            uint32_t mant = frac;
            int e = -14;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1u;
                e--;
            }
            mant &= 0x3ffu;
            bits = sign | (uint32_t)(e + 127) << 23u | mant << 13u;
        }
    } else if (exp == 0x1fu) {
        bits = sign | 0x7f800000u | frac << 13u;
    } else {
        bits = sign | (exp + 112u) << 23u | frac << 13u;
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

/* Scales are genuine binary16 values, varied per block but bounded so the
 * integer partials remain far from INT32 overflow. */
static uint16_t scale_bits(uint32_t row, uint32_t block, uint32_t salt) {
    static const uint16_t values[] = {
        0x2d13u, 0x2f21u, 0x3107u, 0x3295u, 0x34a1u, 0x36c3u,
    };
    return values[(row * 7u + block * 11u + salt) %
                  (sizeof(values) / sizeof(values[0]))];
}

static int weight_q(uint32_t row, uint32_t block, uint32_t lane) {
    const uint32_t v = row * 37u + block * 19u + lane * 13u +
                       (row ^ (block * 3u));
    return (int)(v % 241u) - 120;
}

static int activation_q(uint32_t row, uint32_t block, uint32_t lane) {
    const uint32_t v = row * 23u + block * 29u + lane * 17u +
                       (row * block + 5u);
    return (int)(v % 251u) - 125;
}

static uint32_t round_tile(uint32_t x) {
    return (x + TILE - 1u) / TILE * TILE;
}

static void fill_case(uint8_t *model, int8_t *a, uint16_t *a_scale,
                      int8_t *b, uint16_t *b_scale, float *input,
                      float *expected, float *l1_terms, uint32_t m,
                      uint32_t n, uint32_t k, uint32_t mp, uint32_t np,
                      uint32_t kp) {
    const uint32_t blocks = k / Q8_BLOCK;
    q8_block *w = (q8_block *)model;
    memset(a, 0, (size_t)mp * kp * sizeof(*a));
    memset(b, 0, (size_t)kp * np * sizeof(*b));
    memset(a_scale, 0, (size_t)m * blocks * sizeof(*a_scale));
    memset(b_scale, 0, (size_t)n * blocks * sizeof(*b_scale));
    memset(input, 0, (size_t)m * k * sizeof(*input));
    memset(expected, 0, (size_t)m * n * sizeof(*expected));
    memset(l1_terms, 0, (size_t)m * n * sizeof(*l1_terms));

    for (uint32_t row = 0; row < n; row++) {
        for (uint32_t block = 0; block < blocks; block++) {
            q8_block *wb = &w[(uint64_t)row * blocks + block];
            wb->d = scale_bits(row, block, 3u);
            b_scale[(uint64_t)row * blocks + block] = wb->d;
            for (uint32_t lane = 0; lane < Q8_BLOCK; lane++) {
                const int q = weight_q(row, block, lane);
                wb->qs[lane] = (int8_t)q;
                b[(uint64_t)(block * Q8_BLOCK + lane) * np + row] =
                    (int8_t)q;
            }
        }
    }
    for (uint32_t row = 0; row < m; row++) {
        for (uint32_t block = 0; block < blocks; block++) {
            const uint16_t s = scale_bits(row, block, 17u);
            const float sf = f16_to_f32(s);
            a_scale[(uint64_t)row * blocks + block] = s;
            for (uint32_t lane = 0; lane < Q8_BLOCK; lane++) {
                const int q = activation_q(row, block, lane);
                const uint32_t kk = block * Q8_BLOCK + lane;
                a[(uint64_t)row * kp + kk] = (int8_t)q;
                input[(uint64_t)row * k + kk] = (float)q * sf;
            }
        }
    }

    for (uint32_t row = 0; row < m; row++) {
        for (uint32_t col = 0; col < n; col++) {
            float sum = 0.0f;
            float l1 = 0.0f;
            for (uint32_t block = 0; block < blocks; block++) {
                int32_t dot = 0;
                for (uint32_t lane = 0; lane < Q8_BLOCK; lane++) {
                    dot += activation_q(row, block, lane) *
                           weight_q(col, block, lane);
                }
                const float term = (float)dot *
                    f16_to_f32(a_scale[(uint64_t)row * blocks + block]) *
                    f16_to_f32(b_scale[(uint64_t)col * blocks + block]);
                sum += term;
                l1 += fabsf(term);
            }
            expected[(uint64_t)row * n + col] = sum;
            l1_terms[(uint64_t)row * n + col] = l1;
        }
    }
}

static error_stats compare_values(const float *got, const float *ref,
                                  const float *l1_terms, uint64_t count,
                                  double rel_tol, double round_coeff) {
    double max_abs = 0.0, max_rel = 0.0, sum_sq = 0.0;
    int ok = 1;
    for (uint64_t i = 0; i < count; i++) {
        const double g = got[i], r = ref[i];
        const double ae = isfinite(g) ? fabs(g - r) : HUGE_VAL;
        const double re = ae / fmax(fabs(r), 1.0e-6);
        if (ae > max_abs) max_abs = ae;
        if (re > max_rel) max_rel = re;
        sum_sq += ae * ae;
        const double round_bound = l1_terms
            ? round_coeff * (1.0 + fabs((double)l1_terms[i])) : 0.0;
        if (!isfinite(g) ||
            ae > rel_tol * (1.0 + fabs(r)) + round_bound) ok = 0;
    }
    error_stats out = {
        .max_abs = max_abs,
        .max_rel = max_rel,
        .rms = count ? sqrt(sum_sq / (double)count) : 0.0,
        .count = count,
        .ok = ok,
    };
    return out;
}

static int submit_baseline(ds4_gpu_tensor *out, ds4_gpu_tensor *input,
                           const void *model, uint64_t model_bytes,
                           uint32_t k, uint32_t n, uint32_t m) {
    if (!ds4_gpu_begin_commands()) return 0;
    int ok = ds4_gpu_matmul_q8_0_tensor(out, model, model_bytes, 0, k, n,
                                        input, m) != 0;
    if (!ds4_gpu_end_commands()) ok = 0;
    return ok;
}

static int submit_fp16_full(ds4_gpu_tensor *out, ds4_gpu_tensor *weight_f16,
                            ds4_gpu_tensor *input_f16, ds4_gpu_tensor *input,
                            uint32_t k, uint32_t n, uint32_t m) {
    if (!ds4_gpu_begin_commands()) return 0;
    int ok = ds4_gpu_qwen_f32_to_f16_tensor(input_f16, input, m * k) != 0;
    if (ok) ok = ds4_gpu_qwen_wmma_f16_tensor(
        out, weight_f16, input_f16, k, n, m) != 0;
    if (!ds4_gpu_end_commands()) ok = 0;
    return ok;
}

static int submit_fp16_wmma(ds4_gpu_tensor *out, ds4_gpu_tensor *weight_f16,
                            ds4_gpu_tensor *input_f16, uint32_t k,
                            uint32_t n, uint32_t m) {
    if (!ds4_gpu_begin_commands()) return 0;
    int ok = ds4_gpu_qwen_wmma_f16_tensor(
        out, weight_f16, input_f16, k, n, m) != 0;
    if (!ds4_gpu_end_commands()) ok = 0;
    return ok;
}

static int submit_int8_wmma(VkPipeline wmma, const int8_wmma_pc *pc,
                            uint32_t gx, uint32_t gy) {
    if (!wmma || !pc || !ds4_vk_begin_cb()) return 0;
    int ok = ds4_vk_dispatch(wmma, pc, sizeof(*pc), gx, gy, 1u) != 0;
    if (!ds4_vk_submit_cb(true)) ok = 0;
    return ok;
}

static int submit_int8_epilogue(VkPipeline epi, const int8_epilogue_pc *pc,
                                uint32_t gx) {
    if (!epi || !pc || !ds4_vk_begin_cb()) return 0;
    int ok = ds4_vk_dispatch(epi, pc, sizeof(*pc), gx, 1u, 1u) != 0;
    if (!ds4_vk_submit_cb(true)) ok = 0;
    return ok;
}

static int submit_int8_full(VkPipeline wmma, VkPipeline epi,
                            const int8_wmma_pc *wp,
                            const int8_epilogue_pc *ep,
                            uint32_t gx, uint32_t gy, uint32_t egx) {
    if (!wmma || !epi || !wp || !ep || !ds4_vk_begin_cb()) return 0;
    int ok = ds4_vk_dispatch(wmma, wp, sizeof(*wp), gx, gy, 1u) != 0;
    if (ok) ok = ds4_vk_dispatch(epi, ep, sizeof(*ep), egx, 1u, 1u) != 0;
    if (!ds4_vk_submit_cb(true)) ok = 0;
    return ok;
}

static int submit_int8_fused(VkPipeline fused, const int8_fused_pc *pc,
                             uint32_t gx, uint32_t gy) {
    if (!fused || !pc || !ds4_vk_begin_cb()) return 0;
    int ok = ds4_vk_dispatch(fused, pc, sizeof(*pc), gx, gy, 1u) != 0;
    if (!ds4_vk_submit_cb(true)) ok = 0;
    return ok;
}

static int submit_int8_fused_q8(VkPipeline fused,
                                const int8_fused_q8_pc *pc,
                                uint32_t gx, uint32_t gy) {
    if (!fused || !pc || !ds4_vk_begin_cb()) return 0;
    int ok = ds4_vk_dispatch(fused, pc, sizeof(*pc), gx, gy, 1u) != 0;
    if (!ds4_vk_submit_cb(true)) ok = 0;
    return ok;
}

static int run_case(const int8_shape *shape, VkPipeline wmma,
                    VkPipeline epi, VkPipeline fused, VkPipeline fused_q8,
                    VkPipeline fused_q8_compat) {
    const uint32_t m = shape->m, n = shape->n, k = shape->k;
    if ((k % Q8_BLOCK) != 0u || (m % TILE) != 0u || (n % TILE) != 0u) {
        fprintf(stderr, "qwen-int8-wmma: invalid aligned shape %s\n",
                shape->name);
        return 0;
    }
    const uint32_t mp = round_tile(m), np = round_tile(n), kp = round_tile(k);
    const uint32_t blocks = k / Q8_BLOCK;
    const uint64_t model_bytes = (uint64_t)n * blocks * sizeof(q8_block);
    const uint64_t a_q8_bytes = (uint64_t)m * blocks * sizeof(q8_block);
    const uint64_t a_bytes = (uint64_t)mp * kp * sizeof(int8_t);
    const uint64_t b_bytes = (uint64_t)kp * np * sizeof(int8_t);
    const uint64_t scale_a_bytes = (uint64_t)m * blocks * sizeof(uint16_t);
    const uint64_t scale_b_bytes = (uint64_t)n * blocks * sizeof(uint16_t);
    const uint64_t input_bytes = (uint64_t)m * k * sizeof(float);
    const uint64_t output_bytes = (uint64_t)m * n * sizeof(float);
    const uint64_t partial_bytes = (uint64_t)blocks * mp * np * sizeof(int32_t);
    const uint64_t f16_weight_bytes = (uint64_t)k * n * sizeof(uint16_t);
    const uint64_t f16_input_bytes = (uint64_t)m * k * sizeof(uint16_t);

    void *model = NULL, *a_q8_host = NULL, *a_host = NULL;
    void *a_scale_host = NULL;
    void *b_host = NULL, *b_scale_host = NULL;
    int8_t *a = NULL, *b = NULL;
    uint16_t *a_scale = NULL, *b_scale = NULL;
    float *input = NULL, *expected = NULL;
    float *l1_terms = NULL;
    float *baseline = NULL, *candidate = NULL, *reference = NULL;
    float *fused_out = NULL, *fused_q8_out = NULL;
    float *fused_q8_compat_out = NULL;
    ds4_gpu_tensor *input_t = NULL, *baseline_t = NULL, *candidate_t = NULL;
    ds4_gpu_tensor *reference_t = NULL, *partial_t = NULL;
    ds4_gpu_tensor *fused_t = NULL, *fused_q8_t = NULL;
    ds4_gpu_tensor *fused_q8_compat_t = NULL;
    ds4_gpu_tensor *weight_f16_t = NULL, *input_f16_t = NULL;
    int ok = 0;

    const double prep0 = now_ms();
    if (!ds4_vk_span_alloc(&model, model_bytes, false) ||
        !ds4_vk_span_alloc(&a_q8_host, a_q8_bytes, false) ||
        !ds4_vk_span_alloc(&a_host, a_bytes, false) ||
        !ds4_vk_span_alloc(&a_scale_host, scale_a_bytes, false) ||
        !ds4_vk_span_alloc(&b_host, b_bytes, false) ||
        !ds4_vk_span_alloc(&b_scale_host, scale_b_bytes, false) ||
        !(input = malloc(input_bytes)) || !(expected = malloc(output_bytes)) ||
        !(l1_terms = malloc(output_bytes)) ||
        !(baseline = malloc(output_bytes)) || !(candidate = malloc(output_bytes)) ||
        !(reference = malloc(output_bytes)) || !(fused_out = malloc(output_bytes)) ||
        !(fused_q8_out = malloc(output_bytes)) ||
        !(fused_q8_compat_out = malloc(output_bytes))) {
        fprintf(stderr, "qwen-int8-wmma: %s host allocation failed\n",
                shape->name);
        goto done;
    }
    a = (int8_t *)a_host;
    a_scale = (uint16_t *)a_scale_host;
    b = (int8_t *)b_host;
    b_scale = (uint16_t *)b_scale_host;
    fill_case((uint8_t *)model, a, a_scale, b, b_scale, input, expected,
              l1_terms, m, n, k, mp, np, kp);
    q8_block *a_q8 = (q8_block *)a_q8_host;
    for (uint32_t row = 0; row < m; row++) {
        for (uint32_t block = 0; block < blocks; block++) {
            q8_block *ab = &a_q8[(uint64_t)row * blocks + block];
            ab->d = a_scale[(uint64_t)row * blocks + block];
            memcpy(ab->qs, a + (uint64_t)row * kp + block * Q8_BLOCK,
                   Q8_BLOCK);
        }
    }
    ds4_vk_note_host_write();
    const double prep_ms = now_ms() - prep0;

    input_t = ds4_gpu_tensor_alloc(input_bytes);
    baseline_t = ds4_gpu_tensor_alloc(output_bytes);
    candidate_t = ds4_gpu_tensor_alloc(output_bytes);
    fused_t = ds4_gpu_tensor_alloc(output_bytes);
    fused_q8_t = ds4_gpu_tensor_alloc(output_bytes);
    fused_q8_compat_t = ds4_gpu_tensor_alloc(output_bytes);
    reference_t = ds4_gpu_tensor_alloc(output_bytes);
    partial_t = ds4_gpu_tensor_alloc(partial_bytes);
    weight_f16_t = ds4_gpu_tensor_alloc(f16_weight_bytes);
    input_f16_t = ds4_gpu_tensor_alloc(f16_input_bytes);
    if (!input_t || !baseline_t || !candidate_t || !fused_t || !fused_q8_t ||
        !fused_q8_compat_t ||
        !reference_t ||
        !partial_t || !weight_f16_t || !input_f16_t ||
        !ds4_gpu_tensor_write(input_t, 0, input, input_bytes)) {
        fprintf(stderr, "qwen-int8-wmma: %s tensor allocation/upload failed\n",
                shape->name);
        goto done;
    }

    int8_wmma_pc wp = {
        .a = ds4_vk_addr_of(a), .b = ds4_vk_addr_of(b),
        .partial = ds4_vk_addr_of(ds4_gpu_tensor_contents(partial_t)),
        .m = m, .n = n, .k = k, .mp = mp, .np = np, .kp = kp,
        .blocks = blocks,
    };
    int8_epilogue_pc ep = {
        .partial = wp.partial, .a_scale = ds4_vk_addr_of(a_scale),
        .b_scale = ds4_vk_addr_of(b_scale),
        .dst = ds4_vk_addr_of(ds4_gpu_tensor_contents(candidate_t)),
        .m = m, .n = n, .mp = mp, .np = np, .blocks = blocks,
    };
    int8_fused_pc fp = {
        .a = wp.a, .b = wp.b, .a_scale = ep.a_scale,
        .b_scale = ep.b_scale,
        .dst = ds4_vk_addr_of(ds4_gpu_tensor_contents(fused_t)),
        .m = m, .n = n, .k = k, .mp = mp, .np = np, .kp = kp,
        .blocks = blocks,
    };
    int8_fused_q8_pc fqp = {
        .a = ds4_vk_addr_of(a_q8), .b = wp.b, .b_scale = ep.b_scale,
        .dst = ds4_vk_addr_of(ds4_gpu_tensor_contents(fused_q8_t)),
        .m = m, .n = n, .k = k, .mp = mp, .np = np, .kp = kp,
        .blocks = blocks,
    };
    int8_fused_q8_pc fqcp = fqp;
    fqcp.dst = ds4_vk_addr_of(ds4_gpu_tensor_contents(fused_q8_compat_t));
    if (!wp.a || !wp.b || !wp.partial || !ep.a_scale || !ep.b_scale ||
        !ep.dst || !fp.dst || !fqp.a || !fqp.dst || !fqcp.dst) {
        fprintf(stderr, "qwen-int8-wmma: %s BDA lookup failed\n",
                shape->name);
        goto done;
    }

    /* The old route remains reference-only. Its one-time Q8->F16 transpose
     * is timed separately, then its hot measurement includes F32->F16 input
     * conversion plus the existing FP16 WMMA. */
    const double f16_prep0 = now_ms();
    if (!ds4_gpu_begin_commands() ||
        !ds4_gpu_qwen_q8_0_dequant_f16_tensor(
            weight_f16_t, model, model_bytes, 0, k, n) ||
        !ds4_gpu_end_commands()) {
        fprintf(stderr, "qwen-int8-wmma: %s FP16 reference preparation failed\n",
                shape->name);
        goto done;
    }
    const double f16_weight_prep_ms = now_ms() - f16_prep0;

    if (!submit_baseline(baseline_t, input_t, model, model_bytes, k, n, m) ||
        !submit_fp16_full(reference_t, weight_f16_t, input_f16_t, input_t,
                          k, n, m) ||
        !submit_int8_full(wmma, epi, &wp, &ep, np / TILE, mp / TILE,
                          (m * n + 255u) / 256u) ||
        !submit_int8_fused(fused, &fp, np / TILE, mp / TILE) ||
        !submit_int8_fused_q8(fused_q8, &fqp, np / TILE, mp / TILE) ||
        !submit_int8_fused_q8(fused_q8_compat, &fqcp,
                              np / TILE, mp / TILE)) {
        fprintf(stderr, "qwen-int8-wmma: %s warm-up failed\n", shape->name);
        goto done;
    }

    double baseline_ms[REPS], f16_wmma_ms[REPS], f16_full_ms[REPS];
    double int8_wmma_ms[REPS], int8_epi_ms[REPS], int8_full_ms[REPS];
    double int8_fused_ms[REPS], int8_fused_q8_ms[REPS];
    double int8_fused_q8_compat_ms[REPS];
    for (int rep = 0; rep < REPS; rep++) {
        double t0 = now_ms();
        if (!submit_baseline(baseline_t, input_t, model, model_bytes,
                             k, n, m)) goto timed_fail;
        baseline_ms[rep] = now_ms() - t0;

        t0 = now_ms();
        if (!submit_fp16_wmma(reference_t, weight_f16_t, input_f16_t,
                              k, n, m)) goto timed_fail;
        f16_wmma_ms[rep] = now_ms() - t0;

        t0 = now_ms();
        if (!submit_fp16_full(reference_t, weight_f16_t, input_f16_t,
                              input_t, k, n, m)) goto timed_fail;
        f16_full_ms[rep] = now_ms() - t0;

        t0 = now_ms();
        if (!submit_int8_wmma(wmma, &wp, np / TILE, mp / TILE))
            goto timed_fail;
        int8_wmma_ms[rep] = now_ms() - t0;

        t0 = now_ms();
        if (!submit_int8_epilogue(epi, &ep, (m * n + 255u) / 256u))
            goto timed_fail;
        int8_epi_ms[rep] = now_ms() - t0;

        t0 = now_ms();
        if (!submit_int8_full(wmma, epi, &wp, &ep, np / TILE, mp / TILE,
                              (m * n + 255u) / 256u)) goto timed_fail;
        int8_full_ms[rep] = now_ms() - t0;

        t0 = now_ms();
        if (!submit_int8_fused(fused, &fp, np / TILE, mp / TILE))
            goto timed_fail;
        int8_fused_ms[rep] = now_ms() - t0;

        t0 = now_ms();
        if (!submit_int8_fused_q8(fused_q8, &fqp, np / TILE, mp / TILE))
            goto timed_fail;
        int8_fused_q8_ms[rep] = now_ms() - t0;

        t0 = now_ms();
        if (!submit_int8_fused_q8(fused_q8_compat, &fqcp,
                                  np / TILE, mp / TILE))
            goto timed_fail;
        int8_fused_q8_compat_ms[rep] = now_ms() - t0;
    }

    if (!submit_baseline(baseline_t, input_t, model, model_bytes, k, n, m) ||
        !ds4_gpu_tensor_read(baseline_t, 0, baseline, output_bytes) ||
        !submit_fp16_full(reference_t, weight_f16_t, input_f16_t, input_t,
                          k, n, m) ||
        !ds4_gpu_tensor_read(reference_t, 0, reference, output_bytes) ||
        !submit_int8_full(wmma, epi, &wp, &ep, np / TILE, mp / TILE,
                          (m * n + 255u) / 256u) ||
        !ds4_gpu_tensor_read(candidate_t, 0, candidate, output_bytes) ||
        !submit_int8_fused(fused, &fp, np / TILE, mp / TILE) ||
        !ds4_gpu_tensor_read(fused_t, 0, fused_out, output_bytes) ||
        !submit_int8_fused_q8(fused_q8, &fqp, np / TILE, mp / TILE) ||
        !ds4_gpu_tensor_read(fused_q8_t, 0, fused_q8_out, output_bytes) ||
        !submit_int8_fused_q8(fused_q8_compat, &fqcp,
                              np / TILE, mp / TILE) ||
        !ds4_gpu_tensor_read(fused_q8_compat_t, 0, fused_q8_compat_out,
                             output_bytes)) {
        fprintf(stderr, "qwen-int8-wmma: %s correctness readback failed\n",
                shape->name);
        goto done;
    }

    /* The two WMMA operations per block must reproduce the integer dot
     * exactly. This catches matrix operand layout errors independently of
     * floating-point scale ordering. */
    int partial_ok = 1;
    int32_t *partial_host = malloc(partial_bytes);
    int32_t max_partial_delta = 0;
    if (!partial_host || !ds4_gpu_tensor_read(
            partial_t, 0, partial_host, partial_bytes)) {
        free(partial_host);
        fprintf(stderr, "qwen-int8-wmma: %s partial readback failed\n",
                shape->name);
        goto done;
    }
    for (uint32_t row = 0; row < m; row++) {
        for (uint32_t col = 0; col < n; col++) {
            for (uint32_t block = 0; block < blocks; block++) {
                int32_t ref_dot = 0;
                for (uint32_t lane = 0; lane < Q8_BLOCK; lane++)
                    ref_dot += activation_q(row, block, lane) *
                               weight_q(col, block, lane);
                const int32_t got = partial_host[
                    (uint64_t)block * mp * np + (uint64_t)row * np + col];
                const int32_t delta = got - ref_dot;
                if (delta != 0) partial_ok = 0;
                if (abs(delta) > max_partial_delta)
                    max_partial_delta = abs(delta);
            }
        }
    }
    free(partial_host);

    /* 2e-4 is the pre-existing scale-aware Qwen WMMA gate.  The integer
     * partial gate above is exact; this tolerance only covers FP32
     * multiplication/order in the scale epilogue versus the FMA shader. */
    const uint64_t count = (uint64_t)m * n;
    /* FP32 Q8 production accumulates q*x per element and applies d before
     * subgroup reduction.  The INT8 path reduces an exact INT32 block dot
     * and applies both FP16 scales afterwards.  The two are mathematically
     * identical but can differ by reassociation when the final result nearly
     * cancels.  Bound only that known FP32 roundoff by the L1 sum of the
     * block terms; the raw max_abs/max_rel/RMS remain in the report. */
    const double round_coeff = 16.0 * (double)FLT_EPSILON;
    const error_stats base_err = compare_values(
        baseline, expected, l1_terms, count, 2.0e-4, round_coeff);
    const error_stats int8_err = compare_values(
        candidate, expected, l1_terms, count, 2.0e-4, round_coeff);
    const error_stats parity_err = compare_values(
        candidate, baseline, l1_terms, count, 2.0e-4, round_coeff);
    const error_stats fused_err = compare_values(
        fused_out, expected, l1_terms, count, 2.0e-4, round_coeff);
    const error_stats fused_parity_err = compare_values(
        fused_out, baseline, l1_terms, count, 2.0e-4, round_coeff);
    const error_stats fused_q8_err = compare_values(
        fused_q8_out, expected, l1_terms, count, 2.0e-4, round_coeff);
    const error_stats fused_q8_parity_err = compare_values(
        fused_q8_out, baseline, l1_terms, count, 2.0e-4, round_coeff);
    const error_stats fused_q8_compat_err = compare_values(
        fused_q8_compat_out, expected, l1_terms, count, 2.0e-4, round_coeff);
    const error_stats fused_q8_compat_parity_err = compare_values(
        fused_q8_compat_out, baseline, l1_terms, count, 2.0e-4, round_coeff);
    const error_stats ref_err = compare_values(
        reference, expected, NULL, count, 2.0e-3, 0.0);
    const timing bt = summarize(baseline_ms);
    const timing ft = summarize(f16_full_ms);
    const timing fwt = summarize(f16_wmma_ms);
    const timing iw = summarize(int8_wmma_ms);
    const timing ie = summarize(int8_epi_ms);
    const timing it = summarize(int8_full_ms);
    const timing ifu = summarize(int8_fused_ms);
    const timing ifq = summarize(int8_fused_q8_ms);
    const timing ifqc = summarize(int8_fused_q8_compat_ms);
    const double flops = 2.0 * (double)m * n * k;
    const uint64_t packed_bytes = a_bytes + b_bytes +
                                  scale_a_bytes + scale_b_bytes;
    const uint64_t packed_weight_bytes = b_bytes + scale_b_bytes;
    printf("INT8_WMMA_CASE name=%s M=%u N=%u K=%u blocks=%u padded=%ux%ux%u "
           "q8_weight_bytes=%" PRIu64 " packed_int8_bytes=%" PRIu64
           " partial_bytes=%" PRIu64 " prep_ms=%.3f f16_weight_prep_ms=%.3f\n",
           shape->name, m, n, k, blocks, mp, np, kp, model_bytes,
           packed_bytes, partial_bytes, prep_ms, f16_weight_prep_ms);
    printf("INT8_WMMA_TIMING name=%s "
           "Q8_FMA_ms[min/p50/max/mean/sd]=%.3f/%.3f/%.3f/%.3f/%.3f "
           "FP16_ref_hot_ms[min/p50/max/mean/sd]=%.3f/%.3f/%.3f/%.3f/%.3f "
           "FP16_WMMA_ms[min/p50/max/mean/sd]=%.3f/%.3f/%.3f/%.3f/%.3f "
           "INT8_WMMA_ms[min/p50/max/mean/sd]=%.3f/%.3f/%.3f/%.3f/%.3f "
           "INT8_scale_epi_ms[min/p50/max/mean/sd]=%.3f/%.3f/%.3f/%.3f/%.3f "
           "INT8_full_ms[min/p50/max/mean/sd]=%.3f/%.3f/%.3f/%.3f/%.3f "
           "INT8_fused_ms[min/p50/max/mean/sd]=%.3f/%.3f/%.3f/%.3f/%.3f\n",
           shape->name,
           bt.min_ms, bt.p50_ms, bt.max_ms, bt.mean_ms, bt.sd_ms,
           ft.min_ms, ft.p50_ms, ft.max_ms, ft.mean_ms, ft.sd_ms,
           fwt.min_ms, fwt.p50_ms, fwt.max_ms, fwt.mean_ms, fwt.sd_ms,
           iw.min_ms, iw.p50_ms, iw.max_ms, iw.mean_ms, iw.sd_ms,
           ie.min_ms, ie.p50_ms, ie.max_ms, ie.mean_ms, ie.sd_ms,
           it.min_ms, it.p50_ms, it.max_ms, it.mean_ms, it.sd_ms,
           ifu.min_ms, ifu.p50_ms, ifu.max_ms, ifu.mean_ms, ifu.sd_ms);
    printf("INT8_WMMA_TIMING_Q8_NATIVE name=%s "
           "INT8_fused_q8_ms[min/p50/max/mean/sd]=%.3f/%.3f/%.3f/%.3f/%.3f "
           "weight_repack_bytes=%" PRIu64 "\n",
           shape->name, ifq.min_ms, ifq.p50_ms, ifq.max_ms, ifq.mean_ms,
           ifq.sd_ms, packed_weight_bytes);
    printf("INT8_WMMA_TIMING_Q8_COMPAT name=%s "
           "INT8_fused_q8_compat_ms[min/p50/max/mean/sd]=%.3f/%.3f/%.3f/%.3f/%.3f\n",
           shape->name, ifqc.min_ms, ifqc.p50_ms, ifqc.max_ms, ifqc.mean_ms,
           ifqc.sd_ms);
    printf("INT8_WMMA_PERF name=%s Q8_FMA_GFLOP=%.2f "
           "FP16_ref_hot_GFLOP=%.2f INT8_WMMA_GFLOP=%.2f "
           "INT8_full_GFLOP=%.2f INT8_fused_GFLOP=%.2f "
           "INT8_fused_q8_GFLOP=%.2f "
           "INT8_hot_speedup=%.3fx INT8_full_vs_Q8=%.3fx "
           "INT8_fused_vs_Q8=%.3fx INT8_fused_q8_vs_Q8=%.3fx "
           "INT8_fused_q8_compat_vs_Q8=%.3fx "
           "scale_epi_share=%.1f%%\n",
           shape->name, flops / bt.p50_ms / 1.0e6,
           flops / ft.p50_ms / 1.0e6, flops / iw.p50_ms / 1.0e6,
           flops / it.p50_ms / 1.0e6, flops / ifu.p50_ms / 1.0e6,
           flops / ifq.p50_ms / 1.0e6,
           bt.p50_ms / iw.p50_ms, bt.p50_ms / it.p50_ms,
           bt.p50_ms / ifu.p50_ms, bt.p50_ms / ifq.p50_ms,
           bt.p50_ms / ifqc.p50_ms,
           it.p50_ms > 0.0 ? ie.p50_ms / it.p50_ms * 100.0 : 0.0);
    printf("INT8_WMMA_CORRECT name=%s path=Q8_FMA max_abs=%.9g "
           "max_rel=%.9g rms=%.9g elements=%" PRIu64 " result=%s\n",
           shape->name, base_err.max_abs, base_err.max_rel, base_err.rms,
           base_err.count, base_err.ok ? "PASS" : "FAIL");
    printf("INT8_WMMA_CORRECT name=%s path=INT8_WMMA max_abs=%.9g "
           "max_rel=%.9g rms=%.9g elements=%" PRIu64 " result=%s\n",
           shape->name, int8_err.max_abs, int8_err.max_rel, int8_err.rms,
           int8_err.count, int8_err.ok ? "PASS" : "FAIL");
    printf("INT8_WMMA_CORRECT name=%s path=INT8_VS_Q8 max_abs=%.9g "
           "max_rel=%.9g rms=%.9g elements=%" PRIu64 " result=%s\n",
           shape->name, parity_err.max_abs, parity_err.max_rel,
           parity_err.rms, parity_err.count,
           parity_err.ok ? "PASS" : "FAIL");
    printf("INT8_WMMA_CORRECT name=%s path=INT8_FUSED max_abs=%.9g "
           "max_rel=%.9g rms=%.9g elements=%" PRIu64 " result=%s\n",
           shape->name, fused_err.max_abs, fused_err.max_rel, fused_err.rms,
           fused_err.count, fused_err.ok ? "PASS" : "FAIL");
    printf("INT8_WMMA_CORRECT name=%s path=INT8_FUSED_VS_Q8 max_abs=%.9g "
           "max_rel=%.9g rms=%.9g elements=%" PRIu64 " result=%s\n",
           shape->name, fused_parity_err.max_abs, fused_parity_err.max_rel,
           fused_parity_err.rms, fused_parity_err.count,
           fused_parity_err.ok ? "PASS" : "FAIL");
    printf("INT8_WMMA_CORRECT name=%s path=INT8_FUSED_Q8_NATIVE max_abs=%.9g "
           "max_rel=%.9g rms=%.9g elements=%" PRIu64 " result=%s\n",
           shape->name, fused_q8_err.max_abs, fused_q8_err.max_rel,
           fused_q8_err.rms, fused_q8_err.count,
           fused_q8_err.ok ? "PASS" : "FAIL");
    printf("INT8_WMMA_CORRECT name=%s path=INT8_FUSED_Q8_VS_Q8 max_abs=%.9g "
           "max_rel=%.9g rms=%.9g elements=%" PRIu64 " result=%s\n",
           shape->name, fused_q8_parity_err.max_abs,
           fused_q8_parity_err.max_rel, fused_q8_parity_err.rms,
           fused_q8_parity_err.count,
           fused_q8_parity_err.ok ? "PASS" : "FAIL");
    printf("INT8_WMMA_CORRECT name=%s path=INT8_FUSED_Q8_COMPAT max_abs=%.9g "
           "max_rel=%.9g rms=%.9g elements=%" PRIu64 " result=%s\n",
           shape->name, fused_q8_compat_err.max_abs,
           fused_q8_compat_err.max_rel, fused_q8_compat_err.rms,
           fused_q8_compat_err.count,
           fused_q8_compat_err.ok ? "PASS" : "FAIL");
    printf("INT8_WMMA_CORRECT name=%s path=INT8_FUSED_Q8_COMPAT_VS_Q8 "
           "max_abs=%.9g max_rel=%.9g rms=%.9g elements=%" PRIu64
           " result=%s\n",
           shape->name, fused_q8_compat_parity_err.max_abs,
           fused_q8_compat_parity_err.max_rel,
           fused_q8_compat_parity_err.rms,
           fused_q8_compat_parity_err.count,
           fused_q8_compat_parity_err.ok ? "PASS" : "FAIL");
    printf("INT8_WMMA_CORRECT name=%s path=FP16_REFERENCE_INFO max_abs=%.9g "
           "max_rel=%.9g rms=%.9g elements=%" PRIu64 " result=%s\n",
           shape->name, ref_err.max_abs, ref_err.max_rel, ref_err.rms,
           ref_err.count, ref_err.ok ? "INFO_WITHIN_GATE" : "REFERENCE_ONLY");
    printf("INT8_WMMA_PARTIAL name=%s exact=%s max_abs_delta=%d blocks=%u\n",
           shape->name, partial_ok ? "PASS" : "FAIL", max_partial_delta,
           blocks);

    if (!int8_err.ok || !parity_err.ok || !fused_err.ok ||
        !fused_parity_err.ok || !fused_q8_err.ok ||
        !fused_q8_parity_err.ok || !fused_q8_compat_err.ok ||
        !fused_q8_compat_parity_err.ok || !partial_ok) {
        fprintf(stderr, "qwen-int8-wmma: %s correctness gate failed\n",
                shape->name);
        goto done;
    }
    ok = 1;
    goto done;

timed_fail:
    fprintf(stderr, "qwen-int8-wmma: %s timed dispatch failed\n",
            shape->name);
done:
    ds4_gpu_tensor_free(input_t);
    ds4_gpu_tensor_free(baseline_t);
    ds4_gpu_tensor_free(candidate_t);
    ds4_gpu_tensor_free(fused_t);
    ds4_gpu_tensor_free(fused_q8_t);
    ds4_gpu_tensor_free(fused_q8_compat_t);
    ds4_gpu_tensor_free(reference_t);
    ds4_gpu_tensor_free(partial_t);
    ds4_gpu_tensor_free(weight_f16_t);
    ds4_gpu_tensor_free(input_f16_t);
    if (model) ds4_vk_span_release(model);
    if (a_q8_host) ds4_vk_span_release(a_q8_host);
    if (a_host) ds4_vk_span_release(a_host);
    if (a_scale_host) ds4_vk_span_release(a_scale_host);
    if (b_host) ds4_vk_span_release(b_host);
    if (b_scale_host) ds4_vk_span_release(b_scale_host);
    free(input);
    free(expected);
    free(l1_terms);
    free(baseline);
    free(candidate);
    free(reference);
    free(fused_out);
    free(fused_q8_out);
    return ok;
}

static uint32_t max_m_from_env(void) {
    const char *e = getenv("DS4_QWEN_INT8_WMMA_MAX_M");
    if (!e || !e[0]) return 256u;
    errno = 0;
    char *end = NULL;
    const unsigned long v = strtoul(e, &end, 10);
    if (errno || end == e || *end != '\0' || v == 0u || v > 4096u) {
        fprintf(stderr, "qwen-int8-wmma: invalid max M '%s'\n", e);
        return 0u;
    }
    return (uint32_t)v;
}

int main(void) {
    const uint32_t max_m = max_m_from_env();
    if (!max_m) return 2;
    if (!getenv("DS4_VK_NO_PIPELINE_WARMUP"))
        setenv("DS4_VK_NO_PIPELINE_WARMUP", "1", 0);
    if (!ds4_gpu_init()) {
        fprintf(stderr, "qwen-int8-wmma: Vulkan init failed\n");
        return 1;
    }
    if (!g_vk.has_coopmat) {
        fprintf(stderr, "qwen-int8-wmma: cooperative matrix unavailable\n");
        ds4_gpu_cleanup();
        return 1;
    }
    VkPipeline wmma = ds4_vk_pipeline_get_named(
        vk_qwen_int8_wmma_spv, vk_qwen_int8_wmma_spv_len, NULL,
        "qwen_int8_wmma");
    VkPipeline epi = ds4_vk_pipeline_get_named(
        vk_qwen_int8_wmma_epilogue_spv, vk_qwen_int8_wmma_epilogue_spv_len,
        NULL, "qwen_int8_wmma_epilogue");
    VkPipeline fused = ds4_vk_pipeline_get_named(
        vk_qwen_int8_wmma_fused_spv, vk_qwen_int8_wmma_fused_spv_len, NULL,
        "qwen_int8_wmma_fused");
    VkPipeline fused_q8 = ds4_vk_pipeline_get_named(
        vk_qwen_int8_wmma_fused_q8_spv, vk_qwen_int8_wmma_fused_q8_spv_len,
        NULL, "qwen_int8_wmma_fused_q8");
    VkPipeline fused_q8_compat = ds4_vk_pipeline_get_named(
        vk_qwen_int8_wmma_fused_q8_compat_spv,
        vk_qwen_int8_wmma_fused_q8_compat_spv_len,
        NULL, "qwen_int8_wmma_fused_q8_compat");
    if (!wmma || !epi || !fused || !fused_q8 || !fused_q8_compat) {
        fprintf(stderr, "qwen-int8-wmma: pipeline creation failed\n");
        ds4_gpu_cleanup();
        return 1;
    }

    static const int8_shape shapes[] = {
        { 16, 2560,   640, "qwen_shared_down_m16" },
        { 32, 2560,   640, "qwen_shared_down_m32" },
        { 64, 2560,   640, "qwen_shared_down_m64" },
        {128, 2560,   640, "qwen_shared_down_m128"},
        {256, 2560,   640, "qwen_shared_down_m256"},
        {128,  320, 10240, "qwen_hc_down_m128"},
        {128,10240,   320, "qwen_hc_up_m128"},
    };
    size_t ran = 0;
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++) {
        if (shapes[i].m > max_m) continue;
        if (!run_case(&shapes[i], wmma, epi, fused, fused_q8,
                      fused_q8_compat)) {
            ds4_gpu_cleanup();
            return 1;
        }
        ran++;
    }
    ds4_vk_pipeline_dump_regs();
    printf("INT8_WMMA_RESULT PASS shapes=%zu max_m=%u reps=%u\n",
           ran, max_m, REPS);
    ds4_gpu_cleanup();
    return ran ? 0 : 1;
}
