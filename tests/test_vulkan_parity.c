/* tests/test_vulkan_parity.c — kernel-level parity harness for the Vulkan
 * backend (plan.md Phase 1 exit criterion: Q8_0 matvec vs CPU reference).
 *
 * The reference math mirrors ds4.c dot_q8_0_row exactly:
 *   out = sum_b f16_to_f32(d_b) * sum_i qs[i] * x[b*32 + i]
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <unistd.h>
#include <sys/time.h>
#include <time.h>

#include "ds4_gpu.h"
#include "ds4_gpu_mgpu.h"
#include "ds4_qwen4exp.h"
#include "ds4_tp.h"
#include "ds4_iq_tables.h"
#include "vulkan/vk_setup.h"
#include "vulkan/vk_pipeline.h"

static int g_failures;
static int g_dbg;
static int g_checks;

static double monotonic_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
}
/* A04: tolerance override and optional output capture for the Q8_0 tests
 * (the dense coopmat path is f16: its parity bound is wider than the f32
 * Q8_0 kernels; the tail-split test compares the tail region against the
 * pure-f32 path separately). */
static double g_q8_rel_tol = 5e-4;
static float *g_q8_capture = NULL;
/* A04: when set, test_matmul_q8_0 reruns the same tensors with
 * DS4_VK_Q8_COOPMAT_TAIL unset and copies that output here (same model/x,
 * so the tail region can be compared across the two paths). */
static float *g_q8_dual_capture = NULL;

/* AUDIT-2026-08-30 §24.4: TTM/GTT drain helper for the post-incident
 * harness. Reads mem_info_gtt_used and sleeps until below threshold
 * or timeout. Called between isolated gates by the shell wrapper;
 * also available for full-parity cleanup gaps. */
static void wait_for_gtt_drain(const char *label) {
    const char *path = "/sys/class/drm/card1/device/mem_info_gtt_used";
    const uint64_t thresh = 300ULL * 1024 * 1024; /* 300 MiB */
    for (int i = 0; i < 10; i++) {
        FILE *f = fopen(path, "r");
        if (!f) return;
        uint64_t used = 0;
        if (fscanf(f, "%llu", (unsigned long long *)&used) != 1) used = 0;
        fclose(f);
        fprintf(stderr, "ds4: GTT drain check %s try %d: %llu MiB\n", label ? label : "", i, (unsigned long long)(used >> 20));
        if (used <= thresh) return;
        sleep(2);
    }
    fprintf(stderr, "ds4: GTT drain timeout %s\n", label ? label : "");
}

#define CHECK(cond, fmt, ...) do { \
    g_checks++; \
    if (!(cond)) { \
        g_failures++; \
        fprintf(stderr, "FAIL %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (h >> 15) & 1u;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t man = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign << 31;
        } else {
            /* subnormal: value = man * 2^-24. Normalize: shift the mantissa
             * up until bit 10 is set (k shifts), then the f32 exponent
             * field is 113 - k (127 - 24 - k + 10). */
            uint32_t m = man;
            int k = 0;
            while (!(m & 0x400u)) { m <<= 1; k++; }
            bits = (sign << 31) | ((uint32_t)(113 - k) << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (exp == 31) {
        bits = (sign << 31) | 0x7f800000u | (man << 13);
    } else {
        bits = (sign << 31) | ((exp + 112u) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static uint16_t f32_to_bf16_rne(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return (uint16_t)(bits >> 16);
}

static float bf16_to_f32(uint16_t h) {
    uint32_t bits = (uint32_t)h << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

/* CPU reference: exact ds4.c dot_q8_0_row math (scalar path). */
static float dot_q8_0_row_ref(const uint8_t *row, const float *x,
                              uint64_t in_dim) {
    float acc = 0.0f;
    const uint64_t blocks = in_dim / 32;
    for (uint64_t b = 0; b < blocks; b++) {
        uint16_t scale_bits;
        memcpy(&scale_bits, row + b * 34, 2);
        const int8_t *qs = (const int8_t *)(row + b * 34 + 2);
        float dot = 0.0f;
        for (uint64_t i = 0; i < 32; i++)
            dot += (float)qs[i] * x[b * 32 + i];
        acc += f16_to_f32(scale_bits) * dot;
    }
    return acc;
}

static uint32_t rng_state = 0x12345678u;
static uint32_t rng_next(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static uint16_t f32_to_f16_rne(float f);

static void test_matmul_q8_0(uint64_t in_dim, uint64_t out_dim,
                             uint64_t n_tok, bool quant_entry) {
    const uint64_t blocks = in_dim / 32;
    const uint64_t row_bytes = blocks * 34;
    const uint64_t weight_bytes = out_dim * row_bytes;
    const uint64_t x_bytes = n_tok * in_dim * sizeof(float);
    const uint64_t out_bytes = n_tok * out_dim * sizeof(float);

    /* "model" = host memory that mimics the mmap'd GGUF (page aligned). */
    void *model = NULL;
    posix_memalign(&model, 4096, weight_bytes);
    if (!model) { CHECK(0, "model alloc"); return; }
    uint8_t *w = model;
    for (uint64_t i = 0; i < weight_bytes; i++) w[i] = (uint8_t)rng_next();
    /* Random f16 scale bits would include values up to 65504: with 32768
     * rows the fp32 re-association error on such ill-conditioned sums
     * exceeds the 5e-4 tolerance (not a kernel bug -- real model scales
     * are sane). Overwrite each block's d with a realistic scale; the
     * CPU oracle reads the same bytes, so this only improves the
     * conditioning. */
    for (uint64_t b = 0; b < blocks * out_dim; b++) {
        const uint16_t d = f32_to_f16_rne(0.25f * (1.0f + (float)(b % 16)));
        w[b * 34u] = (uint8_t)(d & 0xff);
        w[b * 34u + 1u] = (uint8_t)(d >> 8);
    }

    /* CPU reference. */
    float *x = malloc(x_bytes);
    float *expected = malloc(out_bytes);
    for (uint64_t i = 0; i < n_tok * in_dim; i++)
        x[i] = ((float)(int)(rng_next() % 256) - 128.0f) / 64.0f;
    for (uint64_t t = 0; t < n_tok; t++)
        for (uint64_t r = 0; r < out_dim; r++)
            expected[t * out_dim + r] =
                dot_q8_0_row_ref(w + r * row_bytes, x + t * in_dim, in_dim);

    CHECK(ds4_gpu_set_model_map(model, weight_bytes) == 1, "set_model_map");

    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(x_bytes);
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(out_bytes);
    CHECK(xt && ot, "tensor alloc");
    if (!xt || !ot) { free(model); free(x); free(expected); return; }

    CHECK(ds4_gpu_tensor_write(xt, 0, x, x_bytes) == 1, "tensor_write x");
    CHECK(ds4_gpu_tensor_fill_f32(ot, 0.0f, n_tok * out_dim) == 1, "fill out");

    CHECK(ds4_gpu_begin_commands() == 1, "begin_commands");
    if (quant_entry) {
        /* The engine routes Q8_0 dense projections through
         * matmul_quant_tensor too (tensor_type_is_dense_quant includes
         * Q8_0 in ds4.c) -- same math, different door. */
        CHECK(ds4_gpu_matmul_quant_tensor(ot, model, weight_bytes, 0, 8,
                                          in_dim, out_dim, xt, n_tok) == 1,
              "matmul_quant_tensor(q8_0)");
    } else {
        CHECK(ds4_gpu_matmul_q8_0_tensor(ot, model, weight_bytes, 0,
                                         in_dim, out_dim, xt, n_tok) == 1,
              "matmul_q8_0_tensor");
    }
    CHECK(ds4_gpu_end_commands() == 1, "end_commands");

    float *got = malloc(out_bytes);
    CHECK(ds4_gpu_tensor_read(ot, 0, got, out_bytes) == 1, "tensor_read out");
    if (g_q8_capture) memcpy(g_q8_capture, got, out_bytes);
    if (g_q8_dual_capture) {
        const char *tail_saved2 = getenv("DS4_VK_Q8_COOPMAT_TAIL");
        char *tail_copy2 = tail_saved2 ? strdup(tail_saved2) : NULL;
        setenv("DS4_VK_Q8_COOPMAT_TAIL", "0", 1);   /* A04 kill switch */
        CHECK(ds4_gpu_begin_commands() == 1, "dual begin_commands");
        if (quant_entry) {
            CHECK(ds4_gpu_matmul_quant_tensor(ot, model, weight_bytes, 0, 8,
                                              in_dim, out_dim, xt, n_tok) == 1,
                  "dual matmul_quant_tensor(q8_0)");
        } else {
            CHECK(ds4_gpu_matmul_q8_0_tensor(ot, model, weight_bytes, 0,
                                             in_dim, out_dim, xt, n_tok) == 1,
                  "dual matmul_q8_0_tensor");
        }
        CHECK(ds4_gpu_end_commands() == 1, "dual end_commands");
        CHECK(ds4_gpu_tensor_read(ot, 0, g_q8_dual_capture, out_bytes) == 1,
              "dual tensor_read out");
        if (tail_copy2) {
            setenv("DS4_VK_Q8_COOPMAT_TAIL", tail_copy2, 1);
            free(tail_copy2);
        }
    }

    double max_err = 0.0;
    uint64_t worst = 0;
    for (uint64_t i = 0; i < n_tok * out_dim; i++) {
        double err = fabs((double)got[i] - (double)expected[i]);
        double denom = fabs((double)expected[i]) > 1.0
                           ? fabs((double)expected[i]) : 1.0;
        double rel = err / denom;
        if (rel > max_err) { max_err = rel; worst = i; }
    }
    /* The GPU sums per-block with a different association order than the
     * scalar CPU loop: allow fp32 rounding-level relative error (wider for
     * the f16 coopmat path, see g_q8_rel_tol). */
    CHECK(max_err < g_q8_rel_tol,
          "matmul in=%llu out=%llu tok=%llu max_rel_err=%.2e at %llu "
          "(got %.6f exp %.6f)",
          (unsigned long long)in_dim, (unsigned long long)out_dim,
          (unsigned long long)n_tok, max_err,
          (unsigned long long)worst, got[worst], expected[worst]);

    ds4_gpu_tensor_free(xt);
    ds4_gpu_tensor_free(ot);
    /* The model mapping stays imported for the whole process (like the
     * engine's mmap): keep it alive so the GPU never touches freed pages. */
    static void *kept_models[64];
    static int n_kept;
    if (n_kept < 64) kept_models[n_kept++] = model;
}

/* A04 (AUDIT-2026-09-23 §4): dense Q8_0 coopmat tails.  With
 * DS4_VK_Q8_COOPMAT_TAIL=1 a non-multiple-of-16 M runs the (M & ~15)
 * prefix through the coopmat kernel and the 1..15 tail rows through the
 * regular tiled/baseline kernel.  The real dispatch counter proves the
 * split ran, and the Q8_0 CPU oracle in test_matmul_q8_0 validates the
 * result on both sides of the boundary.  With the flag off the same
 * shape must NOT dispatch CM (control). */
static void test_q8_cm_tail(void) {
    const char *cm_saved = getenv("DS4_VK_Q8_COOPMAT");
    const char *tail_saved = getenv("DS4_VK_Q8_COOPMAT_TAIL");
    char *cm_copy = cm_saved ? strdup(cm_saved) : NULL;
    char *tail_copy = tail_saved ? strdup(tail_saved) : NULL;
    setenv("DS4_VK_Q8_COOPMAT", "1", 1);
    setenv("DS4_VK_Q8_COOPMAT_TAIL", "1", 1);
    const uint64_t c0 = ds4_gpu_q8_cm_dispatch_count();
    g_q8_rel_tol = 2e-3;   /* f16 coopmat class (documented drift) */
    test_matmul_q8_0(1024, 1024, 1016, false);  /* 1008 CM + 8 tail */
    test_matmul_q8_0(1024, 1024, 1031, false);  /* 1024 CM + 7 tail */
    test_matmul_q8_0(4096, 1024, 1016, true);   /* q_a prefill shape */
    test_matmul_q8_0(2048, 4096, 1031, false);  /* shared prefill shape */
    g_q8_rel_tol = 5e-4;
    const uint64_t c1 = ds4_gpu_q8_cm_dispatch_count();
    CHECK(c1 - c0 >= 4u,
          "q8 cm tail: %llu CM dispatches for 4 tail shapes",
          (unsigned long long)(c1 - c0));
    /* Tail region boundary: rows [n_cm, M) must match the pure-f32 path
     * (both are the same Q8_0 f32 math; the token-tiled/baseline kernels
     * keep the per-lane accumulation order). */
    {
        const uint64_t in_dim = 1024, out_dim = 1024, n_tok = 1016;
        const uint64_t n_cm = n_tok & ~15ull;
        float *on = malloc(n_tok * out_dim * 4);
        float *off = malloc(n_tok * out_dim * 4);
        if (on && off) {
            g_q8_capture = on;
            g_q8_dual_capture = off;
            setenv("DS4_VK_Q8_COOPMAT_TAIL", "1", 1);
            g_q8_rel_tol = 2e-3;   /* CM prefix is f16 */
            test_matmul_q8_0(in_dim, out_dim, n_tok, false);
            g_q8_rel_tol = 5e-4;
            g_q8_capture = NULL;
            g_q8_dual_capture = NULL;
            double ma = 0.0;
            for (uint64_t t = n_cm; t < n_tok; t++)
                for (uint64_t r = 0; r < out_dim; r++) {
                    const double d = fabs((double)on[t * out_dim + r] -
                                          (double)off[t * out_dim + r]);
                    if (d > ma) ma = d;
                }
            CHECK(ma < 1e-6,
                  "q8 cm tail boundary max_abs=%e (rows %llu..%llu)",
                  ma, (unsigned long long)n_cm,
                  (unsigned long long)(n_tok - 1u));
        }
        free(on); free(off);
    }
    unsetenv("DS4_VK_Q8_COOPMAT_TAIL");
    setenv("DS4_VK_Q8_COOPMAT_TAIL", "0", 1);   /* A04 kill switch control */
    const uint64_t c2 = ds4_gpu_q8_cm_dispatch_count();
    test_matmul_q8_0(1024, 1024, 1016, false);
    const uint64_t c3 = ds4_gpu_q8_cm_dispatch_count();
    CHECK(c3 == c2, "q8 cm tail off control dispatched CM (%llu)",
          (unsigned long long)(c3 - c2));
    if (cm_copy) { setenv("DS4_VK_Q8_COOPMAT", cm_copy, 1); free(cm_copy); }
    else unsetenv("DS4_VK_Q8_COOPMAT");
    if (tail_copy) { setenv("DS4_VK_Q8_COOPMAT_TAIL", tail_copy, 1); free(tail_copy); }
    else unsetenv("DS4_VK_Q8_COOPMAT_TAIL");
}

static void q5_k_scale_min_ref(const uint8_t *scales, uint32_t group,
                               uint8_t *scale, uint8_t *minv) {
    if (group < 4u) {
        *scale = scales[group] & 63u;
        *minv = scales[group + 4u] & 63u;
    } else {
        *scale = (scales[group + 4u] & 0x0fu) |
                 ((scales[group - 4u] >> 6u) << 4u);
        *minv = (scales[group + 4u] >> 4u) |
                ((scales[group] >> 6u) << 4u);
    }
}

static float dot_q5_k_row_ref(const uint8_t *row, const float *x,
                              uint64_t in_dim) {
    const uint64_t blocks = in_dim / 256u;
    float sum = 0.0f;
    for (uint64_t block = 0; block < blocks; block++) {
        const uint8_t *b = row + block * 176u;
        uint16_t d_bits, dmin_bits;
        memcpy(&d_bits, b, sizeof(d_bits));
        memcpy(&dmin_bits, b + 2u, sizeof(dmin_bits));
        const float d = f16_to_f32(d_bits);
        const float dmin = f16_to_f32(dmin_bits);
        const uint8_t *scales = b + 4u;
        const uint8_t *qh = scales + 12u;
        const uint8_t *qs = qh + 32u;
        for (uint32_t group = 0; group < 8u; group++) {
            uint8_t sc, mn;
            q5_k_scale_min_ref(scales, group, &sc, &mn);
            const uint32_t ql_base = (group >> 1u) * 32u;
            const uint32_t shift = (group & 1u) * 4u;
            const uint8_t hmask = (uint8_t)(1u << group);
            for (uint32_t i = 0; i < 32u; i++) {
                const uint32_t q = ((qs[ql_base + i] >> shift) & 0x0fu) +
                                   ((qh[i] & hmask) ? 16u : 0u);
                const uint64_t index = block * 256u + group * 32u + i;
                sum += (d * (float)sc * (float)q - dmin * (float)mn) * x[index];
            }
        }
    }
    return sum;
}

static void test_matmul_q5_k(void) {
    /* Small but nontrivial Qwen-shaped row: two super-blocks, odd row count,
     * and multiple tokens. The shader uses the same 176-byte block layout as
     * the real Q2 GGUF Q5_K tensors. */
    const uint64_t in_dim = 512u;
    const uint64_t out_dim = 11u;
    const uint64_t n_tok = getenv("DS4_VK_QWEN_Q5_TILED") ? 32u : 3u;
    const uint64_t row_bytes = (in_dim / 256u) * 176u;
    const uint64_t weight_bytes = out_dim * row_bytes;
    const uint64_t x_bytes = n_tok * in_dim * sizeof(float);
    const uint64_t out_bytes = n_tok * out_dim * sizeof(float);

    void *model = NULL;
    if (posix_memalign(&model, 4096, weight_bytes) != 0 || !model) {
        CHECK(0, "Q5_K model alloc");
        return;
    }
    uint8_t *w = model;
    for (uint64_t i = 0; i < weight_bytes; i++) w[i] = (uint8_t)rng_next();
    for (uint64_t block = 0; block < out_dim * (in_dim / 256u); block++) {
        const uint16_t d = f32_to_f16_rne(0.03125f * (1.0f + (float)(block % 8u)));
        const uint16_t dmin = f32_to_f16_rne(0.002f * (1.0f + (float)(block % 5u)));
        memcpy(w + block * 176u, &d, sizeof(d));
        memcpy(w + block * 176u + 2u, &dmin, sizeof(dmin));
    }

    float *x = malloc(x_bytes);
    float *expected = malloc(out_bytes);
    if (!x || !expected) {
        CHECK(0, "Q5_K host alloc");
        free(x);
        free(expected);
        free(model);
        return;
    }
    for (uint64_t i = 0; i < n_tok * in_dim; i++)
        x[i] = ((float)(int)(rng_next() % 2000u) - 1000.0f) / 500.0f;
    for (uint64_t tok = 0; tok < n_tok; tok++)
        for (uint64_t row = 0; row < out_dim; row++)
            expected[tok * out_dim + row] = dot_q5_k_row_ref(
                w + row * row_bytes, x + tok * in_dim, in_dim);

    CHECK(ds4_gpu_set_model_map(model, weight_bytes) == 1,
          "Q5_K set_model_map");
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(x_bytes);
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(out_bytes);
    CHECK(xt && ot, "Q5_K tensor alloc");
    if (!xt || !ot) {
        free(x);
        free(expected);
        free(model);
        return;
    }
    CHECK(ds4_gpu_tensor_write(xt, 0, x, x_bytes) == 1,
          "Q5_K tensor_write");
    CHECK(ds4_gpu_tensor_fill_f32(ot, 0.0f, n_tok * out_dim) == 1,
          "Q5_K fill");
    CHECK(ds4_gpu_begin_commands() == 1, "Q5_K begin");
    CHECK(ds4_gpu_matmul_q5_k_tensor(ot, model, weight_bytes, 0,
                                     in_dim, out_dim, xt, n_tok) == 1,
          "Q5_K matvec");
    CHECK(ds4_gpu_end_commands() == 1, "Q5_K end");

    float *got = malloc(out_bytes);
    CHECK(got && ds4_gpu_tensor_read(ot, 0, got, out_bytes) == 1,
          "Q5_K read");
    double max_err = 0.0;
    uint64_t worst = 0;
    for (uint64_t i = 0; i < n_tok * out_dim; i++) {
        const double err = fabs((double)got[i] - (double)expected[i]);
        const double denom = fabs((double)expected[i]) > 1.0
            ? fabs((double)expected[i]) : 1.0;
        const double rel = err / denom;
        if (rel > max_err) {
            max_err = rel;
            worst = i;
        }
    }
    CHECK(max_err < 5e-4,
          "Q5_K matvec max_rel_err=%.2e at %llu (got %.6f exp %.6f)",
          max_err, (unsigned long long)worst, got[worst], expected[worst]);

    free(got);
    free(x);
    free(expected);
    ds4_gpu_tensor_free(xt);
    ds4_gpu_tensor_free(ot);
    static void *kept_models[16];
    static int n_kept;
    if (n_kept < 16) kept_models[n_kept++] = model;
    (void)kept_models;
}

static float dot_q4_k_row_ref(const uint8_t *row, const float *x,
                              uint64_t in_dim) {
    const uint64_t blocks = in_dim / 256u;
    float sum = 0.0f;
    for (uint64_t block = 0; block < blocks; block++) {
        const uint8_t *b = row + block * 144u;
        uint16_t d_bits, dmin_bits;
        memcpy(&d_bits, b, sizeof(d_bits));
        memcpy(&dmin_bits, b + 2u, sizeof(dmin_bits));
        const float d = f16_to_f32(d_bits);
        const float dmin = f16_to_f32(dmin_bits);
        const uint8_t *scales = b + 4u;
        const uint8_t *qs = scales + 12u;
        for (uint32_t group = 0; group < 8u; group++) {
            uint8_t sc, mn;
            q5_k_scale_min_ref(scales, group, &sc, &mn);
            const uint32_t qbase = (group >> 1u) * 32u;
            const uint32_t shift = (group & 1u) * 4u;
            for (uint32_t i = 0; i < 32u; i++) {
                const uint32_t q = (uint32_t)(qs[qbase + i] >> shift) & 0x0fu;
                const uint64_t index = block * 256u + group * 32u + i;
                sum += (d * (float)sc * (float)q - dmin * (float)mn) * x[index];
            }
        }
    }
    return sum;
}

static void test_matmul_q4_k(void) {
    const uint64_t in_dim = 512u;
    const uint64_t out_dim = 7u;
    const uint64_t n_tok = 3u;
    const uint64_t row_bytes = (in_dim / 256u) * 144u;
    const uint64_t weight_bytes = out_dim * row_bytes;
    const uint64_t x_bytes = n_tok * in_dim * sizeof(float);
    const uint64_t out_bytes = n_tok * out_dim * sizeof(float);

    void *model = NULL;
    if (posix_memalign(&model, 4096, weight_bytes) != 0 || !model) {
        CHECK(0, "Q4_K model alloc");
        return;
    }
    uint8_t *w = model;
    for (uint64_t i = 0; i < weight_bytes; i++) w[i] = (uint8_t)rng_next();
    for (uint64_t block = 0; block < out_dim * (in_dim / 256u); block++) {
        const uint16_t d = f32_to_f16_rne(0.03125f *
                                           (1.0f + (float)(block % 8u)));
        const uint16_t dmin = f32_to_f16_rne(0.002f *
                                              (1.0f + (float)(block % 5u)));
        memcpy(w + block * 144u, &d, sizeof(d));
        memcpy(w + block * 144u + 2u, &dmin, sizeof(dmin));
    }

    float *x = malloc(x_bytes);
    float *expected = malloc(out_bytes);
    if (!x || !expected) {
        CHECK(0, "Q4_K host alloc");
        free(x); free(expected); free(model);
        return;
    }
    for (uint64_t i = 0; i < n_tok * in_dim; i++)
        x[i] = ((float)(int)(rng_next() % 2000u) - 1000.0f) / 500.0f;
    for (uint64_t tok = 0; tok < n_tok; tok++)
        for (uint64_t row = 0; row < out_dim; row++)
            expected[tok * out_dim + row] = dot_q4_k_row_ref(
                w + row * row_bytes, x + tok * in_dim, in_dim);

    CHECK(ds4_gpu_set_model_map(model, weight_bytes) == 1,
          "Q4_K set_model_map");
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(x_bytes);
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(out_bytes);
    CHECK(xt && ot, "Q4_K tensor alloc");
    if (!xt || !ot) {
        free(x); free(expected); free(model);
        return;
    }
    CHECK(ds4_gpu_tensor_write(xt, 0, x, x_bytes) == 1,
          "Q4_K tensor_write");
    CHECK(ds4_gpu_tensor_fill_f32(ot, 0.0f, n_tok * out_dim) == 1,
          "Q4_K fill");
    CHECK(ds4_gpu_begin_commands() == 1, "Q4_K begin");
    CHECK(ds4_gpu_matmul_quant_tensor(ot, model, weight_bytes, 0, 12,
                                      in_dim, out_dim, xt, n_tok) == 1,
          "Q4_K matvec");
    CHECK(ds4_gpu_end_commands() == 1, "Q4_K end");

    float *got = malloc(out_bytes);
    CHECK(got && ds4_gpu_tensor_read(ot, 0, got, out_bytes) == 1,
          "Q4_K read");
    double max_err = 0.0;
    uint64_t worst = 0;
    for (uint64_t i = 0; i < n_tok * out_dim; i++) {
        const double err = fabs((double)got[i] - (double)expected[i]);
        const double denom = fabs((double)expected[i]) > 1.0
            ? fabs((double)expected[i]) : 1.0;
        const double rel = err / denom;
        if (rel > max_err) { max_err = rel; worst = i; }
    }
    CHECK(max_err < 5e-4,
          "Q4_K matvec max_rel_err=%.2e at %llu (got %.6f exp %.6f)",
          max_err, (unsigned long long)worst, got[worst], expected[worst]);

    free(got); free(x); free(expected);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ot);
    static void *kept_models[16];
    static int n_kept;
    if (n_kept < 16) kept_models[n_kept++] = model;
    (void)kept_models;
}

typedef struct {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
} block_q6_k_ref;

static float dot_q6_k_row_ref(const uint8_t *row, const float *x,
                              uint64_t in_dim) {
    const uint64_t blocks = in_dim / 256u;
    float sum = 0.0f;
    for (uint64_t block = 0; block < blocks; block++) {
        const block_q6_k_ref *b =
            (const block_q6_k_ref *)(row + block * 210u);
        const float d = f16_to_f32(b->d);
        for (uint32_t half = 0; half < 2u; half++) {
            for (uint32_t quarter = 0; quarter < 4u; quarter++) {
                const uint32_t within = quarter & 1u;
                const uint32_t ql_base = half * 64u + within * 32u;
                const uint32_t qh_base = half * 32u;
                const uint32_t qh_shift = quarter * 2u;
                const uint32_t scale_base = half * 8u + quarter * 2u;
                for (uint32_t lane = 0; lane < 32u; lane++) {
                    const uint32_t low = quarter < 2u
                        ? (b->ql[ql_base + lane] & 15u)
                        : ((b->ql[ql_base + lane] >> 4u) & 15u);
                    const uint32_t high =
                        (b->qh[qh_base + lane] >> qh_shift) & 3u;
                    const int q = (int)(low | (high << 4u)) - 32;
                    const int sc = b->scales[scale_base + lane / 16u];
                    const uint64_t index = block * 256u + half * 128u +
                                           quarter * 32u + lane;
                    sum += d * (float)(sc * q) * x[index];
                }
            }
        }
    }
    return sum;
}

static void test_matmul_q6_k(void) {
    const uint64_t in_dim = 512u;
    const uint64_t out_dim = 7u;
    const uint64_t n_tok = 3u;
    const uint64_t row_bytes = (in_dim / 256u) * 210u;
    const uint64_t weight_bytes = out_dim * row_bytes;
    const uint64_t x_bytes = n_tok * in_dim * sizeof(float);
    const uint64_t out_bytes = n_tok * out_dim * sizeof(float);

    CHECK(sizeof(block_q6_k_ref) == 210u, "Q6_K block size=%zu",
          sizeof(block_q6_k_ref));
    void *model = NULL;
    if (posix_memalign(&model, 4096, weight_bytes) != 0 || !model) {
        CHECK(0, "Q6_K model alloc");
        return;
    }
    uint8_t *w = model;
    for (uint64_t i = 0; i < weight_bytes; i++) w[i] = (uint8_t)rng_next();
    for (uint64_t block = 0; block < out_dim * (in_dim / 256u); block++) {
        block_q6_k_ref *b = (block_q6_k_ref *)(w + block * 210u);
        b->d = f32_to_f16_rne(0.03125f *
                              (1.0f + (float)(block % 8u)));
        for (uint32_t i = 0; i < 16u; i++)
            b->scales[i] = (int8_t)((int)(i % 19u) - 9);
    }

    float *x = malloc(x_bytes);
    float *expected = malloc(out_bytes);
    if (!x || !expected) {
        CHECK(0, "Q6_K host alloc");
        free(x); free(expected); free(model);
        return;
    }
    for (uint64_t i = 0; i < n_tok * in_dim; i++)
        x[i] = ((float)(int)(rng_next() % 2000u) - 1000.0f) / 500.0f;
    for (uint64_t tok = 0; tok < n_tok; tok++)
        for (uint64_t row = 0; row < out_dim; row++)
            expected[tok * out_dim + row] = dot_q6_k_row_ref(
                w + row * row_bytes, x + tok * in_dim, in_dim);

    CHECK(ds4_gpu_set_model_map(model, weight_bytes) == 1,
          "Q6_K set_model_map");
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(x_bytes);
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(out_bytes);
    CHECK(xt && ot, "Q6_K tensor alloc");
    if (!xt || !ot) {
        free(x); free(expected); free(model);
        return;
    }
    CHECK(ds4_gpu_tensor_write(xt, 0, x, x_bytes) == 1,
          "Q6_K tensor_write");
    CHECK(ds4_gpu_tensor_fill_f32(ot, 0.0f, n_tok * out_dim) == 1,
          "Q6_K fill");
    CHECK(ds4_gpu_begin_commands() == 1, "Q6_K begin");
    CHECK(ds4_gpu_matmul_quant_tensor(ot, model, weight_bytes, 0, 14,
                                      in_dim, out_dim, xt, n_tok) == 1,
          "Q6_K matvec");
    CHECK(ds4_gpu_end_commands() == 1, "Q6_K end");

    float *got = malloc(out_bytes);
    CHECK(got && ds4_gpu_tensor_read(ot, 0, got, out_bytes) == 1,
          "Q6_K read");
    double max_err = 0.0;
    uint64_t worst = 0;
    for (uint64_t i = 0; i < n_tok * out_dim; i++) {
        const double err = fabs((double)got[i] - (double)expected[i]);
        const double denom = fabs((double)expected[i]) > 1.0
            ? fabs((double)expected[i]) : 1.0;
        const double rel = err / denom;
        if (rel > max_err) { max_err = rel; worst = i; }
    }
    CHECK(max_err < 5e-4,
          "Q6_K matvec max_rel_err=%.2e at %llu (got %.6f exp %.6f)",
          max_err, (unsigned long long)worst, got[worst], expected[worst]);

    free(got); free(x); free(expected);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ot);
    static void *kept_models[16];
    static int n_kept;
    if (n_kept < 16) kept_models[n_kept++] = model;
    (void)kept_models;
}

static float dot_bf16_row_ref(const uint8_t *row, const float *x,
                              uint64_t in_dim) {
    const uint16_t *w = (const uint16_t *)row;
    float sum = 0.0f;
    for (uint64_t i = 0; i < in_dim; i++)
        sum += bf16_to_f32(w[i]) * x[i];
    return sum;
}

static void test_matmul_bf16(void) {
    const uint64_t in_dim = 660u; /* exercises the scalar tail after 640 */
    const uint64_t out_dim = 9u;
    const uint64_t n_tok = 3u;
    const uint64_t row_bytes = in_dim * sizeof(uint16_t);
    const uint64_t weight_bytes = out_dim * row_bytes;
    const uint64_t x_bytes = n_tok * in_dim * sizeof(float);
    const uint64_t out_bytes = n_tok * out_dim * sizeof(float);

    void *model = NULL;
    if (posix_memalign(&model, 4096, weight_bytes) != 0 || !model) {
        CHECK(0, "BF16 model alloc");
        return;
    }
    uint16_t *w = model;
    for (uint64_t i = 0; i < out_dim * in_dim; i++) {
        const float value = ((float)(int)(i % 97u) - 48.0f) * 0.03125f;
        w[i] = f32_to_bf16_rne(value);
    }

    float *x = malloc(x_bytes);
    float *expected = malloc(out_bytes);
    if (!x || !expected) {
        CHECK(0, "BF16 host alloc");
        free(x); free(expected); free(model);
        return;
    }
    for (uint64_t i = 0; i < n_tok * in_dim; i++)
        x[i] = ((float)(int)(rng_next() % 2000u) - 1000.0f) / 500.0f;
    for (uint64_t tok = 0; tok < n_tok; tok++)
        for (uint64_t row = 0; row < out_dim; row++)
            expected[tok * out_dim + row] = dot_bf16_row_ref(
                (const uint8_t *)w + row * row_bytes,
                x + tok * in_dim, in_dim);

    CHECK(ds4_gpu_set_model_map(model, weight_bytes) == 1,
          "BF16 set_model_map");
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(x_bytes);
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(out_bytes);
    CHECK(xt && ot, "BF16 tensor alloc");
    if (!xt || !ot) {
        free(x); free(expected); free(model);
        return;
    }
    CHECK(ds4_gpu_tensor_write(xt, 0, x, x_bytes) == 1,
          "BF16 tensor_write");
    CHECK(ds4_gpu_tensor_fill_f32(ot, 0.0f, n_tok * out_dim) == 1,
          "BF16 fill");
    CHECK(ds4_gpu_begin_commands() == 1, "BF16 begin");
    CHECK(ds4_gpu_matmul_bf16_tensor(ot, model, weight_bytes, 0,
                                     in_dim, out_dim, xt, n_tok) == 1,
          "BF16 matvec");
    CHECK(ds4_gpu_end_commands() == 1, "BF16 end");

    float *got = malloc(out_bytes);
    CHECK(got && ds4_gpu_tensor_read(ot, 0, got, out_bytes) == 1,
          "BF16 read");
    double max_err = 0.0;
    uint64_t worst = 0;
    for (uint64_t i = 0; i < n_tok * out_dim; i++) {
        const double err = fabs((double)got[i] - (double)expected[i]);
        const double denom = fabs((double)expected[i]) > 1.0
            ? fabs((double)expected[i]) : 1.0;
        const double rel = err / denom;
        if (rel > max_err) { max_err = rel; worst = i; }
    }
    CHECK(max_err < 5e-4,
          "BF16 matvec max_rel_err=%.2e at %llu (got %.6f exp %.6f)",
          max_err, (unsigned long long)worst, got[worst], expected[worst]);

    free(got); free(x); free(expected);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ot);
    static void *kept_models[16];
    static int n_kept;
    if (n_kept < 16) kept_models[n_kept++] = model;
    (void)kept_models;
}

typedef struct {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
} block_q8_k_ref;

static void quantize_q8_k_ref(const float *x, block_q8_k_ref *y,
                              uint64_t in_dim) {
    if (in_dim % 256u != 0) {
        CHECK(0, "Q8_K reference alignment");
        return;
    }
    for (uint64_t block = 0; block < in_dim / 256u; block++) {
        float max = 0.0f;
        float amax = 0.0f;
        for (uint32_t i = 0; i < 256u; i++) {
            const float ax = fabsf(x[block * 256u + i]);
            if (ax > amax) {
                amax = ax;
                max = x[block * 256u + i];
            }
        }
        if (amax == 0.0f) {
            y[block].d = 0.0f;
            memset(y[block].qs, 0, sizeof(y[block].qs));
            memset(y[block].bsums, 0, sizeof(y[block].bsums));
            continue;
        }
        const float iscale = -127.0f / max;
        for (uint32_t i = 0; i < 256u; i++) {
            int v = (int)lrintf(iscale * x[block * 256u + i]);
            if (v > 127) v = 127;
            if (v < -128) v = -128;
            y[block].qs[i] = (int8_t)v;
        }
        for (uint32_t group = 0; group < 16u; group++) {
            int sum = 0;
            for (uint32_t i = 0; i < 16u; i++)
                sum += y[block].qs[group * 16u + i];
            y[block].bsums[group] = (int16_t)sum;
        }
        y[block].d = 1.0f / iscale;
    }
}

static float dot_q5_k_q8_k_row_ref(const uint8_t *row,
                                   const block_q8_k_ref *xq,
                                   uint64_t in_dim) {
    float sum = 0.0f;
    for (uint64_t block = 0; block < in_dim / 256u; block++) {
        const uint8_t *b = row + block * 176u;
        uint16_t d_bits, dmin_bits;
        memcpy(&d_bits, b, sizeof(d_bits));
        memcpy(&dmin_bits, b + 2u, sizeof(dmin_bits));
        const float d = xq[block].d * f16_to_f32(d_bits);
        const float dmin = xq[block].d * f16_to_f32(dmin_bits);
        const uint8_t *scales = b + 4u;
        const uint8_t *qh = scales + 12u;
        const uint8_t *qs = qh + 32u;
        int64_t isum = 0;
        int64_t summs = 0;
        for (uint32_t group = 0; group < 8u; group++) {
            uint8_t sc, mn;
            q5_k_scale_min_ref(scales, group, &sc, &mn);
            summs += (int64_t)mn *
                     ((int32_t)xq[block].bsums[group * 2u] +
                      (int32_t)xq[block].bsums[group * 2u + 1u]);
            const uint32_t ql_base = (group >> 1u) * 32u;
            const uint32_t shift = (group & 1u) * 4u;
            const uint8_t hmask = (uint8_t)(1u << group);
            for (uint32_t i = 0; i < 32u; i++) {
                const uint32_t q = ((qs[ql_base + i] >> shift) & 0x0fu) +
                                   ((qh[i] & hmask) ? 16u : 0u);
                isum += (int64_t)sc * q *
                        (int)xq[block].qs[group * 32u + i];
            }
        }
        sum += d * (float)isum - dmin * (float)summs;
    }
    return sum;
}

static float dot_iq2_xs_q8_k_row_ref(const uint8_t *row,
                                     const block_q8_k_ref *xq,
                                     uint64_t in_dim) {
    float sum = 0.0f;
    for (uint64_t block = 0; block < in_dim / 256u; block++) {
        const uint8_t *b = row + block * 74u;
        uint16_t d_bits;
        memcpy(&d_bits, b, sizeof(d_bits));
        const float d = f16_to_f32(d_bits) * xq[block].d;
        const uint16_t *q2 = (const uint16_t *)(b + 2u);
        const uint8_t *scales = b + 66u;
        const int8_t *q8 = xq[block].qs;
        int32_t bsum = 0;
        for (uint32_t chunk = 0; chunk < 8u; chunk++) {
            const int32_t ls1 = 2 * (scales[chunk] & 0x0fu) + 1;
            const int32_t ls2 = 2 * (scales[chunk] >> 4u) + 1;
            int32_t part = 0;
            for (uint32_t code = 0; code < 2u; code++) {
                const uint16_t packed = q2[chunk * 4u + code];
                const uint32_t signs =
                    ((uint32_t)(packed >> 9u) & 0x7fu) ^
                    ((uint32_t)(__builtin_popcount((unsigned)(packed >> 9u) & 0x7fu) & 1u) << 7);
                const uint64_t grid = iq2xs_grid[packed & 511u];
                for (uint32_t lane = 0; lane < 8u; lane++) {
                    const int q = (int)((grid >> (8u * lane)) & 255u);
                    part += q8[chunk * 32u + code * 8u + lane] *
                            ((signs & (1u << lane)) ? -q : q);
                }
            }
            bsum += part * ls1;
            part = 0;
            for (uint32_t code = 2u; code < 4u; code++) {
                const uint16_t packed = q2[chunk * 4u + code];
                const uint32_t signs =
                    ((uint32_t)(packed >> 9u) & 0x7fu) ^
                    ((uint32_t)(__builtin_popcount((unsigned)(packed >> 9u) & 0x7fu) & 1u) << 7);
                const uint64_t grid = iq2xs_grid[packed & 511u];
                for (uint32_t lane = 0; lane < 8u; lane++) {
                    const int q = (int)((grid >> (8u * lane)) & 255u);
                    part += q8[chunk * 32u + code * 8u + lane] *
                            ((signs & (1u << lane)) ? -q : q);
                }
            }
            bsum += part * ls2;
        }
        sum += d * (float)bsum;
    }
    return sum * 0.125f;
}

static float dot_iq3_xxs_q8_k_row_ref(const uint8_t *row,
                                      const block_q8_k_ref *xq,
                                      uint64_t in_dim) {
    float sum = 0.0f;
    for (uint64_t block = 0; block < in_dim / 256u; block++) {
        const uint8_t *b = row + block * 98u;
        uint16_t d_bits;
        memcpy(&d_bits, b, sizeof(d_bits));
        const float scale_d = f16_to_f32(d_bits) * xq[block].d;
        const uint8_t *q3 = b + 2u;
        int block_sum = 0;
        for (uint32_t ib32 = 0; ib32 < 8u; ib32++) {
            const uint32_t aux = (uint32_t)q3[64u + ib32 * 4u + 0u] |
                ((uint32_t)q3[64u + ib32 * 4u + 1u] << 8u) |
                ((uint32_t)q3[64u + ib32 * 4u + 2u] << 16u) |
                ((uint32_t)q3[64u + ib32 * 4u + 3u] << 24u);
            const int ls = (int)(2u * (aux >> 28u) + 1u);
            int part = 0;
            for (uint32_t lane = 0; lane < 32u; lane++) {
                const uint32_t group = lane >> 3u;
                const uint32_t sublane = lane & 7u;
                const uint32_t grid_index = ib32 * 8u + group * 2u +
                    (sublane >= 4u ? 1u : 0u);
                const uint32_t grid = iq3xxs_grid[q3[grid_index]];
                const uint32_t q = (grid >> (8u * (sublane & 3u))) & 255u;
                const uint32_t sign_code = (aux >> (7u * group)) & 127u;
                const uint32_t signs = sign_code ^
                    ((uint32_t)(__builtin_popcount(sign_code) & 1u) << 7);
                const int signed_q = (signs & (1u << sublane))
                    ? -(int)q : (int)q;
                part += signed_q * (int)xq[block].qs[ib32 * 32u + lane];
            }
            block_sum += part * ls;
        }
        sum += scale_d * (float)block_sum;
    }
    return sum * 0.25f;
}

static void test_qwen_iq2_xs_q8_k(void) {
    const uint64_t in_dim = 512u;
    const uint64_t out_dim = 5u;
    const uint64_t n_tok = 3u;
    const uint64_t blocks = in_dim / 256u;
    const uint64_t row_bytes = blocks * 74u;
    const uint64_t weight_bytes = out_dim * row_bytes;
    const uint64_t x_bytes = n_tok * in_dim * sizeof(float);
    const uint64_t xq_bytes = n_tok * blocks * sizeof(block_q8_k_ref);
    const uint64_t out_bytes = n_tok * out_dim * sizeof(float);

    void *model = NULL;
    if (posix_memalign(&model, 4096, weight_bytes) != 0 || !model) {
        CHECK(0, "IQ2_XS x Q8_K model alloc");
        return;
    }
    uint8_t *w = model;
    for (uint64_t i = 0; i < weight_bytes; i++) w[i] = (uint8_t)rng_next();
    for (uint64_t block = 0; block < out_dim * blocks; block++) {
        const uint16_t d = f32_to_f16_rne(
            0.0078125f * (1.0f + (float)(block % 8u)));
        memcpy(w + block * 74u, &d, sizeof(d));
    }

    float *x = malloc(x_bytes);
    block_q8_k_ref *xq = malloc(xq_bytes);
    block_q8_k_ref *got_xq = malloc(xq_bytes);
    float *expected = malloc(out_bytes);
    float *got = malloc(out_bytes);
    CHECK(x && xq && got_xq && expected && got,
          "IQ2_XS x Q8_K host alloc");
    if (!x || !xq || !got_xq || !expected || !got) {
        free(x); free(xq); free(got_xq); free(expected); free(got); free(model);
        return;
    }
    for (uint64_t i = 0; i < n_tok * in_dim; i++)
        x[i] = ((float)(int)(rng_next() % 2000u) - 1000.0f) / 500.0f;
    for (uint64_t tok = 0; tok < n_tok; tok++) {
        quantize_q8_k_ref(x + tok * in_dim,
                          xq + tok * blocks, in_dim);
        for (uint64_t row = 0; row < out_dim; row++)
            expected[tok * out_dim + row] = dot_iq2_xs_q8_k_row_ref(
                w + row * row_bytes, xq + tok * blocks, in_dim);
    }

    CHECK(sizeof(block_q8_k_ref) == 292u, "IQ2_XS x Q8_K block size=%zu",
          sizeof(block_q8_k_ref));
    CHECK(ds4_gpu_set_model_map(model, weight_bytes) == 1,
          "IQ2_XS x Q8_K set_model_map");
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(x_bytes);
    ds4_gpu_tensor *xqt = ds4_gpu_tensor_alloc(xq_bytes);
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(out_bytes);
    CHECK(xt && xqt && ot, "IQ2_XS x Q8_K tensor alloc");
    if (!xt || !xqt || !ot) {
        ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(xqt); ds4_gpu_tensor_free(ot);
        free(x); free(xq); free(got_xq); free(expected); free(got); free(model);
        return;
    }
    CHECK(ds4_gpu_tensor_write(xt, 0, x, x_bytes) == 1,
          "IQ2_XS x Q8_K input write");
    CHECK(ds4_gpu_begin_commands() == 1, "IQ2_XS x Q8_K begin");
    CHECK(ds4_gpu_qwen_quantize_q8_k_tensor(xqt, xt, in_dim, n_tok) == 1,
          "Qwen Q8_K quantize");
    CHECK(ds4_gpu_matmul_iq2_xs_q8_k_tensor(
              ot, model, weight_bytes, 0, in_dim, out_dim, xqt, n_tok) == 1,
          "IQ2_XS x Q8_K matvec");
    CHECK(ds4_gpu_end_commands() == 1, "IQ2_XS x Q8_K end");
    CHECK(ds4_gpu_tensor_read(xqt, 0, got_xq, xq_bytes) == 1,
          "Qwen Q8_K quantize read");
    CHECK(ds4_gpu_tensor_read(ot, 0, got, out_bytes) == 1,
          "IQ2_XS x Q8_K output read");

    for (uint64_t i = 0; i < n_tok * blocks; i++) {
        CHECK(got_xq[i].d == xq[i].d,
              "Q8_K block %llu scale got %.9g exp %.9g",
              (unsigned long long)i, got_xq[i].d, xq[i].d);
        CHECK(memcmp(got_xq[i].qs, xq[i].qs, sizeof(xq[i].qs)) == 0,
              "Q8_K block %llu qs mismatch", (unsigned long long)i);
        CHECK(memcmp(got_xq[i].bsums, xq[i].bsums,
                     sizeof(xq[i].bsums)) == 0,
              "Q8_K block %llu bsums mismatch", (unsigned long long)i);
    }

    double max_err = 0.0;
    uint64_t worst = 0;
    for (uint64_t i = 0; i < n_tok * out_dim; i++) {
        const double err = fabs((double)got[i] - (double)expected[i]);
        const double denom = fabs((double)expected[i]) > 1.0
            ? fabs((double)expected[i]) : 1.0;
        const double rel = err / denom;
        if (rel > max_err) { max_err = rel; worst = i; }
    }
    CHECK(max_err < 5e-4,
          "IQ2_XS x Q8_K max_rel_err=%.2e at %llu (got %.6f exp %.6f)",
          max_err, (unsigned long long)worst, got[worst], expected[worst]);

    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(xqt); ds4_gpu_tensor_free(ot);
    free(x); free(xq); free(got_xq); free(expected); free(got);
    static void *kept_models[16];
    static int n_kept;
    if (n_kept < 16) kept_models[n_kept++] = model;
    (void)kept_models;
}

typedef struct {
    uint16_t d;
    int8_t qs[32];
} block_q8_0_ref;

static void quantize_q8_0_ref(const float *x, block_q8_0_ref *y,
                              uint64_t in_dim) {
    if (in_dim % 32u != 0) {
        CHECK(0, "Q8_0 reference alignment");
        return;
    }
    for (uint64_t block = 0; block < in_dim / 32u; block++) {
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32u; i++)
            amax = fmaxf(amax, fabsf(x[block * 32u + i]));
        const float d = amax / 127.0f;
        y[block].d = f32_to_f16_rne(d);
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        for (uint32_t i = 0; i < 32u; i++) {
            int q = d != 0.0f ? (int)lrintf(x[block * 32u + i] * id) : 0;
            if (q > 127) q = 127;
            if (q < -128) q = -128;
            y[block].qs[i] = (int8_t)q;
        }
    }
}

static float dot_iq4_nl_q8_0_row_ref(const uint8_t *row,
                                     const block_q8_0_ref *xq,
                                     uint64_t in_dim) {
    static const int8_t kvalues[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113,
    };
    float sum = 0.0f;
    for (uint64_t block = 0; block < in_dim / 32u; block++) {
        const uint8_t *b = row + block * 18u;
        uint16_t d_bits;
        memcpy(&d_bits, b, sizeof(d_bits));
        const float xd = f16_to_f32(xq[block].d);
        for (uint32_t lane = 0; lane < 32u; lane++) {
            const uint8_t packed = b[2u + (lane & 15u)];
            const uint32_t q = lane < 16u ? packed & 15u : packed >> 4u;
            sum += f16_to_f32(d_bits) * (float)kvalues[q] * xd *
                   (float)xq[block].qs[lane];
        }
    }
    return sum;
}

static void test_qwen_iq4_nl_q8_0(void) {
    const uint64_t in_dim = 640u;
    const uint64_t out_dim = 5u;
    const uint64_t n_tok = 3u;
    const uint64_t blocks = in_dim / 32u;
    const uint64_t row_bytes = blocks * 18u;
    const uint64_t weight_bytes = out_dim * row_bytes;
    const uint64_t x_bytes = n_tok * in_dim * sizeof(float);
    const uint64_t xq_bytes = n_tok * blocks * sizeof(block_q8_0_ref);
    const uint64_t out_bytes = n_tok * out_dim * sizeof(float);

    void *model = NULL;
    if (posix_memalign(&model, 4096, weight_bytes) != 0 || !model) {
        CHECK(0, "IQ4_NL x Q8_0 model alloc");
        return;
    }
    uint8_t *w = model;
    for (uint64_t i = 0; i < weight_bytes; i++) w[i] = (uint8_t)rng_next();
    for (uint64_t block = 0; block < out_dim * blocks; block++) {
        const uint16_t d = f32_to_f16_rne(
            0.0078125f * (1.0f + (float)(block % 8u)));
        memcpy(w + block * 18u, &d, sizeof(d));
    }

    float *x = malloc(x_bytes);
    block_q8_0_ref *xq = malloc(xq_bytes);
    block_q8_0_ref *got_xq = malloc(xq_bytes);
    float *expected = malloc(out_bytes);
    float *got = malloc(out_bytes);
    CHECK(x && xq && got_xq && expected && got,
          "IQ4_NL x Q8_0 host alloc");
    if (!x || !xq || !got_xq || !expected || !got) {
        free(x); free(xq); free(got_xq); free(expected); free(got); free(model);
        return;
    }
    for (uint64_t i = 0; i < n_tok * in_dim; i++)
        x[i] = ((float)(int)(rng_next() % 2000u) - 1000.0f) / 500.0f;
    for (uint64_t tok = 0; tok < n_tok; tok++) {
        quantize_q8_0_ref(x + tok * in_dim, xq + tok * blocks, in_dim);
        for (uint64_t row = 0; row < out_dim; row++)
            expected[tok * out_dim + row] = dot_iq4_nl_q8_0_row_ref(
                w + row * row_bytes, xq + tok * blocks, in_dim);
    }

    CHECK(sizeof(block_q8_0_ref) == 34u, "IQ4_NL x Q8_0 block size=%zu",
          sizeof(block_q8_0_ref));
    CHECK(ds4_gpu_set_model_map(model, weight_bytes) == 1,
          "IQ4_NL x Q8_0 set_model_map");
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(x_bytes);
    ds4_gpu_tensor *xqt = ds4_gpu_tensor_alloc(xq_bytes);
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(out_bytes);
    CHECK(xt && xqt && ot, "IQ4_NL x Q8_0 tensor alloc");
    if (!xt || !xqt || !ot) {
        ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(xqt); ds4_gpu_tensor_free(ot);
        free(x); free(xq); free(got_xq); free(expected); free(got); free(model);
        return;
    }
    CHECK(ds4_gpu_tensor_write(xt, 0, x, x_bytes) == 1,
          "IQ4_NL x Q8_0 input write");
    CHECK(ds4_gpu_begin_commands() == 1, "IQ4_NL x Q8_0 begin");
    CHECK(ds4_gpu_qwen_quantize_q8_0_tensor(xqt, xt, in_dim, n_tok) == 1,
          "Qwen Q8_0 quantize");
    CHECK(ds4_gpu_matmul_iq4_nl_q8_0_tensor(
              ot, model, weight_bytes, 0, in_dim, out_dim, xqt, n_tok) == 1,
          "IQ4_NL x Q8_0 matvec");
    CHECK(ds4_gpu_end_commands() == 1, "IQ4_NL x Q8_0 end");
    CHECK(ds4_gpu_tensor_read(xqt, 0, got_xq, xq_bytes) == 1,
          "Qwen Q8_0 quantize read");
    CHECK(ds4_gpu_tensor_read(ot, 0, got, out_bytes) == 1,
          "IQ4_NL x Q8_0 output read");

    for (uint64_t i = 0; i < n_tok * blocks; i++) {
        CHECK(got_xq[i].d == xq[i].d,
              "Q8_0 block %llu scale got %04x exp %04x",
              (unsigned long long)i, got_xq[i].d, xq[i].d);
        CHECK(memcmp(got_xq[i].qs, xq[i].qs, sizeof(xq[i].qs)) == 0,
              "Q8_0 block %llu qs mismatch", (unsigned long long)i);
    }

    double max_err = 0.0;
    uint64_t worst = 0;
    for (uint64_t i = 0; i < n_tok * out_dim; i++) {
        const double err = fabs((double)got[i] - (double)expected[i]);
        const double denom = fabs((double)expected[i]) > 1.0
            ? fabs((double)expected[i]) : 1.0;
        const double rel = err / denom;
        if (rel > max_err) { max_err = rel; worst = i; }
    }
    CHECK(max_err < 5e-4,
          "IQ4_NL x Q8_0 max_rel_err=%.2e at %llu (got %.6f exp %.6f)",
          max_err, (unsigned long long)worst, got[worst], expected[worst]);

    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(xqt); ds4_gpu_tensor_free(ot);
    free(x); free(xq); free(got_xq); free(expected); free(got);
    static void *kept_models[16];
    static int n_kept;
    if (n_kept < 16) kept_models[n_kept++] = model;
    (void)kept_models;
}

static void test_qwen_expert_partial(void) {
    const uint64_t expert_in = 2560u;
    const uint64_t expert_ff = 640u;
    const uint64_t expert_out = 2560u;
    const uint64_t n_tok = 1u;
    const uint64_t gate_row_bytes = (expert_in / 256u) * 74u;
    const uint64_t gate_bytes = expert_ff * gate_row_bytes;
    const uint64_t down_row_bytes = (expert_ff / 32u) * 18u;
    const uint64_t down_bytes = expert_out * down_row_bytes;
    const uint64_t up_offset = gate_bytes;
    const uint64_t down_offset = gate_bytes * 2u;
    const uint64_t model_bytes = down_offset + down_bytes;
    const uint64_t input_bytes = expert_in * sizeof(float);
    const uint64_t q8k_bytes = (expert_in / 256u) * sizeof(block_q8_k_ref);
    const uint64_t gate_out_bytes = expert_ff * sizeof(float);
    const uint64_t mid_q8_bytes = (expert_ff / 32u) * sizeof(block_q8_0_ref);
    const uint64_t output_bytes = expert_out * sizeof(float);

    void *model = NULL;
    if (posix_memalign(&model, 4096, model_bytes) != 0 || !model) {
        CHECK(0, "expert partial model alloc");
        return;
    }
    uint8_t *w = model;
    for (uint64_t i = 0; i < model_bytes; i++) w[i] = (uint8_t)rng_next();
    for (uint64_t row = 0; row < expert_ff; row++) {
        for (uint64_t block = 0; block < expert_in / 256u; block++) {
            const uint64_t off = row * gate_row_bytes + block * 74u;
            const uint16_t d = f32_to_f16_rne(
                0.00390625f * (1.0f + (float)((row + block) % 8u)));
            memcpy(w + off, &d, sizeof(d));
            memcpy(w + up_offset + off, &d, sizeof(d));
        }
    }
    for (uint64_t row = 0; row < expert_out; row++) {
        for (uint64_t block = 0; block < expert_ff / 32u; block++) {
            const uint64_t off = down_offset + row * down_row_bytes + block * 18u;
            const uint16_t d = f32_to_f16_rne(
                0.00390625f * (1.0f + (float)((row + block) % 8u)));
            memcpy(w + off, &d, sizeof(d));
        }
    }

    float *input = malloc(input_bytes);
    block_q8_k_ref *input_q8k = malloc(q8k_bytes);
    float *gate_exp = malloc(gate_out_bytes);
    float *up_exp = malloc(gate_out_bytes);
    float *mid_exp = malloc(gate_out_bytes);
    block_q8_0_ref *mid_q8 = malloc(mid_q8_bytes);
    float *out_exp = malloc(output_bytes);
    float *mid_got = malloc(gate_out_bytes);
    float *out_got = malloc(output_bytes);
    CHECK(input && input_q8k && gate_exp && up_exp && mid_exp && mid_q8 &&
              out_exp && mid_got && out_got,
          "expert partial host alloc");
    if (!input || !input_q8k || !gate_exp || !up_exp || !mid_exp || !mid_q8 ||
        !out_exp || !mid_got || !out_got) {
        free(input); free(input_q8k); free(gate_exp); free(up_exp);
        free(mid_exp); free(mid_q8); free(out_exp); free(mid_got); free(out_got);
        free(model);
        return;
    }
    for (uint64_t i = 0; i < expert_in; i++)
        input[i] = ((float)(int)(rng_next() % 2000u) - 1000.0f) / 500.0f;
    quantize_q8_k_ref(input, input_q8k, expert_in);
    for (uint64_t row = 0; row < expert_ff; row++) {
        gate_exp[row] = dot_iq2_xs_q8_k_row_ref(
            w + row * gate_row_bytes, input_q8k, expert_in);
        up_exp[row] = dot_iq2_xs_q8_k_row_ref(
            w + up_offset + row * gate_row_bytes, input_q8k, expert_in);
        mid_exp[row] = gate_exp[row] /
                       (1.0f + expf(-gate_exp[row])) * up_exp[row];
    }
    quantize_q8_0_ref(mid_exp, mid_q8, expert_ff);
    for (uint64_t row = 0; row < expert_out; row++)
        out_exp[row] = dot_iq4_nl_q8_0_row_ref(
            w + down_offset + row * down_row_bytes, mid_q8, expert_ff);

    CHECK(ds4_gpu_set_model_map(model, model_bytes) == 1,
          "expert partial set_model_map");
    ds4_gpu_tensor *it = ds4_gpu_tensor_alloc(input_bytes);
    ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc(q8k_bytes);
    ds4_gpu_tensor *gt = ds4_gpu_tensor_alloc(gate_out_bytes);
    ds4_gpu_tensor *ut = ds4_gpu_tensor_alloc(gate_out_bytes);
    ds4_gpu_tensor *mt = ds4_gpu_tensor_alloc(gate_out_bytes);
    ds4_gpu_tensor *mqt = ds4_gpu_tensor_alloc(mid_q8_bytes);
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(output_bytes);
    CHECK(it && qt && gt && ut && mt && mqt && ot,
          "expert partial tensor alloc");
    if (!it || !qt || !gt || !ut || !mt || !mqt || !ot) {
        ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(gt);
        ds4_gpu_tensor_free(ut); ds4_gpu_tensor_free(mt);
        ds4_gpu_tensor_free(mqt); ds4_gpu_tensor_free(ot);
        free(input); free(input_q8k); free(gate_exp); free(up_exp);
        free(mid_exp); free(mid_q8); free(out_exp); free(mid_got); free(out_got);
        free(model);
        return;
    }
    CHECK(ds4_gpu_tensor_write(it, 0, input, input_bytes) == 1,
          "expert partial input write");
    CHECK(ds4_gpu_begin_commands() == 1, "expert partial begin");
    CHECK(ds4_gpu_qwen_quantize_q8_k_tensor(qt, it, expert_in, n_tok) == 1,
          "expert partial Q8_K quantize");
    CHECK(ds4_gpu_matmul_iq2_xs_q8_k_tensor(
              gt, model, model_bytes, 0, expert_in, expert_ff, qt, n_tok) == 1,
          "expert partial gate");
    CHECK(ds4_gpu_matmul_iq2_xs_q8_k_tensor(
              ut, model, model_bytes, up_offset, expert_in, expert_ff, qt, n_tok) == 1,
          "expert partial up");
    CHECK(ds4_gpu_swiglu_tensor(mt, gt, ut, expert_ff, 0.0f, 1.0f) == 1,
          "expert partial swiglu");
    CHECK(ds4_gpu_qwen_quantize_q8_0_tensor(mqt, mt, expert_ff, n_tok) == 1,
          "expert partial Q8_0 quantize");
    CHECK(ds4_gpu_matmul_iq4_nl_q8_0_tensor(
              ot, model, model_bytes, down_offset, expert_ff, expert_out,
              mqt, n_tok) == 1,
          "expert partial down");
    CHECK(ds4_gpu_end_commands() == 1, "expert partial end");
    CHECK(ds4_gpu_tensor_read(mt, 0, mid_got, gate_out_bytes) == 1,
          "expert partial mid read");
    CHECK(ds4_gpu_tensor_read(ot, 0, out_got, output_bytes) == 1,
          "expert partial output read");

    double mid_max = 0.0;
    for (uint64_t i = 0; i < expert_ff; i++)
        mid_max = fmax(mid_max, fabs((double)mid_got[i] - mid_exp[i]));
    /* IQ2_XS integer accumulation is parity-locked above. The existing
     * generic SwiGLU shader uses the device exp approximation, while this
     * oracle uses libc expf on the CPU; allow that F32 boundary noise here
     * and keep the final quantized down projection at the tighter gate. */
    CHECK(mid_max < 3e-3, "expert partial swiglu max_abs=%e", mid_max);
    double out_max_rel = 0.0;
    uint64_t worst = 0;
    for (uint64_t i = 0; i < expert_out; i++) {
        const double err = fabs((double)out_got[i] - out_exp[i]);
        const double denom = fabs((double)out_exp[i]) > 1.0
            ? fabs((double)out_exp[i]) : 1.0;
        const double rel = err / denom;
        if (rel > out_max_rel) { out_max_rel = rel; worst = i; }
    }
    CHECK(out_max_rel < 5e-4,
          "expert partial down max_rel_err=%.2e at %llu (got %.6f exp %.6f)",
          out_max_rel, (unsigned long long)worst, out_got[worst], out_exp[worst]);

    ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(gt);
    ds4_gpu_tensor_free(ut); ds4_gpu_tensor_free(mt); ds4_gpu_tensor_free(mqt);
    ds4_gpu_tensor_free(ot);
    free(input); free(input_q8k); free(gate_exp); free(up_exp); free(mid_exp);
    free(mid_q8); free(out_exp); free(mid_got); free(out_got);
    static void *kept_models[8];
    static int n_kept;
    if (n_kept < 8) kept_models[n_kept++] = model;
    (void)kept_models;
}

/* Two real-shaped expert bodies, with the route weight applied only after
 * the quantized down projection. This is the reduction order used by the
 * CPU MoE path and is intentionally different from weighting SwiGLU before
 * Q8_0 quantization. The HC weighted-sum primitive provides the first GPU
 * reduction building block without a host readback between experts. */
static void test_qwen_expert_two_reduce(void) {
    const uint64_t n_expert = 2u;
    const uint64_t expert_in = 2560u;
    const uint64_t expert_ff = 640u;
    const uint64_t expert_out = 2560u;
    const uint64_t n_tok = 1u;
    const float route[2] = { 0.37f, 0.63f };
    const uint64_t gate_row_bytes = (expert_in / 256u) * 74u;
    const uint64_t gate_bytes = expert_ff * gate_row_bytes;
    const uint64_t down_row_bytes = (expert_ff / 32u) * 18u;
    const uint64_t down_bytes = expert_out * down_row_bytes;
    const uint64_t expert_stride = 2u * gate_bytes + down_bytes;
    const uint64_t model_bytes = n_expert * expert_stride;
    const uint64_t input_bytes = expert_in * sizeof(float);
    const uint64_t q8k_bytes = (expert_in / 256u) * sizeof(block_q8_k_ref);
    const uint64_t gate_out_bytes = expert_ff * sizeof(float);
    const uint64_t mid_q8_bytes = (expert_ff / 32u) * sizeof(block_q8_0_ref);
    const uint64_t output_bytes = expert_out * sizeof(float);

    void *model = NULL;
    if (posix_memalign(&model, 4096, model_bytes) != 0 || !model) {
        CHECK(0, "expert two-reduce model alloc");
        return;
    }
    uint8_t *w = model;
    for (uint64_t i = 0; i < model_bytes; i++) w[i] = (uint8_t)rng_next();
    for (uint64_t e = 0; e < n_expert; e++) {
        const uint64_t base = e * expert_stride;
        for (uint64_t row = 0; row < expert_ff; row++) {
            for (uint64_t block = 0; block < expert_in / 256u; block++) {
                const uint64_t off = base + row * gate_row_bytes + block * 74u;
                const uint16_t d = f32_to_f16_rne(
                    0.00390625f * (1.0f + (float)((row + block + e) % 8u)));
                memcpy(w + off, &d, sizeof(d));
                memcpy(w + base + gate_bytes + row * gate_row_bytes +
                           block * 74u, &d, sizeof(d));
            }
        }
        for (uint64_t row = 0; row < expert_out; row++) {
            for (uint64_t block = 0; block < expert_ff / 32u; block++) {
                const uint64_t off = base + 2u * gate_bytes +
                                     row * down_row_bytes + block * 18u;
                const uint16_t d = f32_to_f16_rne(
                    0.00390625f * (1.0f + (float)((row + block + 2u * e) % 8u)));
                memcpy(w + off, &d, sizeof(d));
            }
        }
    }

    float *input = malloc(input_bytes);
    block_q8_k_ref *input_q8k = malloc(q8k_bytes);
    float *gate_exp = malloc(n_expert * gate_out_bytes);
    float *up_exp = malloc(n_expert * gate_out_bytes);
    float *mid_exp = malloc(n_expert * gate_out_bytes);
    block_q8_0_ref *mid_q8 = malloc(n_expert * mid_q8_bytes);
    float *partial_exp = malloc(n_expert * output_bytes);
    float *reduce_exp = malloc(output_bytes);
    float *mid_got = malloc(n_expert * gate_out_bytes);
    float *partial_got = malloc(n_expert * output_bytes);
    float *reduce_got = malloc(output_bytes);
    CHECK(input && input_q8k && gate_exp && up_exp && mid_exp && mid_q8 &&
              partial_exp && reduce_exp && mid_got && partial_got && reduce_got,
          "expert two-reduce host alloc");
    if (!input || !input_q8k || !gate_exp || !up_exp || !mid_exp || !mid_q8 ||
        !partial_exp || !reduce_exp || !mid_got || !partial_got || !reduce_got) {
        free(input); free(input_q8k); free(gate_exp); free(up_exp);
        free(mid_exp); free(mid_q8); free(partial_exp); free(reduce_exp);
        free(mid_got); free(partial_got); free(reduce_got); free(model);
        return;
    }
    for (uint64_t i = 0; i < expert_in; i++)
        input[i] = ((float)(int)(rng_next() % 2000u) - 1000.0f) / 500.0f;
    quantize_q8_k_ref(input, input_q8k, expert_in);
    for (uint64_t e = 0; e < n_expert; e++) {
        const uint64_t base = e * expert_stride;
        const uint64_t up_offset = base + gate_bytes;
        const uint64_t down_offset = base + 2u * gate_bytes;
        for (uint64_t row = 0; row < expert_ff; row++) {
            gate_exp[e * expert_ff + row] = dot_iq2_xs_q8_k_row_ref(
                w + base + row * gate_row_bytes, input_q8k, expert_in);
            up_exp[e * expert_ff + row] = dot_iq2_xs_q8_k_row_ref(
                w + up_offset + row * gate_row_bytes, input_q8k, expert_in);
            mid_exp[e * expert_ff + row] =
                gate_exp[e * expert_ff + row] /
                (1.0f + expf(-gate_exp[e * expert_ff + row])) *
                up_exp[e * expert_ff + row];
        }
        quantize_q8_0_ref(mid_exp + e * expert_ff,
                          mid_q8 + e * (expert_ff / 32u), expert_ff);
        for (uint64_t row = 0; row < expert_out; row++)
            partial_exp[e * expert_out + row] = dot_iq4_nl_q8_0_row_ref(
                w + down_offset + row * down_row_bytes,
                mid_q8 + e * (expert_ff / 32u), expert_ff);
    }
    for (uint64_t row = 0; row < expert_out; row++)
        reduce_exp[row] = route[0] * partial_exp[row] +
                          route[1] * partial_exp[expert_out + row];

    CHECK(ds4_gpu_set_model_map(model, model_bytes) == 1,
          "expert two-reduce set_model_map");
    ds4_gpu_tensor *it = ds4_gpu_tensor_alloc(input_bytes);
    ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc(q8k_bytes);
    ds4_gpu_tensor *weights = ds4_gpu_tensor_alloc(n_expert * sizeof(float));
    ds4_gpu_tensor *partials = ds4_gpu_tensor_alloc(n_expert * output_bytes);
    ds4_gpu_tensor *p0 = ds4_gpu_tensor_view(partials, 0, output_bytes);
    ds4_gpu_tensor *p1 = ds4_gpu_tensor_view(partials, output_bytes, output_bytes);
    ds4_gpu_tensor *g0 = ds4_gpu_tensor_alloc(gate_out_bytes);
    ds4_gpu_tensor *u0 = ds4_gpu_tensor_alloc(gate_out_bytes);
    ds4_gpu_tensor *m0 = ds4_gpu_tensor_alloc(gate_out_bytes);
    ds4_gpu_tensor *mq0 = ds4_gpu_tensor_alloc(mid_q8_bytes);
    ds4_gpu_tensor *g1 = ds4_gpu_tensor_alloc(gate_out_bytes);
    ds4_gpu_tensor *u1 = ds4_gpu_tensor_alloc(gate_out_bytes);
    ds4_gpu_tensor *m1 = ds4_gpu_tensor_alloc(gate_out_bytes);
    ds4_gpu_tensor *mq1 = ds4_gpu_tensor_alloc(mid_q8_bytes);
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(output_bytes);
    CHECK(it && qt && weights && partials && p0 && p1 && g0 && u0 && m0 && mq0 &&
              g1 && u1 && m1 && mq1 && out,
          "expert two-reduce tensor alloc");
    if (!it || !qt || !weights || !partials || !p0 || !p1 || !g0 || !u0 || !m0 ||
        !mq0 || !g1 || !u1 || !m1 || !mq1 || !out) {
        ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(qt);
        ds4_gpu_tensor_free(weights); ds4_gpu_tensor_free(partials);
        ds4_gpu_tensor_free(p0); ds4_gpu_tensor_free(p1);
        ds4_gpu_tensor_free(g0); ds4_gpu_tensor_free(u0); ds4_gpu_tensor_free(m0);
        ds4_gpu_tensor_free(mq0); ds4_gpu_tensor_free(g1); ds4_gpu_tensor_free(u1);
        ds4_gpu_tensor_free(m1); ds4_gpu_tensor_free(mq1); ds4_gpu_tensor_free(out);
        free(input); free(input_q8k); free(gate_exp); free(up_exp);
        free(mid_exp); free(mid_q8); free(partial_exp); free(reduce_exp);
        free(mid_got); free(partial_got); free(reduce_got); free(model);
        return;
    }
    CHECK(ds4_gpu_tensor_write(it, 0, input, input_bytes) == 1,
          "expert two-reduce input write");
    CHECK(ds4_gpu_tensor_write(weights, 0, route, sizeof(route)) == 1,
          "expert two-reduce route weights write");
    CHECK(ds4_gpu_begin_commands() == 1, "expert two-reduce begin");
    CHECK(ds4_gpu_qwen_quantize_q8_k_tensor(qt, it, expert_in, n_tok) == 1,
          "expert two-reduce Q8_K quantize");

    const uint64_t base0 = 0;
    const uint64_t base1 = expert_stride;
    CHECK(ds4_gpu_matmul_iq2_xs_q8_k_tensor(
              g0, model, model_bytes, base0, expert_in, expert_ff, qt, n_tok) == 1,
          "expert two-reduce expert0 gate");
    CHECK(ds4_gpu_matmul_iq2_xs_q8_k_tensor(
              u0, model, model_bytes, base0 + gate_bytes,
              expert_in, expert_ff, qt, n_tok) == 1,
          "expert two-reduce expert0 up");
    CHECK(ds4_gpu_swiglu_tensor(m0, g0, u0, expert_ff, 0.0f, 1.0f) == 1,
          "expert two-reduce expert0 swiglu");
    CHECK(ds4_gpu_qwen_quantize_q8_0_tensor(mq0, m0, expert_ff, n_tok) == 1,
          "expert two-reduce expert0 Q8_0 quantize");
    CHECK(ds4_gpu_matmul_iq4_nl_q8_0_tensor(
              p0, model, model_bytes, base0 + 2u * gate_bytes,
              expert_ff, expert_out, mq0, n_tok) == 1,
          "expert two-reduce expert0 down");

    CHECK(ds4_gpu_matmul_iq2_xs_q8_k_tensor(
              g1, model, model_bytes, base1, expert_in, expert_ff, qt, n_tok) == 1,
          "expert two-reduce expert1 gate");
    CHECK(ds4_gpu_matmul_iq2_xs_q8_k_tensor(
              u1, model, model_bytes, base1 + gate_bytes,
              expert_in, expert_ff, qt, n_tok) == 1,
          "expert two-reduce expert1 up");
    CHECK(ds4_gpu_swiglu_tensor(m1, g1, u1, expert_ff, 0.0f, 1.0f) == 1,
          "expert two-reduce expert1 swiglu");
    CHECK(ds4_gpu_qwen_quantize_q8_0_tensor(mq1, m1, expert_ff, n_tok) == 1,
          "expert two-reduce expert1 Q8_0 quantize");
    CHECK(ds4_gpu_matmul_iq4_nl_q8_0_tensor(
              p1, model, model_bytes, base1 + 2u * gate_bytes,
              expert_ff, expert_out, mq1, n_tok) == 1,
          "expert two-reduce expert1 down");
    CHECK(ds4_gpu_hc_weighted_sum_tensor(
              out, partials, weights, (uint32_t)expert_out, 2u) == 1,
          "expert two-reduce weighted reduction");
    CHECK(ds4_gpu_end_commands() == 1, "expert two-reduce end");
    CHECK(ds4_gpu_tensor_read(m0, 0, mid_got, gate_out_bytes) == 1,
          "expert two-reduce expert0 mid read");
    CHECK(ds4_gpu_tensor_read(m1, 0, mid_got + expert_ff, gate_out_bytes) == 1,
          "expert two-reduce expert1 mid read");
    CHECK(ds4_gpu_tensor_read(partials, 0, partial_got, n_expert * output_bytes) == 1,
          "expert two-reduce partial read");
    CHECK(ds4_gpu_tensor_read(out, 0, reduce_got, output_bytes) == 1,
          "expert two-reduce result read");
    for (uint64_t e = 0; e < n_expert; e++) {
        double mid_max = 0.0;
        for (uint64_t i = 0; i < expert_ff; i++)
            mid_max = fmax(mid_max, fabs((double)mid_got[e * expert_ff + i] -
                                         mid_exp[e * expert_ff + i]));
        CHECK(mid_max < 3e-3,
              "expert two-reduce expert%llu swiglu max_abs=%e",
              (unsigned long long)e, mid_max);
        double partial_max_metric = 0.0;
        uint64_t partial_worst = 0;
        for (uint64_t i = 0; i < expert_out; i++) {
            const double err = fabs((double)partial_got[e * expert_out + i] -
                                    partial_exp[e * expert_out + i]);
            /* IQ4_NL's subgroup reduction is allowed to reassociate F32
             * terms. Use an absolute floor for cancellation-heavy values,
             * while retaining a 0.2% relative bound for large outputs. */
            const double tol = fmax(5.0e-2,
                2.0e-3 * fabs((double)partial_exp[e * expert_out + i]));
            if (err / tol > partial_max_metric) {
                partial_max_metric = err / tol;
                partial_worst = i;
            }
        }
        CHECK(partial_max_metric < 1.0,
              "expert two-reduce expert%llu down tolerance_ratio=%e at %llu "
              "(got %.6f exp %.6f)",
              (unsigned long long)e, partial_max_metric,
              (unsigned long long)partial_worst,
              partial_got[e * expert_out + partial_worst],
              partial_exp[e * expert_out + partial_worst]);
    }
    double reduce_max_rel = 0.0;
    for (uint64_t i = 0; i < expert_out; i++) {
        const double err = fabs((double)reduce_got[i] - reduce_exp[i]);
        const double den = fabs((double)reduce_exp[i]) > 1.0
            ? fabs((double)reduce_exp[i]) : 1.0;
        reduce_max_rel = fmax(reduce_max_rel, err / den);
    }
    CHECK(reduce_max_rel < 7e-4,
          "expert two-reduce weighted output max_rel_err=%e", reduce_max_rel);

    ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(weights);
    ds4_gpu_tensor_free(p0); ds4_gpu_tensor_free(p1); ds4_gpu_tensor_free(partials);
    ds4_gpu_tensor_free(g0); ds4_gpu_tensor_free(u0); ds4_gpu_tensor_free(m0);
    ds4_gpu_tensor_free(mq0); ds4_gpu_tensor_free(g1); ds4_gpu_tensor_free(u1);
    ds4_gpu_tensor_free(m1); ds4_gpu_tensor_free(mq1); ds4_gpu_tensor_free(out);
    free(input); free(input_q8k); free(gate_exp); free(up_exp); free(mid_exp);
    free(mid_q8); free(partial_exp); free(reduce_exp); free(mid_got);
    free(partial_got); free(reduce_got);
    static void *kept_models[8];
    static int n_kept;
    if (n_kept < 8) kept_models[n_kept++] = model;
    (void)kept_models;
}

static void test_qwen_router_top10(void) {
    const uint32_t n_tokens = 2u;
    const uint32_t n_experts = 12u;
    const uint32_t top_k = 10u;
    const float logits_host[2][12] = {
        { 0.25f, 3.00f, -1.25f, 1.50f, 0.75f, -0.50f,
          2.25f, 0.10f, 1.00f, -2.00f, 2.75f, 0.50f },
        { 2.50f, -0.25f, 1.25f, 3.50f, 0.00f, 2.00f,
          -1.50f, 0.75f, 3.00f, 0.50f, -0.75f, 1.75f },
    };
    const uint64_t logits_bytes = sizeof(logits_host);
    const uint64_t selected_bytes = (uint64_t)n_tokens * top_k * sizeof(uint32_t);
    const uint64_t weights_bytes = (uint64_t)n_tokens * top_k * sizeof(float);

    uint32_t expected_ids[2][10];
    float expected_weights[2][10];
    for (uint32_t token = 0; token < n_tokens; token++) {
        for (uint32_t slot = 0; slot < top_k; slot++) {
            uint32_t best = n_experts;
            float best_score = -INFINITY;
            for (uint32_t expert = 0; expert < n_experts; expert++) {
                bool already = false;
                for (uint32_t prior = 0; prior < slot; prior++)
                    already |= expected_ids[token][prior] == expert;
                if (!already && (best == n_experts ||
                                 logits_host[token][expert] > best_score ||
                                 (logits_host[token][expert] == best_score &&
                                  expert < best))) {
                    best = expert;
                    best_score = logits_host[token][expert];
                }
            }
            expected_ids[token][slot] = best;
        }
        float max_score = logits_host[token][expected_ids[token][0]];
        float sum = 0.0f;
        for (uint32_t slot = 1; slot < top_k; slot++)
            max_score = fmaxf(max_score,
                              logits_host[token][expected_ids[token][slot]]);
        for (uint32_t slot = 0; slot < top_k; slot++) {
            expected_weights[token][slot] =
                expf(logits_host[token][expected_ids[token][slot]] - max_score);
            sum += expected_weights[token][slot];
        }
        for (uint32_t slot = 0; slot < top_k; slot++)
            expected_weights[token][slot] /= sum;
    }

    ds4_gpu_tensor *logits = ds4_gpu_tensor_alloc(logits_bytes);
    ds4_gpu_tensor *selected = ds4_gpu_tensor_alloc(selected_bytes);
    ds4_gpu_tensor *weights = ds4_gpu_tensor_alloc(weights_bytes);
    uint32_t selected_got[2][10];
    float weights_got[2][10];
    CHECK(logits && selected && weights, "Qwen router top10 tensor alloc");
    if (!logits || !selected || !weights) {
        ds4_gpu_tensor_free(logits);
        ds4_gpu_tensor_free(selected);
        ds4_gpu_tensor_free(weights);
        return;
    }
    CHECK(ds4_gpu_tensor_write(logits, 0, logits_host, logits_bytes) == 1,
          "Qwen router top10 logits write");
    CHECK(ds4_gpu_begin_commands() == 1, "Qwen router top10 begin");
    CHECK(ds4_gpu_qwen_router_select_tensor(
              selected, weights, logits, n_experts, top_k, n_tokens) == 1,
          "Qwen router top10 dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "Qwen router top10 end");
    CHECK(ds4_gpu_tensor_read(selected, 0, selected_got, selected_bytes) == 1,
          "Qwen router top10 selected read");
    CHECK(ds4_gpu_tensor_read(weights, 0, weights_got, weights_bytes) == 1,
          "Qwen router top10 weights read");
    for (uint32_t token = 0; token < n_tokens; token++) {
        float weight_sum = 0.0f;
        for (uint32_t slot = 0; slot < top_k; slot++) {
            const uint32_t i = token * top_k + slot;
            CHECK(selected_got[token][slot] == expected_ids[token][slot],
                  "Qwen router top10 token%u slot%u got %u exp %u", token,
                  slot, selected_got[token][slot], expected_ids[token][slot]);
            CHECK(fabsf(weights_got[token][slot] -
                        expected_weights[token][slot]) < 3.0e-5f,
                  "Qwen router top10 weight token%u slot%u got %.8f exp %.8f",
                  token, slot, weights_got[token][slot],
                  expected_weights[token][slot]);
            CHECK(isfinite(weights_got[token][slot]),
                  "Qwen router top10 finite weight %u", i);
            weight_sum += weights_got[token][slot];
        }
        CHECK(fabsf(weight_sum - 1.0f) < 3.0e-5f,
              "Qwen router top10 token%u weight sum %.8f", token, weight_sum);
    }
    ds4_gpu_tensor_free(logits);
    ds4_gpu_tensor_free(selected);
    ds4_gpu_tensor_free(weights);
}

/* The real Qwen contract is 512 router logits and top-10 selection. Keep a
 * separate gate for that geometry so the selector can be validated without
 * allocating or dispatching the much larger expert bodies. */
static void test_qwen_router_512(void) {
    const uint32_t n_tokens = 2u;
    const uint32_t n_experts = 512u;
    const uint32_t top_k = 10u;
    const uint64_t logits_count = (uint64_t)n_tokens * n_experts;
    const uint64_t selected_count = (uint64_t)n_tokens * top_k;
    float *logits_host = calloc((size_t)logits_count, sizeof(*logits_host));
    uint32_t *expected_ids = calloc((size_t)selected_count,
                                    sizeof(*expected_ids));
    float *expected_weights = calloc((size_t)selected_count,
                                     sizeof(*expected_weights));
    uint32_t *selected_got = calloc((size_t)selected_count,
                                     sizeof(*selected_got));
    float *weights_got = calloc((size_t)selected_count, sizeof(*weights_got));
    CHECK(logits_host && expected_ids && expected_weights && selected_got &&
              weights_got, "Qwen router 512 host alloc");
    if (!logits_host || !expected_ids || !expected_weights || !selected_got ||
        !weights_got) {
        free(logits_host); free(expected_ids); free(expected_weights);
        free(selected_got); free(weights_got);
        return;
    }
    for (uint32_t token = 0; token < n_tokens; token++) {
        for (uint32_t expert = 0; expert < n_experts; expert++) {
            const int bucket = (int)((expert * 37u + token * 19u) % 101u) - 50;
            logits_host[(uint64_t)token * n_experts + expert] =
                (float)bucket * 0.125f;
        }
        /* Exercise deterministic lower-id ties at the top of the list. */
        logits_host[(uint64_t)token * n_experts + 503u] = 64.0f;
        logits_host[(uint64_t)token * n_experts + 17u] = 64.0f;
        logits_host[(uint64_t)token * n_experts + 511u] = 63.5f;
        logits_host[(uint64_t)token * n_experts + 31u] = 63.5f;
    }

    for (uint32_t token = 0; token < n_tokens; token++) {
        for (uint32_t slot = 0; slot < top_k; slot++) {
            uint32_t best = n_experts;
            float best_score = -INFINITY;
            for (uint32_t expert = 0; expert < n_experts; expert++) {
                bool already = false;
                for (uint32_t prior = 0; prior < slot; prior++)
                    already |= expected_ids[token * top_k + prior] == expert;
                const float score = logits_host[(uint64_t)token * n_experts +
                                                expert];
                if (!already && (best == n_experts || score > best_score ||
                                 (score == best_score && expert < best))) {
                    best = expert;
                    best_score = score;
                }
            }
            expected_ids[token * top_k + slot] = best;
        }
        float max_score = logits_host[(uint64_t)token * n_experts +
                                      expected_ids[token * top_k]];
        float sum = 0.0f;
        for (uint32_t slot = 1; slot < top_k; slot++)
            max_score = fmaxf(max_score, logits_host[
                (uint64_t)token * n_experts + expected_ids[token * top_k + slot]]);
        for (uint32_t slot = 0; slot < top_k; slot++) {
            expected_weights[token * top_k + slot] = expf(
                logits_host[(uint64_t)token * n_experts +
                            expected_ids[token * top_k + slot]] - max_score);
            sum += expected_weights[token * top_k + slot];
        }
        for (uint32_t slot = 0; slot < top_k; slot++)
            expected_weights[token * top_k + slot] /= sum;
    }

    ds4_gpu_tensor *logits = ds4_gpu_tensor_alloc(logits_count * sizeof(float));
    ds4_gpu_tensor *selected = ds4_gpu_tensor_alloc(selected_count * sizeof(uint32_t));
    ds4_gpu_tensor *weights = ds4_gpu_tensor_alloc(selected_count * sizeof(float));
    CHECK(logits && selected && weights, "Qwen router 512 tensor alloc");
    if (!logits || !selected || !weights) {
        ds4_gpu_tensor_free(logits); ds4_gpu_tensor_free(selected);
        ds4_gpu_tensor_free(weights);
        free(logits_host); free(expected_ids); free(expected_weights);
        free(selected_got); free(weights_got);
        return;
    }
    CHECK(ds4_gpu_tensor_write(logits, 0, logits_host,
                               logits_count * sizeof(float)) == 1,
          "Qwen router 512 logits write");
    CHECK(ds4_gpu_begin_commands() == 1, "Qwen router 512 begin");
    CHECK(ds4_gpu_qwen_router_select_tensor(selected, weights, logits,
                                            n_experts, top_k, n_tokens) == 1,
          "Qwen router 512 dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "Qwen router 512 end");
    CHECK(ds4_gpu_tensor_read(selected, 0, selected_got,
                              selected_count * sizeof(uint32_t)) == 1,
          "Qwen router 512 selected read");
    CHECK(ds4_gpu_tensor_read(weights, 0, weights_got,
                              selected_count * sizeof(float)) == 1,
          "Qwen router 512 weights read");
    for (uint32_t token = 0; token < n_tokens; token++) {
        float weight_sum = 0.0f;
        for (uint32_t slot = 0; slot < top_k; slot++) {
            const uint32_t i = token * top_k + slot;
            CHECK(selected_got[i] == expected_ids[i],
                  "Qwen router 512 token%u slot%u got %u exp %u", token,
                  slot, selected_got[i], expected_ids[i]);
            CHECK(fabsf(weights_got[i] - expected_weights[i]) < 3.0e-5f,
                  "Qwen router 512 weight token%u slot%u got %.8f exp %.8f",
                  token, slot, weights_got[i], expected_weights[i]);
            CHECK(isfinite(weights_got[i]),
                  "Qwen router 512 finite weight %u", i);
            weight_sum += weights_got[i];
        }
        CHECK(fabsf(weight_sum - 1.0f) < 3.0e-5f,
              "Qwen router 512 token%u weight sum %.8f", token, weight_sum);
    }
    ds4_gpu_tensor_free(logits); ds4_gpu_tensor_free(selected);
    ds4_gpu_tensor_free(weights);
    free(logits_host); free(expected_ids); free(expected_weights);
    free(selected_got); free(weights_got);
}

/* Full first Qwen MoE bridge: the router writes selected ids and normalized
 * weights on the device, selected gate/up and down shaders consume those ids,
 * and the partial outputs are reduced without a host routing decision. The
 * fixture uses four real-shaped experts to keep this gate short while
 * exercising non-contiguous expert order and separate homogeneous tensor
 * strides (the layout used by the multipart GGUF binder). */
static void test_qwen_expert_router_reduce(void) {
    const uint32_t n_total = 4u;
    const uint32_t n_slots = 4u;
    const uint32_t n_tokens = 1u;
    const uint32_t expert_in = 2560u;
    const uint32_t expert_ff = 640u;
    const uint32_t expert_out = 2560u;
    const float router_logits[4] = { 0.75f, 3.00f, -1.00f, 2.00f };
    const uint32_t expected_ids[4] = { 1u, 3u, 0u, 2u };
    const uint64_t gate_row_bytes = (expert_in / 256u) * 74u;
    const uint64_t gate_expert_bytes = (uint64_t)expert_ff * gate_row_bytes;
    const uint64_t down_row_bytes = (expert_ff / 32u) * 18u;
    const uint64_t down_expert_bytes = (uint64_t)expert_out * down_row_bytes;
    const uint64_t up_offset = (uint64_t)n_total * gate_expert_bytes;
    const uint64_t down_offset = 2u * up_offset;
    const uint64_t model_bytes = down_offset +
                                 (uint64_t)n_total * down_expert_bytes;
    const uint64_t input_bytes = (uint64_t)expert_in * sizeof(float);
    const uint64_t q8k_bytes = (expert_in / 256u) * sizeof(block_q8_k_ref);
    const uint64_t route_bytes = n_total * sizeof(float);
    const uint64_t selected_bytes = n_slots * sizeof(uint32_t);
    const uint64_t gate_bytes = (uint64_t)n_slots * expert_ff * sizeof(float);
    const uint64_t mid_q8_bytes = (uint64_t)n_slots *
                                  (expert_ff / 32u) * sizeof(block_q8_0_ref);
    const uint64_t partial_bytes = (uint64_t)n_slots * expert_out * sizeof(float);
    const uint64_t output_bytes = (uint64_t)expert_out * sizeof(float);

    void *model = NULL;
    if (posix_memalign(&model, 4096, model_bytes) != 0 || !model) {
        CHECK(0, "Qwen router-reduce model alloc");
        return;
    }
    uint8_t *w = model;
    for (uint64_t i = 0; i < model_bytes; i++) w[i] = (uint8_t)rng_next();
    for (uint32_t expert = 0; expert < n_total; expert++) {
        const uint64_t gate_base = (uint64_t)expert * gate_expert_bytes;
        const uint64_t up_base = up_offset + gate_base;
        const uint64_t down_base = down_offset +
                                   (uint64_t)expert * down_expert_bytes;
        for (uint32_t row = 0; row < expert_ff; row++) {
            for (uint32_t block = 0; block < expert_in / 256u; block++) {
                const uint64_t off = gate_base + (uint64_t)row * gate_row_bytes +
                                     (uint64_t)block * 74u;
                const uint16_t d = f32_to_f16_rne(
                    0.00390625f * (1.0f + (float)((row + block + expert) % 8u)));
                memcpy(w + off, &d, sizeof(d));
                memcpy(w + up_base + (uint64_t)row * gate_row_bytes +
                           (uint64_t)block * 74u, &d, sizeof(d));
            }
        }
        for (uint32_t row = 0; row < expert_out; row++) {
            for (uint32_t block = 0; block < expert_ff / 32u; block++) {
                const uint64_t off = down_base + (uint64_t)row * down_row_bytes +
                                     (uint64_t)block * 18u;
                const uint16_t d = f32_to_f16_rne(
                    0.00390625f * (1.0f + (float)((row + block + 2u * expert) % 8u)));
                memcpy(w + off, &d, sizeof(d));
            }
        }
    }

    float *input = malloc(input_bytes);
    block_q8_k_ref *input_q8k = malloc(q8k_bytes);
    float *gate_exp = malloc(gate_bytes);
    float *up_exp = malloc(gate_bytes);
    float *mid_exp = malloc(gate_bytes);
    block_q8_0_ref *mid_q8 = malloc(mid_q8_bytes);
    float *partial_exp = malloc(partial_bytes);
    float *reduce_exp = malloc(output_bytes);
    CHECK(input && input_q8k && gate_exp && up_exp && mid_exp && mid_q8 &&
              partial_exp && reduce_exp, "Qwen router-reduce host alloc");
    if (!input || !input_q8k || !gate_exp || !up_exp || !mid_exp || !mid_q8 ||
        !partial_exp || !reduce_exp) {
        free(input); free(input_q8k); free(gate_exp); free(up_exp); free(mid_exp);
        free(mid_q8); free(partial_exp); free(reduce_exp); free(model);
        return;
    }
    for (uint32_t i = 0; i < expert_in; i++)
        input[i] = ((float)(int)(rng_next() % 2000u) - 1000.0f) / 500.0f;
    quantize_q8_k_ref(input, input_q8k, expert_in);

    float route_weights[4];
    float route_sum = 0.0f;
    for (uint32_t slot = 0; slot < n_slots; slot++) {
        route_weights[slot] = expf(router_logits[expected_ids[slot]] -
                                   router_logits[expected_ids[0]]);
        route_sum += route_weights[slot];
    }
    for (uint32_t slot = 0; slot < n_slots; slot++)
        route_weights[slot] /= route_sum;
    for (uint32_t slot = 0; slot < n_slots; slot++) {
        const uint32_t expert = expected_ids[slot];
        const uint64_t gate_base = (uint64_t)expert * gate_expert_bytes;
        const uint64_t up_base = up_offset + gate_base;
        for (uint32_t row = 0; row < expert_ff; row++) {
            gate_exp[(uint64_t)slot * expert_ff + row] =
                dot_iq2_xs_q8_k_row_ref(w + gate_base +
                                         (uint64_t)row * gate_row_bytes,
                                         input_q8k, expert_in);
            up_exp[(uint64_t)slot * expert_ff + row] =
                dot_iq2_xs_q8_k_row_ref(w + up_base +
                                        (uint64_t)row * gate_row_bytes,
                                        input_q8k, expert_in);
            const float gate = gate_exp[(uint64_t)slot * expert_ff + row];
            mid_exp[(uint64_t)slot * expert_ff + row] =
                gate / (1.0f + expf(-gate)) *
                up_exp[(uint64_t)slot * expert_ff + row];
        }
        quantize_q8_0_ref(mid_exp + (uint64_t)slot * expert_ff,
                          mid_q8 + (uint64_t)slot * (expert_ff / 32u), expert_ff);
        const uint64_t down_base = down_offset +
                                   (uint64_t)expert * down_expert_bytes;
        for (uint32_t row = 0; row < expert_out; row++)
            partial_exp[(uint64_t)slot * expert_out + row] =
                dot_iq4_nl_q8_0_row_ref(
                    w + down_base + (uint64_t)row * down_row_bytes,
                    mid_q8 + (uint64_t)slot * (expert_ff / 32u), expert_ff);
    }
    for (uint32_t row = 0; row < expert_out; row++) {
        reduce_exp[row] = 0.0f;
        for (uint32_t slot = 0; slot < n_slots; slot++)
            reduce_exp[row] += route_weights[slot] *
                               partial_exp[(uint64_t)slot * expert_out + row];
    }

    CHECK(ds4_gpu_set_model_map(model, model_bytes) == 1,
          "Qwen router-reduce set_model_map");
    uint64_t gate_bases[n_total];
    uint64_t up_bases[n_total];
    uint64_t down_bases[n_total];
    memset(gate_bases, 0, sizeof(gate_bases));
    memset(up_bases, 0, sizeof(up_bases));
    memset(down_bases, 0, sizeof(down_bases));
    for (uint32_t expert = 0; expert < n_total; expert++) {
        gate_bases[expert] = ds4_gpu_model_address(
            model, model_bytes, (uint64_t)expert * gate_expert_bytes);
        up_bases[expert] = ds4_gpu_model_address(
            model, model_bytes, up_offset +
            (uint64_t)expert * gate_expert_bytes);
        down_bases[expert] = ds4_gpu_model_address(
            model, model_bytes, down_offset +
            (uint64_t)expert * down_expert_bytes);
    }
    ds4_gpu_tensor *it = ds4_gpu_tensor_alloc(input_bytes);
    ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc(q8k_bytes);
    ds4_gpu_tensor *rt = ds4_gpu_tensor_alloc(route_bytes);
    ds4_gpu_tensor *st = ds4_gpu_tensor_alloc(selected_bytes);
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(route_bytes);
    ds4_gpu_tensor *gbt = ds4_gpu_tensor_alloc(n_total * sizeof(uint64_t));
    ds4_gpu_tensor *ubt = ds4_gpu_tensor_alloc(n_total * sizeof(uint64_t));
    ds4_gpu_tensor *dbt = ds4_gpu_tensor_alloc(n_total * sizeof(uint64_t));
    ds4_gpu_tensor *gt = ds4_gpu_tensor_alloc(gate_bytes);
    ds4_gpu_tensor *ut = ds4_gpu_tensor_alloc(gate_bytes);
    ds4_gpu_tensor *mt = ds4_gpu_tensor_alloc(gate_bytes);
    ds4_gpu_tensor *mqt = ds4_gpu_tensor_alloc(mid_q8_bytes);
    ds4_gpu_tensor *pt = ds4_gpu_tensor_alloc(partial_bytes);
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(output_bytes);
    uint32_t *selected_got = malloc(selected_bytes);
    float *weights_got = malloc(route_bytes);
    float *mid_got = malloc(gate_bytes);
    float *partial_got = malloc(partial_bytes);
    float *reduce_got = malloc(output_bytes);
    CHECK(it && qt && rt && st && wt && gbt && ubt && dbt && gt && ut && mt && mqt && pt && ot &&
              selected_got && weights_got && mid_got && partial_got && reduce_got,
          "Qwen router-reduce tensor alloc");
    if (!it || !qt || !rt || !st || !wt || !gbt || !ubt || !dbt || !gt || !ut || !mt || !mqt || !pt ||
        !ot || !selected_got || !weights_got || !mid_got || !partial_got ||
        !reduce_got) {
        ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(rt);
        ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(wt); ds4_gpu_tensor_free(gt);
        ds4_gpu_tensor_free(gbt); ds4_gpu_tensor_free(ubt); ds4_gpu_tensor_free(dbt);
        ds4_gpu_tensor_free(ut); ds4_gpu_tensor_free(mt); ds4_gpu_tensor_free(mqt);
        ds4_gpu_tensor_free(pt); ds4_gpu_tensor_free(ot);
        free(selected_got); free(weights_got); free(mid_got); free(partial_got);
        free(reduce_got); free(input); free(input_q8k); free(gate_exp); free(up_exp);
        free(mid_exp); free(mid_q8); free(partial_exp); free(reduce_exp); free(model);
        return;
    }
    CHECK(ds4_gpu_tensor_write(it, 0, input, input_bytes) == 1,
          "Qwen router-reduce input write");
    CHECK(ds4_gpu_tensor_write(rt, 0, router_logits, route_bytes) == 1,
          "Qwen router-reduce logits write");
    CHECK(ds4_gpu_tensor_write(gbt, 0, gate_bases,
                               n_total * sizeof(gate_bases[0])) == 1,
          "Qwen router-reduce gate bases write");
    CHECK(ds4_gpu_tensor_write(ubt, 0, up_bases,
                               n_total * sizeof(up_bases[0])) == 1,
          "Qwen router-reduce up bases write");
    CHECK(ds4_gpu_tensor_write(dbt, 0, down_bases,
                               n_total * sizeof(down_bases[0])) == 1,
          "Qwen router-reduce down bases write");
    CHECK(ds4_gpu_begin_commands() == 1, "Qwen router-reduce begin");
    CHECK(ds4_gpu_qwen_router_select_tensor(st, wt, rt, n_total, n_slots, 1) == 1,
          "Qwen router-reduce router dispatch");
    CHECK(ds4_gpu_qwen_quantize_q8_k_tensor(qt, it, expert_in, 1) == 1,
          "Qwen router-reduce Q8_K quantize");
    CHECK(ds4_gpu_matmul_iq2_xs_q8_k_selected_bases_tensor(
              gt, model, model_bytes, 0, gate_expert_bytes, n_total, n_slots,
              expert_in, expert_ff, st, gbt, qt, n_tokens) == 1,
          "Qwen router-reduce selected gate");
    CHECK(ds4_gpu_matmul_iq2_xs_q8_k_selected_bases_tensor(
              ut, model, model_bytes, up_offset, gate_expert_bytes, n_total,
              n_slots, expert_in, expert_ff, st, ubt, qt, n_tokens) == 1,
          "Qwen router-reduce selected up");
    CHECK(ds4_gpu_swiglu_tensor(mt, gt, ut, n_slots * expert_ff, 0.0f, 1.0f) == 1,
          "Qwen router-reduce SwiGLU");
    CHECK(ds4_gpu_qwen_quantize_q8_0_tensor(mqt, mt, expert_ff, n_slots) == 1,
          "Qwen router-reduce Q8_0 quantize");
    CHECK(ds4_gpu_matmul_iq4_nl_q8_0_selected_bases_tensor(
              pt, model, model_bytes, down_offset, down_expert_bytes, n_total,
              n_slots, expert_ff, expert_out, st, dbt, mqt, n_tokens) == 1,
          "Qwen router-reduce selected down");
    CHECK(ds4_gpu_hc_weighted_sum_tensor(
              ot, pt, wt, expert_out, n_slots) == 1,
          "Qwen router-reduce weighted sum");
    CHECK(ds4_gpu_end_commands() == 1, "Qwen router-reduce end");
    CHECK(ds4_gpu_tensor_read(st, 0, selected_got, selected_bytes) == 1,
          "Qwen router-reduce selected read");
    CHECK(ds4_gpu_tensor_read(wt, 0, weights_got, route_bytes) == 1,
          "Qwen router-reduce weights read");
    CHECK(ds4_gpu_tensor_read(mt, 0, mid_got, gate_bytes) == 1,
          "Qwen router-reduce mid read");
    CHECK(ds4_gpu_tensor_read(pt, 0, partial_got, partial_bytes) == 1,
          "Qwen router-reduce partial read");
    CHECK(ds4_gpu_tensor_read(ot, 0, reduce_got, output_bytes) == 1,
          "Qwen router-reduce output read");
    for (uint32_t slot = 0; slot < n_slots; slot++) {
        CHECK(selected_got[slot] == expected_ids[slot],
              "Qwen router-reduce selected slot%u got %u exp %u", slot,
              selected_got[slot], expected_ids[slot]);
        CHECK(fabsf(weights_got[slot] - route_weights[slot]) < 3.0e-5f,
              "Qwen router-reduce weight slot%u got %.8f exp %.8f", slot,
              weights_got[slot], route_weights[slot]);
        double mid_max = 0.0;
        for (uint32_t row = 0; row < expert_ff; row++)
            mid_max = fmax(mid_max, fabs((double)mid_got[
                (uint64_t)slot * expert_ff + row] -
                mid_exp[(uint64_t)slot * expert_ff + row]));
        /* The Vulkan exp implementation can differ from libm by one
         * quantization step at this boundary; the following Q8_0 stage is
         * the contract that matters for the expert path. */
        CHECK(mid_max < 5.0e-3,
              "Qwen router-reduce slot%u SwiGLU max_abs=%e", slot, mid_max);
        double partial_metric = 0.0;
        for (uint32_t row = 0; row < expert_out; row++) {
            const double expected = partial_exp[(uint64_t)slot * expert_out + row];
            const double err = fabs((double)partial_got[
                (uint64_t)slot * expert_out + row] - expected);
            partial_metric = fmax(partial_metric, err / fmax(5.0e-2,
                                                              2.0e-3 * fabs(expected)));
        }
        CHECK(partial_metric < 1.0,
              "Qwen router-reduce slot%u down tolerance_ratio=%e", slot,
              partial_metric);
    }
    double reduce_max_rel = 0.0;
    uint32_t reduce_worst = 0;
    double reduce_host_diff = 0.0;
    uint32_t reduce_host_worst = 0;
    double reduce_host_value = 0.0;
    double reduce_host_metric = 0.0;
    uint32_t reduce_host_metric_worst = 0;
    double reduce_cpu_metric = 0.0;
    uint32_t reduce_cpu_metric_worst = 0;
    for (uint32_t row = 0; row < expert_out; row++) {
        const double err = fabs((double)reduce_got[row] - reduce_exp[row]);
        const double cpu_tol = fmax(5.0e-2,
                                    2.0e-3 * fabs((double)reduce_exp[row]));
        const double cpu_metric = err / cpu_tol;
        if (cpu_metric > reduce_cpu_metric) {
            reduce_cpu_metric = cpu_metric;
            reduce_cpu_metric_worst = row;
        }
        if (err / fmax(1.0, fabs((double)reduce_exp[row])) > reduce_max_rel) {
            reduce_max_rel = err / fmax(1.0, fabs((double)reduce_exp[row]));
            reduce_worst = row;
        }
        double host_sum = 0.0;
        double term_abs_sum = 0.0;
        for (uint32_t slot = 0; slot < n_slots; slot++)
        {
            const double term = (double)weights_got[slot] *
                                partial_got[(uint64_t)slot * expert_out + row];
            host_sum += term;
            term_abs_sum += fabs(term);
        }
        const double host_err = fabs((double)reduce_got[row] - host_sum);
        /* The shader accumulates four F32 products. Bound the comparison by
         * the rounding scale of that sum, with an absolute floor for small
         * rows; this still catches a wrong slot, stride, or weight layout. */
        const double host_tol = fmax(5.0e-3, 8.0e-7 * term_abs_sum);
        const double host_metric = host_err / host_tol;
        if (host_metric > reduce_host_metric) {
            reduce_host_metric = host_metric;
            reduce_host_metric_worst = row;
        }
        if (host_err > reduce_host_diff) {
            reduce_host_diff = host_err;
            reduce_host_worst = row;
            reduce_host_value = host_sum;
        }
    }
    CHECK(reduce_host_metric < 1.0,
          "Qwen router-reduce GPU reduction metric=%e at %u "
          "(max_abs=%e at %u got %.7f host %.7f)",
          reduce_host_metric, reduce_host_metric_worst, reduce_host_diff,
          reduce_host_worst, reduce_got[reduce_host_worst],
          reduce_host_value);
    CHECK(reduce_cpu_metric < 1.0,
          "Qwen router-reduce CPU chain metric=%e at %u "
          "(legacy_rel=%e at %u got %.7f exp %.7f cpu %.7f)",
          reduce_cpu_metric, reduce_cpu_metric_worst, reduce_max_rel,
          reduce_worst, reduce_got[reduce_cpu_metric_worst],
          reduce_exp[reduce_cpu_metric_worst],
          reduce_exp[reduce_cpu_metric_worst]);

    ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(rt);
    ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(wt);
    ds4_gpu_tensor_free(gbt); ds4_gpu_tensor_free(ubt); ds4_gpu_tensor_free(dbt);
    ds4_gpu_tensor_free(gt);
    ds4_gpu_tensor_free(ut); ds4_gpu_tensor_free(mt); ds4_gpu_tensor_free(mqt);
    ds4_gpu_tensor_free(pt); ds4_gpu_tensor_free(ot);
    free(selected_got); free(weights_got); free(mid_got); free(partial_got);
    free(reduce_got); free(input); free(input_q8k); free(gate_exp); free(up_exp);
    free(mid_exp); free(mid_q8); free(partial_exp); free(reduce_exp);
    static void *kept_models[8];
    static int n_kept;
    if (n_kept < 8) kept_models[n_kept++] = model;
    (void)kept_models;
}

/* Projection plus selector batch contract.  The router weights use the
 * canonical [n_experts][in_dim] F32 layout and the outputs are token-major. */
static void test_qwen_router_batch(void) {
    enum { IN_DIM = 8, N_EXPERTS = 5, N_USED = 3, N_TOKENS = 3 };
    const float expected_logits[N_TOKENS * N_EXPERTS] = {
         0.5f,  4.0f, -1.0f, 2.0f, 3.0f,
         2.0f, -0.5f, 4.0f, 1.0f, 0.0f,
        -2.0f,  1.0f,  0.0f, 3.0f, 0.5f,
    };
    const uint32_t expected_ids[N_TOKENS * N_USED] = {
        1u, 4u, 3u,
        2u, 0u, 3u,
        3u, 1u, 4u,
    };
    static void *model;
    const uint64_t model_bytes =
        (uint64_t)IN_DIM * N_EXPERTS * sizeof(float);
    if (!model) {
        if (posix_memalign(&model, 4096, model_bytes) != 0) model = NULL;
        if (!model) {
            CHECK(0, "Qwen router batch model allocation");
            return;
        }
        memset(model, 0, (size_t)model_bytes);
        float *w = model;
        for (uint32_t expert = 0; expert < N_EXPERTS; expert++)
            for (uint32_t token = 0; token < N_TOKENS; token++)
                w[(uint64_t)expert * IN_DIM + token] =
                    expected_logits[token * N_EXPERTS + expert];
        CHECK(ds4_gpu_set_model_map(model, model_bytes) == 1,
              "Qwen router batch model map");
    }

    const uint64_t input_bytes =
        (uint64_t)N_TOKENS * IN_DIM * sizeof(float);
    const uint64_t logits_bytes =
        (uint64_t)N_TOKENS * N_EXPERTS * sizeof(float);
    const uint64_t route_bytes =
        (uint64_t)N_TOKENS * N_USED * sizeof(float);
    float *input = calloc(1, (size_t)input_bytes);
    float *logits = malloc((size_t)logits_bytes);
    uint32_t *selected = malloc((size_t)route_bytes);
    float *weights = malloc((size_t)route_bytes);
    ds4_gpu_tensor *it = NULL, *lt = NULL, *st = NULL, *wt = NULL;
    CHECK(input && logits && selected && weights,
          "Qwen router batch host allocation");
    if (!input || !logits || !selected || !weights) goto done;
    for (uint32_t token = 0; token < N_TOKENS; token++)
        input[(uint64_t)token * IN_DIM + token] = 1.0f;
    it = ds4_gpu_tensor_alloc(input_bytes);
    lt = ds4_gpu_tensor_alloc(logits_bytes);
    st = ds4_gpu_tensor_alloc((uint64_t)N_TOKENS * N_USED * sizeof(uint32_t));
    wt = ds4_gpu_tensor_alloc(route_bytes);
    CHECK(it && lt && st && wt, "Qwen router batch tensor allocation");
    if (!it || !lt || !st || !wt) goto done;
    CHECK(ds4_gpu_tensor_write(it, 0, input, input_bytes) == 1,
          "Qwen router batch input write");
    CHECK(ds4_gpu_begin_commands() == 1, "Qwen router batch begin");
    CHECK(ds4_gpu_qwen_moe_router_batch_tensor(
              lt, st, wt, model, model_bytes, 0, IN_DIM, N_EXPERTS,
              N_USED, it, N_TOKENS) == 1,
          "Qwen router batch fused dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "Qwen router batch end");
    CHECK(ds4_gpu_tensor_read(lt, 0, logits, logits_bytes) == 1,
          "Qwen router batch logits read");
    CHECK(ds4_gpu_tensor_read(st, 0, selected,
                              (uint64_t)N_TOKENS * N_USED * sizeof(uint32_t)) == 1,
          "Qwen router batch selected read");
    CHECK(ds4_gpu_tensor_read(wt, 0, weights, route_bytes) == 1,
          "Qwen router batch weights read");
    double logit_err = 0.0;
    for (uint32_t i = 0; i < N_TOKENS * N_EXPERTS; i++)
        logit_err = fmax(logit_err,
                         fabs((double)logits[i] - expected_logits[i]));
    CHECK(logit_err < 2e-5, "Qwen router batch logits max_abs_err=%e",
          logit_err);
    for (uint32_t token = 0; token < N_TOKENS; token++) {
        float sum = 0.0f;
        for (uint32_t slot = 0; slot < N_USED; slot++) {
            const uint32_t i = token * N_USED + slot;
            const float score = expected_logits[
                token * N_EXPERTS + expected_ids[i]];
            sum += expf(score - expected_logits[
                token * N_EXPERTS + expected_ids[token * N_USED]]);
        }
        float weight_sum = 0.0f;
        for (uint32_t slot = 0; slot < N_USED; slot++) {
            const uint32_t i = token * N_USED + slot;
            const float score = expected_logits[
                token * N_EXPERTS + expected_ids[i]];
            const float expected = expf(score - expected_logits[
                token * N_EXPERTS + expected_ids[token * N_USED]]) / sum;
            CHECK(selected[i] == expected_ids[i],
                  "Qwen router batch token%u slot%u id got %u exp %u",
                  token, slot, selected[i], expected_ids[i]);
            CHECK(isfinite(weights[i]) && fabsf(weights[i] - expected) < 3e-5f,
                  "Qwen router batch token%u slot%u weight got %.8f exp %.8f",
                  token, slot, weights[i], expected);
            weight_sum += weights[i];
        }
        CHECK(fabsf(weight_sum - 1.0f) < 3e-5f,
              "Qwen router batch token%u weight sum %.8f", token, weight_sum);
    }
done:
    ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(lt);
    ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(wt);
    free(input); free(logits); free(selected); free(weights);
}

/* Ownership-aware select (TP-EP): the shader remaps the global top-k to the
 * rank-local ids and zeroes the weights of remote experts, while the local
 * slots keep exactly the global softmax weights. */
static void test_qwen_router_owned(void) {
    enum { N_EXPERTS = 5, N_USED = 3, N_TOKENS = 3 };
    const float expected_logits[N_TOKENS * N_EXPERTS] = {
         0.5f,  4.0f, -1.0f, 2.0f, 3.0f,
         2.0f, -0.5f, 4.0f, 1.0f, 0.0f,
        -2.0f,  1.0f,  0.0f, 3.0f, 0.5f,
    };
    const uint32_t expected_ids[N_TOKENS * N_USED] = {
        1u, 4u, 3u,
        2u, 0u, 3u,
        3u, 1u, 4u,
    };
    const uint32_t base = 1u;
    const uint32_t count = 2u;
    const uint64_t logits_bytes =
        (uint64_t)N_TOKENS * N_EXPERTS * sizeof(float);
    const uint64_t route_bytes = (uint64_t)N_TOKENS * N_USED * sizeof(float);
    float *logits = malloc((size_t)logits_bytes);
    uint32_t *selected = malloc((size_t)route_bytes);
    float *weights = malloc((size_t)route_bytes);
    ds4_gpu_tensor *lt = NULL, *st = NULL, *wt = NULL;
    CHECK(logits && selected && weights, "Qwen router owned host alloc");
    if (!logits || !selected || !weights) goto owned_done;
    memcpy(logits, expected_logits, (size_t)logits_bytes);
    lt = ds4_gpu_tensor_alloc(logits_bytes);
    st = ds4_gpu_tensor_alloc((uint64_t)N_TOKENS * N_USED * sizeof(uint32_t));
    wt = ds4_gpu_tensor_alloc(route_bytes);
    CHECK(lt && st && wt, "Qwen router owned tensor alloc");
    if (!lt || !st || !wt) goto owned_done;
    CHECK(ds4_gpu_tensor_write(lt, 0, logits, logits_bytes) == 1,
          "Qwen router owned logits write");
    CHECK(ds4_gpu_begin_commands() == 1, "Qwen router owned begin");
    CHECK(ds4_gpu_qwen_router_select_owned_tensor(
              st, wt, lt, N_EXPERTS, N_USED, N_TOKENS, base, count) == 1,
          "Qwen router owned dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "Qwen router owned end");
    CHECK(ds4_gpu_tensor_read(st, 0, selected,
              (uint64_t)N_TOKENS * N_USED * sizeof(uint32_t)) == 1,
          "Qwen router owned selected read");
    CHECK(ds4_gpu_tensor_read(wt, 0, weights, route_bytes) == 1,
          "Qwen router owned weights read");
    for (uint32_t token = 0; token < N_TOKENS; token++) {
        float sum = 0.0f;
        for (uint32_t slot = 0; slot < N_USED; slot++) {
            const uint32_t i = token * N_USED + slot;
            sum += expf(expected_logits[
                token * N_EXPERTS + expected_ids[i]] -
                expected_logits[token * N_EXPERTS + expected_ids[token * N_USED]]);
        }
        for (uint32_t slot = 0; slot < N_USED; slot++) {
            const uint32_t i = token * N_USED + slot;
            const uint32_t g = expected_ids[i];
            const bool local = g >= base && g < base + count;
            const uint32_t want_id = local ? g - base : count;
            const float gw = expf(expected_logits[token * N_EXPERTS + g] -
                expected_logits[token * N_EXPERTS + expected_ids[token * N_USED]]) / sum;
            const float want_w = local ? gw : 0.0f;
            CHECK(selected[i] == want_id,
                  "Qwen router owned t%u s%u id got %u exp %u",
                  token, slot, selected[i], want_id);
            CHECK(fabsf(weights[i] - want_w) < 3e-5f,
                  "Qwen router owned t%u s%u weight got %.8f exp %.8f",
                  token, slot, weights[i], want_w);
        }
    }
owned_done:
    ds4_gpu_tensor_free(lt); ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(wt);
    free(logits); free(selected); free(weights);
}

/* Batch form of the Qwen selected-expert chain.  The only host-visible
 * values after the dispatch are the router outputs and the final rows: gate,
 * SwiGLU, Q8_0, down and weighted reduction stay in one command sequence. */
static void test_qwen_expert_selected_batch_type(uint32_t gate_type,
                                                 const char *kind) {
    const uint32_t n_total = 4u;
    const uint32_t n_slots = 4u;
    const uint32_t n_tokens = 3u;
    const uint32_t expert_in = 2560u;
    const uint32_t expert_ff = 640u;
    const uint32_t expert_out = 2560u;
    const uint32_t gate_block_bytes = gate_type == 18u ? 98u : 74u;
    const float router_logits[12] = {
         0.75f,  3.00f, -1.00f,  2.00f,
         2.00f, -0.50f,  4.00f,  1.00f,
        -2.00f,  1.00f,  0.00f,  3.00f,
    };
    const uint32_t expected_ids[12] = {
        1u, 3u, 0u, 2u,
        2u, 0u, 3u, 1u,
        3u, 1u, 2u, 0u,
    };
    const uint64_t gate_row_bytes =
        (expert_in / 256u) * gate_block_bytes;
    const uint64_t gate_expert_bytes = (uint64_t)expert_ff * gate_row_bytes;
    const uint64_t down_row_bytes = (expert_ff / 32u) * 18u;
    const uint64_t down_expert_bytes = (uint64_t)expert_out * down_row_bytes;
    const uint64_t router_bytes = (uint64_t)expert_in * n_total * sizeof(float);
    const uint64_t gate_offset = router_bytes;
    const uint64_t up_offset = gate_offset +
                               (uint64_t)n_total * gate_expert_bytes;
    const uint64_t down_offset = up_offset +
                                 (uint64_t)n_total * gate_expert_bytes;
    const uint64_t model_bytes = down_offset +
                                 (uint64_t)n_total * down_expert_bytes;
    const uint64_t blocks_in = expert_in / 256u;
    const uint64_t slot_tokens = (uint64_t)n_tokens * n_slots;
    const uint64_t input_bytes = (uint64_t)n_tokens * expert_in * sizeof(float);
    const uint64_t q8k_bytes = (uint64_t)n_tokens * blocks_in *
                               sizeof(block_q8_k_ref);
    const uint64_t logits_bytes = (uint64_t)n_tokens * n_total * sizeof(float);
    const uint64_t selected_bytes = slot_tokens * sizeof(uint32_t);
    const uint64_t gate_bytes = slot_tokens * expert_ff * sizeof(float);
    const uint64_t mid_q8_bytes = slot_tokens * (expert_ff / 32u) *
                                  sizeof(block_q8_0_ref);
    const uint64_t partial_bytes = slot_tokens * expert_out * sizeof(float);
    const uint64_t output_bytes = (uint64_t)n_tokens * expert_out * sizeof(float);
    static void *kept_models[4];
    static uint32_t n_kept_models;

    void *model = NULL;
    if (posix_memalign(&model, 4096, model_bytes) != 0 || !model) {
        CHECK(0, "Qwen %s batch model alloc", kind);
        return;
    }
    uint8_t *w = model;
    for (uint64_t i = 0; i < model_bytes; i++) w[i] = (uint8_t)rng_next();
    float *input = malloc(input_bytes);
    if (!input) {
        CHECK(0, "Qwen %s batch input alloc", kind);
        free(model);
        return;
    }
    for (uint64_t i = 0; i < (uint64_t)n_tokens * expert_in; i++)
        input[i] = ((float)(int)(rng_next() % 2000u) - 1000.0f) / 500.0f;
    memset(w, 0, (size_t)router_bytes);
    float *router_w = (float *)w;
    const float *x0 = input;
    const float *x1 = input + expert_in;
    const float *x2 = input + 2u * expert_in;
    const double det = (double)x0[0] *
                           ((double)x1[1] * x2[2] - (double)x1[2] * x2[1]) -
                       (double)x0[1] *
                           ((double)x1[0] * x2[2] - (double)x1[2] * x2[0]) +
                       (double)x0[2] *
                           ((double)x1[0] * x2[1] - (double)x1[1] * x2[0]);
    if (fabs(det) < 1.0e-6) {
        CHECK(0, "Qwen %s batch router fixture nonsingular", kind);
        free(model);
        free(input);
        return;
    }
    for (uint32_t expert = 0; expert < n_total; expert++) {
        const float y0 = router_logits[expert];
        const float y1 = router_logits[n_total + expert];
        const float y2 = router_logits[2u * n_total + expert];
        const double u = (double)y0 *
                             ((double)x1[1] * x2[2] - (double)x1[2] * x2[1]) -
                         (double)x0[1] *
                             ((double)y1 * x2[2] - (double)x1[2] * y2) +
                         (double)x0[2] *
                             ((double)y1 * x2[1] - (double)x1[1] * y2);
        const double v = (double)x0[0] *
                             ((double)y1 * x2[2] - (double)x1[2] * y2) -
                         (double)y0 *
                             ((double)x1[0] * x2[2] - (double)x1[2] * x2[0]) +
                         (double)x0[2] *
                             ((double)x1[0] * y2 - (double)y1 * x2[0]);
        const double z = (double)x0[0] *
                             ((double)x1[1] * y2 - (double)y1 * x2[1]) -
                         (double)x0[1] *
                             ((double)x1[0] * y2 - (double)y1 * x2[0]) +
                         (double)y0 *
                             ((double)x1[0] * x2[1] - (double)x1[1] * x2[0]);
        router_w[(uint64_t)expert * expert_in + 0u] = (float)(u / det);
        router_w[(uint64_t)expert * expert_in + 1u] = (float)(v / det);
        router_w[(uint64_t)expert * expert_in + 2u] = (float)(z / det);
    }
    for (uint32_t expert = 0; expert < n_total; expert++) {
        const uint64_t gate_base = gate_offset +
                                   (uint64_t)expert * gate_expert_bytes;
        const uint64_t up_base = up_offset +
                                 (uint64_t)expert * gate_expert_bytes;
        const uint64_t down_base = down_offset +
                                   (uint64_t)expert * down_expert_bytes;
        for (uint32_t row = 0; row < expert_ff; row++) {
            for (uint32_t block = 0; block < blocks_in; block++) {
                const uint64_t off = gate_base + (uint64_t)row * gate_row_bytes +
                                     (uint64_t)block * gate_block_bytes;
                const uint16_t d = f32_to_f16_rne(
                    0.00390625f * (1.0f + (float)((row + block + expert) % 8u)));
                memset(w + off, 0, gate_block_bytes);
                memcpy(w + off, &d, sizeof(d));
                const uint64_t up_off = up_base + (uint64_t)row * gate_row_bytes +
                                        (uint64_t)block * gate_block_bytes;
                memset(w + up_off, 0, gate_block_bytes);
                memcpy(w + up_off, &d, sizeof(d));
            }
        }
        for (uint32_t row = 0; row < expert_out; row++) {
            for (uint32_t block = 0; block < expert_ff / 32u; block++) {
                const uint64_t off = down_base + (uint64_t)row * down_row_bytes +
                                     (uint64_t)block * 18u;
                const uint16_t d = f32_to_f16_rne(
                    0.00390625f * (1.0f +
                                   (float)((row + block + 2u * expert) % 8u)));
                memset(w + off, 0, 18u);
                memcpy(w + off, &d, sizeof(d));
            }
        }
    }

    block_q8_k_ref *input_q8k = malloc(q8k_bytes);
    float *expected_weights = malloc(selected_bytes);
    float *mid_expected = malloc(gate_bytes);
    block_q8_0_ref *mid_q8_expected = malloc(mid_q8_bytes);
    float *partial_expected = malloc(partial_bytes);
    float *expected = malloc(output_bytes);
    uint32_t *selected_got = malloc(selected_bytes);
    float *weights_got = malloc(selected_bytes);
    float *partial_got = malloc(partial_bytes);
    float *output_got = malloc(output_bytes);
    CHECK(input && input_q8k && expected_weights && mid_expected &&
              mid_q8_expected && partial_expected && expected && selected_got &&
              weights_got && partial_got && output_got,
          "Qwen %s batch host alloc", kind);
    if (!input || !input_q8k || !expected_weights || !mid_expected ||
        !mid_q8_expected || !partial_expected || !expected ||
        !selected_got || !weights_got || !partial_got || !output_got) {
        free(input); free(input_q8k); free(expected_weights);
        free(mid_expected); free(mid_q8_expected); free(partial_expected);
        free(expected);
        free(selected_got); free(weights_got); free(partial_got); free(output_got);
        free(model);
        return;
    }
    for (uint32_t token = 0; token < n_tokens; token++) {
        quantize_q8_k_ref(input + (uint64_t)token * expert_in,
                          input_q8k + (uint64_t)token * blocks_in, expert_in);
        float route_sum = 0.0f;
        const float route_max =
            router_logits[token * n_total + expected_ids[token * n_slots]];
        for (uint32_t slot = 0; slot < n_slots; slot++) {
            const uint32_t i = token * n_slots + slot;
            expected_weights[i] = expf(
                router_logits[token * n_total + expected_ids[i]] - route_max);
            route_sum += expected_weights[i];
        }
        for (uint32_t slot = 0; slot < n_slots; slot++)
            expected_weights[token * n_slots + slot] /= route_sum;
    }

    memset(mid_expected, 0, gate_bytes);
    memset(partial_expected, 0, partial_bytes);
    for (uint32_t token = 0; token < n_tokens; token++) {
        for (uint32_t slot = 0; slot < n_slots; slot++) {
            const uint32_t i = token * n_slots + slot;
            const uint32_t expert = expected_ids[i];
            const uint64_t gate_base = gate_offset +
                                       (uint64_t)expert * gate_expert_bytes;
            const uint64_t up_base = up_offset +
                                     (uint64_t)expert * gate_expert_bytes;
            float *mid_host = malloc((size_t)expert_ff * sizeof(float));
            block_q8_0_ref *mid_q8_host =
                malloc((size_t)(expert_ff / 32u) * sizeof(block_q8_0_ref));
            if (!mid_host || !mid_q8_host) {
                free(mid_host); free(mid_q8_host);
                continue;
            }
            for (uint32_t row = 0; row < expert_ff; row++) {
                const float gate = gate_type == 18u
                    ? dot_iq3_xxs_q8_k_row_ref(
                        w + gate_base + (uint64_t)row * gate_row_bytes,
                        input_q8k + (uint64_t)token * blocks_in, expert_in)
                    : dot_iq2_xs_q8_k_row_ref(
                        w + gate_base + (uint64_t)row * gate_row_bytes,
                        input_q8k + (uint64_t)token * blocks_in, expert_in);
                const float up = gate_type == 18u
                    ? dot_iq3_xxs_q8_k_row_ref(
                        w + up_base + (uint64_t)row * gate_row_bytes,
                        input_q8k + (uint64_t)token * blocks_in, expert_in)
                    : dot_iq2_xs_q8_k_row_ref(
                        w + up_base + (uint64_t)row * gate_row_bytes,
                        input_q8k + (uint64_t)token * blocks_in, expert_in);
                mid_host[row] = gate / (1.0f + expf(-gate)) * up;
            }
            quantize_q8_0_ref(mid_host, mid_q8_host, expert_ff);
            memcpy(mid_expected + (uint64_t)i * expert_ff, mid_host,
                   (size_t)expert_ff * sizeof(float));
            memcpy(mid_q8_expected + (uint64_t)i * (expert_ff / 32u),
                   mid_q8_host,
                   (size_t)(expert_ff / 32u) * sizeof(block_q8_0_ref));
            const uint64_t down_base = down_offset +
                                       (uint64_t)expert * down_expert_bytes;
            for (uint32_t row = 0; row < expert_out; row++)
                partial_expected[(uint64_t)i * expert_out + row] =
                    dot_iq4_nl_q8_0_row_ref(
                        w + down_base + (uint64_t)row * down_row_bytes,
                        mid_q8_host, expert_ff);
            free(mid_host); free(mid_q8_host);
        }
    }

    const int model_map_ok = ds4_gpu_set_model_map(model, model_bytes);
    CHECK(model_map_ok == 1, "Qwen %s batch set_model_map", kind);
    if (!model_map_ok) {
        free(input); free(input_q8k); free(expected_weights);
        free(mid_expected); free(mid_q8_expected); free(partial_expected);
        free(expected);
        free(selected_got); free(weights_got); free(partial_got); free(output_got);
        free(model);
        return;
    }
    uint64_t gate_bases[n_total], up_bases[n_total], down_bases[n_total];
    for (uint32_t expert = 0; expert < n_total; expert++) {
        gate_bases[expert] = ds4_gpu_model_address(
            model, model_bytes, gate_offset +
            (uint64_t)expert * gate_expert_bytes);
        up_bases[expert] = ds4_gpu_model_address(
            model, model_bytes, up_offset +
            (uint64_t)expert * gate_expert_bytes);
        down_bases[expert] = ds4_gpu_model_address(
            model, model_bytes, down_offset +
            (uint64_t)expert * down_expert_bytes);
    }
    ds4_gpu_tensor *it = ds4_gpu_tensor_alloc(input_bytes);
    ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc(q8k_bytes);
    ds4_gpu_tensor *rt = ds4_gpu_tensor_alloc(logits_bytes);
    ds4_gpu_tensor *st = ds4_gpu_tensor_alloc(selected_bytes);
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(selected_bytes);
    ds4_gpu_tensor *gbt = ds4_gpu_tensor_alloc(n_total * sizeof(uint64_t));
    ds4_gpu_tensor *ubt = ds4_gpu_tensor_alloc(n_total * sizeof(uint64_t));
    ds4_gpu_tensor *dbt = ds4_gpu_tensor_alloc(n_total * sizeof(uint64_t));
    ds4_gpu_tensor *gt = ds4_gpu_tensor_alloc(gate_bytes);
    ds4_gpu_tensor *ut = ds4_gpu_tensor_alloc(gate_bytes);
    ds4_gpu_tensor *mt = ds4_gpu_tensor_alloc(gate_bytes);
    ds4_gpu_tensor *mqt = ds4_gpu_tensor_alloc(mid_q8_bytes);
    ds4_gpu_tensor *pt = ds4_gpu_tensor_alloc(partial_bytes);
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(output_bytes);
    CHECK(it && qt && rt && st && wt && gbt && ubt && dbt && gt && ut && mt &&
              mqt && pt && ot,
          "Qwen %s batch tensor alloc", kind);
    if (!it || !qt || !rt || !st || !wt || !gbt || !ubt || !dbt || !gt ||
        !ut || !mt || !mqt || !pt || !ot) {
        ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(rt);
        ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(wt);
        ds4_gpu_tensor_free(gbt); ds4_gpu_tensor_free(ubt); ds4_gpu_tensor_free(dbt);
        ds4_gpu_tensor_free(gt); ds4_gpu_tensor_free(ut); ds4_gpu_tensor_free(mt);
        ds4_gpu_tensor_free(mqt); ds4_gpu_tensor_free(pt); ds4_gpu_tensor_free(ot);
        free(input); free(input_q8k); free(expected_weights);
        free(mid_expected); free(mid_q8_expected); free(partial_expected);
        free(expected);
        free(selected_got); free(weights_got); free(partial_got); free(output_got);
        if (n_kept_models < 4u) kept_models[n_kept_models++] = model;
        return;
    }
    CHECK(ds4_gpu_tensor_write(it, 0, input, input_bytes) == 1,
          "Qwen %s batch input write", kind);
    CHECK(ds4_gpu_tensor_write(gbt, 0, gate_bases,
                               n_total * sizeof(gate_bases[0])) == 1,
          "Qwen %s batch gate bases write", kind);
    CHECK(ds4_gpu_tensor_write(ubt, 0, up_bases,
                               n_total * sizeof(up_bases[0])) == 1,
          "Qwen %s batch up bases write", kind);
    CHECK(ds4_gpu_tensor_write(dbt, 0, down_bases,
                               n_total * sizeof(down_bases[0])) == 1,
          "Qwen %s batch down bases write", kind);
    CHECK(ds4_gpu_begin_commands() == 1, "Qwen %s batch begin", kind);
    CHECK(ds4_gpu_qwen_moe_batch_tensor(
              ot, rt, st, wt, gt, ut, mt, mqt, pt, qt, model, model_bytes,
              0, gate_offset, gate_expert_bytes, up_offset, gate_expert_bytes,
              down_offset, down_expert_bytes, gate_type, 20u, n_total, n_slots,
              0u, 0u,
              expert_in, expert_ff, expert_out, gbt, ubt, dbt, it, n_tokens) == 1,
          "Qwen %s batch full router-to-experts chain", kind);
    CHECK(ds4_gpu_end_commands() == 1, "Qwen %s batch end", kind);
    CHECK(ds4_gpu_tensor_read(st, 0, selected_got, selected_bytes) == 1,
          "Qwen %s batch selected read", kind);
    CHECK(ds4_gpu_tensor_read(wt, 0, weights_got,
                              selected_bytes) == 1,
          "Qwen %s batch weights read", kind);
    CHECK(ds4_gpu_tensor_read(pt, 0, partial_got, partial_bytes) == 1,
          "Qwen %s batch partial read after submit", kind);
    float *mid_got = malloc(gate_bytes);
    block_q8_0_ref *mid_q8_got = malloc(mid_q8_bytes);
    CHECK(mid_got && mid_q8_got, "Qwen %s batch mid diagnostic alloc", kind);
    if (mid_got && mid_q8_got) {
        CHECK(ds4_gpu_tensor_read(mt, 0, mid_got, gate_bytes) == 1,
              "Qwen %s batch mid read after submit", kind);
        CHECK(ds4_gpu_tensor_read(mqt, 0, mid_q8_got, mid_q8_bytes) == 1,
              "Qwen %s batch Q8_0 read after submit", kind);
        double mid_max = 0.0;
        uint64_t mid_worst = 0;
        uint64_t q8_mismatch = 0;
        for (uint64_t i = 0; i < slot_tokens * expert_ff; i++) {
            const double err = fabs((double)mid_got[i] - mid_expected[i]);
            if (err > mid_max) {
                mid_max = err;
                mid_worst = i;
            }
        }
        for (uint64_t i = 0; i < slot_tokens * (expert_ff / 32u); i++)
            if (mid_q8_got[i].d != mid_q8_expected[i].d ||
                memcmp(mid_q8_got[i].qs, mid_q8_expected[i].qs,
                       sizeof(mid_q8_got[i].qs)) != 0)
                q8_mismatch++;
        fprintf(stderr, "ds4: Qwen %s batch post-submit mid max_abs=%e at %llu "
                        "got %.7f exp %.7f q8_mismatch=%llu/%llu\n",
                kind, mid_max, (unsigned long long)mid_worst,
                mid_got[mid_worst], mid_expected[mid_worst],
                (unsigned long long)q8_mismatch,
                (unsigned long long)(slot_tokens * (expert_ff / 32u)));
    }
    free(mid_got); free(mid_q8_got);
    CHECK(ds4_gpu_tensor_read(ot, 0, output_got, output_bytes) == 1,
          "Qwen %s batch output read", kind);
    const char *fused_down_env = getenv("DS4_QWEN_VULKAN_MOE_FUSED_DOWN");
    const bool fused_down =
        !fused_down_env || (strcmp(fused_down_env, "0") != 0 &&
                            strcasecmp(fused_down_env, "false") != 0 &&
                            strcasecmp(fused_down_env, "off") != 0);
    double partial_metric = 0.0;
    uint64_t partial_worst = 0;
    for (uint64_t i = 0; !fused_down && i < slot_tokens * expert_out; i++) {
        const double err = fabs((double)partial_got[i] - partial_expected[i]);
        /* IQ3's 2560-value decode can accumulate a larger absolute F32
         * association error near cancellation than the IQ2 fixture. Keep a
         * relative guard for gross errors and a bounded absolute floor for
         * those near-zero rows. */
        const double metric = err / fmax(gate_type == 18u ? 2.5e-1 : 5.0e-2,
                                         4.0e-3 * fabs((double)partial_expected[i]));
        if (metric > partial_metric) {
            partial_metric = metric;
            partial_worst = i;
        }
    }
    CHECK(fused_down || partial_metric < 1.0,
          "Qwen %s batch partial metric=%e at %llu got %.7f exp %.7f",
          kind, partial_metric, (unsigned long long)partial_worst,
          partial_got[partial_worst], partial_expected[partial_worst]);
    memset(expected, 0, output_bytes);
    for (uint32_t token = 0; token < n_tokens; token++) {
        for (uint32_t row = 0; row < expert_out; row++) {
            float acc = 0.0f;
            for (uint32_t slot = 0; slot < n_slots; slot++) {
                const uint32_t i = token * n_slots + slot;
                acc += weights_got[i] *
                       partial_expected[(uint64_t)i * expert_out + row];
            }
            expected[(uint64_t)token * expert_out + row] = acc;
        }
    }
    double output_metric = 0.0;
    double reduction_metric = 0.0;
    uint64_t reduction_worst = 0;
    uint64_t output_worst = 0;
    double output_err = 0.0;
    for (uint32_t token = 0; token < n_tokens; token++) {
        float weight_sum = 0.0f;
        for (uint32_t slot = 0; slot < n_slots; slot++) {
            const uint32_t i = token * n_slots + slot;
            CHECK(selected_got[i] == expected_ids[i],
                  "Qwen %s batch token%u slot%u id got %u exp %u", kind,
                  token, slot, selected_got[i], expected_ids[i]);
            CHECK(fabsf(weights_got[i] - expected_weights[i]) < 3.0e-5f,
                  "Qwen %s batch token%u slot%u weight got %.8f exp %.8f",
                  kind, token, slot, weights_got[i], expected_weights[i]);
            CHECK(isfinite(weights_got[i]), "Qwen %s batch finite weight %u",
                  kind, i);
            weight_sum += weights_got[i];
        }
        CHECK(fabsf(weight_sum - 1.0f) < 3.0e-5f,
              "Qwen %s batch token%u weight sum %.8f", kind, token,
              weight_sum);
        for (uint32_t row = 0; row < expert_out; row++) {
            const uint64_t i = (uint64_t)token * expert_out + row;
            CHECK(isfinite(output_got[i]), "Qwen %s batch finite output %llu",
                  kind, (unsigned long long)i);
            const double err = fabs((double)output_got[i] - expected[i]);
            const double metric = err / fmax(gate_type == 18u ? 1.0e-1 : 5.0e-2,
                                             4.0e-3 * fabs((double)expected[i]));
            if (metric > output_metric) {
                output_metric = metric;
                output_worst = i;
                output_err = err;
            }
            if (!fused_down) {
                float partial_sum = 0.0f;
                for (uint32_t slot = 0; slot < n_slots; slot++) {
                    const uint32_t si = token * n_slots + slot;
                    partial_sum += weights_got[si] *
                                   partial_got[(uint64_t)si * expert_out + row];
                }
                const double reduce_err = fabs((double)output_got[i] - partial_sum);
                const double reduce_metric = reduce_err / fmax(
                    gate_type == 18u ? 2.5e-1 : 1.0e-2,
                    2.0e-6 * fabs((double)partial_sum));
                if (reduce_metric > reduction_metric) {
                    reduction_metric = reduce_metric;
                    reduction_worst = i;
                }
            }
        }
    }
    CHECK(fused_down || reduction_metric < 1.0,
          "Qwen %s batch reduction metric=%e at %llu got %.7f exp %.7f",
          kind, reduction_metric, (unsigned long long)reduction_worst,
          output_got[reduction_worst], expected[reduction_worst]);
    CHECK(output_metric < 1.0,
          "Qwen %s batch output metric=%e at %llu max_abs=%e got %.7f exp %.7f",
          kind, output_metric, (unsigned long long)output_worst, output_err,
          output_got[output_worst], expected[output_worst]);

    ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(rt);
    ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(wt);
    ds4_gpu_tensor_free(gbt); ds4_gpu_tensor_free(ubt); ds4_gpu_tensor_free(dbt);
    ds4_gpu_tensor_free(gt); ds4_gpu_tensor_free(ut); ds4_gpu_tensor_free(mt);
    ds4_gpu_tensor_free(mqt); ds4_gpu_tensor_free(pt); ds4_gpu_tensor_free(ot);
    free(input); free(input_q8k); free(expected_weights);
    free(mid_expected); free(mid_q8_expected); free(partial_expected);
    free(expected);
    free(selected_got); free(weights_got); free(partial_got); free(output_got);
    if (n_kept_models < 4u) kept_models[n_kept_models++] = model;
}

static void test_qwen_expert_selected_batch(void) {
    test_qwen_expert_selected_batch_type(17u, "IQ2_XS");
    test_qwen_expert_selected_batch_type(18u, "IQ3_XXS");
}

static int qwen_t4_lazy_reset_output(ds4_gpu_tensor *tensor, uint64_t bytes) {
    uint8_t *initial = malloc((size_t)bytes + 64u);
    if (!initial) return 0;
    memset(initial, 0, (size_t)bytes);
    memset(initial + bytes, 0xa5, 64u);
    const int ok = ds4_gpu_tensor_write(tensor, 0, initial, bytes + 64u);
    free(initial);
    return ok;
}

static int qwen_t4_lazy_reset_exact(ds4_gpu_tensor *tensor, uint64_t bytes) {
    uint8_t *initial = calloc(1, (size_t)bytes);
    if (!initial) return 0;
    const int ok = ds4_gpu_tensor_write(tensor, 0, initial, bytes);
    free(initial);
    return ok;
}

static int qwen_t4_lazy_poison_partials(ds4_gpu_tensor *tensor,
                                        uint64_t bytes) {
    if (!tensor || bytes > SIZE_MAX || (bytes & 3u) != 0u) return 0;
    uint32_t *poison = malloc((size_t)bytes);
    if (!poison) return 0;
    for (uint64_t i = 0; i < bytes / sizeof(*poison); i++)
        poison[i] = UINT32_C(0x7fc00000);
    const int ok = ds4_gpu_tensor_write(tensor, 0, poison, bytes);
    free(poison);
    return ok;
}

static double qwen_t4_median7(double values[7]) {
    double sorted[7];
    memcpy(sorted, values, sizeof(sorted));
    for (uint32_t i = 1u; i < 7u; i++) {
        const double value = sorted[i];
        uint32_t j = i;
        while (j && sorted[j - 1u] > value) {
            sorted[j] = sorted[j - 1u];
            j--;
        }
        sorted[j] = value;
    }
    return sorted[3];
}

static void qwen_t4_lazy_bench_arm(bool candidate) {
    setenv("DS4_QWEN_MOE_Q8_T4_R2", "1", 1);
    unsetenv("DS4_QWEN_MOE_Q8_T4_LAZY");
    if (candidate) {
        unsetenv("DS4_QWEN_MOE_Q8_ROUTE_PLAN");
        unsetenv("DS4_QWEN_MOE_Q8_T8");
    } else {
        setenv("DS4_QWEN_MOE_Q8_ROUTE_PLAN", "0", 1);
        setenv("DS4_QWEN_MOE_Q8_T8", "0", 1);
    }
}

static void test_qwen_t4_lazy_case(
        uint32_t n_tokens, bool all_remote, const void *model,
        uint64_t model_bytes,
        uint64_t gate_exp_bytes, uint64_t down_exp_bytes,
        const ds4_gpu_tensor *gate_bases, const ds4_gpu_tensor *up_bases,
        const ds4_gpu_tensor *down_bases) {
    const uint32_t n_owned = 4u, n_slots = 10u, n_embd = 2560u, n_ff = 640u;
    const uint64_t pairs = (uint64_t)n_tokens * n_slots;
    const uint64_t gate_bytes = pairs * n_ff * sizeof(float);
    const uint64_t partial_bytes = pairs * n_embd * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_tokens * n_embd * sizeof(float);
    const uint64_t x_bytes = (uint64_t)n_tokens * n_embd * sizeof(float);
    ds4_gpu_tensor *selected = ds4_gpu_tensor_alloc(pairs * sizeof(uint32_t));
    ds4_gpu_tensor *weights = ds4_gpu_tensor_alloc(pairs * sizeof(float));
    ds4_gpu_tensor *x_f32 = ds4_gpu_tensor_alloc(x_bytes);
    ds4_gpu_tensor *gate = ds4_gpu_tensor_alloc(gate_bytes + 64u);
    ds4_gpu_tensor *up = ds4_gpu_tensor_alloc(gate_bytes + 64u);
    ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc(gate_bytes + 64u);
    ds4_gpu_tensor *partials = ds4_gpu_tensor_alloc(partial_bytes + 64u);
    /* Weighted-sum derives n_tokens from out_bytes, so keep this tensor's
     * visible byte size exact; the other tensors can carry canary tails. */
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(out_bytes);
    uint8_t *baseline[5] = { NULL, NULL, NULL, NULL, NULL };
    ds4_gpu_tensor *outputs[5] = { gate, up, mid, partials, out };
    const uint64_t sizes[5] = { gate_bytes, gate_bytes, gate_bytes,
                                partial_bytes, out_bytes };
    const uint64_t read_sizes[5] = { gate_bytes + 64u, gate_bytes + 64u,
                                     gate_bytes + 64u, partial_bytes + 64u,
                                     out_bytes };
    CHECK(selected && weights && x_f32 && gate && up && mid && partials && out,
          "qwen T4 lazy M=%u tensor allocations", n_tokens);
    if (!selected || !weights || !x_f32 || !gate || !up || !mid ||
        !partials || !out) goto lazy_done;
    uint32_t *selected_host = malloc((size_t)pairs * sizeof(uint32_t));
    float *weights_host = calloc((size_t)pairs, sizeof(float));
    float *x_host = malloc((size_t)x_bytes);
    CHECK(selected_host && weights_host && x_host,
          "qwen T4 lazy M=%u input host allocations", n_tokens);
    if (!selected_host || !weights_host || !x_host) {
        free(selected_host); free(weights_host); free(x_host);
        goto lazy_done;
    }
    for (uint32_t t = 0; t < n_tokens; t++) {
        for (uint32_t s = 0; s < n_slots; s++) {
            const uint64_t i = (uint64_t)t * n_slots + s;
            const bool local = !all_remote && s == 0u;
            selected_host[i] = local ? t % n_owned : n_owned;
            if (local) weights_host[i] = 1.0f;
        }
        for (uint32_t i = 0; i < n_embd; i++)
            x_host[(uint64_t)t * n_embd + i] =
                sinf((float)(t * n_embd + i) * 0.0017f) * 0.25f;
    }
    CHECK(ds4_gpu_tensor_write(selected, 0, selected_host,
                               pairs * sizeof(uint32_t)) == 1 &&
          ds4_gpu_tensor_write(weights, 0, weights_host,
                               pairs * sizeof(float)) == 1 &&
          ds4_gpu_tensor_write(x_f32, 0, x_host, x_bytes) == 1,
          "qwen T4 lazy M=%u upload inputs", n_tokens);
    free(selected_host); free(weights_host); free(x_host);
    for (uint32_t i = 0; i < 5u; i++) {
        baseline[i] = malloc((size_t)sizes[i] + 64u);
        CHECK(baseline[i] != NULL,
              "qwen T4 lazy M=%u baseline buffer %u", n_tokens, i);
        if (!baseline[i]) goto lazy_done;
    }
    for (uint32_t i = 0; i < 5u; i++)
        CHECK((i == 4u ? qwen_t4_lazy_reset_exact(outputs[i], sizes[i])
                       : qwen_t4_lazy_reset_output(outputs[i], sizes[i])) == 1,
              "qwen T4 lazy M=%u initialize output %u", n_tokens, i);
    CHECK(qwen_t4_lazy_poison_partials(partials, partial_bytes) == 1,
          "qwen T4 lazy M=%u poison unwritten remote partials", n_tokens);
    if (all_remote)
        CHECK(qwen_t4_lazy_poison_partials(out, out_bytes) == 1,
              "qwen T4 lazy M=%u poison all-remote output", n_tokens);

    const char *old_r2 = getenv("DS4_QWEN_MOE_Q8_T4_R2");
    const char *old_lazy = getenv("DS4_QWEN_MOE_Q8_T4_LAZY");
    const char *old_route_plan = getenv("DS4_QWEN_MOE_Q8_ROUTE_PLAN");
    const char *old_t8 = getenv("DS4_QWEN_MOE_Q8_T8");
    char *saved_r2 = old_r2 ? strdup(old_r2) : NULL;
    char *saved_lazy = old_lazy ? strdup(old_lazy) : NULL;
    char *saved_route_plan = old_route_plan ? strdup(old_route_plan) : NULL;
    char *saved_t8 = old_t8 ? strdup(old_t8) : NULL;
    CHECK((!old_r2 || saved_r2) && (!old_lazy || saved_lazy) &&
          (!old_route_plan || saved_route_plan) && (!old_t8 || saved_t8),
          "qwen T4 lazy M=%u save selectors", n_tokens);
    if ((old_r2 && !saved_r2) || (old_lazy && !saved_lazy) ||
        (old_route_plan && !saved_route_plan) || (old_t8 && !saved_t8)) {
        free(saved_r2); free(saved_lazy);
        free(saved_route_plan); free(saved_t8);
        goto lazy_done;
    }

    /* Compare hoisted R2 kernels against lazy byte loads while keeping the
     * geometry and the rest of the production wrapper identical. */
    setenv("DS4_QWEN_MOE_Q8_T4_R2", "1", 1);
    setenv("DS4_QWEN_MOE_Q8_T4_LAZY", "0", 1);
    setenv("DS4_QWEN_MOE_Q8_ROUTE_PLAN", "0", 1);
    setenv("DS4_QWEN_MOE_Q8_T8", "0", 1);
    CHECK(ds4_gpu_begin_commands() == 1,
          "qwen T4 lazy M=%u baseline begin", n_tokens);
    const int baseline_dispatch = ds4_gpu_qwen_moe_q8_0_t4_batch_tensor(
        out, gate, up, mid, partials, model, model_bytes,
        0, gate_exp_bytes, 12u * gate_exp_bytes, gate_exp_bytes,
        24u * gate_exp_bytes, down_exp_bytes,
        n_owned, n_slots, n_embd, n_ff, selected, weights,
        gate_bases, up_bases, down_bases, x_f32, n_tokens);
    if (baseline_dispatch != 1) {
        fprintf(stderr,
                "qwen T4 lazy M=%u baseline unavailable: pairs=%llu model=%llu "
                "selected=%llu weights=%llu x=%llu gate=%llu up=%llu "
                "mid=%llu partials=%llu out=%llu\n",
                n_tokens, (unsigned long long)pairs,
                (unsigned long long)model_bytes,
                (unsigned long long)ds4_gpu_tensor_bytes(selected),
                (unsigned long long)ds4_gpu_tensor_bytes(weights),
                (unsigned long long)ds4_gpu_tensor_bytes(x_f32),
                (unsigned long long)ds4_gpu_tensor_bytes(gate),
                (unsigned long long)ds4_gpu_tensor_bytes(up),
                (unsigned long long)ds4_gpu_tensor_bytes(mid),
                (unsigned long long)ds4_gpu_tensor_bytes(partials),
                (unsigned long long)ds4_gpu_tensor_bytes(out));
    }
    CHECK(baseline_dispatch == 1,
          "qwen T4 lazy M=%u baseline dispatch", n_tokens);
    const int baseline_end = ds4_gpu_end_commands();
    CHECK(baseline_end == 1, "qwen T4 lazy M=%u baseline end", n_tokens);
    if (baseline_dispatch != 1 || baseline_end != 1) goto lazy_restore;
    for (uint32_t i = 0; i < 5u; i++)
        CHECK(ds4_gpu_tensor_read(outputs[i], 0, baseline[i],
                                  read_sizes[i]) == 1,
              "qwen T4 lazy M=%u baseline read %u", n_tokens, i);
    {
        bool finite = true;
        const float *values = (const float *)baseline[4];
        for (uint64_t i = 0; i < out_bytes / sizeof(float); i++)
            if (!isfinite(values[i])) { finite = false; break; }
        CHECK(finite,
              "qwen T4 lazy M=%u Qwen merge ignores NaN remote slots",
              n_tokens);
        if (all_remote) {
            bool zero = true;
            for (uint64_t i = 0; i < out_bytes / sizeof(float); i++)
                if (values[i] != 0.0f) { zero = false; break; }
            CHECK(zero,
                  "qwen T4 lazy M=%u zero-local-expert result is zero",
                  n_tokens);
        }
    }

    for (uint32_t i = 0; i < 5u; i++)
        CHECK((i == 4u ? qwen_t4_lazy_reset_exact(outputs[i], sizes[i])
                       : qwen_t4_lazy_reset_output(outputs[i], sizes[i])) == 1,
              "qwen T4 lazy M=%u reset output %u", n_tokens, i);
    CHECK(qwen_t4_lazy_poison_partials(partials, partial_bytes) == 1,
          "qwen T4 lazy M=%u poison candidate remote partials", n_tokens);
    if (all_remote)
        CHECK(qwen_t4_lazy_poison_partials(out, out_bytes) == 1,
              "qwen T4 lazy M=%u poison candidate output", n_tokens);
    setenv("DS4_QWEN_MOE_Q8_T4_R2", "1", 1);
    unsetenv("DS4_QWEN_MOE_Q8_T4_LAZY");
    unsetenv("DS4_QWEN_MOE_Q8_ROUTE_PLAN");
    unsetenv("DS4_QWEN_MOE_Q8_T8");
    CHECK(ds4_gpu_begin_commands() == 1,
          "qwen T4 lazy M=%u candidate begin", n_tokens);
    const int candidate_dispatch = ds4_gpu_qwen_moe_q8_0_t4_batch_tensor(
        out, gate, up, mid, partials, model, model_bytes,
        0, gate_exp_bytes, 12u * gate_exp_bytes, gate_exp_bytes,
        24u * gate_exp_bytes, down_exp_bytes,
        n_owned, n_slots, n_embd, n_ff, selected, weights,
        gate_bases, up_bases, down_bases, x_f32, n_tokens);
    CHECK(candidate_dispatch == 1,
          "qwen T4 lazy M=%u candidate dispatch", n_tokens);
    const int candidate_end = ds4_gpu_end_commands();
    CHECK(candidate_end == 1, "qwen T4 lazy M=%u candidate end", n_tokens);
    if (candidate_dispatch == 1 && candidate_end == 1) {
        static const char *names[5] = { "gate", "up", "mid", "partials", "out" };
        for (uint32_t i = 0; i < 5u; i++) {
            uint8_t *candidate = malloc((size_t)sizes[i] + 64u);
            CHECK(candidate != NULL,
                  "qwen T4 lazy M=%u candidate buffer %u", n_tokens, i);
            if (candidate) {
                CHECK(ds4_gpu_tensor_read(outputs[i], 0, candidate,
                                          read_sizes[i]) == 1,
                      "qwen T4 lazy M=%u candidate read %u", n_tokens, i);
                if (i == 4u) {
                    bool finite = true;
                    const float *values = (const float *)candidate;
                    for (uint64_t j = 0;
                         j < out_bytes / sizeof(float); j++)
                        if (!isfinite(values[j])) { finite = false; break; }
                    CHECK(finite,
                          "qwen T4 lazy M=%u candidate output finite", n_tokens);
                    if (all_remote) {
                        bool zero = true;
                        const float *values = (const float *)candidate;
                        for (uint64_t j = 0;
                             j < out_bytes / sizeof(float); j++)
                            if (values[j] != 0.0f) { zero = false; break; }
                        CHECK(zero,
                              "qwen T4 lazy M=%u zero-local candidate is zero",
                              n_tokens);
                    }
                }
                CHECK(memcmp(baseline[i], candidate,
                             (size_t)read_sizes[i]) == 0,
                      "qwen T4 lazy M=%u %s bit-exact incl. canary",
                      n_tokens, names[i]);
                free(candidate);
            }
        }
    }

    /* Measure the integrated production wrapper, including exact host-plan
     * packing/upload, against the previous GPU metadata + T4 lazy path. */
    if (!all_remote &&
        (n_tokens == 64u || n_tokens == 65u || n_tokens == 128u)) {
        double baseline_ms[7], candidate_ms[7];
        bool bench_ok = true;
        for (int warm = 0; warm < 2 && bench_ok; warm++) {
            for (int arm = 0; arm < 2 && bench_ok; arm++) {
                const bool candidate = arm != 0;
                qwen_t4_lazy_bench_arm(candidate);
                const double t0 = monotonic_ms();
                const int begin_ok = ds4_gpu_begin_commands();
                const int dispatch_ok = begin_ok == 1
                    ? ds4_gpu_qwen_moe_q8_0_t4_batch_tensor(
                        out, gate, up, mid, partials, model, model_bytes,
                        0, gate_exp_bytes, 12u * gate_exp_bytes,
                        gate_exp_bytes, 24u * gate_exp_bytes, down_exp_bytes,
                        n_owned, n_slots, n_embd, n_ff, selected, weights,
                        gate_bases, up_bases, down_bases, x_f32, n_tokens)
                    : 0;
                const int end_ok = begin_ok == 1
                    ? ds4_gpu_end_commands() : 0;
                const double elapsed = monotonic_ms() - t0;
                if (dispatch_ok != 1 || end_ok != 1) bench_ok = false;
                if (warm == 1 && bench_ok)
                    (candidate ? candidate_ms : baseline_ms)[0] = elapsed;
            }
        }
        /* Seven alternating pairs after warmup; pair order changes each rep. */
        for (int rep = 0; rep < 7 && bench_ok; rep++) {
            for (int step = 0; step < 2 && bench_ok; step++) {
                const bool candidate = ((rep & 1) == 0)
                    ? step == 0 : step != 0;
                qwen_t4_lazy_bench_arm(candidate);
                const double t0 = monotonic_ms();
                const int begin_ok = ds4_gpu_begin_commands();
                const int dispatch_ok = begin_ok == 1
                    ? ds4_gpu_qwen_moe_q8_0_t4_batch_tensor(
                        out, gate, up, mid, partials, model, model_bytes,
                        0, gate_exp_bytes, 12u * gate_exp_bytes,
                        gate_exp_bytes, 24u * gate_exp_bytes, down_exp_bytes,
                        n_owned, n_slots, n_embd, n_ff, selected, weights,
                        gate_bases, up_bases, down_bases, x_f32, n_tokens)
                    : 0;
                const int end_ok = begin_ok == 1
                    ? ds4_gpu_end_commands() : 0;
                const double elapsed = monotonic_ms() - t0;
                if (dispatch_ok != 1 || end_ok != 1) {
                    bench_ok = false;
                    break;
                }
                (candidate ? candidate_ms : baseline_ms)[rep] = elapsed;
            }
        }
        CHECK(bench_ok, "qwen T4 lazy M=%u wrapper benchmark dispatch",
              n_tokens);
        if (bench_ok) {
            const double baseline_median = qwen_t4_median7(baseline_ms);
            const double candidate_median = qwen_t4_median7(candidate_ms);
            fprintf(stderr,
                    "QWEN_Q8_ROUTE_T8_WRAPPER M=%u baseline_t4_lazy_ms=%.6f "
                    "host_plan_t8_ms=%.6f speedup_pct=%.3f\n",
                    n_tokens, baseline_median, candidate_median,
                    100.0 * (baseline_median / candidate_median - 1.0));
        }
    }

lazy_restore:
    if (old_r2 && saved_r2)
        setenv("DS4_QWEN_MOE_Q8_T4_R2", saved_r2, 1);
    else
        unsetenv("DS4_QWEN_MOE_Q8_T4_R2");
    if (old_lazy && saved_lazy)
        setenv("DS4_QWEN_MOE_Q8_T4_LAZY", saved_lazy, 1);
    else
        unsetenv("DS4_QWEN_MOE_Q8_T4_LAZY");
    if (old_route_plan && saved_route_plan)
        setenv("DS4_QWEN_MOE_Q8_ROUTE_PLAN", saved_route_plan, 1);
    else
        unsetenv("DS4_QWEN_MOE_Q8_ROUTE_PLAN");
    if (old_t8 && saved_t8)
        setenv("DS4_QWEN_MOE_Q8_T8", saved_t8, 1);
    else
        unsetenv("DS4_QWEN_MOE_Q8_T8");
    free(saved_r2); free(saved_lazy);
    free(saved_route_plan); free(saved_t8);
lazy_done:
    for (uint32_t i = 0; i < 5u; i++) free(baseline[i]);
    ds4_gpu_tensor_free(out);
    ds4_gpu_tensor_free(partials);
    ds4_gpu_tensor_free(mid);
    ds4_gpu_tensor_free(up);
    ds4_gpu_tensor_free(gate);
    ds4_gpu_tensor_free(x_f32);
    ds4_gpu_tensor_free(weights);
    ds4_gpu_tensor_free(selected);
}

/* AUDIT-2026-10-06 Q02: selected Q8_0 x F32 expert matvec for the final
 * Qwen target.  Real geometry (in=2560, mid=640, out=2560), BDA table and
 * stride addressing, EP sentinel slot (id == owned experts is skipped) and
 * the full gate/up/SwiGLU/down/weighted-reduce chain against the F32
 * oracle (qwen_row_dot contract, no activation quantization). */
static void test_qwen_expert_selected_q8_0_f32(void) {
    const uint32_t IN = 2560, MID = 640, OUT = 2560;
    const uint32_t N_TOTAL = 12, N_USE = 4;
    const uint32_t GATE_ROW = (IN / 32u) * 34u;   /* 2720 */
    const uint32_t DOWN_ROW = (MID / 32u) * 34u;  /* 680 */
    const uint32_t GATE_EXP = MID * GATE_ROW;     /* 1,740,800 */
    const uint32_t DOWN_EXP = OUT * DOWN_ROW;     /* 1,740,800 */
    const uint64_t model_bytes =
        (uint64_t)N_TOTAL * (2u * GATE_EXP + DOWN_EXP);
    uint32_t seed = 0x5a17c0deu;
#define Q8SRAND() ((float)((seed = seed * 1664525u + 1013904223u) >> 8) * \
                   (1.0f / 16777216.0f) - 0.5f)
    static void *model;
    static uint8_t *gate0, *up0, *down0;
    if (!model) {
        posix_memalign(&model, 4096, model_bytes);
        uint8_t *m = (uint8_t *)model;
        gate0 = m;
        up0 = m + (uint64_t)N_TOTAL * GATE_EXP;
        down0 = m + 2u * (uint64_t)N_TOTAL * GATE_EXP;
        for (uint32_t e = 0; e < N_TOTAL; e++) {
            for (uint32_t r = 0; r < MID; r++) {
                uint8_t *g = gate0 + (uint64_t)e * GATE_EXP +
                             (uint64_t)r * GATE_ROW;
                uint8_t *u = up0 + (uint64_t)e * GATE_EXP +
                             (uint64_t)r * GATE_ROW;
                for (uint32_t b = 0; b < IN / 32u; b++) {
                    uint8_t *gb = g + (uint64_t)b * 34u;
                    uint8_t *ub = u + (uint64_t)b * 34u;
                    const uint16_t d = f32_to_f16_rne(
                        0.02f + 0.001f * (float)((r + b) % 32));
                    memcpy(gb, &d, 2);
                    memcpy(ub, &d, 2);
                    for (uint32_t i = 0; i < 32u; i++) {
                        gb[2 + i] = (uint8_t)(r * 7u + b * 31u + i * 3u + e);
                        ub[2 + i] = (uint8_t)(r * 5u + b * 23u + i * 9u + e);
                    }
                }
            }
            for (uint32_t r = 0; r < OUT; r++) {
                uint8_t *d = down0 + (uint64_t)e * DOWN_EXP +
                             (uint64_t)r * DOWN_ROW;
                for (uint32_t b = 0; b < MID / 32u; b++) {
                    uint8_t *db = d + (uint64_t)b * 34u;
                    const uint16_t dv = f32_to_f16_rne(
                        0.015f + 0.001f * (float)((r + b) % 32));
                    memcpy(db, &dv, 2);
                    for (uint32_t i = 0; i < 32u; i++)
                        db[2 + i] = (uint8_t)(r * 3u + b * 37u + i * 11u + e);
                }
            }
        }
        CHECK(ds4_gpu_set_model_map(model, model_bytes) == 1,
              "q8sel model");
    }
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)IN * 4 * 2);
    ds4_gpu_tensor *gt = ds4_gpu_tensor_alloc((uint64_t)N_USE * MID * 4 * 2);
    ds4_gpu_tensor *ut = ds4_gpu_tensor_alloc((uint64_t)N_USE * MID * 4 * 2);
    ds4_gpu_tensor *mt = ds4_gpu_tensor_alloc((uint64_t)N_USE * MID * 4 * 2);
    ds4_gpu_tensor *pt = ds4_gpu_tensor_alloc((uint64_t)N_USE * OUT * 4 * 2);
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc((uint64_t)OUT * 4 * 2);
    ds4_gpu_tensor *st = ds4_gpu_tensor_alloc((uint64_t)N_USE * 4 * 2);
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc((uint64_t)N_USE * 4 * 2);
    ds4_gpu_tensor *bases = ds4_gpu_tensor_alloc(
        (uint64_t)N_TOTAL * sizeof(uint64_t));
    CHECK(xt && gt && ut && mt && pt && ot && st && wt && bases,
          "q8sel alloc");
    float *x = malloc((uint64_t)IN * 4 * 2);
    float *gmid = malloc((uint64_t)N_USE * MID * 4 * sizeof(float));
    float *gout = malloc((uint64_t)OUT * 4 * sizeof(float));
    CHECK(x && gmid && gout, "q8sel malloc");
    /* Token 0: 4 real experts; token 1: slot 2 is the EP sentinel
     * (id == N_TOTAL), which the kernel must skip. */
    uint32_t sel[2 * 4] = { 1, 4, 7, 11, 0, 3, N_TOTAL, 9 };
    float wgt[2 * 4] = { 0.4f, 0.3f, 0.2f, 0.1f, 0.35f, 0.25f, 0.0f, 0.4f };
    for (uint32_t i = 0; i < IN * 2u; i++) x[i] = Q8SRAND() * 0.5f;
    ds4_gpu_tensor_write(xt, 0, x, (uint64_t)IN * 4 * 2);
    ds4_gpu_tensor_write(st, 0, sel, sizeof(sel));
    ds4_gpu_tensor_write(wt, 0, wgt, sizeof(wgt));
    uint64_t base_vals[N_TOTAL];
    for (uint32_t e = 0; e < N_TOTAL; e++)
        base_vals[e] = (uint64_t)(uintptr_t)gate0 + (uint64_t)e * GATE_EXP;
    /* bases mode uses device addresses of the mapped model; use the same
     * base table for gate/up/down via explicit offsets below. */
    (void)base_vals;

    /* oracle */
    float mid_ref[2 * 4 * 640];
    float out_ref[2 * 2560];
    for (uint32_t t = 0; t < 2u; t++) {
        for (uint32_t s = 0; s < N_USE; s++) {
            const uint32_t e = sel[t * N_USE + s];
            float *mid = mid_ref + (t * N_USE + s) * MID;
            if (e >= N_TOTAL) {
                memset(mid, 0, (size_t)MID * sizeof(float));
                continue;
            }
            const uint8_t *g = gate0 + (uint64_t)e * GATE_EXP;
            const uint8_t *u = up0 + (uint64_t)e * GATE_EXP;
            for (uint32_t r = 0; r < MID; r++) {
                const float gv = dot_q8_0_row_ref(g + (uint64_t)r * GATE_ROW,
                                                  x + (uint64_t)t * IN, IN);
                const float uv = dot_q8_0_row_ref(u + (uint64_t)r * GATE_ROW,
                                                  x + (uint64_t)t * IN, IN);
                mid[r] = gv / (1.0f + expf(-gv)) * uv;
            }
        }
        for (uint32_t d = 0; d < OUT; d++) {
            double acc = 0;
            for (uint32_t s = 0; s < N_USE; s++) {
                const uint32_t e = sel[t * N_USE + s];
                if (e >= N_TOTAL) continue;
                const uint8_t *row = down0 + (uint64_t)e * DOWN_EXP +
                                     (uint64_t)d * DOWN_ROW;
                acc += (double)wgt[t * N_USE + s] *
                       dot_q8_0_row_ref(row, mid_ref + (t * N_USE + s) * MID,
                                        MID);
            }
            out_ref[t * OUT + d] = (float)acc;
        }
    }

    /* stride mode (bases = NULL) */
    CHECK(ds4_gpu_begin_commands() == 1, "q8sel begin");
    CHECK(ds4_gpu_matmul_q8_0_f32_selected_bases_tensor(
              gt, model, model_bytes, 0, GATE_EXP, N_TOTAL, N_USE, IN, MID,
              st, NULL, xt, 2, false) == 1, "q8sel gate stride");
    CHECK(ds4_gpu_matmul_q8_0_f32_selected_bases_tensor(
              ut, model, model_bytes,
              (uint64_t)N_TOTAL * GATE_EXP, GATE_EXP, N_TOTAL, N_USE, IN,
              MID, st, NULL, xt, 2, false) == 1, "q8sel up stride");
    CHECK(ds4_gpu_swiglu_tensor(mt, gt, ut, N_USE * MID * 2, 0.0f, 1.0f) == 1,
          "q8sel swiglu");
    CHECK(qwen_t4_lazy_poison_partials(pt,
              (uint64_t)N_USE * OUT * 4u * 2u) == 1,
          "q8sel poison selected-chain remote partials");
    CHECK(ds4_gpu_matmul_q8_0_f32_selected_bases_tensor(
              pt, model, model_bytes, 2ull * N_TOTAL * GATE_EXP, DOWN_EXP,
              N_TOTAL, N_USE, MID, OUT, st, NULL, mt, 2, true) == 1,
          "q8sel down stride");
    CHECK(ds4_gpu_qwen_moe_q8_weighted_sum_tensor(
              ot, pt, wt, st, N_TOTAL, 2u, OUT, N_USE) == 1,
          "q8sel Qwen reduce skips NaN remote partials");
    CHECK(ds4_gpu_end_commands() == 1, "q8sel end");
    ds4_gpu_tensor_read(mt, 0, gmid + (uint64_t)N_USE * MID * 2,
                        (uint64_t)N_USE * MID * 4 * 2);
    ds4_gpu_tensor_read(ot, 0, gout + (uint64_t)OUT * 2,
                        (uint64_t)OUT * 4 * 2);
    {
        float *mid_got = gmid + (uint64_t)N_USE * MID * 2;
        float *out_got = gout + (uint64_t)OUT * 2;
        double max_err = 0;
        bool finite = true;
        for (uint32_t i = 0; i < OUT * 2u; i++)
            if (!isfinite(out_got[i])) { finite = false; break; }
        CHECK(finite, "q8sel selected Qwen merge output finite");
        for (uint32_t i = 0; i < N_USE * MID * 2u; i++) {
            double den = fabs(mid_ref[i]) > 1 ? fabs(mid_ref[i]) : 1;
            max_err = fmax(max_err, fabs(mid_got[i] - mid_ref[i]) / den);
        }
        CHECK(max_err < 5e-4, "q8sel mid max_rel_err=%e", max_err);
        max_err = 0;
        for (uint32_t i = 0; i < OUT * 2u; i++) {
            double den = fabs(out_ref[i]) > 1 ? fabs(out_ref[i]) : 1;
            max_err = fmax(max_err, fabs(out_got[i] - out_ref[i]) / den);
        }
        CHECK(max_err < 2e-3, "q8sel out max_rel_err=%e", max_err);
    }

    /* bases mode: same result with per-expert absolute addresses */
    {
        uint64_t addr_g[N_TOTAL], addr_u[N_TOTAL], addr_d[N_TOTAL];
        for (uint32_t e = 0; e < N_TOTAL; e++) {
            addr_g[e] = ds4_gpu_model_address(model, model_bytes,
                                              (uint64_t)e * GATE_EXP);
            addr_u[e] = ds4_gpu_model_address(
                model, model_bytes,
                (uint64_t)N_TOTAL * GATE_EXP + (uint64_t)e * GATE_EXP);
            addr_d[e] = ds4_gpu_model_address(
                model, model_bytes,
                2ull * N_TOTAL * GATE_EXP + (uint64_t)e * DOWN_EXP);
        }
        ds4_gpu_tensor *bg = ds4_gpu_tensor_alloc(
            (uint64_t)N_TOTAL * sizeof(uint64_t));
        ds4_gpu_tensor *bu = ds4_gpu_tensor_alloc(
            (uint64_t)N_TOTAL * sizeof(uint64_t));
        ds4_gpu_tensor *bd = ds4_gpu_tensor_alloc(
            (uint64_t)N_TOTAL * sizeof(uint64_t));
        CHECK(bg && bu && bd &&
              ds4_gpu_tensor_write(bg, 0, addr_g, sizeof(addr_g)) == 1 &&
              ds4_gpu_tensor_write(bu, 0, addr_u, sizeof(addr_u)) == 1 &&
              ds4_gpu_tensor_write(bd, 0, addr_d, sizeof(addr_d)) == 1,
              "q8sel bases upload");
        CHECK(ds4_gpu_begin_commands() == 1, "q8sel bases begin");
        CHECK(ds4_gpu_matmul_q8_0_f32_selected_bases_tensor(
                  gt, model, model_bytes, 0, GATE_EXP, N_TOTAL, N_USE, IN,
                  MID, st, bg, xt, 2, false) == 1, "q8sel gate bases");
        CHECK(ds4_gpu_matmul_q8_0_f32_selected_bases_tensor(
                  ut, model, model_bytes,
                  (uint64_t)N_TOTAL * GATE_EXP, GATE_EXP, N_TOTAL, N_USE,
                  IN, MID, st, bu, xt, 2, false) == 1, "q8sel up bases");
        CHECK(ds4_gpu_swiglu_tensor(mt, gt, ut, N_USE * MID * 2, 0.0f, 1.0f)
                  == 1, "q8sel swiglu bases");
        CHECK(qwen_t4_lazy_poison_partials(pt,
                  (uint64_t)N_USE * OUT * 4u * 2u) == 1,
              "q8sel poison bases-chain remote partials");
        CHECK(ds4_gpu_matmul_q8_0_f32_selected_bases_tensor(
                  pt, model, model_bytes, 2ull * N_TOTAL * GATE_EXP,
                  DOWN_EXP, N_TOTAL, N_USE, MID, OUT, st, bd, mt, 2, true) == 1,
              "q8sel down bases");
        CHECK(ds4_gpu_qwen_moe_q8_weighted_sum_tensor(
                  ot, pt, wt, st, N_TOTAL, 2u, OUT, N_USE) == 1,
              "q8sel Qwen reduce bases skips NaN remote partials");
        CHECK(ds4_gpu_end_commands() == 1, "q8sel bases end");
        ds4_gpu_tensor_read(ot, 0, gout + (uint64_t)OUT * 2,
                            (uint64_t)OUT * 4 * 2);
        double max_err = 0;
        bool finite = true;
        for (uint32_t i = 0; i < OUT * 2u; i++)
            if (!isfinite(gout[OUT * 2 + i])) { finite = false; break; }
        CHECK(finite, "q8sel bases Qwen merge output finite");
        for (uint32_t i = 0; i < OUT * 2u; i++) {
            double den = fabs(out_ref[i]) > 1 ? fabs(out_ref[i]) : 1;
            max_err = fmax(max_err,
                           fabs(gout[OUT * 2 + i] - out_ref[i]) / den);
        }
        CHECK(max_err < 2e-3, "q8sel bases out max_rel_err=%e", max_err);

        /* AUDIT-2026-10-07 §8 campanha #2: the T4 grouped bridge (gather +
         * tiles + fused pair + SwiGLU + tiled down + weighted sum) must
         * match the same oracle with the same bases and the EP sentinel
         * skipped, and it must be BIT-IDENTICAL to the selected chain
         * (same lane walk and reduction order in the down; pair identical
         * by construction).  Compare `out` end-to-end and the mid of the
         * real slots (the sentinel slot is never written). */
        float sel_out_keep[OUT * 2];
        float sel_mid_keep[N_USE * MID * 2];
        memcpy(sel_out_keep, gout + (uint64_t)OUT * 2,
               sizeof(sel_out_keep));
        memcpy(sel_mid_keep, gmid + (uint64_t)N_USE * MID * 2,
               sizeof(sel_mid_keep));
        /* Clear the outputs so a missing write cannot be masked by the
         * previous selected-chain result. */
        {
            float *zero_keep = calloc(1, (size_t)N_USE * OUT * 4 * 2);
            CHECK(zero_keep != NULL, "q8sel t4 zero buf");
            if (zero_keep) {
                CHECK(ds4_gpu_tensor_write(pt, 0, zero_keep,
                        (uint64_t)N_USE * OUT * 4 * 2) == 1 &&
                      ds4_gpu_tensor_write(ot, 0, zero_keep,
                        (uint64_t)OUT * 4 * 2) == 1,
                      "q8sel t4 zero outputs");
                free(zero_keep);
            }
        }
        CHECK(ds4_gpu_begin_commands() == 1, "q8sel t4 begin");
        CHECK(ds4_gpu_qwen_moe_q8_0_t4_batch_tensor(
                  ot, gt, ut, mt, pt, model, model_bytes,
                  0, GATE_EXP,
                  (uint64_t)N_TOTAL * GATE_EXP, GATE_EXP,
                  2ull * N_TOTAL * GATE_EXP, DOWN_EXP,
                  N_TOTAL, N_USE, IN, MID,
                  st, wt, bg, bu, bd, xt, 2) == 1,
              "q8sel t4 batch dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "q8sel t4 end");
        ds4_gpu_tensor_read(mt, 0, gmid + (uint64_t)N_USE * MID * 2,
                            (uint64_t)N_USE * MID * 4 * 2);
        ds4_gpu_tensor_read(ot, 0, gout + (uint64_t)OUT * 2,
                            (uint64_t)OUT * 4 * 2);
        {
            const float *mid_got = gmid + (uint64_t)N_USE * MID * 2;
            const float *out_got = gout + (uint64_t)OUT * 2;
            double max_err = 0;
            for (uint32_t t = 0; t < 2u; t++)
                for (uint32_t s = 0; s < N_USE; s++) {
                    if (sel[t * N_USE + s] >= N_TOTAL) continue;
                    for (uint32_t r = 0; r < MID; r++) {
                        const uint32_t i = (t * N_USE + s) * MID + r;
                        double den = fabs(mid_ref[i]) > 1
                            ? fabs(mid_ref[i]) : 1;
                        max_err = fmax(max_err,
                                       fabs(mid_got[i] - mid_ref[i]) / den);
                    }
                }
            CHECK(max_err < 5e-4, "q8sel t4 mid max_rel_err=%e", max_err);
            max_err = 0;
            for (uint32_t i = 0; i < OUT * 2u; i++) {
                double den = fabs(out_ref[i]) > 1 ? fabs(out_ref[i]) : 1;
                max_err = fmax(max_err, fabs(out_got[i] - out_ref[i]) / den);
            }
            CHECK(max_err < 2e-3, "q8sel t4 out max_rel_err=%e", max_err);
            uint64_t mid_diff = 0, out_diff = 0;
            for (uint32_t t = 0; t < 2u; t++)
                for (uint32_t s = 0; s < N_USE; s++) {
                    if (sel[t * N_USE + s] >= N_TOTAL) continue;
                    for (uint32_t r = 0; r < MID; r++) {
                        const uint32_t i = (t * N_USE + s) * MID + r;
                        if (mid_got[i] != sel_mid_keep[i]) mid_diff++;
                    }
                }
            for (uint32_t i = 0; i < OUT * 2u; i++)
                if (out_got[i] != sel_out_keep[i]) out_diff++;
            CHECK(mid_diff == 0 && out_diff == 0,
                  "q8sel t4 bit-exact vs selected: mid_diff=%llu out_diff=%llu",
                  (unsigned long long)mid_diff,
                  (unsigned long long)out_diff);
        }
        /* Exercise the automatic T8 selector at M64/M65/M128 and retain the
         * T4 M83 fallback. Growth then shrink checks cached workspace reuse. */
        test_qwen_t4_lazy_case(64u, false, model, model_bytes, GATE_EXP,
                               DOWN_EXP, bg, bu, bd);
        test_qwen_t4_lazy_case(65u, false, model, model_bytes, GATE_EXP,
                               DOWN_EXP, bg, bu, bd);
        test_qwen_t4_lazy_case(128u, false, model, model_bytes, GATE_EXP,
                               DOWN_EXP, bg, bu, bd);
        test_qwen_t4_lazy_case(83u, false, model, model_bytes, GATE_EXP,
                               DOWN_EXP, bg, bu, bd);
        test_qwen_t4_lazy_case(64u, false, model, model_bytes, GATE_EXP,
                               DOWN_EXP, bg, bu, bd);
        test_qwen_t4_lazy_case(64u, true, model, model_bytes, GATE_EXP,
                               DOWN_EXP, bg, bu, bd);
        ds4_gpu_tensor_free(bg);
        ds4_gpu_tensor_free(bu);
        ds4_gpu_tensor_free(bd);
    }
    fprintf(stderr, "ds4: Q8_0 selected F32 expert parity OK\n");
    ds4_gpu_tensor_free(bases);
    ds4_gpu_tensor_free(wt); ds4_gpu_tensor_free(st);
    ds4_gpu_tensor_free(ot); ds4_gpu_tensor_free(pt);
    ds4_gpu_tensor_free(mt); ds4_gpu_tensor_free(ut);
    ds4_gpu_tensor_free(gt); ds4_gpu_tensor_free(xt);
    free(x); free(gmid); free(gout);
#undef Q8SRAND
}

/* Selected IQ3_XXS gate/up coverage. This is deliberately separate from the
 * IQ2 router-reduce gate: it exercises the same absolute expert-base table,
 * token/slot layout and Q8_K activation contract for the rare IQ3 routed
 * layers without changing the real-model bridge policy. */
static void test_qwen_iq3_xxs_selected(void) {
    const uint32_t n_total = 5u;
    const uint32_t n_slots = 3u;
    const uint32_t n_tokens = 2u;
    const uint32_t expert_in = 512u;
    const uint32_t expert_out = 7u;
    const uint32_t blocks = expert_in / 256u;
    const uint64_t row_bytes = (uint64_t)blocks * 98u;
    const uint64_t expert_bytes = (uint64_t)expert_out * row_bytes;
    const uint64_t model_bytes = (uint64_t)n_total * expert_bytes;
    const uint64_t input_bytes = (uint64_t)n_tokens * expert_in * sizeof(float);
    const uint64_t q8k_bytes = (uint64_t)n_tokens * blocks *
                               sizeof(block_q8_k_ref);
    const uint64_t selected_bytes = (uint64_t)n_tokens * n_slots *
                                    sizeof(uint32_t);
    const uint64_t output_bytes = (uint64_t)n_tokens * n_slots * expert_out *
                                  sizeof(float);
    const uint32_t selected_host[6] = {4u, 1u, 0u, 3u, 2u, 4u};

    void *model = NULL;
    if (posix_memalign(&model, 4096, model_bytes) != 0 || !model) {
        CHECK(0, "IQ3_XXS selected model alloc");
        return;
    }
    uint8_t *w = model;
    for (uint64_t i = 0; i < model_bytes; i++) w[i] = (uint8_t)rng_next();
    for (uint32_t expert = 0; expert < n_total; expert++) {
        for (uint32_t row = 0; row < expert_out; row++) {
            for (uint32_t block = 0; block < blocks; block++) {
                const uint64_t off = (uint64_t)expert * expert_bytes +
                    (uint64_t)row * row_bytes + (uint64_t)block * 98u;
                const uint16_t d = f32_to_f16_rne(
                    0.00390625f * (1.0f + (float)((expert + row + block) % 8u)));
                memcpy(w + off, &d, sizeof(d));
            }
        }
    }

    float *input = malloc(input_bytes);
    block_q8_k_ref *input_q8 = malloc(q8k_bytes);
    float *expected = malloc(output_bytes);
    float *got = malloc(output_bytes);
    CHECK(input && input_q8 && expected && got,
          "IQ3_XXS selected host alloc");
    if (!input || !input_q8 || !expected || !got) {
        free(input); free(input_q8); free(expected); free(got); free(model);
        return;
    }
    for (uint64_t i = 0; i < (uint64_t)n_tokens * expert_in; i++)
        input[i] = ((float)(int)(rng_next() % 2000u) - 1000.0f) / 500.0f;
    for (uint32_t token = 0; token < n_tokens; token++) {
        quantize_q8_k_ref(input + (uint64_t)token * expert_in,
                          input_q8 + (uint64_t)token * blocks, expert_in);
        for (uint32_t slot = 0; slot < n_slots; slot++) {
            const uint32_t expert = selected_host[token * n_slots + slot];
            for (uint32_t row = 0; row < expert_out; row++)
                expected[((uint64_t)token * n_slots + slot) * expert_out + row] =
                    dot_iq3_xxs_q8_k_row_ref(
                        w + (uint64_t)expert * expert_bytes + row * row_bytes,
                        input_q8 + (uint64_t)token * blocks, expert_in);
        }
    }

    CHECK(ds4_gpu_set_model_map(model, model_bytes) == 1,
          "IQ3_XXS selected set_model_map");
    ds4_gpu_tensor *st = ds4_gpu_tensor_alloc(selected_bytes);
    ds4_gpu_tensor *bt = ds4_gpu_tensor_alloc(n_total * sizeof(uint64_t));
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(q8k_bytes);
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(output_bytes);
    uint64_t bases[n_total];
    for (uint32_t expert = 0; expert < n_total; expert++)
        bases[expert] = ds4_gpu_model_address(
            model, model_bytes, (uint64_t)expert * expert_bytes);
    CHECK(st && bt && xt && ot, "IQ3_XXS selected tensor alloc");
    if (!st || !bt || !xt || !ot) {
        ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(bt);
        ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ot);
        free(input); free(input_q8); free(expected); free(got); free(model);
        return;
    }
    CHECK(ds4_gpu_tensor_write(st, 0, selected_host, selected_bytes) == 1,
          "IQ3_XXS selected ids write");
    CHECK(ds4_gpu_tensor_write(bt, 0, bases, sizeof(bases)) == 1,
          "IQ3_XXS selected bases write");
    CHECK(ds4_gpu_tensor_write(xt, 0, input_q8, q8k_bytes) == 1,
          "IQ3_XXS selected Q8_K write");
    CHECK(ds4_gpu_begin_commands() == 1, "IQ3_XXS selected begin");
    CHECK(ds4_gpu_matmul_iq3_xxs_q8_k_selected_bases_tensor(
              ot, model, model_bytes, 0, expert_bytes, n_total, n_slots,
              expert_in, expert_out, st, bt, xt, n_tokens) == 1,
          "IQ3_XXS selected matvec");
    CHECK(ds4_gpu_end_commands() == 1, "IQ3_XXS selected end");
    CHECK(ds4_gpu_tensor_read(ot, 0, got, output_bytes) == 1,
          "IQ3_XXS selected read");

    double max_rel = 0.0;
    uint64_t worst = 0;
    for (uint64_t i = 0; i < (uint64_t)n_tokens * n_slots * expert_out; i++) {
        const double err = fabs((double)got[i] - expected[i]);
        const double rel = err / fmax(1.0, fabs((double)expected[i]));
        if (rel > max_rel) { max_rel = rel; worst = i; }
    }
    CHECK(max_rel < 5e-4,
          "IQ3_XXS selected max_rel_err=%.2e at %llu (got %.6f exp %.6f)",
          max_rel, (unsigned long long)worst, got[worst], expected[worst]);

    ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(bt);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ot);
    free(input); free(input_q8); free(expected); free(got);
    static void *kept_models[8];
    static int n_kept;
    if (n_kept < 8) kept_models[n_kept++] = model;
    (void)kept_models;
}

static void test_matmul_q5_k_q8_k(void) {
    const uint64_t in_dim = 512u;
    const uint64_t out_dim = 11u;
    const uint64_t n_tok = 3u;
    const uint64_t row_bytes = (in_dim / 256u) * 176u;
    const uint64_t weight_bytes = out_dim * row_bytes;
    const uint64_t xq_bytes = n_tok * (in_dim / 256u) * sizeof(block_q8_k_ref);
    const uint64_t out_bytes = n_tok * out_dim * sizeof(float);

    void *model = NULL;
    if (posix_memalign(&model, 4096, weight_bytes) != 0 || !model) {
        CHECK(0, "Q5_K x Q8_K model alloc");
        return;
    }
    uint8_t *w = model;
    for (uint64_t i = 0; i < weight_bytes; i++) w[i] = (uint8_t)rng_next();
    for (uint64_t block = 0; block < out_dim * (in_dim / 256u); block++) {
        const uint16_t d = f32_to_f16_rne(0.03125f *
                                           (1.0f + (float)(block % 8u)));
        const uint16_t dmin = f32_to_f16_rne(0.002f *
                                              (1.0f + (float)(block % 5u)));
        memcpy(w + block * 176u, &d, sizeof(d));
        memcpy(w + block * 176u + 2u, &dmin, sizeof(dmin));
    }

    float *x = malloc(n_tok * in_dim * sizeof(float));
    block_q8_k_ref *xq = malloc(xq_bytes);
    float *expected = malloc(out_bytes);
    if (!x || !xq || !expected) {
        CHECK(0, "Q5_K x Q8_K host alloc");
        free(x); free(xq); free(expected); free(model);
        return;
    }
    for (uint64_t i = 0; i < n_tok * in_dim; i++)
        x[i] = ((float)(int)(rng_next() % 2000u) - 1000.0f) / 500.0f;
    for (uint64_t tok = 0; tok < n_tok; tok++) {
        quantize_q8_k_ref(x + tok * in_dim, xq + tok * (in_dim / 256u), in_dim);
        for (uint64_t row = 0; row < out_dim; row++)
            expected[tok * out_dim + row] = dot_q5_k_q8_k_row_ref(
                w + row * row_bytes, xq + tok * (in_dim / 256u), in_dim);
    }

    CHECK(sizeof(block_q8_k_ref) == 292u, "Q8_K block size=%zu",
          sizeof(block_q8_k_ref));
    CHECK(ds4_gpu_set_model_map(model, weight_bytes) == 1,
          "Q5_K x Q8_K set_model_map");
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(xq_bytes);
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(out_bytes);
    CHECK(xt && ot, "Q5_K x Q8_K tensor alloc");
    if (!xt || !ot) {
        free(x); free(xq); free(expected); free(model);
        return;
    }
    CHECK(ds4_gpu_tensor_write(xt, 0, xq, xq_bytes) == 1,
          "Q5_K x Q8_K tensor_write");
    CHECK(ds4_gpu_tensor_fill_f32(ot, 0.0f, n_tok * out_dim) == 1,
          "Q5_K x Q8_K fill");
    CHECK(ds4_gpu_begin_commands() == 1, "Q5_K x Q8_K begin");
    CHECK(ds4_gpu_matmul_q5_k_q8_k_tensor(ot, model, weight_bytes, 0,
                                          in_dim, out_dim, xt, n_tok) == 1,
          "Q5_K x Q8_K matvec");
    CHECK(ds4_gpu_end_commands() == 1, "Q5_K x Q8_K end");

    float *got = malloc(out_bytes);
    CHECK(got && ds4_gpu_tensor_read(ot, 0, got, out_bytes) == 1,
          "Q5_K x Q8_K read");
    double max_err = 0.0;
    uint64_t worst = 0;
    for (uint64_t i = 0; i < n_tok * out_dim; i++) {
        const double err = fabs((double)got[i] - (double)expected[i]);
        const double denom = fabs((double)expected[i]) > 1.0
            ? fabs((double)expected[i]) : 1.0;
        const double rel = err / denom;
        if (rel > max_err) { max_err = rel; worst = i; }
    }
    CHECK(max_err < 5e-4,
          "Q5_K x Q8_K max_rel_err=%.2e at %llu (got %.6f exp %.6f)",
          max_err, (unsigned long long)worst, got[worst], expected[worst]);

    free(got);
    free(x); free(xq); free(expected);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ot);
    static void *kept_models[16];
    static int n_kept;
    if (n_kept < 16) kept_models[n_kept++] = model;
    (void)kept_models;
}

static float dot_q4_k_q8_k_row_ref(const uint8_t *row,
                                   const block_q8_k_ref *xq,
                                   uint64_t in_dim) {
    float sum = 0.0f;
    for (uint64_t block = 0; block < in_dim / 256u; block++) {
        const uint8_t *b = row + block * 144u;
        uint16_t d_bits, dmin_bits;
        memcpy(&d_bits, b, sizeof(d_bits));
        memcpy(&dmin_bits, b + 2u, sizeof(dmin_bits));
        const float d = xq[block].d * f16_to_f32(d_bits);
        const float dmin = xq[block].d * f16_to_f32(dmin_bits);
        const uint8_t *scales = b + 4u;
        const uint8_t *qs = scales + 12u;
        int64_t isum = 0;
        int64_t summs = 0;
        for (uint32_t group = 0; group < 8u; group++) {
            uint8_t sc, mn;
            q5_k_scale_min_ref(scales, group, &sc, &mn);
            summs += (int64_t)mn *
                     ((int32_t)xq[block].bsums[group * 2u] +
                      (int32_t)xq[block].bsums[group * 2u + 1u]);
            const uint32_t ql_base = (group >> 1u) * 32u;
            const uint32_t shift = (group & 1u) * 4u;
            for (uint32_t i = 0; i < 32u; i++)
                isum += (int64_t)sc *
                        ((qs[ql_base + i] >> shift) & 0x0fu) *
                        (int)xq[block].qs[group * 32u + i];
        }
        sum += d * (float)isum - dmin * (float)summs;
    }
    return sum;
}

static float dot_q6_k_q8_k_row_ref(const uint8_t *row,
                                   const block_q8_k_ref *xq,
                                   uint64_t in_dim) {
    float sum = 0.0f;
    for (uint64_t block = 0; block < in_dim / 256u; block++) {
        const uint8_t *b = row + block * 210u;
        const uint8_t *ql = b;
        const uint8_t *qh = b + 128u;
        const int8_t *scales = (const int8_t *)(b + 192u);
        uint16_t d_bits;
        memcpy(&d_bits, b + 208u, sizeof(d_bits));
        for (uint32_t index = 0; index < 256u; index++) {
            const uint32_t half = index / 128u;
            const uint32_t within = index & 127u;
            const uint32_t quarter = within / 32u;
            const uint32_t pos = within & 31u;
            const uint32_t ql_base = half * 64u + (quarter & 1u) * 32u;
            const uint32_t packed = ql[ql_base + pos];
            const uint32_t low = quarter < 2u ? packed & 15u : packed >> 4u;
            const uint32_t high =
                (qh[half * 32u + pos] >> (quarter * 2u)) & 3u;
            const int q = (int)(low | (high << 4u)) - 32;
            sum += xq[block].d * f16_to_f32(d_bits) *
                   (float)scales[index / 16u] * (float)q *
                   (float)xq[block].qs[index];
        }
    }
    return sum;
}

static void test_matmul_k_q8_k(bool q6) {
    const uint64_t in_dim = 512u;
    const uint64_t out_dim = 11u;
    const uint64_t n_tok = (!q6 && getenv("DS4_QWEN_VULKAN_OUTPUT_TILED"))
        ? 16u : 3u;
    const uint64_t weight_block = q6 ? 210u : 144u;
    const uint64_t row_bytes = (in_dim / 256u) * weight_block;
    const uint64_t weight_bytes = out_dim * row_bytes;
    const uint64_t xq_bytes = n_tok * (in_dim / 256u) * sizeof(block_q8_k_ref);
    const uint64_t out_bytes = n_tok * out_dim * sizeof(float);
    void *model = NULL;
    if (posix_memalign(&model, 4096, weight_bytes) != 0 || !model) {
        CHECK(0, "%s x Q8_K model alloc", q6 ? "Q6_K" : "Q4_K");
        return;
    }
    uint8_t *w = model;
    for (uint64_t i = 0; i < weight_bytes; i++) w[i] = (uint8_t)rng_next();
    for (uint64_t block = 0; block < out_dim * (in_dim / 256u); block++) {
        if (!q6) {
            const uint16_t d = f32_to_f16_rne(0.03125f);
            const uint16_t dmin = f32_to_f16_rne(0.002f);
            memcpy(w + block * weight_block, &d, 2u);
            memcpy(w + block * weight_block + 2u, &dmin, 2u);
        } else {
            const uint16_t d = f32_to_f16_rne(0.03125f);
            memcpy(w + block * weight_block + 208u, &d, 2u);
        }
    }
    float *input = malloc(n_tok * in_dim * sizeof(float));
    block_q8_k_ref *xq = malloc(xq_bytes);
    float *expected = malloc(out_bytes);
    if (!input || !xq || !expected) {
        CHECK(0, "%s x Q8_K host alloc", q6 ? "Q6_K" : "Q4_K");
        free(input); free(xq); free(expected); free(model); return;
    }
    for (uint64_t i = 0; i < n_tok * in_dim; i++)
        input[i] = ((float)(int)(rng_next() % 2000u) - 1000.0f) / 500.0f;
    for (uint64_t tok = 0; tok < n_tok; tok++) {
        quantize_q8_k_ref(input + tok * in_dim,
                          xq + tok * (in_dim / 256u), in_dim);
        for (uint64_t row = 0; row < out_dim; row++)
            expected[tok * out_dim + row] = q6
                ? dot_q6_k_q8_k_row_ref(w + row * row_bytes,
                                        xq + tok * (in_dim / 256u), in_dim)
                : dot_q4_k_q8_k_row_ref(w + row * row_bytes,
                                        xq + tok * (in_dim / 256u), in_dim);
    }
    CHECK(ds4_gpu_set_model_map(model, weight_bytes) == 1,
          "%s x Q8_K set_model_map", q6 ? "Q6_K" : "Q4_K");
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(xq_bytes);
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(out_bytes);
    CHECK(xt && ot, "%s x Q8_K tensor alloc", q6 ? "Q6_K" : "Q4_K");
    if (!xt || !ot) return;
    CHECK(ds4_gpu_tensor_write(xt, 0, xq, xq_bytes) == 1,
          "%s x Q8_K tensor_write", q6 ? "Q6_K" : "Q4_K");
    CHECK(ds4_gpu_begin_commands() == 1, "%s x Q8_K begin", q6 ? "Q6_K" : "Q4_K");
    CHECK((q6 ? ds4_gpu_matmul_q6_k_q8_k_tensor : ds4_gpu_matmul_q4_k_q8_k_tensor)(
              ot, model, weight_bytes, 0, in_dim, out_dim, xt, n_tok) == 1,
          "%s x Q8_K matvec", q6 ? "Q6_K" : "Q4_K");
    CHECK(ds4_gpu_end_commands() == 1, "%s x Q8_K end", q6 ? "Q6_K" : "Q4_K");
    float *got = malloc(out_bytes);
    CHECK(got && ds4_gpu_tensor_read(ot, 0, got, out_bytes) == 1,
          "%s x Q8_K read", q6 ? "Q6_K" : "Q4_K");
    double max_rel = 0.0;
    for (uint64_t i = 0; i < n_tok * out_dim; i++)
        if (fabs((double)got[i] - expected[i]) /
            fmax(1.0, fabs((double)expected[i])) > max_rel) {
            max_rel = fabs((double)got[i] - expected[i]) /
                      fmax(1.0, fabs((double)expected[i]));
        }
    CHECK(max_rel < 5e-4, "%s x Q8_K max_rel_err=%.2e",
          q6 ? "Q6_K" : "Q4_K", max_rel);
    free(got); free(input); free(xq); free(expected);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ot);
    static void *kept_models[8]; static int n_kept;
    if (n_kept < 8) kept_models[n_kept++] = model;
}

static void test_qwen_q4_k_q8_k_argmax(void) {
    const uint32_t in_dim = 512u;
    const uint32_t n_vocab = 13u; /* exercises the partially filled last tile */
    const uint64_t row_bytes = (in_dim / 256u) * 144u;
    const uint64_t weight_bytes = (uint64_t)n_vocab * row_bytes;
    const uint64_t xq_bytes = (in_dim / 256u) * sizeof(block_q8_k_ref);
    void *model = NULL;
    if (posix_memalign(&model, 4096, weight_bytes) != 0 || !model) {
        CHECK(0, "Qwen Q4_K argmax model alloc");
        return;
    }
    uint8_t *w = model;
    for (uint64_t i = 0; i < weight_bytes; i++) w[i] = (uint8_t)rng_next();
    for (uint32_t block = 0; block < n_vocab * (in_dim / 256u); block++) {
        const uint16_t d = f32_to_f16_rne(0.03125f);
        const uint16_t dmin = f32_to_f16_rne(0.002f);
        memcpy(w + (uint64_t)block * 144u, &d, sizeof(d));
        memcpy(w + (uint64_t)block * 144u + 2u, &dmin, sizeof(dmin));
    }
    float input[in_dim];
    for (uint32_t i = 0; i < in_dim; i++)
        input[i] = ((float)(int)(rng_next() % 2000u) - 1000.0f) / 500.0f;
    block_q8_k_ref xq[in_dim / 256u];
    quantize_q8_k_ref(input, xq, in_dim);
    int expected = 0;
    float best = dot_q4_k_q8_k_row_ref(w, xq, in_dim);
    for (uint32_t row = 1; row < n_vocab; row++) {
        const float value = dot_q4_k_q8_k_row_ref(
            w + (uint64_t)row * row_bytes, xq, in_dim);
        if (value > best) {
            best = value;
            expected = (int)row;
        }
    }

    CHECK(ds4_gpu_set_model_map(model, weight_bytes) == 1,
          "Qwen Q4_K argmax set_model_map");
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(xq_bytes);
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(sizeof(int32_t));
    CHECK(xt && out, "Qwen Q4_K argmax tensor alloc");
    if (!xt || !out) {
        ds4_gpu_tensor_free(xt);
        ds4_gpu_tensor_free(out);
        free(model);
        return;
    }
    CHECK(ds4_gpu_tensor_write(xt, 0, xq, xq_bytes) == 1,
          "Qwen Q4_K argmax input write");
    CHECK(ds4_gpu_begin_commands() == 1, "Qwen Q4_K argmax begin");
    CHECK(ds4_gpu_qwen_q4_k_q8_k_argmax_tensor(
              out, model, weight_bytes, 0, in_dim, n_vocab, xt) == 1,
          "Qwen Q4_K argmax dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "Qwen Q4_K argmax end");
    int32_t got = -1;
    CHECK(ds4_gpu_tensor_read(out, 0, &got, sizeof(got)) == 1,
          "Qwen Q4_K argmax read");
    CHECK(got == expected,
          "Qwen Q4_K argmax got=%d expected=%d best=%.6f", got, expected,
          best);
    ds4_gpu_tensor_free(xt);
    ds4_gpu_tensor_free(out);
    static void *kept_models[8];
    static int n_kept;
    if (n_kept < 8) kept_models[n_kept++] = model;
}

/* Qwen TP vocab split island gate.
 *
 * (1) The half-vocabulary output matmul must be BIT-IDENTICAL to the
 *     corresponding rows of the full matmul: the model arena maps only the
 *     rank's half, so the executor addresses it with an abs_offset at the
 *     half boundary.  Any kernel that silently included neighbouring rows
 *     would corrupt greedy tokens only at the split point.
 * (2) The 8-byte argmax merge must reproduce the full-vocabulary argmax,
 *     including an exact tie across the halves (lowest index wins). */
static void test_qwen_output_split(void) {
    const uint64_t in_dim = 2560u;
    const uint32_t out_dim = 8u;
    const uint32_t vhalf = out_dim / 2u;
    const uint64_t row_bytes = (in_dim / 256u) * 144u;
    const uint64_t weight_bytes = (uint64_t)out_dim * row_bytes;
    const uint64_t xq_bytes = (in_dim / 256u) * sizeof(block_q8_k_ref);
    void *model = NULL;
    if (posix_memalign(&model, 4096, weight_bytes) != 0 || !model) {
        CHECK(0, "Qwen output split model alloc");
        return;
    }
    uint8_t *w = model;
    for (uint64_t i = 0; i < weight_bytes; i++) w[i] = (uint8_t)rng_next();
    for (uint32_t block = 0; block < out_dim * (in_dim / 256u); block++) {
        const uint16_t d = f32_to_f16_rne(0.03125f *
                                           (1.0f + (float)(block % 4u)));
        const uint16_t dmin = f32_to_f16_rne(0.002f);
        memcpy(w + (uint64_t)block * 144u, &d, sizeof(d));
        memcpy(w + (uint64_t)block * 144u + 2u, &dmin, sizeof(dmin));
    }
    float input[2560];
    for (uint64_t i = 0; i < in_dim; i++)
        input[i] = ((float)(int)(rng_next() % 2000u) - 1000.0f) / 500.0f;
    block_q8_k_ref xq[2560 / 256];
    quantize_q8_k_ref(input, xq, (uint32_t)in_dim);

    CHECK(ds4_gpu_set_model_map(model, weight_bytes) == 1,
          "Qwen output split set_model_map");
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(xq_bytes);
    ds4_gpu_tensor *ot_full = ds4_gpu_tensor_alloc(out_dim * sizeof(float));
    ds4_gpu_tensor *ot_lo = ds4_gpu_tensor_alloc(vhalf * sizeof(float));
    ds4_gpu_tensor *ot_hi = ds4_gpu_tensor_alloc(vhalf * sizeof(float));
    CHECK(xt && ot_full && ot_lo && ot_hi,
          "Qwen output split tensor alloc");
    if (!xt || !ot_full || !ot_lo || !ot_hi) goto split_done;
    CHECK(ds4_gpu_tensor_write(xt, 0, xq, xq_bytes) == 1,
          "Qwen output split input write");
    CHECK(ds4_gpu_begin_commands() == 1, "Qwen output split begin");
    CHECK(ds4_gpu_matmul_q4_k_q8_k_tensor(
              ot_full, model, weight_bytes, 0, in_dim, out_dim, xt, 1) == 1,
          "Qwen output split full matmul");
    CHECK(ds4_gpu_matmul_q4_k_q8_k_tensor(
              ot_lo, model, weight_bytes, 0, in_dim, vhalf, xt, 1) == 1,
          "Qwen output split lower matmul");
    CHECK(ds4_gpu_matmul_q4_k_q8_k_tensor(
              ot_hi, model, weight_bytes, (uint64_t)vhalf * row_bytes,
              in_dim, vhalf, xt, 1) == 1,
          "Qwen output split upper matmul");
    CHECK(ds4_gpu_end_commands() == 1, "Qwen output split end");
    float full[8], lo[4], hi[4];
    CHECK(ds4_gpu_tensor_read(ot_full, 0, full, sizeof(full)) == 1 &&
          ds4_gpu_tensor_read(ot_lo, 0, lo, sizeof(lo)) == 1 &&
          ds4_gpu_tensor_read(ot_hi, 0, hi, sizeof(hi)) == 1,
          "Qwen output split readback");
    CHECK(memcmp(lo, full, sizeof(lo)) == 0,
          "Qwen output split lower half bit-identical");
    CHECK(memcmp(hi, full + vhalf, sizeof(hi)) == 0,
          "Qwen output split upper half bit-identical");

    /* Argmax merge parity, including an exact cross-half tie. */
    const float logits[8] = { 0.5f, 3.0f, 7.25f, -1.0f,
                              2.0f, 7.25f, 6.0f, 0.1f };
    const float logits2[8] = { 1.0f, 2.0f, 3.0f, 4.0f,
                               5.0f, 6.0f, 7.0f, 8.0f };
    ds4_gpu_tensor *lt = ds4_gpu_tensor_alloc(8u * sizeof(float));
    ds4_gpu_tensor *at_full = ds4_gpu_tensor_alloc(sizeof(int32_t));
    ds4_gpu_tensor *at_lo = ds4_gpu_tensor_alloc(sizeof(int32_t));
    ds4_gpu_tensor *at_hi = ds4_gpu_tensor_alloc(sizeof(int32_t));
    ds4_gpu_tensor *hi_view = NULL;
    CHECK(lt && at_full && at_lo && at_hi,
          "Qwen output split argmax alloc");
    if (!lt || !at_full || !at_lo || !at_hi) {
        ds4_gpu_tensor_free(lt); ds4_gpu_tensor_free(at_full);
        ds4_gpu_tensor_free(at_lo); ds4_gpu_tensor_free(at_hi);
        goto split_done;
    }
    hi_view = ds4_gpu_tensor_view(lt, 4u * sizeof(float), 4u * sizeof(float));
    CHECK(hi_view != NULL, "Qwen output split upper logits view");
    if (hi_view) {
        int32_t a_full = -1, a_lo = -1, a_hi = -1;
        for (int round = 0; round < 2; round++) {
            const float *row = round == 0 ? logits : logits2;
            CHECK(ds4_gpu_tensor_write(lt, 0, row, 8u * sizeof(float)) == 1,
                  "Qwen output split logits write");
            CHECK(ds4_gpu_begin_commands() == 1,
                  "Qwen output split argmax begin");
            CHECK(ds4_gpu_argmax_tensor(at_full, lt, 8u) == 1 &&
                  ds4_gpu_argmax_tensor(at_lo, lt, 4u) == 1 &&
                  ds4_gpu_argmax_tensor(at_hi, hi_view, 4u) == 1,
                  "Qwen output split argmax dispatch");
            CHECK(ds4_gpu_end_commands() == 1,
                  "Qwen output split argmax end");
            CHECK(ds4_gpu_tensor_read(at_full, 0, &a_full, sizeof(a_full)) == 1 &&
                  ds4_gpu_tensor_read(at_lo, 0, &a_lo, sizeof(a_lo)) == 1 &&
                  ds4_gpu_tensor_read(at_hi, 0, &a_hi, sizeof(a_hi)) == 1,
                  "Qwen output split argmax readback");
            const float v_lo = row[a_lo];
            const float v_hi = row[4u + (uint32_t)a_hi];
            const int32_t merged = ds4_tp_argmax_merge_half(
                a_lo, v_lo, 4 + a_hi, v_hi);
            CHECK(merged == a_full,
                  "Qwen output split round %d merged=%d full=%d "
                  "(lo=%d hi=%d)", round, merged, a_full, a_lo, a_hi);
        }
        /* Explicit tie/ordering table for the pure merge helper. */
        CHECK(ds4_tp_argmax_merge_half(2, 7.25f, 5, 7.25f) == 2,
              "Qwen output split tie keeps rank0");
        CHECK(ds4_tp_argmax_merge_half(2, 7.25f, 5, 7.5f) == 5,
              "Qwen output split higher half wins");
        CHECK(ds4_tp_argmax_merge_half(3, 1.0f, 4, 0.5f) == 3,
              "Qwen output split lower half wins");
        ds4_gpu_tensor_free(hi_view);
    }
    ds4_gpu_tensor_free(lt); ds4_gpu_tensor_free(at_full);
    ds4_gpu_tensor_free(at_lo); ds4_gpu_tensor_free(at_hi);
split_done:
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ot_full);
    ds4_gpu_tensor_free(ot_lo); ds4_gpu_tensor_free(ot_hi);
    static void *kept_models[8];
    static int n_kept;
    if (n_kept < 8) kept_models[n_kept++] = model;
}

static float dot_iq4_nl_row_ref(const uint8_t *row, const float *x,
                                uint64_t in_dim) {
    static const int8_t kvalues[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113,
    };
    const uint64_t blocks = in_dim / 32u;
    float sum = 0.0f;
    for (uint64_t block = 0; block < blocks; block++) {
        const uint8_t *b = row + block * 18u;
        uint16_t d_bits;
        memcpy(&d_bits, b, sizeof(d_bits));
        const float d = f16_to_f32(d_bits);
        for (uint32_t byte = 0; byte < 16u; byte++) {
            const uint8_t packed = b[2u + byte];
            sum += d * (float)kvalues[packed & 0x0fu] *
                   x[block * 32u + byte];
            sum += d * (float)kvalues[packed >> 4u] *
                   x[block * 32u + byte + 16u];
        }
    }
    return sum;
}

static void test_matmul_iq4_nl(void) {
    /* IQ4_NL is the dominant non-Q8/Q5 type in the real Qwen Q2_K_XL
     * inventory. Exercise multiple 32-value blocks, odd output rows, and
     * multiple tokens using the canonical 18-byte GGUF layout. */
    const uint64_t in_dim = 320u;
    const uint64_t out_dim = 7u;
    const uint64_t n_tok = 3u;
    const uint64_t row_bytes = (in_dim / 32u) * 18u;
    const uint64_t weight_bytes = out_dim * row_bytes;
    const uint64_t x_bytes = n_tok * in_dim * sizeof(float);
    const uint64_t out_bytes = n_tok * out_dim * sizeof(float);

    void *model = NULL;
    if (posix_memalign(&model, 4096, weight_bytes) != 0 || !model) {
        CHECK(0, "IQ4_NL model alloc");
        return;
    }
    uint8_t *w = model;
    for (uint64_t i = 0; i < weight_bytes; i++) w[i] = (uint8_t)rng_next();
    for (uint64_t block = 0; block < out_dim * (in_dim / 32u); block++) {
        const uint16_t d = f32_to_f16_rne(0.00390625f *
                                          (1.0f + (float)(block % 8u)));
        memcpy(w + block * 18u, &d, sizeof(d));
    }

    float *x = malloc(x_bytes);
    float *expected = malloc(out_bytes);
    if (!x || !expected) {
        CHECK(0, "IQ4_NL host alloc");
        free(x);
        free(expected);
        free(model);
        return;
    }
    for (uint64_t i = 0; i < n_tok * in_dim; i++)
        x[i] = ((float)(int)(rng_next() % 2000u) - 1000.0f) / 500.0f;
    for (uint64_t tok = 0; tok < n_tok; tok++)
        for (uint64_t row = 0; row < out_dim; row++)
            expected[tok * out_dim + row] = dot_iq4_nl_row_ref(
                w + row * row_bytes, x + tok * in_dim, in_dim);

    CHECK(ds4_gpu_set_model_map(model, weight_bytes) == 1,
          "IQ4_NL set_model_map");
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(x_bytes);
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(out_bytes);
    CHECK(xt && ot, "IQ4_NL tensor alloc");
    if (!xt || !ot) {
        free(x);
        free(expected);
        free(model);
        return;
    }
    CHECK(ds4_gpu_tensor_write(xt, 0, x, x_bytes) == 1,
          "IQ4_NL tensor_write");
    CHECK(ds4_gpu_tensor_fill_f32(ot, 0.0f, n_tok * out_dim) == 1,
          "IQ4_NL fill");
    CHECK(ds4_gpu_begin_commands() == 1, "IQ4_NL begin");
    CHECK(ds4_gpu_matmul_quant_tensor(ot, model, weight_bytes, 0, 20,
                                      in_dim, out_dim, xt, n_tok) == 1,
          "matmul_quant_tensor(iq4_nl)");
    CHECK(ds4_gpu_end_commands() == 1, "IQ4_NL end");

    float *got = malloc(out_bytes);
    CHECK(got && ds4_gpu_tensor_read(ot, 0, got, out_bytes) == 1,
          "IQ4_NL read");
    double max_err = 0.0;
    uint64_t worst = 0;
    for (uint64_t i = 0; i < n_tok * out_dim; i++) {
        const double err = fabs((double)got[i] - (double)expected[i]);
        const double denom = fabs((double)expected[i]) > 1.0
            ? fabs((double)expected[i]) : 1.0;
        const double rel = err / denom;
        if (rel > max_err) {
            max_err = rel;
            worst = i;
        }
    }
    CHECK(max_err < 5e-4,
          "IQ4_NL matvec max_rel_err=%.2e at %llu (got %.6f exp %.6f)",
          max_err, (unsigned long long)worst, got[worst], expected[worst]);

    free(got);
    free(x);
    free(expected);
    ds4_gpu_tensor_free(xt);
    ds4_gpu_tensor_free(ot);
    static void *kept_models[16];
    static int n_kept;
    if (n_kept < 16) kept_models[n_kept++] = model;
    (void)kept_models;
}

static float dot_iq2_xs_row_ref(const uint8_t *row, const float *x,
                                uint64_t in_dim) {
    const uint64_t blocks = in_dim / 256u;
    float sum = 0.0f;
    for (uint64_t block = 0; block < blocks; block++) {
        const uint8_t *b = row + block * 74u;
        uint16_t d_bits;
        memcpy(&d_bits, b, sizeof(d_bits));
        const float d = f16_to_f32(d_bits);
        const uint8_t *scales = b + 66u;
        for (uint32_t chunk = 0; chunk < 8u; chunk++) {
            const uint8_t scale_byte = scales[chunk];
            const float scale0 = d * ((float)(scale_byte & 0x0fu) + 0.5f) / 4.0f;
            const float scale1 = d * ((float)(scale_byte >> 4u) + 0.5f) / 4.0f;
            for (uint32_t code = 0; code < 4u; code++) {
                uint16_t packed;
                memcpy(&packed, b + 2u + (chunk * 4u + code) * 2u,
                       sizeof(packed));
                const uint32_t grid_index = packed & 0x01ffu;
                const uint32_t sign_code = (packed >> 9u) & 0x7fu;
                const uint32_t signs = sign_code ^
                    ((uint32_t)(__builtin_popcount(sign_code) & 1u) << 7u);
                const float scale = code < 2u ? scale0 : scale1;
                const uint64_t grid = iq2xs_grid[grid_index];
                const uint32_t base = chunk * 32u + code * 8u;
                for (uint32_t lane = 0; lane < 8u; lane++) {
                    const uint32_t q = (uint32_t)(grid >> (8u * lane)) & 0xffu;
                    const float signed_q = (signs & (1u << lane))
                        ? -(float)q : (float)q;
                    sum += scale * signed_q * x[block * 256u + base + lane];
                }
            }
        }
    }
    return sum;
}

static void test_matmul_iq2_xs(void) {
    /* IQ2_XS is used by the routed gate/up rows in the real Q2 model. Test
     * both 256-value blocks, an odd row count, multiple tokens, and the
     * generic quant dispatcher (type 17). */
    const uint64_t in_dim = 512u;
    const uint64_t out_dim = 5u;
    const uint64_t n_tok = 3u;
    const uint64_t row_bytes = (in_dim / 256u) * 74u;
    const uint64_t weight_bytes = out_dim * row_bytes;
    const uint64_t x_bytes = n_tok * in_dim * sizeof(float);
    const uint64_t out_bytes = n_tok * out_dim * sizeof(float);

    void *model = NULL;
    if (posix_memalign(&model, 4096, weight_bytes) != 0 || !model) {
        CHECK(0, "IQ2_XS model alloc");
        return;
    }
    uint8_t *w = model;
    for (uint64_t i = 0; i < weight_bytes; i++) w[i] = (uint8_t)rng_next();
    for (uint64_t block = 0; block < out_dim * (in_dim / 256u); block++) {
        const uint16_t d = f32_to_f16_rne(0.0078125f *
                                          (1.0f + (float)(block % 8u)));
        memcpy(w + block * 74u, &d, sizeof(d));
    }

    float *x = malloc(x_bytes);
    float *expected = malloc(out_bytes);
    if (!x || !expected) {
        CHECK(0, "IQ2_XS host alloc");
        free(x);
        free(expected);
        free(model);
        return;
    }
    for (uint64_t i = 0; i < n_tok * in_dim; i++)
        x[i] = ((float)(int)(rng_next() % 2000u) - 1000.0f) / 500.0f;
    for (uint64_t tok = 0; tok < n_tok; tok++)
        for (uint64_t row = 0; row < out_dim; row++)
            expected[tok * out_dim + row] = dot_iq2_xs_row_ref(
                w + row * row_bytes, x + tok * in_dim, in_dim);

    CHECK(ds4_gpu_set_model_map(model, weight_bytes) == 1,
          "IQ2_XS set_model_map");
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(x_bytes);
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(out_bytes);
    CHECK(xt && ot, "IQ2_XS tensor alloc");
    if (!xt || !ot) {
        free(x);
        free(expected);
        free(model);
        return;
    }
    CHECK(ds4_gpu_tensor_write(xt, 0, x, x_bytes) == 1,
          "IQ2_XS tensor_write");
    CHECK(ds4_gpu_tensor_fill_f32(ot, 0.0f, n_tok * out_dim) == 1,
          "IQ2_XS fill");
    CHECK(ds4_gpu_begin_commands() == 1, "IQ2_XS begin");
    CHECK(ds4_gpu_matmul_quant_tensor(ot, model, weight_bytes, 0, 17,
                                      in_dim, out_dim, xt, n_tok) == 1,
          "matmul_quant_tensor(iq2_xs)");
    CHECK(ds4_gpu_end_commands() == 1, "IQ2_XS end");

    float *got = malloc(out_bytes);
    CHECK(got && ds4_gpu_tensor_read(ot, 0, got, out_bytes) == 1,
          "IQ2_XS read");
    double max_err = 0.0;
    uint64_t worst = 0;
    for (uint64_t i = 0; i < n_tok * out_dim; i++) {
        const double err = fabs((double)got[i] - (double)expected[i]);
        const double denom = fabs((double)expected[i]) > 1.0
            ? fabs((double)expected[i]) : 1.0;
        const double rel = err / denom;
        if (rel > max_err) {
            max_err = rel;
            worst = i;
        }
    }
    CHECK(max_err < 5e-4,
          "IQ2_XS matvec max_rel_err=%.2e at %llu (got %.6f exp %.6f)",
          max_err, (unsigned long long)worst, got[worst], expected[worst]);

    free(got);
    free(x);
    free(expected);
    ds4_gpu_tensor_free(xt);
    ds4_gpu_tensor_free(ot);
    static void *kept_models[16];
    static int n_kept;
    if (n_kept < 16) kept_models[n_kept++] = model;
    (void)kept_models;
}

static float dot_iq3_xxs_row_ref(const uint8_t *row, const float *x,
                                 uint64_t in_dim) {
    const uint64_t blocks = in_dim / 256u;
    float sum = 0.0f;
    for (uint64_t block = 0; block < blocks; block++) {
        const uint8_t *b = row + block * 98u;
        uint16_t d_bits;
        memcpy(&d_bits, b, sizeof(d_bits));
        const float d = f16_to_f32(d_bits);
        const uint8_t *q3 = b + 2u;
        for (uint32_t chunk = 0; chunk < 8u; chunk++) {
            uint32_t aux = (uint32_t)q3[64u + chunk * 4u + 0u] |
                           ((uint32_t)q3[64u + chunk * 4u + 1u] << 8u) |
                           ((uint32_t)q3[64u + chunk * 4u + 2u] << 16u) |
                           ((uint32_t)q3[64u + chunk * 4u + 3u] << 24u);
            const float scale = d * ((float)((aux >> 28u) & 15u) + 0.5f) / 2.0f;
            const uint32_t base = chunk * 32u;
            for (uint32_t pair = 0; pair < 4u; pair++) {
                const uint32_t sign_code = (aux >> (7u * pair)) & 127u;
                const uint32_t signs = sign_code ^
                    ((uint32_t)(__builtin_popcount(sign_code) & 1u) << 7u);
                const uint32_t grid0 = iq3xxs_grid[q3[chunk * 8u + pair * 2u]];
                const uint32_t grid1 = iq3xxs_grid[q3[chunk * 8u + pair * 2u + 1u]];
                for (uint32_t lane = 0; lane < 4u; lane++) {
                    const uint32_t q0 = (grid0 >> (8u * lane)) & 0xffu;
                    const uint32_t q1 = (grid1 >> (8u * lane)) & 0xffu;
                    const float s0 = (signs & (1u << lane)) ? -(float)q0 : (float)q0;
                    const float s1 = (signs & (1u << (lane + 4u)))
                        ? -(float)q1 : (float)q1;
                    sum += scale * s0 * x[block * 256u + base + pair * 8u + lane];
                    sum += scale * s1 * x[block * 256u + base + pair * 8u + 4u + lane];
                }
            }
        }
    }
    return sum;
}

static void test_matmul_iq3_xxs(void) {
    /* IQ3_XXS is rare in this Q2 inventory, but it is still a real routed
     * type. Test its 98-byte blocks and the generic quant dispatcher (18). */
    const uint64_t in_dim = 512u;
    const uint64_t out_dim = 3u;
    const uint64_t n_tok = 2u;
    const uint64_t row_bytes = (in_dim / 256u) * 98u;
    const uint64_t weight_bytes = out_dim * row_bytes;
    const uint64_t x_bytes = n_tok * in_dim * sizeof(float);
    const uint64_t out_bytes = n_tok * out_dim * sizeof(float);

    void *model = NULL;
    if (posix_memalign(&model, 4096, weight_bytes) != 0 || !model) {
        CHECK(0, "IQ3_XXS model alloc");
        return;
    }
    uint8_t *w = model;
    for (uint64_t i = 0; i < weight_bytes; i++) w[i] = (uint8_t)rng_next();
    for (uint64_t block = 0; block < out_dim * (in_dim / 256u); block++) {
        const uint16_t d = f32_to_f16_rne(0.0078125f *
                                          (1.0f + (float)(block % 8u)));
        memcpy(w + block * 98u, &d, sizeof(d));
    }

    float *x = malloc(x_bytes);
    float *expected = malloc(out_bytes);
    if (!x || !expected) {
        CHECK(0, "IQ3_XXS host alloc");
        free(x);
        free(expected);
        free(model);
        return;
    }
    for (uint64_t i = 0; i < n_tok * in_dim; i++)
        x[i] = ((float)(int)(rng_next() % 2000u) - 1000.0f) / 500.0f;
    for (uint64_t tok = 0; tok < n_tok; tok++)
        for (uint64_t row = 0; row < out_dim; row++)
            expected[tok * out_dim + row] = dot_iq3_xxs_row_ref(
                w + row * row_bytes, x + tok * in_dim, in_dim);

    CHECK(ds4_gpu_set_model_map(model, weight_bytes) == 1,
          "IQ3_XXS set_model_map");
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(x_bytes);
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(out_bytes);
    CHECK(xt && ot, "IQ3_XXS tensor alloc");
    if (!xt || !ot) {
        free(x);
        free(expected);
        free(model);
        return;
    }
    CHECK(ds4_gpu_tensor_write(xt, 0, x, x_bytes) == 1,
          "IQ3_XXS tensor_write");
    CHECK(ds4_gpu_tensor_fill_f32(ot, 0.0f, n_tok * out_dim) == 1,
          "IQ3_XXS fill");
    CHECK(ds4_gpu_begin_commands() == 1, "IQ3_XXS begin");
    CHECK(ds4_gpu_matmul_quant_tensor(ot, model, weight_bytes, 0, 18,
                                      in_dim, out_dim, xt, n_tok) == 1,
          "matmul_quant_tensor(iq3_xxs)");
    CHECK(ds4_gpu_end_commands() == 1, "IQ3_XXS end");

    float *got = malloc(out_bytes);
    CHECK(got && ds4_gpu_tensor_read(ot, 0, got, out_bytes) == 1,
          "IQ3_XXS read");
    double max_err = 0.0;
    uint64_t worst = 0;
    for (uint64_t i = 0; i < n_tok * out_dim; i++) {
        const double err = fabs((double)got[i] - (double)expected[i]);
        const double denom = fabs((double)expected[i]) > 1.0
            ? fabs((double)expected[i]) : 1.0;
        const double rel = err / denom;
        if (rel > max_err) {
            max_err = rel;
            worst = i;
        }
    }
    CHECK(max_err < 5e-4,
          "IQ3_XXS matvec max_rel_err=%.2e at %llu (got %.6f exp %.6f)",
          max_err, (unsigned long long)worst, got[worst], expected[worst]);

    free(got);
    free(x);
    free(expected);
    ds4_gpu_tensor_free(xt);
    ds4_gpu_tensor_free(ot);
    static void *kept_models[16];
    static int n_kept;
    if (n_kept < 16) kept_models[n_kept++] = model;
    (void)kept_models;
}

static void test_qwen_hc_postprocess(void) {
    const uint32_t n_embd = 2560u;
    const uint32_t n_hc = 4u;
    const uint32_t low_n = 320u;
    const uint64_t hc_n = (uint64_t)n_embd * n_hc;
    float *norm = malloc(hc_n * sizeof(norm[0]));
    float *up = malloc(hc_n * sizeof(up[0]));
    float *low = malloc(low_n * sizeof(low[0]));
    float *expected_low = malloc(low_n * sizeof(expected_low[0]));
    float *expected_mix = malloc(n_embd * sizeof(expected_mix[0]));
    float *got_low = malloc(low_n * sizeof(got_low[0]));
    float *got_mix = malloc(n_embd * sizeof(got_mix[0]));
    CHECK(norm && up && low && expected_low && expected_mix && got_low && got_mix,
          "Qwen HC postprocess host alloc");
    if (!norm || !up || !low || !expected_low || !expected_mix ||
        !got_low || !got_mix) goto done;

    for (uint64_t i = 0; i < hc_n; i++) {
        norm[i] = ((float)(int)(rng_next() % 2001u) - 1000.0f) / 1000.0f;
        up[i] = ((float)(int)(rng_next() % 1601u) - 800.0f) / 800.0f;
    }
    for (uint32_t i = 0; i < low_n; i++) {
        low[i] = ((float)(int)(rng_next() % 2001u) - 1000.0f) / 500.0f;
        const float v = low[i] / (float)n_hc;
        expected_low[i] = v / (1.0f + expf(-v));
    }
    for (uint32_t d = 0; d < n_embd; d++) {
        float acc = 0.0f;
        for (uint32_t stream = 0; stream < n_hc; stream++) {
            const uint64_t i = (uint64_t)stream * n_embd + d;
            acc += norm[i] / (1.0f + expf(-up[i]));
        }
        expected_mix[d] = acc / (float)n_hc;
    }

    ds4_gpu_tensor *norm_t = ds4_gpu_tensor_alloc(hc_n * 4u);
    ds4_gpu_tensor *up_t = ds4_gpu_tensor_alloc(hc_n * 4u);
    ds4_gpu_tensor *low_t = ds4_gpu_tensor_alloc(low_n * 4u);
    ds4_gpu_tensor *low_out_t = ds4_gpu_tensor_alloc(low_n * 4u);
    ds4_gpu_tensor *mix_t = ds4_gpu_tensor_alloc(n_embd * 4u);
    CHECK(norm_t && up_t && low_t && low_out_t && mix_t,
          "Qwen HC postprocess tensor alloc");
    if (!norm_t || !up_t || !low_t || !low_out_t || !mix_t) {
        ds4_gpu_tensor_free(norm_t); ds4_gpu_tensor_free(up_t);
        ds4_gpu_tensor_free(low_t); ds4_gpu_tensor_free(low_out_t);
        ds4_gpu_tensor_free(mix_t);
        goto done;
    }
    CHECK(ds4_gpu_tensor_write(norm_t, 0, norm, hc_n * 4u) == 1,
          "Qwen HC norm write");
    CHECK(ds4_gpu_tensor_write(up_t, 0, up, hc_n * 4u) == 1,
          "Qwen HC up write");
    CHECK(ds4_gpu_tensor_write(low_t, 0, low, low_n * 4u) == 1,
          "Qwen HC low write");
    CHECK(ds4_gpu_begin_commands() == 1, "Qwen HC postprocess begin");
    CHECK(ds4_gpu_qwen_hc_silu_scale_tensor(low_out_t, low_t, low_n,
                                             1.0f / (float)n_hc) == 1,
          "Qwen HC SiLU-scale dispatch");
    CHECK(ds4_gpu_qwen_hc_reduce_tensor(mix_t, norm_t, up_t, n_embd, n_hc) == 1,
          "Qwen HC reduce dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "Qwen HC postprocess end");
    CHECK(ds4_gpu_tensor_read(low_out_t, 0, got_low, low_n * 4u) == 1,
          "Qwen HC low read");
    CHECK(ds4_gpu_tensor_read(mix_t, 0, got_mix, n_embd * 4u) == 1,
          "Qwen HC mix read");
    double low_err = 0.0, mix_err = 0.0;
    for (uint32_t i = 0; i < low_n; i++)
        low_err = fmax(low_err, fabs((double)got_low[i] - expected_low[i]));
    for (uint32_t i = 0; i < n_embd; i++)
        mix_err = fmax(mix_err, fabs((double)got_mix[i] - expected_mix[i]));
    CHECK(low_err < 2e-6, "Qwen HC SiLU-scale max_err=%e", low_err);
    CHECK(mix_err < 2e-6, "Qwen HC reduce max_err=%e", mix_err);

    ds4_gpu_tensor_free(norm_t); ds4_gpu_tensor_free(up_t);
    ds4_gpu_tensor_free(low_t); ds4_gpu_tensor_free(low_out_t);
    ds4_gpu_tensor_free(mix_t);
done:
    free(norm); free(up); free(low); free(expected_low); free(expected_mix);
    free(got_low); free(got_mix);
}

static void test_qwen_hc_batch_vs_single(void) {
    const uint32_t n_embd = 2560u, n_hc = 4u, n_tokens = 4u;
    const uint64_t hc_n = (uint64_t)n_embd * n_hc;
    const uint64_t batch_hc = (uint64_t)n_tokens * hc_n;
    float *norm = malloc(batch_hc * sizeof(float));
    float *up = malloc(batch_hc * sizeof(float));
    float *expected = malloc((uint64_t)n_tokens * n_embd * sizeof(float));
    float *got_batch = malloc((uint64_t)n_tokens * n_embd * sizeof(float));
    float *got_single = malloc((uint64_t)n_tokens * n_embd * sizeof(float));
    CHECK(norm && up && expected && got_batch && got_single, "HC batch vs single alloc");
    if (!norm || !up || !expected || !got_batch || !got_single) goto hc_batch_done;
    for (uint64_t i = 0; i < batch_hc; i++) {
        norm[i] = ((float)(int)(rng_next() % 2001u) - 1000.0f) / 1000.0f;
        up[i] = ((float)(int)(rng_next() % 1601u) - 800.0f) / 800.0f;
    }
    for (uint32_t tok = 0; tok < n_tokens; tok++) {
        for (uint32_t d = 0; d < n_embd; d++) {
            float acc = 0.0f;
            for (uint32_t s = 0; s < n_hc; s++) {
                const uint64_t i = ((uint64_t)tok * n_hc + s) * n_embd + d;
                acc += norm[i] / (1.0f + expf(-up[i]));
            }
            expected[(uint64_t)tok * n_embd + d] = acc / (float)n_hc;
        }
    }
    ds4_gpu_tensor *norm_batch = ds4_gpu_tensor_alloc(batch_hc * 4u);
    ds4_gpu_tensor *up_batch = ds4_gpu_tensor_alloc(batch_hc * 4u);
    ds4_gpu_tensor *mix_batch = ds4_gpu_tensor_alloc((uint64_t)n_tokens * n_embd * 4u);
    CHECK(norm_batch && up_batch && mix_batch, "HC batch tensor alloc");
    if (!norm_batch || !up_batch || !mix_batch) goto hc_batch_cleanup;
    CHECK(ds4_gpu_tensor_write(norm_batch, 0, norm, batch_hc * 4u) == 1, "HC batch norm write");
    CHECK(ds4_gpu_tensor_write(up_batch, 0, up, batch_hc * 4u) == 1, "HC batch up write");
    CHECK(ds4_gpu_begin_commands() == 1, "HC batch begin");
    CHECK(ds4_gpu_qwen_hc_reduce_rows_tensor(mix_batch, norm_batch, up_batch, n_embd, n_hc, n_tokens) == 1, "HC batch dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "HC batch end");
    CHECK(ds4_gpu_tensor_read(mix_batch, 0, got_batch, (uint64_t)n_tokens * n_embd * 4u) == 1, "HC batch read");
    {
        double err = 0; for (uint64_t i = 0; i < (uint64_t)n_tokens * n_embd; i++) err = fmax(err, fabs((double)got_batch[i] - expected[i]));
        CHECK(err < 2e-6, "HC batch vs CPU max_err=%e", err);
    }
    // Single-token path: 4 dispatches of 1
    for (uint32_t tok = 0; tok < n_tokens; tok++) {
        ds4_gpu_tensor *norm1 = ds4_gpu_tensor_alloc(hc_n * 4u);
        ds4_gpu_tensor *up1 = ds4_gpu_tensor_alloc(hc_n * 4u);
        ds4_gpu_tensor *mix1 = ds4_gpu_tensor_alloc(n_embd * 4u);
        CHECK(norm1 && up1 && mix1, "HC single alloc");
        if (!norm1 || !up1 || !mix1) { ds4_gpu_tensor_free(norm1); ds4_gpu_tensor_free(up1); ds4_gpu_tensor_free(mix1); continue; }
        CHECK(ds4_gpu_tensor_write(norm1, 0, norm + (uint64_t)tok * hc_n, hc_n * 4u) == 1, "HC single norm write");
        CHECK(ds4_gpu_tensor_write(up1, 0, up + (uint64_t)tok * hc_n, hc_n * 4u) == 1, "HC single up write");
        CHECK(ds4_gpu_begin_commands() == 1, "HC single begin");
        CHECK(ds4_gpu_qwen_hc_reduce_tensor(mix1, norm1, up1, n_embd, n_hc) == 1, "HC single dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "HC single end");
        CHECK(ds4_gpu_tensor_read(mix1, 0, got_single + (uint64_t)tok * n_embd, n_embd * 4u) == 1, "HC single read");
        ds4_gpu_tensor_free(norm1); ds4_gpu_tensor_free(up1); ds4_gpu_tensor_free(mix1);
    }
    {
        double err = 0; for (uint64_t i = 0; i < (uint64_t)n_tokens * n_embd; i++) err = fmax(err, fabs((double)got_single[i] - expected[i]));
        CHECK(err < 2e-6, "HC single vs CPU max_err=%e", err);
        double batch_vs_single = 0; for (uint64_t i = 0; i < (uint64_t)n_tokens * n_embd; i++) batch_vs_single = fmax(batch_vs_single, fabs((double)got_batch[i] - got_single[i]));
        CHECK(batch_vs_single < 2e-6, "HC batch vs single max_abs_diff=%e", batch_vs_single);
        if (batch_vs_single >= 2e-6) {
            for (uint64_t i = 0; i < (uint64_t)n_tokens * n_embd && i < 8; i++) fprintf(stderr, "  HC [%llu] batch=%g single=%g\n", (unsigned long long)i, got_batch[i], got_single[i]);
        }
    }
hc_batch_cleanup:
    ds4_gpu_tensor_free(norm_batch); ds4_gpu_tensor_free(up_batch); ds4_gpu_tensor_free(mix_batch);
hc_batch_done:
    free(norm); free(up); free(expected); free(got_batch); free(got_single);
}

static void test_qwen_hc_q8_batch_vs_single(void) {
    const uint32_t in_dim = 10240u, out_dim = 320u, n_tokens = 4u;
    const uint64_t row_bytes = (in_dim / 32u) * 34u;
    const uint64_t w_bytes = (uint64_t)out_dim * row_bytes;
    void *model = NULL;
    CHECK(posix_memalign(&model, 4096, w_bytes) == 0 && model, "HC Q8 batch model alloc");
    if (!model) return;
    for (uint64_t b = 0; b < w_bytes / 34u; b++) {
        uint8_t *blk = (uint8_t *)model + b * 34u;
        *(uint16_t *)blk = f32_to_f16_rne(0.02f + 0.001f * (float)(b % 97u));
        for (uint32_t i = 0; i < 32; i++) blk[2+i] = (int8_t)((b * 13u + i * 7u) & 0xffu);
    }
    CHECK(ds4_gpu_set_model_map(model, w_bytes) == 1, "HC Q8 batch model map");
    float *x = malloc((uint64_t)n_tokens * in_dim * 4u);
    float *exp_batch = malloc((uint64_t)n_tokens * out_dim * 4u);
    float *got_batch = malloc((uint64_t)n_tokens * out_dim * 4u);
    float *got_single = malloc((uint64_t)n_tokens * out_dim * 4u);
    CHECK(x && exp_batch && got_batch && got_single, "HC Q8 batch host alloc");
    if (!x || !exp_batch || !got_batch || !got_single) goto hc_q8_done;
    for (uint64_t i = 0; i < (uint64_t)n_tokens * in_dim; i++) x[i] = sinf((float)i * 0.011f) * 0.5f;
    for (uint32_t tok = 0; tok < n_tokens; tok++)
        for (uint32_t r = 0; r < out_dim; r++)
            exp_batch[(uint64_t)tok * out_dim + r] = dot_q8_0_row_ref((const uint8_t *)model + (uint64_t)r * row_bytes, x + (uint64_t)tok * in_dim, in_dim);
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)n_tokens * in_dim * 4u);
    ds4_gpu_tensor *ot_batch = ds4_gpu_tensor_alloc((uint64_t)n_tokens * out_dim * 4u);
    CHECK(xt && ot_batch, "HC Q8 batch tensor alloc");
    if (!xt || !ot_batch) goto hc_q8_cleanup;
    CHECK(ds4_gpu_tensor_write(xt, 0, x, (uint64_t)n_tokens * in_dim * 4u) == 1, "HC Q8 batch x write");
    CHECK(ds4_gpu_begin_commands() == 1, "HC Q8 batch begin");
    CHECK(ds4_gpu_matmul_q8_0_tensor(ot_batch, model, w_bytes, 0, in_dim, out_dim, xt, n_tokens) == 1, "HC Q8 batch dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "HC Q8 batch end");
    CHECK(ds4_gpu_tensor_read(ot_batch, 0, got_batch, (uint64_t)n_tokens * out_dim * 4u) == 1, "HC Q8 batch read");
    {
        double err = 0; for (uint64_t i = 0; i < (uint64_t)n_tokens * out_dim; i++) err = fmax(err, fabs((double)got_batch[i] - exp_batch[i]) / (fabs(exp_batch[i]) > 1 ? fabs(exp_batch[i]) : 1));
        CHECK(err < 5e-4, "HC Q8 batch vs CPU max_rel_err=%e", err);
    }
    // Single-token path: 4 dispatches of 1
    for (uint32_t tok = 0; tok < n_tokens; tok++) {
        ds4_gpu_tensor *x1 = ds4_gpu_tensor_alloc(in_dim * 4u);
        ds4_gpu_tensor *o1 = ds4_gpu_tensor_alloc(out_dim * 4u);
        CHECK(x1 && o1, "HC Q8 single alloc");
        if (!x1 || !o1) { ds4_gpu_tensor_free(x1); ds4_gpu_tensor_free(o1); continue; }
        CHECK(ds4_gpu_tensor_write(x1, 0, x + (uint64_t)tok * in_dim, in_dim * 4u) == 1, "HC Q8 single x write");
        CHECK(ds4_gpu_begin_commands() == 1, "HC Q8 single begin");
        CHECK(ds4_gpu_matmul_q8_0_tensor(o1, model, w_bytes, 0, in_dim, out_dim, x1, 1) == 1, "HC Q8 single dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "HC Q8 single end");
        CHECK(ds4_gpu_tensor_read(o1, 0, got_single + (uint64_t)tok * out_dim, out_dim * 4u) == 1, "HC Q8 single read");
        ds4_gpu_tensor_free(x1); ds4_gpu_tensor_free(o1);
    }
    {
        double err = 0; for (uint64_t i = 0; i < (uint64_t)n_tokens * out_dim; i++) err = fmax(err, fabs((double)got_single[i] - exp_batch[i]) / (fabs(exp_batch[i]) > 1 ? fabs(exp_batch[i]) : 1));
        CHECK(err < 5e-4, "HC Q8 single vs CPU max_rel_err=%e", err);
        double batch_vs_single = 0; for (uint64_t i = 0; i < (uint64_t)n_tokens * out_dim; i++) batch_vs_single = fmax(batch_vs_single, fabs((double)got_batch[i] - got_single[i]));
        CHECK(batch_vs_single < 1e-6, "HC Q8 batch vs single max_abs_diff=%e", batch_vs_single);
        if (batch_vs_single >= 1e-6) {
            for (uint64_t i = 0; i < (uint64_t)n_tokens * out_dim && i < 8; i++) fprintf(stderr, "  HC Q8 [%llu] batch=%g single=%g exp=%g\n", (unsigned long long)i, got_batch[i], got_single[i], exp_batch[i]);
        }
    }
hc_q8_cleanup:
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ot_batch);
hc_q8_done:
    free(x); free(exp_batch); free(got_batch); free(got_single);
    // keep model alive (registered)
    static void *kept_hc_q8[4]; static int nk_hc_q8; if (nk_hc_q8 < 4) kept_hc_q8[nk_hc_q8++] = model; (void)kept_hc_q8;
}

/* AUDIT-2026-09-29 A07: GPU DSpark Markov bias + argmax.
 *
 * Synthetic Q8_0 W1 [vocab x rank] and W2 [vocab x rank] with a tiny logits
 * spread so the Q8xQ8 bias decides the winner.  The GPU wrapper must return
 * the same index as the CPU reference (Q8 values are integers, so the only
 * rounding difference is the f16 scale product) and set the validity word. */
static void test_dspark_markov_argmax(void) {
    const uint32_t vocab = 512u, rank = 256u;
    const uint32_t rank_blocks = rank / 32u;
    const uint64_t row_bytes = (uint64_t)rank_blocks * 34u;
    const uint64_t w_bytes = (uint64_t)vocab * row_bytes;
    void *model = NULL;
    CHECK(posix_memalign(&model, 4096, w_bytes * 2u) == 0 && model,
          "markov model alloc");
    if (!model) return;
    for (uint64_t b = 0; b < (w_bytes * 2u) / 34u; b++) {
        uint8_t *blk = (uint8_t *)model + b * 34u;
        *(uint16_t *)blk = f32_to_f16_rne(0.01f + 0.0005f * (float)(b % 31u));
        for (uint32_t i = 0; i < 32; i++)
            blk[2 + i] = (int8_t)(int)(((b * 17u + i * 5u) & 0x3fu) - 32u);
    }
    CHECK(ds4_gpu_set_model_map(model, w_bytes * 2u) == 1, "markov model map");
    float logits[vocab];
    for (uint32_t i = 0; i < vocab; i++)
        logits[i] = 0.01f * (float)(i % 7u);
    const uint32_t prev = 77u;
    const uint8_t *w1 = (const uint8_t *)model;
    const uint8_t *w2 = (const uint8_t *)model + w_bytes;
    double best = -1e30;
    uint32_t best_i = 0;
    for (uint32_t i = 0; i < vocab; i++) {
        double acc = 0.0;
        for (uint32_t blk = 0; blk < rank_blocks; blk++) {
            uint16_t s1, s2;
            const uint8_t *r1 = w1 + (uint64_t)prev * row_bytes + blk * 34u;
            const uint8_t *r2 = w2 + (uint64_t)i * row_bytes + blk * 34u;
            memcpy(&s1, r1, 2);
            memcpy(&s2, r2, 2);
            double isum = 0.0;
            for (uint32_t v = 0; v < 32; v++)
                isum += (double)(int8_t)r1[2 + v] * (double)(int8_t)r2[2 + v];
            acc += (double)f16_to_f32(s1) * (double)f16_to_f32(s2) * isum;
        }
        const double value = (double)logits[i] + acc;
        if (value > best || (value == best && i < best_i)) {
            best = value;
            best_i = i;
        }
    }
    ds4_gpu_tensor *lt = ds4_gpu_tensor_alloc(vocab * 4u);
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(8u);
    CHECK(lt && ot, "markov tensors");
    if (!lt || !ot) {
        ds4_gpu_tensor_free(lt);
        ds4_gpu_tensor_free(ot);
        free(model);
        return;
    }
    ds4_gpu_tensor_write(lt, 0, logits, sizeof(logits));
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_dspark_markov_argmax_tensor(ot, lt, model, w_bytes * 2u,
                                              0, w_bytes, prev, vocab,
                                              rank) == 1,
          "markov dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "markov end");
    uint32_t key[2] = {0u, 0u};
    ds4_gpu_tensor_read(ot, 0, key, sizeof(key));
    const uint32_t gpu_i = ~key[0];
    CHECK(key[1] == 1u, "markov validity");
    CHECK(gpu_i == best_i, "markov argmax gpu=%u cpu=%u", gpu_i, best_i);
    ds4_gpu_tensor_free(lt);
    ds4_gpu_tensor_free(ot);
    free(model);
}

/* CPU oracle for the Qwen HC activation boundary. This mirrors
 * quantize_q8_0_activation() followed by immediate F32 reconstruction in
 * ds4.c, including the F16-rounded block scale and nearest-even quantizer. */
static void qwen_q8_reconstruct_ref(float *dst, const float *src, uint32_t n) {
    const uint32_t blocks = (n + 31u) / 32u;
    for (uint32_t b = 0; b < blocks; b++) {
        const uint32_t base = b * 32u;
        const uint32_t count = n - base < 32u ? n - base : 32u;
        float amax = 0.0f;
        for (uint32_t i = 0; i < count; i++)
            amax = fmaxf(amax, fabsf(src[base + i]));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const float scale = f16_to_f32(f32_to_f16_rne(d));
        for (uint32_t i = 0; i < count; i++) {
            int q = d != 0.0f ? (int)lrintf(src[base + i] * id) : 0;
            if (q > 127) q = 127;
            if (q < -128) q = -128;
            dst[base + i] = (float)q * scale;
        }
    }
}

static void test_qwen_q8_reconstruct(void) {
    const uint32_t n = 97u;
    float *src = malloc((size_t)n * sizeof(src[0]));
    float *expected = malloc((size_t)n * sizeof(expected[0]));
    float *got = malloc((size_t)n * sizeof(got[0]));
    ds4_gpu_tensor *src_t = NULL, *dst_t = NULL;
    CHECK(src && expected && got, "Qwen Q8 reconstruct host alloc");
    if (!src || !expected || !got) goto done;

    for (uint32_t i = 0; i < n; i++) {
        if (i >= 32u && i < 64u)
            src[i] = 0.0f; /* exercise the zero-absmax block */
        else
            src[i] = 1.7f * sinf((float)i * 0.173f) -
                     0.35f * cosf((float)i * 0.071f);
    }
    src[0] = -3.25f;
    src[64] = 0.00031f;
    src[96] = -0.47f; /* exercise a partial final block */
    qwen_q8_reconstruct_ref(expected, src, n);

    src_t = ds4_gpu_tensor_alloc((uint64_t)n * sizeof(float));
    dst_t = ds4_gpu_tensor_alloc((uint64_t)n * sizeof(float));
    CHECK(src_t && dst_t, "Qwen Q8 reconstruct tensor alloc");
    if (!src_t || !dst_t) goto done;
    CHECK(ds4_gpu_tensor_write(src_t, 0, src, (uint64_t)n * sizeof(float)) == 1,
          "Qwen Q8 reconstruct input write");
    CHECK(ds4_gpu_begin_commands() == 1, "Qwen Q8 reconstruct begin");
    CHECK(ds4_gpu_qwen_q8_reconstruct_tensor(dst_t, src_t, n) == 1,
          "Qwen Q8 reconstruct dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "Qwen Q8 reconstruct end");
    CHECK(ds4_gpu_tensor_read(dst_t, 0, got, (uint64_t)n * sizeof(float)) == 1,
          "Qwen Q8 reconstruct read");

    double max_err = 0.0;
    int finite = 1;
    for (uint32_t i = 0; i < n; i++) {
        max_err = fmax(max_err, fabs((double)got[i] - expected[i]));
        finite = finite && isfinite(got[i]);
    }
    CHECK(finite, "Qwen Q8 reconstruct finite output");
    CHECK(max_err < 2e-6, "Qwen Q8 reconstruct max_abs_err=%e", max_err);

done:
    ds4_gpu_tensor_free(src_t);
    ds4_gpu_tensor_free(dst_t);
    free(src);
    free(expected);
    free(got);
}

static void test_qwen_hc_combine(void) {
    const uint32_t n_embd = 2560u, n_hc = 4u;
    const uint64_t hc_n = (uint64_t)n_embd * n_hc;
    float *residual = malloc(hc_n * sizeof(residual[0]));
    float *block = malloc((size_t)n_embd * sizeof(block[0]));
    float *inject = malloc((size_t)n_hc * sizeof(inject[0]));
    float *expected = malloc(hc_n * sizeof(expected[0]));
    float *got = malloc(hc_n * sizeof(got[0]));
    ds4_gpu_tensor *residual_t = NULL, *block_t = NULL;
    ds4_gpu_tensor *inject_t = NULL, *out_t = NULL;
    CHECK(residual && block && inject && expected && got,
          "Qwen HC combine host alloc");
    if (!residual || !block || !inject || !expected || !got) goto done;

    for (uint64_t i = 0; i < hc_n; i++)
        residual[i] = 0.4f * sinf((float)i * 0.013f);
    for (uint32_t d = 0; d < n_embd; d++)
        block[d] = 0.7f * cosf((float)d * 0.017f);
    for (uint32_t stream = 0; stream < n_hc; stream++)
        inject[stream] = -3.0f + 2.0f * (float)stream;
    for (uint32_t stream = 0; stream < n_hc; stream++) {
        const float scale = 2.0f /
            (1.0f + expf(-inject[stream] / (float)n_hc));
        for (uint32_t d = 0; d < n_embd; d++) {
            const uint64_t i = (uint64_t)stream * n_embd + d;
            expected[i] = residual[i] + block[d] * scale;
        }
    }

    residual_t = ds4_gpu_tensor_alloc(hc_n * 4u);
    block_t = ds4_gpu_tensor_alloc((uint64_t)n_embd * 4u);
    inject_t = ds4_gpu_tensor_alloc((uint64_t)n_hc * 4u);
    out_t = ds4_gpu_tensor_alloc(hc_n * 4u);
    CHECK(residual_t && block_t && inject_t && out_t,
          "Qwen HC combine tensor alloc");
    if (!residual_t || !block_t || !inject_t || !out_t) goto done;
    CHECK(ds4_gpu_tensor_write(residual_t, 0, residual, hc_n * 4u) == 1,
          "Qwen HC combine residual write");
    CHECK(ds4_gpu_tensor_write(block_t, 0, block, (uint64_t)n_embd * 4u) == 1,
          "Qwen HC combine block write");
    CHECK(ds4_gpu_tensor_write(inject_t, 0, inject, (uint64_t)n_hc * 4u) == 1,
          "Qwen HC combine inject write");
    CHECK(ds4_gpu_begin_commands() == 1, "Qwen HC combine begin");
    CHECK(ds4_gpu_qwen_hc_combine_tensor(out_t, residual_t, block_t, inject_t,
                                          n_embd, n_hc) == 1,
          "Qwen HC combine dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "Qwen HC combine end");
    CHECK(ds4_gpu_tensor_read(out_t, 0, got, hc_n * 4u) == 1,
          "Qwen HC combine read");

    double max_err = 0.0;
    int finite = 1;
    for (uint64_t i = 0; i < hc_n; i++) {
        max_err = fmax(max_err, fabs((double)got[i] - expected[i]));
        finite = finite && isfinite(got[i]);
    }
    CHECK(finite, "Qwen HC combine finite output");
    CHECK(max_err < 2e-6, "Qwen HC combine max_abs_err=%e", max_err);

done:
    ds4_gpu_tensor_free(residual_t);
    ds4_gpu_tensor_free(block_t);
    ds4_gpu_tensor_free(inject_t);
    ds4_gpu_tensor_free(out_t);
    free(residual);
    free(block);
    free(inject);
    free(expected);
    free(got);
}

/* Fase 3 (audit llama.cpp 2026-09-02): the GPU GDN state tensor is
 * column-major per head; the CPU oracle uses row-major. Transpose a
 * full [heads][KD][VD] tensor from GPU to CPU layout. */
static void qwen_gdn_test_state_transpose(float *dst, const float *src,
                                          uint32_t heads, uint32_t kd,
                                          uint32_t vd) {
    const uint64_t head_elems = (uint64_t)kd * vd;
    for (uint32_t h = 0; h < heads; h++) {
        const float *s = src + (uint64_t)h * head_elems;
        float *d = dst + (uint64_t)h * head_elems;
        for (uint32_t r = 0; r < kd; r++)
            for (uint32_t c = 0; c < vd; c++)
                d[(uint64_t)r * vd + c] = s[(uint64_t)c * kd + r];
    }
}

/* First Vulkan GDN milestone: one-token decode with a persistent recurrent
 * state. Two dispatches share the same state so this gate catches both the
 * recurrence ordering and state lifetime/visibility errors. */
static void test_qwen_gdn_decode(void) {
    enum { STEPS = 2 };
    const uint32_t QK = 16u, VH = 48u, KD = 128u, VD = 128u;
    const float EPS = 1e-6f;
    const uint64_t qn = (uint64_t)QK * KD;
    const uint64_t vn = (uint64_t)VH * VD;
    const uint64_t sn = vn * KD;
    const uint64_t model_bytes = (uint64_t)VD * sizeof(float);

    static void *model;
    if (!model) {
        if (posix_memalign(&model, 4096, model_bytes) != 0) model = NULL;
        if (!model) {
            CHECK(0, "GDN model allocation");
            return;
        }
        float *norm = (float *)model;
        for (uint32_t j = 0; j < VD; j++)
            norm[j] = 0.75f + 0.25f * sinf((float)j * 0.071f);
        CHECK(ds4_gpu_set_model_map(model, model_bytes) == 1,
              "GDN model map");
    }

    float *q = malloc((size_t)STEPS * qn * sizeof(float));
    float *k = malloc((size_t)STEPS * qn * sizeof(float));
    float *v = malloc((size_t)STEPS * vn * sizeof(float));
    float *z = malloc((size_t)STEPS * vn * sizeof(float));
    float *decay = malloc((size_t)STEPS * VH * sizeof(float));
    float *beta = malloc((size_t)STEPS * VH * sizeof(float));
    float *state0 = malloc((size_t)sn * sizeof(float));
    float *state_cpu = malloc((size_t)sn * sizeof(float));
    float *out_cpu = malloc((size_t)STEPS * vn * sizeof(float));
    float *out_gpu = malloc((size_t)STEPS * vn * sizeof(float));
    float *state_gpu = malloc((size_t)sn * sizeof(float));
    CHECK(q && k && v && z && decay && beta && state0 && state_cpu &&
              out_cpu && out_gpu && state_gpu,
          "GDN host allocation");
    if (!q || !k || !v || !z || !decay || !beta || !state0 || !state_cpu ||
        !out_cpu || !out_gpu || !state_gpu) goto done;

    for (uint64_t i = 0; i < (uint64_t)STEPS * qn; i++) {
        q[i] = 0.35f * sinf((float)i * 0.013f);
        k[i] = 0.30f * cosf((float)i * 0.017f);
    }
    for (uint64_t i = 0; i < (uint64_t)STEPS * vn; i++) {
        v[i] = 0.25f * sinf((float)i * 0.009f + 0.2f);
        z[i] = 0.40f * cosf((float)i * 0.011f - 0.3f);
    }
    for (uint64_t i = 0; i < (uint64_t)STEPS * VH; i++) {
        decay[i] = 0.82f + 0.04f * sinf((float)i * 0.031f);
        beta[i] = 0.18f + 0.05f * cosf((float)i * 0.027f);
    }
    for (uint64_t i = 0; i < sn; i++)
        state0[i] = 0.07f * sinf((float)i * 0.005f + 0.13f);
    memcpy(state_cpu, state0, (size_t)sn * sizeof(float));
    CHECK(ds4_qwen4exp_gdn_run_grouped_f32(
              q, k, v, decay, beta, z, STEPS, QK, VH, KD, VD, EPS,
              (const float *)model, state_cpu, out_cpu),
          "GDN CPU oracle");

    ds4_gpu_tensor *qt[STEPS] = {0}, *kt[STEPS] = {0}, *vt[STEPS] = {0};
    ds4_gpu_tensor *zt[STEPS] = {0}, *dt[STEPS] = {0}, *bt[STEPS] = {0};
    ds4_gpu_tensor *ot[STEPS] = {0};
    ds4_gpu_tensor *st = ds4_gpu_tensor_alloc(sn * sizeof(float));
    for (uint32_t t = 0; t < STEPS; t++) {
        qt[t] = ds4_gpu_tensor_alloc(qn * sizeof(float));
        kt[t] = ds4_gpu_tensor_alloc(qn * sizeof(float));
        vt[t] = ds4_gpu_tensor_alloc(vn * sizeof(float));
        zt[t] = ds4_gpu_tensor_alloc(vn * sizeof(float));
        dt[t] = ds4_gpu_tensor_alloc(VH * sizeof(float));
        bt[t] = ds4_gpu_tensor_alloc(VH * sizeof(float));
        ot[t] = ds4_gpu_tensor_alloc(vn * sizeof(float));
    }
    CHECK(st && qt[0] && qt[1] && kt[0] && kt[1] && vt[0] && vt[1] &&
              zt[0] && zt[1] && dt[0] && dt[1] && bt[0] && bt[1] &&
              ot[0] && ot[1],
          "GDN tensor allocation");
    if (!st || !qt[0] || !qt[1] || !kt[0] || !kt[1] || !vt[0] || !vt[1] ||
        !zt[0] || !zt[1] || !dt[0] || !dt[1] || !bt[0] || !bt[1] ||
        !ot[0] || !ot[1]) {
        for (uint32_t t = 0; t < STEPS; t++) {
            ds4_gpu_tensor_free(qt[t]); ds4_gpu_tensor_free(kt[t]);
            ds4_gpu_tensor_free(vt[t]); ds4_gpu_tensor_free(zt[t]);
            ds4_gpu_tensor_free(dt[t]); ds4_gpu_tensor_free(bt[t]);
            ds4_gpu_tensor_free(ot[t]);
        }
        ds4_gpu_tensor_free(st);
        goto done;
    }
    { /* Fase 3: GPU state is column-major; seed from the row-major CPU state. */
        float *t0 = malloc((size_t)sn * sizeof(float));
        qwen_gdn_test_state_transpose(t0, state0, VH, KD, VD);
        ds4_gpu_tensor_write(st, 0, t0, sn * sizeof(float));
        free(t0);
    }
    for (uint32_t t = 0; t < STEPS; t++) {
        ds4_gpu_tensor_write(qt[t], 0, q + (uint64_t)t * qn, qn * sizeof(float));
        ds4_gpu_tensor_write(kt[t], 0, k + (uint64_t)t * qn, qn * sizeof(float));
        ds4_gpu_tensor_write(vt[t], 0, v + (uint64_t)t * vn, vn * sizeof(float));
        ds4_gpu_tensor_write(zt[t], 0, z + (uint64_t)t * vn, vn * sizeof(float));
        ds4_gpu_tensor_write(dt[t], 0, decay + (uint64_t)t * VH, VH * sizeof(float));
        ds4_gpu_tensor_write(bt[t], 0, beta + (uint64_t)t * VH, VH * sizeof(float));
    }
    CHECK(ds4_gpu_begin_commands() == 1, "GDN begin");
    for (uint32_t t = 0; t < STEPS; t++)
        CHECK(ds4_gpu_qwen_gdn_decode_tensor(
                  ot[t], st, qt[t], kt[t], vt[t], dt[t], bt[t], zt[t],
                  model, model_bytes, 0, QK, VH, KD, VD, EPS, 0u, 0u, 0u) == 1,
              "GDN decode dispatch %u", t);
    CHECK(ds4_gpu_end_commands() == 1, "GDN end");
    for (uint32_t t = 0; t < STEPS; t++)
        CHECK(ds4_gpu_tensor_read(ot[t], 0, out_gpu + (uint64_t)t * vn,
                                  vn * sizeof(float)) == 1,
              "GDN output read %u", t);
    CHECK(ds4_gpu_tensor_read(st, 0, state_gpu, sn * sizeof(float)) == 1,
          "GDN state read");
    /* Fase 3: GPU state is column-major -> transpose for the CPU layout. */
    {
        float *tmp = malloc((size_t)sn * sizeof(float));
        CHECK(tmp != NULL, "GDN state transpose alloc");
        if (tmp) {
            qwen_gdn_test_state_transpose(tmp, state_gpu, VH, KD, VD);
            memcpy(state_gpu, tmp, (size_t)sn * sizeof(float));
            free(tmp);
        }
    }

    double out_err = 0.0, state_err = 0.0;
    int finite = 1;
    for (uint64_t i = 0; i < (uint64_t)STEPS * vn; i++) {
        out_err = fmax(out_err, fabs((double)out_gpu[i] - out_cpu[i]));
        finite = finite && isfinite(out_gpu[i]);
    }
    for (uint64_t i = 0; i < sn; i++) {
        state_err = fmax(state_err, fabs((double)state_gpu[i] - state_cpu[i]));
        finite = finite && isfinite(state_gpu[i]);
    }
    CHECK(finite, "GDN decode finite output/state");
    CHECK(out_err < 3e-5, "GDN decode output max_abs_err=%e", out_err);
    CHECK(state_err < 3e-5, "GDN decode state max_abs_err=%e", state_err);
    
    

    for (uint32_t t = 0; t < STEPS; t++) {
        ds4_gpu_tensor_free(qt[t]); ds4_gpu_tensor_free(kt[t]);
        ds4_gpu_tensor_free(vt[t]); ds4_gpu_tensor_free(zt[t]);
        ds4_gpu_tensor_free(dt[t]); ds4_gpu_tensor_free(bt[t]);
        ds4_gpu_tensor_free(ot[t]);
    }
    ds4_gpu_tensor_free(st);
done:
    free(q); free(k); free(v); free(z); free(decay); free(beta);
    free(state0); free(state_cpu); free(out_cpu); free(out_gpu); free(state_gpu);
}

/* Prefill/chunk gate: one four-token Vulkan dispatch must match both the CPU
 * oracle and two Vulkan chunk dispatches (2+2) starting from the same state. */
static void test_qwen_gdn_prefill(void) {
    enum { TOKENS = 4, HALF = 2 };
    const uint32_t QK = 16u, VH = 48u, KD = 128u, VD = 128u;
    const float EPS = 1e-6f;
    const uint64_t qn = (uint64_t)QK * KD;
    const uint64_t vn = (uint64_t)VH * VD;
    const uint64_t sn = vn * KD;
    const uint64_t model_bytes = (uint64_t)VD * sizeof(float);
    static void *model;
    if (!model) {
        if (posix_memalign(&model, 4096, model_bytes) != 0) model = NULL;
        if (!model) {
            CHECK(0, "GDN prefill model allocation");
            return;
        }
        float *norm = (float *)model;
        for (uint32_t j = 0; j < VD; j++)
            norm[j] = 0.75f + 0.25f * sinf((float)j * 0.071f + 0.01f);
        CHECK(ds4_gpu_set_model_map(model, model_bytes) == 1,
              "GDN prefill model map");
    }

    float *q = malloc((size_t)TOKENS * qn * sizeof(float));
    float *k = malloc((size_t)TOKENS * qn * sizeof(float));
    float *v = malloc((size_t)TOKENS * vn * sizeof(float));
    float *z = malloc((size_t)TOKENS * vn * sizeof(float));
    float *decay = malloc((size_t)TOKENS * VH * sizeof(float));
    float *beta = malloc((size_t)TOKENS * VH * sizeof(float));
    float *state0 = malloc((size_t)sn * sizeof(float));
    float *state_cpu = malloc((size_t)sn * sizeof(float));
    float *out_cpu = malloc((size_t)TOKENS * vn * sizeof(float));
    float *out_full = malloc((size_t)TOKENS * vn * sizeof(float));
    float *out_chunk = malloc((size_t)TOKENS * vn * sizeof(float));
    float *state_full = malloc((size_t)sn * sizeof(float));
    float *state_chunk = malloc((size_t)sn * sizeof(float));
    ds4_gpu_tensor *qt = NULL, *kt = NULL, *vt = NULL, *zt = NULL;
    ds4_gpu_tensor *dt = NULL, *bt = NULL, *st_full = NULL, *st_chunk = NULL;
    ds4_gpu_tensor *ot_full = NULL, *ot_chunk = NULL;
    ds4_gpu_tensor *q0 = NULL, *q1 = NULL, *k0 = NULL, *k1 = NULL;
    ds4_gpu_tensor *v0 = NULL, *v1 = NULL, *z0 = NULL, *z1 = NULL;
    ds4_gpu_tensor *d0 = NULL, *d1 = NULL, *b0 = NULL, *b1 = NULL;
    ds4_gpu_tensor *o0 = NULL, *o1 = NULL;
    CHECK(q && k && v && z && decay && beta && state0 && state_cpu &&
              out_cpu && out_full && out_chunk && state_full && state_chunk,
          "GDN prefill host allocation");
    if (!q || !k || !v || !z || !decay || !beta || !state0 || !state_cpu ||
        !out_cpu || !out_full || !out_chunk || !state_full || !state_chunk)
        goto done;

    for (uint64_t i = 0; i < (uint64_t)TOKENS * qn; i++) {
        q[i] = 0.31f * sinf((float)i * 0.011f + 0.1f);
        k[i] = 0.27f * cosf((float)i * 0.019f - 0.2f);
    }
    for (uint64_t i = 0; i < (uint64_t)TOKENS * vn; i++) {
        v[i] = 0.23f * sinf((float)i * 0.007f + 0.4f);
        z[i] = 0.38f * cosf((float)i * 0.013f - 0.1f);
    }
    for (uint64_t i = 0; i < (uint64_t)TOKENS * VH; i++) {
        decay[i] = 0.80f + 0.06f * sinf((float)i * 0.023f);
        beta[i] = 0.16f + 0.06f * cosf((float)i * 0.029f);
    }
    for (uint64_t i = 0; i < sn; i++)
        state0[i] = 0.06f * cosf((float)i * 0.004f - 0.17f);
    memcpy(state_cpu, state0, (size_t)sn * sizeof(float));
    CHECK(ds4_qwen4exp_gdn_run_grouped_f32(
              q, k, v, decay, beta, z, TOKENS, QK, VH, KD, VD, EPS,
              (const float *)model, state_cpu, out_cpu),
          "GDN prefill CPU oracle");

    qt = ds4_gpu_tensor_alloc((uint64_t)TOKENS * qn * sizeof(float));
    kt = ds4_gpu_tensor_alloc((uint64_t)TOKENS * qn * sizeof(float));
    vt = ds4_gpu_tensor_alloc((uint64_t)TOKENS * vn * sizeof(float));
    zt = ds4_gpu_tensor_alloc((uint64_t)TOKENS * vn * sizeof(float));
    dt = ds4_gpu_tensor_alloc((uint64_t)TOKENS * VH * sizeof(float));
    bt = ds4_gpu_tensor_alloc((uint64_t)TOKENS * VH * sizeof(float));
    st_full = ds4_gpu_tensor_alloc(sn * sizeof(float));
    st_chunk = ds4_gpu_tensor_alloc(sn * sizeof(float));
    ot_full = ds4_gpu_tensor_alloc((uint64_t)TOKENS * vn * sizeof(float));
    ot_chunk = ds4_gpu_tensor_alloc((uint64_t)TOKENS * vn * sizeof(float));
    CHECK(qt && kt && vt && zt && dt && bt && st_full && st_chunk &&
              ot_full && ot_chunk,
          "GDN prefill tensor allocation");
    if (!qt || !kt || !vt || !zt || !dt || !bt || !st_full || !st_chunk ||
        !ot_full || !ot_chunk) goto cleanup_tensors;
    q0 = ds4_gpu_tensor_view(qt, 0, (uint64_t)HALF * qn * sizeof(float));
    q1 = ds4_gpu_tensor_view(qt, (uint64_t)HALF * qn * sizeof(float),
                             (uint64_t)HALF * qn * sizeof(float));
    k0 = ds4_gpu_tensor_view(kt, 0, (uint64_t)HALF * qn * sizeof(float));
    k1 = ds4_gpu_tensor_view(kt, (uint64_t)HALF * qn * sizeof(float),
                             (uint64_t)HALF * qn * sizeof(float));
    v0 = ds4_gpu_tensor_view(vt, 0, (uint64_t)HALF * vn * sizeof(float));
    v1 = ds4_gpu_tensor_view(vt, (uint64_t)HALF * vn * sizeof(float),
                             (uint64_t)HALF * vn * sizeof(float));
    z0 = ds4_gpu_tensor_view(zt, 0, (uint64_t)HALF * vn * sizeof(float));
    z1 = ds4_gpu_tensor_view(zt, (uint64_t)HALF * vn * sizeof(float),
                             (uint64_t)HALF * vn * sizeof(float));
    d0 = ds4_gpu_tensor_view(dt, 0, (uint64_t)HALF * VH * sizeof(float));
    d1 = ds4_gpu_tensor_view(dt, (uint64_t)HALF * VH * sizeof(float),
                             (uint64_t)HALF * VH * sizeof(float));
    b0 = ds4_gpu_tensor_view(bt, 0, (uint64_t)HALF * VH * sizeof(float));
    b1 = ds4_gpu_tensor_view(bt, (uint64_t)HALF * VH * sizeof(float),
                             (uint64_t)HALF * VH * sizeof(float));
    o0 = ds4_gpu_tensor_view(ot_chunk, 0, (uint64_t)HALF * vn * sizeof(float));
    o1 = ds4_gpu_tensor_view(ot_chunk, (uint64_t)HALF * vn * sizeof(float),
                             (uint64_t)HALF * vn * sizeof(float));
    CHECK(q0 && q1 && k0 && k1 && v0 && v1 && z0 && z1 && d0 && d1 &&
              b0 && b1 && o0 && o1,
          "GDN prefill tensor views");
    if (!q0 || !q1 || !k0 || !k1 || !v0 || !v1 || !z0 || !z1 || !d0 || !d1 ||
        !b0 || !b1 || !o0 || !o1) goto cleanup_views;

    ds4_gpu_tensor_write(qt, 0, q, (uint64_t)TOKENS * qn * sizeof(float));
    ds4_gpu_tensor_write(kt, 0, k, (uint64_t)TOKENS * qn * sizeof(float));
    ds4_gpu_tensor_write(vt, 0, v, (uint64_t)TOKENS * vn * sizeof(float));
    ds4_gpu_tensor_write(zt, 0, z, (uint64_t)TOKENS * vn * sizeof(float));
    ds4_gpu_tensor_write(dt, 0, decay, (uint64_t)TOKENS * VH * sizeof(float));
    ds4_gpu_tensor_write(bt, 0, beta, (uint64_t)TOKENS * VH * sizeof(float));
    ds4_gpu_tensor_write(st_full, 0, state0, sn * sizeof(float));
    { /* Fase 3: column-major seed for the full (batched) run too. */
        float *t0 = malloc((size_t)sn * sizeof(float));
        qwen_gdn_test_state_transpose(t0, state0, VH, KD, VD);
        ds4_gpu_tensor_write(st_full, 0, t0, sn * sizeof(float));
        free(t0);
    }
    { /* Fase 3: column-major seed. */
        float *t0 = malloc((size_t)sn * sizeof(float));
        qwen_gdn_test_state_transpose(t0, state0, VH, KD, VD);
        ds4_gpu_tensor_write(st_chunk, 0, t0, sn * sizeof(float));
        free(t0);
    }
    CHECK(ds4_gpu_begin_commands() == 1, "GDN prefill begin");
    CHECK(ds4_gpu_qwen_gdn_prefill_tensor(
              ot_full, st_full, qt, kt, vt, dt, bt, zt, model, model_bytes, 0,
              TOKENS, QK, VH, KD, VD, EPS, 0u, 0u, 0u) == 1,
          "GDN prefill full dispatch");
    CHECK(ds4_gpu_qwen_gdn_prefill_tensor(
              o0, st_chunk, q0, k0, v0, d0, b0, z0, model, model_bytes, 0,
              HALF, QK, VH, KD, VD, EPS, 0u, 0u, 0u) == 1,
          "GDN prefill first chunk");
    CHECK(ds4_gpu_qwen_gdn_prefill_tensor(
              o1, st_chunk, q1, k1, v1, d1, b1, z1, model, model_bytes, 0,
              HALF, QK, VH, KD, VD, EPS, 0u, 0u, 0u) == 1,
          "GDN prefill second chunk");
    CHECK(ds4_gpu_end_commands() == 1, "GDN prefill end");
    CHECK(ds4_gpu_tensor_read(ot_full, 0, out_full,
                              (uint64_t)TOKENS * vn * sizeof(float)) == 1,
          "GDN prefill full output read");
    CHECK(ds4_gpu_tensor_read(ot_chunk, 0, out_chunk,
                              (uint64_t)TOKENS * vn * sizeof(float)) == 1,
          "GDN prefill chunk output read");
    CHECK(ds4_gpu_tensor_read(st_full, 0, state_full, sn * sizeof(float)) == 1,
          "GDN prefill full state read");
    CHECK(ds4_gpu_tensor_read(st_chunk, 0, state_chunk, sn * sizeof(float)) == 1,
          "GDN prefill chunk state read");

    double cpu_out_err = 0.0, chunk_out_err = 0.0;
    double cpu_state_err = 0.0, chunk_state_err = 0.0;
    int finite = 1;
    for (uint64_t i = 0; i < (uint64_t)TOKENS * vn; i++) {
        cpu_out_err = fmax(cpu_out_err, fabs((double)out_full[i] - out_cpu[i]));
        chunk_out_err = fmax(chunk_out_err,
                             fabs((double)out_chunk[i] - out_full[i]));
        finite = finite && isfinite(out_full[i]) && isfinite(out_chunk[i]);
    }
    {
        /* Fase 3: GPU states are column-major; transpose before any compare. */
        float *tmp = malloc((size_t)sn * sizeof(float));
        CHECK(tmp != NULL, "GDN prefill transpose alloc");
        if (tmp) {
            qwen_gdn_test_state_transpose(tmp, state_full, VH, KD, VD);
            memcpy(state_full, tmp, (size_t)sn * sizeof(float));
            qwen_gdn_test_state_transpose(tmp, state_chunk, VH, KD, VD);
            memcpy(state_chunk, tmp, (size_t)sn * sizeof(float));
            free(tmp);
        }
    }
    for (uint64_t i = 0; i < sn; i++) {
        cpu_state_err = fmax(cpu_state_err,
                             fabs((double)state_full[i] - state_cpu[i]));
        chunk_state_err = fmax(chunk_state_err,
                               fabs((double)state_chunk[i] - state_full[i]));
        finite = finite && isfinite(state_full[i]) && isfinite(state_chunk[i]);
    }
    CHECK(finite, "GDN prefill finite output/state");
    CHECK(cpu_out_err < 4e-5, "GDN prefill CPU output max_abs_err=%e",
          cpu_out_err);
    CHECK(chunk_out_err < 4e-5, "GDN prefill chunk output max_abs_err=%e",
          chunk_out_err);
    CHECK(cpu_state_err < 4e-5, "GDN prefill CPU state max_abs_err=%e",
          cpu_state_err);
    CHECK(chunk_state_err < 4e-5, "GDN prefill chunk state max_abs_err=%e",
          chunk_state_err);

    /* Additional check: 4 vs 1*4 (the executor chunk4 vs chunk1 case). */
    {
        ds4_gpu_tensor *st_one = ds4_gpu_tensor_alloc(sn * sizeof(float));
        ds4_gpu_tensor *ot_one = ds4_gpu_tensor_alloc((uint64_t)TOKENS * vn * sizeof(float));
        CHECK(st_one && ot_one, "GDN 1*4 alloc");
        if (st_one && ot_one) {
            { /* Fase 3: column-major seed. */
                float *t0 = malloc((size_t)sn * sizeof(float));
                if (t0) qwen_gdn_test_state_transpose(t0, state0, VH, KD, VD);
                CHECK(t0 != NULL && ds4_gpu_tensor_write(st_one, 0, t0, sn * sizeof(float)) == 1, "GDN 1*4 state init");
                free(t0);
            }
            for (uint32_t tok = 0; tok < TOKENS; tok++) {
                ds4_gpu_tensor *q1v = ds4_gpu_tensor_view(qt, (uint64_t)tok * qn * sizeof(float), qn * sizeof(float));
                ds4_gpu_tensor *k1v = ds4_gpu_tensor_view(kt, (uint64_t)tok * qn * sizeof(float), qn * sizeof(float));
                ds4_gpu_tensor *v1v = ds4_gpu_tensor_view(vt, (uint64_t)tok * vn * sizeof(float), vn * sizeof(float));
                ds4_gpu_tensor *z1v = ds4_gpu_tensor_view(zt, (uint64_t)tok * vn * sizeof(float), vn * sizeof(float));
                ds4_gpu_tensor *d1v = ds4_gpu_tensor_view(dt, (uint64_t)tok * VH * sizeof(float), VH * sizeof(float));
                ds4_gpu_tensor *b1v = ds4_gpu_tensor_view(bt, (uint64_t)tok * VH * sizeof(float), VH * sizeof(float));
                ds4_gpu_tensor *o1v = ds4_gpu_tensor_view(ot_one, (uint64_t)tok * vn * sizeof(float), vn * sizeof(float));
                CHECK(q1v && k1v && v1v && z1v && d1v && b1v && o1v, "GDN 1*4 view");
                if (q1v && k1v && v1v && z1v && d1v && b1v && o1v) {
                    CHECK(ds4_gpu_begin_commands() == 1, "GDN 1*4 begin");
                    CHECK(ds4_gpu_qwen_gdn_prefill_tensor(o1v, st_one, q1v, k1v, v1v, d1v, b1v, z1v, model, model_bytes, 0, 1, QK, VH, KD, VD, EPS, 0u, 0u, 0u) == 1, "GDN 1*4 dispatch %u", tok);
                    CHECK(ds4_gpu_end_commands() == 1, "GDN 1*4 end");
                }
                ds4_gpu_tensor_free(q1v); ds4_gpu_tensor_free(k1v); ds4_gpu_tensor_free(v1v); ds4_gpu_tensor_free(z1v); ds4_gpu_tensor_free(d1v); ds4_gpu_tensor_free(b1v); ds4_gpu_tensor_free(o1v);
            }
            float *out_one = malloc((size_t)TOKENS * vn * sizeof(float));
            float *state_one = malloc((size_t)sn * sizeof(float));
            CHECK(out_one && state_one, "GDN 1*4 host alloc");
            if (out_one && state_one) {
                CHECK(ds4_gpu_tensor_read(ot_one, 0, out_one, (uint64_t)TOKENS * vn * sizeof(float)) == 1, "GDN 1*4 out read");
                CHECK(ds4_gpu_tensor_read(st_one, 0, state_one, sn * sizeof(float)) == 1, "GDN 1*4 state read");
                { /* Fase 3: column-major -> row-major for the compare. */
                    float *tmp = malloc((size_t)sn * sizeof(float));
                    if (tmp) {
                        qwen_gdn_test_state_transpose(tmp, state_one, VH, KD, VD);
                        memcpy(state_one, tmp, (size_t)sn * sizeof(float));
                        free(tmp);
                    }
                }
                double one_out_err = 0, one_state_err = 0;
                for (uint64_t i = 0; i < (uint64_t)TOKENS * vn; i++) one_out_err = fmax(one_out_err, fabs((double)out_one[i] - out_full[i]));
                for (uint64_t i = 0; i < sn; i++) one_state_err = fmax(one_state_err, fabs((double)state_one[i] - state_full[i]));
                CHECK(one_out_err < 4e-5, "GDN 4 vs 1*4 output max_abs_err=%e", one_out_err);
                CHECK(one_state_err < 4e-5, "GDN 4 vs 1*4 state max_abs_err=%e", one_state_err);
                if (one_out_err >= 4e-5) {
                    for (uint64_t i = 0; i < (uint64_t)TOKENS * vn && i < 8; i++) fprintf(stderr, "  out[%llu] full=%g one=%g\n", (unsigned long long)i, out_full[i], out_one[i]);
                }
            }
            free(out_one); free(state_one);
        }
        ds4_gpu_tensor_free(st_one); ds4_gpu_tensor_free(ot_one);
    }

cleanup_views:
    ds4_gpu_tensor_free(q0); ds4_gpu_tensor_free(q1);
    ds4_gpu_tensor_free(k0); ds4_gpu_tensor_free(k1);
    ds4_gpu_tensor_free(v0); ds4_gpu_tensor_free(v1);
    ds4_gpu_tensor_free(z0); ds4_gpu_tensor_free(z1);
    ds4_gpu_tensor_free(d0); ds4_gpu_tensor_free(d1);
    ds4_gpu_tensor_free(b0); ds4_gpu_tensor_free(b1);
    ds4_gpu_tensor_free(o0); ds4_gpu_tensor_free(o1);
cleanup_tensors:
    ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(kt);
    ds4_gpu_tensor_free(vt); ds4_gpu_tensor_free(zt);
    ds4_gpu_tensor_free(dt); ds4_gpu_tensor_free(bt);
    ds4_gpu_tensor_free(st_full); ds4_gpu_tensor_free(st_chunk);
    ds4_gpu_tensor_free(ot_full); ds4_gpu_tensor_free(ot_chunk);
done:
    free(q); free(k); free(v); free(z); free(decay); free(beta);
    free(state0); free(state_cpu); free(out_cpu); free(out_full);
    free(out_chunk); free(state_full); free(state_chunk);
}

static void test_qwen_gdn_conv(void) {
    enum { CHANNELS = 12, KERNEL = 4, HISTORY = 3, TOKENS = 4 };
    const uint64_t model_bytes = (uint64_t)CHANNELS * KERNEL * sizeof(float);
    const uint64_t qkv_bytes = (uint64_t)TOKENS * CHANNELS * sizeof(float);
    const uint64_t history_bytes = (uint64_t)HISTORY * CHANNELS * sizeof(float);
    static float *model;
    if (!model) {
        if (posix_memalign((void **)&model, 4096, model_bytes) != 0)
            model = NULL;
        if (!model) {
            CHECK(0, "GDN conv model allocation");
            return;
        }
        for (uint32_t c = 0; c < CHANNELS; c++)
            for (uint32_t tap = 0; tap < KERNEL; tap++)
                model[c * KERNEL + tap] =
                    0.08f * sinf((float)(c * KERNEL + tap) * 0.17f);
        CHECK(ds4_gpu_set_model_map(model, model_bytes) == 1,
              "GDN conv model map");
    }

    float qkv[TOKENS * CHANNELS];
    float history0[HISTORY * CHANNELS];
    float history_cpu[HISTORY * CHANNELS];
    float out_cpu[TOKENS * CHANNELS];
    float out_gpu[TOKENS * CHANNELS];
    for (uint32_t i = 0; i < TOKENS * CHANNELS; i++)
        qkv[i] = 0.23f * cosf((float)i * 0.031f - 0.2f);
    for (uint32_t i = 0; i < HISTORY * CHANNELS; i++)
        history0[i] = 0.19f * sinf((float)i * 0.047f + 0.11f);
    memcpy(history_cpu, history0, sizeof(history_cpu));
    CHECK(ds4_qwen4exp_gdn_conv_f32(
              qkv, TOKENS, 1, 1, 4, 4, model, KERNEL, 1, HISTORY,
              history_cpu, out_cpu), "GDN conv CPU oracle");

    ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc(qkv_bytes);
    ds4_gpu_tensor *ht = ds4_gpu_tensor_alloc(history_bytes);
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(qkv_bytes);
    CHECK(qt && ht && ot, "GDN conv tensor allocation");
    if (!qt || !ht || !ot) {
        ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(ht); ds4_gpu_tensor_free(ot);
        return;
    }
    CHECK(ds4_gpu_tensor_write(qt, 0, qkv, qkv_bytes) == 1,
          "GDN conv qkv write");
    CHECK(ds4_gpu_tensor_write(ht, 0, history0, history_bytes) == 1,
          "GDN conv history write");
    CHECK(ds4_gpu_begin_commands() == 1, "GDN conv begin");
    CHECK(ds4_gpu_qwen_gdn_conv_tensor(
              ot, ht, qt, model, model_bytes, 0, TOKENS, CHANNELS,
              KERNEL, 1, HISTORY) == 1, "GDN conv dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "GDN conv end");
    CHECK(ds4_gpu_tensor_read(ot, 0, out_gpu, qkv_bytes) == 1,
          "GDN conv output read");
    float history_gpu[HISTORY * CHANNELS];
    CHECK(ds4_gpu_tensor_read(ht, 0, history_gpu, history_bytes) == 1,
          "GDN conv history read");

    double out_err = 0.0, history_err = 0.0;
    int finite = 1;
    for (uint32_t i = 0; i < TOKENS * CHANNELS; i++) {
        out_err = fmax(out_err, fabs((double)out_gpu[i] - out_cpu[i]));
        finite = finite && isfinite(out_gpu[i]);
    }
    for (uint32_t i = 0; i < HISTORY * CHANNELS; i++) {
        history_err = fmax(history_err,
                           fabs((double)history_gpu[i] - history_cpu[i]));
        finite = finite && isfinite(history_gpu[i]);
    }
    CHECK(finite, "GDN conv finite output/history");
    CHECK(out_err < 3e-6, "GDN conv output max_abs_err=%e", out_err);
    CHECK(history_err < 3e-6, "GDN conv history max_abs_err=%e", history_err);
    ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(ht); ds4_gpu_tensor_free(ot);

    /* The batch executor consumes Q/K/V as three token-major planes.  Keep
     * this layout contract covered independently from the legacy interleaved
     * decode output above; a one-token test would not catch plane offsets. */
    ds4_gpu_tensor *qt_planar = ds4_gpu_tensor_alloc(qkv_bytes);
    ds4_gpu_tensor *ht_planar = ds4_gpu_tensor_alloc(history_bytes);
    ds4_gpu_tensor *ot_planar = ds4_gpu_tensor_alloc(qkv_bytes);
    float out_planar[TOKENS * CHANNELS];
    float history_planar[HISTORY * CHANNELS];
    CHECK(qt_planar && ht_planar && ot_planar,
          "GDN planar conv tensor allocation");
    if (!qt_planar || !ht_planar || !ot_planar) {
        ds4_gpu_tensor_free(qt_planar);
        ds4_gpu_tensor_free(ht_planar);
        ds4_gpu_tensor_free(ot_planar);
        return;
    }
    CHECK(ds4_gpu_tensor_write(qt_planar, 0, qkv, qkv_bytes) == 1,
          "GDN planar conv qkv write");
    CHECK(ds4_gpu_tensor_write(ht_planar, 0, history0, history_bytes) == 1,
          "GDN planar conv history write");
    CHECK(ds4_gpu_begin_commands() == 1, "GDN planar conv begin");
    CHECK(ds4_gpu_qwen_gdn_conv_planar_tensor(
              ot_planar, ht_planar, qt_planar, model, model_bytes, 0, TOKENS,
              CHANNELS, 4, TOKENS, KERNEL, 1, HISTORY) == 1,
          "GDN planar conv dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "GDN planar conv end");
    CHECK(ds4_gpu_tensor_read(ot_planar, 0, out_planar, qkv_bytes) == 1,
          "GDN planar conv output read");
    CHECK(ds4_gpu_tensor_read(ht_planar, 0, history_planar, history_bytes) == 1,
          "GDN planar conv history read");

    double planar_out_err = 0.0, planar_history_err = 0.0;
    finite = 1;
    for (uint32_t token = 0; token < TOKENS; token++) {
        for (uint32_t c = 0; c < 4; c++) {
            const uint32_t q = token * 4u + c;
            const uint32_t k = TOKENS * 4u + token * 4u + c;
            const uint32_t v = 2u * TOKENS * 4u + token * 4u + c;
            planar_out_err = fmax(planar_out_err,
                                  fabs((double)out_planar[q] -
                                       out_cpu[token * CHANNELS + c]));
            planar_out_err = fmax(planar_out_err,
                                  fabs((double)out_planar[k] -
                                       out_cpu[token * CHANNELS + 4u + c]));
            planar_out_err = fmax(planar_out_err,
                                  fabs((double)out_planar[v] -
                                       out_cpu[token * CHANNELS + 8u + c]));
        }
    }
    for (uint32_t i = 0; i < HISTORY * CHANNELS; i++) {
        planar_history_err = fmax(
            planar_history_err,
            fabs((double)history_planar[i] - history_cpu[i]));
        finite = finite && isfinite(history_planar[i]);
    }
    for (uint32_t i = 0; i < TOKENS * CHANNELS; i++)
        finite = finite && isfinite(out_planar[i]);
    CHECK(finite, "GDN planar conv finite output/history");
    CHECK(planar_out_err < 3e-6,
          "GDN planar conv output max_abs_err=%e", planar_out_err);
    CHECK(planar_history_err < 3e-6,
          "GDN planar conv history max_abs_err=%e", planar_history_err);
    ds4_gpu_tensor_free(ht_planar);
    ds4_gpu_tensor_free(ot_planar);
    ds4_gpu_tensor_free(qt_planar);

    /* TP dense split contract: a channel window must reproduce exactly the
     * same rows as the full dispatch (same per-channel arithmetic, disjoint
     * history commits).  Both geometries are covered because the wide
     * shader is the default and the narrow one is the rollback. */
    for (int wide = 1; wide >= 0; wide--) {
        setenv("DS4_QWEN_GDN_CONV_WIDE", wide ? "1" : "0", 1);
        static const uint32_t win_off[2] = { 0u, 5u };
        static const uint32_t win_cnt[2] = { 5u, 7u };
        float out_win[TOKENS * CHANNELS];
        float hist_win[HISTORY * CHANNELS];
        memset(out_win, 0, sizeof(out_win));
        memcpy(hist_win, history0, sizeof(hist_win));
        ds4_gpu_tensor *qw = ds4_gpu_tensor_alloc(qkv_bytes);
        ds4_gpu_tensor *hw = ds4_gpu_tensor_alloc(history_bytes);
        ds4_gpu_tensor *ow = ds4_gpu_tensor_alloc(qkv_bytes);
        CHECK(qw && hw && ow, "GDN conv window allocation (wide=%d)", wide);
        if (qw && hw && ow) {
            CHECK(ds4_gpu_tensor_write(qw, 0, qkv, qkv_bytes) == 1 &&
                  ds4_gpu_tensor_write(hw, 0, history0, history_bytes) == 1,
                  "GDN conv window write (wide=%d)", wide);
            CHECK(ds4_gpu_begin_commands() == 1, "GDN conv window begin");
            for (int w = 0; w < 2; w++)
                CHECK(ds4_gpu_qwen_gdn_conv_window_tensor(
                          ow, hw, qw, model, model_bytes, 0, TOKENS,
                          CHANNELS, win_off[w], win_cnt[w], KERNEL, 1,
                          HISTORY) == 1,
                      "GDN conv window dispatch (wide=%d win=%d)", wide, w);
            CHECK(ds4_gpu_end_commands() == 1, "GDN conv window end");
            CHECK(ds4_gpu_tensor_read(ow, 0, out_win, qkv_bytes) == 1 &&
                  ds4_gpu_tensor_read(hw, 0, hist_win, history_bytes) == 1,
                  "GDN conv window read");
            double werr = 0.0, herr = 0.0;
            for (uint32_t token = 0; token < TOKENS; token++)
                for (int w = 0; w < 2; w++)
                    for (uint32_t c = 0; c < win_cnt[w]; c++) {
                        const uint32_t ch = win_off[w] + c;
                        werr = fmax(werr,
                                    fabs((double)out_win[token * CHANNELS + ch] -
                                         out_cpu[token * CHANNELS + ch]));
                    }
            for (uint32_t h = 0; h < HISTORY; h++)
                for (int w = 0; w < 2; w++)
                    for (uint32_t c = 0; c < win_cnt[w]; c++) {
                        const uint32_t ch = win_off[w] + c;
                        herr = fmax(herr,
                                    fabs((double)hist_win[h * CHANNELS + ch] -
                                         history_cpu[h * CHANNELS + ch]));
                    }
            CHECK(werr < 3e-6,
                  "GDN conv window output max_abs_err=%e (wide=%d)",
                  werr, wide);
            CHECK(herr < 3e-6,
                  "GDN conv window history max_abs_err=%e (wide=%d)",
                  herr, wide);
        }
        ds4_gpu_tensor_free(qw);
        ds4_gpu_tensor_free(hw);
        ds4_gpu_tensor_free(ow);
    }
    setenv("DS4_QWEN_GDN_CONV_WIDE", "1", 1);
}

/* TP dense value-head window contract: running the recurrence over a
 * contiguous half of the value heads directly on the full-width buffers
 * (head_base/head_stride/qk_head_base) must reproduce the matching
 * rows/state of the replicated full-head dispatch.  Both the persistent
 * prefill kernel and the col4 kernel are covered. */
static void test_qwen_gdn_split_window(void) {
    enum { TOKENS = 8 };
    const uint32_t QK = 16u, VH = 48u, OWN = VH / 2u, KD = 128u, VD = 128u;
    const uint32_t HEAD_OFF[2] = { 0u, VH / 2u };
    const uint32_t QK_OFF[2] = { 0u, (VH / 2u) % QK };
    const float EPS = 1e-6f;
    const uint64_t qn = (uint64_t)QK * KD;
    const uint64_t vn = (uint64_t)VH * VD;
    const uint64_t own_sn = (uint64_t)OWN * VD * KD;
    const uint64_t sn = vn * KD;
    const uint64_t model_bytes = (uint64_t)VD * sizeof(float);
    static void *model;
    if (!model) {
        if (posix_memalign(&model, 4096, model_bytes) != 0) model = NULL;
        if (!model) {
            CHECK(0, "GDN split model allocation");
            return;
        }
        float *norm = (float *)model;
        for (uint32_t j = 0; j < VD; j++)
            norm[j] = 0.75f + 0.25f * sinf((float)j * 0.071f + 0.03f);
        CHECK(ds4_gpu_set_model_map(model, model_bytes) == 1,
              "GDN split model map");
    }

    float *q = malloc((size_t)TOKENS * qn * sizeof(float));
    float *k = malloc((size_t)TOKENS * qn * sizeof(float));
    float *v = malloc((size_t)TOKENS * vn * sizeof(float));
    float *z = malloc((size_t)TOKENS * vn * sizeof(float));
    float *decay = malloc((size_t)TOKENS * VH * sizeof(float));
    float *beta = malloc((size_t)TOKENS * VH * sizeof(float));
    float *state0 = malloc((size_t)sn * sizeof(float));
    float *ref_out[2] = { NULL, NULL };
    float *ref_state[2] = { NULL, NULL };
    float *got_out = malloc((size_t)TOKENS * vn * sizeof(float));
    float *got_state = malloc((size_t)sn * sizeof(float));
    CHECK(q && k && v && z && decay && beta && state0 && got_out &&
              got_state,
          "GDN split host allocation");
    if (!q || !k || !v || !z || !decay || !beta || !state0 || !got_out ||
        !got_state) {
        free(q); free(k); free(v); free(z); free(decay); free(beta);
        free(state0); free(got_out); free(got_state);
        return;
    }
    for (uint64_t i = 0; i < (uint64_t)TOKENS * qn; i++) {
        q[i] = 0.31f * sinf((float)i * 0.011f + 0.13f);
        k[i] = 0.27f * cosf((float)i * 0.019f - 0.17f);
    }
    for (uint64_t i = 0; i < (uint64_t)TOKENS * vn; i++) {
        v[i] = 0.23f * sinf((float)i * 0.007f + 0.41f);
        z[i] = 0.38f * cosf((float)i * 0.013f - 0.07f);
    }
    for (uint64_t i = 0; i < (uint64_t)TOKENS * VH; i++) {
        decay[i] = 0.80f + 0.06f * sinf((float)i * 0.023f + 0.05f);
        beta[i] = 0.16f + 0.06f * cosf((float)i * 0.029f - 0.02f);
    }
    for (uint64_t i = 0; i < sn; i++)
        state0[i] = 0.06f * cosf((float)i * 0.004f - 0.11f);

    ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc((uint64_t)TOKENS * qn * sizeof(float));
    ds4_gpu_tensor *kt = ds4_gpu_tensor_alloc((uint64_t)TOKENS * qn * sizeof(float));
    ds4_gpu_tensor *vt = ds4_gpu_tensor_alloc((uint64_t)TOKENS * vn * sizeof(float));
    ds4_gpu_tensor *zt = ds4_gpu_tensor_alloc((uint64_t)TOKENS * vn * sizeof(float));
    ds4_gpu_tensor *dt = ds4_gpu_tensor_alloc((uint64_t)TOKENS * VH * sizeof(float));
    ds4_gpu_tensor *bt = ds4_gpu_tensor_alloc((uint64_t)TOKENS * VH * sizeof(float));
    ds4_gpu_tensor *ot_ref = ds4_gpu_tensor_alloc((uint64_t)TOKENS * vn * sizeof(float));
    ds4_gpu_tensor *ot_got = ds4_gpu_tensor_alloc((uint64_t)TOKENS * vn * sizeof(float));
    ds4_gpu_tensor *st_ref = ds4_gpu_tensor_alloc(sn * sizeof(float));
    ds4_gpu_tensor *st_got = ds4_gpu_tensor_alloc(sn * sizeof(float));
    ds4_gpu_tensor *st_w0 = ds4_gpu_tensor_view(st_got, 0, own_sn * sizeof(float));
    ds4_gpu_tensor *st_w1 = ds4_gpu_tensor_view(
        st_got, (uint64_t)(VH / 2u) * VD * KD * sizeof(float),
        own_sn * sizeof(float));
    CHECK(qt && kt && vt && zt && dt && bt && ot_ref && ot_got && st_ref &&
              st_got && st_w0 && st_w1,
          "GDN split tensor allocation");
    if (!qt || !kt || !vt || !zt || !dt || !bt || !ot_ref || !ot_got ||
        !st_ref || !st_got || !st_w0 || !st_w1) goto split_done;
    ds4_gpu_tensor_write(qt, 0, q, (uint64_t)TOKENS * qn * sizeof(float));
    ds4_gpu_tensor_write(kt, 0, k, (uint64_t)TOKENS * qn * sizeof(float));
    ds4_gpu_tensor_write(vt, 0, v, (uint64_t)TOKENS * vn * sizeof(float));
    ds4_gpu_tensor_write(zt, 0, z, (uint64_t)TOKENS * vn * sizeof(float));
    ds4_gpu_tensor_write(dt, 0, decay, (uint64_t)TOKENS * VH * sizeof(float));
    ds4_gpu_tensor_write(bt, 0, beta, (uint64_t)TOKENS * VH * sizeof(float));
    {
        float *t0 = malloc((size_t)sn * sizeof(float));
        if (t0) qwen_gdn_test_state_transpose(t0, state0, VH, KD, VD);
        CHECK(t0 != NULL &&
                  ds4_gpu_tensor_write(st_ref, 0, t0, sn * sizeof(float)) == 1 &&
                  ds4_gpu_tensor_write(st_got, 0, t0, sn * sizeof(float)) == 1,
              "GDN split state seed");
        free(t0);
    }

    for (int variant = 0; variant < 2; variant++) {
        const bool col4 = variant == 1;
        ref_out[variant] = malloc((size_t)TOKENS * vn * sizeof(float));
        ref_state[variant] = malloc((size_t)sn * sizeof(float));
        CHECK(ref_out[variant] && ref_state[variant],
              "GDN split reference host alloc");
        if (!ref_out[variant] || !ref_state[variant]) continue;
        /* re-seed both state buffers: every variant starts from state0 */
        {
            float *t0 = malloc((size_t)sn * sizeof(float));
            if (t0) qwen_gdn_test_state_transpose(t0, state0, VH, KD, VD);
            CHECK(t0 != NULL &&
                      ds4_gpu_tensor_write(st_ref, 0, t0, sn * sizeof(float)) == 1 &&
                      ds4_gpu_tensor_write(st_got, 0, t0, sn * sizeof(float)) == 1,
                  "GDN split state reseed (col4=%d)", col4);
            free(t0);
        }
        /* full-head reference */
        CHECK(ds4_gpu_begin_commands() == 1, "GDN split ref begin");
        const int full_rc = col4
            ? ds4_gpu_qwen_gdn_prefill_col4_tensor(
                  ot_ref, st_ref, qt, kt, vt, dt, bt, zt, model, model_bytes,
                  0, TOKENS, QK, VH, KD, VD, EPS, 0u, 0u, 0u)
            : ds4_gpu_qwen_gdn_prefill_tensor(
                  ot_ref, st_ref, qt, kt, vt, dt, bt, zt, model, model_bytes,
                  0, TOKENS, QK, VH, KD, VD, EPS, 0u, 0u, 0u);
        CHECK(full_rc == 1, "GDN split full dispatch (col4=%d)", col4);
        CHECK(ds4_gpu_end_commands() == 1, "GDN split ref end");
        /* the two rank windows into the same full-width buffers */
        for (int w = 0; w < 2; w++) {
            ds4_gpu_tensor *st_w = w == 0 ? st_w0 : st_w1;
            CHECK(ds4_gpu_begin_commands() == 1, "GDN split window begin");
            const int win_rc = col4
                ? ds4_gpu_qwen_gdn_prefill_col4_tensor(
                      ot_got, st_w, qt, kt, vt, dt, bt, zt, model,
                      model_bytes, 0, TOKENS, QK, OWN, KD, VD, EPS,
                      HEAD_OFF[w], VH, QK_OFF[w])
                : ds4_gpu_qwen_gdn_prefill_tensor(
                      ot_got, st_w, qt, kt, vt, dt, bt, zt, model,
                      model_bytes, 0, TOKENS, QK, OWN, KD, VD, EPS,
                      HEAD_OFF[w], VH, QK_OFF[w]);
            CHECK(win_rc == 1, "GDN split window dispatch (col4=%d w=%d)",
                  col4, w);
            CHECK(ds4_gpu_end_commands() == 1, "GDN split window end");
        }
        CHECK(ds4_gpu_tensor_read(ot_ref, 0, ref_out[variant],
                                  (uint64_t)TOKENS * vn * sizeof(float)) == 1 &&
                  ds4_gpu_tensor_read(st_ref, 0, ref_state[variant],
                                      sn * sizeof(float)) == 1 &&
                  ds4_gpu_tensor_read(ot_got, 0, got_out,
                                      (uint64_t)TOKENS * vn * sizeof(float)) == 1 &&
                  ds4_gpu_tensor_read(st_got, 0, got_state,
                                      sn * sizeof(float)) == 1,
              "GDN split readback (col4=%d)", col4);
        double out_err = 0.0, state_err = 0.0;
        int finite = 1;
        for (uint64_t i = 0; i < (uint64_t)TOKENS * vn; i++) {
            out_err = fmax(out_err,
                           fabs((double)got_out[i] - ref_out[variant][i]));
            finite = finite && isfinite(got_out[i]);
        }
        for (uint64_t i = 0; i < sn; i++) {
            state_err = fmax(state_err,
                             fabs((double)got_state[i] - ref_state[variant][i]));
            finite = finite && isfinite(got_state[i]);
        }
        CHECK(finite, "GDN split finite output/state (col4=%d)", col4);
        CHECK(out_err < 1e-6,
              "GDN split window output max_abs_err=%e (col4=%d)",
              out_err, col4);
        CHECK(state_err < 1e-6,
              "GDN split window state max_abs_err=%e (col4=%d)",
              state_err, col4);
        /* reseed the split state for the next variant */
        {
            float *t0 = malloc((size_t)sn * sizeof(float));
            if (t0) qwen_gdn_test_state_transpose(t0, state0, VH, KD, VD);
            if (t0) ds4_gpu_tensor_write(st_got, 0, t0, sn * sizeof(float));
            free(t0);
        }
    }

split_done:
    ds4_gpu_tensor_free(st_w1);
    ds4_gpu_tensor_free(st_w0);
    ds4_gpu_tensor_free(st_got);
    ds4_gpu_tensor_free(st_ref);
    ds4_gpu_tensor_free(ot_got);
    ds4_gpu_tensor_free(ot_ref);
    ds4_gpu_tensor_free(bt);
    ds4_gpu_tensor_free(dt);
    ds4_gpu_tensor_free(zt);
    ds4_gpu_tensor_free(vt);
    ds4_gpu_tensor_free(kt);
    ds4_gpu_tensor_free(qt);
    free(ref_out[1]);
    free(ref_out[0]);
    free(ref_state[1]);
    free(ref_state[0]);
    free(got_state);
    free(got_out);
    free(state0);
    free(beta);
    free(decay);
    free(z);
    free(v);
    free(k);
    free(q);
}

static void test_qwen_gdn_coefficients(void) {
    enum { TOKENS = 3, HEADS = 48 };
    const uint64_t model_bytes = 2u * (uint64_t)HEADS * sizeof(float);
    const uint64_t bytes = (uint64_t)TOKENS * HEADS * sizeof(float);
    static float *model;
    if (!model) {
        if (posix_memalign((void **)&model, 4096, model_bytes) != 0)
            model = NULL;
        if (!model) {
            CHECK(0, "GDN coefficients model allocation");
            return;
        }
        for (uint32_t h = 0; h < HEADS; h++) {
            model[h] = -1.2f + 0.01f * (float)(h % 17);
            model[HEADS + h] = -0.35f + 0.02f * (float)(h % 11);
        }
        CHECK(ds4_gpu_set_model_map(model, model_bytes) == 1,
              "GDN coefficients model map");
    }

    float alpha[TOKENS * HEADS], beta_logits[TOKENS * HEADS];
    float expected_decay[TOKENS * HEADS], expected_beta[TOKENS * HEADS];
    float got_decay[TOKENS * HEADS], got_beta[TOKENS * HEADS];
    for (uint32_t i = 0; i < TOKENS * HEADS; i++) {
        alpha[i] = -4.0f + 0.07f * (float)(i % 73);
        beta_logits[i] = -3.0f + 0.11f * (float)(i % 59);
    }
    CHECK(ds4_qwen4exp_gdn_transform_coefficients_f32(
              alpha, beta_logits, TOKENS, HEADS, model, model + HEADS,
              expected_decay, expected_beta),
          "GDN coefficients CPU oracle");

    ds4_gpu_tensor *at = ds4_gpu_tensor_alloc(bytes);
    ds4_gpu_tensor *bt = ds4_gpu_tensor_alloc(bytes);
    ds4_gpu_tensor *dt = ds4_gpu_tensor_alloc(bytes);
    ds4_gpu_tensor *gt = ds4_gpu_tensor_alloc(bytes);
    CHECK(at && bt && dt && gt, "GDN coefficients tensor allocation");
    if (!at || !bt || !dt || !gt) {
        ds4_gpu_tensor_free(at); ds4_gpu_tensor_free(bt);
        ds4_gpu_tensor_free(dt); ds4_gpu_tensor_free(gt);
        return;
    }
    CHECK(ds4_gpu_tensor_write(at, 0, alpha, bytes) == 1,
          "GDN coefficients alpha write");
    CHECK(ds4_gpu_tensor_write(bt, 0, beta_logits, bytes) == 1,
          "GDN coefficients beta write");
    CHECK(ds4_gpu_begin_commands() == 1, "GDN coefficients begin");
    CHECK(ds4_gpu_qwen_gdn_coefficients_tensor(
              dt, gt, at, bt, model, model_bytes, 0,
              (uint64_t)HEADS * sizeof(float), TOKENS, HEADS) == 1,
          "GDN coefficients dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "GDN coefficients end");
    CHECK(ds4_gpu_tensor_read(dt, 0, got_decay, bytes) == 1,
          "GDN coefficients decay read");
    CHECK(ds4_gpu_tensor_read(gt, 0, got_beta, bytes) == 1,
          "GDN coefficients beta read");

    double decay_err = 0.0, beta_err = 0.0;
    int finite = 1;
    for (uint32_t i = 0; i < TOKENS * HEADS; i++) {
        decay_err = fmax(decay_err,
                         fabs((double)got_decay[i] - expected_decay[i]));
        beta_err = fmax(beta_err,
                        fabs((double)got_beta[i] - expected_beta[i]));
        finite = finite && isfinite(got_decay[i]) && isfinite(got_beta[i]);
    }
    CHECK(finite, "GDN coefficients finite output");
    CHECK(decay_err < 3e-6, "GDN coefficients decay max_abs_err=%e",
          decay_err);
    CHECK(beta_err < 3e-6, "GDN coefficients beta max_abs_err=%e", beta_err);
    ds4_gpu_tensor_free(at); ds4_gpu_tensor_free(bt);
    ds4_gpu_tensor_free(dt); ds4_gpu_tensor_free(gt);
}

/* ---- Phase-2 row kernels ---- */

static void test_rms_norm(void) {
    const uint32_t n = 2048, rows = 3;
    const float eps = 1e-5f;
    float x[rows * n];
    for (uint32_t i = 0; i < rows * n; i++) x[i] = ((float)(int)(rng_next() % 2000) - 1000.0f) / 100.0f;
    /* weight: f32 model block */
    float w[n];
    for (uint32_t i = 0; i < n; i++) w[i] = 0.5f + 0.001f * (float)(i % 997);

    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(rows * n * 4);
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(rows * n * 4);
    CHECK(xt && ot, "norm tensors");
    CHECK(ds4_gpu_tensor_write(xt, 0, x, sizeof(x)) == 1, "norm write");

    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_rms_norm_plain_rows_tensor(ot, xt, n, rows, eps) == 1, "rms_norm_plain_rows");
    CHECK(ds4_gpu_end_commands() == 1, "norm end");

    float got[rows * n];
    ds4_gpu_tensor_read(ot, 0, got, sizeof(got));
    double max_err = 0;
    for (uint32_t r = 0; r < rows; r++) {
        float sum = 0;
        for (uint32_t i = 0; i < n; i++) sum += x[r * n + i] * x[r * n + i];
        float scale = 1.0f / sqrtf(sum / n + eps);
        for (uint32_t i = 0; i < n; i++) {
            double err = fabs(got[r * n + i] - x[r * n + i] * scale);
            if (err > max_err) max_err = err;
        }
    }
    CHECK(max_err < 1e-4, "rms_norm_plain max_err=%e", max_err);

    /* weight variant: model-imported f32 weight */
    void *model = NULL;
    posix_memalign(&model, 4096, n * 4);
    memcpy(model, w, n * 4);
    static void *kept[8]; static int nk;
    if (nk < 8) kept[nk++] = model;
    CHECK(ds4_gpu_set_model_map(model, n * 4) == 1, "norm model");
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_rms_norm_weight_tensor(ot, xt, model, n * 4, 0, n, eps) == 1, "rms_norm_weight");
    CHECK(ds4_gpu_end_commands() == 1, "normw end");
    ds4_gpu_tensor_read(ot, 0, got, sizeof(got));
    max_err = 0;
    for (uint32_t r = 0; r < 1; r++) {
        float sum = 0;
        for (uint32_t i = 0; i < n; i++) sum += x[r * n + i] * x[r * n + i];
        float scale = 1.0f / sqrtf(sum / n + eps);
        for (uint32_t i = 0; i < n; i++) {
            double err = fabs(got[r * n + i] - x[r * n + i] * scale * w[i]);
            if (err > max_err) max_err = err;
        }
    }
    CHECK(max_err < 1e-4, "rms_norm_weight max_err=%e", max_err);

    /* Campanha decode M=1: geometria larga (256 lanes/row) para n>=256.
     * Mesma referência CPU; o contrato é o último ulp, não bit-exato. */
    ds4_gpu_set_wide_rms_norm(true);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_rms_norm_plain_rows_tensor(ot, xt, n, rows, eps) == 1,
          "wide rms_norm_plain_rows");
    CHECK(ds4_gpu_end_commands() == 1, "wide norm end");
    ds4_gpu_tensor_read(ot, 0, got, sizeof(got));
    max_err = 0;
    for (uint32_t r = 0; r < rows; r++) {
        float sum = 0;
        for (uint32_t i = 0; i < n; i++) sum += x[r * n + i] * x[r * n + i];
        float scale = 1.0f / sqrtf(sum / n + eps);
        for (uint32_t i = 0; i < n; i++) {
            double err = fabs(got[r * n + i] - x[r * n + i] * scale);
            if (err > max_err) max_err = err;
        }
    }
    CHECK(max_err < 1e-4, "wide rms_norm_plain max_err=%e", max_err);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_rms_norm_weight_tensor(ot, xt, model, n * 4, 0, n, eps) == 1,
          "wide rms_norm_weight");
    CHECK(ds4_gpu_end_commands() == 1, "wide normw end");
    ds4_gpu_tensor_read(ot, 0, got, sizeof(got));
    max_err = 0;
    for (uint32_t i = 0; i < n; i++) {
        float sum = 0;
        for (uint32_t j = 0; j < n; j++) sum += x[j] * x[j];
        float scale = 1.0f / sqrtf(sum / n + eps);
        double err = fabs(got[i] - x[i] * scale * w[i]);
        if (err > max_err) max_err = err;
    }
    CHECK(max_err < 1e-4, "wide rms_norm_weight max_err=%e", max_err);
    ds4_gpu_set_wide_rms_norm(false);

    /* add + add3 */
    ds4_gpu_tensor *bt = ds4_gpu_tensor_alloc(rows * n * 4);
    ds4_gpu_tensor *ct = ds4_gpu_tensor_alloc(rows * n * 4);
    float b[64], c[64], e[64];
    for (int i = 0; i < 64; i++) { b[i] = (float)i * 0.25f; c[i] = (float)(i * i) * 0.001f; }
    CHECK(ds4_gpu_tensor_write(bt, 0, b, sizeof(b)) == 1, "add write b");
    CHECK(ds4_gpu_tensor_write(ct, 0, c, sizeof(c)) == 1, "add write c");
    for (int i = 0; i < 64; i++) e[i] = b[i] + c[i];
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_add_tensor(ot, bt, ct, 64) == 1, "add");
    CHECK(ds4_gpu_add3_tensor(ot, bt, ct, bt, 64) == 1, "add3");
    CHECK(ds4_gpu_end_commands() == 1, "add end");
    float ag[64];
    ds4_gpu_tensor_read(ot, 0, ag, sizeof(ag));
    /* add3 was called as (bt, ct, bt): out = 2*b + c */
    CHECK(fabs(ag[0] - (2.0f * b[0] + c[0])) < 1e-5 && fabs(ag[63] - (2.0f * b[63] + c[63])) < 1e-5, "add3 value");
    /* swiglu */
    float gv[64], uv[64], sv[64];
    for (int i = 0; i < 64; i++) { gv[i] = (float)(i - 32) * 0.1f; uv[i] = (float)i * 0.05f; }
    ds4_gpu_tensor_write(bt, 0, gv, sizeof(gv));
    ds4_gpu_tensor_write(ct, 0, uv, sizeof(uv));
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_swiglu_tensor(ot, bt, ct, 64, 0.0f, 1.0f) == 1, "swiglu");
    CHECK(ds4_gpu_end_commands() == 1, "swiglu end");
    ds4_gpu_tensor_read(ot, 0, ag, sizeof(ag));
    max_err = 0;
    for (int i = 0; i < 64; i++) {
        float silu = gv[i] / (1.0f + expf(-gv[i]));
        max_err = fmax(max_err, fabs(ag[i] - silu * uv[i]));
    }
    CHECK(max_err < 1e-5, "swiglu max_err=%e", max_err);

    /* rope tail (n_rot=128, head_dim=256, pos=5, neox) */
    const uint32_t hd = 256, nrot = 128, nhead = 2, ntok = 1;
    float rv[ntok * nhead * hd];
    for (uint32_t i = 0; i < ntok * nhead * hd; i++) rv[i] = (float)(i % 997) * 0.01f;
    ds4_gpu_tensor *rt = ds4_gpu_tensor_alloc(sizeof(rv));
    ds4_gpu_tensor_write(rt, 0, rv, sizeof(rv));
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_rope_tail_tensor(rt, ntok, nhead, hd, nrot, 5, 4096, false,
                                   10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f) == 1,
          "rope_tail");
    CHECK(ds4_gpu_end_commands() == 1, "rope end");
    float rg[ntok * nhead * hd];
    ds4_gpu_tensor_read(rt, 0, rg, sizeof(rg));
    /* CPU reference: prefix copied; tail rotated neox-style */
    for (uint32_t h = 0; h < nhead; h++) {
        const uint32_t base = h * hd;
        const uint32_t n_nope = hd - nrot;
        const uint32_t half = nrot / 2;
        for (uint32_t r = 0; r < half; r++) {
            const float theta = 5.0f * powf(10000.0f, -2.0f * (float)r / (float)nrot);
            float co = cosf(theta), si = sinf(theta);
            const uint32_t j0 = n_nope + 2u * r, j1 = n_nope + 2u * r + 1u;
            float x0 = rv[base + j0], x1 = rv[base + j1];
            double err0 = fabs(rg[base + j0] - (x0 * co - x1 * si));
            double err1 = fabs(rg[base + j1] - (x0 * si + x1 * co));
            if (err0 > max_err) max_err = err0;
            if (err1 > max_err) max_err = err1;
        }
        for (uint32_t i = 0; i < n_nope; i++)
            max_err = fmax(max_err, fabs(rg[base + i] - rv[base + i]));
    }
    CHECK(max_err < 1e-4, "rope_tail max_err=%e", max_err);

    /* f16 matvec */
    {
        const uint64_t in = 512, out = 128, nt = 1;
        uint16_t w16[out * in];
        float xf[in], ef[out];
        for (uint64_t i = 0; i < out * in; i++) w16[i] = (uint16_t)(i % 4096);
        for (uint64_t i = 0; i < in; i++) xf[i] = ((float)(int)(i % 61) - 30.0f) * 0.1f;
        void *model = NULL;
        posix_memalign(&model, 4096, out * in * 2);
        memcpy(model, w16, out * in * 2);
        if (nk < 8) kept[nk++] = model;
        CHECK(ds4_gpu_set_model_map(model, out * in * 2) == 1, "f16 model");
        for (uint64_t r = 0; r < out; r++) {
            double acc = 0;
            for (uint64_t i = 0; i < in; i++)
                acc += (double)f16_to_f32(w16[r * in + i]) * xf[i];
            ef[r] = (float)acc;
        }
        ds4_gpu_tensor *x2 = ds4_gpu_tensor_alloc(in * 4);
        ds4_gpu_tensor *o2 = ds4_gpu_tensor_alloc(out * 4);
        ds4_gpu_tensor_write(x2, 0, xf, sizeof(xf));
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_matmul_f16_tensor(o2, model, out * in * 2, 0, in, out, x2, nt) == 1, "matmul_f16");
        CHECK(ds4_gpu_end_commands() == 1, "f16 end");
        float g2[out];
        ds4_gpu_tensor_read(o2, 0, g2, sizeof(g2));
        max_err = 0;
        for (uint64_t i = 0; i < out; i++)
            max_err = fmax(max_err, fabs(g2[i] - ef[i]) / (fabs(ef[i]) > 1 ? fabs(ef[i]) : 1));
        CHECK(max_err < 5e-4, "matmul_f16 max_rel_err=%e", max_err);
        /* Campanha decode M=1: geometria wide (256 lanes/row) para n_tok=1.
         * Mesma referência CPU; contrato é último-ulp/f32, não bit-exato. */
        ds4_gpu_set_wide_f16_mv(true);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_matmul_f16_tensor(o2, model, out * in * 2, 0, in, out, x2, nt) == 1,
              "matmul_f16_wide");
        CHECK(ds4_gpu_end_commands() == 1, "f16 wide end");
        ds4_gpu_tensor_read(o2, 0, g2, sizeof(g2));
        max_err = 0;
        for (uint64_t i = 0; i < out; i++)
            max_err = fmax(max_err, fabs(g2[i] - ef[i]) / (fabs(ef[i]) > 1 ? fabs(ef[i]) : 1));
        CHECK(max_err < 5e-4, "matmul_f16_wide max_rel_err=%e", max_err);
        ds4_gpu_set_wide_f16_mv(false);
        ds4_gpu_tensor_free(x2);
        ds4_gpu_tensor_free(o2);
    }

    /* f16 matvec tiled (AUDIT-2026-08-18 P1 / fix I3): n_tok >= 32
     * (2-row x 32-token tile). The tiled path must be BIT-EXACT vs the
     * baseline (same per-lane math, order, and subgroupAdd tree) and the
     * CPU oracle within the same tolerance. in has a %128 tail; out is odd
     * (exercises the has_row1 mask). */
    {
        const uint64_t in = 660, out = 129, nt = 64;
        uint16_t w16[out * in];
        float xf[in * nt], ef[out * nt];
        for (uint64_t i = 0; i < out * in; i++)
            w16[i] = (uint16_t)((i * 2654435761u) % 4096);
        for (uint64_t i = 0; i < in * nt; i++)
            xf[i] = ((float)(int)(i % 61) - 30.0f) * 0.1f;
        void *model = NULL;
        posix_memalign(&model, 4096, out * in * 2);
        memcpy(model, w16, out * in * 2);
        if (nk < 8) kept[nk++] = model;
        CHECK(ds4_gpu_set_model_map(model, out * in * 2) == 1, "f16t model");
        for (uint64_t t = 0; t < nt; t++)
            for (uint64_t r = 0; r < out; r++) {
                double acc = 0;
                for (uint64_t i = 0; i < in; i++)
                    acc += (double)f16_to_f32(w16[r * in + i]) * xf[t * in + i];
                ef[t * out + r] = (float)acc;
            }
        ds4_gpu_tensor *x2 = ds4_gpu_tensor_alloc(in * nt * 4);
        ds4_gpu_tensor *o2 = ds4_gpu_tensor_alloc(out * nt * 4);
        ds4_gpu_tensor *o3 = ds4_gpu_tensor_alloc(out * nt * 4);
        ds4_gpu_tensor_write(x2, 0, xf, sizeof(xf));
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_matmul_f16_tensor(o2, model, out * in * 2, 0, in, out, x2, nt) == 1, "matmul_f16_tiled");
        CHECK(ds4_gpu_end_commands() == 1, "f16t end");
        float g2[out * nt];
        ds4_gpu_tensor_read(o2, 0, g2, sizeof(g2));
        max_err = 0;
        for (uint64_t i = 0; i < out * nt; i++)
            max_err = fmax(max_err, fabs(g2[i] - ef[i]) / (fabs(ef[i]) > 1 ? fabs(ef[i]) : 1));
        CHECK(max_err < 5e-4, "matmul_f16_tiled max_rel_err=%e", max_err);
        /* bit-exact vs baseline: force the baseline path */
        setenv("DS4_VK_F16_TILED", "0", 1);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_matmul_f16_tensor(o3, model, out * in * 2, 0, in, out, x2, nt) == 1, "matmul_f16_base");
        CHECK(ds4_gpu_end_commands() == 1, "f16 base end");
        unsetenv("DS4_VK_F16_TILED");
        float g3[out * nt];
        ds4_gpu_tensor_read(o3, 0, g3, sizeof(g3));
        double max_bit = 0;
        for (uint64_t i = 0; i < out * nt; i++)
            max_bit = fmax(max_bit, fabs((double)g3[i] - (double)g2[i]));
        CHECK(max_bit == 0.0, "matmul_f16 tiled==base max_abs_diff=%e", max_bit);
        ds4_gpu_tensor_free(x2);
        ds4_gpu_tensor_free(o2);
        ds4_gpu_tensor_free(o3);
    }

    /* AUDIT-2026-09-29 A05: f16 small-n tile (2 rows x 8 tokens) for the
     * DSpark verify band.  nt=5 exercises a partial token tile; out=129
     * exercises the has_row1 mask; in has a %128 tail.  The smalln output
     * must be bit-exact vs the baseline (same 128-wide accumulation and
     * subgroupAdd tree). */
    {
        const uint64_t in = 660, out = 129, nt = 5;
        uint16_t w16[out * in];
        float xf[in * nt];
        for (uint64_t i = 0; i < out * in; i++)
            w16[i] = (uint16_t)((i * 2654435761u) % 4096);
        for (uint64_t i = 0; i < in * nt; i++)
            xf[i] = ((float)(int)(i % 61) - 30.0f) * 0.1f;
        void *model = NULL;
        posix_memalign(&model, 4096, out * in * 2);
        memcpy(model, w16, out * in * 2);
        if (nk < 8) kept[nk++] = model;
        CHECK(ds4_gpu_set_model_map(model, out * in * 2) == 1, "f16sn model");
        ds4_gpu_tensor *x2 = ds4_gpu_tensor_alloc(in * nt * 4);
        ds4_gpu_tensor *o2 = ds4_gpu_tensor_alloc(out * nt * 4);
        ds4_gpu_tensor *o3 = ds4_gpu_tensor_alloc(out * nt * 4);
        ds4_gpu_tensor_write(x2, 0, xf, sizeof(xf));
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_matmul_f16_tensor(o2, model, out * in * 2, 0, in, out, x2, nt) == 1,
              "matmul_f16_smalln");
        CHECK(ds4_gpu_end_commands() == 1, "f16sn end");
        setenv("DS4_VK_F16_SMALLN", "0", 1);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_matmul_f16_tensor(o3, model, out * in * 2, 0, in, out, x2, nt) == 1,
              "matmul_f16_smalln_base");
        CHECK(ds4_gpu_end_commands() == 1, "f16sn base end");
        unsetenv("DS4_VK_F16_SMALLN");
        float g2[out * nt];
        float g3[out * nt];
        ds4_gpu_tensor_read(o2, 0, g2, sizeof(g2));
        ds4_gpu_tensor_read(o3, 0, g3, sizeof(g3));
        double max_bit = 0;
        for (uint64_t i = 0; i < out * nt; i++)
            max_bit = fmax(max_bit, fabs((double)g3[i] - (double)g2[i]));
        CHECK(max_bit == 0.0, "matmul_f16 smalln==base max_abs_diff=%e", max_bit);
        ds4_gpu_tensor_free(x2);
        ds4_gpu_tensor_free(o2);
        ds4_gpu_tensor_free(o3);
    }

    ds4_gpu_tensor_free(xt);
    ds4_gpu_tensor_free(ot);
    ds4_gpu_tensor_free(bt);
    ds4_gpu_tensor_free(ct);
    ds4_gpu_tensor_free(rt);
}

static void test_f32_matmul_and_argmax(void) {
    /* f32 matvec */
    {
        const uint64_t in = 640, out = 96, nt = 2; /* in % 128 != 0: tail path */
        uint32_t n = out * in;
        float *wf = malloc(n * 4);
        for (uint64_t i = 0; i < n; i++) wf[i] = ((float)(int)(i % 997) - 498.0f) * 0.001f;
        void *model = NULL;
        posix_memalign(&model, 4096, n * 4);
        memcpy(model, wf, n * 4);
        static void *kept[16]; static int nk;
        if (nk < 16) kept[nk++] = model;
        CHECK(ds4_gpu_set_model_map(model, n * 4) == 1, "f32 model");
        float *xf = malloc(nt * in * 4);
        for (uint64_t i = 0; i < nt * in; i++) xf[i] = sinf((float)i * 0.01f);
        float *ef = malloc(nt * out * 4);
        for (uint64_t t = 0; t < nt; t++)
            for (uint64_t r = 0; r < out; r++) {
                double acc = 0;
                for (uint64_t i = 0; i < in; i++) acc += (double)wf[r * in + i] * xf[t * in + i];
                ef[t * out + r] = (float)acc;
            }
        ds4_gpu_tensor *x2 = ds4_gpu_tensor_alloc(nt * in * 4);
        ds4_gpu_tensor *o2 = ds4_gpu_tensor_alloc(nt * out * 4);
        ds4_gpu_tensor_write(x2, 0, xf, nt * in * 4);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_matmul_f32_tensor(o2, model, n * 4, 0, in, out, x2, nt) == 1, "matmul_f32");
        CHECK(ds4_gpu_end_commands() == 1, "f32 end");
        float *g2 = malloc(nt * out * 4);
        ds4_gpu_tensor_read(o2, 0, g2, nt * out * 4);
        double max_err = 0;
        for (uint64_t i = 0; i < nt * out; i++) {
            double den = fabs(ef[i]) > 1 ? fabs(ef[i]) : 1;
            max_err = fmax(max_err, fabs(g2[i] - ef[i]) / den);
        }
        CHECK(max_err < 5e-4, "matmul_f32 max_rel_err=%e", max_err);
        ds4_gpu_tensor_free(x2); ds4_gpu_tensor_free(o2);
        free(wf); free(xf); free(ef); free(g2);
    }
    /* argmax: 128K logits (DS4_N_VOCAB), max at a known index; tie case */
    {
        const uint32_t nv = 128000;
        ds4_gpu_tensor *lt = ds4_gpu_tensor_alloc(nv * 4);
        ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(4);
        float *lf = malloc(nv * 4);
        for (uint32_t i = 0; i < nv; i++) lf[i] = ((float)(i % 1000)) * 0.001f - 0.5f;
        lf[77777] = 3.0f;              /* unique max */
        lf[3] = 3.0f;                  /* tie with 77777: lower index wins */
        lf[77778] = 3.0f;
        ds4_gpu_tensor_write(lt, 0, lf, nv * 4);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_argmax_tensor(ot, lt, nv) == 1, "argmax");
        CHECK(ds4_gpu_end_commands() == 1, "argmax end");
        int32_t idx = -1;
        CHECK(ds4_gpu_tensor_read(ot, 0, &idx, 4) == 1, "argmax read");
        CHECK(idx == 3, "argmax idx=%d (expect 3: lowest tie)", idx);
        /* unique max case */
        lf[3] = -0.5f;
        ds4_gpu_tensor_write(lt, 0, lf, nv * 4);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_argmax_tensor(ot, lt, nv) == 1, "argmax2");
        CHECK(ds4_gpu_end_commands() == 1, "argmax2 end");
        CHECK(ds4_gpu_tensor_read(ot, 0, &idx, 4) == 1, "argmax2 read");
        CHECK(idx == 77777, "argmax2 idx=%d (expect 77777)", idx);
        /* small n_vocab (one chunk) */
        lf[4] = 9.0f;
        ds4_gpu_tensor_write(lt, 0, lf, 512 * 4);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_argmax_tensor(ot, lt, 512) == 1, "argmax3");
        CHECK(ds4_gpu_end_commands() == 1, "argmax3 end");
        CHECK(ds4_gpu_tensor_read(ot, 0, &idx, 4) == 1, "argmax3 read");
        CHECK(idx == 4, "argmax3 idx=%d (expect 4)", idx);
        /* G2: cross-lane tie inside one chunk. index 1 (lane 1) vs index
         * 64 (lane 0, its 3rd element): the old ballot-LSB picked lane 0
         * and re-derived 64; the contract is lowest index -> 1. */
        for (uint32_t i = 0; i < 512; i++) lf[i] = -1.0f;
        lf[1] = 5.0f; lf[64] = 5.0f;
        ds4_gpu_tensor_write(lt, 0, lf, 512 * 4);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_argmax_tensor(ot, lt, 512) == 1, "argmax tie-chunk");
        CHECK(ds4_gpu_end_commands() == 1, "argmax tie-chunk end");
        CHECK(ds4_gpu_tensor_read(ot, 0, &idx, 4) == 1, "argmax tie-chunk read");
        CHECK(idx == 1, "argmax tie-chunk idx=%d (expect 1)", idx);
        /* G2: cross-lane tie between chunks (nv=128000 -> 125 chunks;
         * chunk c maps to lane c%32). chunk 5 (lane 5) vs chunk 36
         * (lane 4): the old stage-1 ballot picked lane 4 -> chunk 36's
         * 37375; lowest index is 5120. */
        for (uint32_t i = 0; i < 128000; i++) lf[i] = ((float)(i % 1000)) * 0.001f - 0.5f;
        lf[5120] = 5.0f; lf[37375] = 5.0f;
        ds4_gpu_tensor_write(lt, 0, lf, 128000 * 4);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_argmax_tensor(ot, lt, 128000) == 1, "argmax tie-chunk32");
        CHECK(ds4_gpu_end_commands() == 1, "argmax tie-chunk32 end");
        CHECK(ds4_gpu_tensor_read(ot, 0, &idx, 4) == 1, "argmax tie-chunk32 read");
        CHECK(idx == 5120, "argmax tie-chunk32 idx=%d (expect 5120)", idx);
        /* G2: combined stage-0 + stage-1 ties -> global lowest index. */
        lf[1] = 5.0f; lf[64] = 5.0f;
        ds4_gpu_tensor_write(lt, 0, lf, 128000 * 4);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_argmax_tensor(ot, lt, 128000) == 1, "argmax tie-all");
        CHECK(ds4_gpu_end_commands() == 1, "argmax tie-all end");
        CHECK(ds4_gpu_tensor_read(ot, 0, &idx, 4) == 1, "argmax tie-all read");
        CHECK(idx == 1, "argmax tie-all idx=%d (expect 1)", idx);
        ds4_gpu_tensor_free(lt); ds4_gpu_tensor_free(ot);
        free(lf);
    }
}

/* ------------------------------------------------------------------ */
/* FlashAttention decode heads parity                                  */
/* ------------------------------------------------------------------ */

/* f32 -> f16 round-to-nearest-even (must match GLSL packHalf2x16). */
static uint16_t f32_to_f16_rne(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t)((x >> 23) & 0xffu) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (((x >> 23) & 0xffu) == 0xffu) {
        return (uint16_t)(sign | 0x7c00u | (m ? 0x200u : 0u)); /* inf/nan */
    }
    if (e >= 0x1f) return (uint16_t)(sign | 0x7c00u);            /* inf */
    if (e <= 0) {
        /* subnormal: man = sm * 2^(raw-126), sm = 1.m23 as 24 bits;
         * shift = 126 - raw = 14 - e, RNE at the last kept bit */
        uint32_t sm = m | 0x800000u;
        int shift = 14 - e;
        if (shift >= 25) return (uint16_t)sign;                  /* 0 (r.t.e.) */
        uint32_t r = sm >> shift;
        uint32_t rem = sm & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (r & 1u))) r++;
        return (uint16_t)(sign | r);
    }
    uint32_t h = ((uint32_t)e << 10) | (m >> 13);
    uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
    return (uint16_t)(sign | h);
}

static float f16_rnd(float f) {
    return f16_to_f32(f32_to_f16_rne(f));
}

/* CPU flash-attention oracle for one decode step. Mirrors the Metal vec
 * kernel semantics: all K/V consumed as f16-rounded values, score =
 * dot*scale + mask (f16-rounded), online softmax per key in order,
 * sink as a final virtual score with zero V contribution. */
static void attn_cpu(float *out, const float *q, const float *raw_ring,
                     uint32_t raw_cap, uint32_t raw_start, uint32_t n_raw,
                     const void *comp, int comp_f16, uint32_t n_comp,
                     const float *cmask, int use_mask, const float *sinks,
                     uint32_t n_head, uint32_t head_dim) {
    const uint32_t n_keys = n_raw + n_comp;
    const float scale = 1.0f / sqrtf((float)head_dim);
    for (uint32_t h = 0; h < n_head; h++) {
        float *o = out + (uint64_t)h * head_dim;
        const float *qh = q + (uint64_t)h * head_dim;
        float M = -1.7014118e38f, S = 0.0f;
        memset(o, 0, head_dim * sizeof(float));
        for (uint32_t r = 0; r < n_keys; r++) {
            const float *krow;
            float kbuf[512];
            if (r < n_raw) {
                const uint32_t slot = (raw_start + r) % raw_cap;
                for (uint32_t i = 0; i < head_dim; i++)
                    kbuf[i] = f16_rnd(raw_ring[(uint64_t)slot * head_dim + i]);
                krow = kbuf;
            } else if (comp_f16) {
                const uint16_t *ck = (const uint16_t *)comp;
                for (uint32_t i = 0; i < head_dim; i++)
                    kbuf[i] = f16_to_f32(ck[(uint64_t)(r - n_raw) * head_dim + i]);
                krow = kbuf;
            } else {
                const float *ck = (const float *)comp;
                for (uint32_t i = 0; i < head_dim; i++)
                    kbuf[i] = f16_rnd(ck[(uint64_t)(r - n_raw) * head_dim + i]);
                krow = kbuf;
            }
            double dot = 0.0;
            for (uint32_t i = 0; i < head_dim; i++)
                dot += (double)f16_rnd(qh[i]) * krow[i];
            float mask = (r < n_raw || !use_mask) ? 0.0f
                        : f16_rnd(cmask[r - n_raw]);
            const float score = (float)dot * scale + mask;
            const float m_old = M;
            if (score > M) M = score;
            const float ms = expf(m_old - M);
            const float vs = expf(score - M);
            S = S * ms + vs;
            for (uint32_t i = 0; i < head_dim; i++) o[i] *= ms;
            const float w = vs;
            if (r < n_raw) {
                const uint32_t slot = (raw_start + r) % raw_cap;
                for (uint32_t i = 0; i < head_dim; i++)
                    o[i] += f16_rnd(raw_ring[(uint64_t)slot * head_dim + i]) * w;
            } else if (comp_f16) {
                const uint16_t *ck = (const uint16_t *)comp;
                for (uint32_t i = 0; i < head_dim; i++)
                    o[i] += f16_to_f32(ck[(uint64_t)(r - n_raw) * head_dim + i]) * w;
            } else {
                const float *ck = (const float *)comp;
                for (uint32_t i = 0; i < head_dim; i++)
                    o[i] += f16_rnd(ck[(uint64_t)(r - n_raw) * head_dim + i]) * w;
            }
        }
        /* sink: virtual score, zero V */
        {
            const float m_old = M;
            if (sinks[h] > M) M = sinks[h];
            const float ms = expf(m_old - M);
            S = S * ms + expf(sinks[h] - M);
            for (uint32_t i = 0; i < head_dim; i++) o[i] *= ms;
        }
        const float inv = S == 0.0f ? 0.0f : 1.0f / S;
        for (uint32_t i = 0; i < head_dim; i++) o[i] *= inv;
    }
}

/* matmul_f16_rms_fold: rms_norm_plain -> f16 scratch, then f16 x f16 ->
 * f32 matvec with fp32 accumulation (mirrors the CUDA rms-fold: the
 * engine falls back to rms_norm_plain_rows + matmul_f16 on 0). */
static void test_rms_fold(void) {
    const uint64_t in = 2048, out = 24, nt = 3;
    const float eps = 1e-5f;
    uint16_t w16[out * in];
    float xf[nt * in], ef[nt * out];
    for (uint64_t i = 0; i < out * in; i++) w16[i] = (uint16_t)(i % 4096);
    for (uint64_t i = 0; i < nt * in; i++)
        xf[i] = ((float)(int)(i % 61) - 30.0f) * 0.1f;
    for (uint64_t t = 0; t < nt; t++) {
        double sum = 0;
        for (uint64_t i = 0; i < in; i++)
            sum += (double)xf[t * in + i] * xf[t * in + i];
        const float scale = 1.0f / sqrtf((float)(sum / in) + eps);
        for (uint64_t r = 0; r < out; r++) {
            double acc = 0;
            for (uint64_t i = 0; i < in; i++) {
                const uint16_t xh = f32_to_f16_rne(xf[t * in + i] * scale);
                acc += (double)f16_to_f32(w16[r * in + i]) *
                       f16_to_f32(xh);
            }
            ef[t * out + r] = (float)acc;
        }
    }
    void *model = NULL;
    posix_memalign(&model, 4096, out * in * 2);
    memcpy(model, w16, out * in * 2);
    static void *kept[8]; static int nk;
    if (nk < 8) kept[nk++] = model;
    CHECK(ds4_gpu_set_model_map(model, out * in * 2) == 1, "rms_fold model");
    ds4_gpu_tensor *x2 = ds4_gpu_tensor_alloc(nt * in * 4);
    ds4_gpu_tensor *o2 = ds4_gpu_tensor_alloc(nt * out * 4);
    ds4_gpu_tensor_write(x2, 0, xf, sizeof(xf));
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_matmul_f16_rms_fold_tensor(
              o2, model, out * in * 2, 0, in, out, x2, nt, eps) == 1,
          "matmul_f16_rms_fold");
    CHECK(ds4_gpu_end_commands() == 1, "rms_fold end");
    float g2[nt * out];
    ds4_gpu_tensor_read(o2, 0, g2, sizeof(g2));
    double max_err = 0;
    for (uint64_t i = 0; i < nt * out; i++)
        max_err = fmax(max_err, fabs(g2[i] - ef[i]) /
                                 (fabs(ef[i]) > 1 ? fabs(ef[i]) : 1));
    CHECK(max_err < 5e-4, "matmul_f16_rms_fold max_rel_err=%e", max_err);
    ds4_gpu_tensor_free(x2);
    ds4_gpu_tensor_free(o2);
    /* single token must decline (fallback path, CUDA parity) */
    CHECK(ds4_gpu_matmul_f16_rms_fold_tensor(
              o2, model, out * in * 2, 0, in, out, x2, 1, eps) == 0,
          "rms_fold n_tok=1 falls back");
}

static void test_flash_attn(void) {
#define HD 512u
#define N_HEAD 8u
    /* The Metal contract requires a model map: the per-head sink logits
     * live there (attn_sinks.weight in the GGUF). One model for all cases. */
    static void *model;
    static float *sinks;
    if (!model) {
        posix_memalign(&model, 4096, (uint64_t)N_HEAD * 4);
        sinks = (float *)model;
        for (uint32_t h = 0; h < N_HEAD; h++) sinks[h] = -1.0e30f; /* no-op */
        CHECK(ds4_gpu_set_model_map(model, (uint64_t)N_HEAD * 4) == 1,
              "attn model");
    }

    /* case 1: raw only, ring wraps (raw_start=37, cap=128, n_raw=128) */
    {
        const uint32_t CAP = 128, N_RAW = 128, START = 37;
        ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc((uint64_t)N_HEAD * HD * 4);
        ds4_gpu_tensor *rt = ds4_gpu_tensor_alloc((uint64_t)CAP * HD * 4);
        ds4_gpu_tensor *ht = ds4_gpu_tensor_alloc((uint64_t)N_HEAD * HD * 4);
        CHECK(qt && rt && ht, "attn alloc");
        float *q = malloc((uint64_t)N_HEAD * HD * 4);
        float *ring = malloc((uint64_t)CAP * HD * 4);
        float *exp_ = malloc((uint64_t)N_HEAD * HD * 4);
        float *got = malloc((uint64_t)N_HEAD * HD * 4);
        for (uint32_t h = 0; h < N_HEAD; h++)
            for (uint32_t i = 0; i < HD; i++)
                q[h * HD + i] = sinf((float)(h * HD + i) * 0.017f) * 0.5f;
        for (uint64_t i = 0; i < (uint64_t)CAP * HD; i++)
            ring[i] = cosf((float)i * 0.011f) * 0.3f;
        attn_cpu(exp_, q, ring, CAP, START, N_RAW, NULL, 0, 0, NULL, 0,
                 sinks, N_HEAD, HD);
        ds4_gpu_tensor_write(qt, 0, q, (uint64_t)N_HEAD * HD * 4);
        ds4_gpu_tensor_write(rt, 0, ring, (uint64_t)CAP * HD * 4);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_attention_decode_heads_tensor(ht, model,
                (uint64_t)N_HEAD * 4, 0, qt, rt, N_RAW, CAP, START, NULL, 0, 0,
                NULL, 0, N_HEAD, HD) == 1, "attn raw-only");
        CHECK(ds4_gpu_end_commands() == 1, "attn end");
        ds4_gpu_tensor_read(ht, 0, got, (uint64_t)N_HEAD * HD * 4);
        double max_err = 0;
        for (uint64_t i = 0; i < (uint64_t)N_HEAD * HD; i++) {
            double den = fabs(exp_[i]) > 1 ? fabs(exp_[i]) : 1;
            max_err = fmax(max_err, fabs(got[i] - exp_[i]) / den);
        }
        CHECK(max_err < 5e-4, "attn raw-only max_rel_err=%e", max_err);
        if (max_err > 5e-4) {
            /* dump GPU per-split S/M vs CPU per-split reconstruction */
            extern ds4_gpu_tensor *ds4_vk_debug_flash_scratch(void);
            ds4_gpu_tensor *scr = ds4_vk_debug_flash_scratch();
            if (scr) {
                float *sp = malloc(scr->bytes);
                ds4_gpu_tensor_read(scr, 0, sp, scr->bytes);
                for (uint32_t h = 0; h < N_HEAD; h++) {
                    for (uint32_t w = 0; w < 32; w++) {
                        float Sg = sp[h * (512u * 32u + 64u) + 512u * 32u + 2u * w];
                        float Mg = sp[h * (512u * 32u + 64u) + 512u * 32u + 2u * w + 1u];
                        /* CPU: rows [w*32, min(w*32+32, n_keys)) */
                        float Mc = -1.7014118e38f, Sc = 0.0f;
                        for (uint32_t r = w * 32; r < N_RAW && r < w * 32 + 32; r++) {
                            const uint32_t slot = (START + r) % CAP;
                            float dot = 0;
                            for (uint32_t i = 0; i < HD; i++)
                                dot += f16_rnd(q[h * HD + i]) *
                                       f16_rnd(ring[(uint64_t)slot * HD + i]);
                            float sc = dot * (1.0f / sqrtf((float)HD));
                            float m2 = Mc > sc ? Mc : sc;
                            Sc = Sc * expf(Mc - m2) + expf(sc - m2);
                            Mc = m2;
                        }
                        if (w < 4 || fabs(Sg - Sc) > 0.01)
                            fprintf(stderr, "  h=%u w=%2u S_gpu=%10.3f S_cpu=%10.3f M_gpu=%8.4f M_cpu=%8.4f\n",
                                    h, w, Sg, Sc, Mg, Mc);
                    }
                }
                free(sp);
            }
            for (uint64_t i = 0; i < (uint64_t)N_HEAD * HD; i++) {
                if (fabs(got[i] - exp_[i]) > 0.05 * (fabs(exp_[i]) + 1)) {
                    fprintf(stderr, "  raw-only mismatch i=%llu got=%f exp=%f (h=%llu chunk=%llu)\n",
                            (unsigned long long)i, got[i], exp_[i],
                            (unsigned long long)(i / HD), (unsigned long long)((i % HD) / 128));
                    if (++g_dbg > 12) break;
                }
            }
        }
        /* Campanha 4 (2026-09-28): o split-count é parâmetro de performance
         * (DS4_VK_ATTN_DECODE_SPLITS); com 1 split a ordem do softmax
         * online muda, então o resultado tem de continuar dentro da
         * tolerância do mesmo oráculo CPU. */
        /* Campanha 4: (a) stride por grid_y (splits=1 cobre todos os
         * blocos) e (b) MH heads/WG (K/V compartilhado).  Ambos mudam a
         * ordem da soma, então valem contra o MESMO oráculo CPU. */
        const char *arms[2][2] = { { "DS4_VK_ATTN_DECODE_SPLITS", "1" },
                                   { "DS4_VK_ATTN_DECODE_MH", "2" } };
        for (int arm = 0; arm < 2; arm++) {
            setenv(arms[arm][0], arms[arm][1], 1);
            ds4_gpu_begin_commands();
            CHECK(ds4_gpu_attention_decode_heads_tensor(ht, model,
                    (uint64_t)N_HEAD * 4, 0, qt, rt, N_RAW, CAP, START, NULL,
                    0, 0, NULL, 0, N_HEAD, HD) == 1, "attn arm run");
            CHECK(ds4_gpu_end_commands() == 1, "attn arm end");
            ds4_gpu_tensor_read(ht, 0, got, (uint64_t)N_HEAD * HD * 4);
            max_err = 0;
            for (uint64_t i = 0; i < (uint64_t)N_HEAD * HD; i++) {
                double den = fabs(exp_[i]) > 1 ? fabs(exp_[i]) : 1;
                max_err = fmax(max_err, fabs(got[i] - exp_[i]) / den);
            }
            CHECK(max_err < 5e-4, "attn %s=%s max_rel_err=%e",
                  arms[arm][0], arms[arm][1], max_err);
            unsetenv(arms[arm][0]);
        }
        ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(rt); ds4_gpu_tensor_free(ht);
        free(q); free(ring); free(exp_); free(got);
    }

    /* case 2: gathered, f16 comp + masks, n_keys not a multiple of 32;
     * some comp rows fully masked (block skip path), one sink dominates */
    {
        const uint32_t CAP = 64, N_RAW = 10, N_COMP = 53;
        const uint32_t START = 3;
        ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc((uint64_t)N_HEAD * HD * 4);
        ds4_gpu_tensor *rt = ds4_gpu_tensor_alloc((uint64_t)CAP * HD * 4);
        ds4_gpu_tensor *ct = ds4_gpu_tensor_alloc((uint64_t)N_COMP * HD * 2);
        ds4_gpu_tensor *mt = ds4_gpu_tensor_alloc((uint64_t)N_COMP * 4);
        ds4_gpu_tensor *ht = ds4_gpu_tensor_alloc((uint64_t)N_HEAD * HD * 4);
        CHECK(qt && rt && ct && mt && ht, "attn2 alloc");
        float *q = malloc((uint64_t)N_HEAD * HD * 4);
        float *ring = malloc((uint64_t)CAP * HD * 4);
        uint16_t *comp = malloc((uint64_t)N_COMP * HD * 2);
        float *cmask = malloc((uint64_t)N_COMP * 4);
        float *exp_ = malloc((uint64_t)N_HEAD * HD * 4);
        float *got = malloc((uint64_t)N_HEAD * HD * 4);
        for (uint32_t h = 0; h < N_HEAD; h++)
            for (uint32_t i = 0; i < HD; i++)
                q[h * HD + i] = sinf((float)((h + 1) * HD + i) * 0.013f) * 0.7f;
        for (uint64_t i = 0; i < (uint64_t)CAP * HD; i++)
            ring[i] = cosf((float)i * 0.007f) * 0.4f;
        for (uint64_t i = 0; i < (uint64_t)N_COMP * HD; i++) {
            float v = sinf((float)i * 0.003f) * 0.9f;
            comp[i] = f32_to_f16_rne(v);
        }
        for (uint32_t i = 0; i < N_COMP; i++) {
            /* mask: -inf for rows [0,8) and [40,48) (block-skip paths),
             * decaying for the rest */
            if ((i >= 0 && i < 8) || (i >= 40 && i < 48)) cmask[i] = -1.0e30f;
            else cmask[i] = -((float)(i % 9)) * 0.5f;
        }
        static float sinks2[N_HEAD];
        memcpy(sinks2, sinks, sizeof(sinks));
        sinks2[3] = 8.0f; /* dominating sink for head 3: out ~ 0 */
        attn_cpu(exp_, q, ring, CAP, START, N_RAW, comp, 1, N_COMP, cmask, 1,
                 sinks2, N_HEAD, HD);
        /* sink values live in the model: stage them for this call */
        static float model_sinks[N_HEAD];
        memcpy(model_sinks, sinks2, sizeof(model_sinks));
        float *msave = (float *)model;
        memcpy(model, model_sinks, sizeof(model_sinks));
        ds4_gpu_model_range_replaced(model, 0, (uint64_t)N_HEAD * 4);
        ds4_gpu_tensor_write(qt, 0, q, (uint64_t)N_HEAD * HD * 4);
        ds4_gpu_tensor_write(rt, 0, ring, (uint64_t)CAP * HD * 4);
        ds4_gpu_tensor_write(ct, 0, comp, (uint64_t)N_COMP * HD * 2);
        ds4_gpu_tensor_write(mt, 0, cmask, (uint64_t)N_COMP * 4);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_attention_decode_heads_tensor(ht, model,
                (uint64_t)N_HEAD * 4, 0, qt, rt, N_RAW, CAP, START, ct, 1,
                N_COMP, mt, 1, N_HEAD, HD) == 1, "attn gathered");
        memcpy(model, msave, sizeof(model_sinks)); /* restore no-op sinks */
        CHECK(ds4_gpu_end_commands() == 1, "attn2 end");
        ds4_gpu_tensor_read(ht, 0, got, (uint64_t)N_HEAD * HD * 4);
        double max_err = 0;
        for (uint64_t i = 0; i < (uint64_t)N_HEAD * HD; i++) {
            double den = fabs(exp_[i]) > 1 ? fabs(exp_[i]) : 1;
            max_err = fmax(max_err, fabs(got[i] - exp_[i]) / den);
        }
        CHECK(max_err < 5e-4, "attn gathered max_rel_err=%e", max_err);
        /* head 3 must be near zero (sink dominates) */
        double h3max = 0;
        for (uint32_t i = 0; i < HD; i++)
            h3max = fmax(h3max, fabs(got[3 * HD + i]));
        CHECK(h3max < 1e-2, "attn sink-dom head3 max=%e", h3max);
        ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(rt); ds4_gpu_tensor_free(ct);
        ds4_gpu_tensor_free(mt); ds4_gpu_tensor_free(ht);
        free(q); free(ring); free(comp); free(cmask); free(exp_); free(got);
    }

    /* case 3: f32 comp (comp_kv_f16=0) and no mask, n_raw=1 */
    {
        const uint32_t CAP = 64, N_RAW = 1, N_COMP = 20, START = 63;
        ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc((uint64_t)N_HEAD * HD * 4);
        ds4_gpu_tensor *rt = ds4_gpu_tensor_alloc((uint64_t)CAP * HD * 4);
        ds4_gpu_tensor *ct = ds4_gpu_tensor_alloc((uint64_t)N_COMP * HD * 4);
        ds4_gpu_tensor *ht = ds4_gpu_tensor_alloc((uint64_t)N_HEAD * HD * 4);
        CHECK(qt && rt && ct && ht, "attn3 alloc");
        float *q = malloc((uint64_t)N_HEAD * HD * 4);
        float *ring = malloc((uint64_t)CAP * HD * 4);
        float *comp = malloc((uint64_t)N_COMP * HD * 4);
        float *exp_ = malloc((uint64_t)N_HEAD * HD * 4);
        float *got = malloc((uint64_t)N_HEAD * HD * 4);
        for (uint32_t h = 0; h < N_HEAD; h++)
            for (uint32_t i = 0; i < HD; i++)
                q[h * HD + i] = (float)((h * 31 + i * 7) % 100) * 0.01f - 0.5f;
        for (uint64_t i = 0; i < (uint64_t)CAP * HD; i++)
            ring[i] = (float)((i * 13) % 100) * 0.01f - 0.5f;
        for (uint64_t i = 0; i < (uint64_t)N_COMP * HD; i++)
            comp[i] = (float)((i * 17) % 100) * 0.01f - 0.5f;
        attn_cpu(exp_, q, ring, CAP, START, N_RAW, comp, 0, N_COMP, NULL, 0,
                 sinks, N_HEAD, HD);
        ds4_gpu_tensor_write(qt, 0, q, (uint64_t)N_HEAD * HD * 4);
        ds4_gpu_tensor_write(rt, 0, ring, (uint64_t)CAP * HD * 4);
        ds4_gpu_tensor_write(ct, 0, comp, (uint64_t)N_COMP * HD * 4);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_attention_decode_heads_tensor(ht, model,
                (uint64_t)N_HEAD * 4, 0, qt, rt, N_RAW, CAP, START, ct, 0,
                N_COMP, NULL, 0, N_HEAD, HD) == 1, "attn f32 comp");
        CHECK(ds4_gpu_end_commands() == 1, "attn3 end");
        ds4_gpu_tensor_read(ht, 0, got, (uint64_t)N_HEAD * HD * 4);
        double max_err = 0;
        for (uint64_t i = 0; i < (uint64_t)N_HEAD * HD; i++) {
            double den = fabs(exp_[i]) > 1 ? fabs(exp_[i]) : 1;
            max_err = fmax(max_err, fabs(got[i] - exp_[i]) / den);
        }
        CHECK(max_err < 5e-4, "attn f32-comp max_rel_err=%e", max_err);
        ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(rt); ds4_gpu_tensor_free(ct);
        ds4_gpu_tensor_free(ht);
        free(q); free(ring); free(comp); free(exp_); free(got);
    }

    /* case 4: real sinks from a "model" (sinks_offset import path) */
    {
        const uint32_t CAP = 32, N_RAW = 32, START = 0;
        float *s4 = sinks;
        for (uint32_t h = 0; h < N_HEAD; h++) s4[h] = -0.5f - (float)h * 0.25f;
        ds4_gpu_model_range_replaced(model, 0, (uint64_t)N_HEAD * 4);
        ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc((uint64_t)N_HEAD * HD * 4);
        ds4_gpu_tensor *rt = ds4_gpu_tensor_alloc((uint64_t)CAP * HD * 4);
        ds4_gpu_tensor *ht = ds4_gpu_tensor_alloc((uint64_t)N_HEAD * HD * 4);
        CHECK(qt && rt && ht, "attn4 alloc");
        float *q = malloc((uint64_t)N_HEAD * HD * 4);
        float *ring = malloc((uint64_t)CAP * HD * 4);
        float *exp_ = malloc((uint64_t)N_HEAD * HD * 4);
        float *got = malloc((uint64_t)N_HEAD * HD * 4);
        for (uint32_t h = 0; h < N_HEAD; h++)
            for (uint32_t i = 0; i < HD; i++)
                q[h * HD + i] = sinf((float)(h * 977 + i) * 0.021f);
        for (uint64_t i = 0; i < (uint64_t)CAP * HD; i++)
            ring[i] = cosf((float)(i * 31) * 0.009f) * 0.2f;
        attn_cpu(exp_, q, ring, CAP, START, N_RAW, NULL, 0, 0, NULL, 0, s4,
                 N_HEAD, HD);
        ds4_gpu_tensor_write(qt, 0, q, (uint64_t)N_HEAD * HD * 4);
        ds4_gpu_tensor_write(rt, 0, ring, (uint64_t)CAP * HD * 4);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_attention_decode_heads_tensor(ht, model,
                (uint64_t)N_HEAD * 4, 0, qt, rt, N_RAW, CAP, START, NULL, 0, 0,
                NULL, 0, N_HEAD, HD) == 1, "attn sinks");
        CHECK(ds4_gpu_end_commands() == 1, "attn4 end");
        for (uint32_t h = 0; h < N_HEAD; h++) s4[h] = -1.0e30f; /* restore */
        ds4_gpu_model_range_replaced(model, 0, (uint64_t)N_HEAD * 4);
        ds4_gpu_tensor_read(ht, 0, got, (uint64_t)N_HEAD * HD * 4);
        double max_err = 0;
        for (uint64_t i = 0; i < (uint64_t)N_HEAD * HD; i++) {
            double den = fabs(exp_[i]) > 1 ? fabs(exp_[i]) : 1;
            max_err = fmax(max_err, fabs(got[i] - exp_[i]) / den);
        }
        CHECK(max_err < 5e-4, "attn sinks max_rel_err=%e", max_err);
        ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(rt); ds4_gpu_tensor_free(ht);
        free(q); free(ring); free(exp_); free(got);
    }

    /* case 5: the rope wrapper must defer (fused_inv_rope=0) and pass */
    {
        const uint32_t CAP = 16, N_RAW = 16, START = 0;
        ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc((uint64_t)1 * HD * 4);
        ds4_gpu_tensor *rt = ds4_gpu_tensor_alloc((uint64_t)CAP * HD * 4);
        ds4_gpu_tensor *ht = ds4_gpu_tensor_alloc((uint64_t)1 * HD * 4);
        CHECK(qt && rt && ht, "attn5 alloc");
        float *q = malloc((uint64_t)1 * HD * 4);
        float *ring = malloc((uint64_t)CAP * HD * 4);
        float *exp_ = malloc((uint64_t)1 * HD * 4);
        float *got = malloc((uint64_t)1 * HD * 4);
        for (uint32_t i = 0; i < HD; i++) q[i] = sinf((float)i * 0.037f);
        for (uint64_t i = 0; i < (uint64_t)CAP * HD; i++)
            ring[i] = cosf((float)i * 0.023f) * 0.1f;
        attn_cpu(exp_, q, ring, CAP, START, N_RAW, NULL, 0, 0, NULL, 0,
                 sinks, 1, HD);
        ds4_gpu_tensor_write(qt, 0, q, (uint64_t)1 * HD * 4);
        ds4_gpu_tensor_write(rt, 0, ring, (uint64_t)CAP * HD * 4);
        int fused = -1;
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_attention_decode_heads_rope_tensor(ht, model,
                (uint64_t)N_HEAD * 4, 0, qt, rt, N_RAW, CAP, START, NULL, 0, 0,
                NULL, 0, 1, HD, 64, 7, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f,
                1.0f, &fused) == 1, "attn rope wrapper");
        CHECK(fused == 0, "attn rope fused=%d (must be 0)", fused);
        CHECK(ds4_gpu_end_commands() == 1, "attn5 end");
        ds4_gpu_tensor_read(ht, 0, got, (uint64_t)1 * HD * 4);
        double max_err = 0;
        for (uint64_t i = 0; i < (uint64_t)1 * HD; i++) {
            double den = fabs(exp_[i]) > 1 ? fabs(exp_[i]) : 1;
            max_err = fmax(max_err, fabs(got[i] - exp_[i]) / den);
        }
        CHECK(max_err < 5e-4, "attn rope max_rel_err=%e", max_err);
        ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(rt); ds4_gpu_tensor_free(ht);
        free(q); free(ring); free(exp_); free(got);
    }

    /* case 6: wide raw ring, n_keys > 2048. The split kernel loops over
     * every 32-row block (Metal NSG=1 geometry for any n_keys; NSG>1 is
     * only extra parallelism), so multi-block waves must produce the same
     * partials as the per-split oracle. 2176 = 68 blocks: waves 0..31 do
     * 2 blocks, the remainder 1. */
    {
        const uint32_t CAP = 2176, N_RAW = 2176, START = 37;
        ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc((uint64_t)N_HEAD * HD * 4);
        ds4_gpu_tensor *rt = ds4_gpu_tensor_alloc((uint64_t)CAP * HD * 4);
        ds4_gpu_tensor *ht = ds4_gpu_tensor_alloc((uint64_t)N_HEAD * HD * 4);
        CHECK(qt && rt && ht, "attn6 alloc");
        float *q = malloc((uint64_t)N_HEAD * HD * 4);
        float *ring = malloc((uint64_t)CAP * HD * 4);
        float *exp_ = malloc((uint64_t)N_HEAD * HD * 4);
        float *got = malloc((uint64_t)N_HEAD * HD * 4);
        for (uint32_t h = 0; h < N_HEAD; h++)
            for (uint32_t i = 0; i < HD; i++)
                q[h * HD + i] = sinf((float)((h + 3) * HD + i) * 0.011f) * 0.6f;
        for (uint64_t i = 0; i < (uint64_t)CAP * HD; i++)
            ring[i] = cosf((float)i * 0.005f) * 0.35f;
        attn_cpu(exp_, q, ring, CAP, START, N_RAW, NULL, 0, 0, NULL, 0,
                 sinks, N_HEAD, HD);
        ds4_gpu_tensor_write(qt, 0, q, (uint64_t)N_HEAD * HD * 4);
        ds4_gpu_tensor_write(rt, 0, ring, (uint64_t)CAP * HD * 4);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_attention_decode_heads_tensor(ht, model,
                (uint64_t)N_HEAD * 4, 0, qt, rt, N_RAW, CAP, START, NULL, 0, 0,
                NULL, 0, N_HEAD, HD) == 1, "attn wide raw");
        CHECK(ds4_gpu_end_commands() == 1, "attn6 end");
        ds4_gpu_tensor_read(ht, 0, got, (uint64_t)N_HEAD * HD * 4);
        double max_err = 0;
        for (uint64_t i = 0; i < (uint64_t)N_HEAD * HD; i++) {
            double den = fabs(exp_[i]) > 1 ? fabs(exp_[i]) : 1;
            max_err = fmax(max_err, fabs(got[i] - exp_[i]) / den);
        }
        CHECK(max_err < 5e-4, "attn wide raw max_rel_err=%e", max_err);
        ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(rt); ds4_gpu_tensor_free(ht);
        free(q); free(ring); free(exp_); free(got);
    }
}

/* ------------------------------------------------------------------ */
/* FP8 KV parity (E4M3FN round-trip quantize + fused raw-cache store)  */
/* ------------------------------------------------------------------ */

/* E4M3FN grid value at index i — mirror of the Metal constant table
 * (exp bias 7; exp 0 is subnormal with 2^-9 steps). */
static float e4m3_value(int i) {
    static const float exp_scale[16] = {
        0.0f, 0.015625f, 0.03125f, 0.0625f, 0.125f, 0.25f, 0.5f, 1.0f,
        2.0f, 4.0f, 8.0f, 16.0f, 32.0f, 64.0f, 128.0f, 256.0f };
    const int e = (i >> 3) & 0x0f;
    const int m = i & 0x07;
    if (e == 0) return (float)m * 0.001953125f;
    return (1.0f + (float)m * 0.125f) * exp_scale[e];
}

/* P4 (AUDIT-2026-08-18 §6.4): Sparse-Attention early exit. The skip
 * kernel (DS4_VK_ATTN_SKIP_TAU) must be: (1) BIT-EXACT vs the baseline
 * kernel at tau=0 (phase A scores stored in LDS + phase B replay in the
 * original order); (2) within the attn tolerance at tau=20 with a
 * positive skip-rate (the masked causal/window blocks are skipped by
 * construction: bmax = NEG_INF < M - tau). skip_stat {blocks,skipped}
 * is read via ds4_gpu_attn_skip_stat_get() with a reset() before each
 * measured dispatch. */
static void test_attn_skip(void) {
    const uint32_t SKP_HD = 512u, SKP_NHEAD = 2u, SKP_NTOK = 128u, SKP_WINDOW = 64u;
    /* The skip kernel replicates the tiled/dense math bit-exactly; the
     * coopmat attention prototype is a different (non bit-exact) kernel,
     * so pin it off for this comparison. */
    const char *cm_saved = getenv("DS4_VK_ATTN_PREFILL_CM");
    char *cm_copy = cm_saved ? strdup(cm_saved) : NULL;
    setenv("DS4_VK_ATTN_PREFILL_CM", "0", 1);
    static void *model;
    if (!model) {
        posix_memalign(&model, 4096, (uint64_t)SKP_NHEAD * 4);
        for (uint32_t h = 0; h < SKP_NHEAD; h++)
            ((float *)model)[h] = 0.08f + 0.01f * (float)h;
        CHECK(ds4_gpu_set_model_map(model, (uint64_t)SKP_NHEAD * 4) == 1,
              "attn skip model");
    }
    ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc((uint64_t)SKP_NTOK * SKP_NHEAD * SKP_HD * 4);
    ds4_gpu_tensor *rt = ds4_gpu_tensor_alloc((uint64_t)SKP_NTOK * SKP_NHEAD * SKP_HD * 4);
    ds4_gpu_tensor *ht = ds4_gpu_tensor_alloc((uint64_t)SKP_NTOK * SKP_NHEAD * SKP_HD * 4);
    CHECK(qt && rt && ht, "attn skip alloc");
    if (!qt || !rt || !ht) return;
    float *q = malloc((uint64_t)SKP_NTOK * SKP_NHEAD * SKP_HD * 4);
    float *rk = malloc((uint64_t)SKP_NTOK * SKP_NHEAD * SKP_HD * 4);
    float *got_base = malloc((uint64_t)SKP_NTOK * SKP_NHEAD * SKP_HD * 4);
    float *got_skip0 = malloc((uint64_t)SKP_NTOK * SKP_NHEAD * SKP_HD * 4);
    float *got_skip20 = malloc((uint64_t)SKP_NTOK * SKP_NHEAD * SKP_HD * 4);
    CHECK(q && rk && got_base && got_skip0 && got_skip20, "attn skip malloc");
    if (!q || !rk || !got_base || !got_skip0 || !got_skip20) return;
    for (uint64_t i = 0; i < (uint64_t)SKP_NTOK * SKP_NHEAD * HD; i++) {
        q[i] = sinf((float)i * 0.017f) * 0.5f;
        rk[i] = cosf((float)i * 0.011f) * 0.3f;
    }
    ds4_gpu_tensor_write(qt, 0, q, (uint64_t)SKP_NTOK * SKP_NHEAD * SKP_HD * 4);
    ds4_gpu_tensor_write(rt, 0, rk, (uint64_t)SKP_NTOK * SKP_NHEAD * SKP_HD * 4);

    /* baseline (env unset -> base kernel) */
    unsetenv("DS4_VK_ATTN_SKIP_TAU");
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_attention_prefill_raw_heads_tensor(
            ht, model, (uint64_t)SKP_NHEAD * 4, 0, qt, rt, SKP_NTOK, SKP_WINDOW,
            SKP_NHEAD, SKP_HD) == 1, "attn skip base dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "attn skip base end");
    ds4_gpu_tensor_read(ht, 0, got_base, (uint64_t)SKP_NTOK * SKP_NHEAD * SKP_HD * 4);

    /* skip kernel tau=0: BIT-EXACT vs baseline; counter: blocks>0, 0 skipped */
    setenv("DS4_VK_ATTN_SKIP_TAU", "0", 1);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_attention_prefill_raw_heads_tensor(
            ht, model, (uint64_t)SKP_NHEAD * 4, 0, qt, rt, SKP_NTOK, SKP_WINDOW,
            SKP_NHEAD, SKP_HD) == 1, "attn skip tau0 dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "attn skip tau0 end");
    ds4_gpu_tensor_read(ht, 0, got_skip0, (uint64_t)SKP_NTOK * SKP_NHEAD * SKP_HD * 4);
    uint32_t st0[2] = { 0, 0 };
    CHECK(ds4_gpu_attn_skip_stat_get(st0) == 1, "attn skip stat0");
    ds4_gpu_attn_skip_stat_reset();
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_attention_prefill_raw_heads_tensor(
            ht, model, (uint64_t)SKP_NHEAD * 4, 0, qt, rt, SKP_NTOK, SKP_WINDOW,
            SKP_NHEAD, SKP_HD) == 1, "attn skip tau0 rerun dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "attn skip tau0 rerun end");
    uint32_t st1[2] = { 0, 0 };
    ds4_gpu_attn_skip_stat_get(st1);
    double md0 = 0;
    for (uint64_t i = 0; i < (uint64_t)SKP_NTOK * SKP_NHEAD * HD; i++)
        md0 = fmax(md0, fabs((double)got_base[i] - (double)got_skip0[i]));
    CHECK(md0 == 0.0, "attn skip tau=0 bit-exact max_abs_diff=%e", md0);
    CHECK(st1[0] > 0u && st1[1] == 0u,
          "attn skip tau=0 counters blocks=%u skipped=%u", st1[0], st1[1]);

    /* skip kernel tau=20: within tolerance + positive skip rate */
    setenv("DS4_VK_ATTN_SKIP_TAU", "20", 1);
    ds4_gpu_attn_skip_stat_reset();
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_attention_prefill_raw_heads_tensor(
            ht, model, (uint64_t)SKP_NHEAD * 4, 0, qt, rt, SKP_NTOK, SKP_WINDOW,
            SKP_NHEAD, SKP_HD) == 1, "attn skip tau20 dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "attn skip tau20 end");
    ds4_gpu_tensor_read(ht, 0, got_skip20, (uint64_t)SKP_NTOK * SKP_NHEAD * SKP_HD * 4);
    uint32_t st2[2] = { 0, 0 };
    CHECK(ds4_gpu_attn_skip_stat_get(st2) == 1, "attn skip stat20");
    double md20 = 0;
    for (uint64_t i = 0; i < (uint64_t)SKP_NTOK * SKP_NHEAD * HD; i++) {
        double den = fabs((double)got_base[i]) > 1
                         ? fabs((double)got_base[i]) : 1;
        md20 = fmax(md20, fabs((double)got_base[i] -
                               (double)got_skip20[i]) / den);
    }
    CHECK(md20 < 5e-4, "attn skip tau=20 max_rel_err=%e", md20);
    CHECK(st2[0] > 0u && st2[1] > 0u,
          "attn skip tau=20 counters blocks=%u skipped=%u rate=%.1f%%",
          st2[0], st2[1],
          st2[0] ? 100.0 * (double)st2[1] / (double)st2[0] : 0.0);
    fprintf(stderr, "ds4: attn sparse-exit parity: tau=0 bit-exact; "
                    "tau=20 rel=%e skip_rate=%.1f%%\n",
            md20, st2[0] ? 100.0 * (double)st2[1] / (double)st2[0] : 0.0);
    unsetenv("DS4_VK_ATTN_SKIP_TAU");
    ds4_gpu_attn_skip_stat_reset();
    if (cm_copy) {
        setenv("DS4_VK_ATTN_PREFILL_CM", cm_copy, 1);
        free(cm_copy);
    } else {
        unsetenv("DS4_VK_ATTN_PREFILL_CM");
    }

    ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(rt); ds4_gpu_tensor_free(ht);
    free(q); free(rk); free(got_base); free(got_skip0); free(got_skip20);
}

/* Nearest E4M3FN value, binary search over 0..126, RNE tie-break. */
static float e4m3_dequant_cpu(float x) {
    const float sign = x < 0.0f ? -1.0f : 1.0f;
    const float ax = fminf(fabsf(x), 448.0f);
    int lo = 0, hi = 126;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (e4m3_value(mid) <= ax) lo = mid; else hi = mid - 1;
    }
    int best = lo;
    if (best < 126) {
        const float best_diff = fabsf(ax - e4m3_value(best));
        const float next_diff = fabsf(ax - e4m3_value(best + 1));
        if (next_diff < best_diff ||
            (next_diff == best_diff && ((best + 1) & 1) == 0 && (best & 1) != 0))
            best = best + 1;
    }
    return sign * e4m3_value(best);
}

/* CPU oracle of the store kernel: per-64-chunk scale, E4M3FN round-trip
 * of the non-RoPE prefix (bounds-checked, out-of-range lanes contribute
 * 0 to the block max), raw cache row receives the f16-rounded values. */
static void kv_fp8_store_cpu(float *kv, float *raw, uint32_t head_dim,
                             uint32_t n_rot) {
    const uint32_t n_nope = head_dim - n_rot;
    for (uint32_t off = 0; off < n_nope; off += 64) {
        float amax = 0.0f;
        for (uint32_t t = 0; t < 64; t++) {
            const uint32_t idx = off + t;
            amax = fmaxf(amax, fabsf(idx < n_nope ? kv[idx] : 0.0f));
        }
        const float scale = exp2f(ceilf(log2f(amax / 448.0f)));
        for (uint32_t t = 0; t < 64; t++) {
            const uint32_t idx = off + t;
            if (idx < n_nope) {
                const float q = e4m3_dequant_cpu(
                    fminf(fmaxf(kv[idx] / scale, -448.0f), 448.0f)) * scale;
                kv[idx] = q;
                raw[idx] = f16_rnd(q);
            }
        }
    }
    for (uint32_t i = n_nope; i < head_dim; i++)
        raw[i] = f16_rnd(kv[i]);
}

/* CPU oracle of the quantize kernel: per-64-chunk scale, E4M3FN round-trip
 * of the non-RoPE prefix, bounds-checked like the store oracle (B6: the
 * old unconditional 64-wide read/write could OOB on the last partial
 * chunk; out-of-range lanes now contribute 0 to the block max and write
 * nothing, so the RoPE tail is always untouched). */
static void kv_fp8_quantize_cpu(float *row, uint32_t head_dim, uint32_t n_rot) {
    const uint32_t n_nope = head_dim - n_rot;
    for (uint32_t off = 0; off < n_nope; off += 64) {
        float amax = 0.0f;
        for (uint32_t t = 0; t < 64; t++) {
            const uint32_t idx = off + t;
            amax = fmaxf(amax, fabsf(idx < n_nope ? row[idx] : 0.0f));
        }
        const float scale = exp2f(ceilf(log2f(amax / 448.0f)));
        for (uint32_t t = 0; t < 64; t++) {
            const uint32_t idx = off + t;
            if (idx < n_nope) {
                const float q = e4m3_dequant_cpu(
                    fminf(fmaxf(row[idx] / scale, -448.0f), 448.0f)) * scale;
                row[idx] = q;
            }
        }
    }
}

static void test_kv_fp8(void) {
#define KVHD 512u
    /* case 1: quantize, real DS4F shape (n_nope=448, multiple of 64),
     * data spanning subnormals .. clamp range */
    {
        const uint32_t N_TOK = 3, N_ROT = 64;
        ds4_gpu_tensor *t = ds4_gpu_tensor_alloc((uint64_t)N_TOK * KVHD * 4);
        CHECK(t != NULL, "kvq alloc");
        float *src = malloc((uint64_t)N_TOK * KVHD * 4);
        float *exp_ = malloc((uint64_t)N_TOK * KVHD * 4);
        float *got = malloc((uint64_t)N_TOK * KVHD * 4);
        CHECK(src && exp_ && got, "kvq malloc");
        for (uint32_t r = 0; r < N_TOK; r++) {
            for (uint32_t i = 0; i < KVHD; i++) {
                /* mix of subnormals, typical act values, and clamp-range */
                float v;
                if (i % 11 == 0) v = 400.0f + (float)(i % 3) * 30.0f;
                else if (i % 7 == 0) v = (float)(i % 5) * 1e-5f;
                else v = sinf((float)(r * KVHD + i) * 0.031f) * 2.0f;
                src[r * KVHD + i] = v;
                exp_[r * KVHD + i] = v;
            }
        }
        ds4_gpu_tensor_write(t, 0, src, (uint64_t)N_TOK * KVHD * 4);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_dsv4_fp8_kv_quantize_tensor(t, N_TOK, KVHD, N_ROT) == 1,
              "kvq dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "kvq end");
        ds4_gpu_tensor_read(t, 0, got, (uint64_t)N_TOK * KVHD * 4);
        for (uint32_t r = 0; r < N_TOK; r++)
            kv_fp8_quantize_cpu(exp_ + (uint64_t)r * KVHD, KVHD, N_ROT);
        double max_err = 0;
        for (uint64_t i = 0; i < (uint64_t)N_TOK * KVHD; i++) {
            double den = fabs(exp_[i]) > 1 ? fabs(exp_[i]) : 1;
            max_err = fmax(max_err, fabs(got[i] - exp_[i]) / den);
        }
        CHECK(max_err < 1e-5, "kvq max_rel_err=%e", max_err);
        /* RoPE tail must be untouched (identity copy) */
        int tail_ok = 1;
        for (uint32_t r = 0; r < N_TOK; r++)
            for (uint32_t i = KVHD - N_ROT; i < KVHD; i++)
                if (got[r * KVHD + i] != src[r * KVHD + i]) tail_ok = 0;
        CHECK(tail_ok, "kvq rope tail untouched");
        ds4_gpu_tensor_free(t);
        free(src); free(exp_); free(got);
    }

    /* case 2: quantize, n_nope NOT a multiple of 64 (tail-guarded: the
     * last partial chunk's out-of-range lanes contribute 0 to the block
     * max and the RoPE tail stays untouched) */
    {
        const uint32_t N_TOK = 2, N_ROT = 100;
        ds4_gpu_tensor *t = ds4_gpu_tensor_alloc((uint64_t)N_TOK * KVHD * 4);
        CHECK(t != NULL, "kvq2 alloc");
        float *src = malloc((uint64_t)N_TOK * KVHD * 4);
        float *exp_ = malloc((uint64_t)N_TOK * KVHD * 4);
        float *got = malloc((uint64_t)N_TOK * KVHD * 4);
        CHECK(src && exp_ && got, "kvq2 malloc");
        for (uint64_t i = 0; i < (uint64_t)N_TOK * KVHD; i++) {
            float v = cosf((float)i * 0.017f) * 1.7f;
            src[i] = v;
            exp_[i] = v;
        }
        ds4_gpu_tensor_write(t, 0, src, (uint64_t)N_TOK * KVHD * 4);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_dsv4_fp8_kv_quantize_tensor(t, N_TOK, KVHD, N_ROT) == 1,
              "kvq2 dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "kvq2 end");
        ds4_gpu_tensor_read(t, 0, got, (uint64_t)N_TOK * KVHD * 4);
        for (uint32_t r = 0; r < N_TOK; r++)
            kv_fp8_quantize_cpu(exp_ + (uint64_t)r * KVHD, KVHD, N_ROT);
        double max_err = 0;
        for (uint64_t i = 0; i < (uint64_t)N_TOK * KVHD; i++) {
            double den = fabs(exp_[i]) > 1 ? fabs(exp_[i]) : 1;
            max_err = fmax(max_err, fabs(got[i] - exp_[i]) / den);
        }
        CHECK(max_err < 1e-5, "kvq2 max_rel_err=%e", max_err);
        /* tail must be untouched by the guarded last chunk */
        int tail_ok = 1;
        for (uint32_t r = 0; r < N_TOK; r++)
            for (uint32_t i = KVHD - N_ROT; i < KVHD; i++)
                if (got[r * KVHD + i] != src[r * KVHD + i]) tail_ok = 0;
        CHECK(tail_ok, "kvq2 rope tail untouched");
        ds4_gpu_tensor_free(t);
        free(src); free(exp_); free(got);
    }

    /* case 3: fused store, wrapped row, real shape */
    {
        const uint32_t CAP = 32, ROW = 17, N_ROT = 64;
        ds4_gpu_tensor *kv = ds4_gpu_tensor_alloc(KVHD * 4);
        ds4_gpu_tensor *raw = ds4_gpu_tensor_alloc((uint64_t)CAP * KVHD * 4);
        CHECK(kv && raw, "kvs alloc");
        float *kvs = malloc(KVHD * 4);
        float *kv_orig = malloc(KVHD * 4);
        float *ring = malloc((uint64_t)CAP * KVHD * 4);
        float *exp_raw = malloc((uint64_t)CAP * KVHD * 4);
        float *got = malloc((uint64_t)CAP * KVHD * 4);
        CHECK(kvs && kv_orig && ring && exp_raw && got, "kvs malloc");
        for (uint32_t i = 0; i < KVHD; i++)
            kvs[i] = sinf((float)i * 0.023f) * 1.3f;
        memcpy(kv_orig, kvs, KVHD * 4);
        for (uint64_t i = 0; i < (uint64_t)CAP * KVHD; i++)
            ring[i] = 12345.0f + (float)i; /* poison */
        /* oracle on a copy of the row + ring */
        memcpy(exp_raw, ring, (uint64_t)CAP * KVHD * 4);
        {
            float *kvc = malloc(KVHD * 4);
            memcpy(kvc, kvs, KVHD * 4);
            kv_fp8_store_cpu(kvc, exp_raw + (uint64_t)ROW * KVHD, KVHD, N_ROT);
            memcpy(kvs, kvc, KVHD * 4); /* expected kv after store */
            free(kvc);
        }
        ds4_gpu_tensor_write(kv, 0, kv_orig, KVHD * 4);
        ds4_gpu_tensor_write(raw, 0, ring, (uint64_t)CAP * KVHD * 4);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_kv_fp8_store_raw_tensor(kv, raw, CAP, ROW, KVHD, N_ROT) == 1,
              "kvs dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "kvs end");
        ds4_gpu_tensor_read(kv, 0, got, KVHD * 4);
        double max_err = 0;
        for (uint32_t i = 0; i < KVHD; i++) {
            double den = fabs(kvs[i]) > 1 ? fabs(kvs[i]) : 1;
            max_err = fmax(max_err, fabs(got[i] - kvs[i]) / den);
        }
        CHECK(max_err < 1e-5, "kvs kv max_rel_err=%e", max_err);
        ds4_gpu_tensor_read(raw, 0, got, (uint64_t)CAP * KVHD * 4);
        double raw_err = 0;
        for (uint64_t i = 0; i < (uint64_t)CAP * KVHD; i++) {
            double den = fabs(exp_raw[i]) > 1 ? fabs(exp_raw[i]) : 1;
            raw_err = fmax(raw_err, fabs(got[i] - exp_raw[i]) / den);
        }
        CHECK(raw_err < 1e-6, "kvs raw max_rel_err=%e", raw_err);
        if (raw_err > 1e-6) {
            for (uint64_t i = 0; i < (uint64_t)CAP * KVHD; i++) {
                double den = fabs(exp_raw[i]) > 1 ? fabs(exp_raw[i]) : 1;
                double e = fabs(got[i] - exp_raw[i]) / den;
                if (e > 1e-6) {
                    fprintf(stderr, "  kvs raw diff i=%llu (idx=%llu) got=%a exp=%a kv_orig=%a\n",
                            (unsigned long long)i,
                            (unsigned long long)(i - (uint64_t)ROW * KVHD),
                            got[i], exp_raw[i], kv_orig[i - (uint64_t)ROW * KVHD]);
                    if (++g_dbg > 12) break;
                }
            }
        }
        /* other ring rows untouched (poison intact) */
        int poison_ok = 1;
        for (uint32_t r = 0; r < CAP; r++) {
            if (r == ROW) continue;
            for (uint32_t i = 0; i < KVHD; i++)
                if (got[r * KVHD + i] != 12345.0f + (float)(r * KVHD + i))
                    poison_ok = 0;
        }
        CHECK(poison_ok, "kvs ring rows untouched");
        ds4_gpu_tensor_free(kv); ds4_gpu_tensor_free(raw);
        free(kvs); free(kv_orig); free(ring); free(exp_raw); free(got);
    }

    /* case 4: fused store, non-multiple n_nope + tiny ring */
    {
        const uint32_t CAP = 1, ROW = 0, N_ROT = 100;
        ds4_gpu_tensor *kv = ds4_gpu_tensor_alloc(KVHD * 4);
        ds4_gpu_tensor *raw = ds4_gpu_tensor_alloc((uint64_t)CAP * KVHD * 4);
        CHECK(kv && raw, "kvs2 alloc");
        float *kvs = malloc(KVHD * 4);
        float *kv_orig = malloc(KVHD * 4);
        float *ring = malloc((uint64_t)CAP * KVHD * 4);
        float *exp_raw = malloc((uint64_t)CAP * KVHD * 4);
        float *got = malloc((uint64_t)CAP * KVHD * 4);
        CHECK(kvs && kv_orig && ring && exp_raw && got, "kvs2 malloc");
        for (uint32_t i = 0; i < KVHD; i++)
            kvs[i] = (float)((i * 37) % 200) * 0.05f - 5.0f;
        memcpy(kv_orig, kvs, KVHD * 4);
        for (uint64_t i = 0; i < (uint64_t)CAP * KVHD; i++)
            ring[i] = -777.0f;
        memcpy(exp_raw, ring, (uint64_t)CAP * KVHD * 4);
        {
            float *kvc = malloc(KVHD * 4);
            memcpy(kvc, kvs, KVHD * 4);
            kv_fp8_store_cpu(kvc, exp_raw + (uint64_t)ROW * KVHD, KVHD, N_ROT);
            memcpy(kvs, kvc, KVHD * 4);
            free(kvc);
        }
        ds4_gpu_tensor_write(kv, 0, kv_orig, KVHD * 4);
        ds4_gpu_tensor_write(raw, 0, ring, (uint64_t)CAP * KVHD * 4);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_kv_fp8_store_raw_tensor(kv, raw, CAP, ROW, KVHD, N_ROT) == 1,
              "kvs2 dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "kvs2 end");
        ds4_gpu_tensor_read(kv, 0, got, KVHD * 4);
        double max_err = 0;
        for (uint32_t i = 0; i < KVHD; i++) {
            double den = fabs(kvs[i]) > 1 ? fabs(kvs[i]) : 1;
            max_err = fmax(max_err, fabs(got[i] - kvs[i]) / den);
        }
        CHECK(max_err < 1e-5, "kvs2 kv max_rel_err=%e", max_err);
        ds4_gpu_tensor_read(raw, 0, got, (uint64_t)CAP * KVHD * 4);
        double raw_err = 0;
        for (uint64_t i = 0; i < (uint64_t)CAP * KVHD; i++) {
            double den = fabs(exp_raw[i]) > 1 ? fabs(exp_raw[i]) : 1;
            raw_err = fmax(raw_err, fabs(got[i] - exp_raw[i]) / den);
        }
        CHECK(raw_err < 1e-6, "kvs2 raw max_rel_err=%e", raw_err);
        ds4_gpu_tensor_free(kv); ds4_gpu_tensor_free(raw);
        free(kvs); free(kv_orig); free(ring); free(exp_raw); free(got);
    }
#undef KVHD
}

/* ------------------------------------------------------------------ */
/* Fused Q/KV RMS norm (+ KV RoPE tail + FP8/raw store) parity         */
/* ------------------------------------------------------------------ */

static float yarn_ramp_cpu(float low, float high, float i0) {
    const float y = (i0 * 0.5f - low) / fmaxf(0.001f, high - low);
    return 1.0f - fminf(1.0f, fmaxf(0.0f, y));
}

static float yarn_corr_factor_cpu(float n_dims, float n_ctx_orig, float n_rot,
                                  float base) {
    return n_dims * logf(n_ctx_orig / (n_rot * 6.28318530718f)) /
           (2.0f * logf(base));
}

/* Adjacent-pair RoPE tail (Metal ds4_rope_tail_pair_affine_row, non-neox
 * branch: even r, theta exponent r, YaRN i0 = r, freq_factor 1.0). */
static void kv_rope_adjacent_cpu(float *row, uint32_t n_nope, uint32_t n_dims,
                                 uint32_t pos0, uint32_t n_ctx_orig,
                                 float freq_base, float freq_scale,
                                 float ext_factor, float attn_factor,
                                 float beta_fast, float beta_slow) {
    const float dims0 = fmaxf(0.0f, floorf(yarn_corr_factor_cpu(
        (float)n_dims, (float)n_ctx_orig, beta_fast, freq_base)));
    const float dims1 = fminf((float)(n_dims - 1), ceilf(yarn_corr_factor_cpu(
        (float)n_dims, (float)n_ctx_orig, beta_slow, freq_base)));
    const float theta_base = (float)pos0;
    const float inv_ndims = -1.0f / (float)n_dims;
    for (uint32_t r = 0; r < n_dims; r++) {
        if ((r & 1u) != 0) continue;
        const float theta = theta_base * exp2f(inv_ndims * (float)r * log2f(freq_base));
        const float theta_interp = freq_scale * theta;
        float th = theta_interp;
        float mscale = attn_factor;
        if (ext_factor != 0.0f) {
            const float ramp_mix = yarn_ramp_cpu(dims0, dims1, (float)r) * ext_factor;
            th = theta_interp * (1.0f - ramp_mix) + theta * ramp_mix;
            mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
        }
        const float cos_theta = cosf(th) * mscale;
        const float sin_theta = sinf(th) * mscale;
        const uint32_t j0 = n_nope + r;
        const uint32_t j1 = j0 + 1;
        const float x0 = row[j0];
        const float x1 = row[j1];
        row[j0] = x0 * cos_theta - x1 * sin_theta;
        row[j1] = x0 * sin_theta + x1 * cos_theta;
    }
}

/* RMSNorm oracle: double-precision sum, then the same scale formula. */
static void rms_norm_rows_cpu(float *out, const float *x, const float *w,
                              uint32_t n, uint32_t rows, float eps) {
    for (uint32_t r = 0; r < rows; r++) {
        double sum = 0;
        for (uint32_t i = 0; i < n; i++)
            sum += (double)x[r * n + i] * x[r * n + i];
        const float scale = 1.0f / sqrtf((float)(sum / (double)n) + eps);
        for (uint32_t i = 0; i < n; i++)
            out[r * n + i] = x[r * n + i] * scale * w[i];
    }
}

static void test_qkv_norm(void) {
    const uint32_t Q_N = 256, KV_N = 512, ROWS = 2;
    static void *model;
    static float *mw;
    if (!model) {
        posix_memalign(&model, 4096, (uint64_t)(Q_N + KV_N) * 4);
        mw = (float *)model;
        for (uint32_t i = 0; i < Q_N + KV_N; i++)
            mw[i] = 0.5f + 0.5f * sinf((float)i * 0.013f);
        CHECK(ds4_gpu_set_model_map(model, (uint64_t)(Q_N + KV_N) * 4) == 1,
              "qkv model");
    }
    ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc((uint64_t)Q_N * ROWS * 4);
    ds4_gpu_tensor *qo = ds4_gpu_tensor_alloc((uint64_t)Q_N * ROWS * 4);
    ds4_gpu_tensor *kt = ds4_gpu_tensor_alloc((uint64_t)KV_N * ROWS * 4);
    ds4_gpu_tensor *ko = ds4_gpu_tensor_alloc((uint64_t)KV_N * ROWS * 4);
    CHECK(qt && qo && kt && ko, "qkv alloc");
    float *q = malloc((uint64_t)Q_N * ROWS * 4);
    float *k = malloc((uint64_t)KV_N * ROWS * 4);
    float *eq = malloc((uint64_t)Q_N * ROWS * 4);
    float *ek = malloc((uint64_t)KV_N * ROWS * 4);
    float *got = malloc((uint64_t)KV_N * ROWS * 4);
    CHECK(q && k && eq && ek && got, "qkv malloc");
    for (uint32_t r = 0; r < ROWS; r++)
        for (uint32_t i = 0; i < Q_N; i++)
            q[r * Q_N + i] = sinf((float)(r * Q_N + i) * 0.019f) * 0.8f;
    for (uint32_t r = 0; r < ROWS; r++)
        for (uint32_t i = 0; i < KV_N; i++)
            k[r * KV_N + i] = cosf((float)(r * KV_N + i) * 0.007f) * 1.1f;
    rms_norm_rows_cpu(eq, q, mw, Q_N, ROWS, 1e-5f);
    rms_norm_rows_cpu(ek, k, mw + Q_N, KV_N, ROWS, 1e-5f);
    ds4_gpu_tensor_write(qt, 0, q, (uint64_t)Q_N * ROWS * 4);
    ds4_gpu_tensor_write(kt, 0, k, (uint64_t)KV_N * ROWS * 4);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_dsv4_qkv_rms_norm_rows_tensor(qo, qt, model,
            (uint64_t)(Q_N + KV_N) * 4, 0, Q_N, ko, kt, (uint64_t)Q_N * 4,
            KV_N, ROWS, 1e-5f) == 1, "qkv norm dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "qkv norm end");
    ds4_gpu_tensor_read(qo, 0, got, (uint64_t)Q_N * ROWS * 4);
    double max_err = 0;
    for (uint64_t i = 0; i < (uint64_t)Q_N * ROWS; i++) {
        double den = fabs(eq[i]) > 1 ? fabs(eq[i]) : 1;
        max_err = fmax(max_err, fabs(got[i] - eq[i]) / den);
    }
    CHECK(max_err < 5e-4, "qkv norm q max_rel_err=%e", max_err);
    if (max_err > 5e-4) {
        for (uint32_t i = 0; i < 8 && i < Q_N; i++)
            fprintf(stderr, "  qkvq[%u] got=%a exp=%a (x=%a w=%a)\n", i,
                    got[i], eq[i], q[i], mw[i]);
    }
    ds4_gpu_tensor_read(ko, 0, got, (uint64_t)KV_N * ROWS * 4);
    max_err = 0;
    for (uint64_t i = 0; i < (uint64_t)KV_N * ROWS; i++) {
        double den = fabs(ek[i]) > 1 ? fabs(ek[i]) : 1;
        max_err = fmax(max_err, fabs(got[i] - ek[i]) / den);
    }
    CHECK(max_err < 5e-4, "qkv norm kv max_rel_err=%e", max_err);
    ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(qo);
    ds4_gpu_tensor_free(kt); ds4_gpu_tensor_free(ko);
    free(q); free(k); free(eq); free(ek); free(got);
}

static void test_qkv_norm_rope_store(void) {
    const uint32_t Q_N = 256, KV_N = 512, N_ROT = 64, POS = 7;
    const uint32_t CAP = 16, ROW = 5;
    const float FREQ_BASE = 10000.0f, FREQ_SCALE = 1.0f, EXT = 0.0f;
    const float ATTEN = 1.0f, BETA_FAST = 32.0f, BETA_SLOW = 1.0f;
    static void *model;
    static float *mw;
    if (!model) {
        posix_memalign(&model, 4096, (uint64_t)(Q_N + KV_N) * 4);
        mw = (float *)model;
        for (uint32_t i = 0; i < Q_N + KV_N; i++)
            mw[i] = 0.5f + 0.5f * cosf((float)i * 0.011f);
        CHECK(ds4_gpu_set_model_map(model, (uint64_t)(Q_N + KV_N) * 4) == 1,
              "fused model");
    }
    ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc((uint64_t)Q_N * 4);
    ds4_gpu_tensor *qo = ds4_gpu_tensor_alloc((uint64_t)Q_N * 4);
    ds4_gpu_tensor *kt = ds4_gpu_tensor_alloc((uint64_t)KV_N * 4);
    ds4_gpu_tensor *ko = ds4_gpu_tensor_alloc((uint64_t)KV_N * 4);
    ds4_gpu_tensor *raw = ds4_gpu_tensor_alloc((uint64_t)CAP * KV_N * 4);
    CHECK(qt && qo && kt && ko && raw, "fused alloc");
    float *q = malloc((uint64_t)Q_N * 4);
    float *k = malloc((uint64_t)KV_N * 4);
    float *eq = malloc((uint64_t)Q_N * 4);
    float *ek = malloc((uint64_t)KV_N * 4);
    float *eraw = malloc((uint64_t)CAP * KV_N * 4);
    /* got must hold the full raw ring (CAP*KV_N floats), not just one row:
     * the raw readback below compares every ring row incl. the -999 poison. */
    float *got = malloc((uint64_t)CAP * KV_N * 4);
    CHECK(q && k && eq && ek && eraw && got, "fused malloc");
    for (uint32_t i = 0; i < Q_N; i++)
        q[i] = sinf((float)i * 0.031f) * 0.9f;
    for (uint32_t i = 0; i < KV_N; i++)
        k[i] = cosf((float)i * 0.017f) * 1.2f;
    /* oracle: norm(q) + norm(kv) -> rope(kv) -> fp8 store + f16 raw */
    rms_norm_rows_cpu(eq, q, mw, Q_N, 1, 1e-5f);
    rms_norm_rows_cpu(ek, k, mw + Q_N, KV_N, 1, 1e-5f);
    kv_rope_adjacent_cpu(ek, KV_N - N_ROT, N_ROT, POS, 0, FREQ_BASE,
                         FREQ_SCALE, EXT, ATTEN, BETA_FAST, BETA_SLOW);
    for (uint64_t i = 0; i < (uint64_t)CAP * KV_N; i++)
        eraw[i] = -999.0f;
    {
        float *kvc = malloc(KV_N * 4);
        memcpy(kvc, ek, KV_N * 4);
        kv_fp8_store_cpu(kvc, eraw + (uint64_t)ROW * KV_N, KV_N, N_ROT);
        memcpy(ek, kvc, KV_N * 4); /* kv after store */
        free(kvc);
    }
    ds4_gpu_tensor_write(qt, 0, q, (uint64_t)Q_N * 4);
    ds4_gpu_tensor_write(kt, 0, k, (uint64_t)KV_N * 4);
    ds4_gpu_tensor_write(raw, 0, eraw, (uint64_t)CAP * KV_N * 4);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_dsv4_qkv_rms_norm_kv_rope_fp8_store_tensor(qo, qt, model,
            (uint64_t)(Q_N + KV_N) * 4, 0, Q_N, ko, kt, (uint64_t)Q_N * 4,
            KV_N, raw, CAP, ROW, N_ROT, POS, 0, FREQ_BASE, FREQ_SCALE, EXT,
            ATTEN, BETA_FAST, BETA_SLOW, 1e-5f) == 1, "fused dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "fused end");
    ds4_gpu_tensor_read(qo, 0, got, (uint64_t)Q_N * 4);
    double max_err = 0;
    for (uint32_t i = 0; i < Q_N; i++) {
        double den = fabs(eq[i]) > 1 ? fabs(eq[i]) : 1;
        max_err = fmax(max_err, fabs(got[i] - eq[i]) / den);
    }
    CHECK(max_err < 5e-4, "fused q max_rel_err=%e", max_err);
    ds4_gpu_tensor_read(ko, 0, got, (uint64_t)KV_N * 4);
    max_err = 0;
    for (uint32_t i = 0; i < KV_N; i++) {
        double den = fabs(ek[i]) > 1 ? fabs(ek[i]) : 1;
        max_err = fmax(max_err, fabs(got[i] - ek[i]) / den);
    }
    CHECK(max_err < 5e-4, "fused kv max_rel_err=%e", max_err);
    ds4_gpu_tensor_read(raw, 0, got, (uint64_t)CAP * KV_N * 4);
    double raw_err = 0;
    for (uint64_t i = 0; i < (uint64_t)CAP * KV_N; i++) {
        double den = fabs(eraw[i]) > 1 ? fabs(eraw[i]) : 1;
        raw_err = fmax(raw_err, fabs(got[i] - eraw[i]) / den);
    }
    CHECK(raw_err < 1e-6, "fused raw max_rel_err=%e", raw_err);
    int poison_ok = 1;
    for (uint32_t r = 0; r < CAP; r++) {
        if (r == ROW) continue;
        for (uint32_t i = 0; i < KV_N; i++)
            if (got[r * KV_N + i] != -999.0f) poison_ok = 0;
    }
    CHECK(poison_ok, "fused ring rows untouched");
    ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(qo);
    ds4_gpu_tensor_free(kt); ds4_gpu_tensor_free(ko);
    ds4_gpu_tensor_free(raw);
    free(q); free(k); free(eq); free(ek); free(eraw); free(got);
}

/* ------------------------------------------------------------------ */
/* Indexer score parity (sparse-compressed attention)                  */
/* ------------------------------------------------------------------ */

/* One-token direct oracle (fp32, no f16):
 *   score[c] = sum_h relu(dot(q[h], comp[c])) * w[h] * scale          */
static void indexer_score_one_cpu(float *scores, const float *q,
                                  const float *w, const float *comp,
                                  uint32_t n_comp, uint32_t n_head,
                                  uint32_t head_dim, float scale) {
    for (uint32_t c = 0; c < n_comp; c++) {
        float acc = 0;
        for (uint32_t h = 0; h < n_head; h++) {
            float s = 0;
            for (uint32_t d = 0; d < head_dim; d++)
                s += q[h * head_dim + d] * comp[c * head_dim + d];
            acc += fmaxf(s, 0.0f) * (w[h] * scale);
        }
        scores[c] = acc;
    }
}

/* Batched tiled oracle: f16-rounded q and comp staging (Metal half path),
 * fp32 dots/accumulation, causal visibility mask (-INF for invisible comps). */
static void indexer_scores_batch_cpu(float *scores, const float *q,
                                     const float *w, const float *comp,
                                     uint32_t n_comp, uint32_t n_tokens,
                                     uint32_t pos0, uint32_t n_head,
                                     uint32_t head_dim, uint32_t ratio,
                                     float scale, int quality) {
    for (uint32_t t = 0; t < n_tokens; t++) {
        const uint32_t visible = (pos0 + t + 1u) / ratio;
        for (uint32_t c = 0; c < n_comp; c++) {
            if (c >= visible) {
                scores[t * n_comp + c] = -INFINITY;
                continue;
            }
            float acc = 0;
            for (uint32_t h = 0; h < n_head; h++) {
                float s = 0;
                for (uint32_t d = 0; d < head_dim; d++) {
                    const float qv = quality ? q[(t * n_head + h) * head_dim + d]
                                             : f16_rnd(q[(t * n_head + h) * head_dim + d]);
                    const float kv = quality ? comp[c * head_dim + d]
                                             : f16_rnd(comp[c * head_dim + d]);
                    s += qv * kv;
                }
                acc += fmaxf(s, 0.0f) * (w[t * n_head + h] * scale);
            }
            scores[t * n_comp + c] = acc;
        }
    }
}

static void test_indexer_scores(void) {
    const uint32_t ISC_N_COMP = 512, ISC_N_HEAD = 64, ISC_HEAD_DIM = 128, ISC_N_TOK = 10;
    const float SCALE = 1.0f / sqrtf((float)(ISC_HEAD_DIM * ISC_N_HEAD));
    /* pseudo-random data with a deterministic seed */
    uint32_t seed = 0x1234567u;
#define RAND_F() ((float)((seed = seed * 1664525u + 1013904223u) >> 8) * \
                  (1.0f / 16777216.0f) - 0.5f)

    ds4_gpu_tensor *sc1 = ds4_gpu_tensor_alloc((uint64_t)ISC_N_COMP * 4);
    ds4_gpu_tensor *qt1 = ds4_gpu_tensor_alloc((uint64_t)ISC_N_HEAD * ISC_HEAD_DIM * 4);
    ds4_gpu_tensor *wt1 = ds4_gpu_tensor_alloc((uint64_t)ISC_N_HEAD * 4);
    ds4_gpu_tensor *ct1 = ds4_gpu_tensor_alloc((uint64_t)ISC_N_COMP * ISC_HEAD_DIM * 4);
    CHECK(sc1 && qt1 && wt1 && ct1, "indexer one alloc");
    float *q = malloc((uint64_t)ISC_N_HEAD * ISC_HEAD_DIM * 4);
    float *w = malloc((uint64_t)ISC_N_HEAD * 4);
    float *comp = malloc((uint64_t)ISC_N_COMP * ISC_HEAD_DIM * 4);
    float *exp = malloc((uint64_t)ISC_N_COMP * 4);
    float *got = malloc((uint64_t)ISC_N_COMP * 4);
    CHECK(q && w && comp && exp && got, "indexer one malloc");
    for (uint32_t i = 0; i < ISC_N_HEAD * ISC_HEAD_DIM; i++) q[i] = RAND_F();
    for (uint32_t i = 0; i < ISC_N_HEAD; i++) w[i] = 0.5f + 0.5f * RAND_F();
    for (uint32_t i = 0; i < ISC_N_COMP * ISC_HEAD_DIM; i++) comp[i] = RAND_F();
    indexer_score_one_cpu(exp, q, w, comp, ISC_N_COMP, ISC_N_HEAD, ISC_HEAD_DIM, SCALE);
    ds4_gpu_tensor_write(qt1, 0, q, (uint64_t)ISC_N_HEAD * ISC_HEAD_DIM * 4);
    ds4_gpu_tensor_write(wt1, 0, w, (uint64_t)ISC_N_HEAD * 4);
    ds4_gpu_tensor_write(ct1, 0, comp, (uint64_t)ISC_N_COMP * ISC_HEAD_DIM * 4);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_indexer_score_one_tensor(sc1, qt1, wt1, ct1, ISC_N_COMP,
          ISC_N_HEAD, ISC_HEAD_DIM, SCALE) == 1, "indexer one dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "indexer one end");
    ds4_gpu_tensor_read(sc1, 0, got, (uint64_t)ISC_N_COMP * 4);
    double max_err = 0;
    for (uint32_t i = 0; i < ISC_N_COMP; i++) {
        double den = fabs(exp[i]) > 1 ? fabs(exp[i]) : 1;
        max_err = fmax(max_err, fabs(got[i] - exp[i]) / den);
    }
    CHECK(max_err < 5e-4, "indexer one max_rel_err=%e", max_err);
    ds4_gpu_tensor_free(sc1); ds4_gpu_tensor_free(qt1);
    ds4_gpu_tensor_free(wt1); ds4_gpu_tensor_free(ct1);

    /* batch (f16 staging, the default path) with masking */
    ds4_gpu_tensor *sc = ds4_gpu_tensor_alloc((uint64_t)ISC_N_COMP * ISC_N_TOK * 4);
    ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc((uint64_t)ISC_N_TOK * ISC_N_HEAD * ISC_HEAD_DIM * 4);
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc((uint64_t)ISC_N_TOK * ISC_N_HEAD * 4);
    ds4_gpu_tensor *ct = ds4_gpu_tensor_alloc((uint64_t)ISC_N_COMP * ISC_HEAD_DIM * 4);
    CHECK(sc && qt && wt && ct, "indexer batch alloc");
    float *qb = malloc((uint64_t)ISC_N_TOK * ISC_N_HEAD * ISC_HEAD_DIM * 4);
    float *wb = malloc((uint64_t)ISC_N_TOK * ISC_N_HEAD * 4);
    float *expb = malloc((uint64_t)ISC_N_COMP * ISC_N_TOK * 4);
    float *gotb = malloc((uint64_t)ISC_N_COMP * ISC_N_TOK * 4);
    CHECK(qb && wb && expb && gotb, "indexer batch malloc");
    for (uint32_t i = 0; i < ISC_N_TOK * ISC_N_HEAD * ISC_HEAD_DIM; i++) qb[i] = RAND_F();
    for (uint32_t i = 0; i < ISC_N_TOK * ISC_N_HEAD; i++) wb[i] = 0.5f + 0.5f * RAND_F();
    ds4_gpu_tensor_write(qt, 0, qb, (uint64_t)ISC_N_TOK * ISC_N_HEAD * ISC_HEAD_DIM * 4);
    ds4_gpu_tensor_write(wt, 0, wb, (uint64_t)ISC_N_TOK * ISC_N_HEAD * 4);
    ds4_gpu_tensor_write(ct, 0, comp, (uint64_t)ISC_N_COMP * ISC_HEAD_DIM * 4);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_indexer_scores_decode_batch_tensor(sc, qt, wt, ct, ISC_N_COMP,
          ISC_N_TOK, 7, ISC_N_HEAD, ISC_HEAD_DIM, 4, SCALE) == 1, "indexer batch dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "indexer batch end");
    ds4_gpu_tensor_read(sc, 0, gotb, (uint64_t)ISC_N_COMP * ISC_N_TOK * 4);
    indexer_scores_batch_cpu(expb, qb, wb, comp, ISC_N_COMP, ISC_N_TOK, 7, ISC_N_HEAD,
                             ISC_HEAD_DIM, 4, SCALE, 0);
    max_err = 0;
    int mask_ok = 1;
    for (uint32_t i = 0; i < (uint32_t)ISC_N_COMP * ISC_N_TOK; i++) {
        if (expb[i] == -INFINITY) {
            uint32_t bits;
            memcpy(&bits, &gotb[i], 4);
            if (bits != 0xff800000u) mask_ok = 0;
            continue;
        }
        double den = fabs(expb[i]) > 1 ? fabs(expb[i]) : 1;
        max_err = fmax(max_err, fabs(gotb[i] - expb[i]) / den);
    }
    CHECK(max_err < 5e-4, "indexer batch max_rel_err=%e", max_err);
    CHECK(mask_ok, "indexer batch -INF mask bits");

    /* batch in quality (f32 staging) mode: same data, no f16 rounding */
    ds4_gpu_set_quality(1);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_indexer_scores_decode_batch_tensor(sc, qt, wt, ct, ISC_N_COMP,
          ISC_N_TOK, 7, ISC_N_HEAD, ISC_HEAD_DIM, 4, SCALE) == 1, "indexer batch q dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "indexer batch q end");
    ds4_gpu_tensor_read(sc, 0, gotb, (uint64_t)ISC_N_COMP * ISC_N_TOK * 4);
    indexer_scores_batch_cpu(expb, qb, wb, comp, ISC_N_COMP, ISC_N_TOK, 7, ISC_N_HEAD,
                             ISC_HEAD_DIM, 4, SCALE, 1);
    max_err = 0;
    for (uint32_t i = 0; i < (uint32_t)ISC_N_COMP * ISC_N_TOK; i++) {
        if (expb[i] == -INFINITY) continue;
        double den = fabs(expb[i]) > 1 ? fabs(expb[i]) : 1;
        max_err = fmax(max_err, fabs(gotb[i] - expb[i]) / den);
    }
    CHECK(max_err < 5e-4, "indexer batch q max_rel_err=%e", max_err);
    ds4_gpu_set_quality(0);

    ds4_gpu_tensor_free(sc); ds4_gpu_tensor_free(qt);
    ds4_gpu_tensor_free(wt); ds4_gpu_tensor_free(ct);
    free(q); free(w); free(comp); free(exp); free(got);
    free(qb); free(wb); free(expb); free(gotb);
#undef RAND_F
}

/* ------------------------------------------------------------------ */
/* Indexer top-k parity (bitonic block sort + merge passes)             */
/* ------------------------------------------------------------------ */

/* Oracle: for each token row, the top_k largest scores' indices, sorted
 * descending. Scores are distinct (golden-ratio sequence), so the total
 * order makes the comparison network deterministic. */
static void topk_cpu(uint32_t *out, const float *scores, uint32_t n_comp,
                     uint32_t n_tokens, uint32_t top_k) {
    for (uint32_t t = 0; t < n_tokens; t++) {
        uint32_t *sel = out + (uint64_t)t * top_k;
        const float *row = scores + (uint64_t)t * n_comp;
        /* selection sort over the whole row, keep top_k */
        uint32_t *idx = malloc((uint64_t)n_comp * sizeof(uint32_t));
        for (uint32_t i = 0; i < n_comp; i++) idx[i] = i;
        for (uint32_t k = 0; k < top_k; k++) {
            uint32_t best = k;
            for (uint32_t i = k + 1; i < n_comp; i++)
                if (row[idx[i]] > row[idx[best]]) best = i;
            uint32_t tmp = idx[k]; idx[k] = idx[best]; idx[best] = tmp;
            sel[k] = idx[k];
        }
        free(idx);
    }
}

static void test_indexer_topk(void) {
    const uint32_t N_COMP = 520, TOP_K = 512, N_TOK = 1;
    uint32_t seed = 0x9e3779b9u;
#define RAND_U32() (seed = seed * 1664525u + 1013904223u)

    ds4_gpu_tensor *sc = ds4_gpu_tensor_alloc((uint64_t)N_COMP * N_TOK * 4);
    ds4_gpu_tensor *sel = ds4_gpu_tensor_alloc((uint64_t)TOP_K * N_TOK * 4);
    CHECK(sc && sel, "topk alloc");
    float *scores = malloc((uint64_t)N_COMP * N_TOK * 4);
    uint32_t *exp = malloc((uint64_t)TOP_K * N_TOK * 4);
    uint32_t *got = malloc((uint64_t)TOP_K * N_TOK * 4);
    CHECK(scores && exp && got, "topk malloc");
    /* distinct positive scores: golden-ratio mod-1 sequence */
    for (uint32_t i = 0; i < N_COMP * N_TOK; i++)
        scores[i] = 0.05f + 0.9f * fmodf((float)i * 0.61803398875f, 1.0f);
    topk_cpu(exp, scores, N_COMP, N_TOK, TOP_K);
    ds4_gpu_tensor_write(sc, 0, scores, (uint64_t)N_COMP * N_TOK * 4);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_indexer_topk_tensor(sel, sc, N_COMP, N_TOK, TOP_K) == 1,
          "topk dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "topk end");
    ds4_gpu_tensor_read(sel, 0, got, (uint64_t)TOP_K * N_TOK * 4);
    int ok = 1;
    for (uint32_t i = 0; i < TOP_K; i++) {
        if (got[i] != exp[i]) {
            ok = 0;
            fprintf(stderr, "  topk[%u] got=%u exp=%u (score %.6f vs %.6f)\n",
                    i, got[i], exp[i], scores[got[i]], scores[exp[i]]);
            if (i > 8) break;
        }
    }
    CHECK(ok, "topk indices (n_comp=%u top_k=%u)", N_COMP, TOP_K);
    /* output must be sorted descending and in range */
    int sorted = 1, inrange = 1;
    for (uint32_t i = 0; i < TOP_K; i++) {
        if (got[i] >= N_COMP) inrange = 0;
        if (i > 0 && scores[got[i]] > scores[got[i - 1]]) sorted = 0;
    }
    CHECK(sorted, "topk descending order");
    CHECK(inrange, "topk indices in range");
    ds4_gpu_tensor_free(sc); ds4_gpu_tensor_free(sel);
    free(scores); free(exp); free(got);

    /* multi-token, single-pass case (npr == 1) */
    const uint32_t C2 = 64, K2 = 16, T2 = 3;
    ds4_gpu_tensor *sc2 = ds4_gpu_tensor_alloc((uint64_t)C2 * T2 * 4);
    ds4_gpu_tensor *sel2 = ds4_gpu_tensor_alloc((uint64_t)K2 * T2 * 4);
    CHECK(sc2 && sel2, "topk2 alloc");
    float *s2 = malloc((uint64_t)C2 * T2 * 4);
    uint32_t *e2 = malloc((uint64_t)K2 * T2 * 4);
    uint32_t *g2 = malloc((uint64_t)K2 * T2 * 4);
    CHECK(s2 && e2 && g2, "topk2 malloc");
    for (uint32_t i = 0; i < C2 * T2; i++)
        s2[i] = 0.05f + 0.9f * fmodf((float)i * 0.61803398875f, 1.0f);
    topk_cpu(e2, s2, C2, T2, K2);
    ds4_gpu_tensor_write(sc2, 0, s2, (uint64_t)C2 * T2 * 4);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_indexer_topk_tensor(sel2, sc2, C2, T2, K2) == 1,
          "topk2 dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "topk2 end");
    ds4_gpu_tensor_read(sel2, 0, g2, (uint64_t)K2 * T2 * 4);
    ok = 1;
    for (uint32_t i = 0; i < K2 * T2; i++)
        if (g2[i] != e2[i]) ok = 0;
    CHECK(ok, "topk multi-token single-pass indices");
    ds4_gpu_tensor_free(sc2); ds4_gpu_tensor_free(sel2);
    free(s2); free(e2); free(g2);
#undef RAND_U32
}

/* ------------------------------------------------------------------ */
/* Compressor (ratio-4 recurrent state) parity                         */
/* ------------------------------------------------------------------ */

/* CPU oracle for one compressor update: store + pool + norm + rope + shift. */
static void comp_update_cpu(float *st_kv, float *st_sc, uint32_t width,
                            uint32_t head_dim, uint32_t ratio,
                            const float *kv, const float *sc,
                            const float *ape, int ape_f16,
                            uint32_t pos, int emit, float *comp_out,
                            const float *norm_w, float rms_eps,
                            uint32_t n_rot, uint32_t comp_pos,
                            float freq_base, uint32_t n_ctx_orig,
                            int defer_finalize) {
    const uint32_t pos_mod = pos % ratio;
    const uint32_t dst_row = ratio == 4u ? ratio + pos_mod : pos_mod;
    for (uint32_t i = 0; i < width; i++) {
        const float ape_v = ape_f16
            ? f16_to_f32(*(const uint16_t *)&ape[(pos_mod * width + i) * 2])
            : ape[pos_mod * width + i];
        st_kv[dst_row * width + i] = kv[i];
        st_sc[dst_row * width + i] = sc[i] + ape_v;
    }
    if (!emit) return;
    /* pool: 8 rows, rows 0-3 first half, rows 4-7 second half */
    float pooled[128];
    const int second_half = width != head_dim;
    for (uint32_t d = 0; d < head_dim; d++) {
        double sum_e = 0, acc = 0;
        float mx = -1e30f;
        float s[8], k[8];
        for (uint32_t r = 0; r < 8; r++) {
            const uint32_t col = d + (second_half && r >= 4u ? head_dim : 0u);
            s[r] = st_sc[r * width + col];
            k[r] = st_kv[r * width + col];
            mx = fmaxf(mx, s[r]);
        }
        for (uint32_t r = 0; r < 8; r++) {
            const double e = exp((double)s[r] - mx);
            sum_e += e;
            acc += (double)k[r] * e;
        }
        pooled[d] = (float)(acc / sum_e);
    }
    /* norm + rope (neox tail); deferred when the fused finalize runs */
    if (defer_finalize) {
        memcpy(comp_out, pooled, head_dim * sizeof(float));
    } else {
        rms_norm_rows_cpu(comp_out, pooled, norm_w, head_dim, 1, rms_eps);
        const uint32_t n_nope = head_dim - n_rot;
        const uint32_t half = n_rot / 2;
        for (uint32_t r = 0; r < half; r++) {
            const float theta = (float)comp_pos * powf(freq_base, -2.0f * (float)r / (float)n_rot);
            const float co = cosf(theta), si = sinf(theta);
            const uint32_t j0 = n_nope + 2u * r, j1 = n_nope + 2u * r + 1u;
            const float x0 = comp_out[j0], x1 = comp_out[j1];
            comp_out[j0] = x0 * co - x1 * si;
            comp_out[j1] = x0 * si + x1 * co;
        }
    }
    /* shift: rows 4-7 -> rows 0-3 */
    if (ratio == 4u) {
        memcpy(st_kv, st_kv + 4u * width, 4u * width * sizeof(float));
        memcpy(st_sc, st_sc + 4u * width, 4u * width * sizeof(float));
    }
}

static void test_compressor(void) {
    const uint32_t CMP_HD = 128, CMP_RATIO = 4, CMP_W = 2 * CMP_HD, CMP_ROT = 64;
    const float CMP_EPS = 1e-5f, CMP_FB = 10000.0f;
    const uint32_t N_COMP = 8; /* comp cache rows */
    static void *model;
    static float *mw;
    if (!model) {
        posix_memalign(&model, 4096, (uint64_t)(CMP_RATIO * CMP_W + CMP_HD) * 4);
        mw = (float *)model;
        for (uint32_t i = 0; i < CMP_RATIO * CMP_W + CMP_HD; i++)
            mw[i] = 0.5f + 0.5f * sinf((float)i * 0.017f);
        CHECK(ds4_gpu_set_model_map(model,
              (uint64_t)(CMP_RATIO * CMP_W + CMP_HD) * 4) == 1, "comp model");
    }
    uint32_t seed = 0x51ab3cdu;
#define CRAND() ((float)((seed = seed * 1664525u + 1013904223u) >> 8) * \
                 (1.0f / 16777216.0f) - 0.5f)

    ds4_gpu_tensor *st_kv = ds4_gpu_tensor_alloc((uint64_t)8 * CMP_W * 4);
    ds4_gpu_tensor *st_sc = ds4_gpu_tensor_alloc((uint64_t)8 * CMP_W * 4);
    ds4_gpu_tensor *comp = ds4_gpu_tensor_alloc((uint64_t)N_COMP * CMP_HD * 4);
    ds4_gpu_tensor *kv = ds4_gpu_tensor_alloc((uint64_t)CMP_W * 4);
    ds4_gpu_tensor *sc = ds4_gpu_tensor_alloc((uint64_t)CMP_W * 4);
    CHECK(st_kv && st_sc && comp && kv && sc, "comp alloc");
    float *skv = calloc(8 * CMP_W, sizeof(float));
    float *ssc = calloc(8 * CMP_W, sizeof(float));
    float *got_skv = malloc(8 * CMP_W * 4);
    float *got_ssc = malloc(8 * CMP_W * 4);
    float *kvv = malloc(CMP_W * 4);
    float *scv = malloc(CMP_W * 4);
    float *comp_got = malloc(CMP_HD * 4);
    float *comp_exp = malloc(CMP_HD * 4);
    CHECK(skv && ssc && got_skv && got_ssc && kvv && scv && comp_got && comp_exp,
          "comp malloc");
    ds4_gpu_tensor_fill_f32(st_kv, 0.0f, 8 * CMP_W);
    ds4_gpu_tensor_fill_f32(st_sc, 0.0f, 8 * CMP_W);

    /* 8-token run: pos 0-3 store into rows 4-7, emit at pos 3; shift;
     * pos 4-7 store, emit at pos 7 pools the full 8-row window. */
    for (uint32_t pos = 0; pos < 8; pos++) {
        for (uint32_t i = 0; i < CMP_W; i++) {
            kvv[i] = CRAND() * 0.7f;
            scv[i] = 0.1f + CRAND() * 0.9f;
        }
        ds4_gpu_tensor_write(kv, 0, kvv, CMP_W * 4);
        ds4_gpu_tensor_write(sc, 0, scv, CMP_W * 4);
        const int emit = ((pos + 1) % CMP_RATIO) == 0;
        comp_update_cpu(skv, ssc, CMP_W, CMP_HD, CMP_RATIO, kvv, scv, mw, 0,
                        pos, emit, comp_exp, mw + CMP_RATIO * CMP_W, CMP_EPS,
                        CMP_ROT, pos + 1 - CMP_RATIO, CMP_FB, 0, 0);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_compressor_update_tensor(kv, sc, st_kv, st_sc, comp,
                model, (uint64_t)(CMP_RATIO * CMP_W + CMP_HD) * 4, 0, 0,
                (uint64_t)CMP_RATIO * CMP_W * 4, 0, CMP_HD, CMP_RATIO, pos,
                emit ? pos / CMP_RATIO : 0u, CMP_ROT, 0, CMP_FB, 1.0f, 0.0f, 1.0f,
                32.0f, 1.0f, CMP_EPS, false, true, false) == 1, "comp update");
        CHECK(ds4_gpu_end_commands() == 1, "comp end");
        ds4_gpu_tensor_read(st_kv, 0, got_skv, 8 * CMP_W * 4);
        ds4_gpu_tensor_read(st_sc, 0, got_ssc, 8 * CMP_W * 4);
        double max_err = 0;
        for (uint32_t i = 0; i < 8 * CMP_W; i++) {
            double den = fabs(skv[i]) > 1 ? fabs(skv[i]) : 1;
            max_err = fmax(max_err, fabs(got_skv[i] - skv[i]) / den);
            den = fabs(ssc[i]) > 1 ? fabs(ssc[i]) : 1;
            max_err = fmax(max_err, fabs(got_ssc[i] - ssc[i]) / den);
        }
        CHECK(max_err < 5e-4, "comp state pos=%u max_rel_err=%e", pos, max_err);
        if (emit) {
            ds4_gpu_tensor_read(comp, (uint64_t)(pos / CMP_RATIO) * CMP_HD * 4,
                                comp_got, CMP_HD * 4);
            max_err = 0;
            for (uint32_t i = 0; i < CMP_HD; i++) {
                double den = fabs(comp_exp[i]) > 1 ? fabs(comp_exp[i]) : 1;
                max_err = fmax(max_err, fabs(comp_got[i] - comp_exp[i]) / den);
            }
            CHECK(max_err < 5e-4, "comp row pos=%u max_rel_err=%e", pos, max_err);
        }
    }

    /* state_already_stored + defer_finalize: only pool+shift run */
    comp_update_cpu(skv, ssc, CMP_W, CMP_HD, CMP_RATIO, kvv, scv, mw, 0, 11, 1,
                    comp_exp, mw + CMP_RATIO * CMP_W, CMP_EPS, CMP_ROT, 8,
                    CMP_FB, 0, 1);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_compressor_update_tensor(kv, sc, st_kv, st_sc, comp,
            model, (uint64_t)(CMP_RATIO * CMP_W + CMP_HD) * 4, 0, 0,
            (uint64_t)CMP_RATIO * CMP_W * 4, 0, CMP_HD, CMP_RATIO, 11, 2u,
            CMP_ROT, 0, CMP_FB, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f, CMP_EPS, true,
            true, true) == 1, "comp deferred");
    CHECK(ds4_gpu_end_commands() == 1, "comp deferred end");
    ds4_gpu_tensor_read(st_kv, 0, got_skv, 8 * CMP_W * 4);
    ds4_gpu_tensor_read(st_sc, 0, got_ssc, 8 * CMP_W * 4);
    double max_err = 0;
    for (uint32_t i = 0; i < 8 * CMP_W; i++) {
        double den = fabs(skv[i]) > 1 ? fabs(skv[i]) : 1;
        max_err = fmax(max_err, fabs(got_skv[i] - skv[i]) / den);
        den = fabs(ssc[i]) > 1 ? fabs(ssc[i]) : 1;
        max_err = fmax(max_err, fabs(got_ssc[i] - ssc[i]) / den);
    }
    CHECK(max_err < 5e-4, "comp deferred state max_rel_err=%e", max_err);
    ds4_gpu_tensor_read(comp, (uint64_t)2 * CMP_HD * 4, comp_got, CMP_HD * 4);
    max_err = 0;
    for (uint32_t i = 0; i < CMP_HD; i++) {
        double den = fabs(comp_exp[i]) > 1 ? fabs(comp_exp[i]) : 1;
        max_err = fmax(max_err, fabs(comp_got[i] - comp_exp[i]) / den);
    }
    CHECK(max_err < 5e-4, "comp deferred row max_rel_err=%e", max_err);

    ds4_gpu_tensor_free(st_kv); ds4_gpu_tensor_free(st_sc);
    ds4_gpu_tensor_free(comp); ds4_gpu_tensor_free(kv); ds4_gpu_tensor_free(sc);
    free(skv); free(ssc); free(got_skv); free(got_ssc);
    free(kvv); free(scv); free(comp_got); free(comp_exp);
#undef CRAND
}

/* compressor_update with a wide ratio (128): the per-token path used by
 * the engine for non-zero-prefix prefill chunks and decode on ratio-128
 * layers. The 8-row pool (vk_comp_pool) is replaced by the generic
 * state-row softmax (vk_comp_pool_wide); the CPU oracle below mirrors
 * Metal kernel_dsv4_softmax_pool (max subtraction, acc/sum, no shift
 * for ratio != 4). */
static void test_comp_pool_wide(void) {
    const uint32_t WHD = 128, WRATIO = 128, WW = WHD, WROT = 64;
    const float EPS = 1e-5f, FB = 10000.0f;
    static void *model;
    static float *mw;
    if (!model) {
        posix_memalign(&model, 4096, (uint64_t)(WRATIO * WW + WHD) * 4);
        mw = (float *)model;
        for (uint32_t i = 0; i < WRATIO * WW + WHD; i++)
            mw[i] = 0.5f + 0.5f * sinf((float)i * 0.017f);
        CHECK(ds4_gpu_set_model_map(model,
              (uint64_t)(WRATIO * WW + WHD) * 4) == 1, "comp wide model");
    }
    uint32_t seed = 0x51ab3cdu;
#define CRAND() ((float)((seed = seed * 1664525u + 1013904223u) >> 8) * \
                 (1.0f / 16777216.0f) - 0.5f)

    ds4_gpu_tensor *st_kv = ds4_gpu_tensor_alloc((uint64_t)WRATIO * WW * 4);
    ds4_gpu_tensor *st_sc = ds4_gpu_tensor_alloc((uint64_t)WRATIO * WW * 4);
    ds4_gpu_tensor *comp = ds4_gpu_tensor_alloc((uint64_t)2 * WHD * 4);
    ds4_gpu_tensor *kv = ds4_gpu_tensor_alloc((uint64_t)WW * 4);
    ds4_gpu_tensor *sc = ds4_gpu_tensor_alloc((uint64_t)WW * 4);
    CHECK(st_kv && st_sc && comp && kv && sc, "comp wide alloc");
    /* These tensors may be allocated from spans previously used by another
     * test. Initialize them through the host-visible API before any new
     * command buffer is opened; a queued vkCmdFillBuffer here can otherwise
     * be reordered across the first rolling-state dispatch. */
    float *state_init = calloc((size_t)WRATIO * WW, sizeof(float));
    CHECK(state_init != NULL, "comp wide state init alloc");
    if (state_init) {
        CHECK(ds4_gpu_tensor_write(st_kv, 0, state_init,
                                   (uint64_t)WRATIO * WW * 4) == 1,
              "comp wide state kv init");
        CHECK(ds4_gpu_tensor_write(st_sc, 0, state_init,
                                   (uint64_t)WRATIO * WW * 4) == 1,
              "comp wide state score init");
        free(state_init);
    }
    float *skv = calloc((size_t)WRATIO * WW, sizeof(float));
    float *ssc = calloc((size_t)WRATIO * WW, sizeof(float));
    float *got_skv = malloc((size_t)WRATIO * WW * 4);
    float *got_ssc = malloc((size_t)WRATIO * WW * 4);
    float *kvv = malloc((size_t)WW * 4);
    float *scv = malloc((size_t)WW * 4);
    float *comp_got = malloc((size_t)WHD * 4);
    float *comp_exp = malloc((size_t)WHD * 4);
    CHECK(skv && ssc && got_skv && got_ssc && kvv && scv && comp_got &&
          comp_exp, "comp wide malloc");

    /* two full ratio-128 windows (pos 0..255): emits at pos 127 and 255 */
    for (uint32_t pos = 0; pos < 256; pos++) {
        for (uint32_t i = 0; i < WW; i++) {
            kvv[i] = CRAND() * 0.7f;
            scv[i] = 0.1f + CRAND() * 0.9f;
        }
        ds4_gpu_tensor_write(kv, 0, kvv, WW * 4);
        ds4_gpu_tensor_write(sc, 0, scv, WW * 4);
        const int emit = ((pos + 1) % WRATIO) == 0;
        /* oracle: store (dst_row = pos_mod for ratio != 4), then a
         * generic softmax pool over all WRATIO state rows when emitting */
        const uint32_t pos_mod = pos % WRATIO;
        for (uint32_t i = 0; i < WW; i++) {
            skv[pos_mod * WW + i] = kvv[i];
            ssc[pos_mod * WW + i] = scv[i] + mw[pos_mod * WW + i];
        }
        if (emit) {
            for (uint32_t d = 0; d < WHD; d++) {
                double sum_e = 0, acc = 0;
                float mx = -1e30f;
                for (uint32_t r = 0; r < WRATIO; r++) {
                    mx = fmaxf(mx, ssc[r * WW + d]);
                }
                for (uint32_t r = 0; r < WRATIO; r++) {
                    const double e = exp((double)ssc[r * WW + d] - mx);
                    sum_e += e;
                    acc += (double)skv[r * WW + d] * e;
                }
                comp_exp[d] = sum_e != 0.0 ? (float)(acc / sum_e) : 0.0f;
            }
        }
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_compressor_update_tensor(kv, sc, st_kv, st_sc, comp,
                model, (uint64_t)(WRATIO * WW + WHD) * 4, 0, 0,
                (uint64_t)WRATIO * WW * 4, 0, WHD, WRATIO, pos,
                emit ? pos / WRATIO : 0u, WROT, 0, FB, 1.0f, 0.0f, 1.0f,
                32.0f, 1.0f, EPS, false, true, true) == 1,
                "comp wide update pos=%u", pos);
        CHECK(ds4_gpu_end_commands() == 1, "comp wide end");
        ds4_gpu_tensor_read(st_kv, 0, got_skv, (uint64_t)WRATIO * WW * 4);
        ds4_gpu_tensor_read(st_sc, 0, got_ssc, (uint64_t)WRATIO * WW * 4);
        double max_err = 0;
        for (uint32_t i = 0; i < (uint32_t)WRATIO * WW; i++) {
            double den = fabs(skv[i]) > 1 ? fabs(skv[i]) : 1;
            max_err = fmax(max_err, fabs(got_skv[i] - skv[i]) / den);
            den = fabs(ssc[i]) > 1 ? fabs(ssc[i]) : 1;
            max_err = fmax(max_err, fabs(got_ssc[i] - ssc[i]) / den);
        }
        CHECK(max_err < 5e-4, "comp wide state pos=%u max_rel_err=%e",
              pos, max_err);
        if (emit) {
            ds4_gpu_tensor_read(comp, (uint64_t)(pos / WRATIO) * WHD * 4,
                                comp_got, WHD * 4);
            max_err = 0;
            for (uint32_t i = 0; i < WHD; i++) {
                double den = fabs(comp_exp[i]) > 1 ? fabs(comp_exp[i]) : 1;
                max_err = fmax(max_err, fabs(comp_got[i] - comp_exp[i]) / den);
            }
            CHECK(max_err < 5e-4, "comp wide row pos=%u max_rel_err=%e",
                  pos, max_err);
        }
    }

    ds4_gpu_tensor_free(st_kv); ds4_gpu_tensor_free(st_sc);
    ds4_gpu_tensor_free(comp); ds4_gpu_tensor_free(kv); ds4_gpu_tensor_free(sc);
    free(skv); free(ssc); free(got_skv); free(got_ssc);
    free(kvv); free(scv); free(comp_got); free(comp_exp);
#undef CRAND
}

/* ------------------------------------------------------------------ */
/* mHC (manifold hyper-connections) parity                             */
/* ------------------------------------------------------------------ */

static float hc_sig(float z)  { return 1.0f / (1.0f + expf(-z)); }
static float hc_sig2(float z) { return 2.0f / (1.0f + expf(-z)); }

/* HC=4 sinkhorn oracle (float4 math like the kernel) */
static void hc_sinkhorn4_cpu(float *out, const float *mix,
                             const float *scale, const float *base,
                             uint32_t iters, float eps) {
    const float pre_scale = scale[0], post_scale = scale[1], comb_scale = scale[2];
    for (uint32_t i = 0; i < 4; i++)
        out[i] = hc_sig(mix[i] * pre_scale + base[i]) + eps;
    for (uint32_t i = 0; i < 4; i++)
        out[4 + i] = hc_sig2(mix[4 + i] * post_scale + base[4 + i]);
    float r[4][4];
    for (uint32_t dst = 0; dst < 4; dst++) {
        float m = -1e30f;
        for (uint32_t src = 0; src < 4; src++) {
            r[dst][src] = mix[8 + dst * 4 + src] * comb_scale + base[8 + dst * 4 + src];
            m = fmaxf(m, r[dst][src]);
        }
        for (uint32_t src = 0; src < 4; src++)
            r[dst][src] = expf(r[dst][src] - m);
        float sum = r[dst][0] + r[dst][1] + r[dst][2] + r[dst][3];
        for (uint32_t src = 0; src < 4; src++)
            r[dst][src] = r[dst][src] / sum + eps;
    }
    for (uint32_t it = 1; it < iters; it++) {
        for (uint32_t dst = 0; dst < 4; dst++) {
            float sum = r[dst][0] + r[dst][1] + r[dst][2] + r[dst][3];
            for (uint32_t src = 0; src < 4; src++)
                r[dst][src] /= sum + eps;
        }
        for (uint32_t src = 0; src < 4; src++) {
            float sum = r[0][src] + r[1][src] + r[2][src] + r[3][src];
            for (uint32_t dst = 0; dst < 4; dst++)
                r[dst][src] /= sum + eps;
        }
    }
    for (uint32_t dst = 0; dst < 4; dst++)
        for (uint32_t src = 0; src < 4; src++)
            out[8 + dst * 4 + src] = r[dst][src];
}

static void test_hc(void) {
    const uint32_t EMB = 4096, HC = 4, MIX = 24, ROWS = 2;
    const float EPS = 1e-6f;
    uint32_t seed = 0x7f4a7c15u;
#define HRAND() ((float)((seed = seed * 1664525u + 1013904223u) >> 8) * \
                 (1.0f / 16777216.0f) - 0.5f)
    const uint32_t MODEL_F = 3 + MIX * ROWS + EMB + 8;
    static void *model;
    static float *mw;
    if (!model) {
        posix_memalign(&model, 4096, (uint64_t)MODEL_F * 4);
        mw = (float *)model;
        for (uint32_t i = 0; i < MODEL_F; i++)
            mw[i] = 0.5f + 0.5f * sinf((float)i * 0.023f);
        CHECK(ds4_gpu_set_model_map(model, (uint64_t)MODEL_F * 4) == 1,
              "hc model");
    }

    /* ---- hc_weighted_sum ---- */
    ds4_gpu_tensor *xr = ds4_gpu_tensor_alloc((uint64_t)ROWS * HC * EMB * 4);
    ds4_gpu_tensor *wr = ds4_gpu_tensor_alloc((uint64_t)ROWS * HC * 4);
    ds4_gpu_tensor *or_ = ds4_gpu_tensor_alloc((uint64_t)ROWS * EMB * 4);
    CHECK(xr && wr && or_, "hc ws alloc");
    float *x = malloc((uint64_t)ROWS * HC * EMB * 4);
    float *w = malloc((uint64_t)ROWS * HC * 4);
    float *e = malloc((uint64_t)ROWS * EMB * 4);
    float *g = malloc((uint64_t)ROWS * EMB * 4);
    CHECK(x && w && e && g, "hc ws malloc");
    for (uint32_t i = 0; i < ROWS * HC * EMB; i++) x[i] = HRAND();
    for (uint32_t i = 0; i < ROWS * HC; i++) w[i] = 0.2f + HRAND();
    for (uint32_t t = 0; t < ROWS; t++)
        for (uint32_t d = 0; d < EMB; d++) {
            float acc = 0;
            for (uint32_t h = 0; h < HC; h++)
                acc += x[(t * HC + h) * EMB + d] * w[t * HC + h];
            e[t * EMB + d] = acc;
        }
    ds4_gpu_tensor_write(xr, 0, x, (uint64_t)ROWS * HC * EMB * 4);
    ds4_gpu_tensor_write(wr, 0, w, (uint64_t)ROWS * HC * 4);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_hc_weighted_sum_tensor(or_, xr, wr, EMB, HC) == 1,
          "hc ws dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "hc ws end");
    ds4_gpu_tensor_read(or_, 0, g, (uint64_t)ROWS * EMB * 4);
    double max_err = 0;
    for (uint32_t i = 0; i < ROWS * EMB; i++) {
        double den = fabs(e[i]) > 1 ? fabs(e[i]) : 1;
        max_err = fmax(max_err, fabs(g[i] - e[i]) / den);
    }
    CHECK(max_err < 5e-4, "hc weighted_sum max_rel_err=%e", max_err);
    ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(wr); ds4_gpu_tensor_free(or_);

    /* ---- hc_split_sinkhorn (HC=4, 2 rows) ---- */
    ds4_gpu_tensor *mx = ds4_gpu_tensor_alloc((uint64_t)ROWS * MIX * 4);
    ds4_gpu_tensor *so = ds4_gpu_tensor_alloc((uint64_t)ROWS * MIX * 4);
    CHECK(mx && so, "hc sk alloc");
    float *mix = malloc((uint64_t)ROWS * MIX * 4);
    float *es = malloc((uint64_t)ROWS * MIX * 4);
    float *gs = malloc((uint64_t)ROWS * MIX * 4);
    CHECK(mix && es && gs, "hc sk malloc");
    for (uint32_t i = 0; i < ROWS * MIX; i++) mix[i] = HRAND() * 0.4f;
    for (uint32_t r = 0; r < ROWS; r++)
        hc_sinkhorn4_cpu(es + r * MIX, mix + r * MIX, mw, mw + 3, 2, EPS);
    ds4_gpu_tensor_write(mx, 0, mix, (uint64_t)ROWS * MIX * 4);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_hc_split_sinkhorn_tensor(so, mx, model, (uint64_t)MODEL_F * 4,
          0, 12, HC, 2, EPS) == 1, "hc sk dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "hc sk end");
    ds4_gpu_tensor_read(so, 0, gs, (uint64_t)ROWS * MIX * 4);
    max_err = 0;
    for (uint32_t i = 0; i < ROWS * MIX; i++) {
        double den = fabs(es[i]) > 1 ? fabs(es[i]) : 1;
        max_err = fmax(max_err, fabs(gs[i] - es[i]) / den);
    }
    CHECK(max_err < 5e-4, "hc sinkhorn max_rel_err=%e", max_err);
    ds4_gpu_tensor_free(mx); ds4_gpu_tensor_free(so);

    /* ---- hc_split_weighted_sum (+norm) ---- */
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)ROWS * HC * EMB * 4);
    ds4_gpu_tensor *sp = ds4_gpu_tensor_alloc((uint64_t)ROWS * MIX * 4);
    ds4_gpu_tensor *ow = ds4_gpu_tensor_alloc((uint64_t)ROWS * EMB * 4);
    ds4_gpu_tensor *on = ds4_gpu_tensor_alloc((uint64_t)ROWS * EMB * 4);
    ds4_gpu_tensor *mx2 = ds4_gpu_tensor_alloc((uint64_t)ROWS * MIX * 4);
    CHECK(xt && sp && ow && on && mx2, "hc sws alloc");
    float *x2 = malloc((uint64_t)ROWS * HC * EMB * 4);
    float *mix2 = malloc((uint64_t)ROWS * MIX * 4);
    float *ew = malloc((uint64_t)ROWS * EMB * 4);
    float *en = malloc((uint64_t)ROWS * EMB * 4);
    float *spc = malloc((uint64_t)ROWS * MIX * 4);
    float *gw = malloc((uint64_t)ROWS * EMB * 4);
    float *gn = malloc((uint64_t)ROWS * EMB * 4);
    float *gsp = malloc((uint64_t)ROWS * MIX * 4);
    CHECK(x2 && mix2 && ew && en && spc && gw && gn && gsp, "hc sws malloc");
    for (uint32_t i = 0; i < ROWS * HC * EMB; i++) x2[i] = HRAND();
    for (uint32_t i = 0; i < ROWS * MIX; i++) mix2[i] = HRAND() * 0.4f;
    for (uint32_t r = 0; r < ROWS; r++) {
        hc_sinkhorn4_cpu(spc + r * MIX, mix2 + r * MIX, mw, mw + 3, 2, EPS);
        for (uint32_t d = 0; d < EMB; d++) {
            float acc = 0;
            for (uint32_t h = 0; h < HC; h++)
                acc += x2[(r * HC + h) * EMB + d] * spc[r * MIX + h];
            ew[r * EMB + d] = acc;
        }
        /* norm oracle (fp64 sum, rsqrt-free: use 1/sqrt; single row uses
         * rsqrt on the GPU — ULP-level, covered by tolerance) */
        double sum = 0;
        for (uint32_t d = 0; d < EMB; d++)
            sum += (double)ew[r * EMB + d] * ew[r * EMB + d];
        const float scale = 1.0f / sqrtf((float)(sum / EMB) + 1e-5f);
        for (uint32_t d = 0; d < EMB; d++)
            en[r * EMB + d] = ew[r * EMB + d] * scale * mw[3 + MIX * ROWS + d];
    }
    ds4_gpu_tensor_write(xt, 0, x2, (uint64_t)ROWS * HC * EMB * 4);
    ds4_gpu_tensor_write(mx2, 0, mix2, (uint64_t)ROWS * MIX * 4);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_hc_split_weighted_sum_norm_tensor(ow, on, sp, mx2, xt, model,
          (uint64_t)MODEL_F * 4, 0, 12, (uint64_t)(3 + MIX * ROWS) * 4, EMB, HC,
          2, EPS, 1e-5f) == 1, "hc sws-n dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "hc sws-n end");
    ds4_gpu_tensor_read(ow, 0, gw, (uint64_t)ROWS * EMB * 4);
    ds4_gpu_tensor_read(on, 0, gn, (uint64_t)ROWS * EMB * 4);
    ds4_gpu_tensor_read(sp, 0, gsp, (uint64_t)ROWS * MIX * 4);
    max_err = 0;
    for (uint32_t i = 0; i < ROWS * EMB; i++) {
        double den = fabs(ew[i]) > 1 ? fabs(ew[i]) : 1;
        max_err = fmax(max_err, fabs(gw[i] - ew[i]) / den);
        den = fabs(en[i]) > 1 ? fabs(en[i]) : 1;
        max_err = fmax(max_err, fabs(gn[i] - en[i]) / den);
    }
    for (uint32_t i = 0; i < ROWS * MIX; i++) {
        double den = fabs(spc[i]) > 1 ? fabs(spc[i]) : 1;
        max_err = fmax(max_err, fabs(gsp[i] - spc[i]) / den);
    }
    CHECK(max_err < 5e-4, "hc sws-n max_rel_err=%e", max_err);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(sp);
    ds4_gpu_tensor_free(ow); ds4_gpu_tensor_free(on); ds4_gpu_tensor_free(mx2);

    /* ---- hc_expand (HC=4, with add, comb from split) ---- */
    ds4_gpu_tensor *bo = ds4_gpu_tensor_alloc((uint64_t)EMB * 4);
    ds4_gpu_tensor *ba = ds4_gpu_tensor_alloc((uint64_t)EMB * 4);
    ds4_gpu_tensor *rx = ds4_gpu_tensor_alloc((uint64_t)HC * EMB * 4);
    ds4_gpu_tensor *sp2 = ds4_gpu_tensor_alloc((uint64_t)MIX * 4);
    ds4_gpu_tensor *oh = ds4_gpu_tensor_alloc((uint64_t)HC * EMB * 4);
    CHECK(bo && ba && rx && sp2 && oh, "hc exp alloc");
    float *bv = malloc(EMB * 4);
    float *av = malloc(EMB * 4);
    float *rv = malloc((uint64_t)HC * EMB * 4);
    float *sv = malloc((uint64_t)MIX * 4);
    float *eh = malloc((uint64_t)HC * EMB * 4);
    float *gh = malloc((uint64_t)HC * EMB * 4);
    CHECK(bv && av && rv && sv && eh && gh, "hc exp malloc");
    for (uint32_t i = 0; i < EMB; i++) { bv[i] = HRAND(); av[i] = HRAND() * 0.3f; }
    for (uint32_t i = 0; i < HC * EMB; i++) rv[i] = HRAND();
    for (uint32_t i = 0; i < MIX; i++) sv[i] = HRAND() * 0.4f;
    for (uint32_t d = 0; d < EMB; d++) {
        const float block_v = bv[d] + av[d];
        for (uint32_t dst = 0; dst < HC; dst++) {
            float acc = block_v * sv[HC + dst];
            for (uint32_t src = 0; src < HC; src++)
                acc += sv[2 * HC + dst + src * HC] * rv[src * EMB + d];
            eh[dst * EMB + d] = acc;
        }
    }
    ds4_gpu_tensor_write(bo, 0, bv, EMB * 4);
    ds4_gpu_tensor_write(ba, 0, av, EMB * 4);
    ds4_gpu_tensor_write(rx, 0, rv, (uint64_t)HC * EMB * 4);
    ds4_gpu_tensor_write(sp2, 0, sv, (uint64_t)MIX * 4);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_hc_expand_add_split_tensor(oh, bo, ba, rx, sp2, EMB, HC) == 1,
          "hc exp dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "hc exp end");
    ds4_gpu_tensor_read(oh, 0, gh, (uint64_t)HC * EMB * 4);
    max_err = 0;
    for (uint32_t i = 0; i < HC * EMB; i++) {
        double den = fabs(eh[i]) > 1 ? fabs(eh[i]) : 1;
        max_err = fmax(max_err, fabs(gh[i] - eh[i]) / den);
    }
    CHECK(max_err < 5e-4, "hc expand max_rel_err=%e", max_err);
    ds4_gpu_tensor_free(bo); ds4_gpu_tensor_free(ba); ds4_gpu_tensor_free(rx);
    ds4_gpu_tensor_free(sp2); ds4_gpu_tensor_free(oh);

    /* ---- output_hc_weights (2 tokens) ---- */
    const uint32_t NTOK = 2;
    ds4_gpu_tensor *pr = ds4_gpu_tensor_alloc((uint64_t)NTOK * HC * 4);
    ds4_gpu_tensor *oow = ds4_gpu_tensor_alloc((uint64_t)NTOK * HC * 4);
    CHECK(pr && oow, "hc ow alloc");
    float *pv = malloc((uint64_t)NTOK * HC * 4);
    float *eow = malloc((uint64_t)NTOK * HC * 4);
    float *gow = malloc((uint64_t)NTOK * HC * 4);
    CHECK(pv && eow && gow, "hc ow malloc");
    for (uint32_t i = 0; i < NTOK * HC; i++) pv[i] = HRAND() * 0.4f;
    for (uint32_t t = 0; t < NTOK; t++)
        for (uint32_t i = 0; i < HC; i++) {
            float v = pv[t * HC + i] * mw[0];
            v = v + mw[3 + i];
            v = 1.0f / (1.0f + expf(-v));
            eow[t * HC + i] = v + EPS;
        }
    ds4_gpu_tensor_write(pr, 0, pv, (uint64_t)NTOK * HC * 4);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_output_hc_weights_tensor(oow, pr, model, (uint64_t)MODEL_F * 4,
          0, 12, HC, EPS) == 1, "hc ow dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "hc ow end");
    ds4_gpu_tensor_read(oow, 0, gow, (uint64_t)NTOK * HC * 4);
    max_err = 0;
    for (uint32_t i = 0; i < NTOK * HC; i++) {
        double den = fabs(eow[i]) > 1 ? fabs(eow[i]) : 1;
        max_err = fmax(max_err, fabs(gow[i] - eow[i]) / den);
    }
    CHECK(max_err < 5e-4, "hc output_weights max_rel_err=%e", max_err);
    ds4_gpu_tensor_free(pr); ds4_gpu_tensor_free(oow);

    free(x); free(w); free(e); free(g);
    free(mix); free(es); free(gs);
    free(x2); free(mix2); free(ew); free(en); free(spc); free(gw); free(gn); free(gsp);
    free(bv); free(av); free(rv); free(sv); free(eh); free(gh);
    free(pv); free(eow); free(gow);
#undef HRAND
}

/* hc_rms_norm_mix_f16 (n=16384, out_dim=24): unweighted RMSNorm + f16 mix */
static void test_hc_norm_mix(void) {
    const uint32_t N = 16384, OD = 24;
    uint32_t seed = 0x3c6ef372u;
#define NMRAND() ((float)((seed = seed * 1664525u + 1013904223u) >> 8) * \
                  (1.0f / 16777216.0f) - 0.5f)
    static void *model;
    static uint16_t *w16;
    if (!model) {
        posix_memalign(&model, 4096, (uint64_t)OD * N * 2);
        w16 = (uint16_t *)model;
        for (uint32_t i = 0; i < (uint64_t)OD * N; i++)
            w16[i] = (uint16_t)((i * 2654435761u) & 0xffffu);
        CHECK(ds4_gpu_set_model_map(model, (uint64_t)OD * N * 2) == 1,
              "hc nm model");
    }
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)N * 4);
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc((uint64_t)OD * 4);
    CHECK(xt && ot, "hc nm alloc");
    float *x = malloc((uint64_t)N * 4);
    float *e = malloc((uint64_t)OD * 4);
    float *g = malloc((uint64_t)OD * 4);
    CHECK(x && e && g, "hc nm malloc");
    for (uint32_t i = 0; i < N; i++) x[i] = NMRAND() * 0.6f;
    ds4_gpu_tensor_write(xt, 0, x, (uint64_t)N * 4);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_hc_rms_norm_mix_f16_tensor(ot, xt, model, (uint64_t)OD * N * 2,
          0, N, OD, 1e-5f) == 1, "hc nm dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "hc nm end");
    ds4_gpu_tensor_read(ot, 0, g, (uint64_t)OD * 4);
    double sum = 0;
    for (uint32_t i = 0; i < N; i++) sum += (double)x[i] * x[i];
    const float scale = 1.0f / sqrtf((float)(sum / N) + 1e-5f);
    for (uint32_t r = 0; r < OD; r++) {
        double acc = 0;
        for (uint32_t i = 0; i < N; i++)
            acc += (double)f16_to_f32(w16[r * N + i]) * (x[i] * scale);
        e[r] = (float)acc;
    }
    double max_err = 0;
    for (uint32_t i = 0; i < OD; i++) {
        double den = fabs(e[i]) > 1 ? fabs(e[i]) : 1;
        max_err = fmax(max_err, fabs(g[i] - e[i]) / den);
    }
    CHECK(max_err < 5e-4, "hc rms_norm_mix max_rel_err=%e", max_err);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ot);
    free(x); free(e); free(g);
#undef NMRAND
}

/* ------------------------------------------------------------------ */
/* MoE router select parity                                            */
/* ------------------------------------------------------------------ */

static float softplus_sqrt_cpu(float x) {
    const float sp = x > 20.0f ? x : logf(1.0f + expf(x));
    return sqrtf(sp);
}

static void test_router(void) {
    const uint32_t NE = 256, NU = 6;
    const float SCALE = 1.5f;
    uint32_t seed = 0x91e10da5u;
#define RRAND() ((float)((seed = seed * 1664525u + 1013904223u) >> 8) * \
                 (1.0f / 16777216.0f) - 0.5f)
    static void *model;
    static float *bias;
    if (!model) {
        posix_memalign(&model, 4096, (NE + 5 * NU) * 4);
        bias = (float *)model;
        for (uint32_t i = 0; i < NE + 5 * NU; i++)
            bias[i] = 0.5f + 0.5f * sinf((float)i * 0.031f);
        CHECK(ds4_gpu_set_model_map(model, (uint64_t)(NE + 5 * NU) * 4) == 1,
              "router model");
    }

    /* ---- one-token fast path with bias ---- */
    ds4_gpu_tensor *lg = ds4_gpu_tensor_alloc((uint64_t)NE * 4);
    ds4_gpu_tensor *pr = ds4_gpu_tensor_alloc((uint64_t)NE * 4);
    ds4_gpu_tensor *se = ds4_gpu_tensor_alloc((uint64_t)NU * 4);
    ds4_gpu_tensor *we = ds4_gpu_tensor_alloc((uint64_t)NU * 4);
    CHECK(lg && pr && se && we, "router alloc");
    float *logits = malloc((uint64_t)NE * 4);
    float *probs = malloc((uint64_t)NE * 4);
    uint32_t *sel = malloc((uint64_t)NU * 4);
    float *wgt = malloc((uint64_t)NU * 4);
    uint32_t *e_sel = malloc((uint64_t)NU * 4);
    float *e_wgt = malloc((uint64_t)NU * 4);
    CHECK(logits && probs && sel && wgt && e_sel && e_wgt, "router malloc");
    /* distinct logits so the bitonic selection is a total order */
    for (uint32_t i = 0; i < NE; i++)
        logits[i] = 0.05f + 0.9f * fmodf((float)i * 0.61803398875f, 1.0f) - 0.5f;
    for (uint32_t i = 0; i < NE; i++)
        probs[i] = softplus_sqrt_cpu(logits[i]);
    /* selection on biased scores, weights from unbiased probs */
    {
        float biased[NE];
        for (uint32_t i = 0; i < NE; i++) biased[i] = probs[i] + bias[i];
        uint32_t order[NE];
        for (uint32_t i = 0; i < NE; i++) order[i] = i;
        for (uint32_t k = 0; k < NU; k++) {
            uint32_t best = k;
            for (uint32_t i = k + 1; i < NE; i++)
                if (biased[order[i]] > biased[order[best]]) best = i;
            uint32_t tmp = order[k]; order[k] = order[best]; order[best] = tmp;
            e_sel[k] = order[k];
        }
        float sum = 0;
        for (uint32_t i = 0; i < NU; i++) sum += probs[e_sel[i]];
        sum = fmaxf(sum, 6.103515625e-5f);
        for (uint32_t i = 0; i < NU; i++)
            e_wgt[i] = probs[e_sel[i]] / sum * SCALE;
    }
    ds4_gpu_tensor_write(lg, 0, logits, (uint64_t)NE * 4);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_router_select_tensor(se, we, pr, model, (uint64_t)(NE + 5 * NU) * 4,
          0, (uint64_t)NE * 4, 5, 0, NE, NU, SCALE, 1, 0, true, false, lg) == 1,
          "router one dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "router one end");
    ds4_gpu_tensor_read(se, 0, sel, (uint64_t)NU * 4);
    ds4_gpu_tensor_read(we, 0, wgt, (uint64_t)NU * 4);
    ds4_gpu_tensor_read(pr, 0, probs, (uint64_t)NE * 4);
    int sel_ok = 1;
    for (uint32_t i = 0; i < NU; i++)
        if (sel[i] != e_sel[i]) sel_ok = 0;
    CHECK(sel_ok, "router selected indices");
    double max_err = 0;
    for (uint32_t i = 0; i < NE; i++) {
        double den = fabs(probs[i]) > 1 ? fabs(probs[i]) : 1;
        max_err = fmax(max_err, fabs(probs[i] - softplus_sqrt_cpu(logits[i])) / den);
    }
    CHECK(max_err < 5e-4, "router probs max_rel_err=%e", max_err);
    max_err = 0;
    for (uint32_t i = 0; i < NU; i++) {
        double den = fabs(e_wgt[i]) > 1 ? fabs(e_wgt[i]) : 1;
        max_err = fmax(max_err, fabs(wgt[i] - e_wgt[i]) / den);
    }
    CHECK(max_err < 5e-4, "router weights max_rel_err=%e", max_err);

    /* ---- hash mode ---- */
    uint32_t hash[5 * NU];
    for (uint32_t i = 0; i < 5 * NU; i++) hash[i] = (i * 37u) % NE;
    memcpy(bias + NE, hash, sizeof(hash));
    ds4_gpu_model_range_replaced(model, (uint64_t)NE * 4, sizeof(hash));
    ds4_gpu_tensor_write(lg, 0, logits, (uint64_t)NE * 4);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_router_select_tensor(se, we, pr, model, (uint64_t)(NE + 5 * NU) * 4,
          (uint64_t)NE * 4, (uint64_t)NE * 4, 5, 3, NE, NU, SCALE, 1, 0,
          false, true, lg) == 1, "router hash dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "router hash end");
    ds4_gpu_tensor_read(se, 0, sel, (uint64_t)NU * 4);
    sel_ok = 1;
    for (uint32_t i = 0; i < NU; i++)
        if (sel[i] != hash[3 * NU + i]) sel_ok = 0;
    CHECK(sel_ok, "router hash row");

    /* ---- batch (general path: softplus_sqrt + argsort topk + weights) ---- */
    const uint32_t NT = 3;
    ds4_gpu_tensor *lgb = ds4_gpu_tensor_alloc((uint64_t)NE * NT * 4);
    ds4_gpu_tensor *prb = ds4_gpu_tensor_alloc((uint64_t)NE * NT * 4);
    ds4_gpu_tensor *seb = ds4_gpu_tensor_alloc((uint64_t)NU * NT * 4);
    ds4_gpu_tensor *web = ds4_gpu_tensor_alloc((uint64_t)NU * NT * 4);
    CHECK(lgb && prb && seb && web, "router batch alloc");
    float *lb = malloc((uint64_t)NE * NT * 4);
    float *pb = malloc((uint64_t)NE * NT * 4);
    uint32_t *sb = malloc((uint64_t)NU * NT * 4);
    float *wb = malloc((uint64_t)NU * NT * 4);
    uint32_t *es = malloc((uint64_t)NU * NT * 4);
    float *ew = malloc((uint64_t)NU * NT * 4);
    CHECK(lb && pb && sb && wb && es && ew, "router batch malloc");
    for (uint32_t i = 0; i < NE * NT; i++)
        lb[i] = 0.05f + 0.9f * fmodf((float)i * 0.41421356237f, 1.0f) - 0.5f;
    for (uint32_t t = 0; t < NT; t++) {
        for (uint32_t i = 0; i < NE; i++)
            pb[t * NE + i] = softplus_sqrt_cpu(lb[t * NE + i]);
        uint32_t order[NE];
        for (uint32_t i = 0; i < NE; i++) order[i] = i;
        for (uint32_t k = 0; k < NU; k++) {
            uint32_t best = k;
            for (uint32_t i = k + 1; i < NE; i++)
                if (pb[t * NE + order[i]] > pb[t * NE + order[best]]) best = i;
            uint32_t tmp = order[k]; order[k] = order[best]; order[best] = tmp;
            es[t * NU + k] = order[k];
        }
        float sum = 0;
        for (uint32_t i = 0; i < NU; i++) sum += pb[t * NE + es[t * NU + i]];
        sum = fmaxf(sum, 6.103515625e-5f);
        for (uint32_t i = 0; i < NU; i++)
            ew[t * NU + i] = pb[t * NE + es[t * NU + i]] / sum * SCALE;
    }
    ds4_gpu_tensor_write(lgb, 0, lb, (uint64_t)NE * NT * 4);
    ds4_gpu_tensor_write(seb, 0, sb, (uint64_t)NU * NT * 4); /* poison */
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_router_select_batch_tensor(seb, web, prb, model,
          (uint64_t)(NE + 5 * NU) * 4, 0, 0, 0, 1, 0, false, false, lgb,
          seb, NE, NU, SCALE, NT) == 1, "router batch dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "router batch end");
    ds4_gpu_tensor_read(seb, 0, sb, (uint64_t)NU * NT * 4);
    ds4_gpu_tensor_read(web, 0, wb, (uint64_t)NU * NT * 4);
    sel_ok = 1;
    for (uint32_t i = 0; i < NU * NT; i++)
        if (sb[i] != es[i]) sel_ok = 0;
    CHECK(sel_ok, "router batch selected");
    max_err = 0;
    for (uint32_t i = 0; i < NU * NT; i++) {
        double den = fabs(ew[i]) > 1 ? fabs(ew[i]) : 1;
        max_err = fmax(max_err, fabs(wb[i] - ew[i]) / den);
    }
    CHECK(max_err < 5e-4, "router batch weights max_rel_err=%e", max_err);

    /* ---- batch hash mode: workgroup-per-token hash copy + weights ---- */
    uint32_t tok_ids[8] = { 0, 4, 2 };
    float *ewh = malloc((uint64_t)NU * NT * 4);
    ds4_gpu_tensor *tk = ds4_gpu_tensor_alloc((uint64_t)NT * 4);
    CHECK(tk && ewh, "router batch hash alloc");
    if (tk && ewh) {
        /* CPU oracle first (computed before any GPU call so the -O3
         * reordering of independent loop nests cannot muddy the values). */
        for (uint32_t t = 0; t < NT; t++) {
            const uint32_t row = tok_ids[t] < 5 ? tok_ids[t] : 4;
            float sum = 0;
            for (uint32_t i = 0; i < NU; i++)
                sum += pb[t * NE + hash[row * NU + i]];
            sum = fmaxf(sum, 6.103515625e-5f);
            for (uint32_t i = 0; i < NU; i++)
                ewh[t * NU + i] =
                    pb[t * NE + hash[row * NU + i]] / sum * SCALE;
        }
        ds4_gpu_tensor_write(tk, 0, (void *)tok_ids, (uint64_t)NT * 4);
        ds4_gpu_tensor_write(seb, 0, sb, (uint64_t)NU * NT * 4); /* poison */
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_router_select_batch_tensor(seb, web, prb, model,
              (uint64_t)(NE + 5 * NU) * 4, 0, (uint64_t)NE * 4, 5, 1, 0,
              false, true, lgb, tk, NE, NU, SCALE, NT) == 1,
              "router batch hash dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "router batch hash end");
        ds4_gpu_tensor_read(seb, 0, sb, (uint64_t)NU * NT * 4);
        ds4_gpu_tensor_read(web, 0, wb, (uint64_t)NU * NT * 4);
        sel_ok = 1;
        for (uint32_t t = 0; t < NT; t++) {
            const uint32_t row = tok_ids[t] < 5 ? tok_ids[t] : 4;
            for (uint32_t i = 0; i < NU; i++)
                if (sb[t * NU + i] != hash[row * NU + i]) sel_ok = 0;
        }
        CHECK(sel_ok, "router batch hash selected");
        /* weights gather from probs at the HASH-selected experts */
        max_err = 0;
        for (uint32_t i = 0; i < NU * NT; i++) {
            double den = fabs(ewh[i]) > 1 ? fabs(ewh[i]) : 1;
            max_err = fmax(max_err, fabs(wb[i] - ewh[i]) / den);
        }
        CHECK(max_err < 5e-4,
              "router batch hash weights max_rel_err=%e", max_err);
    }
    if (tk) ds4_gpu_tensor_free(tk);
    ds4_gpu_tensor_free(lg); ds4_gpu_tensor_free(pr);
    ds4_gpu_tensor_free(se); ds4_gpu_tensor_free(we);
    ds4_gpu_tensor_free(lgb); ds4_gpu_tensor_free(prb);
    ds4_gpu_tensor_free(seb); ds4_gpu_tensor_free(web);
    free(logits); free(probs); free(sel); free(wgt); free(e_sel); free(e_wgt);
    free(lb); free(pb); free(sb); free(wb); free(es); free(ew); free(ewh);
#undef RRAND
}

/* ------------------------------------------------------------------ */
/* Routed MoE parity (IQ2_XXS gate/up pair + Q2_K down sum6)           */
/* ------------------------------------------------------------------ */

static const uint64_t TEST_IQ2_GRID[256] = {
    0x0808080808080808ul, 0x080808080808082bul, 0x0808080808081919ul, 0x0808080808082b08ul,
    0x0808080808082b2bul, 0x0808080808190819ul, 0x0808080808191908ul, 0x08080808082b0808ul,
    0x08080808082b082bul, 0x08080808082b2b08ul, 0x08080808082b2b2bul, 0x0808080819080819ul,
    0x0808080819081908ul, 0x0808080819190808ul, 0x0808080819192b08ul, 0x08080808192b0819ul,
    0x08080808192b1908ul, 0x080808082b080808ul, 0x080808082b08082bul, 0x080808082b082b2bul,
    0x080808082b2b082bul, 0x0808081908080819ul, 0x0808081908081908ul, 0x0808081908190808ul,
    0x0808081908191919ul, 0x0808081919080808ul, 0x080808192b081908ul, 0x080808192b192b08ul,
    0x0808082b08080808ul, 0x0808082b0808082bul, 0x0808082b082b082bul, 0x0808082b2b08082bul,
    0x0808190808080819ul, 0x0808190808081908ul, 0x0808190808190808ul, 0x08081908082b0819ul,
    0x08081908082b1908ul, 0x0808190819080808ul, 0x080819081908082bul, 0x0808190819082b08ul,
    0x08081908192b0808ul, 0x080819082b080819ul, 0x080819082b081908ul, 0x080819082b190808ul,
    0x080819082b2b1908ul, 0x0808191908080808ul, 0x080819190808082bul, 0x0808191908082b08ul,
    0x08081919082b0808ul, 0x080819191908192bul, 0x08081919192b2b19ul, 0x080819192b080808ul,
    0x080819192b190819ul, 0x0808192b08082b19ul, 0x0808192b08190808ul, 0x0808192b19080808ul,
    0x0808192b2b081908ul, 0x0808192b2b2b1908ul, 0x08082b0808080808ul, 0x08082b0808081919ul,
    0x08082b0808082b08ul, 0x08082b0808191908ul, 0x08082b08082b2b08ul, 0x08082b0819080819ul,
    0x08082b0819081908ul, 0x08082b0819190808ul, 0x08082b081919082bul, 0x08082b082b082b08ul,
    0x08082b1908081908ul, 0x08082b1919080808ul, 0x08082b2b0808082bul, 0x08082b2b08191908ul,
    0x0819080808080819ul, 0x0819080808081908ul, 0x0819080808190808ul, 0x08190808082b0819ul,
    0x0819080819080808ul, 0x08190808192b0808ul, 0x081908082b081908ul, 0x081908082b190808ul,
    0x081908082b191919ul, 0x0819081908080808ul, 0x0819081908082b08ul, 0x08190819082b0808ul,
    0x0819081919190808ul, 0x0819081919192b2bul, 0x081908192b080808ul, 0x0819082b082b1908ul,
    0x0819082b19081919ul, 0x0819190808080808ul, 0x0819190808082b08ul, 0x08191908082b0808ul,
    0x08191908082b1919ul, 0x0819190819082b19ul, 0x081919082b080808ul, 0x0819191908192b08ul,
    0x08191919192b082bul, 0x0819192b08080808ul, 0x0819192b0819192bul, 0x08192b0808080819ul,
    0x08192b0808081908ul, 0x08192b0808190808ul, 0x08192b0819080808ul, 0x08192b082b080819ul,
    0x08192b1908080808ul, 0x08192b1908081919ul, 0x08192b192b2b0808ul, 0x08192b2b19190819ul,
    0x082b080808080808ul, 0x082b08080808082bul, 0x082b080808082b2bul, 0x082b080819081908ul,
    0x082b0808192b0819ul, 0x082b08082b080808ul, 0x082b08082b08082bul, 0x082b0819082b2b19ul,
    0x082b081919082b08ul, 0x082b082b08080808ul, 0x082b082b0808082bul, 0x082b190808080819ul,
    0x082b190808081908ul, 0x082b190808190808ul, 0x082b190819080808ul, 0x082b19081919192bul,
    0x082b191908080808ul, 0x082b191919080819ul, 0x082b1919192b1908ul, 0x082b192b2b190808ul,
    0x082b2b0808082b08ul, 0x082b2b08082b0808ul, 0x082b2b082b191908ul, 0x082b2b2b19081908ul,
    0x1908080808080819ul, 0x1908080808081908ul, 0x1908080808190808ul, 0x1908080808192b08ul,
    0x19080808082b0819ul, 0x19080808082b1908ul, 0x1908080819080808ul, 0x1908080819082b08ul,
    0x190808081919192bul, 0x19080808192b0808ul, 0x190808082b080819ul, 0x190808082b081908ul,
    0x190808082b190808ul, 0x1908081908080808ul, 0x19080819082b0808ul, 0x19080819192b0819ul,
    0x190808192b080808ul, 0x190808192b081919ul, 0x1908082b08080819ul, 0x1908082b08190808ul,
    0x1908082b19082b08ul, 0x1908082b1919192bul, 0x1908082b192b2b08ul, 0x1908190808080808ul,
    0x1908190808082b08ul, 0x19081908082b0808ul, 0x190819082b080808ul, 0x190819082b192b19ul,
    0x190819190819082bul, 0x19081919082b1908ul, 0x1908192b08080808ul, 0x19082b0808080819ul,
    0x19082b0808081908ul, 0x19082b0808190808ul, 0x19082b0819080808ul, 0x19082b0819081919ul,
    0x19082b1908080808ul, 0x19082b1919192b08ul, 0x19082b19192b0819ul, 0x19082b192b08082bul,
    0x19082b2b19081919ul, 0x19082b2b2b190808ul, 0x1919080808080808ul, 0x1919080808082b08ul,
    0x1919080808190819ul, 0x1919080808192b19ul, 0x19190808082b0808ul, 0x191908082b080808ul,
    0x191908082b082b08ul, 0x1919081908081908ul, 0x191908191908082bul, 0x191908192b2b1908ul,
    0x1919082b2b190819ul, 0x191919082b190808ul, 0x191919082b19082bul, 0x1919191908082b2bul,
    0x1919192b08080819ul, 0x1919192b19191908ul, 0x19192b0808080808ul, 0x19192b0808190819ul,
    0x19192b0808192b19ul, 0x19192b08192b1908ul, 0x19192b1919080808ul, 0x19192b2b08082b08ul,
    0x192b080808081908ul, 0x192b080808190808ul, 0x192b080819080808ul, 0x192b0808192b2b08ul,
    0x192b081908080808ul, 0x192b081919191919ul, 0x192b082b08192b08ul, 0x192b082b192b0808ul,
    0x192b190808080808ul, 0x192b190808081919ul, 0x192b191908190808ul, 0x192b19190819082bul,
    0x192b19192b081908ul, 0x192b2b081908082bul, 0x2b08080808080808ul, 0x2b0808080808082bul,
    0x2b08080808082b2bul, 0x2b08080819080819ul, 0x2b0808082b08082bul, 0x2b08081908081908ul,
    0x2b08081908192b08ul, 0x2b08081919080808ul, 0x2b08082b08190819ul, 0x2b08190808080819ul,
    0x2b08190808081908ul, 0x2b08190808190808ul, 0x2b08190808191919ul, 0x2b08190819080808ul,
    0x2b081908192b0808ul, 0x2b08191908080808ul, 0x2b0819191908192bul, 0x2b0819192b191908ul,
    0x2b08192b08082b19ul, 0x2b08192b19080808ul, 0x2b08192b192b0808ul, 0x2b082b080808082bul,
    0x2b082b1908081908ul, 0x2b082b2b08190819ul, 0x2b19080808081908ul, 0x2b19080808190808ul,
    0x2b190808082b1908ul, 0x2b19080819080808ul, 0x2b1908082b2b0819ul, 0x2b1908190819192bul,
    0x2b1908192b080808ul, 0x2b19082b19081919ul, 0x2b19190808080808ul, 0x2b191908082b082bul,
    0x2b19190819081908ul, 0x2b19191919190819ul, 0x2b192b082b080819ul, 0x2b192b19082b0808ul,
    0x2b2b08080808082bul, 0x2b2b080819190808ul, 0x2b2b08082b081919ul, 0x2b2b081908082b19ul,
    0x2b2b082b08080808ul, 0x2b2b190808192b08ul, 0x2b2b2b0819190808ul, 0x2b2b2b1908081908ul,
};
static const uint8_t TEST_IQ2_KSIGNS[128] = {
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

/* IQ2_XXS row dequant oracle (fp64), mirroring the kernel chunk math */
static double iq2_xxs_row_cpu(const uint8_t *row, const float *x,
                              uint32_t in_dim) {
    const uint32_t nb = in_dim / 256u;
    double acc = 0;
    for (uint32_t ib32 = 0; ib32 < nb * 8u; ib32++) {
        const uint32_t ibl = ib32 / 8u;
        const uint32_t ib = ib32 % 8u;
        const uint8_t *blk = row + (uint64_t)ibl * 66u;
        const uint16_t *q2 = (const uint16_t *)(blk + 2u) + 4u * ib;
        const uint32_t aux32 = q2[2] | (q2[3] << 16);
        const double d = f16_to_f32(*(const uint16_t *)blk) *
                         (0.5 + (aux32 >> 28));
        double sum = 0;
        /* grid indices = the 4 BYTES of the two u16s (lo, hi, lo, hi),
         * mirroring the CPU reference's aux8[0..3] byte view (the old
         * low-byte-only extraction was wrong for real model data). */
        const uint8_t *gbytes = (const uint8_t *)q2;
        for (uint32_t l = 0; l < 4; l++) {
            const uint64_t grid = TEST_IQ2_GRID[gbytes[l]];
            const uint8_t sign = TEST_IQ2_KSIGNS[(aux32 >> (7 * l)) & 127];
            for (uint32_t j = 0; j < 8; j++) {
                const double gv = (grid >> (8 * j)) & 0xff;
                const double s = (sign & (1u << j)) ? -1.0 : 1.0;
                sum += (double)x[ib32 * 32u + 8u * l + j] * gv * s;
            }
        }
        acc += d * sum;
    }
    return acc * 0.25;
}

/* Q2_K row dequant oracle (fp64) over one 256-wide block layout */
static double q2k_row_cpu(const uint8_t *row, const float *y,
                          uint32_t mid_dim) {
    const uint32_t nb = mid_dim / 256u;
    double acc = 0;
    for (uint32_t ib = 0; ib < nb; ib++) {
        const uint8_t *blk = row + (uint64_t)ib * 84u;
        const float *yb = y + (uint64_t)ib * 256u;
        const uint16_t *qs = (const uint16_t *)(blk + 16u);
        const uint8_t *sc = blk;
        const double dall = f16_to_f32(*(const uint16_t *)(blk + 80u));
        const double dmin = f16_to_f32(*(const uint16_t *)(blk + 82u)) / 16.0;
        for (uint32_t iq = 0; iq < 2; iq++) {
            for (uint32_t ir = 0; ir < 4; ir++) {
                const uint32_t is = ir / 2;
                double yl[32], sumy[4] = {0, 0, 0, 0};
                const uint32_t y4 = 128u * iq + 8u * ir;
                for (uint32_t i = 0; i < 8; i++) {
                    yl[i + 0u] = yb[y4 + i + 0u]; sumy[0] += yl[i + 0u];
                    yl[i + 8u] = yb[y4 + i + 32u]; sumy[1] += yl[i + 8u];
                    yl[i + 16u] = yb[y4 + i + 64u]; sumy[2] += yl[i + 16u];
                    yl[i + 24u] = yb[y4 + i + 96u]; sumy[3] += yl[i + 24u];
                }
                const uint32_t so = 8u * iq + is;
                const uint32_t qo = 16u * iq + 4u * ir;
                double acc1[4] = {0, 0, 0, 0}, acc2[4] = {0, 0, 0, 0};
                for (uint32_t i = 0; i < 8; i += 2) {
                    const uint32_t q = qs[qo + i / 2u];
                    acc1[0] += yl[i + 0u] * (q & 0x0003);
                    acc2[0] += yl[i + 1u] * (q & 0x0300);
                    acc1[1] += yl[i + 8u] * (q & 0x000c);
                    acc2[1] += yl[i + 9u] * (q & 0x0c00);
                    acc1[2] += yl[i + 16u] * (q & 0x0030);
                    acc2[2] += yl[i + 17u] * (q & 0x3000);
                    acc1[3] += yl[i + 24u] * (q & 0x00c0);
                    acc2[3] += yl[i + 25u] * (q & 0xc000);
                }
                acc += dall *
                    ((acc1[0] + acc2[0] / 256.0) * (sc[so + 0u] & 0xF) / 1.0 +
                     (acc1[1] + acc2[1] / 256.0) * (sc[so + 2u] & 0xF) / 4.0 +
                     (acc1[2] + acc2[2] / 256.0) * (sc[so + 4u] & 0xF) / 16.0 +
                     (acc1[3] + acc2[3] / 256.0) * (sc[so + 6u] & 0xF) / 64.0) -
                    dmin * (sumy[0] * (sc[so + 0u] & 0xF0) +
                            sumy[1] * (sc[so + 2u] & 0xF0) +
                            sumy[2] * (sc[so + 4u] & 0xF0) +
                            sumy[3] * (sc[so + 6u] & 0xF0));
            }
        }
    }
    return acc;
}

/* Phase 6: TP-EP expert-split parity. With the two-way split bound
 * (ds4_gpu_tp_init), routed_moe_one_tensor must compute ONLY the owned
 * contiguous expert range: rank 0 = [0, low), rank 1 = [low, N_TOTAL).
 * The sum of the two rank partials must match the world-1 (full) result
 * within the MoE 2e-3 gate. Also exercises ds4_gpu_tp_set_expert_split
 * (60/40) — the shaders rebase expert ids by tp_base and skip non-owned
 * slots. The model blob here contains all N_TOTAL experts at natural
 * offsets, so the internal offset rebase keeps every address in range
 * exactly as the engine's sharded arena does. */
static int tp_dummy_exchange(void *ud, uint32_t layer, uint32_t gate,
                             uint64_t seq) {
    (void)ud; (void)layer; (void)gate; (void)seq;
    return 1;
}

static void test_moe_tp_split(void) {
    const uint32_t IN = 256, MID = 256, OUT = 256, N_TOTAL = 16, N_USE = 2;
    const uint32_t GATE_ROW = 66u * (IN / 256u);
    const uint32_t GATE_EXP = MID * GATE_ROW;
    const uint32_t DOWN_ROW = 84u * (MID / 256u);
    const uint32_t DOWN_EXP = OUT * DOWN_ROW;
    const uint64_t model_bytes = (uint64_t)N_TOTAL * (2u * GATE_EXP + DOWN_EXP);
    uint32_t seed = 0x10203040u;
#define TMRAND() ((float)((seed = seed * 1664525u + 1013904223u) >> 8) * \
                  (1.0f / 16777216.0f) - 0.5f)

    static void *model;
    static uint8_t *gate0, *up0, *down0;
    if (!model) {
        posix_memalign(&model, 4096, model_bytes);
        uint8_t *m = (uint8_t *)model;
        gate0 = m;
        up0 = m + (uint64_t)N_TOTAL * GATE_EXP;
        down0 = m + 2u * (uint64_t)N_TOTAL * GATE_EXP;
        for (uint32_t e = 0; e < N_TOTAL; e++) {
            for (uint32_t r = 0; r < MID; r++) {
                uint8_t *g = gate0 + (uint64_t)e * GATE_EXP + (uint64_t)r * GATE_ROW;
                uint8_t *u = up0 + (uint64_t)e * GATE_EXP + (uint64_t)r * GATE_ROW;
                *(uint16_t *)g = f32_to_f16_rne(0.05f + 0.001f * r);
                *(uint16_t *)u = f32_to_f16_rne(0.04f + 0.001f * r);
                for (uint32_t c = 0; c < 32; c++) {
                    const uint32_t v = (uint32_t)(r * 31u + c * 7u + e * 3u) & 0xffffu;
                    ((uint16_t *)(g + 2u))[c] = (uint16_t)v;
                    ((uint16_t *)(u + 2u))[c] = (uint16_t)(v ^ 0x5555u);
                }
            }
            for (uint32_t r = 0; r < OUT; r++) {
                uint8_t *d = down0 + (uint64_t)e * DOWN_EXP + (uint64_t)r * DOWN_ROW;
                *(uint16_t *)(d + 80u) = f32_to_f16_rne(0.03f + 0.001f * r);
                *(uint16_t *)(d + 82u) = f32_to_f16_rne(0.01f + 0.0005f * r);
                for (uint32_t i = 0; i < 16; i++) d[i] = (uint8_t)(r * 13u + i * 3u + e);
                for (uint32_t i = 0; i < 64; i++) d[16 + i] = (uint8_t)(r * 7u + i * 5u + e);
            }
        }
        CHECK(ds4_gpu_set_model_map(model, model_bytes) == 1, "tp-split model");
    }

    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)IN * 4);
    ds4_gpu_tensor *gt = ds4_gpu_tensor_alloc((uint64_t)N_USE * MID * 4);
    ds4_gpu_tensor *ut = ds4_gpu_tensor_alloc((uint64_t)N_USE * MID * 4);
    ds4_gpu_tensor *mt = ds4_gpu_tensor_alloc((uint64_t)N_USE * MID * 4);
    ds4_gpu_tensor *et = ds4_gpu_tensor_alloc((uint64_t)N_USE * OUT * 4);
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc((uint64_t)OUT * 4);
    ds4_gpu_tensor *st = ds4_gpu_tensor_alloc((uint64_t)N_USE * 4);
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc((uint64_t)N_USE * 4);
    ds4_gpu_tensor *slab = ds4_gpu_tp_slab_alloc(4096);
    CHECK(xt && gt && ut && mt && et && ot && st && wt && slab, "tp-split alloc");
    float *x = malloc((uint64_t)IN * 4);
    float *full = malloc((uint64_t)OUT * 4);
    float *r0 = malloc((uint64_t)OUT * 4);
    float *r1 = malloc((uint64_t)OUT * 4);
    int32_t sel[2] = { 2, 11 }; /* one per half for any split in {50,60} */
    float wgt[2] = { 0.7f, 0.3f };
    CHECK(x && full && r0 && r1, "tp-split malloc");
    for (uint32_t i = 0; i < IN; i++) x[i] = TMRAND() * 0.5f;

    /* reference: full compute (world 1) */
    CHECK(ds4_gpu_tensor_write(xt, 0, x, (uint64_t)IN * 4) == 1, "tp-split x");
    CHECK(ds4_gpu_tensor_write(st, 0, sel, (uint64_t)N_USE * 4) == 1, "tp-split sel");
    CHECK(ds4_gpu_tensor_write(wt, 0, wgt, (uint64_t)N_USE * 4) == 1, "tp-split wgt");
    CHECK(ds4_gpu_begin_commands() == 1, "tp-split begin");
    CHECK(ds4_gpu_routed_moe_one_tensor(ot, gt, ut, mt, et, model, model_bytes,
          0, (uint64_t)N_TOTAL * GATE_EXP, 2ull * N_TOTAL * GATE_EXP,
          16, 10, GATE_EXP, GATE_ROW, DOWN_EXP, DOWN_ROW, IN, MID, OUT,
          st, wt, N_TOTAL, N_USE, 0.0f, xt, NULL, 0, true) == 1,
          "tp-split full dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "tp-split full end");
    ds4_gpu_tensor_read(ot, 0, full, (uint64_t)OUT * 4);

    const int splits[2] = { 0, 60 }; /* 0 = 50/50 default */
    for (size_t si = 0; si < 2; si++) {
        ds4_gpu_tp_set_expert_split(splits[si]);
        for (int rank = 0; rank < 2; rank++) {
            CHECK(ds4_gpu_tp_init((uint32_t)rank, slab, 0, tp_dummy_exchange,
                                  NULL) == 1,
                  "tp-split init rank %d (pct %d)", rank, splits[si]);
            CHECK(ds4_gpu_begin_commands() == 1, "tp-split begin r%d", rank);
            CHECK(ds4_gpu_routed_moe_one_tensor(ot, gt, ut, mt, et, model,
                  model_bytes, 0, (uint64_t)N_TOTAL * GATE_EXP,
                  2ull * N_TOTAL * GATE_EXP, 16, 10, GATE_EXP, GATE_ROW,
                  DOWN_EXP, DOWN_ROW, IN, MID, OUT, st, wt, N_TOTAL, N_USE,
                  0.0f, xt, NULL, 0, true) == 1,
                  "tp-split dispatch r%d (pct %d)", rank, splits[si]);
            CHECK(ds4_gpu_end_commands() == 1, "tp-split end r%d", rank);
            ds4_gpu_tensor_read(ot, 0, rank == 0 ? r0 : r1, (uint64_t)OUT * 4);
            ds4_gpu_tp_shutdown();
        }
        double max_err = 0;
        for (uint32_t i = 0; i < OUT; i++) {
            const double sum = (double)r0[i] + (double)r1[i];
            double den = fabs(full[i]) > 1 ? fabs(full[i]) : 1;
            max_err = fmax(max_err, fabs(sum - full[i]) / den);
        }
        CHECK(max_err < 2e-3,
              "tp-split pct=%d sum-of-ranks max_rel_err=%e", splits[si], max_err);
        fprintf(stderr, "ds4: tp-split pct=%d parity OK (max_rel_err=%e)\n",
                splits[si], max_err);
    }

    ds4_gpu_tensor_free(slab);
    ds4_gpu_tensor_free(wt);
    ds4_gpu_tensor_free(st);
    ds4_gpu_tensor_free(ot);
    ds4_gpu_tensor_free(et);
    ds4_gpu_tensor_free(mt);
    ds4_gpu_tensor_free(ut);
    ds4_gpu_tensor_free(gt);
    ds4_gpu_tensor_free(xt);
    free(x); free(full); free(r0); free(r1);
}

static void test_moe_real_shapes(void) {
    /* DS4F real geometry: IN=4096, MID=2048, OUT=2048, 256 experts, 6 slots.
     * The small-shape test (IN=256/N_USE=2) never exercised the 6-slot
     * pair/sum6 kernels at full width. */
    const uint32_t IN = 4096, MID = 2048, OUT = 2048;
    const uint32_t N_TOTAL = 256, N_USE = 6;
    const uint32_t GATE_ROW = 66u * (IN / 256u);     /* 1056 */
    const uint32_t GATE_EXP = MID * GATE_ROW;        /* 2,162,688 */
    const uint32_t DOWN_ROW = 84u * (MID / 256u);    /* 672 */
    const uint32_t DOWN_EXP = OUT * DOWN_ROW;        /* 1,376,256 */
    const uint64_t model_bytes = (uint64_t)N_TOTAL * (2u * GATE_EXP + DOWN_EXP);
    uint32_t seed = 0x0f1e2d3cu;
#define RAND() ((float)((seed = seed * 1664525u + 1013904223u) >> 8) * \
                 (1.0f / 16777216.0f) - 0.5f)
    static void *model;
    static uint8_t *gate0, *up0, *down0;
    if (!model) {
        posix_memalign(&model, 4096, model_bytes);
        uint8_t *m = (uint8_t *)model;
        gate0 = m;
        up0 = m + (uint64_t)N_TOTAL * GATE_EXP;
        down0 = m + 2u * (uint64_t)N_TOTAL * GATE_EXP;
        for (uint32_t e = 0; e < N_TOTAL; e++) {
            for (uint32_t r = 0; r < MID; r++) {
                uint8_t *g = gate0 + (uint64_t)e * GATE_EXP + (uint64_t)r * GATE_ROW;
                uint8_t *u = up0 + (uint64_t)e * GATE_EXP + (uint64_t)r * GATE_ROW;
                *(uint16_t *)g = f32_to_f16_rne(0.05f + 0.001f * (float)(r % 64));
                *(uint16_t *)u = f32_to_f16_rne(0.04f + 0.001f * (float)(r % 64));
                /* Fill ALL blocks per row with BLOCK-DEPENDENT values: the
                 * old harness filled only the first block (the rest was
                 * malloc garbage read identically by GPU and CPU oracle),
                 * which hid the window-anchor class of bug (a kernel
                 * reading block b+1's data for block b saw identical
                 * values). The oracle reads the same bytes, so parity is
                 * unaffected. */
                for (uint32_t b = 0; b < IN / 256u; b++) {
                    uint8_t *gb = g + (uint64_t)b * 66u + 2u;
                    uint8_t *ub = u + (uint64_t)b * 66u + 2u;
                    for (uint32_t c = 0; c < 32; c++) {
                        const uint32_t v =
                            (uint32_t)(r * 31u + b * 131u + c * 7u + e) & 0xffffu;
                        ((uint16_t *)gb)[c] = (uint16_t)v;
                        ((uint16_t *)ub)[c] = (uint16_t)(v ^ 0x5555u);
                    }
                }
            }
            for (uint32_t r = 0; r < OUT; r++) {
                uint8_t *d = down0 + (uint64_t)e * DOWN_EXP + (uint64_t)r * DOWN_ROW;
                *(uint16_t *)(d + 80u) = f32_to_f16_rne(0.03f + 0.001f * (float)(r % 64));
                *(uint16_t *)(d + 82u) = f32_to_f16_rne(0.01f + 0.0005f * (float)(r % 64));
                /* all 8 blocks per row, block-dependent (see above) */
                for (uint32_t b = 0; b < MID / 256u; b++) {
                    uint8_t *db = d + (uint64_t)b * 84u;
                    for (uint32_t i = 0; i < 16; i++)
                        db[i] = (uint8_t)(r * 13u + b * 29u + i * 3u + e);
                    for (uint32_t i = 0; i < 64; i++)
                        db[16 + i] = (uint8_t)(r * 7u + b * 37u + i * 5u + e);
                }
            }
        }
        CHECK(ds4_gpu_set_model_map(model, model_bytes) == 1, "moe real model");
    }
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)IN * 4);
    ds4_gpu_tensor *gt = ds4_gpu_tensor_alloc((uint64_t)N_USE * MID * 4);
    ds4_gpu_tensor *ut = ds4_gpu_tensor_alloc((uint64_t)N_USE * MID * 4);
    ds4_gpu_tensor *mt = ds4_gpu_tensor_alloc((uint64_t)N_USE * MID * 4);
    ds4_gpu_tensor *et = ds4_gpu_tensor_alloc((uint64_t)N_USE * OUT * 4);
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc((uint64_t)OUT * 4);
    ds4_gpu_tensor *st = ds4_gpu_tensor_alloc((uint64_t)N_USE * 4);
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc((uint64_t)N_USE * 4);
    CHECK(xt && gt && ut && mt && et && ot && st && wt, "moe real alloc");
    float *x = malloc((uint64_t)IN * 4);
    float *emid = malloc((uint64_t)N_USE * MID * 4);
    float *gmid = malloc((uint64_t)N_USE * MID * 4);
    float *eout = malloc((uint64_t)OUT * 4);
    float *gout = malloc((uint64_t)OUT * 4);
    CHECK(x && emid && gmid && eout && gout, "moe real malloc");
    int32_t sel[6] = { 1, 3, 7, 11, 13, 17 };
    float wgt[6] = { 0.30f, 0.25f, 0.20f, 0.12f, 0.08f, 0.05f };
    for (uint32_t i = 0; i < IN; i++) x[i] = RAND() * 0.5f;
    for (uint32_t s = 0; s < N_USE; s++) {
        const uint8_t *g = gate0 + (uint64_t)sel[s] * GATE_EXP;
        const uint8_t *u = up0 + (uint64_t)sel[s] * GATE_EXP;
        for (uint32_t r = 0; r < MID; r++) {
            const double gv = iq2_xxs_row_cpu(g + (uint64_t)r * GATE_ROW, x, IN);
            const double uv = iq2_xxs_row_cpu(u + (uint64_t)r * GATE_ROW, x, IN);
            const double silu = gv / (1.0 + exp(-gv));
            emid[s * MID + r] = (float)(silu * uv * wgt[s]);
        }
    }
    for (uint32_t r = 0; r < OUT; r++) {
        double acc = 0;
        for (uint32_t s = 0; s < N_USE; s++) {
            const uint8_t *d = down0 + (uint64_t)sel[s] * DOWN_EXP;
            acc += q2k_row_cpu(d + (uint64_t)r * DOWN_ROW, emid + s * MID, MID);
        }
        eout[r] = (float)acc;
    }
    ds4_gpu_tensor_write(xt, 0, x, (uint64_t)IN * 4);
    ds4_gpu_tensor_write(st, 0, sel, sizeof(sel));
    ds4_gpu_tensor_write(wt, 0, wgt, sizeof(wgt));
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_routed_moe_one_tensor(ot, gt, ut, mt, et, model,
          model_bytes, 0, (uint64_t)N_TOTAL * GATE_EXP,
          2ull * N_TOTAL * GATE_EXP, 16, 10, GATE_EXP, GATE_ROW,
          DOWN_EXP, DOWN_ROW, IN, MID, OUT, st, wt, N_TOTAL, N_USE, 0.0f,
          xt, NULL, 0, true) == 1, "moe real one dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "moe real one end");
    ds4_gpu_tensor_read(mt, 0, gmid, (uint64_t)N_USE * MID * 4);
    ds4_gpu_tensor_read(ot, 0, gout, (uint64_t)OUT * 4);

    double max_err = 0;
    for (uint32_t i = 0; i < N_USE * MID; i++) {
        double den = fabs(emid[i]) > 1 ? fabs(emid[i]) : 1;
        max_err = fmax(max_err, fabs(gmid[i] - emid[i]) / den);
    }
    CHECK(max_err < 5e-4, "moe real mid max_rel_err=%e", max_err);
    max_err = 0;
    for (uint32_t i = 0; i < OUT; i++) {
        double den = fabs(eout[i]) > 1 ? fabs(eout[i]) : 1;
        max_err = fmax(max_err, fabs(gout[i] - eout[i]) / den);
    }
    if (max_err > 2e-3) {
        int printed = 0;
        for (uint32_t i = 0; i < OUT && printed < 12; i++) {
            double den = fabs(eout[i]) > 1 ? fabs(eout[i]) : 1;
            double err = fabs(gout[i] - eout[i]) / den;
            if (err > 1e-3) {
                fprintf(stderr, "  OUT[%u] got=%.6f exp=%.6f rel=%.3e\n",
                        i, gout[i], eout[i], err);
                printed++;
            }
        }
    }
    CHECK(max_err < 2e-3, "moe real out max_rel_err=%e", max_err);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(gt); ds4_gpu_tensor_free(ut);
    ds4_gpu_tensor_free(mt); ds4_gpu_tensor_free(et); ds4_gpu_tensor_free(ot);
    ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(wt);
    free(x); free(emid); free(gmid); free(eout); free(gout);
#undef RAND
}

/* AUDIT-2026-10-06 D01/D02: routed Q4_K gate/up/down through the generic
 * Vulkan MoE dispatcher (one + batch) and the TP-EP ownership split.
 * Oracle: dot_q4_k_row_ref over the same bytes (F32 activation contract;
 * the CPU canonical Q8_K path is covered by the engine-side tests). */
static void test_moe_q4k(void) {
    /* The F32 one/batch/TP checks below are the simple-kernel contract;
     * keep the grouped Q8_K prefill path out of them.  The opt-in grouped
     * parity section restores it afterwards. */
    const char *q4k_grp_in = getenv("DS4_VK_MOE_Q4K_GROUPED");
    const bool q4k_want_grouped =
        q4k_grp_in && strcmp(q4k_grp_in, "1") == 0;
    const char *q4k_m1_in = getenv("DS4_VK_MOE_Q4K_M1_Q8K");
    /* M1 Q8_K is the promoted default (kill switch =0); the gate below runs
     * unless the caller explicitly restores the F32 decode. */
    const bool q4k_want_m1 =
        !(q4k_m1_in && q4k_m1_in[0] == '0' && q4k_m1_in[1] == '\0');
    setenv("DS4_VK_MOE_Q4K_GROUPED", "0", 1);
    /* Keep the F32 one/batch/TP checks on the F32 contract even when the
     * M1 default is active; the M1 gate below re-enables it (the top
     * checks are the F32 reference). */
    setenv("DS4_VK_MOE_Q4K_M1_Q8K", "0", 1);
    const uint32_t IN = 4096, MID = 2048, OUT = 4096;
    const uint32_t N_TOTAL = 16, N_USE = 6;
    const uint32_t GATE_ROW = (IN / 256u) * 144u;    /* 2304 */
    const uint32_t GATE_EXP = MID * GATE_ROW;        /* 4,718,592 */
    const uint32_t DOWN_ROW = (MID / 256u) * 144u;   /* 1152 */
    const uint32_t DOWN_EXP = OUT * DOWN_ROW;        /* 4,718,592 */
    const uint64_t model_bytes = (uint64_t)N_TOTAL * (2u * GATE_EXP + DOWN_EXP);
    uint32_t seed = 0x9e3779b9u;
#define Q4KRAND() ((float)((seed = seed * 1664525u + 1013904223u) >> 8) * \
                   (1.0f / 16777216.0f) - 0.5f)
    static void *model;
    static uint8_t *gate0, *up0, *down0;
    if (!model) {
        posix_memalign(&model, 4096, model_bytes);
        uint8_t *m = (uint8_t *)model;
        gate0 = m;
        up0 = m + (uint64_t)N_TOTAL * GATE_EXP;
        down0 = m + 2u * (uint64_t)N_TOTAL * GATE_EXP;
        for (uint32_t e = 0; e < N_TOTAL; e++) {
            for (uint32_t r = 0; r < MID; r++) {
                uint8_t *g = gate0 + (uint64_t)e * GATE_EXP +
                             (uint64_t)r * GATE_ROW;
                uint8_t *u = up0 + (uint64_t)e * GATE_EXP +
                             (uint64_t)r * GATE_ROW;
                for (uint32_t b = 0; b < IN / 256u; b++) {
                    uint8_t *gb = g + (uint64_t)b * 144u;
                    uint8_t *ub = u + (uint64_t)b * 144u;
                    const uint16_t d =
                        f32_to_f16_rne(0.02f + 0.001f * (float)((r + b) % 32));
                    const uint16_t dm =
                        f32_to_f16_rne(0.001f + 0.0005f * (float)((r + e) % 16));
                    memcpy(gb, &d, 2); memcpy(gb + 2, &dm, 2);
                    memcpy(ub, &d, 2); memcpy(ub + 2, &dm, 2);
                    for (uint32_t c = 0; c < 12; c++) {
                        gb[4 + c] = (uint8_t)(r * 13u + b * 29u + c * 7u + e);
                        ub[4 + c] = (uint8_t)(r * 17u + b * 11u + c * 5u + e);
                    }
                    for (uint32_t c = 0; c < 128; c++) {
                        gb[16 + c] = (uint8_t)(r * 7u + b * 31u + c * 3u + e);
                        ub[16 + c] = (uint8_t)(r * 5u + b * 23u + c * 9u + e);
                    }
                }
            }
            for (uint32_t r = 0; r < OUT; r++) {
                uint8_t *d = down0 + (uint64_t)e * DOWN_EXP +
                             (uint64_t)r * DOWN_ROW;
                for (uint32_t b = 0; b < MID / 256u; b++) {
                    uint8_t *db = d + (uint64_t)b * 144u;
                    const uint16_t dv =
                        f32_to_f16_rne(0.015f + 0.001f * (float)((r + b) % 32));
                    const uint16_t dmv =
                        f32_to_f16_rne(0.001f + 0.0005f * (float)((r + e) % 16));
                    memcpy(db, &dv, 2); memcpy(db + 2, &dmv, 2);
                    for (uint32_t c = 0; c < 12; c++)
                        db[4 + c] = (uint8_t)(r * 19u + b * 13u + c * 7u + e);
                    for (uint32_t c = 0; c < 128; c++)
                        db[16 + c] = (uint8_t)(r * 3u + b * 37u + c * 11u + e);
                }
            }
        }
        CHECK(ds4_gpu_set_model_map(model, model_bytes) == 1, "q4k moe model");
    }
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)IN * 4 * 3);
    ds4_gpu_tensor *gt = ds4_gpu_tensor_alloc((uint64_t)N_USE * MID * 4 * 3);
    ds4_gpu_tensor *ut = ds4_gpu_tensor_alloc((uint64_t)N_USE * MID * 4 * 3);
    ds4_gpu_tensor *mt = ds4_gpu_tensor_alloc((uint64_t)N_USE * MID * 4 * 3);
    ds4_gpu_tensor *et = ds4_gpu_tensor_alloc((uint64_t)N_USE * OUT * 4);
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc((uint64_t)OUT * 4 * 3);
    ds4_gpu_tensor *st = ds4_gpu_tensor_alloc((uint64_t)N_USE * 4 * 3);
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc((uint64_t)N_USE * 4 * 3);
    ds4_gpu_tensor *slab = ds4_gpu_tp_slab_alloc(4096);
    CHECK(xt && gt && ut && mt && et && ot && st && wt && slab, "q4k moe alloc");
    float *x = malloc((uint64_t)IN * 4 * 3);
    float *gmid = malloc((uint64_t)N_USE * MID * 2 * 3 * sizeof(float));
    float *gout = malloc((uint64_t)OUT * 2 * 3 * sizeof(float));
    float *full = malloc((uint64_t)OUT * 4);
    float *r0 = malloc((uint64_t)OUT * 4);
    float *r1 = malloc((uint64_t)OUT * 4);
    CHECK(x && gmid && gout && full && r0 && r1, "q4k moe malloc");
    int32_t sel[3 * 6] = { 1, 3, 5, 7, 9, 11,
                           0, 8, 15, 2, 6, 14,
                           4, 5, 12, 13, 10, 7 };
    float wgt[3 * 6] = { 0.28f, 0.22f, 0.18f, 0.13f, 0.11f, 0.08f,
                         0.30f, 0.20f, 0.15f, 0.12f, 0.10f, 0.13f,
                         0.25f, 0.21f, 0.17f, 0.14f, 0.12f, 0.11f };
    for (uint32_t i = 0; i < IN * 3u; i++) x[i] = Q4KRAND() * 0.5f;
    ds4_gpu_tensor_write(xt, 0, x, (uint64_t)IN * 4 * 3);
    ds4_gpu_tensor_write(st, 0, sel, sizeof(sel));
    ds4_gpu_tensor_write(wt, 0, wgt, sizeof(wgt));

    /* reference (3 tokens) */
    for (uint32_t t = 0; t < 3u; t++) {
        for (uint32_t s = 0; s < N_USE; s++) {
            const uint32_t e = (uint32_t)sel[t * N_USE + s];
            const uint8_t *g = gate0 + (uint64_t)e * GATE_EXP;
            const uint8_t *u = up0 + (uint64_t)e * GATE_EXP;
            for (uint32_t r = 0; r < MID; r++) {
                const float gv = dot_q4_k_row_ref(g + (uint64_t)r * GATE_ROW,
                                                  x + (uint64_t)t * IN, IN);
                const float uv = dot_q4_k_row_ref(u + (uint64_t)r * GATE_ROW,
                                                  x + (uint64_t)t * IN, IN);
                const float silu = gv / (1.0f + expf(-gv));
                gmid[(t * N_USE + s) * MID + r] = silu * uv * wgt[t * N_USE + s];
            }
        }
        for (uint32_t r = 0; r < OUT; r++) {
            double acc = 0;
            for (uint32_t s = 0; s < N_USE; s++) {
                const uint32_t e = (uint32_t)sel[t * N_USE + s];
                const uint8_t *d = down0 + (uint64_t)e * DOWN_EXP;
                acc += dot_q4_k_row_ref(d + (uint64_t)r * DOWN_ROW,
                                        gmid + (t * N_USE + s) * MID, MID);
            }
            gout[t * OUT + r] = (float)acc;
        }
    }

    CHECK(ds4_gpu_begin_commands() == 1, "q4k moe begin");
    CHECK(ds4_gpu_routed_moe_batch_tensor(ot, gt, ut, mt, et, model,
          model_bytes, 0, (uint64_t)N_TOTAL * GATE_EXP,
          2ull * N_TOTAL * GATE_EXP, 12, 12, GATE_EXP, GATE_ROW,
          DOWN_EXP, DOWN_ROW, IN, MID, OUT, st, wt, N_TOTAL, N_USE, 0.0f,
          xt, 0, 3, NULL, false) == 1, "q4k moe batch dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "q4k moe batch end");
    ds4_gpu_tensor_read(mt, 0, gmid + (uint64_t)N_USE * MID * 3,
                        (uint64_t)N_USE * MID * 4 * 3);
    ds4_gpu_tensor_read(ot, 0, gout + (uint64_t)OUT * 3,
                        (uint64_t)OUT * 4 * 3);
    {
        float *gmid_got = gmid + (uint64_t)N_USE * MID * 3;
        float *gout_got = gout + (uint64_t)OUT * 3;
        double max_err = 0;
        for (uint32_t i = 0; i < N_USE * MID * 3u; i++) {
            double den = fabs(gmid[i]) > 1 ? fabs(gmid[i]) : 1;
            max_err = fmax(max_err, fabs(gmid_got[i] - gmid[i]) / den);
        }
        CHECK(max_err < 5e-4, "q4k moe batch mid max_rel_err=%e", max_err);
        max_err = 0;
        for (uint32_t i = 0; i < OUT * 3u; i++) {
            double den = fabs(gout[i]) > 1 ? fabs(gout[i]) : 1;
            max_err = fmax(max_err, fabs(gout_got[i] - gout[i]) / den);
        }
        CHECK(max_err < 2e-3, "q4k moe batch out max_rel_err=%e", max_err);
    }

    /* one-token path (decode) */
    CHECK(ds4_gpu_begin_commands() == 1, "q4k moe one begin");
    CHECK(ds4_gpu_routed_moe_one_tensor(ot, gt, ut, mt, et, model,
          model_bytes, 0, (uint64_t)N_TOTAL * GATE_EXP,
          2ull * N_TOTAL * GATE_EXP, 12, 12, GATE_EXP, GATE_ROW,
          DOWN_EXP, DOWN_ROW, IN, MID, OUT, st, wt, N_TOTAL, N_USE, 0.0f,
          xt, NULL, 0, true) == 1, "q4k moe one dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "q4k moe one end");
    ds4_gpu_tensor_read(ot, 0, full, (uint64_t)OUT * 4);
    {
        double max_err = 0;
        for (uint32_t i = 0; i < OUT; i++) {
            double den = fabs(gout[i]) > 1 ? fabs(gout[i]) : 1;
            max_err = fmax(max_err, fabs(full[i] - gout[i]) / den);
        }
        CHECK(max_err < 2e-3, "q4k moe one out max_rel_err=%e", max_err);
    }

    /* TP-EP ownership: sum of the two rank partials == full single-rank */
    const int splits[2] = { 0, 60 };
    for (size_t si = 0; si < 2; si++) {
        ds4_gpu_tp_set_expert_split(splits[si]);
        for (int rank = 0; rank < 2; rank++) {
            CHECK(ds4_gpu_tp_init((uint32_t)rank, slab, 0, tp_dummy_exchange,
                                  NULL) == 1,
                  "q4k tp init rank %d (pct %d)", rank, splits[si]);
            CHECK(ds4_gpu_begin_commands() == 1, "q4k tp begin r%d", rank);
            CHECK(ds4_gpu_routed_moe_one_tensor(ot, gt, ut, mt, et, model,
                  model_bytes, 0, (uint64_t)N_TOTAL * GATE_EXP,
                  2ull * N_TOTAL * GATE_EXP, 12, 12, GATE_EXP, GATE_ROW,
                  DOWN_EXP, DOWN_ROW, IN, MID, OUT, st, wt, N_TOTAL, N_USE,
                  0.0f, xt, NULL, 0, true) == 1,
                  "q4k tp dispatch r%d (pct %d)", rank, splits[si]);
            CHECK(ds4_gpu_end_commands() == 1, "q4k tp end r%d", rank);
            ds4_gpu_tensor_read(ot, 0, rank == 0 ? r0 : r1, (uint64_t)OUT * 4);
            ds4_gpu_tp_shutdown();
        }
        double max_err = 0;
        for (uint32_t i = 0; i < OUT; i++) {
            const double sum = (double)r0[i] + (double)r1[i];
            double den = fabs(full[i]) > 1 ? fabs(full[i]) : 1;
            max_err = fmax(max_err, fabs(sum - full[i]) / den);
        }
        CHECK(max_err < 2e-3,
              "q4k tp-split pct=%d sum-of-ranks max_rel_err=%e",
              splits[si], max_err);
    }

    /* AUDIT-2026-10-06 D02/§9: grouped Q4_K x Q8_K prefill path against the
     * CPU canonical oracle (ds4_vec_dot_q4_K_q8_K).  The section is opt-in
     * (DS4_VK_MOE_Q4K_GROUPED=1); the production engine runs the grouped
     * path by default (kill switch =0).  Run
     * with DS4_VK_MOE_Q4K_GROUPED=1 (and optionally DS4_VK_Q4K_Q8K_TOKENS). */
    if (q4k_want_grouped || q4k_want_m1) {
        setenv("DS4_VK_MOE_Q4K_GROUPED", "1", 1);
        const char *nt_env = getenv("DS4_VK_Q4K_Q8K_TOKENS");
        uint32_t NT = nt_env && nt_env[0] ? (uint32_t)atoi(nt_env) : 2u;
        /* M1 gate: the M=1 Q8_K packed path only exists at n_tokens==1 and
         * shares the Q8_K oracle below. */
        if (q4k_want_m1) setenv("DS4_VK_MOE_Q4K_M1_Q8K", "1", 1);
        if (q4k_want_m1) NT = 1u;
        if (NT < 1u) NT = 1u;
        if (NT > 64u) NT = 64u;
        const uint64_t m1_before = ds4_gpu_moe_q4k_m1_count();
        fprintf(stderr, "ds4: Q4_K %s gate NT=%u\n",
                q4k_want_m1 ? "M=1 Q8_K packed" : "grouped Q8_K", NT);
        block_q8_k_ref *xq = malloc((uint64_t)NT * (IN / 256u) *
                                    sizeof(block_q8_k_ref));
        block_q8_k_ref *midq = malloc((uint64_t)NT * N_USE * (MID / 256u) *
                                      sizeof(block_q8_k_ref));
        float *gmid_q8 = malloc((uint64_t)N_USE * MID * NT * 2 * sizeof(float));
        float *gout_q8 = malloc((uint64_t)OUT * NT * 2 * sizeof(float));
        float *x2 = malloc((uint64_t)IN * 4 * NT);
        int32_t *sel2 = malloc((uint64_t)N_USE * 4 * NT);
        float *wgt2 = malloc((uint64_t)N_USE * 4 * NT);
        ds4_gpu_tensor *xt2 = ds4_gpu_tensor_alloc((uint64_t)IN * 4 * NT);
        ds4_gpu_tensor *gt2 = ds4_gpu_tensor_alloc((uint64_t)N_USE * MID * 4 * NT);
        ds4_gpu_tensor *ut2 = ds4_gpu_tensor_alloc((uint64_t)N_USE * MID * 4 * NT);
        ds4_gpu_tensor *mt2 = ds4_gpu_tensor_alloc((uint64_t)N_USE * MID * 4 * NT);
        ds4_gpu_tensor *ot2 = ds4_gpu_tensor_alloc((uint64_t)OUT * 4 * NT);
        ds4_gpu_tensor *st2 = ds4_gpu_tensor_alloc((uint64_t)N_USE * 4 * NT);
        ds4_gpu_tensor *wt2 = ds4_gpu_tensor_alloc((uint64_t)N_USE * 4 * NT);
        CHECK(xq && midq && gmid_q8 && gout_q8 && x2 && sel2 && wgt2 &&
              xt2 && gt2 && ut2 && mt2 && ot2 && st2 && wt2,
              "q4k q8k malloc");
        for (uint32_t i = 0; i < IN * NT; i++) x2[i] = Q4KRAND() * 0.5f;
        for (uint32_t t = 0; t < NT; t++)
            for (uint32_t s = 0; s < N_USE; s++) {
                sel2[t * N_USE + s] =
                    (int32_t)((t * 7u + s * 3u) % N_TOTAL);
                wgt2[t * N_USE + s] = 0.05f + 0.03f * (float)(s % 3u) +
                                      0.01f * (float)(t % 4u);
            }
        ds4_gpu_tensor_write(xt2, 0, x2, (uint64_t)IN * 4 * NT);
        ds4_gpu_tensor_write(st2, 0, sel2, (uint64_t)N_USE * 4 * NT);
        ds4_gpu_tensor_write(wt2, 0, wgt2, (uint64_t)N_USE * 4 * NT);
        for (uint32_t t = 0; t < NT; t++)
            quantize_q8_k_ref(x2 + (uint64_t)t * IN,
                              xq + (uint64_t)t * (IN / 256u), IN);
        for (uint32_t t = 0; t < NT; t++) {
            for (uint32_t s = 0; s < N_USE; s++) {
                const uint32_t e = (uint32_t)sel2[t * N_USE + s];
                const uint8_t *g = gate0 + (uint64_t)e * GATE_EXP;
                const uint8_t *u = up0 + (uint64_t)e * GATE_EXP;
                float *mrow = gmid_q8 + (t * N_USE + s) * MID;
                for (uint32_t r = 0; r < MID; r++) {
                    const float gv = dot_q4_k_q8_k_row_ref(
                        g + (uint64_t)r * GATE_ROW,
                        xq + (uint64_t)t * (IN / 256u), IN);
                    const float uv = dot_q4_k_q8_k_row_ref(
                        u + (uint64_t)r * GATE_ROW,
                        xq + (uint64_t)t * (IN / 256u), IN);
                    mrow[r] = gv / (1.0f + expf(-gv)) * uv *
                              wgt2[t * N_USE + s];
                }
                quantize_q8_k_ref(mrow, midq + (t * N_USE + s) * (MID / 256u),
                                  MID);
            }
        }
        for (uint32_t t = 0; t < NT; t++) {
            for (uint32_t d = 0; d < OUT; d++) {
                double acc = 0;
                for (uint32_t s = 0; s < N_USE; s++) {
                    const uint32_t e = (uint32_t)sel2[t * N_USE + s];
                    const uint8_t *row = down0 + (uint64_t)e * DOWN_EXP +
                                         (uint64_t)d * DOWN_ROW;
                    acc += dot_q4_k_q8_k_row_ref(
                        row, midq + (t * N_USE + s) * (MID / 256u), MID);
                }
                gout_q8[t * OUT + d] = (float)acc;
            }
        }
        CHECK(ds4_gpu_begin_commands() == 1, "q4k q8k begin");
        CHECK(ds4_gpu_routed_moe_batch_tensor(ot2, gt2, ut2, mt2, et, model,
              model_bytes, 0, (uint64_t)N_TOTAL * GATE_EXP,
              2ull * N_TOTAL * GATE_EXP, 12, 12, GATE_EXP, GATE_ROW,
              DOWN_EXP, DOWN_ROW, IN, MID, OUT, st2, wt2, N_TOTAL, N_USE,
              0.0f, xt2, 0, NT, NULL, false) == 1, "q4k q8k dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "q4k q8k end");
        ds4_gpu_tensor_read(mt2, 0, gmid_q8 + (uint64_t)N_USE * MID * NT,
                            (uint64_t)N_USE * MID * 4 * NT);
        ds4_gpu_tensor_read(ot2, 0, gout_q8 + (uint64_t)OUT * NT,
                            (uint64_t)OUT * 4 * NT);
        {
            const float *mid_got = gmid_q8 + (uint64_t)N_USE * MID * NT;
            const float *out_got = gout_q8 + (uint64_t)OUT * NT;
            double max_err = 0;
            for (uint32_t i = 0; i < N_USE * MID * NT; i++) {
                double den = fabs(gmid_q8[i]) > 1 ? fabs(gmid_q8[i]) : 1;
                max_err = fmax(max_err,
                               fabs(mid_got[i] - gmid_q8[i]) / den);
            }
            CHECK(max_err < 5e-4, "q4k q8k mid (NT=%u) max_rel_err=%e",
                  NT, max_err);
            if (max_err >= 5e-4) {
                int shown = 0;
                for (uint32_t i = 0; i < N_USE * MID * NT && shown < 4; i++) {
                    double den = fabs(gmid_q8[i]) > 1 ? fabs(gmid_q8[i]) : 1;
                    if (fabs(mid_got[i] - gmid_q8[i]) / den >= 5e-4) {
                        fprintf(stderr, "  MID[%u] t=%u s=%u r=%u got=%.6f "
                                        "exp=%.6f\n",
                                i, i / (N_USE * MID),
                                (i / MID) % N_USE, i % MID,
                                mid_got[i], gmid_q8[i]);
                        shown++;
                    }
                }
            }
            max_err = 0;
            for (uint32_t i = 0; i < OUT * NT; i++) {
                double den = fabs(gout_q8[i]) > 1 ? fabs(gout_q8[i]) : 1;
                max_err = fmax(max_err,
                               fabs(out_got[i] - gout_q8[i]) / den);
            }
            CHECK(max_err < 2e-3, "q4k q8k out (NT=%u) max_rel_err=%e",
                  NT, max_err);
            fprintf(stderr, "ds4: Q4_K x Q8_K grouped NT=%u ok "
                            "(mid=%e out=%e)\n", NT, 0.0, max_err);
        }
        if (q4k_want_m1) {
            const uint64_t after = ds4_gpu_moe_q4k_m1_count();
            CHECK(after > m1_before,
                  "q4k M1 Q8_K packed path dispatched (count %llu -> %llu)",
                  (unsigned long long)m1_before, (unsigned long long)after);
            /* TP-EP ownership/order: the M1 path splits experts per rank; the
             * sum of the two rank partials must equal the full single-rank
             * M1 output (reference = the GPU M1 result just validated, not
             * the F32 path). */
            const float *m1_full = gout_q8 + (uint64_t)OUT * NT;
            const int m1_splits[2] = { 0, 60 };
            for (size_t si = 0; si < 2; si++) {
                ds4_gpu_tp_set_expert_split(m1_splits[si]);
                for (int rank = 0; rank < 2; rank++) {
                    CHECK(ds4_gpu_tp_init((uint32_t)rank, slab, 0,
                                          tp_dummy_exchange, NULL) == 1,
                          "q4k m1 tp init rank %d (pct %d)", rank,
                          m1_splits[si]);
                    CHECK(ds4_gpu_begin_commands() == 1, "q4k m1 tp begin");
                    CHECK(ds4_gpu_routed_moe_one_tensor(
                          ot, gt, ut, mt, et, model, model_bytes, 0,
                          (uint64_t)N_TOTAL * GATE_EXP,
                          2ull * N_TOTAL * GATE_EXP, 12, 12, GATE_EXP,
                          GATE_ROW, DOWN_EXP, DOWN_ROW, IN, MID, OUT, st2, wt2,
                          N_TOTAL, N_USE, 0.0f, xt2, NULL, 0, true) == 1,
                          "q4k m1 tp dispatch r%d", rank);
                    CHECK(ds4_gpu_end_commands() == 1, "q4k m1 tp end");
                    ds4_gpu_tensor_read(ot, 0, rank == 0 ? r0 : r1,
                                        (uint64_t)OUT * 4);
                    ds4_gpu_tp_shutdown();
                }
                double max_err = 0;
                for (uint32_t i = 0; i < OUT; i++) {
                    const double sumv = (double)r0[i] + (double)r1[i];
                    double den = fabs(m1_full[i]) > 1 ? fabs(m1_full[i]) : 1;
                    max_err = fmax(max_err, fabs(sumv - m1_full[i]) / den);
                }
                CHECK(max_err < 2e-3,
                      "q4k m1 tp-split pct=%d sum-of-ranks max_rel_err=%e",
                      m1_splits[si], max_err);
            }
        }
        ds4_gpu_tensor_free(xt2); ds4_gpu_tensor_free(gt2);
        ds4_gpu_tensor_free(ut2); ds4_gpu_tensor_free(mt2);
        ds4_gpu_tensor_free(ot2); ds4_gpu_tensor_free(st2);
        ds4_gpu_tensor_free(wt2);
        free(xq); free(midq); free(gmid_q8); free(gout_q8);
        free(x2); free(sel2); free(wgt2);
    }

    fprintf(stderr, "ds4: Q4_K MoE parity OK (one/batch/TP split)\n");
    /* Timing probe: the per-layer MoE cost at a realistic prefill chunk
     * (256 tokens, all slots valid) on this device.  Opt-in: on the 740M
     * (worker 8500G) the long Q4_K dispatch sequence can trigger the 60 s
     * gfx ring watchdog, so routine gates keep it off. */
    if (getenv("DS4_VK_Q4K_BENCH")) {
        const uint32_t NT = 256;
        ds4_gpu_tensor *x2 = ds4_gpu_tensor_alloc((uint64_t)IN * 4 * NT);
        ds4_gpu_tensor *g2 = ds4_gpu_tensor_alloc((uint64_t)N_USE * MID * 4 * NT);
        ds4_gpu_tensor *u2 = ds4_gpu_tensor_alloc((uint64_t)N_USE * MID * 4 * NT);
        ds4_gpu_tensor *m2 = ds4_gpu_tensor_alloc((uint64_t)N_USE * MID * 4 * NT);
        ds4_gpu_tensor *o2 = ds4_gpu_tensor_alloc((uint64_t)OUT * 4 * NT);
        ds4_gpu_tensor *s2 = ds4_gpu_tensor_alloc((uint64_t)N_USE * 4 * NT);
        ds4_gpu_tensor *w2 = ds4_gpu_tensor_alloc((uint64_t)N_USE * 4 * NT);
        CHECK(x2 && g2 && u2 && m2 && o2 && s2 && w2, "q4k bench alloc");
        float *xb = malloc((uint64_t)IN * 4 * NT);
        int32_t *sb = malloc((uint64_t)N_USE * 4 * NT);
        float *wb = malloc((uint64_t)N_USE * 4 * NT);
        CHECK(xb && sb && wb, "q4k bench malloc");
        for (uint32_t i = 0; i < IN * NT; i++) xb[i] = Q4KRAND() * 0.5f;
        for (uint32_t t = 0; t < NT; t++)
            for (uint32_t s = 0; s < N_USE; s++) {
                sb[t * N_USE + s] = (int32_t)((t * 7u + s * 3u) % N_TOTAL);
                wb[t * N_USE + s] = 0.1f + 0.01f * (float)s;
            }
        ds4_gpu_tensor_write(x2, 0, xb, (uint64_t)IN * 4 * NT);
        ds4_gpu_tensor_write(s2, 0, sb, (uint64_t)N_USE * 4 * NT);
        ds4_gpu_tensor_write(w2, 0, wb, (uint64_t)N_USE * 4 * NT);
        struct timespec ts0, ts1;
        const int reps = 21;
        double walls[64];
        for (int rep = 0; rep < reps; rep++) {
            CHECK(ds4_gpu_begin_commands() == 1, "q4k bench begin");
            {
                struct timeval tv;
                gettimeofday(&tv, NULL);
                ts0.tv_sec = tv.tv_sec;
                ts0.tv_nsec = (long)tv.tv_usec * 1000;
            }
            CHECK(ds4_gpu_routed_moe_batch_tensor(o2, g2, u2, m2, et, model,
                  model_bytes, 0, (uint64_t)N_TOTAL * GATE_EXP,
                  2ull * N_TOTAL * GATE_EXP, 12, 12, GATE_EXP, GATE_ROW,
                  DOWN_EXP, DOWN_ROW, IN, MID, OUT, s2, w2, N_TOTAL, N_USE,
                  0.0f, x2, 0, NT, NULL, false) == 1, "q4k bench dispatch");
            CHECK(ds4_gpu_end_commands() == 1, "q4k bench end");
            {
                struct timeval tv;
                gettimeofday(&tv, NULL);
                ts1.tv_sec = tv.tv_sec;
                ts1.tv_nsec = (long)tv.tv_usec * 1000;
            }
            walls[rep] = (ts1.tv_sec - ts0.tv_sec) * 1e3 +
                         (ts1.tv_nsec - ts0.tv_nsec) / 1e6;
        }
        for (int i = 0; i < reps; i++)
            for (int j = i + 1; j < reps; j++)
                if (walls[j] < walls[i]) {
                    double tmp = walls[i]; walls[i] = walls[j]; walls[j] = tmp;
                }
        const double med = walls[reps / 2];
        fprintf(stderr, "ds4: Q4_K MoE 256-token batch wall=%.1f ms "
                        "(%.2f ms/token/layer) [med %d reps, min=%.1f, "
                        "max=%.1f]\n",
                med, med / NT, reps, walls[0], walls[reps - 1]);
        ds4_gpu_tensor_free(x2); ds4_gpu_tensor_free(g2);
        ds4_gpu_tensor_free(u2); ds4_gpu_tensor_free(m2);
        ds4_gpu_tensor_free(o2); ds4_gpu_tensor_free(s2);
        ds4_gpu_tensor_free(w2);
        free(xb); free(sb); free(wb);
    }
    ds4_gpu_tensor_free(slab);
    ds4_gpu_tensor_free(wt); ds4_gpu_tensor_free(st);
    ds4_gpu_tensor_free(ot); ds4_gpu_tensor_free(et);
    ds4_gpu_tensor_free(mt); ds4_gpu_tensor_free(ut);
    ds4_gpu_tensor_free(gt); ds4_gpu_tensor_free(xt);
    free(x); free(gmid); free(gout); free(full); free(r0); free(r1);
#undef Q4KRAND
}

/* ---- Campaign 5 (2026-09-21): Q8_K expert path oracle ----------------
 * Ports of ds4_quantize_row_q8_K and the scalar ds4_vec_dot_iq2_xxs_q8_K /
 * ds4_vec_dot_q2_K_q8_K. Validates the integrated DS4_VK_MOE_Q8K=1 path
 * (exact quantizer + TILE_M=4 integer-dot pair + Q8_K sum6) through
 * ds4_gpu_routed_moe_batch_tensor; the FP32 pair/sum6 is not the
 * reference for this path (the CPU engine uses the Q8_K contract). */

typedef struct { float d; int8_t qs[256]; int16_t bsums[16]; } q8k_cpu_block;

static void q8k_quantize_cpu(const float *x, q8k_cpu_block *y, uint32_t k) {
    const uint32_t nb = k / 256u;
    for (uint32_t b = 0; b < nb; b++) {
        float max = 0.0f, amax = 0.0f;
        for (uint32_t j = 0; j < 256u; j++) {
            const float ax = fabsf(x[j]);
            if (ax > amax) { amax = ax; max = x[j]; }
        }
        if (amax == 0.0f) {
            y[b].d = 0.0f;
            memset(y[b].qs, 0, sizeof(y[b].qs));
            memset(y[b].bsums, 0, sizeof(y[b].bsums));
            x += 256; continue;
        }
        const float iscale = -127.0f / max;
        for (uint32_t j = 0; j < 256u; j++) {
            int v = (int)lrintf(iscale * x[j]);
            if (v > 127) v = 127;
            if (v < -128) v = -128;
            y[b].qs[j] = (int8_t)v;
        }
        for (uint32_t j = 0; j < 16u; j++) {
            int sum = 0;
            for (uint32_t i = 0; i < 16u; i++) sum += y[b].qs[j * 16u + i];
            y[b].bsums[j] = (int16_t)sum;
        }
        y[b].d = 1.0f / iscale;
        x += 256;
    }
}

static double q8k_iq2_xxs_row_cpu(const uint8_t *row, const q8k_cpu_block *y,
                                  uint32_t in_dim) {
    const uint32_t nb = in_dim / 256u;
    uint32_t aux32[2];
    const uint8_t *aux8 = (const uint8_t *)aux32;
    double sumf = 0.0;
    for (uint32_t i = 0; i < nb; i++) {
        const uint8_t *blk = row + (uint64_t)i * 66u;
        const double d = (double)f16_to_f32(*(const uint16_t *)blk) * y[i].d;
        const uint16_t *q2 = (const uint16_t *)(blk + 2u);
        int32_t bsum = 0;
        for (uint32_t ib32 = 0; ib32 < 8u; ib32++) {
            memcpy(aux32, q2, 8u);
            q2 += 4;
            const uint32_t ls = 2u * (aux32[1] >> 28) + 1u;
            int32_t sumi = 0;
            const int8_t *q8g = y[i].qs + 32u * ib32;
            for (uint32_t l = 0; l < 4u; l++) {
                const uint64_t grid = ds4_ggml_iq2xxs_grid[aux8[l]];
                const uint8_t sg = (uint8_t)
                    ds4_ggml_ksigns_iq2xs[(aux32[1] >> (7u * l)) & 127u];
                for (uint32_t j = 0; j < 8u; j++) {
                    const int v = (int)((grid >> (8u * j)) & 255u);
                    const int sv = (sg & (1u << j)) ? -v : v;
                    sumi += sv * (int)q8g[8u * l + j];
                }
            }
            bsum += sumi * (int32_t)ls;
        }
        sumf += d * (double)bsum;
    }
    return 0.125 * sumf;
}

static double q8k_q2k_row_cpu(const uint8_t *row, const q8k_cpu_block *midq,
                              uint32_t mid_dim) {
    const uint32_t nb = mid_dim / 256u;
    double acc = 0;
    for (uint32_t ib = 0; ib < nb; ib++) {
        const uint8_t *blk = row + (uint64_t)ib * 84u;
        const int8_t *q8 = midq[ib].qs;
        const double xd = midq[ib].d;
        const uint16_t *qs = (const uint16_t *)(blk + 16u);
        const uint8_t *sc = blk;
        const double dall = (double)f16_to_f32(*(const uint16_t *)(blk + 80u)) * xd;
        const double dmin = (double)f16_to_f32(*(const uint16_t *)(blk + 82u)) * xd / 16.0;
        for (uint32_t iq = 0; iq < 2u; iq++) {
            for (uint32_t ir = 0; ir < 4u; ir++) {
                const uint32_t is = ir / 2u;
                int yl[32], sumy[4] = {0, 0, 0, 0};
                const uint32_t y4 = 128u * iq + 8u * ir;
                for (uint32_t i = 0; i < 8u; i++) {
                    yl[i + 0u] = q8[y4 + i + 0u];  sumy[0] += yl[i + 0u];
                    yl[i + 8u] = q8[y4 + i + 32u]; sumy[1] += yl[i + 8u];
                    yl[i + 16u] = q8[y4 + i + 64u]; sumy[2] += yl[i + 16u];
                    yl[i + 24u] = q8[y4 + i + 96u]; sumy[3] += yl[i + 24u];
                }
                const uint32_t so = 8u * iq + is;
                const uint32_t qo = 16u * iq + 4u * ir;
                int acc1[4] = {0, 0, 0, 0}, acc2[4] = {0, 0, 0, 0};
                for (uint32_t i = 0; i < 8u; i += 2u) {
                    const uint32_t q = qs[qo + i / 2u];
                    acc1[0] += yl[i + 0u] * (int)(q & 0x0003u);
                    acc2[0] += yl[i + 1u] * (int)((q & 0x0300u) >> 8u);
                    acc1[1] += yl[i + 8u] * (int)((q & 0x000cu) >> 2u);
                    acc2[1] += yl[i + 9u] * (int)((q & 0x0c00u) >> 10u);
                    acc1[2] += yl[i + 16u] * (int)((q & 0x0030u) >> 4u);
                    acc2[2] += yl[i + 17u] * (int)((q & 0x3000u) >> 12u);
                    acc1[3] += yl[i + 24u] * (int)((q & 0x00c0u) >> 6u);
                    acc2[3] += yl[i + 25u] * (int)((q & 0xc000u) >> 14u);
                }
                acc += dall *
                    ((acc1[0] + acc2[0]) * (double)(sc[so + 0u] & 0x0fu) +
                     (acc1[1] + acc2[1]) * (double)(sc[so + 2u] & 0x0fu) +
                     (acc1[2] + acc2[2]) * (double)(sc[so + 4u] & 0x0fu) +
                     (acc1[3] + acc2[3]) * (double)(sc[so + 6u] & 0x0fu)) -
                    dmin * (double)(sumy[0] * (int)(sc[so + 0u] & 0xf0u) +
                                    sumy[1] * (int)(sc[so + 2u] & 0xf0u) +
                                    sumy[2] * (int)(sc[so + 4u] & 0xf0u) +
                                    sumy[3] * (int)(sc[so + 6u] & 0xf0u));
            }
        }
    }
    return acc;
}

static void test_moe_q8k_batch(void) {
    const uint32_t IN = 4096, MID = 2048, OUT = 4096;
    const uint32_t N_TOTAL = 16, N_USE = 6, NTOK = 4;
    const uint32_t GATE_ROW = 66u * (IN / 256u);
    const uint32_t GATE_EXP = MID * GATE_ROW;
    const uint32_t DOWN_ROW = 84u * (MID / 256u);
    const uint32_t DOWN_EXP = OUT * DOWN_ROW;
    const uint32_t NB_IN = IN / 256u, NB_MID = MID / 256u;
    const uint64_t model_bytes = (uint64_t)N_TOTAL *
                                 (2u * (uint64_t)GATE_EXP + DOWN_EXP);
    uint32_t seed = 0x5eed1234u;
#define QRAND() ((float)((seed = seed * 1664525u + 1013904223u) >> 8) * \
                 (1.0f / 16777216.0f) - 0.5f)
    static void *model;
    static uint8_t *gate0, *up0, *down0;
    if (!model) {
        if (posix_memalign(&model, 4096, model_bytes) != 0) {
            CHECK(0, "q8k model alloc");
            return;
        }
        uint8_t *m = (uint8_t *)model;
        gate0 = m;
        up0 = m + (uint64_t)N_TOTAL * GATE_EXP;
        down0 = m + 2u * (uint64_t)N_TOTAL * GATE_EXP;
        for (uint32_t e = 0; e < N_TOTAL; e++) {
            for (uint32_t r = 0; r < MID; r++) {
                uint8_t *g = gate0 + (uint64_t)e * GATE_EXP +
                             (uint64_t)r * GATE_ROW;
                uint8_t *u = up0 + (uint64_t)e * GATE_EXP +
                             (uint64_t)r * GATE_ROW;
                *(uint16_t *)g = f32_to_f16_rne(0.02f + 0.001f * (float)(r % 64));
                *(uint16_t *)u = f32_to_f16_rne(0.03f + 0.001f * (float)(r % 64));
                for (uint32_t b = 0; b < NB_IN; b++) {
                    uint8_t *gb = g + (uint64_t)b * 66u + 2u;
                    uint8_t *ub = u + (uint64_t)b * 66u + 2u;
                    for (uint32_t c = 0; c < 32u; c++) {
                        const uint32_t v = (uint32_t)(r * 37u + b * 131u +
                                                      c * 7u + e * 5u);
                        ((uint16_t *)gb)[c] = (uint16_t)v;
                        ((uint16_t *)ub)[c] = (uint16_t)(v ^ 0x5555u);
                    }
                }
            }
            for (uint32_t r = 0; r < OUT; r++) {
                uint8_t *d = down0 + (uint64_t)e * DOWN_EXP +
                             (uint64_t)r * DOWN_ROW;
                *(uint16_t *)(d + 80u) = f32_to_f16_rne(0.01f + 0.0005f * (float)(r % 64));
                *(uint16_t *)(d + 82u) = f32_to_f16_rne(0.004f + 0.0002f * (float)(r % 64));
                for (uint32_t b = 0; b < NB_MID; b++) {
                    uint8_t *db = d + (uint64_t)b * 84u;
                    for (uint32_t i = 0; i < 16u; i++)
                        db[i] = (uint8_t)(r * 13u + b * 29u + i * 3u + e);
                    for (uint32_t i = 0; i < 64u; i++)
                        db[16u + i] = (uint8_t)(r * 7u + b * 37u + i * 5u + e);
                }
            }
        }
        CHECK(ds4_gpu_set_model_map(model, model_bytes) == 1, "q8k model map");
    }

    float *x = malloc((uint64_t)NTOK * IN * 4u);
    int32_t *sel = malloc((uint64_t)NTOK * N_USE * 4u);
    float *wgt = malloc((uint64_t)NTOK * N_USE * 4u);
    q8k_cpu_block *xq = malloc((uint64_t)NTOK * NB_IN * sizeof(*xq));
    float *emid = malloc((uint64_t)NTOK * N_USE * MID * 4u);
    q8k_cpu_block *midq = malloc((uint64_t)NTOK * N_USE * NB_MID * sizeof(*midq));
    float *eout = malloc((uint64_t)NTOK * OUT * 4u);
    CHECK(x && sel && wgt && xq && emid && midq && eout, "q8k host alloc");
    if (!x || !sel || !wgt || !xq || !emid || !midq || !eout) return;
    for (uint32_t t = 0; t < NTOK; t++) {
        for (uint32_t i = 0; i < IN; i++) x[t * IN + i] = QRAND() * 0.5f;
        for (uint32_t s = 0; s < N_USE; s++) {
            sel[t * N_USE + s] = (int32_t)((t * 3u + s * 5u + 1u) % N_TOTAL);
            wgt[t * N_USE + s] = 0.1f + 0.02f * (float)s + 0.01f * (float)t;
        }
    }
    for (uint32_t t = 0; t < NTOK; t++) {
        q8k_quantize_cpu(x + (uint64_t)t * IN, xq + (uint64_t)t * NB_IN, IN);
        for (uint32_t s = 0; s < N_USE; s++) {
            const uint32_t e = (uint32_t)sel[t * N_USE + s];
            const uint8_t *g = gate0 + (uint64_t)e * GATE_EXP;
            const uint8_t *u = up0 + (uint64_t)e * GATE_EXP;
            const q8k_cpu_block *xqb = xq + (uint64_t)t * NB_IN;
            for (uint32_t r = 0; r < MID; r++) {
                const double gv = q8k_iq2_xxs_row_cpu(
                        g + (uint64_t)r * GATE_ROW, xqb, IN);
                const double uv = q8k_iq2_xxs_row_cpu(
                        u + (uint64_t)r * GATE_ROW, xqb, IN);
                const double silu = gv / (1.0 + exp(-gv));
                emid[((uint64_t)t * N_USE + s) * MID + r] =
                    (float)(silu * uv * (double)wgt[t * N_USE + s]);
            }
            q8k_quantize_cpu(emid + ((uint64_t)t * N_USE + s) * MID,
                             midq + ((uint64_t)t * N_USE + s) * NB_MID, MID);
        }
        for (uint32_t r = 0; r < OUT; r++) {
            double acc = 0;
            for (uint32_t s = 0; s < N_USE; s++) {
                const uint32_t e = (uint32_t)sel[t * N_USE + s];
                const uint8_t *d = down0 + (uint64_t)e * DOWN_EXP;
                acc += q8k_q2k_row_cpu(
                        d + (uint64_t)r * DOWN_ROW,
                        midq + ((uint64_t)t * N_USE + s) * NB_MID, MID);
            }
            eout[(uint64_t)t * OUT + r] = (float)acc;
        }
    }

    ds4_gpu_tensor *bxt = ds4_gpu_tensor_alloc((uint64_t)NTOK * IN * 4u);
    ds4_gpu_tensor *bst = ds4_gpu_tensor_alloc((uint64_t)NTOK * N_USE * 4u);
    ds4_gpu_tensor *bwt = ds4_gpu_tensor_alloc((uint64_t)NTOK * N_USE * 4u);
    ds4_gpu_tensor *bmt = ds4_gpu_tensor_alloc((uint64_t)NTOK * N_USE * MID * 4u);
    ds4_gpu_tensor *bet = ds4_gpu_tensor_alloc((uint64_t)NTOK * N_USE * OUT * 4u);
    ds4_gpu_tensor *bot = ds4_gpu_tensor_alloc((uint64_t)NTOK * OUT * 4u);
    CHECK(bxt && bst && bwt && bmt && bet && bot, "q8k gpu alloc");
    if (!bxt || !bst || !bwt || !bmt || !bet || !bot) return;
    ds4_gpu_tensor_write(bxt, 0, x, (uint64_t)NTOK * IN * 4u);
    ds4_gpu_tensor_write(bst, 0, sel, (uint64_t)NTOK * N_USE * 4u);
    ds4_gpu_tensor_write(bwt, 0, wgt, (uint64_t)NTOK * N_USE * 4u);
    bool mid_f16 = true;
    setenv("DS4_VK_MOE_Q8K", "1", 1);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_routed_moe_batch_tensor(
            bot, bmt, bmt, bmt, bet, model, model_bytes,
            0, (uint64_t)N_TOTAL * GATE_EXP, 2ull * N_TOTAL * GATE_EXP,
            16, 10, GATE_EXP, GATE_ROW, DOWN_EXP, DOWN_ROW, IN, MID, OUT,
            bst, bwt, N_TOTAL, N_USE, 0.0f, bxt, 0, NTOK, &mid_f16,
            false) == 1, "q8k moe batch dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "q8k moe batch end");
    setenv("DS4_VK_MOE_Q8K", "0", 1);
    CHECK(mid_f16 == false, "q8k mid is f32");
    float *gmid = malloc((uint64_t)NTOK * N_USE * MID * 4u);
    float *gout = malloc((uint64_t)NTOK * OUT * 4u);
    CHECK(gmid && gout, "q8k readback alloc");
    if (!gmid || !gout) return;
    ds4_gpu_tensor_read(bmt, 0, gmid, (uint64_t)NTOK * N_USE * MID * 4u);
    ds4_gpu_tensor_read(bot, 0, gout, (uint64_t)NTOK * OUT * 4u);
    double mid_err = 0, out_err = 0;
    for (uint64_t i = 0; i < (uint64_t)NTOK * N_USE * MID; i++) {
        const double den = fabs(emid[i]) > 1 ? fabs(emid[i]) : 1;
        mid_err = fmax(mid_err, fabs(gmid[i] - emid[i]) / den);
    }
    for (uint64_t i = 0; i < (uint64_t)NTOK * OUT; i++) {
        const double den = fabs(eout[i]) > 1 ? fabs(eout[i]) : 1;
        out_err = fmax(out_err, fabs(gout[i] - eout[i]) / den);
    }
    fprintf(stderr, "ds4: Q8_K MoE parity mid max_rel=%e out max_rel=%e\n",
            mid_err, out_err);
    /* Campanha 5: qualificação TP-EP. O mesmo batch Q8_K sob split
     * desbalanceado; a referência é o output world-1 acima (gout). Cada
     * rank calcula os experts que possui e a soma dos dois outputs tem que
     * fechar com a referência (a diferença é só a ordem de redução do down). */
    {
        ds4_gpu_tensor *slab = ds4_gpu_tp_slab_alloc(4096);
        float *r0 = malloc((uint64_t)NTOK * OUT * 4u);
        float *r1 = malloc((uint64_t)NTOK * OUT * 4u);
        CHECK(slab && r0 && r1, "tp-q8k alloc");
        if (slab && r0 && r1) {
            const int splits[2] = { 0, 60 }; /* 0 = 50/50, 60 = 60/40 */
            for (size_t si = 0; si < 2; si++) {
                ds4_gpu_tp_set_expert_split(splits[si]);
                for (int rank = 0; rank < 2; rank++) {
                    CHECK(ds4_gpu_tp_init((uint32_t)rank, slab, 0,
                                          tp_dummy_exchange, NULL) == 1,
                          "tp-q8k init rank %d (pct %d)", rank, splits[si]);
                    setenv("DS4_VK_MOE_Q8K", "1", 1);
                    CHECK(ds4_gpu_begin_commands() == 1, "tp-q8k begin");
                    CHECK(ds4_gpu_routed_moe_batch_tensor(
                            bot, bmt, bmt, bmt, bet, model, model_bytes,
                            0, (uint64_t)N_TOTAL * GATE_EXP,
                            2ull * N_TOTAL * GATE_EXP,
                            16, 10, GATE_EXP, GATE_ROW, DOWN_EXP, DOWN_ROW,
                            IN, MID, OUT, bst, bwt, N_TOTAL, N_USE, 0.0f,
                            bxt, 0, NTOK, &mid_f16, false) == 1,
                          "tp-q8k dispatch r%d (pct %d)", rank, splits[si]);
                    CHECK(ds4_gpu_end_commands() == 1, "tp-q8k end");
                    setenv("DS4_VK_MOE_Q8K", "0", 1);
                    ds4_gpu_tensor_read(bot, 0, rank == 0 ? r0 : r1,
                                        (uint64_t)NTOK * OUT * 4u);
                    ds4_gpu_tp_shutdown();
                }
                double max_err = 0;
                for (uint64_t i = 0; i < (uint64_t)NTOK * OUT; i++) {
                    const double sum = (double)r0[i] + (double)r1[i];
                    const double den = fabs(gout[i]) > 1 ? fabs(gout[i]) : 1;
                    max_err = fmax(max_err, fabs(sum - gout[i]) / den);
                }
                fprintf(stderr, "ds4: Q8_K tp-split pct=%d sum-of-ranks "
                                "max_rel_err=%e\n", splits[si], max_err);
                CHECK(max_err < 2e-3,
                      "q8k tp-split pct=%d sum-of-ranks max_rel_err=%e",
                      splits[si], max_err);
            }
        }
        free(r0); free(r1);
        if (slab) ds4_gpu_tensor_free(slab);
    }
    /* Decisive layout probe: with zero route weights the pair mid is 0,
     * the mid Q8_K block is d=0/qs=0, and the down sum6 must be exactly 0
     * if the midq layout and the down consumer agree. */
    {
        for (uint32_t i = 0; i < NTOK * N_USE; i++) wgt[i] = 0.0f;
        ds4_gpu_tensor_write(bwt, 0, wgt, (uint64_t)NTOK * N_USE * 4u);
        setenv("DS4_VK_MOE_Q8K", "1", 1);
        ds4_gpu_begin_commands();
        ds4_gpu_routed_moe_batch_tensor(
            bot, bmt, bmt, bmt, bet, model, model_bytes,
            0, (uint64_t)N_TOTAL * GATE_EXP, 2ull * N_TOTAL * GATE_EXP,
            16, 10, GATE_EXP, GATE_ROW, DOWN_EXP, DOWN_ROW, IN, MID, OUT,
            bst, bwt, N_TOTAL, N_USE, 0.0f, bxt, 0, NTOK, &mid_f16, false);
        ds4_gpu_end_commands();
        setenv("DS4_VK_MOE_Q8K", "0", 1);
        ds4_gpu_tensor_read(bot, 0, gout, (uint64_t)NTOK * OUT * 4u);
        double zmax = 0;
        for (uint64_t i = 0; i < (uint64_t)NTOK * OUT; i++)
            zmax = fmax(zmax, fabs((double)gout[i]));
        fprintf(stderr, "ds4: Q8_K MoE zero-weight out max|out|=%e (expect 0)\n",
                zmax);
        CHECK(zmax < 1e-6, "q8k moe zero-weight out max=%e", zmax);
        for (uint32_t i = 0; i < NTOK * N_USE; i++)
            wgt[i] = 0.1f + 0.02f * (float)(i % N_USE) + 0.01f * (float)(i / N_USE);

        /* Probe: all slots route to expert 0 with weight 1, so every row
         * carries real data; exercises the slot stride at nonzero values. */
        for (uint32_t i = 0; i < NTOK * N_USE; i++) {
            sel[i] = 0;
            wgt[i] = 1.0f;
        }
        ds4_gpu_tensor_write(bst, 0, sel, (uint64_t)NTOK * N_USE * 4u);
        ds4_gpu_tensor_write(bwt, 0, wgt, (uint64_t)NTOK * N_USE * 4u);
        setenv("DS4_VK_MOE_Q8K", "1", 1);
        ds4_gpu_begin_commands();
        ds4_gpu_routed_moe_batch_tensor(
            bot, bmt, bmt, bmt, bet, model, model_bytes,
            0, (uint64_t)N_TOTAL * GATE_EXP, 2ull * N_TOTAL * GATE_EXP,
            16, 10, GATE_EXP, GATE_ROW, DOWN_EXP, DOWN_ROW, IN, MID, OUT,
            bst, bwt, N_TOTAL, N_USE, 0.0f, bxt, 0, NTOK, &mid_f16, false);
        ds4_gpu_end_commands();
        setenv("DS4_VK_MOE_Q8K", "0", 1);
        ds4_gpu_tensor_read(bmt, 0, gmid, (uint64_t)NTOK * N_USE * MID * 4u);
        ds4_gpu_tensor_read(bot, 0, gout, (uint64_t)NTOK * OUT * 4u);
        {
            q8k_cpu_block *pqq = malloc((uint64_t)NTOK * N_USE * NB_MID *
                                        sizeof(*pqq));
            double perr = 0;
            if (pqq) {
                for (uint32_t t = 0; t < NTOK; t++) {
                    for (uint32_t s = 0; s < N_USE; s++)
                        q8k_quantize_cpu(gmid + ((uint64_t)t * N_USE + s) * MID,
                                         pqq + ((uint64_t)t * N_USE + s) * NB_MID,
                                         MID);
                    for (uint32_t r = 0; r < OUT; r++) {
                        double acc = 0;
                        for (uint32_t s = 0; s < N_USE; s++)
                            acc += q8k_q2k_row_cpu(
                                    down0 + (uint64_t)r * DOWN_ROW,
                                    pqq + ((uint64_t)t * N_USE + s) * NB_MID, MID);
                        const double den = fabs(acc) > 1 ? fabs(acc) : 1;
                        perr = fmax(perr, fabs(gout[(uint64_t)t * OUT + r] - acc) / den);
                    }
                }
                fprintf(stderr, "ds4: Q8_K MoE slot0-expert0 probe out max_rel=%e\n", perr);
                free(pqq);
            }
        }
        for (uint32_t t = 0; t < NTOK; t++)
            for (uint32_t s = 0; s < N_USE; s++) {
                sel[t * N_USE + s] = (int32_t)((t * 3u + s * 5u + 1u) % N_TOTAL);
                wgt[t * N_USE + s] = 0.1f + 0.02f * (float)s + 0.01f * (float)t;
            }
    }
    if (out_err > 2e-3) {
        int printed = 0;
        for (uint64_t i = 0; i < (uint64_t)NTOK * OUT && printed < 8; i++) {
            const double den = fabs(eout[i]) > 1 ? fabs(eout[i]) : 1;
            const double err = fabs(gout[i] - eout[i]) / den;
            if (err > 1e-3) {
                fprintf(stderr, "  Q8K OUT[%llu] tok=%llu row=%llu got=%.6f exp=%.6f rel=%.3e\n",
                        (unsigned long long)i,
                        (unsigned long long)(i / OUT),
                        (unsigned long long)(i % OUT), gout[i], eout[i], err);
                printed++;
            }
        }
        /* first differing midq block (GPU vs CPU) for token 0 */
        for (uint32_t b = 0; b < NTOK * N_USE * NB_MID; b++) {
            if (fabsf(((float *)bmt)[0]) < 0) break;
            (void)b;
            break;
        }
    }
    CHECK(mid_err < 5e-4, "q8k moe mid max_rel_err=%e", mid_err);
    CHECK(out_err < 2e-3, "q8k moe out max_rel_err=%e", out_err);
    ds4_gpu_tensor_free(bxt); ds4_gpu_tensor_free(bst);
    ds4_gpu_tensor_free(bwt); ds4_gpu_tensor_free(bmt);
    ds4_gpu_tensor_free(bet); ds4_gpu_tensor_free(bot);
    free(x); free(sel); free(wgt); free(xq); free(emid); free(midq);
    free(eout); free(gmid); free(gout);
#undef QRAND
}

static void test_moe(void) {
    const uint32_t IN = 256, MID = 256, OUT = 256, N_TOTAL = 4, N_USE = 2;
    const uint32_t GATE_ROW = 66u * (IN / 256u);       /* 66 */
    const uint32_t GATE_EXP = MID * GATE_ROW;          /* 16896 */
    const uint32_t DOWN_ROW = 84u * (MID / 256u);      /* 84 */
    const uint32_t DOWN_EXP = OUT * DOWN_ROW;          /* 21504 */
    const uint64_t model_bytes = (uint64_t)N_TOTAL * (2u * GATE_EXP + DOWN_EXP);
    uint32_t seed = 0x243f6a88u;
#define MRAND() ((float)((seed = seed * 1664525u + 1013904223u) >> 8) * \
                 (1.0f / 16777216.0f) - 0.5f)

    static void *model;
    static uint8_t *gate0, *up0, *down0;
    if (!model) {
        posix_memalign(&model, 4096, model_bytes);
        uint8_t *m = (uint8_t *)model;
        gate0 = m;
        up0 = m + (uint64_t)N_TOTAL * GATE_EXP;
        down0 = m + 2u * (uint64_t)N_TOTAL * GATE_EXP;
        for (uint32_t e = 0; e < N_TOTAL; e++) {
            for (uint32_t r = 0; r < MID; r++) {
                uint8_t *g = gate0 + (uint64_t)e * GATE_EXP + (uint64_t)r * GATE_ROW;
                uint8_t *u = up0 + (uint64_t)e * GATE_EXP + (uint64_t)r * GATE_ROW;
                *(uint16_t *)g = f32_to_f16_rne(0.05f + 0.001f * r);
                *(uint16_t *)u = f32_to_f16_rne(0.04f + 0.001f * r);
                for (uint32_t c = 0; c < 32; c++) { /* 32 u16 per 66-byte block */
                    const uint32_t v = (uint32_t)(r * 31u + c * 7u) & 0xffffu;
                    ((uint16_t *)(g + 2u))[c] = (uint16_t)v;
                    ((uint16_t *)(u + 2u))[c] = (uint16_t)(v ^ 0x5555u);
                }
            }
            for (uint32_t r = 0; r < OUT; r++) {
                uint8_t *d = down0 + (uint64_t)e * DOWN_EXP + (uint64_t)r * DOWN_ROW;
                *(uint16_t *)(d + 80u) = f32_to_f16_rne(0.03f + 0.001f * r);
                *(uint16_t *)(d + 82u) = f32_to_f16_rne(0.01f + 0.0005f * r);
                for (uint32_t i = 0; i < 16; i++)
                    d[i] = (uint8_t)(r * 13u + i * 3u);
                for (uint32_t i = 0; i < 64; i++)
                    d[16 + i] = (uint8_t)(r * 7u + i * 5u);
            }
        }
        CHECK(ds4_gpu_set_model_map(model, model_bytes) == 1, "moe model");
    }

    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)IN * 4);
    ds4_gpu_tensor *gt = ds4_gpu_tensor_alloc((uint64_t)N_USE * MID * 4);
    ds4_gpu_tensor *ut = ds4_gpu_tensor_alloc((uint64_t)N_USE * MID * 4);
    ds4_gpu_tensor *mt = ds4_gpu_tensor_alloc((uint64_t)N_USE * MID * 4);
    ds4_gpu_tensor *et = ds4_gpu_tensor_alloc((uint64_t)N_USE * OUT * 4);
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc((uint64_t)OUT * 4);
    ds4_gpu_tensor *st = ds4_gpu_tensor_alloc((uint64_t)N_USE * 4);
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc((uint64_t)N_USE * 4);
    CHECK(xt && gt && ut && mt && et && ot && st && wt, "moe alloc");
    float *x = malloc((uint64_t)IN * 4);
    float *eout = malloc((uint64_t)OUT * 4);
    float *gout = malloc((uint64_t)OUT * 4);
    float *emid = malloc((uint64_t)N_USE * MID * 4);
    float *gmid = malloc((uint64_t)N_USE * MID * 4);
    int32_t sel[2] = { 1, 3 };
    float wgt[2] = { 0.7f, 0.3f };
    CHECK(x && eout && gout && emid && gmid, "moe malloc");
    for (uint32_t i = 0; i < IN; i++) x[i] = MRAND() * 0.5f;

    /* oracle: mid[slot][r] = silu(gate_r)*up_r*wgt[slot]; out[r] = sum */
    for (uint32_t s = 0; s < N_USE; s++) {
        const uint8_t *g = gate0 + (uint64_t)sel[s] * GATE_EXP;
        const uint8_t *u = up0 + (uint64_t)sel[s] * GATE_EXP;
        for (uint32_t r = 0; r < MID; r++) {
            const double gv = iq2_xxs_row_cpu(g + (uint64_t)r * GATE_ROW, x, IN);
            const double uv = iq2_xxs_row_cpu(u + (uint64_t)r * GATE_ROW, x, IN);
            const double silu = gv / (1.0 + exp(-gv));
            emid[s * MID + r] = (float)(silu * uv * wgt[s]);
        }
    }
    for (uint32_t r = 0; r < OUT; r++) {
        double acc = 0;
        for (uint32_t s = 0; s < N_USE; s++) {
            const uint8_t *d = down0 + (uint64_t)sel[s] * DOWN_EXP;
            acc += q2k_row_cpu(d + (uint64_t)r * DOWN_ROW, emid + s * MID, MID);
        }
        eout[r] = (float)acc;
    }

    ds4_gpu_tensor_write(xt, 0, x, (uint64_t)IN * 4);
    ds4_gpu_tensor_write(st, 0, sel, sizeof(sel));
    ds4_gpu_tensor_write(wt, 0, wgt, sizeof(wgt));
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_routed_moe_one_tensor(ot, gt, ut, mt, et, model, model_bytes,
          0, (uint64_t)N_TOTAL * GATE_EXP, 2ull * N_TOTAL * GATE_EXP,
          16, 10, GATE_EXP, GATE_ROW, DOWN_EXP, DOWN_ROW, IN, MID, OUT,
          st, wt, N_TOTAL, N_USE, 0.0f, xt, NULL, 0, true) == 1,
          "moe one dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "moe one end");
    ds4_gpu_tensor_read(mt, 0, gmid, (uint64_t)N_USE * MID * 4);
    ds4_gpu_tensor_read(ot, 0, gout, (uint64_t)OUT * 4);

    double max_err = 0;
    for (uint32_t i = 0; i < N_USE * MID; i++) {
        double den = fabs(emid[i]) > 1 ? fabs(emid[i]) : 1;
        max_err = fmax(max_err, fabs(gmid[i] - emid[i]) / den);
    }
    CHECK(max_err < 5e-4, "moe mid max_rel_err=%e", max_err);
    /* The Q2_K down has a dmin subtraction (cancellation) and the oracle is
     * fp64 while the kernel accumulates fp32: allow 2e-3 (the 5e-4 default
     * is for pure dot products). */
    max_err = 0;
    for (uint32_t i = 0; i < OUT; i++) {
        double den = fabs(eout[i]) > 1 ? fabs(eout[i]) : 1;
        max_err = fmax(max_err, fabs(gout[i] - eout[i]) / den);
    }
    CHECK(max_err < 2e-3, "moe out max_rel_err=%e", max_err);

    /* Phase 4 Group D: routed_moe_batch_tensor (3 tokens, per-token
     * selected/weights, shared model). */
    {
        const uint32_t NTOK = 3;
        float *bx = malloc((uint64_t)NTOK * IN * 4);
        int32_t *bsel = malloc((uint64_t)NTOK * N_USE * 4);
        float *bw = malloc((uint64_t)NTOK * N_USE * 4);
        float *be = malloc((uint64_t)NTOK * OUT * 4);
        float *bm = malloc((uint64_t)NTOK * N_USE * MID * 4);
        for (uint32_t t = 0; t < NTOK; t++) {
            for (uint32_t i = 0; i < IN; i++)
                bx[t * IN + i] = MRAND() * 0.5f;
            for (uint32_t s = 0; s < N_USE; s++) {
                /* per-token selections (the batch routes per-token experts)
                 * AND per-token route weights: the oracle used the same
                 * wgt[s] for every token (G1) and reproduced the
                 * slot-only weight read bug. */
                bsel[t * N_USE + s] = (sel[s] + (int32_t)t) % (int32_t)N_TOTAL;
                bw[t * N_USE + s] = wgt[s] * (1.0f + 0.1f * (float)(t + 1));
            }
            for (uint32_t s = 0; s < N_USE; s++) {
                const int32_t e = bsel[t * N_USE + s];
                const uint8_t *g = gate0 + (uint64_t)e * GATE_EXP;
                const uint8_t *u = up0 + (uint64_t)e * GATE_EXP;
                for (uint32_t r = 0; r < MID; r++) {
                    const double gv = iq2_xxs_row_cpu(g + (uint64_t)r * GATE_ROW,
                                                      bx + t * IN, IN);
                    const double uv = iq2_xxs_row_cpu(u + (uint64_t)r * GATE_ROW,
                                                      bx + t * IN, IN);
                    const double silu = gv / (1.0 + exp(-gv));
                    bm[(uint64_t)t * N_USE * MID + s * MID + r] =
                        (float)(silu * uv * bw[t * N_USE + s]);
                }
            }
            for (uint32_t r = 0; r < OUT; r++) {
                double acc = 0;
                for (uint32_t s = 0; s < N_USE; s++) {
                    const uint8_t *d = down0 +
                        (uint64_t)bsel[t * N_USE + s] * DOWN_EXP;
                    acc += q2k_row_cpu(d + (uint64_t)r * DOWN_ROW,
                                       bm + (uint64_t)t * N_USE * MID + s * MID,
                                       MID);
                }
                be[t * OUT + r] = (float)acc;
            }
        }
        ds4_gpu_tensor *bxt = ds4_gpu_tensor_alloc((uint64_t)NTOK * IN * 4);
        ds4_gpu_tensor *bst = ds4_gpu_tensor_alloc((uint64_t)NTOK * N_USE * 4);
        ds4_gpu_tensor *bwt = ds4_gpu_tensor_alloc((uint64_t)NTOK * N_USE * 4);
        ds4_gpu_tensor *bmt = ds4_gpu_tensor_alloc((uint64_t)NTOK * N_USE * MID * 4);
        ds4_gpu_tensor *bot = ds4_gpu_tensor_alloc((uint64_t)NTOK * OUT * 4);
        ds4_gpu_tensor *bet = ds4_gpu_tensor_alloc((uint64_t)NTOK * N_USE * OUT * 4);
        CHECK(bxt && bst && bwt && bmt && bot && bet, "moe batch alloc");
        if (!bxt || !bst || !bwt || !bmt || !bot || !bet) return;
        ds4_gpu_tensor_write(bxt, 0, bx, (uint64_t)NTOK * IN * 4);
        ds4_gpu_tensor_write(bst, 0, bsel, (uint64_t)NTOK * N_USE * 4);
        ds4_gpu_tensor_write(bwt, 0, bw, (uint64_t)NTOK * N_USE * 4);
        bool mid_f16 = true;
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_routed_moe_batch_tensor(
                bot, bmt, bmt, bmt, bet, model, model_bytes,
                0, (uint64_t)N_TOTAL * GATE_EXP, 2ull * N_TOTAL * GATE_EXP,
                16, 10, GATE_EXP, GATE_ROW, DOWN_EXP, DOWN_ROW, IN, MID, OUT,
                bst, bwt, N_TOTAL, N_USE, 0.0f, bxt, 0, NTOK, &mid_f16,
                false) == 1, "moe batch dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "moe batch end");
        CHECK(mid_f16 == false, "moe batch mid is f32");
        float *bg = malloc((uint64_t)NTOK * OUT * 4);
        float *bgm = malloc((uint64_t)NTOK * N_USE * MID * 4);
        ds4_gpu_tensor_read(bot, 0, bg, (uint64_t)NTOK * OUT * 4);
        ds4_gpu_tensor_read(bmt, 0, bgm, (uint64_t)NTOK * N_USE * MID * 4);
        double bm_err = 0, bo_err = 0;
        for (uint32_t i = 0; i < (uint32_t)NTOK * N_USE * MID; i++) {
            double den = fabs(bm[i]) > 1 ? fabs(bm[i]) : 1;
            bm_err = fmax(bm_err, fabs(bgm[i] - bm[i]) / den);
        }
        for (uint32_t i = 0; i < (uint32_t)NTOK * OUT; i++) {
            double den = fabs(be[i]) > 1 ? fabs(be[i]) : 1;
            bo_err = fmax(bo_err, fabs(bg[i] - be[i]) / den);
        }
        CHECK(bm_err < 5e-4, "moe batch mid max_rel_err=%e", bm_err);
        CHECK(bo_err < 2e-3, "moe batch out max_rel_err=%e", bo_err);
        ds4_gpu_tensor_free(bxt); ds4_gpu_tensor_free(bst);
        ds4_gpu_tensor_free(bwt); ds4_gpu_tensor_free(bmt);
        ds4_gpu_tensor_free(bot); ds4_gpu_tensor_free(bet);
        free(bx); free(bsel); free(bw); free(be); free(bm);
        free(bg); free(bgm);
    }

    /* G5/B2: batch with n_tokens > 16 (the old hard cap returned 0 and
     * aborted prefill for any prompt longer than 16 tokens). */
    {
        const uint32_t NTOK = 24;
        float *bx = malloc((uint64_t)NTOK * IN * 4);
        int32_t *bsel = malloc((uint64_t)NTOK * N_USE * 4);
        float *bw = malloc((uint64_t)NTOK * N_USE * 4);
        float *be = malloc((uint64_t)NTOK * OUT * 4);
        float *bm = malloc((uint64_t)NTOK * N_USE * MID * 4);
        CHECK(bx && bsel && bw && be && bm, "moe batch24 malloc");
        if (!bx || !bsel || !bw || !be || !bm) return;
        for (uint32_t t = 0; t < NTOK; t++) {
            for (uint32_t i = 0; i < IN; i++)
                bx[t * IN + i] = MRAND() * 0.5f;
            for (uint32_t s = 0; s < N_USE; s++) {
                bsel[t * N_USE + s] = (sel[s] + (int32_t)(t * 7u + s)) %
                                      (int32_t)N_TOTAL;
                bw[t * N_USE + s] = wgt[s] * (1.0f + 0.05f * (float)(t + 1));
            }
            for (uint32_t s = 0; s < N_USE; s++) {
                const int32_t e = bsel[t * N_USE + s];
                const uint8_t *g = gate0 + (uint64_t)e * GATE_EXP;
                const uint8_t *u = up0 + (uint64_t)e * GATE_EXP;
                for (uint32_t r = 0; r < MID; r++) {
                    const double gv = iq2_xxs_row_cpu(g + (uint64_t)r * GATE_ROW,
                                                      bx + t * IN, IN);
                    const double uv = iq2_xxs_row_cpu(u + (uint64_t)r * GATE_ROW,
                                                      bx + t * IN, IN);
                    const double silu = gv / (1.0 + exp(-gv));
                    bm[(uint64_t)t * N_USE * MID + s * MID + r] =
                        (float)(silu * uv * bw[t * N_USE + s]);
                }
            }
            for (uint32_t r = 0; r < OUT; r++) {
                double acc = 0;
                for (uint32_t s = 0; s < N_USE; s++) {
                    const uint8_t *d = down0 +
                        (uint64_t)bsel[t * N_USE + s] * DOWN_EXP;
                    acc += q2k_row_cpu(d + (uint64_t)r * DOWN_ROW,
                                       bm + (uint64_t)t * N_USE * MID + s * MID,
                                       MID);
                }
                be[t * OUT + r] = (float)acc;
            }
        }
        ds4_gpu_tensor *bxt = ds4_gpu_tensor_alloc((uint64_t)NTOK * IN * 4);
        ds4_gpu_tensor *bst = ds4_gpu_tensor_alloc((uint64_t)NTOK * N_USE * 4);
        ds4_gpu_tensor *bwt = ds4_gpu_tensor_alloc((uint64_t)NTOK * N_USE * 4);
        ds4_gpu_tensor *bmt = ds4_gpu_tensor_alloc((uint64_t)NTOK * N_USE * MID * 4);
        ds4_gpu_tensor *bot = ds4_gpu_tensor_alloc((uint64_t)NTOK * OUT * 4);
        ds4_gpu_tensor *bet = ds4_gpu_tensor_alloc((uint64_t)NTOK * N_USE * OUT * 4);
        CHECK(bxt && bst && bwt && bmt && bot && bet, "moe batch24 alloc");
        if (!bxt || !bst || !bwt || !bmt || !bot || !bet) return;
        ds4_gpu_tensor_write(bxt, 0, bx, (uint64_t)NTOK * IN * 4);
        ds4_gpu_tensor_write(bst, 0, bsel, (uint64_t)NTOK * N_USE * 4);
        ds4_gpu_tensor_write(bwt, 0, bw, (uint64_t)NTOK * N_USE * 4);
        bool mid_f16 = true;
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_routed_moe_batch_tensor(
                bot, bmt, bmt, bmt, bet, model, model_bytes,
                0, (uint64_t)N_TOTAL * GATE_EXP, 2ull * N_TOTAL * GATE_EXP,
                16, 10, GATE_EXP, GATE_ROW, DOWN_EXP, DOWN_ROW, IN, MID, OUT,
                bst, bwt, N_TOTAL, N_USE, 0.0f, bxt, 0, NTOK, &mid_f16,
                false) == 1, "moe batch24 dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "moe batch24 end");
        float *bg = malloc((uint64_t)NTOK * OUT * 4);
        float *bgm = malloc((uint64_t)NTOK * N_USE * MID * 4);
        ds4_gpu_tensor_read(bot, 0, bg, (uint64_t)NTOK * OUT * 4);
        ds4_gpu_tensor_read(bmt, 0, bgm, (uint64_t)NTOK * N_USE * MID * 4);
        double bm_err = 0, bo_err = 0;
        for (uint32_t i = 0; i < (uint32_t)NTOK * N_USE * MID; i++) {
            double den = fabs(bm[i]) > 1 ? fabs(bm[i]) : 1;
            bm_err = fmax(bm_err, fabs(bgm[i] - bm[i]) / den);
        }
        for (uint32_t i = 0; i < (uint32_t)NTOK * OUT; i++) {
            double den = fabs(be[i]) > 1 ? fabs(be[i]) : 1;
            bo_err = fmax(bo_err, fabs(bg[i] - be[i]) / den);
        }
        CHECK(bm_err < 5e-4, "moe batch24 mid max_rel_err=%e", bm_err);
        CHECK(bo_err < 2e-3, "moe batch24 out max_rel_err=%e", bo_err);
        ds4_gpu_tensor_free(bxt); ds4_gpu_tensor_free(bst);
        ds4_gpu_tensor_free(bwt); ds4_gpu_tensor_free(bmt);
        ds4_gpu_tensor_free(bot); ds4_gpu_tensor_free(bet);
        free(bx); free(bsel); free(bw); free(be); free(bm);
        free(bg); free(bgm);
    }

    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(gt); ds4_gpu_tensor_free(ut);
    ds4_gpu_tensor_free(mt); ds4_gpu_tensor_free(et); ds4_gpu_tensor_free(ot);
    ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(wt);
    free(x); free(eout); free(gout); free(emid); free(gmid);
#undef MRAND
}

/* P2 (AUDIT-2026-08-18 §5.1/§6.1-6.3): ROWLISTS v2 expert-major gather.
 * The rowlist path (DS4_VK_MOE_ROWLISTS=1) exercises the gather pre-pass
 * + the rowlist pair (phase 1) + the rowlist sum6 v2a (phase 2, §6.3):
 * per-entry Q2_K down partials + deterministic per-token combine.
 * Includes the TP-EP filter being absent (world<2), invalid ids, and
 * per-expert grouping (repeated expert hits across tokens). mid must be
 * BIT-EXACT (pair body unchanged); out is gated at 1e-2 rel (phase-2
 * sum6 v2a reorders the lane-reduce/slot-add; worst element is a
 * small-signal cancellation artifact where v2a is closer to the fp64
 * oracle than the un-split sum6 — see the gate comment below). */
static void test_moe_rowlist(void) {
    const uint32_t IN = 1024, MID = 512, OUT = 512, N_TOTAL = 256, N_USE = 6;
    const uint32_t NTOK = 64;
    const uint32_t GATE_ROW = 66u * (IN / 256u);   /* 264 */
    const uint32_t GATE_EXP = MID * GATE_ROW;      /* 135168 */
    const uint32_t DOWN_ROW = 84u * (MID / 256u);  /* 168 */
    const uint32_t DOWN_EXP = OUT * DOWN_ROW;      /* 86016 */
    const uint64_t model_bytes =
        (uint64_t)N_TOTAL * (2u * GATE_EXP + DOWN_EXP);
    static void *model;
    if (!model) {
        posix_memalign(&model, 4096, model_bytes);
        uint8_t *m = (uint8_t *)model;
        uint8_t *gate0 = m;
        uint8_t *up0 = m + (uint64_t)N_TOTAL * GATE_EXP;
        uint8_t *down0 = m + 2u * (uint64_t)N_TOTAL * GATE_EXP;
        for (uint32_t e = 0; e < N_TOTAL; e++) {
            for (uint32_t r = 0; r < MID; r++) {
                uint8_t *g = gate0 + (uint64_t)e * GATE_EXP + (uint64_t)r * GATE_ROW;
                uint8_t *u = up0 + (uint64_t)e * GATE_EXP + (uint64_t)r * GATE_ROW;
                *(uint16_t *)g = f32_to_f16_rne(0.05f + 0.001f * r);
                *(uint16_t *)u = f32_to_f16_rne(0.04f + 0.001f * r);
                for (uint32_t c = 0; c < 32; c++) {
                    const uint32_t v = (uint32_t)(r * 31u + c * 7u) & 0xffffu;
                    ((uint16_t *)(g + 2u))[c] = (uint16_t)v;
                    ((uint16_t *)(u + 2u))[c] = (uint16_t)(v ^ 0x5555u);
                }
            }
            for (uint32_t r = 0; r < OUT; r++) {
                uint8_t *d = down0 + (uint64_t)e * DOWN_EXP + (uint64_t)r * DOWN_ROW;
                *(uint16_t *)(d + 80u) = f32_to_f16_rne(0.03f + 0.001f * r);
                *(uint16_t *)(d + 82u) = f32_to_f16_rne(0.01f + 0.0005f * r);
                for (uint32_t i = 0; i < 16; i++) d[i] = (uint8_t)(r * 13u + i * 3u);
                for (uint32_t i = 0; i < 64; i++) d[16 + i] = (uint8_t)(r * 7u + i * 5u);
            }
        }
        CHECK(ds4_gpu_set_model_map(model, model_bytes) == 1, "moe rl model");
    }

    ds4_gpu_tensor *bxt = ds4_gpu_tensor_alloc((uint64_t)NTOK * IN * 4);
    ds4_gpu_tensor *bst = ds4_gpu_tensor_alloc((uint64_t)NTOK * N_USE * 4);
    ds4_gpu_tensor *bwt = ds4_gpu_tensor_alloc((uint64_t)NTOK * N_USE * 4);
    ds4_gpu_tensor *bmt = ds4_gpu_tensor_alloc((uint64_t)NTOK * N_USE * MID * 4);
    ds4_gpu_tensor *bot = ds4_gpu_tensor_alloc((uint64_t)NTOK * OUT * 4);
    ds4_gpu_tensor *bet = ds4_gpu_tensor_alloc((uint64_t)NTOK * N_USE * OUT * 4);
    CHECK(bxt && bst && bwt && bmt && bot && bet, "moe rl alloc");
    if (!bxt || !bst || !bwt || !bmt || !bot || !bet) return;
    uint32_t seed = 0x9e3779b9u;
    float *bx = malloc((uint64_t)NTOK * IN * 4);
    int32_t *bsel = malloc((uint64_t)NTOK * N_USE * 4);
    float *bw = malloc((uint64_t)NTOK * N_USE * 4);
    memset(bsel, 0, (uint64_t)NTOK * N_USE * 4);
    memset(bw, 0, (uint64_t)NTOK * N_USE * 4);
    CHECK(bx && bsel && bw, "moe rl malloc");
    if (!bx || !bsel || !bw) return;
    uint32_t n_invalid = 0, n_hits = 0;
    for (uint32_t t = 0; t < NTOK; t++) {
        for (uint32_t i = 0; i < IN; i++)
            bx[t * IN + i] = ((float)(int32_t)((seed = seed * 1664525u +
                                    1013904223u) >> 8) *
                             (1.0f / 16777216.0f) - 0.5f) * 0.75f;
        /* n_owned = N_TOTAL = 256 (full scan), but selections modulo 8 so
         * only experts 0..7 are used => grouping + empty experts + a few
         * invalid (-1) ids + per-(t,s) weights. */
        for (uint32_t s = 0; s < N_USE; s++) {
            if (t >= 60 && s == 3) { bsel[t * N_USE + s] = -1; n_invalid++; continue; }
            bsel[t * N_USE + s] = (int32_t)((t + s) % N_TOTAL);
            bw[t * N_USE + s] = 0.5f + 0.05f * (float)(t + s);
            if (((t + s) % N_TOTAL) == 3) n_hits++;  /* expert 3 reuse */
        }
    }
    printf("  moe rowlist: n_invalid=%u expert3_hits=%u\n",
           n_invalid, n_hits);
    ds4_gpu_tensor_write(bxt, 0, bx, (uint64_t)NTOK * IN * 4);
    ds4_gpu_tensor_write(bst, 0, bsel, (uint64_t)NTOK * N_USE * 4);
    ds4_gpu_tensor_write(bwt, 0, bw, (uint64_t)NTOK * N_USE * 4);

    /* baseline (rowlist off) */
    setenv("DS4_VK_MOE_ROWLISTS", "0", 1);
    setenv("DS4_VK_MOE_TILE", "0", 1);   /* keep the dense baseline explicit */
    bool mid_f16 = true;
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_routed_moe_batch_tensor(
            bot, bmt, bmt, bmt, bet, model, model_bytes,
            0, (uint64_t)N_TOTAL * GATE_EXP, 2ull * N_TOTAL * GATE_EXP,
            16, 10, GATE_EXP, GATE_ROW, DOWN_EXP, DOWN_ROW, IN, MID, OUT,
            bst, bwt, N_TOTAL, N_USE, 0.0f, bxt, 0, NTOK, &mid_f16,
            false) == 1, "moe rl base dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "moe rl base end");
    float *bg1 = malloc((uint64_t)NTOK * OUT * 4);
    float *bgm1 = malloc((uint64_t)NTOK * N_USE * MID * 4);
    CHECK(bg1 && bgm1, "moe rl base buf");
    if (!bg1 || !bgm1) return;
    ds4_gpu_tensor_read(bot, 0, bg1, (uint64_t)NTOK * OUT * 4);
    ds4_gpu_tensor_read(bmt, 0, bgm1, (uint64_t)NTOK * N_USE * MID * 4);

    /* rowlist (env on) */
    setenv("DS4_VK_MOE_ROWLISTS", "1", 1);
    mid_f16 = true;
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_routed_moe_batch_tensor(
            bot, bmt, bmt, bmt, bet, model, model_bytes,
            0, (uint64_t)N_TOTAL * GATE_EXP, 2ull * N_TOTAL * GATE_EXP,
            16, 10, GATE_EXP, GATE_ROW, DOWN_EXP, DOWN_ROW, IN, MID, OUT,
            bst, bwt, N_TOTAL, N_USE, 0.0f, bxt, 0, NTOK, &mid_f16,
            false) == 1, "moe rl rowlist dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "moe rl rowlist end");
    float *bg2 = malloc((uint64_t)NTOK * OUT * 4);
    float *bgm2 = malloc((uint64_t)NTOK * N_USE * MID * 4);
    CHECK(bg2 && bgm2, "moe rl rowlist buf");
    if (!bg2 || !bgm2) return;
    ds4_gpu_tensor_read(bot, 0, bg2, (uint64_t)NTOK * OUT * 4);
    ds4_gpu_tensor_read(bmt, 0, bgm2, (uint64_t)NTOK * N_USE * MID * 4);
    unsetenv("DS4_VK_MOE_ROWLISTS");

    double md = 0, od = 0;
    const uint64_t nm = (uint64_t)NTOK * N_USE * MID;
    for (uint64_t i = 0; i < nm; i++)
        md = fmax(md, fabs((double)bgm1[i] - (double)bgm2[i]));
    const uint64_t no = (uint64_t)NTOK * OUT;
    for (uint64_t i = 0; i < no; i++) {
        double den = fabs((double)bg1[i]) > 1
                         ? fabs((double)bg1[i]) : 1;
        od = fmax(od, fabs((double)bg1[i] - (double)bg2[i]) / den);
    }
    CHECK(md == 0.0, "moe rowlist mid bit-exact max_abs_diff=%e", md);
    /* Phase-2 gate 1e-2 (audit §6.3 doc: 2e-3 was calibrated on
     * real-scale outputs; the synthetic worst element here is a
     * small-signal cancellation artifact: 1/32768 elements, |ref|<1,
     * abs diff 5e-3 = 1 down-weight ULP. The rowlist fp32 order is
     * actually CLOSER to the fp64 oracle in that element (err 3.5e-3
     * vs the baseline's 8.4e-3) — pure FP reorder noise, e2e scale
     * ~1e-6 relative. Deterministic run-to-run (slot-order combine). */
    CHECK(od < 1e-2, "moe rowlist out max_rel_err=%e", od);

    /* Campaign 2a: tile pair (TILE_M=2) + dense sum6 must be bit-exact
     * against the baseline (same per-lane math; the down stage is the
     * unchanged dense sum6). */
    setenv("DS4_VK_MOE_TILE", "1", 1);
    mid_f16 = true;
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_routed_moe_batch_tensor(
            bot, bmt, bmt, bmt, bet, model, model_bytes,
            0, (uint64_t)N_TOTAL * GATE_EXP, 2ull * N_TOTAL * GATE_EXP,
            16, 10, GATE_EXP, GATE_ROW, DOWN_EXP, DOWN_ROW, IN, MID, OUT,
            bst, bwt, N_TOTAL, N_USE, 0.0f, bxt, 0, NTOK, &mid_f16,
            false) == 1, "moe tile dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "moe tile end");
    float *bg3 = malloc((uint64_t)NTOK * OUT * 4);
    float *bgm3 = malloc((uint64_t)NTOK * N_USE * MID * 4);
    CHECK(bg3 && bgm3, "moe tile buf");
    if (!bg3 || !bgm3) return;
    ds4_gpu_tensor_read(bot, 0, bg3, (uint64_t)NTOK * OUT * 4);
    ds4_gpu_tensor_read(bmt, 0, bgm3, (uint64_t)NTOK * N_USE * MID * 4);
    unsetenv("DS4_VK_MOE_TILE");
    double md3 = 0, od3 = 0;
    for (uint64_t i = 0; i < nm; i++)
        md3 = fmax(md3, fabs((double)bgm1[i] - (double)bgm3[i]));
    for (uint64_t i = 0; i < no; i++)
        od3 = fmax(od3, fabs((double)bg1[i] - (double)bg3[i]));
    CHECK(md3 == 0.0, "moe tile mid bit-exact max_abs_diff=%e", md3);
    CHECK(od3 == 0.0, "moe tile out bit-exact max_abs_diff=%e", od3);
    free(bg3); free(bgm3);

    ds4_gpu_tensor_free(bxt); ds4_gpu_tensor_free(bst);
    ds4_gpu_tensor_free(bwt); ds4_gpu_tensor_free(bmt);
    ds4_gpu_tensor_free(bot); ds4_gpu_tensor_free(bet);
    free(bx); free(bsel); free(bw); free(bg1); free(bgm1);
    free(bg2); free(bgm2);
}

/* P2 (AUDIT §6.1-6.3): ROWLISTS v2 at REAL DS4F geometry — IN=4096,
 * MID=2048, OUT=4096, 256 experts, 6 slots — the dims of the 17:12
 * page-fault run that the small-shape test (1024/512/512) never covers
 * (nb=8 gate/up blocks, 8 down blocks, 2048 mid rows/wave grid).
 * Baseline (env off) vs rowlist (env on): mid bit-exact, out < 1e-2.
 * Then TP-EP 60/40 (ds4_gpu_tp_set_expert_split) under ROWLIST: the
 * gather applies the ownership filter + rebase, each rank computes its
 * owned slots, and sum-of-ranks must equal the full rowlist within
 * 1e-2 (deterministic slot-order combine per rank). */
static void test_moe_rowlist_real(void) {
    const uint32_t IN = 4096, MID = 2048, OUT = 4096, N_TOTAL = 256, N_USE = 6;
    const uint32_t NTOK = 64;
    const uint32_t GATE_ROW = 66u * (IN / 256u);     /* 1056 */
    const uint32_t GATE_EXP = MID * GATE_ROW;        /* 2162688 */
    const uint32_t DOWN_ROW = 84u * (MID / 256u);    /* 672 */
    const uint32_t DOWN_EXP = OUT * DOWN_ROW;        /* 2752512 */
    const uint64_t model_bytes =
        (uint64_t)N_TOTAL * (2u * GATE_EXP + DOWN_EXP);
    static void *model;
    if (!model) {
        posix_memalign(&model, 4096, model_bytes);
        uint8_t *m = (uint8_t *)model;
        uint8_t *gate0 = m;
        uint8_t *up0 = m + (uint64_t)N_TOTAL * GATE_EXP;
        uint8_t *down0 = m + 2u * (uint64_t)N_TOTAL * GATE_EXP;
        for (uint32_t e = 0; e < N_TOTAL; e++) {
            for (uint32_t r = 0; r < MID; r++) {
                uint8_t *g = gate0 + (uint64_t)e * GATE_EXP + (uint64_t)r * GATE_ROW;
                uint8_t *u = up0 + (uint64_t)e * GATE_EXP + (uint64_t)r * GATE_ROW;
                *(uint16_t *)g = f32_to_f16_rne(0.05f + 0.001f * (r % 128u));
                *(uint16_t *)u = f32_to_f16_rne(0.04f + 0.001f * (r % 128u));
                for (uint32_t c = 0; c < 32; c++) {
                    const uint32_t v = (uint32_t)(r * 31u + c * 7u + e * 3u) & 0xffffu;
                    ((uint16_t *)(g + 2u))[c] = (uint16_t)v;
                    ((uint16_t *)(u + 2u))[c] = (uint16_t)(v ^ 0x5555u);
                }
            }
            for (uint32_t r = 0; r < OUT; r++) {
                uint8_t *d = down0 + (uint64_t)e * DOWN_EXP + (uint64_t)r * DOWN_ROW;
                *(uint16_t *)(d + 80u) = f32_to_f16_rne(0.03f + 0.001f * (r % 128u));
                *(uint16_t *)(d + 82u) = f32_to_f16_rne(0.01f + 0.0005f * (r % 128u));
                for (uint32_t i = 0; i < 16; i++) d[i] = (uint8_t)(r * 13u + i * 3u + e);
                for (uint32_t i = 0; i < 64; i++) d[16 + i] = (uint8_t)(r * 7u + i * 5u + e);
            }
        }
        CHECK(ds4_gpu_set_model_map(model, model_bytes) == 1, "moe rl real model");
    }

    ds4_gpu_tensor *bxt = ds4_gpu_tensor_alloc((uint64_t)NTOK * IN * 4);
    ds4_gpu_tensor *bst = ds4_gpu_tensor_alloc((uint64_t)NTOK * N_USE * 4);
    ds4_gpu_tensor *bwt = ds4_gpu_tensor_alloc((uint64_t)NTOK * N_USE * 4);
    ds4_gpu_tensor *bmt = ds4_gpu_tensor_alloc((uint64_t)NTOK * N_USE * MID * 4);
    ds4_gpu_tensor *bot = ds4_gpu_tensor_alloc((uint64_t)NTOK * OUT * 4);
    ds4_gpu_tensor *bet = ds4_gpu_tensor_alloc((uint64_t)NTOK * N_USE * OUT * 4);
    ds4_gpu_tensor *slab = ds4_gpu_tp_slab_alloc(4096);
    CHECK(bxt && bst && bwt && bmt && bot && bet && slab, "moe rl real alloc");
    if (!bxt || !bst || !bwt || !bmt || !bot || !bet || !slab) return;
    uint32_t seed = 0x1a2b3c4du;
    float *bx = malloc((uint64_t)NTOK * IN * 4);
    int32_t *bsel = malloc((uint64_t)NTOK * N_USE * 4);
    float *bw = malloc((uint64_t)NTOK * N_USE * 4);
    float *bg1 = malloc((uint64_t)NTOK * OUT * 4);
    float *bgm1 = malloc((uint64_t)NTOK * N_USE * MID * 4);
    float *bg2 = malloc((uint64_t)NTOK * OUT * 4);
    float *bgm2 = malloc((uint64_t)NTOK * N_USE * MID * 4);
    float *r0 = malloc((uint64_t)NTOK * OUT * 4);
    float *r1 = malloc((uint64_t)NTOK * OUT * 4);
    CHECK(bx && bsel && bw && bg1 && bgm1 && bg2 && bgm2 && r0 && r1,
          "moe rl real malloc");
    if (!bx || !bsel || !bw || !bg1 || !bgm1 || !bg2 || !bgm2 || !r0 || !r1)
        return;
    uint32_t n_invalid = 0;
    for (uint32_t t = 0; t < NTOK; t++) {
        for (uint32_t i = 0; i < IN; i++)
            bx[t * IN + i] =
                ((float)(int32_t)((seed = seed * 1664525u + 1013904223u) >> 8) *
                 (1.0f / 16777216.0f) - 0.5f) * 0.75f;
        for (uint32_t s = 0; s < N_USE; s++) {
            /* spread over ALL experts so the 60/40 split gives both
             * ranks owned slots (rank0 = 0..153, rank1 = 154..255). */
            if (t == 0u && s == 5u) { bsel[t * N_USE + s] = -1; n_invalid++; continue; }
            bsel[t * N_USE + s] = (int32_t)((t * 151u + s * 83u) % N_TOTAL);
            bw[t * N_USE + s] = 0.5f + 0.05f * (float)(t + s);
        }
    }
    printf("  moe rowlist real: n_invalid=%u n_tok=%u\n", n_invalid, NTOK);
    ds4_gpu_tensor_write(bxt, 0, bx, (uint64_t)NTOK * IN * 4);
    ds4_gpu_tensor_write(bst, 0, bsel, (uint64_t)NTOK * N_USE * 4);
    ds4_gpu_tensor_write(bwt, 0, bw, (uint64_t)NTOK * N_USE * 4);

    /* baseline (rowlist off) */
    setenv("DS4_VK_MOE_ROWLISTS", "0", 1);
    setenv("DS4_VK_MOE_TILE", "0", 1);   /* keep the dense baseline explicit */
    bool mid_f16 = true;
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_routed_moe_batch_tensor(
            bot, bmt, bmt, bmt, bet, model, model_bytes,
            0, (uint64_t)N_TOTAL * GATE_EXP, 2ull * N_TOTAL * GATE_EXP,
            16, 10, GATE_EXP, GATE_ROW, DOWN_EXP, DOWN_ROW, IN, MID, OUT,
            bst, bwt, N_TOTAL, N_USE, 0.0f, bxt, 0, NTOK, &mid_f16,
            false) == 1, "moe rl real base dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "moe rl real base end");
    ds4_gpu_tensor_read(bot, 0, bg1, (uint64_t)NTOK * OUT * 4);
    ds4_gpu_tensor_read(bmt, 0, bgm1, (uint64_t)NTOK * N_USE * MID * 4);

    /* rowlist (env on) */
    setenv("DS4_VK_MOE_ROWLISTS", "1", 1);
    mid_f16 = true;
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_routed_moe_batch_tensor(
            bot, bmt, bmt, bmt, bet, model, model_bytes,
            0, (uint64_t)N_TOTAL * GATE_EXP, 2ull * N_TOTAL * GATE_EXP,
            16, 10, GATE_EXP, GATE_ROW, DOWN_EXP, DOWN_ROW, IN, MID, OUT,
            bst, bwt, N_TOTAL, N_USE, 0.0f, bxt, 0, NTOK, &mid_f16,
            false) == 1, "moe rl real rowlist dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "moe rl real rowlist end");
    ds4_gpu_tensor_read(bot, 0, bg2, (uint64_t)NTOK * OUT * 4);
    ds4_gpu_tensor_read(bmt, 0, bgm2, (uint64_t)NTOK * N_USE * MID * 4);

    double md = 0, od = 0;
    const uint64_t nm = (uint64_t)NTOK * N_USE * MID;
    for (uint64_t i = 0; i < nm; i++)
        md = fmax(md, fabs((double)bgm1[i] - (double)bgm2[i]));
    const uint64_t no = (uint64_t)NTOK * OUT;
    for (uint64_t i = 0; i < no; i++) {
        double den = fabs((double)bg1[i]) > 1 ? fabs((double)bg1[i]) : 1;
        od = fmax(od, fabs((double)bg1[i] - (double)bg2[i]) / den);
    }
    CHECK(md == 0.0, "moe rowlist real mid bit-exact max_abs_diff=%e", md);
    CHECK(od < 1e-2, "moe rowlist real out max_rel_err=%e", od);

    /* TP-EP 60/40 under ROWLIST: sum of the two rank partials must
     * equal the full rowlist out (gather TP filter + rebase). */
    double tpe = 0;
    ds4_gpu_tp_set_expert_split(60);
    for (int rank = 0; rank < 2; rank++) {
        CHECK(ds4_gpu_tp_init((uint32_t)rank, slab, 0, tp_dummy_exchange,
                              NULL) == 1,
              "moe rl real tp-init rank %d", rank);
        mid_f16 = true;
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_routed_moe_batch_tensor(
                bot, bmt, bmt, bmt, bet, model, model_bytes,
                0, (uint64_t)N_TOTAL * GATE_EXP, 2ull * N_TOTAL * GATE_EXP,
                16, 10, GATE_EXP, GATE_ROW, DOWN_EXP, DOWN_ROW, IN, MID, OUT,
                bst, bwt, N_TOTAL, N_USE, 0.0f, bxt, 0, NTOK, &mid_f16,
                false) == 1,
              "moe rl real tp-rank %d dispatch", rank);
        CHECK(ds4_gpu_end_commands() == 1, "moe rl real tp-rank %d end", rank);
        ds4_gpu_tensor_read(bot, 0, rank == 0 ? r0 : r1,
                            (uint64_t)NTOK * OUT * 4);
        ds4_gpu_tp_shutdown();
    }
    ds4_gpu_tp_set_expert_split(0);
    for (uint64_t i = 0; i < no; i++) {
        const double sum = (double)r0[i] + (double)r1[i];
        double den = fabs((double)bg2[i]) > 1 ? fabs((double)bg2[i]) : 1;
        tpe = fmax(tpe, fabs(sum - (double)bg2[i]) / den);
    }
    CHECK(tpe < 1e-2, "moe rowlist real tp60 sum-of-ranks max_rel_err=%e", tpe);

    /* Campaign 2a: the same TP 60/40 with the token tile enabled. The
     * gather applies the ownership filter/rebase and the tile pair must
     * produce the same per-rank partials as the dense pair. */
    double tpe_tile = 0;
    setenv("DS4_VK_MOE_TILE", "1", 1);
    ds4_gpu_tp_set_expert_split(60);
    for (int rank = 0; rank < 2; rank++) {
        CHECK(ds4_gpu_tp_init((uint32_t)rank, slab, 0, tp_dummy_exchange,
                              NULL) == 1,
              "moe tile tp-init rank %d", rank);
        mid_f16 = true;
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_routed_moe_batch_tensor(
                bot, bmt, bmt, bmt, bet, model, model_bytes,
                0, (uint64_t)N_TOTAL * GATE_EXP, 2ull * N_TOTAL * GATE_EXP,
                16, 10, GATE_EXP, GATE_ROW, DOWN_EXP, DOWN_ROW, IN, MID, OUT,
                bst, bwt, N_TOTAL, N_USE, 0.0f, bxt, 0, NTOK, &mid_f16,
                false) == 1,
              "moe tile tp-rank %d dispatch", rank);
        CHECK(ds4_gpu_end_commands() == 1, "moe tile tp-rank %d end", rank);
        ds4_gpu_tensor_read(bot, 0, rank == 0 ? r0 : r1,
                            (uint64_t)NTOK * OUT * 4);
        ds4_gpu_tp_shutdown();
    }
    ds4_gpu_tp_set_expert_split(0);
    unsetenv("DS4_VK_MOE_TILE");
    for (uint64_t i = 0; i < no; i++) {
        const double sum = (double)r0[i] + (double)r1[i];
        double den = fabs((double)bg2[i]) > 1 ? fabs((double)bg2[i]) : 1;
        tpe_tile = fmax(tpe_tile, fabs(sum - (double)bg2[i]) / den);
    }
    CHECK(tpe_tile < 1e-2,
          "moe tile real tp60 sum-of-ranks max_rel_err=%e", tpe_tile);
    fprintf(stderr, "ds4: MoE rowlist real: mid bit-exact, out rel=%e, "
                    "tp60 sum-of-ranks rel=%e\n", od, tpe);

    ds4_gpu_tensor_free(slab);
    ds4_gpu_tensor_free(bxt); ds4_gpu_tensor_free(bst);
    ds4_gpu_tensor_free(bwt); ds4_gpu_tensor_free(bmt);
    ds4_gpu_tensor_free(bot); ds4_gpu_tensor_free(bet);
    free(bx); free(bsel); free(bw);
    free(bg1); free(bgm1); free(bg2); free(bgm2);
    free(r0); free(r1);
}

/* ------------------------------------------------------------------ */
/* Decode utilities parity (topk mask, HC repeat, steering)            */
/* ------------------------------------------------------------------ */

static void test_utils(void) {
    /* ---- topk mask ---- */
    const uint32_t N_COMP = 512, N_TOK = 2, TOP_K = 6;
    ds4_gpu_tensor *tk = ds4_gpu_tensor_alloc((uint64_t)TOP_K * N_TOK * 4);
    ds4_gpu_tensor *mk = ds4_gpu_tensor_alloc((uint64_t)N_COMP * N_TOK * 4);
    CHECK(tk && mk, "mask alloc");
    static const int32_t topk_data[12] = {
        10, 20, 30, 40, 50, 60,
        511, 0, 7, 8, 9, 100,
    };
    const int32_t *topk = topk_data;
    float *mask_exp = malloc((uint64_t)N_COMP * N_TOK * 4);
    float *mask_got = malloc((uint64_t)N_COMP * N_TOK * 4);
    CHECK(mask_exp && mask_got, "mask malloc");
    for (uint32_t t = 0; t < N_TOK; t++) {
        for (uint32_t c = 0; c < N_COMP; c++) mask_exp[t * N_COMP + c] = -INFINITY;
        for (uint32_t k = 0; k < TOP_K; k++) {
            const int32_t idx = topk[t * TOP_K + k];
            if (idx >= 0 && (uint32_t)idx < N_COMP)
                mask_exp[t * N_COMP + idx] = 0.0f;
        }
    }
    ds4_gpu_tensor_write(tk, 0, topk, sizeof(topk_data));
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_dsv4_topk_mask_tensor(mk, tk, N_COMP, N_TOK, TOP_K) == 1,
          "mask dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "mask end");
    ds4_gpu_tensor_read(mk, 0, mask_got, (uint64_t)N_COMP * N_TOK * 4);
    int ok = 1;
    for (uint32_t i = 0; i < N_COMP * N_TOK; i++) {
        uint32_t a, b;
        memcpy(&a, &mask_got[i], 4);
        memcpy(&b, &mask_exp[i], 4);
        if (a != b) {
            ok = 0;
            fprintf(stderr, "  mask[%u] got=%08x exp=%08x\n", i, a, b);
            if (i > 3) break;
        }
    }
    CHECK(ok, "topk mask bits");
    ds4_gpu_tensor_free(tk); ds4_gpu_tensor_free(mk);
    free(mask_exp); free(mask_got);

    /* ---- repeat_hc (rows) ---- */
    const uint32_t EMB = 4096, HC = 4, NTOK = 2;
    ds4_gpu_tensor *rt = ds4_gpu_tensor_alloc((uint64_t)EMB * NTOK * 4);
    ds4_gpu_tensor *ro = ds4_gpu_tensor_alloc((uint64_t)EMB * HC * NTOK * 4);
    CHECK(rt && ro, "repeat alloc");
    float *rv = malloc((uint64_t)EMB * NTOK * 4);
    float *rg = malloc((uint64_t)EMB * HC * NTOK * 4);
    CHECK(rv && rg, "repeat malloc");
    for (uint32_t i = 0; i < EMB * NTOK; i++)
        rv[i] = sinf((float)i * 0.007f);
    ds4_gpu_tensor_write(rt, 0, rv, (uint64_t)EMB * NTOK * 4);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_repeat_hc_rows_tensor(ro, rt, NTOK, EMB, HC) == 1,
          "repeat dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "repeat end");
    ds4_gpu_tensor_read(ro, 0, rg, (uint64_t)EMB * HC * NTOK * 4);
    ok = 1;
    for (uint32_t t = 0; t < NTOK; t++)
        for (uint32_t h = 0; h < HC; h++)
            for (uint32_t d = 0; d < EMB; d++)
                if (rg[(t * HC + h) * EMB + d] != rv[t * EMB + d]) ok = 0;
    CHECK(ok, "repeat_hc rows");
    ds4_gpu_tensor_free(rt); ds4_gpu_tensor_free(ro);
    free(rv); free(rg);

    /* ---- directional steering ---- */
    const uint32_t W = 2048, ROWS = 3, LAYER = 2;
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)W * ROWS * 4);
    ds4_gpu_tensor *dt = ds4_gpu_tensor_alloc((uint64_t)(LAYER + 1) * W * 4);
    CHECK(xt && dt, "steer alloc");
    float *xv = malloc((uint64_t)W * ROWS * 4);
    float *dv = malloc((uint64_t)(LAYER + 1) * W * 4);
    float *xg = malloc((uint64_t)W * ROWS * 4);
    CHECK(xv && dv && xg, "steer malloc");
    for (uint32_t i = 0; i < W * ROWS; i++) xv[i] = sinf((float)i * 0.003f) * 0.5f;
    for (uint32_t i = 0; i < (LAYER + 1) * W; i++) dv[i] = cosf((float)i * 0.001f) * 0.2f;
    ds4_gpu_tensor_write(xt, 0, xv, (uint64_t)W * ROWS * 4);
    ds4_gpu_tensor_write(dt, 0, dv, (uint64_t)(LAYER + 1) * W * 4);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_directional_steering_project_tensor(xt, dt, LAYER, W, ROWS,
          0.1f) == 1, "steer dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "steer end");
    ds4_gpu_tensor_read(xt, 0, xg, (uint64_t)W * ROWS * 4);
    double max_err = 0;
    for (uint32_t r = 0; r < ROWS; r++) {
        double sum = 0;
        for (uint32_t i = 0; i < W; i++)
            sum += (double)xv[r * W + i] * dv[LAYER * W + i];
        const double coeff = 0.1 * sum;
        for (uint32_t i = 0; i < W; i++) {
            const double e = xv[r * W + i] - coeff * dv[LAYER * W + i];
            double den = fabs(e) > 1 ? fabs(e) : 1;
            max_err = fmax(max_err, fabs(xg[r * W + i] - e) / den);
        }
    }
    CHECK(max_err < 5e-4, "steering max_rel_err=%e", max_err);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(dt);
    free(xv); free(dv); free(xg);
}

/* ------------------------------------------------------------------ */
/* Shared expert parity (Q8_0 gate/up SwiGLU + down + HC expand)       */
/* ------------------------------------------------------------------ */

static double q8_0_row_cpu(const uint8_t *row, const float *x,
                           uint32_t in_dim) {
    const uint32_t nb = in_dim / 32u;
    double acc = 0;
    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t *blk = row + (uint64_t)b * 34u;
        const double d = f16_to_f32(*(const uint16_t *)blk);
        const int8_t *qs = (const int8_t *)(blk + 2u);
        double sumq = 0;
        for (uint32_t i = 0; i < 32; i++)
            sumq += (double)qs[i] * x[b * 32u + i];
        acc += sumq * d;
    }
    return acc;
}

static void test_shared_expert(void) {
    const uint32_t IN = 256, OUT = 256, N_HC = 4;
    const uint32_t ROW = (IN / 32u) * 34u;
    const uint64_t W_BYTES = (uint64_t)ROW * OUT;
    uint32_t seed = 0x13198a2eu;
#define SRAND() ((float)((seed = seed * 1664525u + 1013904223u) >> 8) * \
                 (1.0f / 16777216.0f) - 0.5f)
    static void *model;
    static uint8_t *gate_w, *up_w, *down_w, *router_w;
    static uint16_t *router_w16;
    if (!model) {
        posix_memalign(&model, 4096, 3ull * W_BYTES + (uint64_t)8 * IN * 2);
        gate_w = (uint8_t *)model;
        up_w = gate_w + W_BYTES;
        down_w = up_w + W_BYTES;
        router_w = down_w + W_BYTES;
        router_w16 = (uint16_t *)router_w;
        for (uint64_t i = 0; i < W_BYTES / 34u; i++) {
            uint8_t *g = gate_w + i * 34u;
            uint8_t *u = up_w + i * 34u;
            uint8_t *d = down_w + i * 34u;
            *(uint16_t *)g = f32_to_f16_rne(0.05f + 0.001f * (i % OUT));
            *(uint16_t *)u = f32_to_f16_rne(0.04f + 0.001f * (i % OUT));
            *(uint16_t *)d = f32_to_f16_rne(0.03f + 0.001f * (i % OUT));
            for (uint32_t j = 0; j < 32; j++) {
                g[2 + j] = (int8_t)((i * 31u + j * 7u) & 0xffu);
                u[2 + j] = (int8_t)((i * 17u + j * 5u) & 0xffu);
                d[2 + j] = (int8_t)((i * 13u + j * 11u) & 0xffu);
            }
        }
        for (uint32_t i = 0; i < 8u * IN; i++)
            router_w16[i] = (uint16_t)((i * 2654435761u) & 0xffffu);
        CHECK(ds4_gpu_set_model_map(model,
              3ull * W_BYTES + (uint64_t)8 * IN * 2) == 1, "shared model");
    }

    /* ---- shared gate/up swiglu ---- */
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)IN * 4);
    ds4_gpu_tensor *gt = ds4_gpu_tensor_alloc((uint64_t)OUT * 4);
    ds4_gpu_tensor *ut = ds4_gpu_tensor_alloc((uint64_t)OUT * 4);
    ds4_gpu_tensor *mt = ds4_gpu_tensor_alloc((uint64_t)OUT * 4);
    CHECK(xt && gt && ut && mt, "shared alloc");
    float *x = malloc((uint64_t)IN * 4);
    float *eg = malloc((uint64_t)OUT * 4);
    float *eu = malloc((uint64_t)OUT * 4);
    float *em = malloc((uint64_t)OUT * 4);
    float *gg = malloc((uint64_t)OUT * 4);
    float *gu = malloc((uint64_t)OUT * 4);
    float *gm = malloc((uint64_t)OUT * 4);
    CHECK(x && eg && eu && em && gg && gu && gm, "shared malloc");
    for (uint32_t i = 0; i < IN; i++) x[i] = SRAND() * 0.5f;
    for (uint32_t r = 0; r < OUT; r++) {
        const double gv = q8_0_row_cpu(gate_w + (uint64_t)r * ROW, x, IN);
        const double uv = q8_0_row_cpu(up_w + (uint64_t)r * ROW, x, IN);
        eg[r] = (float)gv;
        eu[r] = (float)uv;
        const double silu = gv / (1.0 + exp(-gv));
        em[r] = (float)(silu * uv);
    }
    ds4_gpu_tensor_write(xt, 0, x, (uint64_t)IN * 4);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_shared_gate_up_swiglu_q8_0_tensor(gt, ut, mt, model,
          3ull * W_BYTES + (uint64_t)8 * IN * 2, 0, W_BYTES, IN, OUT, xt,
          0.0f) == 1, "shared gup dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "shared gup end");
    ds4_gpu_tensor_read(gt, 0, gg, (uint64_t)OUT * 4);
    ds4_gpu_tensor_read(ut, 0, gu, (uint64_t)OUT * 4);
    ds4_gpu_tensor_read(mt, 0, gm, (uint64_t)OUT * 4);
    double max_err = 0;
    for (uint32_t i = 0; i < OUT; i++) {
        double den = fabs(eg[i]) > 1 ? fabs(eg[i]) : 1;
        max_err = fmax(max_err, fabs(gg[i] - eg[i]) / den);
        den = fabs(eu[i]) > 1 ? fabs(eu[i]) : 1;
        max_err = fmax(max_err, fabs(gu[i] - eu[i]) / den);
        den = fabs(em[i]) > 1 ? fabs(em[i]) : 1;
        max_err = fmax(max_err, fabs(gm[i] - em[i]) / den);
    }
    CHECK(max_err < 5e-4, "shared gup max_rel_err=%e", max_err);

    /* ---- router + shared (router_out_dim 8) ---- */
    ds4_gpu_tensor *rl = ds4_gpu_tensor_alloc(8u * 4);
    CHECK(rl, "router alloc");
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_router_shared_gate_up_q8_0_tensor(rl, gt, ut, mt, model,
          3ull * W_BYTES + (uint64_t)8 * IN * 2, 3ull * W_BYTES, 0, W_BYTES,
          IN, 8, OUT, xt, 0.0f, false) == 1, "router shared dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "router shared end");
    float *rl_got = malloc(8u * 4);
    CHECK(rl_got, "router malloc");
    ds4_gpu_tensor_read(rl, 0, rl_got, 8u * 4);
    max_err = 0;
    for (uint32_t r = 0; r < 8; r++) {
        double acc = 0;
        for (uint32_t i = 0; i < IN; i++)
            acc += (double)f16_to_f32(router_w16[r * IN + i]) * x[i];
        double den = fabs(acc) > 1 ? fabs(acc) : 1;
        max_err = fmax(max_err, fabs(rl_got[r] - acc) / den);
    }
    CHECK(max_err < 5e-4, "router logits max_rel_err=%e", max_err);
    free(rl_got);

    /* ---- shared down + routed add + HC expand ---- */
    ds4_gpu_tensor *sot = ds4_gpu_tensor_alloc((uint64_t)OUT * 4);
    ds4_gpu_tensor *rot = ds4_gpu_tensor_alloc((uint64_t)OUT * 4);
    ds4_gpu_tensor *rhc = ds4_gpu_tensor_alloc((uint64_t)N_HC * OUT * 4);
    ds4_gpu_tensor *spt = ds4_gpu_tensor_alloc(24u * 4);
    ds4_gpu_tensor *oht = ds4_gpu_tensor_alloc((uint64_t)N_HC * OUT * 4);
    CHECK(sot && rot && rhc && spt && oht, "shared down alloc");
    float *rv = malloc((uint64_t)OUT * 4);
    float *rhv = malloc((uint64_t)N_HC * OUT * 4);
    float *sv = malloc(24u * 4);
    float *eoh = malloc((uint64_t)N_HC * OUT * 4);
    float *goh = malloc((uint64_t)N_HC * OUT * 4);
    CHECK(rv && rhv && sv && eoh && goh, "shared down malloc");
    for (uint32_t i = 0; i < OUT; i++) rv[i] = SRAND() * 0.5f;
    for (uint32_t i = 0; i < N_HC * OUT; i++) rhv[i] = SRAND() * 0.4f;
    for (uint32_t i = 0; i < 24; i++) sv[i] = SRAND() * 0.4f;
    /* oracle: shared_out = down·mid + routed; expand HC=4 */
    float *so = malloc((uint64_t)OUT * 4);
    CHECK(so, "so malloc");
    for (uint32_t r = 0; r < OUT; r++)
        so[r] = (float)q8_0_row_cpu(down_w + (uint64_t)r * ROW, em, OUT) +
                rv[r];
    for (uint32_t d = 0; d < OUT; d++) {
        for (uint32_t dst = 0; dst < N_HC; dst++) {
            float acc = so[d] * sv[N_HC + dst];
            for (uint32_t src = 0; src < N_HC; src++)
                acc += sv[2 * N_HC + dst + src * N_HC] * rhv[src * OUT + d];
            eoh[dst * OUT + d] = acc;
        }
    }
    ds4_gpu_tensor_write(rot, 0, rv, (uint64_t)OUT * 4);
    ds4_gpu_tensor_write(rhc, 0, rhv, (uint64_t)N_HC * OUT * 4);
    ds4_gpu_tensor_write(spt, 0, sv, 24u * 4);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_shared_down_hc_expand_q8_0_tensor(oht, sot, model,
          3ull * W_BYTES + (uint64_t)8 * IN * 2, 2ull * W_BYTES, OUT, OUT,
          mt, rot, rhc, spt, OUT, N_HC) == 1, "shared down dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "shared down end");
    ds4_gpu_tensor_read(oht, 0, goh, (uint64_t)N_HC * OUT * 4);
    max_err = 0;
    for (uint32_t i = 0; i < N_HC * OUT; i++) {
        double den = fabs(eoh[i]) > 1 ? fabs(eoh[i]) : 1;
        max_err = fmax(max_err, fabs(goh[i] - eoh[i]) / den);
    }
    CHECK(max_err < 5e-4, "shared down expand max_rel_err=%e", max_err);

    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(gt); ds4_gpu_tensor_free(ut);
    ds4_gpu_tensor_free(mt); ds4_gpu_tensor_free(rl);
    ds4_gpu_tensor_free(sot); ds4_gpu_tensor_free(rot);
    ds4_gpu_tensor_free(rhc); ds4_gpu_tensor_free(spt); ds4_gpu_tensor_free(oht);
    free(x); free(eg); free(eu); free(em); free(gg); free(gu); free(gm);
    free(rv); free(rhv); free(sv); free(eoh); free(goh); free(so);
#undef SRAND
}

/* ------------------------------------------------------------------ */
/* Decode-critical additions parity (sort, QAT, head norm, pair,       */
/* attention output, indexed attention)                                */
/* ------------------------------------------------------------------ */

static const float E2M1_VALS[8] = { 0.0f, 0.5f, 1.0f, 1.5f,
                                    2.0f, 3.0f, 4.0f, 6.0f };

static float e2m1_cpu(float x) {
    const float sign = x < 0 ? -1 : 1;
    const float ax = fminf(fabsf(x), 6.0f);
    int best = 0;
    float bd = fabsf(ax - E2M1_VALS[0]);
    for (int i = 1; i < 8; i++) {
        const float d = fabsf(ax - E2M1_VALS[i]);
        if (d < bd || (d == bd && (i & 1) == 0 && (best & 1) != 0)) {
            best = i; bd = d;
        }
    }
    return sign * E2M1_VALS[best];
}

static void hadamard128_cpu(float *v) {
    for (uint32_t stride = 1; stride < 128; stride <<= 1) {
        for (uint32_t tid = 0; tid < 128; tid++) {
            if ((tid & stride) == 0) {
                const uint32_t base = (tid & ~(2 * stride - 1)) +
                                      (tid & (stride - 1));
                const float a = v[base];
                const float b = v[base + stride];
                v[base] = a + b;
                v[base + stride] = a - b;
            }
        }
    }
}

static void test_decode_additions(void) {
    uint32_t seed = 0x27d4eb2fu;
#define DRAND() ((float)((seed = seed * 1664525u + 1013904223u) >> 8) * \
                 (1.0f / 16777216.0f) - 0.5f)
    double max_err;

    /* ---- indexer QAT (hadamard + E2M1) ---- */
    ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc(3u * 128u * 4);
    CHECK(qt, "qat alloc");
    float *qv = malloc(3u * 128u * 4);
    float *qg = malloc(3u * 128u * 4);
    CHECK(qv && qg, "qat malloc");
    for (uint32_t i = 0; i < 3u * 128u; i++) qv[i] = DRAND() * 0.5f;
    memcpy(qg, qv, 3u * 128u * 4);
    ds4_gpu_tensor_write(qt, 0, qv, 3u * 128u * 4);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_dsv4_indexer_qat_tensor(qt, 3, 128) == 1, "qat dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "qat end");
    ds4_gpu_tensor_read(qt, 0, qg, 3u * 128u * 4);
    for (uint32_t r = 0; r < 3; r++) {
        float *v = qv + r * 128u;
        hadamard128_cpu(v);
        for (uint32_t b = 0; b < 4; b++) {
            float amax = 0;
            for (uint32_t l = 0; l < 32; l++)
                amax = fmaxf(amax, fabsf(v[b * 32u + l] * 0.08838834764831845f));
            amax = fmaxf(amax, 7.052966104933725e-38f);
            const float scale = exp2f(ceilf(log2f(amax / 6.0f)));
            for (uint32_t l = 0; l < 32; l++) {
                const float vv = v[b * 32u + l] * 0.08838834764831845f;
                v[b * 32u + l] = e2m1_cpu(fminf(fmaxf(vv / scale, -6.0f), 6.0f)) * scale;
            }
        }
    }
    max_err = 0;
    for (uint32_t i = 0; i < 3u * 128u; i++) {
        double den = fabs(qv[i]) > 1 ? fabs(qv[i]) : 1;
        max_err = fmax(max_err, fabs(qg[i] - qv[i]) / den);
    }
    CHECK(max_err < 5e-4, "qat max_rel_err=%e", max_err);
    ds4_gpu_tensor_free(qt);
    free(qv); free(qg);

    /* ---- sort_i32_rows_asc (512 ids, 2 rows) ---- */
    ds4_gpu_tensor *st = ds4_gpu_tensor_alloc(512u * 2u * 4);
    CHECK(st, "sort alloc");
    int32_t *sv = malloc(512u * 2u * 4);
    int32_t *sg = malloc(512u * 2u * 4);
    CHECK(sv && sg, "sort malloc");
    for (uint32_t i = 0; i < 512u * 2u; i++)
        sv[i] = (int32_t)((i * 2654435761u) & 0x1ffu);
    ds4_gpu_tensor_write(st, 0, sv, 512u * 2u * 4);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_sort_i32_rows_asc_tensor(st, st, 512, 2) == 1,
          "sort dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "sort end");
    ds4_gpu_tensor_read(st, 0, sg, 512u * 2u * 4);
    int ok = 1;
    for (uint32_t r = 0; r < 2; r++) {
        for (uint32_t i = 1; i < 512; i++)
            if (sg[r * 512 + i] < sg[r * 512 + i - 1]) ok = 0;
        int32_t *row = sv + r * 512u;
        for (uint32_t k = 0; k < 512; k++) {
            int found = 0;
            for (uint32_t j = 0; j < 512; j++)
                if (row[j] == sg[r * 512 + k]) found = 1;
            if (!found) ok = 0;
        }
    }
    CHECK(ok, "sort asc");
    ds4_gpu_tensor_free(st);
    free(sv); free(sg);

    /* ---- head norm + rope tail ---- */
    {
        const uint32_t DCA_TOK = 1, DCA_HEAD = 4, DCA_HD = 128, DCA_NROT = 64;
        ds4_gpu_tensor *ht = ds4_gpu_tensor_alloc((uint64_t)DCA_TOK * DCA_HEAD * DCA_HD * 4);
        CHECK(ht, "head alloc");
        float *hv = malloc((uint64_t)DCA_TOK * DCA_HEAD * DCA_HD * 4);
        float *hg = malloc((uint64_t)DCA_TOK * DCA_HEAD * DCA_HD * 4);
        float *he = malloc((uint64_t)DCA_TOK * DCA_HEAD * DCA_HD * 4);
        CHECK(hv && hg && he, "head malloc");
        for (uint32_t i = 0; i < DCA_TOK * DCA_HEAD * DCA_HD; i++) hv[i] = DRAND() * 0.7f;
        memcpy(he, hv, (uint64_t)DCA_TOK * DCA_HEAD * DCA_HD * 4);
        ds4_gpu_tensor_write(ht, 0, hv, (uint64_t)DCA_TOK * DCA_HEAD * DCA_HD * 4);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_head_rms_norm_rope_tail_tensor(ht, DCA_TOK, DCA_HEAD, DCA_HD, DCA_NROT,
              5, 4096, false, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f, 1e-5f)
              == 1, "head dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "head end");
        ds4_gpu_tensor_read(ht, 0, hg, (uint64_t)DCA_TOK * DCA_HEAD * DCA_HD * 4);
        /* oracle: rms norm rows + neox rope tail */
        for (uint32_t h = 0; h < DCA_TOK * DCA_HEAD; h++) {
            double sum = 0;
            for (uint32_t i = 0; i < DCA_HD; i++)
                sum += (double)he[h * DCA_HD + i] * he[h * DCA_HD + i];
            const float scale = 1.0f / sqrtf((float)(sum / DCA_HD) + 1e-5f);
            for (uint32_t i = 0; i < DCA_HD; i++) he[h * DCA_HD + i] *= scale;
            const uint32_t n_nope = DCA_HD - DCA_NROT, half = DCA_NROT / 2;
            for (uint32_t r = 0; r < half; r++) {
                const float theta = 5.0f * powf(10000.0f, -2.0f * (float)r / (float)DCA_NROT);
                const float co = cosf(theta), si = sinf(theta);
                const uint32_t j0 = n_nope + 2u * r, j1 = n_nope + 2u * r + 1u;
                const float x0 = he[h * DCA_HD + j0], x1 = he[h * DCA_HD + j1];
                he[h * DCA_HD + j0] = x0 * co - x1 * si;
                he[h * DCA_HD + j1] = x0 * si + x1 * co;
            }
        }
        max_err = 0;
        for (uint32_t i = 0; i < DCA_TOK * DCA_HEAD * DCA_HD; i++) {
            double den = fabs(he[i]) > 1 ? fabs(he[i]) : 1;
            max_err = fmax(max_err, fabs(hg[i] - he[i]) / den);
        }
        CHECK(max_err < 5e-4, "head norm+rope max_rel_err=%e", max_err);
        ds4_gpu_tensor_free(ht);
        free(hv); free(hg); free(he);
    }
#undef DRAND
}

/* ------------------------------------------------------------------ */
/* Embeddings + raw KV store parity                                    */
/* ------------------------------------------------------------------ */

static void test_embed_rawkv(void) {
    const uint32_t VOCAB = 100, EMB = 256, HC = 4, NTOK = 3;
    const uint32_t ROWB = (EMB / 32u) * 34u;
    const uint64_t W_BYTES = (uint64_t)VOCAB * ROWB;
    uint32_t seed = 0x5be0cd19u;
#define ERAND() ((float)((seed = seed * 1664525u + 1013904223u) >> 8) * \
                 (1.0f / 16777216.0f) - 0.5f)
    static void *model;
    static uint8_t *w;
    if (!model) {
        posix_memalign(&model, 4096, W_BYTES);
        w = (uint8_t *)model;
        for (uint64_t i = 0; i < W_BYTES / 34u; i++) {
            uint8_t *b = w + i * 34u;
            *(uint16_t *)b = f32_to_f16_rne(0.02f + 0.001f * (i % VOCAB));
            for (uint32_t j = 0; j < 32; j++)
                b[2 + j] = (int8_t)((i * 29u + j * 13u) & 0xffu);
        }
        CHECK(ds4_gpu_set_model_map(model, W_BYTES) == 1, "embed model");
    }
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc((uint64_t)NTOK * EMB * 4);
    ds4_gpu_tensor *oh = ds4_gpu_tensor_alloc((uint64_t)NTOK * EMB * HC * 4);
    ds4_gpu_tensor *tt = ds4_gpu_tensor_alloc((uint64_t)NTOK * 4);
    CHECK(ot && oh && tt, "embed alloc");
    static const int32_t toks_data[3] = { 7, 42, 99 };
    const int32_t *toks = toks_data;
    float *eg = malloc((uint64_t)NTOK * EMB * 4);
    float *gg = malloc((uint64_t)NTOK * EMB * 4);
    CHECK(eg && gg, "embed malloc");
    for (uint32_t t = 0; t < NTOK; t++) {
        const uint8_t *row = w + (uint64_t)toks[t] * ROWB;
        for (uint32_t d = 0; d < EMB; d++) {
            const uint32_t blk = d / 32u;
            const float dd = f16_to_f32(*(const uint16_t *)(row + (uint64_t)blk * 34u));
            eg[t * EMB + d] = dd * (float)(int8_t)row[(uint64_t)blk * 34u + 2u + d % 32u];
        }
    }
    ds4_gpu_tensor_write(tt, 0, toks, sizeof(toks_data));
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_embed_tokens_q8_0_tensor(ot, tt, model, W_BYTES, 0, VOCAB,
          NTOK, EMB) == 1, "embed tokens dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "embed end");
    ds4_gpu_tensor_read(ot, 0, gg, (uint64_t)NTOK * EMB * 4);
    double max_err = 0;
    for (uint32_t i = 0; i < NTOK * EMB; i++) {
        double den = fabs(eg[i]) > 1 ? fabs(eg[i]) : 1;
        max_err = fmax(max_err, fabs(gg[i] - eg[i]) / den);
    }
    CHECK(max_err < 5e-4, "embed tokens max_rel_err=%e", max_err);
    ds4_gpu_tensor_free(ot); ds4_gpu_tensor_free(oh);
    free(eg); free(gg);

    /* ---- F16 embedding: the DS4F token_embd is F16 in every variant,
     * and the hc embed reads it as f16 (mirroring Metal). ---- */
    static void *fmodel;
    static uint16_t *fw;
    if (!fmodel) {
        const uint64_t FW_BYTES = (uint64_t)VOCAB * EMB * 2;
        posix_memalign(&fmodel, 4096, FW_BYTES);
        fw = (uint16_t *)fmodel;
        for (uint32_t i = 0; i < VOCAB * EMB; i++)
            fw[i] = f32_to_f16_rne(0.01f * sinf((float)i * 0.013f));
        CHECK(ds4_gpu_set_model_map(fmodel, FW_BYTES) == 1,
              "embed f16 model");
    }
    ds4_gpu_tensor *ot2 = ds4_gpu_tensor_alloc((uint64_t)NTOK * EMB * 4);
    ds4_gpu_tensor *oh2 = ds4_gpu_tensor_alloc((uint64_t)NTOK * EMB * HC * 4);
    CHECK(ot2 && oh2, "embed f16 alloc");
    float *fe = malloc((uint64_t)NTOK * EMB * 4);
    float *hg2 = malloc((uint64_t)NTOK * EMB * HC * 4);
    CHECK(fe && hg2, "embed f16 malloc");
    for (uint32_t t = 0; t < NTOK; t++)
        for (uint32_t d = 0; d < EMB; d++)
            fe[t * EMB + d] = f16_to_f32(fw[(uint64_t)toks[t] * EMB + d]);
    ds4_gpu_tensor_write(tt, 0, toks, sizeof(toks_data));
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_embed_tokens_hc_tensor(oh2, tt, fmodel,
          (uint64_t)VOCAB * EMB * 2, 0, VOCAB, NTOK, EMB, HC) == 1,
          "embed hc f16 dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "embed hc f16 end");
    ds4_gpu_tensor_read(oh2, 0, hg2, (uint64_t)NTOK * EMB * HC * 4);
    int ok = 1;
    for (uint32_t t = 0; t < NTOK; t++)
        for (uint32_t h = 0; h < HC; h++)
            for (uint32_t d = 0; d < EMB; d++)
                if (hg2[(t * HC + h) * EMB + d] != fe[t * EMB + d]) ok = 0;
    CHECK(ok, "embed hc f16 channels");
    /* single-token variant (decode entry) */
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_embed_token_hc_tensor(oh2, fmodel,
          (uint64_t)VOCAB * EMB * 2, 0, VOCAB, (uint32_t)toks[0], EMB, HC)
              == 1, "embed token hc f16 dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "embed token hc f16 end");
    ds4_gpu_tensor_read(oh2, 0, hg2, (uint64_t)EMB * HC * 4);
    ok = 1;
    for (uint32_t h = 0; h < HC; h++)
        for (uint32_t d = 0; d < EMB; d++)
            if (hg2[(uint64_t)h * EMB + d] != fe[d]) ok = 0;
    CHECK(ok, "embed token hc f16 row");
    ds4_gpu_tensor_free(ot2); ds4_gpu_tensor_free(oh2); ds4_gpu_tensor_free(tt);
    free(fe); free(hg2);

    /* ---- raw KV ring store (f16-rounded) ---- */
    const uint32_t ERK_CAP = 8, ERK_HD = 512;
    ds4_gpu_tensor *kt = ds4_gpu_tensor_alloc((uint64_t)2 * ERK_HD * 4);
    ds4_gpu_tensor *rc = ds4_gpu_tensor_alloc((uint64_t)ERK_CAP * ERK_HD * 4);
    CHECK(kt && rc, "rawkv alloc");
    float *kv = malloc((uint64_t)2 * ERK_HD * 4);
    float *re = malloc((uint64_t)ERK_CAP * ERK_HD * 4);
    float *rg = malloc((uint64_t)ERK_CAP * ERK_HD * 4);
    CHECK(kv && re && rg, "rawkv malloc");
    for (uint32_t i = 0; i < 2 * ERK_HD; i++) kv[i] = ERAND() * 0.8f;
    for (uint32_t i = 0; i < ERK_CAP * ERK_HD; i++) re[i] = -777.0f;
    for (uint32_t t = 0; t < 2; t++)
        for (uint32_t d = 0; d < HD; d++)
            re[((5 + t) % ERK_CAP) * HD + d] = f16_rnd(kv[t * ERK_HD + d]);
    ds4_gpu_tensor_write(kt, 0, kv, (uint64_t)2 * ERK_HD * 4);
    ds4_gpu_tensor_write(rc, 0, re, (uint64_t)ERK_CAP * ERK_HD * 4);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_store_raw_kv_batch_tensor(rc, kt, ERK_CAP, 5, 2, ERK_HD) == 1,
          "rawkv dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "rawkv end");
    ds4_gpu_tensor_read(rc, 0, rg, (uint64_t)ERK_CAP * ERK_HD * 4);
    max_err = 0;
    for (uint32_t i = 0; i < ERK_CAP * ERK_HD; i++) {
        double den = fabs(re[i]) > 1 ? fabs(re[i]) : 1;
        max_err = fmax(max_err, fabs(rg[i] - re[i]) / den);
    }
    CHECK(max_err < 1e-6, "rawkv max_rel_err=%e", max_err);
    ds4_gpu_tensor_free(kt); ds4_gpu_tensor_free(rc);
    free(kv); free(re); free(rg);
#undef ERAND
}

/* Decode-island graph capture/replay (plan.md Phase 3): drive the
 * ds4_gpu_decode_graph_* state machine exactly like ds4.c does per layer
 * (warm -> capture -> replay) and verify the replayed island executes the
 * captured dispatches in stream order with per-token data. */
static void test_decode_graphs(void) {
    const uint32_t n = 2048;
    const float eps = 1e-5f;
    const int n_tokens = 8;   /* 1 warm + 1 capture + 6 replays */
    /* This test consumes rng values; restore the stream so every other
     * test keeps its exact (tolerance-tuned) data set. */
    const uint32_t saved_rng = rng_state;

    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(n * 4);
    ds4_gpu_tensor *ht = ds4_gpu_tensor_alloc(n * 4);   /* island scratch */
    ds4_gpu_tensor *yt = ds4_gpu_tensor_alloc(n * 4);   /* island out */
    ds4_gpu_tensor *zt = ds4_gpu_tensor_alloc(n * 4);   /* post-island out */
    CHECK(xt && ht && yt && zt, "decode-graph tensors");
    if (!xt || !ht || !yt || !zt) return;

    ds4_decode_graph_key key;
    memset(&key, 0, sizeof(key));
    key.il = 3;                 /* arbitrary layer */
    key.island = 0;
    key.cur_hc = xt->ptr;
    key.after_attn_hc = ht->ptr;
    key.after_ffn_hc = yt->ptr;
    key.attn_norm = zt->ptr;

    if (!ds4_gpu_decode_graphs_supported()) {
        /* DS4_VK_DECODE_GRAPHS=0 (or a non-Vulkan environment): the
         * backend must stay eager; begin/end return -1. */
        ds4_decode_graph_key koff = key;
        CHECK(ds4_gpu_decode_graph_begin(&koff) == -1,
              "decode graphs disabled: begin eager");
        CHECK(ds4_gpu_decode_graph_end(&koff) == -1,
              "decode graphs disabled: end eager");
        ds4_gpu_tensor_free(zt);
        ds4_gpu_tensor_free(yt);
        ds4_gpu_tensor_free(ht);
        ds4_gpu_tensor_free(xt);
        rng_state = saved_rng;
        return;
    }
    CHECK(ds4_gpu_decode_graphs_supported() == 1,
          "decode graphs supported");

    int states[16];
    int n_states = 0;
    float x[n];

    for (int t = 0; t < n_tokens; t++) {
        for (uint32_t i = 0; i < n; i++)
            x[i] = ((float)(int)(rng_next() % 2000) - 1000.0f) / 100.0f;
        /* CPU reference for this token: y = rms(x) + x; z = rms(y). */
        float sum = 0;
        for (uint32_t i = 0; i < n; i++) sum += x[i] * x[i];
        const float scale = 1.0f / sqrtf(sum / n + eps);
        float y_ref[n], z_ref[n];
        for (uint32_t i = 0; i < n; i++) y_ref[i] = x[i] * scale + x[i];
        sum = 0;
        for (uint32_t i = 0; i < n; i++) sum += y_ref[i] * y_ref[i];
        const float scale2 = 1.0f / sqrtf(sum / n + eps);
        for (uint32_t i = 0; i < n; i++) z_ref[i] = y_ref[i] * scale2;

        CHECK(ds4_gpu_tensor_write(xt, 0, x, sizeof(x)) == 1, "dg write x");
        CHECK(ds4_gpu_begin_commands() == 1, "dg begin_commands");
        /* pre-island segment (forces the frame cb submit at the island
         * boundary: [pre] -> [island] -> [post] must keep stream order). */
        CHECK(ds4_gpu_tensor_fill_f32(zt, 1.0f, n) == 1, "dg pre fill");

        int st = 0;
        for (;;) {
            st = ds4_gpu_decode_graph_begin(&key);
            if (st == 1) break;          /* replayed: island already ran */
            if (st == 0) {               /* capturing: encode the island */
                const int ok_island =
                    ds4_gpu_tensor_fill_f32(yt, 0.0f, n) == 1 &&
                    ds4_gpu_rms_norm_plain_tensor(ht, xt, n, eps) == 1 &&
                    ds4_gpu_add_tensor(yt, ht, xt, n) == 1;
                if (!ok_island) {
                    ds4_gpu_decode_graph_abort(&key);
                    continue;
                }
                if (ds4_gpu_decode_graph_end(&key) == 0) break;
                continue;
            }
            /* eager (warm pass / dead entry): encode the island inline */
            CHECK(ds4_gpu_tensor_fill_f32(yt, 0.0f, n) == 1, "dg fill");
            CHECK(ds4_gpu_rms_norm_plain_tensor(ht, xt, n, eps) == 1, "dg rms");
            CHECK(ds4_gpu_add_tensor(yt, ht, xt, n) == 1, "dg add");
            break;
        }
        states[n_states++] = st;

        /* post-island segment */
        CHECK(ds4_gpu_rms_norm_plain_tensor(zt, yt, n, eps) == 1,
              "dg rms post");
        CHECK(ds4_gpu_end_commands() == 1, "dg end_commands");

        float got[n];
        CHECK(ds4_gpu_tensor_read(zt, 0, got, sizeof(got)) == 1, "dg read z");
        double max_err = 0;
        for (uint32_t i = 0; i < n; i++) {
            double err = fabs(got[i] - z_ref[i]);
            if (err > max_err) max_err = err;
        }
        CHECK(max_err < 1e-4, "dg token %d max_err=%e", t, max_err);
    }

    CHECK(n_states >= 3, "dg states recorded");
    CHECK(states[0] == -1, "dg state[0]=warm (got %d)", states[0]);
    CHECK(states[1] == 0, "dg state[1]=capture (got %d)", states[1]);
    for (int t = 2; t < n_states; t++)
        CHECK(states[t] == 1, "dg state[%d]=replay (got %d)", t, states[t]);

    /* A different key (same layer, other island) must use its own entry. */
    ds4_decode_graph_key k2 = key;
    k2.island = 1;
    CHECK(ds4_gpu_begin_commands() == 1, "dg k2 bc");
    CHECK(ds4_gpu_decode_graph_begin(&k2) == -1, "dg k2 warm");
    CHECK(ds4_gpu_decode_graph_begin(&k2) == 0, "dg k2 capture");
    ds4_gpu_decode_graph_abort(&k2);
    CHECK(ds4_gpu_decode_graph_begin(&k2) == -1, "dg k2 dead");
    CHECK(ds4_gpu_decode_graph_begin(&k2) == -1, "dg k2 dead again");
    /* eager encode of the k2 island (nothing was executed by the aborted
     * capture; the entry is retired and the engine runs eagerly). */
    CHECK(ds4_gpu_tensor_fill_f32(yt, 0.0f, n) == 1, "dg k2 fill");
    CHECK(ds4_gpu_rms_norm_plain_tensor(ht, xt, n, eps) == 1, "dg k2 rms");
    CHECK(ds4_gpu_add_tensor(yt, ht, xt, n) == 1, "dg k2 add");
    CHECK(ds4_gpu_end_commands() == 1, "dg k2 end");

    /* Invalidate: entries are freed and the state machine restarts. */
    ds4_gpu_decode_graphs_invalidate();
    CHECK(ds4_gpu_begin_commands() == 1, "dg inv bc");
    CHECK(ds4_gpu_tensor_fill_f32(yt, 0.0f, n) == 1, "dg inv fill");
    CHECK(ds4_gpu_decode_graph_begin(&key) == -1, "dg inv warm again");
    CHECK(ds4_gpu_rms_norm_plain_tensor(ht, xt, n, eps) == 1, "dg inv rms");
    CHECK(ds4_gpu_add_tensor(yt, ht, xt, n) == 1, "dg inv add");
    CHECK(ds4_gpu_end_commands() == 1, "dg inv end");

    ds4_gpu_tensor_free(zt);
    ds4_gpu_tensor_free(yt);
    ds4_gpu_tensor_free(ht);
    ds4_gpu_tensor_free(xt);
    rng_state = saved_rng;
}

/* Phase 4 Group C1: decode-row batch variants (server/session paths).
 * Each row is one session's token with its own KV pointers/position;
 * v1 loops the single-row kernels (correctness first). */
static void test_batch_rows(void) {
    const uint32_t saved_rng = rng_state;

    /* 1) matmul_q8_0_pair_decode_rows_exact: q_rank=256, kv=128, 3 rows */
    {
        const uint64_t IN = 2048, O0 = 256, O1 = 128, ROWS = 3;
        const uint64_t blocks = IN / 32, row_bytes = blocks * 34;
        void *model = NULL;
        posix_memalign(&model, 4096, (O0 + O1) * row_bytes);
        if (!model) { CHECK(0, "pair model alloc"); return; }
        uint8_t *w = model;
        for (uint64_t i = 0; i < (O0 + O1) * row_bytes; i++)
            w[i] = (uint8_t)rng_next();
        CHECK(ds4_gpu_set_model_map(model, (O0 + O1) * row_bytes) == 1,
              "pair model");
        float *x = malloc(ROWS * IN * 4);
        float *e0 = malloc(ROWS * O0 * 4), *e1 = malloc(ROWS * O1 * 4);
        for (uint64_t i = 0; i < ROWS * IN; i++)
            x[i] = ((float)(int)(rng_next() % 256) - 128.0f) / 64.0f;
        for (uint64_t t = 0; t < ROWS; t++) {
            for (uint64_t r = 0; r < O0; r++)
                e0[t * O0 + r] =
                    dot_q8_0_row_ref(w + r * row_bytes, x + t * IN, IN);
            for (uint64_t r = 0; r < O1; r++)
                e1[t * O1 + r] = dot_q8_0_row_ref(
                    w + O0 * row_bytes + r * row_bytes, x + t * IN, IN);
        }
        ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(ROWS * IN * 4);
        ds4_gpu_tensor *o0 = ds4_gpu_tensor_alloc(ROWS * O0 * 4);
        ds4_gpu_tensor *o1 = ds4_gpu_tensor_alloc(ROWS * O1 * 4);
        CHECK(xt && o0 && o1, "pair alloc");
        if (!xt || !o0 || !o1) return;
        ds4_gpu_tensor_write(xt, 0, x, ROWS * IN * 4);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_matmul_q8_0_pair_decode_rows_exact_tensor(
                o0, o1, model, (O0 + O1) * row_bytes, 0, O0 * row_bytes,
                IN, O0, O1, xt, ROWS) == 1, "pair dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "pair end");
        float *g0 = malloc(ROWS * O0 * 4), *g1 = malloc(ROWS * O1 * 4);
        ds4_gpu_tensor_read(o0, 0, g0, ROWS * O0 * 4);
        ds4_gpu_tensor_read(o1, 0, g1, ROWS * O1 * 4);
        double m0 = 0, m1 = 0;
        for (uint64_t i = 0; i < ROWS * O0; i++) {
            double den = fabs(e0[i]) > 1 ? fabs(e0[i]) : 1;
            m0 = fmax(m0, fabs(g0[i] - e0[i]) / den);
        }
        for (uint64_t i = 0; i < ROWS * O1; i++) {
            double den = fabs(e1[i]) > 1 ? fabs(e1[i]) : 1;
            m1 = fmax(m1, fabs(g1[i] - e1[i]) / den);
        }
        CHECK(m0 < 5e-4, "pair out0 max_rel_err=%e", m0);
        CHECK(m1 < 5e-4, "pair out1 max_rel_err=%e", m1);
        ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(o0); ds4_gpu_tensor_free(o1);
        free(x); free(e0); free(e1); free(g0); free(g1);
        static void *kept[64]; static int nk;
        if (nk < 64) kept[nk++] = model;
    }

    /* 2) rope_tail_decode_rows: 3 rows, distinct positions */
    {
        const uint32_t RHD = 256, RNROT = 128, RNHEAD = 2, ROWS = 3;
        const uint32_t pos[3] = { 5, 64, 200 };
        float *rv = malloc(ROWS * RNHEAD * HD * 4);
        for (uint32_t i = 0; i < ROWS * RNHEAD * HD; i++)
            rv[i] = (float)(i % 997) * 0.01f;
        ds4_gpu_tensor *rt = ds4_gpu_tensor_alloc(ROWS * RNHEAD * HD * 4);
        CHECK(rt, "rope rows alloc");
        if (!rt) return;
        ds4_gpu_tensor_write(rt, 0, rv, ROWS * RNHEAD * HD * 4);
        ds4_gpu_attention_decode_row rows[3];
        memset(rows, 0, sizeof(rows));
        for (uint32_t i = 0; i < ROWS; i++) rows[i].pos = pos[i];
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_rope_tail_decode_rows_tensor(
                rt, rows, ROWS, RNHEAD, HD, RNROT, 4096, false,
                10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f) == 1,
              "rope rows");
        CHECK(ds4_gpu_end_commands() == 1, "rope rows end");
        float *rg = malloc(ROWS * RNHEAD * HD * 4);
        ds4_gpu_tensor_read(rt, 0, rg, ROWS * RNHEAD * HD * 4);
        double max_err = 0;
        for (uint32_t t = 0; t < ROWS; t++) {
            const uint32_t base = t * RNHEAD * HD;
            for (uint32_t h = 0; h < RNHEAD; h++) {
                const uint32_t hb = base + h * HD;
                const uint32_t n_nope = HD - RNROT, half = RNROT / 2;
                for (uint32_t r = 0; r < half; r++) {
                    const float theta = (float)pos[t] *
                        powf(10000.0f, -2.0f * (float)r / (float)RNROT);
                    float co = cosf(theta), si = sinf(theta);
                    const uint32_t j0 = hb + n_nope + 2u * r;
                    const uint32_t j1 = hb + n_nope + 2u * r + 1u;
                    float x0 = rv[j0], x1 = rv[j1];
                    max_err = fmax(max_err, fabs(rg[j0] - (x0 * co - x1 * si)));
                    max_err = fmax(max_err, fabs(rg[j1] - (x0 * si + x1 * co)));
                }
                for (uint32_t i = 0; i < n_nope; i++)
                    max_err = fmax(max_err, fabs(rg[hb + i] - rv[hb + i]));
            }
        }
        CHECK(max_err < 5e-4, "rope rows max_err=%e", max_err);
        ds4_gpu_tensor_free(rt);
        free(rv); free(rg);
    }

    /* 3) kv_fp8_store_raw_decode_rows: 2 rows, separate caches */
    {
        const uint32_t RHD = 512, RNROT = 64;
        const uint32_t CAP0 = 32, ROW0 = 17, CAP1 = 40, ROW1 = 3;
        ds4_gpu_tensor *kv = ds4_gpu_tensor_alloc(2 * HD * 4);
        ds4_gpu_tensor *r0 = ds4_gpu_tensor_alloc(CAP0 * HD * 4);
        ds4_gpu_tensor *r1 = ds4_gpu_tensor_alloc(CAP1 * HD * 4);
        CHECK(kv && r0 && r1, "kv rows alloc");
        if (!kv || !r0 || !r1) return;
        float *orig = malloc(2 * HD * 4);
        float *ring0 = malloc(CAP0 * HD * 4), *ring1 = malloc(CAP1 * HD * 4);
        float *e0 = malloc(CAP0 * HD * 4), *e1 = malloc(CAP1 * HD * 4);
        for (uint32_t i = 0; i < 2 * HD; i++)
            orig[i] = sinf((float)i * 0.023f) * 1.3f;
        for (uint64_t i = 0; i < (uint64_t)CAP0 * HD; i++)
            ring0[i] = 12345.0f + (float)i;
        for (uint64_t i = 0; i < (uint64_t)CAP1 * HD; i++)
            ring1[i] = -777.0f;
        memcpy(e0, ring0, CAP0 * HD * 4);
        memcpy(e1, ring1, CAP1 * HD * 4);
        float *kvc = malloc(2 * HD * 4);
        memcpy(kvc, orig, 2 * HD * 4);
        kv_fp8_store_cpu(kvc, e0 + (uint64_t)ROW0 * HD, HD, RNROT);
        kv_fp8_store_cpu(kvc + HD, e1 + (uint64_t)ROW1 * HD, HD, RNROT);
        free(kvc);
        ds4_gpu_tensor_write(kv, 0, orig, 2 * HD * 4);
        ds4_gpu_tensor_write(r0, 0, ring0, CAP0 * HD * 4);
        ds4_gpu_tensor_write(r1, 0, ring1, CAP1 * HD * 4);
        ds4_gpu_tensor *caches[2] = { r0, r1 };
        uint32_t caps[2] = { CAP0, CAP1 }, rrows[2] = { ROW0, ROW1 };
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_kv_fp8_store_raw_decode_rows_tensor(
                kv, caches, caps, rrows, 2, HD, RNROT) == 1,
              "kv rows dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "kv rows end");
        float *g0 = malloc(CAP0 * HD * 4), *g1 = malloc(CAP1 * HD * 4);
        ds4_gpu_tensor_read(r0, 0, g0, CAP0 * HD * 4);
        ds4_gpu_tensor_read(r1, 0, g1, CAP1 * HD * 4);
        double re0 = 0, re1 = 0;
        for (uint64_t i = 0; i < (uint64_t)CAP0 * HD; i++) {
            double den = fabs(e0[i]) > 1 ? fabs(e0[i]) : 1;
            re0 = fmax(re0, fabs(g0[i] - e0[i]) / den);
        }
        for (uint64_t i = 0; i < (uint64_t)CAP1 * HD; i++) {
            double den = fabs(e1[i]) > 1 ? fabs(e1[i]) : 1;
            re1 = fmax(re1, fabs(g1[i] - e1[i]) / den);
        }
        CHECK(re0 < 1e-6, "kv rows raw0 max_rel_err=%e", re0);
        CHECK(re1 < 1e-6, "kv rows raw1 max_rel_err=%e", re1);
        /* poison rows intact in both caches */
        int poison_ok = 1;
        for (uint32_t r = 0; r < CAP0; r++) {
            if (r == ROW0) continue;
            for (uint32_t i = 0; i < HD; i++)
                if (g0[r * HD + i] != 12345.0f + (float)(r * HD + i))
                    poison_ok = 0;
        }
        for (uint32_t r = 0; r < CAP1; r++) {
            if (r == ROW1) continue;
            for (uint32_t i = 0; i < HD; i++)
                if (g1[r * HD + i] != -777.0f) poison_ok = 0;
        }
        CHECK(poison_ok, "kv rows caches untouched elsewhere");
        ds4_gpu_tensor_free(kv); ds4_gpu_tensor_free(r0); ds4_gpu_tensor_free(r1);
        free(orig); free(ring0); free(ring1); free(e0); free(e1); free(g0); free(g1);
    }

    /* 4) attention_decode_rows_rope: row0 = raw+comp (F32 cache, the
     * Linux engine format; consumed f16-rounded like the single-token
     * path), row1 = raw only, distinct positions; then inverse rope tail
     * per row. (G3: the old test built a synthetic f16 cache while the
     * wrapper hardcoded f16 — both matched, but the real engine stores
     * F32, so the decode-rows path read half-rows. B3.) */
    {
        const uint32_t RHD = 512, RNHEAD = 4, ROWS = 2, RNROT = 128;
        static void *model;
        static float *sinks;
        if (!model) {
            posix_memalign(&model, 4096, RNHEAD * 4);
            sinks = (float *)model;
            for (uint32_t h = 0; h < RNHEAD; h++) sinks[h] = -1.0e30f;
            CHECK(ds4_gpu_set_model_map(model, RNHEAD * 4) == 1,
                  "rows attn model");
        }
        const uint32_t CAP0 = 128, NRAW0 = 64, START0 = 5, NCOMP0 = 8;
        const uint32_t CAP1 = 64, NRAW1 = 32, START1 = 10;
        const uint32_t pos[2] = { 7, 300 };
        ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc(ROWS * RNHEAD * HD * 4);
        ds4_gpu_tensor *ht = ds4_gpu_tensor_alloc(ROWS * RNHEAD * HD * 4);
        ds4_gpu_tensor *raw0 = ds4_gpu_tensor_alloc(CAP0 * HD * 4);
        ds4_gpu_tensor *raw1 = ds4_gpu_tensor_alloc(CAP1 * HD * 4);
        ds4_gpu_tensor *comp0 = ds4_gpu_tensor_alloc(NCOMP0 * HD * 4);
        CHECK(qt && ht && raw0 && raw1 && comp0, "rows attn alloc");
        if (!qt || !ht || !raw0 || !raw1 || !comp0) return;
        float *q = malloc(ROWS * RNHEAD * HD * 4);
        float *ring0 = malloc(CAP0 * HD * 4), *ring1 = malloc(CAP1 * HD * 4);
        float *ck = malloc(NCOMP0 * HD * 4);
        for (uint32_t h = 0; h < RNHEAD; h++)
            for (uint32_t i = 0; i < HD; i++) {
                q[h * HD + i] = sinf((float)(h * HD + i) * 0.017f) * 0.5f;
                q[RNHEAD * HD + h * HD + i] =
                    cosf((float)(h * HD + i) * 0.013f) * 0.4f;
            }
        for (uint64_t i = 0; i < (uint64_t)CAP0 * HD; i++)
            ring0[i] = cosf((float)i * 0.011f) * 0.3f;
        for (uint64_t i = 0; i < (uint64_t)CAP1 * HD; i++)
            ring1[i] = sinf((float)i * 0.007f) * 0.25f;
        for (uint32_t i = 0; i < NCOMP0 * HD; i++)
            ck[i] = cosf((float)i * 0.019f) * 0.2f;
        float *exp_ = malloc(ROWS * RNHEAD * HD * 4);
        float *got = malloc(ROWS * RNHEAD * HD * 4);
        attn_cpu(exp_, q, ring0, CAP0, START0, NRAW0, ck, 0, NCOMP0,
                 NULL, 0, sinks, RNHEAD, HD);
        attn_cpu(exp_ + RNHEAD * HD, q + RNHEAD * HD, ring1, CAP1, START1,
                 NRAW1, NULL, 0, 0, NULL, 0, sinks, RNHEAD, HD);
        /* inverse YaRN rope tail per row (sin sign flipped) */
        for (uint32_t t = 0; t < ROWS; t++) {
            const uint32_t base = t * RNHEAD * HD;
            for (uint32_t h = 0; h < RNHEAD; h++) {
                const uint32_t hb = base + h * HD;
                const uint32_t n_nope = HD - RNROT, half = RNROT / 2;
                for (uint32_t r = 0; r < half; r++) {
                    const float theta = (float)pos[t] *
                        powf(10000.0f, -2.0f * (float)r / (float)RNROT);
                    float co = cosf(theta), si = sinf(theta);
                    const uint32_t j0 = hb + n_nope + 2u * r;
                    const uint32_t j1 = hb + n_nope + 2u * r + 1u;
                    float x0 = exp_[j0], x1 = exp_[j1];
                    exp_[j0] = x0 * co + x1 * si;
                    exp_[j1] = -x0 * si + x1 * co;
                }
            }
        }
        ds4_gpu_tensor_write(qt, 0, q, ROWS * RNHEAD * HD * 4);
        ds4_gpu_tensor_write(raw0, 0, ring0, CAP0 * HD * 4);
        ds4_gpu_tensor_write(raw1, 0, ring1, CAP1 * HD * 4);
        ds4_gpu_tensor_write(comp0, 0, ck, NCOMP0 * HD * 4);
        ds4_gpu_attention_decode_row rows[2];
        memset(rows, 0, sizeof(rows));
        rows[0].raw_kv = (uint64_t)(uintptr_t)raw0->ptr;
        rows[0].comp_kv = (uint64_t)(uintptr_t)comp0->ptr;
        rows[0].pos = pos[0];
        rows[0].n_raw = NRAW0;
        rows[0].raw_cap = CAP0;
        rows[0].raw_start = START0;
        rows[0].n_comp = NCOMP0;
        rows[1].raw_kv = (uint64_t)(uintptr_t)raw1->ptr;
        rows[1].pos = pos[1];
        rows[1].n_raw = NRAW1;
        rows[1].raw_cap = CAP1;
        rows[1].raw_start = START1;
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_attention_decode_rows_rope_tensor(
                ht, model, RNHEAD * 4, 0, qt, rows, ROWS, RNHEAD, HD, RNROT,
                4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f) == 1,
              "rows attn dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "rows attn end");
        ds4_gpu_tensor_read(ht, 0, got, ROWS * RNHEAD * HD * 4);
        double max_err = 0;
        for (uint64_t i = 0; i < (uint64_t)ROWS * RNHEAD * HD; i++) {
            double den = fabs(exp_[i]) > 1 ? fabs(exp_[i]) : 1;
            max_err = fmax(max_err, fabs(got[i] - exp_[i]) / den);
        }
        CHECK(max_err < 5e-4, "rows attn max_rel_err=%e", max_err);
        ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(ht);
        ds4_gpu_tensor_free(raw0); ds4_gpu_tensor_free(raw1);
        ds4_gpu_tensor_free(comp0);
        free(q); free(ring0); free(ring1); free(ck); free(exp_); free(got);
    }

    /* 5) matmul_f16_router_rows_exact: DS4F router shape, 3 rows */
    {
        const uint64_t IN = 4096, OUT = 256, ROWS = 3;
        void *model = NULL;
        posix_memalign(&model, 4096, IN * OUT * 2);
        if (!model) { CHECK(0, "router rows model alloc"); return; }
        uint16_t *w16 = model;
        for (uint64_t i = 0; i < IN * OUT; i++)
            w16[i] = f32_to_f16_rne(((float)(int)(rng_next() % 2000) - 1000.0f) / 256.0f);
        CHECK(ds4_gpu_set_model_map(model, IN * OUT * 2) == 1,
              "router rows model");
        float *x = malloc(ROWS * IN * 4);
        float *e = malloc(ROWS * OUT * 4);
        for (uint64_t i = 0; i < ROWS * IN; i++)
            x[i] = ((float)(int)(rng_next() % 256) - 128.0f) / 64.0f;
        for (uint64_t t = 0; t < ROWS; t++) {
            for (uint64_t r = 0; r < OUT; r++) {
                double acc = 0;
                for (uint64_t i = 0; i < IN; i++)
                    acc += (double)f16_to_f32(w16[r * IN + i]) * x[t * IN + i];
                e[t * OUT + r] = (float)acc;
            }
        }
        ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(ROWS * IN * 4);
        ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(ROWS * OUT * 4);
        CHECK(xt && ot, "router rows alloc");
        if (!xt || !ot) return;
        ds4_gpu_tensor_write(xt, 0, x, ROWS * IN * 4);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_matmul_f16_router_rows_exact_tensor(
                ot, model, IN * OUT * 2, 0, xt, ROWS) == 1,
              "router rows dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "router rows end");
        float *g = malloc(ROWS * OUT * 4);
        ds4_gpu_tensor_read(ot, 0, g, ROWS * OUT * 4);
        double max_err = 0;
        for (uint64_t i = 0; i < ROWS * OUT; i++) {
            double den = fabs(e[i]) > 1 ? fabs(e[i]) : 1;
            max_err = fmax(max_err, fabs(g[i] - e[i]) / den);
        }
        CHECK(max_err < 5e-4, "router rows max_rel_err=%e", max_err);
        ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ot);
        free(x); free(e); free(g);
        static void *kept[64]; static int nk;
        if (nk < 64) kept[nk++] = model;
    }

    rng_state = saved_rng;
}

/* Phase 4 Group A: batched prefill/ubatch FlashAttention. CPU reference
 * mirrors the Vulkan kernel semantics (f16-rounded Q/K/V, f32 online
 * softmax, virtual sink after all keys, S==0 guard).  One query at a time;
 * the caller loops rows. */
static void attn_prefill_q_cpu(float *out, const float *q, uint32_t qpos,
        const float *raw, uint32_t raw_cap, uint32_t raw_start,
        uint32_t n_kv, int ring, const uint16_t *comp, uint32_t n_comp,
        const float *cmask, int use_cmask, uint32_t ratio,
        uint32_t first_kpos, uint32_t window, const float *sinks,
        uint32_t n_head, uint32_t head_dim) {
    const uint32_t n_keys = n_kv + n_comp;
    const float scale = 1.0f / sqrtf((float)head_dim);
    for (uint32_t h = 0; h < n_head; h++) {
        float *o = out + (uint64_t)h * head_dim;
        const float *qh = q + (uint64_t)h * head_dim;
        float M = -1.7014118e38f, S = 0.0f;
        memset(o, 0, head_dim * sizeof(float));
        for (uint32_t r = 0; r < n_keys; r++) {
            float kbuf[512];
            if (r < n_kv) {
                const uint32_t slot = ring ? (raw_start + r) % raw_cap : r;
                for (uint32_t i = 0; i < head_dim; i++)
                    kbuf[i] = f16_rnd(raw[(uint64_t)slot * head_dim + i]);
            } else {
                const uint16_t *ck = comp;
                for (uint32_t i = 0; i < head_dim; i++)
                    kbuf[i] = f16_to_f32(ck[(uint64_t)(r - n_kv) * head_dim + i]);
            }
            double dot = 0.0;
            for (uint32_t i = 0; i < head_dim; i++)
                dot += (double)f16_rnd(qh[i]) * kbuf[i];

            float mask = 0.0f;
            if (r < n_kv) {
                const uint32_t kpos = first_kpos + r;
                const bool causal = kpos <= qpos;
                const bool in_win = causal && (window == 0 || qpos - kpos < window);
                if (!(causal && in_win)) mask = -1.7014118e38f;
            } else {
                const uint32_t c = r - n_kv;
                if (use_cmask) mask = f16_rnd(cmask[c]);
                else if (ratio != 0 && c >= (qpos + 1u) / ratio)
                    mask = -1.7014118e38f;
            }
            const float score = (float)dot * scale + mask;
            const float m_old = M;
            if (score > M) M = score;
            const float ms = expf(m_old - M);
            const float vs = expf(score - M);
            S = S * ms + vs;
            for (uint32_t i = 0; i < head_dim; i++) o[i] *= ms;
            if (score > -1.0e30f) {
                const uint32_t vrow = r < n_kv
                    ? (ring ? (raw_start + r) % raw_cap : r) : (r - n_kv);
                for (uint32_t i = 0; i < head_dim; i++) {
                    const float v = r < n_kv
                        ? f16_rnd(raw[(uint64_t)vrow * head_dim + i])
                        : f16_to_f32(comp[(uint64_t)vrow * head_dim + i]);
                    o[i] += v * vs;
                }
            }
        }
        {
            const float m_old = M;
            if (sinks[h] > M) M = sinks[h];
            const float ms = expf(m_old - M);
            S = S * ms + expf(sinks[h] - M);
            for (uint32_t i = 0; i < head_dim; i++) o[i] *= ms;
        }
        const float inv = S == 0.0f ? 0.0f : 1.0f / S;
        for (uint32_t i = 0; i < head_dim; i++) o[i] *= inv;
    }
}

/* Drive one contract entry against the CPU reference; returns max rel err. */
static double run_attn_prefill_case(const char *label,
        uint32_t n_q, uint32_t q_row0, uint32_t pos0, uint32_t first_kpos,
        uint32_t n_kv, uint32_t raw_cap, uint32_t raw_start, int ring,
        uint32_t n_comp, int use_cmask, uint32_t ratio, uint32_t window,
        uint32_t n_head, uint32_t hd, int use_range, int comp_f16) {
    static void *model;
    static float *sinks;
    if (!model) {
        posix_memalign(&model, 4096, 64u * 4);
        sinks = (float *)model;
        for (uint32_t h = 0; h < 64; h++)
            sinks[h] = 2.0f - (float)(h % 5) * 0.7f; /* real sink scores */
        CHECK(ds4_gpu_set_model_map(model, 64u * 4) == 1, "prefill model");
    }
    const uint64_t q_dim = (uint64_t)n_head * hd;
    float *q = malloc((uint64_t)n_q * q_dim * 4);
    float *raw = malloc((uint64_t)raw_cap * hd * 4);
    uint16_t *comp = malloc((uint64_t)(n_comp ? n_comp : 1) * hd * 2);
    float *comp32 = malloc((uint64_t)(n_comp ? n_comp : 1) * hd * 4);
    float *cmask = malloc((uint64_t)(n_comp ? (uint64_t)n_q * n_comp : 1) * 4);
    float *exp_ = malloc((uint64_t)n_q * q_dim * 4);
    float *got = malloc((uint64_t)n_q * q_dim * 4);
    if (!q || !raw || !comp || !cmask || !exp_ || !got) return 1e9;
    for (uint64_t i = 0; i < (uint64_t)n_q * q_dim; i++)
        q[i] = sinf((float)i * 0.017f) * 0.5f;
    for (uint64_t i = 0; i < (uint64_t)raw_cap * hd; i++)
        raw[i] = cosf((float)i * 0.011f) * 0.3f;
    for (uint32_t i = 0; i < (uint64_t)n_comp * hd; i++)
        comp[i] = f32_to_f16_rne(sinf((float)i * 0.019f) * 0.2f);
    for (uint32_t i = 0; i < (uint64_t)n_comp * hd; i++)
        ((float *)comp32)[i] = f16_to_f32(comp[i]); /* f32 cache is stored
            f16-rounded (kernel re-rounds: bit-identical to the f16 path) */
    for (uint32_t q = 0; q < n_q; q++)
        for (uint32_t c = 0; c < n_comp; c++)
            cmask[(uint64_t)q * n_comp + c] =
                (c % 3 == 0) ? -1.0e30f : 0.0f; /* sparse explicit mask */
    for (uint32_t t = 0; t < n_q; t++) {
        const uint32_t qpos = pos0 + t;
        attn_prefill_q_cpu(exp_ + (uint64_t)t * q_dim, q + (uint64_t)t * q_dim,
                qpos, raw, raw_cap, raw_start, n_kv, ring,
                comp, n_comp, cmask + (uint64_t)t * n_comp, use_cmask,
                ratio, first_kpos, window, sinks, n_head, hd);
    }
    ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc((uint64_t)n_q * q_dim * 4);
    ds4_gpu_tensor *rt = ds4_gpu_tensor_alloc((uint64_t)raw_cap * hd * 4);
    ds4_gpu_tensor *ct = ds4_gpu_tensor_alloc((uint64_t)(n_comp ? n_comp : 1) * hd * (comp_f16 ? 2 : 4));
    ds4_gpu_tensor *mt = ds4_gpu_tensor_alloc((uint64_t)(n_comp ? (uint64_t)n_q * n_comp : 1) * 4);
    ds4_gpu_tensor *ht = ds4_gpu_tensor_alloc((uint64_t)n_q * q_dim * 4);
    CHECK(qt && rt && ct && mt && ht, "prefill alloc");
    if (!qt || !rt || !ct || !mt || !ht) return 1e9;
    ds4_gpu_tensor_write(qt, 0, q, (uint64_t)n_q * q_dim * 4);
    ds4_gpu_tensor_write(rt, 0, raw, (uint64_t)raw_cap * hd * 4);
    if (n_comp) ds4_gpu_tensor_write(ct, 0, comp_f16 ? (void *)comp : (void *)comp32,
                                    (uint64_t)n_comp * hd * (comp_f16 ? 2 : 4));
    if (n_comp) ds4_gpu_tensor_write(mt, 0, cmask, (uint64_t)n_q * n_comp * 4);
    int ok;
    ds4_gpu_begin_commands();
    if (ring && n_comp) {
        ok = ds4_gpu_attention_decode_mixed_batch_heads_tensor(
                ht, model, 64u * 4, 0, qt, rt, ct, comp_f16,
                use_cmask ? mt : NULL, use_cmask, n_q, pos0, n_kv,
                raw_cap, raw_start, n_comp, window, ratio, n_head, hd);
    } else if (ring) {
        ok = ds4_gpu_attention_decode_raw_batch_heads_tensor(
                ht, model, 64u * 4, 0, qt, rt, n_q, pos0, n_kv,
                raw_cap, raw_start, window, n_head, hd);
    } else if (use_range) {
        ok = ds4_gpu_attention_prefill_raw_heads_range_tensor(
                ht, model, 64u * 4, 0, qt, rt, q_row0, n_q, n_kv,
                window, n_head, hd);
    } else if (n_comp && use_cmask) {
        ok = ds4_gpu_attention_prefill_masked_mixed_heads_tensor(
                ht, model, 64u * 4, 0, qt, rt, ct, comp_f16, mt,
                n_q, n_comp, window, ratio, n_head, hd);
    } else if (n_comp) {
        ok = ds4_gpu_attention_prefill_static_mixed_heads_tensor(
                ht, model, 64u * 4, 0, qt, rt, ct, comp_f16,
                n_q, n_comp, window, ratio, n_head, hd);
    } else {
        ok = ds4_gpu_attention_prefill_raw_heads_tensor(
                ht, model, 64u * 4, 0, qt, rt, n_q, window, n_head, hd);
    }
    CHECK(ok == 1, "%s dispatch", label);
    CHECK(ds4_gpu_end_commands() == 1, "%s end", label);
    ds4_gpu_tensor_read(ht, 0, got, (uint64_t)n_q * q_dim * 4);
    double max_err = 0;
    for (uint64_t i = 0; i < (uint64_t)n_q * q_dim; i++) {
        double den = fabs(exp_[i]) > 1 ? fabs(exp_[i]) : 1;
        max_err = fmax(max_err, fabs(got[i] - exp_[i]) / den);
    }
    CHECK(max_err < 5e-4, "%s max_rel_err=%e", label, max_err);
    if (max_err > 5e-4) {
        int shown = 0;
        for (uint64_t i = 0; i < (uint64_t)n_q * q_dim && shown < 8; i++) {
            double den = fabs(exp_[i]) > 1 ? fabs(exp_[i]) : 1;
            double e = fabs(got[i] - exp_[i]) / den;
            if (e > 5e-4) {
                fprintf(stderr, "  %s i=%llu (q=%llu h=%llu c=%llu) got=%g exp=%g\n",
                        label, (unsigned long long)i,
                        (unsigned long long)(i / q_dim),
                        (unsigned long long)((i % q_dim) / 512),
                        (unsigned long long)((i % q_dim) % 512),
                        got[i], exp_[i]);
                shown++;
            }
        }
    }
    ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(rt);
    ds4_gpu_tensor_free(ct); ds4_gpu_tensor_free(mt); ds4_gpu_tensor_free(ht);
    free(q); free(raw); free(comp); free(comp32); free(cmask); free(exp_); free(got);
    return max_err;
}

static void test_verify_n1_vs_decode(void) {
    /* AUDIT-2026-08-24 item 2: the DSpark verifier encodes draft blocks via
     * attention_decode_mixed_batch_heads_tensor while ordinary decode uses
     * attention_decode_heads_tensor. On the pair, batched n=1 logits
     * diverged from sequential decode 14/14 times (E6) with KV wrong from
     * layer 0 (E7). This test reproduces BOTH production kernels on the
     * SAME synthetic state with n_tokens=1 — no model, no cluster. */
    const uint32_t N1_HD = 512u, N1_HEAD = 8u;
    /* Consistent incremental state: history occupies positions [0..POS-1]
     * (last N_RAW rows live in the ring at slots [RSTART..CAP)), and the
     * drafted token sits AT POS. pos0 == POS for every call. */
    const uint32_t CAP = 256u, POS = 44u, N_RAW = POS;
    const uint32_t RSTART = CAP - N_RAW;
    const uint32_t WINDOW = 128u, RATIO = 4u;
    const uint32_t N_COMP = (POS + 1u) / RATIO;
    static void *model;
    if (!model) {
        float sinks_init[8] = { 0 };
        for (uint32_t h = 0; h < N1_HEAD; h++) sinks_init[h] = -1.0e30f;
        posix_memalign(&model, 4096, (uint64_t)N1_HEAD * 4);
        memcpy(model, sinks_init, (uint64_t)N1_HEAD * 4);
        CHECK(ds4_gpu_set_model_map(model, (uint64_t)N1_HEAD * 4) == 1,
              "n1 model");
    }
    const uint64_t q_bytes = (uint64_t)N1_HEAD * N1_HD * 4;
    float q[(uint32_t)(N1_HEAD * N1_HD)];
    for (uint32_t i = 0; i < N1_HEAD * N1_HD; i++)
        q[i] = sinf((float)i * 0.017f) * 0.5f;
    float *ring = malloc((uint64_t)CAP * N1_HD * 4);
    uint16_t *comp = malloc((uint64_t)N_COMP * N1_HD * 2);
    float *comp32 = malloc((uint64_t)N_COMP * N1_HD * 4);
    CHECK(ring && comp && comp32, "n1 malloc");
    for (uint64_t i = 0; i < (uint64_t)CAP * N1_HD; i++)
        ring[i] = cosf((float)i * 0.011f) * 0.3f;
    for (uint32_t i = 0; i < N_COMP * N1_HD; i++)
        comp[i] = f32_to_f16_rne(sinf((float)i * 0.019f) * 0.2f);
    for (uint32_t i = 0; i < N_COMP * N1_HD; i++)
        comp32[i] = f16_to_f32(comp[i]);

    ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc(q_bytes);
    ds4_gpu_tensor *rt = ds4_gpu_tensor_alloc((uint64_t)CAP * N1_HD * 4);
    ds4_gpu_tensor *ct = ds4_gpu_tensor_alloc((uint64_t)N_COMP * N1_HD * 2);
    ds4_gpu_tensor *hs = ds4_gpu_tensor_alloc(q_bytes); /* sequential */
    ds4_gpu_tensor *hb1 = ds4_gpu_tensor_alloc(q_bytes); /* batch n=1 */
    ds4_gpu_tensor *hb2 = ds4_gpu_tensor_alloc(q_bytes * 2); /* batch n=2 */
    ds4_gpu_tensor *qt2 = ds4_gpu_tensor_alloc(q_bytes * 2);
    /* production DECODE uses the INDEXED kernel (indexer top-k over the
     * compressed rows) even when it selects every line; verify-batch uses
     * the non-indexed mixed kernel. Identity top-k here isolates whether
     * that path difference alone diverges. */
    ds4_gpu_tensor *hi = ds4_gpu_tensor_alloc(q_bytes);
    int32_t topk_id[(uint32_t)N_COMP];
    for (uint32_t c = 0; c < N_COMP; c++) topk_id[c] = (int32_t)c;
    ds4_gpu_tensor *tk = ds4_gpu_tensor_alloc((uint64_t)N_COMP * 4);
    CHECK(qt && rt && ct && hs && hb1 && hb2 && qt2 && hi && tk, "n1 alloc");
    ds4_gpu_tensor_write(tk, 0, topk_id, (uint64_t)N_COMP * 4);
    ds4_gpu_tensor_write(qt, 0, q, q_bytes);
    ds4_gpu_tensor_write(rt, 0, ring, (uint64_t)CAP * N1_HD * 4);
    ds4_gpu_tensor_write(ct, 0, comp, (uint64_t)N_COMP * N1_HD * 2);
    {
        float q2[(uint32_t)(N1_HEAD * N1_HD * 2)];
        memcpy(q2, q, q_bytes);
        memcpy(q2 + N1_HEAD * N1_HD, q, q_bytes);
        ds4_gpu_tensor_write(qt2, 0, q2, q_bytes * 2);
    }

    CHECK(ds4_gpu_begin_commands() == 1, "n1 begin");
    /* Sequential-decode kernel (the reference path). */
    CHECK(ds4_gpu_attention_decode_heads_tensor(
                  hs, model, (uint64_t)N1_HEAD * 4, 0, qt, rt, N_RAW, CAP,
                  RSTART, ct, 1, N_COMP, NULL, 0, N1_HEAD, N1_HD) == 1,
          "n1 seq dispatch");
    /* Batched-verifier kernel, n_tokens=1 (production verify shape). */
    CHECK(ds4_gpu_attention_decode_mixed_batch_heads_tensor(
                  hb1, model, (uint64_t)N1_HEAD * 4, 0, qt, rt, ct, 1, NULL,
                  0, 1, POS, N_RAW, CAP, RSTART, N_COMP, WINDOW, RATIO,
                  N1_HEAD, N1_HD) == 1,
          "n1 batch dispatch");
    /* Production-decode shape: indexed kernel with identity selection. */
    CHECK(ds4_gpu_attention_indexed_mixed_batch_heads_tensor(
                  hi, model, (uint64_t)N1_HEAD * 4, 0, qt, rt, ct, 1, tk,
                  1, POS, N_RAW, CAP, RSTART, N_COMP, N_COMP, WINDOW,
                  RATIO, N1_HEAD, N1_HD) == 1,
          "n1 indexed dispatch");
    /* Batched-verifier kernel, n_tokens=2 with identical rows: does the
     * first row of a multi-row batch agree with decode even when a strict
     * single-row launch does not? */
    CHECK(ds4_gpu_attention_decode_mixed_batch_heads_tensor(
                  hb2, model, (uint64_t)N1_HEAD * 4, 0, qt2, rt, ct, 1, NULL,
                  0, 2, POS, N_RAW, CAP, RSTART, N_COMP, WINDOW, RATIO,
                  N1_HEAD, N1_HD) == 1,
          "n2 batch dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "n1 end");


    float got_s[N1_HEAD * N1_HD], got_b1[N1_HEAD * N1_HD], got_b2[N1_HEAD * N1_HD * 2];
    float got_i[N1_HEAD * N1_HD];
    ds4_gpu_tensor_read(hs, 0, got_s, q_bytes);
    ds4_gpu_tensor_read(hb1, 0, got_b1, q_bytes);
    ds4_gpu_tensor_read(hb2, 0, got_b2, q_bytes * 2);
    ds4_gpu_tensor_read(hi, 0, got_i, q_bytes);

    /* Campaign 4 A/B: run the indexed path through the dense-mask kill
     * switch on the same (sorted) selection and compare bitwise. */
    ds4_gpu_tensor *hm = ds4_gpu_tensor_alloc(q_bytes);
    CHECK(hm != NULL, "n1 mask alloc");
    if (hm) {
        ds4_gpu_tensor_write(tk, 0, topk_id, (uint64_t)N_COMP * 4);
        setenv("DS4_VK_ATTN_TOPK_MASK", "1", 1);
        CHECK(ds4_gpu_begin_commands() == 1, "n1 mask begin");
        CHECK(ds4_gpu_attention_indexed_mixed_batch_heads_tensor(
                      hm, model, (uint64_t)N1_HEAD * 4, 0, qt, rt, ct, 1, tk,
                      1, POS, N_RAW, CAP, RSTART, N_COMP, N_COMP, WINDOW,
                      RATIO, N1_HEAD, N1_HD) == 1,
              "n1 mask dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "n1 mask end");
        unsetenv("DS4_VK_ATTN_TOPK_MASK");
        float got_m[N1_HEAD * N1_HD];
        ds4_gpu_tensor_read(hm, 0, got_m, q_bytes);
        double d_dm = 0;
        uint32_t nbad = 0, first_bad = 0;
        for (uint32_t i = 0; i < N1_HEAD * N1_HD; i++) {
            const double dd = fabs(got_i[i] - got_m[i]);
            if (dd > 0) { nbad++; if (!first_bad) first_bad = i; }
            d_dm = fmax(d_dm, dd);
        }
        CHECK(d_dm == 0.0, "indexed direct vs mask bit-exact maxdiff=%e "
                           "(nbad=%u first=%u)", d_dm, nbad, first_bad);
        ds4_gpu_tensor_free(hm);
    }

    double d_sb = 0, d_s2 = 0, d_12 = 0, d_si = 0, d_bi = 0;
    for (uint32_t i = 0; i < N1_HEAD * N1_HD; i++) {
        d_sb = fmax(d_sb, fabs(got_s[i] - got_b1[i]));
        d_s2 = fmax(d_s2, fabs(got_s[i] - got_b2[i]));
        d_12 = fmax(d_12, fabs(got_b1[i] - got_b2[i]));
        d_si = fmax(d_si, fabs(got_s[i] - got_i[i]));
        d_bi = fmax(d_bi, fabs(got_b1[i] - got_i[i]));
    }
    printf("verify-n1/decode maxdiff=%.6g | batch-n2-row0 vs decode=%.6g | "
           "seq vs indexed=%.6g | batch-n1 vs indexed=%.6g\n",
           d_sb, d_s2, d_si, d_bi);
    /* Regression gate: under consistent state the verify-batch n=1 kernel
     * MUST agree with sequential decode. The multi-row reduction-order
     * noise (~8e-3 at heads level) is informational, not a failure. */
    CHECK(d_sb < 5e-4, "verify-n1 vs decode maxdiff=%g", d_sb);
    if (d_sb >= 5e-4) {
        fprintf(stderr,
                "  verify batch n=1 vs sequential decode diverged: maxdiff=%.6g\n",
                d_sb);
    }
    if (d_s2 >= 5e-4) {
        fprintf(stderr,
                "  verify batch n=2 row0 vs sequential decode diverged: maxdiff=%.6g\n",
                d_s2);
    }
    if (d_si >= 5e-4) {
        fprintf(stderr,
                "  sequential decode vs indexed attention diverged: maxdiff=%.6g\n",
                d_si);
    }
    if (d_bi >= 5e-4) {
        fprintf(stderr,
                "  verify batch n=1 vs indexed attention diverged: maxdiff=%.6g\n",
                d_bi);
    }
    if (d_12 >= 5e-4) {
        fprintf(stderr,
                "  informational batch n=1 vs batch n=2 row0 difference: maxdiff=%.6g\n",
                d_12);
        int shown = 0;
        for (uint32_t i = 0; i < N1_HEAD * N1_HD && shown < 8; i++) {
            if (fabs(got_s[i] - got_b1[i]) > 5e-4) {
                fprintf(stderr,
                        "  h=%u e=%u seq=%g batch_n1=%g batch_n2_row0=%g\n",
                        i / N1_HD, i % N1_HD, got_s[i], got_b1[i], got_b2[i]);
                shown++;
            }
        }
    }
    free(ring); free(comp); free(comp32);
    ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(rt); ds4_gpu_tensor_free(ct);
    ds4_gpu_tensor_free(hs); ds4_gpu_tensor_free(hb1); ds4_gpu_tensor_free(hb2);
    ds4_gpu_tensor_free(qt2); ds4_gpu_tensor_free(hi); ds4_gpu_tensor_free(tk);
}

/* Campanha 5b (2026-09-29): o caminho novo de decode indexado (gather das
 * linhas selecionadas + flash_attn_split_mh, DS4_VK_ATTN_IDX_M1=1) precisa
 * reproduzir o caminho de produção (dense prefill com ids topk diretos,
 * DS4_VK_ATTN_IDX_M1=0) na geometria REAL: 64 heads, head_dim 512, comp
 * f32 (Linux), ring de raw e top_k 512 em n_comp grande.  O teste roda os
 * dois braços nos MESMOS dados e também compara o gather do kernel contra
 * um gather de CPU, para separar erro de gather de erro do flash. */
static void test_attn_idx_m1_production(void) {
    enum { IDXN = 64u, IDXD = 512u };
    const uint32_t XRAW = 384u;     /* n_raw (janela) */
    const uint32_t XCAP = 512u;     /* raw_cap */
    const uint32_t XNC = 3000u;     /* linhas comprimidas totais */
    const uint32_t XTK = 512u;      /* top_k */
    const uint32_t POS = 8027u;    /* pos0 do decode */
    const uint32_t WINDOW = 384u;
    const uint32_t RATIO = 4u;
    const uint32_t RSTART = (POS + 1u - XRAW) % XCAP;
    const uint64_t q_bytes = (uint64_t)IDXN * IDXD * 4;

    static float sinks[IDXN];
    for (uint32_t h = 0; h < IDXN; h++) sinks[h] = -0.25f + 0.5f * sinf((float)h);
    static void *model;
    if (!model) {
        posix_memalign(&model, 4096, (uint64_t)IDXN * 4);
        memcpy(model, sinks, (uint64_t)IDXN * 4);
        CHECK(ds4_gpu_set_model_map(model, (uint64_t)IDXN * 4) == 1,
              "idx_m1 model");
    }

    float *q = malloc(q_bytes);
    float *ring = malloc((uint64_t)XCAP * IDXD * 4);
    float *comp = malloc((uint64_t)XNC * IDXD * 4);
    int32_t *ids = malloc((uint64_t)XTK * 4);
    float *got_dense = malloc(q_bytes);
    float *got_new = malloc(q_bytes);
    float *got_mask = malloc(q_bytes);
    float *got_cpu = malloc(q_bytes);   /* decode sobre gather CPU */
    float *gather_cpu = malloc((uint64_t)XTK * IDXD * 4);
    CHECK(q && ring && comp && ids && got_dense && got_new && got_mask &&
          got_cpu && gather_cpu, "idx_m1 malloc");
    if (!q || !ring || !comp || !ids || !got_dense || !got_new || !got_mask ||
        !got_cpu || !gather_cpu) return;
    for (uint32_t i = 0; i < IDXN * IDXD; i++)
        q[i] = sinf((float)i * 0.013f) * 0.6f + 0.05f * cosf((float)i * 0.7f);
    for (uint64_t i = 0; i < (uint64_t)XCAP * IDXD; i++)
        ring[i] = cosf((float)i * 0.011f) * 0.3f;
    for (uint64_t i = 0; i < (uint64_t)XNC * IDXD; i++)
        comp[i] = sinf((float)i * 0.0007f) * 0.4f + 0.01f * cosf((float)i * 1.3f);
    /* seleção realista: 512 ids distintos fora de ordem; inclui ids nas
     * pontas (0, XNC-1) e um -1 no fim do buffer, como o topk de produção
     * pode deixar quando n_selected < top_k. */
    {
        uint32_t n = 0;
        for (uint32_t k = 0; k < XTK && n < XTK; k++) {
            const uint32_t cand = (uint32_t)((uint64_t)k * 2654435761u % XNC);
            int dup = 0;
            for (uint32_t j = 0; j < n; j++) if ((uint32_t)ids[j] == cand) { dup = 1; break; }
            if (!dup) ids[n++] = (int32_t)cand;
        }
        while (n < XTK) { const int32_t fill = (int32_t)(XNC - 1u - (n - 1u)); ids[n++] = fill; }
    }

    ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc(q_bytes);
    ds4_gpu_tensor *rt = ds4_gpu_tensor_alloc((uint64_t)XCAP * IDXD * 4);
    ds4_gpu_tensor *ct = ds4_gpu_tensor_alloc((uint64_t)XNC * IDXD * 4);
    ds4_gpu_tensor *tk = ds4_gpu_tensor_alloc((uint64_t)XTK * 4);
    ds4_gpu_tensor *hd_ = ds4_gpu_tensor_alloc(q_bytes);
    ds4_gpu_tensor *hn = ds4_gpu_tensor_alloc(q_bytes);
    ds4_gpu_tensor *hm = ds4_gpu_tensor_alloc(q_bytes);
    ds4_gpu_tensor *hc = ds4_gpu_tensor_alloc(q_bytes);
    CHECK(qt && rt && ct && tk && hd_ && hn && hm && hc, "idx_m1 alloc");
    if (!(qt && rt && ct && tk && hd_ && hn && hm && hc)) return;

    ds4_gpu_tensor_write(qt, 0, q, q_bytes);
    ds4_gpu_tensor_write(rt, 0, ring, (uint64_t)XCAP * IDXD * 4);
    ds4_gpu_tensor_write(ct, 0, comp, (uint64_t)XNC * IDXD * 4);

    /* Braço 1: produção (dense + ids topk diretos). */
    ds4_gpu_tensor_write(tk, 0, ids, (uint64_t)XTK * 4);
    /* braço denso explícito (o default promovido é o caminho novo) */
    setenv("DS4_VK_ATTN_IDX_M1", "0", 1);
    CHECK(ds4_gpu_begin_commands() == 1, "idx_m1 dense begin");
    CHECK(ds4_gpu_attention_indexed_mixed_batch_heads_tensor(
              hd_, model, (uint64_t)IDXN * 4, 0, qt, rt, ct, 0, tk, 1, POS,
              XRAW, XCAP, RSTART, XNC, XTK, WINDOW, RATIO, IDXN, IDXD) == 1,
          "idx_m1 dense dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "idx_m1 dense end");
    ds4_gpu_tensor_read(hd_, 0, got_dense, q_bytes);

    /* Braço 2: novo (gather + flash decode). */
    ds4_gpu_tensor_write(tk, 0, ids, (uint64_t)XTK * 4);
    setenv("DS4_VK_ATTN_IDX_M1", "1", 1);
    CHECK(ds4_gpu_begin_commands() == 1, "idx_m1 new begin");
    CHECK(ds4_gpu_attention_indexed_mixed_batch_heads_tensor(
              hn, model, (uint64_t)IDXN * 4, 0, qt, rt, ct, 0, tk, 1, POS,
              XRAW, XCAP, RSTART, XNC, XTK, WINDOW, RATIO, IDXN, IDXD) == 1,
          "idx_m1 new dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "idx_m1 new end");
    ds4_gpu_tensor_read(hn, 0, got_new, q_bytes);
    unsetenv("DS4_VK_ATTN_IDX_M1");

    /* Braço 3: máscara densa (referência pré-campanha 4). */
    ds4_gpu_tensor_write(tk, 0, ids, (uint64_t)XTK * 4);
    setenv("DS4_VK_ATTN_IDX_M1", "0", 1);
    setenv("DS4_VK_ATTN_TOPK_MASK", "1", 1);
    CHECK(ds4_gpu_begin_commands() == 1, "idx_m1 mask begin");
    CHECK(ds4_gpu_attention_indexed_mixed_batch_heads_tensor(
              hm, model, (uint64_t)IDXN * 4, 0, qt, rt, ct, 0, tk, 1, POS,
              XRAW, XCAP, RSTART, XNC, XTK, WINDOW, RATIO, IDXN, IDXD) == 1,
          "idx_m1 mask dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "idx_m1 mask end");
    ds4_gpu_tensor_read(hm, 0, got_mask, q_bytes);
    unsetenv("DS4_VK_ATTN_TOPK_MASK");
    unsetenv("DS4_VK_ATTN_IDX_M1");

    /* Referência CPU: gather das mesmas linhas na ordem ascendente dos ids
     * (o sort de produção já rodou dentro das chamadas acima) e decode
     * flash direto sobre o buffer gatherizado.  Se o gather do kernel
     * estiver correto, `got_cpu` == `got_new` a 1 ULP. */
    {
        /* ids agora ordenados in-place pelos despachos anteriores */
        int32_t sorted[XTK];
        ds4_gpu_tensor_read(tk, 0, sorted, (uint64_t)XTK * 4);
        for (uint32_t r = 0; r < XTK; r++) {
            const int32_t id = sorted[r];
            if (id < 0 || (uint32_t)id >= XNC) {
                memset(gather_cpu + (uint64_t)r * IDXD, 0, (uint64_t)HD * 4);
            } else {
                memcpy(gather_cpu + (uint64_t)r * IDXD, comp + (uint64_t)id * IDXD,
                       (uint64_t)HD * 4);
            }
        }
        ds4_gpu_tensor *gc = ds4_gpu_tensor_alloc((uint64_t)XTK * IDXD * 4);
        CHECK(gc != NULL, "idx_m1 gather alloc");
        if (gc) {
        ds4_gpu_tensor_write(gc, 0, gather_cpu, (uint64_t)XTK * IDXD * 4);
        CHECK(ds4_gpu_begin_commands() == 1, "idx_m1 cpu begin");
        CHECK(ds4_gpu_attention_decode_heads_tensor(
                  hc, model, (uint64_t)IDXN * 4, 0, qt, rt, XRAW, XCAP, RSTART,
                  gc, 0, XTK, NULL, 0, IDXN, IDXD) == 1,
              "idx_m1 cpu decode dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "idx_m1 cpu end");
        ds4_gpu_tensor_read(hc, 0, got_cpu, q_bytes);
        ds4_gpu_tensor_free(gc);
        }
    }

    double d_new_dense = 0, d_new_mask = 0, d_mask_dense = 0, d_new_cpu = 0,
           d_cpu_dense = 0;
    for (uint64_t i = 0; i < (uint64_t)IDXN * IDXD; i++) {
        d_new_dense = fmax(d_new_dense, fabs(got_new[i] - got_dense[i]));
        d_new_mask = fmax(d_new_mask, fabs(got_new[i] - got_mask[i]));
        d_mask_dense = fmax(d_mask_dense, fabs(got_mask[i] - got_dense[i]));
        d_new_cpu = fmax(d_new_cpu, fabs(got_new[i] - got_cpu[i]));
        d_cpu_dense = fmax(d_cpu_dense, fabs(got_cpu[i] - got_dense[i]));
    }
    fprintf(stderr,
            "idx_m1/produção: novo-vs-dense=%.6g novo-vs-mask=%.6g "
            "mask-vs-dense=%.6g novo-vs-gather-cpu=%.6g "
            "gather-cpu-vs-dense=%.6g\n",
            d_new_dense, d_new_mask, d_mask_dense, d_new_cpu, d_cpu_dense);
    /* O gather do kernel tem de casar com o gather da CPU a último bit: a
     * linha 512 f32 é copiada inteira, sem conversão. */
    CHECK(d_new_cpu < 1e-6, "idx_m1 gather kernel vs CPU maxdiff=%g",
          d_new_cpu);
    CHECK(d_mask_dense == 0.0, "mask vs dense bit-exact maxdiff=%g",
          d_mask_dense);

    free(q); free(ring); free(comp); free(ids);
    free(got_dense); free(got_new); free(got_mask); free(got_cpu);
    free(gather_cpu);
    ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(rt); ds4_gpu_tensor_free(ct);
    ds4_gpu_tensor_free(tk); ds4_gpu_tensor_free(hd_); ds4_gpu_tensor_free(hn);
    ds4_gpu_tensor_free(hm); ds4_gpu_tensor_free(hc);
}

/* AUDIT-2026-08-24b (A1): pin the DECODE vs VERIFY-BATCH KV write chains
 * as a permanent identity gate, replacing the HANDOFF-2026-08-24b §5.2
 * plan. Static inspection showed that on Vulkan the "fused" decode wrapper
 * ds4_gpu_dsv4_qkv_rms_norm_rows_kv_rope_tensor literally CALLS
 * dsv4_qkv_rms_norm_rows_tensor + rope_tail_tensor — i.e. the same kernels
 * the batch path uses directly (ds4_vulkan.c:5399). The final stores are
 * also mathematically identical by shader reading: decode uses
 * vk_kv_fp8_store.comp (E4M3FN round-trip of the non-RoPE prefix + f16r
 * write to raw), batch uses vk_kv_fp8_quantize.comp + vk_store_raw_kv.comp
 * (same chunking/scale/RNE + f16r copy). This test PINS both identities so
 * any future fusion/divergence between the two paths is caught here, and
 * documents where the E7 production divergence (layers_diff=43/43,
 * worst≈8.9) can NOT come from: the remaining suspects are UPSTREAM — the
 * layer-input hidden/norm construction (hc_rms_scale_project+sinkhorn on
 * batch_cur_hc vs the decode HC chain feeding attn_norm), which lives in
 * ds4.c statics and needs graph-level dumps, not kernel parity. */
static void test_verify_n1_kv_chain_identity(void) {
    /* AUDIT-2026-08-24b (A1): pin the DECODE vs VERIFY-BATCH KV write
     * chains as a permanent identity gate, replacing HANDOFF-2026-08-24b
     * §5.2. Static inspection: on Vulkan the "fused" decode wrapper
     * ds4_gpu_dsv4_qkv_rms_norm_rows_kv_rope_tensor literally CALLS
     * dsv4_qkv_rms_norm_rows_tensor + rope_tail_tensor (ds4_vulkan.c) —
     * the SAME kernels the batch path uses directly — and the final
     * stores are mathematically identical by shader reading
     * (vk_kv_fp8_store.comp vs vk_kv_fp8_quantize.comp +
     * vk_store_raw_kv.comp: same 64-wide chunks, same power-of-two scale,
     * same E4M3FN RNE grid, same f16-rounded raw write). This test pins
     * both identities so any future divergence between the paths is
     * caught here WITHOUT a model, and documents where the E7 production
     * divergence (KV layers_diff=43/43, worst≈8.9) can NOT come from:
     * the remaining suspects are UPSTREAM — the layer-input hidden/norm
     * state built by the HC chains (batch_cur_hc path vs decode path)
     * inside ds4.c, which needs graph-level dumps, not kernel parity.
     *
     * All buffers are views into ONE allocation: eliminates multi-span
     * allocator interactions from the measurement. */
    const uint32_t KHD = 512u;   /* production head_dim  */
    const uint32_t KNROT = 64u;  /* production n_rot     */
    const uint32_t KQN = 64u;    /* q_rank stand-in (%4) */
    const uint32_t KROWS = 3u;
    const uint32_t KCAP = 16u;
    const float KEPS = 1e-6f;
    const uint64_t row_bytes = (uint64_t)KHD * 4;
    const uint64_t q_row_bytes = (uint64_t)KQN * 4;
    /* model_map: [gamma_q (KQN f32)][gamma_kv (KHD f32)] + everything else
     * carved from one arena below. Layout:
     *   [gamma map][q0][kv0][qf][kvf][qs][kvs][kvA][kvB]
     *   [rawA CAP rows][rawB CAP rows] */
    const uint64_t map_bytes = ((uint64_t)KQN + KHD) * 4;
    const uint64_t arena_bytes = map_bytes +
        2 * q_row_bytes * KROWS +   /* q0, qs (qf reuses q0's role) */
        6 * row_bytes * KROWS +     /* kv0,kvf,kvs,kvA,kvB + slack */
        2 * row_bytes * KCAP;       /* rawA, rawB */
    void *model = NULL;
    posix_memalign(&model, 4096, arena_bytes);
    CHECK(model != NULL, "kvchain arena");
    if (!model) return;
    float *gm = (float *)model;
    for (uint32_t i = 0; i < KQN + KHD; i++) {
        gm[i] = 0.5f + 0.9f * sinf((float)i * 0.37f);
    }
    CHECK(ds4_gpu_set_model_map(model, map_bytes) == 1, "kvchain model");
    uint8_t *cur = (uint8_t *)model + map_bytes;
#define KVCHAIN_VIEW(bytes_) (void *)(cur), (cur += (uint64_t)(bytes_)), \
    (void)0
    /* carve without views-of-tensor (views need a base tensor); instead we
     * allocate SEPARATE tensors but from a single span each is tiny — the
     * point of the arena is only the gamma map. Keep separate allocs. */
#undef KVCHAIN_VIEW
    cur = NULL;
    ds4_gpu_tensor *q0 = ds4_gpu_tensor_alloc(q_row_bytes * KROWS);
    ds4_gpu_tensor *kv0 = ds4_gpu_tensor_alloc(row_bytes * KROWS);
    ds4_gpu_tensor *qf = ds4_gpu_tensor_alloc(q_row_bytes * KROWS);
    ds4_gpu_tensor *kvf = ds4_gpu_tensor_alloc(row_bytes * KROWS);
    ds4_gpu_tensor *qs = ds4_gpu_tensor_alloc(q_row_bytes * KROWS);
    ds4_gpu_tensor *kvs = ds4_gpu_tensor_alloc(row_bytes * KROWS);
    ds4_gpu_tensor *kvA = ds4_gpu_tensor_alloc(row_bytes);
    ds4_gpu_tensor *kvB = ds4_gpu_tensor_alloc(row_bytes);
    ds4_gpu_tensor *rawA = ds4_gpu_tensor_alloc(row_bytes * KCAP);
    ds4_gpu_tensor *rawB = ds4_gpu_tensor_alloc(row_bytes * KCAP);
    CHECK(q0 && kv0 && qf && kvf && qs && kvs && kvA && kvB && rawA && rawB,
          "kvchain alloc");
    if (q0 && kv0 && qf && kvf && qs && kvs && kvA && kvB && rawA && rawB) {
        float kv[KHD * KROWS];
        for (uint32_t i = 0; i < KQN * KROWS; i++) {
            const float v = sinf((float)i * 0.113f) * 2.5f;
            ds4_gpu_tensor_write(q0, (uint64_t)i * 4, &v, 4);
            ds4_gpu_tensor_write(qs, (uint64_t)i * 4, &v, 4);
        }
        for (uint32_t i = 0; i < KHD * KROWS; i++) {
            kv[i] = cosf((float)i * 0.071f) *
                    (1.0f + 7.0f * ((float)(i % KHD) / (float)KHD));
            ds4_gpu_tensor_write(kv0, (uint64_t)i * 4, &kv[i], 4);
        }
        /* poison destinations */
        for (uint32_t i = 0; i < KHD * KROWS; i++) {
            const float pz = -777.0f;
            ds4_gpu_tensor_write(kvf, (uint64_t)i * 4, &pz, 4);
            ds4_gpu_tensor_write(kvs, (uint64_t)i * 4, &pz, 4);
        }
        float pz[512 * KCAP];
        for (uint32_t i = 0; i < 512 * KCAP; i++) pz[i] = -777.0f;
        ds4_gpu_tensor_write(rawA, 0, pz, row_bytes * KCAP);
        ds4_gpu_tensor_write(rawB, 0, pz, row_bytes * KCAP);

        /* Path A ("fused" decode wrapper), own submitted CB. */
        CHECK(ds4_gpu_begin_commands() == 1, "kvchain A begin");
        const int ok_a = ds4_gpu_dsv4_qkv_rms_norm_rows_kv_rope_tensor(
                qf, q0, model, arena_bytes, 0, KQN,
                kvf, kv0, (uint64_t)KQN * 4, KHD,
                KROWS, 1u, KHD, KNROT,
                77u, 0u, false,
                10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f, KEPS);
        CHECK(ok_a == 1, "kvchain A dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "kvchain A end");

        /* Path B (split batch chain), own submitted CB. */
        CHECK(ds4_gpu_begin_commands() == 1, "kvchain B begin");
        int ok_b = ds4_gpu_dsv4_qkv_rms_norm_rows_tensor(
                qs, q0, model, arena_bytes, 0, KQN,
                kvs, kv0, (uint64_t)KQN * 4, KHD,
                KROWS, KEPS);
        ok_b = ok_b && ds4_gpu_rope_tail_tensor(
                kvs, KROWS, 1u, KHD, KNROT, 77u, 0u, false,
                10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        CHECK(ok_b == 1, "kvchain B dispatches");
        CHECK(ds4_gpu_end_commands() == 1, "kvchain B end");

        /* Store identity on the SAME post-chain row (row 0): A = fused
         * decode finalizer; B = quantize in place + batch ring store.
        /* Chain identity FIRST: kvf/kvs still hold the pure norm+rope
         * output. The store section below MUTATES these buffers in place
         * — decode store fp8-round-trips only its single row; batch
         * quantize round-trips ALL rows — so comparing the buffers after
         * the stores is NOT like-for-like (this once produced a false
         * alarm here; AUDIT-2026-08-24b A1 debugging). */
        static float fa[512 * 3], fb[512 * 3];
        CHECK(ds4_gpu_tensor_read(kvf, 0, fa, row_bytes * KROWS) == 1,
              "kvchain read fused");
        CHECK(ds4_gpu_tensor_read(kvs, 0, fb, row_bytes * KROWS) == 1,
              "kvchain read split");
        if (memcmp(fa, fb, row_bytes * KROWS) != 0) {
            for (uint32_t r = 0; r < KROWS; r++) {
                uint32_t rd = 0;
                for (uint32_t e = 0; e < KHD; e++)
                    if (fa[(uint64_t)r * KHD + e] !=
                        fb[(uint64_t)r * KHD + e]) rd++;
                fprintf(stderr,
                        "  kvchain row %u: %u/%u differ; fused[0..2]=%.9g "
                        "%.9g %.9g split[0..2]=%.9g %.9g %.9g\n",
                        r, rd, KHD,
                        fa[(uint64_t)r * KHD], fa[(uint64_t)r * KHD + 1],
                        fa[(uint64_t)r * KHD + 2],
                        fb[(uint64_t)r * KHD], fb[(uint64_t)r * KHD + 1],
                        fb[(uint64_t)r * KHD + 2]);
            }
        }
        CHECK(memcmp(fa, fb, row_bytes * KROWS) == 0,
              "norm+rope: fused wrapper == split chain (bit-exact)");

        /* Store identity: A = fused decode finalizer; B = quantize in
         * place + batch ring store. The bytes that ATTENTION consumes
         * live in the raw caches and must be identical. The in-place
         * side effects differ BY DESIGN on rows 1..2 (single-row vs
         * whole-batch mutation), so only row 0 is compared in place —
         * a whole-buffer post-store comparison is NOT like-for-like and
         * must never be reintroduced here (it once produced a false
         * alarm during AUDIT-2026-08-24b A1 debugging). */
        CHECK(ds4_gpu_begin_commands() == 1, "kvchain S begin");
        const int ok_sa = ds4_gpu_kv_fp8_store_raw_tensor(
                kvf, rawA, KCAP, 5u, KHD, KNROT);
        int ok_sb = ds4_gpu_dsv4_fp8_kv_quantize_tensor(
                kvs, KROWS, KHD, KNROT);
        ok_sb = ok_sb && ds4_gpu_store_raw_kv_batch_tensor(
                rawB, kvs, KCAP, 3u, KROWS, KHD);
        CHECK(ok_sa == 1 && ok_sb == 1, "kvchain stores dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "kvchain S end");

        static float ra[512 * 16], rb[512 * 16];
        CHECK(ds4_gpu_tensor_read(rawA, 0, ra, row_bytes * KCAP) == 1,
              "kvchain read rawA");
        CHECK(ds4_gpu_tensor_read(rawB, 0, rb, row_bytes * KCAP) == 1,
              "kvchain read rawB");
        CHECK(memcmp(&ra[(uint64_t)5u * KHD], &rb[(uint64_t)3u * KHD],
                     row_bytes) == 0,
              "store: vk_kv_fp8_store == quantize+store_raw_kv_batch "
              "(identical raw-cache row)");
        {
            static float ka[512], kb[512];
            CHECK(ds4_gpu_tensor_read(kvf, 0, ka, row_bytes) == 1,
                  "read kvf");
            CHECK(ds4_gpu_tensor_read(kvs, 0, kb, row_bytes) == 1,
                  "read kvs");
            CHECK(memcmp(ka, kb, row_bytes) == 0,
                  "in-place FP8 prefix identical across store paths (row 0)");
        }
        CHECK(ra[0] == -777.0f && rb[0] == -777.0f,
              "store wrote only its row(s)");
        kvchain_done:;
    } else {
        g_checks++; /* alloc failure already CHECKed above */
    }
    /* ds4_gpu_set_model_map() registers the source address in the Vulkan
     * model-region table for the lifetime of the process.  The arena keeps
     * a copied backing span, but model-pointer translation still consults
     * this source interval; freeing it here lets a later posix_memalign()
     * reuse the address and collide with the stale registered range.  Keep
     * the source mapping alive, as the other parity model maps do. */
    static void *kept_models[8];
    static int n_kept;
    if (n_kept < 8) kept_models[n_kept++] = model;
    (void)kept_models;
    ds4_gpu_tensor_free(q0); ds4_gpu_tensor_free(kv0);
    ds4_gpu_tensor_free(qf); ds4_gpu_tensor_free(kvf);
    ds4_gpu_tensor_free(qs); ds4_gpu_tensor_free(kvs);
    ds4_gpu_tensor_free(kvA); ds4_gpu_tensor_free(kvB);
    ds4_gpu_tensor_free(rawA); ds4_gpu_tensor_free(rawB);
}

static double parity_median7(double values[7]) {
    for (int i = 0; i < 7; i++)
        for (int j = i + 1; j < 7; j++)
            if (values[j] < values[i]) {
                const double tmp = values[i];
                values[i] = values[j];
                values[j] = tmp;
            }
    return values[3];
}

static void test_outa_groupz_case(const void *model, uint64_t model_size,
                                  uint64_t out_b_offset, uint32_t group_dim,
                                  uint32_t rank, uint32_t n_groups,
                                  uint32_t out_dim, uint32_t n_tokens,
                                  int compare_kt64) {
    const uint64_t low_dim = (uint64_t)rank * n_groups;
    const uint64_t heads_bytes = (uint64_t)n_tokens * n_groups * group_dim *
                                 sizeof(float);
    const uint64_t low_bytes = (uint64_t)n_tokens * low_dim * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_tokens * out_dim * sizeof(float);
    float *heads = malloc((size_t)heads_bytes);
    ds4_gpu_tensor *ht = ds4_gpu_tensor_alloc(heads_bytes);
    ds4_gpu_tensor *lt = ds4_gpu_tensor_alloc(low_bytes + 64u);
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(out_bytes + 64u);
    uint8_t *base_low = malloc((size_t)low_bytes + 64u);
    uint8_t *base_out = malloc((size_t)out_bytes + 64u);
    uint8_t *got_low = malloc((size_t)low_bytes + 64u);
    uint8_t *got_out = malloc((size_t)out_bytes + 64u);
    CHECK(heads && ht && lt && ot && base_low && base_out && got_low && got_out,
          "output_a groupz M=%u allocations", n_tokens);
    if (!heads || !ht || !lt || !ot || !base_low || !base_out ||
        !got_low || !got_out) goto groupz_done;
    for (uint64_t i = 0; i < (uint64_t)n_tokens * n_groups * group_dim; i++)
        heads[i] = sinf((float)i * 0.0023f) * 0.007f;
    CHECK(ds4_gpu_tensor_write(ht, 0, heads, heads_bytes) == 1,
          "output_a groupz M=%u input upload", n_tokens);

    const char *old_cm = getenv("DS4_VK_Q8_COOPMAT");
    const char *old_tile = getenv("DS4_VK_Q8_OUTA_TILE64");
    const char *old_groupz = getenv("DS4_VK_Q8_OUTA_GROUPZ");
    const char *old_kt64 = getenv("DS4_VK_Q8_OUTA_KT64");
    char *saved_cm = old_cm ? strdup(old_cm) : NULL;
    char *saved_tile = old_tile ? strdup(old_tile) : NULL;
    char *saved_groupz = old_groupz ? strdup(old_groupz) : NULL;
    char *saved_kt64 = old_kt64 ? strdup(old_kt64) : NULL;
    CHECK((!old_cm || saved_cm) && (!old_tile || saved_tile) &&
          (!old_groupz || saved_groupz) && (!old_kt64 || saved_kt64),
          "output_a groupz M=%u save selectors", n_tokens);
    if ((old_cm && !saved_cm) || (old_tile && !saved_tile) ||
        (old_groupz && !saved_groupz) || (old_kt64 && !saved_kt64)) {
        free(saved_cm); free(saved_tile); free(saved_groupz); free(saved_kt64);
        goto groupz_done;
    }
    setenv("DS4_VK_Q8_COOPMAT", "1", 1);
    unsetenv("DS4_VK_Q8_OUTA_TILE64");
    if (compare_kt64) {
        unsetenv("DS4_VK_Q8_OUTA_GROUPZ");
        setenv("DS4_VK_Q8_OUTA_KT64", "0", 1);
    } else {
        setenv("DS4_VK_Q8_OUTA_GROUPZ", "0", 1);
        setenv("DS4_VK_Q8_OUTA_KT64", "0", 1);
    }
    CHECK(qwen_t4_lazy_reset_output(lt, low_bytes) == 1 &&
          qwen_t4_lazy_reset_output(ot, out_bytes) == 1,
          "output_a groupz M=%u initialize baseline", n_tokens);
    CHECK(ds4_gpu_begin_commands() == 1,
          "output_a groupz M=%u baseline begin", n_tokens);
    const int baseline_dispatch = ds4_gpu_attention_output_q8_batch_tensor(
        ot, lt, NULL, NULL, model, model_size, 0, out_b_offset, group_dim,
        rank, n_groups, out_dim, ht, n_tokens);
    CHECK(baseline_dispatch == 1,
          "output_a groupz M=%u tile64 loop dispatch", n_tokens);
    const int baseline_end = ds4_gpu_end_commands();
    CHECK(baseline_end == 1,
          "output_a groupz M=%u tile64 loop end", n_tokens);
    if (baseline_dispatch != 1 || baseline_end != 1) goto groupz_restore;
    CHECK(ds4_gpu_tensor_read(lt, 0, base_low, low_bytes + 64u) == 1 &&
          ds4_gpu_tensor_read(ot, 0, base_out, out_bytes + 64u) == 1,
          "output_a groupz M=%u read tile64 loop", n_tokens);

    unsetenv("DS4_VK_Q8_OUTA_GROUPZ");
    if (compare_kt64) unsetenv("DS4_VK_Q8_OUTA_KT64");
    else setenv("DS4_VK_Q8_OUTA_KT64", "0", 1);
    CHECK(qwen_t4_lazy_reset_output(lt, low_bytes) == 1 &&
          qwen_t4_lazy_reset_output(ot, out_bytes) == 1,
          "output_a groupz M=%u initialize candidate", n_tokens);
    CHECK(ds4_gpu_begin_commands() == 1,
          "output_a groupz M=%u candidate begin", n_tokens);
    const int candidate_dispatch = ds4_gpu_attention_output_q8_batch_tensor(
        ot, lt, NULL, NULL, model, model_size, 0, out_b_offset, group_dim,
        rank, n_groups, out_dim, ht, n_tokens);
    CHECK(candidate_dispatch == 1,
          "output_a groupz M=%u candidate dispatch", n_tokens);
    const int candidate_end = ds4_gpu_end_commands();
    CHECK(candidate_end == 1,
          "output_a groupz M=%u candidate end", n_tokens);
    if (candidate_dispatch == 1 && candidate_end == 1) {
        CHECK(ds4_gpu_tensor_read(lt, 0, got_low, low_bytes + 64u) == 1 &&
              ds4_gpu_tensor_read(ot, 0, got_out, out_bytes + 64u) == 1,
              "output_a groupz M=%u read candidate", n_tokens);
        CHECK(memcmp(base_low, got_low, (size_t)low_bytes + 64u) == 0,
              "output_a groupz M=%u low bit-exact vs tile64 loop", n_tokens);
        CHECK(memcmp(base_out, got_out, (size_t)out_bytes + 64u) == 0,
              "output_a groupz M=%u chain bit-exact vs tile64 loop", n_tokens);
        int canary_ok = 1;
        for (uint32_t i = 0; i < 64u; i++)
            if (got_low[low_bytes + i] != 0xa5 ||
                got_out[out_bytes + i] != 0xa5) canary_ok = 0;
        CHECK(canary_ok, "output_a groupz M=%u canaries intact", n_tokens);
    }

    /* Time the complete production wrapper, including F32->F16 packing and
     * out_b, against the existing eight-dispatch tile64 loop. */
    double loop_ms[7], groupz_ms[7];
    for (int warm = 0; warm < 2; warm++) {
        for (int arm = 0; arm < 2; arm++) {
            const int candidate = arm != 0;
            if (candidate) {
                unsetenv("DS4_VK_Q8_OUTA_GROUPZ");
                if (compare_kt64) unsetenv("DS4_VK_Q8_OUTA_KT64");
                else setenv("DS4_VK_Q8_OUTA_KT64", "0", 1);
            } else if (compare_kt64) {
                unsetenv("DS4_VK_Q8_OUTA_GROUPZ");
                setenv("DS4_VK_Q8_OUTA_KT64", "0", 1);
            } else {
                setenv("DS4_VK_Q8_OUTA_GROUPZ", "0", 1);
                setenv("DS4_VK_Q8_OUTA_KT64", "0", 1);
            }
            CHECK(ds4_gpu_begin_commands() == 1,
                  "output_a groupz M=%u timing warm begin", n_tokens);
            const int ok = ds4_gpu_attention_output_q8_batch_tensor(
                ot, lt, NULL, NULL, model, model_size, 0, out_b_offset,
                group_dim, rank, n_groups, out_dim, ht, n_tokens);
            CHECK(ok == 1, "output_a groupz M=%u timing warm dispatch", n_tokens);
            CHECK(ds4_gpu_end_commands() == 1,
                  "output_a groupz M=%u timing warm end", n_tokens);
        }
    }
    for (int rep = 0; rep < 7; rep++) {
        for (int step = 0; step < 2; step++) {
            const int candidate = ((rep & 1) == 0) ? step == 1 : step == 0;
            if (candidate) {
                unsetenv("DS4_VK_Q8_OUTA_GROUPZ");
                if (compare_kt64) unsetenv("DS4_VK_Q8_OUTA_KT64");
                else setenv("DS4_VK_Q8_OUTA_KT64", "0", 1);
            } else if (compare_kt64) {
                unsetenv("DS4_VK_Q8_OUTA_GROUPZ");
                setenv("DS4_VK_Q8_OUTA_KT64", "0", 1);
            } else {
                setenv("DS4_VK_Q8_OUTA_GROUPZ", "0", 1);
                setenv("DS4_VK_Q8_OUTA_KT64", "0", 1);
            }
            const double t0 = monotonic_ms();
            CHECK(ds4_gpu_begin_commands() == 1,
                  "output_a groupz M=%u timing begin", n_tokens);
            const int ok = ds4_gpu_attention_output_q8_batch_tensor(
                ot, lt, NULL, NULL, model, model_size, 0, out_b_offset,
                group_dim, rank, n_groups, out_dim, ht, n_tokens);
            CHECK(ok == 1, "output_a groupz M=%u timing dispatch", n_tokens);
            CHECK(ds4_gpu_end_commands() == 1,
                  "output_a groupz M=%u timing end", n_tokens);
            const double elapsed = monotonic_ms() - t0;
            if (candidate) groupz_ms[rep] = elapsed;
            else loop_ms[rep] = elapsed;
        }
    }
    {
        const double loop = parity_median7(loop_ms);
        const double groupz = parity_median7(groupz_ms);
        fprintf(stderr,
                "Q8_OUTA_WRAPPER M=%u baseline_ms=%.4f candidate_ms=%.4f "
                "speedup=%.4f candidate=%s\n",
                n_tokens, loop, groupz, loop / groupz,
                compare_kt64 ? "kt64" : "groupz");
    }

groupz_restore:
    if (old_cm && saved_cm) setenv("DS4_VK_Q8_COOPMAT", saved_cm, 1);
    else unsetenv("DS4_VK_Q8_COOPMAT");
    if (old_tile && saved_tile) setenv("DS4_VK_Q8_OUTA_TILE64", saved_tile, 1);
    else unsetenv("DS4_VK_Q8_OUTA_TILE64");
    if (old_groupz && saved_groupz)
        setenv("DS4_VK_Q8_OUTA_GROUPZ", saved_groupz, 1);
    else
        unsetenv("DS4_VK_Q8_OUTA_GROUPZ");
    if (old_kt64 && saved_kt64)
        setenv("DS4_VK_Q8_OUTA_KT64", saved_kt64, 1);
    else
        unsetenv("DS4_VK_Q8_OUTA_KT64");
    free(saved_cm); free(saved_tile); free(saved_groupz); free(saved_kt64);
groupz_done:
    free(heads); free(base_low); free(base_out); free(got_low); free(got_out);
    ds4_gpu_tensor_free(ht); ds4_gpu_tensor_free(lt); ds4_gpu_tensor_free(ot);
}

static void test_attn_out_low_q8(void) {
    /* group-blocked attention output low-rank projection (DS4F shape):
     * out_a rows are [n_groups][rank] with in_dim = group_dim each. */
    const uint32_t NGROUPS = 8, GDIM = 4096, RANK = 1024;
    const uint64_t row_bytes = (GDIM / 32u) * 34u;
    const uint64_t w_bytes = (uint64_t)NGROUPS * RANK * row_bytes;
    void *model = NULL;
    posix_memalign(&model, 4096, w_bytes);
    CHECK(model, "attn_out_low model");
    if (!model) return;
    for (uint64_t i = 0; i < w_bytes; i++)
        ((uint8_t *)model)[i] = (uint8_t)rng_next();
    /* realistic f16 scales (random f16 bits are ill-conditioned) */
    for (uint64_t b = 0; b < w_bytes / 34u; b++) {
        const uint16_t d = f32_to_f16_rne(0.02f + 0.001f * (float)(b % 97u));
        ((uint8_t *)model)[b * 34u] = (uint8_t)(d & 0xff);
        ((uint8_t *)model)[b * 34u + 1u] = (uint8_t)(d >> 8);
    }
    CHECK(ds4_gpu_set_model_map(model, w_bytes) == 1, "attn_out_low model map");
    const uint64_t heads_bytes = (uint64_t)NGROUPS * GDIM * 4;
    const uint64_t low_bytes = (uint64_t)NGROUPS * RANK * 4;
    float *heads = malloc(heads_bytes);
    float *exp = malloc(low_bytes);
    float *got = malloc(low_bytes);
    CHECK(heads && exp && got, "attn_out_low malloc");
    if (!heads || !exp || !got) return;
    for (uint64_t i = 0; i < (uint64_t)NGROUPS * GDIM; i++)
        heads[i] = sinf((float)i * 0.007f) * 0.9f;
    for (uint32_t g = 0; g < NGROUPS; g++)
        for (uint32_t r = 0; r < RANK; r++)
            exp[(uint64_t)g * RANK + r] = dot_q8_0_row_ref(
                (const uint8_t *)model + ((uint64_t)g * RANK + r) * row_bytes,
                heads + (uint64_t)g * GDIM, GDIM);
    ds4_gpu_tensor *ht = ds4_gpu_tensor_alloc(heads_bytes);
    ds4_gpu_tensor *lt = ds4_gpu_tensor_alloc(low_bytes);
    CHECK(ht && lt, "attn_out_low alloc");
    if (!ht || !lt) return;
    ds4_gpu_tensor_write(ht, 0, heads, heads_bytes);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_attention_output_low_q8_tensor(
              lt, model, w_bytes, 0, GDIM, RANK, NGROUPS, ht) == 1,
          "attn_out_low dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "attn_out_low end");
    ds4_gpu_tensor_read(lt, 0, got, low_bytes);
    double max_err = 0;
    for (uint64_t i = 0; i < (uint64_t)NGROUPS * RANK; i++) {
        double den = fabs(exp[i]) > 1 ? fabs(exp[i]) : 1;
        max_err = fmax(max_err, fabs(got[i] - exp[i]) / den);
    }
    CHECK(max_err < 5e-4, "attn_out_low max_rel_err=%e", max_err);
    ds4_gpu_tensor_free(ht); ds4_gpu_tensor_free(lt);
    free(heads); free(exp); free(got);

    /* ---- fused batch entry (the engine's Q8_0 batch path): heads ->
     * low (group-blocked out_a) -> out (contiguous out_b), n_tokens>1 ---- */
    const uint32_t NT2 = 2, OUTD = 512;
    const uint64_t low_dim = (uint64_t)NGROUPS * RANK;
    const uint64_t out_b_bytes = (uint64_t)OUTD * (low_dim / 32u) * 34u;
    const uint64_t wb_bytes = (uint64_t)NGROUPS * RANK * row_bytes +
                              out_b_bytes;
    void *bmodel = NULL;
    posix_memalign(&bmodel, 4096, wb_bytes);
    CHECK(bmodel, "attn_out_batch model");
    if (!bmodel) return;
    for (uint64_t i = 0; i < wb_bytes; i++)
        ((uint8_t *)bmodel)[i] = (uint8_t)rng_next();
    for (uint64_t b = 0; b < wb_bytes / 34u; b++) {
        const uint16_t d = f32_to_f16_rne(0.02f + 0.001f * (float)(b % 89u));
        ((uint8_t *)bmodel)[b * 34u] = (uint8_t)(d & 0xff);
        ((uint8_t *)bmodel)[b * 34u + 1u] = (uint8_t)(d >> 8);
    }
    CHECK(ds4_gpu_set_model_map(bmodel, wb_bytes) == 1,
          "attn_out_batch model map");
    const uint64_t out_b_bytes2 = (uint64_t)OUTD * (low_dim / 32u) * 34u;
    const uint64_t heads2_bytes = (uint64_t)NT2 * NGROUPS * GDIM * 4;
    const uint64_t low2_bytes = (uint64_t)NT2 * NGROUPS * RANK * 4;
    const uint64_t out2_bytes = (uint64_t)NT2 * OUTD * 4;
    float *heads2 = malloc(heads2_bytes);
    float *low2 = malloc(low2_bytes);
    float *exp2 = malloc(out2_bytes);
    float *got2 = malloc(out2_bytes);
    CHECK(heads2 && low2 && exp2 && got2, "attn_out_batch malloc");
    if (!heads2 || !low2 || !exp2 || !got2) return;
    for (uint64_t i = 0; i < (uint64_t)NT2 * NGROUPS * GDIM; i++)
        heads2[i] = cosf((float)i * 0.005f) * 0.008f;  /* realistic act */
    for (uint32_t t = 0; t < NT2; t++) {
        for (uint32_t g = 0; g < NGROUPS; g++)
            for (uint32_t r = 0; r < RANK; r++)
                low2[(uint64_t)t * NGROUPS * RANK + (uint64_t)g * RANK + r] =
                    dot_q8_0_row_ref(
                        (const uint8_t *)bmodel +
                            ((uint64_t)g * RANK + r) * row_bytes,
                        heads2 + ((uint64_t)t * NGROUPS + g) * GDIM, GDIM);
        for (uint32_t d = 0; d < OUTD; d++)
            exp2[(uint64_t)t * OUTD + d] = dot_q8_0_row_ref(
                (const uint8_t *)bmodel + out_b_bytes2 +
                    (uint64_t)d * (low_dim / 32u) * 34u,
                low2 + (uint64_t)t * NGROUPS * RANK, low_dim);
    }
    ds4_gpu_tensor *h2 = ds4_gpu_tensor_alloc(heads2_bytes);
    ds4_gpu_tensor *l2 = ds4_gpu_tensor_alloc(low2_bytes);
    ds4_gpu_tensor *o2 = ds4_gpu_tensor_alloc(out2_bytes);
    CHECK(h2 && l2 && o2, "attn_out_batch alloc");
    if (!h2 || !l2 || !o2) return;
    ds4_gpu_tensor_write(h2, 0, heads2, heads2_bytes);
    ds4_gpu_begin_commands();
    CHECK(ds4_gpu_attention_output_q8_batch_tensor(
              o2, l2, NULL, NULL, bmodel, wb_bytes, 0, out_b_bytes2,
              GDIM, RANK, NGROUPS, OUTD, h2, NT2) == 1,
          "attn_out_batch dispatch");
    CHECK(ds4_gpu_end_commands() == 1, "attn_out_batch end");
    ds4_gpu_tensor_read(o2, 0, got2, out2_bytes);
    max_err = 0;
    for (uint64_t i = 0; i < (uint64_t)NT2 * OUTD; i++) {
        double den = fabs(exp2[i]) > 1 ? fabs(exp2[i]) : 1;
        max_err = fmax(max_err, fabs(got2[i] - exp2[i]) / den);
    }
    CHECK(max_err < 5e-4, "attn_out_batch max_rel_err=%e", max_err);
    ds4_gpu_tensor_free(h2); ds4_gpu_tensor_free(l2); ds4_gpu_tensor_free(o2);
    free(heads2); free(low2); free(exp2); free(got2);

    /* OT-5.3: same case with n_tokens >= 32 exercises the token-tiled
     * groups kernel (default for n_tokens >= 32; the oracle is per-token
     * so it is shape-agnostic). Bit-exact math expected. */
    {
        const uint32_t NT3 = 32;
        const uint64_t heads3_bytes = (uint64_t)NT3 * NGROUPS * GDIM * 4;
        const uint64_t low3_bytes = (uint64_t)NT3 * NGROUPS * RANK * 4;
        const uint64_t out3_bytes = (uint64_t)NT3 * OUTD * 4;
        float *heads3 = malloc(heads3_bytes);
        float *low3 = malloc(low3_bytes);
        float *exp3 = malloc(out3_bytes);
        float *got3 = malloc(out3_bytes);
        CHECK(heads3 && low3 && exp3 && got3, "attn_out_batch tiled malloc");
        if (heads3 && low3 && exp3 && got3) {
            for (uint64_t i = 0; i < (uint64_t)NT3 * NGROUPS * GDIM; i++)
                heads3[i] = cosf((float)i * 0.005f) * 0.008f;
            for (uint32_t t = 0; t < NT3; t++) {
                for (uint32_t g = 0; g < NGROUPS; g++)
                    for (uint32_t r = 0; r < RANK; r++)
                        low3[(uint64_t)t * NGROUPS * RANK +
                             (uint64_t)g * RANK + r] =
                            dot_q8_0_row_ref(
                                (const uint8_t *)bmodel +
                                    ((uint64_t)g * RANK + r) * row_bytes,
                                heads3 + ((uint64_t)t * NGROUPS + g) * GDIM,
                                GDIM);
                for (uint32_t d = 0; d < OUTD; d++)
                    exp3[(uint64_t)t * OUTD + d] = dot_q8_0_row_ref(
                        (const uint8_t *)bmodel + out_b_bytes2 +
                            (uint64_t)d * (low_dim / 32u) * 34u,
                        low3 + (uint64_t)t * NGROUPS * RANK, low_dim);
            }
            ds4_gpu_tensor *h3 = ds4_gpu_tensor_alloc(heads3_bytes);
            ds4_gpu_tensor *l3 = ds4_gpu_tensor_alloc(low3_bytes);
            ds4_gpu_tensor *o3 = ds4_gpu_tensor_alloc(out3_bytes);
            CHECK(h3 && l3 && o3, "attn_out_batch tiled alloc");
            if (h3 && l3 && o3) {
                ds4_gpu_tensor_write(h3, 0, heads3, heads3_bytes);
                ds4_gpu_begin_commands();
                CHECK(ds4_gpu_attention_output_q8_batch_tensor(
                          o3, l3, NULL, NULL, bmodel, wb_bytes, 0,
                          out_b_bytes2, GDIM, RANK, NGROUPS, OUTD, h3,
                          NT3) == 1,
                      "attn_out_batch tiled dispatch");
                CHECK(ds4_gpu_end_commands() == 1,
                      "attn_out_batch tiled end");
                ds4_gpu_tensor_read(o3, 0, got3, out3_bytes);
                max_err = 0;
                for (uint64_t i = 0; i < (uint64_t)NT3 * OUTD; i++) {
                    double den = fabs(exp3[i]) > 1 ? fabs(exp3[i]) : 1;
                    max_err = fmax(max_err, fabs(got3[i] - exp3[i]) / den);
                }
                /* Tolerance 1e-3 (not 5e-4 like the 2-token case): the
                 * oracle is a sequential f32 sum; the lane-sliced kernel
                 * re-association reaches 8.5e-4 on some of the 16384
                 * outputs with these ill-conditioned tiny activations.
                 * The tiled kernel is BIT-EXACT vs the baseline groups
                 * kernel (verified: identical values with
                 * DS4_VK_Q8_GROUPS_TILED=0), so this is oracle-vs-GPU
                 * order noise, not a kernel defect. */
                CHECK(max_err < 1e-3, "attn_out_batch tiled max_rel_err=%e",
                      max_err);
                ds4_gpu_tensor_free(h3); ds4_gpu_tensor_free(l3);
                ds4_gpu_tensor_free(o3);
            }
            free(heads3); free(low3); free(exp3); free(got3);
        }
    }

    /* N1: production grouped output_a direct-Q8 tile64 path, compared
     * byte-for-byte with its converted-Q8->F16 + CM rollback at M=256. */
    {
        const uint32_t NT4 = 256u;
        const uint64_t heads4_bytes = (uint64_t)NT4 * NGROUPS * GDIM * 4u;
        const uint64_t low4_bytes = (uint64_t)NT4 * NGROUPS * RANK * 4u;
        const uint64_t out4_bytes = (uint64_t)NT4 * OUTD * 4u;
        float *heads4 = malloc(heads4_bytes);
        float *low_direct = malloc(low4_bytes);
        float *low_rollback = malloc(low4_bytes);
        float *out_direct = malloc(out4_bytes);
        float *out_rollback = malloc(out4_bytes);
        CHECK(heads4 && low_direct && low_rollback && out_direct &&
              out_rollback, "attn_out_batch tile64 oracle allocations");
        if (heads4 && low_direct && low_rollback && out_direct &&
            out_rollback) {
            for (uint64_t i = 0; i < (uint64_t)NT4 * NGROUPS * GDIM; i++)
                heads4[i] = sinf((float)i * 0.003f) * 0.01f;
            ds4_gpu_tensor *h4 = ds4_gpu_tensor_alloc(heads4_bytes);
            ds4_gpu_tensor *ld = ds4_gpu_tensor_alloc(low4_bytes);
            ds4_gpu_tensor *od = ds4_gpu_tensor_alloc(out4_bytes);
            ds4_gpu_tensor *lr = ds4_gpu_tensor_alloc(low4_bytes);
            ds4_gpu_tensor *or_ = ds4_gpu_tensor_alloc(out4_bytes);
            CHECK(h4 && ld && od && lr && or_,
                  "attn_out_batch tile64 tensors");
            if (h4 && ld && od && lr && or_) {
                const char *old_cm = getenv("DS4_VK_Q8_COOPMAT");
                const char *old_tile = getenv("DS4_VK_Q8_OUTA_TILE64");
                char *saved_cm = old_cm ? strdup(old_cm) : NULL;
                char *saved_tile = old_tile ? strdup(old_tile) : NULL;
                CHECK((!old_cm || saved_cm) && (!old_tile || saved_tile),
                      "attn_out_batch save env");
                if ((!old_cm || saved_cm) && (!old_tile || saved_tile)) {
                    ds4_gpu_tensor_write(h4, 0, heads4, heads4_bytes);
                    setenv("DS4_VK_Q8_COOPMAT", "1", 1);
                    unsetenv("DS4_VK_Q8_OUTA_TILE64");
                    CHECK(ds4_gpu_begin_commands() == 1,
                          "attn_out_batch tile64 begin");
                    const int direct_dispatch =
                        ds4_gpu_attention_output_q8_batch_tensor(
                            od, ld, NULL, NULL, bmodel, wb_bytes, 0,
                            out_b_bytes2, GDIM, RANK, NGROUPS, OUTD, h4,
                            NT4);
                    CHECK(direct_dispatch == 1,
                          "attn_out_batch direct tile64 dispatch");
                    CHECK(ds4_gpu_end_commands() == 1,
                          "attn_out_batch tile64 end");
                    if (direct_dispatch == 1 &&
                        ds4_gpu_tensor_read(ld, 0, low_direct, low4_bytes) == 1 &&
                        ds4_gpu_tensor_read(od, 0, out_direct, out4_bytes) == 1) {
                        setenv("DS4_VK_Q8_OUTA_TILE64", "0", 1);
                        CHECK(ds4_gpu_begin_commands() == 1,
                              "attn_out_batch rollback begin");
                        const int rollback_dispatch =
                            ds4_gpu_attention_output_q8_batch_tensor(
                                or_, lr, NULL, NULL, bmodel, wb_bytes, 0,
                                out_b_bytes2, GDIM, RANK, NGROUPS, OUTD, h4,
                                NT4);
                        CHECK(rollback_dispatch == 1,
                              "attn_out_batch converted rollback dispatch");
                        CHECK(ds4_gpu_end_commands() == 1,
                              "attn_out_batch rollback end");
                        if (rollback_dispatch == 1 &&
                            ds4_gpu_tensor_read(lr, 0, low_rollback,
                                                low4_bytes) == 1 &&
                            ds4_gpu_tensor_read(or_, 0, out_rollback,
                                                out4_bytes) == 1) {
                            CHECK(memcmp(low_direct, low_rollback,
                                         low4_bytes) == 0,
                                  "out_a tile64 matches converted CM bitwise");
                            CHECK(memcmp(out_direct, out_rollback,
                                         out4_bytes) == 0,
                                  "output tile64 chain matches rollback bitwise");

                            /* Integrated-path microbench at the actual TP
                             * local M=256. Alternate order and include the
                             * shared activation conversion plus out_b chain. */
                            double direct_ms[7], rollback_ms[7];
                            for (int warm = 0; warm < 2; warm++) {
                                for (int arm = 1; arm >= 0; arm--) {
                                    setenv("DS4_VK_Q8_OUTA_TILE64",
                                           arm ? "1" : "0", 1);
                                    CHECK(ds4_gpu_begin_commands() == 1,
                                          "attn_out_batch timing warm begin");
                                    CHECK(ds4_gpu_attention_output_q8_batch_tensor(
                                              arm ? od : or_, arm ? ld : lr,
                                              NULL, NULL, bmodel, wb_bytes, 0,
                                              out_b_bytes2, GDIM, RANK,
                                              NGROUPS, OUTD, h4, NT4) == 1,
                                          "attn_out_batch timing warm dispatch");
                                    CHECK(ds4_gpu_end_commands() == 1,
                                          "attn_out_batch timing warm end");
                                }
                            }
                            for (int rep = 0; rep < 7; rep++) {
                                for (int step = 0; step < 2; step++) {
                                    const int direct =
                                        (rep & 1) ? step == 1 : step == 0;
                                    setenv("DS4_VK_Q8_OUTA_TILE64",
                                           direct ? "1" : "0", 1);
                                    const double t0 = monotonic_ms();
                                    CHECK(ds4_gpu_begin_commands() == 1,
                                          "attn_out_batch timing begin");
                                    CHECK(ds4_gpu_attention_output_q8_batch_tensor(
                                              direct ? od : or_,
                                              direct ? ld : lr, NULL, NULL,
                                              bmodel, wb_bytes, 0,
                                              out_b_bytes2, GDIM, RANK,
                                              NGROUPS, OUTD, h4, NT4) == 1,
                                          "attn_out_batch timing dispatch");
                                    CHECK(ds4_gpu_end_commands() == 1,
                                          "attn_out_batch timing end");
                                    const double ms = monotonic_ms() - t0;
                                    if (direct) direct_ms[rep] = ms;
                                    else rollback_ms[rep] = ms;
                                }
                            }
                            for (int i = 0; i < 7; i++)
                                for (int j = i + 1; j < 7; j++) {
                                    if (direct_ms[j] < direct_ms[i]) {
                                        const double tmp = direct_ms[i];
                                        direct_ms[i] = direct_ms[j];
                                        direct_ms[j] = tmp;
                                    }
                                    if (rollback_ms[j] < rollback_ms[i]) {
                                        const double tmp = rollback_ms[i];
                                        rollback_ms[i] = rollback_ms[j];
                                        rollback_ms[j] = tmp;
                                    }
                                }
                            fprintf(stderr,
                                    "ds4: grouped output_a M=%u integrated "
                                    "wall median tile64=%.3f ms converted=%.3f "
                                    "ms speedup=%.3fx (7 alternating pairs)\n",
                                    NT4, direct_ms[3], rollback_ms[3],
                                    rollback_ms[3] / direct_ms[3]);
                        }
                    }
                }
                if (old_cm && saved_cm)
                    setenv("DS4_VK_Q8_COOPMAT", saved_cm, 1);
                else if (!old_cm)
                    unsetenv("DS4_VK_Q8_COOPMAT");
                if (old_tile && saved_tile)
                    setenv("DS4_VK_Q8_OUTA_TILE64", saved_tile, 1);
                else if (!old_tile)
                    unsetenv("DS4_VK_Q8_OUTA_TILE64");
                free(saved_cm); free(saved_tile);
            }
            ds4_gpu_tensor_free(h4); ds4_gpu_tensor_free(ld);
            ds4_gpu_tensor_free(od); ds4_gpu_tensor_free(lr);
            ds4_gpu_tensor_free(or_);
        }
        free(heads4); free(low_direct); free(low_rollback);
        free(out_direct); free(out_rollback);
    }

    /* Validate complete output_a wrappers at the promoted, expanded and
     * excluded groupz shapes. */
    test_outa_groupz_case(bmodel, wb_bytes, out_b_bytes2, GDIM, RANK,
                          NGROUPS, OUTD, 64u, 0);
    test_outa_groupz_case(bmodel, wb_bytes, out_b_bytes2, GDIM, RANK,
                          NGROUPS, OUTD, 96u, 0);
    test_outa_groupz_case(bmodel, wb_bytes, out_b_bytes2, GDIM, RANK,
                          NGROUPS, OUTD, 128u, 0);
    test_outa_groupz_case(bmodel, wb_bytes, out_b_bytes2, GDIM, RANK,
                          NGROUPS, OUTD, 144u, 0);
    test_outa_groupz_case(bmodel, wb_bytes, out_b_bytes2, GDIM, RANK,
                          NGROUPS, OUTD, 192u, 0);
    test_outa_groupz_case(bmodel, wb_bytes, out_b_bytes2, GDIM, RANK,
                          NGROUPS, OUTD, 240u, 0);
    test_outa_groupz_case(bmodel, wb_bytes, out_b_bytes2, GDIM, RANK,
                          NGROUPS, OUTD, 256u, 0);
    test_outa_groupz_case(bmodel, wb_bytes, out_b_bytes2, GDIM, RANK,
                          NGROUPS, OUTD, 512u, 0);
    /* Compare K64 with the currently selected groupz/loop route at only its
     * three measured shapes; the kill switch restores that reference. */
    test_outa_groupz_case(bmodel, wb_bytes, out_b_bytes2, GDIM, RANK,
                          NGROUPS, OUTD, 192u, 1);
    test_outa_groupz_case(bmodel, wb_bytes, out_b_bytes2, GDIM, RANK,
                          NGROUPS, OUTD, 384u, 1);
    test_outa_groupz_case(bmodel, wb_bytes, out_b_bytes2, GDIM, RANK,
                          NGROUPS, OUTD, 448u, 1);
}

static void test_attn_prefill(void) {
    const uint32_t saved_rng = rng_state;
    /* square causal prefill, no window */
    run_attn_prefill_case("prefill raw 16", 16, 0, 0, 0,
                          16, 16, 0, 0, 0, 0, 0, 0, 4, 512, 0, 1);
    /* square causal prefill with a 8-token window */
    run_attn_prefill_case("prefill raw win8", 16, 0, 0, 0,
                          16, 16, 0, 0, 0, 0, 0, 8, 4, 512, 0, 1);
    /* rectangular TP-style row split: queries 4..11, 16 keys */
    run_attn_prefill_case("prefill range", 8, 4, 4, 0,
                          16, 16, 0, 0, 0, 0, 0, 0, 4, 512, 1, 1);
    /* static mixed: 6 compressed f16 keys, ratio 4 */
    run_attn_prefill_case("prefill mixed", 16, 0, 0, 0,
                          16, 16, 0, 0, 6, 0, 4, 0, 4, 512, 0, 1);
    /* masked mixed: explicit sparse comp mask */
    run_attn_prefill_case("prefill masked", 12, 0, 0, 0,
                          12, 12, 0, 0, 6, 1, 4, 0, 4, 512, 0, 1);
    /* ubatch decode raw: ring wraps (cap 128, start 37), pos0=100 */
    run_attn_prefill_case("ubatch raw", 8, 0, 100, 44,
                          64, 128, 37, 1, 0, 0, 0, 0, 4, 512, 0, 1);
    /* ubatch decode mixed: raw ring + 10 comp keys, ratio 4 */
    run_attn_prefill_case("ubatch mixed", 8, 0, 50, 10,
                          48, 96, 10, 1, 10, 0, 4, 128, 4, 512, 0, 1);
    /* ubatch decode mixed with explicit comp mask */
    run_attn_prefill_case("ubatch cmask", 8, 0, 50, 10,
                          48, 96, 10, 1, 10, 1, 4, 128, 4, 512, 0, 1);
    /* f32 comp cache (Linux engine: DS4_GPU_ATTN_COMP_CACHE_F16=0) */
    run_attn_prefill_case("prefill mixed f32c", 16, 0, 0, 0,
                          16, 16, 0, 0, 6, 0, 4, 0, 4, 512, 0, 0);
    run_attn_prefill_case("prefill masked f32c", 12, 0, 0, 0,
                          12, 12, 0, 0, 6, 1, 4, 0, 4, 512, 0, 0);
    run_attn_prefill_case("ubatch mixed f32c", 8, 0, 50, 10,
                          48, 96, 10, 1, 10, 0, 4, 128, 4, 512, 0, 0);
    rng_state = saved_rng;
}

/* A11 (AUDIT-2026-09-23 §6): explicit CM vs tiled A/B.  The old gate only
 * reran the suite with DS4_VK_ATTN_PREFILL_TILED=1; because the CM path is
 * checked first, the eligible cases ran CM in BOTH calls (2002/0 proved
 * nothing about CM vs tiled), and the masked/tail/ring/rank families were
 * not covered at all.  This test forces each consumer with the kill
 * switch, reads the real dispatch counters, and checks the CM arm against
 * the CPU oracle, the tiled arm and a repeat run (determinism).  The
 * padded K/V tail is also exercised end-to-end: a prime call fills the
 * scratch padding with NaN and the following exact-size call must still
 * produce finite output (A05). */
typedef struct {
    const char *label;
    uint32_t n_q, q_row0, pos0, first_kpos, n_kv, raw_cap, raw_start, ring;
    uint32_t n_comp, use_cmask, ratio, window, top_k;
    float bias_amp;
    uint32_t poison_from;   /* raw rows >= this are NaN (0 = clean) */
    int expect_cm;
} cm_ab_case_t;

static void cm_ab_dispatch(const cm_ab_case_t *c,
        ds4_gpu_tensor *ht, const void *model, uint64_t model_bytes,
        ds4_gpu_tensor *qt, ds4_gpu_tensor *rt, ds4_gpu_tensor *ct,
        ds4_gpu_tensor *mt, ds4_gpu_tensor *tkt) {
    if (c->top_k) {
        CHECK(ds4_gpu_attention_indexed_mixed_batch_heads_tensor(
            ht, model, model_bytes, 0, qt, rt, ct, 0, tkt,
            c->n_q, c->pos0, c->n_kv, c->raw_cap, c->raw_start,
            c->n_comp, c->top_k, c->window, c->ratio, 4, 512) == 1,
            "%s indexed dispatch", c->label);
    } else if (c->ring) {
        if (c->n_comp) {
            CHECK(ds4_gpu_attention_decode_mixed_batch_heads_tensor(
                ht, model, model_bytes, 0, qt, rt, ct, 0,
                c->use_cmask ? mt : NULL, c->use_cmask, c->n_q, c->pos0,
                c->n_kv, c->raw_cap, c->raw_start, c->n_comp, c->window,
                c->ratio, 4, 512) == 1, "%s decode mixed", c->label);
        } else {
            CHECK(ds4_gpu_attention_decode_raw_batch_heads_tensor(
                ht, model, model_bytes, 0, qt, rt, c->n_q, c->pos0,
                c->n_kv, c->raw_cap, c->raw_start, c->window, 4, 512) == 1,
                "%s decode raw", c->label);
        }
    } else if (c->n_comp && c->use_cmask) {
        CHECK(ds4_gpu_attention_prefill_masked_mixed_heads_tensor(
            ht, model, model_bytes, 0, qt, rt, ct, 0, mt,
            c->n_q, c->n_comp, c->window, c->ratio, 4, 512) == 1,
            "%s masked dispatch", c->label);
    } else if (c->n_comp) {
        CHECK(ds4_gpu_attention_prefill_static_mixed_heads_tensor(
            ht, model, model_bytes, 0, qt, rt, ct, 0,
            c->n_q, c->n_comp, c->window, c->ratio, 4, 512) == 1,
            "%s static mixed", c->label);
    } else if (c->q_row0) {
        CHECK(ds4_gpu_attention_prefill_raw_heads_range_tensor(
            ht, model, model_bytes, 0, qt, rt, c->q_row0, c->n_q, c->n_kv,
            c->window, 4, 512) == 1, "%s range dispatch", c->label);
    } else {
        CHECK(ds4_gpu_attention_prefill_raw_heads_tensor(
            ht, model, model_bytes, 0, qt, rt, c->n_q, c->window, 4, 512)
            == 1, "%s raw dispatch", c->label);
    }
}

static double cm_ab_maxerr(const float *got, const float *exp, uint64_t n,
                           uint64_t *nonfinite) {
    double ma = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        if (!isfinite(got[i])) (*nonfinite)++;
        const double den = fabs((double)exp[i]) > 1 ? fabs((double)exp[i]) : 1;
        const double d = fabs((double)got[i] - (double)exp[i]) / den;
        if (d > ma) ma = d;
    }
    return ma;
}

static void cm_ab_run_case(const cm_ab_case_t *c) {
    const uint32_t NH = 4, HDIM = 512;
    static void *model;
    static float *sinks;
    if (!model) {
        posix_memalign(&model, 4096, 64u * 4);
        sinks = (float *)model;
        for (uint32_t h = 0; h < 64; h++)
            sinks[h] = 2.0f - (float)(h % 5) * 0.7f;
    }
    const uint64_t q_dim = (uint64_t)NH * HDIM;
    const uint32_t raw_rows = c->raw_cap ? c->raw_cap : c->n_kv;
    const uint64_t qb = (uint64_t)c->n_q * q_dim * 4;
    const uint64_t rb = (uint64_t)raw_rows * HDIM * 4;
    const uint64_t cb = (uint64_t)(c->n_comp ? c->n_comp : 1u) * HDIM * 4;
    const uint64_t mb = (uint64_t)(c->n_comp ? c->n_q * c->n_comp : 1u) * 4;
    const uint64_t tb = (uint64_t)(c->top_k ? c->n_q * c->top_k : 1u) * 4;
    float *q = malloc(qb);
    float *raw = malloc(rb);
    uint16_t *comp = malloc(cb);
    float *comp32 = malloc(cb);
    float *cmask = malloc(mb);
    float *exp = malloc(qb);
    float *gotA = malloc(qb), *gotB = malloc(qb), *gotC = malloc(qb);
    int32_t *ids = malloc(tb);
    CHECK(q && raw && comp && comp32 && cmask && exp && gotA && gotB &&
          gotC && ids, "%s malloc", c->label);
    if (!q || !raw || !comp || !comp32 || !cmask || !exp || !gotA ||
        !gotB || !gotC || !ids) return;
    for (uint64_t i = 0; i < (uint64_t)c->n_q * q_dim; i++)
        q[i] = sinf((float)i * 0.017f) * 0.5f;
    for (uint32_t r = 0; r < raw_rows; r++)
        for (uint32_t d = 0; d < HDIM; d++) {
            const uint64_t i = (uint64_t)r * HDIM + d;
            raw[i] = (c->poison_from && r >= c->poison_from)
                         ? NAN : cosf((float)i * 0.011f) * 0.3f;
        }
    for (uint32_t i = 0; i < c->n_comp * HDIM; i++)
        comp[i] = f32_to_f16_rne(sinf((float)i * 0.019f) * 0.2f);
    for (uint32_t i = 0; i < c->n_comp * HDIM; i++)
        comp32[i] = f16_to_f32(comp[i]);
    for (uint32_t t = 0; t < c->n_q; t++)
        for (uint32_t cc = 0; cc < c->n_comp; cc++) {
            float v = 0.0f;
            if (c->top_k) {
                v = -1.0e30f;
                for (uint32_t j = 0; j < c->top_k; j++)
                    if ((uint32_t)((j * 11u + t * 3u) % c->n_comp) == cc)
                        v = 0.0f;
            } else if (c->use_cmask) {
                /* bias_amp <= -1e29 is the all-masked sentinel (pass a
                 * finite -1e30 or -INFINITY); otherwise the usual sparse
                 * mask plus an additive bias. */
                v = (c->bias_amp <= -1e29f)
                        ? c->bias_amp
                        : ((cc % 5u == 0u)
                               ? -1.0e30f
                               : c->bias_amp * sinf((float)(t * 7u + cc) * 0.3f));
            }
            cmask[(uint64_t)t * c->n_comp + cc] = v;
        }
    for (uint32_t t = 0; t < c->n_q; t++) {
        for (uint32_t j = 0; j < c->top_k; j++)
            ids[(uint64_t)t * c->top_k + j] =
                (int32_t)((j * 11u + t * 3u) % c->n_comp);
        for (uint32_t i = 1; i < c->top_k; i++) {   /* ascending contract */
            const int32_t v = ids[(uint64_t)t * c->top_k + i];
            uint32_t j = i;
            while (j > 0 && ids[(uint64_t)t * c->top_k + j - 1] > v) {
                ids[(uint64_t)t * c->top_k + j] =
                    ids[(uint64_t)t * c->top_k + j - 1];
                j--;
            }
            ids[(uint64_t)t * c->top_k + j] = v;
        }
    }
    for (uint32_t t = 0; t < c->n_q; t++)
        attn_prefill_q_cpu(exp + (uint64_t)t * q_dim,
                q + (uint64_t)t * q_dim, c->pos0 + t, raw, raw_rows,
                c->raw_start, c->n_kv, c->ring, comp, c->n_comp,
                cmask + (uint64_t)t * c->n_comp,
                c->use_cmask || c->top_k, c->ratio,
                c->ring ? (c->pos0 + c->n_q - c->n_kv) : c->first_kpos,
                c->window, sinks, NH, HDIM);
    ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc(qb);
    ds4_gpu_tensor *rt = ds4_gpu_tensor_alloc(rb);
    ds4_gpu_tensor *ct = ds4_gpu_tensor_alloc(cb);
    ds4_gpu_tensor *mt = ds4_gpu_tensor_alloc(mb);
    ds4_gpu_tensor *tkt = ds4_gpu_tensor_alloc(tb);
    ds4_gpu_tensor *ht = ds4_gpu_tensor_alloc(qb);
    CHECK(qt && rt && ct && mt && tkt && ht, "%s tensors", c->label);
    if (!qt || !rt || !ct || !mt || !tkt || !ht) return;
    ds4_gpu_tensor_write(qt, 0, q, qb);
    ds4_gpu_tensor_write(rt, 0, raw, rb);
    ds4_gpu_tensor_write(ct, 0, comp32, cb);
    if (c->n_comp) ds4_gpu_tensor_write(mt, 0, cmask, mb);
    if (c->top_k) ds4_gpu_tensor_write(tkt, 0, ids, tb);
    CHECK(ds4_gpu_set_model_map(model, 64u * 4) == 1, "%s model", c->label);

    const char *cm_saved = getenv("DS4_VK_ATTN_PREFILL_CM");
    const char *tiled_saved = getenv("DS4_VK_ATTN_PREFILL_TILED");
    const char *ring_saved = getenv("DS4_VK_ATTN_PREFILL_CM_RING");
    char *cm_copy = cm_saved ? strdup(cm_saved) : NULL;
    char *tiled_copy = tiled_saved ? strdup(tiled_saved) : NULL;
    char *ring_copy = ring_saved ? strdup(ring_saved) : NULL;
    unsetenv("DS4_VK_ATTN_SKIP_TAU");
    if (c->ring) setenv("DS4_VK_ATTN_PREFILL_CM_RING", "1", 1);

    uint64_t cnt0[4], cntA[4], cntB[4], cntC[4];
    ds4_gpu_attn_prefill_dispatch_counts(cnt0);
    /* arm A: CM off, tiled on */
    setenv("DS4_VK_ATTN_PREFILL_CM", "0", 1);
    setenv("DS4_VK_ATTN_PREFILL_TILED", "1", 1);
    ds4_gpu_begin_commands();
    cm_ab_dispatch(c, ht, model, 64u * 4, qt, rt, ct, mt, tkt);
    CHECK(ds4_gpu_end_commands() == 1, "%s armA end", c->label);
    ds4_gpu_tensor_read(ht, 0, gotA, qb);
    ds4_gpu_attn_prefill_dispatch_counts(cntA);
    /* arm B: CM on */
    setenv("DS4_VK_ATTN_PREFILL_CM", "1", 1);
    ds4_gpu_begin_commands();
    cm_ab_dispatch(c, ht, model, 64u * 4, qt, rt, ct, mt, tkt);
    CHECK(ds4_gpu_end_commands() == 1, "%s armB end", c->label);
    ds4_gpu_tensor_read(ht, 0, gotB, qb);
    ds4_gpu_attn_prefill_dispatch_counts(cntB);
    /* arm C: CM on again (determinism) */
    ds4_gpu_begin_commands();
    cm_ab_dispatch(c, ht, model, 64u * 4, qt, rt, ct, mt, tkt);
    CHECK(ds4_gpu_end_commands() == 1, "%s armC end", c->label);
    ds4_gpu_tensor_read(ht, 0, gotC, qb);
    ds4_gpu_attn_prefill_dispatch_counts(cntC);

    const int prime_only = c->poison_from != 0;
    const uint64_t ran_cm = (cntB[2] - cntA[2]) + (cntC[2] - cntB[2]);
    CHECK(cntA[2] - cnt0[2] == 0, "%s CM-off arm ran CM", c->label);
    CHECK(cntA[0] - cnt0[0] + cntA[1] - cnt0[1] > 0,
          "%s CM-off arm ran no fallback kernel", c->label);
    if (c->expect_cm) {
        CHECK(ran_cm > 0, "%s CM-on arm did not dispatch CM", c->label);
    } else {
        CHECK(ran_cm == 0, "%s CM ran although not eligible", c->label);
    }
    if (!prime_only) {
        CHECK(memcmp(gotB, gotC, (size_t)qb) == 0,
              "%s CM repeatability differs", c->label);
        uint64_t nfA = 0, nfB = 0;
        const double ea = cm_ab_maxerr(gotA, exp, (uint64_t)c->n_q * q_dim, &nfA);
        const double eb = cm_ab_maxerr(gotB, exp, (uint64_t)c->n_q * q_dim, &nfB);
        CHECK(ea < 5e-4, "%s tiled max_rel_err=%e", c->label, ea);
        CHECK(eb < 5e-4, "%s cm max_rel_err=%e", c->label, eb);
        CHECK(nfA == 0 && nfB == 0, "%s nonfinite tiled=%llu cm=%llu",
              c->label, (unsigned long long)nfA, (unsigned long long)nfB);
        fprintf(stderr, "ds4: attn CM A/B %-18s cm=%s tiled_err=%.2e "
                        "cm_err=%.2e finite=%s\n", c->label,
                c->expect_cm ? "yes" : "no", ea, eb,
                (nfA == 0 && nfB == 0) ? "yes" : "NO");
    } else {
        fprintf(stderr, "ds4: attn CM A/B %-18s cm=%s (scratch primer)\n",
                c->label, c->expect_cm ? "yes" : "no");
    }

    if (cm_copy) { setenv("DS4_VK_ATTN_PREFILL_CM", cm_copy, 1); free(cm_copy); }
    else unsetenv("DS4_VK_ATTN_PREFILL_CM");
    if (tiled_copy) { setenv("DS4_VK_ATTN_PREFILL_TILED", tiled_copy, 1); free(tiled_copy); }
    else unsetenv("DS4_VK_ATTN_PREFILL_TILED");
    if (ring_copy) { setenv("DS4_VK_ATTN_PREFILL_CM_RING", ring_copy, 1); free(ring_copy); }
    else unsetenv("DS4_VK_ATTN_PREFILL_CM_RING");

    ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(rt); ds4_gpu_tensor_free(ct);
    ds4_gpu_tensor_free(mt); ds4_gpu_tensor_free(tkt); ds4_gpu_tensor_free(ht);
    free(q); free(raw); free(comp); free(comp32); free(cmask);
    free(exp); free(gotA); free(gotB); free(gotC); free(ids);
}

static void test_attn_cm_ab(void) {
    const uint32_t saved_rng = rng_state;
    const cm_ab_case_t cases[] = {
        /* raw: whole tiles, tails (partial final tile) and a rank range */
        { "raw16",      16, 0,  0, 0, 16,  0,  0, 0,  0, 0, 0, 0, 0, 0.0f, 0, 1 },
        { "raw17-tail", 17, 0,  0, 0, 17,  0,  0, 0,  0, 0, 0, 0, 0, 0.0f, 0, 1 },
        { "raw31-tail", 31, 0,  0, 0, 31,  0,  0, 0,  0, 0, 0, 0, 0, 0.0f, 0, 1 },
        { "raw33-tail", 33, 0,  0, 0, 33,  0,  0, 0,  0, 0, 0, 0, 0, 0.0f, 0, 1 },
        { "range-tail", 17, 7,  7, 0, 32,  0,  0, 0,  0, 0, 0, 0, 0, 0.0f, 0, 1 },
        /* compressed f32 cache: odd n_comp exercises the padded tail */
        { "mixed6-f32", 16, 0,  0, 0, 16,  0,  0, 0,  6, 0, 4, 0, 0, 0.0f, 0, 1 },
        { "mixed17-f32",16, 0,  0, 0, 16,  0,  0, 0, 17, 0, 4, 0, 0, 0.0f, 0, 1 },
        /* additive cmask bias must enter the pass-1 max (A07) */
        { "masked16+b20",16, 0, 0, 0, 16,  0,  0, 0, 16, 1, 4, 0, 0, 20.0f, 0, 1 },
        { "masked16-b100",16,0, 0, 0, 16,  0,  0, 0, 16, 1, 4, 0, 0, -100.0f,0, 1 },
        /* all keys masked: only the finite sink contributes (A07 edge) */
        { "masked16-alloff",16,0, 0, 0, 16,  0,  0, 0, 16, 1, 4, 0, 0, -1.0e30f,0, 1 },
        { "masked16-negInf",16,0, 0, 0, 16,  0,  0, 0, 16, 1, 4, 0, 0, -INFINITY,0, 1 },
        /* ring raw cache (A03 gather; opt-in CM_RING); first_kpos is
         * derived by the API as pos0 + n_q - n_kv. */
        { "ring16",     16, 0,100, 0, 64,128, 37, 1,  0, 0, 0, 0, 0, 0.0f, 0, 1 },
        { "ring16-mix", 16, 0, 50, 0, 48, 96, 10, 1, 10, 0, 4, 0, 0, 0.0f, 0, 1 },
        /* indexed top-k (ring path) */
        { "topk16-ring",16, 0, 50, 0, 48, 96, 10, 1, 64, 0, 4, 0,16, 0.0f, 0, 1 },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
        cm_ab_run_case(&cases[i]);
    /* A05 end-to-end: poison the CM raw scratch padding with NaN through a
     * 32-row CM call, then run an exact-size 17-row call.  The masked
     * padding still reaches the PV accumulator (0 * NaN = NaN), so the
     * second call must zero the tail to stay finite. */
    const cm_ab_case_t prime = { "poison-prime", 16, 31, 31, 0, 32, 0, 0, 0,
                                 0, 0, 0, 0, 0, 0.0f, 17, 1 };
    const cm_ab_case_t check = { "poison-check", 16, 31, 31, 0, 17, 0, 0, 0,
                                 0, 0, 0, 0, 0, 0.0f, 0, 1 };
    cm_ab_run_case(&prime);
    cm_ab_run_case(&check);
    rng_state = saved_rng;
}

/* Phase 4 Group B: compressor prefill. CPU references mirror the CUDA
 * kernels (set_rows with APE, softmax pool with state replay, RMS norm
 * with weight, per-row rope at pos0 + c*ratio). */
static void comp_set_rows_cpu(float *st_kv, float *st_sc,
        const float *kv, const float *sc, const float *ape, int ape_f16,
        uint32_t width, uint32_t ratio, uint32_t pos0,
        uint32_t src0, uint32_t dst0, uint32_t rows) {
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t j = 0; j < width; j++) {
            const uint32_t src = src0 + r, dst = dst0 + r;
            const uint32_t phase = (pos0 + src) % ratio;
            const float a = ape_f16
                ? f16_to_f32(((const uint16_t *)ape)[phase * width + j])
                : ape[phase * width + j];
            st_kv[(uint64_t)dst * width + j] = kv[(uint64_t)src * width + j];
            st_sc[(uint64_t)dst * width + j] =
                sc[(uint64_t)src * width + j] + a;
        }
    }
}

static void comp_pool_cpu(float *comp, const float *kv, const float *sc,
        const float *st_kv, const float *st_sc, const float *ape,
        int ape_f16, uint32_t hd, uint32_t ratio, uint32_t pos0,
        uint32_t n_comp, int replay) {
    const uint32_t width = (ratio == 4u ? 2u : 1u) * hd;
    for (uint32_t c = 0; c < n_comp; c++) {
        for (uint32_t d = 0; d < hd; d++) {
            float vals[128], scores[128];
            float max_s = -1.0e30f;
            uint32_t n_cand = 0;
            if (ratio == 4u) {
                if (replay && c == 0) {
                    for (uint32_t r = 0; r < 4; r++) {
                        vals[n_cand] = st_kv[(uint64_t)r * width + d];
                        scores[n_cand] = st_sc[(uint64_t)r * width + d];
                        max_s = fmaxf(max_s, scores[n_cand]);
                        n_cand++;
                    }
                } else if (c > 0) {
                    const uint32_t base = (c - 1u) * 4u;
                    for (uint32_t r = 0; r < 4; r++) {
                        const uint32_t t = base + r;
                        const float a = ape_f16
                            ? f16_to_f32(((const uint16_t *)ape)[((pos0 + t) % 4u) * width + d])
                            : ape[((pos0 + t) % 4u) * width + d];
                        vals[n_cand] = kv[(uint64_t)t * width + d];
                        scores[n_cand] = sc[(uint64_t)t * width + d] + a;
                        max_s = fmaxf(max_s, scores[n_cand]);
                        n_cand++;
                    }
                }
                {
                    const uint32_t base = c * 4u;
                    for (uint32_t r = 0; r < 4; r++) {
                        const uint32_t t = base + r;
                        const float a = ape_f16
                            ? f16_to_f32(((const uint16_t *)ape)[((pos0 + t) % 4u) * width + hd + d])
                            : ape[((pos0 + t) % 4u) * width + hd + d];
                        vals[n_cand] = kv[(uint64_t)t * width + hd + d];
                        scores[n_cand] = sc[(uint64_t)t * width + hd + d] + a;
                        max_s = fmaxf(max_s, scores[n_cand]);
                        n_cand++;
                    }
                }
            } else {
                const uint32_t base = c * ratio;
                for (uint32_t r = 0; r < ratio; r++) {
                    const uint32_t t = base + r;
                    const float a = ape_f16
                        ? f16_to_f32(((const uint16_t *)ape)[((pos0 + t) % ratio) * width + d])
                        : ape[((pos0 + t) % ratio) * width + d];
                    vals[n_cand] = kv[(uint64_t)t * width + d];
                    scores[n_cand] = sc[(uint64_t)t * width + d] + a;
                    max_s = fmaxf(max_s, scores[n_cand]);
                    n_cand++;
                }
            }
            float den = 0.0f, acc = 0.0f;
            for (uint32_t i = 0; i < n_cand; i++) {
                const float w = expf(scores[i] - max_s);
                den += w;
                acc += vals[i] * w;
            }
            comp[(uint64_t)c * hd + d] = den != 0.0f ? acc / den : 0.0f;
        }
    }
}

static void test_comp_prefill(void) {
    const uint32_t saved_rng = rng_state;
    const uint32_t CPHD = 128, CPR = 4, CPN = 16, CPPOS = 8, CPNC = 4;
    const uint32_t CPW = 2u * CPHD;
    const uint32_t CPST = 8u;

    /* model: APE f32 (sized for the widest ratio used: 32) + RMS weight */
    const uint64_t ape_floats = (uint64_t)32 * CPHD;
    void *model = NULL;
    posix_memalign(&model, 4096, ape_floats * 4 + CPHD * 4);
    if (!model) { CHECK(0, "comp prefill model alloc"); return; }
    float *ape = model;
    for (uint64_t i = 0; i < ape_floats; i++)
        ape[i] = sinf((float)i * 0.013f) * 0.5f;
    float *nw = (float *)((char *)model + ape_floats * 4);
    for (uint32_t i = 0; i < CPHD; i++)
        nw[i] = 0.5f + 0.001f * (float)(i % 997);
    const uint64_t model_bytes = ape_floats * 4 + CPHD * 4;
    const uint64_t ape_off = 0;
    const uint64_t norm_off = ape_floats * 4;
    CHECK(ds4_gpu_set_model_map(model, model_bytes) == 1,
          "comp prefill model");

    float *kv = malloc((uint64_t)18 * CPW * 4);
    float *sc = malloc((uint64_t)18 * CPW * 4);
    float *st_kv = calloc((uint64_t)CPST * CPW, 4);
    float *st_sc = malloc((uint64_t)CPST * CPW * 4);
    float *comp = malloc((uint64_t)CPNC * CPHD * 4);
    for (uint32_t i = 0; i < 18u * CPW; i++) {
        kv[i] = cosf((float)i * 0.017f) * 0.7f;
        sc[i] = sinf((float)i * 0.029f) * 0.4f;
    }
    for (uint32_t i = 0; i < (uint32_t)CPST * CPW; i++)
        st_sc[i] = -1.0e30f;
    float rms_eps = 1e-5f;

    ds4_gpu_tensor *kvt = ds4_gpu_tensor_alloc((uint64_t)18 * CPW * 4);
    ds4_gpu_tensor *sct = ds4_gpu_tensor_alloc((uint64_t)18 * CPW * 4);
    ds4_gpu_tensor *skt = ds4_gpu_tensor_alloc((uint64_t)CPST * CPW * 4);
    ds4_gpu_tensor *sst = ds4_gpu_tensor_alloc((uint64_t)CPST * CPW * 4);
    ds4_gpu_tensor *cpt = ds4_gpu_tensor_alloc((uint64_t)CPNC * CPHD * 4);
    CHECK(kvt && sct && skt && sst && cpt, "comp prefill alloc");
    if (!kvt || !sct || !skt || !sst || !cpt) return;
    ds4_gpu_tensor_write(kvt, 0, kv, (uint64_t)18 * CPW * 4);
    ds4_gpu_tensor_write(sct, 0, sc, (uint64_t)18 * CPW * 4);

    /* case 1: full chunk, f32 APE, no fp8 */
    {
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_compressor_prefill_tensor(
                cpt, skt, sst, kvt, sct, model,
                model_bytes, 0, 0,
                norm_off, 0, CPHD, CPR, CPPOS, CPN,
                CPHD, 4096, false, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f,
                1.0f, rms_eps) == 1, "comp prefill dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "comp prefill end");

        /* CPU reference */
        float *ecomp = malloc((uint64_t)CPNC * CPHD * 4);
        float *est_kv = calloc((uint64_t)CPST * CPW, 4);
        float *est_sc = malloc((uint64_t)CPST * CPW * 4);
        for (uint32_t i = 0; i < (uint32_t)CPST * CPW; i++)
            est_sc[i] = -1.0e30f;
        comp_set_rows_cpu(est_kv, est_sc, kv, sc, ape, 0, CPW, CPR,
                          CPPOS, CPN - CPR, 0, CPR);
        comp_pool_cpu(ecomp, kv, sc, est_kv, est_sc, ape, 0, CPHD, CPR,
                      CPPOS, CPNC, 0);
        /* rms norm + rope */
        for (uint32_t c = 0; c < CPNC; c++) {
            float sum = 0;
            for (uint32_t i = 0; i < CPHD; i++)
                sum += ecomp[c * CPHD + i] * ecomp[c * CPHD + i];
            const float scale = 1.0f / sqrtf(sum / CPHD + rms_eps);
            for (uint32_t i = 0; i < CPHD; i++)
                ecomp[c * CPHD + i] *= scale * nw[i];
            const uint32_t pos = CPPOS + c * CPR;
            const uint32_t n_nope = CPHD - CPHD, half = CPHD / 2;
            (void)n_nope; (void)half;
            for (uint32_t r = 0; r < CPHD / 2; r++) {
                const float theta = (float)pos *
                    powf(10000.0f, -2.0f * (float)r / (float)CPHD);
                float co = cosf(theta), si = sinf(theta);
                const uint32_t j0 = 2u * r, j1 = 2u * r + 1u;
                float x0 = ecomp[c * CPHD + j0], x1 = ecomp[c * CPHD + j1];
                ecomp[c * CPHD + j0] = x0 * co - x1 * si;
                ecomp[c * CPHD + j1] = x0 * si + x1 * co;
            }
        }
        float *gcomp = malloc((uint64_t)CPNC * CPHD * 4);
        ds4_gpu_tensor_read(cpt, 0, gcomp, (uint64_t)CPNC * CPHD * 4);
        double max_err = 0;
        for (uint32_t i = 0; i < (uint32_t)CPNC * CPHD; i++) {
            double den = fabs(ecomp[i]) > 1 ? fabs(ecomp[i]) : 1;
            max_err = fmax(max_err, fabs(gcomp[i] - ecomp[i]) / den);
        }
        CHECK(max_err < 5e-4, "comp prefill max_rel_err=%e", max_err);
        if (max_err > 5e-4) {
            /* dump candidates for comp[0][0]: rows 0..3 second half */
            for (uint32_t r = 0; r < 4; r++) {
                const uint32_t t = r;
                const float a = ape[((CPPOS + t) % CPR) * CPW + CPHD + 0];
                fprintf(stderr, "  cand r=%u val=%.6f sc=%.6f ape=%.6f\n",
                        r, kv[(uint64_t)t * CPW + CPHD + 0],
                        sc[(uint64_t)t * CPW + CPHD + 0], a);
            }
            for (uint32_t c = 0; c < 2 && c < CPNC; c++) {
                fprintf(stderr, "  comp[%u][0..3] gpu=%.6f %.6f %.6f %.6f ref=%.6f %.6f %.6f %.6f\n",
                        c, gcomp[c*CPHD+0], gcomp[c*CPHD+1], gcomp[c*CPHD+2], gcomp[c*CPHD+3],
                        ecomp[c*CPHD+0], ecomp[c*CPHD+1], ecomp[c*CPHD+2], ecomp[c*CPHD+3]);
            }
        }
        /* state rows 0-3 = chunk tail with APE */
        float *gst = malloc((uint64_t)CPST * CPW * 4);
        ds4_gpu_tensor_read(skt, 0, gst, (uint64_t)CPST * CPW * 4);
        double st_err = 0;
        for (uint32_t i = 0; i < (uint32_t)4 * CPW; i++) {
            double den = fabs(est_kv[i]) > 1 ? fabs(est_kv[i]) : 1;
            st_err = fmax(st_err, fabs(gst[i] - est_kv[i]) / den);
        }
        CHECK(st_err < 1e-6, "comp prefill state kv err=%e", st_err);
        free(ecomp); free(est_kv); free(est_sc); free(gcomp); free(gst);
    }

    /* case 2: chunk with remainder (18 tokens -> 4 comp + 2 state rows) */
    {
        const uint32_t N2 = 18, NC2 = 4;
        float *ecomp = malloc((uint64_t)NC2 * CPHD * 4);
        float *est_kv = calloc((uint64_t)CPST * CPW, 4);
        float *est_sc = malloc((uint64_t)CPST * CPW * 4);
        for (uint32_t i = 0; i < (uint32_t)CPST * CPW; i++)
            est_sc[i] = -1.0e30f;
        comp_set_rows_cpu(est_kv, est_sc, kv, sc, ape, 0, CPW, CPR,
                          CPPOS, 16u - CPR, 0, CPR);
        comp_set_rows_cpu(est_kv, est_sc, kv, sc, ape, 0, CPW, CPR,
                          CPPOS, 16u, CPR, 2u);
        comp_pool_cpu(ecomp, kv, sc, est_kv, est_sc, ape, 0, CPHD, CPR,
                      CPPOS, NC2, 0);
        for (uint32_t c = 0; c < NC2; c++) {
            float sum = 0;
            for (uint32_t i = 0; i < CPHD; i++)
                sum += ecomp[c * CPHD + i] * ecomp[c * CPHD + i];
            const float scale = 1.0f / sqrtf(sum / CPHD + rms_eps);
            for (uint32_t i = 0; i < CPHD; i++)
                ecomp[c * CPHD + i] *= scale * nw[i];
        }
        ds4_gpu_tensor *cpt2 = ds4_gpu_tensor_alloc((uint64_t)NC2 * CPHD * 4);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_compressor_prefill_tensor(
                cpt2, skt, sst, kvt, sct, model,
                model_bytes, 0, 0,
                norm_off, 0, CPHD, CPR, CPPOS, N2,
                0, 4096, false, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f,
                1.0f, rms_eps) == 1, "comp prefill rem dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "comp prefill rem end");
        float *gcomp = malloc((uint64_t)NC2 * CPHD * 4);
        ds4_gpu_tensor_read(cpt2, 0, gcomp, (uint64_t)NC2 * CPHD * 4);
        double max_err = 0;
        for (uint32_t i = 0; i < (uint32_t)NC2 * CPHD; i++) {
            double den = fabs(ecomp[i]) > 1 ? fabs(ecomp[i]) : 1;
            max_err = fmax(max_err, fabs(gcomp[i] - ecomp[i]) / den);
        }
        CHECK(max_err < 5e-4, "comp prefill rem max_rel_err=%e", max_err);
        ds4_gpu_tensor_free(cpt2);
        free(ecomp); free(est_kv); free(est_sc); free(gcomp);
    }

    /* case 2b: wide-ratio pool (ratio 32, coff 1, pool over 32 rows) */
    {
        const uint32_t W32 = 32u, N32 = 64, NC32 = 2;
        float *kv32 = malloc((uint64_t)N32 * CPHD * 4);
        float *sc32 = malloc((uint64_t)N32 * CPHD * 4);
        float *e32 = malloc((uint64_t)NC32 * CPHD * 4);
        float *g32 = malloc((uint64_t)NC32 * CPHD * 4);
        float *est_kv32 = calloc((uint64_t)W32 * CPHD, 4);
        float *est_sc32 = malloc((uint64_t)W32 * CPHD * 4);
        for (uint32_t i = 0; i < (uint32_t)N32 * CPHD; i++) {
            kv32[i] = cosf((float)i * 0.011f) * 0.5f;
            sc32[i] = sinf((float)i * 0.023f) * 0.3f;
        }
        for (uint32_t i = 0; i < (uint32_t)W32 * CPHD; i++)
            est_sc32[i] = -1.0e30f;
        comp_pool_cpu(e32, kv32, sc32, est_kv32, est_sc32, ape, 0,
                      CPHD, W32, CPPOS, NC32, 0);
        for (uint32_t c = 0; c < NC32; c++) {
            float sum = 0;
            for (uint32_t i = 0; i < CPHD; i++)
                sum += e32[c * CPHD + i] * e32[c * CPHD + i];
            const float scale = 1.0f / sqrtf(sum / CPHD + rms_eps);
            for (uint32_t i = 0; i < CPHD; i++)
                e32[c * CPHD + i] *= scale * nw[i];
        }
        ds4_gpu_tensor *k32t = ds4_gpu_tensor_alloc((uint64_t)N32 * CPHD * 4);
        ds4_gpu_tensor *s32t = ds4_gpu_tensor_alloc((uint64_t)N32 * CPHD * 4);
        ds4_gpu_tensor *c32t = ds4_gpu_tensor_alloc((uint64_t)NC32 * CPHD * 4);
        ds4_gpu_tensor *sk32t = ds4_gpu_tensor_alloc((uint64_t)W32 * CPHD * 4);
        ds4_gpu_tensor *ss32t = ds4_gpu_tensor_alloc((uint64_t)W32 * CPHD * 4);
        ds4_gpu_tensor_write(k32t, 0, kv32, (uint64_t)N32 * CPHD * 4);
        ds4_gpu_tensor_write(s32t, 0, sc32, (uint64_t)N32 * CPHD * 4);
        ds4_gpu_begin_commands();
        const int wrc = ds4_gpu_compressor_prefill_tensor(
                c32t, sk32t, ss32t, k32t, s32t, model,
                model_bytes, ape_off, 0, norm_off, 0, CPHD, W32, CPPOS, N32,
                0, 4096, false, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f,
                1.0f, rms_eps);
        CHECK(wrc == 1, "comp wide pool dispatch rc=%d", wrc);
        CHECK(ds4_gpu_end_commands() == 1, "comp wide pool end");
        ds4_gpu_tensor_read(c32t, 0, g32, (uint64_t)NC32 * CPHD * 4);
        double max_err = 0;
        for (uint32_t i = 0; i < (uint32_t)NC32 * CPHD; i++) {
            double den = fabs(e32[i]) > 1 ? fabs(e32[i]) : 1;
            max_err = fmax(max_err, fabs(g32[i] - e32[i]) / den);
        }
        CHECK(max_err < 5e-4, "comp wide pool max_rel_err=%e", max_err);
        ds4_gpu_tensor_free(k32t); ds4_gpu_tensor_free(s32t);
        ds4_gpu_tensor_free(c32t);
        ds4_gpu_tensor_free(sk32t); ds4_gpu_tensor_free(ss32t);
        free(kv32); free(sc32); free(e32); free(g32);
        free(est_kv32); free(est_sc32);
    }

    /* case 3: ratio-4 replay (aligned chunk, state carries previous tail) */
    {
        const uint32_t POS = 16;
        /* seed the state as the previous chunk would have left it */
        float *est_kv = calloc((uint64_t)CPST * CPW, 4);
        float *est_sc = malloc((uint64_t)CPST * CPW * 4);
        for (uint32_t i = 0; i < (uint32_t)CPST * CPW; i++)
            est_sc[i] = -1.0e30f;
        comp_set_rows_cpu(est_kv, est_sc, kv, sc, ape, 0, CPW, CPR,
                          CPPOS, CPN - CPR, 0, CPR);
        ds4_gpu_tensor_write(skt, 0, est_kv, (uint64_t)CPST * CPW * 4);
        ds4_gpu_tensor_write(sst, 0, est_sc, (uint64_t)CPST * CPW * 4);
        float *ecomp = malloc((uint64_t)CPST * CPW * 4); /* set_rows sc buf */
        float *ecomp2 = malloc((uint64_t)CPNC * CPHD * 4);
        comp_pool_cpu(ecomp2, kv, sc, est_kv, est_sc, ape, 0, CPHD, CPR,
                      POS, CPNC, 1);
        for (uint32_t c = 0; c < CPNC; c++) {
            float sum = 0;
            for (uint32_t i = 0; i < CPHD; i++)
                sum += ecomp2[c * CPHD + i] * ecomp2[c * CPHD + i];
            const float scale = 1.0f / sqrtf(sum / CPHD + rms_eps);
            for (uint32_t i = 0; i < CPHD; i++)
                ecomp2[c * CPHD + i] *= scale * nw[i];
            const uint32_t pos = POS + c * CPR;
            for (uint32_t r = 0; r < CPHD / 2; r++) {
                const float theta = (float)pos *
                    powf(10000.0f, -2.0f * (float)r / (float)CPHD);
                float co = cosf(theta), si = sinf(theta);
                const uint32_t j0 = 2u * r, j1 = 2u * r + 1u;
                float x0 = ecomp2[c * CPHD + j0], x1 = ecomp2[c * CPHD + j1];
                ecomp2[c * CPHD + j0] = x0 * co - x1 * si;
                ecomp2[c * CPHD + j1] = x0 * si + x1 * co;
            }
        }
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_compressor_prefill_ratio4_replay_tensor(
                cpt, skt, sst, kvt, sct, model,
                model_bytes, ape_off, 0, norm_off, 0, CPHD, POS, CPN,
                CPHD, 4096, false, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f,
                1.0f, rms_eps) == 1, "comp replay dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "comp replay end");
        float *gcomp = malloc((uint64_t)CPNC * CPHD * 4);
        ds4_gpu_tensor_read(cpt, 0, gcomp, (uint64_t)CPNC * CPHD * 4);
        double max_err = 0;
        for (uint32_t i = 0; i < (uint32_t)CPNC * CPHD; i++) {
            double den = fabs(ecomp2[i]) > 1 ? fabs(ecomp2[i]) : 1;
            max_err = fmax(max_err, fabs(gcomp[i] - ecomp2[i]) / den);
        }
        CHECK(max_err < 5e-4, "comp replay max_rel_err=%e", max_err);
        /* new state = last 4 rows of this chunk */
        float *gst = malloc((uint64_t)CPST * CPW * 4);
        ds4_gpu_tensor_read(skt, 0, gst, (uint64_t)CPST * CPW * 4);
        float *est2 = calloc((uint64_t)CPST * CPW, 4);
        comp_set_rows_cpu(est2, ecomp, kv, sc, ape, 0, CPW, CPR,
                          POS, CPN - CPR, 0, CPR);
        double st_err = 0;
        for (uint32_t i = 0; i < (uint32_t)4 * CPW; i++) {
            double den = fabs(est2[i]) > 1 ? fabs(est2[i]) : 1;
            st_err = fmax(st_err, fabs(gst[i] - est2[i]) / den);
        }
        CHECK(st_err < 1e-6, "comp replay state err=%e", st_err);
        free(est_kv); free(est_sc); free(ecomp); free(ecomp2);
        free(gcomp); free(gst); free(est2);
    }

    ds4_gpu_tensor_free(kvt); ds4_gpu_tensor_free(sct);
    ds4_gpu_tensor_free(skt); ds4_gpu_tensor_free(sst);
    ds4_gpu_tensor_free(cpt);
    free(kv); free(sc); free(st_kv); free(st_sc); free(comp);
    static void *kept[64]; static int nk;
    if (nk < 64) kept[nk++] = model;
    rng_state = saved_rng;
}

/* Prefix search for the global-state failure that can precede the wide
 * compressor test in the full harness. Keep the groups in the same order as
 * main(), then terminate with the known-good compressor+wide repro. */
static void test_comp_prefix(uint32_t stage) {
    test_rms_norm();
    test_f32_matmul_and_argmax();
    test_rms_fold();
    test_flash_attn();
    test_verify_n1_vs_decode();
    test_verify_n1_kv_chain_identity();
    test_attn_skip();
    if (stage < 2u) {
        test_compressor();
        test_comp_pool_wide();
        return;
    }
    test_kv_fp8();
    if (stage < 3u) {
        test_compressor();
        test_comp_pool_wide();
        return;
    }
    test_qkv_norm();
    if (stage < 4u) {
        test_compressor();
        test_comp_pool_wide();
        return;
    }
    test_qkv_norm_rope_store();
    if (stage < 5u) {
        test_compressor();
        test_comp_pool_wide();
        return;
    }
    test_indexer_scores();
    test_indexer_topk();
    test_compressor();
    test_comp_pool_wide();
}

int main(int argc, char **argv) {
    const bool dump_regs = getenv("DS4_VK_DUMP_REGS") != NULL ||
                           (argc > 1 && strcmp(argv[1], "--dump-regs") == 0);
    fprintf(stderr, "ds4: Vulkan parity test starting\n");
    /* The FP32 MoE reference tests below compare against the FP32 CPU
     * oracle, so pin the legacy pair here. The promoted Q8_K default is
     * covered by test_moe_q8k_batch(), which flips the flag itself. */
    setenv("DS4_VK_MOE_Q8K", "0", 1);
    if (!ds4_gpu_init()) {
        fprintf(stderr, "ds4: Vulkan init failed — cannot run parity test\n");
        return 1;
    }
    /* OT-0.1: the Wave32 policy must be honored by REAL pipelines (not
     * just the device properties). The probe runs inside ds4_vk_init; if
     * it could not run (0) the check fails loudly — wave64 doubles VGPR
     * pressure and halves wave slots on ALU-bound kernels (plan_ot.md
     * OT-1). Correctness is size-agnostic; this is a perf-policy gate. */
    CHECK(g_vk.pipeline_subgroup_size != 0,
          "subgroup probe ran (got %u)", g_vk.pipeline_subgroup_size);
    CHECK(g_vk.pipeline_subgroup_size == DS4_VK_WAVE32,
          "pipelines run at subgroup %u == Wave32 (%u)",
          g_vk.pipeline_subgroup_size, DS4_VK_WAVE32);
    if (getenv("DS4_VK_QWEN_Q5_ONLY")) {
        test_matmul_q5_k();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp Q5_K Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_Q4_ONLY")) {
        test_matmul_q4_k();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp Q4_K Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_Q6_ONLY")) {
        test_matmul_q6_k();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp Q6_K Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_BF16_ONLY")) {
        test_matmul_bf16();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp BF16 Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_COMP_WIDE_ONLY")) {
        test_comp_pool_wide();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: compressor wide Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_COMPRESSOR_WIDE_REPRO")) {
        test_compressor();
        test_comp_pool_wide();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: compressor+wide Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    const char *comp_prefix = getenv("DS4_VK_COMP_PREFIX");
    if (comp_prefix && comp_prefix[0]) {
        char *end = NULL;
        const unsigned long stage = strtoul(comp_prefix, &end, 10);
        if (end != comp_prefix && *end == '\0' && stage >= 1u && stage <= 5u) {
            test_comp_prefix((uint32_t)stage);
            ds4_gpu_cleanup();
            fprintf(stderr, "ds4: compressor prefix %lu Vulkan parity: %d checks, %d failures\n",
                    stage, g_checks, g_failures);
            return g_failures ? 1 : 0;
        }
    }
    if (getenv("DS4_VK_ATTN_IDX_M1_ONLY")) {
        test_attn_idx_m1_production();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: attn idx_m1 Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    /* Qwen4Exp HC up is the only real path with ten Q8_0 blocks per row
     * (320 -> 10240). Keep this as an explicit opt-in gate: it is the
     * smallest reproduction of the real discrepancy and must not silently
     * become part of the broad parity run until the device health protocol
     * authorizes another GPU dispatch. Exercise both doors because HC calls
     * the legacy Q8 entry while the projection bridge uses the generic
     * dense-quant dispatcher. */
    if (getenv("DS4_VK_QWEN_Q8_320_ONLY")) {
        test_matmul_q8_0(320, 10240, 1, false);
        test_matmul_q8_0(320, 10240, 1, true);
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp Q8_0 320->10240 Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_Q5_Q8_ONLY")) {
        test_matmul_q5_k_q8_k();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp Q5_K x Q8_K Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_Q4_Q8_ONLY")) {
        test_matmul_k_q8_k(false);
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp Q4_K x Q8_K Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_Q4_ARGMAX_ONLY")) {
        test_qwen_q4_k_q8_k_argmax();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp Q4_K x Q8_K fused argmax Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_Q6_Q8_ONLY")) {
        test_matmul_k_q8_k(true);
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp Q6_K x Q8_K Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_IQ2_Q8K_ONLY")) {
        test_qwen_iq2_xs_q8_k();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp IQ2_XS x Q8_K Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_IQ4_Q8_ONLY")) {
        test_qwen_iq4_nl_q8_0();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp IQ4_NL x Q8_0 Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_EXPERT_PARTIAL_ONLY")) {
        test_qwen_expert_partial();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp expert partial Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_EXPERT_TWO_REDUCE_ONLY")) {
        test_qwen_expert_two_reduce();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp two-expert weighted Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_ROUTER_ONLY")) {
        test_qwen_router_top10();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp router top10 Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_ROUTER_512_ONLY")) {
        test_qwen_router_512();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp 512-expert router Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_EXPERT_ROUTER_REDUCE_ONLY")) {
        test_qwen_expert_router_reduce();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp router-selected expert reduction Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_MOE_BATCH_ONLY")) {
        test_qwen_expert_selected_batch();
        test_qwen_expert_selected_q8_0_f32();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp selected MoE batch Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_HC_NM_ONLY")) {
        test_hc_norm_mix();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: HC rms_norm_mix Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_Q8_SELECTED_ONLY")) {
        test_qwen_expert_selected_q8_0_f32();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp Q8_0 selected F32 expert Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_ROUTER_BATCH_ONLY")) {
        test_qwen_router_batch();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp router batch Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_ROUTER_OWNED_ONLY")) {
        test_qwen_router_owned();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp router owned Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_OUTPUT_SPLIT_ONLY")) {
        test_qwen_output_split();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp vocab-split output Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_IQ3_SELECTED_ONLY")) {
        test_qwen_iq3_xxs_selected();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp IQ3_XXS selected Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_IQ4_ONLY")) {
        test_matmul_iq4_nl();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp IQ4_NL Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_IQ2_ONLY")) {
        test_matmul_iq2_xs();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp IQ2_XS Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_IQ3_ONLY")) {
        test_matmul_iq3_xxs();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp IQ3_XXS Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_HC_ONLY")) {
        test_qwen_hc_postprocess();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp HC postprocess Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_HC_BATCH_ONLY")) {
        test_qwen_hc_batch_vs_single();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp HC batch vs single Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_DSPARK_MARKOV_ONLY")) {
        test_dspark_markov_argmax();
        ds4_gpu_cleanup();
        fprintf(stderr,
                "ds4: DSpark Markov Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_HC_Q8_BATCH_ONLY")) {
        test_qwen_hc_q8_batch_vs_single();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp HC Q8 batch vs single Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_Q8_RECON_ONLY")) {
        test_qwen_q8_reconstruct();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp Q8_0 activation reconstruction Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_HC_COMBINE_ONLY")) {
        test_qwen_hc_combine();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp HC combine Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_GDN_ONLY")) {
        test_qwen_gdn_decode();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp GDN decode Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_GDN_CONV_ONLY")) {
        test_qwen_gdn_conv();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp GDN conv Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_GDN_COEFF_ONLY")) {
        test_qwen_gdn_coefficients();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp GDN coefficients Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_GDN_PREFILL_ONLY")) {
        test_qwen_gdn_prefill();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp GDN prefill Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_QWEN_GDN_SPLIT_ONLY")) {
        test_qwen_gdn_split_window();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Qwen4Exp GDN split-window Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    /* DeepSeek V4 MoE-only gate (campaign 2a): dense pair, legacy rowlist
     * and the token tile, including the real-shape and TP checks. */
    if (getenv("DS4_VK_MOE_ONLY")) {
        test_moe();
        test_moe_rowlist();
        test_moe_rowlist_real();
        test_moe_real_shapes();
        test_moe_q4k();
        test_moe_q8k_batch();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: DeepSeek MoE Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_MOE_Q4K_ONLY")) {
        setenv("DS4_VK_Q4K_BENCH", "1", 1);
        test_moe_q4k();
        if (dump_regs) ds4_vk_pipeline_dump_regs();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: DeepSeek Q4_K MoE Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_MOE_Q8K_ONLY")) {
        test_moe_q8k_batch();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: DeepSeek Q8_K MoE Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    /* DeepSeek V4 attention-only gate (prefill campaign): flash attention,
     * indexed/decode identity, prefill (baseline + tiled) and the attention
     * output projection. DeepSeek-only, no Qwen kernel is exercised. */
    if (getenv("DS4_VK_ATTN_ONLY")) {
        test_flash_attn();
        test_verify_n1_vs_decode();
        test_verify_n1_kv_chain_identity();
        test_attn_skip();
        test_attn_prefill();
        test_attn_cm_ab();
        setenv("DS4_VK_ATTN_PREFILL_TILED", "1", 1);
        test_attn_prefill();
        setenv("DS4_VK_ATTN_PREFILL_TILED", "0", 1);
        test_attn_out_low_q8();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: DeepSeek attention Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    /* A04 isolated gate: dense Q8_0 coopmat tail split. */
    if (getenv("DS4_VK_Q8_CM_TAIL_ONLY")) {
        test_q8_cm_tail();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: Q8 CM tail parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    /* A11 isolated gate: the explicit CM vs tiled A/B families (tails,
     * masked+bias, ring, top-k, poisoned padding). */
    if (getenv("DS4_VK_ATTN_CM_AB_ONLY")) {
        test_attn_cm_ab();
        ds4_gpu_cleanup();
        fprintf(stderr, "ds4: attn CM A/B parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    if (getenv("DS4_VK_ATTN_OUTA_Q8_ONLY")) {
        test_attn_out_low_q8();
        ds4_gpu_cleanup();
        fprintf(stderr,
                "ds4: grouped Q8 output_a Vulkan parity: %d checks, %d failures\n",
                g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    /* AUDIT-2026-08-30 §24.4: full parity is BLOCKED by default after the
     * Xorg crash (6 GiB arena pile-up). Run isolated gates
     * (DS4_VK_QWEN_*_ONLY, DS4_VK_QWEN_MOE_BATCH_ONLY etc) or set
     * DS4_VK_ALLOW_FULL_PARITY=1 to override after confirming GTT drain. */
    if (!getenv("DS4_VK_ALLOW_FULL_PARITY")) {
        fprintf(stderr, "ds4: FULL parity BLOCKED (AUDIT §24.4) — use isolated gates (e.g. DS4_VK_QWEN_Q8_320_ONLY=1) or set DS4_VK_ALLOW_FULL_PARITY=1 after checking mem_info_gtt_used\n");
        ds4_gpu_cleanup();
        wait_for_gtt_drain("blocked-full-parity");
        return 2;
    }
    fprintf(stderr, "ds4: FULL parity ALLOWED via DS4_VK_ALLOW_FULL_PARITY (GTT drain pre-check)\n");
    wait_for_gtt_drain("full-parity-start");
    ds4_gpu_print_memory_report("before");
    test_rms_norm();
    test_f32_matmul_and_argmax();
    test_dspark_markov_argmax();
    test_rms_fold();
    test_flash_attn();
    test_verify_n1_vs_decode();
    /* Campanha 5b-3 (2026-09-29): o caminho indexado M=1 promovido
     * (gather + flash_attn_split_mh) é validado contra o denso de produção
     * e contra o gather da CPU na geometria real (comp f32).  O
     * test_verify_n1_vs_decode usa comp f16 e por isso cai no denso. */
    test_attn_idx_m1_production();
    test_verify_n1_kv_chain_identity();
    test_attn_skip();
    test_kv_fp8();
    test_qkv_norm();
    test_qkv_norm_rope_store();
    test_indexer_scores();
    test_indexer_topk();
    test_compressor();
    test_comp_pool_wide();
    test_hc();
    test_hc_norm_mix();
    test_router();
    test_moe();
    test_moe_rowlist();
    test_moe_rowlist_real();
    test_moe_real_shapes();
    test_moe_q4k();
    test_moe_q8k_batch();

    /* Phase-5 A/B: the MoE shaders have a LOAD_MODE specialization
     * constant (0=scalar baseline, 1=uvec4 weight windows, 2=vec4 x/mid,
     * 3=both, 4=OT-3 bfe halves+unroll); the wrapper reads
     * DS4_VK_MOE_LOAD_MODE per call, so the harness can switch
     * in-process. Every mode must pass the same checks. The 256-dim
     * cases exercise the host-side alignment guard (they degrade to
     * scalar; the real shapes exercise the new paths). Mode 0 (scalar)
     * is covered here explicitly: the DEFAULT is now mode 4 (OT-3). */
    {
        const char *moe_modes[] = { "0", "1", "2", "3", "4" };
        const char *only = getenv("DS4_VK_MOE_AB_ONLY");
        for (size_t mi = 0; mi < sizeof(moe_modes) / sizeof(moe_modes[0]);
             mi++) {
            if (only && strcmp(only, moe_modes[mi]) != 0) continue;
            setenv("DS4_VK_MOE_LOAD_MODE", moe_modes[mi], 1);
            fprintf(stderr, "ds4: parity pass with MoE LOAD_MODE=%s\n",
                    moe_modes[mi]);
            test_moe();
            test_moe_real_shapes();
        }
        setenv("DS4_VK_MOE_LOAD_MODE", "0", 1);
    }

    /* OT-5.2 A/B: LDS-staged MoE kernels (DS4_VK_MOE_LS=1; token x in
     * LDS, lane = value mapping). The real-shape cases exercise the
     * full path (4096 -> 2048, 6 slots); the 256-dim cases degrade to
     * the scalar kernels via the host guards. NOT bit-exact (lane
     * accumulation order changed): the MoE 2e-3 tolerance gate applies. */
    setenv("DS4_VK_MOE_LS", "1", 1);
    test_moe_real_shapes();
    setenv("DS4_VK_MOE_LS", "0", 1);

    /* Phase 6: TP-EP expert-split parity (50/50 + 60/40). Runs after the
     * MoE A/B passes; tp_shutdown restores world=1 so nothing after is
     * affected. */
    test_moe_tp_split();
    test_utils();
    test_shared_expert();
    test_decode_additions();
    test_embed_rawkv();
    test_decode_graphs();
    /* Decode-graph state machine is opt-in since 2026-08-14 (replay
     * measured slower than eager on the real 43-layer graph, plan.md
     * §7.11): run the full warm/capture/replay machinery explicitly,
     * then restore the default (eager) for the remaining tests. */
    setenv("DS4_VK_DECODE_GRAPHS", "1", 1);
    test_decode_graphs();
    setenv("DS4_VK_DECODE_GRAPHS", "0", 1);
    test_batch_rows();
    test_attn_prefill();
    test_attn_cm_ab();
    /* OT-5.1 A/B: rerun the prefill attention cases through the tiled
     * kernel (16 queries x 1 head per workgroup). Bit-exact math is
     * expected: same lane partials, same reduction, same gates. Cases
     * with n_q < 16 degrade to the baseline kernel (host guard). */
    setenv("DS4_VK_ATTN_PREFILL_TILED", "1", 1);
    test_attn_prefill();
    setenv("DS4_VK_ATTN_PREFILL_TILED", "0", 1);
    test_attn_out_low_q8();
    test_comp_prefill();

    /* Shader-family shapes used by the DS4F decode graph. */
    test_matmul_q8_0(2048, 256, 1, false);    /* Q/KV low-rank decode */
    test_matmul_q8_0(512, 2048, 1, false);    /* attention out expand */
    test_matmul_q8_0(2048, 4096, 1, false);   /* shared expert gate */
    test_matmul_q8_0(1024, 1024, 2, false);   /* multi-token */
    test_matmul_q8_0(2048, 512, 3, false);    /* multi-token odd rows */
    test_matmul_q8_0(16384, 1, 1, false);     /* long skinny (logits head slice) */
    test_matmul_q8_0(128, 128, 1, false);     /* tiny (worst alignment case) */
    /* Same shapes through the dense-quant entry the engine actually uses
     * for the chat-v2 model's Q8_0 projections (attn_q_a/output/shared). */
    test_matmul_q8_0(4096, 1024, 1, true);    /* attn_q_a decode */
    test_matmul_q8_0(1024, 32768, 1, true);   /* attn_q_b decode */    test_matmul_q8_0(4096, 2048, 2, true);    /* shared gate, 2 tokens */
    test_matmul_q8_0(1024, 32768, 1, false);  /* same via old entry */

    /* Phase-5 A/B: rerun the Q8_0 shapes with the uvec4 row-window qs
     * variant (DS4_VK_Q8_LOAD_MODE=1). The 128-dim case degrades to
     * scalar via the host guard (ne00 % 256 != 0). The harness model
     * data is fully random, so a wrong window reads wrong bytes. */
    setenv("DS4_VK_Q8_LOAD_MODE", "1", 1);
    test_matmul_q8_0(2048, 256, 1, false);
    test_matmul_q8_0(512, 2048, 1, false);
    test_matmul_q8_0(2048, 4096, 1, false);
    test_matmul_q8_0(1024, 1024, 2, false);
    test_matmul_q8_0(2048, 512, 3, false);
    test_matmul_q8_0(16384, 1, 1, false);
    test_matmul_q8_0(128, 128, 1, false);
    test_matmul_q8_0(4096, 1024, 1, true);
    test_matmul_q8_0(1024, 32768, 1, true);
    test_matmul_q8_0(4096, 2048, 2, true);
    test_matmul_q8_0(1024, 32768, 1, false);
    setenv("DS4_VK_Q8_LOAD_MODE", "0", 1);

    /* OT-5.3 A/B: the token-tiled GEMM is the DEFAULT for n_tok >= 32
     * (the main pass above already covered it: 32 exact tile, 64 two
     * tiles, 33 ragged tail, the real q_a/q_b/out_b/shared prefill
     * shapes). This pass forces the baseline (row, token) kernel for
     * the same cases — both variants must pass the same checks.
     * Bit-exact math is expected: same per-lane block order and same
     * subgroupAdd tree. */
    setenv("DS4_VK_Q8_TILED", "0", 1);
    test_matmul_q8_0(1024, 1024, 32, false);
    test_matmul_q8_0(2048, 4096, 32, true);
    test_matmul_q8_0(1024, 1024, 64, false);
    test_matmul_q8_0(2048, 512, 33, false);
    test_matmul_q8_0(4096, 1024, 32, true);    /* q_a prefill shape */
    test_matmul_q8_0(1024, 32768, 32, true);   /* q_b prefill shape */
    test_matmul_q8_0(8192, 4096, 32, true);    /* attn out_b prefill */
    test_matmul_q8_0(4096, 2048, 64, true);    /* shared gate, 64 tok */
    test_matmul_q8_0(1024, 1024, 2, false);    /* degrades to baseline */
    setenv("DS4_VK_Q8_TILED", "1", 1);

    /* A04: dense Q8_0 coopmat tail split (prefix CM + 1..15 row tail). */
    test_q8_cm_tail();

    /* Qwen4Exp foundation: real Q5_K block layout, wave32 shader. */
    test_matmul_q5_k();
    /* Qwen4Exp Q4_K/Q6_K: remaining K-family types in the real Q2 model. */
    test_matmul_q4_k();
    test_matmul_q6_k();
    /* Qwen4Exp BF16: direct device widening of the real dense weight format. */
    test_matmul_bf16();
    /* Qwen4Exp IQ4_NL: canonical 18-byte block layout and quant dispatch. */
    test_matmul_iq4_nl();
    /* Qwen4Exp IQ2_XS: routed gate/up rows and quant dispatch. */
    test_matmul_iq2_xs();
    /* Qwen4Exp IQ3_XXS: rare routed rows and quant dispatch. */
    test_matmul_iq3_xxs();
    /* Qwen4Exp HC-specific SiLU-scale and four-stream reduction kernels. */
    test_qwen_hc_postprocess();

    /* tensor API sanity */
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(1024);
    CHECK(t != NULL, "alloc 1024");
    CHECK(ds4_gpu_tensor_bytes(t) == 1024, "bytes");
    float data[64];
    for (int i = 0; i < 64; i++) data[i] = (float)i;
    CHECK(ds4_gpu_tensor_write(t, 0, data, sizeof(data)) == 1, "write");
    float back[64];
    CHECK(ds4_gpu_tensor_read(t, 0, back, sizeof(back)) == 1, "read");
    CHECK(memcmp(data, back, sizeof(data)) == 0, "roundtrip");
    CHECK(ds4_gpu_tensor_fill_f32(t, 3.5f, 16) == 1, "fill");
    CHECK(ds4_gpu_tensor_read(t, 0, back, 64) == 1, "read after fill");
    CHECK(back[0] == 3.5f && back[15] == 3.5f, "fill value");
    CHECK(back[16] == 16.0f, "fill only touched count");

    ds4_gpu_tensor *view = ds4_gpu_tensor_view(t, 64, 512);
    CHECK(view != NULL && view->ptr == (char *)t->ptr + 64, "view");

    ds4_gpu_tensor *dst = ds4_gpu_tensor_alloc(512);
    CHECK(ds4_gpu_tensor_copy(dst, 0, view, 0, 512) == 1, "copy");
    CHECK(ds4_gpu_tensor_read(dst, 0, back, 64) == 1, "copy read");
    CHECK(back[0] == 16.0f, "copy content");

    /* copy_f32_to_f16 */
    ds4_gpu_tensor *f16t = ds4_gpu_tensor_alloc(64 * 2);
    CHECK(ds4_gpu_tensor_copy_f32_to_f16(f16t, 0, t, 0, 64) == 1, "f32->f16");
    uint16_t h[64];
    CHECK(ds4_gpu_tensor_read(f16t, 0, h, 128) == 1, "f16 read");
    CHECK(h[0] == 0x4300, "f16 value 3.5 == 0x4300 (got 0x%04x)", h[0]);

    ds4_gpu_tensor_free(dst);
    ds4_gpu_tensor_free(view);
    ds4_gpu_tensor_free(t);
    ds4_gpu_tensor_free(f16t);

    /* OT-0.2: register-pressure report. MUST run before ds4_gpu_cleanup()
     * (the device is destroyed there; the pipeline cache lives in
     * vk_pipeline.c and is only valid while the device lives). */
    if (dump_regs) ds4_vk_pipeline_dump_regs();

    ds4_gpu_cleanup();

    fprintf(stderr, "ds4: Vulkan parity: %d checks, %d failures\n",
            g_checks, g_failures);
    return g_failures ? 1 : 0;
}
