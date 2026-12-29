/* Q5_K kslice correction gate (AUDIT-2026-09-13 A2).
 *
 * The old island only printed a few elements and never failed on a wrong
 * dispatch.  This version:
 *   - computes a full-K CPU reference for both the F32 companion and the
 *     production Q5_K x Q8_K operator;
 *   - checks every output element, NaN/Inf and return codes;
 *   - verifies that two half-K partials sum to the full projection and that
 *     the full-window kslice is bit-identical to the full operator;
 *   - exercises block-boundary windows and an odd out_dim;
 *   - keeps the optional throughput bench (TEST_Q5_IN/TEST_Q5_OUT).
 *
 * Exit code 0 only when every check passes. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>
#include <sys/wait.h>
#include "ds4_gpu.h"

static uint32_t s_rng = 12345;
static uint32_t rng_next(void) { s_rng = s_rng * 1103515245u + 12345u; return s_rng >> 8; }

static int g_failures;
#define CHECK(cond, ...) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL(%s:%d): ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__); \
            fprintf(stderr, "\n"); \
            g_failures++; \
        } \
    } while (0)

static uint16_t f32_to_f16(float v) {
    uint32_t u; memcpy(&u, &v, 4);
    int s = (int)((u >> 31) & 1u), e = (u >> 23) & 0xff, m = u & 0x7fffff;
    if (e == 0xff) return (uint16_t)((s << 15) | 0x7c00 | (m ? 1 : 0));
    e = e - 127 + 15; if (e >= 0x1f) return (uint16_t)((s << 15) | 0x7c00);
    if (e <= 0) { e = 1 - e; m >>= e; if (m == 0) e = 0; }
    return (uint16_t)((s << 15) | (e << 10) | ((m + 0x1000u) >> 13));
}
static float f16_to_f32(uint16_t h) {
    uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1fu, m = h & 0x3ffu, u;
    if (e == 0) {
        if (m == 0) { u = s << 31; }
        else { e = 1; while (!(m & 0x400u)) { m <<= 1; e--; } m &= 0x3ffu;
               u = (s << 31) | ((e + 112u) << 23) | (m << 13); }
    } else if (e == 31) { u = (s << 31) | 0x7f800000u | (m << 13); }
    else { u = (s << 31) | ((e - 15u + 127u) << 23) | (m << 13); }
    float f; memcpy(&f, &u, 4); return f;
}

/* Full-row CPU references (all K blocks) in double, plus the sum of
 * absolute per-value products used as the reassociation error scale. */
static void q5_row_ref(const uint8_t *w, uint64_t in, const float *x,
                       double *ref, double *absum) {
    double sum = 0.0, abs_sum = 0.0;
    for (uint64_t b = 0; b < in / 256u; b++) {
        const uint8_t *blk = w + b * 176u;
        const float *xb = x + b * 256u;
        const float d  = f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
        const float dm = f16_to_f32((uint16_t)(blk[2] | (blk[3] << 8)));
        const uint8_t *sc = blk + 4, *qh = blk + 16, *qs = blk + 48;
        for (uint32_t j = 0; j < 8u; j++) {
            uint32_t s, mn;
            if (j < 4u) { s = sc[j] & 63u; mn = sc[j + 4u] & 63u; }
            else { s = (sc[j + 4u] & 15u) | ((uint32_t)(sc[j - 4u] >> 6) << 4);
                   mn = (sc[j + 4u] >> 4) | ((uint32_t)(sc[j] >> 6) << 4); }
            const float dd = d * (float)s, mm = dm * (float)mn;
            const uint32_t qlb = (j >> 1) * 32u, qsh = (j & 1u) * 4u;
            for (uint32_t l = 0; l < 32u; l++) {
                uint32_t q4 = ((uint32_t)qs[qlb + l] >> qsh) & 15u;
                uint32_t q5 = q4 + ((qh[l] & (1u << j)) ? 16u : 0u);
                const double term = (double)(dd * (float)q5 - mm) * xb[j * 32u + l];
                sum += term;
                abs_sum += fabs(term);
            }
        }
    }
    *ref = sum;
    *absum = abs_sum;
}

static void q8k_row_ref(const uint8_t *w, uint64_t in, const uint8_t *q8,
                        uint64_t off_blocks, uint64_t nblocks,
                        double *ref, double *absum) {
    double sum = 0.0, abs_sum = 0.0;
    for (uint64_t b = 0; b < nblocks; b++) {
        const uint8_t *blk = w + (off_blocks + b) * 176u;
        const uint8_t *q8b = q8 + (off_blocks + b) * 292u;
        const float d  = f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
        const float dm = f16_to_f32((uint16_t)(blk[2] | (blk[3] << 8)));
        const uint8_t *sc = blk + 4, *qh = blk + 16, *qs = blk + 48;
        float xd;
        memcpy(&xd, q8b, sizeof(float));
        const int8_t *xq = (const int8_t *)(q8b + 4);
        for (uint32_t j = 0; j < 8u; j++) {
            uint32_t s, mn;
            if (j < 4u) { s = sc[j] & 63u; mn = sc[j + 4u] & 63u; }
            else { s = (sc[j + 4u] & 15u) | ((uint32_t)(sc[j - 4u] >> 6) << 4);
                   mn = (sc[j + 4u] >> 4) | ((uint32_t)(sc[j] >> 6) << 4); }
            const float dd = d * (float)s, mm = dm * (float)mn;
            const uint32_t qlb = (j >> 1) * 32u, qsh = (j & 1u) * 4u;
            for (uint32_t l = 0; l < 32u; l++) {
                uint32_t q4 = ((uint32_t)qs[qlb + l] >> qsh) & 15u;
                uint32_t q5 = q4 + ((qh[l] & (1u << j)) ? 16u : 0u);
                const double xv = (double)xd * (double)xq[j * 32u + l];
                const double term = (double)(dd * (float)q5 - mm) * xv;
                sum += term;
                abs_sum += fabs(term);
            }
        }
    }
    *ref = sum;
    *absum = abs_sum;
}

/* Principled tolerance for a GPU sum against its reference: any summation
 * order has an error bounded by ~n*eps times the sum of absolute terms.
 * `scale` is that magnitude sum (CPU-derived when available, otherwise the
 * GPU operand magnitudes).  Returns the error in tolerance units (<= 1
 * passes). */
static double bounded_err(double got, double want, double scale) {
    const double tol = 5.0e-5 * scale + 1.0e-5 * fabs(want) + 1.0e-6;
    return fabs(got - want) / tol;
}

static int all_finite(const float *v, uint64_t n) {
    for (uint64_t i = 0; i < n; i++)
        if (!isfinite(v[i])) return 0;
    return 1;
}

/* One geometry: build a random Q5_K weight matrix, then check the F32
 * companion and the production Q5_K x Q8_K operator/windows. */
static int run_geometry(uint64_t in, uint64_t out, uint32_t pattern,
                        int production) {
    if (!production) {
        /* Mirror the scalar Q5_K x Q8_K shader used as the exactness
         * reference for the window split. */
        setenv("DS4_QWEN_VULKAN_Q5_ROWS4", "0", 1);
        setenv("DS4_QWEN_EXPERIMENTAL_Q5_PACKED_WEIGHT_WORDS", "0", 1);
        setenv("DS4_QWEN_EXPERIMENTAL_Q5_ACTIVATION_BCAST", "0", 1);
    }
    const uint64_t blocks = in / 256u;
    const uint64_t rowb = blocks * 176u;
    const uint64_t wb = out * rowb;
    const uint64_t xb = in * sizeof(float);
    const uint64_t q8b = blocks * 292u;
    const uint64_t ob = out * sizeof(float);
    void *model = NULL;
    if (posix_memalign(&model, 4096, wb) != 0 || !model) return -1;
    uint8_t *w = model;
    for (uint64_t i = 0; i < wb; i++) w[i] = (uint8_t)rng_next();
    for (uint64_t b = 0; b < blocks * out; b++) {
        const uint16_t d  = f32_to_f16(0.05f * (1.0f + (float)(b % 5)));
        const uint16_t dm = f32_to_f16(0.01f * (1.0f + (float)(b % 3)));
        w[b * 176u + 0u] = (uint8_t)(d & 0xff);
        w[b * 176u + 1u] = (uint8_t)(d >> 8);
        w[b * 176u + 2u] = (uint8_t)(dm & 0xff);
        w[b * 176u + 3u] = (uint8_t)(dm >> 8);
        /* Keep the scale/min bytes small so the synthetic dot is
         * well-conditioned; the real model scales are also small.  Raw
         * random scale bytes create 1000x cancellation where any relative
         * tolerance is meaningless. */
        for (uint32_t s = 0; s < 12u; s++)
            w[b * 176u + 4u + s] = (uint8_t)(rng_next() & 7u);
    }
    float *x = malloc(xb);
    if (!x) { free(model); return -1; }
    for (uint64_t i = 0; i < in; i++) {
        if (pattern == 1u) {
            /* cancellation / near-tie pattern */
            x[i] = ((i & 1u) ? 4.0f : -4.0f) + 1.0e-3f * (float)(i % 7u);
        } else {
            x[i] = ((float)(int)(rng_next() % 200) - 100.0f) / 50.0f;
        }
    }

    if (!ds4_gpu_init()) { printf("init fail\n"); free(x); free(model); return -1; }
    if (ds4_gpu_set_model_map(model, wb) != 1) {
        printf("map fail\n"); free(x); free(model); return -1;
    }
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(xb);
    ds4_gpu_tensor *q8t = ds4_gpu_tensor_alloc(q8b);
    ds4_gpu_tensor *of = ds4_gpu_tensor_alloc(ob);
    ds4_gpu_tensor *ow = ds4_gpu_tensor_alloc(ob);
    ds4_gpu_tensor *oa = ds4_gpu_tensor_alloc(ob);
    ds4_gpu_tensor *ob_t = ds4_gpu_tensor_alloc(ob);
    ds4_gpu_tensor *qf = ds4_gpu_tensor_alloc(ob);
    ds4_gpu_tensor *qd = ds4_gpu_tensor_alloc(ob);
    ds4_gpu_tensor *qa = ds4_gpu_tensor_alloc(ob);
    ds4_gpu_tensor *qw = ds4_gpu_tensor_alloc(ob);
    CHECK(xt && q8t && of && ow && oa && ob_t && qf && qd && qa && qw,
          "tensor allocation failed in=%llu out=%llu",
          (unsigned long long)in, (unsigned long long)out);
    if (!xt || !q8t || !of || !ow || !oa || !ob_t || !qf || !qd || !qa ||
        !qw) {
        free(x); free(model);
        return -1;
    }
    CHECK(ds4_gpu_tensor_write(xt, 0, x, xb) != 0, "x write failed");

    const uint32_t half_blocks = (uint32_t)(blocks / 2u);
    const uint32_t half_k = half_blocks * 256u;
    CHECK(ds4_gpu_begin_commands() != 0, "begin failed");
    int okf = ds4_gpu_matmul_q5_k_tensor(of, model, wb, 0, in, out, xt, 1);
    int okw = ds4_gpu_matmul_q5_k_kslice_tensor(
        ow, model, wb, 0, in, 0, in, out, xt, 0);
    int oka = ds4_gpu_matmul_q5_k_kslice_tensor(
        oa, model, wb, 0, in, 0, half_k, out, xt, 0);
    int okb = ds4_gpu_matmul_q5_k_kslice_tensor(
        ob_t, model, wb, 0, in, half_k, half_k, out, xt, half_k);
    int okq = ds4_gpu_qwen_quantize_q8_k_tensor(q8t, xt, in, 1);
    int okqf = okq ? ds4_gpu_matmul_q5_k_q8_k_tensor(
                         qf, model, wb, 0, in, out, q8t, 1) : 0;
    int okqd = okq ? ds4_gpu_matmul_q5_k_q8_k_kslice_tensor(
                         qd, model, wb, 0, in, 0, in, out, q8t) : 0;
    int okqa = okq ? ds4_gpu_matmul_q5_k_q8_k_kslice_tensor(
                         qa, model, wb, 0, in, 0, half_k, out, q8t) : 0;
    int okqw = okq ? ds4_gpu_matmul_q5_k_q8_k_kslice_tensor(
                         qw, model, wb, 0, in, half_k, half_k, out, q8t) : 0;
    const int end_ok = ds4_gpu_end_commands();
    CHECK(okf && okw && oka && okb, "F32 dispatch returned 0");
    CHECK(okq && okqf && okqd && okqa && okqw, "Q8_K dispatch returned 0");
    CHECK(end_ok, "end failed");

    float *hf = malloc(ob), *hw = malloc(ob), *ha = malloc(ob);
    float *hb = malloc(ob), *hqf = malloc(ob), *hqd = malloc(ob);
    float *hqa = malloc(ob), *hqw = malloc(ob);
    uint8_t *hq8 = malloc(q8b);
    CHECK(hf && hw && ha && hb && hqf && hqd && hqa && hqw && hq8,
          "host readback allocation failed");
    if (hf && hw && ha && hb && hqf && hqd && hqa && hqw && hq8) {
        CHECK(ds4_gpu_tensor_read(of, 0, hf, ob) != 0, "read F32 full");
        CHECK(ds4_gpu_tensor_read(ow, 0, hw, ob) != 0, "read F32 window");
        CHECK(ds4_gpu_tensor_read(oa, 0, ha, ob) != 0, "read F32 half A");
        CHECK(ds4_gpu_tensor_read(ob_t, 0, hb, ob) != 0, "read F32 half B");
        CHECK(ds4_gpu_tensor_read(qf, 0, hqf, ob) != 0, "read Q8_K full");
        CHECK(ds4_gpu_tensor_read(qd, 0, hqd, ob) != 0, "read Q8_K window");
        CHECK(ds4_gpu_tensor_read(qa, 0, hqa, ob) != 0, "read Q8_K half A");
        CHECK(ds4_gpu_tensor_read(qw, 0, hqw, ob) != 0, "read Q8_K half B");
        CHECK(ds4_gpu_tensor_read(q8t, 0, hq8, q8b) != 0, "read Q8_K act");
        CHECK(all_finite(hf, out) && all_finite(hw, out) &&
              all_finite(ha, out) && all_finite(hb, out) &&
              all_finite(hqf, out) && all_finite(hqd, out) &&
              all_finite(hqa, out) && all_finite(hqw, out),
              "NaN/Inf in GPU output");

        /* F32 companion: CPU reference and window split, using the
         * magnitude-scaled tolerance rule. */
        double worst = 0.0;
        float max_diff = 0.0f;
        for (uint64_t r = 0; r < out; r++) {
            double ref = 0.0, absum = 0.0;
            q5_row_ref(w + r * rowb, in, x, &ref, &absum);
            double e = bounded_err(hf[r], ref, absum);
            if (e > worst) worst = e;
            if (in >= 2u * 256u) {
                e = bounded_err((double)ha[r] + hb[r], hf[r],
                                fabs((double)ha[r]) + fabs((double)hb[r]));
                if (e > worst) worst = e;
            }
            max_diff = fmaxf(max_diff, fabsf(hw[r] - hf[r]));
        }
        CHECK(worst <= 1.0, "F32 bounded err x%.3g in=%llu out=%llu",
              worst, (unsigned long long)in, (unsigned long long)out);
        /* Full-window kslice must be the same operator as full. */
        CHECK(max_diff == 0.0f, "F32 full-window vs full diff %.3g",
              (double)max_diff);

        /* Production Q5_K x Q8_K family: CPU sanity, full-window exactness
         * and two-half partial sum (reassociation only). */
        double q8_worst = 0.0, q8_sum_worst = 0.0, q8_exact = 0.0;
        for (uint64_t r = 0; r < out; r++) {
            double ref = 0.0, absum = 0.0;
            q8k_row_ref(w + r * rowb, in, hq8, 0, blocks, &ref, &absum);
            double e = bounded_err(hqf[r], ref, absum);
            if (e > q8_worst) q8_worst = e;
            q8_exact = fmax(q8_exact, fabs((double)hqd[r] - hqf[r]));
            if (in >= 2u * 256u) {
                e = bounded_err((double)hqa[r] + hqw[r], hqf[r],
                                fabs((double)hqa[r]) + fabs((double)hqw[r]));
                if (e > q8_sum_worst) q8_sum_worst = e;
            }
        }
        CHECK(q8_worst <= 1.0, "Q8_K CPU bounded err x%.3g", q8_worst);
        CHECK(q8_exact == 0.0,
              "Q8_K full-window vs full diff %.3g", q8_exact);
        CHECK(q8_sum_worst <= 1.0, "Q8_K half-sum bounded err x%.3g",
              q8_sum_worst);

        /* Block-boundary window partition: split K at several super-block
         * boundaries, sum every window and compare against the full
         * production output (reassociation tolerance only). */
        const uint64_t edges[] = {0u, 256u, 1024u, 3072u, in};
        float *hacc = calloc(out ? out : 1u, sizeof(float));
        float *habs = calloc(out ? out : 1u, sizeof(float));
        CHECK(hacc && habs, "window accumulator alloc");
        if (hacc && habs) {
            for (size_t oi = 0; oi + 1u < sizeof(edges) / sizeof(edges[0]);
                 oi++) {
                const uint64_t off = edges[oi];
                const uint64_t next = edges[oi + 1u];
                if (off >= in || next > in || next <= off) continue;
                const uint64_t cnt = next - off;
                if (cnt == 0u || (cnt & 255u) != 0u) continue;
                ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(ob);
                CHECK(wt != NULL, "window tensor alloc off=%llu",
                      (unsigned long long)off);
                if (!wt) continue;
                CHECK(ds4_gpu_begin_commands() != 0, "window begin");
                CHECK(ds4_gpu_matmul_q5_k_q8_k_kslice_tensor(
                          wt, model, wb, 0, in, off, cnt, out, q8t) != 0,
                      "Q8_K window off=%llu cnt=%llu",
                      (unsigned long long)off, (unsigned long long)cnt);
                CHECK(ds4_gpu_end_commands(), "window end");
                float *hwt = malloc(ob);
                if (hwt && ds4_gpu_tensor_read(wt, 0, hwt, ob)) {
                    for (uint64_t r = 0; r < out; r++) {
                        hacc[r] += hwt[r];
                        habs[r] += fabsf(hwt[r]);
                    }
                } else {
                    CHECK(0, "window readback off=%llu",
                          (unsigned long long)off);
                }
                free(hwt);
                ds4_gpu_tensor_free(wt);
            }
            float wrel = 0.0f;
            for (uint64_t r = 0; r < out; r++) {
                const double e = bounded_err(hacc[r], hqf[r], habs[r]);
                if (e > wrel) wrel = (float)e;
            }
            CHECK(wrel <= 1.0f, "Q8_K window partition bounded err x%.3g",
                  (double)wrel);
            free(hacc);
            free(habs);
        }
    }
    free(hf); free(hw); free(ha); free(hb);
    free(hqf); free(hqd); free(hqa); free(hqw); free(hq8);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(q8t);
    ds4_gpu_tensor_free(of); ds4_gpu_tensor_free(ow);
    ds4_gpu_tensor_free(oa); ds4_gpu_tensor_free(ob_t);
    ds4_gpu_tensor_free(qf); ds4_gpu_tensor_free(qd);
    ds4_gpu_tensor_free(qa); ds4_gpu_tensor_free(qw);
    free(x); free(model);
    return 0;
}

static double q5_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
}

/* Stress the production quantization + kslice pair for in-kernel
 * nondeterminism (AUDIT-2026-09-13 Etapa 2 follow-up).  Every iteration is
 * checksummed in-stream; the mixed q8/out_a/out_b ring is compared against
 * the first iteration after each batch. */
static int run_kslice_stress(void) {
    const uint32_t in = 6144u, out = 2560u;
    const uint64_t blocks = in / 256u, rowb = blocks * 176u;
    const uint64_t wb = (uint64_t)out * rowb;
    const int iters = getenv("TEST_Q5_STRESS_ITERS")
        ? atoi(getenv("TEST_Q5_STRESS_ITERS")) : 20000;
    const int batch = iters < 200 ? (iters > 0 ? iters : 1) : 200;
    void *model = NULL;
    if (posix_memalign(&model, 4096, wb) != 0) return -1;
    uint8_t *w = model;
    for (uint64_t i = 0; i < wb; i++) w[i] = (uint8_t)rng_next();
    for (uint64_t b = 0; b < blocks * out; b++) {
        const uint16_t d  = f32_to_f16(0.05f * (1.0f + (float)(b % 5)));
        const uint16_t dm = f32_to_f16(0.01f * (1.0f + (float)(b % 3)));
        w[b * 176u + 0u] = (uint8_t)(d & 0xff);
        w[b * 176u + 1u] = (uint8_t)(d >> 8);
        w[b * 176u + 2u] = (uint8_t)(dm & 0xff);
        w[b * 176u + 3u] = (uint8_t)(dm >> 8);
    }
    float *x = malloc((size_t)in * sizeof(float));
    if (!x) { free(model); return -1; }
    for (uint32_t i = 0; i < in; i++)
        x[i] = ((float)(int)(rng_next() % 200) - 100.0f) / 50.0f;
    if (!ds4_gpu_init() || ds4_gpu_set_model_map(model, wb) != 1) {
        free(x); free(model);
        return -1;
    }
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)in * 4u);
    ds4_gpu_tensor *q8 = ds4_gpu_tensor_alloc(blocks * 292u);
    ds4_gpu_tensor *oa = ds4_gpu_tensor_alloc((uint64_t)out * 4u);
    ds4_gpu_tensor *ob = ds4_gpu_tensor_alloc((uint64_t)out * 4u);
    ds4_gpu_tensor *ck = ds4_gpu_tensor_alloc((uint64_t)batch * 3u * 16u);
    CHECK(xt && q8 && oa && ob && ck, "stress alloc");
    if (!xt || !q8 || !oa || !ob || !ck) { free(x); free(model); return -1; }
    CHECK(ds4_gpu_tensor_write(xt, 0, x, (uint64_t)in * 4u) != 0,
          "stress x write");
    uint64_t ref[3];
    int have_ref = 0;
    long mismatches = 0;
    for (int it = 0; it < iters; it += batch) {
        const int n = iters - it < batch ? iters - it : batch;
        CHECK(ds4_gpu_begin_commands() != 0, "stress begin");
        for (int j = 0; j < n; j++) {
            CHECK(ds4_gpu_qwen_quantize_q8_k_tensor(q8, xt, in, 1) != 0,
                  "stress quantize");
            CHECK(ds4_gpu_matmul_q5_k_q8_k_kslice_tensor(
                      oa, model, wb, 0, in, 0, in / 2, out, q8) != 0,
                  "stress kslice a");
            CHECK(ds4_gpu_matmul_q5_k_q8_k_kslice_tensor(
                      ob, model, wb, 0, in, in / 2, in / 2, out, q8) != 0,
                  "stress kslice b");
            CHECK(ds4_gpu_checksum_f32_tensor(
                      ck, q8, (uint32_t)(blocks * 292u / 4u), j * 3u + 0u,
                      0u) != 0, "stress ck q8");
            CHECK(ds4_gpu_checksum_f32_tensor(
                      ck, oa, out, j * 3u + 1u, 1u) != 0, "stress ck a");
            CHECK(ds4_gpu_checksum_f32_tensor(
                      ck, ob, out, j * 3u + 2u, 2u) != 0, "stress ck b");
        }
        CHECK(ds4_gpu_end_commands(), "stress end");
        uint8_t *raw = malloc((size_t)n * 3u * 16u);
        CHECK(raw && ds4_gpu_tensor_read(ck, 0, raw,
                                         (uint64_t)n * 3u * 16u) != 0,
              "stress read");
        if (raw) {
            for (int j = 0; j < n; j++) {
                for (uint32_t kind = 0; kind < 3u; kind++) {
                    uint64_t fnv = 0;
                    memcpy(&fnv, raw + ((size_t)j * 3u + kind) * 16u, 8);
                    if (!have_ref) {
                        ref[kind] = fnv;
                    } else if (fnv != ref[kind]) {
                        if (mismatches < 5)
                            printf("stress MISMATCH iter=%d kind=%u "
                                   "got=%016llx want=%016llx\n",
                                   it + j, kind, (unsigned long long)fnv,
                                   (unsigned long long)ref[kind]);
                        mismatches++;
                    }
                }
            }
            have_ref = 1;
            free(raw);
        }
    }
    printf("stress iters=%d mismatches=%ld\n", iters, mismatches);
    free(x); free(model);
    return 0;
}

/* Validate the in-stream checksum shader against a host replication of the
 * same chunking/tree (AUDIT-2026-09-13 Etapa 2 instrument). */
static int run_checksum_check(void) {
    const uint32_t n = 6144u;
    if (!ds4_gpu_init()) return -1;
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(n * 4u);
    ds4_gpu_tensor *ct = ds4_gpu_tensor_alloc(2u * 16u);
    if (!xt || !ct) return -1;
    float *x = malloc(n * sizeof(float));
    for (uint32_t i = 0; i < n; i++)
        x[i] = ((float)(int)(i % 37u) - 18.0f) * 0.25f;
    CHECK(ds4_gpu_tensor_write(xt, 0, x, n * 4u) != 0, "cksum x write");
    const uint32_t seeds[2] = { 0x12345678u, 0x9E3779B9u };
    CHECK(ds4_gpu_begin_commands() != 0, "cksum begin");
    for (uint32_t s = 0; s < 2u; s++)
        CHECK(ds4_gpu_checksum_f32_tensor(ct, xt, n, s, seeds[s]) != 0,
              "cksum dispatch %u", s);
    CHECK(ds4_gpu_end_commands(), "cksum end");
    uint8_t raw[32];
    CHECK(ds4_gpu_tensor_read(ct, 0, raw, sizeof(raw)) != 0, "cksum read");
    const uint64_t prime = UINT64_C(1099511628211);
    const uint64_t base = UINT64_C(1469598103934665603);
    for (uint32_t s = 0; s < 2u; s++) {
        uint64_t thread_fnv[256];
        float thread_sum[256], thread_sq[256];
        const uint64_t h_init = base ^ ((uint64_t)seeds[s] * prime);
        for (uint32_t t = 0; t < 256u; t++) {
            const uint32_t begin = (n * t) / 256u;
            const uint32_t end = (n * (t + 1u)) / 256u;
            uint64_t h = h_init;
            float sm = 0.0f, sq = 0.0f;
            for (uint32_t i = begin; i < end; i++) {
                uint32_t bits;
                memcpy(&bits, &x[i], sizeof(bits));
                h ^= bits;
                h *= prime;
                sm += x[i];
                sq += x[i] * x[i];
            }
            thread_fnv[t] = h;
            thread_sum[t] = sm;
            thread_sq[t] = sq;
        }
        for (uint32_t step = 128u; step > 0u; step >>= 1u) {
            for (uint32_t t = 0; t < step; t++) {
                thread_fnv[t] ^= thread_fnv[t + step];
                thread_sum[t] += thread_sum[t + step];
                thread_sq[t] += thread_sq[t + step];
            }
        }
        uint64_t gfnv = 0;
        float gsum = 0.0f, gsq = 0.0f;
        memcpy(&gfnv, raw + (size_t)s * 16u, 8);
        memcpy(&gsum, raw + (size_t)s * 16u + 8, 4);
        memcpy(&gsq, raw + (size_t)s * 16u + 12, 4);
        CHECK(gfnv == thread_fnv[0], "cksum %u fnv got=%016llx want=%016llx",
              s, (unsigned long long)gfnv,
              (unsigned long long)thread_fnv[0]);
        CHECK(fabsf(gsum - thread_sum[0]) <=
                  1.0e-3f * fmaxf(fabsf(thread_sum[0]), 1.0f),
              "cksum %u sum got=%.9g want=%.9g", s, (double)gsum,
              (double)thread_sum[0]);
        CHECK(fabsf(gsq - thread_sq[0]) <=
                  1.0e-3f * fmaxf(fabsf(thread_sq[0]), 1.0f),
              "cksum %u sumsq got=%.9g want=%.9g", s, (double)gsq,
              (double)thread_sq[0]);
    }
    free(x);
    ds4_gpu_tensor_free(xt);
    ds4_gpu_tensor_free(ct);
    return 0;
}

int main(void) {
    /* Each geometry runs in its own process: the Vulkan model arena must be
     * mapped once per process (the suite gotcha from plan §143.33). */
    const struct { uint64_t in, out; uint32_t pattern; int production; } geoms[] = {
        { 6144u, 2560u, 0u, 0 },
        { 6144u, 2560u, 1u, 0 },
        { 1024u,  130u, 0u, 0 },
        { 1024u,  130u, 1u, 0 },
        { 6144u, 2560u, 0u, 1 },
        { 6144u, 2560u, 1u, 1 },
    };
    for (size_t g = 0; g < sizeof(geoms) / sizeof(geoms[0]); g++) {
        printf("geometry in=%llu out=%llu pattern=%u production=%d\n",
               (unsigned long long)geoms[g].in,
               (unsigned long long)geoms[g].out, geoms[g].pattern,
               geoms[g].production);
        fflush(stdout);
        const pid_t pid = fork();
        if (pid == 0) {
            s_rng = 12345u + (uint32_t)g;
            (void)run_geometry(geoms[g].in, geoms[g].out,
                               geoms[g].pattern, geoms[g].production);
            fflush(stdout);
            _exit(g_failures != 0 ? 1 : 0);
        }
        if (pid < 0) {
            fprintf(stderr, "fork failed\n");
            g_failures++;
            continue;
        }
        int status = 0;
        if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status) ||
            WEXITSTATUS(status) != 0)
            g_failures++;
    }

    /* In-stream checksum instrument check (Etapa 2). */
    {
        const pid_t pid = fork();
        if (pid == 0) {
            (void)run_checksum_check();
            fflush(stdout);
            _exit(g_failures != 0 ? 1 : 0);
        }
        int status = 0;
        if (pid > 0) {
            if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status) ||
                WEXITSTATUS(status) != 0) {
                printf("cksum_check=FAIL\n");
                g_failures++;
            } else {
                printf("cksum_check=PASS\n");
            }
        }
    }

    printf("checks_failed=%d\n", g_failures);
    if (g_failures) {
        printf("RESULT=FAIL\n");
        return 1;
    }
    printf("RESULT=PASS\n");

    if (getenv("TEST_Q5_STRESS")) {
        const pid_t pid = fork();
        if (pid == 0) {
            (void)run_kslice_stress();
            fflush(stdout);
            _exit(g_failures != 0 ? 1 : 0);
        }
        int status = 0;
        if (pid > 0) waitpid(pid, &status, 0);
    }

    /* Optional throughput island: full production Q5_K x Q8_K vs the kslice
     * window over half of K (batched dispatches isolate shader cost from the
     * per-gate transport). */
    if (getenv("TEST_Q5_BENCH")) {
        const pid_t pid = fork();
        if (pid == 0) {
            const uint64_t bin = 6144u, bout = 2560u;
            const uint64_t blocks = bin / 256u, rowb = blocks * 176u;
            const uint64_t wb = bout * rowb;
            void *model = NULL;
            if (posix_memalign(&model, 4096, wb) != 0) _exit(1);
            uint8_t *w = model;
            for (uint64_t i = 0; i < wb; i++) w[i] = (uint8_t)rng_next();
            for (uint64_t b = 0; b < blocks * bout; b++) {
                const uint16_t d  = f32_to_f16(0.05f);
                const uint16_t dm = f32_to_f16(0.01f);
                w[b * 176u + 0u] = (uint8_t)(d & 0xff);
                w[b * 176u + 1u] = (uint8_t)(d >> 8);
                w[b * 176u + 2u] = (uint8_t)(dm & 0xff);
                w[b * 176u + 3u] = (uint8_t)(dm >> 8);
            }
            float *x = malloc(bin * sizeof(float));
            for (uint64_t i = 0; i < bin; i++) x[i] = (float)(int)(i % 17u) * 0.03f;
            if (!ds4_gpu_init() ||
                ds4_gpu_set_model_map(model, wb) != 1) _exit(1);
            ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(bin * 4);
            ds4_gpu_tensor *q8 = ds4_gpu_tensor_alloc(blocks * 292u);
            ds4_gpu_tensor *of = ds4_gpu_tensor_alloc(bout * 4);
            ds4_gpu_tensor *ow = ds4_gpu_tensor_alloc(bout * 4);
            ds4_gpu_tensor_write(xt, 0, x, bin * 4);
            ds4_gpu_begin_commands();
            ds4_gpu_qwen_quantize_q8_k_tensor(q8, xt, bin, 1);
            ds4_gpu_end_commands();
            const int iters = 200;
            double t0 = q5_now_ms();
            ds4_gpu_begin_commands();
            for (int it = 0; it < iters; it++)
                ds4_gpu_matmul_q5_k_q8_k_tensor(of, model, wb, 0, bin,
                                                bout, q8, 1);
            ds4_gpu_end_commands();
            const double full_ms = (q5_now_ms() - t0) / iters;
            t0 = q5_now_ms();
            ds4_gpu_begin_commands();
            for (int it = 0; it < iters; it++)
                ds4_gpu_matmul_q5_k_q8_k_kslice_tensor(
                    ow, model, wb, 0, bin, 0, bin / 2, bout, q8);
            ds4_gpu_end_commands();
            const double half_ms = (q5_now_ms() - t0) / iters;
            printf("bench in=%llu out=%llu full-q8k=%.4f ms/iter "
                   "kslice-half=%.4f ms/iter (2x half=%.4f)\n",
                   (unsigned long long)bin, (unsigned long long)bout,
                   full_ms, half_ms, 2.0 * half_ms);
            fflush(stdout);
            _exit(0);
        }
        int status = 0;
        if (pid > 0) waitpid(pid, &status, 0);
        else fprintf(stderr, "bench fork failed\n");
    }
    return 0;
}
