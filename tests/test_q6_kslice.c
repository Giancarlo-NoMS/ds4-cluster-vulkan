/* Q6_K kslice correction gate (TP-EP GDN ssm_out split).
 *
 * Sibling of tests/test_q5_kslice.c for the Q6_K x Q8_K production
 * operator.  The island:
 *   - computes a full-K CPU reference (double) for the Q6_K x Q8_K dot;
 *   - checks every output element, NaN/Inf and return codes;
 *   - verifies the full-window kslice is bit-identical to the full
 *     operator in both the single-token and the batched row layouts;
 *   - sums two half-K partials and several block-boundary window
 *     partitions against the full projection (fp reassociation only);
 *   - exercises an odd out_dim, a cancellation activation pattern and a
 *     multi-token batch (GDN prefill chunk shape).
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

static uint32_t s_rng = 54321;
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

/* Full-row CPU reference in double plus the sum of absolute per-value
 * products used as the reassociation error scale.  Mirrors the scalar
 * vk_matvec_q6_k_q8_k_kslice.comp index decode. */
static void q6_q8k_row_ref(const uint8_t *w, uint64_t row, uint64_t blocks,
                           const uint8_t *q8, uint64_t off_blocks,
                           uint64_t nblocks, double *ref, double *absum) {
    double sum = 0.0, abs_sum = 0.0;
    for (uint64_t b = 0; b < nblocks; b++) {
        const uint8_t *blk = w + (row * blocks + off_blocks + b) * 210u;
        const uint8_t *q8b = q8 + (off_blocks + b) * 292u;
        const uint8_t *ql = blk;
        const uint8_t *qh = blk + 128;
        const int8_t *sc = (const int8_t *)(blk + 192);
        const float dw = f16_to_f32((uint16_t)(blk[208] | (blk[209] << 8)));
        float xd;
        memcpy(&xd, q8b, sizeof(float));
        const int8_t *xq = (const int8_t *)(q8b + 4);
        const float d = dw * xd;
        for (uint32_t index = 0; index < 256u; index++) {
            const uint32_t half = index / 128u;
            const uint32_t within = index & 127u;
            const uint32_t quarter = within / 32u;
            const uint32_t pos = within & 31u;
            const uint32_t ql_base = half * 64u + (quarter & 1u) * 32u;
            const uint32_t ql_byte = ql[ql_base + pos];
            const uint32_t low = quarter < 2u ? ql_byte & 15u : ql_byte >> 4u;
            const uint32_t high =
                ((uint32_t)qh[half * 32u + pos] >> (quarter * 2u)) & 3u;
            const int q = (int)(low | (high << 4u)) - 32;
            const double term = (double)d * ((double)sc[index / 16u] * q) *
                                (double)xq[index];
            sum += term;
            abs_sum += fabs(term);
        }
    }
    *ref = sum;
    *absum = abs_sum;
}

static double bounded_err(double got, double want, double scale) {
    const double tol = 5.0e-5 * scale + 1.0e-5 * fabs(want) + 1.0e-6;
    return fabs(got - want) / tol;
}

static int all_finite(const float *v, uint64_t n) {
    for (uint64_t i = 0; i < n; i++)
        if (!isfinite(v[i])) return 0;
    return 1;
}

static void fill_q6_weights(uint8_t *w, uint64_t rows, uint64_t blocks) {
    for (uint64_t i = 0; i < rows * blocks * 210u; i++)
        w[i] = (uint8_t)rng_next();
    for (uint64_t b = 0; b < rows * blocks; b++) {
        const uint16_t d = f32_to_f16(0.05f * (1.0f + (float)(b % 5)));
        w[b * 210u + 208u] = (uint8_t)(d & 0xff);
        w[b * 210u + 209u] = (uint8_t)(d >> 8);
        /* Keep the int8 scales small so the synthetic dot is
         * well-conditioned; real model scales are small too. */
        for (uint32_t s = 0; s < 16u; s++)
            w[b * 210u + 192u + s] = (uint8_t)((int)(rng_next() % 7u) - 3);
    }
}

/* One geometry: full vs kslice over the full K window, two half windows,
 * two block-boundary partitions and the multi-token layout. */
static int run_geometry(uint64_t in, uint64_t out, uint64_t n_tok,
                        uint32_t pattern, int production) {
    if (!production) {
        /* Force the scalar kslice/reference pair; the production default is
         * the promoted rows4 direct-activation bsum path. */
        setenv("DS4_QWEN_VULKAN_Q6_ROWS4", "0", 1);
        setenv("DS4_QWEN_EXPERIMENTAL_Q6_PACKED_ACTIVATION_LDS", "0", 1);
        setenv("DS4_QWEN_EXPERIMENTAL_Q6_PACKED_WEIGHT_WORDS", "0", 1);
        setenv("DS4_QWEN_Q6_DIRECT_ACT", "0", 1);
    }
    const uint64_t blocks = in / 256u;
    const uint64_t rowb = blocks * 210u;
    const uint64_t wb = out * rowb;
    const uint64_t xb = n_tok * in * sizeof(float);
    const uint64_t q8b = n_tok * blocks * 292u;
    const uint64_t ob = n_tok * out * sizeof(float);
    void *model = NULL;
    if (posix_memalign(&model, 4096, wb) != 0 || !model) return -1;
    fill_q6_weights(model, out, blocks);
    float *x = malloc(xb);
    if (!x) { free(model); return -1; }
    for (uint64_t i = 0; i < n_tok * in; i++) {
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
    CHECK(xt && q8t && of && ow && oa && ob_t,
          "tensor allocation failed in=%llu out=%llu n_tok=%llu",
          (unsigned long long)in, (unsigned long long)out,
          (unsigned long long)n_tok);
    if (!xt || !q8t || !of || !ow || !oa || !ob_t) {
        free(x); free(model);
        return -1;
    }
    CHECK(ds4_gpu_tensor_write(xt, 0, x, xb) != 0, "x write failed");

    const uint32_t half_blocks = (uint32_t)(blocks / 2u);
    const uint32_t half_k = half_blocks * 256u;
    CHECK(ds4_gpu_begin_commands() != 0, "begin failed");
    int okq = ds4_gpu_qwen_quantize_q8_k_tensor(q8t, xt, in, n_tok);
    int okf = okq ? ds4_gpu_matmul_q6_k_q8_k_tensor(
                        of, model, wb, 0, in, out, q8t, n_tok) : 0;
    int okwd = okq ? ds4_gpu_matmul_q6_k_q8_k_kslice_tensor(
                         ow, model, wb, 0, in, 0, in, out, q8t, n_tok) : 0;
    int okqa = okq ? ds4_gpu_matmul_q6_k_q8_k_kslice_tensor(
                         oa, model, wb, 0, in, 0, half_k, out, q8t,
                         n_tok) : 0;
    int okqw = okq ? ds4_gpu_matmul_q6_k_q8_k_kslice_tensor(
                         ob_t, model, wb, 0, in, half_k, half_k, out, q8t,
                         n_tok) : 0;
    const int end_ok = ds4_gpu_end_commands();
    CHECK(okq && okf && okwd && okqa && okqw, "dispatch returned 0");
    CHECK(end_ok, "end failed");

    float *hqf = malloc(ob), *hqd = malloc(ob), *hqa = malloc(ob);
    float *hqw = malloc(ob);
    uint8_t *hq8 = malloc(q8b);
    CHECK(hqf && hqd && hqa && hqw && hq8, "host readback allocation failed");
    if (hqf && hqd && hqa && hqw && hq8) {
        CHECK(ds4_gpu_tensor_read(of, 0, hqf, ob) != 0, "read full");
        CHECK(ds4_gpu_tensor_read(ow, 0, hqd, ob) != 0, "read window");
        CHECK(ds4_gpu_tensor_read(oa, 0, hqa, ob) != 0, "read half A");
        CHECK(ds4_gpu_tensor_read(ob_t, 0, hqw, ob) != 0, "read half B");
        CHECK(ds4_gpu_tensor_read(q8t, 0, hq8, q8b) != 0, "read Q8_K act");
        CHECK(all_finite(hqf, n_tok * out) && all_finite(hqd, n_tok * out) &&
              all_finite(hqa, n_tok * out) && all_finite(hqw, n_tok * out),
              "NaN/Inf in GPU output");

        double q8_worst = 0.0, q8_sum_worst = 0.0, q8_exact = 0.0;
        double *absum_all = calloc(n_tok * out, sizeof(double));
        CHECK(absum_all != NULL, "absum table alloc");
        for (uint64_t t = 0; t < n_tok; t++) {
            for (uint64_t r = 0; r < out; r++) {
                double ref = 0.0, absum = 0.0;
                q6_q8k_row_ref(model, r, blocks, hq8 + t * blocks * 292u,
                               0, blocks, &ref, &absum);
                const uint64_t e = t * out + r;
                if (absum_all) absum_all[e] = absum;
                double err = bounded_err(hqf[e], ref, absum);
                if (err > q8_worst) q8_worst = err;
                q8_exact = fmax(q8_exact, fabs((double)hqd[e] - hqf[e]));
                if (in >= 2u * 256u) {
                    /* Reassociation bound uses the sum of absolute per-term
                     * products (the true error scale), not the partial
                     * magnitudes: the partials cancel and would inflate the
                     * relative error of a near-tie. */
                    err = bounded_err((double)hqa[e] + hqw[e], hqf[e],
                                      absum);
                    if (err > q8_sum_worst) q8_sum_worst = err;
                }
            }
        }
        CHECK(q8_worst <= 1.0, "CPU bounded err x%.3g", q8_worst);
        CHECK(q8_exact == 0.0,
              "full-window vs full diff %.3g", q8_exact);
        CHECK(q8_sum_worst <= 1.0, "half-sum bounded err x%.3g",
              q8_sum_worst);

        /* Block-boundary window partition against the full output, with
         * the CPU term magnitude as the reassociation scale. */
        const uint64_t edges[] = {0u, 256u, 1024u, 3072u, in};
        float *hacc = calloc(n_tok * out, sizeof(float));
        CHECK(hacc && absum_all, "window accumulator alloc");
        if (hacc && absum_all) {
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
                CHECK(ds4_gpu_matmul_q6_k_q8_k_kslice_tensor(
                          wt, model, wb, 0, in, off, cnt, out, q8t,
                          n_tok) != 0,
                      "window off=%llu cnt=%llu",
                      (unsigned long long)off, (unsigned long long)cnt);
                CHECK(ds4_gpu_end_commands(), "window end");
                float *hwt = malloc(ob);
                if (hwt && ds4_gpu_tensor_read(wt, 0, hwt, ob)) {
                    for (uint64_t e = 0; e < n_tok * out; e++)
                        hacc[e] += hwt[e];
                } else {
                    CHECK(0, "window readback off=%llu",
                          (unsigned long long)off);
                }
                free(hwt);
                ds4_gpu_tensor_free(wt);
            }
            double wrel = 0.0;
            for (uint64_t e = 0; e < n_tok * out; e++) {
                const double err =
                    bounded_err(hacc[e], hqf[e], absum_all[e]);
                if (err > wrel) wrel = err;
            }
            CHECK(wrel <= 1.0, "window partition bounded err x%.3g", wrel);
            free(hacc);
        }
        free(absum_all);
    }
    free(hqf); free(hqd); free(hqa); free(hqw); free(hq8);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(q8t);
    ds4_gpu_tensor_free(of); ds4_gpu_tensor_free(ow);
    ds4_gpu_tensor_free(oa); ds4_gpu_tensor_free(ob_t);
    free(x); free(model);
    return 0;
}

static double q6_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
}

int main(void) {
    /* Each geometry runs in its own process: the Vulkan model arena must be
     * mapped once per process. */
    const struct { uint64_t in, out, n_tok; uint32_t pattern; int production; } geoms[] = {
        { 6144u, 2560u, 1u, 0u, 0 },
        { 6144u, 2560u, 1u, 1u, 0 },
        { 1024u,  130u, 1u, 0u, 0 },
        { 1024u,  130u, 1u, 1u, 0 },
        { 6144u, 2560u, 1u, 0u, 1 },
        { 6144u, 2560u, 1u, 1u, 1 },
        { 6144u, 2560u, 5u, 0u, 1 },
        { 1024u,  130u, 3u, 1u, 1 },
        { 1024u,  130u, 17u, 1u, 1 },
        { 6144u, 2560u, 64u, 0u, 1 },
    };
    for (size_t g = 0; g < sizeof(geoms) / sizeof(geoms[0]); g++) {
        printf("geometry in=%llu out=%llu n_tok=%llu pattern=%u production=%d\n",
               (unsigned long long)geoms[g].in,
               (unsigned long long)geoms[g].out,
               (unsigned long long)geoms[g].n_tok, geoms[g].pattern,
               geoms[g].production);
        fflush(stdout);
        const pid_t pid = fork();
        if (pid == 0) {
            s_rng = 54321u + (uint32_t)g;
            (void)run_geometry(geoms[g].in, geoms[g].out, geoms[g].n_tok,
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

    printf("checks_failed=%d\n", g_failures);
    if (g_failures) {
        printf("RESULT=FAIL\n");
        return 1;
    }
    printf("RESULT=PASS\n");

    /* Optional throughput island: full production Q6_K x Q8_K vs the kslice
     * window over half of K. */
    if (getenv("TEST_Q6_BENCH")) {
        const pid_t pid = fork();
        if (pid == 0) {
            const uint64_t bin = 6144u, bout = 2560u;
            const uint64_t blocks = bin / 256u, rowb = blocks * 210u;
            const uint64_t wb = bout * rowb;
            void *model = NULL;
            if (posix_memalign(&model, 4096, wb) != 0) _exit(1);
            fill_q6_weights(model, bout, blocks);
            float *x = malloc(bin * sizeof(float));
            for (uint64_t i = 0; i < bin; i++)
                x[i] = (float)(int)(i % 17u) * 0.03f;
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
            double t0 = q6_now_ms();
            ds4_gpu_begin_commands();
            for (int it = 0; it < iters; it++)
                ds4_gpu_matmul_q6_k_q8_k_tensor(of, model, wb, 0, bin,
                                                bout, q8, 1);
            ds4_gpu_end_commands();
            const double full_ms = (q6_now_ms() - t0) / iters;
            t0 = q6_now_ms();
            ds4_gpu_begin_commands();
            for (int it = 0; it < iters; it++)
                ds4_gpu_matmul_q6_k_q8_k_kslice_tensor(
                    ow, model, wb, 0, bin, 0, bin / 2, bout, q8, 1);
            ds4_gpu_end_commands();
            const double half_ms = (q6_now_ms() - t0) / iters;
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
