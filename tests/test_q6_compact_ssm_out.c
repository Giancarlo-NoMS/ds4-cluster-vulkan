/* E4c.1 truth island: Qwen GDN compact-local ssm_out.
 *
 * Question: was E4c killed by dense-GDN partitioning itself, or by the
 * current half-K Q6_K kslice execution representation?
 *
 * Exact production contract:
 *   ssm_out weight Q6_K, K=6144 (=24 blocks of 256), N=2560, M=1,
 *   36 GDN layers.  Rank 0 owns K [0,3072) = blocks 0..11, rank 1 owns
 *   K [3072,6144) = blocks 12..23 (contiguous 24/24 value-head ownership).
 *
 * Three exact-shape paths measured in one process/session with warmups:
 *   A FULL     production rows4 Q6_K x Q8_K, K=6144
 *   B KSLICE   current E4c operator over the original K=6144 storage,
 *              local K window 3072
 *   C COMPACT  physically compact local Q6_K K=3072 (exact block copy),
 *              local Q8_K K=3072, production-equivalent rows4 dispatch
 *
 * Byte proofs:
 *   - compact rank blocks == original rank block bytes (memcmp);
 *   - quantize(full 6144)[rank 12 blocks] == quantize(local 3072) via the
 *     actual GPU Q8_K quantizer (readback compare).
 *
 * Numerics: partial0+partial1 vs FULL, kslice partials vs FULL, plus a
 * CPU double reference over the same Q6_K/Q8_K bytes.
 *
 * Exit code 0 only when every correctness check passes and the timing
 * report was produced; the performance verdict is reported as data.
 */
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>
#include <sys/wait.h>
#include "ds4_gpu.h"

#define K_FULL     6144u
#define K_LOCAL    3072u
#define N_OUT      2560u
#define BLK_Q6     210u
#define BLK_Q8K    292u
#define FULL_BLOCKS (K_FULL / 256u)   /* 24 */
#define LOC_BLOCKS  (K_LOCAL / 256u)  /* 12 */
#define ROW_FULL    (FULL_BLOCKS * BLK_Q6) /* 5040 */
#define ROW_LOCAL   (LOC_BLOCKS * BLK_Q6)  /* 2520 */
#define LAYERS      36u
#define WARMUPS     6u
#define SAMPLES     41u

static uint32_t s_rng = 0x6b8b4567u;
static uint32_t rng_next(void) {
    s_rng = s_rng * 1103515245u + 12345u;
    return s_rng >> 8;
}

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

/* Q6_K dequant of one 256-value block, arithmetic mirror of the production
 * shader's bit extraction (ql/qh 6-bit packing + per-16 scale). */
static void q6_block_dequant(const uint8_t *blk, double *w) {
    const uint8_t *ql = blk;
    const uint8_t *qh = blk + 128;
    const int8_t *sc = (const int8_t *)(blk + 192);
    uint16_t dbits; memcpy(&dbits, blk + 208, 2);
    const double d = (double)f16_to_f32(dbits);
    for (unsigned i = 0; i < 256u; i++) {
        const unsigned hb = i / 128u, within = i % 128u;
        const unsigned quarter = within / 32u, pos = within % 32u;
        const unsigned ql_base = hb * 64u + (quarter & 1u) * 32u;
        const unsigned ql_byte = ql[ql_base + pos];
        const unsigned low = quarter < 2u ? (ql_byte & 15u) : (ql_byte >> 4u);
        const unsigned high =
            ((unsigned)qh[hb * 32u + pos] >> (quarter * 2u)) & 3u;
        const int q = (int)(low | (high << 4u)) - 32;
        w[i] = d * (double)sc[i / 16u] * (double)q;
    }
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int cmp_double(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

typedef int (*path_fn)(void);

struct path_case {
    const char *name;
    path_fn fn;
    double samples[SAMPLES];
    double p50, p95, pmin, per_dispatch;
};
static struct path_case g_cases[8];
static unsigned g_ncases;

/* Interleaved sampling: every round visits every path once, so thermal or
 * clock drift affects all candidates equally (REFERENCE bench rule). */
static int time_all_interleaved(void) {
    for (unsigned w = 0; w < WARMUPS; w++)
        for (unsigned c = 0; c < g_ncases; c++)
            if (!g_cases[c].fn()) return 0;
    for (unsigned s = 0; s < SAMPLES; s++)
        for (unsigned c = 0; c < g_ncases; c++) {
            const double t0 = now_ms();
            if (!g_cases[c].fn()) return 0;
            g_cases[c].samples[s] = now_ms() - t0;
        }
    for (unsigned c = 0; c < g_ncases; c++) {
        double sorted[SAMPLES];
        memcpy(sorted, g_cases[c].samples, sizeof(sorted));
        qsort(sorted, SAMPLES, sizeof(sorted[0]), cmp_double);
        g_cases[c].p50 = sorted[SAMPLES / 2];
        g_cases[c].p95 = sorted[(unsigned)(0.95 * (double)SAMPLES) - 1u];
        g_cases[c].pmin = sorted[0];
        g_cases[c].per_dispatch = g_cases[c].p50 / (double)LAYERS;
        printf("TIMING path=%-9s total_ms_p50=%9.4f p95=%9.4f min=%9.4f "
               "per36_ms=%9.4f per_dispatch_ms=%9.6f\n",
               g_cases[c].name, g_cases[c].p50, g_cases[c].p95,
               g_cases[c].pmin, g_cases[c].p50, g_cases[c].per_dispatch);
    }
    fflush(stdout);
    return 1;
}

/* ---- path state ---- */
static ds4_gpu_tensor *g_out = NULL;
static const void *g_map = NULL;
static uint64_t g_map_size = 0;
static ds4_gpu_tensor *g_xq_full = NULL;
static ds4_gpu_tensor *g_xq_loc0 = NULL;
static ds4_gpu_tensor *g_xq_loc1 = NULL;
static ds4_gpu_tensor *g_wc0 = NULL;
static ds4_gpu_tensor *g_wc1 = NULL;

static int run_full(void) {
    const int ok = ds4_gpu_begin_commands() != 0;
    if (!ok) return 0;
    for (unsigned l = 0; l < LAYERS; l++)
        if (!ds4_gpu_matmul_q6_k_q8_k_tensor(g_out, g_map, g_map_size, 0,
                                             K_FULL, N_OUT, g_xq_full, 1))
            return 0;
    return ds4_gpu_end_commands() != 0;
}
static int run_kslice(unsigned rank) {
    const int ok = ds4_gpu_begin_commands() != 0;
    if (!ok) return 0;
    for (unsigned l = 0; l < LAYERS; l++)
        if (!ds4_gpu_matmul_q6_k_q8_k_kslice_tensor(
                g_out, g_map, g_map_size, 0, K_FULL, rank * K_LOCAL, K_LOCAL,
                N_OUT, g_xq_full, 1))
            return 0;
    return ds4_gpu_end_commands() != 0;
}
static int run_compact(unsigned rank) {
    const int ok = ds4_gpu_begin_commands() != 0;
    if (!ok) return 0;
    for (unsigned l = 0; l < LAYERS; l++)
        if (!ds4_gpu_matmul_q6_k_q8_k_compact_tensor(
                g_out, rank ? g_wc1 : g_wc0, K_LOCAL, N_OUT,
                rank ? g_xq_loc1 : g_xq_loc0, 1))
            return 0;
    return ds4_gpu_end_commands() != 0;
}
static int run_kslice0(void) { return run_kslice(0u); }
static int run_kslice1(void) { return run_kslice(1u); }
static int run_compact0(void) { return run_compact(0u); }
static int run_compact1(void) { return run_compact(1u); }

/* One dispatch into a caller buffer, for numerics. */
static int once_full(float *out) {
    if (!ds4_gpu_begin_commands()) return 0;
    const int ok = ds4_gpu_matmul_q6_k_q8_k_tensor(
        g_out, g_map, g_map_size, 0, K_FULL, N_OUT, g_xq_full, 1) != 0;
    if (!ds4_gpu_end_commands() || !ok) return 0;
    return ds4_gpu_tensor_read(g_out, 0, out, N_OUT * sizeof(float)) != 0;
}
static int once_kslice(unsigned rank, float *out) {
    if (!ds4_gpu_begin_commands()) return 0;
    const int ok = ds4_gpu_matmul_q6_k_q8_k_kslice_tensor(
        g_out, g_map, g_map_size, 0, K_FULL, rank * K_LOCAL, K_LOCAL, N_OUT,
        g_xq_full, 1) != 0;
    if (!ds4_gpu_end_commands() || !ok) return 0;
    return ds4_gpu_tensor_read(g_out, 0, out, N_OUT * sizeof(float)) != 0;
}
static int once_compact(unsigned rank, float *out) {
    if (!ds4_gpu_begin_commands()) return 0;
    const int ok = ds4_gpu_matmul_q6_k_q8_k_compact_tensor(
        g_out, rank ? g_wc1 : g_wc0, K_LOCAL, N_OUT,
        rank ? g_xq_loc1 : g_xq_loc0, 1) != 0;
    if (!ds4_gpu_end_commands() || !ok) return 0;
    return ds4_gpu_tensor_read(g_out, 0, out, N_OUT * sizeof(float)) != 0;
}

int main(int argc, char **argv) {
    const int quick = argc > 1 && strcmp(argv[1], "--quick") == 0;
    const uint64_t weight_bytes = (uint64_t)N_OUT * ROW_FULL;
    uint8_t *model = malloc(weight_bytes);
    float xf[K_FULL];
    uint8_t *wc0 = malloc((size_t)N_OUT * ROW_LOCAL);
    uint8_t *wc1 = malloc((size_t)N_OUT * ROW_LOCAL);
    if (!model || !wc0 || !wc1) { fprintf(stderr, "oom\n"); return 1; }
    for (uint64_t i = 0; i < weight_bytes; i++) model[i] = (uint8_t)rng_next();
    /* valid f16 super-block scales so the synthetic weights are sane */
    for (uint64_t r = 0; r < N_OUT; r++) {
        for (unsigned b = 0; b < FULL_BLOCKS; b++) {
            uint8_t *blk = model + r * ROW_FULL + b * BLK_Q6;
            const uint16_t d = f32_to_f16(0.02f * (1.0f + (float)(b % 5u)));
            blk[208] = (uint8_t)(d & 0xff);
            blk[209] = (uint8_t)(d >> 8);
        }
    }
    for (unsigned i = 0; i < K_FULL; i++)
        xf[i] = ((float)(int)(rng_next() % 2000) - 1000.0f) / 250.0f;

    /* Compact rank rows: exact 210-byte block copy, no conversion. */
    for (uint64_t r = 0; r < N_OUT; r++) {
        memcpy(wc0 + r * ROW_LOCAL,
               model + r * ROW_FULL, ROW_LOCAL);
        memcpy(wc1 + r * ROW_LOCAL,
               model + r * ROW_FULL + ROW_LOCAL, ROW_LOCAL);
    }
    /* Byte proof (host side). */
    {
        uint64_t bad0 = 0, bad1 = 0;
        for (uint64_t r = 0; r < N_OUT; r++) {
            if (memcmp(wc0 + r * ROW_LOCAL, model + r * ROW_FULL,
                       ROW_LOCAL) != 0) bad0++;
            if (memcmp(wc1 + r * ROW_LOCAL,
                       model + r * ROW_FULL + ROW_LOCAL, ROW_LOCAL) != 0)
                bad1++;
        }
        CHECK(bad0 == 0 && bad1 == 0,
              "compact block copy mismatch rank0=%llu rank1=%llu",
              (unsigned long long)bad0, (unsigned long long)bad1);
        printf("PROOF compact_blocks_copy rank0_bad=%llu rank1_bad=%llu "
               "row_bytes_local=%u row_bytes_full=%u\n",
               (unsigned long long)bad0, (unsigned long long)bad1,
               ROW_LOCAL, ROW_FULL);
    }

    if (!ds4_gpu_init()) { fprintf(stderr, "gpu init failed\n"); return 1; }
    if (ds4_gpu_set_model_map(model, weight_bytes) != 1) {
        fprintf(stderr, "set_model_map failed\n"); return 1;
    }
    g_map = model; g_map_size = weight_bytes;
    g_out = ds4_gpu_tensor_alloc((uint64_t)N_OUT * sizeof(float));
    g_xq_full = ds4_gpu_tensor_alloc((uint64_t)FULL_BLOCKS * BLK_Q8K);
    g_xq_loc0 = ds4_gpu_tensor_alloc((uint64_t)LOC_BLOCKS * BLK_Q8K);
    g_xq_loc1 = ds4_gpu_tensor_alloc((uint64_t)LOC_BLOCKS * BLK_Q8K);
    g_wc0 = ds4_gpu_tensor_alloc((uint64_t)N_OUT * ROW_LOCAL);
    g_wc1 = ds4_gpu_tensor_alloc((uint64_t)N_OUT * ROW_LOCAL);
    ds4_gpu_tensor *xt_full = ds4_gpu_tensor_alloc(sizeof(xf));
    ds4_gpu_tensor *xt_loc = ds4_gpu_tensor_alloc(sizeof(float) * 2u * K_LOCAL);
    if (!g_out || !g_xq_full || !g_xq_loc0 || !g_xq_loc1 || !g_wc0 || !g_wc1 ||
        !xt_full || !xt_loc) { fprintf(stderr, "alloc failed\n"); return 1; }
    if (!ds4_gpu_tensor_write(xt_full, 0, xf, sizeof(xf)) ||
        !ds4_gpu_tensor_write(xt_loc, 0, xf, sizeof(float) * K_LOCAL) ||
        !ds4_gpu_tensor_write(xt_loc, sizeof(float) * K_LOCAL, xf + K_LOCAL,
                              sizeof(float) * K_LOCAL) ||
        !ds4_gpu_tensor_write(g_wc0, 0, wc0, (uint64_t)N_OUT * ROW_LOCAL) ||
        !ds4_gpu_tensor_write(g_wc1, 0, wc1, (uint64_t)N_OUT * ROW_LOCAL)) {
        fprintf(stderr, "tensor write failed\n"); return 1;
    }

    /* GPU quantizer: full vs local halves (byte equivalence). */
    {
        ds4_gpu_tensor *xl0 = ds4_gpu_tensor_view(xt_loc, 0,
                                                  sizeof(float) * K_LOCAL);
        ds4_gpu_tensor *xl1 = ds4_gpu_tensor_view(
            xt_loc, sizeof(float) * K_LOCAL, sizeof(float) * K_LOCAL);
        if (!xl0 || !xl1) { fprintf(stderr, "view failed\n"); return 1; }
        if (!ds4_gpu_begin_commands()) return 1;
        int ok = ds4_gpu_qwen_quantize_q8_k_tensor(
                     g_xq_full, xt_full, K_FULL, 1) != 0 &&
                 ds4_gpu_qwen_quantize_q8_k_tensor(
                     g_xq_loc0, xl0, K_LOCAL, 1) != 0 &&
                 ds4_gpu_qwen_quantize_q8_k_tensor(
                     g_xq_loc1, xl1, K_LOCAL, 1) != 0;
        ok = ds4_gpu_end_commands() != 0 && ok;
        CHECK(ok, "GPU Q8_K quantize dispatch failed");
        uint8_t qfull[FULL_BLOCKS * BLK_Q8K], ql0[LOC_BLOCKS * BLK_Q8K],
                ql1[LOC_BLOCKS * BLK_Q8K];
        ok = ds4_gpu_tensor_read(g_xq_full, 0, qfull, sizeof(qfull)) != 0 &&
             ds4_gpu_tensor_read(g_xq_loc0, 0, ql0, sizeof(ql0)) != 0 &&
             ds4_gpu_tensor_read(g_xq_loc1, 0, ql1, sizeof(ql1)) != 0;
        CHECK(ok, "Q8_K readback failed");
        const int eq0 = memcmp(ql0, qfull, sizeof(ql0)) == 0;
        const int eq1 = memcmp(ql1, qfull + LOC_BLOCKS * BLK_Q8K,
                               sizeof(ql1)) == 0;
        CHECK(eq0 && eq1,
              "Q8_K local/full block equivalence FAILED rank0=%d rank1=%d",
              eq0, eq1);
        printf("PROOF q8k_block_equivalence rank0=%d rank1=%d "
               "(blocks_local=%u bytes=%u)\n",
               eq0, eq1, LOC_BLOCKS, LOC_BLOCKS * BLK_Q8K);
    }

    /* Numerics: FULL vs compact partials vs kslice partials. */
    float *full = malloc(N_OUT * sizeof(float));
    float *p0 = malloc(N_OUT * sizeof(float));
    float *p1 = malloc(N_OUT * sizeof(float));
    float *k0 = malloc(N_OUT * sizeof(float));
    float *k1 = malloc(N_OUT * sizeof(float));
    if (!full || !p0 || !p1 || !k0 || !k1) { fprintf(stderr, "oom\n"); return 1; }
    int num_ok = once_full(full) && once_compact(0u, p0) &&
                 once_compact(1u, p1) && once_kslice(0u, k0) &&
                 once_kslice(1u, k1);
    CHECK(num_ok, "numeric dispatches failed");
    if (num_ok) {
        double max_abs = 0.0, max_rel = 0.0, sumsq = 0.0, refsq = 0.0;
        double kmax_abs = 0.0;
        unsigned nonfinite = 0;
        for (unsigned i = 0; i < N_OUT; i++) {
            const double c = (double)p0[i] + (double)p1[i];
            const double kk = (double)k0[i] + (double)k1[i];
            const double f = (double)full[i];
            if (!isfinite(c) || !isfinite(kk) || !isfinite(f)) {
                nonfinite++;
                continue;
            }
            const double d = fabs(c - f);
            const double kd = fabs(kk - f);
            if (d > max_abs) max_abs = d;
            if (kd > kmax_abs) kmax_abs = kd;
            const double rel = fabs(f) > 1e-6 ? d / fabs(f) : d;
            if (rel > max_rel) max_rel = rel;
            sumsq += (c - f) * (c - f);
            refsq += f * f;
        }
        const double rms = sqrt(sumsq / (double)N_OUT);
        const double rel_rms = sqrt(refsq) > 0.0
            ? sqrt(sumsq) / sqrt(refsq) : 0.0;
        CHECK(max_rel < 5e-4,
              "compact reconstruction rel error too large: max_rel=%.3e",
              max_rel);
        CHECK(kmax_abs > 0.0,
              "kslice partials unexpectedly identical to full (test bug?)");
        printf("NUM compact max_abs=%.3e max_rel=%.3e rms=%.3e rel_rms=%.3e "
               "nonfinite=%u\n", max_abs, max_rel, rms, rel_rms, nonfinite);
        printf("NUM kslice  max_abs=%.3e\n", kmax_abs);
    }
    /* CPU double anchor: 8 rows of the full operator vs the GPU FULL
     * output, over the same Q6_K bytes and the GPU-produced Q8_K. */
    if (num_ok) {
        uint8_t qfull[FULL_BLOCKS * BLK_Q8K];
        ds4_gpu_tensor_read(g_xq_full, 0, qfull, sizeof(qfull));
        double cpu_max_rel = 0.0;
        for (unsigned r = 0; r < 8u; r++) {
            double ref = 0.0;
            for (unsigned b = 0; b < FULL_BLOCKS; b++) {
                double w[256];
                q6_block_dequant(model + (uint64_t)r * ROW_FULL +
                                     (uint64_t)b * BLK_Q6, w);
                const uint8_t *xb = qfull + (uint64_t)b * BLK_Q8K;
                float xd; memcpy(&xd, xb, 4);
                const int8_t *qs = (const int8_t *)(xb + 4);
                for (unsigned i = 0; i < 256u; i++)
                    ref += w[i] * (double)qs[i] * (double)xd;
            }
            const double rel = fabs((double)full[r] - ref) /
                               (fabs(ref) > 1e-6 ? fabs(ref) : 1.0);
            if (rel > cpu_max_rel) cpu_max_rel = rel;
        }
        CHECK(cpu_max_rel < 5e-3, "GPU full vs CPU reference rel=%.3e",
              cpu_max_rel);
        printf("NUM cpu_ref max_rel=%.3e rows=8\n", cpu_max_rel);
    }

    /* Determinism: compact twice bit-identical. */
    {
        float *q0 = malloc(N_OUT * sizeof(float));
        float *q1 = malloc(N_OUT * sizeof(float));
        if (q0 && q1 && once_compact(0u, q0) && once_compact(0u, q1)) {
            const int same = memcmp(q0, q1, N_OUT * sizeof(float)) == 0;
            CHECK(same, "compact dispatch not deterministic");
            printf("PROOF compact_determinism bit_identical=%d\n", same);
        }
        free(q0); free(q1);
    }

    /* Phase 1 timing (three exact-shape paths, same session). */
    if (!quick) {
        g_ncases = 0;
        g_cases[g_ncases++] = (struct path_case){ .name = "FULL", .fn = run_full };
        g_cases[g_ncases++] = (struct path_case){ .name = "KSLICE0", .fn = run_kslice0 };
        g_cases[g_ncases++] = (struct path_case){ .name = "KSLICE1", .fn = run_kslice1 };
        g_cases[g_ncases++] = (struct path_case){ .name = "COMPACT0", .fn = run_compact0 };
        g_cases[g_ncases++] = (struct path_case){ .name = "COMPACT1", .fn = run_compact1 };
        if (!time_all_interleaved()) {
            fprintf(stderr, "FAIL: timing dispatch failed\n");
            g_failures++;
        }
    }

    if (g_failures == 0) printf("RESULT=PASS\n");
    else printf("RESULT=FAIL failures=%d\n", g_failures);
    return g_failures != 0;
}
