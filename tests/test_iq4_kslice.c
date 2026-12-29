/* IQ4_NL kslice correction gate (TP-expert down K-window, selected M=1).
 *
 * Sibling of tests/test_q6_kslice.c for the TP-expert down operator.  The
 * island, per geometry (M=1 selected first, then grouped M>1 where every
 * token carries its own selected ids and activation row):
 *   - computes a full-K CPU reference (double) for the IQ4_NL x F32 dot;
 *   - checks every output element, NaN/Inf and return codes;
 *   - verifies the full-window kslice against the CPU reference and
 *     against a repeated identical dispatch (determinism: bit-identical);
 *   - builds compact half blobs with the pack stride rule (host-side block
 *     copy, 64 B alignment) and sums the two half-K partials against the
 *     CPU reference and the full-window output (fp reassociation only);
 *   - exercises odd out_dim, uneven windows, cancellation patterns and a
 *     standalone TP-half window.
 *
 * Deliberately NOT compared against the native F32 rows4 operator: that
 * Wave64 kernel compiles to Wave32 on this RADV (NIR api_subgroup_size: 32,
 * zero exec_hi) and silently covers half the K domain.  Out of scope to
 * fix here; documented in the P2.5 handoff.
 *
 * Exit code 0 only when every check passes.  Each geometry runs in its own
 * process: the Vulkan model arena must be mapped once per process.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>
#include <errno.h>
#include <sys/wait.h>
#include "ds4_gpu.h"

static uint32_t s_rng = 97531;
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

static const int kSkv[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,   25,   38,   53,   69,   89, 113,
};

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
 * products used as the reassociation error scale.  Mirrors the GGUF nibble
 * pairing of the native/kslice shaders: value v<16 is the low nibble of
 * qs[v], value v+16 the high nibble of qs[v]. */
/* Reference over explicit row bytes: wrow points at the row's first block
 * (18 B each), xrow at the K values starting at global block b0. */
static void iq4_dots_ref(const uint8_t *wrow, uint64_t nb,
                         const float *xrow,
                         double *ref, double *absum) {
    double sum = 0.0, abs_sum = 0.0;
    for (uint64_t b = 0; b < nb; b++) {
        const uint8_t *blk = wrow + b * 18u;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        const double d = (double)f16_to_f32(dh);
        for (uint32_t v = 0; v < 32u; v++) {
            const uint32_t n = v < 16u ? (blk[2u + v] & 15u)
                                       : ((blk[2u + v - 16u] >> 4) & 15u);
            const double term = d * (double)kSkv[n] * (double)xrow[b * 32u + v];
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

static void fill_iq4_weights(uint8_t *w, uint64_t rows, uint64_t blocks) {
    for (uint64_t i = 0; i < rows * blocks * 18u; i++)
        w[i] = (uint8_t)rng_next();
    for (uint64_t b = 0; b < rows * blocks; b++) {
        const uint16_t d = f32_to_f16(0.05f * (1.0f + (float)(b % 5)));
        w[b * 18u] = (uint8_t)(d & 0xff);
        w[b * 18u + 1u] = (uint8_t)(d >> 8);
    }
}

/* Pack-stride rule mirror (ds4_qwen_pack expert down): stride is the
 * half-row bytes rounded up to 64. */
static uint64_t pack_stride(uint64_t half_blocks) {
    return ((half_blocks * 18u + 63u) / 64u) * 64u;
}

/* One geometry: native full vs full-window kslice (bit-identical), compact
 * halves vs CPU reference and vs native (reassociation), plus an uneven
 * window partition when the block count allows it. */
static int run_geometry(uint64_t K, uint64_t out, uint32_t nexperts,
                        uint32_t nslots, uint32_t pattern, uint32_t n_tok,
                        int force_init_fail, int force_map_fail) {
    /* R01 (revisao-p0-p2): setup failures must be CHECKed failures, not
     * silent -1 exits that still print RESULT=PASS.  The negative cases
     * are exercised by the harness itself through these two toggles. */
    if (force_init_fail) {
        fprintf(stderr,
                "FAIL(%s:%d): forced ds4_gpu_init failure (R01 negative)\n",
                __FILE__, __LINE__);
        return -1;
    }
    if (force_map_fail) {
        fprintf(stderr,
                "FAIL(%s:%d): forced ds4_gpu_set_model_map failure "
                "(R01 negative)\n", __FILE__, __LINE__);
        return -1;
    }
    const uint64_t full_blocks = K / 32u;
    const uint64_t rowb = full_blocks * 18u;
    const uint64_t expertb = out * rowb;
    /* Compact halves with the pack stride rule.  Uneven block counts
     * split [0,b0)+[b0,full), each half with its own pack stride. */
    const uint64_t half_blocks = full_blocks / 2u;
    const uint64_t half1_blocks = full_blocks - half_blocks;
    const uint64_t stride = pack_stride(half_blocks ? half_blocks : 1u);
    const uint64_t stride1 = pack_stride(half1_blocks ? half1_blocks : 1u);
    const uint64_t cexpertb = out * stride;
    const uint64_t cexpertb1 = out * stride1;
    const uint64_t wb = (uint64_t)nexperts * expertb;
    const uint64_t cb = (uint64_t)nexperts * cexpertb;
    const uint64_t cb1 = (uint64_t)nexperts * cexpertb1;
    const uint64_t cboth = cb > cb1 ? cb : cb1;
    const uint64_t flats = (uint64_t)n_tok * nslots;
    const uint64_t xb = flats * K * sizeof(float);
    const uint64_t sb = flats * sizeof(uint32_t);
    const uint64_t ob = flats * out * sizeof(float);

    /* Window compactions live in the same model mapping (the model arena
     * maps once per process): four extra compact blobs after the halves. */
    const uint64_t bq0 = full_blocks >= 4u ? full_blocks / 4u : 0u;
    const uint64_t wbnds[5] = { 0u, bq0, 2u * bq0, 3u * bq0, full_blocks };
    uint64_t winoff[4] = { 0u, 0u, 0u, 0u }, winstride[4] = { 0u, 0u, 0u, 0u };
    uint64_t winbytes = 0;
    if (bq0 > 0u) {
        for (int wi = 0; wi < 4; wi++) {
            const uint64_t bc = wbnds[wi + 1u] - wbnds[wi];
            winstride[wi] = bc * 18u;
            winoff[wi] = winbytes;
            winbytes += (uint64_t)nexperts * out * winstride[wi];
        }
    }
    const uint64_t mapb = wb + cb + cb1 + winbytes;
    uint8_t *model = NULL;
    if (posix_memalign((void **)&model, 4096,
                       (size_t)(wb + cb + cb1 + winbytes)) != 0 || !model)
        return -1;
    uint8_t *fullw = model;
    uint8_t *comp0 = model + wb;
    uint8_t *comp1 = model + wb + cb;
    uint8_t *winbase = model + wb + cb + cb1;
    for (uint32_t e = 0; e < nexperts; e++)
        fill_iq4_weights(fullw + (uint64_t)e * expertb, out, full_blocks);
    /* Compact halves: block copy with stride, like tools/qwen_tp_pack. */
    for (uint32_t e = 0; e < nexperts; e++) {
        for (uint64_t r = 0; r < out; r++) {
            const uint8_t *src = fullw + (uint64_t)e * expertb + r * rowb;
            uint8_t *d0 = comp0 + ((uint64_t)e * out + r) * stride;
            uint8_t *d1 = comp1 + ((uint64_t)e * out + r) * stride1;
            memcpy(d0, src, (size_t)(half_blocks * 18u));
            memcpy(d1, src + half_blocks * 18u, (size_t)(half1_blocks * 18u));
            if (stride > half_blocks * 18u)
                memset(d0 + half_blocks * 18u, 0, (size_t)(stride - half_blocks * 18u));
            if (stride1 > half1_blocks * 18u)
                memset(d1 + half1_blocks * 18u, 0, (size_t)(stride1 - half1_blocks * 18u));
        }
    }
    float *x = malloc((size_t)xb);
    uint32_t *sel = malloc(sb ? sb : 1u);
    if (!x || !sel) { free(x); free(sel); free(model); return -1; }
    for (uint64_t f = 0; f < flats; f++) {
        for (uint64_t i = 0; i < K; i++) {
            const float v = pattern == 1u
                ? (((i & 1u) ? 4.0f : -4.0f) + 1.0e-3f * (float)(i % 7u))
                : (((float)(int)(rng_next() % 200) - 100.0f) / 50.0f);
            x[f * K + i] = v + 0.25f * (float)f;
        }
        sel[f] = (uint32_t)((f * 2u + 1u) % nexperts);
    }

    if (bq0 > 0u) {
        for (int wi = 0; wi < 4; wi++) {
            const uint64_t bc = wbnds[wi + 1u] - wbnds[wi];
            for (uint32_t e = 0; e < nexperts; e++)
                for (uint64_t r = 0; r < out; r++)
                    memcpy(winbase + winoff[wi] + ((uint64_t)e * out + r) * winstride[wi],
                           fullw + (uint64_t)e * expertb + r * rowb + wbnds[wi] * 18u,
                           (size_t)(bc * 18u));
        }
    }
    if (!ds4_gpu_init()) {
        CHECK(0, "ds4_gpu_init failed (K=%llu out=%llu)",
              (unsigned long long)K, (unsigned long long)out);
        free(x); free(sel); free(model);
        return -1;
    }
    if (ds4_gpu_set_model_map(model, mapb) != 1) {
        CHECK(0, "ds4_gpu_set_model_map failed (K=%llu out=%llu)",
              (unsigned long long)K, (unsigned long long)out);
        free(x); free(sel); free(model);
        return -1;
    }
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(xb);
    ds4_gpu_tensor *st = ds4_gpu_tensor_alloc(sb);
    ds4_gpu_tensor *ow = ds4_gpu_tensor_alloc(ob);
    ds4_gpu_tensor *ow2 = ds4_gpu_tensor_alloc(ob);
    ds4_gpu_tensor *oa = ds4_gpu_tensor_alloc(ob);
    ds4_gpu_tensor *ob_t = ds4_gpu_tensor_alloc(ob);
    CHECK(xt && st && ow && ow2 && oa && ob_t, "tensor alloc failed K=%llu out=%llu",
          (unsigned long long)K, (unsigned long long)out);
    if (!xt || !st || !ow || !ow2 || !oa || !ob_t) {
        free(x); free(sel); free(model);
        return -1;
    }
    CHECK(ds4_gpu_tensor_write(xt, 0, x, xb) != 0, "x write failed");
    CHECK(ds4_gpu_tensor_write(st, 0, sel, sb) != 0, "sel write failed");

    CHECK(ds4_gpu_begin_commands() != 0, "begin failed");
    int okw = ds4_gpu_matmul_iq4_nl_f32_selected_kslice_tensor(
                  ow, model, mapb, 0,
                  expertb, nexperts, nslots,
                  (uint32_t)K, 0u, (uint32_t)full_blocks,
                  (uint32_t)rowb, (uint32_t)out, st, xt, n_tok);
    int okw2 = okw ? ds4_gpu_matmul_iq4_nl_f32_selected_kslice_tensor(
                         ow2, model, mapb, 0,
                         expertb, nexperts, nslots,
                         (uint32_t)K, 0u, (uint32_t)full_blocks,
                         (uint32_t)rowb, (uint32_t)out, st, xt, n_tok) : 0;
    int okn = 1;
    int oka = (okn && okw2) ? ds4_gpu_matmul_iq4_nl_f32_selected_kslice_tensor(
                        oa, model, mapb, (uint64_t)(comp0 - model),
                        cexpertb, nexperts, nslots,
                        (uint32_t)K, 0u, (uint32_t)half_blocks,
                        (uint32_t)stride, (uint32_t)out, st, xt, n_tok) : 0;
    int okb = okn ? ds4_gpu_matmul_iq4_nl_f32_selected_kslice_tensor(
                        ob_t, model, mapb, (uint64_t)(comp1 - model),
                        cexpertb1, nexperts, nslots,
                        (uint32_t)K, (uint32_t)half_blocks, (uint32_t)half1_blocks,
                        (uint32_t)stride1, (uint32_t)out, st, xt, n_tok) : 0;
    const int end_ok = ds4_gpu_end_commands();
    CHECK(okn && okw && okw2 && oka && okb, "dispatch returned 0");
    CHECK(end_ok, "end failed");

    float *hw = malloc(ob), *hw2 = malloc(ob), *ha = malloc(ob), *hb = malloc(ob);
    CHECK(hw && hw2 && ha && hb, "host readback alloc failed");
    if (hw && hw2 && ha && hb) {
        CHECK(ds4_gpu_tensor_read(ow, 0, hw, ob) != 0, "read window");
        CHECK(ds4_gpu_tensor_read(ow2, 0, hw2, ob) != 0, "read window repeat");
        CHECK(ds4_gpu_tensor_read(oa, 0, ha, ob) != 0, "read half0");
        CHECK(ds4_gpu_tensor_read(ob_t, 0, hb, ob) != 0, "read half1");
        CHECK(all_finite(hw, flats * out) && all_finite(hw2, flats * out) &&
              all_finite(ha, flats * out) && all_finite(hb, flats * out),
              "NaN/Inf in GPU output");
        double worst_cpu = 0.0, exact_repeat = 0.0, worst_sum = 0.0;
        for (uint64_t e = 0; e < flats * out; e++) {
            const double d = fabs((double)hw[e] - hw2[e]);
            if (d > exact_repeat) exact_repeat = d;
        }
        CHECK(exact_repeat == 0.0, "repeat dispatch diff %.3g", exact_repeat);
        for (uint32_t tt = 0; tt < n_tok; tt++) {
        for (uint32_t s = 0; s < nslots; s++) {
            const uint64_t f = (uint64_t)tt * nslots + s;
            const uint32_t e = sel[f];
            const uint8_t *eb = fullw + (uint64_t)e * expertb;
            for (uint64_t r = 0; r < out; r++) {
                double ref = 0.0, absum = 0.0;
                iq4_dots_ref(eb + r * rowb, full_blocks, x + f * K,
                             &ref, &absum);
                const uint64_t o = f * out + r;
                double err = bounded_err((double)hw[o], ref, absum);
                if (err > worst_cpu) worst_cpu = err;
                err = bounded_err((double)ha[o] + hb[o], ref, absum);
                if (err > worst_sum) worst_sum = err;
            }
        }
        }
        CHECK(worst_cpu <= 1.0, "full-window vs CPU bounded err x%.3g", worst_cpu);
        CHECK(worst_sum <= 1.0, "half-sum vs CPU bounded err x%.3g", worst_sum);
        /* Half-sum vs full-window output (same scale as the CPU check). */
        double worst_nat = 0.0;
        for (uint32_t tt = 0; tt < n_tok; tt++) {
        for (uint32_t s = 0; s < nslots; s++) {
            const uint64_t f = (uint64_t)tt * nslots + s;
            const uint32_t e = sel[f];
            const uint8_t *eb = fullw + (uint64_t)e * expertb;
            for (uint64_t r = 0; r < out; r++) {
                double ref = 0.0, absum = 0.0;
                iq4_dots_ref(eb + r * rowb, full_blocks, x + f * K,
                             &ref, &absum);
                const uint64_t o = f * out + r;
                double err = bounded_err((double)ha[o] + hb[o], (double)hw[o], absum);
                if (err > worst_nat) worst_nat = err;
            }
        }
        }
        CHECK(worst_nat <= 1.0, "half-sum vs full-window bounded err x%.3g", worst_nat);
        /* Uneven window partition in block units (any counts valid: the
         * kernel windows are 32-value blocks, unlike the Q6 256-unit). */
        if (bq0 > 0u) {
            float *hacc = calloc(flats * out, sizeof(float));
            double wrel = 0.0;
            for (int wi = 0; wi < 4; wi++) {
                const uint64_t b0 = wbnds[wi], bc = wbnds[wi + 1u] - wbnds[wi];
                ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(ob);
                if (!wt) { CHECK(0, "window tensor alloc"); break; }
                CHECK(ds4_gpu_begin_commands() != 0, "window begin");
                int qw = ds4_gpu_matmul_iq4_nl_f32_selected_kslice_tensor(
                             wt, model, mapb,
                             (uint64_t)(winbase - model) + winoff[wi],
                             out * winstride[wi],
                             nexperts, nslots, (uint32_t)K, (uint32_t)b0,
                             (uint32_t)bc, (uint32_t)winstride[wi],
                             (uint32_t)out, st, xt, n_tok);
                CHECK(qw, "window dispatch");
                CHECK(ds4_gpu_end_commands(), "window end");
                float *hwt = malloc(ob);
                if (hwt && ds4_gpu_tensor_read(wt, 0, hwt, ob)) {
                    for (uint64_t e = 0; e < flats * out; e++)
                        hacc[e] += hwt[e];
                } else {
                    CHECK(0, "window readback b0=%llu", (unsigned long long)b0);
                }
                free(hwt);
                ds4_gpu_tensor_free(wt);
            }
            for (uint32_t tt = 0; tt < n_tok; tt++) {
            for (uint32_t s = 0; s < nslots; s++) {
                const uint64_t f = (uint64_t)tt * nslots + s;
                const uint32_t e = sel[f];
                const uint8_t *eb = fullw + (uint64_t)e * expertb;
                for (uint64_t r = 0; r < out; r++) {
                    double ref = 0.0, absum = 0.0;
                    iq4_dots_ref(eb + r * rowb, full_blocks,
                                 x + f * K, &ref, &absum);
                    const uint64_t o = f * out + r;
                    double err = bounded_err(hacc[o], (double)hw[o], absum);
                    if (err > wrel) wrel = err;
                }
            }
            }
            CHECK(wrel <= 1.0, "uneven window bounded err x%.3g", wrel);
            free(hacc);
        }
    }
    free(hw); free(hw2); free(ha); free(hb);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(st);
    ds4_gpu_tensor_free(ow); ds4_gpu_tensor_free(ow2);
    ds4_gpu_tensor_free(oa); ds4_gpu_tensor_free(ob_t);
    free(x); free(sel); free(model);
    return 0;
}

int main(void) {
    /* P2.5 selected first (M=1), then grouped prefill shapes (M>1: every
     * token carries its own selected ids and activation row).  Real K=640
     * down geometry first, then small/odd/uneven shapes. */
    const struct { uint64_t K, out; uint32_t nexp, nslots, pattern, ntok; } geoms[] = {
        { 640u, 2560u, 4u, 1u, 0u,  1u },
        { 640u, 2560u, 4u, 1u, 1u,  1u },
        { 640u, 2560u, 4u, 2u, 0u,  1u },
        {  64u,    8u, 2u, 1u, 0u,  1u },
        {  64u,  130u, 3u, 2u, 1u,  1u },
        { 128u,  256u, 2u, 1u, 0u,  1u },
        {  96u,   64u, 2u, 1u, 1u,  1u },
        { 320u,  256u, 2u, 1u, 0u,  1u },
        { 640u, 2560u, 4u, 1u, 0u,  5u },
        { 640u, 2560u, 4u, 2u, 1u,  3u },
        { 128u,  256u, 2u, 2u, 0u,  4u },
        {  64u,   64u, 2u, 1u, 1u, 17u },
    };
    for (size_t g = 0; g < sizeof(geoms) / sizeof(geoms[0]); g++) {
        printf("geometry K=%llu out=%llu nexperts=%u nslots=%u pattern=%u ntok=%u\n",
               (unsigned long long)geoms[g].K,
               (unsigned long long)geoms[g].out,
               geoms[g].nexp, geoms[g].nslots, geoms[g].pattern, geoms[g].ntok);
        fflush(stdout);
        const pid_t pid = fork();
        if (pid == 0) {
            s_rng = 97531u + (uint32_t)g;
            g_failures = 0; /* fork inherits the parent tally; reset */
            int rc = run_geometry(geoms[g].K, geoms[g].out, geoms[g].nexp,
                                  geoms[g].nslots, geoms[g].pattern,
                                  geoms[g].ntok, 0, 0);
            if (rc != 0) g_failures++; /* setup failures count too (R01) */
            fflush(stdout);
            _exit(g_failures != 0 ? 1 : 0);
        }
        if (pid < 0) {
            fprintf(stderr, "FAIL: fork failed\n");
            g_failures++;
            continue;
        }
        int status = 0;
        while (waitpid(pid, &status, 0) < 0) {
            if (errno != EINTR) { /* retry only on EINTR (R01) */
                fprintf(stderr, "FAIL: waitpid error %d\n", errno);
                g_failures++;
                break;
            }
        }
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            fprintf(stderr, "FAIL: geometry %zu exited %d\n", g,
                    WIFEXITED(status) ? WEXITSTATUS(status) : -1);
            g_failures++;
        }
    }
    /* R01 negative gate: setup failure paths must FAIL the harness.
     * Both cases are expected failures; count them only if they do not
     * fail (a regression would then show as RESULT=FAIL). */
    for (int neg = 0; neg < 2; neg++) {
        const int force_init = neg == 0 ? 1 : 0;
        const int force_map = neg == 0 ? 0 : 1;
        printf("negative setup case %d (init_fail=%d map_fail=%d)\n",
               neg, force_init, force_map);
        fflush(stdout);
        const pid_t pid = fork();
        if (pid == 0) {
            s_rng = 97531u + 9000u + (uint32_t)neg;
            g_failures = 0;
            int rc = run_geometry(640u, 256u, 2u, 1u, 0u, 1u,
                                  force_init, force_map);
            if (rc != 0) g_failures++; /* expected failure */
            fflush(stdout);
            _exit(g_failures != 0 ? 1 : 0);
        }
        if (pid < 0) {
            fprintf(stderr, "FAIL: fork failed (negative)\n");
            g_failures++;
            continue;
        }
        int status = 0;
        while (waitpid(pid, &status, 0) < 0) {
            if (errno != EINTR) break;
        }
        const int child_failed =
            !WIFEXITED(status) || WEXITSTATUS(status) != 0;
        if (!child_failed) {
            fprintf(stderr,
                    "FAIL: negative setup case %d unexpectedly passed\n",
                    neg);
            g_failures++;
        }
    }
    if (g_failures == 0) printf("RESULT=PASS\n");
    else printf("RESULT=FAIL failures=%d\n", g_failures);
    return g_failures != 0;
}
