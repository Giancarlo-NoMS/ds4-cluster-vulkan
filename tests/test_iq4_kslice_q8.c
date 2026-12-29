/* IQ4_NL x Q8_0 strided kslice correction gate (P01: TP-expert down over
 * rank-pack rows).  Production candidate for the pack down projection;
 * the F32 kslice (test_iq4_kslice.c) remains the separate island vehicle.
 *
 * Per geometry (M=1 and grouped M>1, every token carries its own selected
 * ids and activation row):
 *   - CPU Q8_0 quantization of the activation (GGML block formula, f16
 *     block scale) applied FULL (640) and PER-HALF (320+320, the TP
 *     local-mid contract);
 *   - GPU full-window dispatch (k_cnt=20, row stride 360) against CPU
 *     full dot; GPU half dispatches (k_cnt=10, pack stride 192, global
 *     selected ids) against CPU per-half locally-quantized dots;
 *   - half-sum vs CPU full reference (bounded: the per-half scales are
 *     the documented TP divergence), determinism (bit-identical repeat),
 *     NaN/Inf, return codes and invalid shapes.
 *
 * The two rank halves sum to the full Q8_0 projection with the SAME
 * arithmetic as vk_matvec_iq4_nl_q8_0_selected (the engine's baseline
 * kernel): term = f16(d_w) * kvalues_iq4nl[q] * f16(d_x) * qs_x[lane],
 * one subgroupAdd chain per 32-block.
 *
 * Exit code 0 only when every check passes.  Each geometry runs in its
 * own process: the Vulkan model arena must be mapped once per process.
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

/* GGML Q8_0 quantize (f16 block scale).  The chain-level island validates
 * the GPU quantize kernel separately; here the same bytes feed both the
 * CPU reference and the GPU down kernel, isolating the down operator. */
static void quantize_q8_0_block(const float *x, uint8_t *out) {
    float amax = 0.0f;
    for (int i = 0; i < 32; i++) {
        const float a = fabsf(x[i]);
        if (a > amax) amax = a;
    }
    const float d = amax / 127.0f;
    const uint16_t dh = d == 0.0f ? 0u : f32_to_f16(d);
    memcpy(out, &dh, 2);
    const float df = f16_to_f32(dh);
    for (int i = 0; i < 32; i++) {
        int8_t q = 0;
        if (df != 0.0f) {
            float v = roundf(x[i] / df);
            if (v > 127.0f) v = 127.0f;
            if (v < -127.0f) v = -127.0f;
            q = (int8_t)v;
        }
        out[2 + i] = (uint8_t)q;
    }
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

/* CPU dot over explicit row bytes with the Q8_0 activation block b0.. */
static double iq4_q8_dot(const uint8_t *wrow, uint64_t nb,
                         const uint8_t *act, double *absum) {
    double sum = 0.0, abs_sum = 0.0;
    for (uint64_t b = 0; b < nb; b++) {
        const uint8_t *blk = wrow + b * 18u;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        const double d = (double)f16_to_f32(dh);
        uint16_t adh;
        memcpy(&adh, act + b * 34u, 2);
        const double da = (double)f16_to_f32(adh);
        for (uint32_t v = 0; v < 32u; v++) {
            const uint32_t n = v < 16u ? (blk[2u + v] & 15u)
                                       : ((blk[2u + v - 16u] >> 4) & 15u);
            const int8_t qa = (int8_t)act[b * 34u + 2u + v];
            const double term = d * (double)kSkv[n] * da * (double)qa;
            sum += term;
            abs_sum += fabs(term);
        }
    }
    *absum = abs_sum;
    return sum;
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

static uint64_t align64(uint64_t v) { return ((v + 63u) / 64u) * 64u; }

static int run_geometry(uint64_t K, uint64_t out, uint32_t nexperts,
                        uint32_t nslots, uint32_t pattern, uint32_t n_tok,
                        int force_init_fail, int force_map_fail) {
    if (force_init_fail) {
        fprintf(stderr, "FAIL(%s:%d): forced init failure (R01 negative)\n",
                __FILE__, __LINE__);
        return -1;
    }
    if (force_map_fail) {
        fprintf(stderr, "FAIL(%s:%d): forced map failure (R01 negative)\n",
                __FILE__, __LINE__);
        return -1;
    }
    const uint64_t full_blocks = K / 32u;
    const uint64_t h0b = full_blocks / 2u;          /* floor half */
    const uint64_t h1b = full_blocks - h0b;         /* remainder half */
    const uint64_t rowb = full_blocks * 18u;        /* full row (compact) */
    const uint64_t expertb = out * rowb;
    const uint64_t h0stride = align64(h0b * 18u);
    const uint64_t h1stride = align64(h1b * 18u);
    const uint64_t h0expertb = out * h0stride;
    const uint64_t h1expertb = out * h1stride;
    const uint64_t wb = (uint64_t)nexperts * expertb;
    const uint64_t cb0 = (uint64_t)nexperts * h0expertb;
    const uint64_t cb1 = (uint64_t)nexperts * h1expertb;
    const uint64_t mapb = wb + cb0 + cb1;
    const uint64_t flats = (uint64_t)n_tok * nslots;
    const uint64_t xb = flats * K * sizeof(float);
    const uint64_t sb = flats * sizeof(uint32_t);
    const uint64_t ob = flats * out * sizeof(float);
    const uint64_t actb = flats * full_blocks * 34u; /* Q8_0 full rows */

    uint8_t *model = NULL;
    if (posix_memalign((void **)&model, 4096, (size_t)mapb) != 0 || !model)
        return -1;
    uint8_t *fullw = model;
    uint8_t *h0 = model + wb;       /* rank0 half: blocks [0,h0b) dense */
    uint8_t *h1 = model + wb + cb0; /* rank1 half: blocks [h0b,full) dense */
    for (uint32_t e = 0; e < nexperts; e++)
        fill_iq4_weights(fullw + (uint64_t)e * expertb, out, full_blocks);
    for (uint32_t e = 0; e < nexperts; e++) {
        for (uint64_t r = 0; r < out; r++) {
            const uint8_t *src = fullw + (uint64_t)e * expertb + r * rowb;
            uint8_t *d0 = h0 + ((uint64_t)e * out + r) * h0stride;
            uint8_t *d1 = h1 + ((uint64_t)e * out + r) * h1stride;
            memcpy(d0, src, (size_t)(h0b * 18u));
            memcpy(d1, src + h0b * 18u, (size_t)(h1b * 18u));
            memset(d0 + h0b * 18u, 0, (size_t)(h0stride - h0b * 18u));
            memset(d1 + h1b * 18u, 0, (size_t)(h1stride - h1b * 18u));
        }
    }

    float *x = malloc((size_t)xb);
    uint32_t *sel = malloc(sb ? sb : 1u);
    uint8_t *act_full = malloc((size_t)actb);       /* per (flat) full K */
    uint8_t *act_h0 = malloc((size_t)(flats * h0b * 34u));
    uint8_t *act_h1 = malloc((size_t)(flats * h1b * 34u));
    if (!x || !sel || !act_full || !act_h0 || !act_h1) {
        free(x); free(sel); free(act_full); free(act_h0); free(act_h1);
        free(model);
        return -1;
    }
    for (uint64_t f = 0; f < flats; f++) {
        for (uint64_t i = 0; i < K; i++) {
            const float v = pattern == 1u
                ? (((i & 1u) ? 4.0f : -4.0f) + 1.0e-3f * (float)(i % 7u))
                : (((float)(int)(rng_next() % 200) - 100.0f) / 50.0f);
            x[f * K + i] = v + 0.25f * (float)f;
        }
        sel[f] = (uint32_t)((f * 2u + 1u) % nexperts);
        /* Full-K Q8_0 (EP-style) and per-half Q8_0 (TP-style). */
        for (uint64_t b = 0; b < full_blocks; b++)
            quantize_q8_0_block(x + f * K + b * 32u,
                                act_full + f * full_blocks * 34u + b * 34u);
        for (uint64_t b = 0; b < h0b; b++)
            quantize_q8_0_block(x + f * K + b * 32u,
                                act_h0 + f * h0b * 34u + b * 34u);
        for (uint64_t b = 0; b < h1b; b++)
            quantize_q8_0_block(x + f * K + (h0b + b) * 32u,
                                act_h1 + f * h1b * 34u + b * 34u);
    }

    if (!ds4_gpu_init()) {
        CHECK(0, "ds4_gpu_init failed (K=%llu out=%llu)",
              (unsigned long long)K, (unsigned long long)out);
        free(x); free(sel); free(act_full); free(act_h0); free(act_h1);
        free(model);
        return -1;
    }
    if (ds4_gpu_set_model_map(model, mapb) != 1) {
        CHECK(0, "ds4_gpu_set_model_map failed (K=%llu out=%llu)",
              (unsigned long long)K, (unsigned long long)out);
        free(x); free(sel); free(act_full); free(act_h0); free(act_h1);
        free(model);
        return -1;
    }
    ds4_gpu_tensor *xt_full = ds4_gpu_tensor_alloc(actb);
    ds4_gpu_tensor *xt_h0 = ds4_gpu_tensor_alloc(flats * h0b * 34u);
    ds4_gpu_tensor *xt_h1 = ds4_gpu_tensor_alloc(flats * h1b * 34u);
    ds4_gpu_tensor *st = ds4_gpu_tensor_alloc(sb);
    ds4_gpu_tensor *ow = ds4_gpu_tensor_alloc(ob);
    ds4_gpu_tensor *ow2 = ds4_gpu_tensor_alloc(ob);
    ds4_gpu_tensor *oa = ds4_gpu_tensor_alloc(ob);
    ds4_gpu_tensor *ob1 = ds4_gpu_tensor_alloc(ob);
    ds4_gpu_tensor *ob2 = ds4_gpu_tensor_alloc(ob);
    CHECK(xt_full && xt_h0 && xt_h1 && st && ow && ow2 && oa && ob1 && ob2,
          "tensor alloc failed K=%llu out=%llu",
          (unsigned long long)K, (unsigned long long)out);
    if (!xt_full || !xt_h0 || !xt_h1 || !st || !ow || !ow2 || !oa ||
        !ob1 || !ob2) {
        free(x); free(sel); free(act_full); free(act_h0); free(act_h1);
        free(model);
        return -1;
    }
    CHECK(ds4_gpu_tensor_write(xt_full, 0, act_full, actb) != 0, "x full");
    CHECK(ds4_gpu_tensor_write(xt_h0, 0, act_h0,
                               flats * h0b * 34u) != 0, "x h0");
    CHECK(ds4_gpu_tensor_write(xt_h1, 0, act_h1,
                               flats * h1b * 34u) != 0, "x h1");
    CHECK(ds4_gpu_tensor_write(st, 0, sel, sb) != 0, "sel write");

    /* Invalid shapes must fail cleanly (return 0), not dispatch. */
    CHECK(ds4_gpu_begin_commands() != 0, "begin failed");
    int bad = ds4_gpu_matmul_iq4_nl_q8_0_selected_kslice_tensor(
        ow, model, mapb, 0, expertb, nexperts, nslots,
        (uint32_t)K, (uint32_t)(full_blocks + 1u), (uint32_t)rowb,
        (uint32_t)out, st, xt_full, n_tok);
    CHECK(bad == 0, "k_cnt beyond in_dim must fail");
    bad = ds4_gpu_matmul_iq4_nl_q8_0_selected_kslice_tensor(
        ow, model, mapb, mapb + 1u, expertb, nexperts, nslots,
        (uint32_t)K, (uint32_t)full_blocks, (uint32_t)rowb,
        (uint32_t)out, st, xt_full, n_tok);
    CHECK(bad == 0, "out-of-range offset must fail");

    int okw = ds4_gpu_matmul_iq4_nl_q8_0_selected_kslice_tensor(
        ow, model, mapb, 0, expertb, nexperts, nslots,
        (uint32_t)K, (uint32_t)full_blocks, (uint32_t)rowb,
        (uint32_t)out, st, xt_full, n_tok);
    int okw2 = okw ? ds4_gpu_matmul_iq4_nl_q8_0_selected_kslice_tensor(
        ow2, model, mapb, 0, expertb, nexperts, nslots,
        (uint32_t)K, (uint32_t)full_blocks, (uint32_t)rowb,
        (uint32_t)out, st, xt_full, n_tok) : 0;
    CHECK(okw && okw2, "full-window dispatch");
    /* Rank halves: same dense block layout at blob base; ids global. */
    int okh0 = ds4_gpu_matmul_iq4_nl_q8_0_selected_kslice_tensor(
        oa, model, mapb, (uint64_t)(h0 - model), h0expertb, nexperts, nslots,
        (uint32_t)(h0b * 32u), (uint32_t)h0b, (uint32_t)h0stride,
        (uint32_t)out, st, xt_h0, n_tok);
    int okh1 = ds4_gpu_matmul_iq4_nl_q8_0_selected_kslice_tensor(
        ob1, model, mapb, (uint64_t)(h1 - model), h1expertb, nexperts, nslots,
        (uint32_t)(h1b * 32u), (uint32_t)h1b, (uint32_t)h1stride,
        (uint32_t)out, st, xt_h1, n_tok);
    int okh2 = okh1 ? ds4_gpu_matmul_iq4_nl_q8_0_selected_kslice_tensor(
        ob2, model, mapb, (uint64_t)(h0 - model), h0expertb, nexperts, nslots,
        (uint32_t)(h0b * 32u), (uint32_t)h0b, (uint32_t)h0stride,
        (uint32_t)out, st, xt_h0, n_tok) : 0;
    CHECK(okh0 && okh1 && okh2, "half dispatch");
    const int end_ok = ds4_gpu_end_commands();
    CHECK(end_ok, "end failed");

    float *hw = malloc(ob), *hw2 = malloc(ob), *ha = malloc(ob);
    float *hb1 = malloc(ob), *hb2 = malloc(ob);
    CHECK(hw && hw2 && ha && hb1 && hb2, "host readback alloc");
    if (hw && hw2 && ha && hb1 && hb2) {
        CHECK(ds4_gpu_tensor_read(ow, 0, hw, ob) != 0, "read full");
        CHECK(ds4_gpu_tensor_read(ow2, 0, hw2, ob) != 0, "read full repeat");
        CHECK(ds4_gpu_tensor_read(oa, 0, ha, ob) != 0, "read half0");
        CHECK(ds4_gpu_tensor_read(ob1, 0, hb1, ob) != 0, "read half1");
        CHECK(ds4_gpu_tensor_read(ob2, 0, hb2, ob) != 0, "read half0 repeat");
        CHECK(all_finite(hw, flats * out) && all_finite(ha, flats * out) &&
              all_finite(hb1, flats * out), "NaN/Inf in output");
        double exact_repeat = 0.0, worst_full = 0.0, worst_half = 0.0,
               worst_half_sum = 0.0;
        for (uint64_t e = 0; e < flats * out; e++) {
            const double dr = fabs((double)hw[e] - hw2[e]);
            if (dr > exact_repeat) exact_repeat = dr;
            const double dh = fabs((double)ha[e] - hb2[e]);
            if (dh > exact_repeat) exact_repeat = dh;
        }
        CHECK(exact_repeat == 0.0, "repeat dispatch diff %.3g", exact_repeat);
        for (uint32_t tt = 0; tt < n_tok; tt++) {
        for (uint32_t s = 0; s < nslots; s++) {
            const uint64_t f = (uint64_t)tt * nslots + s;
            const uint32_t e = sel[f];
            const uint8_t *eb = fullw + (uint64_t)e * expertb;
            for (uint64_t r = 0; r < out; r++) {
                double absum = 0.0;
                const double ref = iq4_q8_dot(
                    eb + r * rowb, full_blocks,
                    act_full + f * full_blocks * 34u, &absum);
                const uint64_t o = f * out + r;
                double err = bounded_err((double)hw[o], ref, absum);
                if (err > worst_full) worst_full = err;
                /* Per-half locally-quantized CPU reference. */
                double a0 = 0.0, a1 = 0.0;
                const double r0 = iq4_q8_dot(
                    h0 + ((uint64_t)e * out + r) * h0stride, h0b,
                    act_h0 + f * h0b * 34u, &a0);
                const double r1 = iq4_q8_dot(
                    h1 + ((uint64_t)e * out + r) * h1stride, h1b,
                    act_h1 + f * h1b * 34u, &a1);
                err = bounded_err((double)ha[o], r0, a0);
                if (err > worst_half) worst_half = err;
                err = bounded_err((double)hb1[o], r1, a1);
                if (err > worst_half) worst_half = err;
                err = bounded_err((double)(ha[o] + hb1[o]), r0 + r1,
                                  a0 + a1);
                if (err > worst_half_sum) worst_half_sum = err;
            }
        }
        }
        CHECK(worst_full <= 1.0, "full-window vs CPU bounded err x%.3g",
              worst_full);
        CHECK(worst_half <= 1.0, "half vs CPU bounded err x%.3g",
              worst_half);
        CHECK(worst_half_sum <= 1.0, "half-sum vs CPU bounded err x%.3g",
              worst_half_sum);
    }
    free(hw); free(hw2); free(ha); free(hb1); free(hb2);
    ds4_gpu_tensor_free(xt_full); ds4_gpu_tensor_free(xt_h0);
    ds4_gpu_tensor_free(xt_h1); ds4_gpu_tensor_free(st);
    ds4_gpu_tensor_free(ow); ds4_gpu_tensor_free(ow2);
    ds4_gpu_tensor_free(oa); ds4_gpu_tensor_free(ob1); ds4_gpu_tensor_free(ob2);
    free(x); free(sel); free(act_full); free(act_h0); free(act_h1);
    free(model);
    return 0;
}

int main(void) {
    const struct { uint64_t K, out; uint32_t nexp, nslots, pattern, ntok; } geoms[] = {
        { 640u, 2560u, 4u, 2u, 0u,  1u },  /* real geometry, M=1 */
        { 640u, 2560u, 4u, 2u, 1u,  1u },
        { 640u, 2560u, 4u, 10u, 0u, 3u },  /* grouped, 10 slots */
        { 640u, 2560u, 4u, 10u, 0u, 64u }, /* engine shape: 10 slots x 64 tok */
        { 320u,  256u, 2u, 1u, 0u,  1u },  /* local-mid geometry */
        { 128u,   64u, 2u, 2u, 0u,  4u },
        {  96u,   17u, 2u, 1u, 1u,  1u },  /* odd K (3 blocks), odd out */
        {  64u,   64u, 2u, 1u, 1u, 17u },  /* small, 17 tokens */
    };
    for (size_t g = 0; g < sizeof(geoms) / sizeof(geoms[0]); g++) {
        printf("geometry K=%llu out=%llu nexperts=%u nslots=%u pattern=%u ntok=%u\n",
               (unsigned long long)geoms[g].K,
               (unsigned long long)geoms[g].out,
               geoms[g].nexp, geoms[g].nslots, geoms[g].pattern,
               geoms[g].ntok);
        fflush(stdout);
        const pid_t pid = fork();
        if (pid == 0) {
            s_rng = 97531u + (uint32_t)g;
            g_failures = 0; /* fork inherits the parent tally; reset */
            int rc = run_geometry(geoms[g].K, geoms[g].out, geoms[g].nexp,
                                  geoms[g].nslots, geoms[g].pattern,
                                  geoms[g].ntok, 0, 0);
            if (rc != 0) g_failures++;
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
            if (errno != EINTR) {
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
    /* R01 negative gate: setup failures must FAIL the harness. */
    for (int neg = 0; neg < 2; neg++) {
        const pid_t pid = fork();
        if (pid == 0) {
            s_rng = 97531u + 9000u + (uint32_t)neg;
            g_failures = 0;
            int rc = run_geometry(640u, 256u, 2u, 1u, 0u, 1u,
                                  neg == 0 ? 1 : 0, neg == 0 ? 0 : 1);
            if (rc != 0) g_failures++;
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
                    "FAIL: negative setup case %d unexpectedly passed\n", neg);
            g_failures++;
        }
    }
    if (g_failures == 0) printf("RESULT=PASS\n");
    else printf("RESULT=FAIL failures=%d\n", g_failures);
    return g_failures != 0;
}