/* test_kslice.c — local repro of the decode shared-expert kslice x-window
 * bug (pair run 2026-08-17): the shared-down kslice call passes
 * x_elem_off=0 for BOTH ranks while shared_mid is the full buffer; rank 1
 * (k_off=half) must read x[half..full), i.e. x_elem_off = k_off.
 *
 * GPU-vs-GPU: matmul_q8_0_tensor(full) must equal
 *   kslice(k_off=0,   x_off=0)   + kslice(k_off=half, x_off=half)  [FIXED]
 * within fp re-association, while
 *   kslice(k_off=0,   x_off=0)   + kslice(k_off=half, x_off=0)     [BUG]
 * diverges.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include "ds4_gpu.h"

static uint32_t s_rng = 12345;
static uint32_t rng_next(void) { s_rng = s_rng * 1103515245u + 12345u; return s_rng >> 8; }
static uint16_t f32_to_f16(float v) {
    uint32_t u; memcpy(&u, &v, 4);
    int s = (u >> 16) & 1, e = (u >> 23) & 0xff, m = u & 0x7fffff;
    if (e == 0xff) return (uint16_t)((s << 15) | 0x7c00 | (m ? 1 : 0));
    e = e - 127 + 15; if (e >= 0x1f) return (uint16_t)((s << 15) | 0x7c00);
    if (e <= 0) { e = 1 - e; m >>= e; if (m == 0) e = 0; }
    return (uint16_t)((s << 15) | (e << 10) | ((m + 0x1000u) >> 13));
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static double median7(double v[7]) {
    for (int i = 0; i < 7; i++)
        for (int j = i + 1; j < 7; j++)
            if (v[j] < v[i]) {
                const double t = v[i]; v[i] = v[j]; v[j] = t;
            }
    return v[3];
}

static int qsa_tail_dispatch(ds4_gpu_tensor *out, const void *model,
                             uint64_t model_size, uint64_t k_off,
                             uint64_t x_stride, const ds4_gpu_tensor *x,
                             uint32_t n_tok) {
    if (x_stride == 3072u)
        return ds4_gpu_matmul_q8_0_kslice_compact_batch_tensor(
            out, model, model_size, 0, 6144u, k_off, 3072u, 2560u, x, n_tok);
    return ds4_gpu_matmul_q8_0_kslice_batch_tensor(
        out, model, model_size, 0, 6144u, k_off, 3072u, 2560u, x, n_tok);
}

static int qsa_tail_case(uint32_t n_tok, uint64_t k_off,
                         uint64_t x_stride, int force_4x12) {
    const uint64_t full_in = 6144u, k_cnt = 3072u, out_dim = 2560u;
    const uint64_t row_bytes = full_in / 32u * 34u;
    const uint64_t weight_bytes = out_dim * row_bytes;
    const uint64_t x_bytes = (uint64_t)n_tok * x_stride * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_tok * out_dim * sizeof(float);
    static void *model;
    if (!model) {
        if (posix_memalign(&model, 4096, weight_bytes) != 0 || !model)
            return 0;
        uint8_t *w = model;
        for (uint64_t i = 0; i < weight_bytes; i++)
            w[i] = (uint8_t)((i * 17u + (i >> 8) * 3u) & 0xffu);
        for (uint64_t b = 0; b < weight_bytes / 34u; b++) {
            const uint16_t d = f32_to_f16(0.0125f + 0.0005f * (float)(b % 31u));
            memcpy(w + b * 34u, &d, sizeof(d));
        }
        if (ds4_gpu_set_model_map(model, weight_bytes) != 1) return 0;
    }
    float *x_host = malloc((size_t)x_bytes);
    uint8_t *base = malloc((size_t)out_bytes + 64u);
    uint8_t *got = malloc((size_t)out_bytes + 64u);
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(x_bytes);
    ds4_gpu_tensor *ref = ds4_gpu_tensor_alloc(out_bytes + 64u);
    ds4_gpu_tensor *opt = ds4_gpu_tensor_alloc(out_bytes + 64u);
    if (!x_host || !base || !got || !xt || !ref || !opt) goto fail;
    for (uint64_t i = 0; i < (uint64_t)n_tok * x_stride; i++)
        x_host[i] = sinf((float)(i + k_off) * 0.0011f) * 0.15f;
    if (ds4_gpu_tensor_write(xt, 0, x_host, x_bytes) != 1) goto fail;
    free(x_host); x_host = NULL;

    const char *old_kt = getenv("DS4_QWEN_EXPERIMENTAL_Q8_KSLICE_TOKTILE");
    const char *old_rr = getenv("DS4_QWEN_Q8_KSLICE_TOKTILE_RR");
    const char *old_tr = getenv("DS4_QWEN_Q8_KSLICE_TOKTILE_TR");
    char *save_kt = old_kt ? strdup(old_kt) : NULL;
    char *save_rr = old_rr ? strdup(old_rr) : NULL;
    char *save_tr = old_tr ? strdup(old_tr) : NULL;
    if ((old_kt && !save_kt) || (old_rr && !save_rr) ||
        (old_tr && !save_tr)) goto restore_fail;

    /* M17's prior production path is the scalar kernel; M83's prior path is
     * the token tile at its default 3x16 geometry. */
    if (n_tok == 17u) {
        setenv("DS4_QWEN_EXPERIMENTAL_Q8_KSLICE_TOKTILE", "0", 1);
        unsetenv("DS4_QWEN_Q8_KSLICE_TOKTILE_RR");
        unsetenv("DS4_QWEN_Q8_KSLICE_TOKTILE_TR");
    } else {
        unsetenv("DS4_QWEN_EXPERIMENTAL_Q8_KSLICE_TOKTILE");
        setenv("DS4_QWEN_Q8_KSLICE_TOKTILE_RR", "3", 1);
        setenv("DS4_QWEN_Q8_KSLICE_TOKTILE_TR", "16", 1);
    }
    memset(base, 0, (size_t)out_bytes);
    memset(base + out_bytes, 0xa5, 64u);
    memset(got, 0, (size_t)out_bytes);
    memset(got + out_bytes, 0xa5, 64u);
    if (ds4_gpu_tensor_write(ref, 0, base, out_bytes + 64u) != 1 ||
        ds4_gpu_tensor_write(opt, 0, got, out_bytes + 64u) != 1)
        goto restore_fail;
    if (ds4_gpu_begin_commands() != 1) goto restore_fail;
    int ref_ok = qsa_tail_dispatch(ref, model, weight_bytes, k_off,
                                   x_stride, xt, n_tok);
    if (ds4_gpu_end_commands() != 1 || ref_ok != 1) goto restore_fail;
    if (ds4_gpu_tensor_read(ref, 0, base, out_bytes + 64u) != 1)
        goto restore_fail;

    unsetenv("DS4_QWEN_EXPERIMENTAL_Q8_KSLICE_TOKTILE");
    if (force_4x12 && x_stride != k_cnt) {
        setenv("DS4_QWEN_Q8_KSLICE_TOKTILE_RR", "4", 1);
        setenv("DS4_QWEN_Q8_KSLICE_TOKTILE_TR", "12", 1);
    } else {
        unsetenv("DS4_QWEN_Q8_KSLICE_TOKTILE_RR");
        unsetenv("DS4_QWEN_Q8_KSLICE_TOKTILE_TR");
    }
    if (ds4_gpu_begin_commands() != 1) goto restore_fail;
    int opt_ok = qsa_tail_dispatch(opt, model, weight_bytes, k_off,
                                   x_stride, xt, n_tok);
    if (ds4_gpu_end_commands() != 1 || opt_ok != 1) goto restore_fail;
    if (ds4_gpu_tensor_read(opt, 0, got, out_bytes + 64u) != 1)
        goto restore_fail;
    if (memcmp(base, got, (size_t)out_bytes + 64u) != 0) {
        fprintf(stderr, "qsa tail M=%u k_off=%llu x_stride=%llu: candidate differs from production baseline\n",
                n_tok, (unsigned long long)k_off,
                (unsigned long long)x_stride);
        goto restore_fail;
    }

    /* Timed wrapper A/B (pipeline creation and upload excluded), alternating
     * seven pairs after warmup. This decides promotion on the real wrapper. */
    double baseline_ms[7], candidate_ms[7];
    for (int warm = 0; warm < 2; warm++) {
        for (int arm = 0; arm < 2; arm++) {
            const int candidate = arm != 0;
            if (candidate) {
                unsetenv("DS4_QWEN_EXPERIMENTAL_Q8_KSLICE_TOKTILE");
                if (force_4x12 && x_stride != k_cnt) {
                    setenv("DS4_QWEN_Q8_KSLICE_TOKTILE_RR", "4", 1);
                    setenv("DS4_QWEN_Q8_KSLICE_TOKTILE_TR", "12", 1);
                } else {
                    unsetenv("DS4_QWEN_Q8_KSLICE_TOKTILE_RR");
                    unsetenv("DS4_QWEN_Q8_KSLICE_TOKTILE_TR");
                }
            } else if (n_tok == 17u) {
                setenv("DS4_QWEN_EXPERIMENTAL_Q8_KSLICE_TOKTILE", "0", 1);
            } else {
                setenv("DS4_QWEN_Q8_KSLICE_TOKTILE_RR", "3", 1);
                setenv("DS4_QWEN_Q8_KSLICE_TOKTILE_TR", "16", 1);
            }
            if (ds4_gpu_begin_commands() != 1) goto restore_fail;
            const int ok = qsa_tail_dispatch(candidate ? opt : ref, model,
                                             weight_bytes, k_off, x_stride,
                                             xt, n_tok);
            const int end_ok = ds4_gpu_end_commands();
            if (ok != 1 || end_ok != 1) goto restore_fail;
        }
    }
    for (int rep = 0; rep < 7; rep++) {
        for (int step = 0; step < 2; step++) {
            const int candidate = ((rep & 1) == 0) ? step == 0 : step == 1;
            if (candidate) {
                unsetenv("DS4_QWEN_EXPERIMENTAL_Q8_KSLICE_TOKTILE");
                if (force_4x12 && x_stride != k_cnt) {
                    setenv("DS4_QWEN_Q8_KSLICE_TOKTILE_RR", "4", 1);
                    setenv("DS4_QWEN_Q8_KSLICE_TOKTILE_TR", "12", 1);
                } else {
                    unsetenv("DS4_QWEN_Q8_KSLICE_TOKTILE_RR");
                    unsetenv("DS4_QWEN_Q8_KSLICE_TOKTILE_TR");
                }
            } else if (n_tok == 17u) {
                setenv("DS4_QWEN_EXPERIMENTAL_Q8_KSLICE_TOKTILE", "0", 1);
            } else {
                setenv("DS4_QWEN_Q8_KSLICE_TOKTILE_RR", "3", 1);
                setenv("DS4_QWEN_Q8_KSLICE_TOKTILE_TR", "16", 1);
            }
            const double t0 = now_ms();
            if (ds4_gpu_begin_commands() != 1) goto restore_fail;
            const int ok = qsa_tail_dispatch(candidate ? opt : ref, model,
                                             weight_bytes, k_off, x_stride,
                                             xt, n_tok);
            const int end_ok = ds4_gpu_end_commands();
            const double elapsed = now_ms() - t0;
            if (ok != 1 || end_ok != 1) goto restore_fail;
            if (candidate) candidate_ms[rep] = elapsed;
            else baseline_ms[rep] = elapsed;
        }
    }
    {
        const double b = median7(baseline_ms), c = median7(candidate_ms);
        printf("QSA_KSLICE_WRAPPER M=%u k_off=%llu x_stride=%llu baseline_ms=%.6f candidate_4x12_ms=%.6f speedup=%.4f\n",
               n_tok, (unsigned long long)k_off,
               (unsigned long long)x_stride, b, c, b / c);
    }

    if (old_kt && save_kt) setenv("DS4_QWEN_EXPERIMENTAL_Q8_KSLICE_TOKTILE", save_kt, 1);
    else unsetenv("DS4_QWEN_EXPERIMENTAL_Q8_KSLICE_TOKTILE");
    if (old_rr && save_rr) setenv("DS4_QWEN_Q8_KSLICE_TOKTILE_RR", save_rr, 1);
    else unsetenv("DS4_QWEN_Q8_KSLICE_TOKTILE_RR");
    if (old_tr && save_tr) setenv("DS4_QWEN_Q8_KSLICE_TOKTILE_TR", save_tr, 1);
    else unsetenv("DS4_QWEN_Q8_KSLICE_TOKTILE_TR");
    free(save_kt); free(save_rr); free(save_tr);
    free(x_host); free(base); free(got);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ref); ds4_gpu_tensor_free(opt);
    return 1;

restore_fail:
    if (old_kt && save_kt) setenv("DS4_QWEN_EXPERIMENTAL_Q8_KSLICE_TOKTILE", save_kt, 1);
    else unsetenv("DS4_QWEN_EXPERIMENTAL_Q8_KSLICE_TOKTILE");
    if (old_rr && save_rr) setenv("DS4_QWEN_Q8_KSLICE_TOKTILE_RR", save_rr, 1);
    else unsetenv("DS4_QWEN_Q8_KSLICE_TOKTILE_RR");
    if (old_tr && save_tr) setenv("DS4_QWEN_Q8_KSLICE_TOKTILE_TR", save_tr, 1);
    else unsetenv("DS4_QWEN_Q8_KSLICE_TOKTILE_TR");
    free(save_kt); free(save_rr); free(save_tr);
fail:
    free(x_host); free(base); free(got);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ref); ds4_gpu_tensor_free(opt);
    return 0;
}

int main(void) {
    const uint64_t full_in = 2048;
    const uint64_t out_dim = 512;
    const uint64_t k_cnt = full_in / 2;
    const uint64_t blocks = full_in / 32;
    const uint64_t row_bytes = blocks * 34;
    const uint64_t wbytes = out_dim * row_bytes;

    void *model = NULL;
    posix_memalign(&model, 4096, wbytes);
    if (!model) { printf("alloc fail\n"); return 2; }
    uint8_t *w = model;
    for (uint64_t i = 0; i < wbytes; i++) w[i] = (uint8_t)rng_next();
    for (uint64_t b = 0; b < blocks * out_dim; b++) {
        const uint16_t d = f32_to_f16(0.1f * (1.0f + (float)(b % 7)));
        w[b * 34u] = (uint8_t)(d & 0xff); w[b * 34u + 1u] = (uint8_t)(d >> 8);
    }

    float *x = malloc(full_in * sizeof(float));
    for (uint64_t i = 0; i < full_in; i++)
        x[i] = ((float)(int)(rng_next() % 200) - 100.0f) / 50.0f;

    if (!ds4_gpu_init()) { printf("gpu init failed\n"); return 2; }
    if (ds4_gpu_set_model_map(model, wbytes) != 1) { printf("set_model_map failed\n"); return 2; }

    ds4_gpu_tensor *xt, *ot0, *ot1f, *ot1b, *otfull;
    xt    = ds4_gpu_tensor_alloc(full_in * 4);
    ot0   = ds4_gpu_tensor_alloc(out_dim * 4);
    ot1f  = ds4_gpu_tensor_alloc(out_dim * 4);
    ot1b  = ds4_gpu_tensor_alloc(out_dim * 4);
    otfull= ds4_gpu_tensor_alloc(out_dim * 4);
    if (!xt || !ot0 || !ot1f || !ot1b || !otfull) { printf("tensor alloc fail\n"); return 2; }
    ds4_gpu_tensor_write(xt, 0, x, full_in * 4);

    /* This buffer contains exactly the number of bytes the old guard
     * mistakenly compared with an F32 element count (one quarter of the
     * required input span). The API must reject it before dispatch. */
    ds4_gpu_tensor *short_x = ds4_gpu_tensor_alloc(k_cnt);
    if (!short_x) { printf("short kslice guard tensor alloc fail\n"); return 2; }
    const int short_result = ds4_gpu_matmul_q8_0_kslice_tensor(
        ot0, model, wbytes, 0, full_in, 0, k_cnt, out_dim, short_x, 0);
    printf("Q8_0 kslice undersized F32 input: %s\n",
           short_result == 0 ? "rejected before dispatch" : "FAIL accepted");
    ds4_gpu_tensor_free(short_x);
    if (short_result != 0) {
        ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ot0);
        ds4_gpu_tensor_free(ot1f); ds4_gpu_tensor_free(ot1b);
        ds4_gpu_tensor_free(otfull);
        ds4_gpu_cleanup(); free(model); free(x);
        return 1;
    }

    ds4_gpu_begin_commands();
    ds4_gpu_matmul_q8_0_tensor(otfull, model, wbytes, 0, full_in, out_dim, xt, 1);
    ds4_gpu_matmul_q8_0_kslice_tensor(ot0, model, wbytes, 0, full_in, 0, k_cnt, out_dim, xt, 0);
    /* FIXED rank1: x_elem_off = k_off */
    ds4_gpu_matmul_q8_0_kslice_tensor(ot1f, model, wbytes, 0, full_in, k_cnt, k_cnt, out_dim, xt, k_cnt);
    /* BUG rank1: x_elem_off = 0 (current ds4.c:25018 behaviour) */
    ds4_gpu_matmul_q8_0_kslice_tensor(ot1b, model, wbytes, 0, full_in, k_cnt, k_cnt, out_dim, xt, 0);
    ds4_gpu_end_commands();

    float g0[out_dim], g1f[out_dim], g1b[out_dim], gfull[out_dim];
    ds4_gpu_tensor_read(ot0, 0, g0, out_dim * 4);
    ds4_gpu_tensor_read(ot1f, 0, g1f, out_dim * 4);
    ds4_gpu_tensor_read(ot1b, 0, g1b, out_dim * 4);
    ds4_gpu_tensor_read(otfull, 0, gfull, out_dim * 4);

    double maxe_fix = 0, maxe_bug = 0, maxe_h1f_h1b = 0;
    for (uint64_t r = 0; r < out_dim; r++) {
        double a;
        a = fabs((double)(g0[r] + g1f[r]) - gfull[r]); if (a > maxe_fix) maxe_fix = a;
        a = fabs((double)(g0[r] + g1b[r]) - gfull[r]); if (a > maxe_bug) maxe_bug = a;
        a = fabs((double)g1f[r] - g1b[r]); if (a > maxe_h1f_h1b) maxe_h1f_h1b = a;
    }
    printf("maxerr |g1f - g1b| (x_off aplicado?): %.3e\n", maxe_h1f_h1b);
    if (maxe_h1f_h1b < 1e-20) {
        printf("NOTE: x_elem_off NAO aplicado pelo shader (g1f == g1b)\n");
        printf("  g1f[0]=%g g1b[0]=%g gfull[0]=%g g0[0]=%g\n", g1f[0], g1b[0], gfull[0], g0[0]);
    }

    /* Production-wrapper validation for the audited QSA tail geometry.
     * M17 compares the promoted token tile with the previous scalar path;
     * M83 compares 4x12 with the previous 3x16 tile. Both compact K windows
     * are checked for exact output and timed through the real wrapper. */
    int qsa_tail_ok = 1;
    qsa_tail_ok &= qsa_tail_case(17u, 0u, 3072u, 0);
    qsa_tail_ok &= qsa_tail_case(17u, 3072u, 3072u, 0);
    qsa_tail_ok &= qsa_tail_case(33u, 0u, 3072u, 0);
    qsa_tail_ok &= qsa_tail_case(33u, 3072u, 3072u, 0);
    qsa_tail_ok &= qsa_tail_case(33u, 3072u, 6144u, 1);
    qsa_tail_ok &= qsa_tail_case(65u, 0u, 3072u, 0);
    qsa_tail_ok &= qsa_tail_case(65u, 3072u, 3072u, 0);
    qsa_tail_ok &= qsa_tail_case(65u, 3072u, 6144u, 1);
    qsa_tail_ok &= qsa_tail_case(83u, 0u, 3072u, 0);
    qsa_tail_ok &= qsa_tail_case(83u, 3072u, 3072u, 0);
    if (!qsa_tail_ok)
        fprintf(stderr, "QSA K-slice tail wrapper validation FAILED\n");
    printf("maxerr full vs r0+r1(x_off=half) [FIX]: %.3e  %s\n", maxe_fix,
           maxe_fix < 1e-2 ? "OK" : "FAIL");
    printf("maxerr full vs r0+r1(x_off=0)    [BUG]: %.3e  %s\n", maxe_bug,
           maxe_bug >= 1e-2 ? "BUG REPRODUCED" : "no diff (unexpected)");

    /* --- Lane-write side of the same pair bug (2026-08-17) ---
     * The decode TP lane-slice calls the fused shared gate/up/swiglu with
     * out_dim = half and the WEIGHT base shifted to the rank's half, but
     * the shader writes gate/up/mid from the tensor base.  Rank 1 must
     * hand the kernel lane-VIEWS (mid at byte lane_off) so the half lands
     * where the down k-slice (x_elem_off = k_off) reads it.  Validate the
     * recipe: full = kslice(down, k_off=0,  x_off=0,  x=mid_lane0)
     *                + kslice(down, k_off=half,x_off=half,x=mid_lane1)
     * == full down matvec over the full intermediate, within fp assoc. */
    const uint64_t in_dim = 1024;      /* n_embd (multiple of 32) */
    const uint64_t shared_dim = 2048;  /* full shared intermediate */
    const uint64_t down_out = 512;     /* n_embd of the down output */
    const uint64_t half = shared_dim / 2;
    const float    clamp = 30.0f;      /* DS4F swiglu_clamp_exp */
    const uint32_t ds4_tensor_q8_0 = 8;
    const uint64_t in_blocks = in_dim / 32;
    const uint64_t sh_row_b = in_blocks * 34;               /* gate/up row bytes */
    const uint64_t sh_wbytes = shared_dim * sh_row_b;       /* gate == up bytes */
    const uint64_t down_blocks = shared_dim / 32;
    const uint64_t down_row_b = down_blocks * 34;
    const uint64_t down_wbytes = down_out * down_row_b;
    const uint64_t model_wbytes = sh_wbytes * 2 + down_wbytes;

    void *lane_model = NULL;
    posix_memalign(&lane_model, 4096, model_wbytes);
    if (!lane_model) { printf("lane alloc fail\n"); return 2; }
    uint8_t *lw = lane_model;
    for (uint64_t i = 0; i < model_wbytes; i++) lw[i] = (uint8_t)rng_next();
    /* set a finite f16 scale on every Q8_0 block: gate + up rows
     * (shared_dim*in_blocks each) + down rows (down_out*down_blocks). */
    const uint64_t n_blocks = shared_dim * in_blocks * 2 + down_out * down_blocks;
    for (uint64_t b = 0; b < n_blocks; b++) {
        const uint16_t d = f32_to_f16(0.1f * (1.0f + (float)(b % 7)));
        lw[b * 34u] = (uint8_t)(d & 0xff); lw[b * 34u + 1u] = (uint8_t)(d >> 8);
    }
    float *lx = malloc(in_dim * sizeof(float));
    for (uint64_t i = 0; i < in_dim; i++)
        lx[i] = ((float)(int)(rng_next() % 200) - 100.0f) / 50.0f;
    (void)ds4_tensor_q8_0;

    ds4_gpu_tensor *lxt    = ds4_gpu_tensor_alloc(in_dim * 4);
    ds4_gpu_tensor *mid_ref= ds4_gpu_tensor_alloc(shared_dim * 4);/* full ref */
    ds4_gpu_tensor *lanes  = ds4_gpu_tensor_alloc(shared_dim * 4);/* lane-half */
    ds4_gpu_tensor *shout_l= ds4_gpu_tensor_alloc(down_out * 4);
    ds4_gpu_tensor *shout_f= ds4_gpu_tensor_alloc(down_out * 4);
    ds4_gpu_tensor *sh_down= ds4_gpu_tensor_alloc(down_out * 4);
    if (!lxt || !mid_ref || !lanes || !shout_l || !shout_f || !sh_down) {
        printf("lane tensor alloc fail\n"); return 2;
    }
    ds4_gpu_tensor_write(lxt, 0, lx, in_dim * 4);

    /* model layout: [0, sh_wbytes) gate, [sh_wbytes, 2*sh_wbytes) up,
     * [2*sh_wbytes, +down_wbytes) down */
    const uint64_t g_off = 0;
    const uint64_t u_off = sh_wbytes;
    const uint64_t d_off = 2 * sh_wbytes;

    if (ds4_gpu_set_model_map(lane_model, model_wbytes) != 1) {
        printf("lane set_model_map failed\n");
        return 2;
    }
    ds4_gpu_begin_commands();
    /* full intermediate (single-node shape), untouched reference */
    ds4_gpu_shared_gate_up_swiglu_q8_0_tensor(mid_ref, mid_ref, mid_ref,
                                              lane_model, model_wbytes,
                                              g_off, u_off, in_dim, shared_dim,
                                              lxt, clamp);
    /* rank0 lane: weights base, out_dim=half -> lanes[0..half) */
    ds4_gpu_tensor *lv0 = ds4_gpu_tensor_view(lanes, 0, half * 4);
    /* rank1 lane: weights base shifted by half*sh_row_b, out_dim=half; the
     * VIEW is at byte half*4 so the half lands at the lane the down k-slice
     * reads (the FIXED layout; the bug wrote it at byte 0). */
    ds4_gpu_tensor *lv1 = ds4_gpu_tensor_view(lanes, half * 4, half * 4);
    if (!lv0 || !lv1) { printf("lane view alloc fail\n"); return 2; }
    ds4_gpu_shared_gate_up_swiglu_q8_0_tensor(lv0, lv0, lv0,
                                              lane_model, model_wbytes,
                                              g_off, u_off, in_dim, half,
                                              lxt, clamp);
    ds4_gpu_shared_gate_up_swiglu_q8_0_tensor(lv1, lv1, lv1,
                                              lane_model, model_wbytes,
                                              g_off + half * sh_row_b,
                                              u_off + half * sh_row_b,
                                              in_dim, half, lxt, clamp);
    ds4_gpu_tensor_free(lv0);
    ds4_gpu_tensor_free(lv1);
    /* full down matvec over the reference intermediate */
    ds4_gpu_matmul_q8_0_tensor(sh_down, lane_model, model_wbytes, d_off,
                               shared_dim, down_out, mid_ref, 1);
    /* lane reconstruction: kslice(k_off=0,  x_off=0,  x=lanes) */
    ds4_gpu_matmul_q8_0_kslice_tensor(shout_l, lane_model, model_wbytes, d_off,
                                      shared_dim, 0, half, down_out, lanes, 0);
    /* + kslice(k_off=half, x_off=half, x=lanes) */
    ds4_gpu_matmul_q8_0_kslice_tensor(shout_f, lane_model, model_wbytes, d_off,
                                      shared_dim, half, half, down_out, lanes, half);
    ds4_gpu_end_commands();

    float lmr[shared_dim], lml[shared_dim];
    float ls[down_out], lsf[down_out], lsd[down_out];
    ds4_gpu_tensor_read(mid_ref, 0, lmr, shared_dim * 4);
    ds4_gpu_tensor_read(lanes, 0, lml, shared_dim * 4);
    ds4_gpu_tensor_read(shout_l, 0, ls, down_out * 4);
    ds4_gpu_tensor_read(shout_f, 0, lsf, down_out * 4);
    ds4_gpu_tensor_read(sh_down, 0, lsd, down_out * 4);

    double me_lane0 = 0, me_lane1 = 0, me_shared = 0;
    for (uint64_t r = 0; r < shared_dim; r++) {
        double a;
        a = fabs((double)lml[r] - lmr[r]);
        if (r < half) { if (a > me_lane0) me_lane0 = a; }
        else          { if (a > me_lane1) me_lane1 = a; }
    }
    for (uint64_t r = 0; r < down_out; r++) {
        double a = fabs((double)(ls[r] + lsf[r]) - lsd[r]); if (a > me_shared) me_shared = a;
    }
    double maxabs_down = 0, maxabs_mid = 0;
    for (uint64_t r = 0; r < down_out; r++)
        if (fabs((double)lsd[r]) > maxabs_down) maxabs_down = fabs((double)lsd[r]);
    for (uint64_t r = 0; r < shared_dim; r++)
        if (fabs((double)lmr[r]) > maxabs_mid) maxabs_mid = fabs((double)lmr[r]);
    const double tol_lane = maxabs_mid * 1e-6;  /* lane mid: exact-ish */
    const double tol_shared = maxabs_down * 1e-4; /* down: fp re-assoc rel */
    printf("lane0 mid vs full[0..half):        %.3e  %s\n", me_lane0,
           me_lane0 <= tol_lane ? "OK" : "FAIL");
    printf("lane1 mid vs full[half..full):     %.3e  %s\n", me_lane1,
           me_lane1 <= tol_lane ? "OK" : "FAIL");
    printf("shared out r0+lane1 vs full matvec: %.3e (rel %.2e)  %s\n", me_shared,
           maxabs_down ? me_shared / maxabs_down : 0.0,
           me_shared <= tol_shared ? "OK" : "FAIL");

    /* --- P3 (AUDIT-2026-08-18 I2): batch k-window matmul for the prefill
     * dense TP out-split. out[n_tok][out_dim] = W[out_dim][in_dim] @
     * x[n_tok][in_dim]; each rank computes its k-window CONTRACTION partial
     * (reads only half the W columns) and the gate combine sums the ranks:
     *   kslice(k_off=0)  + kslice(k_off=half)  ==  full matmul  (fp assoc)
     * x is the full [n_tok][in_dim] row tensor (stride = in_dim). */
    {
        const uint64_t bin_dim = 1024, bout = 256, btok = 17;
        const uint64_t bhalf = bin_dim / 2;
        const uint64_t bblocks = bin_dim / 32;
        const uint64_t brow_b = bblocks * 34;
        const uint64_t bwbytes = bout * brow_b;
        void *bmodel = NULL;
        posix_memalign(&bmodel, 4096, bwbytes);
        if (!bmodel) { printf("batch alloc fail\n"); return 2; }
        uint8_t *bw = bmodel;
        for (uint64_t i = 0; i < bwbytes; i++) bw[i] = (uint8_t)rng_next();
        for (uint64_t b = 0; b < bblocks * bout; b++) {
            const uint16_t d = f32_to_f16(0.1f * (1.0f + (float)(b % 11)));
            bw[b * 34u] = (uint8_t)(d & 0xff); bw[b * 34u + 1u] = (uint8_t)(d >> 8);
        }
        float *bx = malloc((uint64_t)btok * bin_dim * 4);
        for (uint64_t i = 0; i < (uint64_t)btok * bin_dim; i++)
            bx[i] = ((float)(int)(rng_next() % 200) - 100.0f) / 50.0f;
        if (!bx) { printf("batch x alloc fail\n"); return 2; }
        if (ds4_gpu_set_model_map(bmodel, bwbytes) != 1) {
            printf("batch set_model_map failed\n"); return 2;
        }
        ds4_gpu_tensor *bxt, *bo_full, *bo_a, *bo_b;
        bxt     = ds4_gpu_tensor_alloc((uint64_t)btok * bin_dim * 4);
        bo_full = ds4_gpu_tensor_alloc((uint64_t)btok * bout * 4);
        bo_a    = ds4_gpu_tensor_alloc((uint64_t)btok * bout * 4);
        bo_b    = ds4_gpu_tensor_alloc((uint64_t)btok * bout * 4);
        if (!bxt || !bo_full || !bo_a || !bo_b) { printf("batch tensor alloc fail\n"); return 2; }
        ds4_gpu_tensor_write(bxt, 0, bx, (uint64_t)btok * bin_dim * 4);
        ds4_gpu_begin_commands();
        if (ds4_gpu_matmul_q8_0_tensor(bo_full, bmodel, bwbytes, 0,
                                       bin_dim, bout, bxt, btok) != 1) {
            printf("batch full dispatch fail\n"); return 2;
        }
        if (ds4_gpu_matmul_q8_0_kslice_batch_tensor(bo_a, bmodel, bwbytes, 0,
                                                    bin_dim, 0, bhalf,
                                                    bout, bxt, btok) != 1 ||
            ds4_gpu_matmul_q8_0_kslice_batch_tensor(bo_b, bmodel, bwbytes, 0,
                                                    bin_dim, bhalf, bhalf,
                                                    bout, bxt, btok) != 1) {
            printf("batch kslice dispatch fail\n"); return 2;
        }
        ds4_gpu_end_commands();
        float *bgf = malloc((uint64_t)btok * bout * 4);
        float *bga = malloc((uint64_t)btok * bout * 4);
        float *bgb = malloc((uint64_t)btok * bout * 4);
        ds4_gpu_tensor_read(bo_full, 0, bgf, (uint64_t)btok * bout * 4);
        ds4_gpu_tensor_read(bo_a, 0, bga, (uint64_t)btok * bout * 4);
        ds4_gpu_tensor_read(bo_b, 0, bgb, (uint64_t)btok * bout * 4);
        double me_batch = 0, maxabs_batch = 0;
        for (uint64_t r = 0; r < (uint64_t)btok * bout; r++) {
            double a = fabs((double)(bga[r] + bgb[r]) - bgf[r]);
            if (a > me_batch) me_batch = a;
            if (fabs((double)bgf[r]) > maxabs_batch) maxabs_batch = fabs(bgf[r]);
        }
        const double tol_batch = maxabs_batch * 1e-4;
        printf("batch kslice full vs a+b (n_tok=%llu): %.3e (rel %.2e)  %s\n",
               (unsigned long long)btok, me_batch,
               maxabs_batch ? me_batch / maxabs_batch : 0.0,
               me_batch <= tol_batch ? "OK" : "FAIL");
        free(bx); free(bgf); free(bga); free(bgb); free(bmodel);
        if (me_batch > tol_batch) {
            ds4_gpu_cleanup(); free(lane_model); free(lx); free(model); free(x);
            return 1;
        }
    }

    /* --- P3 TILED batch kslice (OT-5.3-style): the KSPLIT shared expert
     * runs this for n_tok>=32. Same a+b == full reconstruction, but with
     * the tiled kernel on BOTH the full matmat (n_tok>=32 -> vk_matvec_
     * q8_0_tiled) and the kslice halves. --- */
    {
        const uint64_t tin_dim = 1024, tout = 256, ttok = 64;
        const uint64_t thalf = tin_dim / 2;
        const uint64_t tblocks = tin_dim / 32;
        const uint64_t trow_b = tblocks * 34;
        const uint64_t twbytes = tout * trow_b;
        void *tmodel = NULL;
        posix_memalign(&tmodel, 4096, twbytes);
        if (!tmodel) { printf("tiled batch alloc fail\n"); return 2; }
        uint8_t *tw = tmodel;
        for (uint64_t i = 0; i < twbytes; i++) tw[i] = (uint8_t)rng_next();
        for (uint64_t b = 0; b < tblocks * tout; b++) {
            const uint16_t d = f32_to_f16(0.1f * (1.0f + (float)(b % 7)));
            tw[b * 34u] = (uint8_t)(d & 0xff); tw[b * 34u + 1u] = (uint8_t)(d >> 8);
        }
        float *tx = malloc((uint64_t)ttok * tin_dim * 4);
        for (uint64_t i = 0; i < (uint64_t)ttok * tin_dim; i++)
            tx[i] = ((float)(int)(rng_next() % 200) - 100.0f) / 50.0f;
        if (!tx) { printf("tiled batch x alloc fail\n"); return 2; }
        if (ds4_gpu_set_model_map(tmodel, twbytes) != 1) {
            printf("tiled batch set_model_map failed\n"); return 2;
        }
        ds4_gpu_tensor *txt, *to_full, *to_a, *to_b;
        txt     = ds4_gpu_tensor_alloc((uint64_t)ttok * tin_dim * 4);
        to_full = ds4_gpu_tensor_alloc((uint64_t)ttok * tout * 4);
        to_a    = ds4_gpu_tensor_alloc((uint64_t)ttok * tout * 4);
        to_b    = ds4_gpu_tensor_alloc((uint64_t)ttok * tout * 4);
        if (!txt || !to_full || !to_a || !to_b) { printf("tiled batch tensor alloc fail\n"); return 2; }
        ds4_gpu_tensor_write(txt, 0, tx, (uint64_t)ttok * tin_dim * 4);
        ds4_gpu_begin_commands();
        if (ds4_gpu_matmul_q8_0_tensor(to_full, tmodel, twbytes, 0,
                                       tin_dim, tout, txt, ttok) != 1) {
            printf("tiled full dispatch fail\n"); return 2;
        }
        if (ds4_gpu_matmul_q8_0_kslice_batch_tensor(to_a, tmodel, twbytes, 0,
                                                    tin_dim, 0, thalf,
                                                    tout, txt, ttok) != 1 ||
            ds4_gpu_matmul_q8_0_kslice_batch_tensor(to_b, tmodel, twbytes, 0,
                                                    tin_dim, thalf, thalf,
                                                    tout, txt, ttok) != 1) {
            printf("tiled kslice dispatch fail\n"); return 2;
        }
        ds4_gpu_end_commands();
        float *tgf = malloc((uint64_t)ttok * tout * 4);
        float *tga = malloc((uint64_t)ttok * tout * 4);
        float *tgb = malloc((uint64_t)ttok * tout * 4);
        ds4_gpu_tensor_read(to_full, 0, tgf, (uint64_t)ttok * tout * 4);
        ds4_gpu_tensor_read(to_a, 0, tga, (uint64_t)ttok * tout * 4);
        ds4_gpu_tensor_read(to_b, 0, tgb, (uint64_t)ttok * tout * 4);
        double me_tile = 0, maxabs_tile = 0;
        for (uint64_t r = 0; r < (uint64_t)ttok * tout; r++) {
            double a = fabs((double)(tga[r] + tgb[r]) - tgf[r]);
            if (a > me_tile) me_tile = a;
            if (fabs((double)tgf[r]) > maxabs_tile) maxabs_tile = fabs(tgf[r]);
        }
        const double tol_tile = maxabs_tile * 1e-4;
        printf("tiled kslice full vs a+b (n_tok=%llu): %.3e (rel %.2e)  %s\n",
               (unsigned long long)ttok, me_tile,
               maxabs_tile ? me_tile / maxabs_tile : 0.0,
               me_tile <= tol_tile ? "OK" : "FAIL");
        free(tx); free(tgf); free(tga); free(tgb); free(tmodel);
        if (me_tile > tol_tile) {
            ds4_gpu_cleanup(); free(lane_model); free(lx); free(model); free(x);
            return 1;
        }
    }


    /* --- Compact-activation batch kslice (TP shared-expert split, 13/09):
     * each rank owns a compact [n_tok][half] intermediate plus its weight
     * k-window; compact(k_off=0) + compact(k_off=half) must equal the full
     * matmul within fp re-association, for both the scalar (n_tok=17) and
     * the tiled (n_tok=64) shader branches. --- */
    {
        const uint64_t cin_dim = 1024, cout = 256;
        const uint64_t chalf = cin_dim / 2;
        const uint64_t cblocks = cin_dim / 32;
        const uint64_t crow_b = cblocks * 34;
        const uint64_t cwbytes = cout * crow_b;
        void *cmodel = NULL;
        posix_memalign(&cmodel, 4096, cwbytes);
        if (!cmodel) { printf("compact alloc fail\n"); return 2; }
        uint8_t *cw = cmodel;
        for (uint64_t i = 0; i < cwbytes; i++) cw[i] = (uint8_t)rng_next();
        for (uint64_t b = 0; b < cblocks * cout; b++) {
            const uint16_t d = f32_to_f16(0.1f * (1.0f + (float)(b % 7)));
            cw[b * 34u] = (uint8_t)(d & 0xff);
            cw[b * 34u + 1u] = (uint8_t)(d >> 8);
        }
        int compact_bad = 0;
        if (ds4_gpu_set_model_map(cmodel, cwbytes) != 1) {
            printf("compact set_model_map failed\n"); return 2;
        }
        const uint64_t ctoks[2] = { 17, 64 };
        for (int ci = 0; ci < 2; ci++) {
            const uint64_t ctok = ctoks[ci];
            float *cx  = malloc(ctok * cin_dim * 4);
            float *cx0 = malloc(ctok * chalf * 4);
            float *cx1 = malloc(ctok * chalf * 4);
            for (uint64_t i = 0; i < ctok * cin_dim; i++)
                cx[i] = ((float)(int)(rng_next() % 200) - 100.0f) / 50.0f;
            for (uint64_t t = 0; t < ctok; t++) {
                memcpy(cx0 + t * chalf, cx + t * cin_dim, chalf * 4);
                memcpy(cx1 + t * chalf, cx + t * cin_dim + chalf, chalf * 4);
            }
            ds4_gpu_tensor *cxt = ds4_gpu_tensor_alloc(ctok * cin_dim * 4);
            ds4_gpu_tensor *cc0 = ds4_gpu_tensor_alloc(ctok * chalf * 4);
            ds4_gpu_tensor *cc1 = ds4_gpu_tensor_alloc(ctok * chalf * 4);
            ds4_gpu_tensor *co_f = ds4_gpu_tensor_alloc(ctok * cout * 4);
            ds4_gpu_tensor *co_a = ds4_gpu_tensor_alloc(ctok * cout * 4);
            ds4_gpu_tensor *co_b = ds4_gpu_tensor_alloc(ctok * cout * 4);
            if (!cxt || !cc0 || !cc1 || !co_f || !co_a || !co_b) {
                printf("compact tensor alloc fail\n"); return 2;
            }
            ds4_gpu_tensor_write(cxt, 0, cx, ctok * cin_dim * 4);
            ds4_gpu_tensor_write(cc0, 0, cx0, ctok * chalf * 4);
            ds4_gpu_tensor_write(cc1, 0, cx1, ctok * chalf * 4);
            /* Baseline arm: force the 2x32 tiled kslice so the token-tiled
             * comparison below is meaningful even if the caller exported
             * the new knob. */
            setenv("DS4_QWEN_EXPERIMENTAL_Q8_KSLICE_TOKTILE", "0", 1);
            ds4_gpu_begin_commands();
            const int okf = ds4_gpu_matmul_q8_0_tensor(
                co_f, cmodel, cwbytes, 0, cin_dim, cout, cxt, ctok);
            const int oka = ds4_gpu_matmul_q8_0_kslice_compact_batch_tensor(
                co_a, cmodel, cwbytes, 0, cin_dim, 0, chalf, cout, cc0, ctok);
            const int okb = ds4_gpu_matmul_q8_0_kslice_compact_batch_tensor(
                co_b, cmodel, cwbytes, 0, cin_dim, chalf, chalf, cout, cc1,
                ctok);
            ds4_gpu_end_commands();
            if (okf != 1 || oka != 1 || okb != 1) {
                printf("compact dispatch fail (tok=%llu)\n",
                       (unsigned long long)ctok);
                return 2;
            }
            float *gf = malloc(ctok * cout * 4);
            float *ga = malloc(ctok * cout * 4);
            float *gb = malloc(ctok * cout * 4);
            ds4_gpu_tensor_read(co_f, 0, gf, ctok * cout * 4);
            ds4_gpu_tensor_read(co_a, 0, ga, ctok * cout * 4);
            ds4_gpu_tensor_read(co_b, 0, gb, ctok * cout * 4);
            double me = 0, mx = 0;
            for (uint64_t r = 0; r < ctok * cout; r++) {
                double a = fabs((double)(ga[r] + gb[r]) - gf[r]);
                if (a > me) me = a;
                if (fabs((double)gf[r]) > mx) mx = fabs((double)gf[r]);
            }
            const double ctol = mx * 1e-4;
            printf("compact batch kslice full vs a+b (n_tok=%llu): %.3e "
                   "(rel %.2e)  %s\n",
                   (unsigned long long)ctok, me, mx ? me / mx : 0.0,
                   me <= ctol ? "OK" : "FAIL");
            if (me > ctol) compact_bad = 1;
            /* kslice token-tiled parity (audit #3 etapa 4 pendencia 1):
             * the RR x TR k-window must be bit-identical to the 2x32 tiled
             * kslice (same lane mapping/order/subgroupAdd tree). */
            {
                ds4_gpu_tensor *co_t0 =
                    ds4_gpu_tensor_alloc(ctok * cout * 4);
                ds4_gpu_tensor *co_t1 =
                    ds4_gpu_tensor_alloc(ctok * cout * 4);
                if (!co_t0 || !co_t1) {
                    printf("kt tensor alloc fail\n");
                    return 2;
                }
                setenv("DS4_QWEN_EXPERIMENTAL_Q8_KSLICE_TOKTILE", "1", 1);
                ds4_gpu_begin_commands();
                const int okt0 =
                    ds4_gpu_matmul_q8_0_kslice_compact_batch_tensor(
                        co_t0, cmodel, cwbytes, 0, cin_dim, 0, chalf, cout,
                        cc0, ctok);
                const int okt1 =
                    ds4_gpu_matmul_q8_0_kslice_compact_batch_tensor(
                        co_t1, cmodel, cwbytes, 0, cin_dim, chalf, chalf, cout,
                        cc1, ctok);
                ds4_gpu_end_commands();
                unsetenv("DS4_QWEN_EXPERIMENTAL_Q8_KSLICE_TOKTILE");
                float *gt0 = malloc(ctok * cout * 4);
                float *gt1 = malloc(ctok * cout * 4);
                const int rd = gt0 && gt1 &&
                    ds4_gpu_tensor_read(co_t0, 0, gt0, ctok * cout * 4) &&
                    ds4_gpu_tensor_read(co_t1, 0, gt1, ctok * cout * 4);
                const int kt_eq = rd && okt0 == 1 && okt1 == 1 &&
                    memcmp(ga, gt0, ctok * cout * 4) == 0 &&
                    memcmp(gb, gt1, ctok * cout * 4) == 0;
                printf("kslice toktile bit-exact vs tiled (n_tok=%llu): %s\n",
                       (unsigned long long)ctok, kt_eq ? "OK" : "FAIL");
                if (!kt_eq) compact_bad = 1;
                free(gt0); free(gt1);
                ds4_gpu_tensor_free(co_t0);
                ds4_gpu_tensor_free(co_t1);
            }
            free(cx); free(cx0); free(cx1); free(gf); free(ga); free(gb);
            ds4_gpu_tensor_free(cxt); ds4_gpu_tensor_free(cc0);
            ds4_gpu_tensor_free(cc1); ds4_gpu_tensor_free(co_f);
            ds4_gpu_tensor_free(co_a); ds4_gpu_tensor_free(co_b);
        }
        free(cmodel);
        if (compact_bad) {
            ds4_gpu_cleanup(); free(lane_model); free(lx);
            free(model); free(x);
            return 1;
        }
    }

#if 0
    /* Moved to tests/test_q5_kslice (fresh process): the model-arena reuse
     * across the earlier blocks of this suite left set_model_map with a
     * stale arena and the Q5_K dispatches read garbage.  The primitive
     * itself is validated there (full vs window vs partial sum). */
    /* --- Q5_K kslice (TP dense split: QSA attn_output is Q5_K): the full
     * matvec vs kslice(k_off=0) + kslice(k_off=half), within fp
     * re-association. --- */
    {
        const uint64_t q5_in = 2048, q5_out = 512;
        const uint64_t q5_half = q5_in / 2;
        /* The earlier blocks leave several model arenas registered; the
         * minimal Q5_K repro passes on a fresh state, so isolate this case
         * with a clean device/arena. */
        ds4_gpu_cleanup();
        if (!ds4_gpu_init()) { printf("q5 gpu reinit failed\n"); return 2; }
        const uint64_t q5_blocks = q5_in / 256u;
        const uint64_t q5_row_b = q5_blocks * 176u;
        const uint64_t q5_wbytes = q5_out * q5_row_b;
        void *q5model = NULL;
        posix_memalign(&q5model, 4096, q5_wbytes);
        if (!q5model) { printf("q5 alloc fail\n"); return 2; }
        uint8_t *qw = q5model;
        for (uint64_t i = 0; i < q5_wbytes; i++) qw[i] = (uint8_t)rng_next();
        for (uint64_t b = 0; b < q5_blocks * q5_out; b++) {
            const uint16_t d = f32_to_f16(0.05f * (1.0f + (float)(b % 5)));
            const uint16_t dm = f32_to_f16(0.01f * (1.0f + (float)(b % 3)));
            qw[b * 176u + 0u] = (uint8_t)(d & 0xff);
            qw[b * 176u + 1u] = (uint8_t)(d >> 8);
            qw[b * 176u + 2u] = (uint8_t)(dm & 0xff);
            qw[b * 176u + 3u] = (uint8_t)(dm >> 8);
        }
        float *qx = malloc(q5_in * sizeof(float));
        for (uint64_t i = 0; i < q5_in; i++)
            qx[i] = ((float)(int)(rng_next() % 200) - 100.0f) / 50.0f;
        if (!qx) { printf("q5 x alloc fail\n"); return 2; }
        if (ds4_gpu_set_model_map(q5model, q5_wbytes) != 1) {
            printf("q5 set_model_map failed\n"); return 2;
        }
        ds4_gpu_tensor *qxt, *qfull, *qa, *qb, *qwf;
        qxt   = ds4_gpu_tensor_alloc(q5_in * 4);
        qfull = ds4_gpu_tensor_alloc(q5_out * 4);
        qa    = ds4_gpu_tensor_alloc(q5_out * 4);
        qb    = ds4_gpu_tensor_alloc(q5_out * 4);
        qwf   = ds4_gpu_tensor_alloc(q5_out * 4);
        if (!qxt || !qfull || !qa || !qb || !qwf) {
            printf("q5 tensor alloc fail\n"); return 2;
        }
        ds4_gpu_tensor_write(qxt, 0, qx, q5_in * 4);
        ds4_gpu_begin_commands();
        const int okf = ds4_gpu_matmul_q5_k_tensor(
            qfull, q5model, q5_wbytes, 0, q5_in, q5_out, qxt, 1);
        const int okw = ds4_gpu_matmul_q5_k_kslice_tensor(
            qwf, q5model, q5_wbytes, 0, q5_in, 0, q5_in, q5_out, qxt, 0);
        const int oka = ds4_gpu_matmul_q5_k_kslice_tensor(
            qa, q5model, q5_wbytes, 0, q5_in, 0, q5_half, q5_out, qxt, 0);
        const int okb = ds4_gpu_matmul_q5_k_kslice_tensor(
            qb, q5model, q5_wbytes, 0, q5_in, q5_half, q5_half, q5_out,
            qxt, q5_half);
        ds4_gpu_end_commands();
        if (okf != 1 || okw != 1 || oka != 1 || okb != 1) {
            printf("q5 dispatch fail (full=%d win=%d a=%d b=%d)\n", okf, okw,
                   oka, okb);
            return 2;
        }
        float qgf[q5_out], qgw[q5_out], qga[q5_out], qgb[q5_out];
        ds4_gpu_tensor_read(qfull, 0, qgf, q5_out * 4);
        ds4_gpu_tensor_read(qwf, 0, qgw, q5_out * 4);
        ds4_gpu_tensor_read(qa, 0, qga, q5_out * 4);
        ds4_gpu_tensor_read(qb, 0, qgb, q5_out * 4);
        double mw = 0;
        for (uint64_t r = 0; r < q5_out; r++) {
            double a = fabs((double)qgw[r] - qgf[r]);
            if (a > mw) mw = a;
        }
        printf("q5 debug: full[0..1]=%.4g,%.4g win[0..1]=%.4g,%.4g "
               "a[0..1]=%.4g,%.4g b[0..1]=%.4g,%.4g full-vs-win=%.3e\n",
               qgf[0], qgf[1], qgw[0], qgw[1], qga[0], qga[1], qgb[0],
               qgb[1], mw);
        double me = 0, mx = 0;
        for (uint64_t r = 0; r < q5_out; r++) {
            double a = fabs((double)(qga[r] + qgb[r]) - qgf[r]);
            if (a > me) me = a;
            if (fabs((double)qgf[r]) > mx) mx = fabs((double)qgf[r]);
        }
        const double qtol = mx * 1e-4;
        printf("Q5_K kslice full vs a+b (k=%llu): %.3e (rel %.2e)  %s\n",
               (unsigned long long)q5_in, me, mx ? me / mx : 0.0,
               me <= qtol ? "OK" : "FAIL");
        if (me > qtol) {
            ds4_gpu_cleanup(); free(lane_model); free(lx);
            free(model); free(x); free(qx); free(q5model);
            return 1;
        }
        ds4_gpu_tensor_free(qxt); ds4_gpu_tensor_free(qfull);
        ds4_gpu_tensor_free(qa); ds4_gpu_tensor_free(qb);
        free(qx); free(q5model);
    }

#endif

    ds4_gpu_cleanup();
    free(lane_model); free(lx);
    free(model); free(x);
    return (maxe_fix < 1e-2 && maxe_bug >= 1e-2 &&
            me_lane0 <= tol_lane && me_lane1 <= tol_lane &&
            me_shared <= tol_shared && qsa_tail_ok) ? 0 : 1;
}
