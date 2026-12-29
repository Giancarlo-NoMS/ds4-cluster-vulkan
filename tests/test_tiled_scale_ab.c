/* Scale A/B for AUDIT-2026-08-19: the three DEFAULT-ON token-tiled
 * kernels used by the fresh-prefill projection chain, at the EXACT
 * n_tok of the broken turn-1 repro (1862 tokens):
 *   1) ds4_gpu_matmul_q8_0_tensor        (DS4_VK_Q8_TILED,     default on)
 *   2) ds4_gpu_matmul_f16_tensor         (DS4_VK_F16_TILED,    default on)
 *   3) ds4_gpu_attention_output_q8_batch (DS4_VK_Q8_GROUPS_TILED, def on)
 * The parity harness covers each tiled path only at its MINIMUM engaging
 * size (32/64 tokens); this test checks bit-exactness tiled-vs-baseline
 * and oracle agreement at 1862 tokens.
 * Safe: MBs of weights, no model arena.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "ds4_gpu.h"

static float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu, man = h & 0x3ffu;
    uint32_t f;
    if (exp == 0) {
        if (man == 0) f = sign;
        else { exp = 1; uint32_t mm = man; int e = -1;
            while (!(mm & 0x400u)) { mm <<= 1; e--; }
            mm &= 0x3ffu; f = sign | (((uint32_t)(127 - 15 + e)) << 23) | (mm << 13); }
    } else if (exp == 0x1f) f = sign | 0x7f800000u | (man << 13);
    else f = sign | ((exp - 15 + 127) << 23) | (man << 13);
    float out;
    memcpy(&out, &f, 4);
    return out;
}

/* Q8_0 row: blocks of 32: {f16 d; i8 qs[32]} -> 34 B */
static float dot_q8_0_row_ref(const uint8_t *row, const float *x, uint32_t n) {
    double acc = 0.0;
    const uint32_t blocks = n / 32u;
    for (uint32_t b = 0; b < blocks; b++) {
        const uint8_t *blk = row + (size_t)b * 34u;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        const float d = f16_to_f32(dh);
        const int8_t *qs = (const int8_t *)(blk + 2);
        for (uint32_t i = 0; i < 32u; i++)
            acc += (double)qs[i] * (double)x[b * 32u + i] * (double)d;
    }
    return (float)acc;
}

static double max_bit_diff(const float *a, const float *b, uint64_t n) {
    double m = 0;
    for (uint64_t i = 0; i < n; i++)
        if (memcmp(&a[i], &b[i], 4) != 0) {
            double d = fabs((double)a[i] - (double)b[i]);
            if (d > m) m = d;
        }
    return m;
}

static double max_rel_err(const float *a, const float *ref, uint64_t n) {
    double m = 0;
    for (uint64_t i = 0; i < n; i++) {
        double den = fabs(ref[i]) > 1 ? fabs(ref[i]) : 1;
        double e = fabs((double)a[i] - (double)ref[i]) / den;
        if (e > m) m = e;
    }
    return m;
}

static int failures = 0;
#define CHECK(cond, msg) do { if (!(cond)) { \
    fprintf(stderr, "FAIL: %s\n", msg); failures++; } } while (0)

int main(void) {
    const uint32_t NT = 1862;
    const uint32_t NT_SMALL = 64;

    /* ---- 1) Q8_0 matmul: in=4096, out=2048 (real n_embd) ---- */
    {
        const uint32_t in = 4096, out = 2048;
        const uint64_t wb = (uint64_t)out * (in / 32u) * 34u;
        void *model = NULL;
        posix_memalign(&model, 4096, wb);
        uint8_t *wm = (uint8_t *)model;
        for (uint64_t b = 0; b < (uint64_t)out * (in / 32u); b++) {
            uint16_t d = (uint16_t)((b * 2654435761u) % 4096);
            wm[b * 34u] = (uint8_t)(d & 0xff);
            wm[b * 34u + 1u] = (uint8_t)(d >> 8);
            for (int i = 0; i < 32; i++)
                wm[b * 34u + 2u + (uint32_t)i] = (uint8_t)((int)((b * 31u + (uint32_t)i) % 61) - 30);
        }
        CHECK(ds4_gpu_set_model_map(model, wb) == 1, "q8 model");
        float *x = malloc((size_t)NT * in * 4);
        for (uint64_t i = 0; i < (uint64_t)NT * in; i++)
            x[i] = ((float)(int)(i % 61) - 30.0f) * 0.1f;
        float *ref = malloc((size_t)NT * out * 4);
        for (uint64_t t = 0; t < NT; t++)
            for (uint32_t r = 0; r < out; r++)
                ref[t * out + r] = dot_q8_0_row_ref(
                    wm + (size_t)r * (in / 32u) * 34u, x + t * in, in);
        ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)NT * in * 4);
        ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc((uint64_t)NT * out * 4);
        ds4_gpu_tensor *ob = ds4_gpu_tensor_alloc((uint64_t)NT * out * 4);
        ds4_gpu_tensor_write(xt, 0, x, (uint64_t)NT * in * 4);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_matmul_q8_0_tensor(ot, model, wb, 0, in, out, xt, NT) == 1, "q8 tiled dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "q8 tiled end");
        float *gt = malloc((size_t)NT * out * 4);
        ds4_gpu_tensor_read(ot, 0, gt, (uint64_t)NT * out * 4);
        setenv("DS4_VK_Q8_TILED", "0", 1);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_matmul_q8_0_tensor(ob, model, wb, 0, in, out, xt, NT) == 1, "q8 base dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "q8 base end");
        unsetenv("DS4_VK_Q8_TILED");
        float *gb = malloc((size_t)NT * out * 4);
        ds4_gpu_tensor_read(ob, 0, gb, (uint64_t)NT * out * 4);
        printf("q8_matmul nt=%u in=%u out=%u: tiled_vs_base_bit_diff=%.3e "
               "tiled_oracle=%.3e base_oracle=%.3e\n",
               NT, in, out, max_bit_diff(gt, gb, (uint64_t)NT * out),
               max_rel_err(gt, ref, (uint64_t)NT * out),
               max_rel_err(gb, ref, (uint64_t)NT * out));
        CHECK(max_bit_diff(gt, gb, (uint64_t)NT * out) == 0.0, "q8 tiled != baseline bit-exact");
        CHECK(max_rel_err(gt, ref, (uint64_t)NT * out) < 5e-4, "q8 tiled vs oracle");
        free(x); free(ref); free(gt); free(gb);
        ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ot); ds4_gpu_tensor_free(ob);
        ds4_gpu_set_model_map(NULL, 0);
        free(model);
    }

    /* ---- 2) f16 matmul: in=660, out=129 (odd out, parity shape) ---- */
    {
        const uint64_t in = 660, out = 129;
        uint16_t *w16 = malloc((size_t)out * in * 2);
        void *model = NULL;
        posix_memalign(&model, 4096, out * in * 2);
        for (uint64_t i = 0; i < out * in; i++)
            w16[i] = (uint16_t)((i * 2654435761u) % 4096);
        memcpy(model, w16, out * in * 2);
        CHECK(ds4_gpu_set_model_map(model, out * in * 2) == 1, "f16 model");
        float *x = malloc((size_t)NT * in * 4);
        for (uint64_t i = 0; i < (uint64_t)NT * in; i++)
            x[i] = ((float)(int)(i % 61) - 30.0f) * 0.1f;
        float *ref = malloc((size_t)NT * out * 4);
        for (uint64_t t = 0; t < NT; t++)
            for (uint64_t r = 0; r < out; r++) {
                double acc = 0;
                for (uint64_t i = 0; i < in; i++)
                    acc += (double)f16_to_f32(w16[r * in + i]) * x[t * in + i];
                ref[t * out + r] = (float)acc;
            }
        ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)NT * in * 4);
        ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc((uint64_t)NT * out * 4);
        ds4_gpu_tensor *ob = ds4_gpu_tensor_alloc((uint64_t)NT * out * 4);
        ds4_gpu_tensor_write(xt, 0, x, (uint64_t)NT * in * 4);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_matmul_f16_tensor(ot, model, out * in * 2, 0, in, out, xt, NT) == 1, "f16 tiled dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "f16 tiled end");
        float *gt = malloc((size_t)NT * out * 4);
        ds4_gpu_tensor_read(ot, 0, gt, (uint64_t)NT * out * 4);
        setenv("DS4_VK_F16_TILED", "0", 1);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_matmul_f16_tensor(ob, model, out * in * 2, 0, in, out, xt, NT) == 1, "f16 base dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "f16 base end");
        unsetenv("DS4_VK_F16_TILED");
        float *gb = malloc((size_t)NT * out * 4);
        ds4_gpu_tensor_read(ob, 0, gb, (uint64_t)NT * out * 4);
        printf("f16_matmul nt=%u in=%u out=%u: tiled_vs_base_bit_diff=%.3e "
               "tiled_oracle=%.3e base_oracle=%.3e\n",
               NT, (uint32_t)in, (uint32_t)out,
               max_bit_diff(gt, gb, (uint64_t)NT * out),
               max_rel_err(gt, ref, (uint64_t)NT * out),
               max_rel_err(gb, ref, (uint64_t)NT * out));
        CHECK(max_bit_diff(gt, gb, (uint64_t)NT * out) == 0.0, "f16 tiled != baseline bit-exact");
        CHECK(max_rel_err(gt, ref, (uint64_t)NT * out) < 5e-4, "f16 tiled vs oracle");
        free(w16); free(x); free(ref); free(gt); free(gb);
        ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ot); ds4_gpu_tensor_free(ob);
        ds4_gpu_set_model_map(NULL, 0);
        free(model);
    }

    /* ---- 3) attention output groups: parity shape at NT ---- */
    {
        const uint32_t NGROUPS = 8, GDIM = 4096, RANK = 1024, OUTD = 512;
        const uint64_t low_dim = (uint64_t)NGROUPS * RANK;
        const uint64_t row_bytes = (uint64_t)(GDIM / 32u) * 34u;
        const uint64_t wb_bytes = (uint64_t)NGROUPS * RANK * row_bytes +
                                  (uint64_t)OUTD * (low_dim / 32u) * 34u;
        void *bmodel = NULL;
        posix_memalign(&bmodel, 4096, wb_bytes);
        uint8_t *bm = (uint8_t *)bmodel;
        for (uint64_t b = 0; b < wb_bytes / 34u; b++) {
            uint16_t d = (uint16_t)((b * 2654435761u) % 4096);
            bm[b * 34u] = (uint8_t)(d & 0xff);
            bm[b * 34u + 1u] = (uint8_t)(d >> 8);
            for (int i = 0; i < 32; i++)
                bm[b * 34u + 2u + (uint32_t)i] = (uint8_t)((int)((b * 17u + (uint32_t)i) % 53) - 26);
        }
        CHECK(ds4_gpu_set_model_map(bmodel, wb_bytes) == 1, "groups model");
        const uint64_t out_b_bytes2 = (uint64_t)OUTD * (low_dim / 32u) * 34u;
        float *heads = malloc((size_t)NT * NGROUPS * GDIM * 4);
        for (uint64_t i = 0; i < (uint64_t)NT * NGROUPS * GDIM; i++)
            heads[i] = cosf((float)i * 0.005f) * 0.008f;
        float *exp_ = malloc((size_t)NT * OUTD * 4);
        for (uint32_t t = 0; t < NT; t++) {
            for (uint32_t g = 0; g < NGROUPS; g++)
                for (uint32_t r = 0; r < RANK; r++)
                    (void)dot_q8_0_row_ref(bm + ((uint64_t)g * RANK + r) * row_bytes,
                                            heads + ((uint64_t)t * NGROUPS + g) * GDIM,
                                            GDIM);
            for (uint32_t d = 0; d < OUTD; d++)
                exp_[(uint64_t)t * OUTD + d] = 0.0f;  /* placeholder; oracle below */
        }
        /* real oracle needs low rows: recompute properly */
        float *low = malloc((size_t)NT * NGROUPS * RANK * 4);
        for (uint32_t t = 0; t < NT; t++)
            for (uint32_t g = 0; g < NGROUPS; g++)
                for (uint32_t r = 0; r < RANK; r++)
                    low[((uint64_t)t * NGROUPS + g) * RANK + r] =
                        dot_q8_0_row_ref(bm + ((uint64_t)g * RANK + r) * row_bytes,
                                         heads + ((uint64_t)t * NGROUPS + g) * GDIM,
                                         GDIM);
        for (uint32_t t = 0; t < NT; t++)
            for (uint32_t d = 0; d < OUTD; d++)
                exp_[(uint64_t)t * OUTD + d] = dot_q8_0_row_ref(
                    bm + out_b_bytes2 + (uint64_t)d * (low_dim / 32u) * 34u,
                    low + (uint64_t)t * NGROUPS * RANK, (uint32_t)low_dim);
        ds4_gpu_tensor *h3 = ds4_gpu_tensor_alloc((uint64_t)NT * NGROUPS * GDIM * 4);
        ds4_gpu_tensor *o3 = ds4_gpu_tensor_alloc((uint64_t)NT * OUTD * 4);
        ds4_gpu_tensor *l3 = ds4_gpu_tensor_alloc((uint64_t)NT * NGROUPS * RANK * 4);
        ds4_gpu_tensor *ob = ds4_gpu_tensor_alloc((uint64_t)NT * OUTD * 4);
        ds4_gpu_tensor_write(h3, 0, heads, (uint64_t)NT * NGROUPS * GDIM * 4);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_attention_output_q8_batch_tensor(
                  o3, l3, NULL, NULL, bmodel, wb_bytes, 0, out_b_bytes2,
                  GDIM, RANK, NGROUPS, OUTD, h3, NT) == 1, "groups tiled dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "groups tiled end");
        float *gt = malloc((size_t)NT * OUTD * 4);
        ds4_gpu_tensor_read(o3, 0, gt, (uint64_t)NT * OUTD * 4);
        setenv("DS4_VK_Q8_GROUPS_TILED", "0", 1);
        ds4_gpu_begin_commands();
        CHECK(ds4_gpu_attention_output_q8_batch_tensor(
                  ob, l3, NULL, NULL, bmodel, wb_bytes, 0, out_b_bytes2,
                  GDIM, RANK, NGROUPS, OUTD, h3, NT) == 1, "groups base dispatch");
        CHECK(ds4_gpu_end_commands() == 1, "groups base end");
        unsetenv("DS4_VK_Q8_GROUPS_TILED");
        float *gb = malloc((size_t)NT * OUTD * 4);
        ds4_gpu_tensor_read(ob, 0, gb, (uint64_t)NT * OUTD * 4);
        printf("groups_output nt=%u: tiled_vs_base_bit_diff=%.3e "
               "tiled_oracle=%.3e base_oracle=%.3e\n",
               NT, max_bit_diff(gt, gb, (uint64_t)NT * OUTD),
               max_rel_err(gt, exp_, (uint64_t)NT * OUTD),
               max_rel_err(gb, exp_, (uint64_t)NT * OUTD));
        CHECK(max_bit_diff(gt, gb, (uint64_t)NT * OUTD) == 0.0, "groups tiled != baseline bit-exact");
        CHECK(max_rel_err(gt, exp_, (uint64_t)NT * OUTD) < 1e-3, "groups tiled vs oracle");
        free(heads); free(low); free(exp_); free(gt); free(gb);
        ds4_gpu_tensor_free(h3); ds4_gpu_tensor_free(o3);
        ds4_gpu_tensor_free(l3); ds4_gpu_tensor_free(ob);
        ds4_gpu_set_model_map(NULL, 0);
        free(bmodel);
    }

    printf(failures ? "RESULT: FAIL (%d checks)\n" : "RESULT: PASS (all scale A/Bs bit-exact)\n",
           failures);
    return failures ? 1 : 0;
}
