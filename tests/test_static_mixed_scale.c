/* Third check for AUDIT-2026-08-19: the FRESH-PREFILL path
 * (ds4_gpu_attention_prefill_static_mixed_heads_tensor) at the EXACT
 * shape of the broken turn-1 repro (repl_run.log, /tmp/turn1.txt):
 *   n_tokens=1862, pos0=0, contiguous raw keys 0..1861, n_comp=465,
 *   window=128, ratio=4, n_head=64, head_dim=512 — the real model
 *   geometry (Flash: n_head=64, head_dim=512, n_swa=128,
 *   indexer top_k=512).
 * Oracle mirrors the shader math: f16-rounded Q/K/V, online softmax,
 * causal+window raw masking, comp visibility c < (qpos+1)/ratio, sink.
 * Masked keys are skipped (mathematically identical: exp(-inf)=0).
 * Safe: tiny tensors, no model.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "ds4_gpu.h"

#define N_HEAD 64
#define HD 512
#define N_Q 1862
#define N_COMP 465
#define WINDOW 128
#define RATIO 4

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

static float f16_rnd(float x) {
    const double d = (double)x;
    (void)d;
    const uint32_t bits = *(uint32_t *)&x;
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int e = (int)((bits >> 23) & 0xff) - 127 + 15;
    const uint32_t m = bits & 0x7fffffu;
    uint32_t h;
    if (((bits >> 23) & 0xffu) == 0xffu) return x;
    if (e >= 0x1f) return sign ? -INFINITY : INFINITY;
    if (e <= 0) {
        const uint32_t sm = m | 0x800000u;
        const int shift = 14 - e;
        if (shift >= 25) h = 0;
        else {
            uint32_t r = sm >> shift;
            const uint32_t rem = sm & ((1u << shift) - 1u);
            const uint32_t hbit = 1u << (shift - 1);
            if (rem > hbit || (rem == hbit && (r & 1u))) r++;
            h = r;
        }
    } else {
        h = ((uint32_t)e << 10) | (m >> 13);
        const uint32_t rem = m & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
    }
    h |= sign;
    return f16_to_f32((uint16_t)h);
}

int main(void) {
    void *model = NULL;
    if (posix_memalign(&model, 4096, N_HEAD * 4) != 0) return 1;
    float *sinks = (float *)model;
    for (uint32_t h = 0; h < N_HEAD; h++) sinks[h] = 0.3f + 0.01f * (float)(h % 17);
    if (ds4_gpu_set_model_map(model, N_HEAD * 4) != 1) {
        fprintf(stderr, "FAIL: set_model_map\n"); return 1;
    }

    const uint64_t q_dim = (uint64_t)N_HEAD * HD;
    const uint64_t n_q_f = (uint64_t)N_Q;
    float *q = malloc((size_t)n_q_f * q_dim * 4);
    float *raw = malloc((size_t)n_q_f * HD * 4);        /* contiguous keys 0..N_Q-1 */
    float *comp = malloc((size_t)N_COMP * HD * 4);
    float *exp_ = malloc((size_t)n_q_f * q_dim * 4);
    float *got = malloc((size_t)n_q_f * q_dim * 4);
    if (!q || !raw || !comp || !exp_ || !got) return 1;

    for (size_t i = 0; i < (size_t)n_q_f * q_dim; i++) q[i] = sinf(i * 0.013f) * 0.5f;
    for (size_t i = 0; i < (size_t)n_q_f * HD; i++) raw[i] = cosf(i * 0.011f) * 0.3f;
    for (size_t i = 0; i < (size_t)N_COMP * HD; i++) comp[i] = sinf(i * 0.017f) * 0.25f;

    /* oracle */
    const float scale = 1.0f / sqrtf((float)HD);
    for (uint32_t t = 0; t < N_Q; t++) {
        const uint32_t qpos = t;
        const uint32_t comp_vis = (qpos + 1u) / RATIO;  /* c < comp_vis */
        const uint32_t raw_lo = qpos >= WINDOW - 1u ? qpos - (WINDOW - 1u) : 0u;
        for (uint32_t h = 0; h < N_HEAD; h++) {
            const float *qh = q + ((size_t)t * q_dim + (size_t)h * HD);
            float *o = exp_ + ((size_t)t * q_dim + (size_t)h * HD);
            float M = -1.7014118e38f, S = 0.0f;
            float O[HD];
            memset(O, 0, sizeof(O));
            /* raw keys: causal (k<=qpos) + window (qpos-k < WINDOW) */
            for (uint32_t k = raw_lo; k <= qpos; k++) {
                double dot = 0.0;
                const float *kh = raw + (size_t)k * HD;
                for (uint32_t i = 0; i < HD; i++)
                    dot += (double)f16_rnd(qh[i]) * (double)f16_rnd(kh[i]);
                const float score = (float)dot * scale;
                const float m2 = M > score ? M : score;
                const float ms = expf(M - m2), vs = expf(score - m2);
                S = S * ms + vs;
                for (uint32_t i = 0; i < HD; i++) {
                    O[i] *= ms;
                    O[i] += f16_rnd(kh[i]) * vs;
                }
                M = m2;
            }
            /* comp rows: c < (qpos+1)/ratio */
            for (uint32_t c = 0; c < comp_vis && c < N_COMP; c++) {
                double dot = 0.0;
                const float *ch = comp + (size_t)c * HD;
                for (uint32_t i = 0; i < HD; i++)
                    dot += (double)f16_rnd(qh[i]) * (double)f16_rnd(ch[i]);
                const float score = (float)dot * scale;
                const float m2 = M > score ? M : score;
                const float ms = expf(M - m2), vs = expf(score - m2);
                S = S * ms + vs;
                for (uint32_t i = 0; i < HD; i++) {
                    O[i] *= ms;
                    O[i] += f16_rnd(ch[i]) * vs;
                }
                M = m2;
            }
            /* sink */
            {
                const float sink = sinks[h];
                const float m2 = M > sink ? M : sink;
                const float ms = expf(M - m2);
                S = S * ms + expf(sink - m2);
                for (uint32_t i = 0; i < HD; i++) O[i] *= ms;
                M = m2;
            }
            const float inv = S == 0.0f ? 0.0f : 1.0f / S;
            for (uint32_t i = 0; i < HD; i++) o[i] = O[i] * inv;
        }
        if ((t % 400) == 0) fprintf(stderr, "oracle %u/%u\n", t, N_Q);
    }

    ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc(n_q_f * q_dim * 4);
    ds4_gpu_tensor *rt = ds4_gpu_tensor_alloc(n_q_f * HD * 4);
    ds4_gpu_tensor *ct = ds4_gpu_tensor_alloc((uint64_t)N_COMP * HD * 4);
    ds4_gpu_tensor *ht = ds4_gpu_tensor_alloc(n_q_f * q_dim * 4);
    if (!qt || !rt || !ct || !ht) { fprintf(stderr, "FAIL: alloc\n"); return 1; }
    ds4_gpu_tensor_write(qt, 0, q, n_q_f * q_dim * 4);
    ds4_gpu_tensor_write(rt, 0, raw, n_q_f * HD * 4);
    ds4_gpu_tensor_write(ct, 0, comp, (uint64_t)N_COMP * HD * 4);

    if (ds4_gpu_begin_commands() != 1) return 1;
    int ok = ds4_gpu_attention_prefill_static_mixed_heads_tensor(
            ht, model, N_HEAD * 4, 0, qt, rt, ct, 0,
            N_Q, N_COMP, WINDOW, RATIO, N_HEAD, HD);
    if (ds4_gpu_end_commands() != 1) return 1;
    if (ok != 1) { fprintf(stderr, "dispatch failed\n"); return 1; }
    if (!ds4_gpu_tensor_read(ht, 0, got, n_q_f * q_dim * 4)) return 1;

    double max_err = 0;
    uint32_t worst_t = 0;
    int bad_rows = 0;
    for (uint32_t t = 0; t < N_Q; t++) {
        double row_err = 0;
        for (uint64_t i = 0; i < q_dim; i++) {
            double den = fabs(exp_[(size_t)t * q_dim + i]) > 1 ? fabs(exp_[(size_t)t * q_dim + i]) : 1;
            double e = fabs(got[(size_t)t * q_dim + i] - exp_[(size_t)t * q_dim + i]) / den;
            if (e > row_err) row_err = e;
        }
        if (row_err > 5e-4) bad_rows++;
        if (row_err > max_err) { max_err = row_err; worst_t = t; }
    }
    printf("static-mixed fresh-prefill shape (n_q=%u n_comp=%u win=%u ratio=%u): "
           "max_rel_err=%.3e bad_rows=%d/%u worst_row=%u\n",
           N_Q, N_COMP, WINDOW, RATIO, max_err, bad_rows, N_Q, worst_t);
    printf(bad_rows ? "RESULT: FAIL\n" : "RESULT: PASS (fresh-prefill kernel OK at repro shape)\n");
    return bad_rows ? 1 : 0;
}
