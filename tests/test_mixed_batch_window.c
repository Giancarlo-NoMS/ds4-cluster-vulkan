/* Secondary check for AUDIT-2026-08-19: the NON-indexed resumed-prefill
 * path (attention_decode_mixed_batch_heads_tensor, ring mode) with a
 * WINDOW THAT BITES (queries see keys older than the window) and comp
 * visibility that changes per query inside the batch — the shapes the
 * parity harness's "ubatch mixed" case never reaches (its window=128
 * never masks, and all comp rows are visible to every query).
 *
 * CPU oracle mirrors the parity harness's attn_prefill_q_cpu.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "ds4_gpu.h"

#define N_HEAD 4
#define HD 512
#define N_Q 12
#define POS0 300
#define RAW_CAP 96
#define N_RAW 40          /* span > window: window must bite */
#define RAW_START 77      /* wrapped ring */
#define N_COMP 16
#define RATIO 4
#define WINDOW 8          /* much smaller than the span */

static float f16_to_f32_tmp(uint16_t h);

static float f16_rnd(float x) {
    /* RNE via double intermediate (exact) */
    const double d = (double)x;
    const int e = (int)((*(uint32_t *)&x >> 23) & 0xff) - 127 + 15;
    uint32_t bits = *(uint32_t *)&x;
    const uint32_t sign = (bits >> 16) & 0x8000u;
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
    const uint16_t hh = (uint16_t)h;
    return f16_to_f32_tmp(hh);
}
static float f16_to_f32_tmp(uint16_t h) {
    /* simple f16->f32 */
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

static void oracle(float *out, const float *q, uint32_t qpos,
                   const float *raw, const float *comp32,
                   uint32_t first_kpos, const float *sinks) {
    const uint32_t n_keys = N_RAW + N_COMP;
    const float scale = 1.0f / sqrtf((float)HD);
    for (uint32_t h = 0; h < N_HEAD; h++) {
        float *o = out + (uint64_t)h * HD;
        const float *qh = q + (uint64_t)h * HD;
        float M = -1.7014118e38f, S = 0.0f;
        memset(o, 0, HD * sizeof(float));
        for (uint32_t r = 0; r < n_keys; r++) {
            float kb[512];
            uint32_t vrow;
            if (r < N_RAW) {
                vrow = (RAW_START + r) % RAW_CAP;
                for (uint32_t i = 0; i < HD; i++) kb[i] = f16_rnd(raw[(uint64_t)vrow * HD + i]);
            } else {
                vrow = r - N_RAW;
                for (uint32_t i = 0; i < HD; i++) kb[i] = f16_rnd(comp32[(uint64_t)vrow * HD + i]);
            }
            double dot = 0.0;
            for (uint32_t i = 0; i < HD; i++) dot += (double)f16_rnd(qh[i]) * kb[i];
            float mask = 0.0f;
            if (r < N_RAW) {
                const uint32_t kpos = first_kpos + r;
                const bool causal = kpos <= qpos;
                const bool in_win = causal && (qpos - kpos < WINDOW);
                if (!(causal && in_win)) mask = -1.7014118e38f;
            } else {
                const uint32_t c = r - N_RAW;
                if (c >= (qpos + 1u) / RATIO) mask = -1.7014118e38f;
            }
            const float score = (float)dot * scale + mask;
            const float m_old = M;
            if (score > M) M = score;
            const float ms = expf(m_old - M), vs = expf(score - M);
            S = S * ms + vs;
            for (uint32_t i = 0; i < HD; i++) o[i] *= ms;
            if (score > -1.0e30f)
                for (uint32_t i = 0; i < HD; i++)
                    o[i] += kb[i] * vs;
        }
        {
            const float m_old = M;
            if (sinks[h] > M) M = sinks[h];
            const float ms = expf(m_old - M);
            S = S * ms + expf(sinks[h] - M);
            for (uint32_t i = 0; i < HD; i++) o[i] *= ms;
        }
        const float inv = S == 0.0f ? 0.0f : 1.0f / S;
        for (uint32_t i = 0; i < HD; i++) o[i] *= inv;
    }
}

int main(void) {
    void *model = NULL;
    if (posix_memalign(&model, 4096, N_HEAD * 4) != 0) return 1;
    float *sinks = (float *)model;
    for (uint32_t h = 0; h < N_HEAD; h++) sinks[h] = 0.4f + 0.05f * (float)h;
    if (ds4_gpu_set_model_map(model, N_HEAD * 4) != 1) return 1;

    const uint64_t q_dim = (uint64_t)N_HEAD * HD;
    const uint32_t first_kpos = POS0 + N_Q - N_RAW;
    float *q = malloc((size_t)N_Q * q_dim * 4);
    float *raw = malloc((size_t)RAW_CAP * HD * 4);
    float *comp32 = malloc((size_t)N_COMP * HD * 4);
    float *exp_ = malloc((size_t)N_Q * q_dim * 4);
    float *got = malloc((size_t)N_Q * q_dim * 4);
    if (!q || !raw || !comp32 || !exp_ || !got) return 1;
    for (size_t i = 0; i < (size_t)N_Q * q_dim; i++) q[i] = sinf(i * 0.017f) * 0.5f;
    for (size_t i = 0; i < (size_t)RAW_CAP * HD; i++) raw[i] = cosf(i * 0.011f) * 0.3f;
    for (size_t i = 0; i < (size_t)N_COMP * HD; i++) comp32[i] = sinf(i * 0.019f) * 0.2f;
    for (uint32_t t = 0; t < N_Q; t++)
        oracle(exp_ + (uint64_t)t * q_dim, q + (uint64_t)t * q_dim, POS0 + t,
               raw, comp32, first_kpos, sinks);

    ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc((uint64_t)N_Q * q_dim * 4);
    ds4_gpu_tensor *rt = ds4_gpu_tensor_alloc((uint64_t)RAW_CAP * HD * 4);
    ds4_gpu_tensor *ct = ds4_gpu_tensor_alloc((uint64_t)N_COMP * HD * 4);
    ds4_gpu_tensor *ht = ds4_gpu_tensor_alloc((uint64_t)N_Q * q_dim * 4);
    if (!qt || !rt || !ct || !ht) return 1;
    ds4_gpu_tensor_write(qt, 0, q, (uint64_t)N_Q * q_dim * 4);
    ds4_gpu_tensor_write(rt, 0, raw, (uint64_t)RAW_CAP * HD * 4);
    ds4_gpu_tensor_write(ct, 0, comp32, (uint64_t)N_COMP * HD * 4);

    if (ds4_gpu_begin_commands() != 1) return 1;
    int ok = ds4_gpu_attention_decode_mixed_batch_heads_tensor(
            ht, model, N_HEAD * 4, 0, qt, rt, ct, 0, NULL, 0,
            N_Q, POS0, N_RAW, RAW_CAP, RAW_START, N_COMP, WINDOW, RATIO,
            N_HEAD, HD);
    if (ds4_gpu_end_commands() != 1) return 1;
    if (ok != 1) { fprintf(stderr, "dispatch failed\n"); return 1; }
    if (!ds4_gpu_tensor_read(ht, 0, got, (uint64_t)N_Q * q_dim * 4)) return 1;

    double max_err = 0;
    int bad_rows = 0;
    for (uint32_t t = 0; t < N_Q; t++) {
        double row_err = 0;
        for (uint64_t i = 0; i < q_dim; i++) {
            double den = fabs(exp_[(uint64_t)t * q_dim + i]) > 1 ? fabs(exp_[(uint64_t)t * q_dim + i]) : 1;
            double e = fabs(got[(uint64_t)t * q_dim + i] - exp_[(uint64_t)t * q_dim + i]) / den;
            if (e > row_err) row_err = e;
        }
        if (row_err > 5e-4) bad_rows++;
        if (row_err > max_err) max_err = row_err;
    }
    printf("mixed-batch ring+window: max_rel_err=%.3e bad_rows=%d/%u\n",
           max_err, bad_rows, N_Q);
    printf(bad_rows ? "RESULT: FAIL\n" : "RESULT: PASS (non-indexed path OK)\n");
    return bad_rows ? 1 : 0;
}
