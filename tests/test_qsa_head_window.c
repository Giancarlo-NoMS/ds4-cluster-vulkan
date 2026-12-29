/* QSA dense head-window oracle (audit #3 etapa 3).
 *
 * Proves the contract used by the TP dense head split of the QSA prefill
 * batched attention: running the batched online-softmax kernel over a
 * contiguous 12-head window (n_head=12, n_head_kv=2, q_head_offset 0/12,
 * kv_group=12) on a compact local Q buffer must reproduce, bit-for-bit, the
 * matching heads of the replicated 24-head call on the full-width KV cache.
 *
 * The KV cache stays replicated (both KV heads valid); the window only
 * changes which query heads are computed and which KV head each local head
 * maps to (global GQA: head h uses kv head h/12).
 *
 * Exits non-zero on any failure.
 */
#include "ds4_gpu.h"

#include <math.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    N_TOK = 4,
    N_HEAD = 24,
    N_HEAD_KV = 2,
    HEAD_DIM = 256,
    N_KV = 8,
    N_SEL_MAX = 6,
    KV_GROUP = N_HEAD / N_HEAD_KV,
};

static uint16_t f32_to_bf16_bits(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    const uint32_t rounded = bits + 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(rounded >> 16);
}

static float bf16_to_f32(uint16_t h) {
    uint32_t bits = (uint32_t)h << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static float q_at(uint32_t tok, uint32_t head, uint32_t d) {
    return 0.35f * sinf((float)(tok * 7919u + head * 257u + d) * 0.013f + 0.2f);
}

static float kv_at(uint32_t cell, uint32_t kv_head, uint32_t d) {
    return 0.5f * cosf((float)(cell * 4099u + kv_head * 131u + d) * 0.011f -
                       0.3f);
}

static void cpu_reference(const float *q, const float *key, const float *value,
                          const uint32_t selected[N_TOK][N_SEL_MAX],
                          const uint32_t counts[N_TOK], float *out) {
    const float scale = 1.0f / sqrtf((float)HEAD_DIM);
    for (uint32_t tok = 0; tok < N_TOK; tok++) {
        for (uint32_t head = 0; head < N_HEAD; head++) {
            const uint32_t kv_head = head / KV_GROUP;
            const float *query = q + ((uint64_t)tok * N_HEAD + head) * HEAD_DIM;
            const uint32_t n_sel = counts[tok];
            float scores[N_SEL_MAX];
            float max_score = -INFINITY;
            for (uint32_t slot = 0; slot < n_sel; slot++) {
                const uint32_t cell = selected[tok][slot];
                const float *key_row =
                    key + ((uint64_t)cell * N_HEAD_KV + kv_head) * HEAD_DIM;
                float score = 0.0f;
                for (uint32_t d = 0; d < HEAD_DIM; d++)
                    score += query[d] * key_row[d];
                scores[slot] = score * scale;
                if (scores[slot] > max_score) max_score = scores[slot];
            }
            float total = 0.0f;
            for (uint32_t slot = 0; slot < n_sel; slot++) {
                scores[slot] = expf(scores[slot] - max_score);
                total += scores[slot];
            }
            float *dst = out + ((uint64_t)tok * N_HEAD + head) * HEAD_DIM;
            for (uint32_t d = 0; d < HEAD_DIM; d++) {
                float weighted = 0.0f;
                for (uint32_t slot = 0; slot < n_sel; slot++) {
                    const uint32_t cell = selected[tok][slot];
                    const float *v =
                        value + ((uint64_t)cell * N_HEAD_KV + kv_head) * HEAD_DIM;
                    weighted += scores[slot] * v[d];
                }
                dst[d] = weighted / total;
            }
        }
    }
}

static double max_window_err(const float *got, const float *ref,
                             uint32_t head_begin, uint32_t head_count) {
    double err = 0.0;
    for (uint32_t tok = 0; tok < N_TOK; tok++)
        for (uint32_t h = 0; h < head_count; h++)
            for (uint32_t d = 0; d < HEAD_DIM; d++) {
                const uint64_t gi =
                    ((uint64_t)tok * head_count + h) * HEAD_DIM + d;
                const uint64_t ri =
                    ((uint64_t)tok * N_HEAD + head_begin + h) * HEAD_DIM + d;
                const double delta = fabs((double)got[gi] - (double)ref[ri]);
                if (delta > err) err = delta;
            }
    return err;
}

static int run_case(bool h4) {
    const uint64_t q_full_elems = (uint64_t)N_TOK * N_HEAD * HEAD_DIM;
    const uint64_t q_half_elems = (uint64_t)N_TOK * (N_HEAD / 2u) * HEAD_DIM;
    const uint64_t kv_elems = (uint64_t)N_KV * N_HEAD_KV * HEAD_DIM;
    float *q = malloc((size_t)q_full_elems * sizeof(*q));
    float *q0 = malloc((size_t)q_half_elems * sizeof(*q0));
    float *q1 = malloc((size_t)q_half_elems * sizeof(*q1));
    float *key = malloc((size_t)kv_elems * sizeof(*key));
    float *value = malloc((size_t)kv_elems * sizeof(*value));
    float *ref = calloc((size_t)q_full_elems, sizeof(*ref));
    float *full = calloc((size_t)q_full_elems, sizeof(*full));
    float *win0 = calloc((size_t)q_half_elems, sizeof(*win0));
    float *win1 = calloc((size_t)q_half_elems, sizeof(*win1));
    uint32_t selected[N_TOK][N_SEL_MAX];
    uint32_t counts[N_TOK];
    int rc = 1;
    if (!q || !q0 || !q1 || !key || !value || !ref || !full || !win0 ||
        !win1) {
        fprintf(stderr, "qsa head window: host allocation failed\n");
        goto done;
    }
    for (uint32_t tok = 0; tok < N_TOK; tok++) {
        counts[tok] = 2u + tok;
        for (uint32_t slot = 0; slot < N_SEL_MAX; slot++)
            selected[tok][slot] = (tok * 2u + slot * 3u) % N_KV;
    }
    for (uint32_t tok = 0; tok < N_TOK; tok++)
        for (uint32_t head = 0; head < N_HEAD; head++)
            for (uint32_t d = 0; d < HEAD_DIM; d++)
                q[((uint64_t)tok * N_HEAD + head) * HEAD_DIM + d] =
                    q_at(tok, head, d);
    for (uint32_t cell = 0; cell < N_KV; cell++)
        for (uint32_t kvh = 0; kvh < N_HEAD_KV; kvh++)
            for (uint32_t d = 0; d < HEAD_DIM; d++) {
                key[((uint64_t)cell * N_HEAD_KV + kvh) * HEAD_DIM + d] =
                    kv_at(cell, kvh, d);
                value[((uint64_t)cell * N_HEAD_KV + kvh) * HEAD_DIM + d] =
                    0.7f * kv_at(cell + 3u, kvh, d) - 0.1f;
            }
    /* Compact per-rank windows (interleaved head-major). */
    for (uint32_t tok = 0; tok < N_TOK; tok++) {
        memcpy(q0 + (uint64_t)tok * (N_HEAD / 2u) * HEAD_DIM,
               q + (uint64_t)tok * N_HEAD * HEAD_DIM,
               (size_t)(N_HEAD / 2u) * HEAD_DIM * sizeof(float));
        memcpy(q1 + (uint64_t)tok * (N_HEAD / 2u) * HEAD_DIM,
               q + ((uint64_t)tok * N_HEAD + N_HEAD / 2u) * HEAD_DIM,
               (size_t)(N_HEAD / 2u) * HEAD_DIM * sizeof(float));
    }
    cpu_reference(q, key, value, selected, counts, ref);

    ds4_gpu_tensor *qt_full = ds4_gpu_tensor_alloc(
        q_full_elems * sizeof(float));
    ds4_gpu_tensor *qt0 = ds4_gpu_tensor_alloc(q_half_elems * sizeof(float));
    ds4_gpu_tensor *qt1 = ds4_gpu_tensor_alloc(q_half_elems * sizeof(float));
    ds4_gpu_tensor *kt = ds4_gpu_tensor_alloc(kv_elems * sizeof(uint16_t));
    ds4_gpu_tensor *vt = ds4_gpu_tensor_alloc(kv_elems * sizeof(uint16_t));
    ds4_gpu_tensor *sel_t = ds4_gpu_tensor_alloc(
        (uint64_t)N_TOK * N_SEL_MAX * sizeof(uint32_t));
    ds4_gpu_tensor *cnt_t = ds4_gpu_tensor_alloc(N_TOK * sizeof(uint32_t));
    ds4_gpu_tensor *out_full = ds4_gpu_tensor_alloc(
        q_full_elems * sizeof(float));
    ds4_gpu_tensor *out0 = ds4_gpu_tensor_alloc(q_half_elems * sizeof(float));
    ds4_gpu_tensor *out1 = ds4_gpu_tensor_alloc(q_half_elems * sizeof(float));
    if (!qt_full || !qt0 || !qt1 || !kt || !vt || !sel_t || !cnt_t ||
        !out_full || !out0 || !out1) {
        fprintf(stderr, "qsa head window: device allocation failed\n");
        goto done;
    }
    uint16_t *key_pack = malloc((size_t)kv_elems * sizeof(uint16_t));
    uint16_t *val_pack = malloc((size_t)kv_elems * sizeof(uint16_t));
    if (!key_pack || !val_pack) goto done;
    for (uint64_t i = 0; i < kv_elems; i++) {
        key_pack[i] = f32_to_bf16_bits(key[i]);
        val_pack[i] = f32_to_bf16_bits(value[i]);
    }
    if (!ds4_gpu_tensor_write(qt_full, 0, q, q_full_elems * sizeof(float)) ||
        !ds4_gpu_tensor_write(qt0, 0, q0, q_half_elems * sizeof(float)) ||
        !ds4_gpu_tensor_write(qt1, 0, q1, q_half_elems * sizeof(float)) ||
        !ds4_gpu_tensor_write(kt, 0, key_pack, kv_elems * sizeof(uint16_t)) ||
        !ds4_gpu_tensor_write(vt, 0, val_pack, kv_elems * sizeof(uint16_t)) ||
        !ds4_gpu_tensor_write(sel_t, 0, selected,
                              (uint64_t)N_TOK * N_SEL_MAX * sizeof(uint32_t)) ||
        !ds4_gpu_tensor_write(cnt_t, 0, counts,
                              N_TOK * sizeof(uint32_t))) {
        fprintf(stderr, "qsa head window: write failed\n");
        goto done;
    }
    setenv("DS4_QWEN_QSA_ATTN_H4", h4 ? "1" : "0", 1);
    if (!ds4_gpu_begin_commands() ||
        !ds4_gpu_qwen_attention_indexed_online_batch_tensor(
            out_full, qt_full, kt, vt, sel_t, cnt_t, N_TOK, 0u, N_SEL_MAX,
            N_HEAD, N_HEAD_KV, HEAD_DIM, 0u, 0u) ||
        !ds4_gpu_qwen_attention_indexed_online_batch_tensor(
            out0, qt0, kt, vt, sel_t, cnt_t, N_TOK, 0u, N_SEL_MAX,
            N_HEAD / 2u, N_HEAD_KV, HEAD_DIM, 0u, KV_GROUP) ||
        !ds4_gpu_qwen_attention_indexed_online_batch_tensor(
            out1, qt1, kt, vt, sel_t, cnt_t, N_TOK, 0u, N_SEL_MAX,
            N_HEAD / 2u, N_HEAD_KV, HEAD_DIM, N_HEAD / 2u, KV_GROUP) ||
        !ds4_gpu_end_commands()) {
        fprintf(stderr, "qsa head window: dispatch failed (h4=%d)\n", h4);
        goto done;
    }
    if (!ds4_gpu_tensor_read(out_full, 0, full,
                             q_full_elems * sizeof(float)) ||
        !ds4_gpu_tensor_read(out0, 0, win0,
                             q_half_elems * sizeof(float)) ||
        !ds4_gpu_tensor_read(out1, 0, win1,
                             q_half_elems * sizeof(float))) {
        fprintf(stderr, "qsa head window: readback failed\n");
        goto done;
    }
    /* 1) CPU oracle sanity (catches a wrong KV-head mapping). */
    double cpu_err = 0.0;
    for (uint64_t i = 0; i < q_full_elems; i++) {
        const double delta = fabs((double)full[i] - (double)ref[i]);
        if (delta > cpu_err) cpu_err = delta;
    }
    /* 2) Window == matching heads of the replicated call (bit-exact). */
    const double err0 = max_window_err(win0, full, 0u, N_HEAD / 2u);
    const double err1 = max_window_err(win1, full, N_HEAD / 2u, N_HEAD / 2u);
    /* 3) Window vs the CPU oracle. */
    const double cpu0 = max_window_err(win0, ref, 0u, N_HEAD / 2u);
    const double cpu1 = max_window_err(win1, ref, N_HEAD / 2u, N_HEAD / 2u);
    fprintf(stderr,
            "qsa head window (h4=%d): cpu_full=%.3e win0_full=%.3e "
            "win1_full=%.3e win0_cpu=%.3e win1_cpu=%.3e\n",
            h4 ? 1 : 0, cpu_err, err0, err1, cpu0, cpu1);
    if (!(cpu_err < 5e-3) || !(err0 == 0.0) || !(err1 == 0.0) ||
        !(cpu0 < 5e-3) || !(cpu1 < 5e-3)) {
        fprintf(stderr, "qsa head window: FAIL (h4=%d)\n", h4 ? 1 : 0);
        goto done;
    }
    rc = 0;
done:
    unsetenv("DS4_QWEN_QSA_ATTN_H4");
    free(q); free(q0); free(q1); free(key); free(value); free(ref);
    free(full); free(win0); free(win1);
    return rc;
}

int main(void) {
    if (!ds4_gpu_init()) {
        fprintf(stderr, "qsa head window: Vulkan init failed\n");
        return 1;
    }
    int rc = 0;
    rc |= run_case(true);
    rc |= run_case(false);
    ds4_gpu_cleanup();
    fprintf(stderr, "qsa head window: %s\n", rc ? "FAIL" : "PASS");
    return rc;
}
