/* Synthetic gate for the Qwen4Exp device-side raw-cell QSA selector. */
#include "ds4_gpu.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum {
    N_HEAD = 4,
    KEY_DIM = 128,
    N_KV = 19,
    TOP_K = 13,
    RATIO = 4,
};

static void sort_reference(const float *query, const float *keys,
                           uint32_t *selected) {
    float scores[N_KV];
    for (uint32_t cell = 0; cell < N_KV; cell++) {
        const uint32_t first = (cell / RATIO) * RATIO;
        const uint32_t count =
            (first + RATIO <= N_KV) ? RATIO : N_KV - first;
        float score = 0.0f;
        for (uint32_t head = 0; head < N_HEAD; head++) {
            float dot = 0.0f;
            for (uint32_t d = 0; d < KEY_DIM; d++) {
                float pooled = 0.0f;
                for (uint32_t j = 0; j < count; j++)
                    pooled += keys[(uint64_t)(first + j) * KEY_DIM + d];
                pooled /= (float)count;
                dot += query[(uint64_t)head * KEY_DIM + d] * pooled;
            }
            score += dot > 0.0f ? dot : 0.0f;
        }
        scores[cell] = score;
    }
    uint8_t used[N_KV] = { 0 };
    for (uint32_t slot = 0; slot < TOP_K; slot++) {
        uint32_t best = N_KV;
        for (uint32_t cell = 0; cell < N_KV; cell++) {
            if (used[cell]) continue;
            if (best == N_KV || scores[cell] > scores[best] ||
                (scores[cell] == scores[best] && cell < best))
                best = cell;
        }
        selected[slot] = best;
        used[best] = 1;
    }
}

int main(void) {
    const uint64_t q_elems = (uint64_t)N_HEAD * KEY_DIM;
    const uint64_t key_elems = (uint64_t)N_KV * KEY_DIM;
    float *query = malloc((size_t)q_elems * sizeof(*query));
    float *keys = malloc((size_t)key_elems * sizeof(*keys));
    uint32_t expected[TOP_K];
    uint32_t actual[TOP_K];
    uint32_t actual_f16[TOP_K];
    uint32_t actual_bf16[TOP_K];
    if (!query || !keys) return 1;

    for (uint32_t head = 0; head < N_HEAD; head++)
        for (uint32_t d = 0; d < KEY_DIM; d++)
            query[(uint64_t)head * KEY_DIM + d] = 1.0f;
    for (uint32_t cell = 0; cell < N_KV; cell++) {
        const uint32_t block = cell / RATIO;
        const float base = 0.01f * (float)(block + 1u);
        const float variation = 0.0007f * ((float)(cell % RATIO) - 1.5f);
        for (uint32_t d = 0; d < KEY_DIM; d++)
            keys[(uint64_t)cell * KEY_DIM + d] = base + variation;
    }
    sort_reference(query, keys, expected);

    ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc(q_elems * sizeof(float));
    ds4_gpu_tensor *kt = ds4_gpu_tensor_alloc(key_elems * sizeof(float));
    ds4_gpu_tensor *kt16 = ds4_gpu_tensor_alloc(key_elems * sizeof(uint16_t));
    ds4_gpu_tensor *ktbf16 = ds4_gpu_tensor_alloc(key_elems * sizeof(uint16_t));
    ds4_gpu_tensor *scores = ds4_gpu_tensor_alloc(N_KV * sizeof(float));
    ds4_gpu_tensor *st = ds4_gpu_tensor_alloc(TOP_K * sizeof(uint32_t));
    ds4_gpu_tensor *st16 = ds4_gpu_tensor_alloc(TOP_K * sizeof(uint32_t));
    ds4_gpu_tensor *stbf16 = ds4_gpu_tensor_alloc(TOP_K * sizeof(uint32_t));
    if (!qt || !kt || !kt16 || !ktbf16 || !scores || !st || !st16 ||
        !stbf16) {
        fprintf(stderr, "qwen qsa select: allocation failed\n");
        return 1;
    }
    if (!ds4_gpu_tensor_write(qt, 0, query, q_elems * sizeof(float)) ||
        !ds4_gpu_tensor_write(kt, 0, keys, key_elems * sizeof(float)) ||
        !ds4_gpu_begin_commands() ||
        !ds4_gpu_qwen_qsa_select_tensor(
            st, scores, qt, kt, N_KV, N_HEAD, KEY_DIM, RATIO, TOP_K) ||
        !ds4_gpu_qwen_f32_to_f16_tensor(kt16, kt, (uint32_t)key_elems) ||
        !ds4_gpu_qwen_qsa_select_f16_tensor(
            st16, scores, qt, kt16, N_KV, N_HEAD, KEY_DIM, RATIO, TOP_K) ||
        !ds4_gpu_qwen_f32_to_packed_tensor(
            ktbf16, kt, (uint32_t)key_elems, 2u) ||
        !ds4_gpu_qwen_qsa_select_packed_tensor(
            stbf16, scores, qt, ktbf16, N_KV, N_HEAD, KEY_DIM, RATIO,
            TOP_K, 2u) ||
        !ds4_gpu_end_commands() ||
        !ds4_gpu_tensor_read(st, 0, actual, sizeof(actual)) ||
        !ds4_gpu_tensor_read(st16, 0, actual_f16, sizeof(actual_f16)) ||
        !ds4_gpu_tensor_read(stbf16, 0, actual_bf16, sizeof(actual_bf16))) {
        fprintf(stderr, "qwen qsa select: dispatch/read failed\n");
        return 1;
    }

    uint32_t mismatches = 0;
    uint32_t f16_mismatches = 0;
    uint32_t bf16_mismatches = 0;
    for (uint32_t i = 0; i < TOP_K; i++) {
        if (actual[i] != expected[i]) {
            fprintf(stderr, "qwen qsa select: slot=%u got=%u expected=%u\n",
                    i, actual[i], expected[i]);
            mismatches++;
        }
        if (actual_f16[i] != actual[i]) {
            fprintf(stderr,
                    "qwen qsa select f16: slot=%u got=%u f32=%u\n",
                    i, actual_f16[i], actual[i]);
            f16_mismatches++;
        }
        if (actual_bf16[i] != actual[i]) {
            fprintf(stderr,
                    "qwen qsa select bf16: slot=%u got=%u f32=%u\n",
                    i, actual_bf16[i], actual[i]);
            bf16_mismatches++;
        }
    }
    printf("qwen qsa select: top_k=%u mismatches=%u f16_mismatches=%u "
           "bf16_mismatches=%u first=%u last=%u\n", TOP_K, mismatches,
           f16_mismatches, bf16_mismatches, actual[0], actual[TOP_K - 1u]);

    ds4_gpu_tensor_free(qt);
    ds4_gpu_tensor_free(kt);
    ds4_gpu_tensor_free(kt16);
    ds4_gpu_tensor_free(ktbf16);
    ds4_gpu_tensor_free(scores);
    ds4_gpu_tensor_free(st);
    ds4_gpu_tensor_free(st16);
    ds4_gpu_tensor_free(stbf16);
    ds4_gpu_cleanup();
    free(query);
    free(keys);
    return mismatches == 0 && f16_mismatches == 0 && bf16_mismatches == 0
        ? 0 : 1;
}
