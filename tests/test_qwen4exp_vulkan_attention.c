/* Synthetic gate for the Qwen4Exp raw-cell indexed-attention kernel.
 *
 * This is intentionally separate from the GLM indexed-attention tests: Qwen
 * uses 24 query heads, 2 KV heads, head_dim=256 and a CPU-produced list of
 * raw cache cells.  The test only exercises the Vulkan primitive; it does not
 * load a model or alter the executor's opt-in policy.
 */
#include "ds4_gpu.h"

#include <math.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    N_HEAD = 24,
    N_HEAD_KV = 2,
    HEAD_DIM = 256,
    N_KV = 7,
    N_SELECTED = 5,
};

static uint16_t f32_to_f16_bits(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp8 = (bits >> 23) & 0xffu;
    const uint32_t mant = bits & 0x7fffffu;
    const int e = (int)exp8 - 127 + 15;
    if (exp8 == 0xffu)
        return (uint16_t)(sign | 0x7c00u | (mant ? 0x0200u : 0u));
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        const uint32_t sm = mant | 0x800000u;
        const uint32_t shift = (uint32_t)(14 - e);
        uint32_t h = sm >> shift;
        const uint32_t rem = sm & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (h & 1u))) h++;
        return (uint16_t)(sign | h);
    }
    uint32_t h = sign | ((uint32_t)e << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
    return (uint16_t)h;
}

static float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03ffu;
            bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static uint16_t f32_to_bf16_bits(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return (uint16_t)(bits >> 16);
}

static float bf16_to_f32(uint16_t h) {
    const uint32_t bits = (uint32_t)h << 16;
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static void fill(float *data, size_t count, float phase) {
    for (size_t i = 0; i < count; i++) {
        data[i] = 0.17f * sinf((float)i * 0.013f + phase) +
                  0.031f * cosf((float)i * 0.007f - phase);
    }
}

static void reference_attention(const float *q, const float *key,
                                const float *value, const uint32_t *selected,
                                float *out, uint32_t key_type,
                                uint32_t value_type,
                                uint32_t hot_start, uint32_t hot_window) {
    const float scale = 1.0f / sqrtf((float)HEAD_DIM);
    for (uint32_t head = 0; head < N_HEAD; head++) {
        const uint32_t kv_head = head / (N_HEAD / N_HEAD_KV);
        const float *query = q + (uint64_t)head * HEAD_DIM;
        float scores[N_SELECTED];
        float max_score = -INFINITY;
        for (uint32_t slot = 0; slot < N_SELECTED; slot++) {
            const uint32_t cell = selected[slot];
            const bool hot = hot_window != 0 && cell >= hot_start;
            const float *key_row = key +
                ((uint64_t)cell * N_HEAD_KV + kv_head) * HEAD_DIM;
            float score = 0.0f;
            for (uint32_t d = 0; d < HEAD_DIM; d++) {
                const float v = key_type == 0u || hot ? key_row[d] :
                    (key_type == 2u ?
                     bf16_to_f32(f32_to_bf16_bits(key_row[d])) :
                     f16_to_f32(f32_to_f16_bits(key_row[d])));
                score += query[d] * v;
            }
            scores[slot] = score * scale;
            if (scores[slot] > max_score) max_score = scores[slot];
        }
        float total = 0.0f;
        for (uint32_t slot = 0; slot < N_SELECTED; slot++) {
            scores[slot] = expf(scores[slot] - max_score);
            total += scores[slot];
        }
        for (uint32_t d = 0; d < HEAD_DIM; d++) {
            float weighted_value = 0.0f;
            for (uint32_t slot = 0; slot < N_SELECTED; slot++) {
                const uint32_t cell = selected[slot];
                const bool hot = hot_window != 0 && cell >= hot_start;
                const float *value_row = value +
                    ((uint64_t)cell * N_HEAD_KV + kv_head) * HEAD_DIM;
                const float v = value_type == 0u || hot ? value_row[d] :
                    (value_type == 2u ?
                     bf16_to_f32(f32_to_bf16_bits(value_row[d])) :
                     f16_to_f32(f32_to_f16_bits(value_row[d])));
                weighted_value += scores[slot] * v;
            }
            out[(uint64_t)head * HEAD_DIM + d] = weighted_value / total;
        }
    }
}

int main(void) {
    const uint32_t selected[N_SELECTED] = { 6, 1, 4, 0, 3 };
    const uint64_t q_elems = (uint64_t)N_HEAD * HEAD_DIM;
    const uint64_t kv_elems = (uint64_t)N_KV * N_HEAD_KV * HEAD_DIM;
    float *q = malloc((size_t)q_elems * sizeof(*q));
    float *key = malloc((size_t)kv_elems * sizeof(*key));
    float *value = malloc((size_t)kv_elems * sizeof(*value));
    float *reference = calloc((size_t)q_elems, sizeof(*reference));
    float *reference_f16 = calloc((size_t)q_elems, sizeof(*reference_f16));
    float *actual = calloc((size_t)q_elems, sizeof(*actual));
    float *actual_f16 = calloc((size_t)q_elems, sizeof(*actual_f16));
    float *reference_bf16 = calloc((size_t)q_elems, sizeof(*reference_bf16));
    float *actual_bf16 = calloc((size_t)q_elems, sizeof(*actual_bf16));
    float *reference_k32_v16 = calloc((size_t)q_elems, sizeof(*reference_k32_v16));
    float *reference_k16_v32 = calloc((size_t)q_elems, sizeof(*reference_k16_v32));
    float *reference_hybrid = calloc((size_t)q_elems, sizeof(*reference_hybrid));
    float *actual_k32_v16 = calloc((size_t)q_elems, sizeof(*actual_k32_v16));
    float *actual_k16_v32 = calloc((size_t)q_elems, sizeof(*actual_k16_v32));
    float *actual_hybrid = calloc((size_t)q_elems, sizeof(*actual_hybrid));
    float *actual_gqa2 = calloc((size_t)q_elems, sizeof(*actual_gqa2));
    float *actual_pipe2 = calloc((size_t)q_elems, sizeof(*actual_pipe2));
    float *actual_online = calloc((size_t)q_elems, sizeof(*actual_online));
    float *actual_online_gqa2 = calloc((size_t)q_elems,
                                       sizeof(*actual_online_gqa2));
    if (!q || !key || !value || !reference || !reference_f16 ||
        !actual || !actual_f16 || !reference_bf16 || !actual_bf16 ||
        !reference_k32_v16 ||
        !reference_k16_v32 || !reference_hybrid || !actual_k32_v16 ||
        !actual_k16_v32 || !actual_hybrid || !actual_gqa2 || !actual_pipe2 ||
        !actual_online || !actual_online_gqa2)
        return 1;
    fill(q, (size_t)q_elems, 0.4f);
    fill(key, (size_t)kv_elems, -0.8f);
    fill(value, (size_t)kv_elems, 1.7f);
    reference_attention(q, key, value, selected, reference_k32_v16,
                        0, 1, 0, 0);
    reference_attention(q, key, value, selected, reference_k16_v32,
                        1, 0, 0, 0);
    reference_attention(q, key, value, selected, reference_hybrid,
                        1, 1, 4, 3);
    reference_attention(q, key, value, selected, reference_bf16,
                        2, 2, 0, 0);

    const float scale = 1.0f / sqrtf((float)HEAD_DIM);
    for (uint32_t head = 0; head < N_HEAD; head++) {
        const uint32_t kv_head = head / (N_HEAD / N_HEAD_KV);
        const float *query = q + (uint64_t)head * HEAD_DIM;
        float scores[N_SELECTED];
        float max_score = -INFINITY;
        for (uint32_t slot = 0; slot < N_SELECTED; slot++) {
            const uint32_t cell = selected[slot];
            const float *key_row = key +
                ((uint64_t)cell * N_HEAD_KV + kv_head) * HEAD_DIM;
            float score = 0.0f;
            for (uint32_t d = 0; d < HEAD_DIM; d++) score += query[d] * key_row[d];
            scores[slot] = score * scale;
            if (scores[slot] > max_score) max_score = scores[slot];
        }
        float total = 0.0f;
        for (uint32_t slot = 0; slot < N_SELECTED; slot++) {
            scores[slot] = expf(scores[slot] - max_score);
            total += scores[slot];
        }
        for (uint32_t d = 0; d < HEAD_DIM; d++) {
            float weighted_value = 0.0f;
            for (uint32_t slot = 0; slot < N_SELECTED; slot++) {
                const uint32_t cell = selected[slot];
                const float *v = value +
                    ((uint64_t)cell * N_HEAD_KV + kv_head) * HEAD_DIM;
                weighted_value += scores[slot] * v[d];
            }
            reference[(uint64_t)head * HEAD_DIM + d] = weighted_value / total;
        }
    }
    for (uint32_t head = 0; head < N_HEAD; head++) {
        const uint32_t kv_head = head / (N_HEAD / N_HEAD_KV);
        const float *query = q + (uint64_t)head * HEAD_DIM;
        float scores[N_SELECTED];
        float max_score = -INFINITY;
        for (uint32_t slot = 0; slot < N_SELECTED; slot++) {
            const uint32_t cell = selected[slot];
            const float *key_row = key +
                ((uint64_t)cell * N_HEAD_KV + kv_head) * HEAD_DIM;
            float score = 0.0f;
            for (uint32_t d = 0; d < HEAD_DIM; d++)
                score += query[d] * f16_to_f32(f32_to_f16_bits(key_row[d]));
            scores[slot] = score * scale;
            if (scores[slot] > max_score) max_score = scores[slot];
        }
        float total = 0.0f;
        for (uint32_t slot = 0; slot < N_SELECTED; slot++) {
            scores[slot] = expf(scores[slot] - max_score);
            total += scores[slot];
        }
        for (uint32_t d = 0; d < HEAD_DIM; d++) {
            float weighted_value = 0.0f;
            for (uint32_t slot = 0; slot < N_SELECTED; slot++) {
                const uint32_t cell = selected[slot];
                const float *v = value +
                    ((uint64_t)cell * N_HEAD_KV + kv_head) * HEAD_DIM;
                weighted_value += scores[slot] *
                    f16_to_f32(f32_to_f16_bits(v[d]));
            }
            reference_f16[(uint64_t)head * HEAD_DIM + d] =
                weighted_value / total;
        }
    }

    ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc(q_elems * sizeof(float));
    ds4_gpu_tensor *keyt = ds4_gpu_tensor_alloc(kv_elems * sizeof(float));
    ds4_gpu_tensor *valuet = ds4_gpu_tensor_alloc(kv_elems * sizeof(float));
    ds4_gpu_tensor *keyt16 = ds4_gpu_tensor_alloc(kv_elems * sizeof(uint16_t));
    ds4_gpu_tensor *valuet16 = ds4_gpu_tensor_alloc(kv_elems * sizeof(uint16_t));
    ds4_gpu_tensor *keytbf16 = ds4_gpu_tensor_alloc(kv_elems * sizeof(uint16_t));
    ds4_gpu_tensor *valuetbf16 = ds4_gpu_tensor_alloc(kv_elems * sizeof(uint16_t));
    ds4_gpu_tensor *st = ds4_gpu_tensor_alloc(N_SELECTED * sizeof(uint32_t));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(q_elems * sizeof(float));
    ds4_gpu_tensor *out16 = ds4_gpu_tensor_alloc(q_elems * sizeof(float));
    ds4_gpu_tensor *hotkey = ds4_gpu_tensor_alloc(3u * N_HEAD_KV * HEAD_DIM * sizeof(float));
    ds4_gpu_tensor *hotvalue = ds4_gpu_tensor_alloc(3u * N_HEAD_KV * HEAD_DIM * sizeof(float));
    ds4_gpu_tensor *out_k32_v16 = ds4_gpu_tensor_alloc(q_elems * sizeof(float));
    ds4_gpu_tensor *out_k16_v32 = ds4_gpu_tensor_alloc(q_elems * sizeof(float));
    ds4_gpu_tensor *out_hybrid = ds4_gpu_tensor_alloc(q_elems * sizeof(float));
    ds4_gpu_tensor *out_bf16 = ds4_gpu_tensor_alloc(q_elems * sizeof(float));
    ds4_gpu_tensor *out_gqa2 = ds4_gpu_tensor_alloc(q_elems * sizeof(float));
    ds4_gpu_tensor *out_pipe2 = ds4_gpu_tensor_alloc(q_elems * sizeof(float));
    ds4_gpu_tensor *out_online = ds4_gpu_tensor_alloc(q_elems * sizeof(float));
    ds4_gpu_tensor *out_online_gqa2 =
        ds4_gpu_tensor_alloc(q_elems * sizeof(float));
    float *hotkey_host = malloc(3u * N_HEAD_KV * HEAD_DIM * sizeof(float));
    float *hotvalue_host = malloc(3u * N_HEAD_KV * HEAD_DIM * sizeof(float));
    if (!qt || !keyt || !valuet || !keyt16 || !valuet16 || !keytbf16 ||
        !valuetbf16 || !st || !out ||
        !out16 || !hotkey || !hotvalue || !out_k32_v16 || !out_k16_v32 ||
        !out_hybrid || !out_bf16 || !out_gqa2 || !out_pipe2 || !out_online ||
        !out_online_gqa2 ||
        !hotkey_host ||
        !hotvalue_host) {
        fprintf(stderr, "qwen attention: allocation failed\n");
        return 1;
    }
    for (uint32_t cell = 4; cell < N_KV; cell++) {
        memcpy(hotkey_host + (cell % 3u) * N_HEAD_KV * HEAD_DIM,
               key + (uint64_t)cell * N_HEAD_KV * HEAD_DIM,
               N_HEAD_KV * HEAD_DIM * sizeof(float));
        memcpy(hotvalue_host + (cell % 3u) * N_HEAD_KV * HEAD_DIM,
               value + (uint64_t)cell * N_HEAD_KV * HEAD_DIM,
               N_HEAD_KV * HEAD_DIM * sizeof(float));
    }
    if (!ds4_gpu_tensor_write(qt, 0, q, q_elems * sizeof(float)) ||
        !ds4_gpu_tensor_write(keyt, 0, key, kv_elems * sizeof(float)) ||
        !ds4_gpu_tensor_write(valuet, 0, value, kv_elems * sizeof(float)) ||
        !ds4_gpu_tensor_write(st, 0, selected, N_SELECTED * sizeof(uint32_t)) ||
        !ds4_gpu_begin_commands() ||
        !ds4_gpu_qwen_attention_indexed_tensor(
            out, qt, keyt, valuet, st, N_KV, N_SELECTED,
            N_HEAD, N_HEAD_KV, HEAD_DIM) ||
        !ds4_gpu_qwen_f32_to_f16_tensor(
            keyt16, keyt, (uint32_t)kv_elems) ||
        !ds4_gpu_qwen_f32_to_f16_tensor(
            valuet16, valuet, (uint32_t)kv_elems) ||
        !ds4_gpu_qwen_attention_indexed_f16_tensor(
            out16, qt, keyt16, valuet16, st, N_KV, N_SELECTED,
            N_HEAD, N_HEAD_KV, HEAD_DIM) ||
        !ds4_gpu_qwen_attention_indexed_mixed_tensor(
            out_k32_v16, qt, keyt, valuet16, st, N_KV, N_SELECTED,
            N_HEAD, N_HEAD_KV, HEAD_DIM, false, true) ||
        !ds4_gpu_qwen_attention_indexed_mixed_tensor(
            out_k16_v32, qt, keyt16, valuet, st, N_KV, N_SELECTED,
            N_HEAD, N_HEAD_KV, HEAD_DIM, true, false) ||
        !ds4_gpu_qwen_f32_to_packed_tensor(
            keytbf16, keyt, (uint32_t)kv_elems, 2u) ||
        !ds4_gpu_qwen_f32_to_packed_tensor(
            valuetbf16, valuet, (uint32_t)kv_elems, 2u) ||
        !ds4_gpu_qwen_attention_indexed_packed_tensor(
            out_bf16, qt, keytbf16, valuetbf16, st, N_KV, N_SELECTED,
            N_HEAD, N_HEAD_KV, HEAD_DIM, 2u, 2u) ||
        !ds4_gpu_qwen_attention_indexed_gqa2_tensor(
            out_gqa2, qt, keytbf16, valuetbf16, st, N_KV, N_SELECTED,
            N_HEAD, N_HEAD_KV, HEAD_DIM) ||
        !ds4_gpu_qwen_attention_indexed_pipe2_tensor(
            out_pipe2, qt, keytbf16, valuetbf16, st, N_KV, N_SELECTED,
            N_HEAD, N_HEAD_KV, HEAD_DIM) ||
        !ds4_gpu_qwen_attention_indexed_online_tensor(
            out_online, qt, keytbf16, valuetbf16, st, N_KV, N_SELECTED,
            N_HEAD, N_HEAD_KV, HEAD_DIM) ||
        !ds4_gpu_qwen_attention_indexed_online_gqa2_tensor(
            out_online_gqa2, qt, keytbf16, valuetbf16, st, N_KV, N_SELECTED,
            N_HEAD, N_HEAD_KV, HEAD_DIM) ||
        !ds4_gpu_tensor_write(hotkey, 0, hotkey_host,
                              3u * N_HEAD_KV * HEAD_DIM * sizeof(float)) ||
        !ds4_gpu_tensor_write(hotvalue, 0, hotvalue_host,
                              3u * N_HEAD_KV * HEAD_DIM * sizeof(float)) ||
        !ds4_gpu_qwen_attention_indexed_hybrid_tensor(
            out_hybrid, qt, keyt16, valuet16, hotkey, hotvalue, st,
            N_KV, N_SELECTED, N_HEAD, N_HEAD_KV, HEAD_DIM, 4, 3) ||
        !ds4_gpu_end_commands() ||
        !ds4_gpu_tensor_read(out, 0, actual, q_elems * sizeof(float)) ||
        !ds4_gpu_tensor_read(out16, 0, actual_f16,
                             q_elems * sizeof(float)) ||
        !ds4_gpu_tensor_read(out_k32_v16, 0, actual_k32_v16,
                             q_elems * sizeof(float)) ||
        !ds4_gpu_tensor_read(out_k16_v32, 0, actual_k16_v32,
                             q_elems * sizeof(float)) ||
        !ds4_gpu_tensor_read(out_bf16, 0, actual_bf16,
                             q_elems * sizeof(float)) ||
        !ds4_gpu_tensor_read(out_gqa2, 0, actual_gqa2,
                             q_elems * sizeof(float)) ||
        !ds4_gpu_tensor_read(out_pipe2, 0, actual_pipe2,
                             q_elems * sizeof(float)) ||
        !ds4_gpu_tensor_read(out_online, 0, actual_online,
                             q_elems * sizeof(float)) ||
        !ds4_gpu_tensor_read(out_online_gqa2, 0, actual_online_gqa2,
                             q_elems * sizeof(float)) ||
        !ds4_gpu_tensor_read(out_hybrid, 0, actual_hybrid,
                             q_elems * sizeof(float))) {
        fprintf(stderr, "qwen attention: dispatch/read failed\n");
        return 1;
    }

    double max_abs = 0.0;
    uint64_t max_id = 0;
    double max_abs_f16 = 0.0;
    uint64_t max_id_f16 = 0;
    double max_abs_k32_v16 = 0.0;
    double max_abs_k16_v32 = 0.0;
    double max_abs_hybrid = 0.0;
    double max_abs_bf16 = 0.0;
    double max_abs_gqa2 = 0.0;
    double max_pair_gqa2 = 0.0;
    double max_abs_pipe2 = 0.0;
    double max_pair_pipe2 = 0.0;
    double max_abs_online = 0.0;
    double max_pair_online = 0.0;
    double max_abs_online_gqa2 = 0.0;
    double max_pair_online_gqa2 = 0.0;
    for (uint64_t i = 0; i < q_elems; i++) {
        const double delta = fabs((double)actual[i] - reference[i]);
        if (delta > max_abs) {
            max_abs = delta;
            max_id = i;
        }
        const double delta_f16 = fabs(
            (double)actual_f16[i] - reference_f16[i]);
        if (delta_f16 > max_abs_f16) {
            max_abs_f16 = delta_f16;
            max_id_f16 = i;
        }
        const double delta_k32_v16 = fabs(
            (double)actual_k32_v16[i] - reference_k32_v16[i]);
        const double delta_k16_v32 = fabs(
            (double)actual_k16_v32[i] - reference_k16_v32[i]);
        const double delta_hybrid = fabs(
            (double)actual_hybrid[i] - reference_hybrid[i]);
        const double delta_bf16 = fabs(
            (double)actual_bf16[i] - reference_bf16[i]);
        const double delta_gqa2 = fabs(
            (double)actual_gqa2[i] - reference_bf16[i]);
        const double pair_gqa2 = fabs(
            (double)actual_gqa2[i] - actual_bf16[i]);
        const double delta_pipe2 = fabs(
            (double)actual_pipe2[i] - reference_bf16[i]);
        const double pair_pipe2 = fabs(
            (double)actual_pipe2[i] - actual_bf16[i]);
        const double delta_online = fabs(
            (double)actual_online[i] - reference_bf16[i]);
        const double pair_online = fabs(
            (double)actual_online[i] - actual_bf16[i]);
        const double delta_online_gqa2 = fabs(
            (double)actual_online_gqa2[i] - reference_bf16[i]);
        const double pair_online_gqa2 = fabs(
            (double)actual_online_gqa2[i] - actual_bf16[i]);
        if (delta_k32_v16 > max_abs_k32_v16)
            max_abs_k32_v16 = delta_k32_v16;
        if (delta_k16_v32 > max_abs_k16_v32)
            max_abs_k16_v32 = delta_k16_v32;
        if (delta_hybrid > max_abs_hybrid)
            max_abs_hybrid = delta_hybrid;
        if (delta_bf16 > max_abs_bf16)
            max_abs_bf16 = delta_bf16;
        if (delta_gqa2 > max_abs_gqa2)
            max_abs_gqa2 = delta_gqa2;
        if (pair_gqa2 > max_pair_gqa2)
            max_pair_gqa2 = pair_gqa2;
        if (delta_pipe2 > max_abs_pipe2)
            max_abs_pipe2 = delta_pipe2;
        if (pair_pipe2 > max_pair_pipe2)
            max_pair_pipe2 = pair_pipe2;
        if (delta_online > max_abs_online)
            max_abs_online = delta_online;
        if (pair_online > max_pair_online)
            max_pair_online = pair_online;
        if (delta_online_gqa2 > max_abs_online_gqa2)
            max_abs_online_gqa2 = delta_online_gqa2;
        if (pair_online_gqa2 > max_pair_online_gqa2)
            max_pair_online_gqa2 = pair_online_gqa2;
    }
    const double limit = 2.0e-4 * (1.0 + fabs((double)reference[max_id]));
    const double limit_f16 = 2.0e-4 *
        (1.0 + fabs((double)reference_f16[max_id_f16]));
    printf("qwen indexed attention: f32_max_abs=%.9g limit=%.9g id=%llu "
           "f16_max_abs=%.9g limit=%.9g id=%llu\n", max_abs, limit,
           (unsigned long long)max_id, max_abs_f16, limit_f16,
           (unsigned long long)max_id_f16);
    printf("qwen indexed attention mixed: k32_v16=%.9g k16_v32=%.9g "
           "bf16=%.9g hybrid=%.9g\n", max_abs_k32_v16, max_abs_k16_v32,
           max_abs_bf16, max_abs_hybrid);
    printf("qwen indexed attention GQA2 BF16: ref=%.9g pair=%.9g\n",
           max_abs_gqa2, max_pair_gqa2);
    printf("qwen indexed attention PIPE2 BF16: ref=%.9g pair=%.9g\n",
           max_abs_pipe2, max_pair_pipe2);
    printf("qwen indexed attention ONLINE BF16: ref=%.9g pair=%.9g\n",
           max_abs_online, max_pair_online);
    printf("qwen indexed attention ONLINE GQA2 BF16: ref=%.9g pair=%.9g\n",
           max_abs_online_gqa2, max_pair_online_gqa2);

    ds4_gpu_tensor_free(qt);
    ds4_gpu_tensor_free(keyt);
    ds4_gpu_tensor_free(valuet);
    ds4_gpu_tensor_free(keyt16);
    ds4_gpu_tensor_free(valuet16);
    ds4_gpu_tensor_free(keytbf16);
    ds4_gpu_tensor_free(valuetbf16);
    ds4_gpu_tensor_free(st);
    ds4_gpu_tensor_free(out);
    ds4_gpu_tensor_free(out16);
    ds4_gpu_tensor_free(hotkey);
    ds4_gpu_tensor_free(hotvalue);
    ds4_gpu_tensor_free(out_k32_v16);
    ds4_gpu_tensor_free(out_k16_v32);
    ds4_gpu_tensor_free(out_hybrid);
    ds4_gpu_tensor_free(out_bf16);
    ds4_gpu_tensor_free(out_gqa2);
    ds4_gpu_tensor_free(out_pipe2);
    ds4_gpu_tensor_free(out_online);
    ds4_gpu_tensor_free(out_online_gqa2);
    ds4_gpu_cleanup();
    free(q);
    free(key);
    free(value);
    free(reference);
    free(reference_f16);
    free(actual);
    free(actual_f16);
    free(reference_bf16);
    free(actual_bf16);
    free(reference_k32_v16);
    free(reference_k16_v32);
    free(reference_hybrid);
    free(actual_k32_v16);
    free(actual_k16_v32);
    free(actual_hybrid);
    free(actual_gqa2);
    free(actual_pipe2);
    free(actual_online);
    free(actual_online_gqa2);
    free(hotkey_host);
    free(hotvalue_host);
    const double mixed_limit = 2.0e-4;
    return max_abs <= limit && max_abs_f16 <= limit_f16 &&
           max_abs_k32_v16 <= mixed_limit &&
           max_abs_k16_v32 <= mixed_limit &&
           max_abs_bf16 <= mixed_limit &&
           max_abs_hybrid <= mixed_limit &&
           max_abs_gqa2 <= mixed_limit &&
           max_pair_gqa2 <= mixed_limit &&
           max_abs_pipe2 <= mixed_limit &&
           max_pair_pipe2 <= mixed_limit &&
           max_abs_online <= mixed_limit &&
           max_pair_online <= mixed_limit &&
           max_abs_online_gqa2 <= mixed_limit &&
           max_pair_online_gqa2 <= mixed_limit ? 0 : 1;
}
