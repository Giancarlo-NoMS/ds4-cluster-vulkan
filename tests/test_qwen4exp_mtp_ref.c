/*
 * Qwen MTP predictor reference tests (plan_mtp.md §3, phase 2 component
 * oracle).
 *
 * The suite covers three layers:
 *   1. raw GGUF row decode / matvec (Q8_0, BF16, F32) and weighted RMSNorm;
 *   2. state mechanics and rejection of malformed payloads/positions;
 *   3. a full crafted one-step graph where the non-identity paths are zeroed,
 *      so the expected logits can be derived from the public RMSNorm oracle
 *      without duplicating the graph.
 *
 * The real 3.84 GiB artifact is not needed; the full-model fixed-input dump
 * belongs to the Vulkan comparison tier.
 */
#include "ds4_qwen4exp.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            exit(EXIT_FAILURE);                                              \
        }                                                                    \
    } while (0)

#define KINDS DS4_QWEN4EXP_MTP_TENSOR_KIND_COUNT

static uint16_t ref_f32_to_f16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = bits & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        const uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_mant = mant >> shift;
        const uint32_t round_bit = (mant >> (shift - 1)) & 1u;
        const uint32_t sticky = mant & ((1u << (shift - 1)) - 1u);
        if (round_bit && (sticky || (half_mant & 1u))) half_mant++;
        return (uint16_t)(sign | half_mant);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    if (mant & 0x1000u) {
        mant += 0x2000u;
        if (mant & 0x800000u) {
            mant = 0;
            exp++;
            if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static uint64_t q8_row_bytes(uint32_t in_dim) {
    return (uint64_t)(in_dim / 32u) * 34u;
}

static void q8_set_row(uint8_t *payload, uint32_t in_dim, uint64_t row,
                       float scale, const int8_t *values) {
    const uint64_t blocks = in_dim / 32u;
    uint8_t *p = payload + row * blocks * 34u;
    for (uint64_t b = 0; b < blocks; b++) {
        const uint16_t d = ref_f32_to_f16(scale);
        memcpy(p, &d, sizeof(d));
        memcpy(p + 2, values + b * 32u, 32u);
        p += 34u;
    }
}

typedef struct {
    ds4_qwen4exp_mtp_config cfg;
    ds4_qwen4exp_mtp_tensor tensors[KINDS];
    uint8_t *storage[KINDS];
} mtp_fixture;

static uint64_t kind_bytes(const ds4_qwen4exp_mtp_config *c, int kind) {
    const uint64_t E = c->n_embd;
    const uint64_t HC = c->n_streams;
    const uint64_t hc_dim = HC * E;
    const uint64_t q_dim = (uint64_t)c->n_head * c->head_dim;
    const uint64_t kv_dim = (uint64_t)c->n_head_kv * c->head_dim;
    const uint64_t Di = c->indexer_head_dim;
    const uint64_t idx_dim = (uint64_t)c->n_indexer_head * Di;
    const uint64_t f32 = sizeof(float);
    switch (kind) {
    case DS4_QWEN4EXP_MTP_TOKEN_EMBD:
    case DS4_QWEN4EXP_MTP_OUTPUT:
        return (uint64_t)c->n_vocab * q8_row_bytes((uint32_t)E);
    case DS4_QWEN4EXP_MTP_ATTN_K:
    case DS4_QWEN4EXP_MTP_ATTN_V:
        return kv_dim * q8_row_bytes((uint32_t)E);
    case DS4_QWEN4EXP_MTP_ATTN_Q:
        return 2u * q_dim * q8_row_bytes((uint32_t)E);
    case DS4_QWEN4EXP_MTP_ATTN_OUTPUT:
        return E * q8_row_bytes((uint32_t)q_dim);
    case DS4_QWEN4EXP_MTP_ATTN_K_NORM:
    case DS4_QWEN4EXP_MTP_ATTN_Q_NORM:
        return (uint64_t)c->head_dim * f32;
    case DS4_QWEN4EXP_MTP_FFN_GATE_INP:
        return (uint64_t)c->n_expert * E * f32;
    case DS4_QWEN4EXP_MTP_FFN_GATE_INP_SHEXP:
        return E * f32;
    case DS4_QWEN4EXP_MTP_FFN_GATE_SHEXP:
    case DS4_QWEN4EXP_MTP_FFN_UP_SHEXP:
        return (uint64_t)c->n_expert_shared_ff * q8_row_bytes((uint32_t)E);
    case DS4_QWEN4EXP_MTP_FFN_DOWN_SHEXP:
        return E * q8_row_bytes(c->n_expert_shared_ff);
    case DS4_QWEN4EXP_MTP_FFN_GATE_EXPS:
    case DS4_QWEN4EXP_MTP_FFN_UP_EXPS:
        return (uint64_t)c->n_expert * c->n_expert_ff *
               q8_row_bytes((uint32_t)E);
    case DS4_QWEN4EXP_MTP_FFN_DOWN_EXPS:
        return (uint64_t)c->n_expert * (E * q8_row_bytes(c->n_expert_ff));
    case DS4_QWEN4EXP_MTP_HC_ATTN_DOWN:
    case DS4_QWEN4EXP_MTP_HC_FFN_DOWN:
    case DS4_QWEN4EXP_MTP_NEXTN_HC_HEAD_DOWN:
        return (uint64_t)c->hc_low_rank * q8_row_bytes((uint32_t)hc_dim);
    case DS4_QWEN4EXP_MTP_HC_ATTN_UP:
    case DS4_QWEN4EXP_MTP_HC_FFN_UP:
    case DS4_QWEN4EXP_MTP_NEXTN_HC_HEAD_UP:
        return hc_dim * q8_row_bytes(c->hc_low_rank);
    case DS4_QWEN4EXP_MTP_HC_ATTN_INJECT:
    case DS4_QWEN4EXP_MTP_HC_FFN_INJECT:
        return HC * q8_row_bytes((uint32_t)hc_dim);
    case DS4_QWEN4EXP_MTP_HC_ATTN_NORM:
    case DS4_QWEN4EXP_MTP_HC_FFN_NORM:
    case DS4_QWEN4EXP_MTP_NEXTN_HC_HEAD_NORM:
    case DS4_QWEN4EXP_MTP_NEXTN_HNORM:
        return hc_dim * f32;
    case DS4_QWEN4EXP_MTP_NEXTN_ENORM:
        return E * f32;
    case DS4_QWEN4EXP_MTP_INDEXER_K_NORM:
    case DS4_QWEN4EXP_MTP_INDEXER_Q_NORM:
        return Di * f32;
    case DS4_QWEN4EXP_MTP_INDEXER_K_PROJ:
        return Di * (uint64_t)sizeof(uint16_t) * E;
    case DS4_QWEN4EXP_MTP_INDEXER_Q_PROJ:
        return idx_dim * (uint64_t)sizeof(uint16_t) * E;
    case DS4_QWEN4EXP_MTP_NEXTN_EH_PROJ:
        return E * q8_row_bytes((uint32_t)(2u * E));
    default:
        fprintf(stderr, "unknown kind %d\n", kind);
        exit(EXIT_FAILURE);
    }
}

static uint32_t kind_dtype(const ds4_qwen4exp_mtp_config *c, int kind) {
    (void)c;
    switch (kind) {
    case DS4_QWEN4EXP_MTP_TOKEN_EMBD:
    case DS4_QWEN4EXP_MTP_OUTPUT:
    case DS4_QWEN4EXP_MTP_ATTN_K:
    case DS4_QWEN4EXP_MTP_ATTN_OUTPUT:
    case DS4_QWEN4EXP_MTP_ATTN_Q:
    case DS4_QWEN4EXP_MTP_ATTN_V:
    case DS4_QWEN4EXP_MTP_FFN_DOWN_EXPS:
    case DS4_QWEN4EXP_MTP_FFN_DOWN_SHEXP:
    case DS4_QWEN4EXP_MTP_FFN_GATE_EXPS:
    case DS4_QWEN4EXP_MTP_FFN_GATE_SHEXP:
    case DS4_QWEN4EXP_MTP_FFN_UP_EXPS:
    case DS4_QWEN4EXP_MTP_FFN_UP_SHEXP:
    case DS4_QWEN4EXP_MTP_HC_ATTN_DOWN:
    case DS4_QWEN4EXP_MTP_HC_ATTN_INJECT:
    case DS4_QWEN4EXP_MTP_HC_ATTN_UP:
    case DS4_QWEN4EXP_MTP_HC_FFN_DOWN:
    case DS4_QWEN4EXP_MTP_HC_FFN_INJECT:
    case DS4_QWEN4EXP_MTP_HC_FFN_UP:
    case DS4_QWEN4EXP_MTP_NEXTN_EH_PROJ:
    case DS4_QWEN4EXP_MTP_NEXTN_HC_HEAD_DOWN:
    case DS4_QWEN4EXP_MTP_NEXTN_HC_HEAD_UP:
        return DS4_QWEN4EXP_MTP_DTYPE_Q8_0;
    case DS4_QWEN4EXP_MTP_INDEXER_K_PROJ:
    case DS4_QWEN4EXP_MTP_INDEXER_Q_PROJ:
        return DS4_QWEN4EXP_MTP_DTYPE_BF16;
    default:
        return DS4_QWEN4EXP_MTP_DTYPE_F32;
    }
}

static void fixture_alloc(mtp_fixture *fx, const ds4_qwen4exp_mtp_config *c) {
    memset(fx, 0, sizeof(*fx));
    fx->cfg = *c;
    for (int k = 0; k < KINDS; k++) {
        const uint64_t bytes = kind_bytes(c, k);
        CHECK(bytes > 0);
        fx->storage[k] = (uint8_t *)calloc(1, (size_t)bytes);
        CHECK(fx->storage[k] != NULL);
        fx->tensors[k].data = fx->storage[k];
        fx->tensors[k].bytes = bytes;
        fx->tensors[k].dtype = kind_dtype(c, k);
    }
}

static void fixture_free(mtp_fixture *fx) {
    for (int k = 0; k < KINDS; k++) free(fx->storage[k]);
    memset(fx, 0, sizeof(*fx));
}

static void fixture_zero_weights(mtp_fixture *fx) {
    /* calloc already produced zero scales and zero quantized values. */
    for (int k = 0; k < KINDS; k++) {
        memset(fx->storage[k], 0, (size_t)fx->tensors[k].bytes);
    }
}

/* Identity-shaped overrides for the crafted full-step test. */
static void fixture_crafted_weights(mtp_fixture *fx) {
    const ds4_qwen4exp_mtp_config *c = &fx->cfg;
    const uint32_t E = c->n_embd;
    fixture_zero_weights(fx);

    int8_t values[64];
    /* token_embd row 0: all ones (d=1). */
    memset(values, 1, sizeof(values));
    q8_set_row(fx->storage[DS4_QWEN4EXP_MTP_TOKEN_EMBD], E, 0, 1.0f, values);
    /* nextn_enorm / nextn_hnorm: unit weights. */
    float *enorm = (float *)fx->storage[DS4_QWEN4EXP_MTP_NEXTN_ENORM];
    float *hnorm = (float *)fx->storage[DS4_QWEN4EXP_MTP_NEXTN_HNORM];
    for (uint32_t i = 0; i < E; i++) enorm[i] = 1.0f;
    for (uint32_t i = 0; i < (uint32_t)(c->n_streams * E); i++) hnorm[i] = 1.0f;
    /* eh_proj row r: first half zero (W_e), second half one-hot at r (W_h). */
    for (uint32_t r = 0; r < E; r++) {
        memset(values, 0, 2u * E);
        values[E + r] = 1;
        q8_set_row(fx->storage[DS4_QWEN4EXP_MTP_NEXTN_EH_PROJ], 2u * E, r,
                   1.0f, values);
    }
    /* head norm unit weights; output row r one-hot at r. */
    float *head_norm =
        (float *)fx->storage[DS4_QWEN4EXP_MTP_NEXTN_HC_HEAD_NORM];
    for (uint32_t i = 0; i < (uint32_t)(c->n_streams * E); i++) {
        head_norm[i] = 1.0f;
    }
    for (uint32_t r = 0; r < c->n_vocab; r++) {
        memset(values, 0, E);
        values[r % E] = (r < E) ? 1 : 0;
        q8_set_row(fx->storage[DS4_QWEN4EXP_MTP_OUTPUT], E, r, 1.0f, values);
    }
    /* Keep the head mix gate at sigmoid(0)=0.5. */
}

static void test_q8_decode(void) {
    enum { in_dim = 64 };
    uint8_t payload[2 * 34];
    memset(payload, 0, sizeof(payload));
    int8_t values[64];
    for (int i = 0; i < 32; i++) values[i] = (int8_t)(i - 16);
    for (int i = 0; i < 32; i++) values[32 + i] = (int8_t)(15 - i);
    q8_set_row(payload, in_dim, 0, 0.5f, values);

    float out[in_dim];
    CHECK(ds4_qwen4exp_mtp_row_f32(payload, sizeof(payload),
                                   DS4_QWEN4EXP_MTP_DTYPE_Q8_0, 0, in_dim,
                                   out));
    for (int i = 0; i < 32; i++) {
        CHECK(fabsf(out[i] - 0.5f * (float)(i - 16)) < 1e-6f);
    }
    for (int i = 0; i < 32; i++) {
        CHECK(fabsf(out[32 + i] - 0.5f * (float)(15 - i)) < 1e-6f);
    }
    /* Rejections: truncated payload, row out of range, ragged in_dim. */
    CHECK(!ds4_qwen4exp_mtp_row_f32(payload, sizeof(payload) - 1,
                                    DS4_QWEN4EXP_MTP_DTYPE_Q8_0, 0, in_dim,
                                    out));
    CHECK(!ds4_qwen4exp_mtp_row_f32(payload, sizeof(payload),
                                    DS4_QWEN4EXP_MTP_DTYPE_Q8_0, 1, in_dim,
                                    out));
    CHECK(!ds4_qwen4exp_mtp_row_f32(payload, sizeof(payload),
                                    DS4_QWEN4EXP_MTP_DTYPE_Q8_0, 0, 33, out));
    CHECK(!ds4_qwen4exp_mtp_row_f32(payload, sizeof(payload), 99u, 0, in_dim,
                                    out));
    puts("qwen4exp mtp ref: Q8_0 row decode ok");
}

static void test_bf16_f32_decode(void) {
    uint16_t bf16[4] = {0x3fc0u, 0xc000u, 0x0000u, 0x3f80u}; /* 1.5 -2 0 1 */
    float out[4];
    CHECK(ds4_qwen4exp_mtp_row_f32(bf16, sizeof(bf16),
                                   DS4_QWEN4EXP_MTP_DTYPE_BF16, 0, 4, out));
    CHECK(out[0] == 1.5f && out[1] == -2.0f && out[2] == 0.0f && out[3] == 1.0f);

    const float f32[3] = {-1.25f, 0.0f, 42.5f};
    CHECK(ds4_qwen4exp_mtp_row_f32(f32, sizeof(f32),
                                   DS4_QWEN4EXP_MTP_DTYPE_F32, 0, 3, out));
    CHECK(out[0] == -1.25f && out[1] == 0.0f && out[2] == 42.5f);
    puts("qwen4exp mtp ref: BF16/F32 row decode ok");
}

static void test_matvec(void) {
    enum { in_dim = 32, rows = 2 };
    uint8_t payload[rows * 34];
    memset(payload, 0, sizeof(payload));
    int8_t ones[32];
    for (int i = 0; i < 32; i++) ones[i] = 1;
    q8_set_row(payload, in_dim, 0, 1.0f, ones);
    int8_t ramp[32];
    for (int i = 0; i < 32; i++) ramp[i] = (int8_t)(i - 16);
    q8_set_row(payload, in_dim, 1, 1.0f, ramp);

    float x[in_dim];
    for (int i = 0; i < 32; i++) x[i] = 1.0f;
    float out[rows];
    float rowbuf[in_dim];
    CHECK(ds4_qwen4exp_mtp_matvec_rows_f32(payload, sizeof(payload),
                                           DS4_QWEN4EXP_MTP_DTYPE_Q8_0, 0,
                                           rows, in_dim, x, out, rowbuf));
    CHECK(out[0] == 32.0f);
    CHECK(out[1] == -16.0f); /* -16 + -15 + ... + 15 = -16 */
    CHECK(!ds4_qwen4exp_mtp_matvec_rows_f32(payload, sizeof(payload),
                                            DS4_QWEN4EXP_MTP_DTYPE_Q8_0, 1,
                                            rows, in_dim, x, out, rowbuf));
    puts("qwen4exp mtp ref: matvec rows ok");
}

static void test_rms_norm(void) {
    const float x[2] = {3.0f, 4.0f};
    float out[2];
    CHECK(ds4_qwen4exp_rms_norm_weight_f32(x, NULL, 2, 0.0f, out));
    const float inv = 1.0f / sqrtf(12.5f);
    CHECK(fabsf(out[0] - 3.0f * inv) < 1e-6f);
    CHECK(fabsf(out[1] - 4.0f * inv) < 1e-6f);
    const float w[2] = {1.0f, 2.0f};
    CHECK(ds4_qwen4exp_rms_norm_weight_f32(x, w, 2, 0.0f, out));
    CHECK(fabsf(out[1] - 8.0f * inv) < 1e-6f);
    puts("qwen4exp mtp ref: weighted RMSNorm ok");
}

static void tiny_config(ds4_qwen4exp_mtp_config *c) {
    memset(c, 0, sizeof(*c));
    c->n_embd = 32u;
    c->n_streams = 2u;
    c->hc_low_rank = 32u;
    c->n_vocab = 64u;
    c->n_head = 2u;
    c->n_head_kv = 1u;
    c->head_dim = 32u;
    c->rotary_dim = 8u;
    c->rope_freq_base = 10000000.0f;
    c->n_indexer_head = 2u;
    c->indexer_head_dim = 8u;
    c->indexer_top_k = 4u;
    c->indexer_compress_ratio = 2u;
    c->n_expert = 4u;
    c->n_expert_used = 2u;
    c->n_expert_ff = 32u;
    c->n_expert_shared_ff = 32u;
    c->context_length = 8u;
    c->eps = 1e-6f;
}

static void test_zero_weights_step(void) {
    mtp_fixture fx;
    ds4_qwen4exp_mtp_config c;
    tiny_config(&c);
    fixture_alloc(&fx, &c);
    fixture_zero_weights(&fx);

    ds4_qwen4exp_mtp_state *st = ds4_qwen4exp_mtp_state_create(&c);
    CHECK(st != NULL);
    float R[64];
    float logits[64];
    float streams[64];
    for (int i = 0; i < 64; i++) R[i] = (float)(i % 5) - 2.0f;
    memset(logits, 0x7f, sizeof(logits));

    CHECK(ds4_qwen4exp_mtp_step_f32(&c, fx.tensors, st, R, 0, 0, logits,
                                    streams));
    CHECK(ds4_qwen4exp_mtp_state_position(st) == 1u);
    for (uint32_t v = 0; v < c.n_vocab; v++) {
        CHECK(isfinite(logits[v]));
        CHECK(logits[v] == 0.0f);
        CHECK(streams[v] == 0.0f);
    }
    /* Lowest token id wins a full tie. */
    CHECK(ds4_qwen4exp_mtp_argmax(logits, c.n_vocab) == 0u);

    /* Determinism: a fresh state over the same inputs is bit-identical. */
    ds4_qwen4exp_mtp_state *st2 = ds4_qwen4exp_mtp_state_create(&c);
    CHECK(st2 != NULL);
    float logits2[64];
    CHECK(ds4_qwen4exp_mtp_step_f32(&c, fx.tensors, st2, R, 0, 0, logits2,
                                    NULL));
    CHECK(memcmp(logits, logits2, sizeof(logits)) == 0);

    /* Multiple steps advance and stay finite. */
    CHECK(ds4_qwen4exp_mtp_step_f32(&c, fx.tensors, st, R, 1, 1, logits,
                                    streams));
    CHECK(ds4_qwen4exp_mtp_state_position(st) == 2u);

    ds4_qwen4exp_mtp_state_free(st);
    ds4_qwen4exp_mtp_state_free(st2);
    fixture_free(&fx);
    puts("qwen4exp mtp ref: zero-weight step/argmax/determinism ok");
}

static void test_crafted_step(void) {
    mtp_fixture fx;
    ds4_qwen4exp_mtp_config c;
    tiny_config(&c);
    fixture_alloc(&fx, &c);
    fixture_crafted_weights(&fx);

    const uint32_t E = c.n_embd;
    const uint32_t HC = c.n_streams;
    const uint32_t hc_dim = E * HC;
    float R[64];
    for (uint32_t s = 0; s < HC; s++) {
        for (uint32_t d = 0; d < E; d++) {
            R[s * E + d] = 0.25f * (float)((s + 1u) * (d % 7u)) - 0.5f;
        }
    }

    ds4_qwen4exp_mtp_state *st = ds4_qwen4exp_mtp_state_create(&c);
    CHECK(st != NULL);
    float logits[64];
    float streams[64];
    CHECK(ds4_qwen4exp_mtp_step_f32(&c, fx.tensors, st, R, 0, 0, logits,
                                    streams));

    /* Expected chain: hn = rms(R) with unit weights; rprime = hn (W_e zero,
     * W_h identity); attention/MoE zero leaves rprime unchanged; the head
     * mix has zero up weights so its gate is sigmoid(0)=0.5 and mixed =
     * mean_s(rms(hn_s))*0.5; the output head is an identity map. */
    float hn[64];
    for (uint32_t s = 0; s < HC; s++) {
        CHECK(ds4_qwen4exp_rms_norm_weight_f32(R + s * E, NULL, E, c.eps,
                                               hn + s * E));
    }
    float xn[64];
    for (uint32_t s = 0; s < HC; s++) {
        CHECK(ds4_qwen4exp_rms_norm_weight_f32(hn + s * E, NULL, E, c.eps,
                                               xn + s * E));
    }
    for (uint32_t d = 0; d < E; d++) {
        float want = 0.0f;
        for (uint32_t s = 0; s < HC; s++) want += xn[s * E + d];
        want *= 0.5f / (float)HC;
        CHECK(fabsf(logits[d] - want) < 2e-5f * (1.0f + fabsf(want)));
    }
    for (uint32_t v = E; v < c.n_vocab; v++) CHECK(logits[v] == 0.0f);
    (void)hc_dim;

    /* Recursive continuation: the returned feedback is a valid input for the
     * next step, so a 4-cycle run exercises multi-row selection (n_kv < the
     * selector capacity), RoPE positions and cache growth.  Attention/MoE
     * weights are still zero, so the step stays finite and deterministic. */
    float next[64];
    memcpy(next, streams, sizeof(next));
    for (uint32_t pos = 1; pos < 4; pos++) {
        CHECK(ds4_qwen4exp_mtp_step_f32(&c, fx.tensors, st, next, 1u, pos,
                                        logits, streams));
        CHECK(ds4_qwen4exp_mtp_state_position(st) == pos + 1u);
        for (uint32_t v = 0; v < c.n_vocab; v++) CHECK(isfinite(logits[v]));
        memcpy(next, streams, sizeof(next));
    }

    ds4_qwen4exp_mtp_state_free(st);
    fixture_free(&fx);
    puts("qwen4exp mtp ref: crafted step matches public oracle ok");
}

static void test_rejections(void) {
    mtp_fixture fx;
    ds4_qwen4exp_mtp_config c;
    tiny_config(&c);
    fixture_alloc(&fx, &c);
    fixture_zero_weights(&fx);

    ds4_qwen4exp_mtp_state *st = ds4_qwen4exp_mtp_state_create(&c);
    CHECK(st != NULL);
    float R[64] = {0};
    float logits[64];

    CHECK(!ds4_qwen4exp_mtp_step_f32(&c, fx.tensors, st, R, 0, 1, logits,
                                     NULL)); /* position != committed */
    CHECK(ds4_qwen4exp_mtp_state_position(st) == 0u);
    CHECK(!ds4_qwen4exp_mtp_step_f32(&c, fx.tensors, st, R, c.n_vocab, 0,
                                     logits, NULL));
    CHECK(!ds4_qwen4exp_mtp_step_f32(&c, fx.tensors, st, NULL, 0, 0, logits,
                                     NULL));

    /* Truncated payload must fail before the state advances. */
    const uint64_t saved = fx.tensors[DS4_QWEN4EXP_MTP_ATTN_K].bytes;
    fx.tensors[DS4_QWEN4EXP_MTP_ATTN_K].bytes = saved - 1u;
    CHECK(!ds4_qwen4exp_mtp_step_f32(&c, fx.tensors, st, R, 0, 0, logits,
                                     NULL));
    CHECK(ds4_qwen4exp_mtp_state_position(st) == 0u);
    fx.tensors[DS4_QWEN4EXP_MTP_ATTN_K].bytes = saved;

    /* A different geometry cannot drive a state created for another one. */
    ds4_qwen4exp_mtp_config other = c;
    other.eps = 1e-5f;
    CHECK(!ds4_qwen4exp_mtp_step_f32(&other, fx.tensors, st, R, 0, 0, logits,
                                     NULL));
    CHECK(ds4_qwen4exp_mtp_state_position(st) == 0u);

    ds4_qwen4exp_mtp_state_free(st);

    /* Capacity: context 1 admits position 0 only. */
    ds4_qwen4exp_mtp_config cap = c;
    cap.context_length = 1u;
    ds4_qwen4exp_mtp_state *one = ds4_qwen4exp_mtp_state_create(&cap);
    CHECK(one != NULL);
    CHECK(ds4_qwen4exp_mtp_step_f32(&cap, fx.tensors, one, R, 0, 0, logits,
                                    NULL));
    CHECK(!ds4_qwen4exp_mtp_step_f32(&cap, fx.tensors, one, R, 0, 1, logits,
                                     NULL));
    ds4_qwen4exp_mtp_state_free(one);

    fixture_free(&fx);
    puts("qwen4exp mtp ref: rejection and capacity guards ok");
}

static void test_default_config(void) {
    ds4_qwen4exp_mtp_config c;
    CHECK(ds4_qwen4exp_default_mtp_config(&c));
    CHECK(c.n_embd == 2560u && c.n_streams == 4u && c.hc_low_rank == 320u);
    CHECK(c.n_vocab == 248320u);
    CHECK(c.n_head == 24u && c.n_head_kv == 2u && c.head_dim == 256u);
    CHECK(c.rotary_dim == 64u && c.n_indexer_head == 4u);
    CHECK(c.indexer_head_dim == 128u && c.indexer_top_k == 2048u);
    CHECK(c.indexer_compress_ratio == 4u);
    CHECK(c.n_expert == 512u && c.n_expert_used == 10u);
    CHECK(c.n_expert_ff == 640u && c.n_expert_shared_ff == 640u);
    CHECK(c.eps == 1e-6f);
    ds4_qwen4exp_mtp_state *st = ds4_qwen4exp_mtp_state_create(&c);
    CHECK(st != NULL);
    CHECK(ds4_qwen4exp_mtp_state_position(st) == 0u);
    ds4_qwen4exp_mtp_state_free(st);
    puts("qwen4exp mtp ref: default config ok");
}

int main(void) {
    test_q8_decode();
    test_bf16_f32_decode();
    test_matvec();
    test_rms_norm();
    test_default_config();
    test_zero_weights_step();
    test_crafted_step();
    test_rejections();
    puts("qwen4exp mtp ref: ok");
    return EXIT_SUCCESS;
}
