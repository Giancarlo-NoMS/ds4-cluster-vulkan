#include "ds4_qwen4exp.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>

static uint64_t expected_mix(const uint32_t *tokens, uint32_t i,
                             uint32_t eos, const uint64_t *multipliers,
                             uint32_t n) {
    uint32_t context[3] = { tokens[i], eos, eos };
    bool cut = false;
    for (uint32_t s = 1; s < n; s++) {
        if (!cut && s <= i) context[s] = tokens[i - s];
        if (context[s] == eos) cut = true;
    }
    uint64_t mixed = (uint64_t)context[0] * multipliers[0];
    for (uint32_t j = 1; j < n; j++) {
        mixed ^= (uint64_t)context[j] * multipliers[j];
    }
    return mixed;
}

int main(void) {
    const uint32_t eos = 99;
    const uint32_t tokens[] = { 7, 11, eos, 13, 17 };
    const uint64_t multipliers[] = {
        UINT64_C(0x123456789abc), UINT64_C(0xfedcba987654),
        UINT64_C(0x102030405060),
    };
    const uint64_t offsets[] = { 10, 100, 1000, 10000 };
    const uint64_t sizes[] = { 97, 101, 1009, 10007 };
    int32_t rows[sizeof(tokens) / sizeof(tokens[0]) * 4] = {0};

    assert(ds4_qwen4exp_ple_hash_rows(tokens, 5, eos, 3, 2,
                                      multipliers, offsets, sizes, rows));
    for (uint32_t i = 0; i < 5; i++) {
        const uint64_t bigram = expected_mix(tokens, i, eos, multipliers, 2);
        const uint64_t trigram = expected_mix(tokens, i, eos, multipliers, 3);
        assert(rows[i * 4 + 0] == (int32_t)(bigram % sizes[0] + offsets[0]));
        assert(rows[i * 4 + 1] == (int32_t)(bigram % sizes[1] + offsets[1]));
        assert(rows[i * 4 + 2] == (int32_t)(trigram % sizes[2] + offsets[2]));
        assert(rows[i * 4 + 3] == (int32_t)(trigram % sizes[3] + offsets[3]));
    }

    assert(!ds4_qwen4exp_ple_hash_rows(NULL, 1, eos, 3, 2,
                                       multipliers, offsets, sizes, rows));
    uint64_t invalid_sizes[] = { 0, 1, 1, 1 };
    assert(!ds4_qwen4exp_ple_hash_rows(tokens, 5, eos, 3, 2,
                                       multipliers, offsets, invalid_sizes, rows));

    /* IQ4_NL gather: one block per row, with d=1.  Nibble 8 maps to 1 and
     * nibble 0 maps to -127 in the canonical GGML IQ4_NL codebook. */
    uint8_t table[2 * 18] = { 0 };
    table[0] = 0x00;
    table[1] = 0x3c; /* f16(1.0) */
    for (uint32_t i = 0; i < 16; i++) table[2 + i] = 0x88;
    table[18] = 0x00;
    table[19] = 0x3c;
    table[20] = 0x00;
    int32_t gather_ids[] = { 0, 1 };
    float gathered[2 * 32] = { 0 };
    assert(ds4_qwen4exp_ple_gather_iq4_nl_f32(
        table, sizeof(table), 2, gather_ids, 1, 2, 32, gathered));
    for (uint32_t i = 0; i < 32; i++) {
        assert(gathered[i] == 1.0f);
        assert(gathered[32 + i] == -127.0f);
    }
    int32_t bad_id[] = { 2 };
    assert(!ds4_qwen4exp_ple_gather_iq4_nl_f32(
        table, sizeof(table), 2, bad_id, 1, 1, 32, gathered));

    /* Chunked PLE must use the same delayed-convolution history as a single
     * prefill.  This tiny shape keeps the matrices readable while retaining
     * two streams and a non-zero dilation/history path. */
    enum { nt = 4, ns = 2, nh = 4, heads = 2, row_dim = 2,
           hc = ns * nh, conv_k = 2, dilation = 2, hist = 2 };
    float hidden[nt * hc];
    float ple_rows[nt * nh];
    for (uint32_t t = 0; t < nt; t++) {
        for (uint32_t i = 0; i < hc; i++) {
            hidden[t * hc + i] = 0.1f * (float)(1 + t * hc + i);
        }
        for (uint32_t i = 0; i < nh; i++) {
            ple_rows[t * nh + i] = 0.2f * (float)(1 + t * nh + i);
        }
    }
    float ple_key[hc * nh] = { 0 };
    for (uint32_t row = 0; row < hc; row++) ple_key[row * nh + row % nh] = 1.0f;
    float ple_value[nh * nh] = { 0 };
    for (uint32_t row = 0; row < nh; row++) ple_value[row * nh + row] = 1.0f;
    float norm_key[hc], norm_query[hc], norm_conv[hc];
    for (uint32_t i = 0; i < hc; i++) {
        norm_key[i] = 1.0f;
        norm_query[i] = 1.0f;
        norm_conv[i] = 1.0f;
    }
    /* API storage is channel-major for the GGML [kernel, channel] tensor:
     * each channel has [tap0, tap1]. Tap 0 reads two positions back. */
    float conv1d[hc * conv_k] = { 0 };
    for (uint32_t channel = 0; channel < hc; channel++) {
        conv1d[channel * conv_k] = 1.0f;
    }
    float one_shot[nt * hc] = { 0 };
    float one_history[hist * hc] = { 0 };
    assert(ds4_qwen4exp_ple_apply_f32(
        hidden, ple_rows, nt, ns, nh, heads, row_dim,
        ple_key, ple_value, norm_key, norm_query, norm_conv, conv1d,
        conv_k, dilation, NULL, 0, 1.0e-5f, one_history, one_shot));

    float first_history[hist * hc] = { 0 };
    float chunked[nt * hc] = { 0 };
    assert(ds4_qwen4exp_ple_apply_f32(
        hidden, ple_rows, 2, ns, nh, heads, row_dim,
        ple_key, ple_value, norm_key, norm_query, norm_conv, conv1d,
        conv_k, dilation, NULL, 0, 1.0e-5f, first_history, chunked));
    assert(ds4_qwen4exp_ple_apply_f32(
        hidden + 2 * hc, ple_rows + 2 * nh, 2, ns, nh, heads, row_dim,
        ple_key, ple_value, norm_key, norm_query, norm_conv, conv1d,
        conv_k, dilation, first_history, hist, 1.0e-5f,
        NULL, chunked + 2 * hc));
    for (uint32_t i = 0; i < 2 * hc; i++) {
        const float a = one_shot[2 * hc + i];
        const float b = chunked[2 * hc + i];
        assert(fabsf(a - b) <= 2.0e-5f * (1.0f + fabsf(a)));
    }
    return 0;
}
