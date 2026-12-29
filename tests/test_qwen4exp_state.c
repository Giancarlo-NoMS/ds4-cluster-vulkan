#include "ds4_qwen4exp.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint64_t expected_mix(uint32_t token, const uint32_t *history,
                             uint32_t history_len, uint32_t eos,
                             const uint64_t *multipliers, uint32_t ngram) {
    uint32_t context[32] = {0};
    context[0] = token;
    bool cut = false;
    for (uint32_t s = 1; s < ngram; s++) {
        if (cut || s > history_len) {
            context[s] = eos;
        } else {
            context[s] = history[history_len - s];
        }
        if (context[s] == eos) cut = true;
    }
    uint64_t mixed = (uint64_t)context[0] * multipliers[0];
    for (uint32_t s = 1; s < ngram; s++) {
        mixed ^= (uint64_t)context[s] * multipliers[s];
    }
    return mixed;
}

static void assert_rows(const int32_t *rows, uint32_t ngram,
                        uint32_t heads_per_ngram, uint32_t token,
                        const uint32_t *history, uint32_t history_len,
                        uint32_t eos, const uint64_t *multipliers,
                        const uint64_t *offsets, const uint64_t *sizes) {
    for (uint32_t n = 2; n <= ngram; n++) {
        const uint64_t mixed = expected_mix(token, history, history_len, eos,
                                            multipliers, n);
        const uint32_t base = (n - 2u) * heads_per_ngram;
        for (uint32_t h = 0; h < heads_per_ngram; h++) {
            const uint32_t head = base + h;
            assert(rows[head] == (int32_t)(mixed % sizes[head] + offsets[head]));
        }
    }
}

int main(void) {
    const ds4_qwen4exp_state_config config = {
        .context_length = 16,
        .n_gdn_layers = 2,
        .gdn_heads = 2,
        .gdn_key_dim = 3,
        .gdn_value_dim = 2,
        .gdn_conv_channels = 5,
        .gdn_conv_history_tokens = 3,
        .n_qsa_layers = 2,
        .qsa_key_dim = 4,
        .qsa_cache_capacity = 16,
        .ple_ngram_size = 3,
        .ple_heads_per_ngram = 2,
        .ple_conv_channels = 6,
        .ple_conv_history_tokens = 3,
        .ple_eos_token_id = 99,
    };
    const uint64_t multipliers[] = {
        UINT64_C(0x123456789abc), UINT64_C(0xfedcba987654),
        UINT64_C(0x102030405060),
    };
    const uint64_t offsets[] = { 10, 100, 1000, 10000 };
    const uint64_t sizes[] = { 97, 101, 1009, 10007 };
    const uint32_t history_after_two[] = { 7, 11 };

    ds4_qwen4exp_state *state = ds4_qwen4exp_state_create(&config);
    assert(state);
    assert(ds4_qwen4exp_state_position(state) == 0);
    assert(memcmp(ds4_qwen4exp_state_config_get(state), &config,
                  sizeof(config)) == 0);

    int32_t rows[4] = {0};
    assert(ds4_qwen4exp_state_ple_hash_next(
            state, 7, multipliers, offsets, sizes, rows));
    assert_rows(rows, 3, 2, 7, NULL, 0, config.ple_eos_token_id,
                multipliers, offsets, sizes);
    assert(ds4_qwen4exp_state_commit_token(state, 7));
    assert(ds4_qwen4exp_state_position(state) == 1);

    assert(ds4_qwen4exp_state_ple_hash_next(
            state, 11, multipliers, offsets, sizes, rows));
    const uint32_t history_after_one[] = { 7 };
    assert_rows(rows, 3, 2, 11, history_after_one, 1,
                config.ple_eos_token_id, multipliers, offsets, sizes);
    assert(ds4_qwen4exp_state_commit_token(state, 11));
    assert(ds4_qwen4exp_state_position(state) == 2);

    float key0[] = { 1, 2, 3, 4 };
    float key1[] = { 5, 6, 7, 8 };
    assert(ds4_qwen4exp_state_qsa_store_raw_key(state, 0, 0, key0));
    assert(ds4_qwen4exp_state_qsa_store_raw_key(state, 0, 1, key1));
    assert(ds4_qwen4exp_state_qsa_length(state, 0) == 2);
    assert(memcmp(ds4_qwen4exp_state_qsa_raw_key(state, 0, 1), key1,
                  sizeof(key1)) == 0);
    assert(!ds4_qwen4exp_state_qsa_store_raw_key(state, 2, 0, key0));
    assert(!ds4_qwen4exp_state_qsa_store_raw_key(state, 0, 16, key0));

    /* Metadata shadow (Phase 3 transaction): position + PLE history roll
     * back without touching the F32 payload buffers. */
    {
        ds4_qwen4exp_state_shadow shadow;
        assert(ds4_qwen4exp_state_shadow_capture(state, &shadow));
        assert(shadow.position == 2 && shadow.ple_history_len == 2);
        uint32_t *ple = ds4_qwen4exp_state_ple_history_view(state);
        uint32_t *qsa_lengths = ds4_qwen4exp_state_qsa_lengths_view(state);
        assert(ple && qsa_lengths);
        assert(ple[0] == 7 && ple[1] == 11);
        assert(qsa_lengths[0] == 2 && qsa_lengths[1] == 0);
        assert(ds4_qwen4exp_state_commit_token(state, 99));
        assert(ds4_qwen4exp_state_position(state) == 3);
        {
            ds4_qwen4exp_state_shadow after_eos;
            assert(ds4_qwen4exp_state_shadow_capture(state, &after_eos));
            assert(after_eos.ple_history_len == 0);
        }
        assert(ds4_qwen4exp_state_shadow_restore(state, &shadow));
        assert(ds4_qwen4exp_state_position(state) == 2);
        assert(ds4_qwen4exp_state_ple_history_view(state)[0] == 7);
        assert(ds4_qwen4exp_state_ple_history_view(state)[1] == 11);
        ds4_qwen4exp_state_shadow bad = { .position = 17,
                                          .ple_history_len = 0 };
        assert(!ds4_qwen4exp_state_shadow_restore(state, &bad));
        bad.position = 2;
        bad.ple_history_len = 3;
        assert(!ds4_qwen4exp_state_shadow_restore(state, &bad));
    }

    float *gdn = ds4_qwen4exp_state_gdn_state(state, 1);
    float *gdn_conv = ds4_qwen4exp_state_gdn_conv_history(state, 1);
    float *ple_conv = ds4_qwen4exp_state_ple_conv_history(state);
    assert(gdn && gdn_conv && ple_conv);
    for (uint32_t i = 0; i < 12; i++) gdn[i] = 0.25f * (float)(i + 1);
    for (uint32_t i = 0; i < 15; i++) gdn_conv[i] = -0.5f * (float)(i + 1);
    for (uint32_t i = 0; i < 18; i++) ple_conv[i] = 0.75f * (float)(i + 1);

    const uint64_t serialized_size = ds4_qwen4exp_state_serialized_size(state);
    assert(serialized_size > 0 && serialized_size < SIZE_MAX);
    uint8_t *serialized = malloc((size_t)serialized_size);
    uint8_t *corrupt = malloc((size_t)serialized_size);
    assert(serialized && corrupt);
    assert(ds4_qwen4exp_state_serialize(state, serialized, serialized_size));
    assert(!ds4_qwen4exp_state_serialize(state, serialized,
                                         serialized_size - 1));

    ds4_qwen4exp_state_checkpoint checkpoint = { 0 };
    assert(ds4_qwen4exp_state_checkpoint_save(state, &checkpoint));
    assert(checkpoint.size == serialized_size);
    assert(memcmp(checkpoint.data, serialized, (size_t)serialized_size) == 0);

    assert(ds4_qwen4exp_state_commit_token(state, config.ple_eos_token_id));
    assert(ds4_qwen4exp_state_commit_token(state, 13));
    assert(ds4_qwen4exp_state_qsa_store_raw_key(state, 0, 3, key0));
    gdn[0] = 123.0f;
    gdn_conv[0] = 456.0f;
    ple_conv[0] = 789.0f;
    assert(ds4_qwen4exp_state_position(state) == 4);
    assert(ds4_qwen4exp_state_rewind(state, &checkpoint));
    assert(ds4_qwen4exp_state_position(state) == 2);
    assert(ds4_qwen4exp_state_qsa_length(state, 0) == 2);
    assert(memcmp(ds4_qwen4exp_state_qsa_raw_key(state, 0, 1), key1,
                  sizeof(key1)) == 0);
    assert(fabsf(gdn[0] - 0.25f) < 1e-7f);
    assert(fabsf(gdn_conv[0] + 0.5f) < 1e-7f);
    assert(fabsf(ple_conv[0] - 0.75f) < 1e-7f);
    uint8_t *rewound = malloc((size_t)serialized_size);
    assert(rewound);
    assert(ds4_qwen4exp_state_serialize(state, rewound, serialized_size));
    assert(memcmp(rewound, serialized, (size_t)serialized_size) == 0);

    assert(ds4_qwen4exp_state_ple_hash_next(
            state, 13, multipliers, offsets, sizes, rows));
    assert_rows(rows, 3, 2, 13, history_after_two, 2,
                config.ple_eos_token_id, multipliers, offsets, sizes);
    assert(ds4_qwen4exp_state_commit_token(state, config.ple_eos_token_id));
    assert(ds4_qwen4exp_state_ple_hash_next(
            state, 13, multipliers, offsets, sizes, rows));
    assert_rows(rows, 3, 2, 13, NULL, 0, config.ple_eos_token_id,
                multipliers, offsets, sizes);

    ds4_qwen4exp_state *roundtrip = ds4_qwen4exp_state_create(&config);
    assert(roundtrip);
    assert(ds4_qwen4exp_state_deserialize(roundtrip, serialized,
                                          serialized_size));
    assert(ds4_qwen4exp_state_position(roundtrip) == 2);
    assert(ds4_qwen4exp_state_serialize(roundtrip, rewound, serialized_size));
    assert(memcmp(rewound, serialized, (size_t)serialized_size) == 0);

    memcpy(corrupt, serialized, (size_t)serialized_size);
    corrupt[0] ^= 1;
    assert(!ds4_qwen4exp_state_deserialize(roundtrip, corrupt,
                                           serialized_size));
    memcpy(corrupt, serialized, (size_t)serialized_size);
    corrupt[80] ^= 1; /* serialized ple_history_len */
    assert(!ds4_qwen4exp_state_deserialize(roundtrip, corrupt,
                                           serialized_size));
    memcpy(corrupt, serialized, (size_t)serialized_size);
    corrupt[serialized_size - 1] ^= 1;
    assert(!ds4_qwen4exp_state_deserialize(roundtrip, corrupt,
                                           serialized_size));
    assert(!ds4_qwen4exp_state_deserialize(roundtrip, serialized,
                                           serialized_size - 1));

    ds4_qwen4exp_state_config mismatched = config;
    mismatched.context_length++;
    ds4_qwen4exp_state *other = ds4_qwen4exp_state_create(&mismatched);
    assert(other);
    assert(!ds4_qwen4exp_state_deserialize(other, serialized,
                                           serialized_size));
    assert(ds4_qwen4exp_state_position(other) == 0);

    ds4_qwen4exp_state_reset(state);
    assert(ds4_qwen4exp_state_position(state) == 0);
    assert(ds4_qwen4exp_state_qsa_length(state, 0) == 0);
    assert(ds4_qwen4exp_state_gdn_state(state, 1)[0] == 0.0f);

    ds4_qwen4exp_state_checkpoint_free(&checkpoint);
    ds4_qwen4exp_state_free(other);
    ds4_qwen4exp_state_free(roundtrip);
    ds4_qwen4exp_state_free(state);
    free(rewound);
    free(corrupt);
    free(serialized);
    return 0;
}
