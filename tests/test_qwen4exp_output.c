/* CPU reference test for the Qwen4Exp HC output mixer and vocabulary head. */

#include "ds4_qwen4exp.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void require(bool condition, const char *message) {
    if (!condition) {
        fprintf(stderr, "qwen4exp output: %s\n", message);
        exit(EXIT_FAILURE);
    }
}

static void require_close(float actual, float expected, const char *message) {
    const float delta = fabsf(actual - expected);
    if (delta > 1e-5f * (1.0f + fabsf(expected))) {
        fprintf(stderr, "qwen4exp output: %s: %.8g != %.8g\n",
                message, actual, expected);
        exit(EXIT_FAILURE);
    }
}

int main(void) {
    const uint32_t tokens = 2;
    const uint32_t streams = 2;
    const uint32_t hidden = 3;
    const uint32_t low_rank = 2;
    const uint32_t vocab = 4;
    const uint32_t hc_dim = streams * hidden;

    const float residual[] = {
        1.0f, -2.0f, 0.5f,  0.25f, 1.5f, -0.75f,
        -0.5f, 0.75f, 2.0f, 1.25f, -1.0f, 0.125f,
    };
    const float norm[] = {
        1.0f, 0.9f, 1.1f,  0.8f, 1.2f, 0.7f,
    };
    const float down[] = {
        0.2f, -0.1f, 0.3f, 0.4f, 0.05f, -0.25f,
        -0.3f, 0.15f, 0.1f, -0.2f, 0.35f, 0.45f,
    };
    const float up[] = {
        0.1f, 0.2f, -0.15f, 0.3f, -0.05f, 0.25f,
        -0.2f, 0.4f, 0.35f, 0.05f, -0.3f, 0.1f,
    };
    const float output_weight[] = {
        0.1f, -0.2f, 0.3f,  0.4f, 0.5f, -0.6f,
        -0.7f, 0.8f, 0.9f,  -0.15f, 0.25f, 0.35f,
    };
    float hidden_out[tokens * hidden];
    float logits[tokens * vocab];

    require(ds4_qwen4exp_output_f32(
                residual, tokens, streams, hidden, norm, down, up, low_rank,
                1e-5f, output_weight, vocab, hidden_out, logits),
            "valid output path rejected");

    float expected_hidden[tokens * hidden];
    require(ds4_qwen4exp_hc_mix_f32(
                residual, tokens, streams, hidden, norm, down, up, NULL,
                low_rank, 1e-5f, expected_hidden, NULL),
            "HC reference setup failed");
    for (uint32_t i = 0; i < tokens * hidden; i++) {
        require_close(hidden_out[i], expected_hidden[i], "HC output mismatch");
    }
    for (uint32_t token = 0; token < tokens; token++) {
        for (uint32_t row = 0; row < vocab; row++) {
            float expected = 0.0f;
            for (uint32_t col = 0; col < hidden; col++) {
                expected += output_weight[row * hidden + col] *
                            expected_hidden[token * hidden + col];
            }
            require_close(logits[token * vocab + row], expected,
                          "vocabulary projection mismatch");
        }
    }

    require(!ds4_qwen4exp_matmul_f32(NULL, 1, hidden, output_weight,
                                     vocab, logits),
            "NULL input accepted");
    require(!ds4_qwen4exp_output_f32(
                residual, tokens, streams, hidden, norm, down, up, low_rank,
                1e-5f, NULL, vocab, hidden_out, logits),
            "NULL output weight accepted");
    require(hc_dim == 6, "test layout was not initialized as expected");
    puts("qwen4exp output: ok");
    return EXIT_SUCCESS;
}
