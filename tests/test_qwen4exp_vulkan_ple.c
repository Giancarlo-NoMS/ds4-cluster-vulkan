/* Synthetic gate for the Qwen4Exp PLE selected-row IQ4_NL staging path.
 *
 * The row address table is deliberately shuffled and contains duplicates.
 * This checks the contract needed by a multipart model arena: the GPU does
 * not assume that selected rows are linearly adjacent or already sorted. */
#include "ds4_gpu.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum {
    ROW_DIM = 64,
    TABLE_ROWS = 5,
    REQUESTED_ROWS = 7,
};

static const int kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

static uint16_t f32_to_f16_exact(float value) {
    if (value == 1.0f) return UINT16_C(0x3c00);
    if (value == 0.5f) return UINT16_C(0x3800);
    if (value == 2.0f) return UINT16_C(0x4000);
    if (value == 1.5f) return UINT16_C(0x3e00);
    return 0;
}

int main(void) {
    const uint32_t blocks = ROW_DIM / 32u;
    const uint64_t row_bytes = (uint64_t)blocks * 18u;
    const uint64_t model_bytes = (uint64_t)TABLE_ROWS * row_bytes;
    const uint32_t selected[REQUESTED_ROWS] = { 4, 0, 3, 1, 4, 2, 0 };
    const float scales[TABLE_ROWS] = { 1.0f, 0.5f, 2.0f, 1.5f, 1.0f };
    uint8_t *model = calloc(1, (size_t)model_bytes);
    uint64_t addresses[REQUESTED_ROWS] = {0};
    float *expected = calloc((size_t)REQUESTED_ROWS * ROW_DIM,
                             sizeof(*expected));
    float *actual = calloc((size_t)REQUESTED_ROWS * ROW_DIM,
                           sizeof(*actual));
    ds4_gpu_tensor *address_tensor = NULL;
    ds4_gpu_tensor *output_tensor = NULL;
    int result = 1;
    if (!model || !expected || !actual) goto done;

    for (uint32_t row = 0; row < TABLE_ROWS; row++) {
        for (uint32_t block = 0; block < blocks; block++) {
            uint8_t *b = model + (uint64_t)row * row_bytes + block * 18u;
            const uint16_t d = f32_to_f16_exact(scales[row]);
            b[0] = (uint8_t)d;
            b[1] = (uint8_t)(d >> 8u);
            for (uint32_t byte = 0; byte < 16u; byte++) {
                const uint8_t low = (uint8_t)((row + block + byte) & 15u);
                const uint8_t high = (uint8_t)((15u - row + byte) & 15u);
                b[2u + byte] = (uint8_t)(low | (high << 4u));
            }
        }
    }

    if (!ds4_gpu_init() ||
        !ds4_gpu_set_model_map(model, model_bytes)) goto done;
    for (uint32_t i = 0; i < REQUESTED_ROWS; i++) {
        addresses[i] = ds4_gpu_model_address(
            model, model_bytes, (uint64_t)selected[i] * row_bytes);
        if (!addresses[i]) goto done;
        for (uint32_t block = 0; block < blocks; block++) {
            const uint8_t *b = model + (uint64_t)selected[i] * row_bytes +
                               block * 18u;
            for (uint32_t lane = 0; lane < 32u; lane++) {
                const uint32_t byte = lane & 15u;
                const uint32_t q = lane < 16u ? b[2u + byte] & 15u :
                                   b[2u + byte] >> 4u;
                expected[(uint64_t)i * ROW_DIM + block * 32u + lane] =
                    scales[selected[i]] * (float)kvalues_iq4nl[q];
            }
        }
    }

    address_tensor = ds4_gpu_tensor_alloc(
        (uint64_t)REQUESTED_ROWS * sizeof(addresses[0]));
    output_tensor = ds4_gpu_tensor_alloc(
        (uint64_t)REQUESTED_ROWS * ROW_DIM * sizeof(float));
    if (!address_tensor || !output_tensor ||
        !ds4_gpu_tensor_write(address_tensor, 0, addresses,
                              sizeof(addresses)) ||
        !ds4_gpu_begin_commands() ||
        !ds4_gpu_qwen_ple_gather_iq4_nl_tensor(
            output_tensor, address_tensor, REQUESTED_ROWS, ROW_DIM) ||
        !ds4_gpu_end_commands() ||
        !ds4_gpu_tensor_read(output_tensor, 0, actual,
                             (uint64_t)REQUESTED_ROWS * ROW_DIM * sizeof(float))) {
        fprintf(stderr, "qwen PLE gather: dispatch/read failed\n");
        goto done;
    }

    double max_abs = 0.0;
    uint64_t max_id = 0;
    for (uint64_t i = 0; i < (uint64_t)REQUESTED_ROWS * ROW_DIM; i++) {
        const double delta = fabs((double)actual[i] - expected[i]);
        if (delta > max_abs) {
            max_abs = delta;
            max_id = i;
        }
    }
    printf("qwen PLE IQ4_NL gather: rows=%u row_dim=%u max_abs=%.9g id=%llu\n",
           REQUESTED_ROWS, ROW_DIM, max_abs, (unsigned long long)max_id);
    result = max_abs == 0.0 ? 0 : 1;

done:
    ds4_gpu_tensor_free(address_tensor);
    ds4_gpu_tensor_free(output_tensor);
    ds4_gpu_cleanup();
    free(model);
    free(expected);
    free(actual);
    return result;
}
