/* test_qwen_wmma_q8.c — isolated Qwen shared-down Q8_0 -> WMMA probe.
 *
 * This test exercises the exact public primitives used by the opt-in Qwen
 * prefill candidate, but does not open a model or enter the executor:
 *
 *   Q8_0 [N x K] --(explicit dequant + transpose)--> FP16 [K x N]
 *   F32  [M x K] --(explicit conversion)------------> FP16 [M x K]
 *   FP16 x FP16 -> FP32 cooperative matrix
 *
 * The transpose is part of the correctness contract: GGUF matvec weights
 * are stored as output rows [N][K], whereas row-major cooperative-matrix B
 * is [K][N].  This is a persistent-allocation, five-repetition benchmark.
 * It intentionally has no decode, TP, RDMA, DeepSeek, or model-executor
 * dependency.
 */

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ds4_gpu.h"
#include "vulkan/vk_mem.h"

enum {
    Q8_M = 128,
    Q8_N = 2560,
    Q8_K = 640,
    Q8_REPS = 5,
};

typedef struct {
    uint16_t d;
    int8_t qs[32];
} q8_block;

_Static_assert(sizeof(q8_block) == 34, "Q8_0 block ABI");

typedef struct {
    double min_ms;
    double p50_ms;
    double max_ms;
    double mean_ms;
    double sd_ms;
} q8_stats;

typedef struct {
    double max_abs;
    double max_rel;
    double rms;
    uint64_t count;
    int ok;
} q8_error;

typedef enum {
    Q8_MODE_BASELINE,
    Q8_MODE_DEQUANT,
    Q8_MODE_INPUT_F16,
    Q8_MODE_WMMA,
    Q8_MODE_FULL,
} q8_mode;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int cmp_double(const void *a, const void *b) {
    const double x = *(const double *)a;
    const double y = *(const double *)b;
    return (x > y) - (x < y);
}

static q8_stats summarize(const double samples[Q8_REPS]) {
    double sorted[Q8_REPS];
    double sum = 0.0;
    double min_ms = HUGE_VAL;
    double max_ms = 0.0;
    for (size_t i = 0; i < Q8_REPS; i++) {
        sorted[i] = samples[i];
        sum += samples[i];
        if (samples[i] < min_ms) min_ms = samples[i];
        if (samples[i] > max_ms) max_ms = samples[i];
    }
    qsort(sorted, Q8_REPS, sizeof(sorted[0]), cmp_double);
    const double mean = sum / (double)Q8_REPS;
    double ss = 0.0;
    for (size_t i = 0; i < Q8_REPS; i++) {
        const double d = samples[i] - mean;
        ss += d * d;
    }
    q8_stats out = {
        .min_ms = min_ms,
        .p50_ms = sorted[Q8_REPS / 2],
        .max_ms = max_ms,
        .mean_ms = mean,
        .sd_ms = sqrt(ss / (double)Q8_REPS),
    };
    return out;
}

/* Binary16 decode is only used by the host-side conversion checks. */
static float f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16u;
    const uint32_t exp = ((uint32_t)h >> 10u) & 0x1fu;
    const uint32_t frac = (uint32_t)h & 0x3ffu;
    uint32_t bits;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            uint32_t mant = frac;
            int e = -14;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1u;
                e--;
            }
            mant &= 0x3ffu;
            bits = sign | (uint32_t)(e + 127) << 23u | mant << 13u;
        }
    } else if (exp == 0x1fu) {
        bits = sign | 0x7f800000u | frac << 13u;
    } else {
        bits = sign | (exp + 112u) << 23u | frac << 13u;
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static int q_value(uint32_t row, uint32_t block, uint32_t lane) {
    return (int)((row * 5u + block * 3u + lane) % 15u) - 7;
}

static int x_value(uint32_t token, uint32_t k) {
    return (int)((token * 7u + k * 3u) % 17u) - 8;
}

static void fill_q8_case(uint8_t *model, float *input, float *expected) {
    const uint32_t blocks = Q8_K / 32u;
    q8_block *weights = (q8_block *)model;
    for (uint32_t row = 0; row < Q8_N; row++) {
        for (uint32_t block = 0; block < blocks; block++) {
            q8_block *dst = &weights[(uint64_t)row * blocks + block];
            dst->d = 0x3000u; /* binary16 0.125 */
            for (uint32_t lane = 0; lane < 32u; lane++)
                dst->qs[lane] = (int8_t)q_value(row, block, lane);
        }
    }
    for (uint32_t token = 0; token < Q8_M; token++) {
        for (uint32_t k = 0; k < Q8_K; k++)
            input[(uint64_t)token * Q8_K + k] = (float)x_value(token, k);
    }
    memset(expected, 0, (size_t)Q8_M * Q8_N * sizeof(*expected));
    for (uint32_t token = 0; token < Q8_M; token++) {
        for (uint32_t row = 0; row < Q8_N; row++) {
            float sum = 0.0f;
            for (uint32_t k = 0; k < Q8_K; k++) {
                const uint32_t block = k / 32u;
                const uint32_t lane = k % 32u;
                sum += 0.125f * (float)q_value(row, block, lane) *
                       input[(uint64_t)token * Q8_K + k];
            }
            expected[(uint64_t)token * Q8_N + row] = sum;
        }
    }
    ds4_vk_note_host_write();
}

static q8_error compare_values(const float *got, const float *expected,
                               uint64_t count, double scale_tolerance) {
    double max_abs = 0.0;
    double max_rel = 0.0;
    double sum_sq = 0.0;
    int ok = 1;
    for (uint64_t i = 0; i < count; i++) {
        const double g = got[i];
        const double e = expected[i];
        const double abs_err = isfinite(g) ? fabs(g - e) : HUGE_VAL;
        const double rel_err = abs_err / fmax(fabs(e), 1.0e-6);
        if (!isfinite(g) || abs_err > max_abs) max_abs = abs_err;
        if (!isfinite(g) || rel_err > max_rel) max_rel = rel_err;
        sum_sq += abs_err * abs_err;
        if (!isfinite(g) || abs_err > scale_tolerance * (1.0 + fabs(e)))
            ok = 0;
    }
    q8_error out = {
        .max_abs = max_abs,
        .max_rel = max_rel,
        .rms = count ? sqrt(sum_sq / (double)count) : 0.0,
        .count = count,
        .ok = ok,
    };
    return out;
}

static int submit_mode(q8_mode mode, ds4_gpu_tensor *out,
                       ds4_gpu_tensor *weight_f16,
                       ds4_gpu_tensor *input_f16,
                       ds4_gpu_tensor *input_f32,
                       const void *model, uint64_t model_bytes) {
    if (!ds4_gpu_begin_commands()) return 0;
    int ok = 1;
    if (mode == Q8_MODE_BASELINE) {
        ok = ds4_gpu_matmul_q8_0_tensor(
            out, model, model_bytes, 0, Q8_K, Q8_N,
            input_f32, Q8_M);
    } else if (mode == Q8_MODE_DEQUANT) {
        ok = ds4_gpu_qwen_q8_0_dequant_f16_tensor(
            weight_f16, model, model_bytes, 0, Q8_K, Q8_N);
    } else if (mode == Q8_MODE_INPUT_F16) {
        ok = ds4_gpu_qwen_f32_to_f16_tensor(
            input_f16, input_f32, Q8_M * Q8_K);
    } else if (mode == Q8_MODE_WMMA) {
        ok = ds4_gpu_qwen_wmma_f16_tensor(
            out, weight_f16, input_f16, Q8_K, Q8_N, Q8_M);
    } else {
        ok = ds4_gpu_qwen_q8_0_dequant_f16_tensor(
            weight_f16, model, model_bytes, 0, Q8_K, Q8_N);
        if (ok)
            ok = ds4_gpu_qwen_f32_to_f16_tensor(
                input_f16, input_f32, Q8_M * Q8_K);
        if (ok)
            ok = ds4_gpu_qwen_wmma_f16_tensor(
                out, weight_f16, input_f16, Q8_K, Q8_N, Q8_M);
    }
    if (!ds4_gpu_end_commands()) ok = 0;
    return ok;
}

static int measure_mode(q8_mode mode, double samples[Q8_REPS],
                        ds4_gpu_tensor *out, ds4_gpu_tensor *weight_f16,
                        ds4_gpu_tensor *input_f16,
                        ds4_gpu_tensor *input_f32,
                        const void *model, uint64_t model_bytes) {
    for (int i = 0; i < Q8_REPS; i++) {
        const double t0 = now_ms();
        if (!submit_mode(mode, out, weight_f16, input_f16, input_f32,
                         model, model_bytes))
            return 0;
        samples[i] = now_ms() - t0;
    }
    return 1;
}

static int run_case(void) {
    const uint64_t blocks = Q8_K / 32u;
    const uint64_t model_bytes = (uint64_t)Q8_N * blocks * sizeof(q8_block);
    const uint64_t input_bytes = (uint64_t)Q8_M * Q8_K * sizeof(float);
    const uint64_t output_bytes = (uint64_t)Q8_M * Q8_N * sizeof(float);
    const uint64_t weight_f16_bytes = (uint64_t)Q8_K * Q8_N * sizeof(uint16_t);
    void *model = NULL;
    float *input = NULL;
    float *expected = NULL;
    float *baseline = NULL;
    float *wmma = NULL;
    ds4_gpu_tensor *out = NULL;
    ds4_gpu_tensor *weight_f16 = NULL;
    ds4_gpu_tensor *input_f16 = NULL;
    ds4_gpu_tensor *input_f32 = NULL;
    int ok = 0;

    if (!ds4_vk_span_alloc(&model, model_bytes, false) ||
        !(input = malloc(input_bytes)) ||
        !(expected = malloc(output_bytes)) ||
        !(baseline = malloc(output_bytes)) ||
        !(wmma = malloc(output_bytes))) {
        fprintf(stderr, "qwen-wmma-q8: host allocation failed\n");
        goto done;
    }
    fill_q8_case((uint8_t *)model, input, expected);
    out = ds4_gpu_tensor_alloc(output_bytes);
    weight_f16 = ds4_gpu_tensor_alloc(weight_f16_bytes);
    input_f16 = ds4_gpu_tensor_alloc((uint64_t)Q8_M * Q8_K * sizeof(uint16_t));
    input_f32 = ds4_gpu_tensor_alloc(input_bytes);
    if (!out || !weight_f16 || !input_f16 || !input_f32 ||
        !ds4_gpu_tensor_write(input_f32, 0, input, input_bytes)) {
        fprintf(stderr, "qwen-wmma-q8: tensor allocation/upload failed\n");
        goto done;
    }

    /* Warm-up is separate from the five reported repetitions. */
    if (!submit_mode(Q8_MODE_BASELINE, out, weight_f16, input_f16, input_f32,
                     model, model_bytes) ||
        !submit_mode(Q8_MODE_FULL, out, weight_f16, input_f16, input_f32,
                     model, model_bytes)) {
        fprintf(stderr, "qwen-wmma-q8: warm-up failed\n");
        goto done;
    }

    double baseline_ms[Q8_REPS];
    double dequant_ms[Q8_REPS];
    double input_ms[Q8_REPS];
    double wmma_ms[Q8_REPS];
    double full_ms[Q8_REPS];
    if (!measure_mode(Q8_MODE_BASELINE, baseline_ms, out, weight_f16,
                      input_f16, input_f32, model, model_bytes) ||
        !measure_mode(Q8_MODE_DEQUANT, dequant_ms, out, weight_f16,
                      input_f16, input_f32, model, model_bytes) ||
        !measure_mode(Q8_MODE_INPUT_F16, input_ms, out, weight_f16,
                      input_f16, input_f32, model, model_bytes) ||
        !measure_mode(Q8_MODE_WMMA, wmma_ms, out, weight_f16, input_f16,
                      input_f32, model, model_bytes) ||
        !measure_mode(Q8_MODE_FULL, full_ms, out, weight_f16, input_f16,
                      input_f32, model, model_bytes)) {
        fprintf(stderr, "qwen-wmma-q8: timed dispatch failed\n");
        goto done;
    }

    /* Correctness pass: baseline and WMMA use the same freshly prepared
     * inputs, and the materialized weight is checked in transposed layout. */
    if (!submit_mode(Q8_MODE_BASELINE, out, weight_f16, input_f16, input_f32,
                     model, model_bytes) ||
        !ds4_gpu_tensor_read(out, 0, baseline, output_bytes) ||
        !submit_mode(Q8_MODE_FULL, out, weight_f16, input_f16, input_f32,
                     model, model_bytes) ||
        !ds4_gpu_tensor_read(out, 0, wmma, output_bytes)) {
        fprintf(stderr, "qwen-wmma-q8: correctness dispatch/read failed\n");
        goto done;
    }

    const q8_stats bs = summarize(baseline_ms);
    const q8_stats ds = summarize(dequant_ms);
    const q8_stats ins = summarize(input_ms);
    const q8_stats ws = summarize(wmma_ms);
    const q8_stats fs = summarize(full_ms);
    const double flops = 2.0 * (double)Q8_M * Q8_N * Q8_K;
    const q8_error baseline_err = compare_values(
        baseline, expected, (uint64_t)Q8_M * Q8_N, 2.0e-4);
    const q8_error wmma_err = compare_values(
        wmma, expected, (uint64_t)Q8_M * Q8_N, 2.0e-4);
    const q8_error parity_err = compare_values(
        wmma, baseline, (uint64_t)Q8_M * Q8_N, 2.0e-4);

    double weight_max_abs = 0.0;
    double weight_max_rel = 0.0;
    int weight_ok = 1;
    const uint16_t *weight_host =
        (const uint16_t *)ds4_gpu_tensor_contents(weight_f16);
    for (uint32_t row = 0; row < Q8_N; row++) {
        for (uint32_t k = 0; k < Q8_K; k++) {
            const uint32_t block = k / 32u;
            const uint32_t lane = k % 32u;
            const float expected_w = 0.125f *
                (float)q_value(row, block, lane);
            const float got_w = f16_to_f32(
                weight_host[(uint64_t)k * Q8_N + row]);
            const double abs_err = fabs((double)got_w - expected_w);
            const double rel_err = abs_err /
                fmax(fabs((double)expected_w), 1.0e-6);
            if (abs_err > weight_max_abs) weight_max_abs = abs_err;
            if (rel_err > weight_max_rel) weight_max_rel = rel_err;
            if (!isfinite(got_w) || abs_err > 2.0e-4 *
                                            (1.0 + fabs(expected_w)))
                weight_ok = 0;
        }
    }

    printf("Q8_WMMA_CASE M=%u N=%u K=%u source_bytes=%" PRIu64
           " weight_f16_bytes=%" PRIu64 "\n",
           Q8_M, Q8_N, Q8_K, model_bytes, weight_f16_bytes);
    printf("Q8_WMMA_TIMING baseline_ms[min/p50/max/mean/sd]=%.3f/%.3f/%.3f/%.3f/%.3f "
           "dequant_ms[min/p50/max/mean/sd]=%.3f/%.3f/%.3f/%.3f/%.3f "
           "input_f16_ms[min/p50/max/mean/sd]=%.3f/%.3f/%.3f/%.3f/%.3f "
           "wmma_ms[min/p50/max/mean/sd]=%.3f/%.3f/%.3f/%.3f/%.3f "
           "full_ms[min/p50/max/mean/sd]=%.3f/%.3f/%.3f/%.3f/%.3f\n",
           bs.min_ms, bs.p50_ms, bs.max_ms, bs.mean_ms, bs.sd_ms,
           ds.min_ms, ds.p50_ms, ds.max_ms, ds.mean_ms, ds.sd_ms,
           ins.min_ms, ins.p50_ms, ins.max_ms, ins.mean_ms, ins.sd_ms,
           ws.min_ms, ws.p50_ms, ws.max_ms, ws.mean_ms, ws.sd_ms,
           fs.min_ms, fs.p50_ms, fs.max_ms, fs.mean_ms, fs.sd_ms);
    printf("Q8_WMMA_PERF baseline_GFLOP=%.2f wmma_GFLOP=%.2f "
           "wmma_kernel_speedup=%.3fx full_vs_baseline=%.3fx "
           "prep_p50_ms=%.3f\n",
           flops / bs.p50_ms / 1.0e6, flops / ws.p50_ms / 1.0e6,
           bs.p50_ms / ws.p50_ms, bs.p50_ms / fs.p50_ms,
           ds.p50_ms + ins.p50_ms);
    printf("Q8_WMMA_CORRECT path=Q8_DEQUANT_TRANSPOSE max_abs=%.9g "
           "max_rel=%.9g result=%s\n",
           weight_max_abs, weight_max_rel, weight_ok ? "PASS" : "FAIL");
    printf("Q8_WMMA_CORRECT path=FMA max_abs=%.9g max_rel=%.9g rms=%.9g "
           "elements=%" PRIu64 " result=%s\n",
           baseline_err.max_abs, baseline_err.max_rel, baseline_err.rms,
           baseline_err.count, baseline_err.ok ? "PASS" : "FAIL");
    printf("Q8_WMMA_CORRECT path=WMMA max_abs=%.9g max_rel=%.9g rms=%.9g "
           "elements=%" PRIu64 " result=%s\n",
           wmma_err.max_abs, wmma_err.max_rel, wmma_err.rms,
           wmma_err.count, wmma_err.ok ? "PASS" : "FAIL");
    printf("Q8_WMMA_CORRECT path=WMMA_VS_FMA max_abs=%.9g max_rel=%.9g "
           "rms=%.9g elements=%" PRIu64 " result=%s\n",
           parity_err.max_abs, parity_err.max_rel, parity_err.rms,
           parity_err.count, parity_err.ok ? "PASS" : "FAIL");
    if (!weight_ok || !baseline_err.ok || !wmma_err.ok || !parity_err.ok) {
        fprintf(stderr, "qwen-wmma-q8: correctness gate failed\n");
        goto done;
    }
    printf("Q8_WMMA_RESULT PASS reps=%u\n", Q8_REPS);
    ok = 1;

done:
    ds4_gpu_tensor_free(out);
    ds4_gpu_tensor_free(weight_f16);
    ds4_gpu_tensor_free(input_f16);
    ds4_gpu_tensor_free(input_f32);
    if (model) ds4_vk_span_release(model);
    free(input);
    free(expected);
    free(baseline);
    free(wmma);
    return ok;
}

int main(void) {
    /* The test reports its own five-repetition samples; avoid unrelated
     * pipeline warm-up noise while retaining the normal Vulkan runtime. */
    if (!getenv("DS4_VK_NO_PIPELINE_WARMUP"))
        setenv("DS4_VK_NO_PIPELINE_WARMUP", "1", 0);
    if (!ds4_gpu_init()) {
        fprintf(stderr, "qwen-wmma-q8: Vulkan init failed\n");
        return 1;
    }
    const int ok = run_case();
    ds4_gpu_cleanup();
    return ok ? 0 : 1;
}
