/* Q6_K x Q8_K integer-WMMA adapter probe for the Qwen GDN ssm_out shape.
 *
 * This test keeps the GGUF Q6 layout only as the input artifact.  The
 * candidate repacks its signed Q6 values into [K][N] INT8 tiles and retains
 * the original 16-value int8 scales and FP16 block d.  It compares the
 * candidate against the existing Q6 production kernel and a scalar integer
 * reference, with five interleaved steady-state repetitions per M.
 */

#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ds4_gpu.h"
#include "vulkan/vk_mem.h"
#include "vulkan/vk_pipeline.h"
#include "vulkan/vk_setup.h"

enum { TILE = 16, QK = 256, Q8_BYTES = 292, Q6_BYTES = 210, REPS = 5 };
enum { M_MAX = 128, N_DIM = 2560, K_DIM = 6144 };

typedef struct {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
} q6_block;

typedef struct {
    float d;
    uint8_t qs[256];
    int16_t bsums[16];
} q8_block;

_Static_assert(sizeof(q6_block) == Q6_BYTES, "Q6_K ABI");
_Static_assert(sizeof(q8_block) == Q8_BYTES, "Q8_K ABI");

typedef struct {
    double min_ms, p50_ms, max_ms, mean_ms, sd_ms;
} timing;

typedef struct {
    double max_abs, max_rel, rms;
    uint64_t count;
} errors;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
}

static int cmp_double(const void *a, const void *b) {
    const double x = *(const double *)a;
    const double y = *(const double *)b;
    return (x > y) - (x < y);
}

static timing summarize(const double *v) {
    double sorted[REPS];
    double sum = 0.0, ss = 0.0;
    double min_ms = HUGE_VAL, max_ms = 0.0;
    for (int i = 0; i < REPS; i++) {
        sorted[i] = v[i];
        sum += v[i];
        if (v[i] < min_ms) min_ms = v[i];
        if (v[i] > max_ms) max_ms = v[i];
    }
    qsort(sorted, REPS, sizeof(sorted[0]), cmp_double);
    const double mean = sum / REPS;
    for (int i = 0; i < REPS; i++) {
        const double d = v[i] - mean;
        ss += d * d;
    }
    return (timing){ min_ms, sorted[REPS / 2], max_ms, mean,
                     sqrt(ss / REPS) };
}

static float f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16u;
    const uint32_t exp = ((uint32_t)h >> 10u) & 31u;
    const uint32_t frac = (uint32_t)h & 1023u;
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
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | frac << 13u;
    } else {
        bits = sign | (exp + 112u) << 23u | frac << 13u;
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static int q6_value(uint32_t row, uint32_t block, uint32_t index) {
    const uint32_t v = row * 17u + block * 29u + index * 13u +
                       (row ^ (block * 7u));
    return (int)(v % 63u) - 31;
}

static int q8_value(uint32_t token, uint32_t block, uint32_t index) {
    const uint32_t v = token * 23u + block * 31u + index * 19u +
                       (token * block + 11u);
    return (int)(v % 255u) - 127;
}

static int q6_scale(uint32_t row, uint32_t block, uint32_t group) {
    int v = (int)((row * 5u + block * 3u + group * 7u) % 15u) - 7;
    return v == 0 ? 1 : v;
}

static void set_q6(q6_block *b, uint32_t index, int q) {
    const uint32_t raw = (uint32_t)(q + 32);
    const uint32_t half = index / 128u;
    const uint32_t within = index & 127u;
    const uint32_t quarter = within / 32u;
    const uint32_t pos = within & 31u;
    const uint32_t ql_index = half * 64u + (quarter & 1u) * 32u + pos;
    if (quarter < 2u)
        b->ql[ql_index] = (uint8_t)((b->ql[ql_index] & 0xf0u) |
                                    (raw & 0x0fu));
    else
        b->ql[ql_index] = (uint8_t)((b->ql[ql_index] & 0x0fu) |
                                    ((raw & 0x0fu) << 4u));
    b->qh[half * 32u + pos] = (uint8_t)(
        b->qh[half * 32u + pos] | ((raw >> 4u) & 3u) << (quarter * 2u));
}

static void fill_inputs(q6_block *weights, q8_block *activations,
                        uint32_t m) {
    const uint32_t blocks = K_DIM / QK;
    memset(weights, 0, (size_t)N_DIM * blocks * sizeof(*weights));
    memset(activations, 0, (size_t)m * blocks * sizeof(*activations));
    for (uint32_t row = 0; row < N_DIM; row++) {
        for (uint32_t block = 0; block < blocks; block++) {
            q6_block *b = &weights[(uint64_t)row * blocks + block];
            b->d = 0x2800u; /* 0.03125, a finite binary16 value. */
            for (uint32_t group = 0; group < 16u; group++)
                b->scales[group] = (int8_t)q6_scale(row, block, group);
            for (uint32_t index = 0; index < QK; index++)
                set_q6(b, index, q6_value(row, block, index));
        }
    }
    for (uint32_t token = 0; token < m; token++) {
        for (uint32_t block = 0; block < blocks; block++) {
            q8_block *b = &activations[(uint64_t)token * blocks + block];
            b->d = 1.0f / 128.0f;
            for (uint32_t index = 0; index < QK; index++)
                b->qs[index] = (uint8_t)(int8_t)q8_value(token, block, index);
            for (uint32_t group = 0; group < 16u; group++) {
                int sum = 0;
                for (uint32_t j = 0; j < 16u; j++)
                    sum += (int8_t)b->qs[group * 16u + j];
                b->bsums[group] = (int16_t)sum;
            }
        }
    }
}

static void unpack_q6(const q6_block *b, int8_t *q) {
    for (uint32_t index = 0; index < QK; index++) {
        const uint32_t half = index / 128u;
        const uint32_t within = index & 127u;
        const uint32_t quarter = within / 32u;
        const uint32_t pos = within & 31u;
        const uint32_t ql_index = half * 64u + (quarter & 1u) * 32u + pos;
        const uint32_t low = quarter < 2u
            ? b->ql[ql_index] & 15u : b->ql[ql_index] >> 4u;
        const uint32_t high = (b->qh[half * 32u + pos] >> (quarter * 2u)) & 3u;
        q[index] = (int8_t)((low | (high << 4u)) - 32u);
    }
}

static void reference(const q6_block *weights, const q8_block *activations,
                      float *out, uint32_t m) {
    const uint32_t blocks = K_DIM / QK;
    int8_t q[QK];
    for (uint32_t token = 0; token < m; token++) {
        for (uint32_t row = 0; row < N_DIM; row++) {
            float sum = 0.0f;
            for (uint32_t block = 0; block < blocks; block++) {
                const q6_block *wb = &weights[(uint64_t)row * blocks + block];
                const q8_block *xb = &activations[(uint64_t)token * blocks + block];
                unpack_q6(wb, q);
                int32_t weighted = 0;
                for (uint32_t group = 0; group < 16u; group++) {
                    int32_t dot = 0;
                    for (uint32_t j = 0; j < 16u; j++)
                        dot += (int32_t)q[group * 16u + j] *
                               (int8_t)xb->qs[group * 16u + j];
                    weighted += (int32_t)wb->scales[group] * dot;
                }
                sum += f16_to_f32(wb->d) * xb->d * (float)weighted;
            }
            out[(uint64_t)token * N_DIM + row] = sum;
        }
    }
}

static errors compare(const float *got, const float *ref, uint64_t n) {
    double max_abs = 0.0, max_rel = 0.0, sum_sq = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        const double ae = isfinite(got[i]) ? fabs((double)got[i] - ref[i])
                                           : HUGE_VAL;
        const double re = ae / fmax(fabs((double)ref[i]), 1.0e-6);
        if (ae > max_abs) max_abs = ae;
        if (re > max_rel) max_rel = re;
        sum_sq += ae * ae;
    }
    return (errors){ max_abs, max_rel, n ? sqrt(sum_sq / n) : 0.0, n };
}

static int submit_q6(ds4_gpu_tensor *out, const void *model,
                     uint64_t model_bytes, ds4_gpu_tensor *x,
                     uint32_t m, int candidate) {
    if (!ds4_gpu_begin_commands()) return 0;
    int ok = candidate
        ? ds4_gpu_qwen_int8_wmma_q6_k_q8_k_tensor(
              out, model, model_bytes, 0, K_DIM, N_DIM, x, m)
        : ds4_gpu_matmul_q6_k_q8_k_tensor(
              out, model, model_bytes, 0, K_DIM, N_DIM, x, m);
    if (!ok || !ds4_gpu_end_commands()) return 0;
    return 1;
}

int main(void) {
    const uint32_t blocks = K_DIM / QK;
    const uint64_t model_bytes = (uint64_t)N_DIM * blocks * Q6_BYTES;
    const uint64_t x_bytes = (uint64_t)M_MAX * blocks * Q8_BYTES;
    const uint64_t out_bytes = (uint64_t)M_MAX * N_DIM * sizeof(float);
    q6_block *weights = NULL;
    q8_block *activations = NULL;
    float *ref = NULL, *base = NULL, *candidate = NULL;
    ds4_gpu_tensor *x = NULL, *base_t = NULL, *candidate_t = NULL;
    int ok = 0;

    weights = malloc(model_bytes);
    activations = malloc(x_bytes);
    ref = malloc(out_bytes);
    base = malloc(out_bytes);
    candidate = malloc(out_bytes);
    if (!weights || !activations || !ref || !base || !candidate) {
        fprintf(stderr, "qwen-q6-wmma: host allocation failed\n");
        goto done;
    }
    fill_inputs(weights, activations, M_MAX);
    if (!ds4_gpu_init()) {
        fprintf(stderr, "qwen-q6-wmma: Vulkan init failed\n");
        goto done;
    }
    x = ds4_gpu_tensor_alloc(x_bytes);
    base_t = ds4_gpu_tensor_alloc(out_bytes);
    candidate_t = ds4_gpu_tensor_alloc(out_bytes);
    if (!x || !base_t || !candidate_t ||
        !ds4_gpu_tensor_write(x, 0, activations, x_bytes)) {
        fprintf(stderr, "qwen-q6-wmma: tensor allocation/upload failed\n");
        goto done;
    }
    void *model_host = NULL;
    if (!ds4_vk_span_alloc(&model_host, model_bytes, false)) {
        fprintf(stderr, "qwen-q6-wmma: model span allocation failed\n");
        goto done;
    }
    memcpy(model_host, weights, model_bytes);
    ds4_vk_note_host_write();

    const double cold0 = now_ms();
    if (!submit_q6(candidate_t, model_host, model_bytes, x, 16u, 1)) {
        fprintf(stderr, "qwen-q6-wmma: candidate cold dispatch failed\n");
        ds4_vk_span_release(model_host);
        goto done;
    }
    const double cold_ms = now_ms() - cold0;
    const uint64_t repack_bytes = (uint64_t)K_DIM *
        ((N_DIM + 15u) & ~15u) + (uint64_t)N_DIM * blocks * 16u +
        (uint64_t)N_DIM * blocks * sizeof(uint16_t);
    printf("Q6_WMMA_REPACK K=%u N=%u source_bytes=%" PRIu64
           " packed_bytes=%" PRIu64 " packed_MiB=%.2f cold_total_ms=%.3f\n",
           K_DIM, N_DIM, model_bytes, repack_bytes,
           (double)repack_bytes / (1024.0 * 1024.0), cold_ms);

    for (uint32_t m = 16u; m <= M_MAX; m *= 2u) {
        double base_ms[REPS], candidate_ms[REPS];
        if (!submit_q6(base_t, model_host, model_bytes, x, m, 0) ||
            !submit_q6(candidate_t, model_host, model_bytes, x, m, 1)) {
            fprintf(stderr, "qwen-q6-wmma: %u warm-up failed\n", m);
            ds4_vk_span_release(model_host);
            goto done;
        }
        for (int rep = 0; rep < REPS; rep++) {
            double t0 = now_ms();
            if (!submit_q6(base_t, model_host, model_bytes, x, m, 0)) {
                ds4_vk_span_release(model_host);
                goto done;
            }
            base_ms[rep] = now_ms() - t0;
            t0 = now_ms();
            if (!submit_q6(candidate_t, model_host, model_bytes, x, m, 1)) {
                ds4_vk_span_release(model_host);
                goto done;
            }
            candidate_ms[rep] = now_ms() - t0;
        }
        if (!submit_q6(base_t, model_host, model_bytes, x, m, 0) ||
            !ds4_gpu_tensor_read(base_t, 0, base, (uint64_t)m * N_DIM * 4u) ||
            !submit_q6(candidate_t, model_host, model_bytes, x, m, 1) ||
            !ds4_gpu_tensor_read(candidate_t, 0, candidate,
                                 (uint64_t)m * N_DIM * 4u)) {
            ds4_vk_span_release(model_host);
            goto done;
        }
        reference(weights, activations, ref, m);
        const uint64_t elems = (uint64_t)m * N_DIM;
        const errors be = compare(base, ref, elems);
        const errors ce = compare(candidate, ref, elems);
        const errors pe = compare(candidate, base, elems);
        const timing bt = summarize(base_ms);
        const timing ct = summarize(candidate_ms);
        printf("Q6_WMMA_CASE M=%u N=%u K=%u blocks=%u regular=1 "
               "tile_util=100%%\n", m, N_DIM, K_DIM, blocks);
        printf("Q6_WMMA_TIMING M=%u production_ms[min/p50/max/mean/sd]="
               "%.3f/%.3f/%.3f/%.3f/%.3f candidate_ms[min/p50/max/mean/sd]="
               "%.3f/%.3f/%.3f/%.3f/%.3f speedup=%.3fx\n", m,
               bt.min_ms, bt.p50_ms, bt.max_ms, bt.mean_ms, bt.sd_ms,
               ct.min_ms, ct.p50_ms, ct.max_ms, ct.mean_ms, ct.sd_ms,
               bt.p50_ms / ct.p50_ms);
        printf("Q6_WMMA_CORRECT M=%u path=production_vs_cpu max_abs=%.9g "
               "max_rel=%.9g rms=%.9g elements=%" PRIu64 "\n", m,
               be.max_abs, be.max_rel, be.rms, be.count);
        printf("Q6_WMMA_CORRECT M=%u path=candidate_vs_cpu max_abs=%.9g "
               "max_rel=%.9g rms=%.9g elements=%" PRIu64 "\n", m,
               ce.max_abs, ce.max_rel, ce.rms, ce.count);
        printf("Q6_WMMA_CORRECT M=%u path=candidate_vs_production "
               "max_abs=%.9g max_rel=%.9g rms=%.9g elements=%" PRIu64 "\n",
               m, pe.max_abs, pe.max_rel, pe.rms, pe.count);
        if (be.max_abs > 1.0e-4 || ce.max_abs > 1.0e-4 || pe.max_abs > 1.0e-4)
            goto done_model;
    }
    ok = 1;

done_model:
    ds4_vk_span_release(model_host);
done:
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(base_t);
    ds4_gpu_tensor_free(candidate_t);
    if (g_vk.device) ds4_vk_pipeline_dump_regs();
    if (g_vk.device) ds4_gpu_cleanup();
    free(weights);
    free(activations);
    free(ref);
    free(base);
    free(candidate);
    printf("Q6_WMMA_RESULT %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
