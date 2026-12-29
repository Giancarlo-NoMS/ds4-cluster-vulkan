/* tests/test_vk_microbench.c — in-tree Phase-5 microbenchmarks (audit #2
 * §P11: fixed iterations, wait after EVERY submit, bounded runtime, run
 * under `timeout`; NEVER a tight submit loop without waits — that pattern
 * wedged the gfx ring and took the display down once).
 *
 * Measures on the target GPU:
 *   M1 submit      : begin_cb + 1 dispatch (engine path incl. barrier) +
 *                    submit + wait          -> per-dispatch engine cost
 *   M2 Kbar/M2 Knob: K dispatches with/without the coarse barrier,
 *                    recorded fresh every iteration -> barrier cost in the
 *                    engine's record-per-token path
 *   M3 Rbar/M3 Rnob: K dispatches recorded ONCE (replay), submit+wait per
 *                    iteration -> pure GPU-side barrier cost (no recording)
 *   M4 wait        : fast-path timeline wait (counter check + drain)
 *   M14 Q8_K MoE   : prefill expert chain FP32 vs Q8_K (tiles T=2/4/8)
 *   M28 MoE M=1    : decode expert chain FP32 vs Q8_K M=1 (DS4_MB_M28_ONLY=1)
 *   M29 MoE read   : pure weight-read bandwidth probe (pattern ceiling)
 *
 * All numbers are medians over N iterations; times are per-dispatch /
 * per-barrier derived from the K-chains.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdint.h>
#include <math.h>

#include "vulkan/vk_setup.h"
#include "vulkan/vk_mem.h"
#include "vulkan/vk_pipeline.h"
#include "ds4_iq_tables.h"

#include "vulkan/shaders/spv/vk_mb_nop.spv.h"
#include "vulkan/shaders/spv/vk_mb_stream.spv.h"
#include "vulkan/shaders/spv/vk_flash_attn_split.spv.h"
#include "vulkan/shaders/spv/vk_flash_attn_split_mh.spv.h"
#include "vulkan/shaders/spv/vk_indexer_score_one.spv.h"
#include "vulkan/shaders/spv/vk_indexer_score_rows.spv.h"
#include "vulkan/shaders/spv/vk_topk_block.spv.h"
#include "vulkan/shaders/spv/vk_topk_merge.spv.h"
#include "vulkan/shaders/spv/vk_flash_attn_reduce.spv.h"
#include "vulkan/shaders/spv/vk_kv_stage_f16.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_tiled.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_groups.spv.h"
#include "vulkan/shaders/spv/vk_attn_prefill.spv.h"
#include "vulkan/shaders/spv/vk_attn_prefill_tiled.spv.h"
#include "vulkan/shaders/spv/vk_moe_pair_swiglu.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_toktile.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_groups_tiled.spv.h"
#include "vulkan/shaders/spv/vk_moe_pair_swiglu_q4k.spv.h"
#include "vulkan/shaders/spv/vk_moe_pair_swiglu_q4k_q8k_m1.spv.h"
#include "vulkan/shaders/spv/vk_moe_sum6_q4k.spv.h"
#include "vulkan/shaders/spv/vk_moe_sum6_q4k_q8k_m1.spv.h"
#include "vulkan/shaders/spv/vk_moe_pair_swiglu_ot3.spv.h"
#include "vulkan/shaders/spv/vk_moe_pair_swiglu_ot3_q8k_m1.spv.h"
#include "vulkan/shaders/spv/vk_mb_moe_read.spv.h"
#include "vulkan/shaders/spv/vk_moe_pair_swiglu_ab.spv.h"
#include "vulkan/shaders/spv/vk_moe_sum6_ab.spv.h"
#include "vulkan/shaders/spv/vk_moe_pair_swiglu_ot3_tile.spv.h"
#include "vulkan/shaders/spv/vk_moe_pair_swiglu_ot3_tile_q8k.spv.h"
#include "vulkan/shaders/spv/vk_moe_pair_swiglu_ot3_tile_q8k_t4.spv.h"
#include "vulkan/shaders/spv/vk_moe_pair_swiglu_ot3_tile_q8k_t8.spv.h"
#include "vulkan/shaders/spv/vk_moe_sum6_q8k.spv.h"
#include "vulkan/shaders/spv/vk_qwen_q8_k_quantize.spv.h"
#include "vulkan/shaders/spv/vk_q8_k_quantize_exact.spv.h"
#include "vulkan/shaders/spv/vk_moe_pair_swiglu_ot3_tile_lds.spv.h"
#include "vulkan/shaders/spv/vk_moe_pair_swiglu_ls.spv.h"
#include "vulkan/shaders/spv/vk_moe_sum6.spv.h"
#include "vulkan/shaders/spv/vk_moe_sum6_ls.spv.h"
#include "vulkan/shaders/spv/vk_mb_coopmat.spv.h"
#include "vulkan/shaders/spv/vk_mb_coopmat_gemm.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_coopmat.spv.h"
#include "vulkan/shaders/spv/vk_mb_coopmat_fma.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_coopmat_tile.spv.h"
#include "vulkan/shaders/spv/vk_q8_0_to_f16.spv.h"
#include "vulkan/shaders/spv/vk_mb_d3_int8.spv.h"
#include "vulkan/shaders/spv/vk_mb_d3_down.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_coopmat_tile64.spv.h"
#include "vulkan/shaders/spv/vk_mb_attn_gemm.spv.h"
#include "vulkan/shaders/spv/vk_attn_prefill_cm.spv.h"
#include "vulkan/shaders/spv/vk_qwen_f32_to_f16.spv.h"
#include "vulkan/shaders/spv/vk_rms_norm.spv.h"
#include "vulkan/shaders/spv/vk_rms_norm_wide.spv.h"
#include "vulkan/shaders/spv/vk_matvec_f16.spv.h"
#include "vulkan/shaders/spv/vk_matvec_f16_tiled.spv.h"
#include "vulkan/shaders/spv/vk_matvec_f16_tiled_rr.spv.h"
#include "vulkan/shaders/spv/vk_matvec_f16_wide.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_groups_rr.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_kslice.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_kslice_rr.spv.h"

#define N_ITER 101        /* fixed, small (P11 rule 1) */
#define K_CHAIN 64        /* dispatches per chain */

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median(double *v, int n) {
    qsort(v, n, sizeof(double), cmp_double);
    return v[n / 2];
}

typedef struct mb_args {
    VkPipeline pipe;
    void *in_host;
    void *out_host;
    uint64_t in_addr;
    uint64_t out_addr;
    uint32_t n_floats;
} mb_args;

static void fill_push(mb_args *a, uint8_t *push) {
    uint64_t in_a = a->in_addr, out_a = a->out_addr;
    uint32_t n = a->n_floats;
    memcpy(push + 0, &in_a, 8);
    memcpy(push + 8, &out_a, 8);
    memcpy(push + 16, &n, 4);
}

/* Engine-path chain: begin_cb, K dispatches (barrier flag), submit+wait. */
static double engine_chain(mb_args *a, int k, bool barrier, double *out_ms) {
    double times[N_ITER];
    uint8_t push[32];
    fill_push(a, push);
    for (int it = 0; it < N_ITER; it++) {
        double t0 = now_ms();
        if (!ds4_vk_begin_cb()) { fprintf(stderr, "begin_cb failed\n"); exit(1); }
        for (int i = 0; i < k; i++) {
            if (barrier) {
                if (!ds4_vk_dispatch(a->pipe, push, 24, 1, 1, 1)) {
                    fprintf(stderr, "dispatch failed\n"); exit(1);
                }
            } else {
                if (!ds4_vk_dispatch_nobarrier(a->pipe, push, 24, 1, 1, 1)) {
                    fprintf(stderr, "dispatch failed\n"); exit(1);
                }
            }
        }
        if (!ds4_vk_submit_cb(true)) { fprintf(stderr, "submit failed\n"); exit(1); }
        times[it] = now_ms() - t0;
    }
    *out_ms = median(times, N_ITER);
    return *out_ms / (double)k;
}

/* Replay path: record K dispatches once, resubmit+wait per iteration. */
static double replay_chain(mb_args *a, int k, bool barrier, double *out_ms) {
    VkCommandBufferAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = g_vk.cmd_pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cb;
    if (vkAllocateCommandBuffers(g_vk.device, &ai, &cb) != VK_SUCCESS) {
        fprintf(stderr, "alloc cb failed\n"); exit(1);
    }
    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
    if (vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) {
        fprintf(stderr, "begin record failed\n"); exit(1);
    }
    uint8_t push[32];
    fill_push(a, push);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, a->pipe);
    vkCmdPushConstants(cb, ds4_vk_pipeline_layout(),
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, 24, push);
    for (int i = 0; i < k; i++) {
        if (barrier) ds4_vk_barrier_shader_cb(cb);
        vkCmdDispatch(cb, 1, 1, 1);
    }
    if (vkEndCommandBuffer(cb) != VK_SUCCESS) {
        fprintf(stderr, "end record failed\n"); exit(1);
    }

    double times[N_ITER];
    for (int it = 0; it < N_ITER; it++) {
        double t0 = now_ms();
        if (!ds4_vk_submit_cb_ref(cb, true)) {
            fprintf(stderr, "replay submit failed\n"); exit(1);
        }
        times[it] = now_ms() - t0;
    }
    /* last replay already waited; free is safe. */
    vkFreeCommandBuffers(g_vk.device, g_vk.cmd_pool, 1, &cb);
    *out_ms = median(times, N_ITER);
    return *out_ms / (double)k;
}

/* M5: DRAM roofline -- uvec4 streaming over driver-allocated spans
 * (the backend's real memory path). mode 0 = read-only, 1 = copy. */
static double stream_bench(VkPipeline pipe, uint64_t in_a, uint64_t out_a,
                           uint64_t sums_a, uint32_t n_uvec4, uint32_t grid,
                           uint32_t mode, double *gbps, int n_iter) {
    uint8_t push[32];
    memcpy(push + 0, &in_a, 8);
    memcpy(push + 8, &out_a, 8);
    memcpy(push + 16, &sums_a, 8);
    memcpy(push + 24, &n_uvec4, 4);
    memcpy(push + 28, &mode, 4);
    double times[32];
    for (int it = 0; it < n_iter; it++) {
        double t0 = now_ms();
        if (!ds4_vk_begin_cb()) { fprintf(stderr, "begin_cb failed\n"); exit(1); }
        if (!ds4_vk_dispatch(pipe, push, 32, grid, 1, 1)) {
            fprintf(stderr, "stream dispatch failed\n"); exit(1);
        }
        if (!ds4_vk_submit_cb(true)) { fprintf(stderr, "stream submit failed\n"); exit(1); }
        times[it] = now_ms() - t0;
    }
    const double ms = median(times, n_iter);
    const double bytes = (double)n_uvec4 * 16.0 * (mode == 0 ? 1.0 : 2.0);
    *gbps = bytes / (ms / 1000.0) / 1e9;
    return ms;
}

/* ---- M14 helpers: Q8_K oracle (measurement prototype) ----
 * The microbench links the non-hook ds4.o, so the static CPU reference
 * functions are not reachable; these are verbatim ports of
 * ds4_quantize_row_q8_K, the scalar ds4_vec_dot_iq2_xxs_q8_K and the
 * GPU-mapping Q2_K dot used by test_vulkan_parity's q2k_row_cpu. */

typedef struct { float d; int8_t qs[256]; int16_t bsums[16]; } mb_q8k;

static uint32_t mb_rng = 0x13572468u;
static uint32_t mb_rand(void) {
    mb_rng = mb_rng * 1664525u + 1013904223u;
    return mb_rng >> 8;
}

static float mb_f16_to_f32(uint16_t h) {
    const int s = (h >> 15) & 1;
    const int e = (h >> 10) & 0x1f;
    const int m = h & 0x3ff;
    float v;
    if (e == 0) v = ldexpf((float)m, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = ldexpf((float)(m | 0x400), e - 25);
    return s ? -v : v;
}

static void mb_quantize_q8k(const float *x, mb_q8k *y, uint32_t k) {
    const uint32_t nb = k / 256u;
    for (uint32_t b = 0; b < nb; b++) {
        float max = 0.0f, amax = 0.0f;
        for (uint32_t j = 0; j < 256u; j++) {
            const float ax = fabsf(x[j]);
            if (ax > amax) { amax = ax; max = x[j]; }
        }
        if (amax == 0.0f) {
            y[b].d = 0.0f;
            memset(y[b].qs, 0, sizeof(y[b].qs));
            memset(y[b].bsums, 0, sizeof(y[b].bsums));
            x += 256; continue;
        }
        const float iscale = -127.0f / max;
        for (uint32_t j = 0; j < 256u; j++) {
            int v = (int)lrintf(iscale * x[j]);
            if (v > 127) v = 127;
            if (v < -128) v = -128;
            y[b].qs[j] = (int8_t)v;
        }
        for (uint32_t j = 0; j < 16u; j++) {
            int sum = 0;
            for (uint32_t i = 0; i < 16u; i++) sum += y[b].qs[j * 16u + i];
            y[b].bsums[j] = (int16_t)sum;
        }
        y[b].d = 1.0f / iscale;
        x += 256;
    }
}

static float mb_iq2_xxs_q8k(const uint8_t *row, const mb_q8k *y,
                            uint32_t in_dim) {
    const uint32_t nb = in_dim / 256u;
    uint32_t aux32[2];
    const uint8_t *aux8 = (const uint8_t *)aux32;
    float sumf = 0.0f;
    for (uint32_t i = 0; i < nb; i++) {
        const uint8_t *blk = row + (uint64_t)i * 66u;
        const float d = mb_f16_to_f32(*(const uint16_t *)blk) * y[i].d;
        const uint16_t *q2 = (const uint16_t *)(blk + 2u);
        const int8_t *q8 = y[i].qs;
        int32_t bsum = 0;
        for (uint32_t ib32 = 0; ib32 < 8u; ib32++) {
            memcpy(aux32, q2, 8u);
            q2 += 4;
            const uint32_t ls = 2u * (aux32[1] >> 28) + 1u;
            int32_t sumi = 0;
            const int8_t *q8g = q8 + 32u * ib32;
            for (uint32_t l = 0; l < 4u; l++) {
                const uint64_t grid = ds4_ggml_iq2xxs_grid[aux8[l]];
                const uint8_t sg = (uint8_t)
                    ds4_ggml_ksigns_iq2xs[(aux32[1] >> (7u * l)) & 127u];
                for (uint32_t j = 0; j < 8u; j++) {
                    const int v = (int)((grid >> (8u * j)) & 255u);
                    const int sv = (sg & (1u << j)) ? -v : v;
                    sumi += sv * (int)q8g[8u * l + j];
                }
            }
            bsum += sumi * (int32_t)ls;
        }
        sumf += d * (float)bsum;
    }
    return 0.125f * sumf;
}

/* GPU value-pairing Q2_K dot (mirrors vk_moe_sum6.comp and
 * test_vulkan_parity's q2k_row_cpu) with int8 Q8_K activations. */
static double mb_q2k_q8k(const uint8_t *row, const mb_q8k *midq,
                         uint32_t mid_dim) {
    const uint32_t nb = mid_dim / 256u;
    double acc = 0;
    for (uint32_t ib = 0; ib < nb; ib++) {
        const uint8_t *blk = row + (uint64_t)ib * 84u;
        const int8_t *q8 = midq[ib].qs;
        const float xd = midq[ib].d;
        const uint16_t *qs = (const uint16_t *)(blk + 16u);
        const uint8_t *sc = blk;
        const double dall = mb_f16_to_f32(*(const uint16_t *)(blk + 80u)) * xd;
        const double dmin = mb_f16_to_f32(*(const uint16_t *)(blk + 82u)) * xd / 16.0;
        for (uint32_t iq = 0; iq < 2u; iq++) {
            for (uint32_t ir = 0; ir < 4u; ir++) {
                const uint32_t is = ir / 2u;
                int yl[32], sumy[4] = {0, 0, 0, 0};
                const uint32_t y4 = 128u * iq + 8u * ir;
                for (uint32_t i = 0; i < 8u; i++) {
                    yl[i + 0u] = q8[y4 + i + 0u];  sumy[0] += yl[i + 0u];
                    yl[i + 8u] = q8[y4 + i + 32u]; sumy[1] += yl[i + 8u];
                    yl[i + 16u] = q8[y4 + i + 64u]; sumy[2] += yl[i + 16u];
                    yl[i + 24u] = q8[y4 + i + 96u]; sumy[3] += yl[i + 24u];
                }
                const uint32_t so = 8u * iq + is;
                const uint32_t qo = 16u * iq + 4u * ir;
                int acc1[4] = {0, 0, 0, 0}, acc2[4] = {0, 0, 0, 0};
                for (uint32_t i = 0; i < 8u; i += 2u) {
                    const uint32_t q = qs[qo + i / 2u];
                    acc1[0] += yl[i + 0u] * (int)(q & 0x0003u);
                    acc2[0] += yl[i + 1u] * (int)((q & 0x0300u) >> 8u);
                    acc1[1] += yl[i + 8u] * (int)((q & 0x000cu) >> 2u);
                    acc2[1] += yl[i + 9u] * (int)((q & 0x0c00u) >> 10u);
                    acc1[2] += yl[i + 16u] * (int)((q & 0x0030u) >> 4u);
                    acc2[2] += yl[i + 17u] * (int)((q & 0x3000u) >> 12u);
                    acc1[3] += yl[i + 24u] * (int)((q & 0x00c0u) >> 6u);
                    acc2[3] += yl[i + 25u] * (int)((q & 0xc000u) >> 14u);
                }
                acc += dall *
                    ((acc1[0] + acc2[0]) * (double)(sc[so + 0u] & 0x0fu) +
                     (acc1[1] + acc2[1]) * (double)(sc[so + 2u] & 0x0fu) +
                     (acc1[2] + acc2[2]) * (double)(sc[so + 4u] & 0x0fu) +
                     (acc1[3] + acc2[3]) * (double)(sc[so + 6u] & 0x0fu)) -
                    dmin * (double)(sumy[0] * (int)(sc[so + 0u] & 0xf0u) +
                                    sumy[1] * (int)(sc[so + 2u] & 0xf0u) +
                                    sumy[2] * (int)(sc[so + 4u] & 0xf0u) +
                                    sumy[3] * (int)(sc[so + 6u] & 0xf0u));
            }
        }
    }
    return acc;
}

static float mb_silu(float x) { return x / (1.0f + expf(-x)); }

static uint16_t mb_f32_to_f16(float x); /* defined below (M17 helpers) */

/* M31 helpers: Q4_K x Q8_K dot, port of the CPU decode canonical
 * ds4_vec_dot_q4_K_q8_K (block {u16 d; u16 dmin; u8 scales[12];
 * u8 qs[128]}, 144 B) and a deterministic block filler. */
static void mb_q4_k_scale_min(const uint8_t *sc, uint32_t g,
                              uint32_t *sco, uint32_t *mo) {
    if (g < 4u) {
        *sco = sc[g] & 63u;
        *mo = sc[g + 4u] & 63u;
    } else {
        *sco = (sc[g + 4u] & 15u) | ((sc[g - 4u] >> 6u) << 4u);
        *mo = (sc[g + 4u] >> 4u) | ((sc[g] >> 6u) << 4u);
    }
}

static float mb_q4_k_q8_k(const uint8_t *row, const mb_q8k *y,
                          uint32_t in_dim) {
    const uint32_t nb = in_dim / 256u;
    float sumf = 0.0f;
    for (uint32_t i = 0; i < nb; i++) {
        const uint8_t *blk = row + (uint64_t)i * 144u;
        const float d = y[i].d * mb_f16_to_f32(*(const uint16_t *)blk);
        const float dm = y[i].d * mb_f16_to_f32(
            *(const uint16_t *)(blk + 2u));
        const uint8_t *sc = blk + 4u;
        const uint8_t *qs = blk + 16u;
        int isum = 0, summs = 0;
        for (uint32_t g = 0; g < 8u; g++) {
            uint32_t scv, mn;
            mb_q4_k_scale_min(sc, g, &scv, &mn);
            summs += (int)mn * ((int)y[i].bsums[2u * g] +
                                (int)y[i].bsums[2u * g + 1u]);
            const uint32_t byte_off = (g >> 1u) * 32u;
            const uint32_t shift = (g & 1u) * 4u;
            for (uint32_t l = 0; l < 32u; l++)
                isum += (int)scv *
                        ((qs[byte_off + l] >> shift) & 15u) *
                        (int)y[i].qs[g * 32u + l];
        }
        sumf += d * (float)isum - dm * (float)summs;
    }
    return sumf;
}

static void mb_fill_q4_k_block(uint8_t *blk, uint32_t seed) {
    uint32_t st = seed * 2654435761u + 1u;
    st = st * 1664525u + 1013904223u;
    *(uint16_t *)blk = mb_f32_to_f16(
        0.01f + 0.001f * (float)((st >> 8) & 0xffu));
    st = st * 1664525u + 1013904223u;
    *(uint16_t *)(blk + 2u) = mb_f32_to_f16(
        0.0005f + 0.0002f * (float)((st >> 8) & 0x3fu));
    for (uint32_t c = 0; c < 12u; c++) {
        st = st * 1664525u + 1013904223u;
        blk[4u + c] = (uint8_t)(st >> 8);
    }
    for (uint32_t c = 0; c < 128u; c++) {
        st = st * 1664525u + 1013904223u;
        blk[16u + c] = (uint8_t)(st >> 8);
    }
}

/* M17 helpers: deterministic pseudo-random inputs + RNE f32->f16 (same
 * rounding as the production kernels' f16r). */
static uint16_t mb_f32_to_f16(float x) {
    uint32_t bits;
    memcpy(&bits, &x, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t e = (int32_t)((bits >> 23) & 0xffu) - 127 + 15;
    const uint32_t m = bits & 0x7fffffu;
    uint32_t h;
    if (((bits >> 23) & 0xffu) == 0xffu)
        h = sign | 0x7c00u | (m != 0u ? 0x200u : 0u);
    else if (e >= 0x1f)
        h = sign | 0x7c00u;
    else if (e <= 0) {
        const uint32_t sm = m | 0x800000u;
        const int shift = 14 - e;
        if (shift >= 25) {
            h = sign;
        } else {
            uint32_t r = sm >> shift;
            const uint32_t rem = sm & ((1u << shift) - 1u);
            const uint32_t hbit = 1u << (shift - 1);
            if (rem > hbit || (rem == hbit && (r & 1u))) r++;
            h = sign | r;
        }
    } else {
        h = ((uint32_t)e << 10) | (m >> 13);
        const uint32_t rem = m & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
        h = sign | h;
    }
    return (uint16_t)h;
}
static void mb_fill_rand_f32(void *dst, uint64_t n, float amp, uint32_t seed) {
    float *p = (float *)dst;
    uint32_t s = 0x9e3779b9u ^ (seed * 2654435761u);
    for (uint64_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        const float u = (float)((s >> 8) & 0xffffffu) * (1.0f / 16777216.0f);
        p[i] = (u * 2.0f - 1.0f) * amp * 0.5f;
    }
}
static void mb_fill_q8_0_rand(void *dst, uint64_t nblocks, uint32_t seed) {
    uint8_t *p = (uint8_t *)dst;
    uint32_t s = 0x9e3779b9u ^ (seed * 2654435761u);
    for (uint64_t b = 0; b < nblocks; b++) {
        s = s * 1664525u + 1013904223u;
        const float d =
            0.01f + 0.02f * (float)((s >> 8) & 0xffu) / 255.0f;
        *(uint16_t *)(p + b * 34u) = mb_f32_to_f16(d);
        for (uint32_t i = 0; i < 32u; i++) {
            s = s * 1664525u + 1013904223u;
            p[b * 34u + 2u + i] = (int8_t)((s >> 16) & 0xffu);
        }
    }
}

static float mb_q8_0_dot_f32(const uint8_t *row, const float *x,
                             uint32_t in) {
    float acc = 0.0f;
    const uint32_t nb = in / 32u;
    for (uint32_t b = 0; b < nb; b++) {
        uint16_t sb;
        memcpy(&sb, row + (uint64_t)b * 34u, 2);
        const float d = mb_f16_to_f32(sb);
        const int8_t *qs =
            (const int8_t *)(row + (uint64_t)b * 34u + 2u);
        float dot = 0.0f;
        for (uint32_t i = 0; i < 32u; i++)
            dot += (float)qs[i] * x[b * 32u + i];
        acc += d * dot;
    }
    return acc;
}

static void mb_fill_rand_f16(void *dst, uint64_t n, float amp, uint32_t seed) {
    uint16_t *p = (uint16_t *)dst;
    uint32_t s = 0x9e3779b9u ^ (seed * 2654435761u);
    for (uint64_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        const float u = (float)((s >> 8) & 0xffffffu) * (1.0f / 16777216.0f);
        p[i] = mb_f32_to_f16((u * 2.0f - 1.0f) * amp * 0.5f);
    }
}

int main(void) {
    int bench_rc = 0;
    setvbuf(stdout, NULL, _IONBF, 0);  /* chronological log across GPU faults */
    printf("ds4: vk microbench (barrier/dispatch cost) -- N=%d K=%d\n",
           N_ITER, K_CHAIN);

    if (!ds4_vk_init()) { fprintf(stderr, "ds4_vk_init failed\n"); return 1; }
    if (!ds4_vk_mem_init()) { fprintf(stderr, "ds4_vk_mem_init failed\n"); return 1; }
    if (getenv("DS4_MB_M14_ONLY") || getenv("DS4_MB_M28_ONLY")) goto mb_m14;
    if (getenv("DS4_MB_M30_ONLY")) goto mb_m30;
    if (getenv("DS4_MB_M18_ONLY")) goto mb_m18;
    if (getenv("DS4_MB_M19_ONLY")) goto mb_m19;
    if (getenv("DS4_MB_M20_ONLY")) goto mb_m20;
    if (getenv("DS4_MB_M22_ONLY")) goto mb_m22;
    if (getenv("DS4_MB_M23_ONLY")) goto mb_m23;
    if (getenv("DS4_MB_M24_ONLY")) goto mb_m24;
    if (getenv("DS4_MB_M25_ONLY")) goto mb_m25;
    if (getenv("DS4_MB_M26_ONLY")) goto mb_m26;
    if (getenv("DS4_MB_M27_ONLY")) goto mb_m27;
    if (getenv("DS4_MB_M15_ONLY")) goto mb_m15;
    if (getenv("DS4_MB_M12_ONLY")) goto mb_m12;
    if (getenv("DS4_MB_M16_ONLY")) goto mb_m16;
    if (getenv("DS4_MB_M17_ONLY")) goto mb_m17;
    if (getenv("DS4_MB_F16T_ONLY")) goto mb_f16t;
    if (getenv("DS4_MB_D4_ONLY")) goto mb_d4;
    if (getenv("DS4_MB_Q4_ONLY")) goto mb_q4;
    if (getenv("DS4_MB_D3_ONLY")) goto mb_d3;
    if (getenv("DS4_MB_D3D_ONLY")) goto mb_d3d;

    mb_args a = {0};
    if (!ds4_vk_span_alloc(&a.in_host, 1u << 20, false)) { return 1; }
    if (!ds4_vk_span_alloc(&a.out_host, 1u << 20, false)) { return 1; }
    memset(a.in_host, 0, 1u << 20);
    a.in_addr = ds4_vk_addr_of(a.in_host);
    a.out_addr = ds4_vk_addr_of(a.out_host);
    if (!a.in_addr || !a.out_addr) {
        fprintf(stderr, "addr_of failed\n"); return 1;
    }
    a.n_floats = 1u << 18;   /* 64 KiB per side; trivial GPU time */

    a.pipe = ds4_vk_pipeline_get(vk_mb_nop_spv, vk_mb_nop_spv_len, NULL);
    if (!a.pipe) { fprintf(stderr, "pipeline failed\n"); return 1; }

    double t_submit, t_2bar, t_2nob, t_kbar, t_knob, t_rbar, t_rnob, t_wait;
    double dummy;

    /* M4: fast-path wait cost (no submit). */
    {
        double times[N_ITER];
        for (int it = 0; it < N_ITER; it++) {
            double t0 = now_ms();
            if (!ds4_vk_timeline_host_wait(ds4_vk_timeline_value())) {
                fprintf(stderr, "wait failed\n"); return 1;
            }
            times[it] = now_ms() - t0;
        }
        t_wait = median(times, N_ITER);
    }

    /* M1: full engine per-dispatch path (1 dispatch incl. barrier). */
    t_submit = engine_chain(&a, 1, true, &dummy);

    /* M2: engine path, K dispatches, barrier on/off. */
    t_2bar = engine_chain(&a, 2, true, &dummy);
    t_2nob = engine_chain(&a, 2, false, &dummy);
    t_kbar = engine_chain(&a, K_CHAIN, true, &dummy);
    t_knob = engine_chain(&a, K_CHAIN, false, &dummy);

    /* M3: replay (record once), K dispatches, barrier on/off. */
    t_rbar = replay_chain(&a, K_CHAIN, true, &dummy);
    t_rnob = replay_chain(&a, K_CHAIN, false, &dummy);

    printf("wait fast-path            : %8.3f us\n", t_wait * 1000.0);
    printf("1 dispatch + barrier (eng): %8.3f us (submit+wait+record)\n",
           t_submit * 1000.0);
    printf("2 dispatch + barrier (eng): %8.3f us per dispatch\n",
           t_2bar * 1000.0);
    printf("2 dispatch no-barrier (eng): %8.3f us per dispatch\n",
           t_2nob * 1000.0);
    printf("%d dispatch + barrier (eng): %8.3f us per dispatch\n",
           K_CHAIN, t_kbar * 1000.0);
    printf("%d dispatch no-barrier (eng): %8.3f us per dispatch\n",
           K_CHAIN, t_knob * 1000.0);
    printf("engine-path barrier cost   : %8.3f us  ((Kbar-Knob)/K)\n",
           (t_kbar - t_knob) * 1000.0);
    printf("%d dispatch + barrier (rep): %8.3f us per dispatch\n",
           K_CHAIN, t_rbar * 1000.0);
    printf("%d dispatch no-barrier (rep): %8.3f us per dispatch\n",
           K_CHAIN, t_rnob * 1000.0);
    printf("GPU-only barrier cost      : %8.3f us  ((Rbar-Rnob)/K)\n",
           (t_rbar - t_rnob) * 1000.0);

    /* Diagnostic-only exit used by the cross-runtime operator campaign.  The
     * later stream/attention sections exercise independent legacy shaders;
     * keep the dispatch/barrier authority isolated so a fault in those
     * optional probes cannot invalidate these measurements. */
    if (getenv("DS4_VK_MICROBENCH_BARRIER_ONLY")) {
        ds4_vk_span_release(a.in_host);
        ds4_vk_span_release(a.out_host);
        return 0;
    }

    /* M5: DRAM roofline (1 GiB spans, uvec4 streaming). The sums array
     * gets its own 64 KB span (grid workgroups x 4 B) -- pointing it at
     * the end of the out span overflowed it (16K workgroups need 64 KB;
     * the first version reserved 4 KB and GPUVM-faulted). */
    {
        void *sin = NULL, *sout = NULL, *ssums = NULL;
        if (!ds4_vk_span_alloc(&sin, 1ull << 30, false)) return 1;
        if (!ds4_vk_span_alloc(&sout, 1ull << 30, false)) return 1;
        if (!ds4_vk_span_alloc(&ssums, 1ull << 16, false)) return 1;
        memset(sin, 0, 1ull << 30);
        memset(sout, 0, 1ull << 30);
        const uint64_t sin_a = ds4_vk_addr_of(sin);
        const uint64_t sout_a = ds4_vk_addr_of(sout);
        const uint64_t sums_a = ds4_vk_addr_of(ssums);
        if (!sin_a || !sout_a || !sums_a) {
            fprintf(stderr, "stream addr failed\n"); return 1;
        }
        VkPipeline spipe = ds4_vk_pipeline_get(vk_mb_stream_spv,
                                               vk_mb_stream_spv_len, NULL);
        if (!spipe) { fprintf(stderr, "stream pipeline failed\n"); return 1; }
        const uint32_t n_uvec4 = (1u << 30) / 16u;   /* 1 GiB */
        const uint32_t grid = 16384u;                 /* 1M threads */
        const int N_STREAM = 11;
        double r_ms, r_gbps, c_ms, c_gbps;
        r_ms = stream_bench(spipe, sin_a, sout_a, sums_a,
                            n_uvec4, grid, 0, &r_gbps, N_STREAM);
        c_ms = stream_bench(spipe, sin_a, sout_a, sums_a,
                            n_uvec4, grid, 1, &c_gbps, N_STREAM);
        printf("stream READ  1 GiB      : %8.2f ms  %7.1f GB/s\n", r_ms, r_gbps);
        printf("stream COPY  1+1 GiB    : %8.2f ms  %7.1f GB/s\n", c_ms, c_gbps);
        printf("copy = 1 GiB read + 1 GiB written\n");
        ds4_vk_span_release(sin);
        ds4_vk_span_release(sout);
        ds4_vk_span_release(ssums);
    }

    /* M6: flash-attention decode split+reduce with the REAL decode
     * geometry (n_head=64, head_dim=512, n_keys=12 -- the c=512 run;
     * raw ring f32). Measures the pure GPU time of the attn_inv_rope
     * stage kernels in isolation (replay, no encode/sync). */
    {
        void *q = NULL, *raw = NULL, *scratch = NULL, *dst = NULL, *sinks = NULL;
        void *stage16 = NULL;
        const uint32_t NHEAD = 64, HD = 512, NRAW = 12, RAW_CAP = 512;
        if (!ds4_vk_span_alloc(&q, (uint64_t)NHEAD * HD * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&raw, (uint64_t)RAW_CAP * HD * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&scratch,
                    (uint64_t)NHEAD * (HD * 32u + 64u) * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&dst, (uint64_t)NHEAD * HD * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&sinks, (uint64_t)NHEAD * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&stage16, (uint64_t)NRAW * HD * 2, false)) return 1;
        memset(q, 0, (uint64_t)NHEAD * HD * 4);
        memset(raw, 0, (uint64_t)RAW_CAP * HD * 4);
        memset(scratch, 0, (uint64_t)NHEAD * (HD * 32u + 64u) * 4);
        const uint64_t qa = ds4_vk_addr_of(q), ra = ds4_vk_addr_of(raw);
        const uint64_t ta = ds4_vk_addr_of(scratch), da = ds4_vk_addr_of(dst);
        const uint64_t sa = ds4_vk_addr_of(sinks);
        VkPipeline split = ds4_vk_pipeline_get(vk_flash_attn_split_spv,
                                               vk_flash_attn_split_spv_len, NULL);
        VkPipeline reduce = ds4_vk_pipeline_get(vk_flash_attn_reduce_spv,
                                                vk_flash_attn_reduce_spv_len, NULL);
        VkPipeline stagep = ds4_vk_pipeline_get(vk_kv_stage_f16_spv,
                                                vk_kv_stage_f16_spv_len, NULL);
        if (!split || !reduce || !stagep) return 1;
        const uint64_t s16a = ds4_vk_addr_of(stage16);
        /* staging args: {raw, dst, n_raw, raw_cap, raw_start, head_dim} */
        uint8_t sg[32];
        memset(sg, 0, sizeof(sg));
        memcpy(sg + 0, &ra, 8);
        memcpy(sg + 8, &s16a, 8);
        uint32_t sgv[4];
        sgv[0] = NRAW; sgv[1] = RAW_CAP; sgv[2] = 0; sgv[3] = HD;
        memcpy(sg + 16, sgv, 16);
        uint8_t sp[104];
        memset(sp, 0, sizeof(sp));
        memcpy(sp + 0, &qa, 8); memcpy(sp + 8, &ra, 8);
        memcpy(sp + 16, &sa, 8);   /* comp=0 */
        memcpy(sp + 24, &sa, 8);   /* comp16=0 */
        memcpy(sp + 32, &sa, 8);   /* cmask=0 */
        memcpy(sp + 40, &sa, 8);
        memcpy(sp + 48, &ta, 8);
        memcpy(sp + 56, &da, 8);
        uint32_t u32v[8];
        u32v[0] = NRAW; u32v[1] = RAW_CAP; u32v[2] = 0; u32v[3] = 0;
        u32v[4] = 0; u32v[5] = NHEAD; u32v[6] = HD;
        memcpy(sp + 64, u32v, 28);
        float scale = 1.0f / sqrtf((float)HD);
        memcpy(sp + 92, &scale, 4);
        /* n_keys at 96, pad at 100 -- push 104 bytes */
        uint32_t nk = NRAW;
        memcpy(sp + 96, &nk, 4);
        uint8_t rp[32];
        memset(rp, 0, sizeof(rp));
        memcpy(rp + 0, &ta, 8);
        memcpy(rp + 8, &da, 8);
        uint32_t nh = NHEAD;
        memcpy(rp + 16, &nh, 4);

        const int N_ATTN = 51;
        double t32[64], t1[64], t1024[64], tboth[64];
        /* grid (64, 32) + staging: the engine's old fixed grid (1984 of
         * 2048 waves idle for n_keys=12), with the f16 staging. */
        for (int it = 0; it < N_ATTN; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(stagep, sg, 32, NRAW, 1, 1)) exit(1);
            if (!ds4_vk_dispatch(split, sp, 104, NHEAD, 32, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            t32[it] = now_ms() - t0;
        }
        /* grid (64, 1) + staging: ceil(n_keys/32) = 1 -- no idle waves. */
        for (int it = 0; it < N_ATTN; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(stagep, sg, 32, NRAW, 1, 1)) exit(1);
            if (!ds4_vk_dispatch(split, sp, 104, NHEAD, 1, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            t1[it] = now_ms() - t0;
        }
        /* grid (64, 32) with n_keys=1024: all 32 waves useful per head
         * (scales the useful-wave cost; needs the raw span to cover 1024
         * rows -- raw_cap is 512, so bump n_keys to 512 instead). */
        {
            uint32_t nk512 = 512, nr512 = 512;
            memcpy(sp + 64, &nr512, 4);   /* n_raw */
            memcpy(sp + 96, &nk512, 4);
            uint32_t nr_ = 512;
            memcpy(sg + 16, &nr_, 4);     /* staging n_raw */
            for (int it = 0; it < N_ATTN; it++) {
                double t0 = now_ms();
                if (!ds4_vk_begin_cb()) exit(1);
                if (!ds4_vk_dispatch(split, sp, 104, NHEAD, 32, 1)) exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                t1024[it] = now_ms() - t0;
            }
            memcpy(sp + 96, &nk, 4);
            memcpy(sp + 64, &u32v[0], 4); /* restore n_raw */
            memcpy(sg + 16, &u32v[0], 4); /* restore staging n_raw */
        }
        for (int it = 0; it < N_ATTN; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(stagep, sg, 32, NRAW, 1, 1)) exit(1);
            if (!ds4_vk_dispatch(split, sp, 104, NHEAD, 1, 1)) exit(1);
            if (!ds4_vk_dispatch(reduce, rp, 32, NHEAD, 1, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            tboth[it] = now_ms() - t0;
        }
        const double m32 = median(t32, N_ATTN), m1 = median(t1, N_ATTN);
        const double m1024 = median(t1024, N_ATTN);
        printf("attn split 64h x 12k grid(64,32): %8.3f ms  (%.1f MB -> %.1f GB/s)\n",
               m32 * 1000.0, (double)NHEAD * NRAW * HD * 8.0 / 1e6,
               (double)NHEAD * NRAW * HD * 8.0 / m32 / 1e6);
        printf("attn split 64h x 12k grid(64, 1): %8.3f ms  (idle waves removed)\n",
               m1 * 1000.0);
        printf("attn split 64h x 512k grid(64,32): %8.3f ms  (%.1f MB -> %.1f GB/s)\n",
               m1024 * 1000.0, (double)NHEAD * 512u * HD * 8.0 / 1e6,
               (double)NHEAD * 512u * HD * 8.0 / m1024 / 1e6);
        printf("attn split+reduce (64h x 12k)     : %8.3f ms\n",
               median(tboth, N_ATTN) * 1000.0);
        ds4_vk_span_release(q); ds4_vk_span_release(raw);
        ds4_vk_span_release(scratch); ds4_vk_span_release(dst);
        ds4_vk_span_release(sinks); ds4_vk_span_release(stage16);
    }

    /* M7: attention-output stage (attn_output, 33 ms/token at 35 GB/s):
     * out_a = 8 groups x 1024x1024 Q8_0 (kernel groups, 8192 waves of
     * 1088 B) + out_b = 4096x4096 Q8_0 (plain matvec, 4096 waves of
     * 4352 B). Isolates which half is slow. */
    {
        void *wa = NULL, *xa = NULL, *da = NULL;
        void *wb = NULL, *xb = NULL, *db = NULL;
        const uint32_t RANK = 1024, GDIM = 1024, NGROUPS = 8;
        const uint32_t OB_IN = NGROUPS * RANK, OB_OUT = 4096;  /* 8192x4096 */
        const uint64_t row_a = (uint64_t)(GDIM / 32u) * 34u;   /* 1088 */
        const uint64_t group_a = (uint64_t)RANK * row_a;
        if (!ds4_vk_span_alloc(&wa, (uint64_t)NGROUPS * group_a, false)) return 1;
        if (!ds4_vk_span_alloc(&xa, (uint64_t)NGROUPS * GDIM * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&da, (uint64_t)NGROUPS * RANK * 4, false)) return 1;
        const uint64_t row_b = (uint64_t)(OB_IN / 32u) * 34u;  /* 4352 */
        if (!ds4_vk_span_alloc(&wb, (uint64_t)OB_OUT * row_b, false)) return 1;
        if (!ds4_vk_span_alloc(&xb, (uint64_t)OB_IN * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&db, (uint64_t)OB_OUT * 4, false)) return 1;
        memset(wa, 1, (uint64_t)NGROUPS * group_a);
        memset(wb, 1, (uint64_t)OB_OUT * row_b);
        const uint64_t waa = ds4_vk_addr_of(wa), xaa = ds4_vk_addr_of(xa);
        const uint64_t daa = ds4_vk_addr_of(da);
        const uint64_t wba = ds4_vk_addr_of(wb), xba = ds4_vk_addr_of(xb);
        const uint64_t dba = ds4_vk_addr_of(db);
        VkPipeline gp = ds4_vk_pipeline_get(vk_matvec_q8_0_groups_spv,
                                            vk_matvec_q8_0_groups_spv_len, NULL);
        VkPipeline mp = ds4_vk_pipeline_get(vk_matvec_q8_0_spv,
                                            vk_matvec_q8_0_spv_len, NULL);
        if (!gp || !mp) return 1;
        uint8_t ga[52];
        memset(ga, 0, sizeof(ga));
        memcpy(ga + 0, &waa, 8); memcpy(ga + 8, &xaa, 8);
        memcpy(ga + 16, &daa, 8);
        uint32_t gv[7];
        gv[0] = GDIM; gv[1] = RANK; gv[2] = 1; gv[3] = NGROUPS;
        gv[4] = (uint32_t)(RANK * (GDIM / 32u)); gv[5] = GDIM;
        gv[6] = RANK;                     /* dst_group_floats */
        memcpy(ga + 24, gv, 28);          /* 52 B total */
        uint8_t mb[48];
        memset(mb, 0, sizeof(mb));
        memcpy(mb + 0, &wba, 8); memcpy(mb + 8, &wba, 8); /* w, w_raw */
        memcpy(mb + 16, &xba, 8); memcpy(mb + 24, &dba, 8);
        uint32_t mv[4];
        mv[0] = OB_IN; mv[1] = OB_OUT; mv[2] = 1;
        memcpy(mb + 32, mv, 12);          /* 44 B used */

        const int N_ATTN = 51;
        double ta[64], tb[64];
        for (int it = 0; it < N_ATTN; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(gp, ga, 52, RANK, 1, NGROUPS)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            ta[it] = now_ms() - t0;
        }
        for (int it = 0; it < N_ATTN; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(mp, mb, 44, OB_OUT, 1, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            tb[it] = now_ms() - t0;
        }
        const double ma = median(ta, N_ATTN), mb_ = median(tb, N_ATTN);
        const double bytes_a = (double)NGROUPS * group_a +
                               (double)NGROUPS * GDIM * 4.0;
        const double bytes_b = (double)OB_OUT * row_b + (double)OB_IN * 4.0;
        printf("attn out_a groups 8x1024x1024 : %8.3f ms  (%.1f MB -> %.1f GB/s)\n",
               ma * 1000.0, bytes_a / 1e6, bytes_a / ma / 1e6);
        printf("attn out_b 4096x4096          : %8.3f ms  (%.1f MB -> %.1f GB/s)\n",
               mb_ * 1000.0, bytes_b / 1e6, bytes_b / mb_ / 1e6);
        printf("attn_output stage total        : %8.3f ms\n", (ma + mb_) * 1000.0);
        ds4_vk_span_release(wa); ds4_vk_span_release(xa); ds4_vk_span_release(da);
        ds4_vk_span_release(wb); ds4_vk_span_release(xb); ds4_vk_span_release(db);
    }

    /* M8: routed MoE with the real decode geometry (6 slots, 256 experts,
     * IN=4096, MID=2048, OUT=2048): pair (IQ2_XXS gate+up, 26 MB) +
     * sum6 (Q2_K down, 8.3 MB). 34 MB total at ~48 GB/s in the stage
     * profile vs 66-88 GB/s for the Q8_0 kernels -- the dequant ALU is
     * suspected. */
    {
        void *gate = NULL, *up = NULL, *down = NULL, *x = NULL;
        void *mid = NULL, *sel = NULL, *wgt = NULL, *out = NULL;
        const uint32_t IN = 4096, MID = 2048, OUT = 2048;
        const uint32_t NEXP = 6, NTOTAL = 6;
        const uint32_t GATE_ROW = 66u * (IN / 256u);     /* 1056 */
        const uint32_t GATE_EXP = MID * GATE_ROW;        /* 2162688 */
        const uint32_t DOWN_ROW = 84u * (MID / 256u);    /* 672 */
        const uint32_t DOWN_EXP = OUT * DOWN_ROW;        /* 1376256 */
        if (!ds4_vk_span_alloc(&gate, (uint64_t)NEXP * GATE_EXP, false)) return 1;
        if (!ds4_vk_span_alloc(&up, (uint64_t)NEXP * GATE_EXP, false)) return 1;
        if (!ds4_vk_span_alloc(&down, (uint64_t)NEXP * DOWN_EXP, false)) return 1;
        if (!ds4_vk_span_alloc(&x, (uint64_t)IN * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&mid, (uint64_t)NEXP * MID * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&sel, (uint64_t)NEXP * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&wgt, (uint64_t)NEXP * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&out, (uint64_t)OUT * 4, false)) return 1;
        memset(gate, 1, (uint64_t)NEXP * GATE_EXP);
        memset(up, 1, (uint64_t)NEXP * GATE_EXP);
        memset(down, 1, (uint64_t)NEXP * DOWN_EXP);
        /* selected ids 0..5, weights 0.5 */
        for (int i = 0; i < NEXP; i++) {
            ((int *)sel)[i] = i;
            ((float *)wgt)[i] = 0.5f;
        }
        const uint64_t ga = ds4_vk_addr_of(gate), ua = ds4_vk_addr_of(up);
        const uint64_t da = ds4_vk_addr_of(down), xa = ds4_vk_addr_of(x);
        const uint64_t ma = ds4_vk_addr_of(mid), sa = ds4_vk_addr_of(sel);
        const uint64_t wa = ds4_vk_addr_of(wgt), oa = ds4_vk_addr_of(out);
        VkPipeline pp = ds4_vk_pipeline_get(vk_moe_pair_swiglu_spv,
                                            vk_moe_pair_swiglu_spv_len, NULL);
        VkPipeline pp3 = ds4_vk_pipeline_get(vk_moe_pair_swiglu_ot3_spv,
                                             vk_moe_pair_swiglu_ot3_spv_len,
                                             NULL);
        VkPipeline sp6 = ds4_vk_pipeline_get(vk_moe_sum6_spv,
                                             vk_moe_sum6_spv_len, NULL);
        /* OT-5.2 LDS variants: pair (token x staged, lane=value) and
         * sum6 (4 slots' mid in LDS, all 6 slots per workgroup). The LS
         * design trades per-token parallelism (8 row-block workgroups
         * vs 256) for x/mid reuse, so it only pays at PREFILL token
         * counts — bench with n_tok=64 (real chunk geometry), not the
         * 1-token decode geometry above. */
        VkPipeline pp_ls = ds4_vk_pipeline_get(vk_moe_pair_swiglu_ls_spv,
                                               vk_moe_pair_swiglu_ls_spv_len,
                                               NULL);
        VkPipeline sp6_ls = ds4_vk_pipeline_get(vk_moe_sum6_ls_spv,
                                                vk_moe_sum6_ls_spv_len,
                                                NULL);
        if (!pp || !pp3 || !sp6 || !pp_ls || !sp6_ls) return 1;
        /* pair args: 9 u64 + 6 u32 + float + 3 u32 = 112 B */
        uint8_t pa[112];
        memset(pa, 0, sizeof(pa));
        memcpy(pa + 0, &ga, 8); memcpy(pa + 8, &ua, 8);
        memcpy(pa + 16, &xa, 8); memcpy(pa + 24, &xa, 8);
        memcpy(pa + 32, &ma, 8); memcpy(pa + 40, &ma, 8);
        memcpy(pa + 48, &ma, 8);
        memcpy(pa + 56, &wa, 8); memcpy(pa + 64, &sa, 8);
        uint32_t pv[6];
        pv[0] = IN; pv[1] = MID; pv[2] = IN * 4;
        pv[3] = GATE_ROW; pv[4] = GATE_EXP; pv[5] = NTOTAL;
        memcpy(pa + 72, pv, 24);
        float clamp = 0.0f;
        memcpy(pa + 96, &clamp, 4);
        uint32_t nslot = NEXP;
        memcpy(pa + 100, &nslot, 4);
        uint32_t tp0 = 0;
        memcpy(pa + 104, &tp0, 4); memcpy(pa + 108, &tp0, 4);
        /* sum6 args: 5 u64 + 9 u32 + 2 i32 + pad + u64 = 96 B */
        uint8_t s6[96];
        memset(s6, 0, sizeof(s6));
        memcpy(s6 + 0, &da, 8); memcpy(s6 + 8, &ma, 8);
        memcpy(s6 + 16, &ma, 8); memcpy(s6 + 24, &oa, 8);
        memcpy(s6 + 32, &sa, 8);
        uint32_t sv[9];
        sv[0] = MID; sv[1] = OUT; sv[2] = DOWN_ROW; sv[3] = DOWN_EXP;
        sv[4] = NTOTAL; sv[5] = MID * 4; sv[6] = NEXP * MID * 4;
        sv[7] = 1; sv[8] = NEXP;
        memcpy(s6 + 40, sv, 36);
        memcpy(s6 + 76, &tp0, 4); memcpy(s6 + 80, &tp0, 4);
        uint64_t zero64 = 0;
        memcpy(s6 + 88, &zero64, 8);
        const uint32_t row_groups = (MID + 7u) / 8u;   /* 256 */
        const uint32_t down_groups = (OUT + 7u) / 8u;  /* 256 */

        const int N_ATTN = 51;
        double tp[64], ts6[64], tboth[64], tp3[64], tboth3[64];
        /* Prefill-geometry spans for the LS A/B (n_tok=64). */
        const uint32_t NT = 64;
        void *x64 = NULL, *mid64 = NULL, *out64 = NULL;
        void *sel64 = NULL, *wgt64 = NULL;
        if (!ds4_vk_span_alloc(&x64, (uint64_t)NT * IN * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&mid64, (uint64_t)NT * NEXP * MID * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&out64, (uint64_t)NT * OUT * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&sel64, (uint64_t)NT * NEXP * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&wgt64, (uint64_t)NT * NEXP * 4, false)) return 1;
        memset(x64, 1, (uint64_t)NT * IN * 4);
        memset(mid64, 1, (uint64_t)NT * NEXP * MID * 4);
        for (uint32_t t = 0; t < NT; t++)
            for (int i = 0; i < NEXP; i++) {
                ((int *)sel64)[t * NEXP + i] = i;
                ((float *)wgt64)[t * NEXP + i] = 0.5f;
            }
        const uint64_t xa64 = ds4_vk_addr_of(x64), ma64 = ds4_vk_addr_of(mid64);
        const uint64_t oa64 = ds4_vk_addr_of(out64), sa64 = ds4_vk_addr_of(sel64);
        const uint64_t wa64 = ds4_vk_addr_of(wgt64);
        uint8_t pa64[112], s6_64[96];
        memcpy(pa64, pa, sizeof(pa64));
        memcpy(s6_64, s6, sizeof(s6_64));
        memcpy(pa64 + 16, &xa64, 8); memcpy(pa64 + 24, &xa64, 8);
        memcpy(pa64 + 32, &ma64, 8); memcpy(pa64 + 40, &ma64, 8);
        memcpy(pa64 + 48, &ma64, 8);
        memcpy(pa64 + 56, &wa64, 8); memcpy(pa64 + 64, &sa64, 8);
        memcpy(s6_64 + 8, &ma64, 8); memcpy(s6_64 + 16, &ma64, 8);
        memcpy(s6_64 + 24, &oa64, 8); memcpy(s6_64 + 32, &sa64, 8);
        /* n_tokens in the sum6 PC: 1 (copied) -> NT. */
        memcpy(s6_64 + 40 + 7 * 4, &NT, 4);
        double tp64[64], tp3_64[64], ts6_64[64], tpls[64], ts6ls[64];
        double tbothls[64];
        for (int it = 0; it < N_ATTN; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(pp, pa, 112, row_groups, 1, NEXP)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            tp[it] = now_ms() - t0;
        }
        /* OT-3 A/B: same args, the bfe-halves+unroll variant. */
        for (int it = 0; it < N_ATTN; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(pp3, pa, 112, row_groups, 1, NEXP)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            tp3[it] = now_ms() - t0;
        }
        for (int it = 0; it < N_ATTN; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(sp6, s6, 96, down_groups, 1, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            ts6[it] = now_ms() - t0;
        }
        for (int it = 0; it < N_ATTN; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(pp, pa, 112, row_groups, 1, NEXP)) exit(1);
            if (!ds4_vk_dispatch(sp6, s6, 96, down_groups, 1, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            tboth[it] = now_ms() - t0;
        }
        /* OT-3 pair + scalar sum6 (the real combo for mode 4). */
        for (int it = 0; it < N_ATTN; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(pp3, pa, 112, row_groups, 1, NEXP)) exit(1);
            if (!ds4_vk_dispatch(sp6, s6, 96, down_groups, 1, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            tboth3[it] = now_ms() - t0;
        }
        /* OT-5.2 LDS A/B at PREFILL geometry (n_tok=64): scalar and LS
         * dispatch shapes as the wrapper uses them. */
        for (int it = 0; it < N_ATTN; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(pp, pa64, 112, row_groups, NT, NEXP)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            tp64[it] = now_ms() - t0;
        }
        for (int it = 0; it < N_ATTN; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(pp3, pa64, 112, row_groups, NT, NEXP)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            tp3_64[it] = now_ms() - t0;
        }
        for (int it = 0; it < N_ATTN; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(sp6, s6_64, 96, down_groups, NT, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            ts6_64[it] = now_ms() - t0;
        }
        for (int it = 0; it < N_ATTN; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(pp_ls, pa64, 112, MID / 256u, NT, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            tpls[it] = now_ms() - t0;
        }
        for (int it = 0; it < N_ATTN; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(sp6_ls, s6_64, 96, OUT / 256u, NT, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            ts6ls[it] = now_ms() - t0;
        }
        for (int it = 0; it < N_ATTN; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(pp_ls, pa64, 112, MID / 256u, NT, 1)) exit(1);
            if (!ds4_vk_dispatch(sp6_ls, s6_64, 96, OUT / 256u, NT, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            tbothls[it] = now_ms() - t0;
        }
        const double mp = median(tp, N_ATTN), ms = median(ts6, N_ATTN);
        const double mbo = median(tboth, N_ATTN);
        const double mp3 = median(tp3, N_ATTN), mbo3 = median(tboth3, N_ATTN);
        const double mp64 = median(tp64, N_ATTN);
        const double mp3_64 = median(tp3_64, N_ATTN);
        const double ms64 = median(ts6_64, N_ATTN);
        const double mpls = median(tpls, N_ATTN);
        const double ms6ls = median(ts6ls, N_ATTN);
        const double mbols = median(tbothls, N_ATTN);
        /* Prefill traffic: scalar re-reads x per (token, slot, row-block)
         * and mid per (token, row-block); LS stages x once per row-block
         * and the first 4 mid slots. The GB/s below uses the REAL traffic
         * (weights re-read per token + x/mid re-reads). */
        const double x_tok = (double)IN * 4.0, mid_tok = (double)NEXP * MID * 4.0;
        const double bw_pair_scalar = (double)NT * (6.0 * 2.0 * GATE_EXP +
                                                    256.0 * 6.0 * x_tok);
        const double bw_pair_ls = (double)NT * (6.0 * 2.0 * GATE_EXP +
                                                8.0 * x_tok);
        const double bw_s6_scalar = (double)NT * (6.0 * DOWN_EXP +
                                                  256.0 * 2.0 * 6.0 * MID * 4.0);
        const double bw_s6_ls = (double)NT * (6.0 * DOWN_EXP +
                                              8.0 * 6.0 * MID * 4.0);
        const double bytes_pair = (double)NEXP * 2.0 * GATE_EXP +
                                  (double)IN * 4.0;
        const double bytes_sum6 = (double)NEXP * DOWN_EXP +
                                  (double)NEXP * MID * 4.0;
        printf("moe pair 6x(4096x2048x2)      : %8.3f ms  (%.1f MB -> %.1f GB/s)\n",
               mp * 1000.0, bytes_pair / 1e6, bytes_pair / mp / 1e6);
        printf("moe pair OT-3 (bfe+unroll)    : %8.3f ms  (%.1f MB -> %.1f GB/s)  %+.1f%%\n",
               mp3 * 1000.0, bytes_pair / 1e6, bytes_pair / mp3 / 1e6,
               100.0 * (mp3 - mp) / mp);
        printf("moe sum6 6x(2048x2048)        : %8.3f ms  (%.1f MB -> %.1f GB/s)\n",
               ms * 1000.0, bytes_sum6 / 1e6, bytes_sum6 / ms / 1e6);
        printf("moe pair+sum6 total           : %8.3f ms  (%.1f MB -> %.1f GB/s)\n",
               mbo * 1000.0, (bytes_pair + bytes_sum6) / 1e6,
               (bytes_pair + bytes_sum6) / mbo / 1e6);
        printf("moe pair3+sum6 total          : %8.3f ms  (%.1f MB -> %.1f GB/s)  %+.1f%%\n",
               mbo3 * 1000.0, (bytes_pair + bytes_sum6) / 1e6,
               (bytes_pair + bytes_sum6) / mbo3 / 1e6,
               100.0 * (mbo3 - mbo) / mbo);
        printf("  prefill n_tok=64:\n");
        printf("moe pair scalar               : %8.3f ms  (%.1f MB -> %.1f GB/s)\n",
               mp64 * 1000.0, bw_pair_scalar / 1e6,
               bw_pair_scalar / mp64 / 1e6);
        printf("moe pair OT-3                 : %8.3f ms  (%.1f MB -> %.1f GB/s)  %+.1f%%\n",
               mp3_64 * 1000.0, bw_pair_scalar / 1e6,
               bw_pair_scalar / mp3_64 / 1e6,
               100.0 * (mp3_64 - mp64) / mp64);
        printf("moe pair LS (x in LDS)        : %8.3f ms  (%.1f MB -> %.1f GB/s)  %+.1f%%\n",
               mpls * 1000.0, bw_pair_ls / 1e6, bw_pair_ls / mpls / 1e6,
               100.0 * (mpls - mp64) / mp64);
        printf("moe sum6 scalar               : %8.3f ms  (%.1f MB -> %.1f GB/s)\n",
               ms64 * 1000.0, bw_s6_scalar / 1e6,
               bw_s6_scalar / ms64 / 1e6);
        printf("moe sum6 LS (mid in LDS)      : %8.3f ms  (%.1f MB -> %.1f GB/s)  %+.1f%%\n",
               ms6ls * 1000.0, bw_s6_ls / 1e6, bw_s6_ls / ms6ls / 1e6,
               100.0 * (ms6ls - ms64) / ms64);
        printf("moe pair+sum6 LS total        : %8.3f ms  (%.1f MB -> %.1f GB/s)  %+.1f%%\n",
               mbols * 1000.0, (bw_pair_ls + bw_s6_ls) / 1e6,
               (bw_pair_ls + bw_s6_ls) / mbols / 1e6,
               100.0 * (mbols - (mp64 + ms64)) / (mp64 + ms64));

        /* Token-tiled pair prototype (audit §8/§9): the tile kernel
         * consumes a tile of TILE_M expert-major entries that share one
         * expert, so each decoded weight element is reused across the
         * tile's tokens. The microbench builds entries/offsets/tile
         * descriptors directly (all tokens select experts 0..NEXP-1,
         * slot = expert). Checks bit-exactness against the dense OT-3
         * pair and times the tile dispatch. */
        {
            const uint32_t TILE_M = 2u;
            const uint32_t n_entries = NT * NEXP;
            const uint32_t n_tiles = NEXP * ((NT + TILE_M - 1u) / TILE_M);
            const uint64_t mid_bytes = (uint64_t)NT * NEXP * MID * 4u;
            void *entries = NULL, *offsets = NULL, *te = NULL, *te0 = NULL,
                 *tcnt = NULL, *gscratch = NULL, *mid_ref = NULL,
                 *mid_tile = NULL;
            if (!ds4_vk_span_alloc(&entries, (uint64_t)n_entries * 16u, false)) return 1;
            if (!ds4_vk_span_alloc(&offsets, (uint64_t)(NEXP + 1u) * 4u, false)) return 1;
            if (!ds4_vk_span_alloc(&te, (uint64_t)n_tiles * 4u, false)) return 1;
            if (!ds4_vk_span_alloc(&te0, (uint64_t)n_tiles * 4u, false)) return 1;
            if (!ds4_vk_span_alloc(&tcnt, 4u, false)) return 1;
            if (!ds4_vk_span_alloc(&gscratch, 2u * mid_bytes, false)) return 1;
            if (!ds4_vk_span_alloc(&mid_ref, mid_bytes, false)) return 1;
            if (!ds4_vk_span_alloc(&mid_tile, mid_bytes, false)) return 1;
            uint32_t *en = entries;
            uint32_t *off = offsets;
            for (uint32_t e = 0; e < NEXP; e++) {
                off[e] = e * NT;
                for (uint32_t t = 0; t < NT; t++) {
                    en[(e * NT + t) * 4u + 0u] = t;          /* token */
                    en[(e * NT + t) * 4u + 1u] = e;          /* slot */
                    en[(e * NT + t) * 4u + 2u] = e;          /* expo */
                    en[(e * NT + t) * 4u + 3u] = 0x3f000000u;/* 0.5f */
                }
            }
            off[NEXP] = n_entries;
            uint32_t tile = 0;
            for (uint32_t e = 0; e < NEXP; e++)
                for (uint32_t b = 0; b < NT; b += TILE_M) {
                    ((uint32_t *)te)[tile] = e;
                    ((uint32_t *)te0)[tile] = e * NT + b;
                    tile++;
                }
            *(uint32_t *)tcnt = tile;
            const uint64_t ena = ds4_vk_addr_of(entries);
            const uint64_t ofa = ds4_vk_addr_of(offsets);
            const uint64_t tea = ds4_vk_addr_of(te);
            const uint64_t te0a = ds4_vk_addr_of(te0);
            const uint64_t tca = ds4_vk_addr_of(tcnt);
            const uint64_t gsa = ds4_vk_addr_of(gscratch);
            const uint64_t gsb = gsa + mid_bytes;
            const uint64_t mra = ds4_vk_addr_of(mid_ref);
            const uint64_t mta = ds4_vk_addr_of(mid_tile);
            /* dense reference with clean gate/up/mid targets */
            uint8_t pa_ref[112];
            memcpy(pa_ref, pa64, sizeof(pa_ref));
            memcpy(pa_ref + 32, &gsa, 8);
            memcpy(pa_ref + 40, &gsb, 8);
            memcpy(pa_ref + 48, &mra, 8);
            /* tile kernel push constants (128 B) */
            uint8_t pt[128];
            memset(pt, 0, sizeof(pt));
            memcpy(pt + 0, &ga, 8); memcpy(pt + 8, &ua, 8);
            memcpy(pt + 16, &xa64, 8); memcpy(pt + 24, &xa64, 8);
            memcpy(pt + 32, &gsa, 8); memcpy(pt + 40, &gsb, 8);
            memcpy(pt + 48, &mta, 8);
            memcpy(pt + 56, &ena, 8); memcpy(pt + 64, &ofa, 8);
            memcpy(pt + 72, &tea, 8); memcpy(pt + 80, &te0a, 8);
            memcpy(pt + 88, &tca, 8);
            uint32_t tv[4] = { IN, MID, IN * 4u, GATE_ROW };
            memcpy(pt + 96, tv, 16);
            uint32_t nb02v = GATE_EXP;
            memcpy(pt + 112, &nb02v, 4);
            float clampv = 0.0f;
            memcpy(pt + 116, &clampv, 4);
            uint32_t nexv = NEXP, nowv = NEXP;
            memcpy(pt + 120, &nexv, 4); memcpy(pt + 124, &nowv, 4);
            VkPipeline ptile = ds4_vk_pipeline_get(
                    vk_moe_pair_swiglu_ot3_tile_spv,
                    vk_moe_pair_swiglu_ot3_tile_spv_len, NULL);
            if (!ptile) return 1;
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(pp3, pa_ref, 112, row_groups, NT, NEXP)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(ptile, pt, 128, MID / (8u * 2u), n_tiles, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            const float *ref = mid_ref, *got = mid_tile;
            uint64_t nbad = 0, first_bad = 0;
            for (uint64_t i = 0; i < mid_bytes / 4u; i++)
                if (ref[i] != got[i]) { if (!nbad) first_bad = i; nbad++; }
            printf("moe pair TILE_M=2 bit-exact vs OT-3 : %s (diff=%llu first=%llu)\n",
                   nbad ? "DIFF" : "OK", (unsigned long long)nbad,
                   (unsigned long long)first_bad);
            double t_tile[64];
            for (int it = 0; it < N_ATTN; it++) {
                double t0 = now_ms();
                if (!ds4_vk_begin_cb()) exit(1);
                if (!ds4_vk_dispatch(ptile, pt, 128, MID / (8u * 2u), n_tiles, 1)) exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                t_tile[it] = now_ms() - t0;
            }
            const double mtile = median(t_tile, N_ATTN);
            const double wtile = (double)n_entries * 2.0 * GATE_EXP /
                                 (double)TILE_M;
            printf("moe pair TILE_M=2 NR0=8 n_tok=64        : %8.3f ms  (%.1f MB w -> %.1f GB/s)  %+.1f%%\n",
                   mtile, wtile / 1e6, wtile / mtile / 1e6,
                   100.0 * (mtile - mp3_64) / mp3_64);

            /* LDS-staged variant: TILE_M=4, NR0=8, decoded signed int8
             * weights spilled to per-lane LDS slices (no barriers). */
            {
                const uint32_t LM = 4u;
                const uint32_t n_tiles4 = NEXP * ((NT + LM - 1u) / LM);
                void *te4 = NULL, *te04 = NULL, *tcnt4 = NULL, *mid_lds = NULL;
                if (!ds4_vk_span_alloc(&te4, (uint64_t)n_tiles4 * 4u, false)) return 1;
                if (!ds4_vk_span_alloc(&te04, (uint64_t)n_tiles4 * 4u, false)) return 1;
                if (!ds4_vk_span_alloc(&tcnt4, 4u, false)) return 1;
                if (!ds4_vk_span_alloc(&mid_lds, mid_bytes, false)) return 1;
                uint32_t tl = 0;
                for (uint32_t e = 0; e < NEXP; e++)
                    for (uint32_t b = 0; b < NT; b += LM) {
                        ((uint32_t *)te4)[tl] = e;
                        ((uint32_t *)te04)[tl] = e * NT + b;
                        tl++;
                    }
                *(uint32_t *)tcnt4 = tl;
                const uint64_t te4a = ds4_vk_addr_of(te4);
                const uint64_t te04a = ds4_vk_addr_of(te04);
                const uint64_t tcnt4a = ds4_vk_addr_of(tcnt4);
                const uint64_t mldsa = ds4_vk_addr_of(mid_lds);
                uint8_t pl[128];
                memcpy(pl, pt, sizeof(pl));
                memcpy(pl + 48, &mldsa, 8);
                memcpy(pl + 72, &te4a, 8); memcpy(pl + 80, &te04a, 8);
                memcpy(pl + 88, &tcnt4a, 8);
                VkPipeline plds = ds4_vk_pipeline_get(
                        vk_moe_pair_swiglu_ot3_tile_lds_spv,
                        vk_moe_pair_swiglu_ot3_tile_lds_spv_len, NULL);
                if (!plds) return 1;
                if (!ds4_vk_begin_cb()) exit(1);
                if (!ds4_vk_dispatch(plds, pl, 128, MID / (8u * 2u), n_tiles4, 1)) exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                const float *g2 = mid_lds;
                uint64_t nbad2 = 0, first_bad2 = 0;
                for (uint64_t i = 0; i < mid_bytes / 4u; i++)
                    if (ref[i] != g2[i]) { if (!nbad2) first_bad2 = i; nbad2++; }
                printf("moe pair LDS TILE_M=4 bit-exact vs OT-3 : %s (diff=%llu first=%llu)\n",
                       nbad2 ? "DIFF" : "OK", (unsigned long long)nbad2,
                       (unsigned long long)first_bad2);
                double t_lds[64];
                for (int it = 0; it < N_ATTN; it++) {
                    double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    if (!ds4_vk_dispatch(plds, pl, 128, MID / (8u * 2u), n_tiles4, 1)) exit(1);
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    t_lds[it] = now_ms() - t0;
                }
                const double mlds = median(t_lds, N_ATTN);
                const double wlds = (double)n_entries * 2.0 * GATE_EXP /
                                    (double)LM;
                printf("moe pair LDS TILE_M=4 NR0=8 n_tok=64  : %8.3f ms  (%.1f MB w -> %.1f GB/s)  %+.1f%%\n",
                       mlds, wlds / 1e6, wlds / mlds / 1e6,
                       100.0 * (mlds - mp3_64) / mp3_64);
                ds4_vk_span_release(te4); ds4_vk_span_release(te04);
                ds4_vk_span_release(tcnt4); ds4_vk_span_release(mid_lds);
            }

            /* Partial-tile correctness: 3 tokens x 6 experts with tiles of
             * 2 -> the last tile of each expert has m=1. The tile output
             * must match the dense OT-3 for all 18 entries. */
            {
                const uint32_t NT3 = 3u;
                const uint32_t n_e3 = NT3 * NEXP;
                const uint32_t n_t3 = NEXP * 2u;
                const uint64_t mid3_bytes = (uint64_t)NT3 * NEXP * MID * 4u;
                void *e3 = NULL, *o3 = NULL, *te3 = NULL, *te03 = NULL,
                     *tc3 = NULL, *m3r = NULL, *m3t = NULL;
                if (!ds4_vk_span_alloc(&e3, (uint64_t)n_e3 * 16u, false)) return 1;
                if (!ds4_vk_span_alloc(&o3, (uint64_t)(NEXP + 1u) * 4u, false)) return 1;
                if (!ds4_vk_span_alloc(&te3, (uint64_t)n_t3 * 4u, false)) return 1;
                if (!ds4_vk_span_alloc(&te03, (uint64_t)n_t3 * 4u, false)) return 1;
                if (!ds4_vk_span_alloc(&tc3, 4u, false)) return 1;
                if (!ds4_vk_span_alloc(&m3r, mid3_bytes, false)) return 1;
                if (!ds4_vk_span_alloc(&m3t, mid3_bytes, false)) return 1;
                for (uint32_t e = 0; e < NEXP; e++) {
                    ((uint32_t *)o3)[e] = e * NT3;
                    for (uint32_t t = 0; t < NT3; t++) {
                        uint32_t *en3 = e3;
                        en3[(e * NT3 + t) * 4u + 0u] = t;
                        en3[(e * NT3 + t) * 4u + 1u] = e;
                        en3[(e * NT3 + t) * 4u + 2u] = e;
                        en3[(e * NT3 + t) * 4u + 3u] = 0x3f000000u;
                    }
                    ((uint32_t *)te3)[e * 2u + 0u] = e;
                    ((uint32_t *)te03)[e * 2u + 0u] = e * NT3 + 0u;
                    ((uint32_t *)te3)[e * 2u + 1u] = e;
                    ((uint32_t *)te03)[e * 2u + 1u] = e * NT3 + 2u;
                }
                ((uint32_t *)o3)[NEXP] = n_e3;
                *(uint32_t *)tc3 = n_t3;
                const uint64_t e3a = ds4_vk_addr_of(e3), o3a = ds4_vk_addr_of(o3);
                const uint64_t te3a = ds4_vk_addr_of(te3), te03a = ds4_vk_addr_of(te03);
                const uint64_t tc3a = ds4_vk_addr_of(tc3);
                const uint64_t m3ra = ds4_vk_addr_of(m3r), m3ta = ds4_vk_addr_of(m3t);
                uint8_t pa3[112];
                memcpy(pa3, pa_ref, sizeof(pa3));
                memcpy(pa3 + 48, &m3ra, 8);
                uint8_t pt3[128];
                memcpy(pt3, pt, sizeof(pt3));
                memcpy(pt3 + 48, &m3ta, 8);
                memcpy(pt3 + 56, &e3a, 8); memcpy(pt3 + 64, &o3a, 8);
                memcpy(pt3 + 72, &te3a, 8); memcpy(pt3 + 80, &te03a, 8);
                memcpy(pt3 + 88, &tc3a, 8);
                if (!ds4_vk_begin_cb()) exit(1);
                if (!ds4_vk_dispatch(pp3, pa3, 112, row_groups, NT3, NEXP)) exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                if (!ds4_vk_begin_cb()) exit(1);
                if (!ds4_vk_dispatch(ptile, pt3, 128, MID / (8u * 2u), n_t3, 1)) exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                const float *r3 = m3r, *g3 = m3t;
                uint64_t nbad3 = 0, first_bad3 = 0;
                for (uint64_t i = 0; i < mid3_bytes / 4u; i++)
                    if (r3[i] != g3[i]) { if (!nbad3) first_bad3 = i; nbad3++; }
                printf("moe pair TILE partial (m=1) bit-exact : %s (diff=%llu first=%llu)\n",
                       nbad3 ? "DIFF" : "OK", (unsigned long long)nbad3,
                       (unsigned long long)first_bad3);
                ds4_vk_span_release(e3); ds4_vk_span_release(o3);
                ds4_vk_span_release(te3); ds4_vk_span_release(te03);
                ds4_vk_span_release(tc3); ds4_vk_span_release(m3r);
                ds4_vk_span_release(m3t);
            }

            ds4_vk_span_release(entries); ds4_vk_span_release(offsets);
            ds4_vk_span_release(te); ds4_vk_span_release(te0);
            ds4_vk_span_release(tcnt); ds4_vk_span_release(gscratch);
            ds4_vk_span_release(mid_ref); ds4_vk_span_release(mid_tile);
        }

        ds4_vk_span_release(x64); ds4_vk_span_release(mid64);
        ds4_vk_span_release(out64); ds4_vk_span_release(sel64);
        ds4_vk_span_release(wgt64);
        ds4_vk_span_release(gate); ds4_vk_span_release(up);
        ds4_vk_span_release(down); ds4_vk_span_release(x);
        ds4_vk_span_release(mid); ds4_vk_span_release(sel);
        ds4_vk_span_release(wgt); ds4_vk_span_release(out);
    }

    /* M9: OT-5.1 prefill attention A/B: baseline (1 wave32 per (q,head))
     * vs tiled (16 queries x 1 head per workgroup) with real chunk
     * geometry (64 queries, 64 heads, 128 raw + 384 comp keys, ratio 4,
     * hd 512). The baseline re-reads K/V per (q,head); the tiled kernel
     * loads K/V once per warp and relies on L2 across the tile's warps. */
    {
        const uint32_t NQ = 64, NH = 64, HD = 512;
        const uint32_t NKV = 128, NC = 384;
        void *q = NULL, *raw = NULL, *comp = NULL, *sink = NULL, *dst = NULL;
        const uint64_t qb = (uint64_t)NQ * NH * HD * 4;
        const uint64_t rb = (uint64_t)NKV * HD * 4;
        const uint64_t cb = (uint64_t)NC * HD * 2;
        const uint64_t db = (uint64_t)NQ * NH * HD * 4;
        if (!ds4_vk_span_alloc(&q, qb, false)) return 1;
        if (!ds4_vk_span_alloc(&raw, rb, false)) return 1;
        if (!ds4_vk_span_alloc(&comp, cb, false)) return 1;
        if (!ds4_vk_span_alloc(&sink, (uint64_t)NH * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&dst, db, false)) return 1;
        memset(q, 0, qb); memset(raw, 0, rb); memset(comp, 0, cb);
        memset(dst, 0, db);
        ((float *)sink)[0] = 1.0f;
        const uint64_t qa = ds4_vk_addr_of(q), ra = ds4_vk_addr_of(raw);
        const uint64_t ca = ds4_vk_addr_of(comp), sa = ds4_vk_addr_of(sink);
        const uint64_t da = ds4_vk_addr_of(dst);
        VkPipeline p0 = ds4_vk_pipeline_get(vk_attn_prefill_spv,
                                            vk_attn_prefill_spv_len, NULL);
        VkPipeline p1 = ds4_vk_pipeline_get(vk_attn_prefill_tiled_spv,
                                            vk_attn_prefill_tiled_spv_len,
                                            NULL);
        if (!p0 || !p1) return 1;
        uint8_t pa[128];
        memset(pa, 0, sizeof(pa));
        memcpy(pa + 0, &qa, 8); memcpy(pa + 8, &ra, 8);
        memcpy(pa + 16, &ca, 8); memcpy(pa + 24, &ca, 8);
        memcpy(pa + 32, &sa, 8); memcpy(pa + 40, &sa, 8);
        memcpy(pa + 48, &da, 8);
        uint32_t av[12];
        av[0] = NQ; av[1] = 512; av[2] = 384; av[3] = NKV; av[4] = NC;
        av[5] = 0; av[6] = 4; av[7] = 2u | 8u;   /* HAS_COMP | COMP_F16 */
        av[8] = NH; av[9] = HD; av[10] = NKV; av[11] = 0;
        memcpy(pa + 56, av, 48);
        float scale = 1.0f / sqrtf((float)HD);
        memcpy(pa + 104, &scale, 4);
        const int N = 21;
        double t0v[64], t1v[64];
        for (int it = 0; it < N; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(p0, pa, 108, NQ, NH, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            t0v[it] = now_ms() - t0;
        }
        for (int it = 0; it < N; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(p1, pa, 108, (NQ + 15u) / 16u, NH, 1))
                exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            t1v[it] = now_ms() - t0;
        }
        const double m0 = median(t0v, N), m1 = median(t1v, N);
        const double gb = (double)NQ * NH * (NKV + NC) * 2.0 * 1024.0;
        printf("attn prefill 64q x 64h x 512k    : %8.3f ms  (%.1f GB -> %.1f GB/s)\n",
               m0, gb / 1e9, gb / m0 / 1e6);
        printf("attn prefill TILED 16q/wg       : %8.3f ms  (%.1f GB eff -> %.1f GB/s)  %+.1f%%\n",
               m1, gb / 1e9 / 16.0, gb / 16.0 / m1 / 1e6,
               100.0 * (m1 - m0) / m0);
        ds4_vk_span_release(q); ds4_vk_span_release(raw);
        ds4_vk_span_release(comp); ds4_vk_span_release(sink);
        ds4_vk_span_release(dst);
    }

    /* M9b: indexed-attention comp consumption at long context (512
     * selected per query): dense ratio visibility (all C dotted) vs dense
     * -inf/0 mask (mask pre-check skips unselected) vs direct ascending
     * selected ids (campaign 4). Isolates the shader work from the
     * model's run-to-run noise; both C=1024 (F4096) and C=2048 (long). */
    for (int ci = 0; ci < 2; ci++) {
        const uint32_t NQ = 64, NH = 64, HD = 512, NKV = 128;
        const uint32_t NC = ci == 0 ? 1024u : 2048u;
        const uint32_t TOPK = 512;
        const uint32_t POS0 = 8192;
        const uint32_t FKPOS = POS0 - NKV + 1u;
        const uint64_t qb = (uint64_t)NQ * NH * HD * 4;
        const uint64_t rb = (uint64_t)NKV * HD * 4;
        const uint64_t cb = (uint64_t)NC * HD * 2;
        const uint64_t mb = (uint64_t)NQ * NC * 4;
        const uint64_t tb = (uint64_t)NQ * TOPK * 4;
        const uint64_t db = (uint64_t)NQ * NH * HD * 4;
        void *q = NULL, *raw = NULL, *comp = NULL, *sink = NULL;
        void *mask = NULL, *topk = NULL, *dst = NULL;
        if (!ds4_vk_span_alloc(&q, qb, false)) return 1;
        if (!ds4_vk_span_alloc(&raw, rb, false)) return 1;
        if (!ds4_vk_span_alloc(&comp, cb, false)) return 1;
        if (!ds4_vk_span_alloc(&sink, (uint64_t)NH * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&mask, mb, false)) return 1;
        if (!ds4_vk_span_alloc(&topk, tb, false)) return 1;
        if (!ds4_vk_span_alloc(&dst, db, false)) return 1;
        memset(q, 0, qb); memset(raw, 0, rb); memset(comp, 0, cb);
        memset(dst, 0, db);
        ((float *)sink)[0] = 1.0f;
        for (uint32_t t = 0; t < NQ; t++) {
            for (uint32_t c = 0; c < NC; c++)
                ((float *)mask)[(uint64_t)t * NC + c] = -1.0e30f;
            for (uint32_t j = 0; j < TOPK; j++) {
                const uint32_t id = j * (NC / TOPK);
                ((float *)mask)[(uint64_t)t * NC + id] = 0.0f;
                ((int32_t *)topk)[(uint64_t)t * TOPK + j] = (int32_t)id;
            }
        }
        const uint64_t qa = ds4_vk_addr_of(q), ra = ds4_vk_addr_of(raw);
        const uint64_t ca = ds4_vk_addr_of(comp), sa = ds4_vk_addr_of(sink);
        const uint64_t mka = ds4_vk_addr_of(mask), tka = ds4_vk_addr_of(topk);
        const uint64_t da = ds4_vk_addr_of(dst);
        VkPipeline p0 = ds4_vk_pipeline_get(vk_attn_prefill_spv,
                                            vk_attn_prefill_spv_len, NULL);
        if (!p0) return 1;
        uint8_t pa[108];
        memset(pa, 0, sizeof(pa));
        memcpy(pa + 0, &qa, 8); memcpy(pa + 8, &ra, 8);
        memcpy(pa + 16, &ca, 8); memcpy(pa + 24, &ca, 8);
        memcpy(pa + 32, &mka, 8); memcpy(pa + 40, &sa, 8);
        memcpy(pa + 48, &da, 8);
        uint32_t av[12];
        av[0] = NQ; av[1] = POS0; av[2] = FKPOS; av[3] = NKV;
        av[4] = NC; av[5] = 0; av[6] = 4; av[7] = 2u | 8u;
        av[8] = NH; av[9] = HD; av[10] = NKV; av[11] = 0;
        memcpy(pa + 56, av, 48);
        const float scale = 1.0f / sqrtf((float)HD);
        memcpy(pa + 104, &scale, 4);
        const int N = 7;
        double tv[3][64];
        const uint32_t flags[3] = { 2u | 8u, 2u | 8u | 4u, 2u | 8u | 16u };
        const char *names[3] = { "ratio-visibility", "dense-mask",
                                 "direct-topk" };
        for (int mode = 0; mode < 3; mode++) {
            uint32_t ratio_or_topk = (mode == 2) ? TOPK : 4u;
            uint64_t cm = (mode == 1) ? mka : (mode == 2 ? tka : 0);
            memcpy(pa + 32, &cm, 8);
            memcpy(pa + 80, &ratio_or_topk, 4);
            memcpy(pa + 84, &flags[mode], 4);
            for (int it = 0; it < N; it++) {
                double t0 = now_ms();
                if (!ds4_vk_begin_cb()) exit(1);
                if (!ds4_vk_dispatch(p0, pa, 108, NQ, NH, 1)) exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                tv[mode][it] = now_ms() - t0;
            }
        }
        const double m0 = median(tv[0], N);
        const double m1 = median(tv[1], N);
        const double m2 = median(tv[2], N);
        printf("attn indexed C=%u (64q x 64h)   : ratio=%.3f mask=%.3f "
               "direct=%.3f ms  (mask %+.1f%%, direct %+.1f%% vs ratio)\n",
               NC, m0, m1, m2, 100.0 * (m1 - m0) / m0, 100.0 * (m2 - m0) / m0);
        ds4_vk_span_release(q); ds4_vk_span_release(raw);
        ds4_vk_span_release(comp); ds4_vk_span_release(sink);
        ds4_vk_span_release(mask); ds4_vk_span_release(topk);
        ds4_vk_span_release(dst);
    }

    /* M10: OT-5.3 multi-token Q8_0 matvec A/B with the real prefill
     * geometry (1024 tokens): baseline grid (row, token) re-reads every
     * weight row per token; the tiled variant (1 wave per (row, 32-token
     * tile)) reads each row once and reuses it for 32 tokens. Shapes:
     * q_b (1024x32768) and shared gate (4096x2048). N small (the
     * baseline moves GBs per iteration). */
    {
        const uint32_t NTOK = 1024;
        const struct { uint32_t ne00, ne01; const char *name; } shapes[2] = {
            { 1024, 32768, "q_b 1024x32768" },
            { 4096, 2048, "shared 4096x2048" },
        };
        VkPipeline p0 = ds4_vk_pipeline_get(vk_matvec_q8_0_spv,
                                            vk_matvec_q8_0_spv_len, NULL);
        VkPipeline p1 = ds4_vk_pipeline_get(vk_matvec_q8_0_tiled_spv,
                                            vk_matvec_q8_0_tiled_spv_len,
                                            NULL);
        if (!p0 || !p1) return 1;
        const int N = 11;
        for (int s = 0; s < 2; s++) {
            const uint32_t ne00 = shapes[s].ne00, ne01 = shapes[s].ne01;
            const uint32_t rowb = (ne00 / 32u) * 34u;
            const uint64_t wb = (uint64_t)ne01 * rowb;
            const uint64_t xb = (uint64_t)NTOK * ne00 * 4;
            const uint64_t db = (uint64_t)NTOK * ne01 * 4;
            void *w = NULL, *x = NULL, *dst = NULL;
            if (!ds4_vk_span_alloc(&w, wb, false)) return 1;
            if (!ds4_vk_span_alloc(&x, xb, false)) return 1;
            if (!ds4_vk_span_alloc(&dst, db, false)) return 1;
            memset(w, 1, wb); memset(x, 0, xb); memset(dst, 0, db);
            const uint64_t wa = ds4_vk_addr_of(w), xa = ds4_vk_addr_of(x);
            const uint64_t da = ds4_vk_addr_of(dst);
            uint8_t pa[48];
            memcpy(pa + 0, &wa, 8); memcpy(pa + 8, &wa, 8);
            memcpy(pa + 16, &xa, 8); memcpy(pa + 24, &da, 8);
            uint32_t av[4] = { ne00, ne01, NTOK, 0 };
            memcpy(pa + 32, av, 16);
            double t0v[64], t1v[64];
            for (int it = 0; it < N; it++) {
                double t0 = now_ms();
                if (!ds4_vk_begin_cb()) exit(1);
                if (!ds4_vk_dispatch(p0, pa, 48, ne01, NTOK, 1)) exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                t0v[it] = now_ms() - t0;
            }
            for (int it = 0; it < N; it++) {
                double t0 = now_ms();
                if (!ds4_vk_begin_cb()) exit(1);
                if (!ds4_vk_dispatch(p1, pa, 48, ne01 / 2u, NTOK / 32u, 1))
                    exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                t1v[it] = now_ms() - t0;
            }
            const double m0 = median(t0v, N), m1 = median(t1v, N);
            const double wgb = (double)wb * NTOK / 1e9;
            printf("q8 matvec %-16s 1024tok : %8.2f ms (%.1f GB w -> %.0f GB/s)\n",
                   shapes[s].name, m0, wgb, wgb / m0 * 1000.0);
            printf("q8 matvec %-16s TILED   : %8.2f ms (w/32 + x)  %+.1f%%\n",
                   shapes[s].name, m1, 100.0 * (m1 - m0) / m0);
            ds4_vk_span_release(w); ds4_vk_span_release(x);
            ds4_vk_span_release(dst);
        }
    }

    mb_m12:;
    /* M12: Q8_0 token-tiled GEMM geometry sweep on the real DeepSeek
     * prefill shapes at M=1024. Every (rr,tr) is bit-exact (same per-lane
     * mapping, 8-term sumq order and subgroupAdd tree); the production
     * selector's contraction 5x12 / expansion 3x16 was tuned on the HC
     * shapes, so this measures what the actual attention/shared shapes
     * prefer. */
    {
        const uint32_t NTOK = getenv("DS4_MB_M12_TOK")
            ? (uint32_t)atoi(getenv("DS4_MB_M12_TOK")) : 1024u;
        const struct { uint32_t in, out; const char *name; } shapes[] = {
            { 4096, 1024,  "q_a 4096->1024" },
            { 4096, 512,   "kv 4096->512" },
            { 1024, 32768, "q_b 1024->32768" },
            { 8192, 4096,  "out_b 8192->4096" },
            { 4096, 2048,  "shared 4096->2048" },
            { 2048, 4096,  "shared_dn 2048->4096" },
        };
        const struct { uint32_t rr, tr; } geoms[] = {
            { 2, 32 }, { 3, 16 }, { 4, 16 }, { 5, 12 }, { 4, 12 },
            { 6, 8 }, { 8, 8 }, { 3, 24 }, { 5, 8 }, { 6, 12 },
            { 8, 4 }, { 4, 8 }, { 2, 24 }, { 10, 6 },
            { 6, 16 }, { 8, 16 },
            /* Rank 13: peso-estacionário extremo (TR grande, RR pequeno). */
            { 1, 32 }, { 1, 64 }, { 2, 64 }, { 1, 128 }, { 2, 48 },
            { 3, 32 }, { 2, 16 }, { 4, 32 },
        };
        const int N = 7;
        for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
            const uint32_t in = shapes[s].in, out = shapes[s].out;
            const uint64_t rowb = (uint64_t)(in / 32u) * 34u;
            const uint64_t wb = (uint64_t)out * rowb;
            const uint64_t xb = (uint64_t)NTOK * in * 4u;
            const uint64_t db = (uint64_t)NTOK * out * 4u;
            void *w = NULL, *x = NULL, *dst = NULL;
            if (!ds4_vk_span_alloc(&w, wb, false)) return 1;
            if (!ds4_vk_span_alloc(&x, xb, false)) return 1;
            if (!ds4_vk_span_alloc(&dst, db, false)) return 1;
            memset(w, 1, wb); memset(x, 0, xb); memset(dst, 0, db);
            uint8_t pa[56];
            const uint64_t wa = ds4_vk_addr_of(w);
            const uint64_t xa = ds4_vk_addr_of(x);
            const uint64_t da = ds4_vk_addr_of(dst);
            memcpy(pa + 0, &wa, 8); memcpy(pa + 8, &wa, 8);
            memcpy(pa + 16, &xa, 8); memcpy(pa + 24, &da, 8);
            uint32_t av[6] = { in, out, NTOK, 0, 0, 0 };
            memcpy(pa + 32, av, 24);
            printf("q8 toktile %-18s:", shapes[s].name);
            double best = 1e30;
            uint32_t brr = 0, btr = 0;
            for (size_t g = 0; g < sizeof(geoms) / sizeof(geoms[0]); g++) {
                const uint32_t rr = geoms[g].rr, tr = geoms[g].tr;
                uint32_t data[2] = { tr, rr };
                VkSpecializationMapEntry me[2] = {
                    { .constantID = 0, .offset = 0, .size = 4 },
                    { .constantID = 1, .offset = 4, .size = 4 },
                };
                VkSpecializationInfo spec = { .mapEntryCount = 2,
                                              .pMapEntries = me,
                                              .dataSize = sizeof(data),
                                              .pData = data };
                VkPipeline p = ds4_vk_pipeline_get(
                    vk_matvec_q8_0_toktile_spv,
                    vk_matvec_q8_0_toktile_spv_len, &spec);
                if (!p) return 1;
                const uint32_t gx = (out + rr - 1u) / rr;
                const uint32_t gy = (NTOK + tr - 1u) / tr;
                printf(" [%ux%u", rr, tr);
                double tv[32];
                for (int it = 0; it < N; it++) {
                    double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    if (!ds4_vk_dispatch(p, pa, 56, gx, gy, 1)) exit(1);
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    tv[it] = now_ms() - t0;
                }
                const double m = median(tv, N);
                printf("=%.2f]", m);
                if (m < best) { best = m; brr = rr; btr = tr; }
            }
            printf("  BEST %ux%u=%.2f ms\n", brr, btr, best);
            ds4_vk_span_release(w); ds4_vk_span_release(x);
            ds4_vk_span_release(dst);
        }
    }

    /* M13: attention output_a real shape (8 groups x [4096->1024],
     * NTOK=1024). The production fused groups_tiled kernel (2 rows x 32
     * tokens per wave) vs the best toktile geometry measured above
     * (3x16 = ~6.9 ms for one group -> ~55 ms for eight). Decides whether
     * output_a is worth replacing with 8 toktile dispatches (needs an
     * x/dst token-stride extension) or retiling. */
    {
        const uint32_t GD = 4096, RANK = 1024, NG = 8, NTOK = 1024;
        const uint64_t rowb = (uint64_t)(GD / 32u) * 34u;
        const uint64_t wgroup = (uint64_t)RANK * rowb;
        const uint64_t wb = (uint64_t)NG * wgroup;
        const uint64_t xb = (uint64_t)NTOK * NG * GD * 4u;
        const uint64_t db = (uint64_t)NTOK * NG * RANK * 4u;
        void *w = NULL, *x = NULL, *dst = NULL;
        if (!ds4_vk_span_alloc(&w, wb, false)) return 1;
        if (!ds4_vk_span_alloc(&x, xb, false)) return 1;
        if (!ds4_vk_span_alloc(&dst, db, false)) return 1;
        memset(w, 1, wb); memset(x, 0, xb); memset(dst, 0, db);
        const uint64_t wa = ds4_vk_addr_of(w);
        const uint64_t xa = ds4_vk_addr_of(x);
        const uint64_t da = ds4_vk_addr_of(dst);
        VkPipeline pg = ds4_vk_pipeline_get(vk_matvec_q8_0_groups_tiled_spv,
                                            vk_matvec_q8_0_groups_tiled_spv_len,
                                            NULL);
        if (!pg) return 1;
        uint8_t pga[52];
        memset(pga, 0, sizeof(pga));
        memcpy(pga + 0, &wa, 8); memcpy(pga + 8, &xa, 8);
        memcpy(pga + 16, &da, 8);
        uint32_t gv[7] = { GD, RANK, NTOK, NG,
                           (uint32_t)((uint64_t)RANK * (GD / 32u)),
                           GD, RANK };
        memcpy(pga + 24, gv, 28);
        const int N = 7;
        double tg[32];
        for (int it = 0; it < N; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(pg, pga, 52, RANK / 2u,
                                 (NTOK + 31u) / 32u, NG)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            tg[it] = now_ms() - t0;
        }
        const double mg = median(tg, N);
        printf("q8 out_a groups 8x[4096->1024] n_tok=1024 : %8.3f ms"
               " (toktile 3x16 x8 ~= 55 ms)\n", mg);
        ds4_vk_span_release(w); ds4_vk_span_release(x);
        ds4_vk_span_release(dst);
    }

    /* M31 (AUDIT-2026-10-07 §8 campanha 1): Q4_K DECODE M=1 — the simple
     * but correct F32 pair/sum6 vs the canonical Q8_K packed/DP4 M=1 path
     * (vk_moe_pair_swiglu_q4k_q8k_m1 + vk_moe_sum6_q4k_q8k_m1).  Real
     * geometry: 6 experts, IN=4096 -> MID=2048 -> OUT=4096, route weight
     * baked into mid.  Oracle: mb_q4_k_q8_k (port of the CPU canonical
     * ds4_vec_dot_q4_K_q8_K) with x/mid quantized by mb_quantize_q8k.
     * Also reports the M29 pure-read ceiling for the same weight pattern.
     * DS4_MB_M31_ONLY=1. */
    if (getenv("DS4_MB_M31_ONLY")) {
        const uint32_t IN = 4096, MID = 2048, OUT = 4096, NEXP = 6;
        const uint32_t NB_IN = IN / 256u, NB_MID = MID / 256u;
        const uint32_t GATE_ROW = 144u * NB_IN;
        const uint32_t GATE_EXP = MID * GATE_ROW;
        const uint32_t DOWN_ROW = 144u * NB_MID;
        const uint32_t DOWN_EXP = OUT * DOWN_ROW;
        void *gate = NULL, *up = NULL, *down = NULL;
        void *x = NULL, *xq = NULL;
        void *mid = NULL, *midq = NULL;
        void *gout = NULL, *uout = NULL, *out = NULL;
        void *sel = NULL, *wgt = NULL, *rd = NULL;
        if (!ds4_vk_span_alloc(&gate, (uint64_t)NEXP * GATE_EXP, false)) return 1;
        if (!ds4_vk_span_alloc(&up, (uint64_t)NEXP * GATE_EXP, false)) return 1;
        if (!ds4_vk_span_alloc(&down, (uint64_t)NEXP * DOWN_EXP, false)) return 1;
        if (!ds4_vk_span_alloc(&x, (uint64_t)IN * 4u, false)) return 1;
        if (!ds4_vk_span_alloc(&xq, (uint64_t)NB_IN * 292u, false)) return 1;
        if (!ds4_vk_span_alloc(&mid, (uint64_t)NEXP * MID * 4u, false)) return 1;
        if (!ds4_vk_span_alloc(&midq, (uint64_t)NEXP * NB_MID * 292u, false)) return 1;
        if (!ds4_vk_span_alloc(&gout, (uint64_t)NEXP * MID * 4u, false)) return 1;
        if (!ds4_vk_span_alloc(&uout, (uint64_t)NEXP * MID * 4u, false)) return 1;
        if (!ds4_vk_span_alloc(&out, (uint64_t)OUT * 4u, false)) return 1;
        if (!ds4_vk_span_alloc(&sel, (uint64_t)NEXP * 4u, false)) return 1;
        if (!ds4_vk_span_alloc(&wgt, (uint64_t)NEXP * 4u, false)) return 1;
        if (!ds4_vk_span_alloc(&rd, (uint64_t)NEXP * 1024u * 4u, false)) return 1;

        uint8_t *g8 = gate, *u8 = up, *d8 = down;
        for (uint32_t e = 0; e < NEXP; e++) {
            for (uint32_t r = 0; r < MID; r++) {
                uint8_t *gr = g8 + (uint64_t)e * GATE_EXP +
                              (uint64_t)r * GATE_ROW;
                uint8_t *ur = u8 + (uint64_t)e * GATE_EXP +
                              (uint64_t)r * GATE_ROW;
                for (uint32_t b = 0; b < NB_IN; b++) {
                    mb_fill_q4_k_block(gr + (uint64_t)b * 144u,
                                       e * 131u + r * 7u + b);
                    mb_fill_q4_k_block(ur + (uint64_t)b * 144u,
                                       e * 197u + r * 11u + b + 7u);
                }
            }
            for (uint32_t r = 0; r < OUT; r++) {
                uint8_t *dr = d8 + (uint64_t)e * DOWN_EXP +
                              (uint64_t)r * DOWN_ROW;
                for (uint32_t b = 0; b < NB_MID; b++)
                    mb_fill_q4_k_block(dr + (uint64_t)b * 144u,
                                       e * 313u + r * 17u + b + 3u);
            }
        }
        mb_fill_rand_f32(x, IN, 1.0f, 42);
        for (uint32_t e = 0; e < NEXP; e++) {
            ((int32_t *)sel)[e] = (int32_t)e;
            ((float *)wgt)[e] = 0.3f - 0.03f * (float)e;
        }

        /* CPU canonical references */
        mb_q8k *xq_cpu = malloc((uint64_t)NB_IN * sizeof(mb_q8k));
        mb_q8k *midq_cpu = malloc((uint64_t)NEXP * NB_MID * sizeof(mb_q8k));
        float *gate_ref = malloc((uint64_t)NEXP * MID * 4u);
        float *up_ref = malloc((uint64_t)NEXP * MID * 4u);
        float *mid_ref = malloc((uint64_t)NEXP * MID * 4u);
        double *out_ref = malloc((uint64_t)OUT * sizeof(double));
        if (!xq_cpu || !midq_cpu || !gate_ref || !up_ref || !mid_ref ||
            !out_ref) return 1;
        mb_quantize_q8k((const float *)x, xq_cpu, IN);
        for (uint32_t e = 0; e < NEXP; e++) {
            for (uint32_t r = 0; r < MID; r++) {
                gate_ref[(uint64_t)e * MID + r] = mb_q4_k_q8_k(
                    g8 + (uint64_t)e * GATE_EXP + (uint64_t)r * GATE_ROW,
                    xq_cpu, IN);
                up_ref[(uint64_t)e * MID + r] = mb_q4_k_q8_k(
                    u8 + (uint64_t)e * GATE_EXP + (uint64_t)r * GATE_ROW,
                    xq_cpu, IN);
            }
        }
        for (uint64_t i = 0; i < (uint64_t)NEXP * MID; i++)
            mid_ref[i] = mb_silu(gate_ref[i]) * up_ref[i] *
                         ((float *)wgt)[i / MID];
        for (uint32_t e = 0; e < NEXP; e++)
            mb_quantize_q8k(mid_ref + (uint64_t)e * MID,
                            midq_cpu + (uint64_t)e * NB_MID, MID);
        for (uint32_t r = 0; r < OUT; r++) {
            double acc = 0.0;
            for (uint32_t e = 0; e < NEXP; e++)
                acc += mb_q4_k_q8_k(
                    d8 + (uint64_t)e * DOWN_EXP + (uint64_t)r * DOWN_ROW,
                    midq_cpu + (uint64_t)e * NB_MID, MID);
            out_ref[r] = acc;
        }

        const uint64_t ga = ds4_vk_addr_of(gate), ua = ds4_vk_addr_of(up);
        const uint64_t da = ds4_vk_addr_of(down), xa = ds4_vk_addr_of(x);
        const uint64_t xqa = ds4_vk_addr_of(xq);
        const uint64_t mra = ds4_vk_addr_of(mid), mqa = ds4_vk_addr_of(midq);
        const uint64_t goa = ds4_vk_addr_of(gout), uoa = ds4_vk_addr_of(uout);
        const uint64_t oa = ds4_vk_addr_of(out);
        const uint64_t sa = ds4_vk_addr_of(sel), wa = ds4_vk_addr_of(wgt);
        const uint64_t rda = ds4_vk_addr_of(rd);

        typedef struct {
            uint64_t gate_base, up_base, x;
            uint64_t dst_gate, dst_up, dst_mid;
            uint64_t weights, selected;
            uint32_t ne00, ne0, ne00_tok, nb01, nb02, ne02;
            float clamp;
            uint32_t n_expert;
            int32_t tp_base, tp_count;
        } m31_pair_args; /* 104 B */
        typedef struct {
            uint64_t down_base, mid, dst, selected;
            uint32_t ne00, ne0, nb01, nb02, ne02;
            uint32_t mid_row_bytes, mid_token_bytes;
            uint32_t n_tokens, n_expert;
            int32_t tp_base, tp_count;
            uint32_t pad;
            uint64_t addend;
        } m31_sum_args; /* 88 B */
        m31_pair_args p31 = {
            .gate_base = ga, .up_base = ua, .x = xa,
            .dst_gate = goa, .dst_up = uoa, .dst_mid = mra,
            .weights = wa, .selected = sa,
            .ne00 = IN, .ne0 = MID, .ne00_tok = IN * 4u,
            .nb01 = GATE_ROW, .nb02 = GATE_EXP, .ne02 = NEXP,
            .clamp = 0.0f, .n_expert = NEXP,
            .tp_base = 0, .tp_count = 0 };
        m31_pair_args p31q = p31;
        p31q.x = xqa;
        p31q.ne00_tok = 0u;
        m31_sum_args s31 = {
            .down_base = da, .mid = mra, .dst = oa, .selected = sa,
            .ne00 = MID, .ne0 = OUT,
            .nb01 = DOWN_ROW, .nb02 = DOWN_EXP, .ne02 = NEXP,
            .mid_row_bytes = MID * 4u,
            .mid_token_bytes = NEXP * MID * 4u,
            .n_tokens = 1u, .n_expert = NEXP,
            .tp_base = 0, .tp_count = 0, .pad = 0u, .addend = 0ul };
        m31_sum_args s31q = s31;
        s31q.mid = mqa;
        s31q.mid_row_bytes = NB_MID * 292u;
        s31q.mid_token_bytes = NEXP * NB_MID * 292u;
        uint8_t qp31[24];
        memcpy(qp31 + 0, &xa, 8); memcpy(qp31 + 8, &xqa, 8);
        uint32_t qv31[2] = { IN, 1u };
        memcpy(qp31 + 16, qv31, 8);
        uint8_t qp31m[24];
        memcpy(qp31m + 0, &mra, 8); memcpy(qp31m + 8, &mqa, 8);
        uint32_t qv31m[2] = { MID, NEXP };
        memcpy(qp31m + 16, qv31m, 8);

        VkPipeline pqt = ds4_vk_pipeline_get(vk_q8_k_quantize_exact_spv,
                                             vk_q8_k_quantize_exact_spv_len,
                                             NULL);
        VkPipeline pp31f = ds4_vk_pipeline_get(vk_moe_pair_swiglu_q4k_spv,
                                               vk_moe_pair_swiglu_q4k_spv_len,
                                               NULL);
        VkPipeline pp31q = ds4_vk_pipeline_get(
            vk_moe_pair_swiglu_q4k_q8k_m1_spv,
            vk_moe_pair_swiglu_q4k_q8k_m1_spv_len, NULL);
        VkPipeline ps31f = ds4_vk_pipeline_get(vk_moe_sum6_q4k_spv,
                                               vk_moe_sum6_q4k_spv_len,
                                               NULL);
        VkPipeline ps31q = ds4_vk_pipeline_get(
            vk_moe_sum6_q4k_q8k_m1_spv,
            vk_moe_sum6_q4k_q8k_m1_spv_len, NULL);
        VkPipeline pr31 = ds4_vk_pipeline_get(vk_mb_moe_read_spv,
                                              vk_mb_moe_read_spv_len, NULL);
        if (!pqt || !pp31f || !pp31q || !ps31f || !ps31q || !pr31) return 1;

        /* correctness: xq bit-exact, then pair/sum6 vs the Q8_K oracle */
        if (!ds4_vk_begin_cb()) exit(1);
        if (!ds4_vk_dispatch(pqt, qp31, 24, NB_IN, 1u, 1u)) exit(1);
        if (!ds4_vk_dispatch(pp31q, &p31q, sizeof(p31q),
                             (MID + 15u) / 16u, 1u, NEXP)) exit(1);
        if (!ds4_vk_dispatch(pqt, qp31m, 24, NB_MID, NEXP, 1u)) exit(1);
        if (!ds4_vk_dispatch(ps31q, &s31q, sizeof(s31q),
                             (OUT + 15u) / 16u, 1u, 1u)) exit(1);
        if (!ds4_vk_submit_cb(true)) exit(1);
        {
            uint64_t xq_bad = 0;
            const uint8_t *xg = xq, *xc = (const uint8_t *)xq_cpu;
            for (uint64_t i = 0; i < (uint64_t)NB_IN * 292u; i++)
                if (xg[i] != xc[i]) xq_bad++;
            double mg = 0, mu = 0, mm = 0, mo = 0;
            double absg = 0, absu = 0, absm = 0, abso = 0;
            double maxg = 0, maxu = 0, maxm = 0, maxo = 0;
            const float *got_g = gout, *got_u = uout, *got_m = mid;
            for (uint64_t i = 0; i < (uint64_t)NEXP * MID; i++) {
                double d;
                d = fabs(gate_ref[i] - got_g[i]) /
                    (fabs(gate_ref[i]) > 1e-3 ? fabs(gate_ref[i]) : 1e-3);
                if (d > mg) mg = d;
                if (fabs(gate_ref[i] - got_g[i]) > absg)
                    absg = fabs(gate_ref[i] - got_g[i]);
                if (fabs(gate_ref[i]) > maxg) maxg = fabs(gate_ref[i]);
                d = fabs(up_ref[i] - got_u[i]) /
                    (fabs(up_ref[i]) > 1e-3 ? fabs(up_ref[i]) : 1e-3);
                if (d > mu) mu = d;
                if (fabs(up_ref[i] - got_u[i]) > absu)
                    absu = fabs(up_ref[i] - got_u[i]);
                if (fabs(up_ref[i]) > maxu) maxu = fabs(up_ref[i]);
                d = fabs(mid_ref[i] - got_m[i]) /
                    (fabs(mid_ref[i]) > 1e-3 ? fabs(mid_ref[i]) : 1e-3);
                if (d > mm) mm = d;
                if (fabs(mid_ref[i] - got_m[i]) > absm)
                    absm = fabs(mid_ref[i] - got_m[i]);
                if (fabs(mid_ref[i]) > maxm) maxm = fabs(mid_ref[i]);
            }
            const float *got_o = out;
            for (uint32_t r = 0; r < OUT; r++) {
                const double d = fabs(out_ref[r] - got_o[r]) /
                    (fabs(out_ref[r]) > 1e-3 ? fabs(out_ref[r]) : 1e-3);
                if (d > mo) mo = d;
                if (fabs(out_ref[r] - got_o[r]) > abso)
                    abso = fabs(out_ref[r] - got_o[r]);
                if (fabs(out_ref[r]) > maxo) maxo = fabs(out_ref[r]);
            }
            printf("M31 M=1 Q4_K: xq GPU==CPU: %s (bad=%llu); par Q8K vs "
                   "oraculo: gate %.3e up %.3e mid %.3e\n",
                   xq_bad ? "DIFF" : "OK", (unsigned long long)xq_bad,
                   mg, mu, mm);
            printf("M31 M=1 Q4_K: abs gate/up/mid %.3e/%.3e/%.3e (max "
                   "|ref| %.3e/%.3e/%.3e)\n",
                   absg, absu, absm, maxg, maxu, maxm);
            printf("M31 M=1 Q4_K: down Q8K vs oraculo: out %.3e (abs "
                   "%.3e, max |ref| %.3e)\n", mo, abso, maxo);
        }

        {
            typedef struct {
                uint64_t gate_base, up_base, selected, dst;
                uint32_t nb01, nb02, ne02;
                int32_t tp_base, tp_count;
            } m31_read_args; /* 52 B — vk_mb_moe_read */
            m31_read_args r31 = { .gate_base = ga, .up_base = ua,
                                  .selected = sa, .dst = rda,
                                  .nb01 = GATE_ROW, .nb02 = GATE_EXP,
                                  .ne02 = NEXP, .tp_base = 0, .tp_count = 0 };
            const int N31 = 15;
            double tpf31[32], tpf31b[32], tpq31[32], tsf31[32], tsq31[32],
                   trd31[32];
            /* Warm-up: two untimed passes of every pipeline (lazy ACO
             * compile, clock ramp); the timed loops below interleave F32 and
             * Q8K so a slow first loop cannot bias one arm.  The F32 pair is
             * measured twice (first and last) as an order check. */
            for (int warm = 0; warm < 2; warm++) {
                if (!ds4_vk_begin_cb()) exit(1);
                if (!ds4_vk_dispatch(pp31f, &p31, sizeof(p31),
                                     (MID + 7u) / 8u, 1u, NEXP)) exit(1);
                if (!ds4_vk_dispatch(ps31f, &s31, sizeof(s31),
                                     (OUT + 7u) / 8u, 1u, 1u)) exit(1);
                if (!ds4_vk_dispatch(pr31, &r31, sizeof(r31),
                                     MID / 8u, 1u, NEXP)) exit(1);
                if (!ds4_vk_dispatch(pqt, qp31, 24, NB_IN, 1u, 1u)) exit(1);
                if (!ds4_vk_dispatch(pp31q, &p31q, sizeof(p31q),
                                     (MID + 15u) / 16u, 1u, NEXP)) exit(1);
                if (!ds4_vk_dispatch(pqt, qp31m, 24, NB_MID, NEXP, 1u)) exit(1);
                if (!ds4_vk_dispatch(ps31q, &s31q, sizeof(s31q),
                                     (OUT + 15u) / 16u, 1u, 1u)) exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
            }
            for (int it = 0; it < N31; it++) {
                double t0 = now_ms();
                if (!ds4_vk_begin_cb()) exit(1);
                if (!ds4_vk_dispatch(pp31f, &p31, sizeof(p31),
                                     (MID + 7u) / 8u, 1u, NEXP)) exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                tpf31[it] = now_ms() - t0;

                t0 = now_ms();
                if (!ds4_vk_begin_cb()) exit(1);
                if (!ds4_vk_dispatch(pqt, qp31, 24, NB_IN, 1u, 1u)) exit(1);
                if (!ds4_vk_dispatch(pp31q, &p31q, sizeof(p31q),
                                     (MID + 15u) / 16u, 1u, NEXP)) exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                tpq31[it] = now_ms() - t0;

                t0 = now_ms();
                if (!ds4_vk_begin_cb()) exit(1);
                if (!ds4_vk_dispatch(ps31f, &s31, sizeof(s31),
                                     (OUT + 7u) / 8u, 1u, 1u)) exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                tsf31[it] = now_ms() - t0;

                t0 = now_ms();
                if (!ds4_vk_begin_cb()) exit(1);
                if (!ds4_vk_dispatch(pqt, qp31m, 24, NB_MID, NEXP, 1u)) exit(1);
                if (!ds4_vk_dispatch(ps31q, &s31q, sizeof(s31q),
                                     (OUT + 15u) / 16u, 1u, 1u)) exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                tsq31[it] = now_ms() - t0;

                t0 = now_ms();
                if (!ds4_vk_begin_cb()) exit(1);
                if (!ds4_vk_dispatch(pr31, &r31, sizeof(r31),
                                     MID / 8u, 1u, NEXP)) exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                trd31[it] = now_ms() - t0;

                t0 = now_ms();
                if (!ds4_vk_begin_cb()) exit(1);
                if (!ds4_vk_dispatch(pp31f, &p31, sizeof(p31),
                                     (MID + 7u) / 8u, 1u, NEXP)) exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                tpf31b[it] = now_ms() - t0;
            }
            const double mpfa = median(tpf31, N31);
            const double mpfb = median(tpf31b, N31);
            const double mpq = median(tpq31, N31);
            const double msf = median(tsf31, N31), msq = median(tsq31, N31);
            const double mrd = median(trd31, N31);
            const double pair_bytes = (double)NEXP * 2.0 * MID * GATE_ROW / 1e9;
            const double down_bytes = (double)NEXP * OUT * DOWN_ROW / 1e9;
            printf("M31 M=1 Q4_K (6 experts): par FP32 %.3f/%.3f ms "
                   "(a/b) | par Q8K M1+quantx %.3f ms (%.2fx/%.2fx) = "
                   "%.1f GB/s\n",
                   mpfa, mpfb, mpq, mpfa / mpq, mpfb / mpq,
                   pair_bytes / (mpq / 1000.0));
            printf("M31 M=1 Q4_K: sum6 FP32 %.3f ms | sum6 Q8K "
                   "M1+quantmid %.3f ms (%.2fx) = %.1f GB/s\n",
                   msf, msq, msf / msq, down_bytes / (msq / 1000.0));
            printf("M31 M=1 Q4_K: expert FP32 %.3f ms | expert Q8K %.3f ms "
                   "(%.2fx)\n", mpfb + msf, mpq + msq,
                   (mpfb + msf) / (mpq + msq));
            printf("M31 M=1 Q4_K: leitura pura de pesos (M29) %.3f ms = "
                   "%.1f GB/s\n", mrd, pair_bytes / (mrd / 1000.0));
        }
        goto mb_done;
    }

    mb_m14:;
    /* M14: Q8_K + integer dot expert prototype (measurement only).
     * Compares the promoted FP32 tile pair + sum6 against the Q8_K
     * prototypes (vk_moe_pair_swiglu_ot3_tile_q8k / vk_moe_sum6_q8k) at
     * the real DeepSeek prefill geometry: IN=4096, MID=2048, OUT=2048,
     * 6 slots/experts, NT tokens. The Q8_K kernels are validated against
     * a test-local port of the CPU Q8_K contracts; the extra x/mid
     * quantizer dispatches are measured and included in the estimate. */
    {
        const uint32_t IN = 4096, MID = 2048, OUT = 4096;
        const uint32_t NEXP = 6;
        const uint32_t NT = getenv("DS4_MB_NT")
            ? (uint32_t)atoi(getenv("DS4_MB_NT")) : 256u;
        const uint32_t NB_IN = IN / 256u, NB_MID = MID / 256u;
        const uint32_t GATE_ROW = 66u * NB_IN;
        const uint32_t GATE_EXP = MID * GATE_ROW;
        const uint32_t DOWN_ROW = 84u * NB_MID;
        const uint32_t DOWN_EXP = OUT * DOWN_ROW;
        const uint64_t x_bytes  = (uint64_t)NT * IN * 4u;
        const uint64_t xq_bytes = (uint64_t)NT * NB_IN * 292u;
        const uint64_t mid_bytes = (uint64_t)NT * NEXP * MID * 4u;
        const uint64_t midq_bytes = (uint64_t)NT * NEXP * NB_MID * 292u;
        const uint64_t out_bytes = (uint64_t)NT * OUT * 4u;
        void *gate = NULL, *up = NULL, *down = NULL, *x = NULL, *xq = NULL;
        void *mid_ref = NULL, *mid_gpu = NULL, *midq_cpu = NULL, *midq_gpu = NULL;
        void *gout = NULL, *uout = NULL, *mout = NULL, *out_ref = NULL, *out_gpu = NULL;
        void *sel = NULL, *wgt = NULL;
        void *entries = NULL, *offsets = NULL, *te = NULL, *te0 = NULL, *tcnt = NULL;
        if (!ds4_vk_span_alloc(&gate, (uint64_t)NEXP * GATE_EXP, false)) return 1;
        if (!ds4_vk_span_alloc(&up, (uint64_t)NEXP * GATE_EXP, false)) return 1;
        if (!ds4_vk_span_alloc(&down, (uint64_t)NEXP * DOWN_EXP, false)) return 1;
        if (!ds4_vk_span_alloc(&x, x_bytes, false)) return 1;
        if (!ds4_vk_span_alloc(&xq, xq_bytes, false)) return 1;
        if (!ds4_vk_span_alloc(&mid_ref, mid_bytes, false)) return 1;
        if (!ds4_vk_span_alloc(&mid_gpu, mid_bytes, false)) return 1;
        if (!ds4_vk_span_alloc(&midq_cpu, midq_bytes, false)) return 1;
        if (!ds4_vk_span_alloc(&midq_gpu, midq_bytes, false)) return 1;
        if (!ds4_vk_span_alloc(&gout, mid_bytes, false)) return 1;
        if (!ds4_vk_span_alloc(&uout, mid_bytes, false)) return 1;
        if (!ds4_vk_span_alloc(&mout, mid_bytes, false)) return 1;
        if (!ds4_vk_span_alloc(&out_ref, out_bytes, false)) return 1;
        if (!ds4_vk_span_alloc(&out_gpu, out_bytes, false)) return 1;
        if (!ds4_vk_span_alloc(&sel, (uint64_t)NT * NEXP * 4u, false)) return 1;
        if (!ds4_vk_span_alloc(&wgt, (uint64_t)NT * NEXP * 4u, false)) return 1;
        const uint32_t n_entries = NT * NEXP;
        const uint32_t n_tiles = NEXP * ((NT + 1u) / 2u);
        if (!ds4_vk_span_alloc(&entries, (uint64_t)n_entries * 16u, false)) return 1;
        if (!ds4_vk_span_alloc(&offsets, (uint64_t)(NEXP + 1u) * 4u, false)) return 1;
        if (!ds4_vk_span_alloc(&te, (uint64_t)n_tiles * 4u, false)) return 1;
        if (!ds4_vk_span_alloc(&te0, (uint64_t)n_tiles * 4u, false)) return 1;
        if (!ds4_vk_span_alloc(&tcnt, 4u, false)) return 1;

        uint8_t *g8 = gate, *u8 = up, *d8 = down;
        for (uint32_t e = 0; e < NEXP; e++) {
            for (uint32_t r = 0; r < MID; r++) {
                uint8_t *gr = g8 + (uint64_t)e * GATE_EXP + (uint64_t)r * GATE_ROW;
                uint8_t *ur = u8 + (uint64_t)e * GATE_EXP + (uint64_t)r * GATE_ROW;
                *(uint16_t *)gr = (uint16_t)(0x2400u | (mb_rand() & 0x03ffu));
                *(uint16_t *)ur = (uint16_t)(0x2400u | (mb_rand() & 0x03ffu));
                for (uint32_t c = 0; c < 32u; c++) {
                    ((uint16_t *)(gr + 2u))[c] = (uint16_t)mb_rand();
                    ((uint16_t *)(ur + 2u))[c] = (uint16_t)mb_rand();
                }
            }
            for (uint32_t r = 0; r < OUT; r++) {
                uint8_t *dr = d8 + (uint64_t)e * DOWN_EXP + (uint64_t)r * DOWN_ROW;
                *(uint16_t *)(dr + 80u) = (uint16_t)(0x2200u | (mb_rand() & 0x01ffu));
                *(uint16_t *)(dr + 82u) = (uint16_t)(0x2000u | (mb_rand() & 0x01ffu));
                for (uint32_t i = 0; i < 16u; i++) dr[i] = (uint8_t)mb_rand();
                for (uint32_t i = 0; i < 64u; i++) dr[16u + i] = (uint8_t)mb_rand();
            }
        }
        float *xf = x;
        for (uint64_t i = 0; i < (uint64_t)NT * IN; i++)
            xf[i] = (float)((int)(mb_rand() & 0xffffu) - 32768) / 32768.0f;
        for (uint32_t t = 0; t < NT; t++)
            for (uint32_t e = 0; e < NEXP; e++) {
                ((int32_t *)sel)[t * NEXP + e] = (int32_t)e;
                ((float *)wgt)[t * NEXP + e] = 0.5f;
            }
        /* entries/offsets/tiles: token-major rows, expert-major tiles */
        for (uint32_t e = 0; e < NEXP; e++) {
            ((uint32_t *)offsets)[e] = e * NT;
            for (uint32_t t = 0; t < NT; t++) {
                uint32_t *en = entries;
                en[(e * NT + t) * 4u + 0u] = t;
                en[(e * NT + t) * 4u + 1u] = e;
                en[(e * NT + t) * 4u + 2u] = e;
                en[(e * NT + t) * 4u + 3u] = 0x3f000000u;
            }
        }
        ((uint32_t *)offsets)[NEXP] = n_entries;
        {
            uint32_t tile = 0;
            for (uint32_t e = 0; e < NEXP; e++)
                for (uint32_t b = 0; b < NT; b += 2u) {
                    ((uint32_t *)te)[tile] = e;
                    ((uint32_t *)te0)[tile] = e * NT + b;
                    tile++;
                }
            *(uint32_t *)tcnt = tile;
        }

        const uint64_t ga = ds4_vk_addr_of(gate), ua = ds4_vk_addr_of(up);
        const uint64_t da = ds4_vk_addr_of(down), xa = ds4_vk_addr_of(x);
        const uint64_t xqa = ds4_vk_addr_of(xq);
        const uint64_t mra = ds4_vk_addr_of(mid_ref), mga = ds4_vk_addr_of(mid_gpu);
        const uint64_t mqca = ds4_vk_addr_of(midq_cpu), mqga = ds4_vk_addr_of(midq_gpu);
        const uint64_t goa = ds4_vk_addr_of(gout), uoa = ds4_vk_addr_of(uout);
        const uint64_t moa = ds4_vk_addr_of(mout);
        const uint64_t ora = ds4_vk_addr_of(out_ref), oga = ds4_vk_addr_of(out_gpu);
        const uint64_t sa = ds4_vk_addr_of(sel), wa = ds4_vk_addr_of(wgt);
        const uint64_t ena = ds4_vk_addr_of(entries), ofa = ds4_vk_addr_of(offsets);
        const uint64_t tea = ds4_vk_addr_of(te), te0a = ds4_vk_addr_of(te0);
        const uint64_t tca = ds4_vk_addr_of(tcnt);

        VkPipeline pqt = ds4_vk_pipeline_get(vk_q8_k_quantize_exact_spv,
                                             vk_q8_k_quantize_exact_spv_len, NULL);
        VkPipeline ppf = ds4_vk_pipeline_get(vk_moe_pair_swiglu_ot3_tile_spv,
                                             vk_moe_pair_swiglu_ot3_tile_spv_len, NULL);
        VkPipeline ppq = ds4_vk_pipeline_get(vk_moe_pair_swiglu_ot3_tile_q8k_spv,
                                             vk_moe_pair_swiglu_ot3_tile_q8k_spv_len, NULL);
        VkPipeline ps6f = ds4_vk_pipeline_get(vk_moe_sum6_spv,
                                              vk_moe_sum6_spv_len, NULL);
        VkPipeline ps6q = ds4_vk_pipeline_get(vk_moe_sum6_q8k_spv,
                                              vk_moe_sum6_q8k_spv_len, NULL);
        if (!pqt || !ppf || !ppq || !ps6f || !ps6q) return 1;

        /* controlled tie probe: x = {63.5, -127, -63.5, 0...} with max=-127 */
        {
            void *xt = NULL, *qt = NULL;
            if (!ds4_vk_span_alloc(&xt, 256u * 4u, false)) return 1;
            if (!ds4_vk_span_alloc(&qt, 292u, false)) return 1;
            float *xtf = xt;
            memset(xt, 0, 256u * 4u);
            xtf[0] = 63.5f; xtf[1] = -127.0f; xtf[2] = -63.5f;
            const uint64_t xta = ds4_vk_addr_of(xt), qta = ds4_vk_addr_of(qt);
            uint8_t qpc2[24];
            memcpy(qpc2 + 0, &xta, 8); memcpy(qpc2 + 8, &qta, 8);
            uint32_t qv3[2] = { 256, 1 };
            memcpy(qpc2 + 16, qv3, 8);
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(pqt, qpc2, 24, 1, 1, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            const mb_q8k *qtb = qt;
            printf("M14 tie probe exact : q[0]=%d q[2]=%d d=%.9g (expect 64,-64,1)\n",
                   (int)qtb->qs[0], (int)qtb->qs[2], qtb->d);
            ds4_vk_span_release(xt); ds4_vk_span_release(qt);
        }

        /* 1. quantize x on GPU and check against the CPU reference */
        uint8_t qpc[24];
        memcpy(qpc + 0, &xa, 8); memcpy(qpc + 8, &xqa, 8);
        uint32_t qv[2] = { IN, NT };
        memcpy(qpc + 16, qv, 8);
        if (!ds4_vk_begin_cb()) exit(1);
        if (!ds4_vk_dispatch(pqt, qpc, 24, NB_IN, NT, 1)) exit(1);
        if (!ds4_vk_submit_cb(true)) exit(1);
        uint8_t *xq_cpu = malloc(xq_bytes);
        if (!xq_cpu) return 1;
        for (uint32_t t = 0; t < NT; t++)
            mb_quantize_q8k(xf + (uint64_t)t * IN,
                            (mb_q8k *)(xq_cpu + (uint64_t)t * NB_IN * 292u), IN);
        {
            uint64_t bad = 0, first = 0;
            const uint8_t *xg = xq;
            for (uint64_t i = 0; i < xq_bytes; i++) {
                if (xg[i] != xq_cpu[i]) {
                    if (!bad) first = i;
                    if (bad < 8u) {
                        const uint32_t blk = (uint32_t)(i / 292u);
                        const uint32_t off = (uint32_t)(i % 292u);
                        const uint32_t tt = blk / NB_IN, bb = blk % NB_IN;
                        const float *xb = xf + (uint64_t)tt * IN +
                                          (uint64_t)bb * 256u;
                        float amax = 0.0f, mx = 0.0f;
                        for (uint32_t j = 0; j < 256u; j++) {
                            const float ax = fabsf(xb[j]);
                            if (ax > amax) { amax = ax; mx = xb[j]; }
                        }
                        const int inq = (off >= 4u && off < 260u);
                        const float val = inq ? xb[off - 4u] : 0.0f;
                        const float prod = inq ? (-127.0f / mx) * val : 0.0f;
                        printf("  q8 diff blk=%u off=%u cpu=%d gpu=%d val=%.9g"
                               " prod=%.9g amax=%.9g\n",
                               blk, off, (int)xq_cpu[i], (int)xg[i],
                               val, prod, amax);
                    }
                    bad++;
                }
            }
            printf("M14 q8k x quantize vs CPU oracle    : %s (diff=%llu first=%llu)\n",
                   bad ? "DIFF" : "OK", (unsigned long long)bad,
                   (unsigned long long)first);
        }

        /* 2. CPU reference for sampled (token, slot) slots; the GPU pair
         * runs on the full NT so the sum6 chain below is realistic. */
        float *mid_cpu = mid_ref;
        float *gref = malloc((uint64_t)4u * 3u * MID * 4u);
        float *uref = malloc((uint64_t)4u * 3u * MID * 4u);
        const uint32_t vtok[4] = { 0u, NT > 1u ? 1u : 0u,
                                   NT > 17u ? 17u : (NT - 1u), NT - 1u };
        const uint32_t vexp[3] = { 0u, 2u, NEXP - 1u };
        if (!gref || !uref) return 1;
        for (uint32_t ti = 0; ti < 4u; ti++) {
            const uint32_t t = vtok[ti];
            const mb_q8k *xqb8 = (const mb_q8k *)
                (xq_cpu + (uint64_t)t * NB_IN * 292u);
            for (uint32_t ei = 0; ei < 3u; ei++) {
                const uint32_t e = vexp[ei];
                const uint8_t *grow = g8 + (uint64_t)e * GATE_EXP;
                const uint8_t *urow = u8 + (uint64_t)e * GATE_EXP;
                for (uint32_t r = 0; r < MID; r++) {
                    const float gv = mb_iq2_xxs_q8k(grow + (uint64_t)r * GATE_ROW,
                                                    xqb8, IN);
                    const float uv = mb_iq2_xxs_q8k(urow + (uint64_t)r * GATE_ROW,
                                                    xqb8, IN);
                    gref[(ti * 3u + ei) * MID + r] = gv;
                    uref[(ti * 3u + ei) * MID + r] = uv;
                    mid_cpu[((uint64_t)t * NEXP + e) * MID + r] =
                        mb_silu(gv) * uv * 0.5f;
                }
            }
        }

        /* 3. GPU Q8_K pair; compare gate/up/mid against the oracle */
        uint8_t pa[128];
        memset(pa, 0, sizeof(pa));
        memcpy(pa + 0, &ga, 8); memcpy(pa + 8, &ua, 8);
        memcpy(pa + 16, &xqa, 8); memcpy(pa + 24, &xqa, 8);
        memcpy(pa + 32, &goa, 8); memcpy(pa + 40, &uoa, 8);
        memcpy(pa + 48, &moa, 8);
        memcpy(pa + 56, &ena, 8); memcpy(pa + 64, &ofa, 8);
        memcpy(pa + 72, &tea, 8); memcpy(pa + 80, &te0a, 8);
        memcpy(pa + 88, &tca, 8);
        uint32_t pv[6] = { IN, MID, IN * 4u, GATE_ROW, GATE_EXP, NEXP };
        memcpy(pa + 96, pv, 24);
        float clampv = 0.0f;
        memcpy(pa + 116, &clampv, 4);
        uint32_t nexv = NEXP, nowv = NEXP;
        memcpy(pa + 120, &nexv, 4);
        memcpy(pa + 124, &nowv, 4);
        if (!ds4_vk_begin_cb()) exit(1);
        if (!ds4_vk_dispatch(ppq, pa, 128, MID / 16u, n_tiles, 1)) exit(1);
        if (!ds4_vk_submit_cb(true)) exit(1);
        {
            double max_g = 0, max_u = 0, max_m = 0;
            for (uint32_t ti = 0; ti < 4u; ti++) {
                const uint32_t t = vtok[ti];
                for (uint32_t ei = 0; ei < 3u; ei++) {
                    const uint32_t e = vexp[ei];
                    const uint64_t base = ((uint64_t)t * NEXP + e) * MID;
                    for (uint32_t r = 0; r < MID; r++) {
                        const double rg = gref[(ti * 3u + ei) * MID + r];
                        const double ru = uref[(ti * 3u + ei) * MID + r];
                        const double rm = mid_cpu[base + r];
                        const double dg = fabs(rg - ((float *)gout)[base + r]) /
                                          (fabs(rg) > 1e-3 ? fabs(rg) : 1e-3);
                        const double du = fabs(ru - ((float *)uout)[base + r]) /
                                          (fabs(ru) > 1e-3 ? fabs(ru) : 1e-3);
                        const double dm = fabs(rm - ((float *)mout)[base + r]) /
                                          (fabs(rm) > 1e-3 ? fabs(rm) : 1e-3);
                        if (dg > max_g) max_g = dg;
                        if (du > max_u) max_u = du;
                        if (dm > max_m) max_m = dm;
                    }
                }
            }
            printf("M14 q8k pair gate/up/mid vs oracle  : max_rel %.3e / %.3e / %.3e\n",
                   max_g, max_u, max_m);
            free(gref); free(uref);
        }

        /* 3b. TILE_M=4 variant: same per-row lane/block assignment, so the
         * output must be bit-identical to T=2; only the weight reuse
         * changes (4 tokens per decoded weight instead of 2). */
        void *te4 = NULL, *te04 = NULL, *tcnt4 = NULL;
        float *t2g = NULL, *t2u = NULL, *t2m = NULL;
        const uint32_t n_tiles4 = NEXP * ((NT + 3u) / 4u);
        if (!ds4_vk_span_alloc(&te4, (uint64_t)n_tiles4 * 4u, false)) return 1;
        if (!ds4_vk_span_alloc(&te04, (uint64_t)n_tiles4 * 4u, false)) return 1;
        if (!ds4_vk_span_alloc(&tcnt4, 4u, false)) return 1;
        t2g = malloc(mid_bytes); t2u = malloc(mid_bytes); t2m = malloc(mid_bytes);
        if (!t2g || !t2u || !t2m) return 1;
        {
            uint32_t tile = 0;
            for (uint32_t e = 0; e < NEXP; e++)
                for (uint32_t b = 0; b < NT; b += 4u) {
                    ((uint32_t *)te4)[tile] = e;
                    ((uint32_t *)te04)[tile] = e * NT + b;
                    tile++;
                }
            *(uint32_t *)tcnt4 = tile;
        }
        const uint64_t te4a = ds4_vk_addr_of(te4);
        const uint64_t te04a = ds4_vk_addr_of(te04);
        const uint64_t tcnt4a = ds4_vk_addr_of(tcnt4);
        memcpy(t2g, gout, mid_bytes); memcpy(t2u, uout, mid_bytes);
        memcpy(t2m, mout, mid_bytes);
        uint8_t pa4[128];
        memcpy(pa4, pa, sizeof(pa4));
        memcpy(pa4 + 72, &te4a, 8); memcpy(pa4 + 80, &te04a, 8);
        memcpy(pa4 + 88, &tcnt4a, 8);
        VkPipeline ppq4 = ds4_vk_pipeline_get(
                vk_moe_pair_swiglu_ot3_tile_q8k_t4_spv,
                vk_moe_pair_swiglu_ot3_tile_q8k_t4_spv_len, NULL);
        if (!ppq4) return 1;
        if (!ds4_vk_begin_cb()) exit(1);
        if (!ds4_vk_dispatch(ppq4, pa4, 128, MID / 16u, n_tiles4, 1)) exit(1);
        if (!ds4_vk_submit_cb(true)) exit(1);
        {
            uint64_t bad = 0;
            for (uint64_t i = 0; i < mid_bytes / 4u; i++)
                if (t2g[i] != ((float *)gout)[i] || t2u[i] != ((float *)uout)[i] ||
                    t2m[i] != ((float *)mout)[i]) bad++;
            printf("M14 q8k pair T=4 vs T=2             : %s (diff=%llu)\n",
                   bad ? "DIFF" : "OK", (unsigned long long)bad);
        }
        free(t2g); free(t2u); free(t2m);

        /* 3c. TILE_M=8 variant (NR0=4): same per-row lane/block mapping,
         * so bit-identical; decode amortized over 8 tokens instead of 4. */
        void *te8 = NULL, *te08 = NULL, *tcnt8 = NULL;
        uint8_t pa8[128];
        VkPipeline ppq8 = NULL;
        uint32_t n_tiles8 = 0;
        {
            n_tiles8 = NEXP * ((NT + 7u) / 8u);
            if (!ds4_vk_span_alloc(&te8, (uint64_t)n_tiles8 * 4u, false)) return 1;
            if (!ds4_vk_span_alloc(&te08, (uint64_t)n_tiles8 * 4u, false)) return 1;
            if (!ds4_vk_span_alloc(&tcnt8, 4u, false)) return 1;
            uint32_t tile = 0;
            for (uint32_t e = 0; e < NEXP; e++)
                for (uint32_t b = 0; b < NT; b += 8u) {
                    ((uint32_t *)te8)[tile] = e;
                    ((uint32_t *)te08)[tile] = e * NT + b;
                    tile++;
                }
            *(uint32_t *)tcnt8 = tile;
            const uint64_t te8a = ds4_vk_addr_of(te8);
            const uint64_t te08a = ds4_vk_addr_of(te08);
            const uint64_t tcnt8a = ds4_vk_addr_of(tcnt8);
            float *t8g = malloc(mid_bytes), *t8u = malloc(mid_bytes),
                  *t8m = malloc(mid_bytes);
            if (!t8g || !t8u || !t8m) return 1;
            memcpy(t8g, gout, mid_bytes); memcpy(t8u, uout, mid_bytes);
            memcpy(t8m, mout, mid_bytes);
            memcpy(pa8, pa, sizeof(pa8));
            memcpy(pa8 + 72, &te8a, 8); memcpy(pa8 + 80, &te08a, 8);
            memcpy(pa8 + 88, &tcnt8a, 8);
            ppq8 = ds4_vk_pipeline_get(
                    vk_moe_pair_swiglu_ot3_tile_q8k_t8_spv,
                    vk_moe_pair_swiglu_ot3_tile_q8k_t8_spv_len, NULL);
            if (!ppq8) return 1;
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(ppq8, pa8, 128, MID / 8u, n_tiles8, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            {
                uint64_t bad = 0;
                for (uint64_t i = 0; i < mid_bytes / 4u; i++)
                    if (t8g[i] != ((float *)gout)[i] ||
                        t8u[i] != ((float *)uout)[i] ||
                        t8m[i] != ((float *)mout)[i]) bad++;
                printf("M14 q8k pair T=8 vs T=4             : %s (diff=%llu)\n",
                       bad ? "DIFF" : "OK", (unsigned long long)bad);
            }
            free(t8g); free(t8u); free(t8m);
        }

        /* 4. quantize the GPU mid and run the Q8_K sum6 vs its oracle */
        memcpy(qpc + 0, &moa, 8); memcpy(qpc + 8, &mqga, 8);
        uint32_t qv2[2] = { MID, NT * NEXP };
        memcpy(qpc + 16, qv2, 8);
        if (!ds4_vk_begin_cb()) exit(1);
        if (!ds4_vk_dispatch(pqt, qpc, 24, NB_MID, NT * NEXP, 1)) exit(1);
        if (!ds4_vk_submit_cb(true)) exit(1);
        uint8_t s6q[96];
        memset(s6q, 0, sizeof(s6q));
        memcpy(s6q + 0, &da, 8); memcpy(s6q + 8, &mqga, 8);
        memcpy(s6q + 16, &mqga, 8); memcpy(s6q + 24, &oga, 8);
        memcpy(s6q + 32, &sa, 8);
        uint32_t sv[9] = { MID, OUT, DOWN_ROW, DOWN_EXP, NEXP,
                           NB_MID * 292u, NEXP * NB_MID * 292u, NT, NEXP };
        memcpy(s6q + 40, sv, 36);
        if (!ds4_vk_begin_cb()) exit(1);
        if (!ds4_vk_dispatch(ps6q, s6q, 96, OUT / 16u, NT, 1)) exit(1);
        if (!ds4_vk_submit_cb(true)) exit(1);
        {
            double max_rel = 0, max_q = 0;
            for (uint32_t ti = 0; ti < 4u; ti++) {
                const uint32_t t = vtok[ti];
                for (uint32_t r = 0; r < OUT; r++) {
                    double ref = 0;
                    for (uint32_t e = 0; e < NEXP; e++)
                        ref += mb_q2k_q8k(d8 + (uint64_t)e * DOWN_EXP +
                                          (uint64_t)r * DOWN_ROW,
                                          (const mb_q8k *)((const uint8_t *)midq_gpu +
                                              ((uint64_t)t * NEXP + e) * NB_MID * 292u),
                                          MID);
                    const double got = ((float *)out_gpu)[(uint64_t)t * OUT + r];
                    const double d = fabs(ref - got) / (fabs(ref) > 1e-3 ? fabs(ref) : 1e-3);
                    if (d > max_rel) max_rel = d;
                }
                /* mid quantizer check for this token's slots: CPU Q8_K of
                 * the GPU mid vs the GPU quantizer output */
                for (uint32_t e = 0; e < NEXP; e++) {
                    mb_q8k tmp[NB_MID];
                    mb_quantize_q8k((const float *)mout +
                                    ((uint64_t)t * NEXP + e) * MID, tmp, MID);
                    const uint8_t *gq = (const uint8_t *)midq_gpu +
                                        ((uint64_t)t * NEXP + e) * NB_MID * 292u;
                    for (uint32_t b = 0; b < NB_MID; b++)
                        for (uint32_t i = 0; i < 292u; i++)
                            if (gq[b * 292u + i] != ((const uint8_t *)tmp)[b * 292u + i])
                                max_q = 1.0;
                }
            }
            printf("M14 q8k sum6 out vs CPU oracle      : max_rel=%.3e; mid q8k == CPU: %s\n",
                   max_rel, max_q == 0.0 ? "OK" : "DIFF");
        }

        /* 5. timing: FP32 vs Q8_K at the real prefill geometry */
        uint8_t paf[128];
        memcpy(paf, pa, sizeof(paf));
        memcpy(paf + 16, &xa, 8); memcpy(paf + 24, &xa, 8);
        uint8_t s6f[96];
        memcpy(s6f, s6q, sizeof(s6f));
        memcpy(s6f + 8, &mra, 8); memcpy(s6f + 16, &mra, 8);
        memcpy(s6f + 24, &ora, 8);
        uint32_t svf[2] = { MID * 4u, NEXP * MID * 4u };
        memcpy(s6f + 60, svf, 8);
        const int N_T = 15;
        double tpf[32], tpq[32], tpq4[32], tpq8[32], ts6f[32], ts6q[32], tqx[32], tqm[32];
        printf("M14 timing pair FP32...\n");
        for (int it = 0; it < N_T; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(ppf, paf, 128, MID / 16u, n_tiles, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            tpf[it] = now_ms() - t0;
        }
        printf("M14 timing pair Q8K...\n");
        for (int it = 0; it < N_T; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(ppq, pa, 128, MID / 16u, n_tiles, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            tpq[it] = now_ms() - t0;
        }
        printf("M14 timing pair Q8K T=4...\n");
        for (int it = 0; it < N_T; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(ppq4, pa4, 128, MID / 16u, n_tiles4, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            tpq4[it] = now_ms() - t0;
        }
        printf("M14 timing pair Q8K T=8...\n");
        for (int it = 0; it < N_T; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(ppq8, pa8, 128, MID / 8u, n_tiles8, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            tpq8[it] = now_ms() - t0;
        }
        printf("M14 timing sum6 FP32...\n");
        for (int it = 0; it < N_T; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(ps6f, s6f, 96, OUT / 8u, NT, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            ts6f[it] = now_ms() - t0;
        }
        printf("M14 timing sum6 Q8K...\n");
        for (int it = 0; it < N_T; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(ps6q, s6q, 96, OUT / 16u, NT, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            ts6q[it] = now_ms() - t0;
        }
        printf("M14 timing quant x...\n");
        memcpy(qpc + 0, &xa, 8); memcpy(qpc + 8, &xqa, 8);
        memcpy(qpc + 16, qv, 8);
        for (int it = 0; it < N_T; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(pqt, qpc, 24, NB_IN, NT, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            tqx[it] = now_ms() - t0;
        }
        printf("M14 timing quant mid...\n");
        memcpy(qpc + 0, &mga, 8); memcpy(qpc + 8, &mqga, 8);
        memcpy(qpc + 16, qv2, 8);
        for (int it = 0; it < N_T; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(pqt, qpc, 24, NB_MID, NT * NEXP, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            tqm[it] = now_ms() - t0;
        }
        const double mpf = median(tpf, N_T), mpq = median(tpq, N_T);
        const double mpq4 = median(tpq4, N_T);
        const double mpq8 = median(tpq8, N_T);
        const double msf = median(ts6f, N_T), msq = median(ts6q, N_T);
        const double mqx = median(tqx, N_T), mqm = median(tqm, N_T);
        printf("M14 n_tok=%u: pair FP32 %.3f ms | pair Q8K %.3f ms (%.2fx) | Q8K T=4 %.3f ms (%.2fx) | T=8 %.3f ms (%.2fx)\n",
               NT, mpf, mpq, mpf / mpq, mpq4, mpf / mpq4, mpq8, mpf / mpq8);
        printf("M14 n_tok=%u: sum6 FP32 %.3f ms | sum6 Q8K %.3f ms (%.2fx)\n",
               NT, msf, msq, msf / msq);
        printf("M14 n_tok=%u: quant x %.3f ms, quant mid %.3f ms\n",
               NT, mqx, mqm);
        printf("M14 n_tok=%u: FP32 expert %.3f ms | Q8K expert %.3f ms"
               " (kernels %.3f + quant %.3f) -> %.2fx incl. quant\n",
               NT, mpf + msf, mpq + msq, mpq + msq, mqx + mqm,
               (mpf + msf) / (mpq + msq + mqx + mqm));

        /* ---- M28 (2026-09-29): MoE DECODE M=1, produção FP32 vs Q8_K M=1.
         * O caminho Q8_K de produção exige tiles (n_tokens>=2) e no M=1 os
         * tiles desperdiçam 7/8 das lanes.  Aqui medimos a geometria do
         * decode (token 0 de M14) com:
         *   (a) par FP32 de produção (vk_moe_pair_swiglu_ot3_spv,
         *       grid (MID/8, 1, NEXP), pair_args_t);
         *   (b) `vk_moe_pair_swiglu_ot3_q8k_m1_spv` (mesma grade/PC, x =
         *       blocos Q8_K), validado contra o oráculo mb_iq2_xxs_q8k;
         *   (c) sum6 FP32 (vk_moe_sum6_spv, grid (OUT/8,1,1));
         *   (d) sum6 Q8_K (vk_moe_sum6_q8k_spv, grid (OUT/16,1,1)) sobre o
         *       mid quantizado (vk_q8_k_quantize_exact, grid (NB_MID,NEXP)).
         * Imprime os ratios para os 6 experts de 1 token. */
        if (getenv("DS4_MB_M28") || getenv("DS4_MB_M28_ONLY")) {
            typedef struct {
                uint64_t gate_base, up_base, x, x_raw, dst_gate, dst_up,
                         dst_mid, weights, selected;
                uint32_t ne00, ne0, ne00_tok, nb01, nb02, ne02;
                float clamp;
                uint32_t n_expert;
                int32_t tp_base, tp_count;
            } m28_pair_args; /* 112 B */
            typedef struct {
                uint64_t down_base, mid, mid_raw, dst, selected;
                uint32_t ne00, ne0, nb01, nb02, ne02, mid_row_bytes,
                         mid_token_bytes, n_tokens, n_expert;
                int32_t tp_base, tp_count;
                uint64_t addend;
            } m28_sum_args; /* 96 B (addend alinhado em 88) */
            m28_pair_args p28 = {
                .gate_base = ga, .up_base = ua, .x = xa, .x_raw = xa,
                .dst_gate = goa, .dst_up = uoa, .dst_mid = moa,
                .weights = wa, .selected = sa,
                .ne00 = IN, .ne0 = MID, .ne00_tok = IN * 4u,
                .nb01 = GATE_ROW, .nb02 = GATE_EXP, .ne02 = NEXP,
                .clamp = 0.0f, .n_expert = NEXP,
                .tp_base = 0, .tp_count = 0 };
            m28_pair_args p28q = p28;
            p28q.x = xqa;
            m28_sum_args s28 = {
                .down_base = da, .mid = moa, .mid_raw = moa, .dst = oga,
                .selected = sa, .ne00 = MID, .ne0 = OUT,
                .nb01 = DOWN_ROW, .nb02 = DOWN_EXP, .ne02 = NEXP,
                .mid_row_bytes = MID * 4u,
                .mid_token_bytes = NEXP * MID * 4u,
                .n_tokens = 1u, .n_expert = NEXP,
                .tp_base = 0, .tp_count = 0, .addend = 0u };
            m28_sum_args s28q = s28;
            s28q.mid = mqga;
            s28q.mid_row_bytes = NB_MID * 292u;
            s28q.mid_token_bytes = NEXP * NB_MID * 292u;
            uint8_t qp28[24];
            const uint64_t mqa = mqga;
            memcpy(qp28 + 0, &moa, 8); memcpy(qp28 + 8, &mqa, 8);
            uint32_t q28[2] = { MID, NEXP };
            memcpy(qp28 + 16, q28, 8);
            VkPipeline pp28 = ds4_vk_pipeline_get(vk_moe_pair_swiglu_ot3_spv,
                                                  vk_moe_pair_swiglu_ot3_spv_len, NULL);
            VkPipeline pq28 = ds4_vk_pipeline_get(
                    vk_moe_pair_swiglu_ot3_q8k_m1_spv,
                    vk_moe_pair_swiglu_ot3_q8k_m1_spv_len, NULL);
            VkPipeline ps28 = ds4_vk_pipeline_get(vk_moe_sum6_spv,
                                                  vk_moe_sum6_spv_len, NULL);
            VkPipeline sq28 = ds4_vk_pipeline_get(vk_moe_sum6_q8k_spv,
                                                  vk_moe_sum6_q8k_spv_len, NULL);
            if (!pp28 || !pq28 || !ps28 || !sq28) return 1;
            /* oráculo do par Q8_K no token 0 */
            const mb_q8k *xq0 = (const mb_q8k *)xq_cpu;
            float *g28 = malloc((uint64_t)NEXP * MID * 4u);
            float *u28 = malloc((uint64_t)NEXP * MID * 4u);
            float *gr32 = malloc((uint64_t)NEXP * MID * 4u);
            float *ur32 = malloc((uint64_t)NEXP * MID * 4u);
            if (!g28 || !u28 || !gr32 || !ur32) return 1;
            for (uint32_t e = 0; e < NEXP; e++)
                for (uint32_t r = 0; r < MID; r++) {
                    g28[(uint64_t)e * MID + r] = mb_iq2_xxs_q8k(
                        g8 + (uint64_t)e * GATE_EXP + (uint64_t)r * GATE_ROW,
                        xq0, IN);
                    u28[(uint64_t)e * MID + r] = mb_iq2_xxs_q8k(
                        u8 + (uint64_t)e * GATE_EXP + (uint64_t)r * GATE_ROW,
                        xq0, IN);
                }
            /* (a) par FP32 (deixa o mid f32 em moa) */
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(pp28, &p28, sizeof(p28), MID / 8u, 1u, NEXP))
                exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            /* (b) par Q8K M=1 + validação vs oráculo (também deixa o mid
             * f32 em moa para o sum6 abaixo) */
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(pq28, &p28q, sizeof(p28q), MID / 8u, 1u, NEXP))
                exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            memcpy(gr32, gout, (uint64_t)NEXP * MID * 4u);
            memcpy(ur32, uout, (uint64_t)NEXP * MID * 4u);
            {
                double mg = 0.0, mu = 0.0;
                for (uint64_t i = 0; i < (uint64_t)NEXP * MID; i++) {
                    const double dg = fabs(g28[i] - gr32[i]) /
                                      (fabs(g28[i]) > 1e-3 ? fabs(g28[i]) : 1e-3);
                    const double du = fabs(u28[i] - ur32[i]) /
                                      (fabs(u28[i]) > 1e-3 ? fabs(u28[i]) : 1e-3);
                    if (dg > mg) mg = dg;
                    if (du > mu) mu = du;
                }
                printf("M28 par Q8K M=1 vs oraculo CPU : gate max_rel=%.3e up max_rel=%.3e\n",
                       mg, mu);
            }
            /* (c) sum6 FP32 sobre o mid do par Q8K; (d) quantiza esse mid +
             * sum6 Q8K (as duas etapas do caminho Q8K denso) */
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(ps28, &s28, sizeof(s28), OUT / 8u, 1u, 1u))
                exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(pqt, qp28, sizeof(qp28), NB_MID, NEXP, 1))
                exit(1);
            if (!ds4_vk_dispatch(sq28, &s28q, sizeof(s28q), OUT / 16u, 1u, 1u))
                exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            const int N28 = 15;
            double a28[32], b28[32], c28[32], d28[32];
            for (int it = 0; it < N28; it++) {
                double t0 = now_ms();
                if (!ds4_vk_begin_cb()) exit(1);
                if (!ds4_vk_dispatch(pp28, &p28, sizeof(p28), MID / 8u, 1u, NEXP))
                    exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                a28[it] = now_ms() - t0;
            }
            for (int it = 0; it < N28; it++) {
                double t0 = now_ms();
                if (!ds4_vk_begin_cb()) exit(1);
                if (!ds4_vk_dispatch(pq28, &p28q, sizeof(p28q), MID / 8u, 1u,
                                     NEXP))
                    exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                b28[it] = now_ms() - t0;
            }
            for (int it = 0; it < N28; it++) {
                double t0 = now_ms();
                if (!ds4_vk_begin_cb()) exit(1);
                if (!ds4_vk_dispatch(ps28, &s28, sizeof(s28), OUT / 8u, 1u, 1u))
                    exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                c28[it] = now_ms() - t0;
            }
            for (int it = 0; it < N28; it++) {
                double t0 = now_ms();
                if (!ds4_vk_begin_cb()) exit(1);
                if (!ds4_vk_dispatch(pqt, qp28, sizeof(qp28), NB_MID, NEXP, 1))
                    exit(1);
                if (!ds4_vk_dispatch(sq28, &s28q, sizeof(s28q), OUT / 16u, 1u,
                                     1u))
                    exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                d28[it] = now_ms() - t0;
            }
            const double ma28 = median(a28, N28), mb28 = median(b28, N28);
            const double mc28 = median(c28, N28), md28 = median(d28, N28);
            printf("M28 M=1 (6 experts): par FP32 %.3f ms | par Q8K M1 %.3f ms (%.2fx)\n",
                   ma28, mb28, ma28 / mb28);
            printf("M28 M=1 (6 experts): sum6 FP32 %.3f ms | sum6 Q8K+quant %.3f ms (%.2fx)\n",
                   mc28, md28, mc28 / md28);
            printf("M28 M=1 (6 experts): expert FP32 %.3f ms | expert Q8K %.3f ms (%.2fx)\n",
                   ma28 + mc28, mb28 + md28, (ma28 + mc28) / (mb28 + md28));
            /* (e) M29: probe de leitura pura dos MESMOS bytes de peso (sem
             * decode/dot) para separar ALU de padrão de acesso. */
            {
                typedef struct {
                    uint64_t gate_base, up_base, selected, dst;
                    uint32_t nb01, nb02, ne02;
                    int32_t tp_base, tp_count;
                } m29_args; /* 52 B */
                void *rd29 = NULL;
                if (!ds4_vk_span_alloc(&rd29, 6u * 1024u * 4u, false)) return 1;
                const uint64_t rda = ds4_vk_addr_of(rd29);
                m29_args r29 = { .gate_base = ga, .up_base = ua,
                                 .selected = sa, .dst = rda,
                                 .nb01 = GATE_ROW, .nb02 = GATE_EXP,
                                 .ne02 = NEXP, .tp_base = 0, .tp_count = 0 };
                VkPipeline pr29 = ds4_vk_pipeline_get(vk_mb_moe_read_spv,
                                                      vk_mb_moe_read_spv_len, NULL);
                if (!pr29) return 1;
                double e29[32];
                for (int it = 0; it < N28; it++) {
                    double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    if (!ds4_vk_dispatch(pr29, &r29, sizeof(r29), MID / 8u,
                                         1u, NEXP))
                        exit(1);
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    e29[it] = now_ms() - t0;
                }
                const double me29 = median(e29, N28);
                const double mbytes = (double)NEXP * 2.0 * MID * GATE_ROW / 1e9;
                /* (f) variante AB (cargas uvec4 de pesos + vec4 de x) no M=1 */
            {
                VkPipeline ppab = ds4_vk_pipeline_get(vk_moe_pair_swiglu_ab_spv,
                                                      vk_moe_pair_swiglu_ab_spv_len, NULL);
                VkPipeline psab = ds4_vk_pipeline_get(vk_moe_sum6_ab_spv,
                                                      vk_moe_sum6_ab_spv_len, NULL);
                if (!ppab || !psab) return 1;
                m28_sum_args sab = s28;
                sab.mid_raw = moa;
                double f28[32], g28b[32];
                for (int it = 0; it < N28; it++) {
                    double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    if (!ds4_vk_dispatch(ppab, &p28, sizeof(p28), MID / 8u, 1u,
                                         NEXP))
                        exit(1);
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    f28[it] = now_ms() - t0;
                }
                for (int it = 0; it < N28; it++) {
                    double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    if (!ds4_vk_dispatch(psab, &sab, sizeof(sab), OUT / 8u, 1u,
                                         1u))
                        exit(1);
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    g28b[it] = now_ms() - t0;
                }
                const double mfab = median(f28, N28), msab = median(g28b, N28);
                printf("M28 AB (uvec4) M=1: par AB %.3f ms (%.2fx vs OT-3) | sum6 AB %.3f ms (%.2fx)\n",
                       mfab, ma28 / mfab, msab, mc28 / msab);
            }
            printf("M29 leitura pura de pesos (6 experts): %.3f ms = "
                       "%.1f GB/s (%.1fMB); par FP32 %.1f GB/s\n",
                       me29, mbytes / (me29 / 1000.0), mbytes * 1000.0,
                       mbytes / (ma28 / 1000.0));
                ds4_vk_span_release(rd29);
            }
            free(g28); free(u28); free(gr32); free(ur32);
        }

        free(xq_cpu);
        if (getenv("DS4_MB_M28_ONLY") || getenv("DS4_MB_M14_ONLY"))
            goto mb_done;
        ds4_vk_span_release(gate); ds4_vk_span_release(up);
        ds4_vk_span_release(down); ds4_vk_span_release(x);
        ds4_vk_span_release(xq); ds4_vk_span_release(mid_ref);
        ds4_vk_span_release(mid_gpu); ds4_vk_span_release(midq_cpu);
        ds4_vk_span_release(midq_gpu); ds4_vk_span_release(gout);
        ds4_vk_span_release(uout); ds4_vk_span_release(mout);
        ds4_vk_span_release(out_ref); ds4_vk_span_release(out_gpu);
        ds4_vk_span_release(sel); ds4_vk_span_release(wgt);
        ds4_vk_span_release(entries); ds4_vk_span_release(offsets);
        ds4_vk_span_release(te); ds4_vk_span_release(te0);
        ds4_vk_span_release(tcnt);
        ds4_vk_span_release(te4); ds4_vk_span_release(te04);
        ds4_vk_span_release(tcnt4);
    }

    /* M10: P6.6 cooperative-matrix probe — f16 16x16x16 MFMA GEMM
     * throughput vs the plain-FMA baseline at the same shape, the
     * question behind the attention coopmat idea (plan_ot.md §6).
     * One wave per workgroup, 2048 workgroups, iters tile muls each,
     * tile fixed per workgroup (A/B hot in L1 -> ALU-bound);
     * A = B = 1.0 so C = 16.0 per element (f16 0x4C00; the harness
     * validates 8 f16s of workgroup 0's tile). */
    if (g_vk.has_coopmat) {
        /* Rank 13: enumera as configurações de cooperative matrix do device
         * (prova de tipo/precisão antes de projetar o kernel).  int8 x int8
         * -> int32 seria o ideal (pesos Q8 direto, sem expandir para f16). */
        {
            PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR pfn =
                (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
                vkGetInstanceProcAddr(g_vk.instance,
                    "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
            if (pfn) {
                uint32_t ncfg = 0;
                if (pfn(g_vk.phys, &ncfg, NULL) == VK_SUCCESS && ncfg > 0) {
                    VkCooperativeMatrixPropertiesKHR *cfg =
                        calloc(ncfg, sizeof(*cfg));
                    if (cfg) {
                        for (uint32_t i = 0; i < ncfg; i++)
                            cfg[i].sType =
                                VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                        if (pfn(g_vk.phys, &ncfg, cfg) == VK_SUCCESS) {
                            printf("coopmat configs: %u\n", ncfg);
                            for (uint32_t i = 0; i < ncfg; i++)
                                printf("  M=%u N=%u K=%u A=%d B=%d C=%d "
                                       "R=%d scope=%d sat=%d\n",
                                       cfg[i].MSize, cfg[i].NSize,
                                       cfg[i].KSize,
                                       (int)cfg[i].AType, (int)cfg[i].BType,
                                       (int)cfg[i].CType,
                                       (int)cfg[i].ResultType,
                                       (int)cfg[i].scope,
                                       (int)cfg[i].saturatingAccumulation);
                        }
                        free(cfg);
                    }
                }
            }
        }
        const uint32_t TILES = 2048, ITERS = 256;
        void *ab = NULL, *bb = NULL, *cb = NULL;
        if (!ds4_vk_span_alloc(&ab, (uint64_t)TILES * 512, false)) return 1;
        if (!ds4_vk_span_alloc(&bb, (uint64_t)TILES * 512, false)) return 1;
        if (!ds4_vk_span_alloc(&cb, (uint64_t)TILES * 512, false)) return 1;
        /* f16 1.0 = 0x3C00 */
        memset(ab, 0x00, (uint64_t)TILES * 512);
        memset(bb, 0x00, (uint64_t)TILES * 512);
        for (uint32_t i = 0; i < (uint32_t)((uint64_t)TILES * 256); i++) {
            ((uint16_t *)ab)[i] = 0x3C00u;
            ((uint16_t *)bb)[i] = 0x3C00u;
        }
        memset(cb, 0x00, (uint64_t)TILES * 512);
        const uint64_t aa = ds4_vk_addr_of(ab), ba = ds4_vk_addr_of(bb);
        const uint64_t ca = ds4_vk_addr_of(cb);
        uint8_t pc_[32];
        memcpy(pc_ + 0, &aa, 8); memcpy(pc_ + 8, &ba, 8);
        memcpy(pc_ + 16, &ca, 8);
        uint32_t pv[2];
        pv[0] = TILES; pv[1] = ITERS;
        memcpy(pc_ + 24, pv, 8);
        VkPipeline pcm = ds4_vk_pipeline_get(vk_mb_coopmat_spv,
                                             vk_mb_coopmat_spv_len, NULL);
        VkPipeline pfma = ds4_vk_pipeline_get(vk_mb_coopmat_fma_spv,
                                              vk_mb_coopmat_fma_spv_len, NULL);
        if (!pcm || !pfma) return 1;
        const int N = 21;
        double tc[64], tf[64];
        for (int it = 0; it < N; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(pcm, pc_, 32, TILES, 1, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            tc[it] = now_ms() - t0;
        }
        for (int it = 0; it < N; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(pfma, pc_, 32, TILES, 1, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            tf[it] = now_ms() - t0;
        }
        const double mc = median(tc, N), mf = median(tf, N);
        const double flops = (double)TILES * ITERS * 16.0 * 16.0 * 16.0 * 2.0;
        /* validate the coopmat result: workgroup 0's tile = 16.0
         * (f16 16.0 = 0x4C00; the tile index is now wg, hot in L1) */
        uint16_t chk[8];
        memcpy(chk, (const uint8_t *)cb, 16);
        int bad = 0;
        for (int i = 0; i < 8; i++)
            if (chk[i] != 0x4C00u) bad++;
        if (bad)
            printf("  coopmat checksum got: %04x %04x %04x %04x %04x %04x %04x %04x (exp 4c00)\n",
                   chk[0], chk[1], chk[2], chk[3],
                   chk[4], chk[5], chk[6], chk[7]);
        printf("coopmat f16 16x16x16 (%u wg x %u iters) : %8.3f ms (%.0f GFLOP/s) %s\n",
               TILES, ITERS, mc, flops / mc / 1e6,
               bad ? "CHECKSUM FAIL" : "checksum ok");
        printf("coopmat fma baseline (same shape)     : %8.3f ms (%.0f GFLOP/s)  %+.1f%%\n",
               mf, flops / mf / 1e6, 100.0 * (mf - mc) / mc);
        ds4_vk_span_release(ab); ds4_vk_span_release(bb);
        ds4_vk_span_release(cb);
    } else {
        printf("coopmat: device reports no VK_KHR_cooperative_matrix\n");
    }

    mb_m15:;
    /* M15 (rank 13): GEMM coopmat f16 nas shapes reais do dense Q8.
     * Pesos e ativações vêm da memória (streaming real, diferente do probe
     * M10 hot em L1).  A = 1.0; B[n][k] = 1 se (k%16) <= (n%16), então
     * C[m][n] = (n%16+1)*(in/16) — valida o layout (pega transposição). */
    if (g_vk.has_coopmat) {
        const struct { uint32_t in, out; const char *name; } shapes15[] = {
            { 4096, 1024, "q_a 4096->1024" },
            { 1024, 32768, "q_b 1024->32768" },
            { 8192, 4096, "out_b 8192->4096" },
        };
        const uint32_t NTOK = getenv("DS4_MB_M15_TOK")
            ? (uint32_t)atoi(getenv("DS4_MB_M15_TOK")) : 1024u;
        VkPipeline pg = ds4_vk_pipeline_get(vk_mb_coopmat_gemm_spv,
                                            vk_mb_coopmat_gemm_spv_len, NULL);
        if (pg) {
            for (size_t s = 0; s < sizeof(shapes15)/sizeof(shapes15[0]); s++) {
                const uint32_t in = shapes15[s].in, out = shapes15[s].out;
                const uint64_t wb = (uint64_t)out * in * 2u;
                const uint64_t xb = (uint64_t)NTOK * in * 2u;
                const uint64_t cb = (uint64_t)NTOK * out * 4u;
                void *w = NULL, *x = NULL, *dst = NULL;
                if (!ds4_vk_span_alloc(&w, wb, false)) return 1;
                if (!ds4_vk_span_alloc(&x, xb, false)) return 1;
                if (!ds4_vk_span_alloc(&dst, cb, false)) return 1;
                for (uint64_t i = 0; i < wb / 2u; i++)
                    ((uint16_t *)w)[i] = 0x3C00u;
                for (uint32_t n = 0; n < NTOK; n++)
                    for (uint32_t k = 0; k < in; k++)
                        ((uint16_t *)x)[(uint64_t)n * in + k] =
                            ((k % 16u) <= (n % 16u)) ? 0x3C00u : 0x0000u;
                memset(dst, 0, cb);
                const uint64_t wa = ds4_vk_addr_of(w);
                const uint64_t xa = ds4_vk_addr_of(x);
                const uint64_t da = ds4_vk_addr_of(dst);
                uint8_t pc15[40];
                memcpy(pc15 + 0, &wa, 8); memcpy(pc15 + 8, &xa, 8);
                memcpy(pc15 + 16, &da, 8);
                uint32_t pv15[4] = { in, out, NTOK, 0u };
                memcpy(pc15 + 24, pv15, 16);
                const int N15 = 15;
                double tv[32];
                for (int it = 0; it < N15; it++) {
                    double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    if (!ds4_vk_dispatch(pg, pc15, 40, (out + 15u) / 16u,
                                         (NTOK + 63u) / 64u, 1)) exit(1);
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    tv[it] = now_ms() - t0;
                }
                const double m = median(tv, N15);
                const double fl =
                    2.0 * (double)in * (double)out * (double)NTOK;
                int bad = 0;
                for (uint32_t n = 0; n < 16u && n < NTOK; n++) {
                    const float exp = (float)((n % 16u) + 1u) *
                                      (float)(in / 16u);
                    const float got = ((float *)dst)[(uint64_t)n * out + 3u];
                    if (fabsf(got - exp) > 1e-3f * exp) bad++;
                }
                printf("coopmat gemm %-18s n_tok=%u : %8.3f ms "
                       "(%.0f GFLOP/s) %s\n",
                       shapes15[s].name, NTOK, m, fl / m / 1e6,
                       bad ? "LAYOUT FAIL" : "layout ok");
                ds4_vk_span_release(w); ds4_vk_span_release(x);
                ds4_vk_span_release(dst);
            }
        }
    }

    /* M15b (rank 13): layout agrupado/strided do shader de PRODUÇÃO
     * (output_a).  A = 1.0 em todos os grupos; B[n][g*GD+k] = 1 se
     * (k%16) <= ((n+g)%16); então C[n][g*R+m] = ((n+g)%16+1)*(GD/16)
     * para todo m.  Cada grupo tem um resultado diferente, o que pega
     * leitura/escrita com stride errado. */
    if (g_vk.has_coopmat) {
        const uint32_t GD = 4096, R = 1024, NG = 8, NTOK = 64;
        const uint64_t wb = (uint64_t)NG * R * GD * 2u;
        const uint64_t xb = (uint64_t)NTOK * NG * GD * 2u;
        const uint64_t cb = (uint64_t)NTOK * NG * R * 4u;
        void *w = NULL, *x = NULL, *dst = NULL;
        if (!ds4_vk_span_alloc(&w, wb, false)) return 1;
        if (!ds4_vk_span_alloc(&x, xb, false)) return 1;
        if (!ds4_vk_span_alloc(&dst, cb, false)) return 1;
        for (uint64_t i = 0; i < wb / 2u; i++) ((uint16_t *)w)[i] = 0x3C00u;
        for (uint32_t n = 0; n < NTOK; n++)
            for (uint32_t g = 0; g < NG; g++)
                for (uint32_t k = 0; k < GD; k++)
                    ((uint16_t *)x)[((uint64_t)n * NG + g) * GD + k] =
                        ((k % 16u) <= ((n + g) % 16u)) ? 0x3C00u : 0x0000u;
        memset(dst, 0, cb);
        const uint64_t wa = ds4_vk_addr_of(w);
        const uint64_t xa = ds4_vk_addr_of(x);
        const uint64_t da = ds4_vk_addr_of(dst);
        VkPipeline pg = ds4_vk_pipeline_get(vk_matvec_q8_0_coopmat_spv,
                                            vk_matvec_q8_0_coopmat_spv_len,
                                            NULL);
        if (pg) {
            for (uint32_t g = 0; g < NG; g++) {
                uint8_t pcg[56];
                memset(pcg, 0, sizeof(pcg));
                uint64_t a = wa + (uint64_t)g * R * GD * 2u;
                uint64_t b = xa + (uint64_t)g * GD * 2u;
                uint64_t c = da + (uint64_t)g * R * 4u;
                memcpy(pcg + 0, &a, 8); memcpy(pcg + 8, &b, 8);
                memcpy(pcg + 16, &c, 8);
                uint32_t v[8] = { GD, R, NTOK, (uint32_t)((uint64_t)NG * GD),
                                  (uint32_t)((uint64_t)NG * R), 0u, 0u, 0u };
                memcpy(pcg + 24, v, 32);
                if (!ds4_vk_begin_cb()) exit(1);
                if (!ds4_vk_dispatch(pg, pcg, sizeof(pcg), R / 16u,
                                     (NTOK + 63u) / 64u, 1)) exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
            }
            int bad = 0;
            for (uint32_t n = 0; n < NTOK; n++)
                for (uint32_t g = 0; g < NG; g++) {
                    const float exp = (float)(((n + g) % 16u) + 1u) *
                                      (float)(GD / 16u);
                    const float got = ((float *)dst)[(uint64_t)n * (NG * R) +
                                                     g * R + 3u];
                    if (fabsf(got - exp) > 1e-3f * exp) {
                        if (bad < 3)
                            printf("  M15b bad n=%u g=%u got=%.1f exp=%.1f\n",
                                   n, g, got, exp);
                        bad++;
                    }
                }
            printf("coopmat grouped/strided (NG=%u R=%u GD=%u NT=%u): %s "
                   "(%d/%d)\n", NG, R, GD, NTOK,
                   bad ? "LAYOUT FAIL" : "layout ok", bad, NG * NTOK);
        }
        ds4_vk_span_release(w); ds4_vk_span_release(x);
        ds4_vk_span_release(dst);
    }

    mb_m16:;
    /* M16 (2026-09-23, medição): teto coopmat f16 para as duas metades GEMM
     * da atenção prefill no shape real (n_q=2048, 64 heads, hd=512, 128 raw
     * + 512 comp = 640 chaves).  A = Q/P, B = K/V; S/P passam por memória
     * (sem fusão/softmax), então o número é o TETO otimista de uma
     * flash-attention coopmat.  Compara com os kernels de produção (tiled e
     * denso) na mesma shape: se o teto das duas GEMMs não for bem menor que
     * a atenção completa, integrar não compensa. */
    if (g_vk.has_coopmat) {
        const uint32_t NQ = 2048, NH = 64, HD = 512, NKV = 128, NC = 512;
        const uint64_t M = (uint64_t)NQ * NH;   /* queries x heads */
        const uint32_t NKEYS = NKV + NC;        /* 640 chaves */
        const uint64_t qb16 = M * HD * 2u;
        const uint64_t kb16 = (uint64_t)NKEYS * HD * 2u;
        const uint64_t sb32 = M * NKEYS * 4u;
        const uint64_t pb16 = M * NKEYS * 2u;
        const uint64_t ob32 = M * HD * 4u;
        void *q16 = NULL, *k16 = NULL, *v16 = NULL;
        void *s32 = NULL, *p16 = NULL, *o32 = NULL;
        if (!ds4_vk_span_alloc(&q16, qb16, false)) return 1;
        if (!ds4_vk_span_alloc(&k16, kb16, false)) return 1;
        if (!ds4_vk_span_alloc(&v16, kb16, false)) return 1;
        if (!ds4_vk_span_alloc(&s32, sb32, false)) return 1;
        if (!ds4_vk_span_alloc(&p16, pb16, false)) return 1;
        if (!ds4_vk_span_alloc(&o32, ob32, false)) return 1;
        memset(q16, 0x3c, qb16); memset(k16, 0x3c, kb16);
        memset(v16, 0x3c, kb16); memset(s32, 0, sb32);
        memset(p16, 0x3c, pb16); memset(o32, 0, ob32);
        VkPipeline pg = ds4_vk_pipeline_get(vk_mb_attn_gemm_spv,
                                            vk_mb_attn_gemm_spv_len, NULL);
        if (pg) {
            const uint64_t aa[2] = { ds4_vk_addr_of(q16), ds4_vk_addr_of(p16) };
            const uint64_t bb[2] = { ds4_vk_addr_of(k16), ds4_vk_addr_of(v16) };
            const uint64_t cc[2] = { ds4_vk_addr_of(s32), ds4_vk_addr_of(o32) };
            const uint32_t in_dims[2] = { HD, NKEYS };
            const uint32_t out_dims[2] = { NKEYS, HD };
            const char *names[2] = { "QK^T", "PV" };
            for (int mode = 0; mode < 2; mode++) {
                uint8_t pc16[40];
                memcpy(pc16 + 0, &aa[mode], 8);
                memcpy(pc16 + 8, &bb[mode], 8);
                memcpy(pc16 + 16, &cc[mode], 8);
                uint32_t v[4] = { in_dims[mode], out_dims[mode],
                                  (uint32_t)M, (uint32_t)mode };
                memcpy(pc16 + 24, v, 16);
                const int N16 = 9;
                double tv[32];
                for (int it = 0; it < N16; it++) {
                    double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    if (!ds4_vk_dispatch(pg, pc16, 40,
                                         (out_dims[mode] + 15u) / 16u,
                                         (uint32_t)((M + 63u) / 64u), 1))
                        exit(1);
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    tv[it] = now_ms() - t0;
                }
                const double m = median(tv, N16);
                const double fl = 2.0 * (double)M * in_dims[mode] * out_dims[mode];
                printf("coopmat attn %-4s M=%llu K=%u N=%u : %8.3f ms "
                       "(%.0f GFLOP/s)\n", names[mode],
                       (unsigned long long)M, in_dims[mode], out_dims[mode],
                       m, fl / m / 1e6);
            }
        }
        ds4_vk_span_release(q16); ds4_vk_span_release(k16);
        ds4_vk_span_release(v16); ds4_vk_span_release(s32);
        ds4_vk_span_release(p16); ds4_vk_span_release(o32);
    }

    mb_m17:;
    /* M17 (2026-09-23): protótipo de flash-attention coopmat (WMMA f16
     * 16x16x16) no shape real do DeepSeek MLA: n_q=2048, 64 heads,
     * hd=512, 128 chaves raw + 512 comprimidas, causal+janela/visibilidade,
     * sink, top-k indexado e cmask aditivo.  Mesmos dados para o protótipo
     * e para a atenção de produção (tiled = referência, denso = segunda
     * referência).  O protótipo lê o raw já convertido para f16
     * (vk_qwen_f32_to_f16, medido à parte).
     * Envs: DS4_MB_M17_COMP_ONLY=1 (só comp, sem raw)
     *       DS4_MB_M17_WINDOW=<n>   (janela raw)
     *       DS4_MB_M17_NQ=<n>       (cauda: n_q não múltiplo de 16)
     *       DS4_MB_M17_TOPK=1       (IDs indexados no cmask)
     *       DS4_MB_M17_CMASK=1      (bias aditivo no cmask) */
    {
        const uint32_t NQMAX = 2048, NH = 64, HD = 512;
        const uint32_t NQ = getenv("DS4_MB_M17_NQ")
            ? (uint32_t)atoi(getenv("DS4_MB_M17_NQ")) : NQMAX;
        const uint32_t NKV = getenv("DS4_MB_M17_NKV")
            ? (uint32_t)atoi(getenv("DS4_MB_M17_NKV")) : 128u;
        const uint32_t NC = getenv("DS4_MB_M17_NC")
            ? (uint32_t)atoi(getenv("DS4_MB_M17_NC")) : 512u;
        const int comp_only = getenv("DS4_MB_M17_COMP_ONLY") != NULL;
        const int use_topk = getenv("DS4_MB_M17_TOPK") != NULL;
        const int use_cmask = getenv("DS4_MB_M17_CMASK") != NULL;
        /* produção Vulkan usa cache comprimido f32 (DS4_GPU_ATTN_COMP_CACHE_F16=0):
         * este modo converte f32->f16 à parte (custo medido junto do cm). */
        const int comp_f32 = getenv("DS4_MB_M17_COMP_F32") != NULL;
        const uint32_t TOPK = 256u;
        const uint32_t POS0 = getenv("DS4_MB_M17_POS0")
            ? (uint32_t)atoi(getenv("DS4_MB_M17_POS0"))
            : (comp_only ? 4096u : 512u);
        const uint32_t FIRST_KPOS = getenv("DS4_MB_M17_FIRST_KPOS")
            ? (uint32_t)atoi(getenv("DS4_MB_M17_FIRST_KPOS"))
            : (comp_only ? 0x40000000u : 384u);
        const uint32_t RATIO = use_topk ? TOPK
            : (getenv("DS4_MB_M17_RATIO")
                   ? (uint32_t)atoi(getenv("DS4_MB_M17_RATIO"))
                   : (comp_only ? 0u : 4u));
        const uint32_t WINDOW = getenv("DS4_MB_M17_WINDOW")
            ? (uint32_t)atoi(getenv("DS4_MB_M17_WINDOW")) : 0u;
        /* A11: validate the env dimensions before the harness can shoot
         * itself (pool[512] is indexed by NC, the CPU ref reads NQ-8, the
         * cmask buffer is NQMAX x NC). */
        if (NQ < 8u || NQ > NQMAX || NC == 0u || NC > 512u ||
            (use_topk && TOPK > NC)) {
            fprintf(stderr, "M17: invalid dims NQ=%u (8..%u) NC=%u (1..512)"
                            " TOPK=%u\n", NQ, NQMAX, NC, TOPK);
            return 1;
        }
        void *q = NULL, *raw = NULL, *raw16 = NULL, *comp = NULL;
        void *comp16 = NULL, *sink = NULL, *cmask = NULL;
        void *dref = NULL, *dcm = NULL, *ddense = NULL;
        const uint64_t qb = (uint64_t)NQ * NH * HD * 4u;
        const uint64_t rb = (uint64_t)NKV * HD * 4u;
        const uint64_t r16b = (uint64_t)(NKV + 16u) * HD * 2u;
        const uint64_t cb = (uint64_t)(NC + 16u) * HD * 2u;
        const uint64_t db = (uint64_t)NQ * NH * HD * 4u;
        if (!ds4_vk_span_alloc(&q, qb, false)) return 1;
        if (!ds4_vk_span_alloc(&raw, rb, false)) return 1;
        if (!ds4_vk_span_alloc(&raw16, r16b, false)) return 1;
        if (!ds4_vk_span_alloc(&comp, comp_f32 ? cb * 2u : cb, false))
            return 1;
        if (comp_f32 && !ds4_vk_span_alloc(&comp16, cb, false)) return 1;
        if (!ds4_vk_span_alloc(&sink, (uint64_t)NH * 4u, false)) return 1;
        if (!ds4_vk_span_alloc(&cmask,
                               (uint64_t)NQMAX * (NC ? NC : 1u) * 4u, false))
            return 1;
        if (!ds4_vk_span_alloc(&dref, db, false)) return 1;
        if (!ds4_vk_span_alloc(&dcm, db, false)) return 1;
        if (!ds4_vk_span_alloc(&ddense, db, false)) return 1;
        memset(cmask, 0, (uint64_t)NQMAX * (NC ? NC : 1u) * 4u);
        /* A05: poison the padded key rows; the conversion below must zero
         * them (a masked score times a NaN V still poisons the PV
         * accumulator).  0x7e00 is an f16 NaN. */
        for (uint64_t i = 0; i < r16b / 2u; i++)
            ((uint16_t *)raw16)[i] = 0x7e00u;
        memset(comp, 0, comp_f32 ? cb * 2u : cb);
        if (comp16)
            for (uint64_t i = 0; i < cb / 2u; i++)
                ((uint16_t *)comp16)[i] = 0x7e00u;
        mb_fill_rand_f32(q, (uint64_t)NQ * NH * HD, 2.0f, 1u);
        mb_fill_rand_f32(raw, (uint64_t)NKV * HD, 2.0f, 2u);
        if (comp_f32)
            mb_fill_rand_f32(comp, (uint64_t)NC * HD, 2.0f, 3u);
        else
            mb_fill_rand_f16(comp, (uint64_t)NC * HD, 2.0f, 3u);
        mb_fill_rand_f32(sink, NH, 2.0f, 4u);
        if (use_topk) {
            /* listas ascendentes de TOPK ids distintos por query */
            int32_t *ids = (int32_t *)cmask;
            uint32_t pool[512];
            for (uint32_t r = 0; r < NQ; r++) {
                uint32_t s = 0x9e3779b9u ^ (r * 2654435761u);
                for (uint32_t i = 0; i < NC; i++) pool[i] = i;
                for (uint32_t i = 0; i < TOPK; i++) {
                    s = s * 1664525u + 1013904223u;
                    const uint32_t j = i + (s >> 8) % (NC - i);
                    const uint32_t t = pool[i];
                    pool[i] = pool[j];
                    pool[j] = t;
                }
                for (uint32_t i = 1; i < TOPK; i++) {
                    const uint32_t v = pool[i];
                    uint32_t j = i;
                    while (j > 0 && pool[j - 1] > v) {
                        pool[j] = pool[j - 1];
                        j--;
                    }
                    pool[j] = v;
                }
                for (uint32_t i = 0; i < TOPK; i++)
                    ids[(uint64_t)r * TOPK + i] = (int32_t)pool[i];
            }
        } else if (use_cmask) {
            mb_fill_rand_f32(cmask, (uint64_t)NQ * NC, 1.0f, 5u);
        }
        memset(dref, 0, db); memset(dcm, 0, db); memset(ddense, 0, db);
        const uint64_t qa = ds4_vk_addr_of(q), ra = ds4_vk_addr_of(raw);
        const uint64_t r16a = ds4_vk_addr_of(raw16);
        const uint64_t ca = ds4_vk_addr_of(comp), sa = ds4_vk_addr_of(sink);
        const uint64_t c16a = comp16 ? ds4_vk_addr_of(comp16) : ca;
        const uint64_t cma = ds4_vk_addr_of(cmask);
        (void)cma;
        const uint64_t da = ds4_vk_addr_of(dref);
        const uint64_t dca = ds4_vk_addr_of(dcm);
        const uint64_t dda = ds4_vk_addr_of(ddense);
        /* raw f32 -> f16 (mesma conversão RNE do kernel de produção),
         * com a cauda padded zerada no mesmo dispatch (A05). */
        {
            const uint32_t raw_pad = (NKV + 15u) & ~15u;
            const uint32_t comp_pad = (NC + 15u) & ~15u;
            VkPipeline pcv = ds4_vk_pipeline_get_named(
                vk_qwen_f32_to_f16_spv, vk_qwen_f32_to_f16_spv_len, NULL,
                "vk_qwen_f32_to_f16_spv");
            if (!pcv) return 1;
            uint8_t cv[48];
            memset(cv, 0, sizeof(cv));
            memcpy(cv + 0, &ra, 8); memcpy(cv + 8, &r16a, 8);
            uint32_t v2[4] = { HD, 1u, NKV, raw_pad };
            memcpy(cv + 16, v2, 16);
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(pcv, cv, sizeof(cv), HD / 2u / 256u,
                                 raw_pad, 1))
                exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            if (comp_f32) {
                memcpy(cv + 0, &ca, 8); memcpy(cv + 8, &c16a, 8);
                uint32_t v3[4] = { HD, 1u, NC, comp_pad };
                memcpy(cv + 16, v3, 16);
                if (!ds4_vk_begin_cb()) exit(1);
                if (!ds4_vk_dispatch(pcv, cv, sizeof(cv), HD / 2u / 256u,
                                     comp_pad, 1))
                    exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
            }
        }
        printf("M17 addrs: q=%llx raw=%llx raw16=%llx comp=%llx comp16=%llx "
               "cmask=%llx sink=%llx dst=%llx\n",
               (unsigned long long)qa, (unsigned long long)ra,
               (unsigned long long)r16a, (unsigned long long)ca,
               (unsigned long long)c16a, (unsigned long long)cma,
               (unsigned long long)sa, (unsigned long long)da);
        VkPipeline pt = ds4_vk_pipeline_get(vk_attn_prefill_tiled_spv,
                                            vk_attn_prefill_tiled_spv_len,
                                            NULL);
        VkPipeline pdd = ds4_vk_pipeline_get(vk_attn_prefill_spv,
                                             vk_attn_prefill_spv_len, NULL);
        VkPipeline pcm = ds4_vk_pipeline_get(vk_attn_prefill_cm_spv,
                                             vk_attn_prefill_cm_spv_len,
                                             NULL);
        if (!pt || !pdd || !pcm) return 1;
        uint8_t pa[128];
        memset(pa, 0, sizeof(pa));
        memcpy(pa + 0, &qa, 8); memcpy(pa + 8, &ra, 8);
        memcpy(pa + 16, &ca, 8); memcpy(pa + 24, &ca, 8);
        memcpy(pa + 32, &cma, 8); memcpy(pa + 40, &sa, 8);
        memcpy(pa + 48, &da, 8);
        const uint32_t flags = 2u | (comp_f32 ? 0u : 8u) |
                               (use_topk ? 16u : 0u) |
                               (use_cmask ? 4u : 0u);
        uint32_t av[12] = { NQ, POS0, FIRST_KPOS, NKV, NC, WINDOW, RATIO,
                            flags, NH, HD, NKV, 0u };
        memcpy(pa + 56, av, 48);
        const float scale = 1.0f / sqrtf((float)HD);
        memcpy(pa + 104, &scale, 4);
        uint8_t pc_cm[128], pc_dn[128];
        memcpy(pc_cm, pa, 128); memcpy(pc_dn, pa, 128);
        memcpy(pc_cm + 16, &c16a, 8);
        memcpy(pc_cm + 24, &r16a, 8);   /* protótipo: comp32 = raw f16 */
        uint32_t avcm[12];
        memcpy(avcm, av, 48);
        avcm[7] = 2u | 8u | (use_topk ? 16u : 0u) |
                  (use_cmask ? 4u : 0u);
        memcpy(pc_cm + 56, avcm, 48);
        memcpy(pc_cm + 48, &dca, 8);
        memcpy(pc_dn + 48, &dda, 8);
        const int NR = 5;
        /* AUDIT-2026-10-10 §5 D2: mirror the production trim — without
         * top-k/cmask the visible compressed prefix is bounded by
         * (pos0+n_q)/ratio, so the F32->F16 conversion only needs that
         * span padded to 16 (the CM traversal is bounded by the union of
         * the per-query comp_hi computed inside the shader). */
        const uint32_t vis_cap =
            (use_topk || use_cmask || RATIO == 0u || POS0 < FIRST_KPOS)
                ? NC
                : (((POS0 + NQ) / RATIO) < NC ? (POS0 + NQ) / RATIO : NC);
        const uint32_t vis_pad = vis_cap ? ((vis_cap + 15u) & ~15u) : 0u;
        double tt[16], td[16], tc[16], tv[16];
        for (int it = 0; it < NR; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(pt, pa, 128, (NQ + 15u) / 16u, NH, 1))
                exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            tt[it] = now_ms() - t0;
        }
        for (int it = 0; it < NR; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(pdd, pc_dn, 128, NQ, NH, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            td[it] = now_ms() - t0;
        }
        for (int it = 0; it < NR; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (comp_f32) {
                VkPipeline pcv = ds4_vk_pipeline_get_named(
                    vk_qwen_f32_to_f16_spv, vk_qwen_f32_to_f16_spv_len,
                    NULL, "vk_qwen_f32_to_f16_spv");
                uint8_t cv[48];
                memset(cv, 0, sizeof(cv));
                memcpy(cv + 0, &ca, 8); memcpy(cv + 8, &c16a, 8);
                uint32_t v3[4] = { HD, 1u, vis_cap, vis_pad };
                memcpy(cv + 16, v3, 16);
                if (!ds4_vk_dispatch(pcv, cv, sizeof(cv), HD / 2u / 256u,
                                     vis_pad, 1))
                    exit(1);
            }
            if (!ds4_vk_dispatch(pcm, pc_cm, 128, (NQ + 15u) / 16u, NH, 1))
                exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            tc[it] = now_ms() - t0;
        }
        double tconv = 0.0;
        if (comp_f32) {
            VkPipeline pcv = ds4_vk_pipeline_get_named(
                vk_qwen_f32_to_f16_spv, vk_qwen_f32_to_f16_spv_len, NULL,
                "vk_qwen_f32_to_f16_spv");
            uint8_t cv[48];
            memset(cv, 0, sizeof(cv));
            memcpy(cv + 0, &ca, 8); memcpy(cv + 8, &c16a, 8);
            uint32_t v3[4] = { HD, 1u, vis_cap, vis_pad };
            memcpy(cv + 16, v3, 16);
            for (int it = 0; it < NR; it++) {
                double t0 = now_ms();
                if (!ds4_vk_begin_cb()) exit(1);
                if (!ds4_vk_dispatch(pcv, cv, sizeof(cv), HD / 2u / 256u,
                                     vis_pad, 1))
                    exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                tv[it] = now_ms() - t0;
            }
            tconv = median(tv, NR);
            printf("M17 conversao comp f32->f16 (%u vis %u pad%u x %u) : "
                   "%8.3f ms\n", NC, vis_cap, vis_pad, HD, tconv);
        }
        const double mt = median(tt, NR), md = median(td, NR);
        const double mc = median(tc, NR);
        uint64_t m17_bad = 0;
        double m17_mr = 0.0, m17_abs = 0.0, m17_rms = 0.0;
        printf("M17 attn n_q=%u %s%s%s%s: tiled %8.3f ms | denso "
               "%8.3f ms | coopmat %8.3f ms (%+.1f%% vs tiled)\n",
               NQ, comp_only ? "512c" : "128raw+512c",
               WINDOW ? " window" : "", use_topk ? " topk" : "",
               use_cmask ? " cmask" : "", mt, md, mc,
               100.0 * (mc - mt) / mt);
        {
            const float *a = (const float *)dref;
            const float *b = (const float *)ddense;
            double ma = 0.0, sq = 0.0;
            uint64_t n = (uint64_t)NQ * NH * HD;
            for (uint64_t i = 0; i < n; i++) {
                const double d = fabs((double)a[i] - (double)b[i]);
                if (d > ma) ma = d;
                sq += d * d;
            }
            printf("M17 ref tiled vs denso     : max_abs=%.3e rms=%.3e\n",
                   ma, sqrt(sq / (double)n));
        }
        {
            const float *a = (const float *)dref;
            const float *b = (const float *)dcm;
            double ma = 0.0, mr = 0.0, mr1 = 0.0, sq = 0.0, amax = 0.0;
            uint64_t bad = 0, n = (uint64_t)NQ * NH * HD;
            for (uint64_t i = 0; i < n; i++) {
                const double av = (double)a[i];
                const double bv = (double)b[i];
                if (!isfinite(bv)) bad++;
                const double d = fabs(av - bv);
                if (d > ma) ma = d;
                if (fabs(av) > amax) amax = fabs(av);
                if (fabs(av) > 1e-3) {
                    const double r = d / fabs(av);
                    if (r > mr) mr = r;
                }
                const double den1 = fabs(av) > 1.0 ? fabs(av) : 1.0;
                if (d / den1 > mr1) mr1 = d / den1;
                sq += d * d;
            }
            m17_bad = bad;
            m17_mr = mr1;
            m17_abs = ma;
            m17_rms = sqrt(sq / (double)n);
            printf("M17 coopmat vs tiled      : max_abs=%.3e max_rel=%.3e "
                   "(floor-1 %.3e) rms=%.3e ref_absmax=%.3f nonfinite=%llu\n",
                   ma, mr, mr1, m17_rms, amax,
                   (unsigned long long)bad);
        }
        /* CPU reference em algumas linhas: separa "kernel errado" de
         * "semântica do setup errada". */
        {
            const float *qf = (const float *)q;
            const uint16_t *kf = (const uint16_t *)(comp16 ? comp16 : comp);
            const uint16_t *rf = (const uint16_t *)raw16;
            const float *sf = (const float *)sink;
            const float *ref = (const float *)dref;
            const float *cm = (const float *)dcm;
            const int32_t *ids = (const int32_t *)cmask;
            const float *cbf = (const float *)cmask;
            for (int ri = 0; ri < 8; ri++) {
                const uint32_t qr = NQ - 8u + (uint32_t)ri, h = 0u;
                const uint32_t qpos = POS0 + qr;
                uint32_t raw_hi = 0u, raw_lo = 0u;
                int raw_any = 0;
                if (qpos >= FIRST_KPOS) {
                    raw_hi = qpos - FIRST_KPOS;
                    if (raw_hi >= NKV) raw_hi = NKV - 1u;
                    if (WINDOW != 0u && qpos >= WINDOW) {
                        const uint32_t lo = qpos - WINDOW + 1u;
                        if (lo > FIRST_KPOS) raw_lo = lo - FIRST_KPOS;
                    }
                    raw_any = raw_lo <= raw_hi;
                }
                int sel[512];
                for (uint32_t c = 0; c < NC; c++) sel[c] = 0;
                if (use_topk) {
                    for (uint32_t i = 0; i < TOPK; i++) {
                        const int32_t id = ids[(uint64_t)qr * TOPK + i];
                        if (id >= 0 && (uint32_t)id < NC) sel[id] = 1;
                    }
                } else {
                    uint32_t comp_hi = NC;
                    if (!use_cmask && RATIO != 0u) {
                        const uint32_t vis = (qpos + 1u) / RATIO;
                        if (vis < comp_hi) comp_hi = vis;
                    }
                    for (uint32_t c = 0; c < comp_hi; c++) sel[c] = 1;
                }
                float sc[128 + 512];
                float mx = sf[h];
                uint32_t nk = 0;
                for (uint32_t k = 0; k < NKV; k++) {
                    if (!(raw_any && k >= raw_lo && k <= raw_hi)) continue;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < HD; d++) {
                        const float qv = mb_f16_to_f32(mb_f32_to_f16(
                            qf[((uint64_t)qr * NH + h) * HD + d]));
                        dot += qv * mb_f16_to_f32(rf[(uint64_t)k * HD + d]);
                    }
                    sc[nk] = dot * scale;
                    if (sc[nk] > mx) mx = sc[nk];
                    nk++;
                }
                for (uint32_t c = 0; c < NC; c++) {
                    if (!sel[c]) continue;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < HD; d++) {
                        const float qv = mb_f16_to_f32(mb_f32_to_f16(
                            qf[((uint64_t)qr * NH + h) * HD + d]));
                        dot += qv * mb_f16_to_f32(kf[(uint64_t)c * HD + d]);
                    }
                    float s = dot * scale;
                    if (use_cmask)
                        s += mb_f16_to_f32(mb_f32_to_f16(
                            cbf[(uint64_t)qr * NC + c]));
                    sc[nk] = s;
                    if (sc[nk] > mx) mx = sc[nk];
                    nk++;
                }
                double l = exp((double)sf[h] - (double)mx);
                float o[8];
                for (int d = 0; d < 8; d++) o[d] = 0.0f;
                uint32_t idx = 0;
                for (uint32_t k = 0; k < NKV; k++) {
                    if (!(raw_any && k >= raw_lo && k <= raw_hi)) continue;
                    const double p = exp((double)sc[idx++] - (double)mx);
                    l += p;
                    for (int d = 0; d < 8; d++)
                        o[d] += (float)(p * (double)mb_f16_to_f32(
                                   rf[(uint64_t)k * HD + d]));
                }
                for (uint32_t c = 0; c < NC; c++) {
                    if (!sel[c]) continue;
                    const double p = exp((double)sc[idx++] - (double)mx);
                    l += p;
                    for (int d = 0; d < 8; d++)
                        o[d] += (float)(p * (double)mb_f16_to_f32(
                                   kf[(uint64_t)c * HD + d]));
                }
                double ea = 0.0, ec = 0.0;
                for (int d = 0; d < 8; d++) {
                    const double want = (double)o[d] / l;
                    const double dea = fabs(want -
                        (double)ref[((uint64_t)qr * NH + h) * HD + d]);
                    const double dec = fabs(want -
                        (double)cm[((uint64_t)qr * NH + h) * HD + d]);
                    if (dea > ea) ea = dea;
                    if (dec > ec) ec = dec;
                }
                printf("M17 cpu q=%u h=%u keys=%u max=%.4f: tiled_err=%.2e "
                       "cm_err=%.2e\n", qr, h, nk, mx, ea, ec);
            }
        }
        /* A11: the printed numbers are a gate with thresholds defined
         * before the test, not a log line.  Promotion of the kernel
         * requires nonfinite == 0, max_abs <= 1e-3, rms <= 1e-4 and a
         * floor-1 relative error within the attention parity bound
         * (the known-good drift is max_abs 4.1e-5 / rms 5.8e-6; a raw
         * per-element relative error is meaningless at 1e-3 scale). */
        {
            const uint64_t max_nonfinite = 0;
            const double max_abs = 1e-3, max_rms = 1e-4, max_rel = 5e-4;
            if (m17_bad > max_nonfinite) {
                fprintf(stderr, "M17 FAIL: nonfinite=%llu (limit %llu)\n",
                        (unsigned long long)m17_bad,
                        (unsigned long long)max_nonfinite);
                return 1;
            }
            if (!(m17_abs <= max_abs) || !(m17_rms <= max_rms) ||
                !(m17_mr < max_rel)) {
                fprintf(stderr, "M17 FAIL: max_abs=%.3e (limit %.0e) "
                                "rms=%.3e (limit %.0e) max_rel=%.3e "
                                "(limit %.0e)\n",
                        m17_abs, max_abs, m17_rms, max_rms, m17_mr,
                        max_rel);
                return 1;
            }
            printf("M17 gate: nonfinite=%llu max_abs=%.2e rms=%.2e "
                   "max_rel=%.2e OK\n",
                   (unsigned long long)m17_bad, m17_abs, m17_rms, m17_mr);
        }
        ds4_vk_span_release(q); ds4_vk_span_release(raw);
        ds4_vk_span_release(raw16); ds4_vk_span_release(comp);
        ds4_vk_span_release(sink); ds4_vk_span_release(cmask);
        ds4_vk_span_release(dref); ds4_vk_span_release(dcm);
        ds4_vk_span_release(ddense);
        /* M17_ONLY must stop here instead of also running the production
         * shape block below. */
        if (getenv("DS4_MB_M17_ONLY")) goto mb_done;
    }

    /* Produção na mesma shape: tiled (default) vs denso, mesma matemática
     * do M9 com n_q=2048 e C=640 (K/V compartilhados por head no modelo). */
    {
        const uint32_t NQ = 2048, NH = 64, HD = 512, NKV = 128, NC = 512;
        void *q = NULL, *raw = NULL, *comp = NULL, *sink = NULL, *dst = NULL;
        const uint64_t qb = (uint64_t)NQ * NH * HD * 4u;
        const uint64_t rb = (uint64_t)NKV * HD * 4u;
        const uint64_t cb = (uint64_t)NC * HD * 2u;
        const uint64_t db = (uint64_t)NQ * NH * HD * 4u;
        if (!ds4_vk_span_alloc(&q, qb, false)) return 1;
        if (!ds4_vk_span_alloc(&raw, rb, false)) return 1;
        if (!ds4_vk_span_alloc(&comp, cb, false)) return 1;
        if (!ds4_vk_span_alloc(&sink, (uint64_t)NH * 4u, false)) return 1;
        if (!ds4_vk_span_alloc(&dst, db, false)) return 1;
        memset(q, 0, qb); memset(raw, 0, rb); memset(comp, 0, cb);
        memset(dst, 0, db);
        ((float *)sink)[0] = 1.0f;
        const uint64_t qa = ds4_vk_addr_of(q), ra = ds4_vk_addr_of(raw);
        const uint64_t ca = ds4_vk_addr_of(comp), sa = ds4_vk_addr_of(sink);
        const uint64_t da = ds4_vk_addr_of(dst);
        VkPipeline p0 = ds4_vk_pipeline_get(vk_attn_prefill_spv,
                                            vk_attn_prefill_spv_len, NULL);
        VkPipeline p1 = ds4_vk_pipeline_get(vk_attn_prefill_tiled_spv,
                                            vk_attn_prefill_tiled_spv_len,
                                            NULL);
        if (!p0 || !p1) return 1;
        uint8_t pa[108];
        memset(pa, 0, sizeof(pa));
        memcpy(pa + 0, &qa, 8); memcpy(pa + 8, &ra, 8);
        memcpy(pa + 16, &ca, 8); memcpy(pa + 24, &ca, 8);
        memcpy(pa + 32, &sa, 8); memcpy(pa + 40, &sa, 8);
        memcpy(pa + 48, &da, 8);
        uint32_t av[12];
        av[0] = NQ; av[1] = 512; av[2] = 384; av[3] = NKV; av[4] = NC;
        av[5] = 0; av[6] = 4; av[7] = 2u | 8u;
        av[8] = NH; av[9] = HD; av[10] = NKV; av[11] = 0;
        memcpy(pa + 56, av, 48);
        float scale = 1.0f / sqrtf((float)HD);
        memcpy(pa + 104, &scale, 4);
        const int N = 5;
        double t0v[16], t1v[16];
        for (int it = 0; it < N; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(p0, pa, 108, NQ, NH, 1)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            t0v[it] = now_ms() - t0;
        }
        for (int it = 0; it < N; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            if (!ds4_vk_dispatch(p1, pa, 108, (NQ + 15u) / 16u, NH, 1))
                exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            t1v[it] = now_ms() - t0;
        }
        const double m0 = median(t0v, N), m1 = median(t1v, N);
        printf("attn prefill %uq x %uh x %uk    : %8.3f ms (denso)\n",
               NQ, NH, NKV + NC, m0);
        printf("attn prefill TILED 16q/wg      : %8.3f ms (%+.1f%% vs denso)\n",
               m1, 100.0 * (m1 - m0) / m0);
        ds4_vk_span_release(q); ds4_vk_span_release(raw);
        ds4_vk_span_release(comp); ds4_vk_span_release(sink);
        ds4_vk_span_release(dst);
    }

    mb_m18:;
    /* M18 (campanha decode M=1, 2026-09-28): RMSNorm por shape/geometria.
     * Shapes reais do decode DeepSeek: 4096 (attn_norm/ffn_norm), 1024
     * (q_rank_norm), 512 (kv norm), 16384 (hc_dim plain rows) e os shapes
     * com 64 rows (head norm).  Mede a mediana isolada (begin+dispatch+
     * submit+wait; o custo de engine por dispatch) e uma cadeia de 131
     * dispatches com barreira — o custo amortizado do token de decode.
     * Compara a geometria narrow (32 lanes/row) com a wide (256
     * lanes/row) do Qwen, que pode ou não transferir para GFX1103. */
    {
        typedef struct { uint32_t n, rows; } m18_shape;
        static const m18_shape shapes[] = {
            { 4096u, 1u }, { 1024u, 1u }, { 512u, 1u }, { 16384u, 1u },
            { 4096u, 64u }, { 512u, 64u },
            /* shapes de prefill (chunk 1024/2048): o seletor de produção
             * não pode regredir o caminho já paralelo por rows. */
            { 4096u, 1024u }, { 4096u, 2048u },
            { 1024u, 1024u }, { 512u, 4096u }, { 16384u, 1024u },
            /* limiar pequeno: onde a wide deixa de valer */
            { 256u, 1u }, { 128u, 1u }, { 256u, 1024u }, { 128u, 1024u },
        };
        VkPipeline pn = ds4_vk_pipeline_get(vk_rms_norm_spv,
                                            vk_rms_norm_spv_len, NULL);
        VkPipeline pw = ds4_vk_pipeline_get(vk_rms_norm_wide_spv,
                                            vk_rms_norm_wide_spv_len, NULL);
        if (!pn || !pw) { fprintf(stderr, "M18 pipeline failed\n"); return 1; }
        const float eps = 1e-5f;
        printf("M18 RMSNorm isolado (mediana %d it; cadeia = 131 disp/barreira)\n",
               N_ITER);
        for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
            const uint32_t n = shapes[s].n, rows = shapes[s].rows;
            void *xh = NULL, *wh = NULL, *dh = NULL;
            const uint64_t xb = (uint64_t)n * rows * 4u;
            const uint64_t wb = (uint64_t)n * 4u;
            if (!ds4_vk_span_alloc(&xh, xb, false)) return 1;
            if (!ds4_vk_span_alloc(&wh, wb, false)) return 1;
            if (!ds4_vk_span_alloc(&dh, xb, false)) return 1;
            mb_fill_rand_f32(xh, (uint64_t)n * rows, 1.0f, 0x51u);
            mb_fill_rand_f32(wh, n, 1.0f, 0x52u);
            memset(dh, 0, xb);
            const uint64_t xa = ds4_vk_addr_of(xh), wa = ds4_vk_addr_of(wh),
                           da = ds4_vk_addr_of(dh);
            uint8_t pc[48];
            memset(pc, 0, sizeof(pc));
            memcpy(pc + 0, &xa, 8); memcpy(pc + 8, &wa, 8);
            memcpy(pc + 16, &da, 8);
            memcpy(pc + 24, &n, 4); memcpy(pc + 28, &rows, 4);
            memcpy(pc + 32, &eps, 4);
            const uint32_t has_w = 1u, per_row = 0u, row_count = 0u;
            memcpy(pc + 36, &has_w, 4);
            memcpy(pc + 40, &per_row, 4);
            memcpy(pc + 44, &row_count, 4);
            double iso[2] = {0}, chain[2] = {0};
            VkPipeline pipes[2] = { pn, pw };
            const char *names[2] = { "narrow", "wide" };
            for (int v = 0; v < 2; v++) {
                double tv[N_ITER];
                for (int it = 0; it < N_ITER; it++) {
                    double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    if (!ds4_vk_dispatch(pipes[v], pc, sizeof(pc), rows, 1, 1))
                        exit(1);
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    tv[it] = now_ms() - t0;
                }
                iso[v] = median(tv, N_ITER);
                for (int it = 0; it < 5; it++) {
                    double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    for (int k = 0; k < 131; k++)
                        if (!ds4_vk_dispatch(pipes[v], pc, sizeof(pc),
                                             rows, 1, 1))
                            exit(1);
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    tv[it] = now_ms() - t0;
                }
                chain[v] = median(tv, 5);
            }
            /* correção: narrow vs wide (última redução larga difere em ulp) */
            double maxrel = 0;
            {
                float *ref = malloc(xb);
                if (!ref) return 1;
                if (!ds4_vk_dispatch(pn, pc, sizeof(pc), rows, 1, 1)) return 1;
                if (!ds4_vk_submit_cb(true)) return 1;
                memcpy(ref, dh, xb);
                memset(dh, 0, xb);
                if (!ds4_vk_dispatch(pw, pc, sizeof(pc), rows, 1, 1)) return 1;
                if (!ds4_vk_submit_cb(true)) return 1;
                const float *a = ref, *b = (const float *)dh;
                for (uint64_t i = 0; i < (uint64_t)n * rows; i++) {
                    const double d = fabs((double)a[i] - (double)b[i]);
                    const double r = d / (fabs((double)a[i]) + 1e-12);
                    if (r > maxrel) maxrel = r;
                }
                free(ref);
            }
            printf("M18 n=%-5u rows=%-3u iso: %8.3f / %8.3f us | "
                   "chain131: %8.2f / %8.2f ms | wide maxrel=%.2e\n",
                   n, rows, iso[0] * 1000.0, iso[1] * 1000.0,
                   chain[0], chain[1], maxrel);
            (void)names;
            ds4_vk_span_release(xh); ds4_vk_span_release(wh);
            ds4_vk_span_release(dh);
        }
        if (getenv("DS4_MB_M18_ONLY")) goto mb_done;
    }

    mb_m19:;
    /* M19 (campanha decode M=1): matvec f16 das shapes HC/router do
     * DeepSeek.  A narrow tem uma wave por linha com in_dim/128 iteracoes
     * seriais; a M19 mede a latencia isolada e em cadeia (o custo por
     * token e ~6 chamadas/layer) contra a variante wide de 256 lanes. */
    {
        typedef struct { uint32_t in_dim, out_dim, n_tok; } m19_shape;
        static const m19_shape shapes[] = {
            { 16384u, 24u, 1u },   /* hc_attn_fn / hc_ffn_fn */
            { 16384u, 4u, 1u },    /* output head hc_fn */
            { 4096u, 256u, 1u },   /* router (ffn_gate_inp F16) */
            { 4096u, 64u, 1u },    /* indexer_proj-like */
            { 1024u, 512u, 1u },   /* dense f16 pequeno */
        };
        VkPipeline pn = ds4_vk_pipeline_get(vk_matvec_f16_spv,
                                            vk_matvec_f16_spv_len, NULL);
        VkPipeline pw = ds4_vk_pipeline_get(vk_matvec_f16_wide_spv,
                                            vk_matvec_f16_wide_spv_len, NULL);
        if (!pn || !pw) { fprintf(stderr, "M19 pipeline failed\n"); return 1; }
        printf("M19 f16 matvec isolado (mediana %d it; cadeia = 131 disp)\n",
               N_ITER);
        for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
            const uint32_t in_dim = shapes[s].in_dim;
            const uint32_t out_dim = shapes[s].out_dim;
            const uint32_t n_tok = shapes[s].n_tok;
            void *wh = NULL, *xh = NULL, *dh = NULL;
            const uint64_t wb = (uint64_t)in_dim * out_dim * 2u;
            const uint64_t xb = (uint64_t)in_dim * n_tok * 4u;
            const uint64_t db = (uint64_t)out_dim * n_tok * 4u;
            if (!ds4_vk_span_alloc(&wh, wb, false)) return 1;
            if (!ds4_vk_span_alloc(&xh, xb, false)) return 1;
            if (!ds4_vk_span_alloc(&dh, db, false)) return 1;
            mb_fill_rand_f16(wh, (uint64_t)in_dim * out_dim, 1.0f, 0x61u);
            mb_fill_rand_f32(xh, (uint64_t)in_dim * n_tok, 1.0f, 0x62u);
            memset(dh, 0, db);
            const uint64_t wa = ds4_vk_addr_of(wh), xa = ds4_vk_addr_of(xh),
                           da = ds4_vk_addr_of(dh);
            uint8_t pc[48];
            memset(pc, 0, sizeof(pc));
            memcpy(pc + 0, &wa, 8); memcpy(pc + 8, &wa, 8);
            memcpy(pc + 16, &xa, 8); memcpy(pc + 24, &da, 8);
            memcpy(pc + 32, &in_dim, 4); memcpy(pc + 36, &out_dim, 4);
            memcpy(pc + 40, &n_tok, 4);
            VkPipeline pipes[2] = { pn, pw };
            double iso[2] = {0}, chain[2] = {0};
            float outs[2][8];
            for (int v = 0; v < 2; v++) {
                double tv[N_ITER];
                for (int it = 0; it < N_ITER; it++) {
                    double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    if (!ds4_vk_dispatch(pipes[v], pc, sizeof(pc),
                                         out_dim, n_tok, 1))
                        exit(1);
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    tv[it] = now_ms() - t0;
                }
                iso[v] = median(tv, N_ITER);
                for (int it = 0; it < 5; it++) {
                    double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    for (int k = 0; k < 131; k++)
                        if (!ds4_vk_dispatch(pipes[v], pc, sizeof(pc),
                                             out_dim, n_tok, 1))
                            exit(1);
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    tv[it] = now_ms() - t0;
                }
                chain[v] = median(tv, 5);
                memcpy(outs[v], dh, out_dim < 8u ? out_dim * 4u : 32u);
            }
            double maxrel = 0;
            for (uint32_t i = 0; i < out_dim && i < 8u; i++) {
                const double dd = fabs((double)outs[0][i] - (double)outs[1][i]);
                const double rr = dd / (fabs((double)outs[0][i]) + 1e-12);
                if (rr > maxrel) maxrel = rr;
            }
            printf("M19 in=%-6u out=%-4u tok=%u iso: %8.3f / %8.3f us | "
                   "chain131: %8.2f / %8.2f ms | wide maxrel=%.2e\n",
                   in_dim, out_dim, n_tok, iso[0] * 1000.0, iso[1] * 1000.0,
                   chain[0], chain[1], maxrel);
            ds4_vk_span_release(wh); ds4_vk_span_release(xh);
            ds4_vk_span_release(dh);
        }
        if (getenv("DS4_MB_M19_ONLY")) goto mb_done;
    }

    mb_m20:;
    /* M20 (campanha 2): matvec Q8_0 dense M=1 por shape real do decode.
     * Mede a producao (LOAD_MODE 0 scalar i8) e o modo 1 (janelas uvec4)
     * em cadeia curta (16 dispatches) para amortizar o submit; GB/s
     * efetivo = bytes de peso / tempo (o teto do M5 stream e ~100 GB/s). */
    {
        typedef struct { uint32_t in_dim, out_dim; } m20_shape;
        static const m20_shape shapes[] = {
            { 4096u, 1024u },    /* q_a */
            { 4096u, 512u },     /* kv */
            { 1024u, 32768u },   /* q_b */
            { 512u, 4096u },     /* output_b */
            { 2048u, 4096u },    /* shared down */
            { 4096u, 129280u },  /* output head */
        };
        VkPipeline p0 = ds4_vk_pipeline_get_named(vk_matvec_q8_0_spv,
                                                  vk_matvec_q8_0_spv_len,
                                                  NULL, "q8_m20_m0");
        uint32_t mode1 = 1u;
        VkSpecializationMapEntry me = { .constantID = 0u, .offset = 0u,
                                        .size = sizeof(uint32_t) };
        VkSpecializationInfo spec = { .mapEntryCount = 1u,
                                      .pMapEntries = &me,
                                      .dataSize = sizeof(uint32_t),
                                      .pData = &mode1 };
        VkPipeline p1 = ds4_vk_pipeline_get_named(vk_matvec_q8_0_spv,
                                                  vk_matvec_q8_0_spv_len,
                                                  &spec, "q8_m20_m1");
        if (!p0 || !p1) { fprintf(stderr, "M20 pipeline failed\n"); return 1; }
        printf("M20 Q8_0 matvec M=1 por shape (cadeia de 16 disp)\n");
        for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
            const uint32_t in_dim = shapes[s].in_dim;
            const uint32_t out_dim = shapes[s].out_dim;
            const uint64_t wb = (uint64_t)out_dim * (in_dim / 32u) * 34u;
            const uint64_t xb = (uint64_t)in_dim * 4u;
            const uint64_t db = (uint64_t)out_dim * 4u;
            void *wh = NULL, *xh = NULL, *dh = NULL;
            /* 4 regioes de peso: cada dispatch le uma regiao diferente para
             * nao medir L3/Infinity Cache (o modelo real le 3,5 GB/token). */
            if (!ds4_vk_span_alloc(&wh, 4u * wb, false)) return 1;
            if (!ds4_vk_span_alloc(&xh, xb, false)) return 1;
            if (!ds4_vk_span_alloc(&dh, db, false)) return 1;
            mb_fill_rand_f32(xh, in_dim, 1.0f, 0x71u);
            memset(wh, 0x01, 4u * wb);   /* d=0x0101, qs=1 */
            memset(dh, 0, db);
            const uint64_t wa = ds4_vk_addr_of(wh), xa = ds4_vk_addr_of(xh),
                           da = ds4_vk_addr_of(dh);
            uint8_t pc[48];
            memset(pc, 0, sizeof(pc));
            memcpy(pc + 0, &wa, 8); memcpy(pc + 8, &wa, 8);
            memcpy(pc + 16, &xa, 8); memcpy(pc + 24, &da, 8);
            memcpy(pc + 32, &in_dim, 4); memcpy(pc + 36, &out_dim, 4);
            const uint32_t one = 1u;
            memcpy(pc + 40, &one, 4);
            VkPipeline pipes[2] = { p0, p1 };
            const char *nm[2] = { "m0", "m1" };
            for (int v = 0; v < 2; v++) {
                double tv[5];
                for (int it = 0; it < 5; it++) {
                    double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    for (int k = 0; k < 16; k++) {
                        const uint64_t wk = wa + (uint64_t)(k & 3) * wb;
                        memcpy(pc + 0, &wk, 8); memcpy(pc + 8, &wk, 8);
                        if (!ds4_vk_dispatch(pipes[v], pc, sizeof(pc),
                                             out_dim, 1, 1))
                            exit(1);
                    }
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    tv[it] = now_ms() - t0;
                }
                const double ms = median(tv, 5);
                const double per = ms / 16.0;
                printf("M20 in=%-5u out=%-6u %s: %8.3f us/disp  %7.1f GB/s "
                       "(peso %.2f MB)\n", in_dim, out_dim, nm[v],
                       per * 1000.0, (double)wb / (per / 1000.0) / 1e9,
                       (double)wb / 1e6);
            }
            ds4_vk_span_release(wh); ds4_vk_span_release(xh);
            ds4_vk_span_release(dh);
        }
        if (getenv("DS4_MB_M20_ONLY")) goto mb_done;
    }

    mb_m22:;
    /* M22 (campanha 2): variantes RR (RR linhas por wave) dos kernels
     * groups (output_a) e kslice (shared down k-split) do decode M=1.
     * Compara com a producao na shape real; RR>1 compartilha os loads de x
     * e mantem a arvore por linha (bit-exato).  Regioes de peso rotativas
     * para nao medir cache. */
    {
        VkPipeline pg = ds4_vk_pipeline_get_named(vk_matvec_q8_0_groups_spv,
                                                  vk_matvec_q8_0_groups_spv_len,
                                                  NULL, "m22_groups_base");
        VkPipeline pk = ds4_vk_pipeline_get_named(vk_matvec_q8_0_kslice_spv,
                                                  vk_matvec_q8_0_kslice_spv_len,
                                                  NULL, "m22_kslice_base");
        if (!pg || !pk) { fprintf(stderr, "M22 pipeline failed\n"); return 1; }
        printf("M22 RR rows/wave (cadeia de 16 disp, regioes rotativas)\n");
        /* --- groups: group_dim=4096, rank=512, n_groups=8 --- */
        {
            const uint32_t GD = 4096u, RANK = 512u, NG = 8u;
            const uint64_t wb = (uint64_t)NG * RANK * (GD / 32u) * 34u;
            void *wh = NULL, *xh = NULL, *dh = NULL;
            if (!ds4_vk_span_alloc(&wh, 4u * wb, false)) return 1;
            if (!ds4_vk_span_alloc(&xh, (uint64_t)NG * GD * 4u, false)) return 1;
            if (!ds4_vk_span_alloc(&dh, (uint64_t)NG * RANK * 4u, false)) return 1;
            memset(wh, 0x01, 4u * wb);
            mb_fill_rand_f32(xh, (uint64_t)NG * GD, 1.0f, 0x81u);
            const uint64_t wa = ds4_vk_addr_of(wh), xa = ds4_vk_addr_of(xh),
                           da = ds4_vk_addr_of(dh);
            uint8_t pc[52];
            for (int rr = 1; rr <= 8; rr *= 2) {
                uint32_t rrv = (uint32_t)rr;
                VkSpecializationMapEntry me = { .constantID = 0u, .offset = 0u,
                                                .size = 4u };
                VkSpecializationInfo spec = { 1u, &me, 4u, &rrv };
                VkPipeline p = (rr == 1) ? pg
                    : ds4_vk_pipeline_get_named(vk_matvec_q8_0_groups_rr_spv,
                                                vk_matvec_q8_0_groups_rr_spv_len,
                                                &spec, "m22_groups_rr");
                if (!p) return 1;
                memset(pc, 0, sizeof(pc));
                memcpy(pc + 0, &wa, 8); memcpy(pc + 8, &xa, 8);
                memcpy(pc + 16, &da, 8);
                const uint32_t v[7] = { GD, RANK, 1u, NG,
                                        RANK * (GD / 32u), GD, RANK };
                memcpy(pc + 24, v, sizeof(v));
                double tv[5];
                for (int it = 0; it < 5; it++) {
                    double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    for (int k = 0; k < 16; k++) {
                        const uint64_t wk = wa + (uint64_t)(k & 3) * wb;
                        memcpy(pc + 0, &wk, 8);
                        if (!ds4_vk_dispatch(p, pc, sizeof(pc),
                                             (RANK + rr - 1u) / rr, 1, NG))
                            exit(1);
                    }
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    tv[it] = now_ms() - t0;
                }
                const double per = median(tv, 5) / 16.0;
                printf("M22 groups GD=%u rank=%u RR=%d: %8.3f us/disp  %6.1f GB/s\n",
                       GD, RANK, rr, per * 1000.0,
                       (double)wb / (per / 1000.0) / 1e9);
            }
            ds4_vk_span_release(wh); ds4_vk_span_release(xh);
            ds4_vk_span_release(dh);
        }
        /* --- kslice: k_cnt=1024, out=4096, full in=2048 --- */
        {
            const uint32_t KC = 1024u, OUT = 4096u, NBF = 64u;
            const uint64_t wb = (uint64_t)OUT * NBF * 34u;
            void *wh = NULL, *xh = NULL, *dh = NULL;
            if (!ds4_vk_span_alloc(&wh, 4u * wb, false)) return 1;
            if (!ds4_vk_span_alloc(&xh, KC * 4u, false)) return 1;
            if (!ds4_vk_span_alloc(&dh, (uint64_t)OUT * 4u, false)) return 1;
            memset(wh, 0x01, 4u * wb);
            mb_fill_rand_f32(xh, KC, 1.0f, 0x82u);
            const uint64_t wa = ds4_vk_addr_of(wh), xa = ds4_vk_addr_of(xh),
                           da = ds4_vk_addr_of(dh);
            uint8_t pc[56];
            for (int rr = 1; rr <= 8; rr *= 2) {
                uint32_t rrv = (uint32_t)rr;
                VkSpecializationMapEntry me = { .constantID = 0u, .offset = 0u,
                                                .size = 4u };
                VkSpecializationInfo spec = { 1u, &me, 4u, &rrv };
                VkPipeline p = (rr == 1) ? pk
                    : ds4_vk_pipeline_get_named(vk_matvec_q8_0_kslice_rr_spv,
                                                vk_matvec_q8_0_kslice_rr_spv_len,
                                                &spec, "m22_kslice_rr");
                if (!p) return 1;
                memset(pc, 0, sizeof(pc));
                memcpy(pc + 0, &wa, 8); memcpy(pc + 8, &xa, 8);
                memcpy(pc + 16, &da, 8);
                const uint32_t v[6] = { KC, OUT, 1u, NBF, 0u, KC };
                memcpy(pc + 24, v, sizeof(v));
                double tv[5];
                for (int it = 0; it < 5; it++) {
                    double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    for (int k = 0; k < 16; k++) {
                        const uint64_t wk = wa + (uint64_t)(k & 3) * wb;
                        memcpy(pc + 0, &wk, 8);
                        if (!ds4_vk_dispatch(p, pc, sizeof(pc),
                                             (OUT + rr - 1u) / rr, 1, 1))
                            exit(1);
                    }
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    tv[it] = now_ms() - t0;
                }
                const double per = median(tv, 5) / 16.0;
                printf("M22 kslice k_cnt=%u out=%u RR=%d: %8.3f us/disp  %6.1f GB/s\n",
                       KC, OUT, rr, per * 1000.0,
                       (double)wb / (per / 1000.0) / 1e9);
            }
            ds4_vk_span_release(wh); ds4_vk_span_release(xh);
            ds4_vk_span_release(dh);
        }
        if (getenv("DS4_MB_M22_ONLY")) goto mb_done;
    }

    mb_m23:;
    /* M23 (campanha 4, atenção decode M=1): shapes reais do split+reduce
     * (n_head=64, hd=512, n_raw=128, n_comp 8/256/896 = razões 128/4 e
     * ctx 4096) com buffers de comp rotativos (4 cópias) para separar
     * cache de DRAM.  Reporta us/chamada e GB/s efetivos assumindo
     * tráfego = n_head * n_keys * 1KB (K) * 2 (K+V). */
    {
        const uint32_t NHEAD = 64, HD = 512, NRAW = 128, RAW_CAP = 512;
        const uint32_t MAXC = 896;
        const uint32_t ncases = 3;
        const uint32_t ncc[3] = { 8u, 256u, 896u };
        const uint32_t NROT = 4;
        void *q = NULL, *raw = NULL, *scratch = NULL, *dst = NULL, *sinks = NULL;
        void *stage16 = NULL, *cmask = NULL, *comp16 = NULL;
        if (!ds4_vk_span_alloc(&q, (uint64_t)NHEAD * HD * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&raw, (uint64_t)RAW_CAP * HD * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&scratch,
                    (uint64_t)NHEAD * (HD * 32u + 64u) * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&dst, (uint64_t)NHEAD * HD * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&sinks, (uint64_t)NHEAD * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&stage16, (uint64_t)NRAW * HD * 2, false)) return 1;
        if (!ds4_vk_span_alloc(&cmask, (uint64_t)MAXC * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&comp16,
                    (uint64_t)NROT * MAXC * HD * 2, false)) return 1;
        memset(q, 0, (uint64_t)NHEAD * HD * 4);
        memset(raw, 0, (uint64_t)RAW_CAP * HD * 4);
        memset(scratch, 0, (uint64_t)NHEAD * (HD * 32u + 64u) * 4);
        memset(cmask, 0, (uint64_t)MAXC * 4);
        memset(comp16, 0, (uint64_t)NROT * MAXC * HD * 2);
        const uint64_t qa = ds4_vk_addr_of(q), ra = ds4_vk_addr_of(raw);
        const uint64_t ta = ds4_vk_addr_of(scratch), da = ds4_vk_addr_of(dst);
        const uint64_t sa = ds4_vk_addr_of(sinks);
        const uint64_t s16a = ds4_vk_addr_of(stage16);
        const uint64_t ma = ds4_vk_addr_of(cmask);
        const uint64_t c16base = ds4_vk_addr_of(comp16);
        VkPipeline split = ds4_vk_pipeline_get(vk_flash_attn_split_spv,
                                               vk_flash_attn_split_spv_len, NULL);
        VkPipeline reduce = ds4_vk_pipeline_get(vk_flash_attn_reduce_spv,
                                                vk_flash_attn_reduce_spv_len, NULL);
        VkPipeline stagep = ds4_vk_pipeline_get(vk_kv_stage_f16_spv,
                                                vk_kv_stage_f16_spv_len, NULL);
        if (!split || !reduce || !stagep) return 1;
        uint8_t sg[32];
        memset(sg, 0, sizeof(sg));
        memcpy(sg + 0, &ra, 8);
        memcpy(sg + 8, &s16a, 8);
        uint32_t sgv[4] = { NRAW, RAW_CAP, 0, HD };
        memcpy(sg + 16, sgv, 16);
        printf("M23 atenção decode M=1 (split+reduce, buffers rotativos)\n");
        /* varredura de n_head com n_keys fixo: se o tempo escala com
         * n_head, o kernel é limitado por trabalho/tráfego por head
         * (K/V re-lido por head) e o compartilhamento entre heads ajuda. */
        {
            const uint32_t ncomp = 256u, nk = NRAW + ncomp;
            const uint32_t nsplit = (nk + 31u) / 32u;
            const uint32_t heads[4] = { 64u, 32u, 16u, 8u };
            for (int hi = 0; hi < 4; hi++) {
                const uint32_t NH = heads[hi];
                uint8_t sp[104];
                memset(sp, 0, sizeof(sp));
                memcpy(sp + 0, &qa, 8); memcpy(sp + 8, &s16a, 8);
                memcpy(sp + 16, &c16base, 8); memcpy(sp + 24, &c16base, 8);
                memcpy(sp + 32, &ma, 8); memcpy(sp + 40, &sa, 8);
                memcpy(sp + 48, &ta, 8); memcpy(sp + 56, &da, 8);
                uint32_t u32v[8];
                u32v[0] = NRAW; u32v[1] = RAW_CAP; u32v[2] = 0; u32v[3] = ncomp;
                u32v[4] = 3u; u32v[5] = NH; u32v[6] = HD;
                memcpy(sp + 64, u32v, 28);
                float scale = 1.0f / sqrtf((float)HD);
                memcpy(sp + 92, &scale, 4);
                uint32_t nkv = nk;
                memcpy(sp + 96, &nkv, 4);
                const int NIT = 9, CH = 16;
                double ts[16];
                for (int it = 0; it < NIT; it++) {
                    double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    for (int k = 0; k < CH; k++)
                        if (!ds4_vk_dispatch(split, sp, 104, NH, nsplit, 1))
                            exit(1);
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    ts[it] = (now_ms() - t0) / CH;
                }
                const double ms = median(ts, NIT);
                const double mb = (double)NH * nk * (HD * 2.0) * 2.0 / 1e6;
                printf("M23 head-sweep n_head=%-3u n_keys=%u: split %7.2f us  "
                       "(%6.1f GB/s trafego por head)\n",
                       NH, nk, ms * 1e3, mb / ms / 1e3);
            }
        }
        for (uint32_t ci = 0; ci < ncases; ci++) {
            const uint32_t ncomp = ncc[ci];
            const uint32_t nk = NRAW + ncomp;
            const uint32_t nsplit = (nk + 31u) / 32u;
            const double mb = (double)NHEAD * nk * (HD * 2.0) * 2.0 / 1e6;
            for (int rot = 0; rot < 2; rot++) {
                uint8_t sp[104];
                memset(sp, 0, sizeof(sp));
                memcpy(sp + 0, &qa, 8); memcpy(sp + 8, &s16a, 8);
                memcpy(sp + 16, &c16base, 8); memcpy(sp + 24, &c16base, 8);
                memcpy(sp + 32, &ma, 8); memcpy(sp + 40, &sa, 8);
                memcpy(sp + 48, &ta, 8); memcpy(sp + 56, &da, 8);
                uint32_t u32v[8];
                u32v[0] = NRAW; u32v[1] = RAW_CAP; u32v[2] = 0; u32v[3] = ncomp;
                u32v[4] = 3u;   /* comp f16 + use_mask */
                u32v[5] = NHEAD; u32v[6] = HD;
                memcpy(sp + 64, u32v, 28);
                float scale = 1.0f / sqrtf((float)HD);
                memcpy(sp + 92, &scale, 4);
                uint32_t nkv = nk;
                memcpy(sp + 96, &nkv, 4);
                uint8_t rp[32];
                memset(rp, 0, sizeof(rp));
                memcpy(rp + 0, &ta, 8);
                memcpy(rp + 8, &da, 8);
                uint32_t nh = NHEAD, ns = nsplit;
                memcpy(rp + 16, &nh, 4);
                memcpy(rp + 20, &ns, 4);
                const int NIT = 9, CH = 8;
                double ts[16], tr[16], tb[16];
                for (int it = 0; it < NIT; it++) {
                    const uint64_t c16 = rot
                        ? c16base + (uint64_t)(it & (NROT - 1)) *
                                     (uint64_t)MAXC * HD * 2u
                        : c16base;
                    memcpy(sp + 16, &c16, 8); memcpy(sp + 24, &c16, 8);
                    double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    for (int k = 0; k < CH; k++)
                        if (!ds4_vk_dispatch(split, sp, 104, NHEAD, nsplit, 1))
                            exit(1);
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    ts[it] = (now_ms() - t0) / CH;
                }
                for (int it = 0; it < NIT; it++) {
                    double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    for (int k = 0; k < CH; k++)
                        if (!ds4_vk_dispatch(reduce, rp, 32, NHEAD, 1, 1))
                            exit(1);
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    tr[it] = (now_ms() - t0) / CH;
                }
                for (int it = 0; it < NIT; it++) {
                    const uint64_t c16 = rot
                        ? c16base + (uint64_t)(it & (NROT - 1)) *
                                     (uint64_t)MAXC * HD * 2u
                        : c16base;
                    memcpy(sp + 16, &c16, 8); memcpy(sp + 24, &c16, 8);
                    double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    for (int k = 0; k < CH; k++) {
                        if (!ds4_vk_dispatch(split, sp, 104, NHEAD, nsplit, 1))
                            exit(1);
                        if (!ds4_vk_dispatch(reduce, rp, 32, NHEAD, 1, 1))
                            exit(1);
                    }
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    tb[it] = (now_ms() - t0) / CH;
                }
                const double ms = median(ts, NIT), mr = median(tr, NIT);
                const double mb2 = median(tb, NIT);
                printf("M23 n_keys=%-4u splits=%-2u %s: split %7.1f us (%6.1f GB/s)  "
                       "reduce %6.1f us  split+reduce %7.1f us\n",
                       nk, nsplit, rot ? "rot " : "warm", ms * 1e3,
                       mb / ms / 1e3, mr * 1e3, mb2 * 1e3);
            }
        }
        if (getenv("DS4_MB_M23_ONLY")) goto mb_done;
    }

    mb_m24:;
    /* M24 (campanha 4): split multi-head (MH heads/WG, K/V compartilhado)
     * vs produção, com verificação bit-exata no dst final (split+reduce). */
    {
        const uint32_t NHEAD = 64, HD = 512, NRAW = 128, NCOMP = 256;
        const uint32_t NK = NRAW + NCOMP, NSPLIT = (NK + 31u) / 32u;
        void *q = NULL, *raw = NULL, *scratch = NULL, *dst = NULL;
        void *sinks = NULL, *stage16 = NULL, *cmask = NULL, *comp16 = NULL;
        void *dst_ref = NULL;
        if (!ds4_vk_span_alloc(&q, (uint64_t)NHEAD * HD * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&raw, (uint64_t)512 * HD * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&scratch,
                    (uint64_t)NHEAD * (HD * 32u + 64u) * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&dst, (uint64_t)NHEAD * HD * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&dst_ref, (uint64_t)NHEAD * HD * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&sinks, (uint64_t)NHEAD * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&stage16, (uint64_t)NRAW * HD * 2, false)) return 1;
        /* a varredura vai até n_keys=1024 (n_comp 896): os buffers de comp
         * têm de cobrir esse máximo (256 causou GPUVM fault). */
        if (!ds4_vk_span_alloc(&cmask, (uint64_t)896u * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&comp16, (uint64_t)896u * HD * 2, false)) return 1;
        mb_fill_rand_f32(q, (uint64_t)NHEAD * HD, 1.0f, 0x91u);
        mb_fill_rand_f32(raw, (uint64_t)512 * HD, 1.0f, 0x92u);
        mb_fill_rand_f16(stage16, (uint64_t)NRAW * HD, 1.0f, 0x93u);
        mb_fill_rand_f16(comp16, (uint64_t)896u * HD, 1.0f, 0x94u);
        mb_fill_rand_f32(cmask, 896u, 1.0f, 0x95u);
        mb_fill_rand_f32(sinks, NHEAD, 0.5f, 0x96u);
        memset(scratch, 0, (uint64_t)NHEAD * (HD * 32u + 64u) * 4);
        memset(dst, 0, (uint64_t)NHEAD * HD * 4);
        const uint64_t qa = ds4_vk_addr_of(q), ra = ds4_vk_addr_of(raw);
        const uint64_t ta = ds4_vk_addr_of(scratch), da = ds4_vk_addr_of(dst);
        const uint64_t dra = ds4_vk_addr_of(dst_ref);
        const uint64_t sa = ds4_vk_addr_of(sinks);
        const uint64_t s16a = ds4_vk_addr_of(stage16);
        const uint64_t ma = ds4_vk_addr_of(cmask);
        const uint64_t c16a = ds4_vk_addr_of(comp16);
        VkPipeline base = ds4_vk_pipeline_get(vk_flash_attn_split_spv,
                                              vk_flash_attn_split_spv_len, NULL);
        VkPipeline reduce = ds4_vk_pipeline_get(vk_flash_attn_reduce_spv,
                                                vk_flash_attn_reduce_spv_len, NULL);
        if (!base || !reduce) return 1;
        uint8_t sp[104];
        memset(sp, 0, sizeof(sp));
        memcpy(sp + 0, &qa, 8); memcpy(sp + 8, &s16a, 8);
        memcpy(sp + 16, &c16a, 8); memcpy(sp + 24, &c16a, 8);
        memcpy(sp + 32, &ma, 8); memcpy(sp + 40, &sa, 8);
        memcpy(sp + 48, &ta, 8); memcpy(sp + 56, &da, 8);
        uint32_t u32v[8];
        u32v[0] = NRAW; u32v[1] = 512u; u32v[2] = 0u; u32v[3] = NCOMP;
        u32v[4] = 3u; u32v[5] = NHEAD; u32v[6] = HD;
        memcpy(sp + 64, u32v, 28);
        float scale = 1.0f / sqrtf((float)HD);
        memcpy(sp + 92, &scale, 4);
        uint32_t nkv = NK;
        memcpy(sp + 96, &nkv, 4);
        uint8_t rp[32];
        memset(rp, 0, sizeof(rp));
        memcpy(rp + 0, &ta, 8);
        memcpy(rp + 8, &dra, 8);
        uint32_t nh = NHEAD, ns = NSPLIT;
        memcpy(rp + 16, &nh, 4);
        memcpy(rp + 20, &ns, 4);
        /* varredura de split-count nas shapes reais: o grid_y de produção
         * é ceil(n_keys/32); mede split+reduce para g = 1,2,4,8 e o de
         * produção. */
        {
            const uint32_t nks[3] = { 136u, 384u, 1024u };
            for (int ci = 0; ci < 3; ci++) {
                const uint32_t nk2 = nks[ci];
                const uint32_t nsp = (nk2 + 31u) / 32u;
                uint32_t ncv = nk2 - NRAW;
                memcpy(sp + 76, &ncv, 4);
                memcpy(sp + 96, &nk2, 4);
                const uint32_t gys[5] = { 1u, 2u, 4u, 8u, nsp };
                for (int gi = 0; gi < 5; gi++) {
                    const uint32_t gy = gys[gi];
                    if (gi > 0 && gy == gys[gi - 1]) continue;
                    uint32_t nsv = gy;
                    memcpy(rp + 20, &nsv, 4);
                    const int NIT = 9, CH = 8;
                    double ts[16];
                    for (int it = 0; it < NIT; it++) {
                        double t0 = now_ms();
                        if (!ds4_vk_begin_cb()) exit(1);
                        for (int k = 0; k < CH; k++) {
                            if (!ds4_vk_dispatch(base, sp, 104, NHEAD, gy, 1))
                                exit(1);
                            if (!ds4_vk_dispatch(reduce, rp, 32, NHEAD, 1, 1))
                                exit(1);
                        }
                        if (!ds4_vk_submit_cb(true)) exit(1);
                        ts[it] = (now_ms() - t0) / CH;
                    }
                    printf("M24 split-sweep n_keys=%-4u splits=%-2u: "
                           "split+reduce %7.1f us\n",
                           nk2, gy, median(ts, NIT) * 1e3);
                }
            }
            memcpy(rp + 20, &ns, 4);
            memcpy(sp + 76, &u32v[3], 4);
            memcpy(sp + 96, &nkv, 4);
        }
        const uint32_t mhs[4] = { 1u, 2u, 4u, 8u };
        double tbest[4];
        for (int shape = 0; shape < 2; shape++) {
            const uint32_t nk2 = shape == 0 ? 384u : 1024u;
            const uint32_t nsp2 = (nk2 + 31u) / 32u;
            uint32_t ncv = nk2 - NRAW;
            memcpy(sp + 76, &ncv, 4);
            memcpy(sp + 96, &nk2, 4);
            for (int mi = 0; mi < 4; mi++) {
            const uint32_t mh = mhs[mi];
            VkPipeline split;
            if (mh == 1u) {
                split = base;
            } else {
                VkSpecializationMapEntry me = { .constantID = 0u, .offset = 0u,
                                                .size = 4u };
                VkSpecializationInfo spec = { 1u, &me, 4u, (void *)&mh };
                split = ds4_vk_pipeline_get_named(vk_flash_attn_split_mh_spv,
                                                  vk_flash_attn_split_mh_spv_len,
                                                  &spec, "attn_split_mh");
            }
            if (!split) return 1;
            const int NIT = 9, CH = 8;
            double ts[16];
            for (int it = 0; it < NIT; it++) {
                double t0 = now_ms();
                if (!ds4_vk_begin_cb()) exit(1);
                for (int k = 0; k < CH; k++) {
                    if (!ds4_vk_dispatch(split, sp, 104, NHEAD / mh, NSPLIT, 1))
                        exit(1);
                    if (!ds4_vk_dispatch(reduce, rp, 32, NHEAD, 1, 1))
                        exit(1);
                }
                if (!ds4_vk_submit_cb(true)) exit(1);
                ts[it] = (now_ms() - t0) / CH;
            }
            tbest[mi] = median(ts, NIT);
            printf("M24 split+reduce MH=%u n_keys=%u: %7.1f us  (%6.1f GB/s K/V)\n",
                   mh, nk2, tbest[mi] * 1e3,
                   (double)NHEAD * nk2 * (HD * 2.0) * 2.0 / 1e6 /
                       (tbest[mi] * 1e3));
            }
        }
        memcpy(sp + 76, &u32v[3], 4);
        memcpy(sp + 96, &nkv, 4);
        /* verificação: base (MH=1) vs MH, mesmo dst após o reduce */
        if (!ds4_vk_dispatch(base, sp, 104, NHEAD, NSPLIT, 1)) return 1;
        if (!ds4_vk_dispatch(reduce, rp, 32, NHEAD, 1, 1)) return 1;
        if (!ds4_vk_submit_cb(true)) return 1;
        /* splits=1 vs produção (mesmo kernel base, grid_y=1 e reduce
         * n_splits=1): imprime a maior diferença por elemento. */
        {
            float prod[NHEAD * HD];
            memcpy(prod, dst_ref, sizeof(prod));
            uint32_t ns1 = 1u;
            memcpy(rp + 20, &ns1, 4);
            if (!ds4_vk_dispatch(base, sp, 104, NHEAD, 1, 1)) return 1;
            if (!ds4_vk_dispatch(reduce, rp, 32, NHEAD, 1, 1)) return 1;
            if (!ds4_vk_submit_cb(true)) return 1;
            float s1[NHEAD * HD];
            memcpy(s1, dst_ref, sizeof(s1));
            double maxd = 0.0, maxrel = 0.0;
            uint32_t arg = 0;
            for (uint32_t i = 0; i < NHEAD * HD; i++) {
                const double d = fabs((double)s1[i] - (double)prod[i]);
                if (d > maxd) { maxd = d; arg = i; }
                const double r = d / (fabs((double)prod[i]) + 1e-9);
                if (r > maxrel) maxrel = r;
            }
            printf("M24 splits=1 vs produção: maxdiff=%.3e (rel %.2e) em i=%u "
                   "(h=%u d=%u) prod=%.6f s1=%.6f\n",
                   maxd, maxrel, arg, arg / HD, arg % HD, prod[arg], s1[arg]);
            memcpy(rp + 20, &ns, 4);
        }
        float ref[NHEAD * HD];
        memcpy(ref, dst_ref, sizeof(ref));
        for (int mi = 1; mi < 4; mi++) {
            const uint32_t mh = mhs[mi];
            VkSpecializationMapEntry me = { .constantID = 0u, .offset = 0u,
                                            .size = 4u };
            VkSpecializationInfo spec = { 1u, &me, 4u, (void *)&mh };
            VkPipeline split = ds4_vk_pipeline_get_named(
                    vk_flash_attn_split_mh_spv,
                    vk_flash_attn_split_mh_spv_len, &spec, "attn_split_mh");
            if (!split) return 1;
            memset(dst, 0, (uint64_t)NHEAD * HD * 4);
            if (!ds4_vk_dispatch(split, sp, 104, NHEAD / mh, NSPLIT, 1)) return 1;
            if (!ds4_vk_dispatch(reduce, rp, 32, NHEAD, 1, 1)) return 1;
            if (!ds4_vk_submit_cb(true)) return 1;
            float got[NHEAD * HD];
            memcpy(got, dst_ref, sizeof(got));
            double maxd = 0.0;
            uint64_t nd = 0;
            for (uint32_t i = 0; i < NHEAD * HD; i++) {
                const double d = fabs((double)got[i] - (double)ref[i]);
                if (d > maxd) maxd = d;
                if (d != 0.0) nd++;
            }
            printf("M24 MH=%u vs base: maxdiff=%.3e (%llu/%u diferentes)\n",
                   mh, maxd, (unsigned long long)nd, NHEAD * HD);
        }
        ds4_vk_span_release(q); ds4_vk_span_release(raw);
        ds4_vk_span_release(scratch); ds4_vk_span_release(dst);
        ds4_vk_span_release(dst_ref); ds4_vk_span_release(sinks);
        ds4_vk_span_release(stage16); ds4_vk_span_release(cmask);
        ds4_vk_span_release(comp16);
        if (getenv("DS4_MB_M24_ONLY")) goto mb_done;
    }

    mb_m25:;
    /* M25 (campanha 4): diff numérico split-count 4 (produção) vs 1 no
     * mesmo input (dados aleatórios), isolado de qualquer outra varredura. */
    {
        const uint32_t NHEAD = 64, HD = 512, NRAW = 128, NCOMP = 256;
        const uint32_t NK = NRAW + NCOMP, NSP = (NK + 31u) / 32u;
        void *q = NULL, *raw = NULL, *scratch = NULL, *dst = NULL, *sinks = NULL;
        void *stage16 = NULL, *cmask = NULL, *comp16 = NULL;
        if (!ds4_vk_span_alloc(&q, (uint64_t)NHEAD * HD * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&raw, (uint64_t)512 * HD * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&scratch,
                    (uint64_t)NHEAD * (HD * 32u + 64u) * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&dst, (uint64_t)NHEAD * HD * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&sinks, (uint64_t)NHEAD * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&stage16, (uint64_t)NRAW * HD * 2, false)) return 1;
        if (!ds4_vk_span_alloc(&cmask, (uint64_t)NCOMP * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&comp16, (uint64_t)NCOMP * HD * 2, false)) return 1;
        mb_fill_rand_f32(q, (uint64_t)NHEAD * HD, 1.0f, 0x91u);
        mb_fill_rand_f32(raw, (uint64_t)512 * HD, 1.0f, 0x92u);
        mb_fill_rand_f16(stage16, (uint64_t)NRAW * HD, 1.0f, 0x93u);
        mb_fill_rand_f16(comp16, (uint64_t)NCOMP * HD, 1.0f, 0x94u);
        mb_fill_rand_f32(cmask, NCOMP, 1.0f, 0x95u);
        mb_fill_rand_f32(sinks, NHEAD, 0.5f, 0x96u);
        memset(scratch, 0, (uint64_t)NHEAD * (HD * 32u + 64u) * 4);
        const uint64_t qa = ds4_vk_addr_of(q);
        const uint64_t s16a = ds4_vk_addr_of(stage16);
        const uint64_t ta = ds4_vk_addr_of(scratch), da = ds4_vk_addr_of(dst);
        const uint64_t sa = ds4_vk_addr_of(sinks);
        const uint64_t ma = ds4_vk_addr_of(cmask);
        const uint64_t c16a = ds4_vk_addr_of(comp16);
        VkPipeline split = ds4_vk_pipeline_get(vk_flash_attn_split_spv,
                                               vk_flash_attn_split_spv_len, NULL);
        VkPipeline reduce = ds4_vk_pipeline_get(vk_flash_attn_reduce_spv,
                                                vk_flash_attn_reduce_spv_len, NULL);
        if (!split || !reduce) return 1;
        uint8_t sp[104];
        memset(sp, 0, sizeof(sp));
        memcpy(sp + 0, &qa, 8); memcpy(sp + 8, &s16a, 8);
        memcpy(sp + 16, &c16a, 8); memcpy(sp + 24, &c16a, 8);
        memcpy(sp + 32, &ma, 8); memcpy(sp + 40, &sa, 8);
        memcpy(sp + 48, &ta, 8); memcpy(sp + 56, &da, 8);
        uint32_t u32v[8];
        u32v[0] = NRAW; u32v[1] = 512u; u32v[2] = 0u; u32v[3] = NCOMP;
        u32v[4] = 3u; u32v[5] = NHEAD; u32v[6] = HD;
        memcpy(sp + 64, u32v, 28);
        float scale = 1.0f / sqrtf((float)HD);
        memcpy(sp + 92, &scale, 4);
        uint32_t nkv = NK;
        memcpy(sp + 96, &nkv, 4);
        float ref[NHEAD * HD];
        float s1[NHEAD * HD];
        for (int pass = 0; pass < 2; pass++) {
            const uint32_t gy = pass == 0 ? NSP : 1u;
            uint8_t rp[32];
            memset(rp, 0, sizeof(rp));
            memcpy(rp + 0, &ta, 8);
            memcpy(rp + 8, &da, 8);
            uint32_t nh = NHEAD, ns2 = gy;
            memcpy(rp + 16, &nh, 4);
            memcpy(rp + 20, &ns2, 4);
            memset(scratch, 0, (uint64_t)NHEAD * (HD * 32u + 64u) * 4);
            memset(dst, 0, (uint64_t)NHEAD * HD * 4);
            if (!ds4_vk_dispatch(split, sp, 104, NHEAD, gy, 1)) return 1;
            if (!ds4_vk_dispatch(reduce, rp, 32, NHEAD, 1, 1)) return 1;
            if (!ds4_vk_submit_cb(true)) return 1;
            memcpy(pass == 0 ? ref : s1, dst, sizeof(ref));
        }
        double maxd = 0.0, maxrel = 0.0;
        uint32_t arg = 0, nbad = 0;
        for (uint32_t i = 0; i < NHEAD * HD; i++) {
            const double d = fabs((double)s1[i] - (double)ref[i]);
            if (d > 1e-4) nbad++;
            if (d > maxd) { maxd = d; arg = i; }
            const double r = d / (fabs((double)ref[i]) + 1e-9);
            if (r > maxrel) maxrel = r;
        }
        printf("M25 splits=1 vs 4 (n_keys=%u): maxdiff=%.3e rel=%.3e em i=%u "
               "(h=%u d=%u) ref=%.6f s1=%.6f nbad=%u\n",
               NK, maxd, maxrel, arg, arg / HD, arg % HD, ref[arg], s1[arg], nbad);
        /* onde se concentram as diferenças: por head e por bloco de 128 */
        uint32_t per_head[64] = {0};
        for (uint32_t i = 0; i < NHEAD * HD; i++)
            if (fabs((double)s1[i] - (double)ref[i]) > 1e-4) per_head[i / HD]++;
        for (uint32_t h = 0; h < 8; h++)
            printf("M25 head %u: nbad=%u\n", h, per_head[h]);
        ds4_vk_span_release(q); ds4_vk_span_release(raw);
        ds4_vk_span_release(scratch); ds4_vk_span_release(dst);
        ds4_vk_span_release(sinks); ds4_vk_span_release(stage16);
        ds4_vk_span_release(cmask); ds4_vk_span_release(comp16);
        if (getenv("DS4_MB_M25_ONLY")) goto mb_done;
    }

    mb_m26:;
    /* M26 (campanha 5, indexer/top-k em contexto longo): score_one (1 WG de
     * 128 threads por linha comprimida, q relido por WG) + topk (bitônico
     * por bloco de 128 + merges) nas shapes por contexto:
     *   ctx 2K -> n_comp 512 (dense, abaixo do threshold), 8K -> 2048,
     *   32K -> 8192, 64K -> 16384 (camadas razão 4).  Cadeia amortizada. */
    {
        const uint32_t NHEAD = 64, HD = 128, TOPK = 512, MAXC = 16384;
        void *q = NULL, *w = NULL, *comp = NULL, *scores = NULL, *sel = NULL;
        void *scr = NULL;
        if (!ds4_vk_span_alloc(&q, (uint64_t)NHEAD * HD * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&w, (uint64_t)NHEAD * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&comp, (uint64_t)MAXC * HD * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&scores, (uint64_t)MAXC * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&sel, (uint64_t)TOPK * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&scr, (uint64_t)MAXC * 4 * 2, false)) return 1;
        mb_fill_rand_f32(q, (uint64_t)NHEAD * HD, 1.0f, 0xa1u);
        mb_fill_rand_f32(w, NHEAD, 1.0f, 0xa2u);
        mb_fill_rand_f32(comp, (uint64_t)MAXC * HD, 1.0f, 0xa3u);
        const uint64_t qa = ds4_vk_addr_of(q), wa = ds4_vk_addr_of(w);
        const uint64_t ca = ds4_vk_addr_of(comp), sa = ds4_vk_addr_of(scores);
        const uint64_t la = ds4_vk_addr_of(sel), ra = ds4_vk_addr_of(scr);
        VkPipeline pso = ds4_vk_pipeline_get(vk_indexer_score_one_spv,
                                             vk_indexer_score_one_spv_len, NULL);
        if (!pso) return 1;
        printf("M26 indexer/topk por contexto (razão 4; cadeia de 8)\n");
        const uint32_t ncs[6] = { 512u, 1024u, 2048u, 4096u, 8192u, 16384u };
        for (int ci = 0; ci < 6; ci++) {
            const uint32_t nc = ncs[ci];
            /* score_one */
            uint8_t sp[80];
            memset(sp, 0, sizeof(sp));
            memcpy(sp + 0, &qa, 8); memcpy(sp + 8, &wa, 8);
            memcpy(sp + 16, &ca, 8); memcpy(sp + 24, &sa, 8);
            uint32_t v[11];
            v[0] = nc; v[1] = 1u; v[2] = NHEAD; v[3] = HD;
            v[4] = 0u; v[5] = 4u;
            v[6] = NHEAD * HD * 4u; v[7] = HD * 4u;
            v[8] = NHEAD * 4u; v[9] = HD * 4u; v[10] = nc * 4u;
            memcpy(sp + 32, v, 44);
            float scale = 1.0f / sqrtf((float)HD);
            memcpy(sp + 76, &scale, 4);
            const int NIT = 9, CH = 8;
            double ts[16], tt[16], tb[16];
            for (int it = 0; it < NIT; it++) {
                double t0 = now_ms();
                if (!ds4_vk_begin_cb()) exit(1);
                for (int k = 0; k < CH; k++)
                    if (!ds4_vk_dispatch(pso, sp, sizeof(sp), nc, 1, 1))
                        exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                ts[it] = (now_ms() - t0) / CH;
            }
            /* topk: replica a geometria do host (nth=128) */
            uint32_t nth = 1;
            while (nth < nc && (uint64_t)2u * nth <= 256u) nth *= 2u;
            const uint32_t npr = (nc + nth - 1u) / nth;
            const uint32_t btk = TOPK < nth ? TOPK : nth;
            uint32_t ww = TOPK;
            if (npr > 1u) {
                const uint32_t lastb = nc - (npr - 1u) * nth;
                ww = (npr - 1u) * btk + (lastb < btk ? lastb : btk);
            }
            uint32_t nthv = nth;
            VkSpecializationMapEntry me = { 0u, 0u, 4u };
            VkSpecializationInfo spec = { 1u, &me, 4u, &nthv };
            VkPipeline pb = ds4_vk_pipeline_get_named(vk_topk_block_spv,
                                                      vk_topk_block_spv_len,
                                                      &spec, "m26_topk_block");
            if (!pb) return 1;
            uint8_t bp[40];
            memset(bp, 0, sizeof(bp));
            const uint64_t bdst = npr <= 1u ? la : ra;   /* >1 bloco vai p/ scratch */
            memcpy(bp + 0, &sa, 8); memcpy(bp + 8, &bdst, 8);
            uint32_t bv[5];
            bv[0] = nc; bv[1] = 1u; bv[2] = nc * 4u; bv[3] = ww; bv[4] = btk;
            memcpy(bp + 16, bv, 20);
            for (int it = 0; it < NIT; it++) {
                double t0 = now_ms();
                if (!ds4_vk_begin_cb()) exit(1);
                for (int k = 0; k < CH; k++)
                    if (!ds4_vk_dispatch(pb, bp, sizeof(bp), npr, 1, 1))
                        exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                tt[it] = (now_ms() - t0) / CH;
            }
            /* topk completo (block + merges) */
            for (int it = 0; it < NIT; it++) {
                double t0 = now_ms();
                if (!ds4_vk_begin_cb()) exit(1);
                for (int k = 0; k < CH; k++) {
                    if (!ds4_vk_dispatch(pb, bp, sizeof(bp), npr, 1, 1))
                        exit(1);
                    uint32_t len = btk;
                    uint64_t cur = 0, next = (uint64_t)ww * 4u;
                    while (len < ww) {
                        const uint32_t nm = (ww + 2u * len - 1u) / (2u * len);
                        const int fin = nm == 1;
                        uint32_t mt = len < 512u ? len : 512u;
                        if (!mt) mt = 1u;
                        uint32_t mtv = mt;
                        VkSpecializationMapEntry me2 = { 0u, 0u, 4u };
                        VkSpecializationInfo spec2 = { 1u, &me2, 4u, &mtv };
                        VkPipeline pm = ds4_vk_pipeline_get_named(
                                vk_topk_merge_spv, vk_topk_merge_spv_len,
                                &spec2, "m26_topk_merge");
                        if (!pm) return 1;
                        uint8_t mp[56];
                        memset(mp, 0, sizeof(mp));
                        const uint64_t t1 = ra + cur, d1 = fin ? la : ra + next;
                        memcpy(mp + 0, &sa, 8); memcpy(mp + 8, &t1, 8);
                        memcpy(mp + 16, &d1, 8);
                        uint32_t mv[6];
                        mv[0] = nc; mv[1] = 1u; mv[2] = nc * 4u; mv[3] = ww;
                        mv[4] = fin ? TOPK : ww; mv[5] = len;
                        memcpy(mp + 24, mv, 24);
                        if (!ds4_vk_dispatch(pm, mp, sizeof(mp), nm, 1, 1))
                            exit(1);
                        const uint64_t t = cur; cur = next; next = t;
                        len *= 2u;
                    }
                }
                if (!ds4_vk_submit_cb(true)) exit(1);
                tb[it] = (now_ms() - t0) / CH;
            }
            printf("M26 n_comp=%-5u (ctx %-5u razão 4): score_one %7.1f us  "
                   "topk_block %7.1f us  topk_total %7.1f us  soma %7.1f us\n",
                   nc, nc * 4u, median(ts, NIT) * 1e3, median(tt, NIT) * 1e3,
                   median(tb, NIT) * 1e3,
                   (median(ts, NIT) + median(tb, NIT)) * 1e3);
        }
        ds4_vk_span_release(q); ds4_vk_span_release(w);
        ds4_vk_span_release(comp); ds4_vk_span_release(scores);
        ds4_vk_span_release(sel); ds4_vk_span_release(scr);
        if (getenv("DS4_MB_M26_ONLY")) goto mb_done;
    }

    mb_m27:;
    /* M27 (campanha 5): score_one multi-linha (R linhas/WG, q reusado) vs
     * produção, por contexto, com verificação bit-exata. */
    {
        const uint32_t NHEAD = 64, HD = 128, MAXC = 16384;
        void *q = NULL, *w = NULL, *comp = NULL, *sc_ref = NULL, *sc_new = NULL;
        if (!ds4_vk_span_alloc(&q, (uint64_t)NHEAD * HD * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&w, (uint64_t)NHEAD * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&comp, (uint64_t)MAXC * HD * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&sc_ref, (uint64_t)MAXC * 4, false)) return 1;
        if (!ds4_vk_span_alloc(&sc_new, (uint64_t)MAXC * 4, false)) return 1;
        mb_fill_rand_f32(q, (uint64_t)NHEAD * HD, 1.0f, 0xb1u);
        mb_fill_rand_f32(w, NHEAD, 1.0f, 0xb2u);
        mb_fill_rand_f32(comp, (uint64_t)MAXC * HD, 1.0f, 0xb3u);
        const uint64_t qa = ds4_vk_addr_of(q), wa = ds4_vk_addr_of(w);
        const uint64_t ca = ds4_vk_addr_of(comp);
        const uint64_t ra = ds4_vk_addr_of(sc_ref);
        const uint64_t na = ds4_vk_addr_of(sc_new);
        VkPipeline pso = ds4_vk_pipeline_get(vk_indexer_score_one_spv,
                                             vk_indexer_score_one_spv_len, NULL);
        if (!pso) return 1;
        const uint32_t ncs[6] = { 512u, 1024u, 2048u, 4096u, 8192u, 16384u };
        const uint32_t rs[4] = { 1u, 4u, 8u, 16u };
        printf("M27 indexer score_one: produção (1 linha/WG) vs R linhas/WG\n");
        for (int ci = 0; ci < 6; ci++) {
            const uint32_t nc = ncs[ci];
            uint8_t sp[80];
            memset(sp, 0, sizeof(sp));
            memcpy(sp + 0, &qa, 8); memcpy(sp + 8, &wa, 8);
            memcpy(sp + 16, &ca, 8); memcpy(sp + 24, &ra, 8);
            uint32_t v[11];
            v[0] = nc; v[1] = 1u; v[2] = NHEAD; v[3] = HD;
            v[4] = 0u; v[5] = 4u;
            v[6] = NHEAD * HD * 4u; v[7] = HD * 4u;
            v[8] = NHEAD * 4u; v[9] = HD * 4u; v[10] = nc * 4u;
            memcpy(sp + 32, v, 44);
            float scale = 1.0f / sqrtf((float)HD);
            memcpy(sp + 76, &scale, 4);
            const int NIT = 9, CH = 8;
            double ts[16];
            for (int it = 0; it < NIT; it++) {
                double t0 = now_ms();
                if (!ds4_vk_begin_cb()) exit(1);
                for (int k = 0; k < CH; k++)
                    if (!ds4_vk_dispatch(pso, sp, sizeof(sp), nc, 1, 1))
                        exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                ts[it] = (now_ms() - t0) / CH;
            }
            const double base_us = median(ts, NIT) * 1e3;
            printf("M27 n_comp=%-5u base %7.1f us |", nc, base_us);
            for (int ri = 1; ri < 4; ri++) {
                const uint32_t R = rs[ri];
                uint32_t rv = R;
                VkSpecializationMapEntry me = { 0u, 0u, 4u };
                VkSpecializationInfo spec = { 1u, &me, 4u, &rv };
                VkPipeline pr = ds4_vk_pipeline_get_named(
                        vk_indexer_score_rows_spv,
                        vk_indexer_score_rows_spv_len, &spec, "indexer_rows");
                if (!pr) return 1;
                uint8_t sp2[80];
                memcpy(sp2, sp, sizeof(sp));
                memcpy(sp2 + 24, &na, 8);
                const uint32_t grid = (nc + R - 1u) / R;
                for (int it = 0; it < NIT; it++) {
                    double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    for (int k = 0; k < CH; k++)
                        if (!ds4_vk_dispatch(pr, sp2, sizeof(sp2), grid, 1, 1))
                            exit(1);
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    ts[it] = (now_ms() - t0) / CH;
                }
                printf(" R=%u %7.1f us (%+.0f%%)", R, median(ts, NIT) * 1e3,
                       100.0 * (median(ts, NIT) * 1e3 - base_us) / base_us);
            }
            printf("\n");
            /* bit-exatidão: R=16 vs produção no último shape medido */
            if (ci == 5) {
                uint32_t rv = 16u;
                VkSpecializationMapEntry me = { 0u, 0u, 4u };
                VkSpecializationInfo spec = { 1u, &me, 4u, &rv };
                VkPipeline pr = ds4_vk_pipeline_get_named(
                        vk_indexer_score_rows_spv,
                        vk_indexer_score_rows_spv_len, &spec, "indexer_rows");
                memset(sc_ref, 0, (uint64_t)nc * 4);
                memset(sc_new, 0, (uint64_t)nc * 4);
                if (!ds4_vk_dispatch(pso, sp, sizeof(sp), nc, 1, 1)) return 1;
                if (!ds4_vk_submit_cb(true)) return 1;
                uint8_t sp2[80];
                memcpy(sp2, sp, sizeof(sp));
                memcpy(sp2 + 24, &na, 8);
                if (!ds4_vk_dispatch(pr, sp2, sizeof(sp2),
                                     (nc + 15u) / 16u, 1, 1)) return 1;
                if (!ds4_vk_submit_cb(true)) return 1;
                const float *a = sc_ref, *b2 = sc_new;
                uint64_t nd = 0;
                double maxd = 0.0;
                for (uint32_t i = 0; i < nc; i++) {
                    if (a[i] != b2[i]) { nd++; if (fabs(a[i]-b2[i]) > maxd) maxd = fabs(a[i]-b2[i]); }
                }
                printf("M27 R=16 vs produção (n_comp=%u): %llu/%u diferentes, "
                       "maxdiff=%.3e\n", nc, (unsigned long long)nd, nc, maxd);
            }
        }
        ds4_vk_span_release(q); ds4_vk_span_release(w);
        ds4_vk_span_release(comp); ds4_vk_span_release(sc_ref);
        ds4_vk_span_release(sc_new);
        if (getenv("DS4_MB_M27_ONLY")) goto mb_done;
    }

    mb_m30:;
    /* M30 (2026-09-29, audit pos-etapas0-3 item 4C): ilha coopmat com
     * dequant Q8 por tile em LDS + WMMA 16x16x16 f32 (shader novo) contra o
     * SIMD small-n de produção (toktile TR=B, RR=3), nas matrizes reais do
     * dense DeepSeek, B=2..6, incluindo output_a strided (8 grupos) e o head
     * shard.  Mede o custo integral (dequant+WMMA+epílogo+dispatches) e a
     * precisão contra referência CPU (Q8 x f32 para o SIMD; Q8 x f16 para o
     * coopmat). */
    if (g_vk.has_coopmat) {
        struct { uint32_t in, out, groups; const char *name; } shapes30[] = {
            { 4096u, 1024u, 1u, "q_a 4096->1024" },
            { 1024u, 32768u, 1u, "q_b 1024->32768" },
            { 4096u, 512u, 1u, "kv 4096->512" },
            { 8192u, 4096u, 1u, "out_b 8192->4096" },
            { 4096u, 1024u, 8u, "out_a x8 strided" },
            { 4096u, 64640u, 1u, "head shard 4096->64640" },
        };
        VkPipeline pcm = ds4_vk_pipeline_get(
            vk_matvec_q8_0_coopmat_tile_spv,
            vk_matvec_q8_0_coopmat_tile_spv_len, NULL);
        VkPipeline psimd[5] = {0};
        for (uint32_t b = 0; b < 5u; b++) {
            uint32_t data[2] = { b + 2u, 3u };
            VkSpecializationMapEntry me[2] = {
                { .constantID = 0u, .offset = 0u, .size = sizeof(uint32_t) },
                { .constantID = 1u, .offset = sizeof(uint32_t),
                  .size = sizeof(uint32_t) },
            };
            VkSpecializationInfo spec = { .mapEntryCount = 2u,
                                          .pMapEntries = me,
                                          .dataSize = sizeof(data),
                                          .pData = data };
            psimd[b] = ds4_vk_pipeline_get_named(
                vk_matvec_q8_0_toktile_spv, vk_matvec_q8_0_toktile_spv_len,
                &spec, "mb_m30_simd");
        }
        if (!pcm || !psimd[0]) {
            fprintf(stderr, "M30 pipeline failed (coopmat=%d simd=%d)\n",
                    pcm != NULL, psimd[0] != NULL);
            return 1;
        }
        printf("M30 coopmat Q8 dequant/tile vs SIMD small-n "
               "(f32 accum; x f16 no coopmat)\n");
        const uint32_t max_shapes30 = getenv("DS4_MB_M30_SHAPES")
            ? (uint32_t)atoi(getenv("DS4_MB_M30_SHAPES"))
            : (uint32_t)(sizeof(shapes30) / sizeof(shapes30[0]));
        fflush(stdout);
        for (size_t s = 0;
             s < sizeof(shapes30) / sizeof(shapes30[0]) &&
                 s < max_shapes30;
             s++) {
            const uint32_t in = shapes30[s].in;
            const uint32_t out = shapes30[s].out;
            const uint32_t ng = shapes30[s].groups;
            const uint64_t row_bytes = (uint64_t)(in / 32u) * 34u;
            const uint64_t wb = (uint64_t)ng * out * row_bytes;
            const uint64_t x32_bytes = 16u * (uint64_t)ng * in * 4u;
            const uint64_t x16_bytes = 16u * (uint64_t)ng * in * 2u;
            const uint64_t o_bytes = 6u * (uint64_t)ng * out * 4u;
            void *wh = NULL, *x32 = NULL, *x16 = NULL, *ocm = NULL;
            void *osimd = NULL;
            if (!ds4_vk_span_alloc(&wh, wb, false)) return 1;
            if (!ds4_vk_span_alloc(&x32, x32_bytes, false)) return 1;
            if (!ds4_vk_span_alloc(&x16, x16_bytes, false)) return 1;
            if (!ds4_vk_span_alloc(&ocm, o_bytes, false)) return 1;
            if (!ds4_vk_span_alloc(&osimd, o_bytes, false)) return 1;
            mb_fill_q8_0_rand(wh, wb / 34u, (uint32_t)s + 0x30u);
            mb_fill_rand_f32(x32, x32_bytes / 4u, 1.0f,
                             (uint32_t)s + 0x77u);
            for (uint64_t i = 0; i < x16_bytes / 2u; i++)
                ((uint16_t *)x16)[i] = mb_f32_to_f16(((float *)x32)[i]);
            const uint64_t wa = ds4_vk_addr_of(wh);
            const uint64_t x32a = ds4_vk_addr_of(x32);
            const uint64_t x16a = ds4_vk_addr_of(x16);
            const uint64_t ocma = ds4_vk_addr_of(ocm);
            const uint64_t osma = ds4_vk_addr_of(osimd);
            for (uint32_t B = 2u; B <= 6u; B++) {
                const uint32_t xstride = ng * in;
                const uint32_t dstride = ng * out;
                double tv[11];
                for (int it = 0; it < 11; it++) {
                    const double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    for (uint32_t g = 0; g < ng; g++) {
                        uint8_t pc[56];
                        memset(pc, 0, sizeof(pc));
                        uint64_t a = wa + (uint64_t)g * out * row_bytes;
                        uint64_t b = x16a + (uint64_t)g * in * 2u;
                        uint64_t c = ocma + (uint64_t)g * out * 4u;
                        memcpy(pc + 0, &a, 8); memcpy(pc + 8, &b, 8);
                        memcpy(pc + 16, &c, 8);
                        uint32_t v[8] = { in, out, B, xstride, dstride,
                                          0u, 0u, 0u };
                        memcpy(pc + 24, v, 32);
                        if (!ds4_vk_dispatch(pcm, pc, sizeof(pc),
                                             (out + 15u) / 16u, 1u, 1u))
                            exit(1);
                    }
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    tv[it] = now_ms() - t0;
                }
                const double tcm = median(tv, 11);
                for (int it = 0; it < 11; it++) {
                    const double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    for (uint32_t g = 0; g < ng; g++) {
                        uint8_t pc[56];
                        memset(pc, 0, sizeof(pc));
                        uint64_t a = wa + (uint64_t)g * out * row_bytes;
                        uint64_t b = x32a + (uint64_t)g * in * 4u;
                        uint64_t c = osma + (uint64_t)g * out * 4u;
                        memcpy(pc + 0, &a, 8); memcpy(pc + 8, &a, 8);
                        memcpy(pc + 16, &b, 8); memcpy(pc + 24, &c, 8);
                        uint32_t v[6] = { in, out, B, 0u, xstride, dstride };
                        memcpy(pc + 32, v, 24);
                        if (!ds4_vk_dispatch(psimd[B - 2u], pc, sizeof(pc),
                                             (out + 2u) / 3u, 1u, 1u))
                            exit(1);
                    }
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    tv[it] = now_ms() - t0;
                }
                const double tsimd = median(tv, 11);
                /* Precisão: 8 elementos do grupo 0 e do grupo ng/2. */
                float *x16f = malloc((size_t)in * sizeof(float));
                if (!x16f) return 1;
                double rel_cm = 0.0, rel_simd = 0.0;
                for (uint32_t probe = 0; probe < 8u; probe++) {
                    const uint32_t n = probe % B;
                    const uint32_t g = (probe & 4u) ? ng / 2u : 0u;
                    const uint32_t m = (out / 2u) +
                        (uint32_t)(probe * 17u) % (out / 2u);
                    const uint8_t *row = (const uint8_t *)wh +
                        (uint64_t)g * out * row_bytes +
                        (uint64_t)m * row_bytes;
                    const float *xf = (const float *)x32 +
                        (uint64_t)n * xstride + (uint64_t)g * in;
                    for (uint32_t k = 0; k < in; k++)
                        x16f[k] = mb_f16_to_f32(
                            ((const uint16_t *)x16)[(uint64_t)n * xstride +
                                                    (uint64_t)g * in + k]);
                    const float ref32 = mb_q8_0_dot_f32(row, xf, in);
                    const float ref16 = mb_q8_0_dot_f32(row, x16f, in);
                    const float got_cm = ((float *)ocm)[(uint64_t)n * dstride +
                                                        (uint64_t)g * out + m];
                    const float got_simd = ((float *)osimd)[(uint64_t)n * dstride +
                                                            (uint64_t)g * out + m];
                    const double den32 = fabs(ref32) > 1.0 ? fabs(ref32) : 1.0;
                    const double den16 = fabs(ref16) > 1.0 ? fabs(ref16) : 1.0;
                    rel_cm = fmax(rel_cm, fabs(got_cm - ref16) / den16);
                    rel_simd = fmax(rel_simd,
                                    fabs(got_simd - ref32) / den32);
                }
                printf("M30 %-22s B=%u : cm %7.3f ms | simd %7.3f ms | "
                       "speedup %5.2fx | rel cm %.2e simd %.2e | "
                       "%s\n",
                       shapes30[s].name, B, tcm, tsimd,
                       tsimd / (tcm > 0.0 ? tcm : 1.0),
                       rel_cm, rel_simd,
                       rel_simd < 5e-4 && rel_cm < 5e-3 ? "ok" : "CHECK");
                fflush(stdout);
                free(x16f);
            }
            ds4_vk_span_release(wh); ds4_vk_span_release(x32);
            ds4_vk_span_release(x16); ds4_vk_span_release(ocm);
            ds4_vk_span_release(osimd);
        }
        if (getenv("DS4_MB_M30_ONLY")) goto mb_done;
    }

    mb_d4:;
    /* D4 (AUDIT-2026-10-10 §5, condicional): Q8_0 dense CM sem dequantizar
     * a matriz inteira.  O tile LDS K128 (vk_matvec_q8_0_coopmat_tile,
     * C16x16 por WG com token-tiling via grid.y) contra o caminho vigente
     * (vk_q8_0_to_f16 global + vk_matvec_q8_0_coopmat) e o toktile SIMD de
     * produção, nos shapes dense do DeepSeek e M=16/32/64.  Mede conversão
     * e GEMM separados; a validação compara tile vs CM (ambos com pesos em
     * f16) em 8 elementos. */
    if (g_vk.has_coopmat) {
        const struct { uint32_t in, out; const char *name; } d4shapes[] = {
            { 4096u, 1024u, "q_a 4096->1024" },
            { 4096u, 512u,  "kv 4096->512" },
            { 8192u, 4096u, "out_b 8192->4096" },
            { 1024u, 32768u,"q_b 1024->32768" },
        };
        const uint32_t d4M[] = { 16u, 32u, 64u, 128u, 256u, 512u };
        VkPipeline ptile = ds4_vk_pipeline_get(
            vk_matvec_q8_0_coopmat_tile_spv,
            vk_matvec_q8_0_coopmat_tile_spv_len, NULL);
        VkPipeline pcm = ds4_vk_pipeline_get(vk_matvec_q8_0_coopmat_spv,
                                             vk_matvec_q8_0_coopmat_spv_len,
                                             NULL);
        VkPipeline pconv = ds4_vk_pipeline_get(vk_q8_0_to_f16_spv,
                                               vk_q8_0_to_f16_spv_len,
                                               NULL);
        VkPipeline pt64 = ds4_vk_pipeline_get(
            vk_matvec_q8_0_coopmat_tile64_spv,
            vk_matvec_q8_0_coopmat_tile64_spv_len, NULL);
        uint32_t d4spec[2] = { 32u, 3u };
        VkSpecializationMapEntry d4me[2] = {
            { .constantID = 0u, .offset = 0u, .size = sizeof(uint32_t) },
            { .constantID = 1u, .offset = sizeof(uint32_t),
              .size = sizeof(uint32_t) },
        };
        VkSpecializationInfo d4si = { .mapEntryCount = 2u,
                                      .pMapEntries = d4me,
                                      .dataSize = sizeof(d4spec),
                                      .pData = d4spec };
        VkPipeline psimd = ds4_vk_pipeline_get_named(
            vk_matvec_q8_0_toktile_spv, vk_matvec_q8_0_toktile_spv_len,
            &d4si, "mb_d4_simd");
        if (!ptile || !pcm || !pconv || !psimd || !pt64) {
            fprintf(stderr, "D4 pipeline failed\n");
            return 1;
        }
        printf("D4 Q8 CM por tile vs q8->f16 global + CM vs toktile SIMD\n");
        fflush(stdout);
        for (size_t s = 0; s < sizeof(d4shapes) / sizeof(d4shapes[0]); s++) {
            const uint32_t in = d4shapes[s].in, out = d4shapes[s].out;
            const uint64_t nb = (uint64_t)out * in / 32u;
            const uint64_t wb = nb * 34u;
            const uint64_t w16b = (uint64_t)out * in * 2u;
            /* buffers sized for the largest swept M (512): the M=512
             * extension read past the old 64-token spans and faulted. */
            const uint32_t d4mmax = 512u;
            const uint64_t x32b = (uint64_t)d4mmax * in * 4u;
            const uint64_t x16b = (uint64_t)d4mmax * in * 2u;
            const uint64_t ob = (uint64_t)d4mmax * out * 4u;
            void *wq = NULL, *w16 = NULL, *x32 = NULL, *x16 = NULL;
            void *otile = NULL, *ocm = NULL, *osimd = NULL, *o64 = NULL;
            if (!ds4_vk_span_alloc(&wq, wb, false)) return 1;
            if (!ds4_vk_span_alloc(&w16, w16b, false)) return 1;
            if (!ds4_vk_span_alloc(&x32, x32b, false)) return 1;
            if (!ds4_vk_span_alloc(&x16, x16b, false)) return 1;
            if (!ds4_vk_span_alloc(&otile, ob, false)) return 1;
            if (!ds4_vk_span_alloc(&ocm, ob, false)) return 1;
            if (!ds4_vk_span_alloc(&osimd, ob, false)) return 1;
            if (!ds4_vk_span_alloc(&o64, ob, false)) return 1;
            mb_fill_q8_0_rand(wq, nb, (uint32_t)s + 0x40u);
            mb_fill_rand_f32(x32, x32b / 4u, 1.0f, (uint32_t)s + 0x55u);
            for (uint64_t i = 0; i < x16b / 2u; i++)
                ((uint16_t *)x16)[i] = mb_f32_to_f16(((float *)x32)[i]);
            memset(otile, 0, ob); memset(ocm, 0, ob); memset(osimd, 0, ob);
            memset(o64, 0, ob);
            const uint64_t wqa = ds4_vk_addr_of(wq);
            const uint64_t w16a = ds4_vk_addr_of(w16);
            const uint64_t x32a = ds4_vk_addr_of(x32);
            const uint64_t x16a = ds4_vk_addr_of(x16);
            const uint64_t ota = ds4_vk_addr_of(otile);
            const uint64_t o64a = ds4_vk_addr_of(o64);
            const uint64_t oca = ds4_vk_addr_of(ocm);
            const uint64_t osa = ds4_vk_addr_of(osimd);
            for (size_t mi = 0; mi < sizeof(d4M) / sizeof(d4M[0]); mi++) {
                const uint32_t m = d4M[mi];
                uint8_t pc[56];
                double tt[7], tc[7], tv[7], ts[7], t64[7];
                for (int it = 0; it < 7; it++) {
                    const double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    memset(pc, 0, sizeof(pc));
                    memcpy(pc + 0, &wqa, 8); memcpy(pc + 8, &x16a, 8);
                    memcpy(pc + 16, &ota, 8);
                    uint32_t v[8] = { in, out, m, 0u, 0u, 0u, 0u, 0u };
                    memcpy(pc + 24, v, 32);
                    if (!ds4_vk_dispatch(ptile, pc, sizeof(pc),
                                         (out + 15u) / 16u,
                                         (m + 15u) / 16u, 1u)) exit(1);
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    tt[it] = now_ms() - t0;
                }
                for (int it = 0; it < 7; it++) {
                    const double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    uint8_t cv[24];
                    memset(cv, 0, sizeof(cv));
                    memcpy(cv + 0, &wqa, 8); memcpy(cv + 8, &w16a, 8);
                    uint32_t nbb = (uint32_t)nb, z = 0u;
                    memcpy(cv + 16, &nbb, 4); memcpy(cv + 20, &z, 4);
                    if (!ds4_vk_dispatch(pconv, cv, sizeof(cv),
                                         ((uint32_t)nb + 255u) / 256u, 1u,
                                         1u)) exit(1);
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    tc[it] = now_ms() - t0;
                }
                for (int it = 0; it < 7; it++) {
                    const double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    memset(pc, 0, sizeof(pc));
                    memcpy(pc + 0, &w16a, 8); memcpy(pc + 8, &x16a, 8);
                    memcpy(pc + 16, &oca, 8);
                    uint32_t v[8] = { in, out, m, 0u, 0u, 0u, 0u, 0u };
                    memcpy(pc + 24, v, 32);
                    if (!ds4_vk_dispatch(pcm, pc, sizeof(pc),
                                         (out + 15u) / 16u,
                                         (m + 63u) / 64u, 1u)) exit(1);
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    tv[it] = now_ms() - t0;
                }
                for (int it = 0; it < 7; it++) {
                    const double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    memset(pc, 0, sizeof(pc));
                    memcpy(pc + 0, &wqa, 8); memcpy(pc + 8, &x16a, 8);
                    memcpy(pc + 16, &o64a, 8);
                    uint32_t v64[8] = { in, out, m, 0u, 0u, 0u, 0u, 0u };
                    memcpy(pc + 24, v64, 32);
                    if (!ds4_vk_dispatch(pt64, pc, sizeof(pc),
                                         (out + 15u) / 16u,
                                         (m + 63u) / 64u, 1u)) exit(1);
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    t64[it] = now_ms() - t0;
                }
                for (int it = 0; it < 7; it++) {
                    const double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    uint8_t sp[56];
                    memset(sp, 0, sizeof(sp));
                    memcpy(sp + 0, &wqa, 8); memcpy(sp + 8, &wqa, 8);
                    memcpy(sp + 16, &x32a, 8); memcpy(sp + 24, &osa, 8);
                    uint32_t v[6] = { in, out, m, 0u, 0u, 0u };
                    memcpy(sp + 32, v, 24);
                    if (!ds4_vk_dispatch(psimd, sp, sizeof(sp),
                                         (out + 2u) / 3u,
                                         (m + 31u) / 32u, 1u)) exit(1);
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    ts[it] = now_ms() - t0;
                }
                double rel = 0.0, rel64 = 0.0;
                uint64_t diff = 0, diff64 = 0, first64 = 0;
                int finite64 = 1;
                for (uint64_t k = 0; k < (uint64_t)m * out; k++) {
                    const float a = ((float *)otile)[k];
                    const float b = ((float *)ocm)[k];
                    if (a != b) diff++;
                    const float c64 = ((float *)o64)[k];
                    if (memcmp((const uint8_t *)o64 + k * sizeof(float),
                               (const uint8_t *)ocm + k * sizeof(float),
                               sizeof(float)) != 0) {
                        if (diff64 == 0) first64 = k;
                        diff64++;
                    }
                    if (!isfinite(c64) || !isfinite(b)) finite64 = 0;
                    { const double dd = fabs((double)((float *)otile)[k] -
                                             (double)b) /
                          (fabs((double)b) > 1.0 ? fabs((double)b) : 1.0);
                      if (dd > rel64) rel64 = dd; }
                    const double den = fabs((double)b) > 1.0 ? fabs((double)b)
                                                            : 1.0;
                    const double d = fabs((double)a - (double)b) / den;
                    if (d > rel) rel = d;
                }
                printf("D4 %-16s M=%2u tile %7.3f | conv %6.3f + cm %7.3f "
                       "(tot %7.3f) | simd %7.3f | tile/CM %.2fx rel %.1e "
                       "diff %llu/%llu | t64 %7.3f (t64/CM %.2fx) "
                       "diff64 %llu/%llu first64 t=%llu r=%llu "
                       "o64[0]=%.3f cm[0]=%.3f\n",
                       d4shapes[s].name, m, median(tt, 7), median(tc, 7),
                       median(tv, 7), median(tc, 7) + median(tv, 7),
                       median(ts, 7),
                       (median(tc, 7) + median(tv, 7)) / median(tt, 7), rel,
                       (unsigned long long)diff, (unsigned long long)m * out,
                       median(t64, 7),
                       (median(tc, 7) + median(tv, 7)) / median(t64, 7),
                       (unsigned long long)diff64,
                       (unsigned long long)m * out,
                       (unsigned long long)(first64 / out),
                       (unsigned long long)(first64 % out),
                       (double)((float *)o64)[0], (double)((float *)ocm)[0]);
                if (diff64 != 0u || !finite64) {
                    fprintf(stderr,
                            "D4 numeric gate failed for %s M=%u: "
                            "byte_diff=%llu/%llu finite=%d\n",
                            d4shapes[s].name, m,
                            (unsigned long long)diff64,
                            (unsigned long long)m * out, finite64);
                    bench_rc = 1;
                }
                fflush(stdout);
            }
            ds4_vk_span_release(wq); ds4_vk_span_release(w16);
            ds4_vk_span_release(x32); ds4_vk_span_release(x16);
            ds4_vk_span_release(otile); ds4_vk_span_release(ocm);
            ds4_vk_span_release(osimd); ds4_vk_span_release(o64);
        }
        if (getenv("DS4_MB_D4_ONLY")) goto mb_done;
    }

    mb_d3d:;
    /* D3 down island (AUDIT §6): Q4_K x Q8_K 16x16 tile com INT8 WMMA +
     * epilogo por grupo32 vs o mesmo tile com DP4; oraculo CPU
     * mb_q4_k_q8_k. */
    if (g_vk.has_coopmat) {
        const uint32_t out = getenv("DS4_MB_D3D_OUT")
            ? (uint32_t)atoi(getenv("DS4_MB_D3D_OUT")) : 4096u;
        const uint32_t in = getenv("DS4_MB_D3D_IN")
            ? (uint32_t)atoi(getenv("DS4_MB_D3D_IN")) : 2048u;
        const uint32_t nb = in / 256u;
        const uint64_t wb = (uint64_t)out * nb * 144u;
        const uint64_t xqb = 16ull * nb * 292u;
        const uint64_t ob = 16ull * out * 4u;
        const uint64_t xb = 16ull * in * 4u;
        void *w = NULL, *xq = NULL, *xf = NULL, *ow = NULL, *od = NULL;
        if (!ds4_vk_span_alloc(&w, wb, false)) return 1;
        if (!ds4_vk_span_alloc(&xq, xqb, false)) return 1;
        if (!ds4_vk_span_alloc(&xf, xb, false)) return 1;
        if (!ds4_vk_span_alloc(&ow, ob, false)) return 1;
        if (!ds4_vk_span_alloc(&od, ob, false)) return 1;
        for (uint32_t r = 0; r < out; r++)
            for (uint32_t b = 0; b < nb; b++)
                mb_fill_q4_k_block((uint8_t *)w +
                                   ((uint64_t)r * nb + b) * 144u, r * 131u + b);
        mb_fill_rand_f32(xf, xb / 4u, 2.0f, 0x6d3du);
        mb_q8k *xqc = malloc(16ull * nb * sizeof(mb_q8k));
        if (!xqc) return 1;
        for (uint32_t e = 0; e < 16u; e++)
            for (uint32_t b = 0; b < nb; b++)
                mb_quantize_q8k((const float *)xf + (uint64_t)e * in + b * 256u,
                                &xqc[(uint64_t)e * nb + b], 256u);
        memcpy(xq, xqc, xqb);
        memset(ow, 0, ob); memset(od, 0, ob);
        const uint64_t wa = ds4_vk_addr_of(w), xa = ds4_vk_addr_of(xq);
        const uint64_t owa = ds4_vk_addr_of(ow), oda = ds4_vk_addr_of(od);
        uint32_t m0 = 0u, m1 = 1u;
        VkSpecializationMapEntry me = { .constantID = 0u, .offset = 0u,
                                        .size = sizeof(uint32_t) };
        VkSpecializationInfo s0 = { .mapEntryCount = 1u, .pMapEntries = &me,
                                    .dataSize = sizeof(m0), .pData = &m0 };
        VkSpecializationInfo s1 = { .mapEntryCount = 1u, .pMapEntries = &me,
                                    .dataSize = sizeof(m1), .pData = &m1 };
        VkPipeline pw = ds4_vk_pipeline_get_named(
            vk_mb_d3_down_spv, vk_mb_d3_down_spv_len, &s0, "mb_d3d_wmma");
        VkPipeline pd = ds4_vk_pipeline_get_named(
            vk_mb_d3_down_spv, vk_mb_d3_down_spv_len, &s1, "mb_d3d_dp4");
        if (!pw || !pd) { fprintf(stderr, "D3D pipeline failed\n"); return 1; }
        uint8_t pc[32];
        memset(pc, 0, sizeof(pc));
        memcpy(pc + 0, &wa, 8); memcpy(pc + 8, &xa, 8);
        memcpy(pc + 16, &owa, 8);
        uint32_t v[4] = { out, in, 0u, 0u };
        memcpy(pc + 24, v, 8);
        if (!ds4_vk_begin_cb()) exit(1);
        if (!ds4_vk_dispatch(pw, pc, sizeof(pc), (out + 15u) / 16u, 1u, 1u))
            exit(1);
        if (!ds4_vk_submit_cb(true)) exit(1);
        memcpy(pc + 16, &oda, 8);
        if (!ds4_vk_begin_cb()) exit(1);
        if (!ds4_vk_dispatch(pd, pc, sizeof(pc), (out + 15u) / 16u, 1u, 1u))
            exit(1);
        if (!ds4_vk_submit_cb(true)) exit(1);
        double rel = 0.0, reld = 0.0;
        uint64_t bad = 0;
        for (uint32_t e = 0; e < 16u; e++)
            for (uint32_t r = 0; r < out; r++) {
                const float ref = mb_q4_k_q8_k(
                    (const uint8_t *)w + (uint64_t)r * nb * 144u,
                    &xqc[(uint64_t)e * nb], in);
                const float g0 = ((float *)ow)[(uint64_t)e * out + r];
                const float g1 = ((float *)od)[(uint64_t)e * out + r];
                const double den = fabs((double)ref) > 1.0 ? fabs((double)ref)
                                                           : 1.0;
                const double d0 = fabs((double)g0 - (double)ref) / den;
                const double d1 = fabs((double)g1 - (double)ref) / den;
                if (d0 > rel) rel = d0;
                if (d1 > reld) reld = d1;
                if (d0 > 1e-4 || d1 > 1e-4) bad++;
            }
        double tw[7], td[7];
        for (int it = 0; it < 7; it++) {
            const double s = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            memcpy(pc + 16, &owa, 8);
            if (!ds4_vk_dispatch(pw, pc, sizeof(pc), (out + 15u) / 16u,
                                 1u, 1u)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            tw[it] = now_ms() - s;
        }
        for (int it = 0; it < 7; it++) {
            const double s = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            memcpy(pc + 16, &oda, 8);
            if (!ds4_vk_dispatch(pd, pc, sizeof(pc), (out + 15u) / 16u,
                                 1u, 1u)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            td[it] = now_ms() - s;
        }
        const double macs = (double)out * 16.0 * (double)in;
        printf("D3 down island out=%u in=%u: wmma %8.3f ms (%.1f GOP/s) | "
               "dp4 %8.3f ms (%.1f GOP/s) | wmma/dp4 %.2fx | rel wmma %.1e "
               "dp4 %.1e bad %llu\n",
               out, in, median(tw, 7), macs / median(tw, 7) / 1e6,
               median(td, 7), macs / median(td, 7) / 1e6,
               median(td, 7) / median(tw, 7), rel, reld,
               (unsigned long long)bad);
        if (bad != 0u) {
            fprintf(stderr,
                    "D3D numeric gate failed: %llu/%llu outputs exceed 1e-4\n",
                    (unsigned long long)bad,
                    (unsigned long long)16u * out);
            bench_rc = 1;
        }
        fflush(stdout);
        free(xqc);
        ds4_vk_span_release(w); ds4_vk_span_release(xq);
        ds4_vk_span_release(xf); ds4_vk_span_release(ow);
        ds4_vk_span_release(od);
        if (getenv("DS4_MB_D3D_ONLY")) goto mb_done;
    }

    mb_d3:;
    /* D3 (AUDIT-2026-10-10 §6, condicional): probe cru do dot inteiro do
     * down Q4_K x Q8_K.  A mesma matematica (16 linhas x 16 entradas, K)
     * via coopmat UINT8 x SINT8 -> SINT32 e via DP4 (dotPacked4x8EXT),
     * com validacao cruzada e tempos, para decidir se vale construir o
     * epilogo por grupo32 + decode em LDS. */
    if (g_vk.has_coopmat) {
        const uint32_t out = getenv("DS4_MB_D3_OUT")
            ? (uint32_t)atoi(getenv("DS4_MB_D3_OUT")) : 4096u;
        const uint32_t in = getenv("DS4_MB_D3_IN")
            ? (uint32_t)atoi(getenv("DS4_MB_D3_IN")) : 2048u;
        const uint64_t ab = (uint64_t)out * in;
        const uint64_t bb = 16ull * in;
        const uint64_t cb = (uint64_t)out * 16u * 4u;
        void *a = NULL, *b = NULL, *cw = NULL, *cd = NULL;
        if (!ds4_vk_span_alloc(&a, ab, false)) return 1;
        if (!ds4_vk_span_alloc(&b, bb, false)) return 1;
        if (!ds4_vk_span_alloc(&cw, cb, false)) return 1;
        if (!ds4_vk_span_alloc(&cd, cb, false)) return 1;
        {
            uint32_t st = 0x12345678u;
            for (uint64_t i = 0; i < ab; i++) {
                st = st * 1664525u + 1013904223u;
                ((uint8_t *)a)[i] = (uint8_t)(st >> 13) & 15u;
            }
            for (uint64_t i = 0; i < bb; i++) {
                st = st * 1664525u + 1013904223u;
                ((int8_t *)b)[i] = (int8_t)(st >> 16);
            }
            memset(cw, 0, cb); memset(cd, 0, cb);
        }
        const uint64_t aa = ds4_vk_addr_of(a);
        const uint64_t ba = ds4_vk_addr_of(b);
        const uint64_t cwa = ds4_vk_addr_of(cw);
        const uint64_t cda = ds4_vk_addr_of(cd);
        uint32_t m0 = 0u, m1 = 1u;
        VkSpecializationMapEntry me = { .constantID = 0u, .offset = 0u,
                                        .size = sizeof(uint32_t) };
        VkSpecializationInfo s0 = { .mapEntryCount = 1u, .pMapEntries = &me,
                                    .dataSize = sizeof(m0), .pData = &m0 };
        VkSpecializationInfo s1 = { .mapEntryCount = 1u, .pMapEntries = &me,
                                    .dataSize = sizeof(m1), .pData = &m1 };
        VkPipeline pw = ds4_vk_pipeline_get_named(
            vk_mb_d3_int8_spv, vk_mb_d3_int8_spv_len, &s0, "mb_d3_wmma");
        VkPipeline pd = ds4_vk_pipeline_get_named(
            vk_mb_d3_int8_spv, vk_mb_d3_int8_spv_len, &s1, "mb_d3_dp4");
        if (!pw || !pd) { fprintf(stderr, "D3 pipeline failed\n"); return 1; }
        uint8_t pc[32];
        memset(pc, 0, sizeof(pc));
        memcpy(pc + 0, &aa, 8); memcpy(pc + 8, &ba, 8);
        uint32_t v[4] = { out, in, 0u, 0u };
        const double t0 = now_ms();
        memcpy(pc + 16, &cwa, 8); memcpy(pc + 24, v, 8);
        if (!ds4_vk_begin_cb()) exit(1);
        if (!ds4_vk_dispatch(pw, pc, sizeof(pc), (out + 15u) / 16u, 1u, 1u))
            exit(1);
        if (!ds4_vk_submit_cb(true)) exit(1);
        memcpy(pc + 16, &cda, 8);
        if (!ds4_vk_begin_cb()) exit(1);
        if (!ds4_vk_dispatch(pd, pc, sizeof(pc), (out + 15u) / 16u, 1u, 1u))
            exit(1);
        if (!ds4_vk_submit_cb(true)) exit(1);
        uint64_t diff = 0;
        for (uint64_t k = 0; k < (uint64_t)out * 16u; k++)
            if (((int32_t *)cw)[k] != ((int32_t *)cd)[k]) diff++;
        double tw[7], td[7];
        for (int it = 0; it < 7; it++) {
            const double s = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            memcpy(pc + 16, &cwa, 8);
            if (!ds4_vk_dispatch(pw, pc, sizeof(pc), (out + 15u) / 16u,
                                 1u, 1u)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            tw[it] = now_ms() - s;
        }
        for (int it = 0; it < 7; it++) {
            const double s = now_ms();
            if (!ds4_vk_begin_cb()) exit(1);
            memcpy(pc + 16, &cda, 8);
            if (!ds4_vk_dispatch(pd, pc, sizeof(pc), (out + 15u) / 16u,
                                 1u, 1u)) exit(1);
            if (!ds4_vk_submit_cb(true)) exit(1);
            td[it] = now_ms() - s;
        }
        const double macs = (double)out * 16.0 * (double)in;
        const double mw = median(tw, 7), md = median(td, 7);
        printf("D3 raw int8 dot out=%u in=%u entries=16: wmma %8.3f ms "
               "(%.1f GOP/s) | dp4 %8.3f ms (%.1f GOP/s) | wmma/dp4 %.2fx "
               "| diff %llu/%llu\n",
               out, in, mw, macs / mw / 1e6, md, macs / md / 1e6, md / mw,
               (unsigned long long)diff, (unsigned long long)out * 16u);
        (void)t0;
        fflush(stdout);
        ds4_vk_span_release(a); ds4_vk_span_release(b);
        ds4_vk_span_release(cw); ds4_vk_span_release(cd);
        if (getenv("DS4_MB_D3_ONLY")) goto mb_done;
    }

    mb_q4:;
    /* Q4 (AUDIT-2026-10-10 §6, condicional): CM f16 nas projeções regulares
     * Q8 do Qwen.  Compara o toktile de produção (contrato F32 direto) com o
     * CM f16 + conversões (peso q8->f16 e x f32->f16) nos shapes do
     * front-end, medindo o erro numérico do CM (que arredonda pesos e
     * ativações) — a qualificação do Q4 depende desse contrato. */
    if (g_vk.has_coopmat) {
        const struct { uint32_t in, out, rr, tr; const char *name; } q4shapes[] = {
            { 2560u, 4096u, 3u, 16u, "QKV Q/K 2560->4096" },
            { 2560u, 3072u, 3u, 16u, "V/z 2560->3072" },
            { 2560u, 6144u, 3u, 16u, "QSA Q 2560->6144" },
            { 3072u, 2560u, 5u, 12u, "out compact 3072->2560" },
        };
        const uint32_t q4m = getenv("DS4_MB_Q4_TOK")
            ? (uint32_t)atoi(getenv("DS4_MB_Q4_TOK")) : 64u;
        VkPipeline pcm = ds4_vk_pipeline_get(vk_matvec_q8_0_coopmat_spv,
                                             vk_matvec_q8_0_coopmat_spv_len,
                                             NULL);
        VkPipeline pconvw = ds4_vk_pipeline_get(vk_q8_0_to_f16_spv,
                                                vk_q8_0_to_f16_spv_len,
                                                NULL);
        VkPipeline pconvx = ds4_vk_pipeline_get(vk_qwen_f32_to_f16_spv,
                                                vk_qwen_f32_to_f16_spv_len,
                                                NULL);
        if (!pcm || !pconvw || !pconvx) {
            fprintf(stderr, "Q4 pipeline failed\n");
            return 1;
        }
        printf("Q4 CM f16 vs toktile Q8 nas projecoes Qwen (M=%u)\n", q4m);
        fflush(stdout);
        for (size_t s = 0; s < sizeof(q4shapes) / sizeof(q4shapes[0]); s++) {
            const uint32_t in = q4shapes[s].in, out = q4shapes[s].out;
            const uint32_t rr = q4shapes[s].rr, tr = q4shapes[s].tr;
            const uint64_t nb = (uint64_t)out * in / 32u;
            const uint64_t wb = nb * 34u;
            const uint64_t w16b = (uint64_t)out * in * 2u;
            const uint64_t x32b = (uint64_t)q4m * in * 4u;
            const uint64_t x16b = (uint64_t)q4m * in * 2u;
            const uint64_t ob = (uint64_t)q4m * out * 4u;
            void *wq = NULL, *w16 = NULL, *x32 = NULL, *x16 = NULL;
            void *ocm = NULL, *osimd = NULL;
            if (!ds4_vk_span_alloc(&wq, wb, false)) return 1;
            if (!ds4_vk_span_alloc(&w16, w16b, false)) return 1;
            if (!ds4_vk_span_alloc(&x32, x32b, false)) return 1;
            if (!ds4_vk_span_alloc(&x16, x16b, false)) return 1;
            if (!ds4_vk_span_alloc(&ocm, ob, false)) return 1;
            if (!ds4_vk_span_alloc(&osimd, ob, false)) return 1;
            mb_fill_q8_0_rand(wq, nb, (uint32_t)s + 0x60u);
            mb_fill_rand_f32(x32, x32b / 4u, 1.0f, (uint32_t)s + 0x71u);
            memset(ocm, 0, ob); memset(osimd, 0, ob);
            const uint64_t wqa = ds4_vk_addr_of(wq);
            const uint64_t w16a = ds4_vk_addr_of(w16);
            const uint64_t x32a = ds4_vk_addr_of(x32);
            const uint64_t x16a = ds4_vk_addr_of(x16);
            const uint64_t oca = ds4_vk_addr_of(ocm);
            const uint64_t osa = ds4_vk_addr_of(osimd);
            uint32_t spec[2] = { tr, rr };
            VkSpecializationMapEntry me[2] = {
                { .constantID = 0u, .offset = 0u, .size = sizeof(uint32_t) },
                { .constantID = 1u, .offset = sizeof(uint32_t),
                  .size = sizeof(uint32_t) },
            };
            VkSpecializationInfo si = { .mapEntryCount = 2u,
                                        .pMapEntries = me,
                                        .dataSize = sizeof(spec),
                                        .pData = spec };
            VkPipeline psimd = ds4_vk_pipeline_get_named(
                vk_matvec_q8_0_toktile_spv, vk_matvec_q8_0_toktile_spv_len,
                &si, "mb_q4_simd");
            if (!psimd) return 1;
            double ts[7], tc[7], tw[7], tx[7];
            for (int it = 0; it < 7; it++) {
                const double t0 = now_ms();
                if (!ds4_vk_begin_cb()) exit(1);
                uint8_t sp[56];
                memset(sp, 0, sizeof(sp));
                memcpy(sp + 0, &wqa, 8); memcpy(sp + 8, &wqa, 8);
                memcpy(sp + 16, &x32a, 8); memcpy(sp + 24, &osa, 8);
                uint32_t v[6] = { in, out, q4m, 0u, 0u, 0u };
                memcpy(sp + 32, v, 24);
                if (!ds4_vk_dispatch(psimd, sp, sizeof(sp),
                                     (out + rr - 1u) / rr,
                                     (q4m + tr - 1u) / tr, 1u)) exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                ts[it] = now_ms() - t0;
            }
            for (int it = 0; it < 7; it++) {
                const double t0 = now_ms();
                if (!ds4_vk_begin_cb()) exit(1);
                uint8_t cv[24];
                memset(cv, 0, sizeof(cv));
                memcpy(cv + 0, &wqa, 8); memcpy(cv + 8, &w16a, 8);
                uint32_t nbb = (uint32_t)nb, z = 0u;
                memcpy(cv + 16, &nbb, 4); memcpy(cv + 20, &z, 4);
                if (!ds4_vk_dispatch(pconvw, cv, sizeof(cv),
                                     ((uint32_t)nb + 255u) / 256u, 1u, 1u))
                    exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                tw[it] = now_ms() - t0;
            }
            for (int it = 0; it < 7; it++) {
                const double t0 = now_ms();
                if (!ds4_vk_begin_cb()) exit(1);
                uint8_t cv[48];
                memset(cv, 0, sizeof(cv));
                memcpy(cv + 0, &x32a, 8); memcpy(cv + 8, &x16a, 8);
                uint32_t v[8] = { in, 1u, q4m, q4m, 0u, 0u, 0u, 0u };
                memcpy(cv + 16, v, 32);
                if (!ds4_vk_dispatch(pconvx, cv, sizeof(cv),
                                     (in / 2u + 255u) / 256u, q4m, 1u))
                    exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                tx[it] = now_ms() - t0;
            }
            for (int it = 0; it < 7; it++) {
                const double t0 = now_ms();
                if (!ds4_vk_begin_cb()) exit(1);
                uint8_t pc[56];
                memset(pc, 0, sizeof(pc));
                memcpy(pc + 0, &w16a, 8); memcpy(pc + 8, &x16a, 8);
                memcpy(pc + 16, &oca, 8);
                uint32_t v[8] = { in, out, q4m, 0u, 0u, 0u, 0u, 0u };
                memcpy(pc + 24, v, 32);
                if (!ds4_vk_dispatch(pcm, pc, sizeof(pc),
                                     (out + 15u) / 16u,
                                     (q4m + 63u) / 64u, 1u)) exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                tc[it] = now_ms() - t0;
            }
            double rel = 0.0;
            for (uint64_t k = 0; k < (uint64_t)q4m * out; k++) {
                const double a = ((float *)ocm)[k];
                const double b = ((float *)osimd)[k];
                const double den = fabs(b) > 1.0 ? fabs(b) : 1.0;
                const double d = fabs(a - b) / den;
                if (d > rel) rel = d;
            }
            printf("Q4 %-18s M=%u simd %7.3f | convw %6.3f + convx %6.3f "
                   "+ cm %7.3f (tot %7.3f) | CM/simd %.2fx rel %.2e\n",
                   q4shapes[s].name, q4m, median(ts, 7), median(tw, 7),
                   median(tx, 7), median(tc, 7),
                   median(tw, 7) + median(tx, 7) + median(tc, 7),
                   (median(tw, 7) + median(tx, 7) + median(tc, 7)) /
                       median(ts, 7), rel);
            fflush(stdout);
            ds4_vk_span_release(wq); ds4_vk_span_release(w16);
            ds4_vk_span_release(x32); ds4_vk_span_release(x16);
            ds4_vk_span_release(ocm); ds4_vk_span_release(osimd);
        }
        if (getenv("DS4_MB_Q4_ONLY")) goto mb_done;
    }

    mb_f16t:;
    /* F16T (AUDIT-2026-10-10 §5 D1): F16 tiled geometry sweep on the real
     * DeepSeek prefill shapes.  Every geometry keeps the production
     * per-(row, token) accumulation order; bit-exactness vs the promoted
     * 2x32 tiled kernel is proven here by memcmp of the full output. */
    {
        const uint32_t NTOK = getenv("DS4_MB_F16T_TOK")
            ? (uint32_t)atoi(getenv("DS4_MB_F16T_TOK")) : 512u;
        const struct { uint32_t in, out; const char *name; } shapes31[] = {
            { 4096, 512,  "comp gate 4096->512" },
            { 4096, 1024, "comp kv 4096->1024" },
            { 1024, 8192, "idx q_b 1024->8192" },
            { 4096, 256,  "router 4096->256" },
            { 16384, 24,  "HC 16384->24 ctrl" },
            { 660, 129,   "odd/tail 660->129" },
        };
        const struct { uint32_t rr, tr; } geoms31[] = {
            { 2, 32 }, { 2, 16 }, { 2, 8 }, { 3, 16 }, { 3, 8 },
            { 4, 8 }, { 4, 16 }, { 3, 32 }, { 4, 32 },
        };
        const int N31 = 7;
        VkPipeline refp = ds4_vk_pipeline_get(vk_matvec_f16_tiled_spv,
                                              vk_matvec_f16_tiled_spv_len,
                                              NULL);
        if (!refp) { fprintf(stderr, "M31 ref pipeline failed\n"); return 1; }
        for (size_t s = 0; s < sizeof(shapes31) / sizeof(shapes31[0]); s++) {
            const uint32_t in = shapes31[s].in, out = shapes31[s].out;
            const uint64_t wb = (uint64_t)out * in * 2u;
            const uint64_t xb = (uint64_t)NTOK * in * 4u;
            const uint64_t db = (uint64_t)NTOK * out * 4u;
            void *w = NULL, *x = NULL, *dst = NULL, *ref = NULL;
            if (!ds4_vk_span_alloc(&w, wb, false)) return 1;
            if (!ds4_vk_span_alloc(&x, xb, false)) return 1;
            if (!ds4_vk_span_alloc(&dst, db, false)) return 1;
            if (!ds4_vk_span_alloc(&ref, db, false)) return 1;
            mb_fill_rand_f16(w, (uint64_t)out * in, 1.0f, (uint32_t)s + 7u);
            mb_fill_rand_f32(x, (uint64_t)NTOK * in, 1.0f, (uint32_t)s + 99u);
            memset(dst, 0, db); memset(ref, 0, db);
            const uint64_t wa = ds4_vk_addr_of(w);
            const uint64_t xa = ds4_vk_addr_of(x);
            const uint64_t ra = ds4_vk_addr_of(ref);
            const uint64_t da = ds4_vk_addr_of(dst);
            struct { uint64_t w64, w16, x, dst;
                     uint32_t in_dim, out_dim, n_tok, pad; } args = {
                .w64 = wa, .w16 = wa, .x = xa, .in_dim = in,
                .out_dim = out, .n_tok = NTOK, .pad = 0u };
            args.dst = ra;
            double tref;
            {
                double tv[32];
                for (int it = 0; it < N31; it++) {
                    double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    if (!ds4_vk_dispatch(refp, &args, sizeof(args),
                                         (out + 1u) / 2u, (NTOK + 31u) / 32u,
                                         1)) exit(1);
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    tv[it] = now_ms() - t0;
                }
                tref = median(tv, N31);
            }
            printf("F16T %-22s M=%u ref2x32 %7.3f ms :", shapes31[s].name,
                   NTOK, tref);
            args.dst = da;
            double best = 1e30; uint32_t brr = 0, btr = 0;
            uint64_t bdiff = ~0ull;
            for (size_t g = 0; g < sizeof(geoms31) / sizeof(geoms31[0]); g++) {
                const uint32_t rr = geoms31[g].rr, tr = geoms31[g].tr;
                if ((uint64_t)rr * tr > 160ull) continue; /* VGPR sanity */
                uint32_t data[2] = { tr, rr };
                VkSpecializationMapEntry me[2] = {
                    { .constantID = 0, .offset = 0, .size = 4 },
                    { .constantID = 1, .offset = 4, .size = 4 },
                };
                VkSpecializationInfo spec = { .mapEntryCount = 2,
                                              .pMapEntries = me,
                                              .dataSize = sizeof(data),
                                              .pData = data };
                VkPipeline p = ds4_vk_pipeline_get(
                    vk_matvec_f16_tiled_rr_spv,
                    vk_matvec_f16_tiled_rr_spv_len, &spec);
                if (!p) return 1;
                const uint32_t gx = (out + rr - 1u) / rr;
                const uint32_t gy = (NTOK + tr - 1u) / tr;
                memset(dst, 0, db);
                if (!ds4_vk_begin_cb()) exit(1);
                if (!ds4_vk_dispatch(p, &args, sizeof(args), gx, gy, 1))
                    exit(1);
                if (!ds4_vk_submit_cb(true)) exit(1);
                uint64_t diff = 0;
                const uint8_t *a = ref, *b = dst;
                for (uint64_t k = 0; k < db; k++)
                    if (a[k] != b[k]) diff++;
                double tv[32];
                for (int it = 0; it < N31; it++) {
                    double t0 = now_ms();
                    if (!ds4_vk_begin_cb()) exit(1);
                    if (!ds4_vk_dispatch(p, &args, sizeof(args), gx, gy, 1))
                        exit(1);
                    if (!ds4_vk_submit_cb(true)) exit(1);
                    tv[it] = now_ms() - t0;
                }
                const double m = median(tv, N31);
                printf(" [%ux%u=%.2f%s]", rr, tr, m, diff ? "/DIFF" : "");
                if (diff == 0 && m < best) {
                    best = m; brr = rr; btr = tr; bdiff = diff;
                }
            }
            printf("  BEST %ux%u=%.2f ms diff=%llu\n", brr, btr, best,
                   (unsigned long long)bdiff);
            fflush(stdout);
            ds4_vk_span_release(w); ds4_vk_span_release(x);
            ds4_vk_span_release(dst); ds4_vk_span_release(ref);
        }
        if (getenv("DS4_MB_F16T_ONLY")) goto mb_done;
    }

    mb_done:;
    if (getenv("DS4_VK_DUMP_REGS")) ds4_vk_pipeline_dump_regs();
    ds4_vk_spans_release();
    ds4_vk_shutdown();
    printf("ds4: vk microbench done\n");
    return bench_rc;
}
