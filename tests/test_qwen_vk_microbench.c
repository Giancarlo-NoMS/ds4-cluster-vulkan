/* tests/test_qwen_vk_microbench.c — Qwen3.8-Flash-Next Vulkan microbenchmarks.
 *
 * Purpose: same philosophy as tests/test_vk_microbench.c (P11 rules,
 * fixed iterations, wait after every submit, in-tree, real geometry)
 * but with Qwen shapes (2560 hidden, 10240 HC, 512 experts top-10,
 * IQ2_XS/IQ3_XXS/IQ4_NL, Q5_K/Q4_K/Q6_K/BF16, GDN, QSA) so the roofline
 * and barrier numbers are relevant for the 8700G bottleneck hunt.
 *
 * It does NOT need a model file: weights are synthetic device spans
 * filled with 0x01 (valid quant bits, finite dequant) — timing is the
 * same regardless of payload because kernels are data-independent.
 *
 * Build: `make tests/test_qwen_vk_microbench` (vulkan-shaders must be built)
 * Run:   `./tests/test_qwen_vk_microbench` (needs 780M/760M, 96 GB)
 * Env:   DS4_QWEN_MICROBENCH_SWEEP=1 adds full-output N=1..128 p50/p95
 *        measurements; DS4_QWEN_VULKAN_OUTPUT_TILED=1 selects the rejected
 *        token-tiled A/B for N>=8.
 *        DS4_QWEN_Q4_LOGITS_PACKED_ACT_BENCH_ONLY runs the exact output-head
 *        Q4_K/Q8_K rows4 baseline vs packed-activation A/B only.
 *        DS4_QWEN_SHARED_Q5_SPLIT_WEIGHTS_BENCH_ONLY runs the exact shared
 *        expert Q5_K gate/up+SwiGLU shape against the split-weight A/B.
 *        DS4_QWEN_IQ4_KVALUES_LUT_BENCH_ONLY runs the exact selected IQ4
 *        PACKED path against the compact-constant kvalues probe.
 *        DS4_QWEN_IQ4_PACKED_ACT_BENCH_ONLY runs the exact selected IQ4
 *        PACKED path against packed Q8_0 activation LDS.
 *        DS4_QWEN_IQ4_KSPLIT_BENCH_ONLY runs the exact selected IQ4 PACKED
 *        path against the Wave32 full-wave K-split/rows4 architecture.
 *        DS4_QWEN_Q5_Q8K_PACKED_WEIGHT_WORDS_BENCH_ONLY runs the exact GDN
 *        Q5_K x Q8_K rows4 packed-activation baseline against packed q5w.
 *        DS4_QWEN_Q5_Q8K_TOKTILE_BENCH_ONLY runs the production token-major
 *        Q5_K x Q8_K rows4 kernel against the token-tiled weight-decode-reuse
 *        GEMM island at K=2560, N=10240, M=16..256.
 *        DS4_QWEN_Q6_Q8K_PACKED_WEIGHT_WORDS_BENCH_ONLY runs the exact GDN
 *        Q6_K x Q8_K rows4 packed-activation baseline against packed q6w.
 *        DS4_QWEN_HC_Q8_ROWS2_BENCH_ONLY runs the exact HC Q8_0 decode
 *        10240->320 and 320->10240 rows1/rows2 A/B.
 *        DS4_QWEN_QSA_GQA2_BENCH_ONLY runs the exact 24Q/2KV/256 BF16
 *        selected-attention rows1 versus two-query-head GQA2 A/B.
 *        DS4_QWEN_QSA_ONLINE_GQA2_BENCH_ONLY runs production exact online
 *        attention versus the two-query-head online-GQA2 probe.
 *        DS4_QWEN_QSA_ONLINE_PATHOLOGY_ONLY runs correctness-only stable
 *        online-softmax edge cases against production selected attention.
 *        DS4_QWEN_QSA_ONLINE_GQA2_PATHOLOGY_ONLY repeats those edge cases
 *        with online production as baseline and online-GQA2 as experiment.
 *        DS4_QWEN_IQ2_GROUPED_ME_BENCH_ONLY profiles the production grouped
 *        IQ2_XS gate/up shader at exact K=2560,N=640 and representative M_e.
 *        DS4_QWEN_IQ4_DECODE_FREE_BENCH_ONLY measures the decode-free
 *        diagnostic ceiling for the exact grouped IQ4_NL down shape.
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
#include "ds4_gpu.h"

#include "vulkan/shaders/spv/vk_matvec_q8_0_f32_selected.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_pair_q8_0_f32_t4.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_pair_q8_0_f32_t4_hoist.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_down_q8_0_f32_t4.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_down_q8_0_f32_t4_hoist.spv.h"
#include "vulkan/shaders/spv/vk_mb_stream.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_tiled.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_toktile.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_q8a.spv.h"
#include "vulkan/shaders/spv/vk_gdn_conv_decode.spv.h"
#include "vulkan/shaders/spv/vk_gdn_conv_decode_wide.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_f32_rows2.spv.h"
#include "vulkan/shaders/spv/vk_matvec_f32_rows4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_f32_toktile.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_pingpong.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_b.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe3.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_packed.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows2_packed.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows1_packed.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_ksplit_rows4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_packed_act.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_packed_kvalues_lut.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q5_k_q8_k_dp4_rows4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q5_k_tiled.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q5_k_tiled_r4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q6_k_tiled.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q6_k_tiled_r4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q5_k_q8_k_dp4_rows4_bcast.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q5_k_q8_k_dp4_rows4_packed_act.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q5_k_q8_k_dp4_rows4_toktile.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q4_k_q8_k_dp4_rows4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q4_k_q8_k_dp4_rows4_packed_act.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4_packed_act.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4_q6w_direct.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4_q6w_direct2.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows1_packed_act.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows2_packed_act.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows8_packed_act.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows16_packed_act.spv.h"
#include "vulkan/shaders/spv/vk_qwen_iq2_subgroup_wmma_m1.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows8_packed.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows16_packed.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_grouped_iq2_xs.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_grouped_iq2_xs_predecoded.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_grouped_iq2_xs_decode_reuse.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_grouped_iq4_nl.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_grouped_iq4_nl_predecoded.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_grouped_iq4_nl_nopartials.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_grouped_iq4_nl_minstore.spv.h"
#include "vulkan/shaders/spv/vk_qwen_int8_wmma_iq4_predecoded.spv.h"
#include "vulkan/shaders/spv/vk_qwen_int8_wmma_iq4_transient.spv.h"
#include "vulkan/shaders/spv/vk_qwen_int8_wmma_iq4_transient_rowlist.spv.h"
#include "vulkan/shaders/spv/vk_shared_gate_up_q5_k_swiglu.spv.h"
#include "vulkan/shaders/spv/vk_shared_gate_up_q5_k_swiglu_split_weights.spv.h"
#include "vulkan/shaders/spv/vk_shared_gate_up_q5_k_swiglu_batch.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_f32_selected_rows4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_f32_selected_native_rows4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_f32_selected_native_rows4_q8.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_native_bitexact.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_f32_wave32_k1.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_f32_wave32_k2.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_f32_wave32_k4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_f32_wave32_k4_r2.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_wave64_rows4.spv.h"

/* Use the exact 512-entry table consumed by the Vulkan IQ2 shaders for the
 * benchmark-only host decode.  iq2xs_tables.inc also remains the GLSL source;
 * DS4_IQ2_TABLES_C changes only its array delimiters for C. */
#define DS4_IQ2_TABLES_C
#include "vulkan/shaders/iq2xs_tables.inc"
#undef DS4_IQ2_TABLES_C

#define N_ITER 51
#define N_WARMUP 5

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

/* Diagnostic-only exact-size fixture loader.  It lets the IQ4 complete-path
 * witness use a contiguous expert slice extracted from a real GGUF without
 * changing any production tensor ownership or selector. */
static int load_exact_binary_file(const char *path, void *dst, size_t bytes) {
    if (!path || !dst || bytes == 0) return 0;
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;
    const size_t got = fread(dst, 1, bytes, fp);
    const int extra = fgetc(fp);
    fclose(fp);
    return got == bytes && extra == EOF;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double g_last_p95_ms;
static double median(double *v, int n) {
    qsort(v, n, sizeof(double), cmp_double);
    g_last_p95_ms = v[(size_t)((n - 1) * 95 / 100)];
    return v[n/2];
}

typedef struct {
    double p50;
    double p95;
    double min;
} sample_summary;

static sample_summary summarize_samples(double *v, int n) {
    qsort(v, n, sizeof(double), cmp_double);
    sample_summary s = {
        .p50 = v[n / 2],
        .p95 = v[(size_t)((n - 1) * 95 / 100)],
        .min = v[0],
    };
    return s;
}

/* The direct Wave64 gate deliberately owns its timestamp pool.  The normal
 * DS4 timestamp histogram reports means, while this gate needs p50/p95/min
 * for both paths.  Timestamps bracket the same ds4_vk_dispatch call used by
 * the control wrapper, so the comparison includes identical command-buffer
 * barrier overhead. */
typedef struct {
    VkQueryPool pool;
    uint32_t pairs;
    float period_ns;
} iq4_timestamp_pool;

static int iq4_timestamp_pool_init(iq4_timestamp_pool *tp, uint32_t pairs) {
    if (!tp || pairs == 0) return 0;
    memset(tp, 0, sizeof(*tp));
    VkQueryPoolCreateInfo qci = {0};
    qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qci.queryCount = pairs * 2u;
    if (vkCreateQueryPool(g_vk.device, &qci, NULL, &tp->pool) != VK_SUCCESS)
        return 0;
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(g_vk.phys, &props);
    tp->pairs = pairs;
    tp->period_ns = props.limits.timestampPeriod;
    return 1;
}

static void iq4_timestamp_pool_destroy(iq4_timestamp_pool *tp) {
    if (tp && tp->pool) {
        vkDestroyQueryPool(g_vk.device, tp->pool, NULL);
        tp->pool = VK_NULL_HANDLE;
    }
}

static int iq4_timestamp_read(const iq4_timestamp_pool *tp, uint32_t pair,
                              double *gpu_ms) {
    if (!tp || !tp->pool || pair >= tp->pairs || !gpu_ms) return 0;
    uint64_t q[2] = {0, 0};
    VkResult res = vkGetQueryPoolResults(
        g_vk.device, tp->pool, pair * 2u, 2u, sizeof(q), q,
        sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
    if (res != VK_SUCCESS || q[1] < q[0]) return 0;
    *gpu_ms = (double)(q[1] - q[0]) * (double)tp->period_ns / 1e6;
    return 1;
}

static int iq4_timestamp_read_queries(const iq4_timestamp_pool *tp,
                                      uint32_t first, uint32_t last,
                                      double *gpu_ms) {
    if (!tp || !tp->pool || first >= tp->pairs * 2u ||
        last >= tp->pairs * 2u || last < first || !gpu_ms) return 0;
    uint64_t q[2] = {0, 0};
    VkResult res = vkGetQueryPoolResults(
        g_vk.device, tp->pool, first, 1u, sizeof(uint64_t), &q[0],
        sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
    if (res != VK_SUCCESS) return 0;
    res = vkGetQueryPoolResults(
        g_vk.device, tp->pool, last, 1u, sizeof(uint64_t), &q[1],
        sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
    if (res != VK_SUCCESS || q[1] < q[0]) return 0;
    *gpu_ms = (double)(q[1] - q[0]) * (double)tp->period_ns / 1e6;
    return 1;
}

typedef struct {
    uint64_t w;
    uint64_t x;
    uint64_t selected;
    uint64_t dst;
    uint64_t expert_stride_blocks;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t n_slots;
    uint32_t n_tokens;
    uint32_t n_total_experts;
    uint64_t expert_bases;
    uint32_t use_expert_bases;
    uint32_t pad;
} iq4_f32_direct_pc;

_Static_assert(sizeof(iq4_f32_direct_pc) == 80,
               "IQ4 F32 direct push constants must remain 80 bytes");

static int iq4_f32_direct_dispatch(
        void *model, uint64_t model_size, uint64_t expert_stride,
        uint32_t n_experts, uint32_t n_slots, uint32_t in_dim,
        uint32_t out_dim, ds4_gpu_tensor *selected, ds4_gpu_tensor *x,
        ds4_gpu_tensor *out, uint32_t n_tokens) {
    (void)model_size;
    VkPipeline pipeline = ds4_vk_pipeline_get_native_subgroup(
        vk_matvec_iq4_nl_f32_selected_rows4_spv,
        vk_matvec_iq4_nl_f32_selected_rows4_spv_len, NULL,
        "iq4_f32_wave64_direct");
    if (!pipeline) return 0;
    iq4_f32_direct_pc pc = {
        .w = ds4_vk_addr_of(model),
        .x = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
        .selected = ds4_vk_addr_of(ds4_gpu_tensor_contents(selected)),
        .dst = ds4_vk_addr_of(ds4_gpu_tensor_contents(out)),
        .expert_stride_blocks = expert_stride / 18u,
        .in_dim = in_dim,
        .out_dim = out_dim,
        .n_slots = n_slots,
        .n_tokens = n_tokens,
        .n_total_experts = n_experts,
        .expert_bases = 0,
        .use_expert_bases = 0,
        .pad = 0,
    };
    if (!pc.w || !pc.x || !pc.selected || !pc.dst) return 0;
    return ds4_vk_dispatch(pipeline, &pc, sizeof(pc),
                           (out_dim + 3u) / 4u, n_tokens * n_slots, 1);
}

/* Direct-dispatch entry for the quarantined Wave32 probes.  The push-constant
 * ABI intentionally matches the existing IQ4 selected-row family, but this
 * test path never enters the production selector or the F32 wrapper. */
static int iq4_wave32_direct_dispatch(
        VkPipeline pipeline, void *model, uint64_t expert_stride,
        uint32_t n_experts, uint32_t n_slots, uint32_t in_dim,
        uint32_t out_dim, uint32_t rows_per_wg, ds4_gpu_tensor *selected,
        ds4_gpu_tensor *x, ds4_gpu_tensor *out, uint32_t n_tokens) {
    if (!pipeline || rows_per_wg == 0u) return 0;
    iq4_f32_direct_pc pc = {
        .w = ds4_vk_addr_of(model),
        .x = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
        .selected = ds4_vk_addr_of(ds4_gpu_tensor_contents(selected)),
        .dst = ds4_vk_addr_of(ds4_gpu_tensor_contents(out)),
        .expert_stride_blocks = expert_stride / 18u,
        .in_dim = in_dim,
        .out_dim = out_dim,
        .n_slots = n_slots,
        .n_tokens = n_tokens,
        .n_total_experts = n_experts,
        .expert_bases = 0,
        .use_expert_bases = 0,
        .pad = 0,
    };
    if (!pc.w || !pc.x || !pc.selected || !pc.dst) return 0;
    const uint32_t gx = (out_dim + rows_per_wg - 1u) / rows_per_wg;
    return ds4_vk_dispatch(pipeline, &pc, sizeof(pc),
                           gx, n_tokens * n_slots, 1);
}

/* stream bench: same as test_vk_microbench M5 but factored here for roofline */
static double stream_bench(VkPipeline pipe, uint64_t in_a, uint64_t out_a,
                           uint64_t sums_a, uint32_t n_uvec4, uint32_t grid,
                           uint32_t mode, double *gbps, int n_iter) {
    uint8_t push[32];
    memcpy(push + 0, &in_a, 8);
    memcpy(push + 8, &out_a, 8);
    memcpy(push + 16, &sums_a, 8);
    memcpy(push + 24, &n_uvec4, 4);
    memcpy(push + 28, &mode, 4);
    double times[64];
    for (int it = 0; it < n_iter; it++) {
        double t0 = now_ms();
        if (!ds4_gpu_begin_commands()) { fprintf(stderr, "begin failed\n"); exit(1); }
        extern int ds4_vk_dispatch(VkPipeline, const void*, uint32_t, uint32_t, uint32_t, uint32_t);
        if (!ds4_vk_dispatch(pipe, push, 32, grid, 1, 1)) { fprintf(stderr, "stream dispatch failed\n"); exit(1); }
        if (!ds4_gpu_end_commands()) { fprintf(stderr, "submit failed\n"); exit(1); }
        times[it] = now_ms() - t0;
    }
    double ms = median(times, n_iter);
    double bytes = (double)n_uvec4 * 16.0 * (mode == 0 ? 1.0 : 2.0);
    *gbps = bytes / (ms / 1000.0) / 1e9;
    return ms;
}

/* Generic Qwen matvec bencher using ds4_gpu wrapper families.
 * Allocates weight span (synthetic) + x/out tensors, fills with 0x11,
 * then times ds4_gpu_begin + wrapper + ds4_gpu_end per iteration.
 * Returns median ms and reports GB/s as weight bytes per iteration
 * (activation re-reads are not counted in this simple roofline; see docs).
 */
static double bench_q5k(uint32_t in_dim, uint32_t out_dim, uint32_t n_tok, double *gbps_out) {
    if ((in_dim & 255u) || in_dim==0 || out_dim==0 || n_tok==0) { fprintf(stderr,"bad dims q5k\n"); exit(1); }
    uint64_t blocks_per_row = in_dim / 256u;
    uint64_t row_bytes = blocks_per_row * 176u;
    uint64_t weight_bytes = (uint64_t)out_dim * row_bytes;
    uint64_t x_bytes = (uint64_t)n_tok * in_dim * 4u;
    uint64_t out_bytes = (uint64_t)n_tok * out_dim * 4u;

    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(weight_bytes);
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(x_bytes);
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(out_bytes);
    if (!wt || !x || !out) { fprintf(stderr,"alloc q5k failed\n"); exit(1); }
    memset(ds4_gpu_tensor_contents(wt), 0x11, weight_bytes);
    memset(ds4_gpu_tensor_contents(x), 0x00, x_bytes);
    // ensure host writes visible before first dispatch
    double times[64];
    for (int it = 0; it < N_ITER + N_WARMUP; it++) {
        double t0 = now_ms();
        if (!ds4_gpu_begin_commands()) exit(1);
        int rc = ds4_gpu_matmul_q5_k_tensor(out, ds4_gpu_tensor_contents(wt), weight_bytes, 0, in_dim, out_dim, x, n_tok);
        if (!rc) { fprintf(stderr,"q5k dispatch failed in_dim=%u out=%u n_tok=%u\n", in_dim, out_dim, n_tok); exit(1); }
        if (!ds4_gpu_end_commands()) exit(1);
        double dt = now_ms() - t0;
        if (it >= N_WARMUP) times[it - N_WARMUP] = dt;
    }
    double ms = median(times, N_ITER);
    if (gbps_out) *gbps_out = (double)weight_bytes / (ms/1000.0) / 1e9;
    ds4_gpu_tensor_free(wt); ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(out);
    return ms;
}

typedef struct {
    uint64_t w, x, dst;
    uint32_t in_dim, out_dim, n_tok, pad;
} q5_q8_direct_pc;

_Static_assert(sizeof(q5_q8_direct_pc) == 40,
               "Q5_K x Q8_K direct push constants must remain 40 bytes");

static int q5_q8_direct_dispatch(VkPipeline pipeline, void *model,
                                  ds4_gpu_tensor *x, ds4_gpu_tensor *out,
                                  uint32_t in_dim, uint32_t out_dim,
                                  uint32_t n_tok) {
    if (!pipeline || !model || !x || !out) return 0;
    q5_q8_direct_pc pc = {
        .w = ds4_vk_addr_of(model),
        .x = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
        .dst = ds4_vk_addr_of(ds4_gpu_tensor_contents(out)),
        .in_dim = in_dim,
        .out_dim = out_dim,
        .n_tok = n_tok,
        .pad = 0,
    };
    if (!pc.w || !pc.x || !pc.dst) return 0;
    return ds4_vk_dispatch(pipeline, &pc, sizeof(pc),
                           (out_dim + 3u) / 4u, n_tok, 1);
}

typedef struct {
    uint64_t wg, wu, x, dst_gate, dst_up, dst_mid;
    uint32_t in_dim, out_dim, n_tok;
    float clamp;
    uint32_t store_gate_up, pad;
} shared_q5_swiglu_direct_pc;

_Static_assert(sizeof(shared_q5_swiglu_direct_pc) == 72,
               "shared Q5 gate/up push constants must remain 72 bytes");

static int shared_q5_swiglu_direct_dispatch(
        VkPipeline pipeline, void *model, uint64_t up_offset,
        ds4_gpu_tensor *x, ds4_gpu_tensor *gate, ds4_gpu_tensor *up,
        ds4_gpu_tensor *mid, uint32_t in_dim, uint32_t out_dim,
        uint32_t n_tok) {
    if (!pipeline || !model || !x || !gate || !up || !mid) return 0;
    shared_q5_swiglu_direct_pc pc = {
        .wg = ds4_vk_addr_of(model),
        .wu = ds4_vk_addr_of((const uint8_t *)model + up_offset),
        .x = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
        .dst_gate = ds4_vk_addr_of(ds4_gpu_tensor_contents(gate)),
        .dst_up = ds4_vk_addr_of(ds4_gpu_tensor_contents(up)),
        .dst_mid = ds4_vk_addr_of(ds4_gpu_tensor_contents(mid)),
        .in_dim = in_dim,
        .out_dim = out_dim,
        .n_tok = n_tok,
        .clamp = 0.0f,
        .store_gate_up = 1u,
        .pad = 0u,
    };
    if (!pc.wg || !pc.wu || !pc.x || !pc.dst_gate || !pc.dst_up ||
        !pc.dst_mid)
        return 0;
    return ds4_vk_dispatch(pipeline, &pc, sizeof(pc), out_dim, n_tok, 1);
}

static int shared_q5_swiglu_batch_reuse_dispatch(
        VkPipeline pipeline, void *model, uint64_t up_offset,
        ds4_gpu_tensor *x, ds4_gpu_tensor *gate, ds4_gpu_tensor *up,
        ds4_gpu_tensor *mid, uint32_t in_dim, uint32_t out_dim,
        uint32_t n_tok) {
    if (!pipeline || !model || !x || !gate || !up || !mid ||
        (n_tok & 3u) != 0u) return 0;
    shared_q5_swiglu_direct_pc pc = {
        .wg = ds4_vk_addr_of(model),
        .wu = ds4_vk_addr_of((const uint8_t *)model + up_offset),
        .x = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
        .dst_gate = ds4_vk_addr_of(ds4_gpu_tensor_contents(gate)),
        .dst_up = ds4_vk_addr_of(ds4_gpu_tensor_contents(up)),
        .dst_mid = ds4_vk_addr_of(ds4_gpu_tensor_contents(mid)),
        .in_dim = in_dim,
        .out_dim = out_dim,
        .n_tok = n_tok,
        .clamp = 0.0f,
        .store_gate_up = 1u,
        .pad = 0u,
    };
    if (!pc.wg || !pc.wu || !pc.x || !pc.dst_gate || !pc.dst_up ||
        !pc.dst_mid) return 0;
    return ds4_vk_dispatch(pipeline, &pc, sizeof(pc), out_dim, n_tok / 4u, 1);
}

/* Build a deterministic, non-degenerate Q5 fixture and its scalar reference
 * for the fused shared-expert path.  The memory layout is the production
 * layout: all gate rows followed by all up rows, ten 176-byte Q5_K blocks per
 * row.  d=1 and dmin=0 keep the reference independent of host half support;
 * scales, qh, and both nibbles of qs still vary by row/block/stream so the
 * complete Q5 unpack path is exercised. */
static void shared_q5_fill_block(uint8_t *p, uint32_t row, uint32_t block,
                                 uint32_t stream) {
    memset(p, 0, 176u);
    p[0] = 0x00;
    p[1] = 0x3c; /* f16 d=1 */
    p[2] = 0x00;
    p[3] = 0x00; /* f16 dmin=0 */
    for (uint32_t s = 0; s < 8u; s++)
        p[4u + s] = (uint8_t)(1u + (row + block + stream + s) % 5u);
    for (uint32_t s = 0; s < 4u; s++) {
        const uint8_t sc = (uint8_t)(1u + (row + 2u * block +
                                           stream + s) % 4u);
        const uint8_t mn = (uint8_t)(1u + (row + block + 2u * stream +
                                           s) % 4u);
        p[12u + s] = (uint8_t)(sc | (uint8_t)(mn << 4u));
    }
    for (uint32_t i = 0; i < 32u; i++)
        p[16u + i] = (uint8_t)(0x31u + 7u * i + 11u * row +
                                13u * block + 17u * stream);
    for (uint32_t i = 0; i < 128u; i++) {
        const uint8_t lo = (uint8_t)((i + 3u * row + 5u * block +
                                      7u * stream) & 15u);
        const uint8_t hi = (uint8_t)((3u * i + row + 2u * block +
                                      5u * stream + 1u) & 15u);
        p[48u + i] = (uint8_t)(lo | (uint8_t)(hi << 4u));
    }
}

static uint32_t shared_q5_scale(const uint8_t *p, uint32_t group) {
    if (group < 4u) return (uint32_t)(p[4u + group] & 63u);
    return (uint32_t)(p[8u + group] & 15u) |
           ((uint32_t)(p[4u + group - 4u] >> 6u) << 4u);
}

static void shared_q5_reference(const void *model, uint32_t in_dim,
                               uint32_t out_dim, const ds4_gpu_tensor *x,
                               float *ref_gate, float *ref_up,
                               float *ref_mid) {
    const uint32_t blocks = in_dim / 256u;
    const uint64_t row_bytes = (uint64_t)blocks * 176u;
    const uint64_t gate_span = (uint64_t)out_dim * row_bytes;
    const float *xf = ds4_gpu_tensor_contents((ds4_gpu_tensor *)x);
    const uint8_t *base = (const uint8_t *)model;
    for (uint32_t row = 0; row < out_dim; row++) {
        float sg = 0.0f;
        float su = 0.0f;
        for (uint32_t block = 0; block < blocks; block++) {
            const uint8_t *bg = base + (uint64_t)row * row_bytes +
                                (uint64_t)block * 176u;
            const uint8_t *bu = base + gate_span + (uint64_t)row * row_bytes +
                                (uint64_t)block * 176u;
            for (uint32_t i = 0; i < 256u; i++) {
                const uint32_t group = (i / 32u) & 7u;
                const uint32_t lane_part = (i / 8u) & 3u;
                const uint32_t within = i & 7u;
                const uint32_t ql_base = (group >> 1u) * 32u +
                                          lane_part * 8u;
                const uint32_t q_shift = (group & 1u) * 4u;
                const uint32_t qidx = ql_base + within;
                const uint32_t hidx = lane_part * 8u + within;
                const uint32_t q4g = (bg[48u + qidx] >> q_shift) & 15u;
                const uint32_t q4u = (bu[48u + qidx] >> q_shift) & 15u;
                const uint32_t q5g = q4g +
                    ((bg[16u + hidx] & (1u << group)) ? 16u : 0u);
                const uint32_t q5u = q4u +
                    ((bu[16u + hidx] & (1u << group)) ? 16u : 0u);
                const float xv = xf[block * 256u + i];
                sg += (float)shared_q5_scale(bg, group) * (float)q5g * xv;
                su += (float)shared_q5_scale(bu, group) * (float)q5u * xv;
            }
        }
        ref_gate[row] = sg;
        ref_up[row] = su;
        ref_mid[row] = sg / (1.0f + expf(-sg)) * su;
    }
}

/* Same-session A/B for the exact shared-expert production shape.  This is a
 * fused gate/up+SwiGLU dispatch, not the standalone Q5 matvec proxy: it uses
 * the 72-byte shared push ABI, two Q5 weight spans, F32 activation, grid
 * 640x1x1, and three output spans. */
static int bench_shared_gate_up_q5_split_weights(void) {
    const uint32_t in_dim = 2560u;
    const uint32_t out_dim = 640u;
    const uint32_t n_tok = 1u;
    const uint32_t blocks = in_dim / 256u;
    const uint64_t row_bytes = (uint64_t)blocks * 176u;
    const uint64_t weight_span = (uint64_t)out_dim * row_bytes;
    const uint64_t model_bytes = 2u * weight_span;
    const uint64_t x_bytes = (uint64_t)in_dim * sizeof(float);
    const uint64_t out_bytes = (uint64_t)out_dim * sizeof(float);
    const int total = N_ITER + N_WARMUP;
    void *model = NULL;
    ds4_gpu_tensor *x = NULL;
    ds4_gpu_tensor *base_gate = NULL, *base_up = NULL, *base_mid = NULL;
    ds4_gpu_tensor *split_gate = NULL, *split_up = NULL, *split_mid = NULL;
    iq4_timestamp_pool timestamps = {0};
    float *ref_gate = NULL, *ref_up = NULL, *ref_mid = NULL;
    double base_host[64] = {0}, split_host[64] = {0};
    double base_gpu[64] = {0}, split_gpu[64] = {0};
    int ok = 1;

    if (posix_memalign(&model, 4096u, (size_t)model_bytes) != 0 || !model) {
        fprintf(stderr, "shared Q5 split bench: model allocation failed\n");
        return 0;
    }
    x = ds4_gpu_tensor_alloc(x_bytes);
    base_gate = ds4_gpu_tensor_alloc(out_bytes);
    base_up = ds4_gpu_tensor_alloc(out_bytes);
    base_mid = ds4_gpu_tensor_alloc(out_bytes);
    split_gate = ds4_gpu_tensor_alloc(out_bytes);
    split_up = ds4_gpu_tensor_alloc(out_bytes);
    split_mid = ds4_gpu_tensor_alloc(out_bytes);
    ref_gate = calloc(out_dim, sizeof(*ref_gate));
    ref_up = calloc(out_dim, sizeof(*ref_up));
    ref_mid = calloc(out_dim, sizeof(*ref_mid));
    if (!x || !base_gate || !base_up || !base_mid || !split_gate ||
        !split_up || !split_mid || !ref_gate || !ref_up || !ref_mid) {
        fprintf(stderr, "shared Q5 split bench: allocation failed\n");
        ok = 0;
        goto cleanup;
    }
    for (uint32_t row = 0; row < out_dim; row++) {
        for (uint32_t block = 0; block < blocks; block++) {
            shared_q5_fill_block((uint8_t *)model +
                                 (uint64_t)row * row_bytes +
                                 (uint64_t)block * 176u,
                                 row, block, 0u);
            shared_q5_fill_block((uint8_t *)model + weight_span +
                                 (uint64_t)row * row_bytes +
                                 (uint64_t)block * 176u,
                                 row, block, 1u);
        }
    }
    float *xf = ds4_gpu_tensor_contents(x);
    for (uint32_t i = 0; i < in_dim; i++)
        xf[i] = 0.0007f * (float)((int)(i % 37u) - 18) +
                0.00011f * (float)((int)(i % 5u) - 2);
    shared_q5_reference(model, in_dim, out_dim, x,
                        ref_gate, ref_up, ref_mid);
    if (!ds4_gpu_set_model_map(model, model_bytes)) {
        fprintf(stderr, "shared Q5 split bench: model registration failed\n");
        ok = 0;
        goto cleanup;
    }
    memset(ds4_gpu_tensor_contents(base_gate), 0, (size_t)out_bytes);
    memset(ds4_gpu_tensor_contents(base_up), 0, (size_t)out_bytes);
    memset(ds4_gpu_tensor_contents(base_mid), 0, (size_t)out_bytes);
    memset(ds4_gpu_tensor_contents(split_gate), 0, (size_t)out_bytes);
    memset(ds4_gpu_tensor_contents(split_up), 0, (size_t)out_bytes);
    memset(ds4_gpu_tensor_contents(split_mid), 0, (size_t)out_bytes);
    ds4_vk_note_host_write();

    VkPipeline base = ds4_vk_pipeline_get_named(
        vk_shared_gate_up_q5_k_swiglu_spv,
        vk_shared_gate_up_q5_k_swiglu_spv_len, NULL,
        "SHARED_Q5_BASELINE_REAL_SHAPE");
    VkPipeline split = ds4_vk_pipeline_get_named(
        vk_shared_gate_up_q5_k_swiglu_split_weights_spv,
        vk_shared_gate_up_q5_k_swiglu_split_weights_spv_len, NULL,
        "SHARED_Q5_SPLIT_WEIGHTS_REAL_SHAPE");
    if (!base || !split) {
        fprintf(stderr, "shared Q5 split bench: pipeline creation failed\n");
        ok = 0;
        goto cleanup;
    }
    if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(2 * total))) {
        fprintf(stderr, "shared Q5 split bench: timestamp pool failed\n");
        ok = 0;
        goto cleanup;
    }

    for (int it = 0; it < total && ok; it++) {
        const uint32_t sample = it >= N_WARMUP
            ? (uint32_t)(it - N_WARMUP) : 0u;
        for (uint32_t variant = 0; variant < 2u; variant++) {
            const double t0 = now_ms();
            const int began = ds4_gpu_begin_commands();
            VkCommandBuffer cb = ds4_vk_target_cb();
            const uint32_t pair = variant == 0u
                ? (uint32_t)it : (uint32_t)(total + it);
            int dispatched = 0;
            if (began && cb) {
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u);
                dispatched = shared_q5_swiglu_direct_dispatch(
                    variant == 0u ? base : split, model, weight_span, x,
                    variant == 0u ? base_gate : split_gate,
                    variant == 0u ? base_up : split_up,
                    variant == 0u ? base_mid : split_mid,
                    in_dim, out_dim, n_tok);
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u + 1u);
            }
            const int ended = began ? ds4_gpu_end_commands() : 0;
            double gpu_ms = 0.0;
            if (!began || !cb || !dispatched || !ended ||
                !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                fprintf(stderr,
                        "shared Q5 split bench: dispatch failed variant=%s iter=%d\n",
                        variant == 0u ? "baseline" : "split", it);
                ok = 0;
                break;
            }
            if (it >= N_WARMUP) {
                if (variant == 0u) {
                    base_gpu[sample] = gpu_ms;
                    base_host[sample] = now_ms() - t0;
                } else {
                    split_gpu[sample] = gpu_ms;
                    split_host[sample] = now_ms() - t0;
                }
            }
        }
    }
    if (!ok) goto cleanup;

    const float *bg = ds4_gpu_tensor_contents(base_gate);
    const float *bu = ds4_gpu_tensor_contents(base_up);
    const float *bm = ds4_gpu_tensor_contents(base_mid);
    const float *sg = ds4_gpu_tensor_contents(split_gate);
    const float *su = ds4_gpu_tensor_contents(split_up);
    const float *sm = ds4_gpu_tensor_contents(split_mid);
    double base_ref = 0.0, split_ref = 0.0, pair_diff = 0.0;
    int finite = 1;
    for (uint32_t i = 0; i < out_dim; i++) {
        const float bv[3] = { bg[i], bu[i], bm[i] };
        const float sv[3] = { sg[i], su[i], sm[i] };
        const float rv[3] = { ref_gate[i], ref_up[i], ref_mid[i] };
        for (unsigned k = 0; k < 3u; k++) {
            if (!isfinite(bv[k]) || !isfinite(sv[k])) finite = 0;
            const double be = fabs((double)bv[k] - (double)rv[k]);
            const double se = fabs((double)sv[k] - (double)rv[k]);
            const double de = fabs((double)bv[k] - (double)sv[k]);
            if (be > base_ref) base_ref = be;
            if (se > split_ref) split_ref = se;
            if (de > pair_diff) pair_diff = de;
        }
    }
    const sample_summary bh = summarize_samples(base_host, N_ITER);
    const sample_summary sh = summarize_samples(split_host, N_ITER);
    const sample_summary bgpu = summarize_samples(base_gpu, N_ITER);
    const sample_summary sgpu = summarize_samples(split_gpu, N_ITER);
    printf("SHARED_Q5_SPLIT_WEIGHTS shape=%ux%u tokens=%u blocks_per_row=%u "
           "weight_span=%llu model_bytes=%llu grid=%ux%ux%u local=32x1x1 "
           "push_bytes=72 timestamp_period_ns=%.3f\n",
           in_dim, out_dim, n_tok, blocks,
           (unsigned long long)weight_span,
           (unsigned long long)model_bytes, out_dim, n_tok, 1u,
           (double)timestamps.period_ns);
    printf("SHARED_Q5_BASELINE p50_ms=%.6f p95_ms=%.6f min_ms=%.6f "
           "gpu_p50_ms=%.6f gpu_p95_ms=%.6f gpu_min_ms=%.6f "
           "max_abs_ref=%.9g\n",
           bh.p50, bh.p95, bh.min, bgpu.p50, bgpu.p95, bgpu.min,
           base_ref);
    printf("SHARED_Q5_SPLIT p50_ms=%.6f p95_ms=%.6f min_ms=%.6f "
           "gpu_p50_ms=%.6f gpu_p95_ms=%.6f gpu_min_ms=%.6f "
           "max_abs_ref=%.9g\n",
           sh.p50, sh.p95, sh.min, sgpu.p50, sgpu.p95, sgpu.min,
           split_ref);
    const int correct = finite && base_ref <= 2e-2 && split_ref <= 2e-2 &&
                        pair_diff <= 2e-2;
    printf("SHARED_Q5_SPLIT_RESULT=%s correct=%s finite=%s "
           "pair_max_abs=%.9g gpu_p50_ratio=%.6f gpu_p95_ratio=%.6f\n",
           correct && sgpu.p50 < bgpu.p50 ? "WIN" : "LOSS",
           correct ? "yes" : "no", finite ? "yes" : "no", pair_diff,
           sgpu.p50 / bgpu.p50, sgpu.p95 / bgpu.p95);
    ok = correct;

cleanup:
    if (ok && getenv("DS4_QWEN_SHARED_Q5_DUMP_REGS"))
        ds4_vk_pipeline_dump_regs();
    iq4_timestamp_pool_destroy(&timestamps);
    ds4_gpu_tensor_free(split_mid);
    ds4_gpu_tensor_free(split_up);
    ds4_gpu_tensor_free(split_gate);
    ds4_gpu_tensor_free(base_mid);
    ds4_gpu_tensor_free(base_up);
    ds4_gpu_tensor_free(base_gate);
    ds4_gpu_tensor_free(x);
    free(ref_mid);
    free(ref_up);
    free(ref_gate);
    free(model);
    return ok;
}

/* Exact dense-prefill shape probe for the one architectural question that
 * the token-row shader cannot answer: can one decoded Q5 row be reused across
 * several M=128 activation rows?  The baseline is the current promoted
 * split-weight shader; the candidate uses one producer Wave32 plus three
 * consumer Wave32 subgroups and transient LDS decoded values. */
static int bench_shared_gate_up_q5_batch_reuse(void) {
    const uint32_t in_dim = 2560u, out_dim = 640u, n_tok = 128u;
    const uint32_t blocks = in_dim / 256u;
    const uint64_t row_bytes = (uint64_t)blocks * 176u;
    const uint64_t weight_span = (uint64_t)out_dim * row_bytes;
    const uint64_t model_bytes = 2u * weight_span;
    const uint64_t x_bytes = (uint64_t)n_tok * in_dim * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_tok * out_dim * sizeof(float);
    const int total = N_ITER + N_WARMUP;
    void *model = NULL;
    ds4_gpu_tensor *x = NULL, *base_gate = NULL, *base_up = NULL;
    ds4_gpu_tensor *base_mid = NULL, *cand_gate = NULL, *cand_up = NULL;
    ds4_gpu_tensor *cand_mid = NULL;
    iq4_timestamp_pool timestamps = {0};
    double base_host[64] = {0}, cand_host[64] = {0};
    double base_gpu[64] = {0}, cand_gpu[64] = {0};
    int ok = 1;
    if (posix_memalign(&model, 4096u, (size_t)model_bytes) != 0 || !model)
        return 0;
    x = ds4_gpu_tensor_alloc(x_bytes);
    base_gate = ds4_gpu_tensor_alloc(out_bytes);
    base_up = ds4_gpu_tensor_alloc(out_bytes);
    base_mid = ds4_gpu_tensor_alloc(out_bytes);
    cand_gate = ds4_gpu_tensor_alloc(out_bytes);
    cand_up = ds4_gpu_tensor_alloc(out_bytes);
    cand_mid = ds4_gpu_tensor_alloc(out_bytes);
    if (!x || !base_gate || !base_up || !base_mid || !cand_gate ||
        !cand_up || !cand_mid) { ok = 0; goto cleanup; }
    for (uint32_t row = 0; row < out_dim; row++) {
        for (uint32_t block = 0; block < blocks; block++) {
            shared_q5_fill_block((uint8_t *)model +
                                 (uint64_t)row * row_bytes +
                                 (uint64_t)block * 176u,
                                 row, block, 0u);
            shared_q5_fill_block((uint8_t *)model + weight_span +
                                 (uint64_t)row * row_bytes +
                                 (uint64_t)block * 176u,
                                 row, block, 1u);
        }
    }
    float *xf = ds4_gpu_tensor_contents(x);
    for (uint32_t t = 0; t < n_tok; t++)
        for (uint32_t i = 0; i < in_dim; i++)
            xf[(uint64_t)t * in_dim + i] =
                0.0007f * (float)((int)((i + 3u * t) % 37u) - 18) +
                0.00011f * (float)((int)((i + t) % 5u) - 2);
    if (!ds4_gpu_set_model_map(model, model_bytes) ||
        !iq4_timestamp_pool_init(&timestamps, (uint32_t)(2 * total))) {
        ok = 0; goto cleanup;
    }
    VkPipeline base = ds4_vk_pipeline_get_named(
        vk_shared_gate_up_q5_k_swiglu_split_weights_spv,
        vk_shared_gate_up_q5_k_swiglu_split_weights_spv_len, NULL,
        "SHARED_Q5_BASELINE_BATCH128");
    VkPipeline cand = ds4_vk_pipeline_get_named(
        vk_shared_gate_up_q5_k_swiglu_batch_spv,
        vk_shared_gate_up_q5_k_swiglu_batch_spv_len, NULL,
        "SHARED_Q5_BATCH_REUSE_M128");
    if (!base || !cand) { ok = 0; goto cleanup; }
    for (int it = 0; it < total && ok; it++) {
        const uint32_t sample = it >= N_WARMUP ? (uint32_t)(it - N_WARMUP) : 0u;
        for (uint32_t variant = 0; variant < 2u; variant++) {
            const double t0 = now_ms();
            const int began = ds4_gpu_begin_commands();
            VkCommandBuffer cb = ds4_vk_target_cb();
            const uint32_t pair = variant == 0u ? (uint32_t)it :
                                                   (uint32_t)(total + it);
            int dispatched = 0;
            if (began && cb) {
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u);
                dispatched = variant == 0u
                    ? shared_q5_swiglu_direct_dispatch(
                          base, model, weight_span, x, base_gate, base_up,
                          base_mid, in_dim, out_dim, n_tok)
                    : shared_q5_swiglu_batch_reuse_dispatch(
                          cand, model, weight_span, x, cand_gate, cand_up,
                          cand_mid, in_dim, out_dim, n_tok);
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u + 1u);
            }
            const int ended = began ? ds4_gpu_end_commands() : 0;
            double gpu_ms = 0.0;
            if (!began || !cb || !dispatched || !ended ||
                !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                ok = 0; break;
            }
            if (it >= N_WARMUP) {
                if (variant == 0u) {
                    base_gpu[sample] = gpu_ms;
                    base_host[sample] = now_ms() - t0;
                } else {
                    cand_gpu[sample] = gpu_ms;
                    cand_host[sample] = now_ms() - t0;
                }
            }
        }
    }
    if (!ok) goto cleanup;
    /* The final timed submissions have already completed; mapped tensor
     * contents are coherent for the comparison below. */
    const float *bm = ds4_gpu_tensor_contents(base_mid);
    const float *cm = ds4_gpu_tensor_contents(cand_mid);
    double pair_diff = 0.0;
    uint64_t nonfinite = 0;
    for (uint64_t i = 0; i < (uint64_t)n_tok * out_dim; i++) {
        if (!isfinite(bm[i]) || !isfinite(cm[i])) nonfinite++;
        const double d = fabs((double)bm[i] - (double)cm[i]);
        if (d > pair_diff) pair_diff = d;
    }
    const sample_summary bh = summarize_samples(base_host, N_ITER);
    const sample_summary ch = summarize_samples(cand_host, N_ITER);
    const sample_summary bg = summarize_samples(base_gpu, N_ITER);
    const sample_summary cg = summarize_samples(cand_gpu, N_ITER);
    printf("SHARED_Q5_BATCH_REUSE shape=%ux%u tokens=%u blocks_per_row=%u "
           "weight_span=%llu model_bytes=%llu grid=%ux%ux%u local=32x4x1 "
           "lds_bytes=2176\n", in_dim, out_dim, n_tok, blocks,
           (unsigned long long)weight_span, (unsigned long long)model_bytes,
           out_dim, n_tok / 4u, 1u);
    printf("SHARED_Q5_BATCH_BASELINE p50_ms=%.6f gpu_p50_ms=%.6f "
           "gpu_p95_ms=%.6f\n", bh.p50, bg.p50, bg.p95);
    printf("SHARED_Q5_BATCH_CANDIDATE p50_ms=%.6f gpu_p50_ms=%.6f "
           "gpu_p95_ms=%.6f speedup=%.3fx\n", ch.p50, cg.p50, cg.p95,
           bg.p50 / cg.p50);
    printf("SHARED_Q5_BATCH_CORRECT max_abs=%.9g nonfinite=%llu\n",
           pair_diff, (unsigned long long)nonfinite);
    ok = pair_diff <= 2.0e-2 && nonfinite == 0 && cg.p50 < bg.p50;
cleanup:
    iq4_timestamp_pool_destroy(&timestamps);
    ds4_gpu_tensor_free(cand_mid); ds4_gpu_tensor_free(cand_up);
    ds4_gpu_tensor_free(cand_gate); ds4_gpu_tensor_free(base_mid);
    ds4_gpu_tensor_free(base_up); ds4_gpu_tensor_free(base_gate);
    ds4_gpu_tensor_free(x); free(model);
    return ok;
}

typedef struct {
    uint64_t w, x, dst;
    uint32_t in_dim, out_dim, n_tok, pad;
} q6_q8_direct_pc;

_Static_assert(sizeof(q6_q8_direct_pc) == 40,
               "Q6_K x Q8_K direct push constants must remain 40 bytes");

static int q6_q8_direct_dispatch(VkPipeline pipeline, void *model,
                                  ds4_gpu_tensor *x, ds4_gpu_tensor *out,
                                  uint32_t in_dim, uint32_t out_dim,
                                  uint32_t n_tok) {
    if (!pipeline || !model || !x || !out) return 0;
    q6_q8_direct_pc pc = {
        .w = ds4_vk_addr_of(model),
        .x = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
        .dst = ds4_vk_addr_of(ds4_gpu_tensor_contents(out)),
        .in_dim = in_dim,
        .out_dim = out_dim,
        .n_tok = n_tok,
        .pad = 0,
    };
    if (!pc.w || !pc.x || !pc.dst) return 0;
    return ds4_vk_dispatch(pipeline, &pc, sizeof(pc),
                           (out_dim + 3u) / 4u, n_tok, 1);
}

static int hc_q8_rows2_direct_dispatch(VkPipeline pipeline, void *model,
                                       ds4_gpu_tensor *x,
                                       ds4_gpu_tensor *out,
                                       uint32_t in_dim, uint32_t out_dim,
                                       uint32_t n_tok, int rows2);

/* The HC rows2 probe uses the production Q8_0 block ABI directly.  Keep the
 * fixture deliberately non-degenerate: signed qs, nonzero F32 activations,
 * and a finite half scale exercise the same address arithmetic as the model
 * while making accidental activation reloads or row aliases visible. */
static void hc_q8_rows2_fill_fixture(void *model, uint32_t in_dim,
                                      uint32_t out_dim, ds4_gpu_tensor *x,
                                      double *reference) {
    const uint32_t blocks = in_dim / 32u;
    const uint64_t row_bytes = (uint64_t)blocks * 34u;
    uint8_t *wb = (uint8_t *)model;
    float *xf = ds4_gpu_tensor_contents(x);

    for (uint32_t i = 0; i < in_dim; i++)
        xf[i] = 0.03125f * (float)((int)(i % 17u) - 8);

    memset(wb, 0, (size_t)out_dim * (size_t)row_bytes);
    for (uint32_t row = 0; row < out_dim; row++) {
        for (uint32_t block = 0; block < blocks; block++) {
            uint8_t *p = wb + (uint64_t)row * row_bytes +
                         (uint64_t)block * 34u;
            p[0] = 0x00u;
            p[1] = 0x3cu; /* f16 d=1 */
            for (uint32_t i = 0; i < 32u; i++) {
                const int q = (int)((row * 11u + block * 7u + i * 3u) %
                                    31u) - 15;
                p[2u + i] = (uint8_t)(int8_t)q;
            }
        }
    }

    for (uint32_t row = 0; row < out_dim; row++) {
        float sum = 0.0f;
        for (uint32_t block = 0; block < blocks; block++) {
            const uint8_t *p = wb + (uint64_t)row * row_bytes +
                               (uint64_t)block * 34u;
            for (uint32_t i = 0; i < 32u; i++)
                sum += (float)(int8_t)p[2u + i] * xf[block * 32u + i];
        }
        reference[row] = (double)sum;
    }
}

/* Same-session interleaved A/B for the two real HC decode projections.  The
 * direct baseline is the current rows1 shader; the experiment changes only
 * the workgroup row mapping and must therefore keep the exact 48-byte push
 * 48-byte ABI, scalar Q8 weight stream, and F32 activation format. */
static int bench_hc_q8_rows2(void) {
    const uint32_t in_dims[2] = { 10240u, 320u };
    const uint32_t out_dims[2] = { 320u, 10240u };
    const char *labels[2] = { "down_10240_to_320", "up_320_to_10240" };
    const uint32_t n_tok = 1u;
    const uint64_t max_x_bytes = 10240u * sizeof(float);
    const uint64_t max_out_bytes = 10240u * sizeof(float);
    const int total = N_ITER + N_WARMUP;
    ds4_gpu_tensor *x = NULL;
    ds4_gpu_tensor *out_base = NULL;
    ds4_gpu_tensor *out_rows2 = NULL;
    void *models[2] = { NULL, NULL };
    int ok = 1;

    VkPipeline base = ds4_vk_pipeline_get_named(
        vk_matvec_q8_0_spv, vk_matvec_q8_0_spv_len, NULL,
        "HC_Q8_ROWS1_REAL_SHAPE");
    VkPipeline rows2 = ds4_vk_pipeline_get_named(
        vk_matvec_q8_0_f32_rows2_spv,
        vk_matvec_q8_0_f32_rows2_spv_len, NULL,
        "HC_Q8_ROWS2_REAL_SHAPE");
    if (!base || !rows2) {
        fprintf(stderr, "HC Q8 rows2 bench: pipeline creation failed\n");
        return 0;
    }

    x = ds4_gpu_tensor_alloc(max_x_bytes);
    out_base = ds4_gpu_tensor_alloc(max_out_bytes);
    out_rows2 = ds4_gpu_tensor_alloc(max_out_bytes);
    if (!x || !out_base || !out_rows2) {
        fprintf(stderr, "HC Q8 rows2 bench: tensor allocation failed\n");
        ok = 0;
        goto cleanup;
    }

    for (unsigned shape = 0; shape < 2u && ok; shape++) {
        const uint32_t in_dim = in_dims[shape];
        const uint32_t out_dim = out_dims[shape];
        const uint32_t blocks = in_dim / 32u;
        const uint64_t weight_bytes = (uint64_t)out_dim * blocks * 34u;
        const uint32_t base_grid = out_dim;
        const uint32_t rows2_grid = (out_dim + 1u) / 2u;
        void *model = NULL;
        double *reference = calloc(out_dim, sizeof(*reference));
        double base_host[64] = {0}, rows2_host[64] = {0};
        double base_gpu[64] = {0}, rows2_gpu[64] = {0};
        iq4_timestamp_pool timestamps = {0};

        if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 ||
            !model || !reference) {
            fprintf(stderr, "HC Q8 rows2 bench: allocation failed for %s\n",
                    labels[shape]);
            free(model);
            free(reference);
            ok = 0;
            break;
        }
        hc_q8_rows2_fill_fixture(model, in_dim, out_dim, x, reference);
        if (!ds4_gpu_set_model_map(model, weight_bytes)) {
            fprintf(stderr, "HC Q8 rows2 bench: model registration failed for %s\n",
                    labels[shape]);
            free(model);
            free(reference);
            ok = 0;
            break;
        }
        /* Keep both source addresses alive.  The Vulkan model arena is
         * intentionally idempotent by (file_base,size); freeing the first
         * same-sized fixture could let malloc reuse its address and silently
         * make the second shape look like the first model. */
        models[shape] = model;
        memset(ds4_gpu_tensor_contents(out_base), 0,
               (size_t)max_out_bytes);
        memset(ds4_gpu_tensor_contents(out_rows2), 0,
               (size_t)max_out_bytes);
        ds4_vk_note_host_write();
        if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(2 * total))) {
            fprintf(stderr, "HC Q8 rows2 bench: timestamp pool failed for %s\n",
                    labels[shape]);
            free(reference);
            ok = 0;
            break;
        }

        for (int it = 0; it < total && ok; it++) {
            const uint32_t sample = it >= N_WARMUP
                ? (uint32_t)(it - N_WARMUP) : 0u;
            for (uint32_t variant = 0; variant < 2u; variant++) {
                const double t0 = now_ms();
                const int began = ds4_gpu_begin_commands();
                VkCommandBuffer cb = ds4_vk_target_cb();
                const uint32_t pair = variant == 0u
                    ? (uint32_t)it : (uint32_t)(total + it);
                int dispatched = 0;
                if (began && cb) {
                    vkCmdWriteTimestamp2(cb,
                                         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                         timestamps.pool, pair * 2u);
                    dispatched = hc_q8_rows2_direct_dispatch(
                        variant == 0u ? base : rows2, model, x,
                        variant == 0u ? out_base : out_rows2,
                        in_dim, out_dim, n_tok, variant != 0u);
                    vkCmdWriteTimestamp2(cb,
                                         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                         timestamps.pool, pair * 2u + 1u);
                }
                const int ended = began ? ds4_gpu_end_commands() : 0;
                double gpu_ms = 0.0;
                if (!began || !cb || !dispatched || !ended ||
                    !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                    fprintf(stderr,
                            "HC Q8 rows2 bench: dispatch failed shape=%s "
                            "variant=%s iter=%d\n", labels[shape],
                            variant == 0u ? "rows1" : "rows2", it);
                    ok = 0;
                    break;
                }
                if (it >= N_WARMUP) {
                    if (variant == 0u) {
                        base_gpu[sample] = gpu_ms;
                        base_host[sample] = now_ms() - t0;
                    } else {
                        rows2_gpu[sample] = gpu_ms;
                        rows2_host[sample] = now_ms() - t0;
                    }
                }
            }
        }
        iq4_timestamp_pool_destroy(&timestamps);

        if (ok) {
            const float *bo = ds4_gpu_tensor_contents(out_base);
            const float *ro = ds4_gpu_tensor_contents(out_rows2);
            double base_err = 0.0, rows2_err = 0.0, pair_diff = 0.0;
            int finite = 1;
            for (uint32_t row = 0; row < out_dim; row++) {
                if (!isfinite(bo[row]) || !isfinite(ro[row])) finite = 0;
                const double be = fabs((double)bo[row] - reference[row]);
                const double re = fabs((double)ro[row] - reference[row]);
                const double de = fabs((double)bo[row] - ro[row]);
                if (be > base_err) base_err = be;
                if (re > rows2_err) rows2_err = re;
                if (de > pair_diff) pair_diff = de;
            }
            const sample_summary bh = summarize_samples(base_host, N_ITER);
            const sample_summary rh = summarize_samples(rows2_host, N_ITER);
            const sample_summary bg = summarize_samples(base_gpu, N_ITER);
            const sample_summary rg = summarize_samples(rows2_gpu, N_ITER);
            printf("HC_Q8_ROWS2 shape=%ux%u label=%s tokens=%u blocks=%u "
                   "local=32x1 wave=32 rows1_grid=%ux%u rows2_grid=%ux%u "
                   "weight_bytes=%llu activation_bytes=%llu\n",
                   in_dim, out_dim, labels[shape], n_tok, blocks,
                   base_grid, n_tok, rows2_grid, n_tok,
                   (unsigned long long)weight_bytes,
                   (unsigned long long)((uint64_t)in_dim * sizeof(float)));
            printf("HC_Q8_ROWS1 p50_ms=%.6f p95_ms=%.6f min_ms=%.6f "
                   "gpu_p50_ms=%.6f gpu_p95_ms=%.6f gpu_min_ms=%.6f "
                   "max_abs_ref=%.9g\n",
                   bh.p50, bh.p95, bh.min, bg.p50, bg.p95, bg.min,
                   base_err);
            printf("HC_Q8_ROWS2 p50_ms=%.6f p95_ms=%.6f min_ms=%.6f "
                   "gpu_p50_ms=%.6f gpu_p95_ms=%.6f gpu_min_ms=%.6f "
                   "max_abs_ref=%.9g\n",
                   rh.p50, rh.p95, rh.min, rg.p50, rg.p95, rg.min,
                   rows2_err);
            const int correct = finite && base_err <= 1e-4 &&
                                rows2_err <= 1e-4 && pair_diff <= 1e-4;
            const double gpu_ratio = bg.p50 > 0.0 ? rg.p50 / bg.p50 : 0.0;
            const double gpu_save_us = (bg.p50 - rg.p50) * 1000.0;
            printf("HC_Q8_ROWS2_RESULT label=%s %s correct=%s finite=%s "
                   "pair_max_abs=%.9g speedup=%.6f expected_savings_us=%.3f "
                   "gpu_p50_ratio=%.6f gpu_p95_ratio=%.6f\n",
                   labels[shape], correct && rg.p50 < bg.p50 ? "WIN" : "LOSS",
                   correct ? "yes" : "no", finite ? "yes" : "no",
                   pair_diff, gpu_ratio > 0.0 ? 1.0 / gpu_ratio : 0.0,
                   gpu_save_us, gpu_ratio,
                   bg.p95 > 0.0 ? rg.p95 / bg.p95 : 0.0);
            ok = correct;
        }
        free(reference);
    }

    /* Odd output tail safety: row1 of the final rows2 workgroup must not be
     * read or written when out_dim is odd.  This is a correctness-only probe,
     * not a third performance candidate. */
    if (ok) {
        const uint32_t in_dim = 64u, out_dim = 65u;
        const uint64_t weight_bytes = (uint64_t)out_dim * 2u * 34u;
        void *model = NULL;
        double *reference = calloc(out_dim, sizeof(*reference));
        if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 ||
            !model || !reference) {
            fprintf(stderr, "HC Q8 rows2 odd-tail allocation failed\n");
            free(model);
            free(reference);
            ok = 0;
        } else {
            hc_q8_rows2_fill_fixture(model, in_dim, out_dim, x, reference);
            ok = ds4_gpu_set_model_map(model, weight_bytes);
            memset(ds4_gpu_tensor_contents(out_base), 0,
                   (size_t)out_dim * sizeof(float));
            memset(ds4_gpu_tensor_contents(out_rows2), 0,
                   (size_t)out_dim * sizeof(float));
            ds4_vk_note_host_write();
            if (ok && ds4_gpu_begin_commands()) {
                ok = hc_q8_rows2_direct_dispatch(
                    base, model, x, out_base, in_dim, out_dim, 1u, 0);
                ok = ds4_gpu_end_commands() && ok;
            } else {
                ok = 0;
            }
            if (ok && ds4_gpu_begin_commands()) {
                ok = hc_q8_rows2_direct_dispatch(
                    rows2, model, x, out_rows2, in_dim, out_dim, 1u, 1);
                ok = ds4_gpu_end_commands() && ok;
            } else {
                ok = 0;
            }
            if (ok) {
                const float *bo = ds4_gpu_tensor_contents(out_base);
                const float *ro = ds4_gpu_tensor_contents(out_rows2);
                double diff = 0.0, err = 0.0;
                for (uint32_t row = 0; row < out_dim; row++) {
                    const double de = fabs((double)bo[row] - ro[row]);
                    const double re = fabs((double)ro[row] - reference[row]);
                    if (de > diff) diff = de;
                    if (re > err) err = re;
                }
                printf("HC_Q8_ROWS2_ODD shape=%ux%u grid=33 base_grid=65 "
                       "max_abs_ref=%.9g pair_max_abs=%.9g pass=%s\n",
                       in_dim, out_dim, err, diff,
                       err <= 1e-4 && diff <= 1e-4 ? "yes" : "no");
                ok = err <= 1e-4 && diff <= 1e-4;
            }
            free(reference);
            free(model);
        }
    }

cleanup:
    if (ok && getenv("DS4_QWEN_HC_Q8_ROWS2_DUMP_REGS"))
        ds4_vk_pipeline_dump_regs();
    ds4_gpu_tensor_free(out_rows2);
    ds4_gpu_tensor_free(out_base);
    ds4_gpu_tensor_free(x);
    free(models[1]);
    free(models[0]);
    return ok;
}

typedef struct {
    uint64_t w, x, dst;
    uint32_t in_dim, out_dim, n_tok, pad;
} q4_q8_direct_pc;

_Static_assert(sizeof(q4_q8_direct_pc) == 40,
               "Q4_K x Q8_K direct push constants must remain 40 bytes");

static int q4_q8_direct_dispatch(VkPipeline pipeline, void *model,
                                  ds4_gpu_tensor *x, ds4_gpu_tensor *out,
                                  uint32_t in_dim, uint32_t out_dim,
                                  uint32_t n_tok) {
    if (!pipeline || !model || !x || !out) return 0;
    q4_q8_direct_pc pc = {
        .w = ds4_vk_addr_of(model),
        .x = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
        .dst = ds4_vk_addr_of(ds4_gpu_tensor_contents(out)),
        .in_dim = in_dim,
        .out_dim = out_dim,
        .n_tok = n_tok,
        .pad = 0,
    };
    if (!pc.w || !pc.x || !pc.dst) return 0;
    return ds4_vk_dispatch(pipeline, &pc, sizeof(pc),
                           (out_dim + 3u) / 4u, n_tok, 1);
}

typedef struct {
    uint64_t w, w_raw, x, dst;
    uint32_t ne00, ne01, n_tok, pad;
} hc_q8_rows2_direct_pc;

_Static_assert(sizeof(hc_q8_rows2_direct_pc) == 48,
               "HC Q8 rows2 push constants must remain 48 bytes");

static int hc_q8_rows2_direct_dispatch(VkPipeline pipeline, void *model,
                                       ds4_gpu_tensor *x,
                                       ds4_gpu_tensor *out,
                                       uint32_t in_dim, uint32_t out_dim,
                                       uint32_t n_tok, int rows2) {
    if (!pipeline || !model || !x || !out) return 0;
    hc_q8_rows2_direct_pc pc = {
        .w = ds4_vk_addr_of(model),
        .w_raw = ds4_vk_addr_of(model),
        .x = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
        .dst = ds4_vk_addr_of(ds4_gpu_tensor_contents(out)),
        .ne00 = in_dim,
        .ne01 = out_dim,
        .n_tok = n_tok,
        .pad = 0u,
    };
    if (!pc.w || !pc.w_raw || !pc.x || !pc.dst) return 0;
    return ds4_vk_dispatch(pipeline, &pc, sizeof(pc),
                           rows2 ? (out_dim + 1u) / 2u : out_dim,
                           n_tok, 1);
}

typedef struct {
    uint64_t w, x, selected, dst;
    uint64_t expert_stride_blocks;
    uint32_t in_dim, out_dim, n_slots, n_tokens, n_total_experts;
    uint64_t expert_bases;
    uint32_t use_expert_bases, pad;
} iq2_q8_selected_direct_pc;

_Static_assert(sizeof(iq2_q8_selected_direct_pc) == 80,
               "IQ2_XS selected direct push constants must remain 80 bytes");

static int iq2_q8_selected_direct_dispatch(
        VkPipeline pipeline, void *model, uint64_t expert_stride,
        uint32_t n_experts, uint32_t n_slots, uint32_t in_dim,
        uint32_t out_dim, ds4_gpu_tensor *selected, ds4_gpu_tensor *x,
        ds4_gpu_tensor *out, uint32_t n_tokens) {
    if (!pipeline || !model || !selected || !x || !out) return 0;
    iq2_q8_selected_direct_pc pc = {
        .w = ds4_vk_addr_of(model),
        .x = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
        .selected = ds4_vk_addr_of(ds4_gpu_tensor_contents(selected)),
        .dst = ds4_vk_addr_of(ds4_gpu_tensor_contents(out)),
        .expert_stride_blocks = expert_stride / 74u,
        .in_dim = in_dim,
        .out_dim = out_dim,
        .n_slots = n_slots,
        .n_tokens = n_tokens,
        .n_total_experts = n_experts,
        .expert_bases = 0,
        .use_expert_bases = 0,
        .pad = 0,
    };
    if (!pc.w || !pc.x || !pc.selected || !pc.dst) return 0;
    return ds4_vk_dispatch(pipeline, &pc, sizeof(pc),
                           (out_dim + 3u) / 4u, n_tokens * n_slots, 1);
}

static int iq2_q8_selected_direct_dispatch_rows(
        VkPipeline pipeline, void *model, uint64_t expert_stride,
        uint32_t n_experts, uint32_t n_slots, uint32_t in_dim,
        uint32_t out_dim, uint32_t rows_per_wg, ds4_gpu_tensor *selected,
        ds4_gpu_tensor *x, ds4_gpu_tensor *out, uint32_t n_tokens) {
    if (!pipeline || !model || !selected || !x || !out || rows_per_wg == 0u)
        return 0;
    iq2_q8_selected_direct_pc pc = {
        .w = ds4_vk_addr_of(model),
        .x = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
        .selected = ds4_vk_addr_of(ds4_gpu_tensor_contents(selected)),
        .dst = ds4_vk_addr_of(ds4_gpu_tensor_contents(out)),
        .expert_stride_blocks = expert_stride / 74u,
        .in_dim = in_dim,
        .out_dim = out_dim,
        .n_slots = n_slots,
        .n_tokens = n_tokens,
        .n_total_experts = n_experts,
        .expert_bases = 0,
        .use_expert_bases = 0,
        .pad = 0,
    };
    if (!pc.w || !pc.x || !pc.selected || !pc.dst) return 0;
    return ds4_vk_dispatch(pipeline, &pc, sizeof(pc),
                           (out_dim + rows_per_wg - 1u) / rows_per_wg,
                           n_tokens * n_slots, 1);
}

/* Same-session GPU-timestamp A/B for the production Q5_K x Q8_K rows4
 * kernel.  The only difference is activation sharing: the baseline stores
 * 256 int8 values in LDS, while the experimental path loads two Wave32
 * passes of packed dwords and broadcasts them with subgroupShuffle.  Direct
 * dispatch keeps pipeline selection and wrapper fallback out of the
 * measurement. */
static int bench_q5_q8k_activation_bcast(void) {
    const uint32_t in_dim = 2560u;
    const uint32_t out_dim = 640u;
    const uint32_t n_tok = 1u;
    const uint32_t blocks = in_dim / 256u;
    const uint64_t row_bytes = (uint64_t)blocks * 176u;
    const uint64_t weight_bytes = (uint64_t)out_dim * row_bytes;
    const uint64_t x_bytes = (uint64_t)n_tok * blocks * 292u;
    const uint64_t out_bytes = (uint64_t)n_tok * out_dim * sizeof(float);
    const int total = N_ITER + N_WARMUP;
    void *model = NULL;
    ds4_gpu_tensor *x = NULL;
    ds4_gpu_tensor *out_base = NULL;
    ds4_gpu_tensor *out_bcast = NULL;
    iq4_timestamp_pool timestamps = {0};
    double base_host[64] = {0}, bcast_host[64] = {0};
    double base_gpu[64] = {0}, bcast_gpu[64] = {0};
    int ok = 1;

    if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 || !model) {
        fprintf(stderr, "Q5 Q8K broadcast bench: model allocation failed\n");
        return 0;
    }
    /* Q5 q=1, d=1, dmin=0, scale=1: the CPU reference is just the sum of
     * the signed Q8 values.  The non-constant activation pattern catches a
     * lane/group indexing error while keeping the reference unambiguous. */
    memset(model, 0, (size_t)weight_bytes);
    for (uint64_t b = 0; b < (uint64_t)out_dim * blocks; b++) {
        uint8_t *p = (uint8_t *)model + b * 176u;
        p[0] = 0x00; p[1] = 0x3c; /* f16 d=1 */
        p[2] = 0x00; p[3] = 0x00; /* f16 dmin=0 */
        memset(p + 4, 1, 12);     /* eight Q5 scales/minima = 1 */
        memset(p + 16, 0, 32);     /* qh: no high Q5 bit */
        memset(p + 48, 0x11, 128); /* every low Q4 nibble is 1 */
    }
    if (!ds4_gpu_set_model_map(model, weight_bytes)) {
        fprintf(stderr, "Q5 Q8K broadcast bench: model registration failed\n");
        free(model);
        return 0;
    }
    x = ds4_gpu_tensor_alloc(x_bytes);
    out_base = ds4_gpu_tensor_alloc(out_bytes);
    out_bcast = ds4_gpu_tensor_alloc(out_bytes);
    if (!x || !out_base || !out_bcast) {
        fprintf(stderr, "Q5 Q8K broadcast bench: tensor allocation failed\n");
        ok = 0;
        goto cleanup;
    }
    uint8_t *xb = ds4_gpu_tensor_contents(x);
    double expected = 0.0;
    for (uint32_t block = 0; block < blocks; block++) {
        uint8_t *p = xb + (uint64_t)block * 292u;
        const float xd = 1.0f;
        memcpy(p, &xd, sizeof(xd));
        int8_t *q = (int8_t *)(p + 4u);
        for (uint32_t i = 0; i < 256u; i++) {
            q[i] = (int8_t)((i % 13u) - 6);
            expected += (double)q[i];
        }
    }
    memset(ds4_gpu_tensor_contents(out_base), 0, (size_t)out_bytes);
    memset(ds4_gpu_tensor_contents(out_bcast), 0, (size_t)out_bytes);
    ds4_vk_note_host_write();

    VkPipeline base = ds4_vk_pipeline_get_named(
        vk_matvec_q5_k_q8_k_dp4_rows4_spv,
        vk_matvec_q5_k_q8_k_dp4_rows4_spv_len, NULL,
        "Q5_Q8K_ROWS4_BASELINE_AB");
    VkPipeline bcast = ds4_vk_pipeline_get_named(
        vk_matvec_q5_k_q8_k_dp4_rows4_bcast_spv,
        vk_matvec_q5_k_q8_k_dp4_rows4_bcast_spv_len, NULL,
        "Q5_Q8K_ROWS4_ACTIVATION_BCAST_AB");
    if (!base || !bcast) {
        fprintf(stderr, "Q5 Q8K broadcast bench: pipeline creation failed\n");
        ok = 0;
        goto cleanup;
    }
    if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(2 * total))) {
        fprintf(stderr, "Q5 Q8K broadcast bench: timestamp pool creation failed\n");
        ok = 0;
        goto cleanup;
    }

    for (int it = 0; it < total && ok; it++) {
        const uint32_t sample = it >= N_WARMUP ? (uint32_t)(it - N_WARMUP) : 0u;
        for (uint32_t variant = 0; variant < 2u; variant++) {
            const double t0 = now_ms();
            const int began = ds4_gpu_begin_commands();
            VkCommandBuffer cb = ds4_vk_target_cb();
            const uint32_t pair = variant == 0u
                ? (uint32_t)it : (uint32_t)(total + it);
            int dispatched = 0;
            if (began && cb) {
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u);
                dispatched = q5_q8_direct_dispatch(
                    variant == 0u ? base : bcast, model, x,
                    variant == 0u ? out_base : out_bcast,
                    in_dim, out_dim, n_tok);
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u + 1u);
            }
            const int ended = began ? ds4_gpu_end_commands() : 0;
            double gpu_ms = 0.0;
            if (!began || !cb || !dispatched || !ended ||
                !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                fprintf(stderr,
                        "Q5 Q8K broadcast bench: dispatch failed at %s/%d\n",
                        variant == 0u ? "baseline" : "bcast", it);
                ok = 0;
                break;
            }
            if (it >= N_WARMUP) {
                if (variant == 0u) {
                    base_gpu[sample] = gpu_ms;
                    base_host[sample] = now_ms() - t0;
                } else {
                    bcast_gpu[sample] = gpu_ms;
                    bcast_host[sample] = now_ms() - t0;
                }
            }
        }
    }

    if (ok) {
        const float *base_out = ds4_gpu_tensor_contents(out_base);
        const float *bcast_out = ds4_gpu_tensor_contents(out_bcast);
        double base_err = 0.0, bcast_err = 0.0, max_diff = 0.0;
        int finite = 1;
        for (uint32_t i = 0; i < out_dim * n_tok; i++) {
            const double bv = base_out[i], xv = bcast_out[i];
            if (!isfinite(bv) || !isfinite(xv)) finite = 0;
            const double be = fabs(bv - expected);
            const double xe = fabs(xv - expected);
            const double de = fabs(bv - xv);
            if (be > base_err) base_err = be;
            if (xe > bcast_err) bcast_err = xe;
            if (de > max_diff) max_diff = de;
        }
        const sample_summary bh = summarize_samples(base_host, N_ITER);
        const sample_summary xh = summarize_samples(bcast_host, N_ITER);
        const sample_summary bg = summarize_samples(base_gpu, N_ITER);
        const sample_summary xg = summarize_samples(bcast_gpu, N_ITER);
        printf("Q5_Q8K_ACTIVATION_BCAST_BENCH shape=%ux%u tokens=%u "
               "grid=%ux%u weight_bytes=%llu timestamp_period_ns=%.3f\n",
               in_dim, out_dim, n_tok, (out_dim + 3u) / 4u, n_tok,
               (unsigned long long)weight_bytes,
               (double)timestamps.period_ns);
        printf("Q5_Q8K_BASELINE p50_ms=%.6f p95_ms=%.6f min_ms=%.6f "
               "gpu_p50_ms=%.6f gpu_p95_ms=%.6f gpu_min_ms=%.6f "
               "max_abs=%.9g expected=%.9g\n",
               bh.p50, bh.p95, bh.min, bg.p50, bg.p95, bg.min,
               base_err, expected);
        printf("Q5_Q8K_BCAST p50_ms=%.6f p95_ms=%.6f min_ms=%.6f "
               "gpu_p50_ms=%.6f gpu_p95_ms=%.6f gpu_min_ms=%.6f "
               "max_abs=%.9g expected=%.9g\n",
               xh.p50, xh.p95, xh.min, xg.p50, xg.p95, xg.min,
               bcast_err, expected);
        printf("Q5_Q8K_BCAST_VALUES baseline=%.6f bcast=%.6f %.6f %.6f %.6f\n",
               (double)base_out[0], (double)bcast_out[0],
               (double)bcast_out[1], (double)bcast_out[2],
               (double)bcast_out[3]);
        const int correct = finite && base_err <= 1e-3 &&
                            bcast_err <= 1e-3 && max_diff <= 1e-3;
        printf("Q5_Q8K_BCAST_RESULT=%s correct=%s max_diff=%.9g "
               "gpu_p50_ratio=%.6f gpu_p95_ratio=%.6f\n",
               correct && xg.p50 < bg.p50 ? "WIN" : "LOSS",
               correct ? "yes" : "no", max_diff, xg.p50 / bg.p50,
               xg.p95 / bg.p95);
        ok = correct;
    }

cleanup:
    if (ok && getenv("DS4_QWEN_IQ4_DUMP_REGS"))
        ds4_vk_pipeline_dump_regs();
    iq4_timestamp_pool_destroy(&timestamps);
    ds4_gpu_tensor_free(out_bcast);
    ds4_gpu_tensor_free(out_base);
    ds4_gpu_tensor_free(x);
    free(model);
    return ok;
}

static void fill_q5_q8k_fixture(void *model, uint32_t in_dim,
                                 uint32_t out_dim, ds4_gpu_tensor *x,
                                 double *expected_out) {
    const uint32_t blocks = in_dim / 256u;
    const uint64_t weight_bytes = (uint64_t)out_dim * blocks * 176u;
    memset(model, 0, (size_t)weight_bytes);
    for (uint64_t b = 0; b < (uint64_t)out_dim * blocks; b++) {
        uint8_t *p = (uint8_t *)model + b * 176u;
        p[0] = 0x00; p[1] = 0x3c; /* f16 d=1 */
        p[2] = 0x00; p[3] = 0x00; /* f16 dmin=0 */
        memset(p + 4, 1, 12);     /* all Q5 scales/minima = 1 */
        memset(p + 16, 0, 32);    /* qh: no high Q5 bit */
        memset(p + 48, 0x11, 128); /* every low Q4 nibble is 1 */
    }

    uint8_t *xb = ds4_gpu_tensor_contents(x);
    double expected = 0.0;
    for (uint32_t block = 0; block < blocks; block++) {
        uint8_t *p = xb + (uint64_t)block * 292u;
        const float xd = 1.0f;
        memcpy(p, &xd, sizeof(xd));
        int8_t *q = (int8_t *)(p + 4u);
        for (uint32_t i = 0; i < 256u; i++) {
            q[i] = (int8_t)((i % 13u) - 6);
            expected += (double)q[i];
        }
    }
    if (expected_out) *expected_out = expected;
}

/* Exact batched QSA attn_q shape.  The backend selects the ordinary
 * production rows4 kernel unless DS4_QWEN_EXPERIMENTAL_QSA_ATTN_Q_ROWS8=1,
 * in which case it selects the candidate eight-row workgroup.  Keeping this
 * gate in the common wrapper makes the A/B include the real activation ABI,
 * dispatch geometry, and command overhead rather than a synthetic shader
 * proxy. */
static int bench_q5_qsa_attn_q_rows8_exact(void) {
    const uint32_t in_dim = 2560u;
    const uint32_t out_dim = 12288u;
    const uint32_t n_tok = 128u;
    const uint32_t blocks = in_dim / 256u;
    const uint64_t weight_bytes = (uint64_t)out_dim * blocks * 176u;
    const uint64_t x_bytes = (uint64_t)n_tok * blocks * 292u;
    const uint64_t out_bytes = (uint64_t)n_tok * out_dim * sizeof(float);
    const int total = N_ITER + N_WARMUP;
    void *model = NULL;
    ds4_gpu_tensor *x = NULL;
    ds4_gpu_tensor *out = NULL;
    float *host_out = NULL;
    double times[N_ITER] = {0};
    int ok = 1;

    if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 || !model) {
        fprintf(stderr, "QSA attn_q rows8 bench: model allocation failed\n");
        return 0;
    }
    x = ds4_gpu_tensor_alloc(x_bytes);
    out = ds4_gpu_tensor_alloc(out_bytes);
    host_out = malloc((size_t)out_bytes);
    if (!x || !out || !host_out) {
        fprintf(stderr, "QSA attn_q rows8 bench: tensor allocation failed\n");
        ok = 0;
        goto cleanup;
    }

    /* Deterministic finite Q5/Q8 fixture: q5=1, d=1, dmin=0 and a
     * non-degenerate signed Q8 payload.  The expected dot is identical for
     * every output row and token, which also catches a row/workgroup indexing
     * error in the candidate. */
    memset(model, 0, (size_t)weight_bytes);
    for (uint64_t b = 0; b < (uint64_t)out_dim * blocks; b++) {
        uint8_t *p = (uint8_t *)model + b * 176u;
        p[0] = 0x00; p[1] = 0x3c; /* f16 d=1 */
        p[2] = 0x00; p[3] = 0x00; /* f16 dmin=0 */
        memset(p + 4, 1, 12);
        memset(p + 16, 0, 32);
        memset(p + 48, 0x11, 128);
    }
    double expected = 0.0;
    for (uint32_t tok = 0; tok < n_tok; tok++) {
        for (uint32_t block = 0; block < blocks; block++) {
            uint8_t *p = (uint8_t *)ds4_gpu_tensor_contents(x) +
                         ((uint64_t)tok * blocks + block) * 292u;
            const float xd = 1.0f;
            memcpy(p, &xd, sizeof(xd));
            int8_t *q = (int8_t *)(p + 4u);
            for (uint32_t i = 0; i < 256u; i++) {
                q[i] = (int8_t)((i % 13u) - 6);
                if (tok == 0u) expected += (double)q[i];
            }
        }
    }
    memset(ds4_gpu_tensor_contents(out), 0, (size_t)out_bytes);
    if (!ds4_gpu_set_model_map(model, weight_bytes)) {
        fprintf(stderr, "QSA attn_q rows8 bench: model registration failed\n");
        ok = 0;
        goto cleanup;
    }
    ds4_vk_note_host_write();

    for (int it = 0; it < total; it++) {
        const double t0 = now_ms();
        if (!ds4_gpu_begin_commands() ||
            !ds4_gpu_matmul_q5_k_q8_k_tensor(
                out, model, weight_bytes, 0, in_dim, out_dim, x, n_tok) ||
            !ds4_gpu_end_commands()) {
            fprintf(stderr, "QSA attn_q rows8 bench: dispatch failed iter=%d\n", it);
            ok = 0;
            break;
        }
        if (it >= N_WARMUP) times[it - N_WARMUP] = now_ms() - t0;
    }
    if (ok && !ds4_gpu_tensor_read(out, 0, host_out, out_bytes)) {
        fprintf(stderr, "QSA attn_q rows8 bench: output read failed\n");
        ok = 0;
    }
    double max_abs = 0.0;
    double sum_sq = 0.0;
    uint64_t nonfinite = 0;
    if (ok) {
        for (uint64_t i = 0; i < (uint64_t)n_tok * out_dim; i++) {
            if (!isfinite(host_out[i])) {
                nonfinite++;
                continue;
            }
            const double err = fabs((double)host_out[i] - expected);
            if (err > max_abs) max_abs = err;
            sum_sq += err * err;
        }
    }
    if (ok) {
        const double rms = nonfinite == 0
            ? sqrt(sum_sq / (double)((uint64_t)n_tok * out_dim)) : INFINITY;
        double sorted[N_ITER];
        memcpy(sorted, times, sizeof(sorted));
        sample_summary s = summarize_samples(sorted, N_ITER);
        const bool rows8 = getenv("DS4_QWEN_EXPERIMENTAL_QSA_ATTN_Q_ROWS8") &&
                           strcmp(getenv("DS4_QWEN_EXPERIMENTAL_QSA_ATTN_Q_ROWS8"), "0") != 0;
        printf("QSA_ATTN_Q_ROWS8 shape=%ux%u M=%u rows8=%s grid=%u\n",
               in_dim, out_dim, n_tok, rows8 ? "yes" : "no",
               rows8 ? (out_dim + 7u) / 8u : (out_dim + 3u) / 4u);
        printf("QSA_ATTN_Q_ROWS8_RESULT p50_ms=%.6f p95_ms=%.6f min_ms=%.6f "
               "max_abs=%.9g rms=%.9g nonfinite=%llu expected=%.9g status=%s\n",
               s.p50, s.p95, s.min, max_abs, rms,
               (unsigned long long)nonfinite, expected,
               max_abs <= 1e-3 && nonfinite == 0 ? "PASS" : "FAIL");
        ok = max_abs <= 1e-3 && nonfinite == 0;
    }

cleanup:
    free(host_out);
    ds4_gpu_tensor_free(out);
    ds4_gpu_tensor_free(x);
    free(model);
    return ok;
}

/* Same-session A/B for the packed-activation LDS experiment.  It covers the
 * old 2560->640 continuity fixture and the actual recurrent GDN Q5 shape:
 * Qwen4Exp n_embd=2560, qkv/value projection output=6144, one token,
 * Wave32/local32, four rows per workgroup, grid=(out_dim/4)x1. */
static int bench_q5_q8k_packed_activation(void) {
    const uint32_t in_dim = 2560u;
    const uint32_t small_out_dim = 640u;
    const uint32_t real_out_dim = 6144u;
    const uint32_t n_tok = 1u;
    const uint32_t blocks = in_dim / 256u;
    const uint64_t max_weight_bytes = (uint64_t)real_out_dim * blocks * 176u;
    const uint64_t x_bytes = (uint64_t)blocks * 292u;
    const uint64_t max_out_bytes = (uint64_t)real_out_dim * sizeof(float);
    const int total = N_ITER + N_WARMUP;
    void *model = NULL;
    ds4_gpu_tensor *x = NULL;
    ds4_gpu_tensor *out_base = NULL;
    ds4_gpu_tensor *out_packed = NULL;
    iq4_timestamp_pool timestamps = {0};
    int ok = 1;

    if (posix_memalign(&model, 4096u, (size_t)max_weight_bytes) != 0 ||
        !model) {
        fprintf(stderr, "Q5 packed-act bench: model allocation failed\n");
        return 0;
    }
    x = ds4_gpu_tensor_alloc(x_bytes);
    out_base = ds4_gpu_tensor_alloc(max_out_bytes);
    out_packed = ds4_gpu_tensor_alloc(max_out_bytes);
    if (!x || !out_base || !out_packed) {
        fprintf(stderr, "Q5 packed-act bench: tensor allocation failed\n");
        ok = 0;
        goto cleanup;
    }
    double expected = 0.0;
    fill_q5_q8k_fixture(model, in_dim, real_out_dim, x, &expected);
    if (!ds4_gpu_set_model_map(model, max_weight_bytes)) {
        fprintf(stderr, "Q5 packed-act bench: model registration failed\n");
        ok = 0;
        goto cleanup;
    }
    memset(ds4_gpu_tensor_contents(out_base), 0, (size_t)max_out_bytes);
    memset(ds4_gpu_tensor_contents(out_packed), 0, (size_t)max_out_bytes);
    ds4_vk_note_host_write();

    VkPipeline base = ds4_vk_pipeline_get_named(
        vk_matvec_q5_k_q8_k_dp4_rows4_spv,
        vk_matvec_q5_k_q8_k_dp4_rows4_spv_len, NULL,
        "Q5_Q8K_ROWS4_BASELINE_PACKED_ACT_AB");
    VkPipeline packed = ds4_vk_pipeline_get_named(
        vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_spv,
        vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_spv_len, NULL,
        "Q5_Q8K_ROWS4_PACKED_ACT_AB");
    if (!base || !packed) {
        fprintf(stderr, "Q5 packed-act bench: pipeline creation failed\n");
        ok = 0;
        goto cleanup;
    }

    const uint32_t shapes[2] = { small_out_dim, real_out_dim };
    const char *labels[2] = { "small_continuity", "real_gdn_q5" };
    for (unsigned shape_id = 0; shape_id < 2u && ok; shape_id++) {
        const uint32_t out_dim = shapes[shape_id];
        const uint64_t weight_bytes = (uint64_t)out_dim * blocks * 176u;
        double base_host[64] = {0}, packed_host[64] = {0};
        double base_gpu[64] = {0}, packed_gpu[64] = {0};
        if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(2 * total))) {
            fprintf(stderr, "Q5 packed-act bench: timestamp pool creation failed\n");
            ok = 0;
            break;
        }

        for (int it = 0; it < total && ok; it++) {
            const uint32_t sample = it >= N_WARMUP
                ? (uint32_t)(it - N_WARMUP) : 0u;
            for (uint32_t variant = 0; variant < 2u; variant++) {
                const double t0 = now_ms();
                const int began = ds4_gpu_begin_commands();
                VkCommandBuffer cb = ds4_vk_target_cb();
                const uint32_t pair = variant == 0u
                    ? (uint32_t)it : (uint32_t)(total + it);
                int dispatched = 0;
                if (began && cb) {
                    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                         timestamps.pool, pair * 2u);
                    dispatched = q5_q8_direct_dispatch(
                        variant == 0u ? base : packed, model, x,
                        variant == 0u ? out_base : out_packed,
                        in_dim, out_dim, n_tok);
                    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                         timestamps.pool, pair * 2u + 1u);
                }
                const int ended = began ? ds4_gpu_end_commands() : 0;
                double gpu_ms = 0.0;
                if (!began || !cb || !dispatched || !ended ||
                    !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                    fprintf(stderr,
                            "Q5 packed-act bench: dispatch failed shape=%s variant=%s iter=%d\n",
                            labels[shape_id],
                            variant == 0u ? "baseline" : "packed", it);
                    ok = 0;
                    break;
                }
                if (it >= N_WARMUP) {
                    if (variant == 0u) {
                        base_gpu[sample] = gpu_ms;
                        base_host[sample] = now_ms() - t0;
                    } else {
                        packed_gpu[sample] = gpu_ms;
                        packed_host[sample] = now_ms() - t0;
                    }
                }
            }
        }
        iq4_timestamp_pool_destroy(&timestamps);
        if (!ok) break;

        const float *base_out = ds4_gpu_tensor_contents(out_base);
        const float *packed_out = ds4_gpu_tensor_contents(out_packed);
        double base_err = 0.0, packed_err = 0.0, max_diff = 0.0;
        int finite = 1;
        for (uint32_t i = 0; i < out_dim; i++) {
            const double bv = base_out[i], pv = packed_out[i];
            if (!isfinite(bv) || !isfinite(pv)) finite = 0;
            const double be = fabs(bv - expected);
            const double pe = fabs(pv - expected);
            const double de = fabs(bv - pv);
            if (be > base_err) base_err = be;
            if (pe > packed_err) packed_err = pe;
            if (de > max_diff) max_diff = de;
        }
        const sample_summary bh = summarize_samples(base_host, N_ITER);
        const sample_summary ph = summarize_samples(packed_host, N_ITER);
        const sample_summary bg = summarize_samples(base_gpu, N_ITER);
        const sample_summary pg = summarize_samples(packed_gpu, N_ITER);
        printf("Q5_Q8K_PACKED_ACT shape=%ux%u tokens=%u label=%s "
               "local=32x1 rows_per_wg=4 grid=%ux%u weight_bytes=%llu "
               "timestamp_period_ns=%.3f\n",
               in_dim, out_dim, n_tok, labels[shape_id],
               (out_dim + 3u) / 4u, n_tok,
               (unsigned long long)weight_bytes,
               (double)timestamps.period_ns);
        printf("Q5_Q8K_PACKED_ACT_BASELINE p50_ms=%.6f p95_ms=%.6f "
               "min_ms=%.6f gpu_p50_ms=%.6f gpu_p95_ms=%.6f "
               "gpu_min_ms=%.6f max_abs=%.9g expected=%.9g\n",
               bh.p50, bh.p95, bh.min, bg.p50, bg.p95, bg.min,
               base_err, expected);
        printf("Q5_Q8K_PACKED_ACT_PACKED p50_ms=%.6f p95_ms=%.6f "
               "min_ms=%.6f gpu_p50_ms=%.6f gpu_p95_ms=%.6f "
               "gpu_min_ms=%.6f max_abs=%.9g expected=%.9g\n",
               ph.p50, ph.p95, ph.min, pg.p50, pg.p95, pg.min,
               packed_err, expected);
        const int correct = finite && base_err <= 1e-3 &&
                            packed_err <= 1e-3 && max_diff <= 1e-3;
        printf("Q5_Q8K_PACKED_ACT_RESULT label=%s %s correct=%s "
               "max_diff=%.9g gpu_p50_ratio=%.6f gpu_p95_ratio=%.6f\n",
               labels[shape_id], correct && pg.p50 < bg.p50 ? "WIN" : "LOSS",
               correct ? "yes" : "no", max_diff,
               pg.p50 / bg.p50, pg.p95 / bg.p95);
        ok = correct;
    }

cleanup:
    if (ok && getenv("DS4_QWEN_IQ4_DUMP_REGS"))
        ds4_vk_pipeline_dump_regs();
    iq4_timestamp_pool_destroy(&timestamps);
    ds4_gpu_tensor_free(out_packed);
    ds4_gpu_tensor_free(out_base);
    ds4_gpu_tensor_free(x);
    free(model);
    return ok;
}

/* Fill a Q5/Q8_K fixture with nontrivial qh, qs, and scale fields.  The
 * promoted packed-activation kernel and the weight-word experiment consume
 * the same 176-byte Q5_K layout; this reference intentionally exercises both
 * Q5 high bits and the two packed Q5 scale/minimum encodings. */
static void fill_q5_q8k_word_fixture(void *model, uint32_t in_dim,
                                     uint32_t out_dim, ds4_gpu_tensor *x,
                                     double *expected_out) {
    const uint32_t blocks = in_dim / 256u;
    const uint64_t weight_bytes = (uint64_t)out_dim * blocks * 176u;
    uint8_t *xb = ds4_gpu_tensor_contents(x);
    memset(model, 0, (size_t)weight_bytes);
    memset(xb, 0, (size_t)blocks * 292u);

    for (uint32_t block = 0; block < blocks; block++) {
        uint8_t *xp = xb + (uint64_t)block * 292u;
        const float xd = 1.0f;
        memcpy(xp, &xd, sizeof(xd));
        int8_t *xq = (int8_t *)(xp + 4u);
        for (uint32_t i = 0; i < 256u; i++)
            xq[i] = (int8_t)((i * 5u + block * 3u) % 29u) - 14;
    }

    for (uint32_t row = 0; row < out_dim; row++) {
        double sum = 0.0;
        for (uint32_t block = 0; block < blocks; block++) {
            uint8_t *p = (uint8_t *)model +
                         ((uint64_t)row * blocks + block) * 176u;
            p[0] = 0x00; p[1] = 0x3c; /* d=1 */
            p[2] = 0x00; p[3] = 0x00; /* dmin=0 */
            for (uint32_t g = 0; g < 4u; g++) {
                p[4u + g] = (uint8_t)(g + 1u); /* sc0..3, high bits zero */
                p[8u + g] = (uint8_t)(g + 1u); /* mn0..3, high bits zero */
                p[12u + g] = (uint8_t)(((g + 2u) << 4u) | (g + 3u));
            }
            for (uint32_t pos = 0; pos < 32u; pos++)
                p[16u + pos] = (uint8_t)(0x5au + row * 13u +
                                           block * 7u + pos * 11u);
            for (uint32_t q = 0; q < 128u; q++)
                p[48u + q] = (uint8_t)(0x31u + row * 17u +
                                        block * 19u + q * 9u);

            const int8_t *xq = (const int8_t *)(xb + (uint64_t)block * 292u + 4u);
            for (uint32_t group = 0; group < 8u; group++) {
                const uint32_t sc = group < 4u
                    ? (uint32_t)(p[4u + group] & 63u)
                    : (uint32_t)(p[12u + group - 4u] & 15u) |
                      ((uint32_t)(p[4u + group - 4u] >> 6u) << 4u);
                const uint32_t mn = group < 4u
                    ? (uint32_t)(p[8u + group] & 63u)
                    : (uint32_t)(p[12u + group - 4u] >> 4u) |
                      ((uint32_t)(p[8u + group - 4u] >> 6u) << 4u);
                (void)mn; /* dmin is deliberately zero in this reference. */
                const uint32_t ql_base = (group >> 1u) * 32u;
                const uint32_t q_shift = (group & 1u) * 4u;
                int dot = 0;
                for (uint32_t pos = 0; pos < 32u; pos++) {
                    const uint32_t q4 =
                        (p[48u + ql_base + pos] >> q_shift) & 15u;
                    const uint32_t q5 = q4 +
                        (((uint32_t)p[16u + pos] >> group) & 1u) * 16u;
                    dot += (int)q5 * (int)xq[group * 32u + pos];
                }
                sum += (double)sc * (double)dot;
            }
        }
        expected_out[row] = sum;
    }
}

/* Same-session A/B for the one post-packed Q5 experiment.  The baseline is
 * the promoted Q8_K packed-activation rows4 shader; the variant changes only
 * the Q5 qh/qs view to aligned dword chunks.  This is the exact recurrent GDN
 * projection shape: 2560 input values, 6144 outputs, ten Q8_K blocks, four
 * rows per Wave32 workgroup, and grid=1536x1. */
static int bench_q5_q8k_packed_weight_words(void) {
    const uint32_t in_dim = 2560u;
    const uint32_t out_dim = 6144u;
    const uint32_t n_tok = 1u;
    const uint32_t blocks = in_dim / 256u;
    const uint64_t weight_bytes = (uint64_t)out_dim * blocks * 176u;
    const uint64_t x_bytes = (uint64_t)blocks * 292u;
    const uint64_t out_bytes = (uint64_t)out_dim * sizeof(float);
    const int total = N_ITER + N_WARMUP;
    void *model = NULL;
    double *expected = NULL;
    ds4_gpu_tensor *x = NULL;
    ds4_gpu_tensor *out_base = NULL;
    ds4_gpu_tensor *out_words = NULL;
    iq4_timestamp_pool timestamps = {0};
    int ok = 1;

    if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 || !model) {
        fprintf(stderr, "Q5 packed-weight bench: model allocation failed\n");
        return 0;
    }
    expected = calloc(out_dim, sizeof(*expected));
    x = ds4_gpu_tensor_alloc(x_bytes);
    out_base = ds4_gpu_tensor_alloc(out_bytes);
    out_words = ds4_gpu_tensor_alloc(out_bytes);
    if (!expected || !x || !out_base || !out_words) {
        fprintf(stderr, "Q5 packed-weight bench: tensor allocation failed\n");
        ok = 0;
        goto cleanup;
    }
    fill_q5_q8k_word_fixture(model, in_dim, out_dim, x, expected);
    if (!ds4_gpu_set_model_map(model, weight_bytes)) {
        fprintf(stderr, "Q5 packed-weight bench: model registration failed\n");
        ok = 0;
        goto cleanup;
    }
    memset(ds4_gpu_tensor_contents(out_base), 0, (size_t)out_bytes);
    memset(ds4_gpu_tensor_contents(out_words), 0, (size_t)out_bytes);
    ds4_vk_note_host_write();

    VkPipeline base = ds4_vk_pipeline_get_named(
        vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_spv,
        vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_spv_len, NULL,
        "Q5_Q8K_ROWS4_PACKED_ACT_WEIGHT_WORDS_BASELINE");
    VkPipeline words = ds4_vk_pipeline_get_named(
        vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv,
        vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv_len, NULL,
        "Q5_Q8K_ROWS4_PACKED_ACT_WEIGHT_WORDS_EXPERIMENT");
    if (!base || !words) {
        fprintf(stderr, "Q5 packed-weight bench: pipeline creation failed\n");
        ok = 0;
        goto cleanup;
    }
    if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(2 * total))) {
        fprintf(stderr, "Q5 packed-weight bench: timestamp pool creation failed\n");
        ok = 0;
        goto cleanup;
    }

    double base_host[64] = {0}, words_host[64] = {0};
    double base_gpu[64] = {0}, words_gpu[64] = {0};
    for (int it = 0; it < total && ok; it++) {
        const uint32_t sample = it >= N_WARMUP
            ? (uint32_t)(it - N_WARMUP) : 0u;
        for (uint32_t variant = 0; variant < 2u; variant++) {
            const double t0 = now_ms();
            const int began = ds4_gpu_begin_commands();
            VkCommandBuffer cb = ds4_vk_target_cb();
            const uint32_t pair = variant == 0u
                ? (uint32_t)it : (uint32_t)(total + it);
            int dispatched = 0;
            if (began && cb) {
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u);
                dispatched = q5_q8_direct_dispatch(
                    variant == 0u ? base : words, model, x,
                    variant == 0u ? out_base : out_words,
                    in_dim, out_dim, n_tok);
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u + 1u);
            }
            const int ended = began ? ds4_gpu_end_commands() : 0;
            double gpu_ms = 0.0;
            if (!began || !cb || !dispatched || !ended ||
                !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                fprintf(stderr,
                        "Q5 packed-weight bench: dispatch failed variant=%s iter=%d\n",
                        variant == 0u ? "packed_act" : "packed_act_q5w", it);
                ok = 0;
                break;
            }
            if (it >= N_WARMUP) {
                if (variant == 0u) {
                    base_gpu[sample] = gpu_ms;
                    base_host[sample] = now_ms() - t0;
                } else {
                    words_gpu[sample] = gpu_ms;
                    words_host[sample] = now_ms() - t0;
                }
            }
        }
    }
    iq4_timestamp_pool_destroy(&timestamps);
    if (!ok) goto cleanup;

    const float *base_out = ds4_gpu_tensor_contents(out_base);
    const float *words_out = ds4_gpu_tensor_contents(out_words);
    double base_err = 0.0, words_err = 0.0, max_diff = 0.0;
    int finite = 1;
    for (uint32_t i = 0; i < out_dim; i++) {
        const double bv = base_out[i], wv = words_out[i];
        if (!isfinite(bv) || !isfinite(wv)) finite = 0;
        const double be = fabs(bv - expected[i]);
        const double we = fabs(wv - expected[i]);
        const double de = fabs(bv - wv);
        if (be > base_err) base_err = be;
        if (we > words_err) words_err = we;
        if (de > max_diff) max_diff = de;
    }
    const sample_summary bh = summarize_samples(base_host, N_ITER);
    const sample_summary wh = summarize_samples(words_host, N_ITER);
    const sample_summary bg = summarize_samples(base_gpu, N_ITER);
    const sample_summary wg = summarize_samples(words_gpu, N_ITER);
    printf("Q5_Q8K_PACKED_WEIGHT_WORDS shape=%ux%u tokens=%u blocks=%u "
           "local=32x1 rows_per_wg=4 grid=%ux%u weight_bytes=%llu\n",
           in_dim, out_dim, n_tok, blocks, (out_dim + 3u) / 4u, n_tok,
           (unsigned long long)weight_bytes);
    printf("Q5_Q8K_PACKED_WEIGHT_WORDS_BASELINE p50_ms=%.6f p95_ms=%.6f "
           "min_ms=%.6f gpu_p50_ms=%.6f gpu_p95_ms=%.6f gpu_min_ms=%.6f "
           "max_abs=%.9g\n",
           bh.p50, bh.p95, bh.min, bg.p50, bg.p95, bg.min, base_err);
    printf("Q5_Q8K_PACKED_WEIGHT_WORDS_EXPERIMENT p50_ms=%.6f p95_ms=%.6f "
           "min_ms=%.6f gpu_p50_ms=%.6f gpu_p95_ms=%.6f gpu_min_ms=%.6f "
           "max_abs=%.9g\n",
           wh.p50, wh.p95, wh.min, wg.p50, wg.p95, wg.min, words_err);
    const int correct = finite && base_err <= 1e-3 && words_err <= 1e-3 &&
                        max_diff <= 1e-3;
    printf("Q5_Q8K_PACKED_WEIGHT_WORDS_RESULT %s correct=%s finite=%s "
           "base_max_abs=%.9g experiment_max_abs=%.9g max_diff=%.9g "
           "gpu_p50_ratio=%.6f gpu_p95_ratio=%.6f\n",
           correct && wg.p50 < bg.p50 ? "WIN" : "LOSS",
           correct ? "yes" : "no", finite ? "yes" : "no", base_err,
           words_err, max_diff, wg.p50 / bg.p50, wg.p95 / bg.p95);
    ok = correct;

cleanup:
    iq4_timestamp_pool_destroy(&timestamps);
    free(expected);
    ds4_gpu_tensor_free(out_words);
    ds4_gpu_tensor_free(out_base);
    ds4_gpu_tensor_free(x);
    free(model);
    return ok;
}

/* ------------------------------------------------------------------------
 * Token-tiled Q5_K x Q8_K GEMM island (P0 of AUDIT-2026-09-12).
 *
 * Baseline: production vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w
 * (one workgroup per 4 rows x 1 token; weight-block decode per token).
 * Candidate: vk_matvec_q5_k_q8_k_dp4_rows4_toktile (same arithmetic and
 * subgroupClusteredAdd tree, but 4 rows x QWEN_Q5_TM tokens per workgroup
 * and the group sum taken from the canonical Q8_K bsums).
 * ------------------------------------------------------------------------ */

static void fill_q5_q8k_toktile_fixture(void *model, uint32_t in_dim,
                                        uint32_t out_dim, ds4_gpu_tensor *x,
                                        uint32_t n_tok, double *expected) {
    const uint32_t blocks = in_dim / 256u;
    const uint64_t weight_bytes = (uint64_t)out_dim * blocks * 176u;
    uint8_t *xb = ds4_gpu_tensor_contents(x);
    memset(model, 0, (size_t)weight_bytes);
    memset(xb, 0, (size_t)((uint64_t)n_tok * blocks * 292u));

    for (uint32_t tok = 0; tok < n_tok; tok++) {
        for (uint32_t block = 0; block < blocks; block++) {
            uint8_t *xp = xb + ((uint64_t)tok * blocks + block) * 292u;
            const float xd = 1.0f;
            memcpy(xp, &xd, sizeof(xd));
            int8_t *xq = (int8_t *)(xp + 4u);
            int16_t *bs = (int16_t *)(xp + 4u + 256u);
            for (uint32_t j = 0; j < 16u; j++) {
                int sum = 0;
                for (uint32_t i = 0; i < 16u; i++) {
                    const int8_t v = (int8_t)(((tok * 7u + block * 5u +
                                      j * 16u + i) % 15u) - 7);
                    xq[j * 16u + i] = v;
                    sum += v;
                }
                bs[j] = (int16_t)sum;
            }
        }
    }

    for (uint32_t row = 0; row < out_dim; row++) {
        for (uint32_t block = 0; block < blocks; block++) {
            uint8_t *p = (uint8_t *)model +
                         ((uint64_t)row * blocks + block) * 176u;
            p[0] = 0x00; p[1] = 0x3c; /* d=1 */
            p[2] = 0x00; p[3] = 0x38; /* dmin=0.5 */
            for (uint32_t g = 0; g < 4u; g++) {
                p[4u + g] = (uint8_t)((g % 7u) + 1u);
                p[8u + g] = (uint8_t)((g % 5u) + 1u);
                p[12u + g] = (uint8_t)((((g + 2u) % 7u) << 4u) |
                                       (((g + 3u) % 5u)));
            }
            for (uint32_t pos = 0; pos < 32u; pos++)
                p[16u + pos] = (uint8_t)(0x5au + row * 13u +
                                           block * 7u + pos * 11u);
            for (uint32_t q = 0; q < 128u; q++)
                p[48u + q] = (uint8_t)(0x31u + row * 17u +
                                        block * 19u + q * 9u);
        }
    }

    for (uint32_t tok = 0; tok < n_tok; tok++) {
        for (uint32_t row = 0; row < out_dim; row++) {
            double sum = 0.0;
            for (uint32_t block = 0; block < blocks; block++) {
                const uint8_t *p = (const uint8_t *)model +
                                   ((uint64_t)row * blocks + block) * 176u;
                const uint8_t *xp = xb +
                                    ((uint64_t)tok * blocks + block) * 292u;
                const int8_t *xq = (const int8_t *)(xp + 4u);
                const int16_t *bs = (const int16_t *)(xp + 4u + 256u);
                for (uint32_t group = 0; group < 8u; group++) {
                    uint32_t sc, mn;
                    if (group < 4u) {
                        sc = (uint32_t)(p[4u + group] & 63u);
                        mn = (uint32_t)(p[8u + group] & 63u);
                    } else {
                        sc = (uint32_t)(p[12u + group - 4u] & 15u) |
                             ((uint32_t)(p[4u + group - 4u] >> 6u) << 4u);
                        mn = (uint32_t)(p[12u + group - 4u] >> 4u) |
                             ((uint32_t)(p[8u + group - 4u] >> 6u) << 4u);
                    }
                    const uint32_t ql_base = (group >> 1u) * 32u;
                    const uint32_t q_shift = (group & 1u) * 4u;
                    int dot = 0;
                    for (uint32_t pos = 0; pos < 32u; pos++) {
                        const uint32_t q4 =
                            (p[48u + ql_base + pos] >> q_shift) & 15u;
                        const uint32_t q5 = q4 +
                            (((uint32_t)p[16u + pos] >> group) & 1u) * 16u;
                        dot += (int)q5 * (int)xq[group * 32u + pos];
                    }
                    const int xsum = (int)bs[2u * group] +
                                     (int)bs[2u * group + 1u];
                    /* d=1.0, dmin=0.5 in this fixture. */
                    sum += ((double)sc * (double)dot -
                            0.5 * (double)mn * (double)xsum);
                }
            }
            expected[(size_t)tok * out_dim + row] = sum;
        }
    }
}

static int q5_q8_toktile_direct_dispatch(VkPipeline pipeline, void *model,
                                         ds4_gpu_tensor *x,
                                         ds4_gpu_tensor *out,
                                         uint32_t in_dim, uint32_t out_dim,
                                         uint32_t n_tok, uint32_t tm) {
    if (!pipeline || !model || !x || !out || tm == 0u) return 0;
    q5_q8_direct_pc pc = {
        .w = ds4_vk_addr_of(model),
        .x = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
        .dst = ds4_vk_addr_of(ds4_gpu_tensor_contents(out)),
        .in_dim = in_dim,
        .out_dim = out_dim,
        .n_tok = n_tok,
        .pad = 0,
    };
    if (!pc.w || !pc.x || !pc.dst) return 0;
    return ds4_vk_dispatch(pipeline, &pc, sizeof(pc),
                           (out_dim + 3u) / 4u, (n_tok + tm - 1u) / tm, 1);
}

static int bench_q5_q8k_toktile(void) {
    const uint32_t in_dim = 2560u;
    const uint32_t out_dim = 10240u;
    const uint32_t blocks = in_dim / 256u;
    uint32_t tm = 16u;
    {
        const char *tm_env = getenv("DS4_QWEN_Q5_TOKTILE_TM");
        if (tm_env && tm_env[0]) {
            const long v = strtol(tm_env, NULL, 10);
            if (v >= 1 && v <= 128) tm = (uint32_t)v;
        }
    }
    const uint32_t sizes[] = {16u, 32u, 64u, 128u, 256u, 512u, 1024u};
    const uint32_t n_sizes = (uint32_t)(sizeof(sizes) / sizeof(sizes[0]));
    const uint64_t weight_bytes = (uint64_t)out_dim * blocks * 176u;
    const int total = N_ITER + N_WARMUP;
    void *model = NULL;
    int ok = 1;

    if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 || !model) {
        fprintf(stderr, "Q5 toktile bench: model allocation failed\n");
        return 0;
    }
    memset(model, 0, (size_t)weight_bytes);
    {
        ds4_gpu_tensor *x0 = ds4_gpu_tensor_alloc(
            (uint64_t)16u * blocks * 292u);
        double *e0 = calloc((size_t)16u * out_dim, sizeof(*e0));
        if (!x0 || !e0) {
            fprintf(stderr, "Q5 toktile bench: warm fixture failed\n");
            ds4_gpu_tensor_free(x0);
            free(e0);
            free(model);
            return 0;
        }
        fill_q5_q8k_toktile_fixture(model, in_dim, out_dim, x0, 16u, e0);
        ds4_gpu_tensor_free(x0);
        free(e0);
    }
    if (!ds4_gpu_set_model_map(model, weight_bytes)) {
        fprintf(stderr, "Q5 toktile bench: model registration failed\n");
        free(model);
        return 0;
    }
    VkPipeline base = ds4_vk_pipeline_get_named(
        vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv,
        vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv_len, NULL,
        "Q5_Q8K_TOKTILE_PRODUCTION");
    uint32_t tm_data = tm;
    VkSpecializationMapEntry tm_me = { .constantID = 0, .offset = 0,
                                       .size = sizeof(tm_data) };
    VkSpecializationInfo tm_spec = { .mapEntryCount = 1,
                                     .pMapEntries = &tm_me,
                                     .dataSize = sizeof(tm_data),
                                     .pData = &tm_data };
    VkPipeline tile = ds4_vk_pipeline_get_named(
        vk_matvec_q5_k_q8_k_dp4_rows4_toktile_spv,
        vk_matvec_q5_k_q8_k_dp4_rows4_toktile_spv_len, &tm_spec,
        "Q5_Q8K_TOKTILE_CANDIDATE");
    if (!base || !tile) {
        fprintf(stderr, "Q5 toktile bench: pipeline creation failed\n");
        free(model);
        return 0;
    }

    for (uint32_t si = 0; si < n_sizes && ok; si++) {
        const uint32_t n_tok = sizes[si];
        const uint64_t x_bytes = (uint64_t)n_tok * blocks * 292u;
        const uint64_t out_bytes = (uint64_t)n_tok * out_dim * sizeof(float);
        ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(x_bytes);
        ds4_gpu_tensor *out_base = ds4_gpu_tensor_alloc(out_bytes);
        ds4_gpu_tensor *out_tile = ds4_gpu_tensor_alloc(out_bytes);
        double *expected = calloc((size_t)n_tok * out_dim,
                                  sizeof(*expected));
        iq4_timestamp_pool timestamps = {0};
        double base_gpu[64] = {0}, tile_gpu[64] = {0};
        if (!x || !out_base || !out_tile || !expected) {
            fprintf(stderr, "Q5 toktile bench: tensor allocation failed\n");
            ok = 0;
            goto size_cleanup;
        }
        fill_q5_q8k_toktile_fixture(model, in_dim, out_dim, x, n_tok,
                                    expected);
        memset(ds4_gpu_tensor_contents(out_base), 0, (size_t)out_bytes);
        memset(ds4_gpu_tensor_contents(out_tile), 0, (size_t)out_bytes);
        ds4_vk_note_host_write();
        if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(2 * total))) {
            fprintf(stderr, "Q5 toktile bench: timestamp pool failed\n");
            ok = 0;
            goto size_cleanup;
        }
        for (int it = 0; it < total && ok; it++) {
            const uint32_t sample = it >= N_WARMUP
                ? (uint32_t)(it - N_WARMUP) : 0u;
            for (uint32_t variant = 0; variant < 2u; variant++) {
                const int began = ds4_gpu_begin_commands();
                VkCommandBuffer cb = ds4_vk_target_cb();
                const uint32_t pair = variant == 0u
                    ? (uint32_t)it : (uint32_t)(total + it);
                int dispatched = 0;
                if (began && cb) {
                    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                         timestamps.pool, pair * 2u);
                    dispatched = variant == 0u
                        ? q5_q8_direct_dispatch(base, model, x, out_base,
                                                in_dim, out_dim, n_tok)
                        : q5_q8_toktile_direct_dispatch(tile, model, x,
                                                        out_tile, in_dim,
                                                        out_dim, n_tok, tm);
                    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                         timestamps.pool, pair * 2u + 1u);
                }
                const int ended = began ? ds4_gpu_end_commands() : 0;
                double gpu_ms = 0.0;
                if (!began || !cb || !dispatched || !ended ||
                    !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                    fprintf(stderr,
                            "Q5 toktile bench: dispatch failed n_tok=%u variant=%u\n",
                            n_tok, variant);
                    ok = 0;
                    break;
                }
                if (it >= N_WARMUP) {
                    if (variant == 0u) base_gpu[sample] = gpu_ms;
                    else tile_gpu[sample] = gpu_ms;
                }
            }
        }
        if (ok) {
            const float *bo = ds4_gpu_tensor_contents(out_base);
            const float *to = ds4_gpu_tensor_contents(out_tile);
            double max_diff = 0.0, base_err = 0.0, tile_err = 0.0;
            int finite = 1;
            for (size_t i = 0; i < (size_t)n_tok * out_dim; i++) {
                if (!isfinite(bo[i]) || !isfinite(to[i])) finite = 0;
                const double de = fabs((double)bo[i] - (double)to[i]);
                const double be = fabs((double)bo[i] - expected[i]);
                const double te = fabs((double)to[i] - expected[i]);
                if (de > max_diff) max_diff = de;
                if (be > base_err) base_err = be;
                if (te > tile_err) tile_err = te;
            }
            const sample_summary bg = summarize_samples(base_gpu, N_ITER);
            const sample_summary tg = summarize_samples(tile_gpu, N_ITER);
            const double macs = (double)n_tok * out_dim * in_dim;
            printf("Q5_Q8K_TOKTILE n_tok=%u tm=%u base_p50_ms=%.4f "
                   "tile_p50_ms=%.4f speedup=%.3f "
                   "base_GMACs=%.1f tile_GMACs=%.1f "
                   "max_diff=%.9g base_err=%.9g tile_err=%.9g finite=%s\n",
                   n_tok, tm, bg.p50, tg.p50, bg.p50 / tg.p50,
                   macs / (bg.p50 / 1000.0) / 1e9,
                   macs / (tg.p50 / 1000.0) / 1e9,
                   max_diff, base_err, tile_err, finite ? "yes" : "no");
            printf("Q5_Q8K_TOKTILE_DBG bo0=%.1f to0=%.1f exp0=%.1f "
                   "bo1=%.1f exp1=%.1f bo_od=%.1f exp_od=%.1f\n",
                   (double)bo[0], (double)to[0], expected[0],
                   (double)bo[1], expected[1],
                   (double)bo[out_dim], expected[out_dim]);
            if (!finite || max_diff > 0.0) ok = 0;
        }
    size_cleanup:
        iq4_timestamp_pool_destroy(&timestamps);
        free(expected);
        ds4_gpu_tensor_free(out_tile);
        ds4_gpu_tensor_free(out_base);
        ds4_gpu_tensor_free(x);
    }
    free(model);
    return ok;
}

/* ------------------------------------------------------------------------
 * Token-tiled F32 router GEMM island (backlog #1 of the 2026-09-12 prefill
 * campaign).
 *
 * Baseline: vk_matvec_f32_rows4 (one workgroup per output row x 4 tokens,
 * LDS weight staging; the router production path before this campaign).
 * Candidate: vk_matvec_f32_toktile (4 rows x TM tokens per workgroup, one
 * weight vec4 load per token tile).  Both keep the same per-lane K order and
 * the same subgroupAdd(32) reduction tree, so max_diff against the baseline
 * must be exactly 0.  The fixture uses small integers, so the sum is also
 * order-independent and the CPU double reference has zero error.
 *
 * Selected by DS4_QWEN_ROUTER_F32_TOKTILE_BENCH_ONLY=1; the optional
 * DS4_QWEN_ROUTER_F32_TM=N runs a single TM instead of the {8,16,32,64}
 * sweep.
 * ------------------------------------------------------------------------ */

static void fill_f32_router_fixture(void *model, uint32_t in_dim,
                                    uint32_t out_dim, ds4_gpu_tensor *x,
                                    uint32_t n_tok, double *expected) {
    float *wb = (float *)model;
    float *xb = (float *)ds4_gpu_tensor_contents(x);
    for (uint32_t row = 0; row < out_dim; row++) {
        for (uint32_t k = 0; k < in_dim; k++)
            wb[(size_t)row * in_dim + k] =
                (float)(int)((row * 7u + k * 3u) % 5u) - 2.0f;
    }
    for (uint32_t tok = 0; tok < n_tok; tok++) {
        for (uint32_t k = 0; k < in_dim; k++)
            xb[(size_t)tok * in_dim + k] =
                (float)(int)((tok * 11u + k * 5u) % 3u) - 1.0f;
    }
    if (expected) {
        for (uint32_t tok = 0; tok < n_tok; tok++) {
            for (uint32_t row = 0; row < out_dim; row++) {
                double sum = 0.0;
                for (uint32_t k = 0; k < in_dim; k++)
                    sum += (double)wb[(size_t)row * in_dim + k] *
                           (double)xb[(size_t)tok * in_dim + k];
                expected[(size_t)tok * out_dim + row] = sum;
            }
        }
    }
}

typedef struct {
    uint64_t w, x, dst;
    uint32_t in_dim, out_dim, n_tok, pad;
} f32_direct_pc;

_Static_assert(sizeof(f32_direct_pc) == 40,
               "F32 direct push constants must remain 40 bytes");

static int f32_router_direct_dispatch(VkPipeline pipeline, void *model,
                                      ds4_gpu_tensor *x, ds4_gpu_tensor *out,
                                      uint32_t in_dim, uint32_t out_dim,
                                      uint32_t n_tok, uint32_t tiled_tm,
                                      uint32_t tiled_r) {
    if (!pipeline || !model || !x || !out) return 0;
    f32_direct_pc pc = {
        .w = ds4_vk_addr_of(model),
        .x = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
        .dst = ds4_vk_addr_of(ds4_gpu_tensor_contents(out)),
        .in_dim = in_dim,
        .out_dim = out_dim,
        .n_tok = n_tok,
        .pad = 0,
    };
    if (!pc.w || !pc.x || !pc.dst) return 0;
    const uint32_t gx = tiled_tm
        ? (out_dim + 4u * tiled_r - 1u) / (4u * tiled_r)
        : out_dim;
    const uint32_t gy = tiled_tm ? (n_tok + tiled_tm - 1u) / tiled_tm
                                 : (n_tok + 3u) / 4u;
    return ds4_vk_dispatch(pipeline, &pc, sizeof(pc), gx, gy, 1);
}

#define F32_ROUTER_MAX_VARIANTS 16u

static int bench_f32_router_toktile(void) {
    const uint32_t in_dim = 2560u;
    const uint32_t out_dim = 512u;
    const uint32_t sizes[] = {16u, 32u, 64u, 128u, 256u, 512u};
    const uint32_t n_sizes = (uint32_t)(sizeof(sizes) / sizeof(sizes[0]));
    /* (R, TM, LDS_X) sweep: acc = R*TM registers per lane.  R=1 measures
     * the pure token tiling, larger R adds activation reuse across rows and
     * LDS_X stages the activation tile once per workgroup. */
    uint32_t pairs[F32_ROUTER_MAX_VARIANTS][3] = {
        {1u, 16u, 0u}, {1u, 32u, 0u}, {2u, 16u, 0u}, {2u, 32u, 0u},
        {4u, 8u, 0u},  {4u, 16u, 0u}, {8u, 8u, 0u},  {8u, 16u, 0u},
        {1u, 16u, 1u}, {1u, 32u, 1u}, {2u, 16u, 1u}, {2u, 32u, 1u},
        {4u, 8u, 1u},  {4u, 16u, 1u}, {8u, 8u, 1u},  {8u, 16u, 1u},
    };
    uint32_t n_pairs = 16u;
    {
        const char *r_env = getenv("DS4_QWEN_ROUTER_F32_R");
        const char *tm_env = getenv("DS4_QWEN_ROUTER_F32_TM");
        if (r_env && r_env[0] && tm_env && tm_env[0]) {
            const long rv = strtol(r_env, NULL, 10);
            const long tv = strtol(tm_env, NULL, 10);
            if (rv >= 1 && rv <= 16 && tv >= 1 && tv <= 128) {
                const char *lds_env = getenv("DS4_QWEN_ROUTER_F32_LDS");
                pairs[0][0] = (uint32_t)rv;
                pairs[0][1] = (uint32_t)tv;
                pairs[0][2] = lds_env && lds_env[0] && lds_env[0] != '0'
                    ? 1u : 0u;
                n_pairs = 1u;
            }
        }
    }
    const uint64_t weight_bytes = (uint64_t)out_dim * in_dim * sizeof(float);
    const int total = N_ITER + N_WARMUP;
    void *model = NULL;
    int ok = 1;

    if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 || !model) {
        fprintf(stderr, "F32 router bench: model allocation failed\n");
        return 0;
    }
    memset(model, 0, (size_t)weight_bytes);
    {
        ds4_gpu_tensor *x0 = ds4_gpu_tensor_alloc(
            (uint64_t)16u * in_dim * sizeof(float));
        if (!x0) {
            fprintf(stderr, "F32 router bench: warm fixture failed\n");
            free(model);
            return 0;
        }
        fill_f32_router_fixture(model, in_dim, out_dim, x0, 16u, NULL);
        ds4_gpu_tensor_free(x0);
    }
    if (!ds4_gpu_set_model_map(model, weight_bytes)) {
        fprintf(stderr, "F32 router bench: model registration failed\n");
        free(model);
        return 0;
    }
    VkPipeline base = ds4_vk_pipeline_get_named(
        vk_matvec_f32_rows4_spv, vk_matvec_f32_rows4_spv_len, NULL,
        "F32_ROUTER_ROWS4");
    VkPipeline tile[F32_ROUTER_MAX_VARIANTS] = {0};
    for (uint32_t v = 0; v < n_pairs; v++) {
        uint32_t spec_data[3] = { pairs[v][1], pairs[v][0], pairs[v][2] };
        VkSpecializationMapEntry me[3] = {
            { .constantID = 0, .offset = 0, .size = sizeof(uint32_t) },
            { .constantID = 1, .offset = sizeof(uint32_t),
              .size = sizeof(uint32_t) },
            { .constantID = 2, .offset = 2u * sizeof(uint32_t),
              .size = sizeof(uint32_t) },
        };
        VkSpecializationInfo spec = { .mapEntryCount = 3, .pMapEntries = me,
                                      .dataSize = sizeof(spec_data),
                                      .pData = spec_data };
        tile[v] = ds4_vk_pipeline_get_named(
            vk_matvec_f32_toktile_spv, vk_matvec_f32_toktile_spv_len, &spec,
            "F32_ROUTER_TOKTILE");
    }
    if (!base) {
        fprintf(stderr, "F32 router bench: pipeline creation failed\n");
        free(model);
        return 0;
    }

    for (uint32_t si = 0; si < n_sizes && ok; si++) {
        const uint32_t n_tok = sizes[si];
        const uint64_t x_bytes = (uint64_t)n_tok * in_dim * sizeof(float);
        const uint64_t out_bytes = (uint64_t)n_tok * out_dim * sizeof(float);
        ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(x_bytes);
        ds4_gpu_tensor *out_base = ds4_gpu_tensor_alloc(out_bytes);
        ds4_gpu_tensor *out_tile[F32_ROUTER_MAX_VARIANTS] = {0};
        double *expected = calloc((size_t)n_tok * out_dim, sizeof(*expected));
        iq4_timestamp_pool timestamps = {0};
        double base_gpu[64] = {0};
        double tile_gpu[F32_ROUTER_MAX_VARIANTS][64];
        memset(tile_gpu, 0, sizeof(tile_gpu));
        if (!x || !out_base || !expected) {
            fprintf(stderr, "F32 router bench: tensor allocation failed\n");
            ok = 0;
            goto size_cleanup;
        }
        for (uint32_t v = 0; v < n_pairs; v++) {
            out_tile[v] = ds4_gpu_tensor_alloc(out_bytes);
            if (!out_tile[v]) {
                fprintf(stderr, "F32 router bench: tensor allocation failed\n");
                ok = 0;
                goto size_cleanup;
            }
        }
        fill_f32_router_fixture(model, in_dim, out_dim, x, n_tok, expected);
        memset(ds4_gpu_tensor_contents(out_base), 0, (size_t)out_bytes);
        for (uint32_t v = 0; v < n_pairs; v++)
            memset(ds4_gpu_tensor_contents(out_tile[v]), 0,
                   (size_t)out_bytes);
        ds4_vk_note_host_write();
        if (!iq4_timestamp_pool_init(
                &timestamps,
                (uint32_t)(total * (1u + n_pairs)))) {
            fprintf(stderr, "F32 router bench: timestamp pool failed\n");
            ok = 0;
            goto size_cleanup;
        }
        for (int it = 0; it < total && ok; it++) {
            const uint32_t sample = it >= N_WARMUP
                ? (uint32_t)(it - N_WARMUP) : 0u;
            for (uint32_t variant = 0; variant <= n_pairs; variant++) {
                const int began = ds4_gpu_begin_commands();
                VkCommandBuffer cb = ds4_vk_target_cb();
                const uint32_t pair = variant * (uint32_t)total + (uint32_t)it;
                int dispatched = 0;
                if (began && cb) {
                    vkCmdWriteTimestamp2(cb,
                                         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                         timestamps.pool, pair * 2u);
                    dispatched = variant == 0u
                        ? f32_router_direct_dispatch(base, model, x, out_base,
                                                     in_dim, out_dim, n_tok,
                                                     0u, 0u)
                        : f32_router_direct_dispatch(tile[variant - 1u],
                                                     model, x,
                                                     out_tile[variant - 1u],
                                                     in_dim, out_dim, n_tok,
                                                     pairs[variant - 1u][1],
                                                     pairs[variant - 1u][0]);
                    vkCmdWriteTimestamp2(cb,
                                         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                         timestamps.pool, pair * 2u + 1u);
                }
                const int ended = began ? ds4_gpu_end_commands() : 0;
                double gpu_ms = 0.0;
                if (!began || !cb || !dispatched || !ended ||
                    !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                    fprintf(stderr,
                            "F32 router bench: dispatch failed n_tok=%u "
                            "variant=%u\n", n_tok, variant);
                    ok = 0;
                    break;
                }
                if (it >= N_WARMUP) {
                    if (variant == 0u) base_gpu[sample] = gpu_ms;
                    else tile_gpu[variant - 1u][sample] = gpu_ms;
                }
            }
        }
        if (ok) {
            const float *bo = ds4_gpu_tensor_contents(out_base);
            const sample_summary bg = summarize_samples(base_gpu, N_ITER);
            for (uint32_t v = 0; v < n_pairs; v++) {
                const float *to = ds4_gpu_tensor_contents(out_tile[v]);
                double max_diff = 0.0, base_err = 0.0, tile_err = 0.0;
                int finite = 1;
                for (size_t i = 0; i < (size_t)n_tok * out_dim; i++) {
                    if (!isfinite(bo[i]) || !isfinite(to[i])) finite = 0;
                    const double de = fabs((double)bo[i] - (double)to[i]);
                    const double be = fabs((double)bo[i] - expected[i]);
                    const double te = fabs((double)to[i] - expected[i]);
                    if (de > max_diff) max_diff = de;
                    if (be > base_err) base_err = be;
                    if (te > tile_err) tile_err = te;
                }
                const sample_summary tg =
                    summarize_samples(tile_gpu[v], N_ITER);
                const double macs = (double)n_tok * out_dim * in_dim;
                printf("F32_ROUTER_TOKTILE n_tok=%u r=%u tm=%u lds=%u "
                       "base_p50_ms=%.4f tile_p50_ms=%.4f speedup=%.3f "
                       "base_GMACs=%.1f tile_GMACs=%.1f max_diff=%.9g "
                       "base_err=%.9g tile_err=%.9g finite=%s\n",
                       n_tok, pairs[v][0], pairs[v][1], pairs[v][2],
                       bg.p50, tg.p50,
                       bg.p50 / tg.p50,
                       macs / (bg.p50 / 1000.0) / 1e9,
                       macs / (tg.p50 / 1000.0) / 1e9,
                       max_diff, base_err, tile_err, finite ? "yes" : "no");
                if (!finite || max_diff > 0.0) ok = 0;
            }
        }
    size_cleanup:
        iq4_timestamp_pool_destroy(&timestamps);
        free(expected);
        for (uint32_t v = 0; v < n_pairs; v++)
            ds4_gpu_tensor_free(out_tile[v]);
        ds4_gpu_tensor_free(out_base);
        ds4_gpu_tensor_free(x);
    }
    free(model);
    return ok;
}

/* ------------------------------------------------------------------------
 * Q8_0 token-tiled GEMM island (HC follow-up).
 *
 * Baseline: production vk_matvec_q8_0_tiled (2 rows x 32 tokens per wave).
 * Candidate: vk_matvec_q8_0_toktile with a (RR, TR) register tile and the
 * activation vec4s held in registers across rows.  Same per-lane Q8_0 block
 * mapping, same 8-term sumq order, same subgroupAdd tree, so max_diff must
 * be exactly 0.  Fixture: weight scales d=1 and small integer weights /
 * activations, so the exact sum is order-independent and the CPU reference
 * has zero error.
 *
 * Shapes are the two HC projections [10240 -> 320] and [320 -> 10240];
 * selected by DS4_QWEN_HC_Q8_TOKTILE_BENCH_ONLY=1.  The optional
 * DS4_QWEN_Q8_TOKTILE_RR / _TR envs run a single (RR, TR) instead of the
 * sweep.
 * ------------------------------------------------------------------------ */

static void fill_q8_0_toktile_fixture(void *model, uint32_t in_dim,
                                      uint32_t out_dim, ds4_gpu_tensor *x,
                                      uint32_t n_tok, double *expected) {
    const uint32_t blocks = in_dim / 32u;
    const uint64_t weight_bytes = (uint64_t)out_dim * blocks * 34u;
    uint8_t *wb = (uint8_t *)model;
    float *xb = (float *)ds4_gpu_tensor_contents(x);
    memset(wb, 0, (size_t)weight_bytes);
    for (uint32_t row = 0; row < out_dim; row++) {
        for (uint32_t b = 0; b < blocks; b++) {
            uint8_t *p = wb + ((uint64_t)row * blocks + b) * 34u;
            const uint16_t d = 0x3c00u; /* f16 1.0 */
            memcpy(p, &d, sizeof(d));
            for (uint32_t i = 0; i < 32u; i++)
                p[2u + i] = (uint8_t)(int8_t)
                    ((int)((row * 7u + b * 5u + i * 3u) % 5u) - 2);
        }
    }
    for (uint32_t tok = 0; tok < n_tok; tok++) {
        for (uint32_t k = 0; k < in_dim; k++)
            xb[(size_t)tok * in_dim + k] =
                (float)(int)((tok * 11u + k * 5u) % 3u) - 1.0f;
    }
    if (expected) {
        for (uint32_t tok = 0; tok < n_tok; tok++) {
            for (uint32_t row = 0; row < out_dim; row++) {
                double sum = 0.0;
                for (uint32_t b = 0; b < blocks; b++) {
                    const uint8_t *p = wb +
                        ((uint64_t)row * blocks + b) * 34u;
                    for (uint32_t i = 0; i < 32u; i++)
                        sum += (double)(int8_t)p[2u + i] *
                               (double)xb[(size_t)tok * in_dim +
                                          b * 32u + i];
                }
                expected[(size_t)tok * out_dim + row] = sum;
            }
        }
    }
}

typedef struct {
    uint64_t w, w_raw, x, dst;
    uint32_t ne00, ne01, n_tok, pad;
} q8_direct_pc;

_Static_assert(sizeof(q8_direct_pc) == 48,
               "Q8_0 direct push constants must remain 48 bytes");

static int q8_toktile_direct_dispatch(VkPipeline pipeline, void *model,
                                      ds4_gpu_tensor *x, ds4_gpu_tensor *out,
                                      uint32_t in_dim, uint32_t out_dim,
                                      uint32_t n_tok, uint32_t rr,
                                      uint32_t tr, int production_tiled) {
    if (!pipeline || !model || !x || !out) return 0;
    if (!production_tiled && (rr == 0u || tr == 0u)) return 0;
    q8_direct_pc pc = {
        .w = ds4_vk_addr_of(model),
        .w_raw = ds4_vk_addr_of(model),
        .x = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
        .dst = ds4_vk_addr_of(ds4_gpu_tensor_contents(out)),
        .ne00 = in_dim,
        .ne01 = out_dim,
        .n_tok = n_tok,
        .pad = 0,
    };
    if (!pc.w || !pc.x || !pc.dst) return 0;
    const uint32_t gx = production_tiled ? (out_dim + 1u) / 2u
                                         : (out_dim + rr - 1u) / rr;
    const uint32_t gy = production_tiled ? (n_tok + 31u) / 32u
                                         : (n_tok + tr - 1u) / tr;
    return ds4_vk_dispatch(pipeline, &pc, sizeof(pc), gx, gy, 1);
}

#define Q8_TOKTILE_MAX_VARIANTS 8u

static int bench_q8_0_hc_toktile(void) {
    const struct { uint32_t in_dim, out_dim; const char *name; } shapes[3] = {
        { 10240u, 320u, "down" },
        { 320u, 10240u, "up" },
        { 640u, 2560u, "shared" },
    };
    const uint32_t sizes[] = {128u, 256u, 512u};
    const uint32_t n_sizes = (uint32_t)(sizeof(sizes) / sizeof(sizes[0]));
    uint32_t pairs[Q8_TOKTILE_MAX_VARIANTS][2] = {
        {3u, 16u}, {3u, 12u}, {3u, 20u}, {3u, 24u},
        {2u, 24u}, {4u, 20u}, {5u, 12u}, {2u, 20u},
    };
    uint32_t n_pairs = Q8_TOKTILE_MAX_VARIANTS;
    {
        const char *rr_env = getenv("DS4_QWEN_Q8_TOKTILE_RR");
        const char *tr_env = getenv("DS4_QWEN_Q8_TOKTILE_TR");
        if (rr_env && rr_env[0] && tr_env && tr_env[0]) {
            const long rv = strtol(rr_env, NULL, 10);
            const long tv = strtol(tr_env, NULL, 10);
            if (rv >= 1 && rv <= 64 && tv >= 1 && tv <= 64) {
                pairs[0][0] = (uint32_t)rv;
                pairs[0][1] = (uint32_t)tv;
                n_pairs = 1u;
            }
        }
    }
    const int total = N_ITER + N_WARMUP;
    int ok = 1;

    VkPipeline base = ds4_vk_pipeline_get_named(
        vk_matvec_q8_0_tiled_spv, vk_matvec_q8_0_tiled_spv_len, NULL,
        "Q8_0_TILED_PRODUCTION");
    VkPipeline tile[Q8_TOKTILE_MAX_VARIANTS] = {0};
    for (uint32_t v = 0; v < n_pairs; v++) {
        uint32_t spec_data[2] = { pairs[v][1], pairs[v][0] };
        VkSpecializationMapEntry me[2] = {
            { .constantID = 0, .offset = 0, .size = sizeof(uint32_t) },
            { .constantID = 1, .offset = sizeof(uint32_t),
              .size = sizeof(uint32_t) },
        };
        VkSpecializationInfo spec = { .mapEntryCount = 2, .pMapEntries = me,
                                      .dataSize = sizeof(spec_data),
                                      .pData = spec_data };
        tile[v] = ds4_vk_pipeline_get_named(
            vk_matvec_q8_0_toktile_spv, vk_matvec_q8_0_toktile_spv_len,
            &spec, "Q8_0_TOKTILE");
    }
    if (!base) {
        fprintf(stderr, "Q8_0 toktile bench: pipeline creation failed\n");
        return 0;
    }

    for (uint32_t si = 0; si < 3u && ok; si++) {
        const uint32_t in_dim = shapes[si].in_dim;
        const uint32_t out_dim = shapes[si].out_dim;
        const uint32_t blocks = in_dim / 32u;
        const uint64_t weight_bytes = (uint64_t)out_dim * blocks * 34u;
        const uint64_t x_bytes = (uint64_t)512u * in_dim * sizeof(float);
        const uint64_t out_bytes = (uint64_t)512u * out_dim * sizeof(float);
        void *model = NULL;
        if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 ||
            !model) {
            fprintf(stderr, "Q8_0 toktile bench: model allocation failed\n");
            return 0;
        }
        ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(x_bytes);
        ds4_gpu_tensor *out_base = ds4_gpu_tensor_alloc(out_bytes);
        ds4_gpu_tensor *out_tile[Q8_TOKTILE_MAX_VARIANTS] = {0};
        if (!x || !out_base) {
            fprintf(stderr, "Q8_0 toktile bench: warm fixture failed\n");
            free(model);
            ds4_gpu_tensor_free(x);
            ds4_gpu_tensor_free(out_base);
            return 0;
        }
        fill_q8_0_toktile_fixture(model, in_dim, out_dim, x, 512u, NULL);
        ds4_gpu_tensor_free(x);
        ds4_gpu_tensor_free(out_base);
        if (!ds4_gpu_set_model_map(model, weight_bytes)) {
            fprintf(stderr, "Q8_0 toktile bench: model registration failed\n");
            free(model);
            return 0;
        }
        for (uint32_t zi = 0; zi < n_sizes && ok; zi++) {
            const uint32_t n_tok = sizes[zi];
            const uint64_t xb = (uint64_t)n_tok * in_dim * sizeof(float);
            const uint64_t ob = (uint64_t)n_tok * out_dim * sizeof(float);
            x = ds4_gpu_tensor_alloc(xb);
            out_base = ds4_gpu_tensor_alloc(ob);
            double *expected = calloc((size_t)n_tok * out_dim,
                                      sizeof(*expected));
            iq4_timestamp_pool timestamps = {0};
            double base_gpu[64] = {0};
            double tile_gpu[Q8_TOKTILE_MAX_VARIANTS][64];
            memset(tile_gpu, 0, sizeof(tile_gpu));
            if (!x || !out_base || !expected) {
                fprintf(stderr,
                        "Q8_0 toktile bench: tensor allocation failed\n");
                ok = 0;
                goto size_cleanup;
            }
            for (uint32_t v = 0; v < n_pairs; v++) {
                out_tile[v] = ds4_gpu_tensor_alloc(ob);
                if (!out_tile[v]) ok = 0;
            }
            if (!ok) {
                fprintf(stderr,
                        "Q8_0 toktile bench: tensor allocation failed\n");
                goto size_cleanup;
            }
            fill_q8_0_toktile_fixture(model, in_dim, out_dim, x, n_tok,
                                      expected);
            memset(ds4_gpu_tensor_contents(out_base), 0, (size_t)ob);
            for (uint32_t v = 0; v < n_pairs; v++)
                memset(ds4_gpu_tensor_contents(out_tile[v]), 0, (size_t)ob);
            ds4_vk_note_host_write();
            if (!iq4_timestamp_pool_init(
                    &timestamps, (uint32_t)(total * (1u + n_pairs)))) {
                fprintf(stderr, "Q8_0 toktile bench: timestamp pool failed\n");
                ok = 0;
                goto size_cleanup;
            }
            for (int it = 0; it < total && ok; it++) {
                const uint32_t sample = it >= N_WARMUP
                    ? (uint32_t)(it - N_WARMUP) : 0u;
                for (uint32_t variant = 0; variant <= n_pairs; variant++) {
                    const int began = ds4_gpu_begin_commands();
                    VkCommandBuffer cb = ds4_vk_target_cb();
                    const uint32_t pair =
                        variant * (uint32_t)total + (uint32_t)it;
                    int dispatched = 0;
                    if (began && cb) {
                        vkCmdWriteTimestamp2(
                            cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            timestamps.pool, pair * 2u);
                        dispatched = variant == 0u
                            ? q8_toktile_direct_dispatch(
                                  base, model, x, out_base, in_dim, out_dim,
                                  n_tok, 0u, 0u, 1)
                            : q8_toktile_direct_dispatch(
                                  tile[variant - 1u], model, x,
                                  out_tile[variant - 1u], in_dim, out_dim,
                                  n_tok, pairs[variant - 1u][0],
                                  pairs[variant - 1u][1], 0);
                        vkCmdWriteTimestamp2(
                            cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            timestamps.pool, pair * 2u + 1u);
                    }
                    const int ended = began ? ds4_gpu_end_commands() : 0;
                    double gpu_ms = 0.0;
                    if (!began || !cb || !dispatched || !ended ||
                        !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                        fprintf(stderr,
                                "Q8_0 toktile bench: dispatch failed "
                                "shape=%s n_tok=%u variant=%u\n",
                                shapes[si].name, n_tok, variant);
                        ok = 0;
                        break;
                    }
                    if (it >= N_WARMUP) {
                        if (variant == 0u) base_gpu[sample] = gpu_ms;
                        else tile_gpu[variant - 1u][sample] = gpu_ms;
                    }
                }
            }
            if (ok) {
                const float *bo = ds4_gpu_tensor_contents(out_base);
                const sample_summary bg =
                    summarize_samples(base_gpu, N_ITER);
                for (uint32_t v = 0; v < n_pairs; v++) {
                    const float *to = ds4_gpu_tensor_contents(out_tile[v]);
                    double max_diff = 0.0, base_err = 0.0, tile_err = 0.0;
                    int finite = 1;
                    for (size_t i = 0; i < (size_t)n_tok * out_dim; i++) {
                        if (!isfinite(bo[i]) || !isfinite(to[i])) finite = 0;
                        const double de =
                            fabs((double)bo[i] - (double)to[i]);
                        const double be =
                            fabs((double)bo[i] - expected[i]);
                        const double te =
                            fabs((double)to[i] - expected[i]);
                        if (de > max_diff) max_diff = de;
                        if (be > base_err) base_err = be;
                        if (te > tile_err) tile_err = te;
                    }
                    const sample_summary tg =
                        summarize_samples(tile_gpu[v], N_ITER);
                    const double macs = (double)n_tok * out_dim * in_dim;
                    printf("Q8_0_TOKTILE shape=%s n_tok=%u rr=%u tr=%u "
                           "base_p50_ms=%.4f tile_p50_ms=%.4f speedup=%.3f "
                           "base_GMACs=%.1f tile_GMACs=%.1f max_diff=%.9g "
                           "base_err=%.9g tile_err=%.9g finite=%s\n",
                           shapes[si].name, n_tok, pairs[v][0], pairs[v][1],
                           bg.p50, tg.p50, bg.p50 / tg.p50,
                           macs / (bg.p50 / 1000.0) / 1e9,
                           macs / (tg.p50 / 1000.0) / 1e9,
                           max_diff, base_err, tile_err,
                           finite ? "yes" : "no");
                    if (!finite || max_diff > 0.0) ok = 0;
                }
            }
        size_cleanup:
            iq4_timestamp_pool_destroy(&timestamps);
            free(expected);
            for (uint32_t v = 0; v < n_pairs; v++)
                ds4_gpu_tensor_free(out_tile[v]);
            ds4_gpu_tensor_free(out_base);
            ds4_gpu_tensor_free(x);
        }
        free(model);
    }
    return ok;
}

/* ------------------------------------------------------------------------
 * Compact-activation Q8_0 matmul island (HC follow-up).
 *
 * Baseline: the production pair (reconstruct F32 -> vk_matvec_q8_0_tiled).
 * Candidate: vk_qwen_q8_0_quantize (compact 34 B blocks) followed by
 * vk_matvec_q8_0_q8a, which reconstructs y = q*d16 in registers with the
 * exact expression the reconstruct kernel materializes.  max_diff against
 * the baseline must be exactly 0; activation traffic drops 4x.
 *
 * Shapes are the two HC projections; selected by
 * DS4_QWEN_HC_Q8A_BENCH_ONLY=1.  DS4_QWEN_Q8_TOKTILE_RR / _TR restrict the
 * sweep to one candidate.
 * ------------------------------------------------------------------------ */

typedef struct {
    uint64_t w, xq, dst;
    uint32_t ne00, ne01, n_tok, pad;
} q8a_direct_pc;

_Static_assert(sizeof(q8a_direct_pc) == 40,
               "Q8_0 q8a direct push constants must remain 40 bytes");

static int q8a_direct_dispatch(VkPipeline pipeline, void *model,
                               ds4_gpu_tensor *x, ds4_gpu_tensor *out,
                               uint32_t in_dim, uint32_t out_dim,
                               uint32_t n_tok, uint32_t rr, uint32_t tr) {
    if (!pipeline || !model || !x || !out || rr == 0u || tr == 0u) return 0;
    q8a_direct_pc pc = {
        .w = ds4_vk_addr_of(model),
        .xq = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
        .dst = ds4_vk_addr_of(ds4_gpu_tensor_contents(out)),
        .ne00 = in_dim,
        .ne01 = out_dim,
        .n_tok = n_tok,
        .pad = 0,
    };
    if (!pc.w || !pc.xq || !pc.dst) return 0;
    return ds4_vk_dispatch(pipeline, &pc, sizeof(pc),
                           (out_dim + rr - 1u) / rr,
                           (n_tok + tr - 1u) / tr, 1);
}

static int bench_q8_0_q8act(void) {
    const struct { uint32_t in_dim, out_dim; const char *name; } shapes[3] = {
        { 10240u, 320u, "down" },
        { 320u, 10240u, "up" },
        { 640u, 2560u, "shared" },
    };
    const uint32_t sizes[] = {128u, 256u, 512u};
    const uint32_t n_sizes = (uint32_t)(sizeof(sizes) / sizeof(sizes[0]));
    uint32_t pairs[Q8_TOKTILE_MAX_VARIANTS][2] = {
        {2u, 32u}, {2u, 16u}, {4u, 16u}, {4u, 8u},
        {8u, 8u}, {8u, 4u}, {4u, 32u}, {2u, 64u},
    };
    uint32_t n_pairs = Q8_TOKTILE_MAX_VARIANTS;
    {
        const char *rr_env = getenv("DS4_QWEN_Q8_TOKTILE_RR");
        const char *tr_env = getenv("DS4_QWEN_Q8_TOKTILE_TR");
        if (rr_env && rr_env[0] && tr_env && tr_env[0]) {
            const long rv = strtol(rr_env, NULL, 10);
            const long tv = strtol(tr_env, NULL, 10);
            if (rv >= 1 && rv <= 64 && tv >= 1 && tv <= 64) {
                pairs[0][0] = (uint32_t)rv;
                pairs[0][1] = (uint32_t)tv;
                n_pairs = 1u;
            }
        }
    }
    const int total = N_ITER + N_WARMUP;
    int ok = 1;

    VkPipeline base = ds4_vk_pipeline_get_named(
        vk_matvec_q8_0_tiled_spv, vk_matvec_q8_0_tiled_spv_len, NULL,
        "Q8_0_TILED_PRODUCTION");
    VkPipeline tile[Q8_TOKTILE_MAX_VARIANTS] = {0};
    for (uint32_t v = 0; v < n_pairs; v++) {
        uint32_t spec_data[2] = { pairs[v][1], pairs[v][0] };
        VkSpecializationMapEntry me[2] = {
            { .constantID = 0, .offset = 0, .size = sizeof(uint32_t) },
            { .constantID = 1, .offset = sizeof(uint32_t),
              .size = sizeof(uint32_t) },
        };
        VkSpecializationInfo spec = { .mapEntryCount = 2, .pMapEntries = me,
                                      .dataSize = sizeof(spec_data),
                                      .pData = spec_data };
        tile[v] = ds4_vk_pipeline_get_named(
            vk_matvec_q8_0_q8a_spv, vk_matvec_q8_0_q8a_spv_len, &spec,
            "Q8_0_Q8A");
    }
    if (!base) {
        fprintf(stderr, "Q8_0 q8a bench: pipeline creation failed\n");
        return 0;
    }

    for (uint32_t si = 0; si < 3u && ok; si++) {
        const uint32_t in_dim = shapes[si].in_dim;
        const uint32_t out_dim = shapes[si].out_dim;
        const uint32_t blocks = in_dim / 32u;
        const uint64_t weight_bytes = (uint64_t)out_dim * blocks * 34u;
        void *model = NULL;
        if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 ||
            !model) {
            fprintf(stderr, "Q8_0 q8a bench: model allocation failed\n");
            return 0;
        }
        {
            ds4_gpu_tensor *x0 =
                ds4_gpu_tensor_alloc((uint64_t)512u * in_dim * sizeof(float));
            if (!x0) {
                fprintf(stderr, "Q8_0 q8a bench: warm fixture failed\n");
                free(model);
                return 0;
            }
            fill_q8_0_toktile_fixture(model, in_dim, out_dim, x0, 512u, NULL);
            ds4_gpu_tensor_free(x0);
        }
        if (!ds4_gpu_set_model_map(model, weight_bytes)) {
            fprintf(stderr, "Q8_0 q8a bench: model registration failed\n");
            free(model);
            return 0;
        }
        for (uint32_t zi = 0; zi < n_sizes && ok; zi++) {
            const uint32_t n_tok = sizes[zi];
            const uint64_t xb = (uint64_t)n_tok * in_dim * sizeof(float);
            const uint64_t qb = (uint64_t)n_tok * blocks * 34u;
            const uint64_t ob = (uint64_t)n_tok * out_dim * sizeof(float);
            ds4_gpu_tensor *raw = ds4_gpu_tensor_alloc(xb);
            ds4_gpu_tensor *f32x = ds4_gpu_tensor_alloc(xb);
            ds4_gpu_tensor *q8x = ds4_gpu_tensor_alloc(qb);
            ds4_gpu_tensor *out_base = ds4_gpu_tensor_alloc(ob);
            ds4_gpu_tensor *out_tile[Q8_TOKTILE_MAX_VARIANTS] = {0};
            iq4_timestamp_pool timestamps = {0};
            double base_gpu[64] = {0};
            double tile_gpu[Q8_TOKTILE_MAX_VARIANTS][64];
            memset(tile_gpu, 0, sizeof(tile_gpu));
            if (!raw || !f32x || !q8x || !out_base) {
                fprintf(stderr, "Q8_0 q8a bench: tensor allocation failed\n");
                ok = 0;
                goto q8a_cleanup;
            }
            for (uint32_t v = 0; v < n_pairs; v++) {
                out_tile[v] = ds4_gpu_tensor_alloc(ob);
                if (!out_tile[v]) ok = 0;
            }
            if (!ok) {
                fprintf(stderr, "Q8_0 q8a bench: tensor allocation failed\n");
                goto q8a_cleanup;
            }
            fill_q8_0_toktile_fixture(model, in_dim, out_dim, raw, n_tok,
                                      NULL);
            memset(ds4_gpu_tensor_contents(out_base), 0, (size_t)ob);
            for (uint32_t v = 0; v < n_pairs; v++)
                memset(ds4_gpu_tensor_contents(out_tile[v]), 0, (size_t)ob);
            ds4_vk_note_host_write();
            if (!ds4_gpu_begin_commands() ||
                !ds4_gpu_qwen_quantize_q8_0_tensor(q8x, raw, in_dim, n_tok) ||
                !ds4_gpu_qwen_q8_reconstruct_tensor(f32x, raw,
                                                    n_tok * in_dim) ||
                !ds4_gpu_end_commands()) {
                fprintf(stderr, "Q8_0 q8a bench: activation prep failed\n");
                ok = 0;
                goto q8a_cleanup;
            }
            if (!iq4_timestamp_pool_init(
                    &timestamps, (uint32_t)(total * (1u + n_pairs)))) {
                fprintf(stderr, "Q8_0 q8a bench: timestamp pool failed\n");
                ok = 0;
                goto q8a_cleanup;
            }
            for (int it = 0; it < total && ok; it++) {
                const uint32_t sample = it >= N_WARMUP
                    ? (uint32_t)(it - N_WARMUP) : 0u;
                for (uint32_t variant = 0; variant <= n_pairs; variant++) {
                    const int began = ds4_gpu_begin_commands();
                    VkCommandBuffer cb = ds4_vk_target_cb();
                    const uint32_t pair =
                        variant * (uint32_t)total + (uint32_t)it;
                    int dispatched = 0;
                    if (began && cb) {
                        vkCmdWriteTimestamp2(
                            cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            timestamps.pool, pair * 2u);
                        dispatched = variant == 0u
                            ? q8_toktile_direct_dispatch(
                                  base, model, f32x, out_base, in_dim,
                                  out_dim, n_tok, 0u, 0u, 1)
                            : q8a_direct_dispatch(
                                  tile[variant - 1u], model, q8x,
                                  out_tile[variant - 1u], in_dim, out_dim,
                                  n_tok, pairs[variant - 1u][0],
                                  pairs[variant - 1u][1]);
                        vkCmdWriteTimestamp2(
                            cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            timestamps.pool, pair * 2u + 1u);
                    }
                    const int ended = began ? ds4_gpu_end_commands() : 0;
                    double gpu_ms = 0.0;
                    if (!began || !cb || !dispatched || !ended ||
                        !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                        fprintf(stderr,
                                "Q8_0 q8a bench: dispatch failed "
                                "shape=%s n_tok=%u variant=%u\n",
                                shapes[si].name, n_tok, variant);
                        ok = 0;
                        break;
                    }
                    if (it >= N_WARMUP) {
                        if (variant == 0u) base_gpu[sample] = gpu_ms;
                        else tile_gpu[variant - 1u][sample] = gpu_ms;
                    }
                }
            }
            if (ok) {
                const float *bo = ds4_gpu_tensor_contents(out_base);
                const sample_summary bg =
                    summarize_samples(base_gpu, N_ITER);
                for (uint32_t v = 0; v < n_pairs; v++) {
                    const float *to = ds4_gpu_tensor_contents(out_tile[v]);
                    double max_diff = 0.0;
                    int finite = 1;
                    for (size_t i = 0; i < (size_t)n_tok * out_dim; i++) {
                        if (!isfinite(bo[i]) || !isfinite(to[i])) finite = 0;
                        const double de =
                            fabs((double)bo[i] - (double)to[i]);
                        if (de > max_diff) max_diff = de;
                    }
                    const sample_summary tg =
                        summarize_samples(tile_gpu[v], N_ITER);
                    const double macs = (double)n_tok * out_dim * in_dim;
                    printf("Q8_0_Q8A shape=%s n_tok=%u rr=%u tr=%u "
                           "base_p50_ms=%.4f tile_p50_ms=%.4f speedup=%.3f "
                           "base_GMACs=%.1f tile_GMACs=%.1f max_diff=%.9g "
                           "finite=%s\n",
                           shapes[si].name, n_tok, pairs[v][0], pairs[v][1],
                           bg.p50, tg.p50, bg.p50 / tg.p50,
                           macs / (bg.p50 / 1000.0) / 1e9,
                           macs / (tg.p50 / 1000.0) / 1e9,
                           max_diff, finite ? "yes" : "no");
                    if (!finite || max_diff > 0.0) ok = 0;
                }
            }
        q8a_cleanup:
            iq4_timestamp_pool_destroy(&timestamps);
            for (uint32_t v = 0; v < n_pairs; v++)
                ds4_gpu_tensor_free(out_tile[v]);
            ds4_gpu_tensor_free(out_base);
            ds4_gpu_tensor_free(q8x);
            ds4_gpu_tensor_free(f32x);
            ds4_gpu_tensor_free(raw);
        }
        free(model);
    }
    return ok;
}

static void init_q6_q8k_fixture(void *model, uint64_t weight_bytes) {
    memset(model, 0, (size_t)weight_bytes);
    /* Q6 raw value = low(1) | high(2)<<4, then minus 32 => q=1. */
    for (uint64_t off = 0; off + 210u <= weight_bytes; off += 210u) {
        uint8_t *p = (uint8_t *)model + off;
        memset(p, 0x11, 128u);       /* both Q6 low nibbles = 1 */
        memset(p + 128u, 0xAA, 64u); /* every Q6 high pair = 2 */
        memset(p + 192u, 1, 16u);    /* signed Q6 scales = 1 */
        const uint16_t d = 0x3c00u;  /* f16 d=1 */
        memcpy(p + 208u, &d, sizeof(d));
    }
}

static double fill_q6_q8k_activation(ds4_gpu_tensor *x, uint32_t in_dim) {
    const uint32_t blocks = in_dim / 256u;
    const uint64_t bytes = (uint64_t)blocks * 292u;
    memset(ds4_gpu_tensor_contents(x), 0, (size_t)bytes);
    double expected = 0.0;
    for (uint32_t block = 0; block < blocks; block++) {
        uint8_t *p = (uint8_t *)ds4_gpu_tensor_contents(x) +
                     (uint64_t)block * 292u;
        const float xd = 1.0f;
        memcpy(p, &xd, sizeof(xd));
        int8_t *q = (int8_t *)(p + 4u);
        for (uint32_t i = 0; i < 256u; i++) {
            q[i] = (int8_t)((i % 13u) - 6);
            expected += (double)q[i];
        }
    }
    return expected;
}

/* Same-session GPU-timestamp A/B for Q6_K x Q8_K rows4.  The real shape is
 * the recurrent GDN ssm_out projection: value_dim=48*128=6144 input values,
 * n_embd=2560 output rows, 24 Q8_K blocks, grid=640x1, and one token.  The
 * 2560->640 case is retained only as a small continuity fixture. */
static int bench_q6_q8k_packed_activation(void) {
    const uint32_t small_in_dim = 2560u;
    const uint32_t small_out_dim = 640u;
    const uint32_t real_in_dim = 6144u;
    const uint32_t real_out_dim = 2560u;
    const uint32_t n_tok = 1u;
    const uint32_t max_blocks = real_in_dim / 256u;
    const uint64_t max_weight_bytes =
        (uint64_t)real_out_dim * max_blocks * 210u;
    const uint64_t max_x_bytes = (uint64_t)max_blocks * 292u;
    const uint64_t max_out_bytes = (uint64_t)real_out_dim * sizeof(float);
    const int total = N_ITER + N_WARMUP;
    void *model = NULL;
    ds4_gpu_tensor *x = NULL;
    ds4_gpu_tensor *out_base = NULL;
    ds4_gpu_tensor *out_packed = NULL;
    iq4_timestamp_pool timestamps = {0};
    int ok = 1;

    if (posix_memalign(&model, 4096u, (size_t)max_weight_bytes) != 0 ||
        !model) {
        fprintf(stderr, "Q6 Q8K packed-act bench: model allocation failed\n");
        return 0;
    }
    init_q6_q8k_fixture(model, max_weight_bytes);
    x = ds4_gpu_tensor_alloc(max_x_bytes);
    out_base = ds4_gpu_tensor_alloc(max_out_bytes);
    out_packed = ds4_gpu_tensor_alloc(max_out_bytes);
    if (!x || !out_base || !out_packed) {
        fprintf(stderr, "Q6 Q8K packed-act bench: tensor allocation failed\n");
        ok = 0;
        goto cleanup;
    }
    if (!ds4_gpu_set_model_map(model, max_weight_bytes)) {
        fprintf(stderr, "Q6 Q8K packed-act bench: model registration failed\n");
        ok = 0;
        goto cleanup;
    }

    VkPipeline base = ds4_vk_pipeline_get_named(
        vk_matvec_q6_k_q8_k_dp4_rows4_spv,
        vk_matvec_q6_k_q8_k_dp4_rows4_spv_len, NULL,
        "Q6_Q8K_ROWS4_BASELINE_PACKED_ACT_AB");
    VkPipeline packed = ds4_vk_pipeline_get_named(
        vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_spv,
        vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_spv_len, NULL,
        "Q6_Q8K_ROWS4_PACKED_ACT_AB");
    if (!base || !packed) {
        fprintf(stderr, "Q6 Q8K packed-act bench: pipeline creation failed\n");
        ok = 0;
        goto cleanup;
    }

    const uint32_t in_dims[2] = { small_in_dim, real_in_dim };
    const uint32_t out_dims[2] = { small_out_dim, real_out_dim };
    const char *labels[2] = { "small_continuity", "real_gdn_q6" };
    for (unsigned shape_id = 0; shape_id < 2u && ok; shape_id++) {
        const uint32_t in_dim = in_dims[shape_id];
        const uint32_t out_dim = out_dims[shape_id];
        const uint32_t blocks = in_dim / 256u;
        const uint64_t weight_bytes = (uint64_t)out_dim * blocks * 210u;
        const double expected = fill_q6_q8k_activation(x, in_dim);
        double base_host[64] = {0}, packed_host[64] = {0};
        double base_gpu[64] = {0}, packed_gpu[64] = {0};
        memset(ds4_gpu_tensor_contents(out_base), 0, (size_t)max_out_bytes);
        memset(ds4_gpu_tensor_contents(out_packed), 0, (size_t)max_out_bytes);
        ds4_vk_note_host_write();
        if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(2 * total))) {
            fprintf(stderr, "Q6 Q8K packed-act bench: timestamp pool creation failed\n");
            ok = 0;
            break;
        }
        const double timestamp_period_ns = (double)timestamps.period_ns;

        for (int it = 0; it < total && ok; it++) {
            const uint32_t sample = it >= N_WARMUP
                ? (uint32_t)(it - N_WARMUP) : 0u;
            for (uint32_t variant = 0; variant < 2u; variant++) {
                const double t0 = now_ms();
                const int began = ds4_gpu_begin_commands();
                VkCommandBuffer cb = ds4_vk_target_cb();
                const uint32_t pair = variant == 0u
                    ? (uint32_t)it : (uint32_t)(total + it);
                int dispatched = 0;
                if (began && cb) {
                    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                         timestamps.pool, pair * 2u);
                    dispatched = q6_q8_direct_dispatch(
                        variant == 0u ? base : packed, model, x,
                        variant == 0u ? out_base : out_packed,
                        in_dim, out_dim, n_tok);
                    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                         timestamps.pool, pair * 2u + 1u);
                }
                const int ended = began ? ds4_gpu_end_commands() : 0;
                double gpu_ms = 0.0;
                if (!began || !cb || !dispatched || !ended ||
                    !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                    fprintf(stderr,
                            "Q6 Q8K packed-act bench: dispatch failed shape=%s variant=%s iter=%d\n",
                            labels[shape_id],
                            variant == 0u ? "baseline" : "packed", it);
                    ok = 0;
                    break;
                }
                if (it >= N_WARMUP) {
                    if (variant == 0u) {
                        base_gpu[sample] = gpu_ms;
                        base_host[sample] = now_ms() - t0;
                    } else {
                        packed_gpu[sample] = gpu_ms;
                        packed_host[sample] = now_ms() - t0;
                    }
                }
            }
        }
        iq4_timestamp_pool_destroy(&timestamps);
        if (!ok) break;

        const float *base_out = ds4_gpu_tensor_contents(out_base);
        const float *packed_out = ds4_gpu_tensor_contents(out_packed);
        double base_err = 0.0, packed_err = 0.0, max_diff = 0.0;
        int finite = 1;
        for (uint32_t i = 0; i < out_dim; i++) {
            const double bv = base_out[i], pv = packed_out[i];
            if (!isfinite(bv) || !isfinite(pv)) finite = 0;
            const double be = fabs(bv - expected);
            const double pe = fabs(pv - expected);
            const double de = fabs(bv - pv);
            if (be > base_err) base_err = be;
            if (pe > packed_err) packed_err = pe;
            if (de > max_diff) max_diff = de;
        }
        const sample_summary bh = summarize_samples(base_host, N_ITER);
        const sample_summary ph = summarize_samples(packed_host, N_ITER);
        const sample_summary bg = summarize_samples(base_gpu, N_ITER);
        const sample_summary pg = summarize_samples(packed_gpu, N_ITER);
        printf("Q6_Q8K_PACKED_ACT shape=%ux%u tokens=%u label=%s "
               "local=32x1 rows_per_wg=4 grid=%ux%u blocks=%u "
               "weight_bytes=%llu timestamp_period_ns=%.3f\n",
               in_dim, out_dim, n_tok, labels[shape_id],
               (out_dim + 3u) / 4u, n_tok, blocks,
               (unsigned long long)weight_bytes, timestamp_period_ns);
        printf("Q6_Q8K_PACKED_ACT_BASELINE p50_ms=%.6f p95_ms=%.6f "
               "min_ms=%.6f gpu_p50_ms=%.6f gpu_p95_ms=%.6f "
               "gpu_min_ms=%.6f max_abs=%.9g expected=%.9g\n",
               bh.p50, bh.p95, bh.min, bg.p50, bg.p95, bg.min,
               base_err, expected);
        printf("Q6_Q8K_PACKED_ACT_PACKED p50_ms=%.6f p95_ms=%.6f "
               "min_ms=%.6f gpu_p50_ms=%.6f gpu_p95_ms=%.6f "
               "gpu_min_ms=%.6f max_abs=%.9g expected=%.9g\n",
               ph.p50, ph.p95, ph.min, pg.p50, pg.p95, pg.min,
               packed_err, expected);
        const int correct = finite && base_err <= 1e-3 &&
                            packed_err <= 1e-3 && max_diff <= 1e-3;
        printf("Q6_Q8K_PACKED_ACT_RESULT label=%s %s correct=%s "
               "max_diff=%.9g gpu_p50_ratio=%.6f gpu_p95_ratio=%.6f\n",
               labels[shape_id], correct && pg.p50 < bg.p50 ? "WIN" : "LOSS",
               correct ? "yes" : "no", max_diff,
               pg.p50 / bg.p50, pg.p95 / bg.p95);
        ok = correct;
    }

cleanup:
    if (ok && (getenv("DS4_QWEN_Q6_DUMP_REGS") ||
               getenv("DS4_QWEN_IQ4_DUMP_REGS")))
        ds4_vk_pipeline_dump_regs();
    iq4_timestamp_pool_destroy(&timestamps);
    ds4_gpu_tensor_free(out_packed);
    ds4_gpu_tensor_free(out_base);
    ds4_gpu_tensor_free(x);
    free(model);
    return ok;
}

/* Fill a Q6/Q8_K fixture with nontrivial ql/qh and signed scale fields.  The
 * word-view experiment must reproduce the canonical 210-byte Q6_K block; the
 * reference below follows the format indexing used by the production shader
 * rather than relying on a constant-q shortcut. */
static void fill_q6_q8k_word_fixture(void *model, uint32_t in_dim,
                                     uint32_t out_dim, ds4_gpu_tensor *x,
                                     double *expected_out) {
    const uint32_t blocks = in_dim / 256u;
    const uint64_t weight_bytes = (uint64_t)out_dim * blocks * 210u;
    uint8_t *xb = ds4_gpu_tensor_contents(x);
    memset(model, 0, (size_t)weight_bytes);
    memset(xb, 0, (size_t)blocks * 292u);

    for (uint32_t block = 0; block < blocks; block++) {
        uint8_t *xp = xb + (uint64_t)block * 292u;
        const float xd = 1.0f;
        memcpy(xp, &xd, sizeof(xd));
        int8_t *xq = (int8_t *)(xp + 4u);
        for (uint32_t i = 0; i < 256u; i++)
            xq[i] = (int8_t)((i * 5u + block * 3u) % 29u) - 14;
        /* The production Q8_K quantizer writes bsums[g] = sum of the 16
         * quants of group g; the bsum-folded Q6 kernels rely on that
         * contract, so the fixture must fill them. */
        int16_t *xbs = (int16_t *)(xp + 260u);
        for (uint32_t g = 0; g < 16u; g++) {
            int s = 0;
            for (uint32_t i = 0; i < 16u; i++) s += xq[g * 16u + i];
            xbs[g] = (int16_t)s;
        }
    }

    for (uint32_t row = 0; row < out_dim; row++) {
        double sum = 0.0;
        for (uint32_t block = 0; block < blocks; block++) {
            uint8_t *p = (uint8_t *)model +
                         ((uint64_t)row * blocks + block) * 210u;
            for (uint32_t i = 0; i < 128u; i++)
                p[i] = (uint8_t)(0x11u + row * 13u + block * 7u + i * 37u);
            for (uint32_t i = 0; i < 64u; i++)
                p[128u + i] = (uint8_t)(0x03u + row * 5u + block * 11u +
                                        i * 19u);
            for (uint32_t g = 0; g < 16u; g++)
                p[192u + g] = (uint8_t)(int8_t)
                    (((row * 3u + block * 5u + g * 7u) % 7u) - 3);
            const uint16_t d = 0x3c00u; /* f16 d=1 */
            memcpy(p + 208u, &d, sizeof(d));

            const int8_t *xq = (const int8_t *)(xb +
                (uint64_t)block * 292u + 4u);
            for (uint32_t group = 0; group < 8u; group++) {
                const uint32_t h = group >> 2u;
                const uint32_t qtr = group & 3u;
                for (uint32_t pos = 0; pos < 32u; pos++) {
                    const uint32_t wi = qtr * 32u + pos;
                    const uint32_t ql_off = h * 64u +
                                            (qtr & 1u) * 32u + pos;
                    const uint32_t qbyte = p[ql_off];
                    const uint32_t low = qtr < 2u
                        ? qbyte & 15u : qbyte >> 4u;
                    const uint32_t high =
                        (p[128u + h * 32u + pos] >> (qtr * 2u)) & 3u;
                    const int q = (int)(low | (high << 4u)) - 32;
                    const int scale = (int)(int8_t)p[192u +
                        ((group * 32u + pos) / 16u)];
                    sum += (double)scale * (double)q *
                           (double)xq[group * 32u + pos];
                    (void)wi;
                }
            }
        }
        expected_out[row] = sum;
    }
}

/* Same-session GPU-timestamp A/B for the one Q6 weight representation
 * experiment.  The baseline is the promoted packed-activation Q6 rows4
 * shader; the experiment changes only ql/qh from scalar bytes to aligned
 * dword arrays.  This is the exact GDN projection shape: 6144 input values,
 * 2560 output rows, 24 Q8_K/Q6_K blocks, Wave32 rows4, grid=640x1. */
static int bench_q6_q8k_packed_weight_words(void) {
    uint32_t in_dim = 6144u;
    uint32_t out_dim = 2560u;
    const char *in_env = getenv("DS4_QWEN_Q6_BENCH_IN");
    const char *out_env = getenv("DS4_QWEN_Q6_BENCH_OUT");
    if (in_env && in_env[0]) in_dim = (uint32_t)strtoul(in_env, NULL, 10);
    if (out_env && out_env[0]) out_dim = (uint32_t)strtoul(out_env, NULL, 10);
    if (in_dim == 0u || (in_dim & 255u) != 0u || out_dim == 0u) {
        fprintf(stderr, "Q6 packed-weight bench: bad shape in=%u out=%u\n",
                in_dim, out_dim);
        return 0;
    }
    const uint32_t n_tok = 1u;
    const uint32_t blocks = in_dim / 256u;
    const uint64_t weight_bytes = (uint64_t)out_dim * blocks * 210u;
    const uint64_t x_bytes = (uint64_t)blocks * 292u;
    const uint64_t out_bytes = (uint64_t)out_dim * sizeof(float);
    const int total = N_ITER + N_WARMUP;
    void *model = NULL;
    double *expected = NULL;
    ds4_gpu_tensor *x = NULL;
    ds4_gpu_tensor *out_base = NULL;
    ds4_gpu_tensor *out_words = NULL;
    ds4_gpu_tensor *out_direct = NULL;
    iq4_timestamp_pool timestamps = {0};
    int ok = 1;

    if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 || !model) {
        fprintf(stderr, "Q6 packed-weight bench: model allocation failed\n");
        return 0;
    }
    expected = calloc(out_dim, sizeof(*expected));
    x = ds4_gpu_tensor_alloc(x_bytes);
    out_base = ds4_gpu_tensor_alloc(out_bytes);
    out_words = ds4_gpu_tensor_alloc(out_bytes);
    out_direct = ds4_gpu_tensor_alloc(out_bytes);
    if (!expected || !x || !out_base || !out_words || !out_direct) {
        fprintf(stderr, "Q6 packed-weight bench: tensor allocation failed\n");
        ok = 0;
        goto cleanup;
    }
    fill_q6_q8k_word_fixture(model, in_dim, out_dim, x, expected);
    if (!ds4_gpu_set_model_map(model, weight_bytes)) {
        fprintf(stderr, "Q6 packed-weight bench: model registration failed\n");
        ok = 0;
        goto cleanup;
    }
    memset(ds4_gpu_tensor_contents(out_base), 0, (size_t)out_bytes);
    memset(ds4_gpu_tensor_contents(out_words), 0, (size_t)out_bytes);
    memset(ds4_gpu_tensor_contents(out_direct), 0, (size_t)out_bytes);
    ds4_vk_note_host_write();

    VkPipeline base = ds4_vk_pipeline_get_named(
        vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_spv,
        vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_spv_len, NULL,
        "Q6_Q8K_ROWS4_PACKED_ACT_WEIGHT_WORDS_BASELINE");
    VkPipeline words = ds4_vk_pipeline_get_named(
        vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w_spv,
        vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w_spv_len, NULL,
        "Q6_Q8K_ROWS4_PACKED_ACT_WEIGHT_WORDS_EXPERIMENT");
    VkPipeline direct = ds4_vk_pipeline_get_named(
        vk_matvec_q6_k_q8_k_dp4_rows4_q6w_direct2_spv,
        vk_matvec_q6_k_q8_k_dp4_rows4_q6w_direct2_spv_len, NULL,
        "Q6_Q8K_ROWS4_Q6W_DIRECT2");
    if (!base || !words || !direct) {
        fprintf(stderr, "Q6 packed-weight bench: pipeline creation failed\n");
        ok = 0;
        goto cleanup;
    }
    if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(3 * total))) {
        fprintf(stderr, "Q6 packed-weight bench: timestamp pool creation failed\n");
        ok = 0;
        goto cleanup;
    }

    double base_host[64] = {0}, words_host[64] = {0}, direct_host[64] = {0};
    double base_gpu[64] = {0}, words_gpu[64] = {0}, direct_gpu[64] = {0};
    for (int it = 0; it < total && ok; it++) {
        const uint32_t sample = it >= N_WARMUP
            ? (uint32_t)(it - N_WARMUP) : 0u;
        for (uint32_t variant = 0; variant < 3u; variant++) {
            const double t0 = now_ms();
            const int began = ds4_gpu_begin_commands();
            VkCommandBuffer cb = ds4_vk_target_cb();
            const uint32_t pair = variant * (uint32_t)total + (uint32_t)it;
            int dispatched = 0;
            if (began && cb) {
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u);
                dispatched = q6_q8_direct_dispatch(
                    variant == 0u ? base : (variant == 1u ? words : direct),
                    model, x,
                    variant == 0u ? out_base
                                  : (variant == 1u ? out_words : out_direct),
                    in_dim, out_dim, n_tok);
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u + 1u);
            }
            const int ended = began ? ds4_gpu_end_commands() : 0;
            double gpu_ms = 0.0;
            if (!began || !cb || !dispatched || !ended ||
                !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                fprintf(stderr,
                        "Q6 packed-weight bench: dispatch failed variant=%u "
                        "iter=%d\n", variant, it);
                ok = 0;
                break;
            }
            if (it >= N_WARMUP) {
                if (variant == 0u) {
                    base_gpu[sample] = gpu_ms;
                    base_host[sample] = now_ms() - t0;
                } else if (variant == 1u) {
                    words_gpu[sample] = gpu_ms;
                    words_host[sample] = now_ms() - t0;
                } else {
                    direct_gpu[sample] = gpu_ms;
                    direct_host[sample] = now_ms() - t0;
                }
            }
        }
    }
    iq4_timestamp_pool_destroy(&timestamps);
    if (!ok) goto cleanup;

    const float *base_out = ds4_gpu_tensor_contents(out_base);
    const float *words_out = ds4_gpu_tensor_contents(out_words);
    const float *direct_out = ds4_gpu_tensor_contents(out_direct);
    double base_err = 0.0, words_err = 0.0, direct_err = 0.0;
    double max_diff = 0.0, direct_word_diff = 0.0;
    int finite = 1;
    for (uint32_t i = 0; i < out_dim; i++) {
        const double bv = base_out[i], wv = words_out[i], dv = direct_out[i];
        if (!isfinite(bv) || !isfinite(wv) || !isfinite(dv)) finite = 0;
        const double be = fabs(bv - expected[i]);
        const double we = fabs(wv - expected[i]);
        const double de = fabs(dv - expected[i]);
        const double dw = fabs(dv - wv);
        if (be > base_err) base_err = be;
        if (we > words_err) words_err = we;
        if (de > direct_err) direct_err = de;
        if (fabs(bv - wv) > max_diff) max_diff = fabs(bv - wv);
        if (dw > direct_word_diff) direct_word_diff = dw;
    }
    const sample_summary bh = summarize_samples(base_host, N_ITER);
    const sample_summary wh = summarize_samples(words_host, N_ITER);
    const sample_summary dh = summarize_samples(direct_host, N_ITER);
    const sample_summary bg = summarize_samples(base_gpu, N_ITER);
    const sample_summary wg = summarize_samples(words_gpu, N_ITER);
    const sample_summary dg = summarize_samples(direct_gpu, N_ITER);
    printf("Q6_Q8K_PACKED_WEIGHT_WORDS shape=%ux%u tokens=%u blocks=%u "
           "local=32x1 rows_per_wg=4 grid=%ux%u weight_bytes=%llu\n",
           in_dim, out_dim, n_tok, blocks, (out_dim + 3u) / 4u, n_tok,
           (unsigned long long)weight_bytes);
    printf("Q6_Q8K_PACKED_WEIGHT_WORDS_BASELINE p50_ms=%.6f p95_ms=%.6f "
           "min_ms=%.6f gpu_p50_ms=%.6f gpu_p95_ms=%.6f gpu_min_ms=%.6f "
           "max_abs=%.9g\n",
           bh.p50, bh.p95, bh.min, bg.p50, bg.p95, bg.min, base_err);
    printf("Q6_Q8K_PACKED_WEIGHT_WORDS_EXPERIMENT p50_ms=%.6f p95_ms=%.6f "
           "min_ms=%.6f gpu_p50_ms=%.6f gpu_p95_ms=%.6f gpu_min_ms=%.6f "
           "max_abs=%.9g\n",
           wh.p50, wh.p95, wh.min, wg.p50, wg.p95, wg.min, words_err);
    printf("Q6_Q8K_PACKED_WEIGHT_WORDS_DIRECT p50_ms=%.6f p95_ms=%.6f "
           "min_ms=%.6f gpu_p50_ms=%.6f gpu_p95_ms=%.6f gpu_min_ms=%.6f "
           "max_abs=%.9g\n",
           dh.p50, dh.p95, dh.min, dg.p50, dg.p95, dg.min, direct_err);
    const int correct = finite && base_err <= 1e-3 && words_err <= 1e-3 &&
                        direct_err <= 1e-3 && max_diff <= 1e-3 &&
                        direct_word_diff == 0.0;
    printf("Q6_Q8K_PACKED_WEIGHT_WORDS_RESULT %s correct=%s finite=%s "
           "base_max_abs=%.9g experiment_max_abs=%.9g direct_max_abs=%.9g "
           "max_diff=%.9g direct_vs_words=%.9g "
           "words_gpu_p50_ratio=%.6f direct_gpu_p50_ratio=%.6f "
           "direct_speedup_vs_words=%.6f\n",
           correct && dg.p50 < bg.p50 ? "WIN" : "LOSS",
           correct ? "yes" : "no", finite ? "yes" : "no", base_err,
           words_err, direct_err, max_diff, direct_word_diff,
           wg.p50 / bg.p50, dg.p50 / bg.p50,
           dg.p50 > 0.0 ? wg.p50 / dg.p50 : 0.0);
    ok = correct;

cleanup:
    if (ok && getenv("DS4_QWEN_Q6_DUMP_REGS"))
        ds4_vk_pipeline_dump_regs();
    iq4_timestamp_pool_destroy(&timestamps);
    free(expected);
    ds4_gpu_tensor_free(out_direct);
    ds4_gpu_tensor_free(out_words);
    ds4_gpu_tensor_free(out_base);
    ds4_gpu_tensor_free(x);
    free(model);
    return ok;
}

static double bench_q6k_q8k(uint32_t in_dim, uint32_t out_dim, uint32_t n_tok,
                            double *gbps_out) {
    if ((in_dim & 255u) || in_dim == 0 || out_dim == 0 || n_tok == 0) exit(1);
    const uint64_t blocks = in_dim / 256u;
    const uint64_t weight_bytes = (uint64_t)out_dim * blocks * 210u;
    const uint64_t x_bytes = (uint64_t)n_tok * blocks * 292u;
    const uint64_t out_bytes = (uint64_t)n_tok * out_dim * 4u;
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(weight_bytes);
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(x_bytes);
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(out_bytes);
    if (!wt || !x || !out) exit(1);
    memset(ds4_gpu_tensor_contents(wt), 0x11, weight_bytes);
    memset(ds4_gpu_tensor_contents(x), 0, x_bytes);
    double times[64];
    for (int it = 0; it < N_ITER + N_WARMUP; it++) {
        double t0 = now_ms();
        if (!ds4_gpu_begin_commands()) exit(1);
        int rc = ds4_gpu_matmul_q6_k_q8_k_tensor(
            out, ds4_gpu_tensor_contents(wt), weight_bytes, 0,
            in_dim, out_dim, x, n_tok);
        if (!rc || !ds4_gpu_end_commands()) exit(1);
        if (it >= N_WARMUP) times[it - N_WARMUP] = now_ms() - t0;
    }
    double ms = median(times, N_ITER);
    if (gbps_out) *gbps_out = (double)weight_bytes / (ms / 1000.0) / 1e9;
    ds4_gpu_tensor_free(wt); ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(out);
    return ms;
}

/* Q6_K with the F32 activation ABI used by the GDN/QSA projections.  This is
 * intentionally separate from bench_q6k_q8k: the rows4 path shares a 256-
 * value F32 tile in LDS, while the Q8_K experiment has a different payload
 * and a different numerical gate. */
static uint32_t qsa_q6_err_rng = 0x12345678u;
static float qsa_q6_err_next(void) {
    qsa_q6_err_rng ^= qsa_q6_err_rng << 13;
    qsa_q6_err_rng ^= qsa_q6_err_rng >> 17;
    qsa_q6_err_rng ^= qsa_q6_err_rng << 5;
    return ((float)(qsa_q6_err_rng & 0xffffu) / 32768.0f) - 1.0f;
}

/* AUDIT-2026-09-13: numerical island witness for the QSA attn_k/attn_v
 * change.  Exact production shape [2560 -> 512] Q6_K x F32 at M=128:
 *   A = ds4_gpu_matmul_q6_k_notiled_tensor (rows4, production for QSA K/V)
 *   B = ds4_gpu_matmul_q6_k_tensor         (tiled rows4, candidate)
 * Reports max_abs, RMS, max relative and mean relative of B-A.  Both are
 * the same kernel contract; only the F32 reduction tree differs. */
static int bench_qsa_q6k_f32_error(void) {
    const uint32_t in_dim = 2560u, out_dim = 512u, n_tok = 128u;
    const uint64_t blocks = in_dim / 256u;
    const uint64_t weight_bytes = (uint64_t)out_dim * blocks * 210u;
    const uint64_t x_bytes = (uint64_t)n_tok * in_dim * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_tok * out_dim * sizeof(float);
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(weight_bytes);
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(x_bytes);
    ds4_gpu_tensor *out_a = ds4_gpu_tensor_alloc(out_bytes);
    ds4_gpu_tensor *out_b = ds4_gpu_tensor_alloc(out_bytes);
    float *ha = malloc((size_t)out_bytes);
    float *hb = malloc((size_t)out_bytes);
    if (!wt || !x || !out_a || !out_b || !ha || !hb) {
        fprintf(stderr, "qsa q6 err: allocation failed\n");
        return 0;
    }
    uint8_t *wp = ds4_gpu_tensor_contents(wt);
    for (uint64_t b = 0; b < weight_bytes / 210u; b++) {
        uint8_t *p = wp + b * 210u;
        for (uint32_t i = 0; i < 208u; i++)
            p[i] = (uint8_t)(qsa_q6_err_rng = qsa_q6_err_rng * 1664525u +
                                              1013904223u, qsa_q6_err_rng >> 24);
        for (uint32_t i = 0; i < 16u; i++)
            p[192u + i] = (uint8_t)((int)(qsa_q6_err_next() * 20.0f));
        const uint16_t d_bits = 0x3800u; /* f16 0.5 */
        memcpy(p + 208u, &d_bits, sizeof(d_bits));
    }
    float *xp = ds4_gpu_tensor_contents(x);
    for (uint64_t i = 0; i < (uint64_t)n_tok * in_dim; i++)
        xp[i] = qsa_q6_err_next();

    if (!ds4_gpu_begin_commands()) return 0;
    int rc_a = ds4_gpu_matmul_q6_k_notiled_tensor(
        out_a, ds4_gpu_tensor_contents(wt), weight_bytes, 0,
        in_dim, out_dim, x, n_tok);
    int rc_b = ds4_gpu_matmul_q6_k_tensor(
        out_b, ds4_gpu_tensor_contents(wt), weight_bytes, 0,
        in_dim, out_dim, x, n_tok);
    if (!ds4_gpu_end_commands() || !rc_a || !rc_b) {
        fprintf(stderr, "qsa q6 err: dispatch failed a=%d b=%d\n", rc_a, rc_b);
        return 0;
    }
    if (!ds4_gpu_tensor_read(out_a, 0, ha, out_bytes) ||
        !ds4_gpu_tensor_read(out_b, 0, hb, out_bytes)) {
        fprintf(stderr, "qsa q6 err: readback failed\n");
        return 0;
    }
    const uint64_t n = (uint64_t)n_tok * out_dim;
    double max_abs = 0.0, sumsq = 0.0, max_rel = 0.0, sum_rel = 0.0;
    uint64_t exact = 0;
    for (uint64_t i = 0; i < n; i++) {
        const double a = ha[i], b = hb[i];
        const double d = fabs(b - a);
        if (d == 0.0) exact++;
        if (d > max_abs) max_abs = d;
        sumsq += d * d;
        const double denom = fabs(a) > 1e-30 ? fabs(a) : 1e-30;
        const double rel = d / denom;
        if (rel > max_rel) max_rel = rel;
        sum_rel += rel;
    }
    printf("qsa q6 f32 [%u->%u] M=%u: exact=%llu/%llu max_abs=%.3e "
           "rms=%.3e max_rel=%.3e mean_rel=%.3e\n",
           in_dim, out_dim, n_tok,
           (unsigned long long)exact, (unsigned long long)n,
           max_abs, sqrt(sumsq / (double)n), max_rel,
           sum_rel / (double)n);
    ds4_gpu_tensor_free(wt);
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(out_a);
    ds4_gpu_tensor_free(out_b);
    free(ha);
    free(hb);
    return 1;
}

/* AUDIT-2026-09-13 phase 1: BF16 [2560 -> 512] M=128 island.  Generic
 * (one wave per row/token) vs the token-tiled kernel, with an exactness
 * check and a (rows, tokens) sweep.  Production shape: QSA indexer
 * q_proj, 34.7 ms/chunk over 12 layers. */
static uint32_t bf16_island_rng = 0x9e3779b9u;
static uint32_t bf16_island_next(void) {
    bf16_island_rng ^= bf16_island_rng << 13;
    bf16_island_rng ^= bf16_island_rng >> 17;
    bf16_island_rng ^= bf16_island_rng << 5;
    return bf16_island_rng;
}

static int bench_bf16_token_tile(void) {
    const uint32_t in_dim = 2560u, out_dim = 512u, n_tok = 128u;
    const uint64_t weight_bytes = (uint64_t)out_dim * in_dim * 2u;
    const uint64_t x_bytes = (uint64_t)n_tok * in_dim * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_tok * out_dim * sizeof(float);
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(weight_bytes);
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(x_bytes);
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(out_bytes);
    float *ref = malloc((size_t)out_bytes);
    float *cand = malloc((size_t)out_bytes);
    if (!wt || !x || !out || !ref || !cand) {
        fprintf(stderr, "bf16 island: allocation failed\n");
        return 0;
    }
    uint16_t *wp = ds4_gpu_tensor_contents(wt);
    for (uint64_t i = 0; i < (uint64_t)out_dim * in_dim; i++) {
        /* finite, mixed-magnitude bf16 patterns */
        const uint32_t r = bf16_island_next();
        wp[i] = (uint16_t)(0x3e00u | (r & 0x01ffu));
    }
    float *xp = ds4_gpu_tensor_contents(x);
    for (uint64_t i = 0; i < (uint64_t)n_tok * in_dim; i++)
        xp[i] = ((float)(bf16_island_next() & 0xffffu) / 32768.0f) - 1.0f;

    setenv("DS4_QWEN_BF16_TILED", "0", 1);
    if (!ds4_gpu_begin_commands()) return 0;
    int rc = ds4_gpu_matmul_bf16_tensor(out, ds4_gpu_tensor_contents(wt),
                                        weight_bytes, 0, in_dim, out_dim,
                                        x, n_tok);
    if (!ds4_gpu_end_commands() || !rc ||
        !ds4_gpu_tensor_read(out, 0, ref, out_bytes)) {
        fprintf(stderr, "bf16 island: generic reference failed\n");
        return 0;
    }

    const struct { uint32_t tr, rr; } tiles[] = {
        { 32u, 2u }, { 16u, 2u }, { 32u, 1u }, { 16u, 4u },
        { 32u, 4u }, { 64u, 1u }, { 64u, 2u }, { 8u, 4u },
    };
    double gen_ms;
    {
        double times[64];
        setenv("DS4_QWEN_BF16_TILED", "0", 1);
        for (int it = 0; it < N_ITER + N_WARMUP; it++) {
            const double t0 = now_ms();
            if (!ds4_gpu_begin_commands()) return 0;
            rc = ds4_gpu_matmul_bf16_tensor(out, ds4_gpu_tensor_contents(wt),
                                            weight_bytes, 0, in_dim, out_dim,
                                            x, n_tok);
            if (!ds4_gpu_end_commands() || !rc) return 0;
            if (it >= N_WARMUP) times[it - N_WARMUP] = now_ms() - t0;
        }
        gen_ms = median(times, N_ITER);
    }
    printf("bf16 island [%u->%u] M=%u generic: %.4f ms  (%.1f GB/s weight)\n",
           in_dim, out_dim, n_tok, gen_ms,
           (double)weight_bytes * n_tok / (gen_ms / 1000.0) / 1e9);

    for (size_t v = 0; v < sizeof(tiles) / sizeof(tiles[0]); v++) {
        char trb[16], rrb[16];
        snprintf(trb, sizeof(trb), "%u", tiles[v].tr);
        snprintf(rrb, sizeof(rrb), "%u", tiles[v].rr);
        setenv("DS4_QWEN_BF16_TILED_TR", trb, 1);
        setenv("DS4_QWEN_BF16_TILED_RR", rrb, 1);
        unsetenv("DS4_QWEN_BF16_TILED");
        if (!ds4_gpu_begin_commands()) return 0;
        rc = ds4_gpu_matmul_bf16_tensor(out, ds4_gpu_tensor_contents(wt),
                                        weight_bytes, 0, in_dim, out_dim,
                                        x, n_tok);
        if (!ds4_gpu_end_commands() || !rc ||
            !ds4_gpu_tensor_read(out, 0, cand, out_bytes)) {
            fprintf(stderr, "bf16 island: tiled rr=%u tr=%u failed\n",
                    tiles[v].rr, tiles[v].tr);
            return 0;
        }
        uint64_t exact = 0;
        double max_abs = 0.0;
        for (uint64_t i = 0; i < (uint64_t)n_tok * out_dim; i++) {
            if (cand[i] == ref[i]) exact++;
            const double d = fabs((double)cand[i] - (double)ref[i]);
            if (d > max_abs) max_abs = d;
        }
        double times[64];
        for (int it = 0; it < N_ITER + N_WARMUP; it++) {
            const double t0 = now_ms();
            if (!ds4_gpu_begin_commands()) return 0;
            rc = ds4_gpu_matmul_bf16_tensor(out, ds4_gpu_tensor_contents(wt),
                                            weight_bytes, 0, in_dim, out_dim,
                                            x, n_tok);
            if (!ds4_gpu_end_commands() || !rc) return 0;
            if (it >= N_WARMUP) times[it - N_WARMUP] = now_ms() - t0;
        }
        const double ms = median(times, N_ITER);
        printf("bf16 island tile RR=%u TR=%u: %.4f ms  %.3fx  exact=%llu/%llu max_abs=%.3e\n",
               tiles[v].rr, tiles[v].tr, ms, gen_ms / ms,
               (unsigned long long)exact,
               (unsigned long long)((uint64_t)n_tok * out_dim), max_abs);
    }
    ds4_gpu_tensor_free(wt);
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(out);
    free(ref);
    free(cand);
    return 1;
}

/* AUDIT-2026-09-13 phase 3A: predequant-shadow economic curve for the
 * routed IQ4_NL down [640 -> 2560] shape.  Per m_e (expert occupancy):
 *   control   = production quantized IQ4_NL x Q8_0 kernel
 *   dequant   = one-time IQ4_NL -> BF16 shadow conversion
 *   gemm      = native BF16-weight x F32-activation tiled GEMM (shadow)
 *   total     = dequant + gemm recorded back to back
 * Reports conversion bandwidth, GEMM throughput and temporary bytes. */
typedef struct {
    ds4_gpu_tensor *out, *xq8, *xf32, *shadow;
    const void *wmap;
    uint64_t wbytes, shadow_bytes;
    uint32_t m_e;
    int which; /* 0 control, 1 dequant, 2 gemm, 3 dequant+gemm */
} pd_ctx;

static int pd_call(void *p) {
    pd_ctx *c = p;
    if (c->which == 0)
        return ds4_gpu_matmul_iq4_nl_q8_0_tensor(
                   c->out, c->wmap, c->wbytes, 0, 640u, 2560u,
                   c->xq8, c->m_e) != 0;
    if (c->which == 1)
        return ds4_gpu_qwen_iq4_nl_dequant_bf16_tensor(
                   c->shadow, c->wmap, c->wbytes, 0, 640u, 2560u) != 0;
    if (c->which == 2)
        return ds4_gpu_matmul_bf16_tensor(
                   c->out, ds4_gpu_tensor_contents(c->shadow),
                   c->shadow_bytes, 0, 640u, 2560u, c->xf32,
                   c->m_e) != 0;
    return ds4_gpu_qwen_iq4_nl_dequant_bf16_tensor(
               c->shadow, c->wmap, c->wbytes, 0, 640u, 2560u) != 0 &&
           ds4_gpu_matmul_bf16_tensor(
               c->out, ds4_gpu_tensor_contents(c->shadow),
               c->shadow_bytes, 0, 640u, 2560u, c->xf32, c->m_e) != 0;
}

static double pd_time(pd_ctx *c) {
    double times[64];
    for (int it = 0; it < N_ITER + N_WARMUP; it++) {
        const double t0 = now_ms();
        if (!ds4_gpu_begin_commands()) return -1.0;
        if (!pd_call(c)) return -1.0;
        if (!ds4_gpu_end_commands()) return -1.0;
        if (it >= N_WARMUP) times[it - N_WARMUP] = now_ms() - t0;
    }
    return median(times, N_ITER);
}

/* AUDIT-2026-09-13c: native F16 shadow economics for the dense Q5_K/Q6_K
 * family.  Same shapes as production (K=2560, M=128, N=6144/10240/12288);
 * measures the promoted F16 tiled FMA rate that a one-time Q5_K->F16 shadow
 * would run at, next to the production Q5_K x Q8_K dp4 token-tiled rate
 * (~700 GMAC/s) and the conversion traffic. */
static int bench_f16_shadow_econ(void) {
    const uint32_t in_dim = 2560u, n_tok = 128u;
    const uint32_t ns[] = { 6144u, 10240u, 12288u };
    const uint64_t x_bytes = (uint64_t)n_tok * in_dim * sizeof(float);
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(x_bytes);
    if (!x) return 0;
    float *xp = ds4_gpu_tensor_contents(x);
    uint32_t rng = 0x1234abcd;
    for (uint64_t i = 0; i < x_bytes / sizeof(float); i++) {
        rng = rng * 1664525u + 1013904223u;
        xp[i] = ((float)(rng & 0xffffu) / 32768.0f) - 1.0f;
    }
    printf("f16 shadow economics K=%u M=%u (production Q5_KxQ8_K dp4 ~700 GMAC/s)\n",
           in_dim, n_tok);
    for (size_t v = 0; v < sizeof(ns) / sizeof(ns[0]); v++) {
        const uint32_t n = ns[v];
        const uint64_t w_bytes = (uint64_t)n * in_dim * 2u;
        const uint64_t out_bytes = (uint64_t)n_tok * n * sizeof(float);
        const uint64_t q5_bytes = (uint64_t)n * (in_dim / 256u) * 176u;
        ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(w_bytes);
        ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(out_bytes);
        if (!wt || !out) return 0;
        uint16_t *wp = ds4_gpu_tensor_contents(wt);
        for (uint64_t i = 0; i < w_bytes / 2u; i++) {
            rng = rng * 1664525u + 1013904223u;
            wp[i] = (uint16_t)(0x3800u | (rng & 0x007fu));
        }
        double times[64];
        for (int it = 0; it < N_ITER + N_WARMUP; it++) {
            const double t0 = now_ms();
            if (!ds4_gpu_begin_commands()) return 0;
            const int rc = ds4_gpu_matmul_f16_tensor(
                out, ds4_gpu_tensor_contents(wt), w_bytes, 0, in_dim, n, x,
                n_tok);
            if (!ds4_gpu_end_commands() || !rc) return 0;
            if (it >= N_WARMUP) times[it - N_WARMUP] = now_ms() - t0;
        }
        const double ms = median(times, N_ITER);
        const double macs = (double)n_tok * in_dim * n;
        const double conv_ms = (double)(q5_bytes + w_bytes) / 107e9 * 1000.0;
        printf("N=%5u f16=%8.4f ms  %6.1f GMAC/s  (dp4=%8.4f ms at 700; "
               "shadow conv=%.3f ms one-time)\n",
               n, ms, macs / (ms / 1000.0) / 1e9, macs / 700e9 * 1000.0,
               conv_ms);
        ds4_gpu_tensor_free(wt);
        ds4_gpu_tensor_free(out);
    }
    ds4_gpu_tensor_free(x);
    return 1;
}

static int bench_predequant_economics(void) {
    const uint32_t in_dim = 640u, out_dim = 2560u;
    const uint32_t max_me = 128u;
    const uint64_t wbytes = (uint64_t)out_dim * (in_dim / 32u) * 18u;
    const uint64_t shadow_bytes = (uint64_t)out_dim * in_dim * 2u;
    const uint64_t xq8_bytes =
        (uint64_t)max_me * (in_dim / 32u) * 34u;
    const uint64_t xf32_bytes =
        (uint64_t)max_me * in_dim * sizeof(float);
    const uint64_t out_bytes =
        (uint64_t)max_me * out_dim * sizeof(float);
    void *model = NULL;
    if (posix_memalign(&model, 4096u, (size_t)wbytes) != 0 || !model)
        return 0;
    uint32_t rng = 0x2545f491u;
    uint8_t *wp = model;
    for (uint64_t b = 0; b < wbytes / 18u; b++) {
        uint8_t *p = wp + b * 18u;
        const uint16_t d = 0x3c00u; /* f16 1.0 */
        memcpy(p, &d, sizeof(d));
        for (uint32_t i = 0; i < 16u; i++) {
            rng = rng * 1664525u + 1013904223u;
            p[2u + i] = (uint8_t)(rng >> 24);
        }
    }
    if (!ds4_gpu_set_model_map(model, wbytes)) {
        fprintf(stderr, "predequant: model registration failed\n");
        free(model);
        return 0;
    }
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(out_bytes);
    ds4_gpu_tensor *xq8 = ds4_gpu_tensor_alloc(xq8_bytes);
    ds4_gpu_tensor *xf32 = ds4_gpu_tensor_alloc(xf32_bytes);
    ds4_gpu_tensor *shadow = ds4_gpu_tensor_alloc(shadow_bytes);
    if (!out || !xq8 || !xf32 || !shadow) {
        fprintf(stderr, "predequant: allocation failed\n");
        return 0;
    }
    uint8_t *q8 = ds4_gpu_tensor_contents(xq8);
    memset(q8, 0, (size_t)xq8_bytes);
    for (uint64_t b = 0; b < xq8_bytes / 34u; b++) {
        const uint16_t d = 0x3c00u;
        memcpy(q8 + b * 34u, &d, sizeof(d));
        for (uint32_t i = 0; i < 32u; i++)
            q8[b * 34u + 2u + i] = (uint8_t)((int)((b + i) % 13u) - 6);
    }
    float *xf = ds4_gpu_tensor_contents(xf32);
    for (uint64_t i = 0; i < xf32_bytes / sizeof(float); i++) {
        rng = rng * 1664525u + 1013904223u;
        xf[i] = ((float)(rng & 0xffffu) / 32768.0f) - 1.0f;
    }
    ds4_vk_note_host_write();

    const uint32_t mes[] = { 1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u };
    printf("predequant economics [%u -> %u] expert shape; weight IQ4=%.0f KiB "
           "shadow BF16=%.0f KiB\n",
           in_dim, out_dim, (double)wbytes / 1024.0,
           (double)shadow_bytes / 1024.0);
    for (size_t v = 0; v < sizeof(mes) / sizeof(mes[0]); v++) {
        pd_ctx c = { .out = out, .xq8 = xq8, .xf32 = xf32,
                     .shadow = shadow, .wmap = model, .wbytes = wbytes,
                     .shadow_bytes = shadow_bytes, .m_e = mes[v] };
        c.which = 0;
        const double ctrl = pd_time(&c);
        c.which = 1;
        const double deq = pd_time(&c);
        c.which = 2;
        const double gemm = pd_time(&c);
        c.which = 3;
        const double tot = pd_time(&c);
        if (ctrl < 0.0 || deq < 0.0 || gemm < 0.0 || tot < 0.0) {
            fprintf(stderr, "predequant: m_e=%u dispatch failed\n", mes[v]);
            return 0;
        }
        const double macs = (double)mes[v] * in_dim * out_dim;
        const double conv_gbps =
            (double)(wbytes + shadow_bytes) / (deq / 1000.0) / 1e9;
        printf("m_e=%3u ctrl=%8.4f ms  deq=%7.4f  gemm=%8.4f  "
               "total=%8.4f  (%.2fx)  conv=%.1f GB/s gemm=%.1f GMAC/s\n",
               mes[v], ctrl, deq, gemm, tot, ctrl / tot, conv_gbps,
               macs / (gemm / 1000.0) / 1e9);
    }
    ds4_gpu_tensor_free(out);
    ds4_gpu_tensor_free(xq8);
    ds4_gpu_tensor_free(xf32);
    ds4_gpu_tensor_free(shadow);
    free(model);
    return 1;
}

static double bench_q6k_f32(uint32_t in_dim, uint32_t out_dim, uint32_t n_tok,
                            double *gbps_out) {
    if ((in_dim & 255u) || in_dim == 0 || out_dim == 0 || n_tok == 0)
        exit(1);
    const uint64_t blocks = in_dim / 256u;
    const uint64_t weight_bytes = (uint64_t)out_dim * blocks * 210u;
    const uint64_t x_bytes = (uint64_t)n_tok * in_dim * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_tok * out_dim * sizeof(float);
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(weight_bytes);
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(x_bytes);
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(out_bytes);
    if (!wt || !x || !out) exit(1);
    memset(ds4_gpu_tensor_contents(wt), 0x11, weight_bytes);
    memset(ds4_gpu_tensor_contents(x), 0, x_bytes);
    double times[64];
    for (int it = 0; it < N_ITER + N_WARMUP; it++) {
        double t0 = now_ms();
        if (!ds4_gpu_begin_commands()) exit(1);
        int rc = ds4_gpu_matmul_q6_k_tensor(
            out, ds4_gpu_tensor_contents(wt), weight_bytes, 0,
            in_dim, out_dim, x, n_tok);
        if (!rc) {
            fprintf(stderr, "q6k f32 dispatch failed in_dim=%u out=%u n_tok=%u\n",
                    in_dim, out_dim, n_tok);
            exit(1);
        }
        if (!ds4_gpu_end_commands()) exit(1);
        if (it >= N_WARMUP) times[it - N_WARMUP] = now_ms() - t0;
    }
    double ms = median(times, N_ITER);
    if (gbps_out) *gbps_out = (double)weight_bytes / (ms / 1000.0) / 1e9;
    ds4_gpu_tensor_free(wt);
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(out);
    return ms;
}

static double bench_q80(uint32_t in_dim, uint32_t out_dim, uint32_t n_tok, double *gbps_out) {
    if ((in_dim & 31u) || in_dim==0 || out_dim==0 || n_tok==0) { fprintf(stderr,"bad dims q80\n"); exit(1); }
    uint64_t row_bytes = (uint64_t)(in_dim / 32u) * 34u;
    uint64_t weight_bytes = (uint64_t)out_dim * row_bytes;
    uint64_t x_bytes = (uint64_t)n_tok * in_dim * 4u;
    uint64_t out_bytes = (uint64_t)n_tok * out_dim * 4u;
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(weight_bytes);
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(x_bytes);
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(out_bytes);
    if (!wt || !x || !out) { fprintf(stderr,"alloc q80 failed\n"); exit(1); }
    memset(ds4_gpu_tensor_contents(wt), 0x11, weight_bytes);
    memset(ds4_gpu_tensor_contents(x), 0x00, x_bytes);
    double times[64];
    for (int it=0; it<N_ITER+N_WARMUP; it++) {
        double t0 = now_ms();
        if (!ds4_gpu_begin_commands()) exit(1);
        int rc = ds4_gpu_matmul_q8_0_tensor(out, ds4_gpu_tensor_contents(wt), weight_bytes, 0, in_dim, out_dim, x, n_tok);
        if (!rc) { fprintf(stderr,"q80 failed\n"); exit(1); }
        if (!ds4_gpu_end_commands()) exit(1);
        double dt = now_ms() - t0;
        if (it >= N_WARMUP) times[it - N_WARMUP] = dt;
    }
    double ms = median(times, N_ITER);
    if (gbps_out) *gbps_out = (double)weight_bytes / (ms/1000.0) / 1e9;
    ds4_gpu_tensor_free(wt); ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(out);
    return ms;
}

/* Exact full-shape Q4_K/Q8_K logits fixture for the activation-LDS A/B.  Every
 * Q4 group has d=1, dmin=0, scale=1 and nibble q=1.  The activation contains
 * signed values, so the packed path's byte sign extension is exercised by the
 * numerical reference rather than only by an all-positive smoke test. */
static double fill_q4_q8k_logits_fixture(void *model, uint64_t weight_bytes,
                                          ds4_gpu_tensor *x,
                                          uint32_t blocks) {
    memset(model, 0, (size_t)weight_bytes);
    for (uint64_t b = 0; b < weight_bytes / 144u; b++) {
        uint8_t *p = (uint8_t *)model + b * 144u;
        p[0] = 0x00; p[1] = 0x3c;       /* f16 d = 1 */
        p[2] = 0x00; p[3] = 0x00;       /* f16 dmin = 0 */
        memset(p + 4u, 1, 12u);         /* all Q4_K scales/minima = 1 */
        memset(p + 16u, 0x11, 128u);    /* every Q4 nibble = 1 */
    }

    uint8_t *xp = ds4_gpu_tensor_contents(x);
    memset(xp, 0, (size_t)blocks * 292u);
    double expected = 0.0;
    for (uint32_t block = 0; block < blocks; block++) {
        uint8_t *p = xp + (uint64_t)block * 292u;
        const float xd = 1.0f;
        memcpy(p, &xd, sizeof(xd));
        int8_t *q = (int8_t *)(p + 4u);
        for (uint32_t i = 0; i < 256u; i++) {
            q[i] = (int8_t)((i % 13u) - 6);
            expected += (double)q[i];
        }
    }
    return expected;
}

/* Same-session GPU-timestamp A/B for the production output/logits Q4_K x
 * Q8_K rows4 dispatch.  This is deliberately the exact 2560 -> 248320,
 * one-token shape: 10 Q4_K/Q8_K blocks per row and grid 62080x1.  The direct
 * dispatch keeps wrapper selection out of the measurement while preserving
 * the production 40-byte ABI and dispatch geometry. */
static int bench_q4k_q8k_logits_packed_activation(void) {
    const uint32_t in_dim = 2560u;
    const uint32_t out_dim = 248320u;
    const uint32_t n_tok = 1u;
    const uint32_t blocks = in_dim / 256u;
    const uint64_t weight_bytes = (uint64_t)out_dim * blocks * 144u;
    const uint64_t x_bytes = (uint64_t)blocks * 292u;
    const uint64_t out_bytes = (uint64_t)out_dim * sizeof(float);
    const int total = N_ITER + N_WARMUP;
    void *model = NULL;
    ds4_gpu_tensor *x = NULL;
    ds4_gpu_tensor *out_base = NULL;
    ds4_gpu_tensor *out_packed = NULL;
    iq4_timestamp_pool timestamps = {0};
    int timestamps_live = 0;
    int ok = 1;

    if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 ||
        !model) {
        fprintf(stderr, "Q4 logits packed-act bench: model allocation failed\n");
        return 0;
    }
    x = ds4_gpu_tensor_alloc(x_bytes);
    out_base = ds4_gpu_tensor_alloc(out_bytes);
    out_packed = ds4_gpu_tensor_alloc(out_bytes);
    if (!x || !out_base || !out_packed) {
        fprintf(stderr, "Q4 logits packed-act bench: tensor allocation failed\n");
        ok = 0;
        goto cleanup;
    }
    const double expected =
        fill_q4_q8k_logits_fixture(model, weight_bytes, x, blocks);
    if (!ds4_gpu_set_model_map(model, weight_bytes)) {
        fprintf(stderr, "Q4 logits packed-act bench: model registration failed\n");
        ok = 0;
        goto cleanup;
    }
    memset(ds4_gpu_tensor_contents(out_base), 0, (size_t)out_bytes);
    memset(ds4_gpu_tensor_contents(out_packed), 0, (size_t)out_bytes);
    ds4_vk_note_host_write();

    VkPipeline base = ds4_vk_pipeline_get_named(
        vk_matvec_q4_k_q8_k_dp4_rows4_spv,
        vk_matvec_q4_k_q8_k_dp4_rows4_spv_len, NULL,
        "Q4_K_Q8K_LOGITS_ROWS4_BASELINE_PACKED_ACT_AB");
    VkPipeline packed = ds4_vk_pipeline_get_named(
        vk_matvec_q4_k_q8_k_dp4_rows4_packed_act_spv,
        vk_matvec_q4_k_q8_k_dp4_rows4_packed_act_spv_len, NULL,
        "Q4_K_Q8K_LOGITS_ROWS4_PACKED_ACT_AB");
    if (!base || !packed) {
        fprintf(stderr, "Q4 logits packed-act bench: pipeline creation failed\n");
        ok = 0;
        goto cleanup;
    }
    if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(2 * total))) {
        fprintf(stderr, "Q4 logits packed-act bench: timestamp pool creation failed\n");
        ok = 0;
        goto cleanup;
    }
    timestamps_live = 1;
    const double timestamp_period_ns = (double)timestamps.period_ns;
    double base_host[64] = {0}, packed_host[64] = {0};
    double base_gpu[64] = {0}, packed_gpu[64] = {0};

    for (int it = 0; it < total && ok; it++) {
        const uint32_t sample = it >= N_WARMUP
            ? (uint32_t)(it - N_WARMUP) : 0u;
        for (uint32_t variant = 0; variant < 2u; variant++) {
            const double t0 = now_ms();
            const int began = ds4_gpu_begin_commands();
            VkCommandBuffer cb = ds4_vk_target_cb();
            const uint32_t pair = variant == 0u
                ? (uint32_t)it : (uint32_t)(total + it);
            int dispatched = 0;
            if (began && cb) {
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u);
                dispatched = q4_q8_direct_dispatch(
                    variant == 0u ? base : packed, model, x,
                    variant == 0u ? out_base : out_packed,
                    in_dim, out_dim, n_tok);
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u + 1u);
            }
            const int ended = began ? ds4_gpu_end_commands() : 0;
            double gpu_ms = 0.0;
            if (!began || !cb || !dispatched || !ended ||
                !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                fprintf(stderr,
                        "Q4 logits packed-act bench: dispatch failed variant=%s iter=%d\n",
                        variant == 0u ? "baseline" : "packed", it);
                ok = 0;
                break;
            }
            if (it >= N_WARMUP) {
                if (variant == 0u) {
                    base_gpu[sample] = gpu_ms;
                    base_host[sample] = now_ms() - t0;
                } else {
                    packed_gpu[sample] = gpu_ms;
                    packed_host[sample] = now_ms() - t0;
                }
            }
        }
    }
    if (!ok) goto cleanup;

    const float *base_out = ds4_gpu_tensor_contents(out_base);
    const float *packed_out = ds4_gpu_tensor_contents(out_packed);
    double base_err = 0.0, packed_err = 0.0, max_diff = 0.0;
    int finite = 1;
    for (uint32_t i = 0; i < out_dim; i++) {
        const double bv = base_out[i], pv = packed_out[i];
        if (!isfinite(bv) || !isfinite(pv)) finite = 0;
        const double be = fabs(bv - expected);
        const double pe = fabs(pv - expected);
        const double de = fabs(bv - pv);
        if (be > base_err) base_err = be;
        if (pe > packed_err) packed_err = pe;
        if (de > max_diff) max_diff = de;
    }
    const sample_summary bh = summarize_samples(base_host, N_ITER);
    const sample_summary ph = summarize_samples(packed_host, N_ITER);
    const sample_summary bg = summarize_samples(base_gpu, N_ITER);
    const sample_summary pg = summarize_samples(packed_gpu, N_ITER);
    printf("Q4_K_Q8K_LOGITS_PACKED_ACT shape=%ux%u tokens=%u local=32x1 "
           "rows_per_wg=4 grid=%ux%u blocks=%u weight_bytes=%llu "
           "x_bytes=%llu timestamp_period_ns=%.3f\n",
           in_dim, out_dim, n_tok, (out_dim + 3u) / 4u, n_tok, blocks,
           (unsigned long long)weight_bytes, (unsigned long long)x_bytes,
           timestamp_period_ns);
    printf("Q4_K_Q8K_LOGITS_PACKED_ACT_BASELINE p50_ms=%.6f p95_ms=%.6f "
           "min_ms=%.6f gpu_p50_ms=%.6f gpu_p95_ms=%.6f gpu_min_ms=%.6f "
           "max_abs=%.9g expected=%.9g\n",
           bh.p50, bh.p95, bh.min, bg.p50, bg.p95, bg.min,
           base_err, expected);
    printf("Q4_K_Q8K_LOGITS_PACKED_ACT_PACKED p50_ms=%.6f p95_ms=%.6f "
           "min_ms=%.6f gpu_p50_ms=%.6f gpu_p95_ms=%.6f gpu_min_ms=%.6f "
           "max_abs=%.9g expected=%.9g\n",
           ph.p50, ph.p95, ph.min, pg.p50, pg.p95, pg.min,
           packed_err, expected);
    const int correct = finite && base_err <= 1e-3 &&
                        packed_err <= 1e-3 && max_diff <= 1e-3;
    const int win = correct && pg.p50 < bg.p50;
    printf("Q4_K_Q8K_LOGITS_PACKED_ACT_RESULT %s correct=%s "
           "max_diff=%.9g gpu_p50_ratio=%.6f gpu_p95_ratio=%.6f\n",
           win ? "WIN" : "LOSS", correct ? "yes" : "no", max_diff,
           pg.p50 / bg.p50, pg.p95 / bg.p95);
    ok = win;

cleanup:
    if (ok && getenv("DS4_QWEN_Q4_DUMP_REGS"))
        ds4_vk_pipeline_dump_regs();
    if (timestamps_live) iq4_timestamp_pool_destroy(&timestamps);
    ds4_gpu_tensor_free(out_packed);
    ds4_gpu_tensor_free(out_base);
    ds4_gpu_tensor_free(x);
    free(model);
    return ok;
}

/* Full output-head fixture.  Unlike the old proxy benchmark, this uses the same
 * activation-quantized ABI as the Qwen executor and therefore exercises the
 * real 2560 -> 248320 Q4_K x Q8_K path (including the packed-dot variant).
 * The model arena owns a translated copy of the aligned host span, exactly as
 * the normal loader does; no proxy extrapolation is used. */
static double bench_q4k_q8k_output(uint32_t n_tok, double *gbps_out) {
    const uint32_t in_dim = 2560u;
    const uint32_t out_dim = 248320u;
    const uint32_t blocks_per_row = in_dim / 256u;
    const uint64_t row_bytes = (uint64_t)blocks_per_row * 144u;
    const uint64_t weight_bytes = (uint64_t)out_dim * row_bytes;
    const uint64_t x_bytes = (uint64_t)n_tok * blocks_per_row * 292u;
    const uint64_t out_bytes = (uint64_t)n_tok * out_dim * sizeof(float);
    void *model = NULL;
    if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 || !model) {
        fprintf(stderr, "alloc full Q4_K output model failed (%llu bytes)\n",
                (unsigned long long)weight_bytes);
        exit(1);
    }
    memset(model, 0x11, (size_t)weight_bytes);
    for (uint64_t b = 0; b < (uint64_t)out_dim * blocks_per_row; b++) {
        uint8_t *p = (uint8_t *)model + b * 144u;
        /* finite Q4_K metadata; payload remains synthetic */
        p[0] = 0x00; p[1] = 0x3c;       /* d = 1 */
        p[2] = 0x00; p[3] = 0x00;       /* dmin = 0 */
    }
    if (!ds4_gpu_set_model_map(model, weight_bytes)) {
        fprintf(stderr, "set full Q4_K output model failed\n");
        free(model); exit(1);
    }
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(x_bytes);
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(out_bytes);
    if (!x || !out) { fprintf(stderr, "alloc full Q4_K output tensors failed\n"); exit(1); }
    uint8_t *xp = ds4_gpu_tensor_contents(x);
    memset(xp, 0, (size_t)x_bytes);
    for (uint64_t b = 0; b < (uint64_t)n_tok * blocks_per_row; b++) {
        float d = 1.0f;
        memcpy(xp + b * 292u, &d, sizeof(d));
        memset(xp + b * 292u + 4u, 1, 256u);
    }
    double times[64];
    for (int it = 0; it < N_ITER + N_WARMUP; it++) {
        double t0 = now_ms();
        if (!ds4_gpu_begin_commands()) exit(1);
        int rc = ds4_gpu_matmul_q4_k_q8_k_tensor(
            out, model, weight_bytes, 0, in_dim, out_dim, x, n_tok);
        if (!rc) { fprintf(stderr, "full Q4_K x Q8_K output dispatch failed\n"); exit(1); }
        if (!ds4_gpu_end_commands()) exit(1);
        double dt = now_ms() - t0;
        if (it >= N_WARMUP) times[it - N_WARMUP] = dt;
    }
    double ms = median(times, N_ITER);
    if (gbps_out) *gbps_out = (double)weight_bytes / (ms / 1000.0) / 1e9;
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(out);
    free(model);
    return ms;
}

static double bench_qwen_hc_one(uint32_t n_tok, double *gbps_out) {
    // HC: 10240 -> 320 -> 10240 path as in ds4.c qwen_vulkan_hc_mix_batch
    // Do it as two q8_0 matvecs + silu + reconstruct + reduce (approx)
    // For bench simplicity, measure the two matvecs only — dominant.
    uint32_t hc_dim = 10240, low = 320;
    uint64_t down_bytes = (uint64_t)low * (hc_dim/32u)*34u;
    uint64_t up_bytes = (uint64_t)hc_dim * (low/32u)*34u;
    (void)down_bytes; (void)up_bytes;
    // bench down 10240->320 and up 320->10240 together
    double gbps_down, gbps_up;
    double ms_down = bench_q80(hc_dim, low, n_tok, &gbps_down);
    double ms_up = bench_q80(low, hc_dim, n_tok, &gbps_up);
    if (gbps_out) *gbps_out = (down_bytes + up_bytes) / ((ms_down+ms_up)/1000.0) / 1e9;
    return ms_down + ms_up;
}

/* Real selected IQ2_XS gate/up geometry: ten experts, ten selected slots,
 * 2560 input and 640 output rows.  This deliberately calls the selected
 * Qwen wrapper instead of the Q8_0 proxy used by the old microbench. */
static double bench_iq2_selected(uint32_t n_tokens, double *gbps_out) {
    const uint32_t in_dim = 2560u, out_dim = 640u;
    const uint32_t n_experts = 10u, n_slots = 10u;
    const uint32_t blocks = in_dim / 256u;
    const uint64_t expert_stride = (uint64_t)out_dim * blocks * 74u;
    const uint64_t weight_bytes = (uint64_t)n_experts * expert_stride;
    const uint64_t selected_bytes = (uint64_t)n_tokens * n_slots * sizeof(uint32_t);
    const uint64_t x_bytes = (uint64_t)n_tokens * blocks * 292u;
    const uint64_t out_bytes = (uint64_t)n_tokens * n_slots * out_dim * sizeof(float);
    void *model = NULL;
    if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 || !model)
        exit(1);
    memset(model, 0x11, (size_t)weight_bytes);
    for (uint64_t b = 0; b < (uint64_t)n_experts * out_dim * blocks; b++) {
        uint8_t *p = (uint8_t *)model + b * 74u;
        p[0] = 0x00; p[1] = 0x3c; /* finite d=1 */
    }
    if (!ds4_gpu_set_model_map(model, weight_bytes)) exit(1);
    ds4_gpu_tensor *sel = ds4_gpu_tensor_alloc(selected_bytes);
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(x_bytes);
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(out_bytes);
    if (!sel || !x || !out) exit(1);
    uint32_t *s = ds4_gpu_tensor_contents(sel);
    for (uint32_t t = 0; t < n_tokens; t++)
        for (uint32_t slot = 0; slot < n_slots; slot++)
            s[t * n_slots + slot] = slot;
    uint8_t *xp = ds4_gpu_tensor_contents(x);
    memset(xp, 0, (size_t)x_bytes);
    for (uint64_t b = 0; b < (uint64_t)n_tokens * blocks; b++) {
        float d = 1.0f;
        memcpy(xp + b * 292u, &d, sizeof(d));
        memset(xp + b * 292u + 4u, 1, 256u);
    }
    double times[64];
    for (int it = 0; it < N_ITER + N_WARMUP; it++) {
        double t0 = now_ms();
        if (!ds4_gpu_begin_commands()) exit(1);
        int rc = ds4_gpu_matmul_iq2_xs_q8_k_selected_tensor(
            out, model, weight_bytes, 0, expert_stride, n_experts, n_slots,
            in_dim, out_dim, sel, x, n_tokens);
        if (!rc) { fprintf(stderr, "IQ2 selected dispatch failed\n"); exit(1); }
        if (!ds4_gpu_end_commands()) exit(1);
        double dt = now_ms() - t0;
        if (it >= N_WARMUP) times[it - N_WARMUP] = dt;
    }
    double ms = median(times, N_ITER);
    if (gbps_out)
        *gbps_out = (double)weight_bytes / (ms / 1000.0) / 1e9;
    ds4_gpu_tensor_free(sel);
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(out);
    free(model);
    return ms;
}

static void init_iq2_q8k_packed_activation_model(void *model,
                                                  uint64_t weight_bytes);

/* Exact-shape probe for the production F2 grouped IQ2_XS gate/up consumer.
 * One synthetic expert is given M_e rowlist entries, K=2560 and N=640.  The
 * shader is dispatched through the same 4-row/expert workgroup geometry used
 * by ds4_vulkan.c; no padding or selected-row wrapper is involved.  This is a
 * profiling probe, not a model-path change. */
typedef struct {
    uint64_t gate_bases, up_bases, x, dst_gate, dst_up, entries, offsets;
    uint32_t in_dim, out_dim, n_slots, n_tokens, n_total_experts, n_owned;
} iq2_grouped_gate_pc;

_Static_assert(sizeof(iq2_grouped_gate_pc) == 80,
               "grouped IQ2 gate push constants must remain 80 bytes");

static int iq2_grouped_dispatch(VkPipeline pipeline,
                                const iq2_grouped_gate_pc *pc) {
    return pipeline && pc && ds4_vk_dispatch(
        pipeline, pc, sizeof(*pc), (pc->out_dim + 3u) / 4u, 1u, 1u);
}

static int bench_iq2_grouped_me(void) {
    const uint32_t in_dim = 2560u;
    const uint32_t out_dim = 640u;
    const uint32_t blocks = in_dim / 256u;
    const uint32_t m_values[] = { 1u, 2u, 4u, 8u, 16u, 24u,
                                  32u, 48u, 64u, 96u, 128u };
    const size_t n_shapes = sizeof(m_values) / sizeof(m_values[0]);
    const uint64_t row_bytes = (uint64_t)blocks * 74u;
    const uint64_t matrix_bytes = (uint64_t)out_dim * row_bytes;
    const uint64_t weight_bytes = matrix_bytes * 2u; /* gate + up */
    const uint64_t max_x_bytes = (uint64_t)m_values[n_shapes - 1u] *
                                 blocks * 292u;
    const uint64_t max_out_bytes = (uint64_t)m_values[n_shapes - 1u] *
                                   out_dim * sizeof(float);
    const uint64_t max_entries_bytes =
        (uint64_t)m_values[n_shapes - 1u] * 4u * sizeof(uint32_t);
    void *model = NULL;
    ds4_gpu_tensor *x = NULL, *dst_gate = NULL, *dst_up = NULL;
    ds4_gpu_tensor *entries = NULL, *offsets = NULL;
    ds4_gpu_tensor *gate_bases = NULL, *up_bases = NULL;
    iq4_timestamp_pool timestamps = {0};
    int ok = 1;

    if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 || !model) {
        fprintf(stderr, "IQ2 grouped M_e bench: model allocation failed\n");
        return 0;
    }
    init_iq2_q8k_packed_activation_model(model, weight_bytes);
    x = ds4_gpu_tensor_alloc(max_x_bytes);
    dst_gate = ds4_gpu_tensor_alloc(max_out_bytes);
    dst_up = ds4_gpu_tensor_alloc(max_out_bytes);
    entries = ds4_gpu_tensor_alloc(max_entries_bytes);
    offsets = ds4_gpu_tensor_alloc(2u * sizeof(uint32_t));
    gate_bases = ds4_gpu_tensor_alloc(sizeof(uint64_t));
    up_bases = ds4_gpu_tensor_alloc(sizeof(uint64_t));
    if (!x || !dst_gate || !dst_up || !entries || !offsets ||
        !gate_bases || !up_bases) {
        fprintf(stderr, "IQ2 grouped M_e bench: tensor allocation failed\n");
        ok = 0;
        goto cleanup;
    }
    if (!ds4_gpu_set_model_map(model, weight_bytes)) {
        fprintf(stderr, "IQ2 grouped M_e bench: model registration failed\n");
        ok = 0;
        goto cleanup;
    }
    uint64_t *gb = ds4_gpu_tensor_contents(gate_bases);
    uint64_t *ub = ds4_gpu_tensor_contents(up_bases);
    gb[0] = ds4_vk_addr_of(model);
    ub[0] = ds4_vk_addr_of((uint8_t *)model + matrix_bytes);
    uint32_t *off = ds4_gpu_tensor_contents(offsets);
    off[0] = 0u;
    ds4_vk_note_host_write();

    VkPipeline pipeline = ds4_vk_pipeline_get_named(
        vk_qwen_moe_grouped_iq2_xs_spv,
        vk_qwen_moe_grouped_iq2_xs_spv_len, NULL,
        "QWEN_MOE_GROUPED_IQ2_XS_ME_BASE");
    if (!pipeline) {
        fprintf(stderr, "IQ2 grouped M_e bench: pipeline creation failed\n");
        ok = 0;
        goto cleanup;
    }

    printf("IQ2_GROUPED_ME shape=%ux%u quant=IQ2_XSxQ8_K "
           "local=32x1 rows_per_wg=4 grid_x=%u "
           "weight_bytes=%llu\n",
           in_dim, out_dim, (out_dim + 3u) / 4u,
           (unsigned long long)weight_bytes);

    const int total = N_ITER + N_WARMUP;
    for (size_t shape = 0; shape < n_shapes && ok; shape++) {
        const uint32_t m = m_values[shape];
        const uint64_t x_bytes = (uint64_t)m * blocks * 292u;
        const uint64_t out_bytes = (uint64_t)m * out_dim * sizeof(float);
        uint8_t *xp = ds4_gpu_tensor_contents(x);
        memset(xp, 0, (size_t)x_bytes);
        for (uint64_t b = 0; b < (uint64_t)m * blocks; b++) {
            float d = 1.0f;
            memcpy(xp + b * 292u, &d, sizeof(d));
            memset(xp + b * 292u + 4u, 1, 256u);
        }
        uint32_t *ep = ds4_gpu_tensor_contents(entries);
        for (uint32_t row = 0; row < m; row++) {
            ep[row * 4u + 0u] = row;
            ep[row * 4u + 1u] = 0u;
            ep[row * 4u + 2u] = 0u;
            ep[row * 4u + 3u] = 0u;
        }
        off[1] = m;
        memset(ds4_gpu_tensor_contents(dst_gate), 0, (size_t)out_bytes);
        memset(ds4_gpu_tensor_contents(dst_up), 0, (size_t)out_bytes);
        ds4_vk_note_host_write();

        double base_samples[N_ITER];
        if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)total)) {
            fprintf(stderr, "IQ2 grouped M_e bench: timestamp pool failed M=%u\n", m);
            ok = 0;
            break;
        }
        for (int it = 0; it < total && ok; it++) {
            const uint32_t pair = (uint32_t)it;
            const int began = ds4_gpu_begin_commands();
            VkCommandBuffer cb = ds4_vk_target_cb();
            iq2_grouped_gate_pc pc = {
                .gate_bases = ds4_vk_addr_of(ds4_gpu_tensor_contents(gate_bases)),
                .up_bases = ds4_vk_addr_of(ds4_gpu_tensor_contents(up_bases)),
                .x = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
                .dst_gate = ds4_vk_addr_of(ds4_gpu_tensor_contents(dst_gate)),
                .dst_up = ds4_vk_addr_of(ds4_gpu_tensor_contents(dst_up)),
                .entries = ds4_vk_addr_of(ds4_gpu_tensor_contents(entries)),
                .offsets = ds4_vk_addr_of(ds4_gpu_tensor_contents(offsets)),
                .in_dim = in_dim, .out_dim = out_dim, .n_slots = 1u,
                .n_tokens = m, .n_total_experts = 1u, .n_owned = 1u };
            int dispatched = 0;
            if (began && cb) {
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u);
                dispatched = iq2_grouped_dispatch(pipeline, &pc);
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u + 1u);
            }
            const int ended = began ? ds4_gpu_end_commands() : 0;
            double gpu_ms = 0.0;
            if (!began || !cb || !dispatched || !ended ||
                !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                fprintf(stderr, "IQ2 grouped M_e bench: dispatch failed M=%u iter=%d\n",
                        m, it);
                ok = 0;
                break;
            }
            if (it >= N_WARMUP) base_samples[it - N_WARMUP] = gpu_ms;
        }
        iq4_timestamp_pool_destroy(&timestamps);
        if (!ok) break;
        const sample_summary bs = summarize_samples(base_samples, N_ITER);
        const float *gp = ds4_gpu_tensor_contents(dst_gate);
        const float *up = ds4_gpu_tensor_contents(dst_up);
        int finite = 1;
        for (uint64_t i = 0; i < (uint64_t)m * out_dim; i++) {
            if (!isfinite(gp[i]) || !isfinite(up[i])) finite = 0;
        }
        const double bytes_per_pass = (double)matrix_bytes * 2.0 +
                                      (double)m * blocks * 292.0;
        const double base_gbps = bytes_per_pass / (bs.p50 / 1000.0) / 1e9;
        printf("IQ2_GROUPED_ME_RESULT M=%u gpu_p50_ms=%.6f "
               "gpu_p95_ms=%.6f gpu_min_ms=%.6f effective_GBps=%.3f "
               "finite=%s entries=%u\n",
               m, bs.p50, bs.p95, bs.min, base_gbps,
               finite ? "yes" : "no", m);
    }

cleanup:
    iq4_timestamp_pool_destroy(&timestamps);
    ds4_gpu_tensor_free(up_bases);
    ds4_gpu_tensor_free(gate_bases);
    ds4_gpu_tensor_free(offsets);
    ds4_gpu_tensor_free(entries);
    ds4_gpu_tensor_free(dst_up);
    ds4_gpu_tensor_free(dst_gate);
    ds4_gpu_tensor_free(x);
    free(model);
    return ok;
}

/* Decode-free upper-bound probe.  The timed shader consumes a transient,
 * host-prepared representation of the same IQ2_XS bytes: each code is
 * expanded to its exact signed grid byte, each four-code scale group is
 * expanded to the exact (2*n+1) integer factor, and d=fp16(1) is represented
 * as f32.  No requantization or alternate arithmetic is used. */
typedef struct {
    uint64_t wq, wsc, wd, x, dst_gate, dst_up, entries, offsets;
    uint32_t in_dim, out_dim, n_slots, n_tokens, n_total_experts, n_owned;
} iq2_predecoded_pc;

_Static_assert(sizeof(iq2_predecoded_pc) == 88,
               "predecoded IQ2 push constants must remain 88 bytes");

static int iq2_predecoded_dispatch(VkPipeline pipeline,
                                   const iq2_predecoded_pc *pc) {
    return pipeline && pc && ds4_vk_dispatch(
        pipeline, pc, sizeof(*pc), (pc->out_dim + 3u) / 4u, 1u, 1u);
}

typedef struct {
    uint16_t d;
    uint16_t qs[32];
    uint8_t scales[8];
} iq2_probe_block;

_Static_assert(sizeof(iq2_probe_block) == 74,
               "IQ2_XS diagnostic block must remain 74 bytes");

static uint8_t iq2_probe_signs(uint32_t code) {
    return (uint8_t)(code ^ ((uint32_t)__builtin_popcount(code) & 1u ? 128u : 0u));
}

static void init_iq2_decode_probe_model(void *model,
                                        uint32_t out_dim,
                                        uint32_t blocks) {
    const uint64_t matrix_bytes = (uint64_t)out_dim * blocks * 74u;
    memset(model, 0, (size_t)(matrix_bytes * 2u));
    for (uint32_t matrix = 0; matrix < 2u; matrix++) {
        uint8_t *base = (uint8_t *)model + (uint64_t)matrix * matrix_bytes;
        for (uint32_t row = 0; row < out_dim; row++) {
            for (uint32_t b = 0; b < blocks; b++) {
                iq2_probe_block *blk = (iq2_probe_block *)
                    (base + ((uint64_t)row * blocks + b) * 74u);
                blk->d = 0x3c00u; /* fp16(1), exact production epilogue */
                for (uint32_t c = 0; c < 32u; c++) {
                    const uint32_t grid =
                        (matrix * 97u + row * 11u + b * 17u + c * 29u) & 511u;
                    const uint32_t sign =
                        (matrix * 13u + row * 7u + b * 5u + c * 3u) & 127u;
                    blk->qs[c] = (uint16_t)(grid | (sign << 9u));
                }
                for (uint32_t i = 0; i < 8u; i++) {
                    const uint8_t lo = (uint8_t)((matrix + row + b + i) & 15u);
                    const uint8_t hi = (uint8_t)((matrix * 3u + row +
                                                   b * 2u + i * 5u) & 15u);
                    blk->scales[i] = (uint8_t)(lo | (hi << 4u));
                }
            }
        }
    }
}

/* Benchmark-only IQ4_NL decode-free upper bound.  The raw IQ4 block is
 * 2-byte fp16 scale plus sixteen nibbles; the diagnostic representation
 * stores the exact signed codebook value for each nibble in the same 18-byte
 * footprint.  It is not a model format or a production cache. */
typedef struct {
    uint64_t down_bases, mid_q8, entries, offsets, down_slots, partials;
    uint32_t in_dim, out_dim, n_slots, n_tokens, n_total_experts, n_owned;
} iq4_grouped_down_pc;

_Static_assert(sizeof(iq4_grouped_down_pc) == 72,
               "IQ4 grouped down push constants must remain 72 bytes");

static const int8_t iq4_nl_probe_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static void init_iq4_decode_free_model(void *raw, void *decoded,
                                        uint32_t out_dim, uint32_t blocks) {
    const uint64_t raw_matrix_bytes = (uint64_t)out_dim * blocks * 18u;
    const uint64_t decoded_matrix_bytes = (uint64_t)out_dim * blocks * 34u;
    memset(raw, 0, (size_t)raw_matrix_bytes);
    memset(decoded, 0, (size_t)decoded_matrix_bytes);
    for (uint32_t row = 0; row < out_dim; row++) {
        for (uint32_t b = 0; b < blocks; b++) {
            uint8_t *src = (uint8_t *)raw +
                ((uint64_t)row * blocks + b) * 18u;
            uint8_t *dst = (uint8_t *)decoded +
                ((uint64_t)row * blocks + b) * 34u;
            src[0] = dst[0] = 0x00u;
            src[1] = dst[1] = 0x3cu; /* fp16(1), exact epilogue */
            for (uint32_t i = 0; i < 16u; i++) {
                const uint32_t nib = (row * 7u + b * 11u + i * 3u) & 15u;
                uint8_t *q = src + 2u + i / 2u;
                *q |= (uint8_t)(nib << ((i & 1u) * 4u));
            }
            for (uint32_t i = 0; i < 32u; i++) {
                const uint8_t packed = src[2u + (i & 15u)];
                const uint32_t nib = i < 16u
                    ? (packed & 15u) : ((packed >> 4u) & 15u);
                dst[2u + i] = (uint8_t)iq4_nl_probe_values[nib];
            }
        }
    }
}

static int iq4_grouped_down_dispatch(VkPipeline pipeline,
                                      const iq4_grouped_down_pc *pc) {
    return pipeline && pc && ds4_vk_dispatch(
        pipeline, pc, sizeof(*pc), (pc->out_dim + 3u) / 4u,
        pc->n_total_experts, 1u);
}

static int bench_iq4_decode_free(void) {
    const uint32_t in_dim = 640u;
    const uint32_t out_dim = 2560u;
    const uint32_t blocks = in_dim / 32u;
    const uint32_t m_values[] = { 1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u };
    const uint32_t n_shapes = (uint32_t)(sizeof(m_values) /
                                         sizeof(m_values[0]));
    const uint64_t raw_bytes = (uint64_t)out_dim * blocks * 18u;
    const uint64_t decoded_bytes = (uint64_t)out_dim * blocks * 34u;
    const uint64_t model_bytes = raw_bytes + decoded_bytes;
    const uint32_t max_m = 128u;
    const uint64_t max_x_bytes = (uint64_t)max_m * blocks * 34u;
    const uint64_t max_out_bytes = (uint64_t)max_m * out_dim * sizeof(float);
    const uint64_t max_entries_bytes = (uint64_t)max_m * 4u * sizeof(uint32_t);
    void *model = NULL;
    ds4_gpu_tensor *x = NULL, *entries = NULL, *offsets = NULL;
    ds4_gpu_tensor *down_bases = NULL, *down_slots = NULL, *partials = NULL;
    float *ref_slots = NULL, *ref_partials = NULL;
    iq4_timestamp_pool timestamps = {0};
    int ok = 1;
    if (posix_memalign(&model, 4096u, (size_t)model_bytes) != 0 || !model) {
        fprintf(stderr, "IQ4 decode-free bench: model allocation failed\n");
        return 0;
    }
    const double prep_t0 = now_ms();
    init_iq4_decode_free_model(
        model, (uint8_t *)model + raw_bytes, out_dim, blocks);
    const double prep_ms = now_ms() - prep_t0;
    x = ds4_gpu_tensor_alloc(max_x_bytes);
    entries = ds4_gpu_tensor_alloc(max_entries_bytes);
    offsets = ds4_gpu_tensor_alloc(2u * sizeof(uint32_t));
    down_bases = ds4_gpu_tensor_alloc(sizeof(uint64_t));
    down_slots = ds4_gpu_tensor_alloc(max_out_bytes);
    partials = ds4_gpu_tensor_alloc(max_out_bytes);
    ref_slots = malloc((size_t)max_out_bytes);
    ref_partials = malloc((size_t)max_out_bytes);
    if (!x || !entries || !offsets || !down_bases || !down_slots ||
        !partials || !ref_slots || !ref_partials) {
        fprintf(stderr, "IQ4 decode-free bench: tensor allocation failed\n");
        ok = 0;
        goto cleanup;
    }
    if (!ds4_gpu_set_model_map(model, model_bytes)) {
        fprintf(stderr, "IQ4 decode-free bench: model registration failed\n");
        ok = 0;
        goto cleanup;
    }
    uint32_t *off = ds4_gpu_tensor_contents(offsets);
    uint32_t *ep = ds4_gpu_tensor_contents(entries);
    off[0] = 0u;
    uint64_t *base = ds4_gpu_tensor_contents(down_bases);
    base[0] = ds4_vk_addr_of(model);
    ds4_vk_note_host_write();

    VkPipeline production = ds4_vk_pipeline_get_named(
        vk_qwen_moe_grouped_iq4_nl_spv,
        vk_qwen_moe_grouped_iq4_nl_spv_len, NULL,
        "QWEN_MOE_GROUPED_IQ4_NL_DECODE_FREE_BASE");
    VkPipeline decoded = ds4_vk_pipeline_get_named(
        vk_qwen_moe_grouped_iq4_nl_predecoded_spv,
        vk_qwen_moe_grouped_iq4_nl_predecoded_spv_len, NULL,
        "QWEN_MOE_GROUPED_IQ4_NL_DECODE_FREE_BOUND");
    if (!production || !decoded) {
        fprintf(stderr, "IQ4 decode-free bench: pipeline creation failed\n");
        ok = 0;
        goto cleanup;
    }
    printf("IQ4_DECODE_FREE shape=%ux%u quant=IQ4_NLxQ8_0 local=32x1 "
           "rows_per_wg=4 raw_bytes=%llu decoded_bytes=%llu "
           "decoded_overhead=%.3fx prep_ms=%.3f\n",
           in_dim, out_dim, (unsigned long long)raw_bytes,
           (unsigned long long)decoded_bytes,
           (double)decoded_bytes / (double)raw_bytes, prep_ms);

    const int total = N_ITER + N_WARMUP;
    for (uint32_t si = 0; si < n_shapes && ok; si++) {
        const uint32_t m = m_values[si];
        const uint64_t x_bytes = (uint64_t)m * blocks * 34u;
        const uint64_t out_bytes = (uint64_t)m * out_dim * sizeof(float);
        uint8_t *xp = ds4_gpu_tensor_contents(x);
        memset(xp, 0, (size_t)x_bytes);
        for (uint64_t b = 0; b < (uint64_t)m * blocks; b++) {
            uint16_t one = 0x3c00u;
            memcpy(xp + b * 34u, &one, sizeof(one));
            for (uint32_t k = 0; k < 32u; k++)
                xp[b * 34u + 2u + k] = (uint8_t)(k * 5u + b * 3u);
        }
        for (uint32_t row = 0; row < m; row++) {
            ep[row * 4u + 0u] = row;
            ep[row * 4u + 1u] = 0u;
            ep[row * 4u + 2u] = 0u;
            ep[row * 4u + 3u] = 0u;
        }
        off[1] = m;
        ds4_vk_note_host_write();
        double prod_samples[N_ITER], dec_samples[N_ITER];
        if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(2 * total))) {
            fprintf(stderr, "IQ4 decode-free timestamp pool failed M=%u\n", m);
            ok = 0;
            break;
        }
        for (int it = 0; it < total && ok; it++) {
            iq4_grouped_down_pc pc = {
                .down_bases = ds4_vk_addr_of(ds4_gpu_tensor_contents(down_bases)),
                .mid_q8 = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
                .entries = ds4_vk_addr_of(ds4_gpu_tensor_contents(entries)),
                .offsets = ds4_vk_addr_of(ds4_gpu_tensor_contents(offsets)),
                .down_slots = ds4_vk_addr_of(ds4_gpu_tensor_contents(down_slots)),
                .partials = ds4_vk_addr_of(ds4_gpu_tensor_contents(partials)),
                .in_dim = in_dim, .out_dim = out_dim, .n_slots = 1u,
                .n_tokens = m, .n_total_experts = 1u, .n_owned = 1u };
            const uint32_t bp = (uint32_t)(2 * it);
            const uint32_t cp = bp + 1u;
            base[0] = ds4_vk_addr_of(model);
            ds4_vk_note_host_write();
            int began = ds4_gpu_begin_commands();
            VkCommandBuffer cb = ds4_vk_target_cb();
            int dispatched = 0;
            if (began && cb) {
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, bp * 2u);
                dispatched = iq4_grouped_down_dispatch(production, &pc);
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, bp * 2u + 1u);
            }
            int ended = began ? ds4_gpu_end_commands() : 0;
            double prod_ms = 0.0;
            if (!began || !cb || !dispatched || !ended ||
                !iq4_timestamp_read(&timestamps, bp, &prod_ms)) {
                fprintf(stderr, "IQ4 decode-free production failed M=%u it=%d\n",
                        m, it);
                ok = 0;
                break;
            }
            if (it == N_WARMUP) {
                if (!ds4_gpu_synchronize()) {
                    fprintf(stderr, "IQ4 decode-free production sync failed M=%u\n", m);
                    ok = 0;
                    break;
                }
                memcpy(ref_slots, ds4_gpu_tensor_contents(down_slots),
                       (size_t)out_bytes);
                memcpy(ref_partials, ds4_gpu_tensor_contents(partials),
                       (size_t)out_bytes);
            }
            base[0] = ds4_vk_addr_of((uint8_t *)model + raw_bytes);
            ds4_vk_note_host_write();
            began = ds4_gpu_begin_commands();
            cb = ds4_vk_target_cb();
            dispatched = 0;
            if (began && cb) {
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, cp * 2u);
                dispatched = iq4_grouped_down_dispatch(decoded, &pc);
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, cp * 2u + 1u);
            }
            ended = began ? ds4_gpu_end_commands() : 0;
            double dec_ms = 0.0;
            if (!began || !cb || !dispatched || !ended ||
                !iq4_timestamp_read(&timestamps, cp, &dec_ms)) {
                fprintf(stderr, "IQ4 decode-free decoded failed M=%u it=%d\n",
                        m, it);
                ok = 0;
                break;
            }
            if (it >= N_WARMUP) {
                prod_samples[it - N_WARMUP] = prod_ms;
                dec_samples[it - N_WARMUP] = dec_ms;
            }
            if (it + 1 == total && !ds4_gpu_synchronize()) {
                fprintf(stderr, "IQ4 decode-free decoded sync failed M=%u\n", m);
                ok = 0;
                break;
            }
        }
        iq4_timestamp_pool_destroy(&timestamps);
        if (!ok) break;
        const sample_summary ps = summarize_samples(prod_samples, N_ITER);
        const sample_summary ds = summarize_samples(dec_samples, N_ITER);
        const float *s0 = ref_slots;
        const float *s1 = ds4_gpu_tensor_contents(down_slots);
        const float *p0 = ref_partials;
        const float *p1 = ds4_gpu_tensor_contents(partials);
        double max_abs = 0.0, sum_sq = 0.0;
        uint64_t count = 0u;
        int finite = 1;
        for (uint64_t i = 0; i < (uint64_t)m * out_dim; i++) {
            const float vals[4] = { s0[i], s1[i], p0[i], p1[i] };
            for (int j = 0; j < 4; j++) if (!isfinite(vals[j])) finite = 0;
            const double d0 = (double)s1[i] - (double)s0[i];
            const double d1 = (double)p1[i] - (double)p0[i];
            if (fabs(d0) > max_abs) max_abs = fabs(d0);
            if (fabs(d1) > max_abs) max_abs = fabs(d1);
            sum_sq += d0 * d0 + d1 * d1;
            count += 2u;
        }
        printf("IQ4_DECODE_FREE_RESULT M=%u production_p50_ms=%.6f "
               "candidate_p50_ms=%.6f speedup=%.4fx production_p95_ms=%.6f "
               "candidate_p95_ms=%.6f max_abs=%.9g rms=%.9g nonfinite=%s\n",
               m, ps.p50, ds.p50, ps.p50 / ds.p50, ps.p95, ds.p95,
               max_abs, count ? sqrt(sum_sq / (double)count) : 0.0,
               finite ? "0" : "1");
    }

cleanup:
    iq4_timestamp_pool_destroy(&timestamps);
    free(ref_partials);
    free(ref_slots);
    ds4_gpu_tensor_free(partials);
    ds4_gpu_tensor_free(down_slots);
    ds4_gpu_tensor_free(down_bases);
    ds4_gpu_tensor_free(offsets);
    ds4_gpu_tensor_free(entries);
    ds4_gpu_tensor_free(x);
    free(model);
    return ok;
}

/* Benchmark-only predecoded INT8-WMMA ceiling for IQ4_NL.  The raw matrix is
 * retained for the production grouped-dot4 side; the adjacent B/scale spans
 * are an exact transient representation used only by the diagnostic WMMA
 * shader.  The layout is signed int8 [K][N] plus fp16 scales [N][K/32]. */
typedef struct {
    uint64_t a, b, b_scale, dst;
    uint32_t m, n, k, mp, np, kp, blocks;
} iq4_predecoded_wmma_pc;

_Static_assert(sizeof(iq4_predecoded_wmma_pc) == 64,
               "IQ4 predecoded WMMA push constants must remain 64 bytes");

static int iq4_predecoded_wmma_dispatch(
        VkPipeline pipeline, const iq4_predecoded_wmma_pc *pc,
        uint32_t n, uint32_t m) {
    if (!pipeline || !pc || n == 0u || m == 0u) return 0;
    return ds4_vk_dispatch(pipeline, pc, sizeof(*pc),
                           (n + 15u) / 16u, (m + 15u) / 16u, 1u);
}

static uint16_t iq4_probe_scale_bits(uint32_t row, uint32_t block) {
    /* Finite FP16 scales exercise the one-scale-per-K32 contract while
     * remaining exactly representable in the host fixture. */
    static const uint16_t d[4] = { 0x3c00u, 0x3800u, 0x3e00u, 0x3400u };
    return d[(row + 3u * block) & 3u];
}

static void init_iq4_predecoded_wmma_model(
        void *raw, int8_t *b, uint16_t *b_scale,
        uint32_t out_dim, uint32_t blocks) {
    const uint32_t k = blocks * 32u;
    const uint64_t raw_row_bytes = (uint64_t)blocks * 18u;
    memset(raw, 0, (size_t)((uint64_t)out_dim * raw_row_bytes));
    memset(b, 0, (size_t)((uint64_t)k * out_dim * sizeof(*b)));
    memset(b_scale, 0, (size_t)((uint64_t)out_dim * blocks *
                                sizeof(*b_scale)));
    for (uint32_t row = 0u; row < out_dim; row++) {
        for (uint32_t block = 0u; block < blocks; block++) {
            uint8_t *src = (uint8_t *)raw +
                ((uint64_t)row * blocks + block) * 18u;
            const uint16_t dbits = iq4_probe_scale_bits(row, block);
            src[0] = (uint8_t)(dbits & 0xffu);
            src[1] = (uint8_t)(dbits >> 8u);
            b_scale[(uint64_t)row * blocks + block] = dbits;
            for (uint32_t i = 0u; i < 16u; i++) {
                const uint32_t nib = (row * 7u + block * 11u + i * 3u) & 15u;
                src[2u + i / 2u] |=
                    (uint8_t)(nib << ((i & 1u) * 4u));
            }
            for (uint32_t i = 0u; i < 32u; i++) {
                const uint8_t packed = src[2u + (i & 15u)];
                const uint32_t nib = i < 16u
                    ? (packed & 15u) : ((packed >> 4u) & 15u);
                b[((uint64_t)block * 32u + i) * out_dim + row] =
                    iq4_nl_probe_values[nib];
            }
        }
    }
}

static int bench_iq4_wmma(int transient) {
    const uint32_t in_dim = 640u;
    const uint32_t out_dim = 2560u;
    const uint32_t blocks = in_dim / 32u;
    const uint32_t m_values[] = { 8u, 16u, 32u, 64u, 128u };
    const uint32_t n_shapes = (uint32_t)(sizeof(m_values) /
                                         sizeof(m_values[0]));
    const uint64_t raw_bytes = (uint64_t)out_dim * blocks * 18u;
    const uint64_t b_bytes = (uint64_t)in_dim * out_dim;
    const uint64_t scale_bytes = (uint64_t)out_dim * blocks * 2u;
    const uint64_t wmma_bytes = b_bytes + scale_bytes;
    const uint64_t model_bytes = raw_bytes + wmma_bytes;
    const uint32_t max_m = 128u;
    const uint64_t max_x_bytes = (uint64_t)max_m * blocks * 34u;
    const uint64_t max_out_bytes = (uint64_t)max_m * out_dim * sizeof(float);
    const uint64_t max_entries_bytes = (uint64_t)max_m * 4u * sizeof(uint32_t);
    void *model = NULL;
    ds4_gpu_tensor *x = NULL, *entries = NULL, *offsets = NULL;
    ds4_gpu_tensor *down_bases = NULL, *down_slots = NULL, *partials = NULL;
    ds4_gpu_tensor *dst = NULL;
    float *ref_slots = NULL;
    iq4_timestamp_pool timestamps = {0};
    int ok = 1;
    if (posix_memalign(&model, 4096u, (size_t)model_bytes) != 0 || !model) {
        fprintf(stderr, "IQ4 %s WMMA bench: model allocation failed\n",
                transient ? "transient" : "predecoded");
        return 0;
    }
    const double prep_t0 = now_ms();
    init_iq4_predecoded_wmma_model(
        model, (int8_t *)model + raw_bytes,
        (uint16_t *)((uint8_t *)model + raw_bytes + b_bytes),
        out_dim, blocks);
    const double prep_ms = now_ms() - prep_t0;
    x = ds4_gpu_tensor_alloc(max_x_bytes);
    entries = ds4_gpu_tensor_alloc(max_entries_bytes);
    offsets = ds4_gpu_tensor_alloc(2u * sizeof(uint32_t));
    down_bases = ds4_gpu_tensor_alloc(sizeof(uint64_t));
    down_slots = ds4_gpu_tensor_alloc(max_out_bytes);
    partials = ds4_gpu_tensor_alloc(max_out_bytes);
    dst = ds4_gpu_tensor_alloc(max_out_bytes);
    ref_slots = malloc((size_t)max_out_bytes);
    if (!x || !entries || !offsets || !down_bases || !down_slots ||
        !partials || !dst || !ref_slots) {
        fprintf(stderr, "IQ4 %s WMMA bench: tensor allocation failed\n",
                transient ? "transient" : "predecoded");
        ok = 0;
        goto cleanup;
    }
    if (!ds4_gpu_set_model_map(model, model_bytes)) {
        fprintf(stderr, "IQ4 %s WMMA bench: model registration failed\n",
                transient ? "transient" : "predecoded");
        ok = 0;
        goto cleanup;
    }
    uint32_t *off = ds4_gpu_tensor_contents(offsets);
    uint32_t *ep = ds4_gpu_tensor_contents(entries);
    uint64_t *base = ds4_gpu_tensor_contents(down_bases);
    base[0] = ds4_vk_addr_of(model);
    ds4_vk_note_host_write();

    VkPipeline production = ds4_vk_pipeline_get_named(
        vk_qwen_moe_grouped_iq4_nl_spv,
        vk_qwen_moe_grouped_iq4_nl_spv_len, NULL,
        "QWEN_MOE_GROUPED_IQ4_NL_WMMA_BASE");
    VkPipeline wmma = transient
        ? ds4_vk_pipeline_get_named(
            vk_qwen_int8_wmma_iq4_transient_spv,
            vk_qwen_int8_wmma_iq4_transient_spv_len, NULL,
            "QWEN_MOE_IQ4_TRANSIENT_INT8_WMMA")
        : ds4_vk_pipeline_get_named(
            vk_qwen_int8_wmma_iq4_predecoded_spv,
            vk_qwen_int8_wmma_iq4_predecoded_spv_len, NULL,
            "QWEN_MOE_IQ4_PREDECODED_INT8_WMMA_CEILING");
    if (!production || !wmma) {
        fprintf(stderr, "IQ4 %s WMMA bench: pipeline creation failed\n",
                transient ? "transient" : "predecoded");
        ok = 0;
        goto cleanup;
    }
    printf("IQ4_%s_WMMA shape=%ux%u quant=IQ4_NLxQ8_0 "
           "raw_bytes=%llu wmma_bytes=%llu overhead=%.3fx "
           "prep_ms=%.3f\n",
           transient ? "TRANSIENT" : "PREDECODED",
           in_dim, out_dim, (unsigned long long)raw_bytes,
           (unsigned long long)wmma_bytes,
           (double)wmma_bytes / (double)raw_bytes, prep_ms);

    const int total = N_ITER + N_WARMUP;
    for (uint32_t si = 0u; si < n_shapes && ok; si++) {
        const uint32_t m = m_values[si];
        const uint64_t x_bytes = (uint64_t)m * blocks * 34u;
        const uint64_t out_bytes = (uint64_t)m * out_dim * sizeof(float);
        uint8_t *xp = ds4_gpu_tensor_contents(x);
        memset(xp, 0, (size_t)x_bytes);
        for (uint64_t b = 0u; b < (uint64_t)m * blocks; b++) {
            const uint16_t dbits = iq4_probe_scale_bits((uint32_t)b, 1u);
            memcpy(xp + b * 34u, &dbits, sizeof(dbits));
            for (uint32_t k = 0u; k < 32u; k++) {
                const int v = (int)((k * 5u + b * 3u) % 127u) - 63;
                xp[b * 34u + 2u + k] = (uint8_t)(int8_t)v;
            }
        }
        for (uint32_t row = 0u; row < m; row++) {
            ep[row * 4u + 0u] = row;
            ep[row * 4u + 1u] = 0u;
            ep[row * 4u + 2u] = 0u;
            ep[row * 4u + 3u] = 0u;
        }
        off[0] = 0u;
        off[1] = m;
        memset(ds4_gpu_tensor_contents(down_slots), 0, (size_t)out_bytes);
        memset(ds4_gpu_tensor_contents(partials), 0, (size_t)out_bytes);
        memset(ds4_gpu_tensor_contents(dst), 0, (size_t)out_bytes);
        ds4_vk_note_host_write();
        double prod_samples[N_ITER], wmma_samples[N_ITER];
        if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(2 * total))) {
            fprintf(stderr, "IQ4 predecoded WMMA timestamp pool failed M=%u\n", m);
            ok = 0;
            break;
        }
        for (int it = 0; it < total && ok; it++) {
            iq4_grouped_down_pc ppc = {
                .down_bases = ds4_vk_addr_of(ds4_gpu_tensor_contents(down_bases)),
                .mid_q8 = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
                .entries = ds4_vk_addr_of(ds4_gpu_tensor_contents(entries)),
                .offsets = ds4_vk_addr_of(ds4_gpu_tensor_contents(offsets)),
                .down_slots = ds4_vk_addr_of(ds4_gpu_tensor_contents(down_slots)),
                .partials = ds4_vk_addr_of(ds4_gpu_tensor_contents(partials)),
                .in_dim = in_dim, .out_dim = out_dim, .n_slots = 1u,
                .n_tokens = m, .n_total_experts = 1u, .n_owned = 1u };
            iq4_predecoded_wmma_pc wpc = {
                .a = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
                .b = ds4_vk_addr_of(transient
                    ? (uint8_t *)model
                    : (uint8_t *)model + raw_bytes),
                .b_scale = ds4_vk_addr_of((uint8_t *)model + raw_bytes + b_bytes),
                .dst = ds4_vk_addr_of(ds4_gpu_tensor_contents(dst)),
                .m = m, .n = out_dim, .k = in_dim,
                .mp = m, .np = out_dim, .kp = in_dim, .blocks = blocks };
            const uint32_t bp = (uint32_t)(2 * it);
            const uint32_t cp = bp + 1u;
            base[0] = ds4_vk_addr_of(model);
            ds4_vk_note_host_write();
            int began = ds4_gpu_begin_commands();
            VkCommandBuffer cb = ds4_vk_target_cb();
            int dispatched = 0;
            if (began && cb) {
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, bp * 2u);
                dispatched = iq4_grouped_down_dispatch(production, &ppc);
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, bp * 2u + 1u);
            }
            int ended = began ? ds4_gpu_end_commands() : 0;
            double prod_ms = 0.0;
            if (!began || !cb || !dispatched || !ended ||
                !iq4_timestamp_read(&timestamps, bp, &prod_ms)) {
                fprintf(stderr, "IQ4 %s WMMA production failed M=%u it=%d\n",
                        transient ? "transient" : "predecoded", m, it);
                ok = 0;
                break;
            }
            if (it == N_WARMUP) {
                if (!ds4_gpu_synchronize()) {
                    fprintf(stderr, "IQ4 %s WMMA production sync failed M=%u\n",
                            transient ? "transient" : "predecoded", m);
                    ok = 0;
                    break;
                }
                memcpy(ref_slots, ds4_gpu_tensor_contents(down_slots),
                       (size_t)out_bytes);
            }
            ds4_vk_note_host_write();
            began = ds4_gpu_begin_commands();
            cb = ds4_vk_target_cb();
            dispatched = 0;
            if (began && cb) {
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, cp * 2u);
                dispatched = iq4_predecoded_wmma_dispatch(wmma, &wpc,
                                                          out_dim, m);
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, cp * 2u + 1u);
            }
            ended = began ? ds4_gpu_end_commands() : 0;
            double wmma_ms = 0.0;
            if (!began || !cb || !dispatched || !ended ||
                !iq4_timestamp_read(&timestamps, cp, &wmma_ms)) {
                fprintf(stderr, "IQ4 %s WMMA candidate failed M=%u it=%d\n",
                        transient ? "transient" : "predecoded", m, it);
                ok = 0;
                break;
            }
            if (it >= N_WARMUP) {
                prod_samples[it - N_WARMUP] = prod_ms;
                wmma_samples[it - N_WARMUP] = wmma_ms;
            }
            if (it + 1 == total && !ds4_gpu_synchronize()) {
                fprintf(stderr, "IQ4 %s WMMA candidate sync failed M=%u\n",
                        transient ? "transient" : "predecoded", m);
                ok = 0;
                break;
            }
        }
        iq4_timestamp_pool_destroy(&timestamps);
        if (!ok) break;
        const sample_summary ps = summarize_samples(prod_samples, N_ITER);
        const sample_summary ws = summarize_samples(wmma_samples, N_ITER);
        const float *s0 = ref_slots;
        const float *s1 = ds4_gpu_tensor_contents(dst);
        double max_abs = 0.0, sum_sq = 0.0;
        uint64_t count = 0u;
        int finite = 1;
        for (uint64_t i = 0u; i < (uint64_t)m * out_dim; i++) {
            if (!isfinite(s0[i]) || !isfinite(s1[i])) finite = 0;
            const double d = (double)s1[i] - (double)s0[i];
            if (fabs(d) > max_abs) max_abs = fabs(d);
            sum_sq += d * d;
            count++;
        }
        if (getenv("DS4_IQ4_DEBUG_VALUES") && transient) {
            fprintf(stderr, "IQ4 transient debug M=%u ref=%g,%g,%g,%g "
                    "got=%g,%g,%g,%g\n", m,
                    s0[0], s0[1], s0[2], s0[3],
                    s1[0], s1[1], s1[2], s1[3]);
        }
        printf("IQ4_%s_WMMA_RESULT M=%u production_p50_ms=%.6f "
               "candidate_p50_ms=%.6f speedup=%.4fx production_p95_ms=%.6f "
               "candidate_p95_ms=%.6f max_abs=%.9g rms=%.9g nonfinite=%s\n",
               transient ? "TRANSIENT" : "PREDECODED",
               m, ps.p50, ws.p50, ps.p50 / ws.p50, ps.p95, ws.p95,
               max_abs, count ? sqrt(sum_sq / (double)count) : 0.0,
               finite ? "0" : "1");
    }

cleanup:
    iq4_timestamp_pool_destroy(&timestamps);
    free(ref_slots);
    ds4_gpu_tensor_free(dst);
    ds4_gpu_tensor_free(partials);
    ds4_gpu_tensor_free(down_slots);
    ds4_gpu_tensor_free(down_bases);
    ds4_gpu_tensor_free(offsets);
    ds4_gpu_tensor_free(entries);
    ds4_gpu_tensor_free(x);
    free(model);
    return ok;
}

/* Producer-store audit.  The normal and no-partials variants must be
 * semantically identical in down_slots.  The minimum-store variant retains
 * the complete arithmetic but writes one checksum per output row; it is an
 * upper bound only and is never a model path. */
static int bench_iq4_store_audit(void) {
    const uint32_t in_dim = 640u;
    const uint32_t out_dim = 2560u;
    const uint32_t blocks = in_dim / 32u;
    const uint32_t m_values[] = { 16u, 32u, 64u, 128u };
    const uint32_t n_shapes = (uint32_t)(sizeof(m_values) /
                                         sizeof(m_values[0]));
    const uint64_t raw_bytes = (uint64_t)out_dim * blocks * 18u;
    const uint64_t dummy_bytes = (uint64_t)out_dim * blocks * 34u;
    const uint64_t model_bytes = raw_bytes + dummy_bytes;
    const uint32_t max_m = 128u;
    const uint64_t max_x_bytes = (uint64_t)max_m * blocks * 34u;
    const uint64_t max_out_bytes = (uint64_t)max_m * out_dim * sizeof(float);
    const uint64_t max_entries_bytes = (uint64_t)max_m * 4u * sizeof(uint32_t);
    void *model = NULL;
    ds4_gpu_tensor *x = NULL, *entries = NULL, *offsets = NULL;
    ds4_gpu_tensor *down_bases = NULL, *down_slots = NULL, *partials = NULL;
    float *ref_slots = NULL, *no_slots = NULL;
    iq4_timestamp_pool timestamps = {0};
    int ok = 1;
    if (posix_memalign(&model, 4096u, (size_t)model_bytes) != 0 || !model) {
        fprintf(stderr, "IQ4 store audit: model allocation failed\n");
        return 0;
    }
    init_iq4_decode_free_model(model, (uint8_t *)model + raw_bytes,
                               out_dim, blocks);
    x = ds4_gpu_tensor_alloc(max_x_bytes);
    entries = ds4_gpu_tensor_alloc(max_entries_bytes);
    offsets = ds4_gpu_tensor_alloc(2u * sizeof(uint32_t));
    down_bases = ds4_gpu_tensor_alloc(sizeof(uint64_t));
    down_slots = ds4_gpu_tensor_alloc(max_out_bytes);
    partials = ds4_gpu_tensor_alloc(max_out_bytes);
    ref_slots = malloc((size_t)max_out_bytes);
    no_slots = malloc((size_t)max_out_bytes);
    if (!x || !entries || !offsets || !down_bases || !down_slots ||
        !partials || !ref_slots || !no_slots) {
        fprintf(stderr, "IQ4 store audit: tensor allocation failed\n");
        ok = 0;
        goto cleanup;
    }
    if (!ds4_gpu_set_model_map(model, model_bytes)) {
        fprintf(stderr, "IQ4 store audit: model registration failed\n");
        ok = 0;
        goto cleanup;
    }
    uint32_t *off = ds4_gpu_tensor_contents(offsets);
    uint32_t *ep = ds4_gpu_tensor_contents(entries);
    uint64_t *base = ds4_gpu_tensor_contents(down_bases);
    base[0] = ds4_vk_addr_of(model);
    ds4_vk_note_host_write();
    VkPipeline production = ds4_vk_pipeline_get_named(
        vk_qwen_moe_grouped_iq4_nl_spv,
        vk_qwen_moe_grouped_iq4_nl_spv_len, NULL,
        "QWEN_MOE_IQ4_STORE_AUDIT_BASE");
    VkPipeline nopartials = ds4_vk_pipeline_get_named(
        vk_qwen_moe_grouped_iq4_nl_nopartials_spv,
        vk_qwen_moe_grouped_iq4_nl_nopartials_spv_len, NULL,
        "QWEN_MOE_IQ4_STORE_AUDIT_NO_PARTIALS");
    VkPipeline minstore = ds4_vk_pipeline_get_named(
        vk_qwen_moe_grouped_iq4_nl_minstore_spv,
        vk_qwen_moe_grouped_iq4_nl_minstore_spv_len, NULL,
        "QWEN_MOE_IQ4_STORE_AUDIT_MIN_STORE");
    if (!production || !nopartials || !minstore) {
        fprintf(stderr, "IQ4 store audit: pipeline creation failed\n");
        ok = 0;
        goto cleanup;
    }
    printf("IQ4_STORE_AUDIT shape=%ux%u raw_bytes=%llu "
           "partials_bytes_per_M128=13107200\n",
           in_dim, out_dim, (unsigned long long)raw_bytes);

    const int total = N_ITER + N_WARMUP;
    for (uint32_t si = 0u; si < n_shapes && ok; si++) {
        const uint32_t m = m_values[si];
        const uint64_t x_bytes = (uint64_t)m * blocks * 34u;
        const uint64_t out_bytes = (uint64_t)m * out_dim * sizeof(float);
        uint8_t *xp = ds4_gpu_tensor_contents(x);
        memset(xp, 0, (size_t)x_bytes);
        for (uint64_t b = 0u; b < (uint64_t)m * blocks; b++) {
            const uint16_t one = 0x3c00u;
            memcpy(xp + b * 34u, &one, sizeof(one));
            for (uint32_t k = 0u; k < 32u; k++)
                xp[b * 34u + 2u + k] = (uint8_t)(int8_t)(
                    (int)((k * 5u + b * 3u) % 127u) - 63);
        }
        for (uint32_t row = 0u; row < m; row++) {
            ep[row * 4u + 0u] = row;
            ep[row * 4u + 1u] = 0u;
            ep[row * 4u + 2u] = 0u;
            ep[row * 4u + 3u] = 0u;
        }
        off[0] = 0u; off[1] = m;
        memset(ds4_gpu_tensor_contents(down_slots), 0, (size_t)out_bytes);
        memset(ds4_gpu_tensor_contents(partials), 0, (size_t)out_bytes);
        ds4_vk_note_host_write();
        double base_samples[N_ITER], no_samples[N_ITER], min_samples[N_ITER];
        if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(3 * total))) {
            fprintf(stderr, "IQ4 store audit timestamp pool failed M=%u\n", m);
            ok = 0; break;
        }
        for (int it = 0; it < total && ok; it++) {
            iq4_grouped_down_pc pc = {
                .down_bases = ds4_vk_addr_of(ds4_gpu_tensor_contents(down_bases)),
                .mid_q8 = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
                .entries = ds4_vk_addr_of(ds4_gpu_tensor_contents(entries)),
                .offsets = ds4_vk_addr_of(ds4_gpu_tensor_contents(offsets)),
                .down_slots = ds4_vk_addr_of(ds4_gpu_tensor_contents(down_slots)),
                .partials = ds4_vk_addr_of(ds4_gpu_tensor_contents(partials)),
                .in_dim = in_dim, .out_dim = out_dim, .n_slots = 1u,
                .n_tokens = m, .n_total_experts = 1u, .n_owned = 1u };
            const VkPipeline pipes[3] = { production, nopartials, minstore };
            double *samples[3] = { base_samples, no_samples, min_samples };
            for (uint32_t v = 0u; v < 3u && ok; v++) {
                const uint32_t pair = 3u * (uint32_t)it + v;
                ds4_vk_note_host_write();
                int began = ds4_gpu_begin_commands();
                VkCommandBuffer cb = ds4_vk_target_cb();
                int dispatched = 0;
                if (began && cb) {
                    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                         timestamps.pool, pair * 2u);
                    dispatched = iq4_grouped_down_dispatch(pipes[v], &pc);
                    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                         timestamps.pool, pair * 2u + 1u);
                }
                int ended = began ? ds4_gpu_end_commands() : 0;
                double ms = 0.0;
                if (!began || !cb || !dispatched || !ended ||
                    !iq4_timestamp_read(&timestamps, pair, &ms)) {
                    fprintf(stderr, "IQ4 store audit dispatch failed M=%u v=%u it=%d\n",
                            m, v, it);
                    ok = 0; break;
                }
                if (it >= N_WARMUP) samples[v][it - N_WARMUP] = ms;
                if (it == N_WARMUP && v == 0u) {
                    if (!ds4_gpu_synchronize()) { ok = 0; break; }
                    memcpy(ref_slots, ds4_gpu_tensor_contents(down_slots),
                           (size_t)out_bytes);
                }
                if (it + 1 == total && v == 1u)
                    memcpy(no_slots, ds4_gpu_tensor_contents(down_slots),
                           (size_t)out_bytes);
            }
            if (it + 1 == total && ok && !ds4_gpu_synchronize()) ok = 0;
        }
        iq4_timestamp_pool_destroy(&timestamps);
        if (!ok) break;
        const sample_summary bs = summarize_samples(base_samples, N_ITER);
        const sample_summary ns = summarize_samples(no_samples, N_ITER);
        const sample_summary ms = summarize_samples(min_samples, N_ITER);
        const float *got = no_slots;
        double max_abs = 0.0, sum_sq = 0.0;
        uint64_t count = 0u;
        int finite = 1;
        for (uint64_t i = 0u; i < (uint64_t)m * out_dim; i++) {
            if (!isfinite(ref_slots[i]) || !isfinite(got[i])) finite = 0;
            const double d = (double)got[i] - (double)ref_slots[i];
            if (fabs(d) > max_abs) max_abs = fabs(d);
            sum_sq += d * d; count++;
        }
        printf("IQ4_STORE_AUDIT_RESULT M=%u base_p50_ms=%.6f "
               "nopartials_p50_ms=%.6f nopartials_speedup=%.4fx "
               "minstore_p50_ms=%.6f minstore_speedup=%.4fx "
               "nopartials_max_abs=%.9g nopartials_rms=%.9g nonfinite=%s\n",
               m, bs.p50, ns.p50, bs.p50 / ns.p50, ms.p50,
               bs.p50 / ms.p50, max_abs,
               count ? sqrt(sum_sq / (double)count) : 0.0,
               finite ? "0" : "1");
    }

cleanup:
    iq4_timestamp_pool_destroy(&timestamps);
    free(no_slots);
    free(ref_slots);
    ds4_gpu_tensor_free(partials);
    ds4_gpu_tensor_free(down_slots);
    ds4_gpu_tensor_free(down_bases);
    ds4_gpu_tensor_free(offsets);
    ds4_gpu_tensor_free(entries);
    ds4_gpu_tensor_free(x);
    free(model);
    return ok;
}

/* Synthetic rowlist correctness probe for the integrated WMMA geometry.  It
 * compares the exact expert-major grouped producer against the indirect
 * (expert, output tile, M tile) transient shader before any model A/B. */
static int bench_iq4_rowlist_wmma(void) {
    const uint32_t in_dim = 640u, out_dim = 2560u, blocks = 20u;
    const uint32_t m_values[] = { 16u, 32u, 64u, 128u };
    const uint32_t max_m = 128u;
    const uint64_t raw_bytes = (uint64_t)out_dim * blocks * 18u;
    const uint64_t dummy_bytes = (uint64_t)out_dim * blocks * 34u;
    const uint64_t model_bytes = raw_bytes + dummy_bytes;
    const uint64_t x_bytes = (uint64_t)max_m * blocks * 34u;
    const uint64_t out_bytes = (uint64_t)max_m * out_dim * sizeof(float);
    const uint64_t entries_bytes = (uint64_t)max_m * 4u * sizeof(uint32_t);
    void *model = NULL;
    ds4_gpu_tensor *x = NULL, *entries = NULL, *offsets = NULL;
    ds4_gpu_tensor *bases = NULL, *down_slots = NULL, *partials = NULL;
    float *ref = NULL, *got = NULL;
    iq4_timestamp_pool timestamps = {0};
    int ok = 1;
    if (posix_memalign(&model, 4096u, (size_t)model_bytes) != 0 || !model)
        return 0;
    init_iq4_decode_free_model(model, (uint8_t *)model + raw_bytes,
                               out_dim, blocks);
    x = ds4_gpu_tensor_alloc(x_bytes);
    entries = ds4_gpu_tensor_alloc(entries_bytes);
    offsets = ds4_gpu_tensor_alloc(2u * sizeof(uint32_t));
    bases = ds4_gpu_tensor_alloc(sizeof(uint64_t));
    down_slots = ds4_gpu_tensor_alloc(out_bytes);
    partials = ds4_gpu_tensor_alloc(out_bytes);
    ref = malloc((size_t)out_bytes);
    got = malloc((size_t)out_bytes);
    if (!x || !entries || !offsets || !bases || !down_slots || !partials ||
        !ref || !got || !ds4_gpu_set_model_map(model, model_bytes)) {
        ok = 0; goto cleanup;
    }
    uint32_t *ep = ds4_gpu_tensor_contents(entries);
    uint32_t *off = ds4_gpu_tensor_contents(offsets);
    uint64_t *ba = ds4_gpu_tensor_contents(bases);
    ba[0] = ds4_vk_addr_of(model);
    uint8_t *xp = ds4_gpu_tensor_contents(x);
    for (uint64_t b = 0u; b < (uint64_t)max_m * blocks; b++) {
        const uint16_t one = 0x3c00u;
        memcpy(xp + b * 34u, &one, sizeof(one));
        for (uint32_t k = 0u; k < 32u; k++)
            xp[b * 34u + 2u + k] = (uint8_t)(int8_t)(
                (int)((k * 5u + b * 3u) % 127u) - 63);
    }
    ds4_vk_note_host_write();
    VkPipeline base_pipe = ds4_vk_pipeline_get_named(
        vk_qwen_moe_grouped_iq4_nl_spv,
        vk_qwen_moe_grouped_iq4_nl_spv_len, NULL,
        "QWEN_MOE_IQ4_ROWLIST_WMMA_BASE");
    VkPipeline row_pipe = ds4_vk_pipeline_get_named(
        vk_qwen_int8_wmma_iq4_transient_rowlist_spv,
        vk_qwen_int8_wmma_iq4_transient_rowlist_spv_len, NULL,
        "QWEN_MOE_IQ4_ROWLIST_WMMA_CANDIDATE");
    if (!base_pipe || !row_pipe) { ok = 0; goto cleanup; }
    for (uint32_t si = 0u; si < sizeof(m_values) / sizeof(m_values[0]); si++) {
        const uint32_t m = m_values[si];
        off[0] = 0u; off[1] = m;
        for (uint32_t r = 0u; r < m; r++) {
            ep[r * 4u + 0u] = r; ep[r * 4u + 1u] = 0u;
            ep[r * 4u + 2u] = 0u; ep[r * 4u + 3u] = 0u;
        }
        ds4_vk_note_host_write();
        double a[N_ITER], b[N_ITER];
        const int total = N_ITER + N_WARMUP;
        if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(2 * total))) {
            ok = 0; break;
        }
        for (int it = 0; it < total && ok; it++) {
            iq4_grouped_down_pc pc = {
                .down_bases = ds4_vk_addr_of(ds4_gpu_tensor_contents(bases)),
                .mid_q8 = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
                .entries = ds4_vk_addr_of(ds4_gpu_tensor_contents(entries)),
                .offsets = ds4_vk_addr_of(ds4_gpu_tensor_contents(offsets)),
                .down_slots = ds4_vk_addr_of(ds4_gpu_tensor_contents(down_slots)),
                .partials = ds4_vk_addr_of(ds4_gpu_tensor_contents(partials)),
                .in_dim = in_dim, .out_dim = out_dim, .n_slots = 1u,
                .n_tokens = m, .n_total_experts = 1u,
                .n_owned = 0x80000010u };
            const uint32_t p0 = 2u * (uint32_t)it;
            for (uint32_t v = 0u; v < 2u; v++) {
                const uint32_t pair = p0 + v;
                int began = ds4_gpu_begin_commands();
                VkCommandBuffer cb = ds4_vk_target_cb();
                int dispatched = 0;
                if (began && cb) {
                    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                         timestamps.pool, pair * 2u);
                    dispatched = v == 0u
                        ? iq4_grouped_down_dispatch(base_pipe, &pc)
                        : ds4_vk_dispatch(row_pipe, &pc, sizeof(pc),
                                          (out_dim + 15u) / 16u, 1u,
                                          (m + 15u) / 16u);
                    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                         timestamps.pool, pair * 2u + 1u);
                }
                const int ended = began ? ds4_gpu_end_commands() : 0;
                double ms = 0.0;
                if (!began || !cb || !dispatched || !ended ||
                    !iq4_timestamp_read(&timestamps, pair, &ms)) {
                    ok = 0; break;
                }
                if (it >= N_WARMUP) (v == 0u ? a : b)[it - N_WARMUP] = ms;
                if (it == N_WARMUP && v == 0u) {
                    ds4_gpu_synchronize();
                    memcpy(ref, ds4_gpu_tensor_contents(down_slots),
                           (size_t)m * out_dim * sizeof(float));
                }
                if (it + 1 == total && v == 1u) {
                    ds4_gpu_synchronize();
                    memcpy(got, ds4_gpu_tensor_contents(down_slots),
                           (size_t)m * out_dim * sizeof(float));
                }
            }
        }
        iq4_timestamp_pool_destroy(&timestamps);
        if (!ok) break;
        const sample_summary as = summarize_samples(a, N_ITER);
        const sample_summary bs = summarize_samples(b, N_ITER);
        double max_abs = 0.0, sq = 0.0;
        for (uint64_t i = 0u; i < (uint64_t)m * out_dim; i++) {
            const double d = (double)got[i] - (double)ref[i];
            if (fabs(d) > max_abs) max_abs = fabs(d);
            sq += d * d;
        }
        printf("IQ4_ROWLIST_WMMA_RESULT M=%u production_p50_ms=%.6f "
               "candidate_p50_ms=%.6f speedup=%.4fx max_abs=%.9g rms=%.9g\n",
               m, as.p50, bs.p50, as.p50 / bs.p50, max_abs,
               sqrt(sq / ((double)m * out_dim)));
    }
cleanup:
    iq4_timestamp_pool_destroy(&timestamps);
    free(got); free(ref);
    ds4_gpu_tensor_free(partials); ds4_gpu_tensor_free(down_slots);
    ds4_gpu_tensor_free(bases); ds4_gpu_tensor_free(offsets);
    ds4_gpu_tensor_free(entries); ds4_gpu_tensor_free(x); free(model);
    return ok;
}

static double prepare_iq2_decode_free(const void *model,
                                      uint32_t out_dim,
                                      uint32_t blocks,
                                      ds4_gpu_tensor *wq,
                                      ds4_gpu_tensor *wsc,
                                      ds4_gpu_tensor *wd) {
    const uint64_t q_words_per_matrix = (uint64_t)out_dim * blocks * 64u;
    const uint64_t sc_words_per_matrix = (uint64_t)out_dim * blocks * 8u;
    const uint64_t d_per_matrix = (uint64_t)out_dim * blocks;
    uint32_t *q_out = ds4_gpu_tensor_contents(wq);
    uint32_t *sc_out = ds4_gpu_tensor_contents(wsc);
    float *d_out = ds4_gpu_tensor_contents(wd);
    const uint8_t *src = (const uint8_t *)model;
    const uint64_t matrix_bytes = (uint64_t)out_dim * blocks * 74u;
    const double t0 = now_ms();
    memset(q_out, 0, (size_t)(q_words_per_matrix * 2u * sizeof(uint32_t)));
    memset(sc_out, 0, (size_t)(sc_words_per_matrix * 2u * sizeof(uint32_t)));
    for (uint32_t matrix = 0; matrix < 2u; matrix++) {
        const uint64_t q_matrix = (uint64_t)matrix * q_words_per_matrix;
        const uint64_t sc_matrix = (uint64_t)matrix * sc_words_per_matrix;
        const uint64_t d_matrix = (uint64_t)matrix * d_per_matrix;
        const uint8_t *mb = src + (uint64_t)matrix * matrix_bytes;
        for (uint32_t row = 0; row < out_dim; row++) {
            for (uint32_t b = 0; b < blocks; b++) {
                const iq2_probe_block *blk = (const iq2_probe_block *)
                    (mb + ((uint64_t)row * blocks + b) * 74u);
                const uint64_t q_base = q_matrix +
                    ((uint64_t)row * blocks + b) * 64u;
                const uint64_t sc_base = sc_matrix +
                    ((uint64_t)row * blocks + b) * 8u;
                const uint64_t d_base = d_matrix +
                    (uint64_t)row * blocks + b;
                d_out[d_base] = 1.0f; /* exact f16(0x3c00) */
                for (uint32_t c = 0; c < 32u; c++) {
                    const uint16_t packed = blk->qs[c];
                    const uint32_t grid = packed & 511u;
                    const uint8_t signs = iq2_probe_signs(packed >> 9u);
                    const uint64_t g = IQ2XS_GRID[grid];
                    const uint32_t qword = c * 2u;
                    for (uint32_t k = 0; k < 8u; k++) {
                        int value = (int)((g >> (8u * k)) & 255u);
                        if (signs & (uint8_t)(1u << k)) value = -value;
                        uint32_t *dst = q_out + q_base + qword + k / 4u;
                        *dst |= ((uint32_t)(uint8_t)value) << (8u * (k & 3u));
                    }
                    const uint8_t sb = blk->scales[c >> 2u];
                    const uint32_t nib = (c & 3u) < 2u ?
                        (sb & 15u) : (sb >> 4u);
                    sc_out[sc_base + c / 4u] |=
                        (2u * nib + 1u) << (8u * (c & 3u));
                }
            }
        }
    }
    ds4_vk_note_host_write();
    return now_ms() - t0;
}

static int bench_iq2_decode_free(void) {
    const uint32_t in_dim = 2560u;
    const uint32_t out_dim = 640u;
    const uint32_t blocks = in_dim / 256u;
    const uint32_t m_values[] = { 1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u };
    const size_t n_shapes = sizeof(m_values) / sizeof(m_values[0]);
    const uint64_t row_bytes = (uint64_t)blocks * 74u;
    const uint64_t matrix_bytes = (uint64_t)out_dim * row_bytes;
    const uint64_t raw_bytes = matrix_bytes * 2u;
    const uint64_t q_bytes = (uint64_t)out_dim * blocks * 64u * 2u * 4u;
    const uint64_t sc_bytes = (uint64_t)out_dim * blocks * 8u * 2u * 4u;
    const uint64_t d_bytes = (uint64_t)out_dim * blocks * 2u * sizeof(float);
    const uint64_t decoded_bytes = q_bytes + sc_bytes + d_bytes;
    const uint64_t max_m = m_values[n_shapes - 1u];
    const uint64_t max_x_bytes = max_m * blocks * 292u;
    const uint64_t max_out_bytes = max_m * out_dim * sizeof(float);
    const uint64_t max_entries_bytes = max_m * 4u * sizeof(uint32_t);
    void *model = NULL;
    ds4_gpu_tensor *wq = NULL, *wsc = NULL, *wd = NULL;
    ds4_gpu_tensor *x = NULL, *dst_gate = NULL, *dst_up = NULL;
    ds4_gpu_tensor *entries = NULL, *offsets = NULL;
    ds4_gpu_tensor *ref_gate = NULL, *ref_up = NULL;
    ds4_gpu_tensor *gate_bases = NULL, *up_bases = NULL;
    iq4_timestamp_pool timestamps = {0};
    int ok = 1;

    if (posix_memalign(&model, 4096u, (size_t)raw_bytes) != 0 || !model) {
        fprintf(stderr, "IQ2 decode-free bench: model allocation failed\n");
        return 0;
    }
    init_iq2_decode_probe_model(model, out_dim, blocks);
    wq = ds4_gpu_tensor_alloc(q_bytes);
    wsc = ds4_gpu_tensor_alloc(sc_bytes);
    wd = ds4_gpu_tensor_alloc(d_bytes);
    x = ds4_gpu_tensor_alloc(max_x_bytes);
    dst_gate = ds4_gpu_tensor_alloc(max_out_bytes);
    dst_up = ds4_gpu_tensor_alloc(max_out_bytes);
    ref_gate = ds4_gpu_tensor_alloc(max_out_bytes);
    ref_up = ds4_gpu_tensor_alloc(max_out_bytes);
    entries = ds4_gpu_tensor_alloc(max_entries_bytes);
    offsets = ds4_gpu_tensor_alloc(2u * sizeof(uint32_t));
    gate_bases = ds4_gpu_tensor_alloc(sizeof(uint64_t));
    up_bases = ds4_gpu_tensor_alloc(sizeof(uint64_t));
    if (!wq || !wsc || !wd || !x || !dst_gate || !dst_up || !ref_gate ||
        !ref_up || !entries || !offsets || !gate_bases || !up_bases) {
        fprintf(stderr, "IQ2 decode-free bench: tensor allocation failed\n");
        ok = 0;
        goto cleanup;
    }
    const double prep_ms = prepare_iq2_decode_free(model, out_dim, blocks,
                                                    wq, wsc, wd);
    if (!ds4_gpu_set_model_map(model, raw_bytes)) {
        fprintf(stderr, "IQ2 decode-free bench: model registration failed\n");
        ok = 0;
        goto cleanup;
    }
    uint64_t *gb = ds4_gpu_tensor_contents(gate_bases);
    uint64_t *ub = ds4_gpu_tensor_contents(up_bases);
    gb[0] = ds4_vk_addr_of(model);
    ub[0] = ds4_vk_addr_of((uint8_t *)model + matrix_bytes);
    uint32_t *off = ds4_gpu_tensor_contents(offsets);
    off[0] = 0u;
    ds4_vk_note_host_write();

    VkPipeline base = ds4_vk_pipeline_get_named(
        vk_qwen_moe_grouped_iq2_xs_spv,
        vk_qwen_moe_grouped_iq2_xs_spv_len, NULL,
        "QWEN_MOE_GROUPED_IQ2_XS_DECODE_FREE_BASE");
    VkPipeline free_pipe = ds4_vk_pipeline_get_named(
        vk_qwen_moe_grouped_iq2_xs_predecoded_spv,
        vk_qwen_moe_grouped_iq2_xs_predecoded_spv_len, NULL,
        "QWEN_MOE_GROUPED_IQ2_XS_DECODE_FREE_BOUND");
    if (!base || !free_pipe) {
        fprintf(stderr, "IQ2 decode-free bench: pipeline creation failed\n");
        ok = 0;
        goto cleanup;
    }
    printf("IQ2_DECODE_FREE shape=%ux%u quant=IQ2_XSxQ8_K local=32x1 "
           "rows_per_wg=4 raw_bytes=%llu decoded_bytes=%llu "
           "decoded_overhead=%.3fx prep_ms=%.3f\n",
           in_dim, out_dim, (unsigned long long)raw_bytes,
           (unsigned long long)decoded_bytes,
           (double)decoded_bytes / (double)raw_bytes, prep_ms);

    const int total = N_ITER + N_WARMUP;
    for (size_t shape = 0; shape < n_shapes && ok; shape++) {
        const uint32_t m = m_values[shape];
        const uint64_t x_bytes = (uint64_t)m * blocks * 292u;
        const uint64_t out_bytes = (uint64_t)m * out_dim * sizeof(float);
        uint8_t *xp = ds4_gpu_tensor_contents(x);
        memset(xp, 0, (size_t)x_bytes);
        for (uint64_t b = 0; b < (uint64_t)m * blocks; b++) {
            float d = 1.0f;
            memcpy(xp + b * 292u, &d, sizeof(d));
            int8_t *q = (int8_t *)(xp + b * 292u + 4u);
            for (uint32_t k = 0; k < 256u; k++)
                q[k] = (int8_t)(((k * 17u + b * 7u) & 31u) - 16);
        }
        uint32_t *ep = ds4_gpu_tensor_contents(entries);
        for (uint32_t row = 0; row < m; row++) {
            ep[row * 4u + 0u] = row;
            ep[row * 4u + 1u] = 0u;
            ep[row * 4u + 2u] = 0u;
            ep[row * 4u + 3u] = 0u;
        }
        off[1] = m;
        memset(ds4_gpu_tensor_contents(dst_gate), 0, (size_t)out_bytes);
        memset(ds4_gpu_tensor_contents(dst_up), 0, (size_t)out_bytes);
        ds4_vk_note_host_write();

        double base_samples[N_ITER], free_samples[N_ITER];
        if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(2 * total))) {
            fprintf(stderr, "IQ2 decode-free bench: timestamp pool failed M=%u\n", m);
            ok = 0;
            break;
        }
        for (int it = 0; it < total && ok; it++) {
            const uint32_t bp = (uint32_t)(2 * it);
            const uint32_t fp = bp + 1u;
            iq2_grouped_gate_pc bpc = {
                .gate_bases = ds4_vk_addr_of(ds4_gpu_tensor_contents(gate_bases)),
                .up_bases = ds4_vk_addr_of(ds4_gpu_tensor_contents(up_bases)),
                .x = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
                .dst_gate = ds4_vk_addr_of(ds4_gpu_tensor_contents(dst_gate)),
                .dst_up = ds4_vk_addr_of(ds4_gpu_tensor_contents(dst_up)),
                .entries = ds4_vk_addr_of(ds4_gpu_tensor_contents(entries)),
                .offsets = ds4_vk_addr_of(ds4_gpu_tensor_contents(offsets)),
                .in_dim = in_dim, .out_dim = out_dim, .n_slots = 1u,
                .n_tokens = m, .n_total_experts = 1u, .n_owned = 1u };
            iq2_predecoded_pc fpc = {
                .wq = ds4_vk_addr_of(ds4_gpu_tensor_contents(wq)),
                .wsc = ds4_vk_addr_of(ds4_gpu_tensor_contents(wsc)),
                .wd = ds4_vk_addr_of(ds4_gpu_tensor_contents(wd)),
                .x = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
                .dst_gate = ds4_vk_addr_of(ds4_gpu_tensor_contents(dst_gate)),
                .dst_up = ds4_vk_addr_of(ds4_gpu_tensor_contents(dst_up)),
                .entries = ds4_vk_addr_of(ds4_gpu_tensor_contents(entries)),
                .offsets = ds4_vk_addr_of(ds4_gpu_tensor_contents(offsets)),
                .in_dim = in_dim, .out_dim = out_dim, .n_slots = 1u,
                .n_tokens = m, .n_total_experts = 1u, .n_owned = 1u };
            int began = ds4_gpu_begin_commands();
            VkCommandBuffer cb = ds4_vk_target_cb();
            int dispatched = 0;
            if (began && cb) {
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, bp * 2u);
                dispatched = iq2_grouped_dispatch(base, &bpc);
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, bp * 2u + 1u);
            }
            int ended = began ? ds4_gpu_end_commands() : 0;
            double base_ms = 0.0;
            if (!began || !cb || !dispatched || !ended ||
                !iq4_timestamp_read(&timestamps, bp, &base_ms)) {
                fprintf(stderr, "IQ2 decode-free base dispatch failed M=%u it=%d\n",
                        m, it);
                ok = 0;
                break;
            }
            if (it == N_WARMUP) {
                memcpy(ds4_gpu_tensor_contents(ref_gate),
                       ds4_gpu_tensor_contents(dst_gate), (size_t)out_bytes);
                memcpy(ds4_gpu_tensor_contents(ref_up),
                       ds4_gpu_tensor_contents(dst_up), (size_t)out_bytes);
            }

            began = ds4_gpu_begin_commands();
            cb = ds4_vk_target_cb();
            dispatched = 0;
            if (began && cb) {
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, fp * 2u);
                dispatched = iq2_predecoded_dispatch(free_pipe, &fpc);
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, fp * 2u + 1u);
            }
            ended = began ? ds4_gpu_end_commands() : 0;
            double free_ms = 0.0;
            if (!began || !cb || !dispatched || !ended ||
                !iq4_timestamp_read(&timestamps, fp, &free_ms)) {
                fprintf(stderr, "IQ2 decode-free candidate dispatch failed M=%u it=%d\n",
                        m, it);
                ok = 0;
                break;
            }
            if (it >= N_WARMUP) {
                base_samples[it - N_WARMUP] = base_ms;
                free_samples[it - N_WARMUP] = free_ms;
            }
        }
        iq4_timestamp_pool_destroy(&timestamps);
        if (!ok) break;
        const sample_summary bs = summarize_samples(base_samples, N_ITER);
        const sample_summary fs = summarize_samples(free_samples, N_ITER);
        const float *bg = ds4_gpu_tensor_contents(ref_gate);
        const float *bu = ds4_gpu_tensor_contents(ref_up);
        const float *fg = ds4_gpu_tensor_contents(dst_gate);
        const float *fu = ds4_gpu_tensor_contents(dst_up);
        double max_abs = 0.0, sum_sq = 0.0;
        uint64_t count = 0u;
        int finite = 1;
        for (uint64_t i = 0; i < (uint64_t)m * out_dim; i++) {
            const float vals[4] = { bg[i], bu[i], fg[i], fu[i] };
            for (int j = 0; j < 4; j++) if (!isfinite(vals[j])) finite = 0;
            const double dg = (double)fg[i] - (double)bg[i];
            const double du = (double)fu[i] - (double)bu[i];
            const double ag = fabs(dg), au = fabs(du);
            if (ag > max_abs) max_abs = ag;
            if (au > max_abs) max_abs = au;
            sum_sq += dg * dg + du * du;
            count += 2u;
        }
        const double rms = count ? sqrt(sum_sq / (double)count) : 0.0;
        printf("IQ2_DECODE_FREE_RESULT M=%u production_p50_ms=%.6f "
               "candidate_p50_ms=%.6f speedup=%.4fx production_p95_ms=%.6f "
               "candidate_p95_ms=%.6f max_abs=%.9g rms=%.9g nonfinite=%s\n",
               m, bs.p50, fs.p50, bs.p50 / fs.p50, bs.p95, fs.p95,
               max_abs, rms, finite ? "0" : "1");
    }

cleanup:
    iq4_timestamp_pool_destroy(&timestamps);
    ds4_gpu_tensor_free(up_bases);
    ds4_gpu_tensor_free(gate_bases);
    ds4_gpu_tensor_free(offsets);
    ds4_gpu_tensor_free(entries);
    ds4_gpu_tensor_free(ref_up);
    ds4_gpu_tensor_free(ref_gate);
    ds4_gpu_tensor_free(dst_up);
    ds4_gpu_tensor_free(dst_gate);
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(wd);
    ds4_gpu_tensor_free(wsc);
    ds4_gpu_tensor_free(wq);
    free(model);
    return ok;
}

typedef struct {
    uint64_t gate_bases, up_bases, x, dst_gate, dst_up, entries, offsets;
    uint32_t in_dim, out_dim, n_slots, n_tokens, n_total_experts, n_owned;
    uint32_t tile_m;
} iq2_decode_reuse_pc;

_Static_assert(sizeof(iq2_decode_reuse_pc) == 88,
               "decode-reuse push constants must remain 88 bytes");

static int iq2_decode_reuse_dispatch(VkPipeline pipeline,
                                     const iq2_decode_reuse_pc *pc) {
    return pipeline && pc && ds4_vk_dispatch(
        pipeline, pc, sizeof(*pc), (pc->out_dim + 3u) / 4u, 1u, 1u);
}

/* Exact-shape decode-once/reuse-many sweep.  The only candidate change from
 * the current grouped kernel is the transient decoded LDS tile; compressed
 * bytes, activation layout, rowlist, and epilogue are unchanged. */
static int bench_iq2_decode_reuse(void) {
    const uint32_t in_dim = 2560u;
    const uint32_t out_dim = 640u;
    const uint32_t blocks = in_dim / 256u;
    const uint32_t m_values[] = { 1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u };
    const uint32_t tile_values[] = { 4u, 8u, 16u, 32u };
    const uint64_t row_bytes = (uint64_t)blocks * 74u;
    const uint64_t matrix_bytes = (uint64_t)out_dim * row_bytes;
    const uint64_t weight_bytes = matrix_bytes * 2u;
    const uint64_t max_m = 128u;
    const uint64_t max_x_bytes = max_m * blocks * 292u;
    const uint64_t max_out_bytes = max_m * out_dim * sizeof(float);
    const uint64_t max_entries_bytes = max_m * 4u * sizeof(uint32_t);
    void *model = NULL;
    ds4_gpu_tensor *x = NULL, *dst_gate = NULL, *dst_up = NULL;
    ds4_gpu_tensor *entries = NULL, *offsets = NULL;
    ds4_gpu_tensor *gate_bases = NULL, *up_bases = NULL;
    float *ref_gate = NULL, *ref_up = NULL;
    iq4_timestamp_pool timestamps = {0};
    int ok = 1;

    if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 || !model) {
        fprintf(stderr, "IQ2 decode-reuse bench: model allocation failed\n");
        return 0;
    }
    init_iq2_decode_probe_model(model, out_dim, blocks);
    x = ds4_gpu_tensor_alloc(max_x_bytes);
    dst_gate = ds4_gpu_tensor_alloc(max_out_bytes);
    dst_up = ds4_gpu_tensor_alloc(max_out_bytes);
    entries = ds4_gpu_tensor_alloc(max_entries_bytes);
    offsets = ds4_gpu_tensor_alloc(2u * sizeof(uint32_t));
    gate_bases = ds4_gpu_tensor_alloc(sizeof(uint64_t));
    up_bases = ds4_gpu_tensor_alloc(sizeof(uint64_t));
    ref_gate = malloc((size_t)max_out_bytes);
    ref_up = malloc((size_t)max_out_bytes);
    if (!x || !dst_gate || !dst_up || !entries || !offsets || !gate_bases ||
        !up_bases || !ref_gate || !ref_up) {
        fprintf(stderr, "IQ2 decode-reuse bench: allocation failed\n");
        ok = 0;
        goto cleanup;
    }
    if (!ds4_gpu_set_model_map(model, weight_bytes)) {
        fprintf(stderr, "IQ2 decode-reuse bench: model registration failed\n");
        ok = 0;
        goto cleanup;
    }
    uint64_t *gb = ds4_gpu_tensor_contents(gate_bases);
    uint64_t *ub = ds4_gpu_tensor_contents(up_bases);
    gb[0] = ds4_vk_addr_of(model);
    ub[0] = ds4_vk_addr_of((uint8_t *)model + matrix_bytes);
    uint32_t *off = ds4_gpu_tensor_contents(offsets);
    off[0] = 0u;
    ds4_vk_note_host_write();

    VkPipeline base = ds4_vk_pipeline_get_named(
        vk_qwen_moe_grouped_iq2_xs_spv,
        vk_qwen_moe_grouped_iq2_xs_spv_len, NULL,
        "QWEN_MOE_GROUPED_IQ2_XS_REUSE_BASE");
    VkPipeline candidate = ds4_vk_pipeline_get_named(
        vk_qwen_moe_grouped_iq2_xs_decode_reuse_spv,
        vk_qwen_moe_grouped_iq2_xs_decode_reuse_spv_len, NULL,
        "QWEN_MOE_GROUPED_IQ2_XS_DECODE_REUSE");
    if (!base || !candidate) {
        fprintf(stderr, "IQ2 decode-reuse bench: pipeline creation failed\n");
        ok = 0;
        goto cleanup;
    }
    printf("IQ2_DECODE_REUSE shape=%ux%u quant=IQ2_XSxQ8_K local=32x1 "
           "rows_per_wg=4 tiles=4,8,16,32 raw_bytes=%llu\n",
           in_dim, out_dim, (unsigned long long)weight_bytes);

    const int total = N_ITER + N_WARMUP;
    for (size_t shape = 0; shape < sizeof(m_values) / sizeof(m_values[0]); shape++) {
        const uint32_t m = m_values[shape];
        const uint64_t x_bytes = (uint64_t)m * blocks * 292u;
        const uint64_t out_bytes = (uint64_t)m * out_dim * sizeof(float);
        uint8_t *xp = ds4_gpu_tensor_contents(x);
        memset(xp, 0, (size_t)x_bytes);
        for (uint64_t b = 0; b < (uint64_t)m * blocks; b++) {
            float d = 1.0f;
            memcpy(xp + b * 292u, &d, sizeof(d));
            int8_t *q = (int8_t *)(xp + b * 292u + 4u);
            for (uint32_t k = 0; k < 256u; k++)
                q[k] = (int8_t)(((k * 17u + b * 7u) & 31u) - 16);
        }
        uint32_t *ep = ds4_gpu_tensor_contents(entries);
        for (uint32_t row = 0; row < m; row++) {
            ep[row * 4u + 0u] = row;
            ep[row * 4u + 1u] = 0u;
            ep[row * 4u + 2u] = 0u;
            ep[row * 4u + 3u] = 0u;
        }
        off[1] = m;
        ds4_vk_note_host_write();

        for (size_t ti = 0; ti < sizeof(tile_values) / sizeof(tile_values[0]); ti++) {
            const uint32_t tile_m = tile_values[ti];
            memset(ds4_gpu_tensor_contents(dst_gate), 0, (size_t)out_bytes);
            memset(ds4_gpu_tensor_contents(dst_up), 0, (size_t)out_bytes);
            double base_samples[N_ITER], cand_samples[N_ITER];
            if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(2 * total))) {
                fprintf(stderr, "IQ2 decode-reuse timestamp pool failed M=%u tile=%u\n",
                        m, tile_m);
                ok = 0;
                break;
            }
            for (int it = 0; it < total && ok; it++) {
                const uint32_t bp = (uint32_t)(2 * it);
                const uint32_t cp = bp + 1u;
                iq2_grouped_gate_pc bpc = {
                    .gate_bases = ds4_vk_addr_of(ds4_gpu_tensor_contents(gate_bases)),
                    .up_bases = ds4_vk_addr_of(ds4_gpu_tensor_contents(up_bases)),
                    .x = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
                    .dst_gate = ds4_vk_addr_of(ds4_gpu_tensor_contents(dst_gate)),
                    .dst_up = ds4_vk_addr_of(ds4_gpu_tensor_contents(dst_up)),
                    .entries = ds4_vk_addr_of(ds4_gpu_tensor_contents(entries)),
                    .offsets = ds4_vk_addr_of(ds4_gpu_tensor_contents(offsets)),
                    .in_dim = in_dim, .out_dim = out_dim, .n_slots = 1u,
                    .n_tokens = m, .n_total_experts = 1u, .n_owned = 1u };
                iq2_decode_reuse_pc cpc = {
                    .gate_bases = ds4_vk_addr_of(ds4_gpu_tensor_contents(gate_bases)),
                    .up_bases = ds4_vk_addr_of(ds4_gpu_tensor_contents(up_bases)),
                    .x = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
                    .dst_gate = ds4_vk_addr_of(ds4_gpu_tensor_contents(dst_gate)),
                    .dst_up = ds4_vk_addr_of(ds4_gpu_tensor_contents(dst_up)),
                    .entries = ds4_vk_addr_of(ds4_gpu_tensor_contents(entries)),
                    .offsets = ds4_vk_addr_of(ds4_gpu_tensor_contents(offsets)),
                    .in_dim = in_dim, .out_dim = out_dim, .n_slots = 1u,
                    .n_tokens = m, .n_total_experts = 1u, .n_owned = 1u,
                    .tile_m = tile_m };
                int began = ds4_gpu_begin_commands();
                VkCommandBuffer cb = ds4_vk_target_cb();
                int dispatched = 0;
                if (began && cb) {
                    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                         timestamps.pool, bp * 2u);
                    dispatched = iq2_grouped_dispatch(base, &bpc);
                    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                         timestamps.pool, bp * 2u + 1u);
                }
                int ended = began ? ds4_gpu_end_commands() : 0;
                double base_ms = 0.0;
                if (!began || !cb || !dispatched || !ended ||
                    !iq4_timestamp_read(&timestamps, bp, &base_ms)) {
                    fprintf(stderr, "IQ2 decode-reuse base failed M=%u tile=%u it=%d\n",
                            m, tile_m, it);
                    ok = 0;
                    break;
                }
                if (it == N_WARMUP) {
                    memcpy(ref_gate, ds4_gpu_tensor_contents(dst_gate),
                           (size_t)out_bytes);
                    memcpy(ref_up, ds4_gpu_tensor_contents(dst_up),
                           (size_t)out_bytes);
                }
                began = ds4_gpu_begin_commands();
                cb = ds4_vk_target_cb();
                dispatched = 0;
                if (began && cb) {
                    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                         timestamps.pool, cp * 2u);
                    dispatched = iq2_decode_reuse_dispatch(candidate, &cpc);
                    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                         timestamps.pool, cp * 2u + 1u);
                }
                ended = began ? ds4_gpu_end_commands() : 0;
                double cand_ms = 0.0;
                if (!began || !cb || !dispatched || !ended ||
                    !iq4_timestamp_read(&timestamps, cp, &cand_ms)) {
                    fprintf(stderr, "IQ2 decode-reuse candidate failed M=%u tile=%u it=%d\n",
                            m, tile_m, it);
                    ok = 0;
                    break;
                }
                if (it >= N_WARMUP) {
                    base_samples[it - N_WARMUP] = base_ms;
                    cand_samples[it - N_WARMUP] = cand_ms;
                }
            }
            iq4_timestamp_pool_destroy(&timestamps);
            if (!ok) break;
            const sample_summary bs = summarize_samples(base_samples, N_ITER);
            const sample_summary cs = summarize_samples(cand_samples, N_ITER);
            const float *cg = ds4_gpu_tensor_contents(dst_gate);
            const float *cu = ds4_gpu_tensor_contents(dst_up);
            double max_abs = 0.0, sum_sq = 0.0;
            uint64_t count = 0u;
            int finite = 1;
            for (uint64_t i = 0; i < (uint64_t)m * out_dim; i++) {
                const float vals[4] = { ref_gate[i], ref_up[i], cg[i], cu[i] };
                for (int j = 0; j < 4; j++) if (!isfinite(vals[j])) finite = 0;
                const double dg = (double)cg[i] - (double)ref_gate[i];
                const double du = (double)cu[i] - (double)ref_up[i];
                if (fabs(dg) > max_abs) max_abs = fabs(dg);
                if (fabs(du) > max_abs) max_abs = fabs(du);
                sum_sq += dg * dg + du * du;
                count += 2u;
            }
            printf("IQ2_DECODE_REUSE_RESULT M=%u tile=%u production_p50_ms=%.6f "
                   "candidate_p50_ms=%.6f speedup=%.4fx production_p95_ms=%.6f "
                   "candidate_p95_ms=%.6f max_abs=%.9g rms=%.9g nonfinite=%s\n",
                   m, tile_m, bs.p50, cs.p50, bs.p50 / cs.p50, bs.p95,
                   cs.p95, max_abs, count ? sqrt(sum_sq / (double)count) : 0.0,
                   finite ? "0" : "1");
        }
        if (!ok) break;
    }

cleanup:
    iq4_timestamp_pool_destroy(&timestamps);
    free(ref_up);
    free(ref_gate);
    ds4_gpu_tensor_free(up_bases);
    ds4_gpu_tensor_free(gate_bases);
    ds4_gpu_tensor_free(offsets);
    ds4_gpu_tensor_free(entries);
    ds4_gpu_tensor_free(dst_up);
    ds4_gpu_tensor_free(dst_gate);
    ds4_gpu_tensor_free(x);
    free(model);
    return ok;
}

static void init_iq2_q8k_packed_activation_model(void *model,
                                                  uint64_t weight_bytes) {
    memset(model, 0, (size_t)weight_bytes);
    for (uint64_t off = 0; off + 74u <= weight_bytes; off += 74u) {
        uint8_t *p = (uint8_t *)model + off;
        const uint16_t d = 0x3c00u; /* f16 d=1 */
        /* q2=0 selects IQ2XS_GRID[0] = {8,8,...}, no sign bits;
         * zero scales therefore decode to scale=1. */
        memcpy(p, &d, sizeof(d));
    }
}

static double fill_iq2_q8k_packed_activation(ds4_gpu_tensor *x,
                                              uint32_t in_dim) {
    const uint32_t blocks = in_dim / 256u;
    const uint64_t bytes = (uint64_t)blocks * 292u;
    memset(ds4_gpu_tensor_contents(x), 0, (size_t)bytes);
    double expected = 0.0;
    for (uint32_t block = 0; block < blocks; block++) {
        uint8_t *p = (uint8_t *)ds4_gpu_tensor_contents(x) +
                     (uint64_t)block * 292u;
        const float d = 1.0f;
        memcpy(p, &d, sizeof(d));
        int8_t *q = (int8_t *)(p + 4u);
        for (uint32_t i = 0; i < 256u; i++) {
            q[i] = (int8_t)((i % 13u) - 6);
            expected += (double)q[i];
        }
    }
    return expected;
}

/* Same-session GPU-timestamp A/B for the production IQ2_XS selected rows4
 * kernel.  The only shader difference is Q8_K activation representation:
 * the control uses shared int sx_q[256], while the packed variant uses 64
 * aligned dwords.  IQ2 d/qs/scales stay in the existing per-cluster LDS
 * staging path. */
static int bench_iq2_selected_packed_activation(void) {
    const uint32_t small_in_dim = 512u;
    const uint32_t small_out_dim = 64u;
    const uint32_t real_in_dim = 2560u;
    const uint32_t real_out_dim = 640u;
    const uint32_t n_tok = 1u;
    const uint32_t n_experts = 10u;
    const uint32_t n_slots = 10u;
    const uint32_t max_blocks = real_in_dim / 256u;
    const uint64_t max_expert_stride =
        (uint64_t)real_out_dim * max_blocks * 74u;
    const uint64_t max_weight_bytes =
        (uint64_t)n_experts * max_expert_stride;
    const uint64_t max_x_bytes = (uint64_t)max_blocks * 292u;
    const uint64_t max_selected_bytes =
        (uint64_t)n_tok * n_slots * sizeof(uint32_t);
    const uint64_t max_out_bytes =
        (uint64_t)n_tok * n_slots * real_out_dim * sizeof(float);
    const int total = N_ITER + N_WARMUP;
    void *model = NULL;
    ds4_gpu_tensor *selected = NULL;
    ds4_gpu_tensor *x = NULL;
    ds4_gpu_tensor *out_base = NULL;
    ds4_gpu_tensor *out_packed = NULL;
    iq4_timestamp_pool timestamps = {0};
    int ok = 1;

    if (posix_memalign(&model, 4096u, (size_t)max_weight_bytes) != 0 ||
        !model) {
        fprintf(stderr, "IQ2 packed-act bench: model allocation failed\n");
        return 0;
    }
    init_iq2_q8k_packed_activation_model(model, max_weight_bytes);
    selected = ds4_gpu_tensor_alloc(max_selected_bytes);
    x = ds4_gpu_tensor_alloc(max_x_bytes);
    out_base = ds4_gpu_tensor_alloc(max_out_bytes);
    out_packed = ds4_gpu_tensor_alloc(max_out_bytes);
    if (!selected || !x || !out_base || !out_packed) {
        fprintf(stderr, "IQ2 packed-act bench: tensor allocation failed\n");
        ok = 0;
        goto cleanup;
    }
    uint32_t *sel = ds4_gpu_tensor_contents(selected);
    for (uint32_t slot = 0; slot < n_slots; slot++)
        sel[slot] = slot;
    if (!ds4_gpu_set_model_map(model, max_weight_bytes)) {
        fprintf(stderr, "IQ2 packed-act bench: model registration failed\n");
        ok = 0;
        goto cleanup;
    }

    VkPipeline base = ds4_vk_pipeline_get_named(
        vk_matvec_iq2_xs_q8_k_selected_rows4_spv,
        vk_matvec_iq2_xs_q8_k_selected_rows4_spv_len, NULL,
        "IQ2_XS_Q8K_ROWS4_BASELINE_PACKED_ACT_AB");
    VkPipeline packed = ds4_vk_pipeline_get_named(
        vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act_spv,
        vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act_spv_len, NULL,
        "IQ2_XS_Q8K_ROWS4_PACKED_ACT_AB");
    if (!base || !packed) {
        fprintf(stderr, "IQ2 packed-act bench: pipeline creation failed\n");
        ok = 0;
        goto cleanup;
    }

    const uint32_t in_dims[2] = { small_in_dim, real_in_dim };
    const uint32_t out_dims[2] = { small_out_dim, real_out_dim };
    const char *labels[2] = { "small_continuity", "real_selected_iq2" };
    for (unsigned shape_id = 0; shape_id < 2u && ok; shape_id++) {
        const uint32_t in_dim = in_dims[shape_id];
        const uint32_t out_dim = out_dims[shape_id];
        const uint32_t blocks = in_dim / 256u;
        const uint64_t expert_stride =
            (uint64_t)out_dim * blocks * 74u;
        const uint64_t weight_bytes =
            (uint64_t)n_experts * expert_stride;
        const double expected =
            fill_iq2_q8k_packed_activation(x, in_dim);
        double base_host[64] = {0}, packed_host[64] = {0};
        double base_gpu[64] = {0}, packed_gpu[64] = {0};
        memset(ds4_gpu_tensor_contents(out_base), 0,
               (size_t)max_out_bytes);
        memset(ds4_gpu_tensor_contents(out_packed), 0,
               (size_t)max_out_bytes);
        ds4_vk_note_host_write();
        if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(2 * total))) {
            fprintf(stderr,
                    "IQ2 packed-act bench: timestamp pool creation failed\n");
            ok = 0;
            break;
        }
        const double timestamp_period_ns = (double)timestamps.period_ns;

        for (int it = 0; it < total && ok; it++) {
            const uint32_t sample = it >= N_WARMUP
                ? (uint32_t)(it - N_WARMUP) : 0u;
            for (uint32_t variant = 0; variant < 2u; variant++) {
                const double t0 = now_ms();
                const int began = ds4_gpu_begin_commands();
                VkCommandBuffer cb = ds4_vk_target_cb();
                const uint32_t pair = variant == 0u
                    ? (uint32_t)it : (uint32_t)(total + it);
                int dispatched = 0;
                if (began && cb) {
                    vkCmdWriteTimestamp2(cb,
                        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                        timestamps.pool, pair * 2u);
                    dispatched = iq2_q8_selected_direct_dispatch(
                        variant == 0u ? base : packed, model, expert_stride,
                        n_experts, n_slots, in_dim, out_dim, selected, x,
                        variant == 0u ? out_base : out_packed, n_tok);
                    vkCmdWriteTimestamp2(cb,
                        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                        timestamps.pool, pair * 2u + 1u);
                }
                const int ended = began ? ds4_gpu_end_commands() : 0;
                double gpu_ms = 0.0;
                if (!began || !cb || !dispatched || !ended ||
                    !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                    fprintf(stderr,
                            "IQ2 packed-act bench: dispatch failed shape=%s "
                            "variant=%s iter=%d\n",
                            labels[shape_id],
                            variant == 0u ? "baseline" : "packed", it);
                    ok = 0;
                    break;
                }
                if (it >= N_WARMUP) {
                    if (variant == 0u) {
                        base_gpu[sample] = gpu_ms;
                        base_host[sample] = now_ms() - t0;
                    } else {
                        packed_gpu[sample] = gpu_ms;
                        packed_host[sample] = now_ms() - t0;
                    }
                }
            }
        }
        iq4_timestamp_pool_destroy(&timestamps);
        if (!ok) break;

        const float *base_out = ds4_gpu_tensor_contents(out_base);
        const float *packed_out = ds4_gpu_tensor_contents(out_packed);
        const uint64_t n_out = (uint64_t)n_slots * out_dim;
        double base_err = 0.0, packed_err = 0.0, max_diff = 0.0;
        int finite = 1;
        for (uint64_t i = 0; i < n_out; i++) {
            const double bv = base_out[i], pv = packed_out[i];
            if (!isfinite(bv) || !isfinite(pv)) finite = 0;
            const double be = fabs(bv - expected);
            const double pe = fabs(pv - expected);
            const double de = fabs(bv - pv);
            if (be > base_err) base_err = be;
            if (pe > packed_err) packed_err = pe;
            if (de > max_diff) max_diff = de;
        }
        const sample_summary bh = summarize_samples(base_host, N_ITER);
        const sample_summary ph = summarize_samples(packed_host, N_ITER);
        const sample_summary bg = summarize_samples(base_gpu, N_ITER);
        const sample_summary pg = summarize_samples(packed_gpu, N_ITER);
        printf("IQ2_XS_Q8K_PACKED_ACT shape=%ux%u tokens=%u slots=%u "
               "label=%s local=32x1 rows_per_wg=4 grid=%ux%u "
               "blocks=%u weight_bytes=%llu timestamp_period_ns=%.3f\n",
               in_dim, out_dim, n_tok, n_slots, labels[shape_id],
               (out_dim + 3u) / 4u, n_tok * n_slots, blocks,
               (unsigned long long)weight_bytes, timestamp_period_ns);
        printf("IQ2_XS_Q8K_PACKED_ACT_BASELINE p50_ms=%.6f p95_ms=%.6f "
               "min_ms=%.6f gpu_p50_ms=%.6f gpu_p95_ms=%.6f "
               "gpu_min_ms=%.6f max_abs=%.9g expected=%.9g\n",
               bh.p50, bh.p95, bh.min, bg.p50, bg.p95, bg.min,
               base_err, expected);
        printf("IQ2_XS_Q8K_PACKED_ACT_PACKED p50_ms=%.6f p95_ms=%.6f "
               "min_ms=%.6f gpu_p50_ms=%.6f gpu_p95_ms=%.6f "
               "gpu_min_ms=%.6f max_abs=%.9g expected=%.9g\n",
               ph.p50, ph.p95, ph.min, pg.p50, pg.p95, pg.min,
               packed_err, expected);
        const int correct = finite && base_err <= 1e-3 &&
                            packed_err <= 1e-3 && max_diff <= 1e-3;
        printf("IQ2_XS_Q8K_PACKED_ACT_RESULT label=%s %s correct=%s "
               "max_diff=%.9g gpu_p50_ratio=%.6f gpu_p95_ratio=%.6f\n",
               labels[shape_id], correct && pg.p50 < bg.p50 ? "WIN" : "LOSS",
               correct ? "yes" : "no", max_diff,
               pg.p50 / bg.p50, pg.p95 / bg.p95);
        ok = correct;
    }

cleanup:
    if (ok && getenv("DS4_QWEN_IQ2_DUMP_REGS"))
        ds4_vk_pipeline_dump_regs();
    iq4_timestamp_pool_destroy(&timestamps);
    ds4_gpu_tensor_free(out_packed);
    ds4_gpu_tensor_free(out_base);
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(selected);
    free(model);
    return ok;
}

/* One execution-engine change for the IQ2 parity campaign.  The control is
 * the promoted Wave32/rows4 packed-Q8_K path; the candidate is one native
 * Wave64 workgroup per expert/output-N16 tile with LDS staging and INT8
 * cooperative matrices.  This is deliberately benchmark-only and never
 * enters a model selector. */
static int bench_iq2_subgroup_wmma_m1(void) {
    const uint32_t in_dim = 2560u, out_dim = 640u;
    const uint32_t n_experts = 10u, n_slots = 10u, n_tokens = 1u;
    const uint32_t blocks = in_dim / 256u;
    const uint64_t expert_stride = (uint64_t)out_dim * blocks * 74u;
    const uint64_t weight_bytes = (uint64_t)n_experts * expert_stride;
    const uint64_t x_bytes = (uint64_t)blocks * 292u;
    const uint64_t selected_bytes = (uint64_t)n_slots * sizeof(uint32_t);
    const uint64_t out_bytes = (uint64_t)n_slots * out_dim * sizeof(float);
    const int total = N_ITER + N_WARMUP;
    void *model = NULL;
    ds4_gpu_tensor *selected = NULL, *x = NULL, *out_control = NULL;
    ds4_gpu_tensor *out_candidate = NULL;
    iq4_timestamp_pool timestamps = {0};
    int ok = 1;
    if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 || !model)
        return 0;
    init_iq2_q8k_packed_activation_model(model, weight_bytes);
    /* Replace the all-zero probe payload with deterministic, valid IQ2
     * metadata for the parity witness.  This keeps the exact same bytes and
     * dimensions while exercising nontrivial grid/sign/scale/d values. */
    for (uint32_t e = 0; e < n_experts; ++e) {
        for (uint32_t row = 0; row < out_dim; ++row) {
            for (uint32_t b = 0; b < blocks; ++b) {
                uint8_t *p = (uint8_t *)model +
                    ((uint64_t)e * out_dim * blocks +
                     (uint64_t)row * blocks + b) * 74u;
                const uint16_t d = (uint16_t)(0x3800u + ((e + row + b) & 31u));
                memcpy(p, &d, sizeof(d));
                uint16_t *qs = (uint16_t *)(p + 2u);
                for (uint32_t q = 0; q < 32u; ++q) {
                    const uint16_t grid = (uint16_t)((e * 71u + row * 13u +
                                                       b * 17u + q * 19u) & 511u);
                    const uint16_t signs = (uint16_t)((e + row + q) * 37u & 127u);
                    qs[q] = (uint16_t)(grid | (uint16_t)(signs << 9u));
                }
                for (uint32_t s = 0; s < 8u; ++s)
                    p[66u + s] = (uint8_t)((e * 11u + row * 3u +
                                             b * 5u + s * 7u) & 255u);
            }
        }
    }
    selected = ds4_gpu_tensor_alloc(selected_bytes);
    x = ds4_gpu_tensor_alloc(x_bytes);
    out_control = ds4_gpu_tensor_alloc(out_bytes);
    out_candidate = ds4_gpu_tensor_alloc(out_bytes);
    if (!selected || !x || !out_control || !out_candidate ||
        !ds4_gpu_set_model_map(model, weight_bytes)) {
        fprintf(stderr, "IQ2 WMMA M1: allocation/model registration failed\n");
        ok = 0;
        goto cleanup;
    }
    uint32_t *sel = ds4_gpu_tensor_contents(selected);
    for (uint32_t i = 0; i < n_slots; ++i) sel[i] = (i * 3u) % n_experts;
    const double expected = fill_iq2_q8k_packed_activation(x, in_dim);
    ds4_vk_note_host_write();

    VkPipeline control = ds4_vk_pipeline_get_named(
        vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act_spv,
        vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act_spv_len, NULL,
        "IQ2_PARITY_CONTROL_ROWS4");
    VkPipeline candidate = ds4_vk_pipeline_get_native_subgroup(
        vk_qwen_iq2_subgroup_wmma_m1_spv,
        vk_qwen_iq2_subgroup_wmma_m1_spv_len, NULL,
        "IQ2_PARITY_CANDIDATE_WAVE64_WMMA");
    if (!control || !candidate) {
        fprintf(stderr, "IQ2 WMMA M1: pipeline creation failed\n");
        ok = 0;
        goto cleanup;
    }
    if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(2 * total))) {
        fprintf(stderr, "IQ2 WMMA M1: timestamp pool creation failed\n");
        ok = 0;
        goto cleanup;
    }
    double control_gpu[N_ITER] = {0}, candidate_gpu[N_ITER] = {0};
    double control_host[N_ITER] = {0}, candidate_host[N_ITER] = {0};
    for (int it = 0; it < total && ok; ++it) {
        const uint32_t pair_control = (uint32_t)it;
        const uint32_t pair_candidate = (uint32_t)(total + it);
        for (unsigned which = 0; which < 2u; ++which) {
            const double t0 = now_ms();
            const int began = ds4_gpu_begin_commands();
            VkCommandBuffer cb = ds4_vk_target_cb();
            int dispatched = 0;
            const uint32_t pair = which == 0u ? pair_control : pair_candidate;
            if (began && cb) {
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u);
                if (which == 0u) {
                    dispatched = iq2_q8_selected_direct_dispatch(
                        control, model, expert_stride, n_experts, n_slots,
                        in_dim, out_dim, selected, x, out_control, n_tokens);
                } else {
                    iq2_q8_selected_direct_pc pc = {
                        .w = ds4_vk_addr_of(model),
                        .x = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
                        .selected = ds4_vk_addr_of(ds4_gpu_tensor_contents(selected)),
                        .dst = ds4_vk_addr_of(ds4_gpu_tensor_contents(out_candidate)),
                        .expert_stride_blocks = expert_stride / 74u,
                        .in_dim = in_dim, .out_dim = out_dim,
                        .n_slots = n_slots, .n_tokens = n_tokens,
                        .n_total_experts = n_experts,
                        .expert_bases = 0, .use_expert_bases = 0, .pad = 0,
                    };
                    dispatched = ds4_vk_dispatch(
                        candidate, &pc, sizeof(pc),
                        (out_dim + 15u) / 16u, n_slots, 1u);
                }
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u + 1u);
            }
            const int ended = began ? ds4_gpu_end_commands() : 0;
            double gpu_ms = 0.0;
            if (!began || !cb || !dispatched || !ended ||
                !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                fprintf(stderr, "IQ2 WMMA M1: dispatch failed variant=%u it=%d\n",
                        which, it);
                ok = 0;
                break;
            }
            if (it >= N_WARMUP) {
                if (which == 0u) {
                    control_gpu[it - N_WARMUP] = gpu_ms;
                    control_host[it - N_WARMUP] = now_ms() - t0;
                } else {
                    candidate_gpu[it - N_WARMUP] = gpu_ms;
                    candidate_host[it - N_WARMUP] = now_ms() - t0;
                }
            }
        }
    }
    if (ok) {
        const float *co = ds4_gpu_tensor_contents(out_control);
        const float *xo = ds4_gpu_tensor_contents(out_candidate);
        double max_abs = 0.0, sum_sq = 0.0;
        uint64_t count = 0u;
        int finite = 1;
        for (uint64_t i = 0; i < (uint64_t)n_slots * out_dim; ++i) {
            if (!isfinite(co[i]) || !isfinite(xo[i])) finite = 0;
            const double d = (double)xo[i] - (double)co[i];
            const double ae = fabs(d);
            if (ae > max_abs) max_abs = ae;
            sum_sq += d * d;
            ++count;
        }
        const sample_summary cgs = summarize_samples(control_gpu, N_ITER);
        const sample_summary xgs = summarize_samples(candidate_gpu, N_ITER);
        const sample_summary chs = summarize_samples(control_host, N_ITER);
        const sample_summary xhs = summarize_samples(candidate_host, N_ITER);
        printf("IQ2_WMMA_M1 shape=%ux%u slots=%u blocks=%u local=64x1 "
               "tiles=16x16 grid=%ux%u weight_bytes=%llu activation_probe=%.9g\n",
               in_dim, out_dim, n_slots, blocks,
               (out_dim + 15u) / 16u, n_slots,
               (unsigned long long)weight_bytes, expected);
        printf("IQ2_WMMA_M1_CONTROL gpu_p50_ms=%.6f gpu_p95_ms=%.6f "
               "host_p50_ms=%.6f host_p95_ms=%.6f\n",
               cgs.p50, cgs.p95, chs.p50, chs.p95);
        printf("IQ2_WMMA_M1_CANDIDATE gpu_p50_ms=%.6f gpu_p95_ms=%.6f "
               "host_p50_ms=%.6f host_p95_ms=%.6f speedup=%.4fx "
               "max_abs=%.9g rms=%.9g nonfinite=%s exact=%s\n",
               xgs.p50, xgs.p95, xhs.p50, xhs.p95,
               cgs.p50 / xgs.p50, max_abs,
               count ? sqrt(sum_sq / (double)count) : 0.0,
               finite ? "0" : "1", (finite && max_abs == 0.0) ? "yes" : "no");
        /* A finite but non-identical result is a valid diagnostic run and a
         * candidate rejection, not a Vulkan/workload failure.  Keep rc=0 so
         * the authority log can distinguish numerical rejection from a
         * device fault. */
        ok = finite;
    }
cleanup:
    if (ok && getenv("DS4_QWEN_IQ2_DUMP_REGS")) ds4_vk_pipeline_dump_regs();
    iq4_timestamp_pool_destroy(&timestamps);
    ds4_gpu_tensor_free(out_candidate);
    ds4_gpu_tensor_free(out_control);
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(selected);
    free(model);
    return ok;
}

/* Decode-only M=1 geometry probe.  All candidates consume the promoted
 * packed-activation IQ2 contract and the same synthetic selected-expert
 * fixture; only output rows per Wave32 change. */
static int bench_iq2_skinny_rows(void) {
    const uint32_t in_dim = 2560u, out_dim = 640u;
    const uint32_t n_experts = 10u, n_slots = 10u, n_tokens = 1u;
    const uint32_t blocks = in_dim / 256u;
    const uint64_t expert_stride = (uint64_t)out_dim * blocks * 74u;
    const uint64_t weight_bytes = (uint64_t)n_experts * expert_stride;
    const uint64_t x_bytes = (uint64_t)blocks * 292u;
    const uint64_t selected_bytes = (uint64_t)n_slots * sizeof(uint32_t);
    const uint64_t out_bytes = (uint64_t)n_slots * out_dim * sizeof(float);
    const int total = N_ITER + N_WARMUP;
    void *model = NULL;
    ds4_gpu_tensor *selected = NULL, *x = NULL;
    ds4_gpu_tensor *outs[5] = { NULL, NULL, NULL, NULL, NULL };
    iq4_timestamp_pool timestamps = {0};
    int ok = 1;
    if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 || !model)
        return 0;
    init_iq2_q8k_packed_activation_model(model, weight_bytes);
    selected = ds4_gpu_tensor_alloc(selected_bytes);
    x = ds4_gpu_tensor_alloc(x_bytes);
    for (unsigned i = 0; i < 5u; i++) outs[i] = ds4_gpu_tensor_alloc(out_bytes);
    if (!selected || !x || !outs[0] || !outs[1] || !outs[2] ||
        !outs[3] || !outs[4] ||
        !ds4_gpu_set_model_map(model, weight_bytes)) {
        fprintf(stderr, "IQ2 skinny rows: allocation/model registration failed\n");
        ok = 0;
        goto cleanup;
    }
    uint32_t *sel = ds4_gpu_tensor_contents(selected);
    for (uint32_t i = 0; i < n_slots; i++) sel[i] = i;
    const double expected = fill_iq2_q8k_packed_activation(x, in_dim);
    VkPipeline pipes[5] = {
        ds4_vk_pipeline_get_named(
            vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act_spv,
            vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act_spv_len, NULL,
            "IQ2_SKINNY_ROWS4"),
        ds4_vk_pipeline_get_named(
            vk_matvec_iq2_xs_q8_k_selected_rows2_packed_act_spv,
            vk_matvec_iq2_xs_q8_k_selected_rows2_packed_act_spv_len, NULL,
            "IQ2_SKINNY_ROWS2"),
        ds4_vk_pipeline_get_named(
            vk_matvec_iq2_xs_q8_k_selected_rows1_packed_act_spv,
            vk_matvec_iq2_xs_q8_k_selected_rows1_packed_act_spv_len, NULL,
            "IQ2_SKINNY_ROWS1"),
        ds4_vk_pipeline_get_named(
            vk_matvec_iq2_xs_q8_k_selected_rows8_packed_act_spv,
            vk_matvec_iq2_xs_q8_k_selected_rows8_packed_act_spv_len, NULL,
            "IQ2_MULTI_ROWS8"),
        ds4_vk_pipeline_get_named(
            vk_matvec_iq2_xs_q8_k_selected_rows16_packed_act_spv,
            vk_matvec_iq2_xs_q8_k_selected_rows16_packed_act_spv_len, NULL,
            "IQ2_MULTI_ROWS16"),
    };
    if (!pipes[0] || !pipes[1] || !pipes[2] || !pipes[3] || !pipes[4]) {
        fprintf(stderr, "IQ2 skinny rows: pipeline creation failed\n");
        ok = 0;
        goto cleanup;
    }
    if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(5 * total))) {
        fprintf(stderr, "IQ2 skinny rows: timestamp pool creation failed\n");
        ok = 0;
        goto cleanup;
    }
    double host[5][N_ITER] = {{0}}, gpu[5][N_ITER] = {{0}};
    const uint32_t rows[5] = {4u, 2u, 1u, 8u, 16u};
    const char *labels[5] = {"ROWS4", "ROWS2", "ROWS1", "ROWS8", "ROWS16"};
    for (int it = 0; it < total && ok; it++) {
        for (unsigned c = 0; c < 5u; c++) {
            const uint32_t pair = c * (uint32_t)total + (uint32_t)it;
            const double t0 = now_ms();
            const int began = ds4_gpu_begin_commands();
            VkCommandBuffer cb = ds4_vk_target_cb();
            int dispatched = 0;
            if (began && cb) {
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u);
                dispatched = iq2_q8_selected_direct_dispatch_rows(
                    pipes[c], model, expert_stride, n_experts, n_slots,
                    in_dim, out_dim, rows[c], selected, x, outs[c], n_tokens);
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u + 1u);
            }
            const int ended = began ? ds4_gpu_end_commands() : 0;
            double gpu_ms = 0.0;
            if (!began || !cb || !dispatched || !ended ||
                !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                fprintf(stderr, "IQ2 skinny rows: dispatch failed %s iter=%d\n",
                        labels[c], it);
                ok = 0;
                break;
            }
            if (it >= N_WARMUP) {
                host[c][it - N_WARMUP] = now_ms() - t0;
                gpu[c][it - N_WARMUP] = gpu_ms;
            }
        }
    }
    if (ok) {
        printf("IQ2_SKINNY_BENCH shape=%ux%u slots=%u tokens=%u blocks=%u "
               "weight_bytes=%llu rows4/2/1/8/16=32x1/64/128 grids=%u/%u/%u/%u/%u\n",
               in_dim, out_dim, n_slots, n_tokens, blocks,
               (unsigned long long)weight_bytes,
               (out_dim + 3u) / 4u, (out_dim + 1u) / 2u, out_dim,
               (out_dim + 7u) / 8u, (out_dim + 15u) / 16u);
        const float *ref = ds4_gpu_tensor_contents(outs[0]);
        for (unsigned c = 0; c < 5u; c++) {
            const float *got = ds4_gpu_tensor_contents(outs[c]);
            double max_abs = 0.0, pair_diff = 0.0;
            int finite = 1;
            for (uint64_t i = 0; i < (uint64_t)n_slots * out_dim; i++) {
                if (!isfinite(got[i])) finite = 0;
                const double ae = fabs((double)got[i] - expected);
                const double de = fabs((double)got[i] - (double)ref[i]);
                if (ae > max_abs) max_abs = ae;
                if (de > pair_diff) pair_diff = de;
            }
            const sample_summary hs = summarize_samples(host[c], N_ITER);
            const sample_summary gs = summarize_samples(gpu[c], N_ITER);
            printf("IQ2_SKINNY %s rows_per_wg=%u p50_ms=%.6f p95_ms=%.6f "
                   "gpu_p50_ms=%.6f gpu_p95_ms=%.6f effective_GBps=%.3f "
                   "max_abs=%.9g pair_diff=%.9g finite=%s ratio_vs_rows4=%.6f\n",
                   labels[c], rows[c], hs.p50, hs.p95, gs.p50, gs.p95,
                   (double)weight_bytes / (gs.p50 / 1000.0) / 1e9,
                   max_abs, pair_diff, finite ? "yes" : "no",
                   c == 0u ? 1.0 : gs.p50 / summarize_samples(gpu[0], N_ITER).p50);
            if (!finite || max_abs != 0.0 || pair_diff != 0.0) ok = 0;
        }
    }
cleanup:
    if (ok && getenv("DS4_QWEN_IQ2_DUMP_REGS")) ds4_vk_pipeline_dump_regs();
    iq4_timestamp_pool_destroy(&timestamps);
    for (unsigned i = 0; i < 5u; i++) ds4_gpu_tensor_free(outs[i]);
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(selected);
    free(model);
    return ok;
}

/* EXPERIMENTAL F32 64-lane IQ4_NL down (AUDIT 2026-09-03): same shape as
 * bench_iq4_selected but activation is direct F32 (no Q8_0), and it calls
 * the new native-subgroup wrapper.  Measured separately from the control. */
static double bench_iq4_f32_selected(uint32_t n_tokens, double *gbps_out,
                                      uint32_t in_dim, uint32_t out_dim) {
    const uint32_t n_experts = 10u, n_slots = 10u;
    const uint32_t blocks = in_dim / 32u;
    const uint64_t expert_stride = (uint64_t)out_dim * blocks * 18u;
    const uint64_t weight_bytes = (uint64_t)n_experts * expert_stride;
    const uint64_t slot_tokens = (uint64_t)n_tokens * n_slots;
    const uint64_t selected_bytes = slot_tokens * sizeof(uint32_t);
    const uint64_t x_bytes = slot_tokens * in_dim * sizeof(float);
    const uint64_t out_bytes = slot_tokens * out_dim * sizeof(float);
    void *model = NULL;
    if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 || !model)
        exit(1);
    memset(model, 0x11, (size_t)weight_bytes);
    for (uint64_t b = 0; b < (uint64_t)n_experts * out_dim * blocks; b++) {
        uint8_t *p = (uint8_t *)model + b * 18u;
        p[0] = 0x00; p[1] = 0x3c; /* finite d=1 */
    }
    if (!ds4_gpu_set_model_map(model, weight_bytes)) exit(1);
    ds4_gpu_tensor *sel = ds4_gpu_tensor_alloc(selected_bytes);
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(x_bytes);
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(out_bytes);
    if (!sel || !x || !out) exit(1);
    uint32_t *s = ds4_gpu_tensor_contents(sel);
    for (uint32_t t = 0; t < n_tokens; t++)
        for (uint32_t slot = 0; slot < n_slots; slot++)
            s[t * n_slots + slot] = slot;
    float *xp = ds4_gpu_tensor_contents(x);
    for (uint64_t i = 0; i < slot_tokens * in_dim; i++)
        xp[i] = 1.0f;
    double times[64];
    for (int it = 0; it < N_ITER + N_WARMUP; it++) {
        double t0 = now_ms();
        if (!ds4_gpu_begin_commands()) exit(1);
        int rc = ds4_gpu_matmul_iq4_nl_f32_selected_bases_tensor(
            out, model, weight_bytes, 0, expert_stride, n_experts, n_slots,
            in_dim, out_dim, sel, NULL, x, n_tokens);
        if (!rc) {
            fprintf(stderr, "IQ4 F32 selected dispatch failed\n");
            exit(1);
        }
        if (!ds4_gpu_end_commands()) exit(1);
        double dt = now_ms() - t0;
        if (it >= N_WARMUP) times[it - N_WARMUP] = dt;
    }
    double ms = median(times, N_ITER);
    if (gbps_out)
        *gbps_out = (double)weight_bytes / (ms / 1000.0) / 1e9;
    ds4_gpu_tensor_free(sel);
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(out);
    free(model);
    return ms;
}

/* Real selected IQ4_NL down geometry.  IQ4's Q8_0 activation is laid out per
 * selected slot (unlike IQ2/IQ3's shared Q8_K stream), so keep the slot
 * multiplier in x_bytes.  This measures the rows4 path's LDS reuse and packed
 * codebook dot directly instead of extrapolating from a Q8 proxy. */
static double bench_iq4_selected(uint32_t n_tokens, double *gbps_out,
                                  uint32_t in_dim, uint32_t out_dim) {
    const uint32_t n_experts = 10u, n_slots = 10u;
    const uint32_t blocks = in_dim / 32u;
    const uint64_t expert_stride = (uint64_t)out_dim * blocks * 18u;
    const uint64_t weight_bytes = (uint64_t)n_experts * expert_stride;
    const uint64_t slot_tokens = (uint64_t)n_tokens * n_slots;
    const uint64_t selected_bytes = slot_tokens * sizeof(uint32_t);
    const uint64_t x_bytes = slot_tokens * blocks * 34u;
    const uint64_t out_bytes = slot_tokens * out_dim * sizeof(float);
    void *model = NULL;
    if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 || !model)
        exit(1);
    memset(model, 0x11, (size_t)weight_bytes);
    for (uint64_t b = 0; b < (uint64_t)n_experts * out_dim * blocks; b++) {
        uint8_t *p = (uint8_t *)model + b * 18u;
        p[0] = 0x00; p[1] = 0x3c; /* finite d=1 */
    }
    if (!ds4_gpu_set_model_map(model, weight_bytes)) exit(1);
    ds4_gpu_tensor *sel = ds4_gpu_tensor_alloc(selected_bytes);
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(x_bytes);
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(out_bytes);
    if (!sel || !x || !out) exit(1);
    uint32_t *s = ds4_gpu_tensor_contents(sel);
    for (uint32_t t = 0; t < n_tokens; t++)
        for (uint32_t slot = 0; slot < n_slots; slot++)
            s[t * n_slots + slot] = slot;
    uint8_t *xp = ds4_gpu_tensor_contents(x);
    memset(xp, 0, (size_t)x_bytes);
    for (uint64_t b = 0; b < slot_tokens * blocks; b++) {
        float d = 1.0f;
        memcpy(xp + b * 34u, &d, sizeof(d));
        memset(xp + b * 34u + 2u, 1, 32u);
    }
    double times[64];
    for (int it = 0; it < N_ITER + N_WARMUP; it++) {
        double t0 = now_ms();
        if (!ds4_gpu_begin_commands()) exit(1);
        int rc = ds4_gpu_matmul_iq4_nl_q8_0_selected_tensor(
            out, model, weight_bytes, 0, expert_stride, n_experts, n_slots,
            in_dim, out_dim, sel, x, n_tokens);
        if (!rc) { fprintf(stderr, "IQ4 selected dispatch failed\n"); exit(1); }
        if (!ds4_gpu_end_commands()) exit(1);
        double dt = now_ms() - t0;
        if (it >= N_WARMUP) times[it - N_WARMUP] = dt;
    }
    double ms = median(times, N_ITER);
    if (gbps_out)
        *gbps_out = (double)weight_bytes / (ms / 1000.0) / 1e9;
    ds4_gpu_tensor_free(sel);
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(out);
    free(model);
    return ms;
}

/* PIPE2/PIPE3/PACKED same-session benchmark: the exact CTRL SPIR-V and the five opt-in
 * variants use one fixture, one timestamp pool, and the same command
 * submission order.  This direct harness intentionally bypasses the
 * production selector; the selectors remain covered separately by their env
 * flags and E2E gate. */
static int bench_iq4_pipe2_variants(void) {
    const uint32_t in_dim = 640u;
    const uint32_t out_dim = 2560u;
    const uint32_t n_experts = 10u;
    const uint32_t n_slots = 10u;
    const uint32_t n_tokens = 1u;
    const uint32_t blocks = in_dim / 32u;
    const uint64_t expert_stride = (uint64_t)out_dim * blocks * 18u;
    const uint64_t weight_bytes = (uint64_t)n_experts * expert_stride;
    const uint64_t slot_tokens = (uint64_t)n_tokens * n_slots;
    const uint64_t selected_bytes = slot_tokens * sizeof(uint32_t);
    const uint64_t q8_bytes = slot_tokens * blocks * 34u;
    const uint64_t out_bytes = slot_tokens * out_dim * sizeof(float);
    const uint32_t n_candidates = 6u;
    const int total = N_ITER + N_WARMUP;
    const float expected = -66560.0f;
    void *model = NULL;
    ds4_gpu_tensor *selected = NULL;
    ds4_gpu_tensor *x_q8 = NULL;
    ds4_gpu_tensor *outs[6] = {0};
    iq4_timestamp_pool timestamps = {0};
    int ok = 1;

    if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 || !model) {
        fprintf(stderr, "IQ4 PIPE2 bench: model allocation failed\n");
        return 0;
    }
    memset(model, 0x11, (size_t)weight_bytes);
    for (uint64_t b = 0;
         b < (uint64_t)n_experts * out_dim * blocks; b++) {
        uint8_t *p = (uint8_t *)model + b * 18u;
        p[0] = 0x00;
        p[1] = 0x3c; /* f16 d=1 */
    }
    if (!ds4_gpu_set_model_map(model, weight_bytes)) {
        fprintf(stderr, "IQ4 PIPE2 bench: model registration failed\n");
        free(model);
        return 0;
    }
    selected = ds4_gpu_tensor_alloc(selected_bytes);
    x_q8 = ds4_gpu_tensor_alloc(q8_bytes);
    for (uint32_t c = 0; c < n_candidates; c++)
        outs[c] = ds4_gpu_tensor_alloc(out_bytes);
    if (!selected || !x_q8 || !outs[0] || !outs[1] || !outs[2] ||
        !outs[3] || !outs[4] || !outs[5]) {
        fprintf(stderr, "IQ4 PIPE2 bench: tensor allocation failed\n");
        ok = 0;
        goto cleanup;
    }

    uint32_t *sel = ds4_gpu_tensor_contents(selected);
    for (uint32_t slot = 0; slot < n_slots; slot++) sel[slot] = slot;
    uint8_t *q8 = ds4_gpu_tensor_contents(x_q8);
    memset(q8, 0, (size_t)q8_bytes);
    for (uint32_t b = 0; b < blocks * n_slots; b++) {
        const uint16_t d = 0x3c00u; /* f16 d=1 */
        memcpy(q8 + (uint64_t)b * 34u, &d, sizeof(d));
        memset(q8 + (uint64_t)b * 34u + 2u, 1, 32u);
    }
    for (uint32_t c = 0; c < n_candidates; c++)
        memset(ds4_gpu_tensor_contents(outs[c]), 0, (size_t)out_bytes);

    const char *tags[6] = {
        "CTRL", "PIPE2_SIMPLE", "PIPE2_PINGPONG", "PIPE2_B",
        "PIPE3_PREFETCH2", "PACKED_IQ4_LDS"
    };
    VkPipeline pipes[6] = {0};
    pipes[0] = ds4_vk_pipeline_get_named(
        vk_matvec_iq4_nl_q8_0_selected_rows4_spv,
        vk_matvec_iq4_nl_q8_0_selected_rows4_spv_len, NULL,
        "IQ4_CTRL_rows4");
    pipes[1] = ds4_vk_pipeline_get_named(
        vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_spv,
        vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_spv_len, NULL,
        "IQ4_PIPE2_SIMPLE_rows4");
    pipes[2] = ds4_vk_pipeline_get_named(
        vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_pingpong_spv,
        vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_pingpong_spv_len, NULL,
        "IQ4_PIPE2_PINGPONG_rows4");
    pipes[3] = ds4_vk_pipeline_get_named(
        vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_b_spv,
        vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_b_spv_len, NULL,
        "IQ4_PIPE2_B_rows4");
    pipes[4] = ds4_vk_pipeline_get_named(
        vk_matvec_iq4_nl_q8_0_selected_rows4_pipe3_spv,
        vk_matvec_iq4_nl_q8_0_selected_rows4_pipe3_spv_len, NULL,
        "IQ4_PIPE3_PREFETCH2_rows4");
    pipes[5] = ds4_vk_pipeline_get_named(
        vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv,
        vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv_len, NULL,
        "IQ4_PACKED_IQ4_LDS_rows4");
    if (!pipes[0] || !pipes[1] || !pipes[2] || !pipes[3] || !pipes[4] ||
        !pipes[5]) {
        fprintf(stderr, "IQ4 PIPE2 bench: pipeline creation failed\n");
        ok = 0;
        goto cleanup;
    }
    if (!iq4_timestamp_pool_init(&timestamps,
                                 (uint32_t)(n_candidates * total))) {
        fprintf(stderr, "IQ4 PIPE2 bench: timestamp pool creation failed\n");
        ok = 0;
        goto cleanup;
    }

    double host[6][64] = {{0}};
    double gpu[6][64] = {{0}};
    for (int it = 0; it < total && ok; it++) {
        for (uint32_t c = 0; c < n_candidates; c++) {
            const double t0 = now_ms();
            const int began = ds4_gpu_begin_commands();
            VkCommandBuffer cb = ds4_vk_target_cb();
            const uint32_t pair = c * (uint32_t)total + (uint32_t)it;
            int dispatched = 0;
            if (began && cb) {
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u);
                dispatched = iq4_wave32_direct_dispatch(
                    pipes[c], model, expert_stride, n_experts, n_slots,
                    in_dim, out_dim, 4u, selected, x_q8, outs[c], n_tokens);
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u + 1u);
            }
            const int ended = began ? ds4_gpu_end_commands() : 0;
            if (!began || !cb || !dispatched || !ended ||
                !iq4_timestamp_read(&timestamps, pair, &gpu[c][it])) {
                fprintf(stderr, "IQ4 PIPE2 bench: dispatch failed at %s/%d\n",
                        tags[c], it);
                ok = 0;
                break;
            }
            host[c][it] = now_ms() - t0;
        }
    }

    if (ok) {
        printf("IQ4_PIPE2_BENCH shape=%ux%u slots=%u tokens=%u "
               "grid=%ux%u weight_bytes=%llu timestamp_period_ns=%.3f\n",
               in_dim, out_dim, n_slots, n_tokens, (out_dim + 3u) / 4u,
               n_slots, (unsigned long long)weight_bytes,
               (double)timestamps.period_ns);
        for (uint32_t c = 0; c < n_candidates; c++) {
            const sample_summary hs = summarize_samples(host[c], N_ITER);
            const sample_summary gs = summarize_samples(gpu[c], N_ITER);
            const float *got = ds4_gpu_tensor_contents(outs[c]);
            double max_abs = 0.0;
            for (uint64_t i = 0; i < slot_tokens * out_dim; i++) {
                const double ae = fabs((double)got[i] - (double)expected);
                if (ae > max_abs) max_abs = ae;
            }
            const double host_gbps = (double)weight_bytes /
                                     (hs.p50 / 1000.0) / 1e9;
            const double gpu_gbps = (double)weight_bytes /
                                    (gs.p50 / 1000.0) / 1e9;
            printf("IQ4_PIPE2 tag=%s local=32x1 rows_per_wg=4 "
                   "grid=%ux%u p50_ms=%.6f p95_ms=%.6f min_ms=%.6f "
                   "gpu_p50_ms=%.6f gpu_p95_ms=%.6f gpu_min_ms=%.6f "
                   "host_weight_GBps=%.3f gpu_weight_GBps=%.3f "
                   "max_abs=%.9g expected=%.9g\n",
                   tags[c], (out_dim + 3u) / 4u, n_slots,
                   hs.p50, hs.p95, hs.min, gs.p50, gs.p95, gs.min,
                   host_gbps, gpu_gbps, max_abs, (double)expected);
            if (max_abs != 0.0) ok = 0;
        }
    }

cleanup:
    if (ok && getenv("DS4_QWEN_IQ4_DUMP_REGS"))
        ds4_vk_pipeline_dump_regs();
    iq4_timestamp_pool_destroy(&timestamps);
    for (uint32_t c = 0; c < n_candidates; c++)
        ds4_gpu_tensor_free(outs[c]);
    ds4_gpu_tensor_free(selected);
    ds4_gpu_tensor_free(x_q8);
    free(model);
    return ok;
}

/* Decode-only M=1 geometry probe for the promoted packed IQ4_NL path.  The
 * three shaders consume identical IQ4_NL/Q8_0 bytes; only the output-row
 * ownership changes (4x8, 2x16, or 1x32 lanes per Wave32). */
static int bench_iq4_skinny_rows(void) {
    const uint32_t in_dim = 640u, out_dim = 2560u;
    const uint32_t n_experts = 10u, n_slots = 10u, n_tokens = 1u;
    const uint32_t blocks = in_dim / 32u;
    const uint64_t expert_stride = (uint64_t)out_dim * blocks * 18u;
    const uint64_t weight_bytes = (uint64_t)n_experts * expert_stride;
    const uint64_t selected_bytes = (uint64_t)n_slots * sizeof(uint32_t);
    const uint64_t x_bytes = (uint64_t)n_slots * blocks * 34u;
    const uint64_t out_bytes = (uint64_t)n_slots * out_dim * sizeof(float);
    const int total = N_ITER + N_WARMUP;
    void *model = NULL;
    ds4_gpu_tensor *selected = NULL, *x = NULL;
    ds4_gpu_tensor *outs[5] = { NULL, NULL, NULL, NULL, NULL };
    iq4_timestamp_pool timestamps = {0};
    int ok = 1;
    if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 || !model)
        return 0;
    memset(model, 0x11, (size_t)weight_bytes);
    for (uint64_t b = 0; b < (uint64_t)n_experts * out_dim * blocks; b++) {
        uint8_t *p = (uint8_t *)model + b * 18u;
        p[0] = 0x00; p[1] = 0x3c; /* f16 d=1 */
    }
    if (!ds4_gpu_set_model_map(model, weight_bytes)) {
        fprintf(stderr, "IQ4 skinny rows: model registration failed\n");
        free(model); return 0;
    }
    selected = ds4_gpu_tensor_alloc(selected_bytes);
    x = ds4_gpu_tensor_alloc(x_bytes);
    for (unsigned i = 0; i < 5u; i++) outs[i] = ds4_gpu_tensor_alloc(out_bytes);
    if (!selected || !x || !outs[0] || !outs[1] || !outs[2] ||
        !outs[3] || !outs[4]) {
        fprintf(stderr, "IQ4 skinny rows: allocation failed\n");
        ok = 0; goto cleanup;
    }
    uint32_t *sel = ds4_gpu_tensor_contents(selected);
    for (uint32_t i = 0; i < n_slots; i++) sel[i] = i;
    uint8_t *q8 = ds4_gpu_tensor_contents(x);
    memset(q8, 0, (size_t)x_bytes);
    for (uint32_t b = 0; b < blocks * n_slots; b++) {
        const uint16_t d = 0x3c00u;
        memcpy(q8 + (uint64_t)b * 34u, &d, sizeof(d));
        memset(q8 + (uint64_t)b * 34u + 2u, 1, 32u);
    }
    ds4_vk_note_host_write();
    VkPipeline pipes[5] = {
        ds4_vk_pipeline_get_named(
            vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv,
            vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv_len, NULL,
            "IQ4_SKINNY_ROWS4"),
        ds4_vk_pipeline_get_named(
            vk_matvec_iq4_nl_q8_0_selected_rows2_packed_spv,
            vk_matvec_iq4_nl_q8_0_selected_rows2_packed_spv_len, NULL,
            "IQ4_SKINNY_ROWS2"),
        ds4_vk_pipeline_get_named(
            vk_matvec_iq4_nl_q8_0_selected_rows1_packed_spv,
            vk_matvec_iq4_nl_q8_0_selected_rows1_packed_spv_len, NULL,
            "IQ4_SKINNY_ROWS1"),
        ds4_vk_pipeline_get_named(
            vk_matvec_iq4_nl_q8_0_selected_rows8_packed_spv,
            vk_matvec_iq4_nl_q8_0_selected_rows8_packed_spv_len, NULL,
            "IQ4_MULTI_ROWS8"),
        ds4_vk_pipeline_get_named(
            vk_matvec_iq4_nl_q8_0_selected_rows16_packed_spv,
            vk_matvec_iq4_nl_q8_0_selected_rows16_packed_spv_len, NULL,
            "IQ4_MULTI_ROWS16"),
    };
    if (!pipes[0] || !pipes[1] || !pipes[2] || !pipes[3] || !pipes[4]) {
        fprintf(stderr, "IQ4 skinny rows: pipeline creation failed\n");
        ok = 0; goto cleanup;
    }
    if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(5 * total))) {
        fprintf(stderr, "IQ4 skinny rows: timestamp pool failed\n");
        ok = 0; goto cleanup;
    }
    double host[5][N_ITER] = {{0}}, gpu[5][N_ITER] = {{0}};
    const uint32_t rows[5] = {4u, 2u, 1u, 8u, 16u};
    const char *labels[5] = {"ROWS4", "ROWS2", "ROWS1", "ROWS8", "ROWS16"};
    for (int it = 0; it < total && ok; it++) {
        for (unsigned c = 0; c < 5u; c++) {
            const uint32_t pair = c * (uint32_t)total + (uint32_t)it;
            const double t0 = now_ms();
            const int began = ds4_gpu_begin_commands();
            VkCommandBuffer cb = ds4_vk_target_cb();
            int dispatched = 0;
            if (began && cb) {
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u);
                dispatched = iq4_wave32_direct_dispatch(
                    pipes[c], model, expert_stride, n_experts, n_slots,
                    in_dim, out_dim, rows[c], selected, x, outs[c], n_tokens);
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u + 1u);
            }
            const int ended = began ? ds4_gpu_end_commands() : 0;
            double gpu_ms = 0.0;
            if (!began || !cb || !dispatched || !ended ||
                !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                fprintf(stderr, "IQ4 skinny rows: dispatch failed %s/%d\n",
                        labels[c], it);
                ok = 0; break;
            }
            if (it >= N_WARMUP) {
                host[c][it - N_WARMUP] = now_ms() - t0;
                gpu[c][it - N_WARMUP] = gpu_ms;
            }
        }
    }
    if (ok) {
        const float *ref = ds4_gpu_tensor_contents(outs[0]);
        printf("IQ4_SKINNY_BENCH shape=%ux%u slots=%u tokens=%u blocks=%u "
               "weight_bytes=%llu rows4/2/1/8/16=640x1280x2560/320x160\n",
               in_dim, out_dim, n_slots, n_tokens, blocks,
               (unsigned long long)weight_bytes);
        for (unsigned c = 0; c < 5u; c++) {
            const float *got = ds4_gpu_tensor_contents(outs[c]);
            double max_abs = 0.0, pair_diff = 0.0;
            int finite = 1;
            for (uint64_t i = 0; i < (uint64_t)n_slots * out_dim; i++) {
                if (!isfinite(got[i])) finite = 0;
                const double ae = fabs((double)got[i] + 66560.0);
                const double de = fabs((double)got[i] - (double)ref[i]);
                if (ae > max_abs) max_abs = ae;
                if (de > pair_diff) pair_diff = de;
            }
            const sample_summary hs = summarize_samples(host[c], N_ITER);
            const sample_summary gs = summarize_samples(gpu[c], N_ITER);
            printf("IQ4_SKINNY %s rows_per_wg=%u p50_ms=%.6f p95_ms=%.6f "
                   "gpu_p50_ms=%.6f gpu_p95_ms=%.6f effective_GBps=%.3f "
                   "max_abs=%.9g pair_diff=%.9g finite=%s ratio_vs_rows4=%.6f\n",
                   labels[c], rows[c], hs.p50, hs.p95, gs.p50, gs.p95,
                   (double)weight_bytes / (gs.p50 / 1000.0) / 1e9,
                   max_abs, pair_diff, finite ? "yes" : "no",
                   c == 0u ? 1.0 : gs.p50 /
                       summarize_samples(gpu[0], N_ITER).p50);
            if (!finite || max_abs != 0.0 || pair_diff != 0.0) ok = 0;
        }
    }
cleanup:
    if (ok && getenv("DS4_QWEN_IQ4_DUMP_REGS"))
        ds4_vk_pipeline_dump_regs();
    iq4_timestamp_pool_destroy(&timestamps);
    for (unsigned i = 0; i < 5u; i++) ds4_gpu_tensor_free(outs[i]);
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(selected); free(model);
    return ok;
}

/* Exact-shape second-pass A/B for the promoted IQ4 PACKED path.  The fixture
 * deliberately exercises every low/high IQ4_NL nibble and signed Q8_0 value,
 * then compares both GPU outputs with a CPU oracle that mirrors the canonical
 * 18-byte block mapping.  The two pipelines are interleaved in one session;
 * the old PIPE2/PIPE3 candidates are intentionally not part of this probe. */
static int bench_iq4_packed_kvalues_lut(void) {
    static const int kvalues[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    const uint32_t in_dim = 640u;
    const uint32_t out_dim = 2560u;
    const uint32_t n_experts = 10u;
    const uint32_t n_slots = 10u;
    const uint32_t n_tokens = 1u;
    const uint32_t blocks = in_dim / 32u;
    const uint64_t expert_stride = (uint64_t)out_dim * blocks * 18u;
    const uint64_t weight_bytes = (uint64_t)n_experts * expert_stride;
    const uint64_t slot_tokens = (uint64_t)n_slots * n_tokens;
    const uint64_t selected_bytes = slot_tokens * sizeof(uint32_t);
    const uint64_t x_bytes = slot_tokens * blocks * 34u;
    const uint64_t out_count = slot_tokens * out_dim;
    const uint64_t out_bytes = out_count * sizeof(float);
    const int total = N_ITER + N_WARMUP;
    void *model = NULL;
    ds4_gpu_tensor *selected = NULL;
    ds4_gpu_tensor *x_q8 = NULL;
    ds4_gpu_tensor *out_base = NULL;
    ds4_gpu_tensor *out_lut = NULL;
    float *reference = NULL;
    iq4_timestamp_pool timestamps = {0};
    int ok = 1;

    if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 || !model) {
        fprintf(stderr, "IQ4 kvalues bench: model allocation failed\n");
        return 0;
    }
    selected = ds4_gpu_tensor_alloc(selected_bytes);
    x_q8 = ds4_gpu_tensor_alloc(x_bytes);
    out_base = ds4_gpu_tensor_alloc(out_bytes);
    out_lut = ds4_gpu_tensor_alloc(out_bytes);
    reference = malloc((size_t)out_bytes);
    if (!selected || !x_q8 || !out_base || !out_lut || !reference) {
        fprintf(stderr, "IQ4 kvalues bench: allocation failed\n");
        ok = 0;
        goto cleanup;
    }

    memset(model, 0, (size_t)weight_bytes);
    uint8_t *xbuf = ds4_gpu_tensor_contents(x_q8);
    for (uint32_t slot = 0u; slot < n_slots; slot++) {
        for (uint32_t block = 0u; block < blocks; block++) {
            uint8_t *xp = xbuf + ((uint64_t)slot * blocks + block) * 34u;
            xp[0] = 0x00u; xp[1] = 0x3cu; /* Q8_0 d=1 */
            int8_t *xq = (int8_t *)(xp + 2u);
            for (uint32_t value = 0u; value < 32u; value++)
                xq[value] = (int8_t)(((slot * 7u + block * 5u +
                                        value * 3u) % 31u) - 15);
        }
    }
    for (uint32_t expert = 0u; expert < n_experts; expert++) {
        for (uint32_t row = 0u; row < out_dim; row++) {
            for (uint32_t block = 0u; block < blocks; block++) {
                const uint64_t block_id =
                    ((uint64_t)expert * out_dim + row) * blocks + block;
                uint8_t *wp = (uint8_t *)model + block_id * 18u;
                wp[0] = 0x00u; wp[1] = 0x3cu; /* IQ4_NL d=1 */
                for (uint32_t qbyte = 0u; qbyte < 16u; qbyte++) {
                    const uint32_t lo = (expert * 3u + row * 5u +
                                         block * 7u + qbyte * 11u + 1u) & 15u;
                    const uint32_t hi = (expert * 13u + row * 17u +
                                         block * 19u + qbyte * 23u + 9u) & 15u;
                    wp[2u + qbyte] = (uint8_t)(lo | (hi << 4u));
                }
            }
        }
    }
    uint32_t *sel = ds4_gpu_tensor_contents(selected);
    for (uint32_t slot = 0u; slot < n_slots; slot++)
        sel[slot] = slot;

    /* CPU oracle for the exact IQ4_NL mapping used by the packed shader:
     * values 0..15 use the low nibble plane and 16..31 the high plane. */
    const int8_t *xbytes = (const int8_t *)xbuf;
    for (uint32_t slot = 0u; slot < n_slots; slot++) {
        const uint32_t expert = sel[slot];
        for (uint32_t row = 0u; row < out_dim; row++) {
            int sum = 0;
            for (uint32_t block = 0u; block < blocks; block++) {
                const uint64_t block_id =
                    ((uint64_t)expert * out_dim + row) * blocks + block;
                const uint8_t *wp = (const uint8_t *)model + block_id * 18u;
                const int8_t *xq = xbytes +
                    ((uint64_t)slot * blocks + block) * 34u + 2u;
                int dot = 0;
                for (uint32_t value = 0u; value < 32u; value++) {
                    const uint32_t qbyte = wp[2u + (value & 15u)];
                    const uint32_t qindex =
                        (qbyte >> ((value >> 4u) * 4u)) & 15u;
                    dot += kvalues[qindex] * (int)xq[value];
                }
                sum += dot;
            }
            reference[(uint64_t)slot * out_dim + row] = (float)sum;
        }
    }
    if (!ds4_gpu_set_model_map(model, weight_bytes)) {
        fprintf(stderr, "IQ4 kvalues bench: model registration failed\n");
        ok = 0;
        goto cleanup;
    }
    memset(ds4_gpu_tensor_contents(out_base), 0, (size_t)out_bytes);
    memset(ds4_gpu_tensor_contents(out_lut), 0, (size_t)out_bytes);
    ds4_vk_note_host_write();

    VkPipeline base = ds4_vk_pipeline_get_named(
        vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv,
        vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv_len, NULL,
        "IQ4_PACKED_KVALUES_BASELINE_rows4");
    VkPipeline lut = ds4_vk_pipeline_get_named(
        vk_matvec_iq4_nl_q8_0_selected_rows4_packed_kvalues_lut_spv,
        vk_matvec_iq4_nl_q8_0_selected_rows4_packed_kvalues_lut_spv_len, NULL,
        "IQ4_PACKED_KVALUES_LUT_rows4");
    if (!base || !lut) {
        fprintf(stderr, "IQ4 kvalues bench: pipeline creation failed\n");
        ok = 0;
        goto cleanup;
    }
    if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(2 * total))) {
        fprintf(stderr, "IQ4 kvalues bench: timestamp pool failed\n");
        ok = 0;
        goto cleanup;
    }

    double base_host[64] = {0}, lut_host[64] = {0};
    double base_gpu[64] = {0}, lut_gpu[64] = {0};
    for (int it = 0; it < total && ok; it++) {
        for (uint32_t variant = 0u; variant < 2u; variant++) {
            const double t0 = now_ms();
            const int began = ds4_gpu_begin_commands();
            VkCommandBuffer cb = ds4_vk_target_cb();
            const uint32_t pair = variant == 0u
                ? (uint32_t)it : (uint32_t)(total + it);
            int dispatched = 0;
            if (began && cb) {
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u);
                dispatched = iq4_wave32_direct_dispatch(
                    variant == 0u ? base : lut, model, expert_stride,
                    n_experts, n_slots, in_dim, out_dim, 4u,
                    selected, x_q8, variant == 0u ? out_base : out_lut,
                    n_tokens);
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u + 1u);
            }
            const int ended = began ? ds4_gpu_end_commands() : 0;
            double gpu_ms = 0.0;
            if (!began || !cb || !dispatched || !ended ||
                !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                fprintf(stderr,
                        "IQ4 kvalues bench: dispatch failed variant=%s iter=%d\n",
                        variant == 0u ? "baseline" : "lut", it);
                ok = 0;
                break;
            }
            if (it >= N_WARMUP) {
                const uint32_t sample = (uint32_t)(it - N_WARMUP);
                if (variant == 0u) {
                    base_gpu[sample] = gpu_ms;
                    base_host[sample] = now_ms() - t0;
                } else {
                    lut_gpu[sample] = gpu_ms;
                    lut_host[sample] = now_ms() - t0;
                }
            }
        }
    }

    if (ok) {
        const float *bo = ds4_gpu_tensor_contents(out_base);
        const float *lo = ds4_gpu_tensor_contents(out_lut);
        double base_err = 0.0, lut_err = 0.0, max_diff = 0.0;
        int finite = 1;
        for (uint64_t i = 0u; i < out_count; i++) {
            if (!isfinite(bo[i]) || !isfinite(lo[i])) finite = 0;
            const double be = fabs((double)bo[i] - reference[i]);
            const double le = fabs((double)lo[i] - reference[i]);
            const double de = fabs((double)bo[i] - (double)lo[i]);
            if (be > base_err) base_err = be;
            if (le > lut_err) lut_err = le;
            if (de > max_diff) max_diff = de;
        }
        const sample_summary bh = summarize_samples(base_host, N_ITER);
        const sample_summary lh = summarize_samples(lut_host, N_ITER);
        const sample_summary bg = summarize_samples(base_gpu, N_ITER);
        const sample_summary lg = summarize_samples(lut_gpu, N_ITER);
        printf("IQ4_PACKED_KVALUES_BENCH shape=%ux%u slots=%u tokens=%u "
               "grid=%ux%u weight_bytes=%llu timestamp_period_ns=%.3f\n",
               in_dim, out_dim, n_slots, n_tokens, (out_dim + 3u) / 4u,
               n_slots, (unsigned long long)weight_bytes,
               (double)timestamps.period_ns);
        printf("IQ4_PACKED_KVALUES_BASELINE p50_ms=%.6f p95_ms=%.6f "
               "min_ms=%.6f gpu_p50_ms=%.6f gpu_p95_ms=%.6f "
               "gpu_min_ms=%.6f max_abs=%.9g\n",
               bh.p50, bh.p95, bh.min, bg.p50, bg.p95, bg.min, base_err);
        printf("IQ4_PACKED_KVALUES_LUT p50_ms=%.6f p95_ms=%.6f "
               "min_ms=%.6f gpu_p50_ms=%.6f gpu_p95_ms=%.6f "
               "gpu_min_ms=%.6f max_abs=%.9g\n",
               lh.p50, lh.p95, lh.min, lg.p50, lg.p95, lg.min, lut_err);
        const int correct = finite && base_err == 0.0 && lut_err == 0.0 &&
                            max_diff == 0.0;
        printf("IQ4_PACKED_KVALUES_RESULT=%s correct=%s max_diff=%.9g "
               "gpu_p50_ratio=%.6f gpu_p95_ratio=%.6f\n",
               correct && lg.p50 < bg.p50 ? "WIN" : "LOSS",
               correct ? "yes" : "no", max_diff,
               lg.p50 / bg.p50, lg.p95 / bg.p95);
        ok = correct;
    }

cleanup:
    if (ok && getenv("DS4_QWEN_IQ4_DUMP_REGS"))
        ds4_vk_pipeline_dump_regs();
    iq4_timestamp_pool_destroy(&timestamps);
    ds4_gpu_tensor_free(out_lut);
    ds4_gpu_tensor_free(out_base);
    ds4_gpu_tensor_free(x_q8);
    ds4_gpu_tensor_free(selected);
    free(reference);
    free(model);
    return ok;
}

/* Exact real-shape A/B for the final low-risk IQ4 experiment.  The only
 * shader-side difference is Q8_0 activation qs staging: production PACKED
 * uses 32 scalar LDS values, while packed_act uses eight native-layout dword
 * loads and eight LDS dwords.  The IQ4 18-byte stream, kvalues, PINGPONG
 * schedule, row geometry and selected-expert ABI are otherwise identical. */
static int bench_iq4_packed_activation(void) {
    static const int kvalues[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    const uint32_t in_dim = 640u;
    const uint32_t out_dim = 2560u;
    const uint32_t n_experts = 10u;
    const uint32_t n_slots = 10u;
    const uint32_t n_tokens = 1u;
    const uint32_t blocks = in_dim / 32u;
    const uint64_t expert_stride = (uint64_t)out_dim * blocks * 18u;
    const uint64_t weight_bytes = (uint64_t)n_experts * expert_stride;
    const uint64_t slot_tokens = (uint64_t)n_slots * n_tokens;
    const uint64_t selected_bytes = slot_tokens * sizeof(uint32_t);
    const uint64_t x_bytes = slot_tokens * blocks * 34u;
    const uint64_t out_count = slot_tokens * out_dim;
    const uint64_t out_bytes = out_count * sizeof(float);
    const int total = N_ITER + N_WARMUP;
    void *model = NULL;
    ds4_gpu_tensor *selected = NULL;
    ds4_gpu_tensor *x_q8 = NULL;
    ds4_gpu_tensor *out_base = NULL;
    ds4_gpu_tensor *out_packed = NULL;
    float *reference = NULL;
    iq4_timestamp_pool timestamps = {0};
    int ok = 1;

    if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 || !model) {
        fprintf(stderr, "IQ4 packed activation bench: model allocation failed\n");
        return 0;
    }
    selected = ds4_gpu_tensor_alloc(selected_bytes);
    x_q8 = ds4_gpu_tensor_alloc(x_bytes);
    out_base = ds4_gpu_tensor_alloc(out_bytes);
    out_packed = ds4_gpu_tensor_alloc(out_bytes);
    reference = malloc((size_t)out_bytes);
    if (!selected || !x_q8 || !out_base || !out_packed || !reference) {
        fprintf(stderr, "IQ4 packed activation bench: allocation failed\n");
        ok = 0;
        goto cleanup;
    }

    memset(model, 0, (size_t)weight_bytes);
    uint8_t *xbuf = ds4_gpu_tensor_contents(x_q8);
    for (uint32_t slot = 0u; slot < n_slots; slot++) {
        for (uint32_t block = 0u; block < blocks; block++) {
            uint8_t *xp = xbuf + ((uint64_t)slot * blocks + block) * 34u;
            xp[0] = 0x00u;
            xp[1] = 0x3cu; /* Q8_0 d=1 */
            int8_t *xq = (int8_t *)(xp + 2u);
            for (uint32_t value = 0u; value < 32u; value++)
                xq[value] = (int8_t)(((slot * 7u + block * 5u +
                                        value * 3u) % 31u) - 15);
        }
    }
    for (uint32_t expert = 0u; expert < n_experts; expert++) {
        for (uint32_t row = 0u; row < out_dim; row++) {
            for (uint32_t block = 0u; block < blocks; block++) {
                const uint64_t block_id =
                    ((uint64_t)expert * out_dim + row) * blocks + block;
                uint8_t *wp = (uint8_t *)model + block_id * 18u;
                wp[0] = 0x00u;
                wp[1] = 0x3cu; /* IQ4_NL d=1 */
                for (uint32_t qbyte = 0u; qbyte < 16u; qbyte++) {
                    const uint32_t lo = (expert * 3u + row * 5u +
                                         block * 7u + qbyte * 11u + 1u) & 15u;
                    const uint32_t hi = (expert * 13u + row * 17u +
                                         block * 19u + qbyte * 23u + 9u) & 15u;
                    wp[2u + qbyte] = (uint8_t)(lo | (hi << 4u));
                }
            }
        }
    }
    uint32_t *sel = ds4_gpu_tensor_contents(selected);
    for (uint32_t slot = 0u; slot < n_slots; slot++)
        sel[slot] = slot;

    const int8_t *xbytes = (const int8_t *)xbuf;
    for (uint32_t slot = 0u; slot < n_slots; slot++) {
        const uint32_t expert = sel[slot];
        for (uint32_t row = 0u; row < out_dim; row++) {
            int sum = 0;
            for (uint32_t block = 0u; block < blocks; block++) {
                const uint64_t block_id =
                    ((uint64_t)expert * out_dim + row) * blocks + block;
                const uint8_t *wp = (const uint8_t *)model + block_id * 18u;
                const int8_t *xq = xbytes +
                    ((uint64_t)slot * blocks + block) * 34u + 2u;
                int dot = 0;
                for (uint32_t value = 0u; value < 32u; value++) {
                    const uint32_t qbyte = wp[2u + (value & 15u)];
                    const uint32_t qindex =
                        (qbyte >> ((value >> 4u) * 4u)) & 15u;
                    dot += kvalues[qindex] * (int)xq[value];
                }
                sum += dot;
            }
            reference[(uint64_t)slot * out_dim + row] = (float)sum;
        }
    }

    if (!ds4_gpu_set_model_map(model, weight_bytes)) {
        fprintf(stderr, "IQ4 packed activation bench: model registration failed\n");
        ok = 0;
        goto cleanup;
    }
    memset(ds4_gpu_tensor_contents(out_base), 0, (size_t)out_bytes);
    memset(ds4_gpu_tensor_contents(out_packed), 0, (size_t)out_bytes);
    ds4_vk_note_host_write();

    VkPipeline base = ds4_vk_pipeline_get_named(
        vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv,
        vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv_len, NULL,
        "IQ4_PACKED_ACT_BASELINE_rows4");
    VkPipeline packed = ds4_vk_pipeline_get_named(
        vk_matvec_iq4_nl_q8_0_selected_rows4_packed_act_spv,
        vk_matvec_iq4_nl_q8_0_selected_rows4_packed_act_spv_len, NULL,
        "IQ4_PACKED_ACT_VARIANT_rows4");
    if (!base || !packed) {
        fprintf(stderr, "IQ4 packed activation bench: pipeline creation failed\n");
        ok = 0;
        goto cleanup;
    }
    if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(2 * total))) {
        fprintf(stderr, "IQ4 packed activation bench: timestamp pool failed\n");
        ok = 0;
        goto cleanup;
    }

    double base_host[64] = {0}, packed_host[64] = {0};
    double base_gpu[64] = {0}, packed_gpu[64] = {0};
    for (int it = 0; it < total && ok; it++) {
        for (uint32_t variant = 0u; variant < 2u; variant++) {
            const double t0 = now_ms();
            const int began = ds4_gpu_begin_commands();
            VkCommandBuffer cb = ds4_vk_target_cb();
            const uint32_t pair = variant == 0u
                ? (uint32_t)it : (uint32_t)(total + it);
            int dispatched = 0;
            if (began && cb) {
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u);
                dispatched = iq4_wave32_direct_dispatch(
                    variant == 0u ? base : packed, model, expert_stride,
                    n_experts, n_slots, in_dim, out_dim, 4u,
                    selected, x_q8,
                    variant == 0u ? out_base : out_packed, n_tokens);
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u + 1u);
            }
            const int ended = began ? ds4_gpu_end_commands() : 0;
            double gpu_ms = 0.0;
            if (!began || !cb || !dispatched || !ended ||
                !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                fprintf(stderr,
                        "IQ4 packed activation bench: dispatch failed variant=%s iter=%d\n",
                        variant == 0u ? "baseline" : "packed", it);
                ok = 0;
                break;
            }
            if (it >= N_WARMUP) {
                const uint32_t sample = (uint32_t)(it - N_WARMUP);
                if (variant == 0u) {
                    base_gpu[sample] = gpu_ms;
                    base_host[sample] = now_ms() - t0;
                } else {
                    packed_gpu[sample] = gpu_ms;
                    packed_host[sample] = now_ms() - t0;
                }
            }
        }
    }

    if (ok) {
        const float *bo = ds4_gpu_tensor_contents(out_base);
        const float *po = ds4_gpu_tensor_contents(out_packed);
        double base_err = 0.0, packed_err = 0.0, max_diff = 0.0;
        int finite = 1;
        for (uint64_t i = 0u; i < out_count; i++) {
            if (!isfinite(bo[i]) || !isfinite(po[i])) finite = 0;
            const double be = fabs((double)bo[i] - reference[i]);
            const double pe = fabs((double)po[i] - reference[i]);
            const double de = fabs((double)bo[i] - (double)po[i]);
            if (be > base_err) base_err = be;
            if (pe > packed_err) packed_err = pe;
            if (de > max_diff) max_diff = de;
        }
        const sample_summary bh = summarize_samples(base_host, N_ITER);
        const sample_summary ph = summarize_samples(packed_host, N_ITER);
        const sample_summary bg = summarize_samples(base_gpu, N_ITER);
        const sample_summary pg = summarize_samples(packed_gpu, N_ITER);
        printf("IQ4_PACKED_ACT_BENCH shape=%ux%u slots=%u tokens=%u "
               "blocks=%u grid=%ux%u weight_bytes=%llu "
               "timestamp_period_ns=%.3f\n",
               in_dim, out_dim, n_slots, n_tokens, blocks,
               (out_dim + 3u) / 4u, n_slots,
               (unsigned long long)weight_bytes,
               (double)timestamps.period_ns);
        printf("IQ4_PACKED_ACT_BASELINE p50_ms=%.6f p95_ms=%.6f "
               "min_ms=%.6f gpu_p50_ms=%.6f gpu_p95_ms=%.6f "
               "gpu_min_ms=%.6f max_abs=%.9g\n",
               bh.p50, bh.p95, bh.min, bg.p50, bg.p95, bg.min, base_err);
        printf("IQ4_PACKED_ACT_VARIANT p50_ms=%.6f p95_ms=%.6f "
               "min_ms=%.6f gpu_p50_ms=%.6f gpu_p95_ms=%.6f "
               "gpu_min_ms=%.6f max_abs=%.9g\n",
               ph.p50, ph.p95, ph.min, pg.p50, pg.p95, pg.min, packed_err);
        const int correct = finite && base_err == 0.0 && packed_err == 0.0 &&
                            max_diff == 0.0;
        printf("IQ4_PACKED_ACT_RESULT=%s correct=%s max_diff=%.9g "
               "gpu_p50_ratio=%.6f gpu_p95_ratio=%.6f\n",
               correct && pg.p50 < bg.p50 ? "WIN" : "LOSS",
               correct ? "yes" : "no", max_diff,
               pg.p50 / bg.p50, pg.p95 / bg.p95);
        ok = correct;
    }

cleanup:
    if (ok && getenv("DS4_QWEN_IQ4_DUMP_REGS"))
        ds4_vk_pipeline_dump_regs();
    iq4_timestamp_pool_destroy(&timestamps);
    ds4_gpu_tensor_free(out_packed);
    ds4_gpu_tensor_free(out_base);
    ds4_gpu_tensor_free(x_q8);
    ds4_gpu_tensor_free(selected);
    free(reference);
    free(model);
    return ok;
}

/* Matched F32->Q8_0->IQ4_NL authority for the native-vector campaign.  This
 * remains benchmark-only: it deliberately uses the production quantizer and
 * production selected rows4 PACKED consumer in one command buffer, with the
 * two GPU timestamp intervals split at the quantizer/consumer boundary.  The
 * fixture has the exact M=1 down shape and ten selected rows; it is not a
 * GGUF extraction, so the report labels its data provenance explicitly. */
static int bench_iq4_complete_path(void) {
    fprintf(stderr, "IQ4 complete: enter\n");
    const uint32_t in_dim = 640u, out_dim = 2560u;
    const uint32_t n_slots = 10u, n_tokens = 1u;
    uint32_t n_experts = 10u;
    const char *experts_env = getenv("DS4_QWEN_IQ4_EXPERTS");
    if (experts_env && experts_env[0]) {
        char *end = NULL;
        unsigned long v = strtoul(experts_env, &end, 10);
        if (end != experts_env && *end == '\0' && v > 0 && v <= UINT32_MAX)
            n_experts = (uint32_t)v;
    }
    const uint32_t blocks = in_dim / 32u;
    const uint64_t expert_stride = (uint64_t)out_dim * blocks * 18u;
    const uint64_t weight_bytes = (uint64_t)n_experts * expert_stride;
    const uint64_t selected_bytes = (uint64_t)n_slots * sizeof(uint32_t);
    const uint64_t f32_bytes = (uint64_t)n_slots * in_dim * sizeof(float);
    const uint64_t q8_bytes = (uint64_t)n_slots * blocks * 34u;
    const uint64_t out_bytes = (uint64_t)n_slots * out_dim * sizeof(float);
    const int total = N_ITER + N_WARMUP;
    void *model = NULL;
    ds4_gpu_tensor *selected = NULL, *x_f32 = NULL, *x_q8 = NULL;
    ds4_gpu_tensor *out_complete = NULL, *out_body = NULL;
    iq4_timestamp_pool timestamps = {0};
    double complete[64] = {0}, prep[64] = {0}, body[64] = {0};
    double complete_host[64] = {0}, body_host[64] = {0};
    int ok = 1;

    if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 || !model)
        return 0;
    const char *weight_file = getenv("DS4_QWEN_IQ4_WEIGHT_FILE");
    const int external_weights = weight_file && weight_file[0] &&
        load_exact_binary_file(weight_file, model, (size_t)weight_bytes);
    if (!external_weights) {
        /* Vary the bytes so this exercises the full IQ4_NL decode, while
         * keeping every scale finite and the fixture reproducible. */
        for (uint64_t b = 0; b < (uint64_t)n_experts * out_dim * blocks; b++) {
            uint8_t *p = (uint8_t *)model + b * 18u;
            p[0] = 0x00u; p[1] = 0x3cu;
            for (uint32_t q = 0; q < 16u; q++)
                p[2u + q] = (uint8_t)((b * 13u + q * 29u + 7u) & 0xffu);
        }
        if (weight_file && weight_file[0])
            fprintf(stderr, "IQ4 complete: external weight read failed or size mismatch: %s\n", weight_file);
    } else {
        fprintf(stderr, "IQ4 complete: using external GGUF expert slice %s (%llu bytes)\n",
                weight_file, (unsigned long long)weight_bytes);
    }
    selected = ds4_gpu_tensor_alloc(selected_bytes);
    x_f32 = ds4_gpu_tensor_alloc(f32_bytes);
    x_q8 = ds4_gpu_tensor_alloc(q8_bytes);
    out_complete = ds4_gpu_tensor_alloc(out_bytes);
    out_body = ds4_gpu_tensor_alloc(out_bytes);
    if (!selected || !x_f32 || !x_q8 || !out_complete || !out_body) {
        fprintf(stderr, "IQ4 complete: allocation failed\n");
        ok = 0; goto cleanup;
    }
    if (!ds4_gpu_set_model_map(model, weight_bytes)) { fprintf(stderr, "IQ4 complete: model map failed\n"); ok = 0; goto cleanup; }
    uint32_t *sel = ds4_gpu_tensor_contents(selected);
    float *xf = ds4_gpu_tensor_contents(x_f32);
    for (uint32_t s = 0; s < n_slots; s++) {
        sel[s] = n_experts == 10u ? s : (s * 37u + 11u) % n_experts;
        for (uint32_t k = 0; k < in_dim; k++)
            xf[(uint64_t)s * in_dim + k] =
                0.125f * (float)((int)((s * 17u + k * 7u) % 31u) - 15);
    }
    const char *ids_file = getenv("DS4_QWEN_IQ4_IDS_FILE");
    if (ids_file && ids_file[0] && !load_exact_binary_file(
            ids_file, sel, (size_t)n_slots * sizeof(*sel))) {
        fprintf(stderr, "IQ4 complete: selected-ID read failed: %s\n", ids_file);
    }
    memset(ds4_gpu_tensor_contents(x_q8), 0, (size_t)q8_bytes);
    memset(ds4_gpu_tensor_contents(out_complete), 0, (size_t)out_bytes);
    memset(ds4_gpu_tensor_contents(out_body), 0, (size_t)out_bytes);
    ds4_vk_note_host_write();

    /* Warm both paths before creating the authority timestamp stream. */
    for (int it = 0; it < 3; it++) {
        if (!ds4_gpu_begin_commands()) { fprintf(stderr, "IQ4 complete: begin warmup failed\n"); ok = 0; goto cleanup; }
        if (!ds4_gpu_qwen_quantize_q8_0_tensor(x_q8, x_f32, in_dim, n_slots)) {
            fprintf(stderr, "IQ4 complete: quant warmup failed\n"); ok = 0; goto cleanup;
        }
        if (!ds4_gpu_matmul_iq4_nl_q8_0_selected_tensor(
                out_complete, model, weight_bytes, 0, expert_stride,
                n_experts, n_slots, in_dim, out_dim, selected, x_q8, n_tokens)) {
            fprintf(stderr, "IQ4 complete: body warmup failed\n"); ok = 0; goto cleanup;
        }
        if (!ds4_gpu_end_commands()) { fprintf(stderr, "IQ4 complete: end warmup failed\n"); ok = 0; goto cleanup; }
        if (!ds4_gpu_begin_commands() ||
            !ds4_gpu_matmul_iq4_nl_q8_0_selected_tensor(
                out_body, model, weight_bytes, 0, expert_stride,
                n_experts, n_slots, in_dim, out_dim, selected, x_q8, n_tokens) ||
            !ds4_gpu_end_commands()) { fprintf(stderr, "IQ4 complete: body-only warmup failed\n"); ok = 0; goto cleanup; }
    }
    if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(6 * total))) {
        fprintf(stderr, "IQ4 complete: timestamp pool init failed\n");
        ok = 0; goto cleanup;
    }
    for (int it = 0; it < total && ok; it++) {
        const uint32_t p0 = 3u * (uint32_t)it;
        const double t0 = now_ms();
        ok = ds4_gpu_begin_commands();
        VkCommandBuffer cb = ds4_vk_target_cb();
        if (ok && cb) {
            vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                 timestamps.pool, p0 * 2u);
            ok = ds4_gpu_qwen_quantize_q8_0_tensor(
                x_q8, x_f32, in_dim, n_slots);
            vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                 timestamps.pool, (p0 + 1u) * 2u);
            ok = ok && ds4_gpu_matmul_iq4_nl_q8_0_selected_tensor(
                out_complete, model, weight_bytes, 0, expert_stride,
                n_experts, n_slots, in_dim, out_dim, selected, x_q8, n_tokens);
            vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                 timestamps.pool, (p0 + 2u) * 2u);
        } else ok = 0;
        if (ok) ok = ds4_gpu_end_commands();
        if (!ok) { fprintf(stderr, "IQ4 complete: complete iteration %d failed\n", it); break; }
        complete_host[it] = now_ms() - t0;
        if (!iq4_timestamp_read_queries(&timestamps, 2u * p0,
                                        2u * (p0 + 2u), &complete[it]) ||
            !iq4_timestamp_read_queries(&timestamps, 2u * p0,
                                        2u * (p0 + 1u), &prep[it]) ||
            !iq4_timestamp_read_queries(&timestamps, 2u * (p0 + 1u),
                                        2u * (p0 + 2u), &body[it])) { fprintf(stderr, "IQ4 complete: timestamp read %d failed\n", it); ok = 0; break; }

        const double tb = now_ms();
        ok = ds4_gpu_begin_commands();
        cb = ds4_vk_target_cb();
        const uint32_t bp = 3u * (uint32_t)total + (uint32_t)it;
        if (ok && cb) {
            vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                 timestamps.pool, bp * 2u);
            ok = ds4_gpu_matmul_iq4_nl_q8_0_selected_tensor(
                out_body, model, weight_bytes, 0, expert_stride,
                n_experts, n_slots, in_dim, out_dim, selected, x_q8, n_tokens);
            vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                 timestamps.pool, bp * 2u + 1u);
        } else ok = 0;
        if (ok) ok = ds4_gpu_end_commands();
        if (!ok) { fprintf(stderr, "IQ4 complete: body iteration %d failed\n", it); break; }
        body_host[it] = now_ms() - tb;
        /* The separate body stream uses the same timestamp pair; keep its
         * host timing distinct but reuse the GPU result slot. */
        if (!iq4_timestamp_read(&timestamps, bp, &body[it])) { fprintf(stderr, "IQ4 complete: body timestamp %d failed\n", it); ok = 0; break; }
    }
    if (ok) {
        const sample_summary cs = summarize_samples(complete + N_WARMUP, N_ITER);
        const sample_summary ps = summarize_samples(prep + N_WARMUP, N_ITER);
        const sample_summary bs = summarize_samples(body + N_WARMUP, N_ITER);
        const sample_summary ch = summarize_samples(complete_host + N_WARMUP, N_ITER);
        const sample_summary bh = summarize_samples(body_host + N_WARMUP, N_ITER);
        printf("IQ4_COMPLETE_FIXTURE shape=%ux%u slots=%u tokens=%u "
               "data=%s weight_bytes=%llu "
               "timestamp_period_ns=%.3f\n", in_dim, out_dim, n_slots,
               n_tokens, external_weights ? "real_gguf_iq4_nl_expert_slice" :
               "synthetic_valid_iq4_nl_f32_activation",
               (unsigned long long)weight_bytes,
               (double)timestamps.period_ns);
        printf("IQ4_COMPLETE_GPU p50_ms=%.6f p95_ms=%.6f mean_ms=%.6f "
               "prep_p50_ms=%.6f prep_p95_ms=%.6f body_p50_ms=%.6f "
               "body_p95_ms=%.6f\n", cs.p50, cs.p95,
               cs.p50, ps.p50, ps.p95, bs.p50, bs.p95);
        printf("IQ4_COMPLETE_HOST p50_ms=%.6f p95_ms=%.6f "
               "BODY_HOST p50_ms=%.6f p95_ms=%.6f\n", ch.p50, ch.p95,
               bh.p50, bh.p95);
        const float *co = ds4_gpu_tensor_contents(out_complete);
        const float *bo = ds4_gpu_tensor_contents(out_body);
        double diff = 0.0; uint64_t nonfinite = 0;
        for (uint64_t i = 0; i < out_bytes / sizeof(float); i++) {
            if (!isfinite(co[i]) || !isfinite(bo[i])) nonfinite++;
            const double d = fabs((double)co[i] - (double)bo[i]);
            if (d > diff) diff = d;
        }
        printf("IQ4_COMPLETE_CHECK max_abs_body_vs_complete=%.9g "
               "nonfinite=%llu\n", diff, (unsigned long long)nonfinite);
    }
cleanup:
    iq4_timestamp_pool_destroy(&timestamps);
    ds4_gpu_tensor_free(out_body); ds4_gpu_tensor_free(out_complete);
    ds4_gpu_tensor_free(x_q8); ds4_gpu_tensor_free(x_f32);
    ds4_gpu_tensor_free(selected); free(model);
    return ok;
}

/* One architecture-level parity candidate: Wave64, four output rows, sixteen
 * K lanes per row, but the exact production Q8_0/IQ4_NL integer contract.
 * This is intentionally isolated from the selector and compared with the
 * promoted PACKED rows4 path in the same command ordering. */
static int bench_iq4_wave64_q8_candidate(void) {
    const uint32_t in_dim = 640u, out_dim = 2560u;
    const uint32_t n_experts = 10u, n_slots = 10u, n_tokens = 1u;
    const uint32_t blocks = in_dim / 32u;
    const uint64_t expert_stride = (uint64_t)out_dim * blocks * 18u;
    const uint64_t weight_bytes = (uint64_t)n_experts * expert_stride;
    const uint64_t selected_bytes = (uint64_t)n_slots * sizeof(uint32_t);
    const uint64_t q8_bytes = (uint64_t)n_slots * blocks * 34u;
    const uint64_t out_bytes = (uint64_t)n_slots * out_dim * sizeof(float);
    const int total = N_ITER + N_WARMUP;
    void *model = NULL;
    ds4_gpu_tensor *selected = NULL, *x_q8 = NULL;
    ds4_gpu_tensor *out_control = NULL, *out_candidate = NULL;
    iq4_timestamp_pool timestamps = {0};
    double ctrl_gpu[64] = {0}, cand_gpu[64] = {0};
    double ctrl_host[64] = {0}, cand_host[64] = {0};
    int ok = 1;
    fprintf(stderr, "IQ4 Wave64 Q8 candidate: enter\n");

    if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 || !model)
        return 0;
    for (uint64_t b = 0; b < (uint64_t)n_experts * out_dim * blocks; b++) {
        uint8_t *p = (uint8_t *)model + b * 18u;
        p[0] = 0x00u; p[1] = 0x3cu;
        for (uint32_t q = 0; q < 16u; q++)
            p[2u + q] = (uint8_t)((b * 13u + q * 29u + 7u) & 0xffu);
    }
    selected = ds4_gpu_tensor_alloc(selected_bytes);
    x_q8 = ds4_gpu_tensor_alloc(q8_bytes);
    out_control = ds4_gpu_tensor_alloc(out_bytes);
    out_candidate = ds4_gpu_tensor_alloc(out_bytes);
    if (!selected || !x_q8 || !out_control || !out_candidate) {
        fprintf(stderr, "IQ4 Wave64 Q8 candidate: allocation failed\n");
        ok = 0; goto cleanup;
    }
    if (!ds4_gpu_set_model_map(model, weight_bytes)) { ok = 0; goto cleanup; }
    uint32_t *sel = ds4_gpu_tensor_contents(selected);
    uint8_t *xp = ds4_gpu_tensor_contents(x_q8);
    for (uint32_t s = 0; s < n_slots; s++) {
        sel[s] = s;
        for (uint32_t block = 0; block < blocks; block++) {
            uint8_t *p = xp + ((uint64_t)s * blocks + block) * 34u;
            p[0] = 0x00u; p[1] = 0x3cu;
            for (uint32_t k = 0; k < 32u; k++)
                p[2u + k] = (uint8_t)(((s * 17u + block * 5u + k * 3u) % 31u) + 1u);
        }
    }
    memset(ds4_gpu_tensor_contents(out_control), 0, (size_t)out_bytes);
    memset(ds4_gpu_tensor_contents(out_candidate), 0, (size_t)out_bytes);
    ds4_vk_note_host_write();
    VkPipeline candidate = ds4_vk_pipeline_get_native_subgroup(
        vk_matvec_iq4_nl_q8_0_selected_wave64_rows4_spv,
        vk_matvec_iq4_nl_q8_0_selected_wave64_rows4_spv_len, NULL,
        "iq4_wave64_q8_rows4_candidate");
    if (!candidate) { fprintf(stderr, "IQ4 Wave64 Q8 candidate: pipeline failed\n"); ok = 0; goto cleanup; }
    for (int it = 0; it < 3; it++) {
        if (!ds4_gpu_begin_commands() ||
            !ds4_gpu_matmul_iq4_nl_q8_0_selected_tensor(
                out_control, model, weight_bytes, 0, expert_stride,
                n_experts, n_slots, in_dim, out_dim, selected, x_q8, n_tokens) ||
            !ds4_gpu_end_commands() || !ds4_gpu_begin_commands() ||
            !iq4_wave32_direct_dispatch(candidate, model, expert_stride,
                n_experts, n_slots, in_dim, out_dim, 4u, selected, x_q8,
                out_candidate, n_tokens) || !ds4_gpu_end_commands()) {
            fprintf(stderr, "IQ4 Wave64 Q8 candidate: warmup failed\n"); ok = 0; goto cleanup;
        }
    }
    if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(2 * total))) {
        fprintf(stderr, "IQ4 Wave64 Q8 candidate: timestamp pool failed\n"); ok = 0; goto cleanup;
    }
    for (int it = 0; it < total && ok; it++) {
        for (uint32_t v = 0; v < 2u; v++) {
            const double t0 = now_ms();
            if (!ds4_gpu_begin_commands()) { ok = 0; break; }
            VkCommandBuffer cb = ds4_vk_target_cb();
            const uint32_t pair = v * (uint32_t)total + (uint32_t)it;
            if (!cb) { ok = 0; break; }
            vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                 timestamps.pool, pair * 2u);
            int dispatched = v == 0u
                ? ds4_gpu_matmul_iq4_nl_q8_0_selected_tensor(
                    out_control, model, weight_bytes, 0, expert_stride,
                    n_experts, n_slots, in_dim, out_dim, selected, x_q8, n_tokens)
                : iq4_wave32_direct_dispatch(candidate, model, expert_stride,
                    n_experts, n_slots, in_dim, out_dim, 4u, selected, x_q8,
                    out_candidate, n_tokens);
            vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                 timestamps.pool, pair * 2u + 1u);
            if (!dispatched || !ds4_gpu_end_commands() ||
                !iq4_timestamp_read(&timestamps, pair,
                    v == 0u ? &ctrl_gpu[it] : &cand_gpu[it])) { ok = 0; break; }
            if (v == 0u) ctrl_host[it] = now_ms() - t0;
            else cand_host[it] = now_ms() - t0;
        }
    }
    if (ok) {
        const sample_summary cg = summarize_samples(ctrl_gpu + N_WARMUP, N_ITER);
        const sample_summary ng = summarize_samples(cand_gpu + N_WARMUP, N_ITER);
        const sample_summary ch = summarize_samples(ctrl_host + N_WARMUP, N_ITER);
        const sample_summary nh = summarize_samples(cand_host + N_WARMUP, N_ITER);
        const float *co = ds4_gpu_tensor_contents(out_control);
        const float *no = ds4_gpu_tensor_contents(out_candidate);
        double max_abs = 0.0, rms_sum = 0.0; uint64_t nonfinite = 0;
        const uint64_t elems = out_bytes / sizeof(float);
        for (uint64_t i = 0; i < elems; i++) {
            if (!isfinite(co[i]) || !isfinite(no[i])) nonfinite++;
            const double d = (double)co[i] - (double)no[i];
            if (fabs(d) > max_abs) max_abs = fabs(d);
            rms_sum += d * d;
        }
        printf("IQ4_WAVE64_Q8_CANDIDATE shape=%ux%u slots=%u tokens=%u "
               "architecture=Wave64_rows4_16lanes_output weight_bytes=%llu\n",
               in_dim, out_dim, n_slots, n_tokens,
               (unsigned long long)weight_bytes);
        printf("IQ4_WAVE64_Q8_CONTROL gpu_p50_ms=%.6f gpu_p95_ms=%.6f "
               "host_p50_ms=%.6f host_p95_ms=%.6f\n", cg.p50, cg.p95,
               ch.p50, ch.p95);
        printf("IQ4_WAVE64_Q8_CANDIDATE gpu_p50_ms=%.6f gpu_p95_ms=%.6f "
               "host_p50_ms=%.6f host_p95_ms=%.6f speedup=%.6f "
               "max_abs=%.9g rms=%.9g nonfinite=%llu\n", ng.p50, ng.p95,
               nh.p50, nh.p95, cg.p50 / ng.p50, max_abs,
               sqrt(rms_sum / (double)elems), (unsigned long long)nonfinite);
    }
cleanup:
    iq4_timestamp_pool_destroy(&timestamps);
    ds4_gpu_tensor_free(out_candidate); ds4_gpu_tensor_free(out_control);
    ds4_gpu_tensor_free(x_q8); ds4_gpu_tensor_free(selected); free(model);
    return ok;
}

/* Exact production-shape A/B for the final IQ4 architecture probe.  Unlike
 * the older representation probes, this compares the promoted PACKED shader
 * with Wave32 full-wave K-split rows4: clusters partition four K blocks, all
 * lanes carry four row accumulators, and the four row reductions are full
 * subgroup reductions. */
static int bench_iq4_ksplit(void) {
    static const int kvalues[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    const uint32_t in_dim = 640u;
    const uint32_t out_dim = 2560u;
    const uint32_t n_experts = 10u;
    const uint32_t n_slots = 10u;
    const uint32_t n_tokens = 1u;
    const uint32_t blocks = in_dim / 32u;
    const uint64_t expert_stride = (uint64_t)out_dim * blocks * 18u;
    const uint64_t weight_bytes = (uint64_t)n_experts * expert_stride;
    const uint64_t slot_tokens = (uint64_t)n_slots * n_tokens;
    const uint64_t selected_bytes = slot_tokens * sizeof(uint32_t);
    const uint64_t x_bytes = slot_tokens * blocks * 34u;
    const uint64_t out_count = slot_tokens * out_dim;
    const uint64_t out_bytes = out_count * sizeof(float);
    const int total = N_ITER + N_WARMUP;
    void *model = NULL;
    ds4_gpu_tensor *selected = NULL;
    ds4_gpu_tensor *x_q8 = NULL;
    ds4_gpu_tensor *out_base = NULL;
    ds4_gpu_tensor *out_ksplit = NULL;
    float *reference = NULL;
    iq4_timestamp_pool timestamps = {0};
    int ok = 1;

    if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 || !model) {
        fprintf(stderr, "IQ4 K-split bench: model allocation failed\n");
        return 0;
    }
    selected = ds4_gpu_tensor_alloc(selected_bytes);
    x_q8 = ds4_gpu_tensor_alloc(x_bytes);
    out_base = ds4_gpu_tensor_alloc(out_bytes);
    out_ksplit = ds4_gpu_tensor_alloc(out_bytes);
    reference = malloc((size_t)out_bytes);
    if (!selected || !x_q8 || !out_base || !out_ksplit || !reference) {
        fprintf(stderr, "IQ4 K-split bench: allocation failed\n");
        ok = 0;
        goto cleanup;
    }

    memset(model, 0, (size_t)weight_bytes);
    uint8_t *xbuf = ds4_gpu_tensor_contents(x_q8);
    for (uint32_t slot = 0u; slot < n_slots; slot++) {
        for (uint32_t block = 0u; block < blocks; block++) {
            uint8_t *xp = xbuf + ((uint64_t)slot * blocks + block) * 34u;
            xp[0] = 0x00u;
            xp[1] = 0x3cu; /* Q8_0 d=1 */
            int8_t *xq = (int8_t *)(xp + 2u);
            for (uint32_t value = 0u; value < 32u; value++)
                xq[value] = (int8_t)(((slot * 7u + block * 5u +
                                        value * 3u) % 31u) - 15);
        }
    }
    for (uint32_t expert = 0u; expert < n_experts; expert++) {
        for (uint32_t row = 0u; row < out_dim; row++) {
            for (uint32_t block = 0u; block < blocks; block++) {
                const uint64_t block_id =
                    ((uint64_t)expert * out_dim + row) * blocks + block;
                uint8_t *wp = (uint8_t *)model + block_id * 18u;
                wp[0] = 0x00u;
                wp[1] = 0x3cu; /* IQ4_NL d=1 */
                for (uint32_t qbyte = 0u; qbyte < 16u; qbyte++) {
                    const uint32_t lo = (expert * 3u + row * 5u +
                                         block * 7u + qbyte * 11u + 1u) & 15u;
                    const uint32_t hi = (expert * 13u + row * 17u +
                                         block * 19u + qbyte * 23u + 9u) & 15u;
                    wp[2u + qbyte] = (uint8_t)(lo | (hi << 4u));
                }
            }
        }
    }
    uint32_t *sel = ds4_gpu_tensor_contents(selected);
    for (uint32_t slot = 0u; slot < n_slots; slot++)
        sel[slot] = slot;

    const int8_t *xbytes = (const int8_t *)xbuf;
    for (uint32_t slot = 0u; slot < n_slots; slot++) {
        const uint32_t expert = sel[slot];
        for (uint32_t row = 0u; row < out_dim; row++) {
            int sum = 0;
            for (uint32_t block = 0u; block < blocks; block++) {
                const uint64_t block_id =
                    ((uint64_t)expert * out_dim + row) * blocks + block;
                const uint8_t *wp = (const uint8_t *)model + block_id * 18u;
                const int8_t *xq = xbytes +
                    ((uint64_t)slot * blocks + block) * 34u + 2u;
                int dot = 0;
                for (uint32_t value = 0u; value < 32u; value++) {
                    const uint32_t qbyte = wp[2u + (value & 15u)];
                    const uint32_t qindex =
                        (qbyte >> ((value >> 4u) * 4u)) & 15u;
                    dot += kvalues[qindex] * (int)xq[value];
                }
                sum += dot;
            }
            reference[(uint64_t)slot * out_dim + row] = (float)sum;
        }
    }

    if (!ds4_gpu_set_model_map(model, weight_bytes)) {
        fprintf(stderr, "IQ4 K-split bench: model registration failed\n");
        ok = 0;
        goto cleanup;
    }
    memset(ds4_gpu_tensor_contents(out_base), 0, (size_t)out_bytes);
    memset(ds4_gpu_tensor_contents(out_ksplit), 0, (size_t)out_bytes);
    ds4_vk_note_host_write();

    VkPipeline base = ds4_vk_pipeline_get_named(
        vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv,
        vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv_len, NULL,
        "IQ4_KSPLIT_BASELINE_PACKED_rows4");
    VkPipeline ksplit = ds4_vk_pipeline_get_named(
        vk_matvec_iq4_nl_q8_0_selected_ksplit_rows4_spv,
        vk_matvec_iq4_nl_q8_0_selected_ksplit_rows4_spv_len, NULL,
        "IQ4_KSPLIT_W32_ROWS4");
    if (!base || !ksplit) {
        fprintf(stderr, "IQ4 K-split bench: pipeline creation failed\n");
        ok = 0;
        goto cleanup;
    }
    if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(2 * total))) {
        fprintf(stderr, "IQ4 K-split bench: timestamp pool failed\n");
        ok = 0;
        goto cleanup;
    }

    double base_host[64] = {0}, ksplit_host[64] = {0};
    double base_gpu[64] = {0}, ksplit_gpu[64] = {0};
    for (int it = 0; it < total && ok; it++) {
        for (uint32_t variant = 0u; variant < 2u; variant++) {
            const double t0 = now_ms();
            const int began = ds4_gpu_begin_commands();
            VkCommandBuffer cb = ds4_vk_target_cb();
            const uint32_t pair = variant == 0u
                ? (uint32_t)it : (uint32_t)(total + it);
            int dispatched = 0;
            if (began && cb) {
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u);
                dispatched = iq4_wave32_direct_dispatch(
                    variant == 0u ? base : ksplit, model, expert_stride,
                    n_experts, n_slots, in_dim, out_dim, 4u,
                    selected, x_q8,
                    variant == 0u ? out_base : out_ksplit, n_tokens);
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u + 1u);
            }
            const int ended = began ? ds4_gpu_end_commands() : 0;
            double gpu_ms = 0.0;
            if (!began || !cb || !dispatched || !ended ||
                !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                fprintf(stderr,
                        "IQ4 K-split bench: dispatch failed variant=%s iter=%d\n",
                        variant == 0u ? "baseline" : "ksplit", it);
                ok = 0;
                break;
            }
            if (it >= N_WARMUP) {
                const uint32_t sample = (uint32_t)(it - N_WARMUP);
                if (variant == 0u) {
                    base_gpu[sample] = gpu_ms;
                    base_host[sample] = now_ms() - t0;
                } else {
                    ksplit_gpu[sample] = gpu_ms;
                    ksplit_host[sample] = now_ms() - t0;
                }
            }
        }
    }

    if (ok) {
        const float *bo = ds4_gpu_tensor_contents(out_base);
        const float *ko = ds4_gpu_tensor_contents(out_ksplit);
        double base_err = 0.0, ksplit_err = 0.0, max_diff = 0.0;
        int finite = 1;
        for (uint64_t i = 0u; i < out_count; i++) {
            if (!isfinite(bo[i]) || !isfinite(ko[i])) finite = 0;
            const double be = fabs((double)bo[i] - reference[i]);
            const double ke = fabs((double)ko[i] - reference[i]);
            const double de = fabs((double)bo[i] - (double)ko[i]);
            if (be > base_err) base_err = be;
            if (ke > ksplit_err) ksplit_err = ke;
            if (de > max_diff) max_diff = de;
        }
        const sample_summary bh = summarize_samples(base_host, N_ITER);
        const sample_summary kh = summarize_samples(ksplit_host, N_ITER);
        const sample_summary bg = summarize_samples(base_gpu, N_ITER);
        const sample_summary kg = summarize_samples(ksplit_gpu, N_ITER);
        printf("IQ4_KSPLIT_BENCH shape=%ux%u slots=%u tokens=%u blocks=%u "
               "local=32x1 rows_per_wg=4 grid=%ux%u weight_bytes=%llu "
               "timestamp_period_ns=%.3f\n",
               in_dim, out_dim, n_slots, n_tokens, blocks,
               (out_dim + 3u) / 4u, n_slots,
               (unsigned long long)weight_bytes,
               (double)timestamps.period_ns);
        printf("IQ4_KSPLIT_BASELINE p50_ms=%.6f p95_ms=%.6f min_ms=%.6f "
               "gpu_p50_ms=%.6f gpu_p95_ms=%.6f gpu_min_ms=%.6f "
               "max_abs=%.9g\n",
               bh.p50, bh.p95, bh.min, bg.p50, bg.p95, bg.min, base_err);
        printf("IQ4_KSPLIT_VARIANT p50_ms=%.6f p95_ms=%.6f min_ms=%.6f "
               "gpu_p50_ms=%.6f gpu_p95_ms=%.6f gpu_min_ms=%.6f "
               "max_abs=%.9g\n",
               kh.p50, kh.p95, kh.min, kg.p50, kg.p95, kg.min, ksplit_err);
        const int correct = finite && base_err == 0.0 && ksplit_err == 0.0 &&
                            max_diff == 0.0;
        printf("IQ4_KSPLIT_RESULT=%s correct=%s max_diff=%.9g "
               "gpu_p50_ratio=%.6f gpu_p95_ratio=%.6f\n",
               correct && kg.p50 < bg.p50 ? "WIN" : "LOSS",
               correct ? "yes" : "no", max_diff,
               kg.p50 / bg.p50, kg.p95 / bg.p95);
        ok = correct;
    }

cleanup:
    if (ok && getenv("DS4_QWEN_IQ4_DUMP_REGS"))
        ds4_vk_pipeline_dump_regs();
    iq4_timestamp_pool_destroy(&timestamps);
    ds4_gpu_tensor_free(out_ksplit);
    ds4_gpu_tensor_free(out_base);
    ds4_gpu_tensor_free(x_q8);
    ds4_gpu_tensor_free(selected);
    free(reference);
    free(model);
    return ok;
}

/* Required first gate for the Wave32/HipFire continuation.  This is a
 * deliberately focused same-session A/B: the promoted IQ4 control wrapper
 * and the identical embedded F32/Wave64 shader are dispatched over the same
 * synthetic model/selection fixture, with independent timestamp pairs.  The
 * F32 path is called directly here; the experimental ds4_gpu F32 wrapper is
 * intentionally not involved. */
static int bench_iq4_wave64_direct_gate(void) {
    const uint32_t in_dim = 640u;
    const uint32_t out_dim = 2560u;
    const uint32_t n_experts = 10u;
    const uint32_t n_slots = 10u;
    const uint32_t n_tokens = 1u;
    const uint32_t blocks = in_dim / 32u;
    const uint64_t expert_stride = (uint64_t)out_dim * blocks * 18u;
    const uint64_t weight_bytes = (uint64_t)n_experts * expert_stride;
    const uint64_t slot_tokens = (uint64_t)n_tokens * n_slots;
    const uint64_t selected_bytes = slot_tokens * sizeof(uint32_t);
    const uint64_t q8_bytes = slot_tokens * blocks * 34u;
    const uint64_t f32_bytes = slot_tokens * in_dim * sizeof(float);
    const uint64_t out_bytes = slot_tokens * out_dim * sizeof(float);
    const int total = N_ITER + N_WARMUP;
    const float expected = -66560.0f;

    void *model = NULL;
    if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 || !model) {
        fprintf(stderr, "IQ4 Wave64 gate: model allocation failed\n");
        return 0;
    }
    memset(model, 0x11, (size_t)weight_bytes);
    for (uint64_t b = 0;
         b < (uint64_t)n_experts * out_dim * blocks; b++) {
        uint8_t *p = (uint8_t *)model + b * 18u;
        p[0] = 0x00;
        p[1] = 0x3c; /* f16 d=1 */
    }
    if (!ds4_gpu_set_model_map(model, weight_bytes)) {
        fprintf(stderr, "IQ4 Wave64 gate: model registration failed\n");
        free(model);
        return 0;
    }

    ds4_gpu_tensor *selected = ds4_gpu_tensor_alloc(selected_bytes);
    ds4_gpu_tensor *x_q8 = ds4_gpu_tensor_alloc(q8_bytes);
    ds4_gpu_tensor *x_f32 = ds4_gpu_tensor_alloc(f32_bytes);
    ds4_gpu_tensor *out_ctrl = ds4_gpu_tensor_alloc(out_bytes);
    ds4_gpu_tensor *out_direct = ds4_gpu_tensor_alloc(out_bytes);
    if (!selected || !x_q8 || !x_f32 || !out_ctrl || !out_direct) {
        fprintf(stderr, "IQ4 Wave64 gate: tensor allocation failed\n");
        ds4_gpu_tensor_free(selected);
        ds4_gpu_tensor_free(x_q8);
        ds4_gpu_tensor_free(x_f32);
        ds4_gpu_tensor_free(out_ctrl);
        ds4_gpu_tensor_free(out_direct);
        free(model);
        return 0;
    }

    uint32_t *sel = ds4_gpu_tensor_contents(selected);
    for (uint32_t slot = 0; slot < n_slots; slot++) sel[slot] = slot;

    uint8_t *q8 = ds4_gpu_tensor_contents(x_q8);
    memset(q8, 0, (size_t)q8_bytes);
    for (uint32_t b = 0; b < blocks * n_slots; b++) {
        const uint16_t d = 0x3c00u; /* f16 d=1, not f32 1.0 bits */
        memcpy(q8 + (uint64_t)b * 34u, &d, sizeof(d));
        memset(q8 + (uint64_t)b * 34u + 2u, 1, 32u);
    }
    float *f32 = ds4_gpu_tensor_contents(x_f32);
    for (uint64_t i = 0; i < slot_tokens * in_dim; i++) f32[i] = 1.0f;
    memset(ds4_gpu_tensor_contents(out_ctrl), 0, (size_t)out_bytes);
    memset(ds4_gpu_tensor_contents(out_direct), 0, (size_t)out_bytes);

    /* Resolve the direct pipeline before timing.  This keeps shader-module /
     * pipeline compilation out of both the measured samples and the direct
     * numerical check, while retaining the exact pipeline used by the direct
     * call below. */
    if (!ds4_vk_pipeline_get_native_subgroup(
            vk_matvec_iq4_nl_f32_selected_rows4_spv,
            vk_matvec_iq4_nl_f32_selected_rows4_spv_len, NULL,
            "iq4_f32_wave64_direct")) {
        fprintf(stderr, "IQ4 Wave64 gate: direct pipeline creation failed\n");
        ds4_gpu_tensor_free(selected);
        ds4_gpu_tensor_free(x_q8);
        ds4_gpu_tensor_free(x_f32);
        ds4_gpu_tensor_free(out_ctrl);
        ds4_gpu_tensor_free(out_direct);
        free(model);
        return 0;
    }

    iq4_timestamp_pool timestamps;
    if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(2 * total))) {
        fprintf(stderr, "IQ4 Wave64 gate: timestamp pool creation failed\n");
        ds4_gpu_tensor_free(selected);
        ds4_gpu_tensor_free(x_q8);
        ds4_gpu_tensor_free(x_f32);
        ds4_gpu_tensor_free(out_ctrl);
        ds4_gpu_tensor_free(out_direct);
        free(model);
        return 0;
    }

    double ctrl_host[64], direct_host[64];
    double ctrl_gpu[64], direct_gpu[64];
    int ok = 1;
    for (int it = 0; it < total && ok; it++) {
        /* Control: the current promoted IQ4_NL Q8_0/int-dot/LDS path. */
        double t0 = now_ms();
        ok = ds4_gpu_begin_commands();
        VkCommandBuffer cb = ds4_vk_target_cb();
        if (ok && cb) {
            vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                 timestamps.pool, (uint32_t)(2 * it));
            ok = ds4_gpu_matmul_iq4_nl_q8_0_selected_tensor(
                out_ctrl, model, weight_bytes, 0, expert_stride, n_experts,
                n_slots, in_dim, out_dim, selected, x_q8, n_tokens);
            vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                 timestamps.pool, (uint32_t)(2 * it + 1));
        } else {
            ok = 0;
        }
        if (ok) ok = ds4_gpu_end_commands();
        if (ok) {
            ctrl_host[it] = now_ms() - t0;
            ok = iq4_timestamp_read(&timestamps, (uint32_t)it,
                                    &ctrl_gpu[it]);
        }

        /* Direct F32/Wave64: same shader as the quarantined wrapper, but no
         * ds4_gpu_matmul_iq4_nl_f32_selected_bases_tensor call. */
        t0 = now_ms();
        ok = ok && ds4_gpu_begin_commands();
        cb = ds4_vk_target_cb();
        if (ok && cb) {
            const uint32_t pair = (uint32_t)(total + it);
            vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                 timestamps.pool, pair * 2u);
            ok = iq4_f32_direct_dispatch(
                model, weight_bytes, expert_stride, n_experts, n_slots,
                in_dim, out_dim, selected, x_f32, out_direct, n_tokens);
            vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                 timestamps.pool, pair * 2u + 1u);
        } else {
            ok = 0;
        }
        if (ok) ok = ds4_gpu_end_commands();
        if (ok) {
            direct_host[it] = now_ms() - t0;
            ok = iq4_timestamp_read(&timestamps, (uint32_t)(total + it),
                                    &direct_gpu[it]);
        }
    }

    if (ok) {
        const float *ctrl = ds4_gpu_tensor_contents(out_ctrl);
        const float *direct = ds4_gpu_tensor_contents(out_direct);
        double ctrl_err = 0.0, direct_err = 0.0;
        for (uint64_t i = 0; i < slot_tokens * out_dim; i++) {
            const double ce = fabs((double)ctrl[i] - (double)expected);
            const double de = fabs((double)direct[i] - (double)expected);
            if (ce > ctrl_err) ctrl_err = ce;
            if (de > direct_err) direct_err = de;
        }
        const sample_summary ch = summarize_samples(ctrl_host, N_ITER);
        const sample_summary dh = summarize_samples(direct_host, N_ITER);
        const sample_summary cg = summarize_samples(ctrl_gpu, N_ITER);
        const sample_summary dg = summarize_samples(direct_gpu, N_ITER);
        const double logical_weight_gb = (double)weight_bytes / 1e9;
        printf("IQ4_WAVE64_DIRECT_GATE shape=%ux%u slots=%u tokens=%u "
               "local=64x4 grid=%ux%u weight_bytes=%llu "
               "timestamp_period_ns=%.3f\n",
               in_dim, out_dim, n_slots, n_tokens, (out_dim + 3u) / 4u,
               n_slots, (unsigned long long)weight_bytes,
               (double)timestamps.period_ns);
        printf("IQ4_CTRL p50_ms=%.6f p95_ms=%.6f min_ms=%.6f "
               "gpu_p50_ms=%.6f gpu_p95_ms=%.6f gpu_min_ms=%.6f "
               "effective_weight_GBps=%.3f max_abs=%.9g expected=%.9g\n",
               ch.p50, ch.p95, ch.min, cg.p50, cg.p95, cg.min,
               logical_weight_gb / (ch.p50 / 1000.0), ctrl_err,
               (double)expected);
        printf("F32_WAVE64_DIRECT p50_ms=%.6f p95_ms=%.6f min_ms=%.6f "
               "gpu_p50_ms=%.6f gpu_p95_ms=%.6f gpu_min_ms=%.6f "
               "effective_weight_GBps=%.3f max_abs=%.9g expected=%.9g\n",
               dh.p50, dh.p95, dh.min, dg.p50, dg.p95, dg.min,
               logical_weight_gb / (dh.p50 / 1000.0), direct_err,
               (double)expected);
        const int direct_correct = direct_err <= 0.5;
        const int direct_win = direct_correct && dh.p50 < ch.p50 * 0.90;
        printf("F32_WAVE64_DIRECT_RESULT=%s direct_correct=%s "
               "p50_ratio=%.6f\n",
               direct_win ? "WIN" : "LOSS", direct_correct ? "yes" : "no",
               dh.p50 / ch.p50);
    }

    iq4_timestamp_pool_destroy(&timestamps);
    ds4_gpu_tensor_free(selected);
    ds4_gpu_tensor_free(x_q8);
    ds4_gpu_tensor_free(x_f32);
    ds4_gpu_tensor_free(out_ctrl);
    ds4_gpu_tensor_free(out_direct);
    free(model);
    return ok;
}

typedef struct {
    const char *tag;
    VkPipeline pipeline;
    uint32_t local_x;
    uint32_t rows_per_wg;
    uint32_t local_y;
} iq4_wave32_candidate;

/* Bases-mode dispatch for the native rows4 shader: production passes
 * absolute per-expert device addresses (use_expert_bases=1), a branch the
 * stride-mode timing path never exercises. */
static int iq4_f32_bases_dispatch(
        VkPipeline pipeline, void *model, uint64_t expert_stride,
        uint32_t n_experts, uint32_t n_slots, uint32_t in_dim,
        uint32_t out_dim, ds4_gpu_tensor *bases, ds4_gpu_tensor *selected,
        ds4_gpu_tensor *x, ds4_gpu_tensor *out, uint32_t n_tokens) {
    if (!pipeline || !model || !bases || !selected || !x || !out) return 0;
    iq4_f32_direct_pc pc = {
        .w = ds4_vk_addr_of(model),
        .x = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
        .selected = ds4_vk_addr_of(ds4_gpu_tensor_contents(selected)),
        .dst = ds4_vk_addr_of(ds4_gpu_tensor_contents(out)),
        .expert_stride_blocks = expert_stride / 18u,
        .in_dim = in_dim,
        .out_dim = out_dim,
        .n_slots = n_slots,
        .n_tokens = n_tokens,
        .n_total_experts = n_experts,
        .expert_bases = ds4_vk_addr_of(ds4_gpu_tensor_contents(bases)),
        .use_expert_bases = 1u,
        .pad = 0,
    };
    if (!pc.w || !pc.x || !pc.selected || !pc.dst || !pc.expert_bases)
        return 0;
    return ds4_vk_dispatch(pipeline, &pc, sizeof(pc),
                           (out_dim + 3u) / 4u, n_slots * n_tokens, 1);
}

/* Same-session A/B for the new native-GGUF Wave32 probes.  This is deliberately
 * a direct test harness path: no production selector, wrapper, model layout,
 * expert ownership, or decode graph is changed. */
static int bench_iq4_wave32_variants(void) {
    const uint32_t in_dim = 640u;
    const uint32_t out_dim = 2560u;
    const uint32_t n_experts = 10u;
    const uint32_t n_slots = 10u;
    const uint32_t n_tokens = 1u;
    const uint32_t blocks = in_dim / 32u;
    const uint64_t expert_stride = (uint64_t)out_dim * blocks * 18u;
    const uint64_t weight_bytes = (uint64_t)n_experts * expert_stride;
    const uint64_t slot_tokens = (uint64_t)n_tokens * n_slots;
    const uint64_t selected_bytes = slot_tokens * sizeof(uint32_t);
    const uint64_t q8_bytes = slot_tokens * blocks * 34u;
    const uint64_t f32_bytes = slot_tokens * in_dim * sizeof(float);
    const uint64_t out_bytes = slot_tokens * out_dim * sizeof(float);
    const uint32_t n_candidates = 9u;
    const int total = N_ITER + N_WARMUP;
    const float expected = -66560.0f;

    void *model = NULL;
    ds4_gpu_tensor *selected = NULL;
    ds4_gpu_tensor *x_q8 = NULL;
    ds4_gpu_tensor *x_f32 = NULL;
    ds4_gpu_tensor *x_rt = NULL;
    ds4_gpu_tensor *outs[9] = {0};
    iq4_timestamp_pool timestamps = {0};
    int ok = 1;
    int validation_ok = 1;

    if (posix_memalign(&model, 4096u, (size_t)weight_bytes) != 0 || !model) {
        fprintf(stderr, "IQ4 Wave32 bench: model allocation failed\n");
        return 0;
    }
    memset(model, 0x11, (size_t)weight_bytes);
    for (uint64_t b = 0;
         b < (uint64_t)n_experts * out_dim * blocks; b++) {
        uint8_t *p = (uint8_t *)model + b * 18u;
        p[0] = 0x00;
        p[1] = 0x3c; /* f16 d=1 */
    }
    if (!ds4_gpu_set_model_map(model, weight_bytes)) {
        fprintf(stderr, "IQ4 Wave32 bench: model registration failed\n");
        free(model);
        return 0;
    }

    selected = ds4_gpu_tensor_alloc(selected_bytes);
    x_q8 = ds4_gpu_tensor_alloc(q8_bytes);
    x_f32 = ds4_gpu_tensor_alloc(f32_bytes);
    x_rt = ds4_gpu_tensor_alloc(f32_bytes);
    for (uint32_t c = 0; c < n_candidates; c++)
        outs[c] = ds4_gpu_tensor_alloc(out_bytes);
    if (!selected || !x_q8 || !x_f32 || !x_rt || !outs[0] || !outs[1] ||
        !outs[2] || !outs[3] || !outs[4] || !outs[5] || !outs[6] ||
        !outs[7] || !outs[8]) {
        fprintf(stderr, "IQ4 Wave32 bench: tensor allocation failed\n");
        ok = 0;
        goto cleanup;
    }

    uint32_t *sel = ds4_gpu_tensor_contents(selected);
    for (uint32_t slot = 0; slot < n_slots; slot++) sel[slot] = slot;
    uint8_t *q8 = ds4_gpu_tensor_contents(x_q8);
    memset(q8, 0, (size_t)q8_bytes);
    for (uint32_t b = 0; b < blocks * n_slots; b++) {
        const uint16_t d = 0x3c00u;
        memcpy(q8 + (uint64_t)b * 34u, &d, sizeof(d));
        memset(q8 + (uint64_t)b * 34u + 2u, 1, 32u);
    }
    float *f32 = ds4_gpu_tensor_contents(x_f32);
    for (uint64_t i = 0; i < slot_tokens * in_dim; i++) f32[i] = 1.0f;
    for (uint32_t c = 0; c < n_candidates; c++)
        memset(ds4_gpu_tensor_contents(outs[c]), 0, (size_t)out_bytes);

    iq4_wave32_candidate candidates[9] = {
        {"CTRL", VK_NULL_HANDLE, 32u, 4u, 1u},
        {"W32_K1", VK_NULL_HANDLE, 32u, 1u, 1u},
        {"W32_K2", VK_NULL_HANDLE, 32u, 1u, 1u},
        {"W32_K4", VK_NULL_HANDLE, 32u, 1u, 1u},
        {"W32_K4_R2", VK_NULL_HANDLE, 32u, 2u, 2u},
        {"W64_DIRECT", VK_NULL_HANDLE, 64u, 4u, 4u},
        {"NATIVE_R4", VK_NULL_HANDLE, 64u, 4u, 1u},
        {"NATIVE_R4_Q8", VK_NULL_HANDLE, 64u, 4u, 1u},
        {"NATIVE_BITEXACT", VK_NULL_HANDLE, 64u, 4u, 1u},
    };
    candidates[1].pipeline = ds4_vk_pipeline_get_named(
        vk_matvec_iq4_nl_f32_wave32_k1_spv,
        vk_matvec_iq4_nl_f32_wave32_k1_spv_len, NULL,
        "iq4_f32_wave32_k1");
    candidates[2].pipeline = ds4_vk_pipeline_get_named(
        vk_matvec_iq4_nl_f32_wave32_k2_spv,
        vk_matvec_iq4_nl_f32_wave32_k2_spv_len, NULL,
        "iq4_f32_wave32_k2");
    candidates[3].pipeline = ds4_vk_pipeline_get_named(
        vk_matvec_iq4_nl_f32_wave32_k4_spv,
        vk_matvec_iq4_nl_f32_wave32_k4_spv_len, NULL,
        "iq4_f32_wave32_k4");
    candidates[4].pipeline = ds4_vk_pipeline_get_named(
        vk_matvec_iq4_nl_f32_wave32_k4_r2_spv,
        vk_matvec_iq4_nl_f32_wave32_k4_r2_spv_len, NULL,
        "iq4_f32_wave32_k4_r2");
    candidates[5].pipeline = ds4_vk_pipeline_get_native_subgroup(
        vk_matvec_iq4_nl_f32_selected_rows4_spv,
        vk_matvec_iq4_nl_f32_selected_rows4_spv_len, NULL,
        "iq4_f32_wave64_direct");
    candidates[6].pipeline = ds4_vk_pipeline_get_native_subgroup(
        vk_matvec_iq4_nl_f32_selected_native_rows4_spv,
        vk_matvec_iq4_nl_f32_selected_native_rows4_spv_len, NULL,
        "iq4_f32_native_rows4");
    candidates[7].pipeline = ds4_vk_pipeline_get_native_subgroup(
        vk_matvec_iq4_nl_f32_selected_native_rows4_q8_spv,
        vk_matvec_iq4_nl_f32_selected_native_rows4_q8_spv_len, NULL,
        "iq4_native_rows4_q8");
    candidates[8].pipeline = ds4_vk_pipeline_get_native_subgroup(
        vk_matvec_iq4_nl_q8_0_selected_native_bitexact_spv,
        vk_matvec_iq4_nl_q8_0_selected_native_bitexact_spv_len, NULL,
        "iq4_native_bitexact");
    for (uint32_t c = 1; c < n_candidates; c++) {
        if (!candidates[c].pipeline) {
            fprintf(stderr, "IQ4 Wave32 bench: pipeline %s failed\n",
                    candidates[c].tag);
            ok = 0;
            goto cleanup;
        }
    }

    if (!iq4_timestamp_pool_init(&timestamps,
                                 (uint32_t)(n_candidates * total))) {
        fprintf(stderr, "IQ4 Wave32 bench: timestamp pool creation failed\n");
        ok = 0;
        goto cleanup;
    }

    double host[9][64] = {{0}};
    double gpu[9][64] = {{0}};
    for (int it = 0; it < total && ok; it++) {
        for (uint32_t c = 0; c < n_candidates; c++) {
            const double t0 = now_ms();
            const int began = ds4_gpu_begin_commands();
            VkCommandBuffer cb = ds4_vk_target_cb();
            int dispatched = 0;
            const uint32_t pair = c * (uint32_t)total + (uint32_t)it;
            if (began && cb) {
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u);
                if (c == 0u) {
                    dispatched = ds4_gpu_matmul_iq4_nl_q8_0_selected_tensor(
                        outs[c], model, weight_bytes, 0, expert_stride,
                        n_experts, n_slots, in_dim, out_dim, selected,
                        x_q8, n_tokens);
                } else if (c == 5u) {
                    dispatched = iq4_f32_direct_dispatch(
                        model, weight_bytes, expert_stride, n_experts, n_slots,
                        in_dim, out_dim, selected, x_f32, outs[c], n_tokens);
                } else if (c >= 7u) {
                    dispatched = iq4_wave32_direct_dispatch(
                        candidates[c].pipeline, model, expert_stride,
                        n_experts, n_slots, in_dim, out_dim,
                        candidates[c].rows_per_wg, selected, x_q8, outs[c],
                        n_tokens);
                } else {
                    dispatched = iq4_wave32_direct_dispatch(
                        candidates[c].pipeline, model, expert_stride,
                        n_experts, n_slots, in_dim, out_dim,
                        candidates[c].rows_per_wg, selected, x_f32, outs[c],
                        n_tokens);
                }
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u + 1u);
            }
            const int ended = began ? ds4_gpu_end_commands() : 0;
            double ts_ms = 0.0;
            const int ts_ok = ended &&
                iq4_timestamp_read(&timestamps, pair, &ts_ms);
            if (!began || !cb || !dispatched || !ended || !ts_ok) {
                fprintf(stderr, "IQ4 Wave32 bench: dispatch failed at %s/%d "
                        "(began=%d cb=%p dispatched=%d ended=%d ts=%d)\n",
                        candidates[c].tag, it, began, (void *)cb, dispatched,
                        ended, ts_ok);
                ok = 0;
                break;
            }
            gpu[c][it] = ts_ms;
            host[c][it] = now_ms() - t0;
        }
    }

    if (ok) {
        printf("IQ4_WAVE32_BENCH shape=%ux%u slots=%u tokens=%u "
               "weight_bytes=%llu timestamp_period_ns=%.3f\n",
               in_dim, out_dim, n_slots, n_tokens,
               (unsigned long long)weight_bytes,
               (double)timestamps.period_ns);
        for (uint32_t c = 0; c < n_candidates; c++) {
            const sample_summary hs = summarize_samples(host[c], N_ITER);
            const sample_summary gs = summarize_samples(gpu[c], N_ITER);
            const float *got = ds4_gpu_tensor_contents(outs[c]);
            double max_abs = 0.0, max_rel = 0.0, sum_sq = 0.0;
            double dot = 0.0, got_norm = 0.0;
            const uint64_t count = slot_tokens * out_dim;
            for (uint64_t i = 0; i < count; i++) {
                const double v = (double)got[i];
                const double e = v - (double)expected;
                const double ae = fabs(e);
                if (ae > max_abs) max_abs = ae;
                const double rel = ae / fmax(fabs((double)expected), 1.0);
                if (rel > max_rel) max_rel = rel;
                sum_sq += e * e;
                dot += v * (double)expected;
                got_norm += v * v;
            }
            const double rms = sqrt(sum_sq / (double)count);
            const double ref_norm = sqrt((double)count *
                                         (double)expected * (double)expected);
            const double cosine = ref_norm > 0.0 && got_norm > 0.0
                ? dot / (sqrt(got_norm) * ref_norm) : 0.0;
            const uint32_t gx = (out_dim + candidates[c].rows_per_wg - 1u) /
                                candidates[c].rows_per_wg;
            const double host_gbps = (double)weight_bytes /
                                     (hs.p50 / 1000.0) / 1e9;
            const double gpu_gbps = (double)weight_bytes /
                                    (gs.p50 / 1000.0) / 1e9;
            printf("IQ4_WAVE32 tag=%s local=%ux%u rows_per_wg=%u "
                   "grid=%ux%u p50_ms=%.6f p95_ms=%.6f min_ms=%.6f "
                   "gpu_p50_ms=%.6f gpu_p95_ms=%.6f gpu_min_ms=%.6f "
                   "host_weight_GBps=%.3f gpu_weight_GBps=%.3f "
                   "max_abs=%.9g max_rel=%.9g rms=%.9g cosine=%.9g\n",
                   candidates[c].tag, candidates[c].local_x,
                   candidates[c].local_y,
                   candidates[c].rows_per_wg, gx, n_slots,
                   hs.p50, hs.p95, hs.min, gs.p50, gs.p95, gs.min,
                   host_gbps, gpu_gbps, max_abs, max_rel, rms, cosine);
        }
    }

    /* A uniform fixture can hide a lane/block mapping error.  After timing,
     * replace only the test data with a deterministic non-uniform IQ4 payload
     * and F32 activation, then compare every direct candidate with a CPU F32
     * reference.  This is validation-only and is not included in timings. */
    if (ok) {
        static const int qvalues[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10,
               1,   13,  25,  38,  53,  69,  89, 113,
        };
        uint32_t rng = 0x9e3779b9u;
        for (uint64_t b = 0;
             b < (uint64_t)n_experts * out_dim * blocks; b++) {
            uint8_t *p = (uint8_t *)model + b * 18u;
            p[0] = 0x00;
            p[1] = 0x3c; /* keep d=1 so the CPU oracle is unambiguous */
            for (uint32_t j = 0; j < 16u; j++) {
                rng = rng * 1664525u + 1013904223u;
                p[2u + j] = (uint8_t)(rng >> 24u);
            }
        }
        for (uint64_t i = 0; i < slot_tokens * in_dim; i++) {
            rng = rng * 1664525u + 1013904223u;
            f32[i] = ((float)((rng >> 16u) % 2001u) - 1000.0f) / 1000.0f;
        }
        /* The Vulkan backend copies a writable harness model into its
         * persistent anonymous arena at registration time.  Refresh the
         * corresponding arena bytes after mutating the source model; a
         * generic host-write note alone only covers tensor memory and would
         * leave the shader reading the original uniform fixture. */
        ds4_gpu_model_range_replaced(model, 0, weight_bytes);
        ds4_vk_note_host_write();
        const uint8_t *arena_model =
            (const uint8_t *)ds4_vk_model_translate(model);
        const int model_refresh_ok = arena_model && arena_model != model &&
                                     memcmp(arena_model, model,
                                            (size_t)weight_bytes) == 0;
        printf("IQ4_WAVE32_VALIDATE_FIXTURE model_refresh=%s "
               "source_q0=%02x arena_q0=%02x x0=%.7g x1=%.7g\n",
               model_refresh_ok ? "yes" : "no", ((const uint8_t *)model)[2],
               arena_model ? arena_model[2] : 0u, (double)f32[0],
               (double)f32[1]);
        if (!model_refresh_ok) validation_ok = 0;

        float *reference = malloc((size_t)out_bytes);
        if (!reference) {
            fprintf(stderr, "IQ4 Wave32 validation: reference allocation failed\n");
            validation_ok = 0;
        } else {
            for (uint32_t slot = 0; slot < n_slots; slot++) {
                const uint32_t expert = sel[slot];
                for (uint32_t row = 0; row < out_dim; row++) {
                    float sum = 0.0f;
                    for (uint32_t block = 0; block < blocks; block++) {
                        const uint8_t *p = (const uint8_t *)model +
                            ((uint64_t)expert * (uint64_t)out_dim * blocks +
                             (uint64_t)row * blocks + block) * 18u;
                        for (uint32_t k = 0; k < 32u; k++) {
                            /* GGUF IQ4_NL: value v (v < 16) is the low nibble
                             * of qs[v]; value v+16 is the high nibble of
                             * qs[v].  (Not the interleaved 2j/2j+1 layout.) */
                            const uint8_t packed = p[2u + (k & 15u)];
                            const uint32_t qi = (k & 16u) != 0u
                                ? packed >> 4u : packed & 15u;
                            sum += (float)qvalues[qi] *
                                   f32[(uint64_t)slot * in_dim +
                                       block * 32u + k];
                        }
                    }
                    reference[(uint64_t)slot * out_dim + row] = sum;
                }
            }

            /* Contract delta on the same randomized fixture: quantize the F32
             * activation to the production Q8_0 layout, run the promoted
             * Q8_0/int-dot control, and compare both paths with the F32 CPU
             * oracle.  This separates the tolerance deviation (Q8_0 error)
             * from a kernel mapping bug. */
            if (ok) {
                int contract_ok = 0;
                if (ds4_gpu_begin_commands()) {
                    contract_ok = ds4_gpu_qwen_quantize_q8_0_tensor(
                        x_q8, x_f32, in_dim, n_slots) != 0;
                    if (contract_ok)
                        contract_ok = ds4_gpu_matmul_iq4_nl_q8_0_selected_tensor(
                            outs[0], model, weight_bytes, 0, expert_stride,
                            n_experts, n_slots, in_dim, out_dim, selected,
                            x_q8, n_tokens) != 0;
                    if (contract_ok)
                        contract_ok = iq4_wave32_direct_dispatch(
                            candidates[6].pipeline, model, expert_stride,
                            n_experts, n_slots, in_dim, out_dim,
                            candidates[6].rows_per_wg, selected, x_f32,
                            outs[6], n_tokens) != 0;
                    if (contract_ok)
                        contract_ok = ds4_gpu_qwen_q8_reconstruct_tensor(
                            x_rt, x_f32, (uint32_t)(slot_tokens * in_dim)) != 0;
                    if (contract_ok)
                        contract_ok = iq4_wave32_direct_dispatch(
                            candidates[6].pipeline, model, expert_stride,
                            n_experts, n_slots, in_dim, out_dim,
                            candidates[6].rows_per_wg, selected, x_rt,
                            outs[5], n_tokens) != 0;
                    if (!ds4_gpu_end_commands()) contract_ok = 0;
                }
                if (!contract_ok) {
                    fprintf(stderr, "IQ4 Wave32 contract: control dispatch "
                            "failed\n");
                    validation_ok = 0;
                } else {
                    const float *ctrl = ds4_gpu_tensor_contents(outs[0]);
                    const float *f32o = ds4_gpu_tensor_contents(outs[6]);
                    const float *rto = ds4_gpu_tensor_contents(outs[5]);
                    const uint64_t count = slot_tokens * out_dim;
                    double q8_abs = 0.0, q8_sq = 0.0;
                    double f32_abs = 0.0, f32_sq = 0.0;
                    double d_abs = 0.0, d_sq = 0.0, ref_sq = 0.0;
                    for (uint64_t i = 0; i < count; i++) {
                        const double r = (double)reference[i];
                        const double q = (double)ctrl[i];
                        const double g = (double)f32o[i];
                        const double dq = fabs(q - r);
                        const double dg = fabs(g - r);
                        const double dd = fabs(g - q);
                        if (dq > q8_abs) q8_abs = dq;
                        if (dg > f32_abs) f32_abs = dg;
                        if (dd > d_abs) d_abs = dd;
                        q8_sq += (q - r) * (q - r);
                        f32_sq += (g - r) * (g - r);
                        d_sq += (g - q) * (g - q);
                        ref_sq += r * r;
                    }
                    const double ref_rms = sqrt(ref_sq / (double)count);
                    printf("IQ4_WAVE32_CONTRACT q8_max_abs=%.9g q8_rms=%.9g "
                           "f32_max_abs=%.9g f32_rms=%.9g "
                           "delta_max_abs=%.9g delta_rms=%.9g "
                           "ref_rms=%.9g q8_rel=%.6g f32_rel=%.6g "
                           "delta_rel=%.6g\n",
                           q8_abs, sqrt(q8_sq / (double)count),
                           f32_abs, sqrt(f32_sq / (double)count),
                           d_abs, sqrt(d_sq / (double)count), ref_rms,
                           ref_rms > 0.0 ? sqrt(q8_sq / (double)count) / ref_rms : 0.0,
                           ref_rms > 0.0 ? sqrt(f32_sq / (double)count) / ref_rms : 0.0,
                           ref_rms > 0.0 ? sqrt(d_sq / (double)count) / ref_rms : 0.0);
                    /* Q8_0 round-trip + F32-native: same quantized activation
                     * values as the production int-dot path, so the delta
                     * against the control isolates the FMA association. */
                    double rt_abs = 0.0, rt_sq = 0.0, rt_vs_ctrl_sq = 0.0;
                    for (uint64_t i = 0; i < count; i++) {
                        const double r = (double)reference[i];
                        const double q = (double)ctrl[i];
                        const double t = (double)rto[i];
                        const double dt = fabs(t - r);
                        if (dt > rt_abs) rt_abs = dt;
                        rt_sq += (t - r) * (t - r);
                        rt_vs_ctrl_sq += (t - q) * (t - q);
                    }
                    printf("IQ4_WAVE32_CONTRACT_RT rt_max_abs=%.9g rt_rms=%.9g "
                           "rt_rel=%.6g rt_vs_ctrl_rel=%.6g\n",
                           rt_abs, sqrt(rt_sq / (double)count),
                           ref_rms > 0.0 ? sqrt(rt_sq / (double)count) / ref_rms : 0.0,
                           ref_rms > 0.0 ? sqrt(rt_vs_ctrl_sq / (double)count) / ref_rms : 0.0);
                }
            }

            for (uint32_t c = 1; c < n_candidates; c++) {
                memset(ds4_gpu_tensor_contents(outs[c]), 0,
                       (size_t)out_bytes);
                int dispatched = 0;
                if (ds4_gpu_begin_commands()) {
                    if (c == 5u) {
                        dispatched = iq4_f32_direct_dispatch(
                            model, weight_bytes, expert_stride, n_experts,
                            n_slots, in_dim, out_dim, selected, x_f32,
                            outs[c], n_tokens);
                    } else if (c >= 7u) {
                        dispatched = iq4_wave32_direct_dispatch(
                            candidates[c].pipeline, model, expert_stride,
                            n_experts, n_slots, in_dim, out_dim,
                            candidates[c].rows_per_wg, selected, x_q8,
                            outs[c], n_tokens);
                    } else {
                        dispatched = iq4_wave32_direct_dispatch(
                            candidates[c].pipeline, model, expert_stride,
                            n_experts, n_slots, in_dim, out_dim,
                            candidates[c].rows_per_wg, selected, x_f32,
                            outs[c], n_tokens);
                    }
                    if (!ds4_gpu_end_commands()) dispatched = 0;
                }
                if (!dispatched) {
                    fprintf(stderr,
                            "IQ4 Wave32 validation: dispatch failed for %s\n",
                            candidates[c].tag);
                    validation_ok = 0;
                    continue;
                }
                const float *got = ds4_gpu_tensor_contents(outs[c]);
                const uint64_t count = slot_tokens * out_dim;
                const float first_ref = reference[0];
                const float first_got = got[0];
                double max_abs = 0.0, max_rel = 0.0, sum_sq = 0.0;
                double dot = 0.0, ref_norm_sq = 0.0, got_norm_sq = 0.0;
                for (uint64_t i = 0; i < count; i++) {
                    const double r = (double)reference[i];
                    const double g = (double)got[i];
                    const double ae = fabs(g - r);
                    if (ae > max_abs) max_abs = ae;
                    const double rel = ae / fmax(fabs(r), 1.0);
                    if (rel > max_rel) max_rel = rel;
                    sum_sq += (g - r) * (g - r);
                    dot += g * r;
                    ref_norm_sq += r * r;
                    got_norm_sq += g * g;
                }
                const double rms = sqrt(sum_sq / (double)count);
                const double cosine = ref_norm_sq > 0.0 && got_norm_sq > 0.0
                    ? dot / sqrt(ref_norm_sq * got_norm_sq) : 0.0;
                /* F32 dequant/reduction order is intentionally not bitwise
                 * identical to the scalar CPU oracle.  Keep this isolated
                 * microbench gate tight enough to catch mapping/format bugs
                 * while allowing the documented accumulation-order error. */
                const int pass = max_abs <= 0.02 && max_rel <= 1e-3;
                if (!pass) validation_ok = 0;
                printf("IQ4_WAVE32_VALIDATE tag=%s max_abs=%.9g "
                       "max_rel=%.9g rms=%.9g cosine=%.9g "
                       "first_ref=%.9g first_got=%.9g pass=%s\n",
                       candidates[c].tag, max_abs, max_rel, rms, cosine,
                       (double)first_ref, (double)first_got,
                       pass ? "yes" : "no");
            }
            /* Bit-exact contract check: the native int-dot kernel must match
             * the production control exactly on the same randomized fixture. */
            if (ok) {
                const float *ctrl = ds4_gpu_tensor_contents(outs[0]);
                const float *bx = ds4_gpu_tensor_contents(outs[8]);
                const uint64_t count = slot_tokens * out_dim;
                double bmax = 0.0;
                uint64_t bdiff = 0;
                for (uint64_t i = 0; i < count; i++) {
                    const float d = fabsf(ctrl[i] - bx[i]);
                    if (d > (float)bmax) bmax = d;
                    if (ctrl[i] != bx[i]) bdiff++;
                }
                printf("IQ4_WAVE32_BITEXACT max_abs=%.9g diff_values=%llu "
                       "count=%llu pass=%s\n",
                       bmax, (unsigned long long)bdiff,
                       (unsigned long long)count,
                       bdiff == 0 ? "yes" : "no");
                if (bdiff != 0) validation_ok = 0;
            }
            free(reference);
        }

        /* Production uses the absolute-per-expert-bases branch.  Re-run the
         * native candidate with a bases table whose entries point at the same
         * expert rows and compare against the same oracle. */
        if (ok) {
            ds4_gpu_tensor *bases = ds4_gpu_tensor_alloc(
                (uint64_t)n_experts * sizeof(uint64_t));
            if (!bases) {
                validation_ok = 0;
            } else {
                uint64_t *bh = (uint64_t *)ds4_gpu_tensor_contents(bases);
                for (uint32_t e = 0; e < n_experts; e++)
                    bh[e] = ds4_vk_addr_of((const uint8_t *)model +
                                           (uint64_t)e * expert_stride);
                ds4_vk_note_host_write();
                memset(ds4_gpu_tensor_contents(outs[6]), 0,
                       (size_t)out_bytes);
                int dispatched = 0;
                if (ds4_gpu_begin_commands()) {
                    dispatched = iq4_f32_bases_dispatch(
                        candidates[6].pipeline, model, expert_stride,
                        n_experts, n_slots, in_dim, out_dim, bases, selected,
                        x_f32, outs[6], n_tokens);
                    if (!ds4_gpu_end_commands()) dispatched = 0;
                }
                if (!dispatched) {
                    fprintf(stderr, "IQ4 Wave32 validation: bases dispatch "
                            "failed\n");
                    validation_ok = 0;
                } else {
                    const float *got = ds4_gpu_tensor_contents(outs[6]);
                    const uint64_t count = slot_tokens * out_dim;
                    double max_abs = 0.0, max_rel = 0.0, sum_sq = 0.0;
                    double dot = 0.0, ref_norm_sq = 0.0, got_norm_sq = 0.0;
                    for (uint64_t i = 0; i < count; i++) {
                        const double r = (double)reference[i];
                        const double g = (double)got[i];
                        const double ae = fabs(g - r);
                        if (ae > max_abs) max_abs = ae;
                        const double rel = ae / fmax(fabs(r), 1.0);
                        if (rel > max_rel) max_rel = rel;
                        sum_sq += (g - r) * (g - r);
                        dot += g * r;
                        ref_norm_sq += r * r;
                        got_norm_sq += g * g;
                    }
                    const double rms = sqrt(sum_sq / (double)count);
                    const double cosine =
                        ref_norm_sq > 0.0 && got_norm_sq > 0.0
                            ? dot / sqrt(ref_norm_sq * got_norm_sq) : 0.0;
                    const int pass = max_abs <= 0.02 && max_rel <= 1e-3;
                    if (!pass) validation_ok = 0;
                    printf("IQ4_WAVE32_VALIDATE_BASES tag=NATIVE_R4 "
                           "max_abs=%.9g max_rel=%.9g rms=%.9g "
                           "cosine=%.9g pass=%s\n",
                           max_abs, max_rel, rms, cosine,
                           pass ? "yes" : "no");
                }
                ds4_gpu_tensor_free(bases);
            }
        }
    }

cleanup:
    if (ok && getenv("DS4_QWEN_IQ4_DUMP_REGS"))
        ds4_vk_pipeline_dump_regs();
    iq4_timestamp_pool_destroy(&timestamps);
    for (uint32_t c = 0; c < n_candidates; c++)
        ds4_gpu_tensor_free(outs[c]);
    ds4_gpu_tensor_free(selected);
    ds4_gpu_tensor_free(x_q8);
    ds4_gpu_tensor_free(x_rt);
    ds4_gpu_tensor_free(x_f32);
    free(model);
    return ok && validation_ok;
}

/* QSA architecture probes.  This is a direct public-wrapper benchmark, not a
 * synthetic shader-only fixture: the cache is [n_kv][2][256] packed BF16,
 * the query is [24][256] F32, and both variants use the same selected cells.
 * The experiment is selected by the BENCH_ONLY environment variable: GQA2
 * changes the workgroup mapping, PIPE2 changes selected-slot scheduling, and
 * ONLINE changes only the two-pass score-cache algorithm. */
static uint16_t qsa_gqa2_f32_to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

static float qsa_gqa2_bf16_to_f32(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

static float qsa_gqa2_pattern(uint64_t index, float phase) {
    return 0.19f * sinf((float)index * 0.011f + phase) +
           0.037f * cosf((float)index * 0.0037f - phase);
}

static void qsa_gqa2_reference(const float *q, const uint16_t *key,
                               const uint16_t *value, const uint32_t *selected,
                               uint32_t n_selected, float *out) {
    const uint32_t n_head = 24u;
    const uint32_t n_head_kv = 2u;
    const uint32_t head_dim = 256u;
    const uint32_t kv_group = n_head / n_head_kv;
    const float scale = 1.0f / sqrtf((float)head_dim);
    float *scores = malloc((size_t)n_selected * sizeof(*scores));
    if (!scores) return;
    for (uint32_t head = 0u; head < n_head; head++) {
        const uint32_t kv_head = head / kv_group;
        const float *query = q + (uint64_t)head * head_dim;
        float max_score = -INFINITY;
        for (uint32_t slot = 0u; slot < n_selected; slot++) {
            const uint32_t cell = selected[slot];
            const uint16_t *key_row = key +
                ((uint64_t)cell * n_head_kv + kv_head) * head_dim;
            float dot = 0.0f;
            for (uint32_t d = 0u; d < head_dim; d++)
                dot += query[d] * qsa_gqa2_bf16_to_f32(key_row[d]);
            scores[slot] = dot * scale;
            if (scores[slot] > max_score) max_score = scores[slot];
        }
        float total = 0.0f;
        for (uint32_t slot = 0u; slot < n_selected; slot++) {
            scores[slot] = expf(scores[slot] - max_score);
            total += scores[slot];
        }
        for (uint32_t d = 0u; d < head_dim; d++) {
            float weighted = 0.0f;
            for (uint32_t slot = 0u; slot < n_selected; slot++) {
                const uint32_t cell = selected[slot];
                const uint16_t *value_row = value +
                    ((uint64_t)cell * n_head_kv + kv_head) * head_dim;
                weighted += scores[slot] *
                    qsa_gqa2_bf16_to_f32(value_row[d]);
            }
            out[(uint64_t)head * head_dim + d] = weighted / total;
        }
    }
    free(scores);
}

/* Correctness-only stress cases for the online-softmax rewrite.  The query is
 * filled with one, so a uniform key row produces a known finite score while
 * still exercising the production BF16 K/V path.  The large score ranges are
 * intentional: a late maximum must rescale the already accumulated output,
 * and monotone/equal cases exercise the other online state transitions. */
typedef enum {
    QSA_ONLINE_EQUAL = 0,
    QSA_ONLINE_INCREASING,
    QSA_ONLINE_DECREASING,
    QSA_ONLINE_LATE_MAX,
    QSA_ONLINE_VERY_NEGATIVE,
    QSA_ONLINE_REPEATED_MAX,
    QSA_ONLINE_DUPLICATE
} qsa_online_pathology;

static const char *qsa_online_pathology_name(qsa_online_pathology kind) {
    switch (kind) {
    case QSA_ONLINE_EQUAL: return "equal";
    case QSA_ONLINE_INCREASING: return "increasing";
    case QSA_ONLINE_DECREASING: return "decreasing";
    case QSA_ONLINE_LATE_MAX: return "late_max";
    case QSA_ONLINE_VERY_NEGATIVE: return "very_negative";
    case QSA_ONLINE_REPEATED_MAX: return "repeated_max";
    case QSA_ONLINE_DUPLICATE: return "duplicate";
    }
    return "unknown";
}

static float qsa_online_pathology_key(qsa_online_pathology kind,
                                      uint32_t slot, uint32_t n_selected) {
    const float t = n_selected > 1u
        ? (float)slot / (float)(n_selected - 1u) : 0.0f;
    switch (kind) {
    case QSA_ONLINE_EQUAL: return 0.125f;
    case QSA_ONLINE_INCREASING: return -8.0f + 16.0f * t;
    case QSA_ONLINE_DECREASING: return 8.0f - 16.0f * t;
    case QSA_ONLINE_LATE_MAX:
        return slot + 1u == n_selected ? 8.0f : -8.0f;
    case QSA_ONLINE_VERY_NEGATIVE: return -16.0f;
    case QSA_ONLINE_REPEATED_MAX: return slot % 3u == 0u ? 4.0f : -4.0f;
    case QSA_ONLINE_DUPLICATE: return -1.0f + 0.05f * (float)slot;
    }
    return 0.0f;
}

static int bench_qsa_online_pathological(void) {
    const int online_gqa2 =
        getenv("DS4_QWEN_QSA_ONLINE_GQA2_PATHOLOGY_ONLY") != NULL;
    const char *tag = online_gqa2 ? "QSA_ONLINE_GQA2_PATHOLOGY"
                                  : "QSA_ONLINE_PATHOLOGY";
    const uint32_t n_head = 24u;
    const uint32_t n_head_kv = 2u;
    const uint32_t head_dim = 256u;
    const uint32_t max_n_kv = 4097u;
    const uint32_t max_n_selected = 2051u;
    const uint64_t q_elems = (uint64_t)n_head * head_dim;
    const uint64_t kv_elems = (uint64_t)max_n_kv * n_head_kv * head_dim;
    const uint64_t q_bytes = q_elems * sizeof(float);
    const uint64_t kv_bytes = kv_elems * sizeof(uint16_t);
    const uint32_t selected_counts[] = { 1u, 65u, 2051u };
    const qsa_online_pathology cases[] = {
        QSA_ONLINE_EQUAL,
        QSA_ONLINE_INCREASING,
        QSA_ONLINE_DECREASING,
        QSA_ONLINE_LATE_MAX,
        QSA_ONLINE_VERY_NEGATIVE,
        QSA_ONLINE_REPEATED_MAX,
        QSA_ONLINE_DUPLICATE
    };
    float *q_host = malloc((size_t)q_bytes);
    uint16_t *key_host = malloc((size_t)kv_bytes);
    uint16_t *value_host = malloc((size_t)kv_bytes);
    uint32_t *selected_host = malloc((size_t)max_n_selected *
                                      sizeof(*selected_host));
    float *reference = malloc((size_t)q_bytes);
    float *base_out_host = malloc((size_t)q_bytes);
    float *online_out_host = malloc((size_t)q_bytes);
    ds4_gpu_tensor *qt = NULL;
    ds4_gpu_tensor *keyt = NULL;
    ds4_gpu_tensor *valuet = NULL;
    ds4_gpu_tensor *selectedt = NULL;
    ds4_gpu_tensor *base_out = NULL;
    ds4_gpu_tensor *online_out = NULL;
    int ok = 1;
    int all_correct = 1;

    if (!q_host || !key_host || !value_host || !selected_host ||
        !reference || !base_out_host || !online_out_host) {
        fprintf(stderr, "QSA online pathology: host allocation failed\n");
        ok = 0;
        goto cleanup;
    }
    for (uint64_t i = 0u; i < q_elems; i++) q_host[i] = 1.0f;
    qt = ds4_gpu_tensor_alloc(q_bytes);
    keyt = ds4_gpu_tensor_alloc(kv_bytes);
    valuet = ds4_gpu_tensor_alloc(kv_bytes);
    selectedt = ds4_gpu_tensor_alloc((uint64_t)max_n_selected *
                                     sizeof(*selected_host));
    base_out = ds4_gpu_tensor_alloc(q_bytes);
    online_out = ds4_gpu_tensor_alloc(q_bytes);
    if (!qt || !keyt || !valuet || !selectedt || !base_out || !online_out) {
        fprintf(stderr, "QSA online pathology: device allocation failed\n");
        ok = 0;
        goto cleanup;
    }
    if (!ds4_gpu_tensor_write(qt, 0u, q_host, q_bytes)) {
        fprintf(stderr, "QSA online pathology: query upload failed\n");
        ok = 0;
        goto cleanup;
    }

    for (size_t ki = 0u; ki < sizeof(cases) / sizeof(cases[0]) && ok; ki++) {
        for (size_t ci = 0u;
             ci < sizeof(selected_counts) / sizeof(selected_counts[0]) && ok;
             ci++) {
            const qsa_online_pathology kind = cases[ki];
            const uint32_t n_selected = selected_counts[ci];
            const uint32_t n_kv = n_selected <= 65u ? 65u : max_n_kv;
            for (uint32_t slot = 0u; slot < n_selected; slot++)
                selected_host[slot] = kind == QSA_ONLINE_DUPLICATE
                    ? slot % 17u : slot;

            for (uint32_t cell = 0u; cell < max_n_kv; cell++) {
                float kval = 0.0f;
                if (kind == QSA_ONLINE_DUPLICATE)
                    kval = 0.15f + 0.01f * (float)(cell % 17u);
                else if (cell < n_selected)
                    kval = qsa_online_pathology_key(kind, cell, n_selected);
                for (uint32_t kv_head = 0u; kv_head < n_head_kv; kv_head++) {
                    for (uint32_t d = 0u; d < head_dim; d++) {
                        const uint64_t index =
                            ((uint64_t)cell * n_head_kv + kv_head) * head_dim + d;
                        key_host[index] = qsa_gqa2_f32_to_bf16(kval);
                        value_host[index] = qsa_gqa2_f32_to_bf16(
                            0.25f + 0.0007f * (float)cell +
                            0.003f * (float)kv_head + 0.00001f * (float)d);
                    }
                }
            }
            if (!ds4_gpu_tensor_write(keyt, 0u, key_host, kv_bytes) ||
                !ds4_gpu_tensor_write(valuet, 0u, value_host, kv_bytes) ||
                !ds4_gpu_tensor_write(selectedt, 0u, selected_host,
                                      (uint64_t)n_selected *
                                      sizeof(*selected_host))) {
                fprintf(stderr,
                        "QSA online pathology: upload failed case=%s selected=%u\n",
                        qsa_online_pathology_name(kind), n_selected);
                ok = 0;
                break;
            }
            qsa_gqa2_reference(q_host, key_host, value_host, selected_host,
                               n_selected, reference);
            if (!ds4_gpu_begin_commands() ||
                (online_gqa2
                    ? !ds4_gpu_qwen_attention_indexed_online_tensor(
                          base_out, qt, keyt, valuet, selectedt, n_kv,
                          n_selected, n_head, n_head_kv, head_dim)
                    : !ds4_gpu_qwen_attention_indexed_packed_tensor(
                          base_out, qt, keyt, valuet, selectedt, n_kv,
                          n_selected, n_head, n_head_kv, head_dim, 2u, 2u)) ||
                (online_gqa2
                    ? !ds4_gpu_qwen_attention_indexed_online_gqa2_tensor(
                          online_out, qt, keyt, valuet, selectedt, n_kv,
                          n_selected, n_head, n_head_kv, head_dim)
                    : !ds4_gpu_qwen_attention_indexed_online_tensor(
                          online_out, qt, keyt, valuet, selectedt, n_kv,
                          n_selected, n_head, n_head_kv, head_dim)) ||
                !ds4_gpu_end_commands() ||
                !ds4_gpu_tensor_read(base_out, 0u, base_out_host, q_bytes) ||
                !ds4_gpu_tensor_read(online_out, 0u, online_out_host,
                                     q_bytes)) {
                fprintf(stderr,
                        "QSA online pathology: dispatch/read failed case=%s selected=%u\n",
                        qsa_online_pathology_name(kind), n_selected);
                ok = 0;
                break;
            }
            double base_err = 0.0;
            double online_err = 0.0;
            double pair_err = 0.0;
            int finite = 1;
            for (uint64_t i = 0u; i < q_elems; i++) {
                const double base = base_out_host[i];
                const double online = online_out_host[i];
                if (!isfinite(base) || !isfinite(online)) finite = 0;
                const double be = fabs(base - reference[i]);
                const double oe = fabs(online - reference[i]);
                const double pe = fabs(base - online);
                if (be > base_err) base_err = be;
                if (oe > online_err) online_err = oe;
                if (pe > pair_err) pair_err = pe;
            }
            const int correct = finite && base_err <= 3e-3 &&
                                online_err <= 3e-3 && pair_err <= 3e-3;
            all_correct = all_correct && correct;
            printf("%s case=%s selected=%u n_kv=%u "
                   "base_ref=%.9g experiment_ref=%.9g pair=%.9g finite=%s "
                   "correct=%s\n", tag, qsa_online_pathology_name(kind),
                   n_selected, n_kv, base_err, online_err, pair_err,
                   finite ? "yes" : "no", correct ? "yes" : "no");
        }
    }

cleanup:
    ds4_gpu_tensor_free(online_out);
    ds4_gpu_tensor_free(base_out);
    ds4_gpu_tensor_free(selectedt);
    ds4_gpu_tensor_free(valuet);
    ds4_gpu_tensor_free(keyt);
    ds4_gpu_tensor_free(qt);
    free(online_out_host);
    free(base_out_host);
    free(reference);
    free(selected_host);
    free(value_host);
    free(key_host);
    free(q_host);
    return ok && all_correct;
}

static int bench_qsa_gqa2(void) {
    const int online_gqa2 =
        getenv("DS4_QWEN_QSA_ONLINE_GQA2_BENCH_ONLY") != NULL;
    const int online = getenv("DS4_QWEN_QSA_ONLINE_BENCH_ONLY") != NULL;
    const int pipe2 = getenv("DS4_QWEN_QSA_PIPE2_BENCH_ONLY") != NULL;
    const char *tag = online_gqa2 ? "ONLINE_GQA2"
        : (online ? "ONLINE" : (pipe2 ? "PIPE2" : "GQA2"));
    const uint32_t n_head = 24u;
    const uint32_t n_head_kv = 2u;
    const uint32_t head_dim = 256u;
    const uint32_t max_n_kv = 4097u;
    const uint32_t max_n_selected = 2051u;
    const uint64_t q_elems = (uint64_t)n_head * head_dim;
    const uint64_t kv_elems = (uint64_t)max_n_kv * n_head_kv * head_dim;
    const uint64_t q_bytes = q_elems * sizeof(float);
    const uint64_t kv_bytes = kv_elems * sizeof(uint16_t);
    const int total = N_ITER + N_WARMUP;
    const uint32_t selected_counts[] = {
        1u, 2u, 65u, 512u, 1024u, 2051u
    };
    const uint32_t experiment_grid = (online_gqa2 || (!online && !pipe2))
        ? n_head / 2u : n_head;
    const size_t n_counts = sizeof(selected_counts) /
                            sizeof(selected_counts[0]);
    float *q_host = malloc((size_t)q_bytes);
    uint16_t *key_host = malloc((size_t)kv_bytes);
    uint16_t *value_host = malloc((size_t)kv_bytes);
    uint32_t *selected_host = malloc((size_t)max_n_selected * sizeof(*selected_host));
    float *reference = malloc((size_t)q_bytes);
    float *base_out_host = malloc((size_t)q_bytes);
    float *gqa_out_host = malloc((size_t)q_bytes);
    ds4_gpu_tensor *qt = NULL;
    ds4_gpu_tensor *keyt = NULL;
    ds4_gpu_tensor *valuet = NULL;
    ds4_gpu_tensor *selectedt = NULL;
    ds4_gpu_tensor *base_out = NULL;
    ds4_gpu_tensor *gqa_out = NULL;
    int ok = 1;
    int all_correct = 1;

    if (!q_host || !key_host || !value_host || !selected_host ||
        !reference || !base_out_host || !gqa_out_host) {
        fprintf(stderr, "QSA GQA2 bench: host allocation failed\n");
        ok = 0;
        goto cleanup;
    }
    for (uint64_t i = 0u; i < q_elems; i++)
        q_host[i] = qsa_gqa2_pattern(i, 0.31f);
    for (uint64_t i = 0u; i < kv_elems; i++) {
        const float k = qsa_gqa2_pattern(i + 17u, -0.73f);
        const float v = qsa_gqa2_pattern(i + 911u, 1.29f);
        key_host[i] = qsa_gqa2_f32_to_bf16(k);
        value_host[i] = qsa_gqa2_f32_to_bf16(v);
    }
    qt = ds4_gpu_tensor_alloc(q_bytes);
    keyt = ds4_gpu_tensor_alloc(kv_bytes);
    valuet = ds4_gpu_tensor_alloc(kv_bytes);
    selectedt = ds4_gpu_tensor_alloc((uint64_t)max_n_selected *
                                     sizeof(*selected_host));
    base_out = ds4_gpu_tensor_alloc(q_bytes);
    gqa_out = ds4_gpu_tensor_alloc(q_bytes);
    if (!qt || !keyt || !valuet || !selectedt || !base_out || !gqa_out) {
        fprintf(stderr, "QSA GQA2 bench: device allocation failed\n");
        ok = 0;
        goto cleanup;
    }
    if (!ds4_gpu_tensor_write(qt, 0u, q_host, q_bytes) ||
        !ds4_gpu_tensor_write(keyt, 0u, key_host, kv_bytes) ||
        !ds4_gpu_tensor_write(valuet, 0u, value_host, kv_bytes)) {
        fprintf(stderr, "QSA GQA2 bench: input upload failed\n");
        ok = 0;
        goto cleanup;
    }

    for (size_t ci = 0u; ci < n_counts && ok; ci++) {
        const uint32_t n_selected = selected_counts[ci];
        const uint32_t n_kv = n_selected <= 65u ? 65u : max_n_kv;
        for (uint32_t slot = 0u; slot < n_selected; slot++) {
            const uint32_t step = n_kv == 65u ? 17u : 977u;
            const uint32_t offset = n_kv == 65u ? 3u : 11u;
            selected_host[slot] = (slot * step + offset) % n_kv;
        }
        if (!ds4_gpu_tensor_write(selectedt, 0u, selected_host,
                                  (uint64_t)n_selected * sizeof(*selected_host))) {
            fprintf(stderr, "QSA GQA2 bench: selected upload failed count=%u\n",
                    n_selected);
            ok = 0;
            break;
        }
        qsa_gqa2_reference(q_host, key_host, value_host, selected_host,
                           n_selected, reference);

        double base_host[N_ITER] = {0.0};
        double gqa_host[N_ITER] = {0.0};
        double base_gpu[N_ITER] = {0.0};
        double gqa_gpu[N_ITER] = {0.0};
        iq4_timestamp_pool timestamps = {0};
        if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(2 * total))) {
            fprintf(stderr, "QSA GQA2 bench: timestamp pool failed count=%u\n",
                    n_selected);
            ok = 0;
            break;
        }
        for (int it = 0; it < total && ok; it++) {
            const uint32_t sample = it >= N_WARMUP
                ? (uint32_t)(it - N_WARMUP) : 0u;
            for (uint32_t variant = 0u; variant < 2u; variant++) {
                const double t0 = now_ms();
                const int began = ds4_gpu_begin_commands();
                VkCommandBuffer cb = ds4_vk_target_cb();
                const uint32_t pair = variant == 0u
                    ? (uint32_t)it : (uint32_t)(total + it);
                int dispatched = 0;
                if (began && cb) {
                    vkCmdWriteTimestamp2(cb,
                        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                        timestamps.pool, pair * 2u);
                    if (variant == 0u) {
                        if (online_gqa2) {
                            dispatched = ds4_gpu_qwen_attention_indexed_online_tensor(
                                base_out, qt, keyt, valuet, selectedt,
                                n_kv, n_selected, n_head, n_head_kv, head_dim);
                        } else {
                            dispatched = ds4_gpu_qwen_attention_indexed_packed_tensor(
                                base_out, qt, keyt, valuet, selectedt,
                                n_kv, n_selected, n_head, n_head_kv, head_dim,
                                2u, 2u);
                        }
                    } else {
                        if (online_gqa2) {
                            dispatched = ds4_gpu_qwen_attention_indexed_online_gqa2_tensor(
                                gqa_out, qt, keyt, valuet, selectedt,
                                n_kv, n_selected, n_head, n_head_kv, head_dim);
                        } else if (online) {
                            dispatched = ds4_gpu_qwen_attention_indexed_online_tensor(
                                gqa_out, qt, keyt, valuet, selectedt,
                                n_kv, n_selected, n_head, n_head_kv, head_dim);
                        } else if (pipe2) {
                            dispatched = ds4_gpu_qwen_attention_indexed_pipe2_tensor(
                                gqa_out, qt, keyt, valuet, selectedt,
                                n_kv, n_selected, n_head, n_head_kv, head_dim);
                        } else {
                            dispatched = ds4_gpu_qwen_attention_indexed_gqa2_tensor(
                                gqa_out, qt, keyt, valuet, selectedt,
                                n_kv, n_selected, n_head, n_head_kv, head_dim);
                        }
                    }
                    vkCmdWriteTimestamp2(cb,
                        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                        timestamps.pool, pair * 2u + 1u);
                }
                const int ended = began ? ds4_gpu_end_commands() : 0;
                double gpu_ms = 0.0;
                if (!began || !cb || !dispatched || !ended ||
                    !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                    fprintf(stderr,
                            "QSA %s bench: dispatch failed count=%u "
                            "variant=%s iter=%d\n", tag, n_selected,
                            variant == 0u ? "baseline" : tag, it);
                    ok = 0;
                    break;
                }
                if (it >= N_WARMUP) {
                    if (variant == 0u) {
                        base_gpu[sample] = gpu_ms;
                        base_host[sample] = now_ms() - t0;
                    } else {
                        gqa_gpu[sample] = gpu_ms;
                        gqa_host[sample] = now_ms() - t0;
                    }
                }
            }
        }
        iq4_timestamp_pool_destroy(&timestamps);
        if (!ok) break;

        if (!ds4_gpu_tensor_read(base_out, 0u, base_out_host, q_bytes) ||
            !ds4_gpu_tensor_read(gqa_out, 0u, gqa_out_host, q_bytes)) {
            fprintf(stderr, "QSA %s bench: output read failed count=%u\n",
                    tag,
                    n_selected);
            ok = 0;
            break;
        }
        double base_err = 0.0, gqa_err = 0.0, pair_err = 0.0;
        int finite = 1;
        for (uint64_t i = 0u; i < q_elems; i++) {
            const double b = base_out_host[i];
            const double g = gqa_out_host[i];
            if (!isfinite(b) || !isfinite(g)) finite = 0;
            const double be = fabs(b - reference[i]);
            const double ge = fabs(g - reference[i]);
            const double pe = fabs(b - g);
            if (be > base_err) base_err = be;
            if (ge > gqa_err) gqa_err = ge;
            if (pe > pair_err) pair_err = pe;
        }
        const sample_summary bh = summarize_samples(base_host, N_ITER);
        const sample_summary gh = summarize_samples(gqa_host, N_ITER);
        const sample_summary bg = summarize_samples(base_gpu, N_ITER);
        const sample_summary gg = summarize_samples(gqa_gpu, N_ITER);
        const int correct = finite && base_err <= 3e-3 &&
                            gqa_err <= 3e-3 && pair_err <= 3e-3;
        all_correct = all_correct && correct;
        printf("QSA_%s shape=24x256 qkv=2x%u selected=%u local=32x1 "
               "wave=32 baseline_grid=24 experimental_grid=%u "
               "key_bytes=%llu value_bytes=%llu timestamp_period_ns=%.3f\n",
               tag, n_kv, n_selected, experiment_grid,
               (unsigned long long)kv_bytes,
               (unsigned long long)kv_bytes, (double)timestamps.period_ns);
        printf("QSA_%s_BASELINE selected=%u host_p50_ms=%.6f "
               "host_p95_ms=%.6f host_min_ms=%.6f gpu_p50_ms=%.6f "
               "gpu_p95_ms=%.6f gpu_min_ms=%.6f max_abs_ref=%.9g\n",
               tag, n_selected, bh.p50, bh.p95, bh.min, bg.p50, bg.p95, bg.min,
               base_err);
        printf("QSA_%s_EXPERIMENT selected=%u host_p50_ms=%.6f "
               "host_p95_ms=%.6f host_min_ms=%.6f gpu_p50_ms=%.6f "
               "gpu_p95_ms=%.6f gpu_min_ms=%.6f max_abs_ref=%.9g\n",
               tag, n_selected, gh.p50, gh.p95, gh.min, gg.p50, gg.p95, gg.min,
               gqa_err);
        printf("QSA_%s_RESULT selected=%u %s correct=%s finite=%s "
               "pair_max_abs=%.9g speedup=%.6f gpu_p50_ratio=%.6f "
               "gpu_p95_ratio=%.6f experimental_grid=%u\n",
               tag, n_selected, correct && gg.p50 < bg.p50 ? "WIN" : "LOSS",
               correct ? "yes" : "no", finite ? "yes" : "no", pair_err,
               gg.p50 > 0.0 ? bg.p50 / gg.p50 : 0.0,
               bg.p50 > 0.0 ? gg.p50 / bg.p50 : 0.0,
               bg.p95 > 0.0 ? gg.p95 / bg.p95 : 0.0, experiment_grid);
    }

cleanup:
    if (ok && (getenv("DS4_QWEN_QSA_GQA2_DUMP_REGS") ||
               getenv("DS4_QWEN_QSA_PIPE2_DUMP_REGS") ||
               getenv("DS4_QWEN_QSA_ONLINE_DUMP_REGS") ||
               getenv("DS4_QWEN_QSA_ONLINE_GQA2_DUMP_REGS")))
        ds4_vk_pipeline_dump_regs();
    ds4_gpu_tensor_free(gqa_out);
    ds4_gpu_tensor_free(base_out);
    ds4_gpu_tensor_free(selectedt);
    ds4_gpu_tensor_free(valuet);
    ds4_gpu_tensor_free(keyt);
    ds4_gpu_tensor_free(qt);
    free(gqa_out_host);
    free(base_out_host);
    free(reference);
    free(selected_host);
    free(value_host);
    free(key_host);
    free(q_host);
    return ok && all_correct;
}

typedef struct {
    uint32_t n_selected;
    uint32_t *ids;
} qsa_compact_case;

/* Read the optional real selector witness emitted by ds4's trace path.  Each
 * line is deliberately tiny in structure despite the long ID list:
 *
 *     <selected-count> <id0>,<id1>,...
 *
 * The file is an artifact input to this benchmark, never a runtime model
 * dependency.  If it is absent, the caller reports that the fallback pattern
 * is synthetic rather than silently calling it a real-list result. */
static int qsa_compact_load_cases(const char *path,
                                  qsa_compact_case *cases,
                                  size_t n_cases) {
    if (!path || !cases || n_cases == 0u) return 0;
    FILE *fp = fopen(path, "r");
    if (!fp) return 0;
    char line[32768];
    size_t n = 0u;
    while (n < n_cases && fgets(line, sizeof(line), fp)) {
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (!*p || *p == '#') continue;
        char *end = NULL;
        const unsigned long count = strtoul(p, &end, 10);
        if (end == p || count == 0u || count > 2051u) continue;
        p = end;
        while (*p == ' ' || *p == '\t') p++;
        uint32_t *ids = calloc((size_t)count, sizeof(*ids));
        if (!ids) break;
        uint32_t got = 0u;
        while (got < (uint32_t)count && *p) {
            const unsigned long id = strtoul(p, &end, 10);
            if (end == p) {
                p++;
                continue;
            }
            if (id > UINT32_MAX) {
                free(ids);
                ids = NULL;
                break;
            }
            ids[got++] = (uint32_t)id;
            p = end;
        }
        if (!ids || got != (uint32_t)count) {
            free(ids);
            continue;
        }
        cases[n++] = (qsa_compact_case){ .n_selected = (uint32_t)count,
                                         .ids = ids };
    }
    fclose(fp);
    return n == n_cases;
}

static void qsa_compact_free_cases(qsa_compact_case *cases, size_t n_cases) {
    if (!cases) return;
    for (size_t i = 0u; i < n_cases; i++) {
        free(cases[i].ids);
        cases[i].ids = NULL;
        cases[i].n_selected = 0u;
    }
}

/* Pre-gathered compact-K/V ceiling.  The compact tensors are prepared and
 * uploaded before timestamped dispatches; only the direct versus compact
 * online consumers are timed.  The shader preserves the production one-head
 * Wave32 online-softmax recurrence exactly. */
static int bench_qsa_compact_ceiling(void) {
    static const uint32_t real_wanted[] = { 129u, 513u, 2049u, 2051u };
    static const uint32_t crossover_wanted[] = {
        1u, 2u, 4u, 8u, 16u, 32u, 64u, 96u, 128u, 129u,
        192u, 256u, 384u, 512u, 513u, 768u, 1024u, 1536u,
        2049u, 2051u
    };
    const int crossover = getenv("DS4_QWEN_QSA_CROSSOVER_BENCH_ONLY") != NULL;
    const uint32_t *wanted = crossover ? crossover_wanted : real_wanted;
    const size_t n_cases = crossover
        ? sizeof(crossover_wanted) / sizeof(crossover_wanted[0])
        : sizeof(real_wanted) / sizeof(real_wanted[0]);
    qsa_compact_case cases[20] = {0};
    const char *path = getenv("DS4_QWEN_QSA_REAL_SELECTED_FILE");
    if (!path || !*path)
        path = "docs/handoffs/artifacts/qwen-decode-qsa-kv-20260909/selected-real.txt";
    int real_lists = !crossover && qsa_compact_load_cases(path, cases, n_cases);
    if (!real_lists) {
        for (size_t ci = 0u; ci < n_cases; ci++) {
            cases[ci].n_selected = wanted[ci];
            cases[ci].ids = calloc(wanted[ci], sizeof(uint32_t));
            if (!cases[ci].ids) {
                qsa_compact_free_cases(cases, n_cases);
                return 0;
            }
            for (uint32_t i = 0u; i < wanted[ci]; i++)
                cases[ci].ids[i] = i;
        }
    }
    /* Secondary locality diagnostic: keep the same selected counts but replace
     * the captured IDs with a contiguous prefix.  This deliberately never
     * feeds a production path; it only separates indirect-ID locality from
     * the compact-consumer ceiling. */
    const int sequential_only = getenv("DS4_QWEN_QSA_SEQ_ONLY") != NULL;
    if (sequential_only) {
        for (size_t ci = 0u; ci < n_cases; ci++)
            for (uint32_t i = 0u; i < cases[ci].n_selected; i++)
                cases[ci].ids[i] = i;
        real_lists = 0;
    }
    printf("QSA_COMPACT_INPUT source=%s real_lists=%s cases=%zu mode=%s\n", path,
           real_lists ? "yes" : (sequential_only ? "no-sequential" :
                                  "no-synthetic-fallback"), n_cases,
           sequential_only ? "sequential-diagnostic" : "captured");

    const uint32_t n_head = 24u, n_head_kv = 2u, head_dim = 256u;
    const uint64_t q_elems = (uint64_t)n_head * head_dim;
    float *q_host = malloc((size_t)q_elems * sizeof(*q_host));
    if (!q_host) {
        qsa_compact_free_cases(cases, n_cases);
        return 0;
    }
    for (uint64_t i = 0u; i < q_elems; i++)
        q_host[i] = 0.17f * sinf((float)i * 0.013f + 0.31f) +
                    0.031f * cosf((float)i * 0.007f - 0.31f);

    int ok = 1, all_correct = 1;
    for (size_t ci = 0u; ci < n_cases && ok; ci++) {
        const uint32_t n_selected = cases[ci].n_selected;
        uint32_t max_id = 0u;
        for (uint32_t i = 0u; i < n_selected; i++)
            if (cases[ci].ids[i] > max_id) max_id = cases[ci].ids[i];
        const uint32_t n_kv = max_id + 1u;
        const uint64_t kv_elems = (uint64_t)n_kv * n_head_kv * head_dim;
        const uint64_t kv_bytes = kv_elems * sizeof(uint16_t);
        const uint64_t compact_elems =
            (uint64_t)n_selected * n_head_kv * head_dim;
        const uint64_t compact_bytes = compact_elems * sizeof(uint16_t);
        const uint64_t q_bytes = q_elems * sizeof(float);
        uint16_t *key_host = malloc((size_t)kv_bytes);
        uint16_t *value_host = malloc((size_t)kv_bytes);
        uint16_t *compact_k_host = malloc((size_t)compact_bytes);
        uint16_t *compact_v_host = malloc((size_t)compact_bytes);
        uint16_t *gather_k_host = calloc((size_t)compact_bytes, 1u);
        uint16_t *gather_v_host = calloc((size_t)compact_bytes, 1u);
        float *direct_host = calloc((size_t)q_elems, sizeof(float));
        float *compact_host = calloc((size_t)q_elems, sizeof(float));
        float *tiled_host = calloc((size_t)q_elems, sizeof(float));
        ds4_gpu_tensor *qt = NULL, *keyt = NULL, *valuet = NULL;
        ds4_gpu_tensor *compact_kt = NULL, *compact_vt = NULL;
        ds4_gpu_tensor *selectedt = NULL, *directt = NULL, *compactt = NULL;
        ds4_gpu_tensor *tiledt = NULL;
        if (!key_host || !value_host || !compact_k_host || !compact_v_host ||
            !gather_k_host || !gather_v_host ||
            !direct_host || !compact_host || !tiled_host ||
            !(qt = ds4_gpu_tensor_alloc(q_bytes)) ||
            !(keyt = ds4_gpu_tensor_alloc(kv_bytes)) ||
            !(valuet = ds4_gpu_tensor_alloc(kv_bytes)) ||
            !(compact_kt = ds4_gpu_tensor_alloc(compact_bytes)) ||
            !(compact_vt = ds4_gpu_tensor_alloc(compact_bytes)) ||
            !(selectedt = ds4_gpu_tensor_alloc((uint64_t)n_selected * 4u)) ||
            !(directt = ds4_gpu_tensor_alloc(q_bytes)) ||
            !(compactt = ds4_gpu_tensor_alloc(q_bytes)) ||
            !(tiledt = ds4_gpu_tensor_alloc(q_bytes))) {
            ok = 0;
            goto compact_case_cleanup;
        }
        for (uint64_t i = 0u; i < kv_elems; i++) {
            const float k = 0.19f * sinf((float)(i + 17u) * 0.0031f) +
                            0.007f * (float)(i % 37u);
            const float v = 0.11f * cosf((float)(i + 911u) * 0.0027f) -
                            0.005f * (float)(i % 29u);
            uint32_t kb, vb;
            memcpy(&kb, &k, sizeof(kb));
            memcpy(&vb, &v, sizeof(vb));
            key_host[i] = (uint16_t)((kb + 0x7fffu + ((kb >> 16) & 1u)) >> 16);
            value_host[i] = (uint16_t)((vb + 0x7fffu + ((vb >> 16) & 1u)) >> 16);
        }
        for (uint32_t slot = 0u; slot < n_selected; slot++) {
            const uint64_t src = (uint64_t)cases[ci].ids[slot] *
                                 n_head_kv * head_dim;
            const uint64_t dst = (uint64_t)slot * n_head_kv * head_dim;
            memcpy(compact_k_host + dst, key_host + src,
                   (size_t)n_head_kv * head_dim * sizeof(uint16_t));
            memcpy(compact_v_host + dst, value_host + src,
                   (size_t)n_head_kv * head_dim * sizeof(uint16_t));
        }
        if (!ds4_gpu_tensor_write(qt, 0u, q_host, q_bytes) ||
            !ds4_gpu_tensor_write(keyt, 0u, key_host, kv_bytes) ||
            !ds4_gpu_tensor_write(valuet, 0u, value_host, kv_bytes) ||
            !ds4_gpu_tensor_write(compact_kt, 0u, compact_k_host,
                                  compact_bytes) ||
            !ds4_gpu_tensor_write(compact_vt, 0u, compact_v_host,
                                  compact_bytes) ||
            !ds4_gpu_tensor_write(selectedt, 0u, cases[ci].ids,
                                  (uint64_t)n_selected * 4u)) {
            ok = 0;
            goto compact_case_cleanup;
        }

        const int total = N_ITER + N_WARMUP;
        double *direct_gpu = calloc(N_ITER, sizeof(*direct_gpu));
        double *gather_gpu = calloc(N_ITER, sizeof(*gather_gpu));
        double *compact_gpu = calloc(N_ITER, sizeof(*compact_gpu));
        double *tiled_gpu = calloc(N_ITER, sizeof(*tiled_gpu));
        double *gather_tiled_gpu = calloc(N_ITER, sizeof(*gather_tiled_gpu));
        double *gather_compact_gpu = calloc(N_ITER, sizeof(*gather_compact_gpu));
        if (!direct_gpu || !gather_gpu || !compact_gpu || !tiled_gpu ||
            !gather_tiled_gpu || !gather_compact_gpu) {
            free(direct_gpu); free(gather_gpu); free(compact_gpu);
            free(tiled_gpu); free(gather_tiled_gpu); free(gather_compact_gpu);
            ok = 0;
            goto compact_case_cleanup;
        }
        iq4_timestamp_pool timestamps = {0};
        if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(6 * total))) {
            free(direct_gpu); free(gather_gpu); free(compact_gpu);
            free(tiled_gpu); free(gather_tiled_gpu); free(gather_compact_gpu);
            ok = 0;
            goto compact_case_cleanup;
        }
        for (int it = 0; it < total && ok; it++) {
            const uint32_t sample = it >= N_WARMUP
                ? (uint32_t)(it - N_WARMUP) : 0u;
            for (uint32_t variant = 0u; variant < 6u; variant++) {
                /* 0=direct production, 1=gather-only, 2=compact consumer,
                 * 3=pre-gathered tiled consumer, 4=gather+tiled,
                 * 5=gather+compact. */
                const uint32_t pair = variant * (uint32_t)total +
                                      (uint32_t)it;
                int dispatched = 0;
                const int began = ds4_gpu_begin_commands();
                VkCommandBuffer cb = ds4_vk_target_cb();
                if (began && cb) {
                    vkCmdWriteTimestamp2(cb,
                        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                        timestamps.pool, pair * 2u);
                    if (variant == 0u)
                        dispatched = ds4_gpu_qwen_attention_indexed_online_tensor(
                            directt, qt, keyt, valuet, selectedt, n_kv,
                            n_selected, n_head, n_head_kv, head_dim);
                    else if (variant == 1u)
                        dispatched = ds4_gpu_qwen_attention_selected_kv_gather_tensor(
                            compact_kt, compact_vt, keyt, valuet, selectedt,
                            n_selected, n_head_kv, head_dim);
                    else if (variant == 2u) {
                        dispatched =
                            ds4_gpu_qwen_attention_indexed_online_compact_tensor(
                                compactt, qt, compact_kt, compact_vt,
                                n_selected, n_head, n_head_kv, head_dim);
                    } else if (variant == 3u) {
                        dispatched =
                            ds4_gpu_qwen_attention_indexed_tiled_compact_tensor(
                                tiledt, qt, compact_kt, compact_vt,
                                n_selected, n_head, n_head_kv, head_dim);
                    } else if (variant == 4u) {
                        dispatched =
                            ds4_gpu_qwen_attention_selected_kv_gather_tensor(
                                compact_kt, compact_vt, keyt, valuet,
                                selectedt, n_selected, n_head_kv, head_dim);
                        if (dispatched)
                            dispatched =
                                ds4_gpu_qwen_attention_indexed_tiled_compact_tensor(
                                tiledt, qt, compact_kt, compact_vt,
                                    n_selected, n_head, n_head_kv, head_dim);
                    } else {
                        dispatched =
                            ds4_gpu_qwen_attention_selected_kv_gather_tensor(
                                compact_kt, compact_vt, keyt, valuet,
                                selectedt, n_selected, n_head_kv, head_dim);
                        if (dispatched)
                            dispatched =
                                ds4_gpu_qwen_attention_indexed_online_compact_tensor(
                                    compactt, qt, compact_kt, compact_vt,
                                    n_selected, n_head, n_head_kv, head_dim);
                    }
                    vkCmdWriteTimestamp2(cb,
                        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                        timestamps.pool, pair * 2u + 1u);
                }
                const int ended = began ? ds4_gpu_end_commands() : 0;
                double gpu_ms = 0.0;
                if (!began || !cb || !dispatched || !ended ||
                    !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                    ok = 0;
                    break;
                }
                if (it >= N_WARMUP) {
                    if (variant == 0u) direct_gpu[sample] = gpu_ms;
                    else if (variant == 1u) gather_gpu[sample] = gpu_ms;
                    else if (variant == 2u) compact_gpu[sample] = gpu_ms;
                    else if (variant == 3u) tiled_gpu[sample] = gpu_ms;
                    else if (variant == 4u) gather_tiled_gpu[sample] = gpu_ms;
                    else gather_compact_gpu[sample] = gpu_ms;
                }
            }
        }
        iq4_timestamp_pool_destroy(&timestamps);
        uint64_t gather_k_mismatch = 0u, gather_v_mismatch = 0u;
        if (ok && (!ds4_gpu_tensor_read(compact_kt, 0u, gather_k_host,
                                        compact_bytes) ||
                   !ds4_gpu_tensor_read(compact_vt, 0u, gather_v_host,
                                        compact_bytes) ||
                   !ds4_gpu_tensor_read(directt, 0u, direct_host, q_bytes) ||
                   !ds4_gpu_tensor_read(compactt, 0u, compact_host, q_bytes) ||
                   !ds4_gpu_tensor_read(tiledt, 0u, tiled_host, q_bytes)))
            ok = 0;
        if (ok) {
            const uint64_t compact_words = compact_bytes / sizeof(uint16_t);
            for (uint64_t i = 0u; i < compact_words; i++) {
                if (gather_k_host[i] != compact_k_host[i])
                    gather_k_mismatch++;
                if (gather_v_host[i] != compact_v_host[i])
                    gather_v_mismatch++;
            }
            double pair_err = 0.0, tiled_err = 0.0, rms = 0.0;
            double tiled_rms = 0.0;
            uint64_t nonfinite = 0u;
            for (uint64_t i = 0u; i < q_elems; i++) {
                if (!isfinite(direct_host[i]) || !isfinite(compact_host[i]) ||
                    !isfinite(tiled_host[i]))
                    nonfinite++;
                const double d = (double)direct_host[i] - compact_host[i];
                const double t = (double)direct_host[i] - tiled_host[i];
                if (fabs(d) > pair_err) pair_err = fabs(d);
                if (fabs(t) > tiled_err) tiled_err = fabs(t);
                rms += d * d;
                tiled_rms += t * t;
            }
            rms = sqrt(rms / (double)q_elems);
            tiled_rms = sqrt(tiled_rms / (double)q_elems);
            const sample_summary dg = summarize_samples(direct_gpu, N_ITER);
            const sample_summary gg = summarize_samples(gather_gpu, N_ITER);
            const sample_summary cg = summarize_samples(compact_gpu, N_ITER);
            const sample_summary tg = summarize_samples(tiled_gpu, N_ITER);
            const sample_summary ggt = summarize_samples(gather_tiled_gpu, N_ITER);
            const sample_summary ggc = summarize_samples(gather_compact_gpu, N_ITER);
            const int correct = pair_err == 0.0 && rms == 0.0 &&
                                tiled_err == 0.0 && tiled_rms == 0.0 &&
                                nonfinite == 0u && gather_k_mismatch == 0u &&
                                gather_v_mismatch == 0u;
            all_correct = all_correct && correct;
            printf("QSA_COMPACT_GATHER selected=%u n_kv=%u max_id=%u "
                   "raw_bytes=%llu compact_bytes=%llu direct_p50_ms=%.6f "
                   "gather_p50_ms=%.6f gather_compact_p50_ms=%.6f "
                   "speedup=%.6f max_abs=%.9g rms=%.9g "
                   "nonfinite=%llu gather_k_mismatch=%llu "
                   "gather_v_mismatch=%llu source=%s\n", n_selected, n_kv,
                   max_id,
                   (unsigned long long)kv_bytes * 2u,
                   (unsigned long long)compact_bytes * 2u, dg.p50, gg.p50,
                   ggc.p50,
                   cg.p50 > 0.0 ? dg.p50 / cg.p50 : 0.0, pair_err, rms,
                   (unsigned long long)nonfinite,
                   (unsigned long long)gather_k_mismatch,
                   (unsigned long long)gather_v_mismatch,
                   sequential_only ? "sequential" :
                   (real_lists ? "real" : "synthetic"));
            printf("QSA_TILED selected=%u direct_p50_ms=%.6f direct_p95_ms=%.6f "
                   "compact_p50_ms=%.6f compact_p95_ms=%.6f "
                   "tiled_p50_ms=%.6f tiled_p95_ms=%.6f "
                   "gather_tiled_p50_ms=%.6f gather_tiled_p95_ms=%.6f "
                   "gather_compact_p50_ms=%.6f gather_compact_p95_ms=%.6f "
                   "compact_speedup=%.6f tiled_speedup=%.6f combined_speedup=%.6f "
                   "max_abs=%.9g rms=%.9g nonfinite=%llu source=%s\n",
                   n_selected, dg.p50, dg.p95, cg.p50, cg.p95, tg.p50,
                   tg.p95, ggt.p50, ggt.p95, ggc.p50, ggc.p95,
                   cg.p50 > 0.0 ? dg.p50 / cg.p50 : 0.0,
                   tg.p50 > 0.0 ? dg.p50 / tg.p50 : 0.0,
                   ggt.p50 > 0.0 ? dg.p50 / ggt.p50 : 0.0,
                   tiled_err, tiled_rms, (unsigned long long)nonfinite,
                   sequential_only ? "sequential" :
                   (real_lists ? "real" : "synthetic"));
        }
        free(direct_gpu); free(gather_gpu); free(compact_gpu);
        free(tiled_gpu); free(gather_tiled_gpu); free(gather_compact_gpu);

compact_case_cleanup:
        ds4_gpu_tensor_free(compactt);
        ds4_gpu_tensor_free(directt);
        ds4_gpu_tensor_free(selectedt);
        ds4_gpu_tensor_free(compact_vt);
        ds4_gpu_tensor_free(compact_kt);
        ds4_gpu_tensor_free(valuet);
        ds4_gpu_tensor_free(keyt);
        ds4_gpu_tensor_free(qt);
        ds4_gpu_tensor_free(tiledt);
        free(compact_host); free(direct_host);
        free(tiled_host);
        free(gather_v_host); free(gather_k_host);
        free(compact_v_host); free(compact_k_host);
        free(value_host); free(key_host);
    }
    if (ok && (getenv("DS4_QWEN_QSA_COMPACT_DUMP_REGS") ||
               getenv("DS4_VK_DUMP_REGS")))
        ds4_vk_pipeline_dump_regs();
    free(q_host);
    qsa_compact_free_cases(cases, n_cases);
    return ok && all_correct;
}

/* Split-K A/B for the M=1 QSA compact consumer.  Timed at the exact
 * production shapes against the bit-exact baseline tiled consumer:
 *   0 = baseline tiled consumer (pre-gathered)
 *   1 = split-K stage1+reduce (pre-gathered)
 *   2 = gather + baseline tiled consumer
 *   3 = gather + split-K stage1+reduce
 * The split-K math (partial online softmax + merge) is equivalent but not
 * bit-identical to the sequential consumer, so the report includes the
 * max_abs/RMS delta against the baseline. */
static int bench_qsa_splitk(void) {
    static const uint32_t wanted[] = { 129u, 513u, 2049u, 2051u };
    const size_t n_cases = sizeof(wanted) / sizeof(wanted[0]);
    qsa_compact_case cases[4] = {0};
    const char *real_path = getenv("DS4_QWEN_QSA_REAL_SELECTED_FILE");
    if (!real_path || !*real_path)
        real_path =
            "docs/handoffs/artifacts/qwen-decode-qsa-kv-20260909/selected-real.txt";
    const int real_lists = qsa_compact_load_cases(real_path, cases, n_cases);
    if (!real_lists) {
        for (size_t ci = 0u; ci < n_cases; ci++) {
            cases[ci].n_selected = wanted[ci];
            cases[ci].ids = calloc(wanted[ci], sizeof(uint32_t));
            if (!cases[ci].ids) {
                qsa_compact_free_cases(cases, n_cases);
                return 0;
            }
            for (uint32_t i = 0u; i < wanted[ci]; i++) cases[ci].ids[i] = i;
        }
    }
    printf("QSA_SPLITK_INPUT source=%s real_lists=%s cases=%zu\n",
           real_path, real_lists ? "yes" : "no-synthetic-fallback",
           n_cases);
    uint32_t splits[4] = { 4u, 8u, 16u };
    int n_splits_vals = 3;
    const char *splits_env = getenv("DS4_QWEN_QSA_SPLITK_SPLITS");
    if (splits_env && splits_env[0]) {
        n_splits_vals = 0;
        const char *p = splits_env;
        while (*p && n_splits_vals < 4) {
            char *end = NULL;
            const long v = strtol(p, &end, 10);
            if (end == p) break;
            if (v >= 2 && v <= 16) splits[n_splits_vals++] = (uint32_t)v;
            p = end;
            while (*p == ',' || *p == ' ') p++;
        }
        if (n_splits_vals == 0) { splits[0] = 8u; n_splits_vals = 1; }
    }

    const uint32_t n_head = 24u, n_head_kv = 2u, head_dim = 256u;
    const uint64_t q_elems = (uint64_t)n_head * head_dim;
    const uint64_t q_bytes = q_elems * sizeof(float);
    float *q_host = malloc((size_t)q_bytes);
    if (!q_host) return 0;
    for (uint64_t i = 0u; i < q_elems; i++)
        q_host[i] = 0.17f * sinf((float)i * 0.013f + 0.31f) +
                    0.031f * cosf((float)i * 0.007f - 0.31f);

    int ok = 1;
    int all_exact = 1;
    int raw_all_exact = 1;
    double worst_abs = 0.0, worst_rms = 0.0;
    double worst_raw_delta = 0.0;
    for (size_t ci = 0u; ci < n_cases && ok; ci++) {
        const uint32_t n_selected = cases[ci].n_selected;
        const uint32_t *selected_ids = cases[ci].ids;
        uint32_t raw_rows = 0u;
        for (uint32_t i = 0u; i < n_selected; i++)
            if (selected_ids[i] + 1u > raw_rows)
                raw_rows = selected_ids[i] + 1u;
        const uint64_t kv_elems = (uint64_t)raw_rows * n_head_kv * head_dim;
        const uint64_t kv_bytes = kv_elems * sizeof(uint16_t);
        const uint64_t compact_elems =
            (uint64_t)n_selected * n_head_kv * head_dim;
        const uint64_t compact_bytes = compact_elems * sizeof(uint16_t);
        const uint64_t split_o_bytes =
            (uint64_t)n_head * 16u * head_dim * sizeof(float);
        const uint64_t split_ml_bytes =
            (uint64_t)n_head * 16u * 2u * sizeof(float);

        uint16_t *key_host = malloc((size_t)kv_bytes);
        uint16_t *value_host = malloc((size_t)kv_bytes);
        uint16_t *compact_k_host = malloc((size_t)compact_bytes);
        uint16_t *compact_v_host = malloc((size_t)compact_bytes);
        float *tiled_host = calloc((size_t)q_elems, sizeof(float));
        float *splitk_host = calloc((size_t)q_elems, sizeof(float));
        ds4_gpu_tensor *qt = NULL, *keyt = NULL, *valuet = NULL;
        ds4_gpu_tensor *compact_kt = NULL, *compact_vt = NULL;
        ds4_gpu_tensor *tiledt = NULL, *splitkt = NULL, *rawt = NULL;
        ds4_gpu_tensor *split_ot = NULL, *split_mlt = NULL, *selectedt = NULL;
        uint32_t *sel_host = malloc((size_t)n_selected * sizeof(uint32_t));
        if (!key_host || !value_host || !compact_k_host ||
            !compact_v_host || !tiled_host || !splitk_host || !sel_host ||
            !(qt = ds4_gpu_tensor_alloc(q_bytes)) ||
            !(keyt = ds4_gpu_tensor_alloc(kv_bytes)) ||
            !(valuet = ds4_gpu_tensor_alloc(kv_bytes)) ||
            !(compact_kt = ds4_gpu_tensor_alloc(compact_bytes)) ||
            !(compact_vt = ds4_gpu_tensor_alloc(compact_bytes)) ||
            !(tiledt = ds4_gpu_tensor_alloc(q_bytes)) ||
            !(splitkt = ds4_gpu_tensor_alloc(q_bytes)) ||
            !(rawt = ds4_gpu_tensor_alloc(q_bytes)) ||
            !(split_ot = ds4_gpu_tensor_alloc(split_o_bytes)) ||
            !(split_mlt = ds4_gpu_tensor_alloc(split_ml_bytes)) ||
            !(selectedt = ds4_gpu_tensor_alloc(
                  (uint64_t)n_selected * sizeof(uint32_t)))) {
            free(sel_host);
            ok = 0;
            goto splitk_case_cleanup;
        }
        for (uint32_t i = 0u; i < n_selected; i++) sel_host[i] = selected_ids[i];
        for (uint64_t i = 0u; i < kv_elems; i++) {
            const float k = 0.19f * sinf((float)(i + 17u) * 0.0031f) +
                            0.007f * (float)(i % 37u);
            const float v = 0.11f * cosf((float)(i + 911u) * 0.0027f) -
                            0.005f * (float)(i % 29u);
            uint32_t kb, vb;
            memcpy(&kb, &k, sizeof(kb));
            memcpy(&vb, &v, sizeof(vb));
            key_host[i] = (uint16_t)((kb + 0x7fffu + ((kb >> 16) & 1u)) >> 16);
            value_host[i] = (uint16_t)((vb + 0x7fffu + ((vb >> 16) & 1u)) >> 16);
        }
        /* Pre-gather the compact baseline on the host with the same BF16-bit
         * copy the device gather performs; the timed gather variants recompute
         * the same bytes on device. */
        const size_t row_bytes = (size_t)head_dim * sizeof(uint16_t);
        for (uint32_t slot = 0u; slot < n_selected; slot++) {
            const uint32_t id = selected_ids[slot];
            for (uint32_t kv = 0u; kv < n_head_kv; kv++) {
                const size_t compact_off =
                    ((size_t)slot * n_head_kv + kv) * row_bytes;
                const size_t raw_off =
                    ((size_t)id * n_head_kv + kv) * row_bytes;
                memcpy((char *)compact_k_host + compact_off,
                       (const char *)key_host + raw_off, row_bytes);
                memcpy((char *)compact_v_host + compact_off,
                       (const char *)value_host + raw_off, row_bytes);
            }
        }
        if (!ds4_gpu_tensor_write(qt, 0u, q_host, q_bytes) ||
            !ds4_gpu_tensor_write(keyt, 0u, key_host, kv_bytes) ||
            !ds4_gpu_tensor_write(valuet, 0u, value_host, kv_bytes) ||
            !ds4_gpu_tensor_write(compact_kt, 0u, compact_k_host,
                                  compact_bytes) ||
            !ds4_gpu_tensor_write(compact_vt, 0u, compact_v_host,
                                  compact_bytes) ||
            !ds4_gpu_tensor_write(selectedt, 0u, sel_host,
                                  (uint64_t)n_selected * sizeof(uint32_t))) {
            free(sel_host);
            ok = 0;
            goto splitk_case_cleanup;
        }
        free(sel_host);
        sel_host = NULL;

        const int total = N_ITER + N_WARMUP;
        const uint32_t pairs_per_split = 5u * (uint32_t)total;
        iq4_timestamp_pool timestamps = {0};
        if (!iq4_timestamp_pool_init(
                &timestamps, (uint32_t)n_splits_vals * pairs_per_split)) {
            ok = 0;
            goto splitk_case_cleanup;
        }
        double *tiled_gpu = calloc((size_t)n_splits_vals * N_ITER,
                                   sizeof(double));
        double *splitk_gpu = calloc((size_t)n_splits_vals * N_ITER,
                                    sizeof(double));
        double *gtiled_gpu = calloc((size_t)n_splits_vals * N_ITER,
                                    sizeof(double));
        double *gsplitk_gpu = calloc((size_t)n_splits_vals * N_ITER,
                                     sizeof(double));
        double *rawk_gpu = calloc((size_t)n_splits_vals * N_ITER,
                                  sizeof(double));
        if (!tiled_gpu || !splitk_gpu || !gtiled_gpu || !gsplitk_gpu ||
            !rawk_gpu) {
            free(tiled_gpu); free(splitk_gpu);
            free(gtiled_gpu); free(gsplitk_gpu); free(rawk_gpu);
            iq4_timestamp_pool_destroy(&timestamps);
            ok = 0;
            goto splitk_case_cleanup;
        }

        for (int sv = 0; sv < n_splits_vals && ok; sv++) {
            const uint32_t n_splits = splits[sv];
            double *tiled_s = tiled_gpu + (size_t)sv * N_ITER;
            double *splitk_s = splitk_gpu + (size_t)sv * N_ITER;
            double *gtiled_s = gtiled_gpu + (size_t)sv * N_ITER;
            double *gsplitk_s = gsplitk_gpu + (size_t)sv * N_ITER;
            double *rawk_s = rawk_gpu + (size_t)sv * N_ITER;
            for (int it = 0; it < total && ok; it++) {
                const uint32_t sample = it >= N_WARMUP
                    ? (uint32_t)(it - N_WARMUP) : 0u;
                for (uint32_t variant = 0u; variant < 5u; variant++) {
                    const uint32_t pair =
                        ((uint32_t)sv * 5u + variant) * (uint32_t)total +
                        (uint32_t)it;
                    int dispatched = 0;
                    const int began = ds4_gpu_begin_commands();
                    VkCommandBuffer cb = ds4_vk_target_cb();
                    if (began && cb) {
                        vkCmdWriteTimestamp2(cb,
                            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            timestamps.pool, pair * 2u);
                        if (variant == 0u) {
                            dispatched =
                                ds4_gpu_qwen_attention_indexed_tiled_compact_tensor(
                                    tiledt, qt, compact_kt, compact_vt,
                                    n_selected, n_head, n_head_kv, head_dim);
                        } else if (variant == 1u) {
                            dispatched =
                                ds4_gpu_qwen_attention_indexed_tiled_compact_splitk_tensor(
                                    split_ot, split_mlt, qt, compact_kt,
                                    compact_vt, n_selected, n_head,
                                    n_head_kv, head_dim, n_splits);
                            if (dispatched)
                                dispatched =
                                    ds4_gpu_qwen_attention_indexed_tiled_compact_splitk_reduce_tensor(
                                        splitkt, split_ot, split_mlt,
                                        n_head, n_splits, head_dim);
                        } else if (variant == 2u) {
                            dispatched =
                                ds4_gpu_qwen_attention_selected_kv_gather_tensor(
                                    compact_kt, compact_vt, keyt, valuet,
                                    selectedt, n_selected, n_head_kv,
                                    head_dim);
                            if (dispatched)
                                dispatched =
                                    ds4_gpu_qwen_attention_indexed_tiled_compact_tensor(
                                        tiledt, qt, compact_kt, compact_vt,
                                        n_selected, n_head, n_head_kv,
                                        head_dim);
                        } else if (variant == 3u) {
                            dispatched =
                                ds4_gpu_qwen_attention_selected_kv_gather_tensor(
                                    compact_kt, compact_vt, keyt, valuet,
                                    selectedt, n_selected, n_head_kv,
                                    head_dim);
                            if (dispatched)
                                dispatched =
                                    ds4_gpu_qwen_attention_indexed_tiled_compact_splitk_tensor(
                                        split_ot, split_mlt, qt, compact_kt,
                                        compact_vt, n_selected, n_head,
                                        n_head_kv, head_dim, n_splits);
                            if (dispatched)
                                dispatched =
                                    ds4_gpu_qwen_attention_indexed_tiled_compact_splitk_reduce_tensor(
                                        splitkt, split_ot, split_mlt,
                                        n_head, n_splits, head_dim);
                        } else {
                            dispatched =
                                ds4_gpu_qwen_attention_indexed_tiled_raw_splitk_tensor(
                                    split_ot, split_mlt, qt, keyt, valuet,
                                    selectedt, n_selected, n_head,
                                    n_head_kv, head_dim, n_splits, 0u,
                                    n_head_kv);
                            if (dispatched)
                                dispatched =
                                    ds4_gpu_qwen_attention_indexed_tiled_compact_splitk_reduce_tensor(
                                        rawt, split_ot, split_mlt,
                                        n_head, n_splits, head_dim);
                        }
                        vkCmdWriteTimestamp2(cb,
                            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            timestamps.pool, pair * 2u + 1u);
                    }
                    const int ended = began ? ds4_gpu_end_commands() : 0;
                    double gpu_ms = 0.0;
                    if (!began || !cb || !dispatched || !ended ||
                        !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                        ok = 0;
                        break;
                    }
                    if (it >= N_WARMUP) {
                        if (variant == 0u) tiled_s[sample] = gpu_ms;
                        else if (variant == 1u) splitk_s[sample] = gpu_ms;
                        else if (variant == 2u) gtiled_s[sample] = gpu_ms;
                        else if (variant == 3u) gsplitk_s[sample] = gpu_ms;
                        else rawk_s[sample] = gpu_ms;
                    }
                }
            }

            /* Correctness for this split value: F32 delta vs the bit-exact
             * baseline, then the delta after the production F16 round (what
             * the rest of the model actually consumes). */
            double max_abs = 0.0, rms = 0.0;
            uint64_t nonfinite = 0u;
            uint64_t f16_mismatch = 0u;
            double f16_max_delta = 0.0;
            uint64_t raw_mismatch = 0u;
            double raw_max_delta = 0.0;
            float *raw_host = calloc((size_t)q_elems, sizeof(float));
            if (!raw_host) ok = 0;
            if (ok && (!ds4_gpu_tensor_read(tiledt, 0u, tiled_host, q_bytes) ||
                       !ds4_gpu_tensor_read(splitkt, 0u, splitk_host,
                                            q_bytes) ||
                       !ds4_gpu_tensor_read(rawt, 0u, raw_host, q_bytes))) {
                ok = 0;
            }
            /* The raw path only changes the tile source (raw + selected[]
             * instead of the pre-gathered compact scratch), so its output
             * must be bit-identical to the gather+split-K reference. */
            for (uint64_t i = 0u; ok && i < q_elems; i++) {
                if (raw_host[i] != splitk_host[i]) {
                    raw_mismatch++;
                    const double d = fabs((double)raw_host[i] -
                                          (double)splitk_host[i]);
                    if (d > raw_max_delta) raw_max_delta = d;
                }
            }
            free(raw_host);
            for (uint64_t i = 0u; ok && i < q_elems; i++) {
                if (!isfinite(tiled_host[i]) || !isfinite(splitk_host[i]))
                    nonfinite++;
                const double d = (double)tiled_host[i] - splitk_host[i];
                if (fabs(d) > max_abs) max_abs = fabs(d);
                rms += d * d;
            }
            if (ok) rms = sqrt(rms / (double)q_elems);
            if (ok) {
                const int began = ds4_gpu_begin_commands();
                int rounded = began ?
                    (ds4_gpu_qwen_f16_round_tensor(
                         tiledt, tiledt, (uint32_t)q_elems) != 0 &&
                     ds4_gpu_qwen_f16_round_tensor(
                         splitkt, splitkt, (uint32_t)q_elems) != 0) : 0;
                if (began && ds4_gpu_commands_active() &&
                    !ds4_gpu_end_commands())
                    rounded = 0;
                if (!rounded ||
                    !ds4_gpu_tensor_read(tiledt, 0u, tiled_host, q_bytes) ||
                    !ds4_gpu_tensor_read(splitkt, 0u, splitk_host, q_bytes))
                    ok = 0;
            }
            for (uint64_t i = 0u; ok && i < q_elems; i++) {
                if (tiled_host[i] != splitk_host[i]) {
                    f16_mismatch++;
                    const double d = fabs((double)tiled_host[i] -
                                          (double)splitk_host[i]);
                    if (d > f16_max_delta) f16_max_delta = d;
                }
            }
            if (max_abs != 0.0) all_exact = 0;
            if (max_abs > worst_abs) worst_abs = max_abs;
            if (rms > worst_rms) worst_rms = rms;
            if (raw_max_delta != 0.0) raw_all_exact = 0;
            if (raw_max_delta > worst_raw_delta)
                worst_raw_delta = raw_max_delta;
            {
                const sample_summary tg = summarize_samples(
                    tiled_gpu + (size_t)sv * N_ITER, N_ITER);
                const sample_summary sg = summarize_samples(
                    splitk_gpu + (size_t)sv * N_ITER, N_ITER);
                const sample_summary gtg = summarize_samples(
                    gtiled_gpu + (size_t)sv * N_ITER, N_ITER);
                const sample_summary gsg = summarize_samples(
                    gsplitk_gpu + (size_t)sv * N_ITER, N_ITER);
                const sample_summary rk = summarize_samples(
                    rawk_gpu + (size_t)sv * N_ITER, N_ITER);
                printf("QSA_SPLITK selected=%u splits=%u raw_rows=%u "
                       "tiled_p50_ms=%.6f tiled_p95_ms=%.6f "
                       "splitk_p50_ms=%.6f splitk_p95_ms=%.6f "
                       "body_speedup=%.6f gather_tiled_p50_ms=%.6f "
                       "gather_splitk_p50_ms=%.6f combined_speedup=%.6f "
                       "raw_p50_ms=%.6f raw_p95_ms=%.6f "
                       "direct_speedup=%.6f "
                       "raw_mismatch=%llu/%llu raw_max_delta=%.9g "
                       "max_abs=%.9g rms=%.9g nonfinite=%llu "
                       "f16_mismatch=%llu/%llu f16_max_delta=%.9g\n",
                       n_selected, splits[sv], raw_rows, tg.p50, tg.p95,
                       sg.p50, sg.p95,
                       sg.p50 > 0.0 ? tg.p50 / sg.p50 : 0.0,
                       gtg.p50, gsg.p50,
                       gsg.p50 > 0.0 ? gtg.p50 / gsg.p50 : 0.0,
                       rk.p50, rk.p95,
                       rk.p50 > 0.0 ? gsg.p50 / rk.p50 : 0.0,
                       (unsigned long long)raw_mismatch,
                       (unsigned long long)q_elems, raw_max_delta,
                       max_abs, rms, (unsigned long long)nonfinite,
                       (unsigned long long)f16_mismatch,
                       (unsigned long long)q_elems, f16_max_delta);
            }
        }
        iq4_timestamp_pool_destroy(&timestamps);
        free(tiled_gpu); free(splitk_gpu);
        free(gtiled_gpu); free(gsplitk_gpu); free(rawk_gpu);

splitk_case_cleanup:
        ds4_gpu_tensor_free(selectedt);
        ds4_gpu_tensor_free(split_mlt);
        ds4_gpu_tensor_free(split_ot);
        ds4_gpu_tensor_free(rawt);
        ds4_gpu_tensor_free(splitkt);
        ds4_gpu_tensor_free(tiledt);
        ds4_gpu_tensor_free(compact_vt);
        ds4_gpu_tensor_free(compact_kt);
        ds4_gpu_tensor_free(valuet);
        ds4_gpu_tensor_free(keyt);
        ds4_gpu_tensor_free(qt);
        free(splitk_host); free(tiled_host);
        free(compact_v_host); free(compact_k_host);
        free(value_host); free(key_host);
    }
    printf("QSA_SPLITK_SUMMARY exact_all=%s worst_max_abs=%.9g "
           "worst_rms=%.9g raw_exact_all=%s worst_raw_delta=%.9g\n",
           all_exact ? "yes" : "no", worst_abs, worst_rms,
           raw_all_exact ? "yes" : "no", worst_raw_delta);
    qsa_compact_free_cases(cases, n_cases);
    free(q_host);
    return ok;
}

/* Item C exact-shape probe: GDN causal convolution with the legacy
 * one-workgroup-per-channel geometry versus the wide 128-lane geometry.
 * Both pipelines run the same per-channel arithmetic, so the output and the
 * committed history must be byte-identical; timestamps bracket the same
 * ds4_vk_dispatch call for both variants. */
typedef struct {
    uint64_t qkv, conv1d, history, out;
    uint32_t channels, n_tokens, conv_kernel, dilation, history_tokens;
    uint32_t qk_channels;
    uint32_t plane_tokens;
} gdn_conv_direct_pc;

static int gdn_conv_direct_dispatch(VkPipeline pipeline, void *model,
                                    ds4_gpu_tensor *out,
                                    ds4_gpu_tensor *history,
                                    ds4_gpu_tensor *qkv,
                                    uint32_t channels, uint32_t n_tokens,
                                    uint32_t conv_kernel, uint32_t dilation,
                                    uint32_t history_tokens,
                                    uint32_t qk_channels,
                                    uint32_t plane_tokens, int wide) {
    if (!pipeline || !model || !out || !history || !qkv) return 0;
    gdn_conv_direct_pc pc = {
        .qkv = ds4_vk_addr_of(ds4_gpu_tensor_contents(qkv)),
        .conv1d = ds4_vk_addr_of(model),
        .history = ds4_vk_addr_of(ds4_gpu_tensor_contents(history)),
        .out = ds4_vk_addr_of(ds4_gpu_tensor_contents(out)),
        .channels = channels,
        .n_tokens = n_tokens,
        .conv_kernel = conv_kernel,
        .dilation = dilation,
        .history_tokens = history_tokens,
        .qk_channels = qk_channels,
        .plane_tokens = plane_tokens,
    };
    if (!pc.qkv || !pc.conv1d || !pc.history || !pc.out) return 0;
    const uint32_t groups = wide ? (channels + 127u) / 128u : channels;
    return ds4_vk_dispatch(pipeline, &pc, sizeof(pc), groups, 1, 1);
}

static int bench_gdn_conv_geometry(void) {
    enum { MAX_CHANNELS = 10240, MAX_TOKENS = 8, KERNEL = 4, HISTORY = 3,
           QK_CHANNELS = 2048 };
    static const struct {
        const char *label;
        uint32_t channels, n_tokens, qk_channels, plane_tokens;
    } shapes[] = {
        { "decode_10240", 10240u, 1u, 0u, 1u },
        { "decode_2560_ple", 2560u, 1u, 0u, 1u },
        { "planar_10240_t8", 10240u, 8u, QK_CHANNELS, 8u },
    };
    const size_t n_shapes = sizeof(shapes) / sizeof(shapes[0]);
    const uint64_t max_bytes =
        (uint64_t)MAX_TOKENS * MAX_CHANNELS * sizeof(float);
    const uint64_t max_hist_bytes =
        (uint64_t)HISTORY * MAX_CHANNELS * sizeof(float);
    const uint64_t max_model_bytes =
        (uint64_t)MAX_CHANNELS * KERNEL * sizeof(float);
    void *model = NULL;
    ds4_gpu_tensor *qkv = NULL, *base_hist = NULL, *wide_hist = NULL;
    ds4_gpu_tensor *base_out = NULL, *wide_out = NULL;
    float *base_host = NULL, *wide_host = NULL;
    float *base_hist_host = NULL, *wide_hist_host = NULL;
    int ok = 1;

    VkPipeline base = ds4_vk_pipeline_get_named(
        vk_gdn_conv_decode_spv, vk_gdn_conv_decode_spv_len, NULL,
        "GDN_CONV_BASE_REAL_SHAPE");
    VkPipeline wide = ds4_vk_pipeline_get_named(
        vk_gdn_conv_decode_wide_spv, vk_gdn_conv_decode_wide_spv_len, NULL,
        "GDN_CONV_WIDE_REAL_SHAPE");
    if (!base || !wide) {
        fprintf(stderr, "GDN conv bench: pipeline creation failed\n");
        return 0;
    }
    if (posix_memalign(&model, 4096u, (size_t)max_model_bytes) != 0 ||
        !model) {
        fprintf(stderr, "GDN conv bench: model allocation failed\n");
        return 0;
    }
    for (uint32_t c = 0u; c < MAX_CHANNELS; c++)
        for (uint32_t tap = 0u; tap < KERNEL; tap++)
            ((float *)model)[c * KERNEL + tap] =
                0.08f * sinf((float)(c * KERNEL + tap) * 0.17f);
    if (!ds4_gpu_set_model_map(model, max_model_bytes)) {
        fprintf(stderr, "GDN conv bench: model registration failed\n");
        free(model);
        return 0;
    }
    qkv = ds4_gpu_tensor_alloc(max_bytes);
    base_hist = ds4_gpu_tensor_alloc(max_hist_bytes);
    wide_hist = ds4_gpu_tensor_alloc(max_hist_bytes);
    base_out = ds4_gpu_tensor_alloc(max_bytes);
    wide_out = ds4_gpu_tensor_alloc(max_bytes);
    base_host = calloc((size_t)(max_bytes / sizeof(float)), sizeof(float));
    wide_host = calloc((size_t)(max_bytes / sizeof(float)), sizeof(float));
    base_hist_host = calloc((size_t)(max_hist_bytes / sizeof(float)),
                            sizeof(float));
    wide_hist_host = calloc((size_t)(max_hist_bytes / sizeof(float)),
                            sizeof(float));
    if (!qkv || !base_hist || !wide_hist || !base_out || !wide_out ||
        !base_host || !wide_host || !base_hist_host || !wide_hist_host) {
        fprintf(stderr, "GDN conv bench: tensor allocation failed\n");
        ok = 0;
        goto cleanup;
    }

    for (size_t si = 0u; si < n_shapes && ok; si++) {
        const uint32_t channels = shapes[si].channels;
        const uint32_t n_tokens = shapes[si].n_tokens;
        const uint32_t qk_channels = shapes[si].qk_channels;
        const uint32_t plane_tokens = shapes[si].plane_tokens;
        const uint64_t qkv_bytes =
            (uint64_t)n_tokens * channels * sizeof(float);
        const uint64_t hist_bytes =
            (uint64_t)HISTORY * channels * sizeof(float);
        const uint64_t out_bytes = qk_channels != 0u
            ? (uint64_t)plane_tokens * channels * sizeof(float)
            : qkv_bytes;
        const uint32_t out_elems = (uint32_t)(out_bytes / sizeof(float));
        const uint32_t hist_elems = (uint32_t)(hist_bytes / sizeof(float));
        float *qh = ds4_gpu_tensor_contents(qkv);
        float *bh = ds4_gpu_tensor_contents(base_hist);
        float *wh = ds4_gpu_tensor_contents(wide_hist);
        const int total = N_ITER + N_WARMUP;
        iq4_timestamp_pool timestamps = {0};
        double *base_gpu = calloc((size_t)N_ITER, sizeof(double));
        double *wide_gpu = calloc((size_t)N_ITER, sizeof(double));
        if (!base_gpu || !wide_gpu) {
            free(base_gpu);
            free(wide_gpu);
            ok = 0;
            break;
        }
        for (uint64_t i = 0u; i < (uint64_t)n_tokens * channels; i++)
            qh[i] = 0.23f * cosf((float)i * 0.031f - 0.2f);
        for (uint64_t i = 0u; i < (uint64_t)HISTORY * channels; i++) {
            const float v = 0.19f * sinf((float)i * 0.047f + 0.11f);
            bh[i] = v;
            wh[i] = v;
        }
        if (!ds4_gpu_tensor_write(qkv, 0u, qh, qkv_bytes) ||
            !ds4_gpu_tensor_write(base_hist, 0u, bh, hist_bytes) ||
            !ds4_gpu_tensor_write(wide_hist, 0u, wh, hist_bytes) ||
            !iq4_timestamp_pool_init(&timestamps, (uint32_t)(2 * total))) {
            fprintf(stderr, "GDN conv bench: setup failed for %s\n",
                    shapes[si].label);
            free(base_gpu);
            free(wide_gpu);
            ok = 0;
            break;
        }
        for (int it = 0; it < total && ok; it++) {
            const uint32_t sample = it >= N_WARMUP
                ? (uint32_t)(it - N_WARMUP) : 0u;
            for (uint32_t variant = 0u; variant < 2u; variant++) {
                const uint32_t pair = variant == 0u
                    ? (uint32_t)it : (uint32_t)(total + it);
                const int began = ds4_gpu_begin_commands();
                VkCommandBuffer cb = ds4_vk_target_cb();
                int dispatched = 0;
                if (began && cb) {
                    vkCmdWriteTimestamp2(cb,
                        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                        timestamps.pool, pair * 2u);
                    dispatched = gdn_conv_direct_dispatch(
                        variant == 0u ? base : wide, model,
                        variant == 0u ? base_out : wide_out,
                        variant == 0u ? base_hist : wide_hist,
                        qkv, channels, n_tokens, KERNEL, 1u, HISTORY,
                        qk_channels, plane_tokens, variant != 0u);
                    vkCmdWriteTimestamp2(cb,
                        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                        timestamps.pool, pair * 2u + 1u);
                }
                const int ended = began ? ds4_gpu_end_commands() : 0;
                double gpu_ms = 0.0;
                if (!began || !cb || !dispatched || !ended ||
                    !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                    fprintf(stderr,
                            "GDN conv bench: dispatch failed %s "
                            "variant=%u iter=%d\n",
                            shapes[si].label, variant, it);
                    ok = 0;
                    break;
                }
                if (it >= N_WARMUP) {
                    if (variant == 0u) base_gpu[sample] = gpu_ms;
                    else wide_gpu[sample] = gpu_ms;
                }
            }
        }
        iq4_timestamp_pool_destroy(&timestamps);

        /* Bit-exact witness from identical initial state: the timing loop
         * evolved the histories, so reset both and dispatch one pair. */
        uint64_t mismatch = 0u, hist_mismatch = 0u;
        double max_delta = 0.0, hist_max_delta = 0.0;
        if (ok) {
            for (uint64_t i = 0u; i < (uint64_t)HISTORY * channels; i++) {
                const float v = 0.19f * sinf((float)i * 0.047f + 0.11f);
                bh[i] = v;
                wh[i] = v;
            }
            const int began = ds4_gpu_begin_commands();
            int d1 = began && gdn_conv_direct_dispatch(
                base, model, base_out, base_hist, qkv, channels, n_tokens,
                KERNEL, 1u, HISTORY, qk_channels, plane_tokens, 0);
            int d2 = d1 && gdn_conv_direct_dispatch(
                wide, model, wide_out, wide_hist, qkv, channels, n_tokens,
                KERNEL, 1u, HISTORY, qk_channels, plane_tokens, 1);
            const int ended = began ? ds4_gpu_end_commands() : 0;
            if (!d1 || !d2 || !ended ||
                !ds4_gpu_tensor_read(base_out, 0u, base_host, out_bytes) ||
                !ds4_gpu_tensor_read(wide_out, 0u, wide_host, out_bytes) ||
                !ds4_gpu_tensor_read(base_hist, 0u, base_hist_host,
                                     hist_bytes) ||
                !ds4_gpu_tensor_read(wide_hist, 0u, wide_hist_host,
                                     hist_bytes)) {
                fprintf(stderr,
                        "GDN conv bench: witness dispatch failed for %s\n",
                        shapes[si].label);
                ok = 0;
            }
        }
        if (ok) {
            for (uint32_t i = 0u; i < out_elems; i++) {
                if (memcmp(&base_host[i], &wide_host[i], sizeof(float)) != 0) {
                    mismatch++;
                    const double d = fabs((double)base_host[i] -
                                          (double)wide_host[i]);
                    if (d > max_delta) max_delta = d;
                }
            }
            for (uint32_t i = 0u; i < hist_elems; i++) {
                if (memcmp(&base_hist_host[i], &wide_hist_host[i],
                           sizeof(float)) != 0) {
                    hist_mismatch++;
                    const double d = fabs((double)base_hist_host[i] -
                                          (double)wide_hist_host[i]);
                    if (d > hist_max_delta) hist_max_delta = d;
                }
            }
            const sample_summary bg = summarize_samples(base_gpu, N_ITER);
            const sample_summary wg = summarize_samples(wide_gpu, N_ITER);
            printf("GDN_CONV_GEOMETRY shape=%s channels=%u tokens=%u "
                   "qk_channels=%u plane_tokens=%u "
                   "base_grid=%u wide_grid=%u "
                   "base_p50_ms=%.6f base_p95_ms=%.6f "
                   "wide_p50_ms=%.6f wide_p95_ms=%.6f speedup=%.6f "
                   "out_mismatch=%llu/%u hist_mismatch=%llu/%u "
                   "out_max_delta=%.9g hist_max_delta=%.9g "
                   "timestamp_period_ns=%.3f\n",
                   shapes[si].label, channels, n_tokens, qk_channels,
                   plane_tokens, channels, (channels + 127u) / 128u,
                   bg.p50, bg.p95, wg.p50, wg.p95,
                   wg.p50 > 0.0 ? bg.p50 / wg.p50 : 0.0,
                   (unsigned long long)mismatch, out_elems,
                   (unsigned long long)hist_mismatch, hist_elems,
                   max_delta, hist_max_delta,
                   (double)timestamps.period_ns);
        }
        free(base_gpu);
        free(wide_gpu);
    }

cleanup:
    free(base_host);
    free(wide_host);
    free(base_hist_host);
    free(wide_hist_host);
    ds4_gpu_tensor_free(wide_out);
    ds4_gpu_tensor_free(base_out);
    ds4_gpu_tensor_free(wide_hist);
    ds4_gpu_tensor_free(base_hist);
    ds4_gpu_tensor_free(qkv);
    free(model);
    return ok;
}

/* Item B (HC norm/tail) exact-shape probe: replay the resident M=1 HC mixer
 * stage sequence with one GPU timestamp pair per stage.  It isolates the
 * RMSNorm, both Q8_0 activation reconstructs, both Q8_0 matvecs, the reduce
 * and the F32 inject so geometry work targets the real cost.  The stage
 * order and wrappers are the production ones. */
typedef struct {
    ds4_gpu_tensor *residual, *norm, *norm_q, *low, *low_act, *low_q;
    ds4_gpu_tensor *up, *mixed, *inject;
} hc_mixer_tensors;

static int hc_mixer_dispatch(const hc_mixer_tensors *t, void *model,
                             uint64_t model_bytes, uint64_t norm_off,
                             uint64_t down_off, uint64_t up_off,
                             uint64_t inject_off) {
    enum { N_EMBD = 2560, N_HC = 4, HC_DIM = 10240, LOW_RANK = 320 };
    int ok = 1;
    if (ok)
        ok = ds4_gpu_rms_norm_weight_full_rows_tensor(
                 t->norm, t->residual, model, model_bytes, norm_off,
                 N_EMBD, N_HC, 1.0e-6f) != 0;
    if (ok)
        ok = ds4_gpu_qwen_q8_reconstruct_tensor(
                 t->norm_q, t->norm, HC_DIM) != 0;
    if (ok)
        ok = ds4_gpu_matmul_q8_0_tensor(
                 t->low, model, model_bytes, down_off, HC_DIM, LOW_RANK,
                 t->norm_q, 1) != 0;
    if (ok)
        ok = ds4_gpu_qwen_hc_silu_scale_tensor(
                 t->low_act, t->low, LOW_RANK,
                 1.0f / (float)N_HC) != 0;
    if (ok)
        ok = ds4_gpu_qwen_q8_reconstruct_tensor(
                 t->low_q, t->low_act, LOW_RANK) != 0;
    if (ok)
        ok = ds4_gpu_matmul_q8_0_tensor(
                 t->up, model, model_bytes, up_off, LOW_RANK, HC_DIM,
                 t->low_q, 1) != 0;
    if (ok)
        ok = ds4_gpu_qwen_hc_reduce_tensor(
                 t->mixed, t->norm, t->up, N_EMBD, N_HC) != 0;
    if (ok)
        ok = ds4_gpu_matmul_f32_tensor(
                 t->inject, model, model_bytes, inject_off, HC_DIM, N_HC,
                 t->norm, 1) != 0;
    return ok;
}

static void hc_mixer_fill_q8(uint8_t *dst, uint32_t in_dim,
                             uint32_t out_dim, uint32_t seed) {
    const uint32_t blocks = in_dim / 32u;
    for (uint32_t row = 0u; row < out_dim; row++) {
        uint8_t *p = dst + (uint64_t)row * blocks * 34u;
        for (uint32_t b = 0u; b < blocks; b++, p += 34u) {
            p[0] = 0x00u;
            p[1] = 0x3cu; /* f16 scale = 1 */
            for (uint32_t i = 0u; i < 32u; i++) {
                const int q = (int)((row * 13u + b * 7u + i * 3u + seed) %
                                    31u) - 15;
                p[2u + i] = (uint8_t)(int8_t)q;
            }
        }
    }
}

static void hc_mixer_fill_f32(float *dst, uint32_t count, uint32_t seed) {
    for (uint32_t i = 0u; i < count; i++)
        dst[i] = 0.001f * sinf((float)(i + seed) * 0.013f);
}

static void hc_mixer_set_env(const char *name, int on) {
    setenv(name, on ? "1" : "0", 1);
}

static int bench_hc_mixer(void) {
    enum { N_EMBD = 2560, N_HC = 4, HC_DIM = 10240, LOW_RANK = 320,
           STAGES = 8, WHOLE = 0 };
    static const char *stage_names[STAGES] = {
        "rms", "recon_norm", "down", "silu", "recon_low", "up",
        "reduce", "inject"
    };
    const uint64_t norm_bytes = (uint64_t)HC_DIM * sizeof(float);
    const uint64_t down_bytes = (uint64_t)LOW_RANK * (HC_DIM / 32u) * 34u;
    const uint64_t up_bytes = (uint64_t)HC_DIM * (LOW_RANK / 32u) * 34u;
    const uint64_t inject_bytes = (uint64_t)N_HC * HC_DIM * sizeof(float);
    const uint64_t norm_off = 0u;
    const uint64_t down_off = (norm_off + norm_bytes + 4095u) & ~4095ull;
    const uint64_t up_off = (down_off + down_bytes + 4095u) & ~4095ull;
    const uint64_t inject_off = (up_off + up_bytes + 4095u) & ~4095ull;
    const uint64_t model_bytes = inject_off + inject_bytes;
    const uint64_t hc_bytes = (uint64_t)HC_DIM * sizeof(float);
    const uint64_t low_bytes = (uint64_t)LOW_RANK * sizeof(float);
    const uint64_t mixed_bytes = (uint64_t)N_EMBD * sizeof(float);
    const int total = N_ITER + N_WARMUP;
    const uint32_t n_variants = 4u;
    void *model = NULL;
    hc_mixer_tensors t = {0};
    iq4_timestamp_pool timestamps = {0};
    double *stage_gpu = calloc((size_t)n_variants * STAGES * N_ITER,
                               sizeof(double));
    double *whole_gpu = calloc((size_t)n_variants * N_ITER, sizeof(double));
    float *inject_snap = calloc((size_t)n_variants * N_HC, sizeof(float));
    float *mixed_snap = calloc((size_t)n_variants * N_EMBD, sizeof(float));
    int ok = 1;

    if (posix_memalign(&model, 4096u, (size_t)model_bytes) != 0 || !model) {
        fprintf(stderr, "HC mixer bench: model allocation failed\n");
        free(stage_gpu);
        free(whole_gpu);
        free(inject_snap);
        free(mixed_snap);
        return 0;
    }
    memset(model, 0, (size_t)model_bytes);
    hc_mixer_fill_f32((float *)((char *)model + norm_off), HC_DIM, 1u);
    hc_mixer_fill_q8((uint8_t *)model + down_off, HC_DIM, LOW_RANK, 3u);
    hc_mixer_fill_q8((uint8_t *)model + up_off, LOW_RANK, HC_DIM, 5u);
    hc_mixer_fill_f32((float *)((char *)model + inject_off),
                      (uint32_t)(inject_bytes / sizeof(float)), 7u);
    if (!ds4_gpu_set_model_map(model, model_bytes)) {
        fprintf(stderr, "HC mixer bench: model registration failed\n");
        free(model);
        free(stage_gpu);
        free(whole_gpu);
        free(inject_snap);
        free(mixed_snap);
        return 0;
    }
    t.residual = ds4_gpu_tensor_alloc(hc_bytes);
    t.norm = ds4_gpu_tensor_alloc(hc_bytes);
    t.norm_q = ds4_gpu_tensor_alloc(hc_bytes);
    t.low = ds4_gpu_tensor_alloc(low_bytes);
    t.low_act = ds4_gpu_tensor_alloc(low_bytes);
    t.low_q = ds4_gpu_tensor_alloc(low_bytes);
    t.up = ds4_gpu_tensor_alloc(hc_bytes);
    t.mixed = ds4_gpu_tensor_alloc(mixed_bytes);
    t.inject = ds4_gpu_tensor_alloc((uint64_t)N_HC * sizeof(float));
    if (!t.residual || !t.norm || !t.norm_q || !t.low || !t.low_act ||
        !t.low_q || !t.up || !t.mixed || !t.inject ||
        !stage_gpu || !whole_gpu || !inject_snap || !mixed_snap) {
        fprintf(stderr, "HC mixer bench: tensor allocation failed\n");
        ok = 0;
        goto cleanup;
    }
    hc_mixer_fill_f32(ds4_gpu_tensor_contents(t.residual), HC_DIM, 11u);
    ds4_vk_note_host_write();
    if (!iq4_timestamp_pool_init(
            &timestamps, (uint32_t)(n_variants * (STAGES + 1) * total))) {
        fprintf(stderr, "HC mixer bench: timestamp pool failed\n");
        ok = 0;
        goto cleanup;
    }
    for (uint32_t variant = 0u; variant < n_variants && ok; variant++) {
        hc_mixer_set_env("DS4_QWEN_HC_WIDE_NORM", (variant & 1u) != 0u);
        hc_mixer_set_env("DS4_QWEN_HC_WIDE_INJECT", (variant & 2u) != 0u);
        for (int it = 0; it < total && ok; it++) {
        const uint32_t sample = it >= N_WARMUP
            ? (uint32_t)(it - N_WARMUP) : 0u;
        const uint32_t base_pair =
            (variant * (uint32_t)total + (uint32_t)it) * (STAGES + 1u);
        const int began = ds4_gpu_begin_commands();
        VkCommandBuffer cb = ds4_vk_target_cb();
        int dispatched = 0;
        if (began && cb) {
            vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                 timestamps.pool, (base_pair + WHOLE) * 2u);
            dispatched = ds4_gpu_rms_norm_weight_full_rows_tensor(
                             t.norm, t.residual, model, model_bytes, norm_off,
                             N_EMBD, N_HC, 1.0e-6f) != 0;
            vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                 timestamps.pool,
                                 (base_pair + 1u) * 2u);
            if (dispatched)
                dispatched = ds4_gpu_qwen_q8_reconstruct_tensor(
                                 t.norm_q, t.norm, HC_DIM) != 0;
            vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                 timestamps.pool,
                                 (base_pair + 2u) * 2u);
            if (dispatched)
                dispatched = ds4_gpu_matmul_q8_0_tensor(
                                 t.low, model, model_bytes, down_off,
                                 HC_DIM, LOW_RANK, t.norm_q, 1) != 0;
            vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                 timestamps.pool,
                                 (base_pair + 3u) * 2u);
            if (dispatched)
                dispatched = ds4_gpu_qwen_hc_silu_scale_tensor(
                                 t.low_act, t.low, LOW_RANK,
                                 1.0f / (float)N_HC) != 0;
            vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                 timestamps.pool,
                                 (base_pair + 4u) * 2u);
            if (dispatched)
                dispatched = ds4_gpu_qwen_q8_reconstruct_tensor(
                                 t.low_q, t.low_act, LOW_RANK) != 0;
            vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                 timestamps.pool,
                                 (base_pair + 5u) * 2u);
            if (dispatched)
                dispatched = ds4_gpu_matmul_q8_0_tensor(
                                 t.up, model, model_bytes, up_off,
                                 LOW_RANK, HC_DIM, t.low_q, 1) != 0;
            vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                 timestamps.pool,
                                 (base_pair + 6u) * 2u);
            if (dispatched)
                dispatched = ds4_gpu_qwen_hc_reduce_tensor(
                                 t.mixed, t.norm, t.up, N_EMBD, N_HC) != 0;
            vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                 timestamps.pool,
                                 (base_pair + 7u) * 2u);
            if (dispatched)
                dispatched = ds4_gpu_matmul_f32_tensor(
                                 t.inject, model, model_bytes, inject_off,
                                 HC_DIM, N_HC, t.norm, 1) != 0;
            vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                 timestamps.pool,
                                 (base_pair + STAGES) * 2u + 1u);
        }
        const int ended = began ? ds4_gpu_end_commands() : 0;
        if (!began || !cb || !dispatched || !ended) {
            fprintf(stderr, "HC mixer bench: dispatch failed variant=%u "
                            "iter=%d\n", variant, it);
            ok = 0;
            break;
        }
        double whole_ms = 0.0;
        if (!iq4_timestamp_read_queries(&timestamps,
                                        (base_pair + WHOLE) * 2u,
                                        (base_pair + STAGES) * 2u + 1u,
                                        &whole_ms)) {
            ok = 0;
            break;
        }
        if (it >= N_WARMUP)
            whole_gpu[(size_t)variant * N_ITER + sample] = whole_ms;
        for (uint32_t s = 0u; s < STAGES && ok; s++) {
            const uint32_t first = (base_pair + s) * 2u;
            const uint32_t last = s + 1u < STAGES
                ? (base_pair + s + 1u) * 2u
                : (base_pair + STAGES) * 2u + 1u;
            double ms = 0.0;
            if (!iq4_timestamp_read_queries(&timestamps, first, last, &ms)) {
                ok = 0;
                break;
            }
            if (it >= N_WARMUP)
                stage_gpu[((size_t)variant * STAGES + s) * N_ITER + sample] =
                    ms;
        }
        }
        if (ok &&
            (!ds4_gpu_tensor_read(t.inject, 0u,
                                  inject_snap + (size_t)variant * N_HC,
                                  (uint64_t)N_HC * sizeof(float)) ||
             !ds4_gpu_tensor_read(t.mixed, 0u,
                                  mixed_snap + (size_t)variant * N_EMBD,
                                  mixed_bytes)))
            ok = 0;
    }
    iq4_timestamp_pool_destroy(&timestamps);

    if (ok) {
        const sample_summary w0 = summarize_samples(whole_gpu, N_ITER);
        for (uint32_t v = 0u; v < n_variants; v++) {
            const sample_summary w = summarize_samples(
                whole_gpu + (size_t)v * N_ITER, N_ITER);
            double sum_p50 = 0.0;
            double inject_delta = 0.0, mixed_delta = 0.0;
            printf("HC_MIXER variant=%u whole_p50_ms=%.6f "
                   "whole_p95_ms=%.6f whole_speedup=%.6f\n",
                   v, w.p50, w.p95,
                   w.p50 > 0.0 ? w0.p50 / w.p50 : 0.0);
            for (uint32_t s = 0u; s < STAGES; s++) {
                const sample_summary ss = summarize_samples(
                    stage_gpu + ((size_t)v * STAGES + s) * N_ITER, N_ITER);
                sum_p50 += ss.p50;
                printf("HC_MIXER variant=%u stage=%s p50_ms=%.6f "
                       "p95_ms=%.6f\n",
                       v, stage_names[s], ss.p50, ss.p95);
            }
            for (uint32_t i = 0u; i < N_HC; i++)
                inject_delta = fmax(inject_delta,
                    fabs((double)inject_snap[(size_t)v * N_HC + i] -
                         (double)inject_snap[i]));
            for (uint32_t i = 0u; i < N_EMBD; i++)
                mixed_delta = fmax(mixed_delta,
                    fabs((double)mixed_snap[(size_t)v * N_EMBD + i] -
                         (double)mixed_snap[i]));
            printf("HC_MIXER variant=%u stage_sum_p50_ms=%.6f "
                   "inject_max_delta=%.9g mixed_max_delta=%.9g\n",
                   v, sum_p50, inject_delta, mixed_delta);
        }
    }

cleanup:
    ds4_gpu_tensor_free(t.inject);
    ds4_gpu_tensor_free(t.mixed);
    ds4_gpu_tensor_free(t.up);
    ds4_gpu_tensor_free(t.low_q);
    ds4_gpu_tensor_free(t.low_act);
    ds4_gpu_tensor_free(t.low);
    ds4_gpu_tensor_free(t.norm_q);
    ds4_gpu_tensor_free(t.norm);
    ds4_gpu_tensor_free(t.residual);
    free(stage_gpu);
    free(whole_gpu);
    free(inject_snap);
    free(mixed_snap);
    free(model);
    return ok;
}

static void shared_fill_q6k(uint8_t *dst, uint32_t in_dim,
                            uint32_t out_dim, uint32_t seed) {
    const uint32_t blocks = in_dim / 256u;
    for (uint32_t row = 0u; row < out_dim; row++) {
        uint8_t *p = dst + (uint64_t)row * blocks * 210u;
        for (uint32_t b = 0u; b < blocks; b++, p += 210u) {
            for (uint32_t i = 0u; i < 128u; i++)
                p[i] = (uint8_t)(0x11u + row * 13u + b * 7u + i * 37u +
                                 seed);
            for (uint32_t i = 0u; i < 64u; i++)
                p[128u + i] = (uint8_t)(0x03u + row * 5u + b * 11u +
                                        i * 19u + seed);
            for (uint32_t g = 0u; g < 16u; g++)
                p[192u + g] = (uint8_t)(int8_t)
                    (((row * 3u + b * 5u + g * 7u + seed) % 7u) - 3);
            const uint16_t d = 0x3c00u;
            memcpy(p + 208u, &d, sizeof(d));
        }
    }
}

/* Shared-expert gate/up contract probe at the exact decode shape
 * [2560 -> 640]: fused Q6_K x F32 SwiGLU (production reference) versus the
 * Q8_K activation chain (one quantize + two Q6_K x Q8_K matvecs + SwiGLU).
 * The Q8_K path is the projected fix for the ~28-31 GB/s F32 kernel; the
 * probe measures both and the resulting gate/up/mid deltas. */
static int bench_shared_q8k(void) {
    enum { IN_DIM = 2560, OUT_DIM = 640, BLOCKS = IN_DIM / 256 };
    const uint64_t row_bytes = (uint64_t)BLOCKS * 210u;
    const uint64_t wbytes = (uint64_t)OUT_DIM * row_bytes;
    const uint64_t xbytes = (uint64_t)IN_DIM * sizeof(float);
    const uint64_t obytes = (uint64_t)OUT_DIM * sizeof(float);
    const uint64_t q8k_bytes = (uint64_t)BLOCKS * 292u;
    const uint64_t gate_off = 0u;
    const uint64_t up_off = (gate_off + wbytes + 4095u) & ~4095ull;
    const uint64_t model_bytes = up_off + wbytes;
    const int total = N_ITER + N_WARMUP;
    void *model = NULL;
    ds4_gpu_tensor *x = NULL, *q8k = NULL;
    ds4_gpu_tensor *gate_ref = NULL, *up_ref = NULL, *mid_ref = NULL;
    ds4_gpu_tensor *gate_q = NULL, *up_q = NULL, *mid_q = NULL;
    iq4_timestamp_pool timestamps = {0};
    double *ref_gpu = calloc((size_t)N_ITER, sizeof(double));
    double *cand_gpu = calloc((size_t)N_ITER, sizeof(double));
    float *gr = NULL, *ur = NULL, *mr = NULL;
    float *gq = NULL, *uq = NULL, *mq = NULL;
    int ok = 1;

    if (posix_memalign(&model, 4096u, (size_t)model_bytes) != 0 || !model) {
        fprintf(stderr, "shared Q8K bench: model allocation failed\n");
        free(ref_gpu);
        free(cand_gpu);
        return 0;
    }
    memset(model, 0, (size_t)model_bytes);
    shared_fill_q6k((uint8_t *)model + gate_off, IN_DIM, OUT_DIM, 3u);
    shared_fill_q6k((uint8_t *)model + up_off, IN_DIM, OUT_DIM, 5u);
    if (!ds4_gpu_set_model_map(model, model_bytes)) {
        fprintf(stderr, "shared Q8K bench: model registration failed\n");
        free(model);
        free(ref_gpu);
        free(cand_gpu);
        return 0;
    }
    x = ds4_gpu_tensor_alloc(xbytes);
    q8k = ds4_gpu_tensor_alloc(q8k_bytes);
    gate_ref = ds4_gpu_tensor_alloc(obytes);
    up_ref = ds4_gpu_tensor_alloc(obytes);
    mid_ref = ds4_gpu_tensor_alloc(obytes);
    gate_q = ds4_gpu_tensor_alloc(obytes);
    up_q = ds4_gpu_tensor_alloc(obytes);
    mid_q = ds4_gpu_tensor_alloc(obytes);
    gr = calloc((size_t)OUT_DIM, sizeof(float));
    ur = calloc((size_t)OUT_DIM, sizeof(float));
    mr = calloc((size_t)OUT_DIM, sizeof(float));
    gq = calloc((size_t)OUT_DIM, sizeof(float));
    uq = calloc((size_t)OUT_DIM, sizeof(float));
    mq = calloc((size_t)OUT_DIM, sizeof(float));
    if (!x || !q8k || !gate_ref || !up_ref || !mid_ref || !gate_q ||
        !up_q || !mid_q || !gr || !ur || !mr || !gq || !uq || !mq ||
        !ref_gpu || !cand_gpu) {
        fprintf(stderr, "shared Q8K bench: allocation failed\n");
        ok = 0;
        goto cleanup;
    }
    {
        float *xh = ds4_gpu_tensor_contents(x);
        for (uint32_t i = 0u; i < IN_DIM; i++)
            xh[i] = 0.23f * cosf((float)i * 0.031f - 0.2f);
        ds4_vk_note_host_write();
    }
    if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(2 * total))) {
        fprintf(stderr, "shared Q8K bench: timestamp pool failed\n");
        ok = 0;
        goto cleanup;
    }
    for (int it = 0; it < total && ok; it++) {
        const uint32_t sample = it >= N_WARMUP
            ? (uint32_t)(it - N_WARMUP) : 0u;
        for (uint32_t variant = 0u; variant < 2u; variant++) {
            const uint32_t pair = variant * (uint32_t)total + (uint32_t)it;
            const int began = ds4_gpu_begin_commands();
            VkCommandBuffer cb = ds4_vk_target_cb();
            int dispatched = 0;
            if (began && cb) {
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u);
                if (variant == 0u) {
                    dispatched = ds4_gpu_shared_gate_up_q6_k_swiglu_rows_tensor(
                        gate_ref, up_ref, mid_ref, model, model_bytes,
                        gate_off, up_off, IN_DIM, OUT_DIM, x, 1u,
                        0.0f) != 0;
                } else {
                    dispatched =
                        ds4_gpu_qwen_quantize_q8_k_tensor(
                            q8k, x, IN_DIM, 1u) != 0;
                    if (dispatched)
                        dispatched = ds4_gpu_matmul_q6_k_q8_k_tensor(
                            gate_q, model, model_bytes, gate_off, IN_DIM,
                            OUT_DIM, q8k, 1u) != 0;
                    if (dispatched)
                        dispatched = ds4_gpu_matmul_q6_k_q8_k_tensor(
                            up_q, model, model_bytes, up_off, IN_DIM,
                            OUT_DIM, q8k, 1u) != 0;
                    if (dispatched)
                        dispatched = ds4_gpu_swiglu_tensor(
                            mid_q, gate_q, up_q, OUT_DIM, 0.0f, 1.0f) != 0;
                }
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                     timestamps.pool, pair * 2u + 1u);
            }
            const int ended = began ? ds4_gpu_end_commands() : 0;
            double gpu_ms = 0.0;
            if (!began || !cb || !dispatched || !ended ||
                !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                fprintf(stderr,
                        "shared Q8K bench: dispatch failed variant=%u "
                        "iter=%d\n", variant, it);
                ok = 0;
                break;
            }
            if (it >= N_WARMUP) {
                if (variant == 0u) ref_gpu[sample] = gpu_ms;
                else cand_gpu[sample] = gpu_ms;
            }
        }
    }
    iq4_timestamp_pool_destroy(&timestamps);

    if (ok) {
        ok = ds4_gpu_tensor_read(gate_ref, 0u, gr, obytes) &&
             ds4_gpu_tensor_read(up_ref, 0u, ur, obytes) &&
             ds4_gpu_tensor_read(mid_ref, 0u, mr, obytes) &&
             ds4_gpu_tensor_read(gate_q, 0u, gq, obytes) &&
             ds4_gpu_tensor_read(up_q, 0u, uq, obytes) &&
             ds4_gpu_tensor_read(mid_q, 0u, mq, obytes);
    }
    if (ok) {
        double gmax = 0.0, umax = 0.0, mmax = 0.0;
        double gsq = 0.0, usq = 0.0, msq = 0.0, gref = 0.0, uref = 0.0,
               mref = 0.0;
        for (uint32_t i = 0u; i < OUT_DIM; i++) {
            gmax = fmax(gmax, fabs((double)gr[i] - (double)gq[i]));
            umax = fmax(umax, fabs((double)ur[i] - (double)uq[i]));
            mmax = fmax(mmax, fabs((double)mr[i] - (double)mq[i]));
            gsq += (double)(gr[i] - gq[i]) * (double)(gr[i] - gq[i]);
            usq += (double)(ur[i] - uq[i]) * (double)(ur[i] - uq[i]);
            msq += (double)(mr[i] - mq[i]) * (double)(mr[i] - mq[i]);
            gref += (double)gr[i] * (double)gr[i];
            uref += (double)ur[i] * (double)ur[i];
            mref += (double)mr[i] * (double)mr[i];
        }
        const double grms = sqrt(gsq / (double)OUT_DIM);
        const double urms = sqrt(usq / (double)OUT_DIM);
        const double mrms = sqrt(msq / (double)OUT_DIM);
        const sample_summary r = summarize_samples(ref_gpu, N_ITER);
        const sample_summary c = summarize_samples(cand_gpu, N_ITER);
        printf("SHARED_GEOMETRY shape=%ux%u fused_p50_ms=%.6f "
               "fused_p95_ms=%.6f q8k_p50_ms=%.6f q8k_p95_ms=%.6f "
               "speedup=%.6f gate_max_abs=%.9g up_max_abs=%.9g "
               "mid_max_abs=%.9g gate_rms=%.9g up_rms=%.9g mid_rms=%.9g "
               "gate_rel=%.6g up_rel=%.6g mid_rel=%.6g\n",
               IN_DIM, OUT_DIM, r.p50, r.p95, c.p50, c.p95,
               c.p50 > 0.0 ? r.p50 / c.p50 : 0.0, gmax, umax, mmax,
               grms, urms, mrms,
               sqrt(gref / OUT_DIM) > 0.0 ? grms / sqrt(gref / OUT_DIM) : 0.0,
               sqrt(uref / OUT_DIM) > 0.0 ? urms / sqrt(uref / OUT_DIM) : 0.0,
               sqrt(mref / OUT_DIM) > 0.0 ? mrms / sqrt(mref / OUT_DIM) : 0.0);
    }

cleanup:
    iq4_timestamp_pool_destroy(&timestamps);
    free(mq); free(uq); free(gq); free(mr); free(ur); free(gr);
    free(ref_gpu); free(cand_gpu);
    ds4_gpu_tensor_free(mid_q); ds4_gpu_tensor_free(up_q);
    ds4_gpu_tensor_free(gate_q); ds4_gpu_tensor_free(mid_ref);
    ds4_gpu_tensor_free(up_ref); ds4_gpu_tensor_free(gate_ref);
    ds4_gpu_tensor_free(q8k); ds4_gpu_tensor_free(x);
    free(model);
    return ok;
}

/* Batch/prefill shared gate/up geometry: row-per-token fused F32 kernel vs
 * the token-tiled F32 matvecs + SwiGLU used by the non-fused path (and, for
 * Q5_K, the M_TILE=4 decode-reuse kernel in between).  The 2026-09-10 audit
 * measured the regular prefill batch on the mixed Q5_K/Q6_K shared expert
 * (~4.8x for the tiled path at M=128); this island provides the crossover
 * curve that picks the production threshold.  Default token sweep 1/16/32/
 * 64/128/512/2048; DS4_QWEN_SHARED_BATCH_TOKENS overrides with a comma list
 * and DS4_QWEN_SHARED_BATCH_GEOM_TYPE=q5 selects the Q5_K layout (default
 * q6). */
static int bench_shared_gate_up_batch_geometry(void) {
    enum { IN_DIM = 2560, OUT_DIM = 640, BLOCKS = IN_DIM / 256u,
           MAX_SIZES = 16 };
    const char *type_env = getenv("DS4_QWEN_SHARED_BATCH_GEOM_TYPE");
    const bool q5 = type_env && type_env[0] &&
        (!strcasecmp(type_env, "q5") || !strcasecmp(type_env, "q5_k"));
    const char *type_name = q5 ? "q5" : "q6";
    const uint64_t block_bytes = q5 ? 176u : 210u;
    const uint64_t row_bytes = (uint64_t)BLOCKS * block_bytes;
    const uint64_t wbytes = (uint64_t)OUT_DIM * row_bytes;
    const uint64_t gate_off = 0u;
    const uint64_t up_off = (gate_off + wbytes + 4095u) & ~4095ull;
    const uint64_t model_bytes = up_off + wbytes;
    const uint32_t n_variants = q5 ? 3u : 2u;
    uint32_t sizes[MAX_SIZES] = { 1u, 16u, 32u, 64u, 128u, 512u, 2048u };
    uint32_t n_sizes = 7u;
    uint32_t max_tok = sizes[0];
    const int total = N_ITER + N_WARMUP;
    void *model = NULL;
    ds4_gpu_tensor *x = NULL;
    ds4_gpu_tensor *fgate = NULL, *fup = NULL, *fmid = NULL;
    ds4_gpu_tensor *tgate = NULL, *tup = NULL, *tmid = NULL;
    ds4_gpu_tensor *rgate = NULL, *rup = NULL, *rmid = NULL;
    iq4_timestamp_pool timestamps = {0};
    double *fgpu = calloc((size_t)N_ITER, sizeof(double));
    double *tgpu = calloc((size_t)N_ITER, sizeof(double));
    double *rgpu = calloc((size_t)N_ITER, sizeof(double));
    float *fm = NULL, *tm = NULL, *rm = NULL;
    int ok = 1;

    const char *env = getenv("DS4_QWEN_SHARED_BATCH_TOKENS");
    if (env && env[0]) {
        n_sizes = 0u;
        const char *p = env;
        while (*p && n_sizes < MAX_SIZES) {
            char *end = NULL;
            const unsigned long v = strtoul(p, &end, 10);
            if (end == p) break;
            if (v > 0ul && v <= 4096ul) sizes[n_sizes++] = (uint32_t)v;
            if (*end != ',') break;
            p = end + 1;
        }
        if (n_sizes == 0u) { sizes[0] = 2048u; n_sizes = 1u; }
    }
    for (uint32_t i = 0u; i < n_sizes; i++)
        if (sizes[i] > max_tok) max_tok = sizes[i];

    if (posix_memalign(&model, 4096u, (size_t)model_bytes) != 0 || !model) {
        fprintf(stderr, "shared batch geometry: model allocation failed\n");
        free(rgpu); free(fgpu); free(tgpu);
        return 0;
    }
    memset(model, 0, (size_t)model_bytes);
    if (q5) {
        for (uint32_t row = 0u; row < OUT_DIM; row++) {
            for (uint32_t b = 0u; b < BLOCKS; b++) {
                shared_q5_fill_block((uint8_t *)model + gate_off +
                                     (uint64_t)row * row_bytes +
                                     (uint64_t)b * 176u, row, b, 0u);
                shared_q5_fill_block((uint8_t *)model + up_off +
                                     (uint64_t)row * row_bytes +
                                     (uint64_t)b * 176u, row, b, 1u);
            }
        }
    } else {
        shared_fill_q6k((uint8_t *)model + gate_off, IN_DIM, OUT_DIM, 3u);
        shared_fill_q6k((uint8_t *)model + up_off, IN_DIM, OUT_DIM, 5u);
    }
    const uint64_t out_bytes = (uint64_t)max_tok * OUT_DIM * sizeof(float);
    x = ds4_gpu_tensor_alloc((uint64_t)max_tok * IN_DIM * sizeof(float));
    fgate = ds4_gpu_tensor_alloc(out_bytes);
    fup = ds4_gpu_tensor_alloc(out_bytes);
    fmid = ds4_gpu_tensor_alloc(out_bytes);
    tgate = ds4_gpu_tensor_alloc(out_bytes);
    tup = ds4_gpu_tensor_alloc(out_bytes);
    tmid = ds4_gpu_tensor_alloc(out_bytes);
    rgate = ds4_gpu_tensor_alloc(out_bytes);
    rup = ds4_gpu_tensor_alloc(out_bytes);
    rmid = ds4_gpu_tensor_alloc(out_bytes);
    fm = calloc((size_t)max_tok * OUT_DIM, sizeof(float));
    tm = calloc((size_t)max_tok * OUT_DIM, sizeof(float));
    rm = calloc((size_t)max_tok * OUT_DIM, sizeof(float));
    if (!x || !fgate || !fup || !fmid || !tgate || !tup || !tmid ||
        !rgate || !rup || !rmid || !fm || !tm || !rm || !fgpu || !tgpu ||
        !rgpu) {
        fprintf(stderr, "shared batch geometry: allocation failed\n");
        ok = 0;
        goto cleanup;
    }
    if (!ds4_gpu_set_model_map(model, model_bytes)) { ok = 0; goto cleanup; }
    {
        float *xh = ds4_gpu_tensor_contents(x);
        for (uint64_t i = 0u; i < (uint64_t)max_tok * IN_DIM; i++)
            xh[i] = 0.23f * cosf((float)(i % 1024u) * 0.031f - 0.2f);
        ds4_vk_note_host_write();
    }
    if (!iq4_timestamp_pool_init(&timestamps, (uint32_t)(n_variants * total))) {
        fprintf(stderr, "shared batch geometry: timestamp pool failed\n");
        ok = 0;
        goto cleanup;
    }
    for (uint32_t s = 0u; s < n_sizes && ok; s++) {
        const uint32_t n_tok = sizes[s];
        const bool reuse_valid = q5 && n_tok >= 4u && (n_tok & 3u) == 0u &&
                                 n_tok <= 128u;
        if (!reuse_valid)
            memset(rgpu, 0, (size_t)N_ITER * sizeof(double));
        for (int it = 0; it < total && ok; it++) {
            const uint32_t sample = it >= N_WARMUP
                ? (uint32_t)(it - N_WARMUP) : 0u;
            for (uint32_t variant = 0u; variant < n_variants; variant++) {
                if (variant == 2u && !reuse_valid) continue;
                const uint32_t pair =
                    variant * (uint32_t)total + (uint32_t)it;
                const int began = ds4_gpu_begin_commands();
                VkCommandBuffer cb = ds4_vk_target_cb();
                int dispatched = 0;
                if (began && cb) {
                    vkCmdWriteTimestamp2(
                        cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                        timestamps.pool, pair * 2u);
                    if (variant == 0u) {
                        dispatched = q5
                            ? ds4_gpu_shared_gate_up_q5_k_swiglu_rows_tensor(
                                  fgate, fup, fmid, model, model_bytes,
                                  gate_off, up_off, IN_DIM, OUT_DIM, x,
                                  n_tok, 0.0f) != 0
                            : ds4_gpu_shared_gate_up_q6_k_swiglu_rows_tensor(
                                  fgate, fup, fmid, model, model_bytes,
                                  gate_off, up_off, IN_DIM, OUT_DIM, x,
                                  n_tok, 0.0f) != 0;
                    } else if (variant == 1u) {
                        dispatched = q5
                            ? ds4_gpu_matmul_q5_k_tensor(
                                  tgate, model, model_bytes, gate_off, IN_DIM,
                                  OUT_DIM, x, n_tok) != 0
                            : ds4_gpu_matmul_q6_k_tensor(
                                  tgate, model, model_bytes, gate_off, IN_DIM,
                                  OUT_DIM, x, n_tok) != 0;
                        if (dispatched)
                            dispatched = q5
                                ? ds4_gpu_matmul_q5_k_tensor(
                                      tup, model, model_bytes, up_off,
                                      IN_DIM, OUT_DIM, x, n_tok) != 0
                                : ds4_gpu_matmul_q6_k_tensor(
                                      tup, model, model_bytes, up_off,
                                      IN_DIM, OUT_DIM, x, n_tok) != 0;
                        if (dispatched)
                            dispatched = ds4_gpu_swiglu_tensor(
                                tmid, tgate, tup, n_tok * OUT_DIM,
                                0.0f, 1.0f) != 0;
                    } else {
                        dispatched =
                            ds4_gpu_shared_gate_up_q5_k_swiglu_batch_reuse_rows_tensor(
                                rgate, rup, rmid, model, model_bytes,
                                gate_off, up_off, IN_DIM, OUT_DIM, x, n_tok,
                                0.0f) != 0;
                    }
                    vkCmdWriteTimestamp2(
                        cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                        timestamps.pool, pair * 2u + 1u);
                }
                const int ended = began ? ds4_gpu_end_commands() : 0;
                double gpu_ms = 0.0;
                if (!began || !cb || !dispatched || !ended ||
                    !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                    fprintf(stderr,
                            "shared batch geometry: dispatch failed "
                            "type=%s tokens=%u variant=%u iter=%d\n",
                            type_name, n_tok, variant, it);
                    ok = 0;
                    break;
                }
                if (it >= N_WARMUP) {
                    if (variant == 0u) fgpu[sample] = gpu_ms;
                    else if (variant == 1u) tgpu[sample] = gpu_ms;
                    else rgpu[sample] = gpu_ms;
                }
            }
        }
        if (!ok) break;
        const uint64_t elems = (uint64_t)n_tok * OUT_DIM;
        if (!ds4_gpu_tensor_read(fmid, 0u, fm, elems * sizeof(float)) ||
            !ds4_gpu_tensor_read(tmid, 0u, tm, elems * sizeof(float))) {
            fprintf(stderr, "shared batch geometry: readback failed\n");
            ok = 0;
            break;
        }
        double tmax = 0.0, tsq = 0.0, tmaxref = 0.0;
        for (uint64_t i = 0u; i < elems; i++) {
            const double d = fabs((double)fm[i] - (double)tm[i]);
            if (d > tmax) tmax = d;
            tsq += d * d;
            tmaxref += (double)fm[i] * (double)fm[i];
        }
        double rmax = 0.0, rsq = 0.0, rmaxref = 0.0;
        if (reuse_valid &&
            ds4_gpu_tensor_read(rmid, 0u, rm, elems * sizeof(float))) {
            for (uint64_t i = 0u; i < elems; i++) {
                const double d = fabs((double)fm[i] - (double)rm[i]);
                if (d > rmax) rmax = d;
                rsq += d * d;
                rmaxref += (double)fm[i] * (double)fm[i];
            }
        } else if (reuse_valid) {
            ok = 0;
            break;
        }
        const sample_summary fs = summarize_samples(fgpu, N_ITER);
        const sample_summary ts = summarize_samples(tgpu, N_ITER);
        const sample_summary rs = summarize_samples(rgpu, N_ITER);
        printf("SHARED_BATCH_GEOM type=%s in=%u out=%u tokens=%u "
               "fused_p50_ms=%.6f fused_p95_ms=%.6f tiled_p50_ms=%.6f "
               "tiled_p95_ms=%.6f reuse_p50_ms=%.6f speedup_tiled=%.6f "
               "speedup_reuse=%.6f mid_max_abs_tiled=%.9g "
               "mid_rel_tiled=%.9g mid_max_abs_reuse=%.9g "
               "mid_rel_reuse=%.9g\n",
               type_name, IN_DIM, OUT_DIM, n_tok, fs.p50, fs.p95, ts.p50,
               ts.p95, rs.p50,
               ts.p50 > 0.0 ? fs.p50 / ts.p50 : 0.0,
               rs.p50 > 0.0 ? fs.p50 / rs.p50 : 0.0, tmax,
               sqrt(tmaxref / (double)elems) > 0.0
                   ? sqrt(tsq / (double)elems) / sqrt(tmaxref / (double)elems)
                   : 0.0,
               rmax,
               sqrt(rmaxref / (double)elems) > 0.0
                   ? sqrt(rsq / (double)elems) / sqrt(rmaxref / (double)elems)
                   : 0.0);
    }

cleanup:
    iq4_timestamp_pool_destroy(&timestamps);
    free(fm); free(tm); free(rm); free(rgpu); free(tgpu); free(fgpu);
    ds4_gpu_tensor_free(rmid); ds4_gpu_tensor_free(rup);
    ds4_gpu_tensor_free(rgate); ds4_gpu_tensor_free(tmid);
    ds4_gpu_tensor_free(tup); ds4_gpu_tensor_free(tgate);
    ds4_gpu_tensor_free(fmid); ds4_gpu_tensor_free(fup);
    ds4_gpu_tensor_free(fgate); ds4_gpu_tensor_free(x);
    free(model);
    return ok;
}

typedef struct {
    uint64_t w, x, dst;
    uint32_t in_dim, out_dim, n_tok, pad;
} tiled_f32_pc;

_Static_assert(sizeof(tiled_f32_pc) == 40,
               "tiled F32 matvec push constants must remain 40 bytes");

/* Rows4 token-tiled F32 matvec probe: the production 2-row/32-token tiled
 * kernel vs the 4-row/16-token variant.  Both keep the same per-lane K
 * assignment and accumulation order, so the comparison is also a bit-exact
 * witness.  The variant exists to cut the redundant L2 activation traffic
 * (each activation element is re-read by every output-row group).
 * DS4_QWEN_TILED_ROWS4_BENCH_ONLY=1; DS4_QWEN_TILED_ROWS4_TYPE=q5|q6
 * (default q5); DS4_QWEN_TILED_ROWS4_IN/OUT override the shape;
 * DS4_QWEN_SHARED_BATCH_TOKENS reuses the token sweep parser. */
static int bench_matvec_tiled_rows4(void) {
    uint32_t in_dim = 2560u;
    uint32_t out_dim = 640u;
    const char *type_env = getenv("DS4_QWEN_TILED_ROWS4_TYPE");
    const bool q5 = !type_env || !type_env[0] ||
        !strcasecmp(type_env, "q5") || !strcasecmp(type_env, "q5_k");
    const char *type_name = q5 ? "q5" : "q6";
    const char *env_in = getenv("DS4_QWEN_TILED_ROWS4_IN");
    const char *env_out = getenv("DS4_QWEN_TILED_ROWS4_OUT");
    if (env_in && env_in[0]) in_dim = (uint32_t)strtoul(env_in, NULL, 10);
    if (env_out && env_out[0]) out_dim = (uint32_t)strtoul(env_out, NULL, 10);
    if (in_dim == 0u || (in_dim & 255u) != 0u || out_dim == 0u) {
        fprintf(stderr, "tiled rows4 bench: bad shape in=%u out=%u\n",
                in_dim, out_dim);
        return 0;
    }
    const uint32_t blocks = in_dim / 256u;
    const uint64_t block_bytes = q5 ? 176u : 210u;
    const uint64_t row_bytes = (uint64_t)blocks * block_bytes;
    const uint64_t wbytes = (uint64_t)out_dim * row_bytes;
    uint32_t sizes[16] = { 32u, 64u, 128u, 512u, 2048u };
    uint32_t n_sizes = 5u;
    uint32_t max_tok = sizes[0];
    const int total = N_ITER + N_WARMUP;
    void *model = NULL;
    ds4_gpu_tensor *x = NULL, *ref = NULL, *r4 = NULL;
    iq4_timestamp_pool timestamps = {0};
    double *ref_gpu = calloc((size_t)N_ITER, sizeof(double));
    double *r4_gpu = calloc((size_t)N_ITER, sizeof(double));
    float *rm = NULL, *r4m = NULL;
    int ok = 1;

    const char *env = getenv("DS4_QWEN_SHARED_BATCH_TOKENS");
    if (env && env[0]) {
        n_sizes = 0u;
        const char *p = env;
        while (*p && n_sizes < 16u) {
            char *end = NULL;
            const unsigned long v = strtoul(p, &end, 10);
            if (end == p) break;
            if (v > 0ul && v <= 8192ul) sizes[n_sizes++] = (uint32_t)v;
            if (*end != ',') break;
            p = end + 1;
        }
        if (n_sizes == 0u) { sizes[0] = 128u; n_sizes = 1u; }
    }
    for (uint32_t i = 0u; i < n_sizes; i++)
        if (sizes[i] > max_tok) max_tok = sizes[i];

    if (posix_memalign(&model, 4096u, (size_t)wbytes) != 0 || !model) {
        fprintf(stderr, "tiled rows4 bench: model allocation failed\n");
        free(r4_gpu); free(ref_gpu);
        return 0;
    }
    if (q5) {
        for (uint32_t row = 0u; row < out_dim; row++)
            for (uint32_t b = 0u; b < blocks; b++)
                shared_q5_fill_block((uint8_t *)model +
                                     (uint64_t)row * row_bytes +
                                     (uint64_t)b * block_bytes, row, b, 0u);
    } else {
        shared_fill_q6k((uint8_t *)model, in_dim, out_dim, 3u);
    }
    const uint64_t out_bytes = (uint64_t)max_tok * out_dim * sizeof(float);
    x = ds4_gpu_tensor_alloc((uint64_t)max_tok * in_dim * sizeof(float));
    ref = ds4_gpu_tensor_alloc(out_bytes);
    r4 = ds4_gpu_tensor_alloc(out_bytes);
    rm = calloc((size_t)max_tok * out_dim, sizeof(float));
    r4m = calloc((size_t)max_tok * out_dim, sizeof(float));
    if (!x || !ref || !r4 || !rm || !r4m || !ref_gpu || !r4_gpu) {
        fprintf(stderr, "tiled rows4 bench: allocation failed\n");
        ok = 0;
        goto cleanup;
    }
    if (!ds4_gpu_set_model_map(model, wbytes)) { ok = 0; goto cleanup; }
    {
        float *xh = ds4_gpu_tensor_contents(x);
        for (uint64_t i = 0u; i < (uint64_t)max_tok * in_dim; i++)
            xh[i] = 0.23f * cosf((float)(i % 1024u) * 0.031f - 0.2f);
        ds4_vk_note_host_write();
    }
    VkPipeline ref_pipeline = q5
        ? ds4_vk_pipeline_get_named(vk_matvec_q5_k_tiled_spv,
                                    vk_matvec_q5_k_tiled_spv_len, NULL,
                                    "MATVEC_Q5_K_TILED")
        : ds4_vk_pipeline_get_named(vk_matvec_q6_k_tiled_spv,
                                    vk_matvec_q6_k_tiled_spv_len, NULL,
                                    "MATVEC_Q6_K_TILED");
    VkPipeline r4_pipeline = q5
        ? ds4_vk_pipeline_get_named(vk_matvec_q5_k_tiled_r4_spv,
                                    vk_matvec_q5_k_tiled_r4_spv_len, NULL,
                                    "MATVEC_Q5_K_TILED_R4")
        : ds4_vk_pipeline_get_named(vk_matvec_q6_k_tiled_r4_spv,
                                    vk_matvec_q6_k_tiled_r4_spv_len, NULL,
                                    "MATVEC_Q6_K_TILED_R4");
    if (!r4_pipeline || !ref_pipeline ||
        !iq4_timestamp_pool_init(&timestamps, (uint32_t)(2 * total))) {
        fprintf(stderr, "tiled rows4 bench: pipeline/pool failed\n");
        ok = 0;
        goto cleanup;
    }
    for (uint32_t s = 0u; s < n_sizes && ok; s++) {
        const uint32_t n_tok = sizes[s];
        for (int it = 0; it < total && ok; it++) {
            const uint32_t sample = it >= N_WARMUP
                ? (uint32_t)(it - N_WARMUP) : 0u;
            for (uint32_t variant = 0u; variant < 2u; variant++) {
                const uint32_t pair =
                    variant * (uint32_t)total + (uint32_t)it;
                const int began = ds4_gpu_begin_commands();
                VkCommandBuffer cb = ds4_vk_target_cb();
                int dispatched = 0;
                if (began && cb) {
                    vkCmdWriteTimestamp2(
                        cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                        timestamps.pool, pair * 2u);
                    if (variant == 0u) {
                        tiled_f32_pc pc = {
                            .w = ds4_vk_addr_of(model),
                            .x = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
                            .dst = ds4_vk_addr_of(
                                ds4_gpu_tensor_contents(ref)),
                            .in_dim = in_dim,
                            .out_dim = out_dim,
                            .n_tok = n_tok,
                            .pad = 0u,
                        };
                        dispatched = pc.w && pc.x && pc.dst && ref_pipeline &&
                            ds4_vk_dispatch(ref_pipeline, &pc, sizeof(pc),
                                            (out_dim + 1u) / 2u,
                                            (n_tok + 31u) / 32u, 1u);
                    } else {
                        tiled_f32_pc pc = {
                            .w = ds4_vk_addr_of(model),
                            .x = ds4_vk_addr_of(ds4_gpu_tensor_contents(x)),
                            .dst = ds4_vk_addr_of(
                                ds4_gpu_tensor_contents(r4)),
                            .in_dim = in_dim,
                            .out_dim = out_dim,
                            .n_tok = n_tok,
                            .pad = 0u,
                        };
                        const uint32_t tile_rows = 4u;
                        const uint32_t tile_tokens = 16u;
                        dispatched = pc.w && pc.x && pc.dst &&
                            ds4_vk_dispatch(r4_pipeline, &pc, sizeof(pc),
                                            (out_dim + tile_rows - 1u) /
                                                tile_rows,
                                            (n_tok + tile_tokens - 1u) /
                                                tile_tokens,
                                            1u);
                    }
                    vkCmdWriteTimestamp2(
                        cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                        timestamps.pool, pair * 2u + 1u);
                }
                const int ended = began ? ds4_gpu_end_commands() : 0;
                double gpu_ms = 0.0;
                if (!began || !cb || !dispatched || !ended ||
                    !iq4_timestamp_read(&timestamps, pair, &gpu_ms)) {
                    fprintf(stderr,
                            "tiled rows4 bench: dispatch failed type=%s "
                            "tokens=%u variant=%u iter=%d\n",
                            type_name, n_tok, variant, it);
                    ok = 0;
                    break;
                }
                if (it >= N_WARMUP) {
                    if (variant == 0u) ref_gpu[sample] = gpu_ms;
                    else r4_gpu[sample] = gpu_ms;
                }
            }
        }
        if (!ok) break;
        const uint64_t elems = (uint64_t)n_tok * out_dim;
        if (!ds4_gpu_tensor_read(ref, 0u, rm, elems * sizeof(float)) ||
            !ds4_gpu_tensor_read(r4, 0u, r4m, elems * sizeof(float))) {
            fprintf(stderr, "tiled rows4 bench: readback failed\n");
            ok = 0;
            break;
        }
        double mmax = 0.0, msq = 0.0, mref = 0.0;
        for (uint64_t i = 0u; i < elems; i++) {
            const double d = fabs((double)rm[i] - (double)r4m[i]);
            if (d > mmax) mmax = d;
            msq += d * d;
            mref += (double)rm[i] * (double)rm[i];
        }
        const sample_summary rs = summarize_samples(ref_gpu, N_ITER);
        const sample_summary qs = summarize_samples(r4_gpu, N_ITER);
        printf("TILED_ROWS4 type=%s variant=r4x16 in=%u out=%u tokens=%u "
               "ref2x32_p50_ms=%.6f ref_p95_ms=%.6f variant_p50_ms=%.6f "
               "variant_p95_ms=%.6f speedup=%.6f max_abs=%.9g rel=%.9g\n",
               type_name, in_dim, out_dim,
               n_tok, rs.p50, rs.p95, qs.p50,
               qs.p95, qs.p50 > 0.0 ? rs.p50 / qs.p50 : 0.0, mmax,
               sqrt(mref / (double)elems) > 0.0
                   ? sqrt(msq / (double)elems) / sqrt(mref / (double)elems)
                   : 0.0);
    }

cleanup:
    iq4_timestamp_pool_destroy(&timestamps);
    free(rm); free(r4m); free(r4_gpu); free(ref_gpu);
    ds4_gpu_tensor_free(r4); ds4_gpu_tensor_free(ref);
    ds4_gpu_tensor_free(x);
    free(model);
    return ok;
}


/* ---- Qwen selected Q8_0 x F32: expert-major T4 prototype (AUDIT §8 #2) ----
 * Real batch geometry: IN=2560, OUT=640 (gate/up), down IN=640, OUT=2560,
 * 10 slots, 64 tokens (640 pairs), 64 experts.  Baseline = production
 * selected kernel, one matvec per (token,slot); prototype = expert-major T4
 * pair/down (4 entries share one weight block load per lane).  Oracle:
 * local Q8_0 x F32 dot.  DS4_QWEN_Q8_0_T4_BENCH_ONLY=1. */
static float q80_t4_f16(uint16_t h) {
    const int e = (h >> 10) & 0x1f;
    const int m = h & 0x3ff;
    if (e == 0) return ldexpf((float)m, -24);
    if (e == 31) return 0.0f;
    return ldexpf((float)(m | 0x400), e - 25) * ((h >> 15) ? -1.0f : 1.0f);
}

static float q80_t4_dot(const uint8_t *row, const float *x, uint32_t in_dim) {
    const uint32_t nb = in_dim / 32u;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        uint16_t sb;
        memcpy(&sb, row + (uint64_t)b * 34u, 2u);
        const float d = q80_t4_f16(sb);
        const int8_t *qs = (const int8_t *)(row + (uint64_t)b * 34u + 2u);
        float dot = 0.0f;
        for (uint32_t i = 0; i < 32u; i++)
            dot += (float)qs[i] * x[(uint64_t)b * 32u + i];
        acc += d * dot;
    }
    return acc;
}

typedef struct {
    uint64_t gate_bases, up_bases, x, dst_gate, dst_up;
    uint64_t entries, offsets, tile_expert, tile_entry0, tile_count;
    uint32_t in_dim, out_dim, n_slots, n_tokens;
} q80_t4_pair_args; /* 96 B */

typedef struct {
    uint64_t down_bases, mid, dst;
    uint64_t entries, offsets, tile_expert, tile_entry0, tile_count;
    uint32_t in_dim, out_dim, n_slots, n_tokens;
} q80_t4_down_args; /* 80 B */

typedef struct {
    uint64_t w, x, selected, dst;
    uint64_t expert_stride_blocks;
    uint32_t in_dim, out_dim, n_slots, n_tokens, n_total_experts;
    uint64_t expert_bases;
    uint32_t use_expert_bases, pad;
} q80_sel_args; /* 80 B -- production selected PC */

static int bench_qwen_q8_0_selected_t4(void) {
    const uint32_t IN = 2560u, OUT = 640u, IN2 = 640u, OUT2 = 2560u;
    const char *ntok_env = getenv("DS4_QWEN_Q8_0_T4_NTOK");
    const uint32_t NTOK = ntok_env && ntok_env[0]
                              ? (uint32_t)atoi(ntok_env) : 64u;
    const uint32_t SLOTS = 10u, NEXP = 64u;
    if (NTOK == 0u) return 0;
    const uint32_t PAIRS = NTOK * SLOTS;
    const uint32_t NB1 = IN / 32u, NB2 = IN2 / 32u;
    const uint64_t ROW1 = (uint64_t)NB1 * 34u;
    const uint64_t ROW2 = (uint64_t)NB2 * 34u;
    const uint64_t EXP1 = (uint64_t)OUT * ROW1;
    const uint64_t EXP2 = (uint64_t)OUT2 * ROW2;
    void *gate = NULL, *up = NULL, *down = NULL;
    void *x = NULL, *mid = NULL;
    void *og = NULL, *ou = NULL, *od = NULL;
    void *ohg = NULL, *ohu = NULL, *ohd = NULL;
    void *gsel = NULL, *gbases = NULL, *ubases = NULL, *dbases = NULL;
    void *entries = NULL, *offsets = NULL, *texp = NULL, *te0 = NULL,
         *tcnt = NULL;
    uint8_t *g8 = NULL, *u8 = NULL, *d8 = NULL;
    float *xf = NULL, *mf = NULL;
    uint32_t *sel = NULL;
    uint32_t *counts = NULL, *tmp_off = NULL, *cursor = NULL;
    uint64_t *gb = NULL, *ub = NULL, *db = NULL;
    uint32_t ntiles = 0;
    int ok = 0;
    bool numeric_ok = true;

    if (!ds4_vk_span_alloc(&gate, (uint64_t)NEXP * EXP1, false)) goto done;
    if (!ds4_vk_span_alloc(&up, (uint64_t)NEXP * EXP1, false)) goto done;
    if (!ds4_vk_span_alloc(&down, (uint64_t)NEXP * EXP2, false)) goto done;
    if (!ds4_vk_span_alloc(&x, (uint64_t)NTOK * IN * 4u, false)) goto done;
    if (!ds4_vk_span_alloc(&mid, (uint64_t)PAIRS * IN2 * 4u, false)) goto done;
    if (!ds4_vk_span_alloc(&og, (uint64_t)PAIRS * OUT * 4u, false)) goto done;
    if (!ds4_vk_span_alloc(&ou, (uint64_t)PAIRS * OUT * 4u, false)) goto done;
    if (!ds4_vk_span_alloc(&od, (uint64_t)PAIRS * OUT2 * 4u, false)) goto done;
    if (!ds4_vk_span_alloc(&ohg, (uint64_t)PAIRS * OUT * 4u, false)) goto done;
    if (!ds4_vk_span_alloc(&ohu, (uint64_t)PAIRS * OUT * 4u, false)) goto done;
    if (!ds4_vk_span_alloc(&ohd, (uint64_t)PAIRS * OUT2 * 4u, false)) goto done;
    if (!ds4_vk_span_alloc(&gsel, (uint64_t)PAIRS * 4u, false)) goto done;
    if (!ds4_vk_span_alloc(&gbases, (uint64_t)NEXP * 8u, false)) goto done;
    if (!ds4_vk_span_alloc(&ubases, (uint64_t)NEXP * 8u, false)) goto done;
    if (!ds4_vk_span_alloc(&dbases, (uint64_t)NEXP * 8u, false)) goto done;
    if (!ds4_vk_span_alloc(&entries, (uint64_t)PAIRS * 16u, false)) goto done;
    if (!ds4_vk_span_alloc(&offsets, (uint64_t)(NEXP + 1u) * 4u, false)) goto done;
    if (!ds4_vk_span_alloc(&texp, (uint64_t)(PAIRS / 4u + NEXP) * 4u, false)) goto done;
    if (!ds4_vk_span_alloc(&te0, (uint64_t)(PAIRS / 4u + NEXP) * 4u, false)) goto done;
    if (!ds4_vk_span_alloc(&tcnt, 4u, false)) goto done;

    g8 = gate; u8 = up; d8 = down;
    /* Q8_0 weights: d in [0.005, 0.015), qs random, deterministic. */
    uint32_t st = 0x9e3779b9u;
    for (uint64_t e = 0; e < NEXP; e++) {
        for (uint32_t r = 0; r < OUT; r++) {
            uint8_t *gr = g8 + e * EXP1 + (uint64_t)r * ROW1;
            uint8_t *ur = u8 + e * EXP1 + (uint64_t)r * ROW1;
            for (uint32_t b = 0; b < NB1; b++) {
                st = st * 1664525u + 1013904223u;
                const uint16_t d = (uint16_t)(0x1c00u + ((st >> 8) & 0x3ffu));
                memcpy(gr + (uint64_t)b * 34u, &d, 2u);
                memcpy(ur + (uint64_t)b * 34u, &d, 2u);
                for (uint32_t j = 0; j < 32u; j++) {
                    st = st * 1664525u + 1013904223u;
                    gr[(uint64_t)b * 34u + 2u + j] = (uint8_t)(st >> 16);
                    st = st * 1664525u + 1013904223u;
                    ur[(uint64_t)b * 34u + 2u + j] = (uint8_t)(st >> 16);
                }
            }
        }
    }
    for (uint64_t e = 0; e < NEXP; e++) {
        for (uint32_t r = 0; r < OUT2; r++) {
            uint8_t *dr = d8 + e * EXP2 + (uint64_t)r * ROW2;
            for (uint32_t b = 0; b < NB2; b++) {
                st = st * 1664525u + 1013904223u;
                const uint16_t d = (uint16_t)(0x1c00u + ((st >> 8) & 0x3ffu));
                memcpy(dr + (uint64_t)b * 34u, &d, 2u);
                for (uint32_t j = 0; j < 32u; j++) {
                    st = st * 1664525u + 1013904223u;
                    dr[(uint64_t)b * 34u + 2u + j] = (uint8_t)(st >> 16);
                }
            }
        }
    }
    xf = x; mf = mid;
    for (uint32_t i = 0; i < NTOK * IN; i++) {
        st = st * 1664525u + 1013904223u;
        xf[i] = (float)((st >> 8) & 0xffffu) / 65536.0f - 0.5f;
    }
    for (uint64_t i = 0; i < (uint64_t)PAIRS * IN2; i++) {
        st = st * 1664525u + 1013904223u;
        mf[i] = (float)((st >> 8) & 0xffffu) / 65536.0f - 0.5f;
    }
    sel = gsel;
    for (uint32_t t = 0; t < NTOK; t++)
        for (uint32_t s = 0; s < SLOTS; s++)
            sel[t * SLOTS + s] = (t * SLOTS + s) % NEXP;

    /* expert-major rowlist + T4 tiles (host side) */
    counts = calloc(NEXP, 4u);
    tmp_off = calloc(NEXP + 1u, 4u);
    cursor = calloc(NEXP, 4u);
    if (!counts || !tmp_off || !cursor) goto done;
    for (uint32_t i = 0; i < PAIRS; i++) counts[sel[i]]++;
    for (uint32_t e = 0; e < NEXP; e++)
        tmp_off[e + 1u] = tmp_off[e] + counts[e];
    memcpy(offsets, tmp_off, (NEXP + 1u) * 4u);
    for (uint32_t i = 0; i < PAIRS; i++) {
        const uint32_t e = sel[i];
        const uint32_t idx = tmp_off[e] + cursor[e]++;
        uint32_t *en = (uint32_t *)entries + (uint64_t)idx * 4u;
        en[0] = i / SLOTS; en[1] = i % SLOTS; en[2] = e; en[3] = 0u;
    }
    for (uint32_t e = 0; e < NEXP; e++) {
        for (uint32_t k = tmp_off[e]; k < tmp_off[e + 1u]; k += 4u) {
            ((uint32_t *)texp)[ntiles] = e;
            ((uint32_t *)te0)[ntiles] = k;
            ntiles++;
        }
    }
    *(uint32_t *)tcnt = ntiles;
    gb = gbases; ub = ubases; db = dbases;
    for (uint32_t e = 0; e < NEXP; e++) {
        gb[e] = ds4_vk_addr_of(g8 + (uint64_t)e * EXP1);
        ub[e] = ds4_vk_addr_of(u8 + (uint64_t)e * EXP1);
        db[e] = ds4_vk_addr_of(d8 + (uint64_t)e * EXP2);
    }
    ds4_vk_note_host_write();

    VkPipeline psel = ds4_vk_pipeline_get_named(
        vk_matvec_q8_0_f32_selected_spv,
        vk_matvec_q8_0_f32_selected_spv_len, NULL, "mb_qwen_t4_selected");
    VkPipeline ppair = ds4_vk_pipeline_get_named(
        vk_qwen_moe_pair_q8_0_f32_t4_spv,
        vk_qwen_moe_pair_q8_0_f32_t4_spv_len, NULL, "mb_qwen_t4_pair");
    VkPipeline pdown = ds4_vk_pipeline_get_named(
        vk_qwen_moe_down_q8_0_f32_t4_spv,
        vk_qwen_moe_down_q8_0_f32_t4_spv_len, NULL, "mb_qwen_t4_down");
    if (!psel || !ppair || !pdown) {
        printf("QWEN_T4_BENCH pipeline creation failed\n");
        goto done;
    }
    /* hoist/rows variants: {PK, RROWS} */
    static const uint32_t hpk[4] = { 4u, 8u, 4u, 8u };
    static const uint32_t hrows[4] = { 1u, 1u, 2u, 2u };
    static const char *hnm[4] = { "pk4_r1", "pk8_r1", "pk4_r2", "pk8_r2" };
    static const char *hpair_name[4] = {
        "mb_qwen_t4_pair_pk4_r1", "mb_qwen_t4_pair_pk8_r1",
        "mb_qwen_t4_pair_pk4_r2", "mb_qwen_t4_pair_pk8_r2" };
    static const char *hdown_name[4] = {
        "mb_qwen_t4_down_pk4_r1", "mb_qwen_t4_down_pk8_r1",
        "mb_qwen_t4_down_pk4_r2", "mb_qwen_t4_down_pk8_r2" };
    VkPipeline vpair[4], vdown[4];
    for (uint32_t v = 0; v < 4u; v++) {
        VkSpecializationMapEntry me[2] = {
            { .constantID = 0, .offset = 0, .size = 4 },
            { .constantID = 1, .offset = 4, .size = 4 },
        };
        uint32_t data[2] = { hpk[v], hrows[v] };
        VkSpecializationInfo spec = { .mapEntryCount = 2,
                                      .pMapEntries = me,
                                      .dataSize = sizeof(data),
                                      .pData = data };
        vpair[v] = ds4_vk_pipeline_get_named(
            vk_qwen_moe_pair_q8_0_f32_t4_hoist_spv,
            vk_qwen_moe_pair_q8_0_f32_t4_hoist_spv_len, &spec,
            hpair_name[v]);
        vdown[v] = ds4_vk_pipeline_get_named(
            vk_qwen_moe_down_q8_0_f32_t4_hoist_spv,
            vk_qwen_moe_down_q8_0_f32_t4_hoist_spv_len, &spec,
            hdown_name[v]);
    }

    const q80_sel_args sgate = {
        .w = ds4_vk_addr_of(g8), .x = ds4_vk_addr_of(xf),
        .selected = ds4_vk_addr_of(sel), .dst = ds4_vk_addr_of(og),
        .expert_stride_blocks = (uint64_t)OUT * NB1,
        .in_dim = IN, .out_dim = OUT, .n_slots = SLOTS, .n_tokens = NTOK,
        .n_total_experts = NEXP, .expert_bases = 0u, .use_expert_bases = 0u,
        .pad = 0u };
    const q80_sel_args sup = {
        .w = ds4_vk_addr_of(u8), .x = ds4_vk_addr_of(xf),
        .selected = ds4_vk_addr_of(sel), .dst = ds4_vk_addr_of(ou),
        .expert_stride_blocks = (uint64_t)OUT * NB1,
        .in_dim = IN, .out_dim = OUT, .n_slots = SLOTS, .n_tokens = NTOK,
        .n_total_experts = NEXP, .expert_bases = 0u, .use_expert_bases = 0u,
        .pad = 0u };
    const q80_sel_args sdown = {
        .w = ds4_vk_addr_of(d8), .x = ds4_vk_addr_of(mf),
        .selected = ds4_vk_addr_of(sel), .dst = ds4_vk_addr_of(od),
        .expert_stride_blocks = (uint64_t)OUT2 * NB2,
        .in_dim = IN2, .out_dim = OUT2, .n_slots = SLOTS, .n_tokens = NTOK,
        .n_total_experts = NEXP, .expert_bases = 0u, .use_expert_bases = 0u,
        .pad = 1u };
    const q80_t4_pair_args tpair = {
        .gate_bases = ds4_vk_addr_of(gbases),
        .up_bases = ds4_vk_addr_of(ubases),
        .x = ds4_vk_addr_of(xf),
        .dst_gate = ds4_vk_addr_of(og), .dst_up = ds4_vk_addr_of(ou),
        .entries = ds4_vk_addr_of(entries), .offsets = ds4_vk_addr_of(offsets),
        .tile_expert = ds4_vk_addr_of(texp), .tile_entry0 = ds4_vk_addr_of(te0),
        .tile_count = ds4_vk_addr_of(tcnt),
        .in_dim = IN, .out_dim = OUT, .n_slots = SLOTS, .n_tokens = NTOK };
    const q80_t4_down_args tdown = {
        .down_bases = ds4_vk_addr_of(dbases),
        .mid = ds4_vk_addr_of(mf), .dst = ds4_vk_addr_of(od),
        .entries = ds4_vk_addr_of(entries), .offsets = ds4_vk_addr_of(offsets),
        .tile_expert = ds4_vk_addr_of(texp), .tile_entry0 = ds4_vk_addr_of(te0),
        .tile_count = ds4_vk_addr_of(tcnt),
        .in_dim = IN2, .out_dim = OUT2, .n_slots = SLOTS, .n_tokens = NTOK };
    /* hoist arms write to their own outputs so the T4 reference survives */
    const q80_t4_pair_args hpair = {
        .gate_bases = ds4_vk_addr_of(gbases),
        .up_bases = ds4_vk_addr_of(ubases),
        .x = ds4_vk_addr_of(xf),
        .dst_gate = ds4_vk_addr_of(ohg), .dst_up = ds4_vk_addr_of(ohu),
        .entries = ds4_vk_addr_of(entries), .offsets = ds4_vk_addr_of(offsets),
        .tile_expert = ds4_vk_addr_of(texp), .tile_entry0 = ds4_vk_addr_of(te0),
        .tile_count = ds4_vk_addr_of(tcnt),
        .in_dim = IN, .out_dim = OUT, .n_slots = SLOTS, .n_tokens = NTOK };
    const q80_t4_down_args hdown = {
        .down_bases = ds4_vk_addr_of(dbases),
        .mid = ds4_vk_addr_of(mf), .dst = ds4_vk_addr_of(ohd),
        .entries = ds4_vk_addr_of(entries), .offsets = ds4_vk_addr_of(offsets),
        .tile_expert = ds4_vk_addr_of(texp), .tile_entry0 = ds4_vk_addr_of(te0),
        .tile_count = ds4_vk_addr_of(tcnt),
        .in_dim = IN2, .out_dim = OUT2, .n_slots = SLOTS, .n_tokens = NTOK };

    /* validate T4 pair gate/up vs the production selected kernel + oracle */
    if (!ds4_vk_begin_cb()) goto done;
    if (!ds4_vk_dispatch(psel, &sgate, sizeof(sgate), (OUT + 3u) / 4u,
                         PAIRS, 1u)) goto done;
    if (!ds4_vk_dispatch(psel, &sup, sizeof(sup), (OUT + 3u) / 4u,
                         PAIRS, 1u)) goto done;
    if (!ds4_vk_submit_cb(true)) goto done;
    if (!ds4_vk_begin_cb()) goto done;
    if (!ds4_vk_dispatch(ppair, &tpair, sizeof(tpair), (OUT + 3u) / 4u,
                         ntiles, 1u)) goto done;
    if (!ds4_vk_submit_cb(true)) goto done;
    {
        double md_g = 0.0, md_u = 0.0, mo_g = 0.0, mo_u = 0.0;
        const float *t4_g = og;
        const float *t4_u = ou;
        (void)md_g; (void)md_u;
        for (uint32_t k = 0; k < 48u; k++) {
            const uint32_t flat = (k * 131u) % PAIRS;
            const uint32_t row = (k * 97u + 13u) % OUT;
            const uint32_t tok = flat / SLOTS;
            const uint32_t e = sel[flat];
            const uint8_t *gr = g8 + (uint64_t)e * EXP1 + (uint64_t)row * ROW1;
            const uint8_t *ur = u8 + (uint64_t)e * EXP1 + (uint64_t)row * ROW1;
            const float refg = q80_t4_dot(gr, xf + (uint64_t)tok * IN, IN);
            const float refu = q80_t4_dot(ur, xf + (uint64_t)tok * IN, IN);
            const float gotg = t4_g[(uint64_t)flat * OUT + row];
            const float gotu = t4_u[(uint64_t)flat * OUT + row];
            const double dg = fabs(refg - gotg) /
                              (fabs(refg) > 1e-3 ? fabs(refg) : 1e-3);
            const double du = fabs(refu - gotu) /
                              (fabs(refu) > 1e-3 ? fabs(refu) : 1e-3);
            if (dg > mo_g) mo_g = dg;
            if (du > mo_u) mo_u = du;
        }
        const bool oracle_ok = isfinite(mo_g) && isfinite(mo_u) &&
                               mo_g <= 1.0e-3 && mo_u <= 1.0e-3;
        printf("QWEN_T4_BENCH validate: gate max_rel=%.3e up max_rel=%.3e "
               "(48 samples, limit=1.0e-3) status=%s\n", mo_g, mo_u,
               oracle_ok ? "PASS" : "FAIL");
        if (!oracle_ok) {
            fprintf(stderr,
                    "QWEN_T4_BENCH oracle gate failed: gate=%.3e up=%.3e "
                    "limit=1.0e-3\n", mo_g, mo_u);
            numeric_ok = false;
        }
    }
    /* down validation */
    if (!ds4_vk_begin_cb()) goto done;
    if (!ds4_vk_dispatch(psel, &sdown, sizeof(sdown), (OUT2 + 3u) / 4u,
                         PAIRS, 1u)) goto done;
    if (!ds4_vk_submit_cb(true)) goto done;
    if (!ds4_vk_begin_cb()) goto done;
    if (!ds4_vk_dispatch(pdown, &tdown, sizeof(tdown), (OUT2 + 127u) / 128u,
                         ntiles, 1u)) goto done;
    if (!ds4_vk_submit_cb(true)) goto done;
    {
        double mo_d = 0.0;
        const float *t4_d = od;
        for (uint32_t k = 0; k < 48u; k++) {
            const uint32_t flat = (k * 131u) % PAIRS;
            const uint32_t row = (k * 97u + 13u) % OUT2;
            const uint32_t e = sel[flat];
            const uint8_t *dr = d8 + (uint64_t)e * EXP2 + (uint64_t)row * ROW2;
            const float ref = q80_t4_dot(dr, mf + (uint64_t)flat * IN2, IN2);
            const float got = t4_d[(uint64_t)flat * OUT2 + row];
            const double dd = fabs(ref - got) /
                              (fabs(ref) > 1e-3 ? fabs(ref) : 1e-3);
            if (dd > mo_d) mo_d = dd;
        }
        const bool oracle_ok = isfinite(mo_d) && mo_d <= 1.0e-3;
        printf("QWEN_T4_BENCH validate: down max_rel=%.3e "
               "(48 samples, limit=1.0e-3) status=%s\n", mo_d,
               oracle_ok ? "PASS" : "FAIL");
        if (!oracle_ok) {
            fprintf(stderr,
                    "QWEN_T4_BENCH down oracle gate failed: %.3e "
                    "limit=1.0e-3\n", mo_d);
            numeric_ok = false;
        }
    }

    /* Bit-exactness gate: each hoisted variant must reproduce the reference
     * T4 outputs byte for byte (same per-entry FMA sequence). */
    {
        const uint8_t *bg = og, *bu = ou, *bd = od;
        const uint8_t *hg = ohg, *hu = ohu, *hd2 = ohd;
        const size_t ng = (size_t)PAIRS * OUT * 4u;
        const size_t nd2 = (size_t)PAIRS * OUT2 * 4u;
        const float *fg = og, *fu = ou, *fd = od;
        const float *fhg = ohg, *fhu = ohu, *fhd = ohd;
        for (uint32_t v = 0; v < 4u; v++) {
            const uint32_t gx = (OUT + 4u * hrows[v] - 1u) / (4u * hrows[v]);
            const uint32_t gd2 = (OUT2 + 4u * hrows[v] - 1u) /
                                 (4u * hrows[v]);
            if (!ds4_vk_begin_cb()) goto done;
            if (!ds4_vk_dispatch(vpair[v], &hpair, sizeof(hpair),
                                 gx, ntiles, 1u)) goto done;
            if (!ds4_vk_submit_cb(true)) goto done;
            if (!ds4_vk_begin_cb()) goto done;
            if (!ds4_vk_dispatch(vdown[v], &hdown, sizeof(hdown),
                                 gd2, ntiles, 1u)) goto done;
            if (!ds4_vk_submit_cb(true)) goto done;
            uint64_t dg = 0, du = 0, dd = 0;
            for (size_t k = 0; k < ng; k++) {
                if (bg[k] != hg[k]) dg++;
                if (bu[k] != hu[k]) du++;
            }
            for (size_t k = 0; k < nd2; k++)
                if (bd[k] != hd2[k]) dd++;
            for (size_t k = 0; k < ng / sizeof(float); k++)
                if (!isfinite(fg[k]) || !isfinite(fu[k]) ||
                    !isfinite(fhg[k]) || !isfinite(fhu[k]))
                    numeric_ok = false;
            for (size_t k = 0; k < nd2 / sizeof(float); k++)
                if (!isfinite(fd[k]) || !isfinite(fhd[k]))
                    numeric_ok = false;
            printf("QWEN_T4_BENCH hoist_%s bitexact: gate_diff=%llu "
                   "up_diff=%llu down_diff=%llu\n", hnm[v],
                   (unsigned long long)dg, (unsigned long long)du,
                   (unsigned long long)dd);
            if (dg != 0u || du != 0u || dd != 0u) {
                fprintf(stderr,
                        "QWEN_T4_BENCH numeric gate failed for hoist_%s\n",
                        hnm[v]);
                numeric_ok = false;
            }
        }
    }

    /* timing: selected gate, selected up, selected down, T4 pair, T4 down */
    const int N = 15;
    double tsel_g[32], tsel_u[32], tsel_d[32], tt4_p[32], tt4_d[32];
    for (int it = 0; it < N; it++) {
        double t0 = now_ms();
        if (!ds4_vk_begin_cb()) goto done;
        if (!ds4_vk_dispatch(psel, &sgate, sizeof(sgate), (OUT + 3u) / 4u,
                             PAIRS, 1u)) goto done;
        if (!ds4_vk_submit_cb(true)) goto done;
        tsel_g[it] = now_ms() - t0;
    }
    for (int it = 0; it < N; it++) {
        double t0 = now_ms();
        if (!ds4_vk_begin_cb()) goto done;
        if (!ds4_vk_dispatch(psel, &sup, sizeof(sup), (OUT + 3u) / 4u,
                             PAIRS, 1u)) goto done;
        if (!ds4_vk_submit_cb(true)) goto done;
        tsel_u[it] = now_ms() - t0;
    }
    for (int it = 0; it < N; it++) {
        double t0 = now_ms();
        if (!ds4_vk_begin_cb()) goto done;
        if (!ds4_vk_dispatch(psel, &sdown, sizeof(sdown), (OUT2 + 3u) / 4u,
                             PAIRS, 1u)) goto done;
        if (!ds4_vk_submit_cb(true)) goto done;
        tsel_d[it] = now_ms() - t0;
    }
    for (int it = 0; it < N; it++) {
        double t0 = now_ms();
        if (!ds4_vk_begin_cb()) goto done;
        if (!ds4_vk_dispatch(ppair, &tpair, sizeof(tpair), (OUT + 3u) / 4u,
                             ntiles, 1u)) goto done;
        if (!ds4_vk_submit_cb(true)) goto done;
        tt4_p[it] = now_ms() - t0;
    }
    for (int it = 0; it < N; it++) {
        double t0 = now_ms();
        if (!ds4_vk_begin_cb()) goto done;
        if (!ds4_vk_dispatch(pdown, &tdown, sizeof(tdown), (OUT2 + 3u) / 4u,
                             ntiles, 1u)) goto done;
        if (!ds4_vk_submit_cb(true)) goto done;
        tt4_d[it] = now_ms() - t0;
    }
    /* timing: hoisted pair/down over the {PK,RROWS} variants */
    double thp[4][32], thd[4][32];
    for (uint32_t v = 0; v < 4u; v++) {
        const uint32_t gx = (OUT + 4u * hrows[v] - 1u) / (4u * hrows[v]);
        const uint32_t gd2 = (OUT2 + 4u * hrows[v] - 1u) / (4u * hrows[v]);
        for (int it = 0; it < N; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) goto done;
            if (!ds4_vk_dispatch(vpair[v], &hpair, sizeof(hpair),
                                 gx, ntiles, 1u)) goto done;
            if (!ds4_vk_submit_cb(true)) goto done;
            thp[v][it] = now_ms() - t0;
        }
        for (int it = 0; it < N; it++) {
            double t0 = now_ms();
            if (!ds4_vk_begin_cb()) goto done;
            if (!ds4_vk_dispatch(vdown[v], &hdown, sizeof(hdown),
                                 gd2, ntiles, 1u)) goto done;
            if (!ds4_vk_submit_cb(true)) goto done;
            thd[v][it] = now_ms() - t0;
        }
    }
    {
        const double msg = median(tsel_g, N), msu = median(tsel_u, N);
        const double msd = median(tsel_d, N);
        const double mtp = median(tt4_p, N), mtd = median(tt4_d, N);
        const double sel_bytes = (double)PAIRS * (EXP1 * 2.0 + EXP2);
        const double t4_bytes = (double)ntiles * (EXP1 * 2.0 + EXP2);
        printf("QWEN_T4_BENCH M=%u slots=10 experts=%u pairs=%u ntiles=%u\n",
               NTOK, NEXP, PAIRS, ntiles);
        printf("QWEN_T4_BENCH selected: gate %.3f ms up %.3f ms down %.3f ms "
               "| total %.3f ms (%.1f GB/s logical)\n",
               msg, msu, msd, msg + msu + msd,
               sel_bytes / ((msg + msu + msd) / 1000.0) / 1e9);
        printf("QWEN_T4_BENCH T4: pair %.3f ms down %.3f ms | total %.3f ms "
               "(%.1f GB/s logical; bytes x%.2f)\n",
               mtp, mtd, mtp + mtd,
               t4_bytes / ((mtp + mtd) / 1000.0) / 1e9, sel_bytes / t4_bytes);
        for (uint32_t v = 0; v < 4u; v++) {
            const double mp = median(thp[v], N), md = median(thd[v], N);
            printf("QWEN_T4_BENCH hoist_%s: pair %.3f ms down %.3f ms | "
                   "total %.3f ms (%.1f GB/s logical) | T4/total %.3fx\n",
                   hnm[v], mp, md, mp + md,
                   t4_bytes / ((mp + md) / 1000.0) / 1e9,
                   (mtp + mtd) / (mp + md));
        }
        printf("QWEN_T4_BENCH speedup selected/T4 = %.3fx\n",
               (msg + msu + msd) / (mtp + mtd));
    }
    if (!numeric_ok)
        fprintf(stderr, "QWEN_T4_BENCH FAIL: numeric validation failed\n");
    else
        printf("QWEN_T4_BENCH numeric gates: PASS\n");
    ok = numeric_ok ? 1 : 0;

done:
    free(counts); free(tmp_off); free(cursor);
    if (gate) ds4_vk_span_release(gate);
    if (up) ds4_vk_span_release(up);
    if (down) ds4_vk_span_release(down);
    if (x) ds4_vk_span_release(x);
    if (mid) ds4_vk_span_release(mid);
    if (og) ds4_vk_span_release(og);
    if (ou) ds4_vk_span_release(ou);
    if (od) ds4_vk_span_release(od);
    if (ohg) ds4_vk_span_release(ohg);
    if (ohu) ds4_vk_span_release(ohu);
    if (ohd) ds4_vk_span_release(ohd);
    if (gsel) ds4_vk_span_release(gsel);
    if (gbases) ds4_vk_span_release(gbases);
    if (ubases) ds4_vk_span_release(ubases);
    if (dbases) ds4_vk_span_release(dbases);
    if (entries) ds4_vk_span_release(entries);
    if (offsets) ds4_vk_span_release(offsets);
    if (texp) ds4_vk_span_release(texp);
    if (te0) ds4_vk_span_release(te0);
    if (tcnt) ds4_vk_span_release(tcnt);
    return ok;
}

int main(int argc, char **argv) {
    (void)argc; (void)argv;
    printf("ds4: qwen vk microbench (qwen shapes, 8700G roofline) N=%d warmup=%d\n", N_ITER, N_WARMUP);
    if (!ds4_gpu_init()) { fprintf(stderr,"ds4_gpu_init failed (no Vulkan?)\n"); return 1; }

    if (getenv("DS4_QWEN_F16_SHADOW_BENCH_ONLY")) {
        const int ok = bench_f16_shadow_econ();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_PREDEQUANT_BENCH_ONLY")) {
        const int ok = bench_predequant_economics();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_BF16_TILED_BENCH_ONLY")) {
        const int ok = bench_bf16_token_tile();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_QSA_Q6_ERR_BENCH_ONLY")) {
        const int ok = bench_qsa_q6k_f32_error();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_IQ4_WAVE64_DIRECT_ONLY")) {
        const int ok = bench_iq4_wave64_direct_gate();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_Q8_0_T4_BENCH_ONLY")) {
        const int ok = bench_qwen_q8_0_selected_t4();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_IQ4_PIPE2_BENCH_ONLY")) {
        const int ok = bench_iq4_pipe2_variants();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_IQ4_KVALUES_LUT_BENCH_ONLY")) {
        const int ok = bench_iq4_packed_kvalues_lut();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_IQ4_PACKED_ACT_BENCH_ONLY")) {
        const int ok = bench_iq4_packed_activation();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_IQ4_COMPLETE_BENCH_ONLY")) {
        const int ok = bench_iq4_complete_path();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_IQ4_WAVE64_Q8_CANDIDATE_BENCH_ONLY")) {
        const int ok = bench_iq4_wave64_q8_candidate();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_IQ4_KSPLIT_BENCH_ONLY")) {
        const int ok = bench_iq4_ksplit();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_IQ4_WAVE32_BENCH_ONLY")) {
        const int ok = bench_iq4_wave32_variants();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_Q5_Q8K_BCAST_BENCH_ONLY")) {
        const int ok = bench_q5_q8k_activation_bcast();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_SHARED_Q5_SPLIT_WEIGHTS_BENCH_ONLY")) {
        const int ok = bench_shared_gate_up_q5_split_weights();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_SHARED_Q5_BATCH_REUSE_BENCH_ONLY")) {
        const int ok = bench_shared_gate_up_q5_batch_reuse();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_Q5_Q8K_PACKED_ACT_BENCH_ONLY")) {
        const int ok = bench_q5_q8k_packed_activation();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_Q5_Q8K_PACKED_WEIGHT_WORDS_BENCH_ONLY")) {
        const int ok = bench_q5_q8k_packed_weight_words();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_Q5_Q8K_TOKTILE_BENCH_ONLY")) {
        const int ok = bench_q5_q8k_toktile();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_ROUTER_F32_TOKTILE_BENCH_ONLY")) {
        const int ok = bench_f32_router_toktile();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_HC_Q8_TOKTILE_BENCH_ONLY")) {
        const int ok = bench_q8_0_hc_toktile();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_HC_Q8A_BENCH_ONLY")) {
        const int ok = bench_q8_0_q8act();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_QSA_ATTN_Q_ROWS8_BENCH_ONLY")) {
        const int ok = bench_q5_qsa_attn_q_rows8_exact();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_Q6_Q8K_PACKED_ACT_BENCH_ONLY")) {
        const int ok = bench_q6_q8k_packed_activation();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_Q6_Q8K_PACKED_WEIGHT_WORDS_BENCH_ONLY")) {
        const int ok = bench_q6_q8k_packed_weight_words();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_HC_Q8_ROWS2_BENCH_ONLY")) {
        const int ok = bench_hc_q8_rows2();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_QSA_ONLINE_PATHOLOGY_ONLY")) {
        const int ok = bench_qsa_online_pathological();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_QSA_COMPACT_BENCH_ONLY")) {
        const int ok = bench_qsa_compact_ceiling();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_QSA_TILED_COMPACT_BENCH_ONLY")) {
        const int ok = bench_qsa_compact_ceiling();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_QSA_SPLITK_BENCH_ONLY")) {
        const int ok = bench_qsa_splitk();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_GDN_CONV_BENCH_ONLY")) {
        const int ok = bench_gdn_conv_geometry();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_HC_MIXER_BENCH_ONLY")) {
        const int ok = bench_hc_mixer();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_SHARED_Q8K_BENCH_ONLY")) {
        const int ok = bench_shared_q8k();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_SHARED_BATCH_GEOM_BENCH_ONLY")) {
        const int ok = bench_shared_gate_up_batch_geometry();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_TILED_ROWS4_BENCH_ONLY")) {
        const int ok = bench_matvec_tiled_rows4();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_QSA_ONLINE_GQA2_PATHOLOGY_ONLY")) {
        const int ok = bench_qsa_online_pathological();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_QSA_ONLINE_GQA2_BENCH_ONLY")) {
        const int ok = bench_qsa_gqa2();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_QSA_ONLINE_BENCH_ONLY")) {
        const int ok = bench_qsa_gqa2();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_QSA_PIPE2_BENCH_ONLY")) {
        const int ok = bench_qsa_gqa2();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_QSA_GQA2_BENCH_ONLY")) {
        const int ok = bench_qsa_gqa2();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_Q4_LOGITS_PACKED_ACT_BENCH_ONLY")) {
        const int ok = bench_q4k_q8k_logits_packed_activation();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_IQ2_Q8K_PACKED_ACT_BENCH_ONLY")) {
        const int ok = bench_iq2_selected_packed_activation();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_IQ2_SUBGROUP_WMMA_M1_BENCH_ONLY")) {
        const int ok = bench_iq2_subgroup_wmma_m1();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_IQ2_SKINNY_ROWS_BENCH_ONLY")) {
        const int ok = bench_iq2_skinny_rows();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_IQ4_SKINNY_ROWS_BENCH_ONLY")) {
        const int ok = bench_iq4_skinny_rows();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_IQ2_GROUPED_ME_BENCH_ONLY")) {
        const int ok = bench_iq2_grouped_me();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_IQ2_DECODE_FREE_BENCH_ONLY")) {
        const int ok = bench_iq2_decode_free();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_IQ4_DECODE_FREE_BENCH_ONLY")) {
        const int ok = bench_iq4_decode_free();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_IQ4_PREDECODED_WMMA_BENCH_ONLY")) {
        const int ok = bench_iq4_wmma(0);
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_IQ4_TRANSIENT_WMMA_BENCH_ONLY")) {
        const int ok = bench_iq4_wmma(1);
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_IQ4_STORE_AUDIT_BENCH_ONLY")) {
        const int ok = bench_iq4_store_audit();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_IQ4_ROWLIST_WMMA_BENCH_ONLY")) {
        const int ok = bench_iq4_rowlist_wmma();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    if (getenv("DS4_QWEN_IQ2_DECODE_REUSE_BENCH_ONLY")) {
        const int ok = bench_iq2_decode_reuse();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }

    // Stream roofline first (driver-allocated 1 GiB)
    {
        void *sin=NULL,*sout=NULL,*ssums=NULL;
        // use span alloc for driver memory path (real backend)
        extern int ds4_vk_span_alloc(void**, uint64_t, bool);
        extern VkDeviceAddress ds4_vk_addr_of(const void*);
        extern void ds4_vk_span_release(void*);
        if (!ds4_vk_span_alloc(&sin, 1ull<<30, false)) return 1;
        if (!ds4_vk_span_alloc(&sout, 1ull<<30, false)) return 1;
        if (!ds4_vk_span_alloc(&ssums, 1ull<<16, false)) return 1;
        memset(sin,0,1ull<<30); memset(sout,0,1ull<<30);
        uint64_t sin_a = ds4_vk_addr_of(sin), sout_a = ds4_vk_addr_of(sout), sums_a = ds4_vk_addr_of(ssums);
        VkPipeline spipe = ds4_vk_pipeline_get(vk_mb_stream_spv, vk_mb_stream_spv_len, NULL);
        if (!spipe) {fprintf(stderr,"stream pipeline failed\n"); return 1;}
        uint32_t n_uvec4 = (1u<<30)/16u;
        uint32_t grid = 16384u;
        double r_gbps, c_gbps;
        double r_ms = stream_bench(spipe, sin_a, sout_a, sums_a, n_uvec4, grid, 0, &r_gbps, 11);
        double c_ms = stream_bench(spipe, sin_a, sout_a, sums_a, n_uvec4, grid, 1, &c_gbps, 11);
        printf("stream READ  1 GiB      : %8.2f ms  %7.1f GB/s  (theoretical 128 GB/s DDR5-8000)\n", r_ms, r_gbps);
        printf("stream COPY  1+1 GiB    : %8.2f ms  %7.1f GB/s\n", c_ms, c_gbps);
        ds4_vk_span_release(sin); ds4_vk_span_release(sout); ds4_vk_span_release(ssums);
    }

    // Qwen HC (10240<->320) decode 1 token vs prefill 32
    {
        double gbps;
        double ms1 = bench_qwen_hc_one(1, &gbps);
        printf("qwen HC 10240<->320 1 tok : %8.3f ms  %7.1f GB/s  (down+up weight %.1f MB)\n", ms1, gbps, (2*3481600)/1e6);
        double ms32 = bench_qwen_hc_one(32, &gbps);
        printf("qwen HC 10240<->320 32 tok: %8.3f ms  %7.1f GB/s  (32x weight)\n", ms32, gbps);
        printf("  -> HC is L2-resident at 1 tok (tiny) vs bandwidth-bound at 32\n");
    }

    // Q5_K matvecs (shared gate/up 2560->640)
    {
        double gbps;
        double ms1 = bench_q5k(2560, 640, 1, &gbps);
        printf("qwen Q5_K 2560->640 1 tok : %8.3f ms  %7.1f GB/s  (%.2f MB)\n", ms1, gbps, (640*10*176)/1e6);
        double ms32 = bench_q5k(2560, 640, 32, &gbps);
        printf("qwen Q5_K 2560->640 32 tok: %8.3f ms  %7.1f GB/s\n", ms32, gbps);
        double msq6 = bench_q6k_q8k(2560, 640, 1, &gbps);
        printf("qwen Q6_K x Q8_K 2560->640 1 tok: %8.3f ms  %7.1f GB/s  (%.2f MB)\n",
               msq6, gbps, (640.0 * 10.0 * 210.0) / 1e6);
        double msq6f = bench_q6k_f32(2560, 640, 1, &gbps);
        printf("qwen Q6_K x F32 2560->640 1 tok:   %8.3f ms  %7.1f GB/s  (%.2f MB)\n",
               msq6f, gbps, (640.0 * 10.0 * 210.0) / 1e6);
        double msq6f4 = bench_q6k_f32(2560, 640, 4, &gbps);
        printf("qwen Q6_K x F32 2560->640 4 tok:   %8.3f ms  %7.1f GB/s\n",
               msq6f4, gbps);
    }

    // Q8_0 matvecs for HC down/up already done; also bench Q8_0 2560->512 router
    {
        double gbps;
        double ms1 = bench_q80(2560, 512, 1, &gbps);
        printf("qwen Q8_0 router 2560->512 1 tok: %8.3f ms  %7.1f GB/s  (%.2f MB)\n", ms1, gbps, (512*80*34)/1e6);
        double ms32 = bench_q80(2560, 512, 32, &gbps);
        printf("qwen Q8_0 router 2560->512 32 tok: %8.3f ms  %7.1f GB/s\n", ms32, gbps);
    }

    // Full output head: real Q4_K x Q8_K geometry, no 4096-row extrapolation.
    {
        double gbps;
        double ms1 = bench_q4k_q8k_output(1, &gbps);
        double p951 = g_last_p95_ms;
        printf("qwen Q4_K x Q8_K output 2560->248320 1 tok: p50 %8.3f ms  p95 %8.3f ms  %7.1f GB/s  (%.2f MB)\n",
               ms1, p951, gbps, (248320.0 * 10.0 * 144.0) / 1e6);
        double ms8 = bench_q4k_q8k_output(8, &gbps);
        double p958 = g_last_p95_ms;
        printf("qwen Q4_K x Q8_K output 2560->248320 8 tok: p50 %8.3f ms  p95 %8.3f ms  %7.1f GB/s  (token-tile A/B)\n",
               ms8, p958, gbps);
        if (getenv("DS4_QWEN_MICROBENCH_SWEEP")) {
            static const uint32_t sweep[] = { 1u, 2u, 4u, 8u,
                                               16u, 32u, 64u, 128u };
            printf("qwen Q4_K x Q8_K output sweep (p50/p95, full 248320 rows):\n");
            for (size_t i = 0; i < sizeof(sweep) / sizeof(sweep[0]); i++) {
                const double ms = bench_q4k_q8k_output(sweep[i], &gbps);
                printf("  N=%-3u  %8.3f / %8.3f ms  %7.1f GB/s\n",
                       sweep[i], ms, g_last_p95_ms, gbps);
            }
        }
    }

    // Q8_0 gate/up for MoE: IQ families are Q8 activation, but bench Q8_0 2560->640 as proxy for IQ2 selected throughput
    {
        double gbps;
        double ms1 = bench_q80(2560, 640, 1, &gbps);
        printf("qwen Q8_0 proxy IQ2 gate 2560->640 1 tok: %8.3f ms  %7.1f GB/s\n", ms1, gbps);
        // Down 640->2560
        double msd = bench_q80(640, 2560, 1, &gbps);
        printf("qwen Q8_0 proxy down 640->2560 1 tok: %8.3f ms  %7.1f GB/s\n", msd, gbps);
        printf("  MoE per layer (10 experts) ~ 10 * (%.2f ms gate + %.2f ms down) = %.1f ms/layer\n", ms1, msd, 10*(ms1+msd));
        printf("  48 layers => ~%.1f ms/token for MoE alone (decode, no ROWLIST)\n", 48*10*(ms1+msd));
        printf("  Prefill 32 tokens tiled would read each expert once: ~%.1f ms/layer ideally\n", (ms1+msd));
    }

    {
        double gbps;
        double ms1 = bench_iq2_selected(1, &gbps);
        printf("qwen IQ2_XS selected 10x 2560->640 1 tok: %8.3f ms  %7.1f GB/s  (%.2f MB weights)\n",
               ms1, gbps, (10.0 * 640.0 * 10.0 * 74.0) / 1e6);
        double ms_iq4 = bench_iq4_selected(1, &gbps, 2560u, 640u);
        printf("qwen IQ4_NL selected 10x 2560->640 1 tok (transpose): %8.3f ms  %7.1f GB/s  (%.2f MB weights)\n",
               ms_iq4, gbps, (10.0 * 640.0 * 80.0 * 18.0) / 1e6);
        double ms_iq4r = bench_iq4_selected(1, &gbps, 640u, 2560u);
        printf("qwen IQ4_NL selected 10x 640->2560 1 tok (decode down): %8.3f ms  %7.1f GB/s  (%.2f MB weights)\n",
               ms_iq4r, gbps, (10.0 * 2560.0 * 20.0 * 18.0) / 1e6);
        double ms_iq4f32 = bench_iq4_f32_selected(1, &gbps, 640u, 2560u);
        printf("qwen IQ4_NL F32-64L selected 10x 640->2560 1 tok (decode down): %8.3f ms  %7.1f GB/s  (%.2f MB weights) [EXPERIMENTAL]\n",
               ms_iq4f32, gbps, (10.0 * 2560.0 * 20.0 * 18.0) / 1e6);
    }

    printf("ds4: qwen vk microbench done (compare with DS4_QWEN_PROFILE=1 DS4_VK_TS=1 model run)\n");
    ds4_gpu_cleanup();
    return 0;
}
