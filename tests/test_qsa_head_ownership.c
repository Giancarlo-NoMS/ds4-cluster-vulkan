/* E4c.2 / QSA head-ownership truth island.
 *
 * Question: does a full QSA-by-head partition (12 query heads + the
 * matching 1 KV head per rank) put enough compute behind ONE distributed
 * reconstruction per QSA layer to be profitable on the current pair?
 *
 * Contract (Phase 0, verified in ds4.c + vk_qwen_attention_indexed_*):
 *   24 query heads, 2 KV heads, head_dim 256, GQA 12 (24/2 == 12/1).
 *   query heads [0,12) -> KV head 0 ; query heads [12,24) -> KV head 1.
 *   attn_q output is head-major [24][256] (Q and gate interleaved, split by
 *   split_q_gate); attn_k/attn_v output [2][256]; raw KV cache rows are
 *   [n_kv_heads][256] packed BF16; attn_output is Q5_K [6144 -> 2560].
 *
 * Ownership:
 *   rank0: Q/gate rows [0,3072), KV head 0;  rank1: rows [3072,6144), KV 1.
 *
 * The island measures, with production kernels at real shapes:
 *   FULL  body: 24Q + 2KV + full attn_output projection
 *   LOCAL body: 12Q + 1KV + attn_output k-window partial
 * and proves:
 *   local(12Q,KV0) == full[heads 0..11]  and  local(12Q,KV1) == full[12..23]
 *   partial0 + partial1 ~= full attn_output.
 */
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>
#include "ds4_gpu.h"

#define N_EMBD   2560u
#define HD       256u
#define NQ       24u
#define NKV      2u
#define NQHALF   12u
#define ROT      64u
#define NIDXH    4u
#define IDXHD    128u
#define Q_BLOCKS 10u
#define Q5_BLK   176u
#define Q6_BLK   210u
#define Q8K_BLK  292u
#define Q5_ROW   (Q_BLOCKS * Q5_BLK)    /* 1760 */
#define Q6_ROW   (Q_BLOCKS * Q6_BLK)    /* 2100 */
#define OUT_ROW  (24u * Q5_BLK)         /* 4224 */
#define KV_DIM   (NKV * HD)             /* 512  */
#define PK_BYTES 2u                     /* bf16 */
#define N_KV_MAX 2051u
#define SPLITK   8u
#define WARMUPS  4u
#define SAMPLES  25u
#define LAYERS   12u

static uint32_t s_rng = 0x1234abcd;
static uint32_t rng_next(void) {
    s_rng = s_rng * 1103515245u + 12345u;
    return s_rng >> 8;
}
static uint16_t f32_to_f16(float v) {
    uint32_t u; memcpy(&u, &v, 4);
    int s = (int)((u >> 31) & 1u), e = (u >> 23) & 0xff, m = u & 0x7fffff;
    if (e == 0xff) return (uint16_t)((s << 15) | 0x7c00 | (m ? 1 : 0));
    e = e - 127 + 15; if (e >= 0x1f) return (uint16_t)((s << 15) | 0x7c00);
    if (e <= 0) { e = 1 - e; m >>= e; if (m == 0) e = 0; }
    return (uint16_t)((s << 15) | (e << 10) | ((m + 0x1000u) >> 13));
}
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}
static int cmp_d(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}
static int g_failures;
#define CHECK(cond, ...) \
    do { if (!(cond)) { fprintf(stderr, "FAIL(%s:%d): ", __FILE__, __LINE__); \
         fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); g_failures++; } } while (0)

/* ---- arena ---- */
static uint8_t *g_arena;
static uint64_t g_arena_size, g_off_q5_full, g_off_q5_l0, g_off_q5_l1;
static uint64_t g_off_k_full, g_off_k_l0, g_off_k_l1;
static uint64_t g_off_v_full, g_off_v_l0, g_off_v_l1;
static uint64_t g_off_out, g_off_qnorm, g_off_knorm, g_off_inorm;
static uint64_t g_off_idxq, g_off_idxk;
static uint64_t arena_alloc(uint64_t bytes) {
    static uint64_t used;
    bytes = (bytes + 4095u) & ~4095ull;
    const uint64_t off = used;
    used += bytes;
    if (used > g_arena_size) { fprintf(stderr, "arena overflow\n"); exit(1); }
    return off;
}

/* ---- tensors ---- */
static ds4_gpu_tensor *t_xf32, *t_xq8k, *t_out, *t_q, *t_gate, *t_k, *t_v;
static ds4_gpu_tensor *t_kfull, *t_vfull, *t_k0, *t_v0, *t_k1, *t_v1;
static ds4_gpu_tensor *t_attn_out, *t_selected, *t_scores;
static ds4_gpu_tensor *t_split_o, *t_split_ml;
static ds4_gpu_tensor *t_outq8k, *t_idxq, *t_idxraw;

/* ---- component runners ---- */
typedef int (*fn_t)(void);
static int bc(void) { return ds4_gpu_begin_commands() != 0; }
static int ec(void) { return ds4_gpu_end_commands() != 0; }

static int run_q_proj(uint64_t off, uint32_t rows) {
    if (!bc()) return 0;
    for (unsigned l = 0; l < LAYERS; l++)
        if (!ds4_gpu_matmul_q5_k_q8_k_tensor(t_out, g_arena, g_arena_size,
                off, N_EMBD, rows, t_xq8k, 1)) return 0;
    return ec();
}
static int r_qp_full(void) { return run_q_proj(g_off_q5_full, 12288u); }
static int r_qp_l0(void)   { return run_q_proj(g_off_q5_l0, 6144u); }
static int r_qp_l1(void)   { return run_q_proj(g_off_q5_l1, 6144u); }

static int run_kv(unsigned full, unsigned rank) {
    const uint64_t ko = full ? g_off_k_full : (rank ? g_off_k_l1 : g_off_k_l0);
    const uint64_t vo = full ? g_off_v_full : (rank ? g_off_v_l1 : g_off_v_l0);
    const uint32_t rows = full ? 512u : 256u;
    if (!bc()) return 0;
    for (unsigned l = 0; l < LAYERS; l++) {
        if (!ds4_gpu_matmul_q6_k_tensor(t_out, g_arena, g_arena_size, ko,
                                        N_EMBD, rows, t_xf32, 1)) return 0;
        if (!ds4_gpu_matmul_q6_k_tensor(t_out, g_arena, g_arena_size, vo,
                                        N_EMBD, rows, t_xf32, 1)) return 0;
    }
    return ec();
}
static int r_kv_full(void) { return run_kv(1u, 0u); }
static int r_kv_l0(void)   { return run_kv(0u, 0u); }
static int r_kv_l1(void)   { return run_kv(0u, 1u); }

static int q_norm_rope(unsigned nq) {
    if (!bc()) return 0;
    for (unsigned l = 0; l < LAYERS; l++) {
        if (!ds4_gpu_qwen_split_q_gate_tensor(t_q, t_gate, t_out, nq, HD))
            return 0;
        if (!ds4_gpu_rms_norm_weight_rows_tensor(t_q, t_q, g_arena,
                g_arena_size, g_off_qnorm, HD, nq, 1e-6f)) return 0;
        if (!ds4_gpu_qwen_rope_multi_tensor(t_q, 1, nq, HD, ROT, 7u, 1e6f))
            return 0;
    }
    return ec();
}
static int r_qnr_full(void) { return q_norm_rope(NQ); }
static int r_qnr_loc(void)  { return q_norm_rope(NQHALF); }

static int k_norm_rope(unsigned nkv) {
    if (!bc()) return 0;
    for (unsigned l = 0; l < LAYERS; l++) {
        if (!ds4_gpu_rms_norm_weight_rows_tensor(t_k, t_k, g_arena,
                g_arena_size, g_off_knorm, HD, nkv, 1e-6f)) return 0;
        if (!ds4_gpu_qwen_rope_multi_tensor(t_k, 1, nkv, HD, ROT, 7u, 1e6f))
            return 0;
    }
    return ec();
}
static int r_knr_full(void) { return k_norm_rope(NKV); }
static int r_knr_loc(void)  { return k_norm_rope(1u); }

static int cache_write_fixture(void) {   /* setup only: pack the fixture */
    if (!bc()) return 0;
    if (!ds4_gpu_qwen_f32_to_packed_tensor(t_kfull, t_k, KV_DIM, 2u) ||
        !ds4_gpu_qwen_f32_to_packed_tensor(t_vfull, t_v, KV_DIM, 2u) ||
        !ds4_gpu_qwen_f32_to_packed_tensor(t_k0, t_k, HD, 2u) ||
        !ds4_gpu_qwen_f32_to_packed_tensor(t_v0, t_v, HD, 2u)) return 0;
    ds4_gpu_tensor *k1src = ds4_gpu_tensor_view(t_k, HD * 4u, HD * 4u);
    ds4_gpu_tensor *v1src = ds4_gpu_tensor_view(t_v, HD * 4u, HD * 4u);
    if (!k1src || !v1src) return 0;
    const int ok = ds4_gpu_qwen_f32_to_packed_tensor(t_k1, k1src, HD, 2u) &&
                   ds4_gpu_qwen_f32_to_packed_tensor(t_v1, v1src, HD, 2u);
    ds4_gpu_tensor_free(k1src);
    ds4_gpu_tensor_free(v1src);
    return ec() && ok;
}
static int cache_write(unsigned mode) {
    ds4_gpu_tensor *kd = mode == 0u ? t_kfull : (mode == 1u ? t_k0 : t_k1);
    ds4_gpu_tensor *vd = mode == 0u ? t_vfull : (mode == 1u ? t_v0 : t_v1);
    ds4_gpu_tensor *ks = t_k, *vs = t_v;
    ds4_gpu_tensor *kv = NULL, *vv = NULL;
    uint32_t n = KV_DIM;
    if (mode == 2u) {
        kv = ds4_gpu_tensor_view(t_k, HD * 4u, HD * 4u);
        vv = ds4_gpu_tensor_view(t_v, HD * 4u, HD * 4u);
        if (!kv || !vv) { ds4_gpu_tensor_free(kv); ds4_gpu_tensor_free(vv);
                          return 0; }
        ks = kv; vs = vv; n = HD;
    } else if (mode == 1u) {
        n = HD;
    }
    if (!bc()) { ds4_gpu_tensor_free(kv); ds4_gpu_tensor_free(vv); return 0; }
    for (unsigned l = 0; l < LAYERS; l++) {
        if (!ds4_gpu_qwen_f32_to_packed_tensor(kd, ks, n, 2u) ||
            !ds4_gpu_qwen_f32_to_packed_tensor(vd, vs, n, 2u)) {
            ds4_gpu_tensor_free(kv); ds4_gpu_tensor_free(vv);
            return 0;
        }
    }
    const int ok = ec();
    ds4_gpu_tensor_free(kv);
    ds4_gpu_tensor_free(vv);
    return ok;
}
static int r_cw_full(void) { return cache_write(0u); }
static int r_cw_l0(void)   { return cache_write(1u); }
static int r_cw_l1(void)   { return cache_write(2u); }

static unsigned g_sel_count = 2017u;
static ds4_gpu_tensor *g_q_rank1;   /* q view at head 12 (ownership) */
static int g_skip_reduce;
static int attention(unsigned nq, unsigned nkv, unsigned rank) {
    const ds4_gpu_tensor *kc = nkv == NKV ? t_kfull : (rank ? t_k1 : t_k0);
    const ds4_gpu_tensor *vc = nkv == NKV ? t_vfull : (rank ? t_v1 : t_v0);
    const ds4_gpu_tensor *qc = rank ? g_q_rank1 : t_q;
    if (!bc()) return 0;
    for (unsigned l = 0; l < LAYERS; l++) {
        if (!ds4_gpu_qwen_attention_indexed_tiled_raw_splitk_tensor(
                t_split_o, t_split_ml, qc, kc, vc, t_selected,
                g_sel_count, nq, nkv, HD, SPLITK, 0u, nkv)) return 0;
        if (!g_skip_reduce &&
            !ds4_gpu_qwen_attention_indexed_tiled_compact_splitk_reduce_tensor(
                t_attn_out, t_split_o, t_split_ml, nq, SPLITK, HD)) return 0;
    }
    return ec();
}
static int split1_only(unsigned nq, unsigned nkv, unsigned rank) {
    const ds4_gpu_tensor *kc = nkv == NKV ? t_kfull : (rank ? t_k1 : t_k0);
    const ds4_gpu_tensor *vc = nkv == NKV ? t_vfull : (rank ? t_v1 : t_v0);
    const ds4_gpu_tensor *qc = rank ? g_q_rank1 : t_q;
    if (!bc()) return 0;
    for (unsigned l = 0; l < LAYERS; l++)
        if (!ds4_gpu_qwen_attention_indexed_tiled_raw_splitk_tensor(
                t_split_o, t_split_ml, qc, kc, vc, t_selected,
                g_sel_count, nq, nkv, HD, SPLITK, 0u, nkv)) return 0;
    return ec();
}
static int reduce_only(void) {
    if (!bc()) return 0;
    for (unsigned l = 0; l < LAYERS; l++)
        if (!ds4_gpu_qwen_attention_indexed_tiled_compact_splitk_reduce_tensor(
                t_attn_out, t_split_o, t_split_ml, NQ, SPLITK, HD)) return 0;
    return ec();
}
static int r_at_full(void) { return attention(NQ, NKV, 0u); }
static int r_at_l0(void)   { return attention(NQHALF, 1u, 0u); }
static int r_at_l1(void)   { return attention(NQHALF, 1u, 1u); }

static int r_split1_full(void) { return split1_only(NQ, NKV, 0u); }
static int r_split1_loc(void) { return split1_only(NQHALF, 1u, 0u); }
static int r_at_splitk(void) {
    if (!bc()) return 0;
    for (unsigned l = 0; l < LAYERS; l++)
        if (!ds4_gpu_qwen_attention_indexed_tiled_raw_splitk_tensor(
                t_split_o, t_split_ml, t_q, t_kfull, t_vfull, t_selected,
                g_sel_count, NQ, NKV, HD, SPLITK, 0u, NKV)) return 0;
    return ec();
}

static int epilogue(unsigned n) {
    if (!bc()) return 0;
    for (unsigned l = 0; l < LAYERS; l++) {
        if (!ds4_gpu_qwen_f16_round_tensor(t_attn_out, t_attn_out, n))
            return 0;
        if (!ds4_gpu_qwen_sigmoid_mul_tensor(t_out, t_attn_out, t_gate, n))
            return 0;
    }
    return ec();
}
static int r_ep_full(void) { return epilogue(NQ * HD); }
static int r_ep_loc(void)  { return epilogue(NQHALF * HD); }

static int run_out_proj(unsigned mode) {
    if (!bc()) return 0;
    for (unsigned l = 0; l < LAYERS; l++) {
        int ok;
        if (mode == 0u)
            ok = ds4_gpu_matmul_q5_k_q8_k_tensor(t_out, g_arena, g_arena_size,
                     g_off_out, NQ * HD, N_EMBD, t_outq8k, 1);
        else
            ok = ds4_gpu_matmul_q5_k_q8_k_kslice_tensor(t_out, g_arena,
                     g_arena_size, g_off_out, NQ * HD,
                     (mode - 1u) * 3072u, 3072u, N_EMBD, t_outq8k);
        if (!ok) return 0;
    }
    return ec();
}
static int r_op_full(void) { return run_out_proj(0u); }
static int r_op_l0(void)   { return run_out_proj(1u); }
static int r_op_l1(void)   { return run_out_proj(2u); }

static int r_indexer(void) {
    if (!bc()) return 0;
    for (unsigned l = 0; l < LAYERS; l++) {
        /* indexer q projection 2560->512 (Q5_K), k projection 2560->128
         * (Q6_K), then the production raw-cache selector over n_kv rows. */
        if (!ds4_gpu_matmul_q5_k_q8_k_tensor(t_out, g_arena, g_arena_size,
                g_off_q5_full, N_EMBD, 512u, t_xq8k, 1)) return 0;
        if (!ds4_gpu_matmul_q6_k_tensor(t_out, g_arena, g_arena_size,
                g_off_k_full, N_EMBD, 128u, t_xf32, 1)) return 0;
        if (!ds4_gpu_qwen_qsa_select_model_tensor(t_selected, t_scores,
                t_idxq, t_idxraw, N_KV_MAX, NIDXH, IDXHD, 4u, 2048u,
                g_arena, g_arena_size, g_off_inorm, ROT, 1e6f)) return 0;
    }
    return ec();
}

/* ---- interleaved timing ---- */
typedef struct { const char *name; fn_t f[3]; double ms[3]; } qcase;
static qcase g_cases[16];
static unsigned g_ncases;
static void add_case(const char *name, fn_t a, fn_t b, fn_t c) {
    if (g_ncases >= 16u) return;
    g_cases[g_ncases].name = name;
    g_cases[g_ncases].f[0] = a; g_cases[g_ncases].f[1] = b;
    g_cases[g_ncases].f[2] = c;
    g_ncases++;
}
static int time_all(void) {
    static double acc[16][3][SAMPLES];
    for (unsigned w = 0; w < WARMUPS; w++)
        for (unsigned c = 0; c < g_ncases; c++)
            for (unsigned v = 0; v < 3u; v++)
                if (g_cases[c].f[v] && !g_cases[c].f[v]()) {
                    fprintf(stderr, "TIMING warmup fail case=%s var=%u\n",
                            g_cases[c].name, v);
                    return 0;
                }
    for (unsigned s = 0; s < SAMPLES; s++)
        for (unsigned c = 0; c < g_ncases; c++)
            for (unsigned v = 0; v < 3u; v++) {
                if (!g_cases[c].f[v]) continue;
                const double t0 = now_ms();
                if (!g_cases[c].f[v]()) {
                    fprintf(stderr, "TIMING sample fail case=%s var=%u\n",
                            g_cases[c].name, v);
                    return 0;
                }
                acc[c][v][s] = now_ms() - t0;
            }
    for (unsigned c = 0; c < g_ncases; c++)
        for (unsigned v = 0; v < 3u; v++) {
            if (!g_cases[c].f[v]) continue;
            double tmp[SAMPLES];
            memcpy(tmp, acc[c][v], sizeof(tmp));
            qsort(tmp, SAMPLES, sizeof(tmp[0]), cmp_d);
            g_cases[c].ms[v] = tmp[SAMPLES / 2];
        }
    return 1;
}
static void print_table(const char *tag) {
    printf("== %s\n", tag);
    printf("%-18s %9s %9s %9s %10s %9s\n", "COMPONENT", "full", "loc0",
           "loc1", "max_local", "saving");
    double tf = 0.0, tl = 0.0, trepl = 0.0;
    for (unsigned c = 0; c < g_ncases; c++) {
        const double f = g_cases[c].ms[0], l0 = g_cases[c].ms[1],
                     l1 = g_cases[c].ms[2];
        if (!g_cases[c].f[1] && !g_cases[c].f[2]) {
            printf("%-18s %9.4f %9s %9s %10s %9s  [replicated]\n",
                   g_cases[c].name, f, "-", "-", "-", "-");
            trepl += f;
            continue;
        }
        const double ml = l0 > l1 ? l0 : l1;
        printf("%-18s %9.4f %9.4f %9.4f %10.4f %+9.4f\n", g_cases[c].name,
               f, l0, l1, ml, f - ml);
        tf += f;
        tl += ml;
    }
    printf("%-18s %9.4f %9s %9s %10.4f %+9.4f  (split part, 12 layers)\n",
           "SUBTOTAL(split)", tf, " ", " ", tl, tf - tl);
    printf("%-18s %9.4f  replicated total\n", "REPLICATED", trepl);
    printf("%-18s %9.4f  local+repl = %.4f  saved = %+.4f ms/token\n",
           "TOTAL", tf + trepl, tl + trepl, tf - tl);
}

int main(void) {
    g_skip_reduce = getenv("QSA_SKIP_REDUCE") != NULL;
    g_arena_size = 256ull * 1024ull * 1024ull;
    g_arena = calloc(1, (size_t)g_arena_size);
    if (!g_arena) { fprintf(stderr, "oom\n"); return 1; }
    g_off_q5_full = arena_alloc(12288ull * Q5_ROW);
    g_off_q5_l0   = arena_alloc(6144ull * Q5_ROW);
    g_off_q5_l1   = arena_alloc(6144ull * Q5_ROW);
    g_off_k_full  = arena_alloc(512ull * Q6_ROW);
    g_off_k_l0    = arena_alloc(256ull * Q6_ROW);
    g_off_k_l1    = arena_alloc(256ull * Q6_ROW);
    g_off_v_full  = arena_alloc(512ull * Q6_ROW);
    g_off_v_l0    = arena_alloc(256ull * Q6_ROW);
    g_off_v_l1    = arena_alloc(256ull * Q6_ROW);
    g_off_out     = arena_alloc(2560ull * OUT_ROW);
    g_off_qnorm   = arena_alloc(HD * 4u);
    g_off_knorm   = arena_alloc(HD * 4u);
    g_off_inorm   = arena_alloc(IDXHD * 4u);
    g_off_idxq    = arena_alloc(NIDXH * IDXHD * 2u * 2u); /* dummy weight */
    g_off_idxk    = arena_alloc(IDXHD * 2u * 2u);
    for (uint64_t i = 0; i < g_arena_size; i++) g_arena[i] = (uint8_t)rng_next();
    struct { uint64_t off, rows, row, dblk, blk; } wr[] = {
        { g_off_q5_full, 12288u, Q5_ROW, 10u, Q5_BLK },
        { g_off_q5_l0,   6144u,  Q5_ROW, 10u, Q5_BLK },
        { g_off_q5_l1,   6144u,  Q5_ROW, 10u, Q5_BLK },
        { g_off_k_full,  512u,   Q6_ROW, 10u, Q6_BLK },
        { g_off_k_l0,    256u,   Q6_ROW, 10u, Q6_BLK },
        { g_off_k_l1,    256u,   Q6_ROW, 10u, Q6_BLK },
        { g_off_v_full,  512u,   Q6_ROW, 10u, Q6_BLK },
        { g_off_v_l0,    256u,   Q6_ROW, 10u, Q6_BLK },
        { g_off_v_l1,    256u,   Q6_ROW, 10u, Q6_BLK },
        { g_off_out,     2560u,  OUT_ROW, 24u, Q5_BLK },
    };
    for (unsigned w = 0; w < sizeof(wr)/sizeof(wr[0]); w++)
        for (uint64_t r = 0; r < wr[w].rows; r++)
            for (uint64_t b = 0; b < wr[w].dblk; b++) {
                uint8_t *blk = g_arena + wr[w].off + r * wr[w].row + b * wr[w].blk;
                const uint16_t d = f32_to_f16(0.02f * (1.0f + (float)(b % 5u)));
                if (wr[w].blk == Q5_BLK) { blk[0] = d & 0xff; blk[1] = d >> 8;
                                           blk[2] = d & 0xff; blk[3] = d >> 8; }
                else { blk[208] = d & 0xff; blk[209] = d >> 8; }
            }
    float *nrm = (float *)(g_arena + g_off_qnorm);
    for (unsigned i = 0; i < HD; i++) nrm[i] = 1.0f;
    memcpy(g_arena + g_off_knorm, nrm, HD * 4u);
    float *inrm = (float *)(g_arena + g_off_inorm);
    for (unsigned i = 0; i < IDXHD; i++) inrm[i] = 1.0f;
    memcpy(g_arena + g_off_q5_l0, g_arena + g_off_q5_full, 6144ull * Q5_ROW);
    memcpy(g_arena + g_off_q5_l1, g_arena + g_off_q5_full + 6144ull * Q5_ROW,
           6144ull * Q5_ROW);
    memcpy(g_arena + g_off_k_l0, g_arena + g_off_k_full, 256ull * Q6_ROW);
    memcpy(g_arena + g_off_k_l1, g_arena + g_off_k_full + 256ull * Q6_ROW,
           256ull * Q6_ROW);
    memcpy(g_arena + g_off_v_l0, g_arena + g_off_v_full, 256ull * Q6_ROW);
    memcpy(g_arena + g_off_v_l1, g_arena + g_off_v_full + 256ull * Q6_ROW,
           256ull * Q6_ROW);

    if (!ds4_gpu_init()) { fprintf(stderr, "gpu init failed\n"); return 1; }
    if (ds4_gpu_set_model_map(g_arena, g_arena_size) != 1) {
        fprintf(stderr, "set_model_map failed\n"); return 1;
    }
    const uint64_t f4 = sizeof(float);
    t_xf32   = ds4_gpu_tensor_alloc(N_EMBD * f4);
    t_xq8k   = ds4_gpu_tensor_alloc(Q_BLOCKS * Q8K_BLK);
    t_out    = ds4_gpu_tensor_alloc(12288ull * f4);
    t_q      = ds4_gpu_tensor_alloc(NQ * HD * f4);
    t_gate   = ds4_gpu_tensor_alloc(NQ * HD * f4);
    t_k      = ds4_gpu_tensor_alloc(KV_DIM * f4);
    t_v      = ds4_gpu_tensor_alloc(KV_DIM * f4);
    t_kfull  = ds4_gpu_tensor_alloc(N_KV_MAX * KV_DIM * PK_BYTES);
    t_vfull  = ds4_gpu_tensor_alloc(N_KV_MAX * KV_DIM * PK_BYTES);
    t_k0     = ds4_gpu_tensor_alloc(N_KV_MAX * HD * PK_BYTES);
    t_v0     = ds4_gpu_tensor_alloc(N_KV_MAX * HD * PK_BYTES);
    t_k1     = ds4_gpu_tensor_alloc(N_KV_MAX * HD * PK_BYTES);
    t_v1     = ds4_gpu_tensor_alloc(N_KV_MAX * HD * PK_BYTES);
    t_attn_out = ds4_gpu_tensor_alloc(NQ * HD * f4);
    t_selected = ds4_gpu_tensor_alloc(N_KV_MAX * sizeof(uint32_t));
    t_scores   = ds4_gpu_tensor_alloc(N_KV_MAX * f4);
    t_split_o  = ds4_gpu_tensor_alloc(NQ * 16ull * HD * f4);
    t_split_ml = ds4_gpu_tensor_alloc(NQ * 16ull * 2ull * f4);
    t_outq8k   = ds4_gpu_tensor_alloc(24u * Q8K_BLK);
    t_idxq     = ds4_gpu_tensor_alloc(NIDXH * IDXHD * f4);
    t_idxraw   = ds4_gpu_tensor_alloc(N_KV_MAX * IDXHD * f4);
    if (!t_xf32 || !t_xq8k || !t_out || !t_q || !t_gate || !t_k || !t_v ||
        !t_kfull || !t_vfull || !t_k0 || !t_v0 || !t_k1 || !t_v1 ||
        !t_attn_out || !t_selected || !t_scores || !t_split_o || !t_split_ml ||
        !t_outq8k || !t_idxq || !t_idxraw) {
        fprintf(stderr, "tensor alloc failed\n"); return 1;
    }
    g_q_rank1 = ds4_gpu_tensor_view(t_q, NQHALF * HD * f4, NQHALF * HD * f4);
    if (!g_q_rank1) { fprintf(stderr, "q rank1 view failed\n"); return 1; }
    float xf[N_EMBD], xq[NQ * HD], xkv[KV_DIM], xidx[NIDXH * IDXHD];
    for (unsigned i = 0; i < N_EMBD; i++)
        xf[i] = ((float)(int)(rng_next() % 2000) - 1000.0f) / 250.0f;
    for (unsigned i = 0; i < NQ * HD; i++)
        xq[i] = ((float)(int)(rng_next() % 2000) - 1000.0f) / 250.0f;
    for (unsigned i = 0; i < KV_DIM; i++)
        xkv[i] = ((float)(int)(rng_next() % 2000) - 1000.0f) / 250.0f;
    for (unsigned i = 0; i < NIDXH * IDXHD; i++)
        xidx[i] = ((float)(int)(rng_next() % 2000) - 1000.0f) / 250.0f;
    uint32_t sel[N_KV_MAX];
    for (unsigned i = 0; i < N_KV_MAX; i++) sel[i] = i;
    if (!ds4_gpu_tensor_write(t_xf32, 0, xf, sizeof(xf)) ||
        !ds4_gpu_tensor_write(t_q, 0, xq, sizeof(xq)) ||
        !ds4_gpu_tensor_write(t_k, 0, xkv, sizeof(xkv)) ||
        !ds4_gpu_tensor_write(t_v, 0, xkv, sizeof(xkv)) ||
        !ds4_gpu_tensor_write(t_idxq, 0, xidx, sizeof(xidx)) ||
        !ds4_gpu_tensor_write(t_out, 0, xq, sizeof(xq)) ||
        !ds4_gpu_tensor_write(t_selected, 0, sel, sizeof(sel)) ||
        !bc() ||
        !ds4_gpu_qwen_quantize_q8_k_tensor(t_xq8k, t_xf32, N_EMBD, 1) ||
        !ds4_gpu_qwen_quantize_q8_k_tensor(t_outq8k, t_out, NQ * HD, 1) ||
        !ec()) {
        fprintf(stderr, "activation setup failed\n"); return 1;
    }
    /* KV fixtures: every row valid, full row = KV0 || KV1, local ranks get
     * their own head bytes (host-built deterministic BF16 patterns so the
     * ownership proof does not depend on allocator garbage). */
    {
        const uint64_t nrows = N_KV_MAX;
        uint8_t *full_k = malloc(nrows * KV_DIM * PK_BYTES);
        uint8_t *l0_k = malloc(nrows * HD * PK_BYTES);
        uint8_t *l1_k = malloc(nrows * HD * PK_BYTES);
        uint8_t *full_v = malloc(nrows * KV_DIM * PK_BYTES);
        uint8_t *l0_v = malloc(nrows * HD * PK_BYTES);
        uint8_t *l1_v = malloc(nrows * HD * PK_BYTES);
        if (!full_k || !l0_k || !l1_k || !full_v || !l0_v || !l1_v) {
            fprintf(stderr, "fixture oom\n"); return 1;
        }
        for (uint64_t r = 0; r < nrows; r++)
            for (uint64_t b = 0; b < HD; b++) {
                const uint16_t v0 = (uint16_t)(0x3f00u | ((r * 7u + b) & 0x7fu));
                const uint16_t v1 = (uint16_t)(0x3e80u | ((r * 11u + b * 3u) & 0x7fu));
                memcpy(full_k + r * KV_DIM * PK_BYTES + b * 2u, &v0, 2u);
                memcpy(full_k + r * KV_DIM * PK_BYTES + (HD + b) * 2u, &v1, 2u);
                memcpy(l0_k + r * HD * PK_BYTES + b * 2u, &v0, 2u);
                memcpy(l1_k + r * HD * PK_BYTES + b * 2u, &v1, 2u);
                const uint16_t w0 = (uint16_t)(0x3f80u | ((r * 13u + b) & 0x7fu));
                const uint16_t w1 = (uint16_t)(0x3c00u | ((r * 5u + b * 7u) & 0x7fu));
                memcpy(full_v + r * KV_DIM * PK_BYTES + b * 2u, &w0, 2u);
                memcpy(full_v + r * KV_DIM * PK_BYTES + (HD + b) * 2u, &w1, 2u);
                memcpy(l0_v + r * HD * PK_BYTES + b * 2u, &w0, 2u);
                memcpy(l1_v + r * HD * PK_BYTES + b * 2u, &w1, 2u);
            }
        const int ok =
            ds4_gpu_tensor_write(t_kfull, 0, full_k, nrows * KV_DIM * PK_BYTES) &&
            ds4_gpu_tensor_write(t_k0, 0, l0_k, nrows * HD * PK_BYTES) &&
            ds4_gpu_tensor_write(t_k1, 0, l1_k, nrows * HD * PK_BYTES) &&
            ds4_gpu_tensor_write(t_vfull, 0, full_v, nrows * KV_DIM * PK_BYTES) &&
            ds4_gpu_tensor_write(t_v0, 0, l0_v, nrows * HD * PK_BYTES) &&
            ds4_gpu_tensor_write(t_v1, 0, l1_v, nrows * HD * PK_BYTES);
        free(full_k); free(l0_k); free(l1_k);
        free(full_v); free(l0_v); free(l1_v);
        CHECK(ok, "kv fixture write failed");
        if (!ok) return 1;
    }
    {
        uint8_t fullrow[KV_DIM * PK_BYTES], r0[HD * PK_BYTES],
                r1[HD * PK_BYTES];
        int ok = ds4_gpu_tensor_read(t_kfull, 0, fullrow, sizeof(fullrow)) &&
                 ds4_gpu_tensor_read(t_k0, 0, r0, sizeof(r0)) &&
                 ds4_gpu_tensor_read(t_k1, 0, r1, sizeof(r1));
        CHECK(ok, "kv fixture readback failed");
        if (ok) {
            const int eq0 = memcmp(r0, fullrow, sizeof(r0)) == 0;
            const int eq1 = memcmp(r1, fullrow + HD * PK_BYTES, sizeof(r1)) == 0;
            CHECK(eq0 && eq1, "kv fixture bytes mismatch rank0=%d rank1=%d",
                  eq0, eq1);
            printf("PROOF kv_fixture_bytes rank0=%d rank1=%d\n", eq0, eq1);
        }
    }

    /* ---- ownership proof: local attention == full head slice ---- */
    {
        float *full = malloc(NQ * HD * f4), *l0 = malloc(NQHALF * HD * f4),
              *l1 = malloc(NQHALF * HD * f4);
        unsigned counts[3] = { 64u, 512u, 2017u };
        for (unsigned ci = 0; ci < 3u; ci++) {
            g_sel_count = counts[ci];
            int ok = bc();
            ok = ok && ds4_gpu_qwen_attention_indexed_tiled_raw_splitk_tensor(
                    t_split_o, t_split_ml, t_q, t_kfull, t_vfull, t_selected,
                    g_sel_count, NQ, NKV, HD, SPLITK, 0u, NKV);
            ok = ok && ds4_gpu_qwen_attention_indexed_tiled_compact_splitk_reduce_tensor(
                    t_attn_out, t_split_o, t_split_ml, NQ, SPLITK, HD);
            ok = ok && ec();
            ok = ok && ds4_gpu_tensor_read(t_attn_out, 0, full, NQ * HD * f4);
            ok = ok && bc();
            ok = ok && ds4_gpu_qwen_attention_indexed_tiled_raw_splitk_tensor(
                    t_split_o, t_split_ml, t_q, t_k0, t_v0, t_selected,
                    g_sel_count, NQHALF, 1u, HD, SPLITK, 0u, 1u);
            ok = ok && ds4_gpu_qwen_attention_indexed_tiled_compact_splitk_reduce_tensor(
                    t_attn_out, t_split_o, t_split_ml, NQHALF, SPLITK, HD);
            ok = ok && ec();
            ok = ok && ds4_gpu_tensor_read(t_attn_out, 0, l0, NQHALF * HD * f4);
            ok = ok && bc();
            ok = ok && ds4_gpu_qwen_attention_indexed_tiled_raw_splitk_tensor(
                    t_split_o, t_split_ml, g_q_rank1, t_k1, t_v1, t_selected,
                    g_sel_count, NQHALF, 1u, HD, SPLITK, 0u, 1u);
            ok = ok && ds4_gpu_qwen_attention_indexed_tiled_compact_splitk_reduce_tensor(
                    t_attn_out, t_split_o, t_split_ml, NQHALF, SPLITK, HD);
            ok = ok && ec();
            ok = ok && ds4_gpu_tensor_read(t_attn_out, 0, l1, NQHALF * HD * f4);
            CHECK(ok, "attention ownership dispatches failed (sel=%u)",
                  g_sel_count);
            if (!ok) continue;
            double d0 = 0.0, d1 = 0.0;
            for (unsigned i = 0; i < NQHALF * HD; i++) {
                const double a = fabs((double)l0[i] - (double)full[i]);
                const double b = fabs((double)l1[i] -
                                      (double)full[NQHALF * HD + i]);
                if (a > d0) d0 = a;
                if (b > d1) d1 = b;
            }
            CHECK(d0 == 0.0 && d1 == 0.0,
                  "head-slice mismatch sel=%u rank0=%.3e rank1=%.3e",
                  g_sel_count, d0, d1);
            printf("PROOF attention_ownership sel=%u rank0_max_abs=%.3e "
                   "rank1_max_abs=%.3e (bit-exact expected)\n",
                   g_sel_count, d0, d1);
        }
        free(full); free(l0); free(l1);
    }
    /* ---- windowed ownership with the PRODUCTION full-width raw cache:
     * n_head/n_head_kv stay local (12/1) and the global KV head is
     * selected by kv_head_base/kv_heads_total, so the raw read uses the
     * [slot][n_kv][HD] stride.  Must stay bit-identical to the full
     * per-head partials. ---- */
    {
        float *full = malloc(NQ * HD * f4), *w0 = malloc(NQHALF * HD * f4),
              *w1 = malloc(NQHALF * HD * f4);
        unsigned counts[3] = { 64u, 512u, 2017u };
        for (unsigned ci = 0; ci < 3u; ci++) {
            g_sel_count = counts[ci];
            int ok = bc();
            ok = ok && ds4_gpu_qwen_attention_indexed_tiled_raw_splitk_tensor(
                    t_split_o, t_split_ml, t_q, t_kfull, t_vfull, t_selected,
                    g_sel_count, NQ, NKV, HD, SPLITK, 0u, NKV);
            ok = ok && ds4_gpu_qwen_attention_indexed_tiled_compact_splitk_reduce_tensor(
                    t_attn_out, t_split_o, t_split_ml, NQ, SPLITK, HD);
            ok = ok && ec();
            ok = ok && ds4_gpu_tensor_read(t_attn_out, 0, full, NQ * HD * f4);
            ok = ok && bc();
            ok = ok && ds4_gpu_qwen_attention_indexed_tiled_raw_splitk_tensor(
                    t_split_o, t_split_ml, t_q, t_kfull, t_vfull, t_selected,
                    g_sel_count, NQHALF, 1u, HD, SPLITK, 0u, NKV);
            ok = ok && ds4_gpu_qwen_attention_indexed_tiled_compact_splitk_reduce_tensor(
                    t_attn_out, t_split_o, t_split_ml, NQHALF, SPLITK, HD);
            ok = ok && ec();
            ok = ok && ds4_gpu_tensor_read(t_attn_out, 0, w0,
                                           NQHALF * HD * f4);
            ok = ok && bc();
            ok = ok && ds4_gpu_qwen_attention_indexed_tiled_raw_splitk_tensor(
                    t_split_o, t_split_ml, g_q_rank1, t_kfull, t_vfull,
                    t_selected, g_sel_count, NQHALF, 1u, HD, SPLITK, 1u,
                    NKV);
            ok = ok && ds4_gpu_qwen_attention_indexed_tiled_compact_splitk_reduce_tensor(
                    t_attn_out, t_split_o, t_split_ml, NQHALF, SPLITK, HD);
            ok = ok && ec();
            ok = ok && ds4_gpu_tensor_read(t_attn_out, 0, w1,
                                           NQHALF * HD * f4);
            CHECK(ok, "windowed full-cache dispatches failed (sel=%u)",
                  g_sel_count);
            if (!ok) continue;
            double d0 = 0.0, d1 = 0.0;
            for (unsigned i = 0; i < NQHALF * HD; i++) {
                const double a = fabs((double)w0[i] - (double)full[i]);
                const double b = fabs((double)w1[i] -
                                      (double)full[NQHALF * HD + i]);
                if (a > d0) d0 = a;
                if (b > d1) d1 = b;
            }
            CHECK(d0 == 0.0 && d1 == 0.0,
                  "windowed full-cache mismatch sel=%u rank0=%.3e rank1=%.3e",
                  g_sel_count, d0, d1);
            printf("PROOF attention_window_fullcache sel=%u rank0=%.3e "
                   "rank1=%.3e (bit-exact expected)\n", g_sel_count, d0, d1);
        }
        free(full); free(w0); free(w1);
    }
    /* ---- attn_output reconstruction ---- */
    {
        float *fo = malloc(N_EMBD * f4), *p0 = malloc(N_EMBD * f4),
              *p1 = malloc(N_EMBD * f4);
        int ok = bc();
        ok = ok && ds4_gpu_matmul_q5_k_q8_k_tensor(t_out, g_arena,
                g_arena_size, g_off_out, NQ * HD, N_EMBD, t_outq8k, 1);
        ok = ok && ec();
        ok = ok && ds4_gpu_tensor_read(t_out, 0, fo, N_EMBD * f4);
        ok = ok && bc();
        ok = ok && ds4_gpu_matmul_q5_k_q8_k_kslice_tensor(t_out, g_arena,
                g_arena_size, g_off_out, NQ * HD, 0u, 3072u, N_EMBD, t_outq8k);
        ok = ok && ec();
        ok = ok && ds4_gpu_tensor_read(t_out, 0, p0, N_EMBD * f4);
        ok = ok && bc();
        ok = ok && ds4_gpu_matmul_q5_k_q8_k_kslice_tensor(t_out, g_arena,
                g_arena_size, g_off_out, NQ * HD, 3072u, 3072u, N_EMBD,
                t_outq8k);
        ok = ok && ec();
        ok = ok && ds4_gpu_tensor_read(t_out, 0, p1, N_EMBD * f4);
        CHECK(ok, "attn_output dispatches failed");
        if (ok) {
            double ma = 0.0, mr = 0.0, sq = 0.0, rq = 0.0;
            unsigned nf = 0;
            for (unsigned i = 0; i < N_EMBD; i++) {
                const double r = (double)p0[i] + (double)p1[i];
                const double t = (double)fo[i];
                if (!isfinite(r) || !isfinite(t)) { nf++; continue; }
                const double d = fabs(r - t);
                if (d > ma) ma = d;
                const double rel = fabs(t) > 1e-6 ? d / fabs(t) : d;
                if (rel > mr) mr = rel;
                sq += (r - t) * (r - t);
                rq += t * t;
            }
            CHECK(mr < 5e-4 && nf == 0,
                  "attn_output reconstruction rel=%.3e nonfinite=%u", mr, nf);
            printf("NUM attn_output max_abs=%.3e max_rel=%.3e rms=%.3e "
                   "rel_rms=%.3e nonfinite=%u\n", ma, mr, sqrt(sq / N_EMBD),
                   sqrt(rq) > 0 ? sqrt(sq) / sqrt(rq) : 0.0, nf);
        }
        free(fo); free(p0); free(p1);
    }

    /* ---- timing: N=512 selected (mid), then 64/2017/2051 ---- */
    {
        static const char *names[] = { "q_proj", "kv_proj", "q_norm_rope",
            "k_norm_rope", "kv_cache_write", "attn_online", "epilogue",
            "out_proj", "indexer_repl" };
        fn_t full[] = { r_qp_full, r_kv_full, r_qnr_full, r_knr_full,
            r_cw_full, r_at_full, r_ep_full, r_op_full, r_indexer };
        fn_t l0[] = { r_qp_l0, r_kv_l0, r_qnr_loc, r_knr_loc, r_cw_l0,
            r_at_l0, r_ep_loc, r_op_l0, NULL };
        fn_t l1[] = { r_qp_l1, r_kv_l1, r_qnr_loc, r_knr_loc, r_cw_l1,
            r_at_l1, r_ep_loc, r_op_l1, NULL };
        unsigned counts[4] = { 512u, 64u, 2017u, 2051u };
        for (unsigned ci = 0; ci < 4u; ci++) {
            g_sel_count = counts[ci];
            g_ncases = 0;
            for (unsigned k = 0; k < 9u; k++)
                add_case(names[k], full[k], l0[k], l1[k]);
            add_case("attn_stage1_full", r_split1_full, NULL, NULL);
            add_case("attn_stage1_loc", r_split1_loc, NULL, NULL);
            add_case("attn_reduce", reduce_only, NULL, NULL);
            if (!time_all()) { g_failures++; break; }
            char tag[64];
            snprintf(tag, sizeof(tag), "selected=%u", g_sel_count);
            print_table(tag);
        }
    }
    if (g_failures == 0) printf("RESULT=PASS\n");
    else printf("RESULT=FAIL failures=%d\n", g_failures);
    return g_failures != 0;
}
