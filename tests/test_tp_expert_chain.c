/* TP-expert full chain island (P03, revisao-p0-p2): the complete MoE body
 * with LOCAL compact input, including rank 1, before any pair run.
 *
 * Builds two synthetic rank-packs (real geometry: 512 experts, gate/up
 * 320-row halves of 74-B IQ2_XS rows, down 2560 rows x 10-block IQ4_NL
 * halves at 192-B stride, 2 layers) through the production writer, then:
 *
 *   EP reference chain (production kernels on a FULL-row arena assembled
 *   from BOTH pack halves): Q8_K input -> gate/up selected out_dim=640 ->
 *   SwiGLU -> Q8_0 mid (full 640) -> compact IQ4_NL x Q8_0 down (360-B
 *   rows) -> weighted routed vector.
 *
 *   TP chain per rank (pack blobs only, arena copied one rank at a time
 *   through ds4_gpu_qwen_pack_arena_import): Q8_K input -> gate/up halves
 *   out_dim=320 -> SwiGLU -> LOCAL Q8_0 mid (320, ten complete blocks) ->
 *   strided kslice down (192-B rows) -> weighted partial.
 *
 * The per-32-block Q8_0 scales are block-local, so the TP half-sum and
 * the EP full chain are the same arithmetic; the only difference is the
 * summation tree (10+10 blocks vs 20 sequential), whose cancellation
 * floor with these magnitudes is ~1e-4 relative.  Thresholds: bit-exact
 * determinism, finiteness, and bounded relaive error 5e-4.
 *
 * Usage: tests/test_tp_expert_chain [DIR]   (DIR default /tmp/qwen_tp_chain_packs;
 * packs are (re)built when missing).
 * Exit code 0 only when every check passes.
 */
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <sys/stat.h>
#include <unistd.h>
#include "ds4_gpu.h"
#include "ds4_qwen_pack.h"

#define CHAIN_LAYERS 2u
#define CHAIN_EXPERTS 512u
#define CHAIN_FF 640u
#define CHAIN_FF_HALF 320u
#define CHAIN_DOWN_ROWS 2560u
#define CHAIN_K_BLOCKS 20u
#define CHAIN_GATE_ROW_B 74u   /* IQ2_XS: 1 block x 74 B over K=256 */
#define CHAIN_DOWN_STRIDE 192u
#define CHAIN_SLOTS 10u
#define CHAIN_ARENA_EXPERTS 4u

static int g_failures;
#define CHECK(cond, ...) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL(%s:%d): ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__); \
            fprintf(stderr, "\n"); \
            g_failures++; \
        } \
    } while (0)

static uint32_t s_rng = 424242;
static uint32_t rng_next(void) {
    s_rng = s_rng * 1103515245u + 12345u;
    return s_rng >> 8;
}

static void fill_bytes(uint8_t *p, uint64_t n, uint32_t seed) {
    const uint32_t save = s_rng;
    s_rng = seed;
    for (uint64_t i = 0; i < n; i++)
        p[i] = (uint8_t)rng_next();
    s_rng = save;
}

static uint16_t f32_to_f16(float v) {
    uint32_t u; memcpy(&u, &v, 4);
    int s = (int)((u >> 31) & 1u), e = (u >> 23) & 0xff, m = u & 0x7fffff;
    if (e == 0xff) return (uint16_t)((s << 15) | 0x7c00 | (m ? 1 : 0));
    e = e - 127 + 15; if (e >= 0x1f) return (uint16_t)((s << 15) | 0x7c00);
    if (e <= 0) { e = 1 - e; m >>= e; if (m == 0) e = 0; }
    return (uint16_t)((s << 15) | (e << 10) | ((m + 0x1000u) >> 13));
}

/* The synthetic weights are random bytes, but every quant block's f16
 * SCALE must decode to a finite value (random f16 produces NaN/Inf).
 * rows = bytes/row_stride; each row holds blocks_per_row blocks of
 * block_bytes at offset 0..; the pack down rows are 192 B with 180 B of
 * blocks (10 x 18) — a flat walk would hit the pad bytes. */
static void patch_block_scales(uint8_t *p, uint64_t bytes, uint64_t row_stride,
                               uint64_t blocks_per_row, uint64_t block_bytes,
                               uint32_t seed) {
    for (uint64_t r = 0; r * row_stride < bytes; r++) {
        for (uint64_t b = 0; b < blocks_per_row; b++) {
            const uint16_t d = f32_to_f16(
                0.05f * (1.0f + (float)((r + b + seed) % 5)));
            uint8_t *q = p + r * row_stride + b * block_bytes;
            if (q + 2u > p + bytes) break;
            q[0] = (uint8_t)(d & 0xff);
            q[1] = (uint8_t)(d >> 8);
        }
    }
}

static int build_packs(const char *dir) {
    for (uint32_t rank = 0; rank < 2u; rank++) {
        char data_tmp[1024], data[1024], man[1024];
        snprintf(data_tmp, sizeof(data_tmp), "%s/pack.r%u.tmp", dir, rank);
        snprintf(data, sizeof(data), "%s/pack.r%u", dir, rank);
        snprintf(man, sizeof(man), "%s/pack.r%u.manifest", dir, rank);
        ds4_qwen_pack_manifest h;
        memset(&h, 0, sizeof(h));
        strcpy(h.magic, DS4_QWEN_PACK_MAGIC);
        h.abi = DS4_QWEN_PACK_ABI_V1;
        h.rank = rank;
        h.world = 2;
        strcpy(h.mode, "expert_tp");
        h.align = DS4_QWEN_PACK_ALIGN_DEFAULT;
        h.layout_version = DS4_QWEN_PACK_LAYOUT_V2;
        ds4_qwen_pack_writer *w = NULL;
        if (!ds4_qwen_pack_writer_begin(&w, data_tmp, &h)) return 1;
        for (uint32_t L = 0; L < CHAIN_LAYERS; L++) {
            ds4_qwen_pack_entry g = {0}, u = {0}, d = {0};
            if (!ds4_qwen_pack_expert_rows_layout(
                    DS4_QWEN_PACK_KIND_EXPERT_GATE, L, 0, CHAIN_EXPERTS,
                    CHAIN_FF, 0, (uint64_t)rank * CHAIN_FF_HALF,
                    CHAIN_FF_HALF, CHAIN_FF, CHAIN_GATE_ROW_B, &g) ||
                !ds4_qwen_pack_expert_rows_layout(
                    DS4_QWEN_PACK_KIND_EXPERT_UP, L, 0, CHAIN_EXPERTS,
                    CHAIN_FF, 0, (uint64_t)rank * CHAIN_FF_HALF,
                    CHAIN_FF_HALF, CHAIN_FF, CHAIN_GATE_ROW_B, &u) ||
                !ds4_qwen_pack_expert_down_layout(
                    rank, L, 0, CHAIN_EXPERTS, CHAIN_DOWN_ROWS,
                    CHAIN_K_BLOCKS, DS4_QWEN_PACK_ALIGN_DEFAULT, &d))
                return 1;
            g.type = 17;
            u.type = 17;
            d.type = 20;
            uint8_t *bg = malloc((size_t)g.file_bytes);
            uint8_t *bu = malloc((size_t)u.file_bytes);
            uint8_t *bd = malloc((size_t)d.file_bytes);
            if (!bg || !bu || !bd) return 1;
            fill_bytes(bg, g.file_bytes, 1000u + L * 7u + rank * 3u);
            fill_bytes(bu, u.file_bytes, 2000u + L * 7u + rank * 3u);
            fill_bytes(bd, d.file_bytes, 3000u + L * 7u + rank * 3u);
            /* IQ2_XS: d(2)+qs(64)+scales(8) = 74 B per 256 block. */
            patch_block_scales(bg, g.file_bytes, CHAIN_GATE_ROW_B, 10u, 74u,
                               5u + L);
            patch_block_scales(bu, u.file_bytes, CHAIN_GATE_ROW_B, 10u, 74u,
                               9u + L);
            patch_block_scales(bd, d.file_bytes, CHAIN_DOWN_STRIDE,
                               CHAIN_K_BLOCKS / 2u, 18u, 3u + L);
            if (!ds4_qwen_pack_writer_append(w, &g, bg, g.file_bytes) ||
                !ds4_qwen_pack_writer_append(w, &u, bu, u.file_bytes) ||
                !ds4_qwen_pack_writer_append(w, &d, bd, d.file_bytes))
                return 1;
            free(bg);
            free(bu);
            free(bd);
        }
        ds4_qwen_pack_writer_commit(&w, data, man);
        if (!ds4_qwen_pack_verify_files(man, data, rank, 2)) return 1;
    }
    return 0;
}

/* Deterministic per-(token,slot) selection and weights: ids within the
 * 4-expert test arena so both chains stay in bounds. */
static void make_selection(uint32_t n_tokens, uint32_t *sel, float *wgt) {
    for (uint32_t t = 0; t < n_tokens; t++) {
        for (uint32_t s = 0; s < CHAIN_SLOTS; s++) {
            const uint32_t idx = t * CHAIN_SLOTS + s;
            sel[idx] = (idx * 3u + t * 2u + s) % CHAIN_ARENA_EXPERTS;
            wgt[idx] = 0.05f + 0.1f * (float)((idx * 7u + 3u) % 9u) +
                       0.5f * (float)((idx + t) % 2u);
        }
    }
}

static void fill_input(float *x, uint32_t n_tokens, uint32_t gate_k,
                       uint32_t seed) {
    const uint32_t save = s_rng;
    s_rng = seed;
    for (uint32_t t = 0; t < n_tokens; t++)
        for (uint32_t i = 0; i < gate_k; i++)
            x[t * gate_k + i] =
                (((float)(int)(rng_next() % 400) - 200.0f) / 100.0f) +
                0.1f * (float)t;
    s_rng = save;
}

static int all_finite(const float *v, uint64_t n) {
    for (uint64_t i = 0; i < n; i++)
        if (!isfinite(v[i])) return 0;
    return 1;
}

static int run_chains(const char *dir) {
    const uint32_t n_tokens = 3u;
    const uint64_t nslots64 = (uint64_t)n_tokens * CHAIN_SLOTS;
    const uint64_t sel_bytes = nslots64 * sizeof(uint32_t);
    const uint64_t wgt_bytes = nslots64 * sizeof(float);
    const uint64_t mid_bytes = nslots64 * CHAIN_FF * sizeof(float);
    const uint64_t mid_half_bytes = nslots64 * CHAIN_FF_HALF * sizeof(float);
    const uint64_t q8_mid_full = nslots64 * (CHAIN_FF / 32u) * 34u;
    const uint64_t q8_mid_half = nslots64 * (CHAIN_FF_HALF / 32u) * 34u;
    const uint64_t part_bytes = nslots64 * CHAIN_DOWN_ROWS * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_tokens * CHAIN_DOWN_ROWS *
                               sizeof(float);
    uint64_t x_bytes = 0u, q8k_bytes = 0u;
    uint32_t gate_k = 256u;
    uint64_t g_row_b = 74u;

    uint32_t *sel = malloc(sel_bytes ? sel_bytes : 1u);
    float *wgt = malloc(wgt_bytes ? wgt_bytes : 1u);
    if (!sel || !wgt) return -1;
    make_selection(n_tokens, sel, wgt);

    /* Full-row arena for the EP reference: 4 experts assembled from the
     * two rank packs (gate/up halves concatenated; down block halves
     * concatenated to 360-B rows). */
    ds4_qwen_pack_loader *packs[2] = {NULL, NULL};
    ds4_qwen_pack_app_expect appx;
    memset(&appx, 0, sizeof(appx));
    /* Adaptive geometry: the synthetic island uses K=256 gate rows (74 B);
     * the REAL packs use K=2560 (740 B) with a mixed IQ2/IQ3 layer set, so
     * fill the app-expect per layer from the manifests themselves. */
    for (uint32_t r = 0; r < 2u; r++) {
        char dp[1024], mp[1024];
        snprintf(dp, sizeof(dp), "%s/pack.r%u", dir, r);
        snprintf(mp, sizeof(mp), "%s/pack.r%u.manifest", dir, r);
        /* First pass: structural open to discover geometry. */
        if (!ds4_qwen_pack_loader_open(mp, dp, r, 2u, false, &packs[r])) {
            fprintf(stderr, "chain: open rank %u pack failed\n", r);
            return -1;
        }
    }
    {
        const ds4_qwen_pack_manifest *pm =
            ds4_qwen_pack_loader_manifest(packs[0]);
        appx.n_layers = pm->entry_count / 3u;
        appx.n_experts = CHAIN_EXPERTS;
        appx.expert_ff = CHAIN_FF;
        appx.gate_row_bytes = CHAIN_GATE_ROW_B;
        appx.down_rows = CHAIN_DOWN_ROWS;
        appx.down_k_blocks = CHAIN_K_BLOCKS;
        appx.down_row_bytes = CHAIN_DOWN_STRIDE;
        appx.align = DS4_QWEN_PACK_ALIGN_DEFAULT;
        appx.gate_type = 17;
        appx.up_type = 17;
        appx.down_type = 20;
    }
    const ds4_qwen_pack_entry *ge0 = ds4_qwen_pack_loader_entry(
        packs[0], ds4_qwen_pack_loader_find(
                      packs[0], DS4_QWEN_PACK_KIND_EXPERT_GATE, 0u));
    if (!ge0) return -1;
    gate_k = ge0->src_row_bytes == 74u ? 256u : 2560u;
    g_row_b = ge0->src_row_bytes;
    if (ge0->src_row_bytes != 74u && ge0->src_row_bytes != 740u) {
        fprintf(stderr, "chain: unsupported gate row bytes %llu\n",
                (unsigned long long)ge0->src_row_bytes);
        return -1;
    }
    x_bytes = (uint64_t)n_tokens * gate_k * sizeof(float);
    q8k_bytes = (uint64_t)n_tokens * (gate_k / 256u) * 292u;
    float *x = malloc((size_t)x_bytes);
    if (!x) return -1;
    fill_input(x, n_tokens, gate_k, 777u);
    if (gate_k != 256u) {
        /* Real packs: 740-B gate rows (K=2560) and mixed IQ2/IQ3 layers. */
        appx.gate_row_bytes = 740;
        for (uint32_t il = 0; il < appx.n_layers && il < 64u; il++) {
            const ds4_qwen_pack_entry *g = ds4_qwen_pack_loader_entry(
                packs[0], ds4_qwen_pack_loader_find(
                              packs[0], DS4_QWEN_PACK_KIND_EXPERT_GATE, il));
            const ds4_qwen_pack_entry *u = ds4_qwen_pack_loader_entry(
                packs[0], ds4_qwen_pack_loader_find(
                              packs[0], DS4_QWEN_PACK_KIND_EXPERT_UP, il));
            if (!g || !u || g->local_row_bytes != u->local_row_bytes) {
                fprintf(stderr, "chain: layer %u entries inconsistent\n", il);
                return -1;
            }
            appx.layer_gate_row_b[il] = (uint16_t)g->local_row_bytes;
            appx.layer_up_row_b[il] = (uint16_t)u->local_row_bytes;
            appx.layer_gate_type[il] =
                g->type != 0u ? (uint16_t)g->type : 17u;
            appx.layer_up_type[il] =
                u->type != 0u ? (uint16_t)u->type : 17u;
        }
    }
    /* Re-open both ranks with the application expectations (R04). */
    for (uint32_t r = 0; r < 2u; r++) {
        ds4_qwen_pack_loader_close(packs[r]);
        packs[r] = NULL;
        char dp[1024], mp[1024];
        snprintf(dp, sizeof(dp), "%s/pack.r%u", dir, r);
        snprintf(mp, sizeof(mp), "%s/pack.r%u.manifest", dir, r);
        if (!ds4_qwen_pack_loader_open_ex(mp, dp, r, 2u, false, &appx,
                                          &packs[r])) {
            fprintf(stderr,
                    "chain: app validation failed rank %u\n", r);
            return -1;
        }
    }

    /* The full-row arena for the EP reference: sized AFTER g_row_b is
     * known (the real packs use 740-B rows; sizing with the 74-B default
     * silently under-allocated and corrupted the arena in the first
     * real-pack run). */
    uint8_t *arena = NULL;
    const uint64_t arena_gate = (uint64_t)CHAIN_ARENA_EXPERTS * CHAIN_FF *
                                g_row_b;
    const uint64_t arena_down = (uint64_t)CHAIN_ARENA_EXPERTS *
                                CHAIN_DOWN_ROWS *
                                (CHAIN_K_BLOCKS * 18u);
    const uint64_t arena_bytes = (2u * arena_gate + arena_down) *
                                 CHAIN_LAYERS;
    if (posix_memalign((void **)&arena, 4096, (size_t)arena_bytes) != 0 ||
        !arena)
        return -1;

    /* Assemble the arena halves from both packs (host read of the mmaps). */
    for (uint32_t L = 0; L < CHAIN_LAYERS; L++) {
        uint8_t *arena_base = arena + (uint64_t)L * (2u * arena_gate +
                                                     arena_down);
        for (uint32_t e = 0; e < CHAIN_ARENA_EXPERTS; e++) {
            for (uint32_t r = 0; r < 2u; r++) {
                const ds4_qwen_pack_entry *g =
                    ds4_qwen_pack_loader_entry(
                        packs[r], ds4_qwen_pack_loader_find(
                                      packs[r], DS4_QWEN_PACK_KIND_EXPERT_GATE,
                                      L));
                const ds4_qwen_pack_entry *u =
                    ds4_qwen_pack_loader_entry(
                        packs[r], ds4_qwen_pack_loader_find(
                                      packs[r], DS4_QWEN_PACK_KIND_EXPERT_UP,
                                      L));
                const ds4_qwen_pack_entry *d =
                    ds4_qwen_pack_loader_entry(
                        packs[r], ds4_qwen_pack_loader_find(
                                      packs[r], DS4_QWEN_PACK_KIND_EXPERT_DOWN,
                                      L));
                if (!g || !u || !d) return -1;
                const uint64_t g_exp = (uint64_t)e * g->local_rows *
                                       g->local_row_bytes;
                const uint64_t u_exp = (uint64_t)e * u->local_rows *
                                       u->local_row_bytes;
                const uint64_t d_exp = (uint64_t)e * d->local_rows *
                                       d->local_row_bytes;
                const uint8_t *gm =
                    (const uint8_t *)ds4_qwen_pack_loader_map(packs[r]);
                /* gate/up rows [r*320, (r+1)*320) into full rows. */
                memcpy(arena_base + e * CHAIN_FF * g_row_b +
                           (uint64_t)r * CHAIN_FF_HALF * g_row_b,
                       gm + g->file_offset + g_exp,
                       (size_t)(CHAIN_FF_HALF * g_row_b));
                memcpy(arena_base + arena_gate +
                           e * CHAIN_FF * g_row_b +
                           (uint64_t)r * CHAIN_FF_HALF * g_row_b,
                       gm + u->file_offset + u_exp,
                       (size_t)(CHAIN_FF_HALF * g_row_b));
                /* down: block half r into full 360-B rows. */
                for (uint64_t row = 0; row < CHAIN_DOWN_ROWS; row++) {
                    memcpy(arena_base + 2u * arena_gate +
                               e * CHAIN_DOWN_ROWS * (CHAIN_K_BLOCKS * 18u) +
                               row * (CHAIN_K_BLOCKS * 18u) +
                               r * (CHAIN_K_BLOCKS / 2u) * 18u,
                           gm + d->file_offset + d_exp + row *
                               d->local_row_bytes,
                           (size_t)((CHAIN_K_BLOCKS / 2u) * 18u));
                }
            }
        }
    }

    if (!ds4_gpu_init()) {
        fprintf(stderr, "chain: ds4_gpu_init failed\n");
        return -1;
    }
    if (ds4_gpu_set_model_map(arena, arena_bytes) != 1) {
        fprintf(stderr, "chain: set_model_map failed\n");
        return -1;
    }

    ds4_gpu_tensor *x_q8k = ds4_gpu_tensor_alloc(q8k_bytes);
    ds4_gpu_tensor *st = ds4_gpu_tensor_alloc(sel_bytes);
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(wgt_bytes);
    ds4_gpu_tensor *gate_full = ds4_gpu_tensor_alloc(mid_bytes);
    ds4_gpu_tensor *up_full = ds4_gpu_tensor_alloc(mid_bytes);
    ds4_gpu_tensor *mid_full = ds4_gpu_tensor_alloc(mid_bytes);
    ds4_gpu_tensor *midq_full = ds4_gpu_tensor_alloc(q8_mid_full);
    ds4_gpu_tensor *part_full = ds4_gpu_tensor_alloc(part_bytes);
    ds4_gpu_tensor *ref_out = ds4_gpu_tensor_alloc(out_bytes);
    ds4_gpu_tensor *gate_half = ds4_gpu_tensor_alloc(mid_half_bytes);
    ds4_gpu_tensor *up_half = ds4_gpu_tensor_alloc(mid_half_bytes);
    ds4_gpu_tensor *mid_half = ds4_gpu_tensor_alloc(mid_half_bytes);
    ds4_gpu_tensor *midq_half = ds4_gpu_tensor_alloc(q8_mid_half);
    ds4_gpu_tensor *part0 = ds4_gpu_tensor_alloc(part_bytes);
    ds4_gpu_tensor *part1 = ds4_gpu_tensor_alloc(part_bytes);
    ds4_gpu_tensor *part1b = ds4_gpu_tensor_alloc(part_bytes);
    if (!x_q8k || !st || !wt || !gate_full || !up_full || !mid_full ||
        !midq_full || !part_full || !ref_out || !gate_half || !up_half ||
        !mid_half || !midq_half || !part0 || !part1 || !part1b) {
        fprintf(stderr, "chain: tensor alloc failed\n");
        return -1;
    }

    CHECK(ds4_gpu_tensor_write(st, 0, sel, sel_bytes) != 0, "sel write");
    CHECK(ds4_gpu_tensor_write(wt, 0, wgt, wgt_bytes) != 0, "wgt write");
    {
        ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(x_bytes);
        CHECK(xt != NULL, "x alloc");
        if (!xt) return -1;
        CHECK(ds4_gpu_tensor_write(xt, 0, x, x_bytes) != 0, "x write");
        CHECK(ds4_gpu_begin_commands() != 0, "begin");
        CHECK(ds4_gpu_qwen_quantize_q8_k_tensor(x_q8k, xt, gate_k,
                                                n_tokens) != 0,
              "input Q8_K");
        CHECK(ds4_gpu_end_commands() != 0, "end quant");
        ds4_gpu_tensor_free(xt);
    }

    /* Per layer: EP reference chain + both rank TP chains. */
    for (uint32_t L = 0; L < CHAIN_LAYERS; L++) {
        const uint64_t ep_gate_off = (uint64_t)L * (2u * arena_gate +
                                                    arena_down);
        const uint64_t ep_up_off = ep_gate_off + arena_gate;
        const uint64_t ep_down_off = ep_gate_off + 2u * arena_gate;
        /* EP reference on the full-row arena (production kernels). */
        CHECK(ds4_gpu_begin_commands() != 0, "ep begin L%u", L);
        bool ok = ds4_gpu_matmul_iq2_xs_q8_k_selected_bases_tensor(
                      gate_full, arena, arena_bytes, ep_gate_off,
                      (uint64_t)CHAIN_FF * g_row_b,
                      CHAIN_ARENA_EXPERTS, CHAIN_SLOTS, gate_k, CHAIN_FF,
                      st, NULL, x_q8k, n_tokens) != 0;
        CHECK(ok, "ep gate L%u", L);
        if (ok) {
            ds4_gpu_dispatch_next_nobarrier();
            ok = ds4_gpu_matmul_iq2_xs_q8_k_selected_bases_tensor(
                up_full, arena, arena_bytes, ep_up_off,
                (uint64_t)CHAIN_FF * g_row_b, CHAIN_ARENA_EXPERTS,
                CHAIN_SLOTS, gate_k, CHAIN_FF, st, NULL, x_q8k,
                n_tokens) != 0;
        }
        CHECK(ok, "ep up L%u", L);
        if (ok)
            ok = ds4_gpu_swiglu_tensor(mid_full, gate_full, up_full,
                                       nslots64 * CHAIN_FF, 0.0f,
                                       1.0f) != 0;
        CHECK(ok, "ep swiglu L%u", L);
        if (ok)
            ok = ds4_gpu_qwen_quantize_q8_0_tensor(
                midq_full, mid_full, CHAIN_FF, nslots64) != 0;
        CHECK(ok, "ep mid q8 L%u", L);
        if (ok)
            ok = ds4_gpu_matmul_iq4_nl_q8_0_selected_bases_tensor(
                part_full, arena, arena_bytes, ep_down_off,
                (uint64_t)CHAIN_DOWN_ROWS * (CHAIN_K_BLOCKS * 18u),
                CHAIN_ARENA_EXPERTS, CHAIN_SLOTS, CHAIN_FF, CHAIN_DOWN_ROWS,
                st, NULL, midq_full, n_tokens) != 0;
        CHECK(ok, "ep down L%u", L);
        if (ok)
            ok = ds4_gpu_hc_weighted_sum_tensor(
                ref_out, part_full, wt, CHAIN_DOWN_ROWS, CHAIN_SLOTS) != 0;
        CHECK(ok, "ep weighted L%u", L);
        CHECK(ds4_gpu_end_commands() != 0, "ep end L%u", L);

        float *ref = malloc((size_t)out_bytes);
        float *pfull = malloc((size_t)part_bytes);
        CHECK(ref && pfull, "ref alloc L%u", L);
        if (ref)
            CHECK(ds4_gpu_tensor_read(ref_out, 0, ref, out_bytes) != 0,
                  "ref read L%u", L);
        if (pfull)
            CHECK(ds4_gpu_tensor_read(part_full, 0, pfull, part_bytes) != 0,
                  "part_full read L%u", L);

        /* TP chain: both ranks, the pack arena imported one rank at a
         * time (P04: never both packs resident for the GPU). */
        float *acc = calloc(out_bytes, 1);
        float *psum = calloc(part_bytes, 1);
        float *p0 = NULL, *p1 = NULL;
        CHECK(acc && psum, "acc alloc L%u", L);
        for (uint32_t r = 0; r < 2u; r++) {
            const ds4_qwen_pack_loader *pk = packs[r];
            const ds4_qwen_pack_manifest *pm =
                ds4_qwen_pack_loader_manifest(pk);
            const uint8_t *map =
                (const uint8_t *)ds4_qwen_pack_loader_map(pk);
            const uint64_t psize = ds4_qwen_pack_loader_bytes(pk);
            const ds4_qwen_pack_entry *g = ds4_qwen_pack_loader_entry(
                pk, ds4_qwen_pack_loader_find(
                        pk, DS4_QWEN_PACK_KIND_EXPERT_GATE, L));
            const ds4_qwen_pack_entry *u = ds4_qwen_pack_loader_entry(
                pk, ds4_qwen_pack_loader_find(
                        pk, DS4_QWEN_PACK_KIND_EXPERT_UP, L));
            const ds4_qwen_pack_entry *d = ds4_qwen_pack_loader_entry(
                pk, ds4_qwen_pack_loader_find(
                        pk, DS4_QWEN_PACK_KIND_EXPERT_DOWN, L));
            CHECK(g && u && d, "pack entries r%u L%u", r, L);
            if (!g || !u || !d) continue;
            uint64_t poffs[DS4_QWEN_PACK_MAX_ENTRIES];
            uint64_t psizes[DS4_QWEN_PACK_MAX_ENTRIES];
            for (uint32_t i = 0; i < pm->entry_count; i++) {
                poffs[i] = pm->entries[i].file_offset;
                psizes[i] = pm->entries[i].file_bytes;
            }
            CHECK(ds4_gpu_qwen_pack_arena_import(
                      map, psize, poffs, psizes, pm->entry_count) != 0,
                  "pack arena import r%u", r);
            const uint64_t g_stride =
                (uint64_t)g->local_rows * g->local_row_bytes;
            const uint64_t u_stride =
                (uint64_t)u->local_rows * u->local_row_bytes;
            const uint64_t d_stride =
                (uint64_t)d->local_rows * d->local_row_bytes;
            CHECK(ds4_gpu_begin_commands() != 0, "tp begin r%u L%u", r, L);
            bool tok = ds4_gpu_matmul_iq2_xs_q8_k_selected_bases_tensor(
                gate_half, map, psize, g->file_offset, g_stride,
                CHAIN_EXPERTS, CHAIN_SLOTS, gate_k, CHAIN_FF_HALF, st, NULL,
                x_q8k, n_tokens) != 0;
            CHECK(tok, "tp gate r%u L%u", r, L);
            if (tok) {
                ds4_gpu_dispatch_next_nobarrier();
                tok = ds4_gpu_matmul_iq2_xs_q8_k_selected_bases_tensor(
                    up_half, map, psize, u->file_offset, u_stride,
                    CHAIN_EXPERTS, CHAIN_SLOTS, gate_k, CHAIN_FF_HALF, st,
                    NULL, x_q8k, n_tokens) != 0;
            }
            CHECK(tok, "tp up r%u L%u", r, L);
            if (tok)
                tok = ds4_gpu_swiglu_tensor(mid_half, gate_half, up_half,
                                            nslots64 * CHAIN_FF_HALF, 0.0f,
                                            1.0f) != 0;
            CHECK(tok, "tp swiglu r%u L%u", r, L);
            if (tok)
                tok = ds4_gpu_qwen_quantize_q8_0_tensor(
                    midq_half, mid_half, CHAIN_FF_HALF, nslots64) != 0;
            CHECK(tok, "tp mid q8 r%u L%u", r, L);
            ds4_gpu_tensor *part = r == 0u ? part0 : part1;
            if (tok)
                tok = ds4_gpu_matmul_iq4_nl_q8_0_selected_kslice_tensor(
                    part, map, psize, d->file_offset, d_stride,
                    CHAIN_EXPERTS, CHAIN_SLOTS, CHAIN_FF_HALF,
                    CHAIN_K_BLOCKS / 2u, CHAIN_DOWN_STRIDE, CHAIN_DOWN_ROWS,
                    st, midq_half, n_tokens) != 0;
            CHECK(tok, "tp down r%u L%u", r, L);
            if (tok && r == 1u) {
                /* Determinism: repeat the rank-1 chain bit-identically. */
                tok = ds4_gpu_matmul_iq4_nl_q8_0_selected_kslice_tensor(
                    part1b, map, psize, d->file_offset, d_stride,
                    CHAIN_EXPERTS, CHAIN_SLOTS, CHAIN_FF_HALF,
                    CHAIN_K_BLOCKS / 2u, CHAIN_DOWN_STRIDE, CHAIN_DOWN_ROWS,
                    st, midq_half, n_tokens) != 0;
                CHECK(tok, "tp down repeat r1 L%u", L);
            }
            CHECK(ds4_gpu_end_commands() != 0, "tp end r%u L%u", r, L);
            float *hp = malloc((size_t)part_bytes);
            CHECK(hp != NULL, "part alloc r%u", r);
            if (hp) {
                CHECK(ds4_gpu_tensor_read(part, 0, hp, part_bytes) != 0,
                      "part read r%u L%u", r, L);
                CHECK(all_finite(hp, nslots64 * CHAIN_DOWN_ROWS),
                      "part finite r%u L%u", r, L);
                if (r == 1u) {
                    float *hb = malloc((size_t)part_bytes);
                    CHECK(hb != NULL, "partb alloc");
                    if (hb) {
                        CHECK(ds4_gpu_tensor_read(part1b, 0, hb,
                                                  part_bytes) != 0,
                              "partb read");
                        double worst = 0.0;
                        for (uint64_t i = 0; i < nslots64 * CHAIN_DOWN_ROWS;
                             i++) {
                            const double dd =
                                fabs((double)hp[i] - (double)hb[i]);
                            if (dd > worst) worst = dd;
                        }
                        CHECK(worst == 0.0,
                              "rank1 determinism diff %.3g", worst);
                        free(hb);
                    }
                }
                /* Accumulate the weighted sum on the host. */
                for (uint32_t t = 0; t < n_tokens; t++) {
                    for (uint32_t s = 0; s < CHAIN_SLOTS; s++) {
                        const uint64_t flat = (uint64_t)t * CHAIN_SLOTS + s;
                        const float w = wgt[flat];
                        for (uint32_t o = 0; o < CHAIN_DOWN_ROWS; o++) {
                            float *dst =
                                acc + (uint64_t)t * CHAIN_DOWN_ROWS + o;
                            *dst += w * hp[flat * CHAIN_DOWN_ROWS + o];
                            psum[flat * CHAIN_DOWN_ROWS + o] +=
                                hp[flat * CHAIN_DOWN_ROWS + o];
                        }
                    }
                }
                free(hp);
            }
            if (r == 0u)
                p0 = malloc((size_t)part_bytes);
            else
                p1 = malloc((size_t)part_bytes);
        }
        /* Raw per-slot partial comparison (before weight): the kslice
         * halves must reconstruct the full compact down within fp noise
         * (10+10 blocks vs 20 sequential — reassociation only; the bound
         * is the documented divergence of P03). */
        if (p0 && p1 && pfull) {
            double worst_rel = 0.0, worst_sum = 0.0;
            uint64_t above = 0, nonfinite = 0;
            for (uint64_t i = 0; i < nslots64 * CHAIN_DOWN_ROWS; i++) {
                const double full = pfull[i];
                const double half = (double)p0[i] + (double)p1[i];
                if (!isfinite(full) || !isfinite(half)) {
                    nonfinite++;
                    continue;
                }
                const double d = fabs(full - half);
                const double scale = fabs(full) + fabs(half) + 1.0;
                const double rel = d / scale;
                if (rel > worst_rel) worst_rel = rel;
                if (d > worst_sum) worst_sum = d;
                if (rel > 5e-4 && d > 1e-2) above++;
            }
            CHECK(worst_rel <= 5e-4,
                  "raw partials rel %.3g (abs %.3g) L%u",
                  worst_rel, worst_sum, L);
            CHECK(nonfinite == 0u, "raw partials non-finite %llu L%u",
                  (unsigned long long)nonfinite, L);
            printf("chain: L%u raw partials worst_rel=%.3g worst_abs=%.3g "
                   "above_bound=%llu nonfinite=%llu\n", L, worst_rel,
                   worst_sum, (unsigned long long)above,
                   (unsigned long long)nonfinite);
        }
        /* Weighted routed sum: same bound. */
        if (ref && acc) {
            double worst_rel = 0.0, worst_abs = 0.0;
            for (uint64_t i = 0; i < (uint64_t)n_tokens * CHAIN_DOWN_ROWS;
                 i++) {
                const double d = fabs((double)acc[i] - (double)ref[i]);
                const double rel = d / (fabs((double)ref[i]) + 1.0);
                if (rel > worst_rel) {
                    worst_rel = rel;
                    worst_abs = d;
                }
            }
            CHECK(worst_rel <= 5e-4,
                  "TP half-sum vs EP reference rel %.3g (abs %.3g) L%u",
                  worst_rel, worst_abs, L);
        }
        free(ref);
        free(pfull);
        free(acc);
        free(psum);
        free(p0);
        free(p1);
    }

    ds4_gpu_tensor_free(x_q8k);
    ds4_gpu_tensor_free(st);
    ds4_gpu_tensor_free(wt);
    ds4_gpu_tensor_free(gate_full);
    ds4_gpu_tensor_free(up_full);
    ds4_gpu_tensor_free(mid_full);
    ds4_gpu_tensor_free(midq_full);
    ds4_gpu_tensor_free(part_full);
    ds4_gpu_tensor_free(ref_out);
    ds4_gpu_tensor_free(gate_half);
    ds4_gpu_tensor_free(up_half);
    ds4_gpu_tensor_free(mid_half);
    ds4_gpu_tensor_free(midq_half);
    ds4_gpu_tensor_free(part0);
    ds4_gpu_tensor_free(part1);
    ds4_gpu_tensor_free(part1b);
    for (uint32_t r = 0; r < 2u; r++)
        ds4_qwen_pack_loader_close(packs[r]);
    free(arena);
    free(sel);
    free(wgt);
    free(x);
    return 0;
}

int main(int argc, char **argv) {
    char dir[1024] = "/tmp/qwen_tp_chain_packs";
    if (argc > 1)
        snprintf(dir, sizeof(dir), "%s", argv[1]);
    struct stat st;
    if (stat(dir, &st) != 0) {
        if (mkdir(dir, 0755) != 0 && errno != EEXIST) {
            fprintf(stderr, "chain: cannot create %s: %s\n", dir,
                    strerror(errno));
            return 1;
        }
    }
    char probe[1024];
    snprintf(probe, sizeof(probe), "%s/pack.r0", dir);
    if (stat(probe, &st) != 0) {
        printf("chain: building synthetic packs in %s\n", dir);
        if (build_packs(dir) != 0) {
            fprintf(stderr, "chain: pack build failed\n");
            return 1;
        }
    }
    if (run_chains(dir) != 0) g_failures++;
    if (g_failures == 0) printf("RESULT=PASS\n");
    else printf("RESULT=FAIL failures=%d\n", g_failures);
    return g_failures != 0;
}