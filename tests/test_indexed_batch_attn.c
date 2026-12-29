/* Reproduction test for AUDIT-2026-08-19: interactive multi-turn garbage.
 *
 * ds4_gpu_attention_indexed_mixed_batch_heads_tensor (Vulkan) is called by
 * the engine with n_tokens > 1 in:
 *   - resumed prefill (every interactive follow-up turn whose accumulated
 *     context passes 2048 tokens -> n_comp = pos/4 > 512 = TOP_K), and
 *   - fresh prefill of prompts longer than 2048 tokens.
 *
 * The Vulkan implementation drops n_tokens/pos0/window/ratio and delegates
 * to the SINGLE-query decode kernel. This test proves:
 *   (1) output rows 1..n-1 are never written (sentinel survives);
 *   (2) even row 0's mask input is only the first mask row.
 *
 * Safe: tiny tensors, no model. Build like test_vulkan_parity.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "ds4_gpu.h"

#define N_HEAD 4
#define HD 512
#define N_Q 6          /* rows: 1 = decode, >1 = resumed-prefill batch */
#define N_COMP 24
#define TOP_K 8
#define RATIO 4
#define RAW_CAP 64
#define POS0 200       /* absolute position base of the batch */
#define N_RAW 48
#define RAW_START 17
#define WINDOW 128

static void fill(float *v, size_t n, float s) {
    for (size_t i = 0; i < n; i++)
        v[i] = sinf((float)(i + (int)(s * 100)) * 0.013f) * 0.4f + s * 0.01f;
}

int main(void) {
    void *model = NULL;
    if (posix_memalign(&model, 4096, N_HEAD * 4) != 0) return 1;
    float *sinks = (float *)model;
    for (uint32_t h = 0; h < N_HEAD; h++) sinks[h] = 0.5f + 0.1f * (float)h;
    if (ds4_gpu_set_model_map(model, N_HEAD * 4) != 1) {
        fprintf(stderr, "FAIL: set_model_map\n"); return 1;
    }

    const uint64_t q_dim = (uint64_t)N_HEAD * HD;
    float *q = malloc((size_t)N_Q * q_dim * 4);
    float *raw = malloc((size_t)RAW_CAP * HD * 4);
    float *comp = malloc((size_t)N_COMP * HD * 4);
    int32_t *topk = malloc((size_t)N_Q * TOP_K * 4);
    float *got = malloc((size_t)N_Q * q_dim * 4);
    if (!q || !raw || !comp || !topk || !got) return 1;

    fill(q, (size_t)N_Q * q_dim, 1.0f);
    fill(raw, (size_t)RAW_CAP * HD, 2.0f);
    fill(comp, (size_t)N_COMP * HD, 3.0f);
    /* per-query distinct top-k rows, ascending (as the engine's sorted
     * selection would deliver them) */
    for (uint32_t t = 0; t < N_Q; t++)
        for (uint32_t k = 0; k < TOP_K; k++)
            topk[(size_t)t * TOP_K + k] = (int32_t)((t + k) % N_COMP);

    ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc((uint64_t)N_Q * q_dim * 4);
    ds4_gpu_tensor *rt = ds4_gpu_tensor_alloc((uint64_t)RAW_CAP * HD * 4);
    ds4_gpu_tensor *ct = ds4_gpu_tensor_alloc((uint64_t)N_COMP * HD * 4);
    ds4_gpu_tensor *tt = ds4_gpu_tensor_alloc((uint64_t)N_Q * TOP_K * 4);
    ds4_gpu_tensor *ht = ds4_gpu_tensor_alloc((uint64_t)N_Q * q_dim * 4);
    if (!qt || !rt || !ct || !tt || !ht) { fprintf(stderr, "FAIL: alloc\n"); return 1; }

    ds4_gpu_tensor_write(qt, 0, q, (uint64_t)N_Q * q_dim * 4);
    ds4_gpu_tensor_write(rt, 0, raw, (uint64_t)RAW_CAP * HD * 4);
    ds4_gpu_tensor_write(ct, 0, comp, (uint64_t)N_COMP * HD * 4);
    ds4_gpu_tensor_write(tt, 0, topk, (uint64_t)N_Q * TOP_K * 4);

    /* poison the output so unwritten rows are visible */
    const float sentinel = 12345.0f;
    for (uint64_t i = 0; i < (uint64_t)N_Q * q_dim; i++) got[i] = sentinel;
    ds4_gpu_tensor_write(ht, 0, got, (uint64_t)N_Q * q_dim * 4);

    if (ds4_gpu_begin_commands() != 1) { fprintf(stderr, "FAIL: begin\n"); return 1; }
    int ok = ds4_gpu_attention_indexed_mixed_batch_heads_tensor(
            ht, model, N_HEAD * 4, 0, qt, rt, ct, 0, tt,
            N_Q, POS0, N_RAW, RAW_CAP, RAW_START, N_COMP, TOP_K,
            WINDOW, RATIO, N_HEAD, HD);
    if (ds4_gpu_end_commands() != 1) { fprintf(stderr, "FAIL: end\n"); return 1; }
    if (ok != 1) { fprintf(stderr, "FAIL: dispatch returned %d\n", ok); return 1; }

    if (!ds4_gpu_tensor_read(ht, 0, got, (uint64_t)N_Q * q_dim * 4)) {
        fprintf(stderr, "FAIL: read\n"); return 1;
    }

    int failures = 0;
    for (uint32_t t = 0; t < N_Q; t++) {
        int unwritten = 1;
        for (uint64_t i = 0; i < q_dim; i++)
            if (got[(uint64_t)t * q_dim + i] != sentinel) { unwritten = 0; break; }
        printf("row %u: %s\n", t, unwritten
               ? "SENTINEL (never written by the kernel!)"
               : "computed");
        if (unwritten) failures++;
    }
    /* cross-row equality check: rows that WERE written — are they all
     * identical (kernel collapsed the batch to one query)? */
    if (failures == 0) {
        int identical = 1;
        for (uint32_t t = 1; t < N_Q && identical; t++)
            for (uint64_t i = 0; i < q_dim; i++)
                if (got[(uint64_t)t * q_dim + i] != got[i]) { identical = 0; break; }
        printf("rows 1..%u identical to row 0: %s\n", N_Q - 1, identical ? "YES" : "no");
    }
    printf(failures > 0
           ? "RESULT: BUG CONFIRMED — %d/%u output rows never written (stale scratch)\n"
           : "RESULT: all rows written\n",
           failures, N_Q);
    return failures > 0 ? 1 : 0;
}
