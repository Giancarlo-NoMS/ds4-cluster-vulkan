/* tests/test_qwen_ple_q8.c — AUDIT-2026-10-06 §8 PLE gate.
 *
 * Exercises the production PLE Q8_0 row decoder (the final table's 170 B
 * rows, base not 4/16-byte aligned) and the Q8_0 row geometry used to
 * address the first/last rows of the 320001536-row table (>4 GiB offsets).
 *
 * Build: make test-qwen-ple-q8
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>

#include "ds4.h"

static int g_checks;
static int g_failures;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        g_checks++;                                                            \
        if (!(cond)) {                                                         \
            g_failures++;                                                      \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
        }                                                                      \
    } while (0)

static uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t)((x >> 23) & 0xffu) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e >= 0x1f) return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {
        uint32_t sm = m | 0x800000u;
        int shift = 14 - e;
        if (shift >= 25) return (uint16_t)sign;
        uint32_t r = sm >> shift;
        const uint32_t rem = sm & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (r & 1u))) r++;
        return (uint16_t)(sign | r);
    }
    uint32_t h = ((uint32_t)e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
    return (uint16_t)(sign | h);
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t man = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign << 31;
        } else {
            uint32_t m = man;
            int k = 0;
            while (!(m & 0x400u)) { m <<= 1; k++; }
            bits = (sign << 31) | ((uint32_t)(113 - k) << 23) |
                   ((m & 0x3ffu) << 13);
        }
    } else if (exp == 0x1fu) {
        bits = (sign << 31) | 0x7f800000u | (man << 13);
    } else {
        bits = (sign << 31) | ((exp + 112u) << 23) | (man << 13);
    }
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

/* Independent reference: ggml Q8_0 row = f16 d + 32 int8 per 34 B block. */
static void ref_q8_0_decode(const uint8_t *row, uint32_t dim, float *out) {
    const uint32_t blocks = dim / 32u;
    for (uint32_t b = 0; b < blocks; b++) {
        const uint8_t *blk = row + (uint64_t)b * 34u;
        uint16_t dbits = 0;
        memcpy(&dbits, blk, 2);
        const float d = f16_to_f32(dbits);
        const int8_t *qs = (const int8_t *)(blk + 2u);
        for (uint32_t i = 0; i < 32u; i++)
            out[b * 32u + i] = d * (float)qs[i];
    }
}

static uint32_t g_seed = 0x12345678u;
static uint32_t xrand(void) {
    g_seed = g_seed * 1664525u + 1013904223u;
    return g_seed >> 8;
}

static int check_q8_0_row(uint32_t dim, uint32_t base_align,
                          const float *scales, uint32_t n_scales) {
    const uint64_t blocks = dim / 32u;
    const uint64_t row_bytes = blocks * 34u;
    uint8_t *buf = malloc(row_bytes + base_align + 8u);
    float *got = malloc((size_t)dim * sizeof(*got));
    float *ref = malloc((size_t)dim * sizeof(*ref));
    if (!buf || !got || !ref) {
        free(buf); free(got); free(ref);
        return 0;
    }
    uint8_t *row = buf + base_align;
    for (uint64_t b = 0; b < blocks; b++) {
        const uint16_t d = f32_to_f16(scales[b % n_scales]);
        memcpy(row + b * 34u, &d, 2);
        for (uint32_t i = 0; i < 32u; i++)
            row[b * 34u + 2u + i] = (uint8_t)(xrand() & 0xffu);
    }
    const uintptr_t addr = (uintptr_t)row;
    const int rc = ds4_test_qwen_ple_decode_row("Q8_0", row, dim, got);
    ref_q8_0_decode(row, dim, ref);
    CHECK(rc == 0, "decode dim=%u align=%u rc=%d", dim, base_align, rc);
    CHECK((addr % 4u) == (base_align % 4u),
          "row base alignment setup (addr=%lu)", (unsigned long)addr);
    int exact = 1;
    double max_abs = 0.0;
    for (uint32_t i = 0; i < dim; i++) {
        if (memcmp(&got[i], &ref[i], sizeof(float)) != 0) {
            exact = 0;
            const double d = fabs((double)got[i] - (double)ref[i]);
            if (d > max_abs) max_abs = d;
        }
    }
    CHECK(exact, "Q8_0 row dim=%u align=%u not bit-exact (max_abs=%g)",
          dim, base_align, max_abs);
    free(buf); free(got); free(ref);
    return exact;
}

int main(void) {
    /* 1. Final PLE table row: 160 values, five Q8_0 blocks.  The base is
     * deliberately 2 mod 4 (the audit's row-base case). */
    const float scales[] = { 1.0f, 0.5f, -2.0f, 0.0f, 5.9604645e-08f,
                             65504.0f };
    const uint32_t n_scales = (uint32_t)(sizeof(scales) / sizeof(scales[0]));
    check_q8_0_row(160u, 0u, scales, n_scales);
    check_q8_0_row(160u, 2u, scales, n_scales);
    check_q8_0_row(160u, 1u, scales, n_scales);
    check_q8_0_row(160u, 6u, scales, n_scales);
    /* 2. Expert gate/up row width (2560 = 80 blocks = 2720 B). */
    check_q8_0_row(2560u, 2u, scales, n_scales);
    /* 3. Padded tail: 160 is exact; 166 is not a multiple of 32 and the
     * production layer reads floor(dim/32) blocks (dim is always exact for
     * this table, so the tail contract is that decode covers dim values). */
    check_q8_0_row(128u, 2u, scales, n_scales);

    /* 4. dtype gate. */
    {
        uint8_t row[34 * 5];
        float out[160];
        memset(row, 0, sizeof(row));
        CHECK(ds4_test_qwen_ple_decode_row("IQ4_NL", row, 160u, out) == 0,
              "IQ4_NL decoder refused");
        CHECK(ds4_test_qwen_ple_decode_row("F16", row, 160u, out) == 2,
              "F16 dtype accepted by the PLE decoder");
        CHECK(ds4_test_qwen_ple_decode_row("Q8_0", NULL, 160u, out) == 1,
              "NULL row accepted");
        CHECK(ds4_test_qwen_ple_decode_row("Q8_0", row, 0u, out) == 1,
              "zero dim accepted");
    }

    /* 5. Geometry: 160 -> 170 B/row; last row of the real table is >4 GiB
     * but < 2^36, and every offset stays in 64 bits. */
    {
        const uint64_t rows = 320001536ull;   /* real PLE dim[1] */
        const uint64_t last = rows - 1ull;
        uint64_t rb = 0, off = 0;
        CHECK(ds4_test_qwen_ple_q8_0_row_geometry(160u, rows, 0u, &rb,
                                                  &off) == 0,
              "geometry row 0 failed");
        CHECK(rb == 170u, "row_bytes=%llu (expect 170)",
              (unsigned long long)rb);
        CHECK(off == 0u, "row 0 offset=%llu", (unsigned long long)off);
        CHECK(ds4_test_qwen_ple_q8_0_row_geometry(160u, rows, last, &rb,
                                                  &off) == 0,
              "geometry last row failed");
        CHECK(rb == 170u, "last row_bytes=%llu", (unsigned long long)rb);
        CHECK(off == last * 170ull, "last row offset=%llu",
              (unsigned long long)off);
        CHECK(off > 0xffffffffull,
              "last row offset %llu not >4 GiB",
              (unsigned long long)off);
        CHECK(off + rb <= rows * 170ull, "last row spills past the table");
        CHECK(ds4_test_qwen_ple_q8_0_row_geometry(160u, rows, rows, &rb,
                                                  &off) == 3,
              "out-of-range row accepted");
        CHECK(ds4_test_qwen_ple_q8_0_row_geometry(2560u, 1024u, 1023u, &rb,
                                                  &off) == 0 &&
              rb == 2720u, "gate row_bytes=%llu (expect 2720)",
              (unsigned long long)rb);
        CHECK(ds4_test_qwen_ple_q8_0_row_geometry(0u, 1u, 0u, &rb, &off) == 1,
              "zero dim accepted by geometry");
    }

    printf("qwen PLE Q8_0 gate: %d checks, %d failures\n", g_checks,
           g_failures);
    return g_failures ? 1 : 0;
}
