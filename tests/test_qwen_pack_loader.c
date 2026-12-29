/* Island for the pack runtime loader (AUDIT-2026-09-14 P2.4).
 * Builds a small synthetic pack with the writer, then exercises open/find/
 * expert_offset/close.  CPU + /tmp only; byte math validated against the
 * synthetic patterns (no GPU/model/transport). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "ds4_qwen_pack.h"

static int failures;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        printf("FAIL %d: ", __LINE__); \
        printf(__VA_ARGS__); \
        printf("\n"); \
        failures++; \
    } \
} while (0)

static void fill(uint8_t *p, uint64_t n, uint64_t seed) {
    for (uint64_t i = 0; i < n; i++)
        p[i] = (uint8_t)((seed * 2654435761u + i * 131u) & 0xffu);
}

int main(void) {
    char dir[] = "/tmp/qwen_loader_XXXXXX";
    CHECK(mkdtemp(dir) != NULL, "mkdtemp");
    char data[256], tmp[256], man[256];
    snprintf(data, sizeof(data), "%s/p.r0", dir);
    snprintf(tmp, sizeof(tmp), "%s/p.r0.tmp", dir);
    snprintf(man, sizeof(man), "%s/p.r0.manifest", dir);

    ds4_qwen_pack_manifest hdr;
    memset(&hdr, 0, sizeof(hdr));
    strcpy(hdr.magic, DS4_QWEN_PACK_MAGIC);
    hdr.abi = DS4_QWEN_PACK_ABI_V1;
    hdr.rank = 0;
    hdr.world = 2;
    strcpy(hdr.mode, "expert_tp");
    strcpy(hdr.origin_desc, "loader-test");
    hdr.align = 64;

    ds4_qwen_pack_writer *w = NULL;
    CHECK(ds4_qwen_pack_writer_begin(&w, tmp, &hdr), "writer begin");
    ds4_qwen_pack_entry e;
    /* down L0: 2 experts, 8 rows, 20 blocks -> stride 192. */
    CHECK(ds4_qwen_pack_expert_down_layout(0, 0, 0, 2, 8, 20, 64, &e), "down layout");
    uint8_t *b0 = malloc((size_t)e.file_bytes);
    CHECK(!!b0, "alloc down");
    fill(b0, e.file_bytes, 1);
    CHECK(ds4_qwen_pack_writer_append(w, &e, b0, e.file_bytes), "append down");
    /* gate L1: 2 experts, 4 rows of 64 B, rank0 rows [0,2). */
    CHECK(ds4_qwen_pack_expert_rows_layout(DS4_QWEN_PACK_KIND_EXPERT_GATE, 1, 0, 2,
                                            4, 0, 0, 2, 4, 64, &e), "gate layout");
    uint8_t *b1 = malloc((size_t)e.file_bytes);
    CHECK(!!b1, "alloc gate");
    fill(b1, e.file_bytes, 7);
    CHECK(ds4_qwen_pack_writer_append(w, &e, b1, e.file_bytes), "append gate");
    CHECK(ds4_qwen_pack_writer_commit(&w, data, man), "commit");
    CHECK(w == NULL, "writer consumed");

    ds4_qwen_pack_loader *l = NULL;
    CHECK(ds4_qwen_pack_loader_open(man, data, 0, 2, true, &l), "loader open+verify");
    CHECK(ds4_qwen_pack_loader_find(l, DS4_QWEN_PACK_KIND_EXPERT_DOWN, 0) == 0, "find down");
    CHECK(ds4_qwen_pack_loader_find(l, DS4_QWEN_PACK_KIND_EXPERT_GATE, 1) == 1, "find gate L1");
    CHECK(ds4_qwen_pack_loader_find(l, DS4_QWEN_PACK_KIND_EXPERT_UP, 0) ==
              ds4_qwen_pack_loader_find(l, DS4_QWEN_PACK_KIND_EXPERT_UP, 999),
          "missing kind returns entry_count");
    uint64_t o = 0;
    CHECK(ds4_qwen_pack_loader_expert_offset(l, 0, 0, &o) && o == 0, "down e0 off");
    CHECK(ds4_qwen_pack_loader_expert_offset(l, 0, 1, &o) &&
              o == (uint64_t)8 * 192, "down e1 off");
    CHECK(ds4_qwen_pack_loader_expert_offset(l, 1, 1, &o) &&
              o == (uint64_t)2 * 8 * 192 + 1 * 2 * 64,
          "gate e1 off (blob off 3072 + expert span 128)");
    CHECK(!ds4_qwen_pack_loader_expert_offset(l, 1, 2, &o), "gate e2 rejected");
    const ds4_qwen_pack_entry *de = ds4_qwen_pack_loader_entry(l, 0);
    CHECK(de && de->k_blocks_local == 10 && de->local_row_bytes == 192,
          "entry fields round-trip");
    ds4_qwen_pack_loader_close(l);

    /* Reject wrong rank. */
    CHECK(!ds4_qwen_pack_loader_open(man, data, 1, 2, false, &l), "rank mismatch rejected");

    free(b0);
    free(b1);
    remove(data);
    remove(man);
    rmdir(dir);
    if (failures == 0) printf("RESULT=PASS\n");
    else printf("RESULT=FAIL failures=%d\n", failures);
    return failures != 0;
}
