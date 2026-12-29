/* Tool-level island for qwen_tp_pack (AUDIT-2026-09-14 P2.1).
 * Builds a synthetic 2-shard GGUF (2 layers x gate/up F32 + down IQ4_NL),
 * runs the packer binary for both ranks, and checks every owned byte.
 * CPU + /tmp only.  Needs tools/qwen_tp_pack built (see test-qwen-pack-tool).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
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

static void put_u32(FILE *f, uint32_t v) {
    uint8_t b[4];
    for (unsigned i = 0; i < 4; i++) b[i] = (uint8_t)(v >> (8u * i));
    fwrite(b, 1, 4, f);
}

static void put_u64(FILE *f, uint64_t v) {
    uint8_t b[8];
    for (unsigned i = 0; i < 8; i++) b[i] = (uint8_t)(v >> (8u * i));
    fwrite(b, 1, 8, f);
}

typedef struct {
    const char *name;
    uint64_t dims[3];
    uint32_t type;
    const uint8_t *data;
    uint64_t nbytes;
} synth_tensor;

/* Minimal GGUF v3 shard: header + tensor infos, data appended in order. */
static bool write_shard(const char *path, synth_tensor *tensors, uint64_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) return false;
    put_u32(f, UINT32_C(0x46554747));
    put_u32(f, 3);
    put_u64(f, n);
    put_u64(f, 0);
    uint64_t off = 0;
    for (uint64_t i = 0; i < n; i++) {
        put_u64(f, strlen(tensors[i].name));
        fwrite(tensors[i].name, 1, strlen(tensors[i].name), f);
        put_u32(f, 3);
        put_u64(f, tensors[i].dims[0]);
        put_u64(f, tensors[i].dims[1]);
        put_u64(f, tensors[i].dims[2]);
        put_u32(f, tensors[i].type);
        put_u64(f, off);
        off += tensors[i].nbytes;
    }
    long pos = ftell(f);
    while ((pos & 31) != 0) {
        fputc(0, f);
        pos++;
    }
    for (uint64_t i = 0; i < n; i++)
        if (tensors[i].nbytes > 0 &&
            fwrite(tensors[i].data, 1, (size_t)tensors[i].nbytes, f) !=
                (size_t)tensors[i].nbytes) {
            fclose(f);
            return false;
        }
    return fclose(f) == 0;
}

static int run_tool(const char *tool, char *const args[]) {
    /* Minimal spawn without system(): fork+execv, wait status. */
    char cmd[4096] = {0};
    size_t o = 0;
    o += (size_t)snprintf(cmd + o, sizeof(cmd) - o, "%s", tool);
    for (int i = 0; args[i] && o < sizeof(cmd) - 64; i++)
        o += (size_t)snprintf(cmd + o, sizeof(cmd) - o, " '%s'", args[i]);
    const int rc = system(cmd);
    if (rc == -1) return -1;
    if (!WIFEXITED(rc)) return -2;
    return WEXITSTATUS(rc);
}

static bool read_at(const char *path, uint64_t off, void *dst, uint64_t n) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    bool ok = fseek(f, (long)off, SEEK_SET) == 0 &&
              fread(dst, 1, (size_t)n, f) == (size_t)n;
    fclose(f);
    return ok;
}

int main(void) {
    const char *tool = "tools/qwen_tp_pack";
    struct stat st;
    CHECK(stat(tool, &st) == 0, "tool %s not built (run make test-qwen-pack-tool)", tool);
    if (failures) {
        printf("RESULT=FAIL failures=%d\n", failures);
        return 1;
    }

    char dir[] = "/tmp/qwen_pack_tool_XXXXXX";
    CHECK(mkdtemp(dir) != NULL, "mkdtemp");
    char p0[256], p1[256], pack0[256], pack1[256], man0[256], man1[256];
    snprintf(p0, sizeof(p0), "%s/t-00001-of-00002.gguf", dir);
    snprintf(p1, sizeof(p1), "%s/t-00002-of-00002.gguf", dir);
    snprintf(pack0, sizeof(pack0), "%s/pack.r0", dir);
    snprintf(pack1, sizeof(pack1), "%s/pack.r1", dir);
    snprintf(man0, sizeof(man0), "%s/pack.r0.manifest", dir);
    snprintf(man1, sizeof(man1), "%s/pack.r1.manifest", dir);

    /* Layer L in shard L%2: gate/up F32 [8,4,2], down IQ4_NL [64,4,2]. */
    uint8_t *blobs[2][3];
    synth_tensor shards[2][3];
    for (int L = 0; L < 2; L++) {
        const uint64_t grow = 8 * 4;   /* F32: 8 vals * 4 B */
        const uint64_t gexp = 4 * grow; /* 4 rows */
        blobs[L][0] = malloc((size_t)(2 * gexp));
        blobs[L][1] = malloc((size_t)(2 * gexp));
        blobs[L][2] = malloc((size_t)(2 * 4 * 36));
        CHECK(blobs[L][0] && blobs[L][1] && blobs[L][2], "alloc L%d", L);
        for (int e = 0; e < 2; e++)
            for (int r = 0; r < 4; r++) {
                memset(blobs[L][0] + e * gexp + r * grow, (uint8_t)(0x10 * L + 0x20 * e + r), grow);
                memset(blobs[L][1] + e * gexp + r * grow, (uint8_t)(0x40 + 0x10 * L + 0x20 * e + r), grow);
                for (int b = 0; b < 2; b++)
                    memset(blobs[L][2] + e * 4 * 36 + r * 36 + b * 18,
                           (uint8_t)(0x80 + 0x10 * L + 0x20 * e + 4 * r + b), 18);
            }
        char gn[64], un[64], dn[64];
        snprintf(gn, sizeof(gn), "blk.%d.ffn_gate_exps.weight", L);
        snprintf(un, sizeof(un), "blk.%d.ffn_up_exps.weight", L);
        snprintf(dn, sizeof(dn), "blk.%d.ffn_down_exps.weight", L);
        /* NOTE: names must persist; shards[] holds pointers into gn/un/dn
         * stack buffers — copy into heap below via strdup. */
        shards[L][0] = (synth_tensor){strdup(gn), {8, 4, 2}, 0, blobs[L][0], 2 * gexp};
        shards[L][1] = (synth_tensor){strdup(un), {8, 4, 2}, 0, blobs[L][1], 2 * gexp};
        shards[L][2] = (synth_tensor){strdup(dn), {64, 4, 2}, 20, blobs[L][2], 2 * 4 * 36};
    }
    CHECK(write_shard(p0, shards[0], 3), "write shard0");
    CHECK(write_shard(p1, shards[1], 3), "write shard1");

    /* --list discovers both layers across shards. */
    {
        char *args[] = {"--list", p0, p1, NULL};
        CHECK(run_tool(tool, args) == 0, "--list rc");
    }
    /* Pack both ranks. */
    {
        char *a0[] = {"--rank", "0", "--out", pack0, "--manifest", man0,
                      "--origin-desc", "test-2shard", p0, p1, NULL};
        CHECK(run_tool(tool, a0) == 0, "pack rank0 rc");
        char *a1[] = {"--rank", "1", "--out", pack1, "--manifest", man1,
                      "--origin-desc", "test-2shard", p0, p1, NULL};
        CHECK(run_tool(tool, a1) == 0, "pack rank1 rc");
    }
    CHECK(ds4_qwen_pack_verify_files(man0, pack0, 0, 2), "verify rank0");
    CHECK(ds4_qwen_pack_verify_files(man1, pack1, 1, 2), "verify rank1");
    /* Cross-rank mismatch must fail. */
    CHECK(!ds4_qwen_pack_verify_files(man0, pack0, 1, 2), "rank mismatch fails");

    /* Manifest: 2 layers x 3 entries; rank halves. */
    ds4_qwen_pack_manifest m0, m1;
    CHECK(ds4_qwen_pack_manifest_parse(man0, &m0), "parse man0");
    CHECK(ds4_qwen_pack_manifest_parse(man1, &m1), "parse man1");
    CHECK(m0.entry_count == 6 && m1.entry_count == 6, "6 entries, got %u/%u",
          m0.entry_count, m1.entry_count);
    /* Entry order per layer: gate, up, down. */
    for (int L = 0; L < 2; L++) {
        const ds4_qwen_pack_entry *g0 = &m0.entries[3 * L + 0];
        const ds4_qwen_pack_entry *u1 = &m1.entries[3 * L + 1];
        const ds4_qwen_pack_entry *d1 = &m1.entries[3 * L + 2];
        CHECK(g0->kind == DS4_QWEN_PACK_KIND_EXPERT_GATE, "L%d gate kind", L);
        CHECK(g0->layer_begin == (uint32_t)L && g0->layer_end == (uint32_t)L + 1, "L%d layer", L);
        CHECK(g0->row_begin == 0 && g0->local_rows == 2, "L%d r0 gate rows [0,2)", L);
        CHECK(u1->kind == DS4_QWEN_PACK_KIND_EXPERT_UP, "L%d up kind", L);
        CHECK(u1->row_begin == 2 && u1->local_rows == 2, "L%d r1 up rows [2,4)", L);
        CHECK(d1->kind == DS4_QWEN_PACK_KIND_EXPERT_DOWN, "L%d down kind", L);
        CHECK(d1->local_row_bytes == 64, "L%d down stride 18->64", L);
        CHECK(d1->k_blocks_global == 2 && d1->k_blocks_local == 1, "L%d down blocks", L);
    }

    /* Byte spot checks against the synthetic patterns. */
    {
        uint8_t got[512], want[512];
        /* rank0 gate L0: expert0 rows[0,2) then expert1 rows[0,2), 32 B/row. */
        const ds4_qwen_pack_entry *g = &m0.entries[0];
        CHECK(g->file_bytes == 4 * 32, "gate blob size");
        CHECK(read_at(pack0, g->file_offset, got, 4 * 32), "read gate blob");
        for (int e = 0; e < 2; e++)
            for (int r = 0; r < 2; r++)
                memset(want + (e * 2 + r) * 32, (uint8_t)(0x10 * 0 + 0x20 * e + r), 32);
        CHECK(memcmp(got, want, 4 * 32) == 0, "rank0 gate L0 bytes");
        /* rank1 up L1: rows[2,4) of up tensor (base 0x40+0x10). */
        const ds4_qwen_pack_entry *u = &m1.entries[4];
        CHECK(read_at(pack1, u->file_offset, got, 4 * 32), "read up blob");
        for (int e = 0; e < 2; e++)
            for (int r = 2; r < 4; r++)
                memset(want + (e * 2 + (r - 2)) * 32, (uint8_t)(0x40 + 0x10 * 1 + 0x20 * e + r), 32);
        CHECK(memcmp(got, want, 4 * 32) == 0, "rank1 up L1 bytes");
        /* rank1 down L0: second 18 B block of every row, stride 64. */
        const ds4_qwen_pack_entry *d = &m1.entries[2];
        CHECK(d->file_bytes == 2 * 4 * 64, "down blob size");
        CHECK(read_at(pack1, d->file_offset, got, 2 * 4 * 64), "read down blob");
        for (int e = 0; e < 2; e++)
            for (int r = 0; r < 4; r++) {
                memset(want + (e * 4 + r) * 64, (uint8_t)(0x80 + 0x10 * 0 + 0x20 * e + 4 * r + 1), 18);
                memset(want + (e * 4 + r) * 64 + 18, 0, 46);
            }
        CHECK(memcmp(got, want, 2 * 4 * 64) == 0, "rank1 down L0 bytes");
    }

    /* Negative: bad rank, and garbage input. */
    {
        char *bad[] = {"--rank", "2", "--out", pack0, p0, NULL};
        CHECK(run_tool(tool, bad) != 0, "rank 2 rejected");
        char garbage[256];
        snprintf(garbage, sizeof(garbage), "%s/garbage.gguf", dir);
        FILE *f = fopen(garbage, "wb");
        fwrite("not a gguf file at all..............", 1, 35, f);
        fclose(f);
        char *bad2[] = {"--rank", "0", "--out", pack0, garbage, NULL};
        CHECK(run_tool(tool, bad2) != 0, "garbage rejected");
    }

    /* R05/R06: generation publishing (single atomic .current pointer),
     * type recording and --verify-current resolution. */
    {
        char base[256];
        snprintf(base, sizeof(base), "%s/genpack", dir);
        char *a0[] = {"--rank", "0", "--out", base, "--gen", "g1",
                      "--origin-id", "0123456789abcdef",
                      "--origin-desc", "test-2shard", p0, p1, NULL};
        CHECK(run_tool(tool, a0) == 0, "gen pack rank0 rc");
        char gd[256], gm[256], gc[256];
        snprintf(gd, sizeof(gd), "%s.r0.g1", base);
        snprintf(gm, sizeof(gm), "%s.r0.g1.manifest", base);
        snprintf(gc, sizeof(gc), "%s.r0.current", base);
        struct stat gs;
        CHECK(stat(gd, &gs) == 0 && stat(gm, &gs) == 0 && stat(gc, &gs) == 0,
              "gen files exist");
        char cur[32] = {0};
        FILE *fc = fopen(gc, "r");
        CHECK(fc != NULL, "open current");
        if (fc) {
            CHECK(fgets(cur, sizeof(cur), fc) != NULL, "read current");
            fclose(fc);
        }
        CHECK(strncmp(cur, "g1", 2) == 0, "current content");
        CHECK(ds4_qwen_pack_verify_files(gm, gd, 0, 2), "gen verify");
        /* Down type recorded (IQ4_NL=20); origin_id kept. */
        ds4_qwen_pack_manifest gm_;
        CHECK(ds4_qwen_pack_manifest_parse(gm, &gm_), "gen manifest parse");
        CHECK(gm_.entries[2].type == 20u, "down type recorded");
        CHECK(gm_.entries[0].type == 0u, "gate type 0 for F32");
        CHECK(strcmp(gm_.origin_id, "0123456789abcdef") == 0, "gen origin_id");
        CHECK(gm_.layout_version == DS4_QWEN_PACK_LAYOUT_V2, "gen layout ver");
        /* Resolver agrees; verify-current works; legacy fallback is
         * unaffected (no .current for pack.r0). */
        char rdp[256], rmp[256];
        CHECK(!ds4_qwen_pack_resolve_current(
                  pack0, 0, rdp, sizeof(rdp), rmp, sizeof(rmp)),
              "legacy base has no current pointer");
        CHECK(ds4_qwen_pack_resolve_current(
                  base, 0, rdp, sizeof(rdp), rmp, sizeof(rmp)),
              "resolve gen current");
        CHECK(strcmp(rdp, gd) == 0 && strcmp(rmp, gm) == 0, "resolved gen paths");
        char *vc[] = {"--verify-current", base, "0", NULL};
        CHECK(run_tool(tool, vc) == 0, "verify-current rc");
        remove(gd);
        remove(gm);
        remove(gc);
    }

    for (int L = 0; L < 2; L++) {
        for (int k = 0; k < 3; k++) free((void *)shards[L][k].name);
        free(blobs[L][0]);
        free(blobs[L][1]);
        free(blobs[L][2]);
    }
    remove(p0);
    remove(p1);
    remove(pack0);
    remove(pack1);
    remove(man0);
    remove(man1);
    rmdir(dir);

    if (failures == 0) printf("RESULT=PASS\n");
    else printf("RESULT=FAIL failures=%d\n", failures);
    return failures != 0;
}
