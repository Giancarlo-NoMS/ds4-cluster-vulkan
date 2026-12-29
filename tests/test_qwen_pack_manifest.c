/* Island for the rank-pack contract (AUDIT-2026-09-14 A7/P2).
 * Pure CPU, tmp files only, no GPU/model/transport. */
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

static void fill_pattern(uint8_t *p, uint64_t n, uint64_t seed) {
    for (uint64_t i = 0; i < n; i++)
        p[i] = (uint8_t)((seed * 2654435761u + i * 97u) & 0xffu);
}

/* Insertion-safe single replacement (the mutated lines are NOT all the
 * same length as their originals). */
static char *replace_once(const char *src, const char *needle,
                          const char *repl) {
    const char *hit = strstr(src, needle);
    if (!hit) return NULL;
    const size_t pre = (size_t)(hit - src);
    const size_t n = strlen(src), nl = strlen(needle), rl = strlen(repl);
    char *out = malloc(n - nl + rl + 1u);
    if (!out) return NULL;
    memcpy(out, src, pre);
    memcpy(out + pre, repl, rl);
    strcpy(out + pre + rl, hit + nl);
    return out;
}

int main(void) {
    /* --- frozen-profile layout math (no I/O) --- */
    ds4_qwen_pack_entry down0, down1;
    CHECK(ds4_qwen_pack_expert_down_layout(0, 3, 0, 512, 2560, 20, 64, &down0),
          "down layout r0");
    CHECK(ds4_qwen_pack_expert_down_layout(1, 3, 0, 512, 2560, 20, 64, &down1),
          "down layout r1");
    /* 20 blocks * 18 B = 360 src; half 10 blocks = 180 -> stride 192. */
    CHECK(down0.src_row_bytes == 360u, "src stride %llu", (unsigned long long)down0.src_row_bytes);
    CHECK(down0.local_row_bytes == 192u, "dst stride %llu", (unsigned long long)down0.local_row_bytes);
    CHECK(down0.k_blocks_global == 20u && down0.k_blocks_local == 10u, "blocks");
    CHECK(down0.file_bytes == (uint64_t)512 * 2560 * 192, "down bytes %llu",
          (unsigned long long)down0.file_bytes);
    CHECK(down1.file_bytes == down0.file_bytes, "halves share geometry");
    CHECK(down0.layer_begin == 3 && down0.layer_end == 4, "down layer range");
    CHECK(down0.row_begin == 0 && down0.src_base == 0, "down owns full rows");
    CHECK(down0.src_rows == 2560u, "down src rows");

    ds4_qwen_pack_entry gu, uu;
    CHECK(ds4_qwen_pack_expert_gate_up_layout(0, 0, 512, 824, &gu), "gate_up layout");
    CHECK(ds4_qwen_pack_expert_up_layout(1, 0, 512, 824, &uu), "up layout");
    CHECK(gu.kind == DS4_QWEN_PACK_KIND_EXPERT_GATE, "gate kind");
    CHECK(uu.kind == DS4_QWEN_PACK_KIND_EXPERT_UP, "up kind");
    CHECK(uu.row_begin == 320u, "rank1 rows start at 320");
    CHECK(gu.local_rows == 320u && gu.global_rows == 640u, "rows %llu/%llu",
          (unsigned long long)gu.local_rows, (unsigned long long)gu.global_rows);
    CHECK(gu.file_bytes == (uint64_t)512 * 320 * 824, "gu bytes");
    CHECK(gu.local_row_bytes == gu.src_row_bytes, "verbatim stride preserved");
    {
        ds4_qwen_pack_entry bad;
        CHECK(!ds4_qwen_pack_expert_down_layout(0, 0, 0, 512, 2560, 19, 64, &bad),
              "odd block count must fail");
        CHECK(!ds4_qwen_pack_expert_down_layout(2, 0, 0, 512, 2560, 20, 64, &bad),
              "rank 2 must fail");
        CHECK(!ds4_qwen_pack_expert_gate_up_layout(0, 5, 5, 824, &bad),
              "empty expert range must fail");
    }

    /* --- write + verify round-trip with small synthetic blobs --- */
    char dir[] = "/tmp/qwen_pack_test_XXXXXX";
    CHECK(mkdtemp(dir) != NULL, "mkdtemp");
    char data_tmp[256], data[256], man[256];
    snprintf(data_tmp, sizeof(data_tmp), "%s/pack.tmp", dir);
    snprintf(data, sizeof(data), "%s/pack.r0", dir);
    snprintf(man, sizeof(man), "%s/pack.r0.manifest", dir);

    ds4_qwen_pack_manifest hdr;
    memset(&hdr, 0, sizeof(hdr));
    strcpy(hdr.magic, DS4_QWEN_PACK_MAGIC);
    hdr.abi = DS4_QWEN_PACK_ABI_V1;
    hdr.rank = 0;
    hdr.world = 2;
    strcpy(hdr.mode, "expert_tp");
    strcpy(hdr.origin_desc, "test-origin-3parts");
    hdr.origin_bytes = 79400000000u;
    hdr.align = 64;

    ds4_qwen_pack_writer *w = NULL;
    CHECK(ds4_qwen_pack_writer_begin(&w, data_tmp, &hdr), "writer begin");

    ds4_qwen_pack_entry e1, e2;
    CHECK(ds4_qwen_pack_expert_down_layout(0, 0, 0, 2, 8, 20, 64, &e1), "small down");
    CHECK(ds4_qwen_pack_expert_gate_up_layout(0, 0, 2, 64, &e2), "small gu");
    uint8_t *b1 = malloc((size_t)e1.file_bytes);
    uint8_t *b2 = malloc((size_t)e2.file_bytes);
    CHECK(b1 && b2, "alloc blobs %llu/%llu", (unsigned long long)e1.file_bytes,
          (unsigned long long)e2.file_bytes);
    fill_pattern(b1, e1.file_bytes, 1);
    fill_pattern(b2, e2.file_bytes, 2);
    CHECK(ds4_qwen_pack_writer_append(w, &e1, b1, e1.file_bytes), "append e1");
    CHECK(ds4_qwen_pack_writer_append(w, &e2, b2, e2.file_bytes), "append e2");
    CHECK(ds4_qwen_pack_writer_commit(&w, data, man), "commit");
    CHECK(w == NULL, "writer consumed");

    CHECK(ds4_qwen_pack_verify_files(man, data, 0, 2), "verify round-trip");

    /* Manifest carries the effective identity: all three parts, not one. */
    {
        ds4_qwen_pack_manifest pm;
        CHECK(ds4_qwen_pack_manifest_parse(man, &pm), "reparse");
        CHECK(pm.origin_bytes == 79400000000u, "origin bytes kept");
        CHECK(pm.entry_count == 2, "entry count %u", pm.entry_count);
        /* Offsets honor alignment; blobs do not overlap. */
        CHECK(pm.entries[0].file_offset % 64 == 0, "e0 aligned");
        CHECK(pm.entries[1].file_offset % 64 == 0, "e1 aligned");
        uint64_t a0 = pm.entries[0].file_offset, a1 = a0 + pm.entries[0].file_bytes;
        uint64_t b0 = pm.entries[1].file_offset, b1 = b0 + pm.entries[1].file_bytes;
        CHECK(!(a0 < b1 && b0 < a1), "no overlap");
    }

    /* Corrupt one data byte -> verify must fail. */
    {
        FILE *f = fopen(data, "r+b");
        CHECK(f != NULL, "reopen data");
        if (f) {
            fseek(f, 10, SEEK_SET);
            int c = fgetc(f);
            fseek(f, 10, SEEK_SET);
            fputc(c ^ 0x40, f);
            fclose(f);
        }
        CHECK(!ds4_qwen_pack_verify_files(man, data, 0, 2), "corrupt data must fail");
    }

    /* Wrong expected rank/world -> fail. */
    CHECK(!ds4_qwen_pack_verify_files(man, data, 1, 2), "rank mismatch must fail");

    /* Tampered manifest (overlap) -> validate must fail. */
    {
        ds4_qwen_pack_manifest pm;
        CHECK(ds4_qwen_pack_manifest_parse(man, &pm), "reparse2");
        pm.entries[1].file_offset = pm.entries[0].file_offset;
        FILE *f = fopen(data, "rb");
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fclose(f);
        CHECK(!ds4_qwen_pack_manifest_validate(&pm, (uint64_t)sz, 0, 2),
              "overlap must fail validation");
        /* Bad magic. */
        pm.entries[1].file_offset = pm.entries[0].file_offset + pm.entries[0].file_bytes;
        strcpy(pm.magic, "BOGUS");
        CHECK(!ds4_qwen_pack_manifest_validate(&pm, (uint64_t)sz, 0, 2),
              "bad magic must fail");
    }

    free(b1);
    free(b2);

    /* --- R02/R03/R04: parser strictness and application validation ---
     * Build a valid 3-entry (GATE/UP/DOWN, one layer, two experts) pack
     * and mutate the text manifest to exercise every documented defect. */
    {
        char data_gen[256], man3[256];
        snprintf(data_gen, sizeof(data_gen), "%s/app.r0", dir);
        snprintf(man3, sizeof(man3), "%s/app.r0.manifest", dir);
        ds4_qwen_pack_manifest h3;
        memset(&h3, 0, sizeof(h3));
        strcpy(h3.magic, DS4_QWEN_PACK_MAGIC);
        h3.abi = DS4_QWEN_PACK_ABI_V1;
        h3.rank = 0;
        h3.world = 2;
        strcpy(h3.mode, "expert_tp");
        h3.align = 64;
        h3.layout_version = DS4_QWEN_PACK_LAYOUT_V2;
        strcpy(h3.origin_id,
               "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef");
        ds4_qwen_pack_writer *w3 = NULL;
        CHECK(ds4_qwen_pack_writer_begin(&w3, data_gen, &h3), "app writer begin");
        ds4_qwen_pack_entry g3 = {0}, u3 = {0}, d3 = {0};
        CHECK(ds4_qwen_pack_expert_gate_up_layout(0, 0, 2, 64, &g3), "app gate");
        CHECK(ds4_qwen_pack_expert_up_layout(0, 0, 2, 64, &u3), "app up");
        CHECK(ds4_qwen_pack_expert_down_layout(0, 0, 0, 2, 8, 20, 64, &d3),
              "app down");
        g3.type = 17; u3.type = 17; d3.type = 20;
        uint8_t *bg = malloc((size_t)g3.file_bytes);
        uint8_t *bu = malloc((size_t)u3.file_bytes);
        uint8_t *bd = malloc((size_t)d3.file_bytes);
        CHECK(bg && bu && bd, "app blob alloc");
        fill_pattern(bg, g3.file_bytes, 11);
        fill_pattern(bu, u3.file_bytes, 12);
        fill_pattern(bd, d3.file_bytes, 13);
        CHECK(ds4_qwen_pack_writer_append(w3, &g3, bg, g3.file_bytes), "app ga");
        CHECK(ds4_qwen_pack_writer_append(w3, &u3, bu, u3.file_bytes), "app up");
        CHECK(ds4_qwen_pack_writer_append(w3, &d3, bd, d3.file_bytes), "app dn");
        CHECK(ds4_qwen_pack_writer_commit(&w3, data_gen, man3), "app commit");
        free(bg); free(bu); free(bd);

        const ds4_qwen_pack_app_expect appx = {
            .n_layers = 1, .n_experts = 2, .expert_ff = 640,
            .gate_row_bytes = 64, .down_rows = 8, .down_k_blocks = 20,
            .down_row_bytes = 192, .align = 64,
            .gate_type = 17, .up_type = 17, .down_type = 20,
        };
        ds4_qwen_pack_manifest am;
        CHECK(ds4_qwen_pack_manifest_parse(man3, &am), "app reparse");
        CHECK(am.layout_version == DS4_QWEN_PACK_LAYOUT_V2, "layout ver");
        CHECK(strcmp(am.origin_id,
                     "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef") == 0,
              "origin_id kept");
        FILE *f3 = fopen(data_gen, "rb");
        fseek(f3, 0, SEEK_END);
        long sz3 = ftell(f3);
        fclose(f3);
        CHECK(ds4_qwen_pack_manifest_validate(&am, (uint64_t)sz3, 0, 2),
              "app structural validate");
        CHECK(ds4_qwen_pack_manifest_validate_application(&am, &appx),
              "app validate ok");
        /* R04: loader with application expect. */
        ds4_qwen_pack_loader *ld3 = NULL;
        CHECK(ds4_qwen_pack_loader_open_ex(man3, data_gen, 0, 2, false,
                                           &appx, &ld3), "loader app ok");
        if (ld3) {
            CHECK(ds4_qwen_pack_loader_bytes(ld3) == (uint64_t)sz3, "loader bytes");
            CHECK(ds4_qwen_pack_loader_map(ld3) != NULL, "loader map");
            ds4_qwen_pack_loader_close(ld3);
        }

        /* Helper: read the manifest text, mutate, rewrite. */
        char *mtext = NULL;
        long msz = 0;
        {
            FILE *f = fopen(man3, "rb");
            CHECK(f != NULL, "open man text");
            if (f) {
                fseek(f, 0, SEEK_END);
                msz = ftell(f);
                fseek(f, 0, SEEK_SET);
                mtext = malloc((size_t)msz + 2u);
                CHECK(mtext != NULL, "man text alloc");
                if (mtext)
                    CHECK(fread(mtext, 1, (size_t)msz, f) == (size_t)msz,
                          "man text read");
                fclose(f);
            }
        }
        const char *orig_text = mtext ? strdup(mtext) : NULL;
        CHECK(orig_text != NULL, "orig text dup");

        /* R02 fix: blank lines (LF, CRLF, multiple) parse cleanly. */
        if (mtext && orig_text) {
            char *txt = malloc((size_t)msz + 8u);
            CHECK(txt != NULL, "blank txt alloc");
            if (txt) {
                snprintf(txt, (size_t)msz + 8u, "\n\r\n\n%s", orig_text);
                FILE *f = fopen(man3, "w");
                CHECK(f != NULL, "blank write open");
                if (f) {
                    fwrite(txt, 1, strlen(txt), f);
                    fclose(f);
                }
                ds4_qwen_pack_manifest bm;
                CHECK(ds4_qwen_pack_manifest_parse(man3, &bm),
                      "blank lines must parse");
                free(txt);
            }
        }

        /* R03: u32 overflow must fail, not truncate. */
        if (mtext && orig_text) {
            char *txt = replace_once(orig_text, "layer_begin=0",
                                     "layer_begin=4294967296");
            CHECK(txt != NULL, "find layer_begin");
            if (txt) {
                FILE *f = fopen(man3, "w");
                if (f) { fwrite(txt, 1, strlen(txt), f); fclose(f); }
                ds4_qwen_pack_manifest om;
                CHECK(!ds4_qwen_pack_manifest_parse(man3, &om),
                      "u32 overflow must fail");
            }
            free(txt);
        }

        /* R03: malformed section header must fail. */
        if (mtext && orig_text) {
            char *txt = replace_once(orig_text, "[entry0]", "[entry0garbage]");
            CHECK(txt != NULL, "find entry0");
            if (txt) {
                FILE *f = fopen(man3, "w");
                if (f) { fwrite(txt, 1, strlen(txt), f); fclose(f); }
                ds4_qwen_pack_manifest sm;
                CHECK(!ds4_qwen_pack_manifest_parse(man3, &sm),
                      "garbage section must fail");
            }
            free(txt);
        }

        /* R03: duplicate key must fail. */
        if (mtext && orig_text) {
            char *txt = replace_once(orig_text, "row_begin=0\n",
                                     "row_begin=0\nrow_begin=0\n");
            CHECK(txt != NULL, "find row_begin");
            if (txt) {
                FILE *f = fopen(man3, "w");
                if (f) { fwrite(txt, 1, strlen(txt), f); fclose(f); }
                ds4_qwen_pack_manifest dm;
                CHECK(!ds4_qwen_pack_manifest_parse(man3, &dm),
                      "duplicate key must fail");
            }
            free(txt);
        }

        /* R03: missing mandatory key must fail. */
        if (mtext && orig_text) {
            char *txt = strdup(orig_text);
            char *hit = strstr(txt, "row_begin=0\n");
            CHECK(hit != NULL, "find row_begin2");
            if (hit) {
                memmove(hit, hit + 12, strlen(hit + 12) + 1u);
                FILE *f = fopen(man3, "w");
                if (f) { fwrite(txt, 1, strlen(txt), f); fclose(f); }
                ds4_qwen_pack_manifest mm;
                CHECK(!ds4_qwen_pack_manifest_parse(man3, &mm),
                      "missing key must fail");
            }
            free(txt);
        }

        /* R04: wrong ownership half (rank 0 with the rank-1 rows). */
        if (mtext && orig_text) {
            char *txt = replace_once(orig_text, "row_begin=0\n",
                                     "row_begin=320\n");
            CHECK(txt != NULL, "find row_begin3");
            if (txt) {
                FILE *f = fopen(man3, "w");
                if (f) { fwrite(txt, 1, strlen(txt), f); fclose(f); }
                ds4_qwen_pack_manifest rm;
                CHECK(ds4_qwen_pack_manifest_parse(man3, &rm), "half reparse");
                CHECK(!ds4_qwen_pack_manifest_validate_application(&rm, &appx),
                      "wrong ownership half must fail");
            }
            free(txt);
        }

        /* R04: duplicate (kind, layer) must fail. */
        if (mtext && orig_text) {
            char *txt = strdup(orig_text);
            char *hit = strstr(txt, "kind=4\n");
            CHECK(hit != NULL, "find kind=4");
            if (hit) {
                memcpy(hit, "kind=1\n", 7);
                FILE *f = fopen(man3, "w");
                if (f) { fwrite(txt, 1, strlen(txt), f); fclose(f); }
                ds4_qwen_pack_manifest km;
                CHECK(ds4_qwen_pack_manifest_parse(man3, &km), "dup reparse");
                FILE *fk = fopen(data_gen, "rb");
                fseek(fk, 0, SEEK_END);
                long sk = ftell(fk);
                fclose(fk);
                CHECK(ds4_qwen_pack_manifest_validate(&km, (uint64_t)sk, 0, 2),
                      "dup structurally valid");
                CHECK(!ds4_qwen_pack_manifest_validate_application(&km, &appx),
                      "duplicate (kind,layer) must fail");
            }
            free(txt);
        }

        /* R06: type mismatch vs engine expectation must fail when recorded. */
        if (mtext && orig_text) {
            char *txt = strdup(orig_text);
            char *hit = strstr(txt, "type=20\n");
            CHECK(hit != NULL, "find type=20");
            if (hit) {
                memcpy(hit, "type=18\n", 8);
                FILE *f = fopen(man3, "w");
                if (f) { fwrite(txt, 1, strlen(txt), f); fclose(f); }
                ds4_qwen_pack_manifest tm;
                CHECK(ds4_qwen_pack_manifest_parse(man3, &tm), "type reparse");
                CHECK(!ds4_qwen_pack_manifest_validate_application(&tm, &appx),
                      "type mismatch must fail");
            }
            free(txt);
        }

        /* Legacy v1 (no type/layout_version/origin_id) still parses. */
        if (mtext && orig_text) {
            char *txt = strdup(orig_text);
            char *t1 = strstr(txt, "type=");
            char *t2 = strstr(txt, "layout_version=");
            char *t3 = strstr(txt, "origin_id=");
            CHECK(t1 && t2 && t3, "legacy fields present");
            if (t1 && t2 && t3) {
                /* Remove in DESCENDING address order so earlier pointers
                 * stay valid across memmove. */
                char *order[3] = { t1, t2 < t3 ? t3 : t2, t2 < t3 ? t2 : t3 };
                for (int ri = 0; ri < 3; ri++) {
                    char *p = order[ri];
                    char *nl = strchr(p, '\n');
                    if (nl) memmove(p, nl + 1, strlen(nl + 1) + 1u);
                }
                FILE *f = fopen(man3, "w");
                if (f) { fwrite(txt, 1, strlen(txt), f); fclose(f); }
                ds4_qwen_pack_manifest lm;
                CHECK(ds4_qwen_pack_manifest_parse(man3, &lm),
                      "legacy v1 manifest must parse");
                CHECK(lm.entries[0].type == 0u && lm.layout_version == 0u,
                      "legacy defaults");
                CHECK(ds4_qwen_pack_manifest_validate_application(&lm, &appx),
                      "legacy app validation (type-free) ok");
            }
            free(txt);
        }
        free(mtext);
        free((char *)orig_text);

        /* R05: generation-pointer resolution. */
        {
            char cur[256];
            snprintf(cur, sizeof(cur), "%s/app.r0.current", dir);
            FILE *f = fopen(cur, "w");
            CHECK(f != NULL, "cur open");
            if (f) {
                fputs("gen7\n", f);
                fclose(f);
            }
            char dp[256], mp[256];
            char base[256];
            snprintf(base, sizeof(base), "%s/app", dir);
            CHECK(ds4_qwen_pack_resolve_current(base, 0, dp, sizeof(dp),
                                                mp, sizeof(mp)),
                  "resolve current");
            char want_d[256], want_m[256];
            snprintf(want_d, sizeof(want_d), "%s/app.r0.gen7", dir);
            snprintf(want_m, sizeof(want_m), "%s/app.r0.gen7.manifest", dir);
            CHECK(strcmp(dp, want_d) == 0 && strcmp(mp, want_m) == 0,
                  "resolved paths");
            /* Path-trick injection must fail. */
            FILE *fb = fopen(cur, "w");
            if (fb) {
                fputs("../evil/../x\n", fb);
                fclose(fb);
            }
            CHECK(!ds4_qwen_pack_resolve_current(base, 0, dp, sizeof(dp),
                                                  mp, sizeof(mp)),
                  "path trick must fail");
            remove(cur);
        }

        remove(data_gen);
        remove(man3);
    }

    /* R04 follow-up: mixed-layer geometry (the real model mixes IQ2_XS
     * 740-B gate rows and IQ3_XXS 980-B rows).  Uniform expectations must
     * FAIL; per-layer overrides must PASS. */
    {
        char data_gen[256], man6[256];
        snprintf(data_gen, sizeof(data_gen), "%s/mix.r0", dir);
        snprintf(man6, sizeof(man6), "%s/mix.r0.manifest", dir);
        ds4_qwen_pack_manifest hm;
        memset(&hm, 0, sizeof(hm));
        strcpy(hm.magic, DS4_QWEN_PACK_MAGIC);
        hm.abi = DS4_QWEN_PACK_ABI_V1;
        hm.rank = 0;
        hm.world = 2;
        strcpy(hm.mode, "expert_tp");
        hm.align = 64;
        hm.layout_version = DS4_QWEN_PACK_LAYOUT_V2;
        ds4_qwen_pack_writer *wm = NULL;
        CHECK(ds4_qwen_pack_writer_begin(&wm, data_gen, &hm), "mix begin");
        for (int L = 0; L < 2; L++) {
            const uint64_t row_b = L == 0 ? 74u : 98u;
            const uint32_t typ = L == 0 ? 17u : 18u;
            ds4_qwen_pack_entry gg = {0}, uu = {0}, dd = {0};
            CHECK(ds4_qwen_pack_expert_rows_layout(
                      DS4_QWEN_PACK_KIND_EXPERT_GATE, (uint32_t)L, 0, 2,
                      640, 0, 0, 320, 640, row_b, &gg),
                  "mix gate L%d", L);
            CHECK(ds4_qwen_pack_expert_rows_layout(
                      DS4_QWEN_PACK_KIND_EXPERT_UP, (uint32_t)L, 0, 2,
                      640, 0, 0, 320, 640, row_b, &uu),
                  "mix up L%d", L);
            CHECK(ds4_qwen_pack_expert_down_layout(
                      0, (uint32_t)L, 0, 2, 8, 20, 64, &dd),
                  "mix down L%d", L);
            gg.type = typ; uu.type = typ; dd.type = 20;
            uint8_t *bg = malloc((size_t)gg.file_bytes);
            uint8_t *bu = malloc((size_t)uu.file_bytes);
            uint8_t *bd = malloc((size_t)dd.file_bytes);
            CHECK(bg && bu && bd, "mix blobs L%d", L);
            fill_pattern(bg, gg.file_bytes, 20 + L);
            fill_pattern(bu, uu.file_bytes, 30 + L);
            fill_pattern(bd, dd.file_bytes, 40 + L);
            CHECK(ds4_qwen_pack_writer_append(wm, &gg, bg, gg.file_bytes),
                  "mix gate append L%d", L);
            CHECK(ds4_qwen_pack_writer_append(wm, &uu, bu, uu.file_bytes),
                  "mix up append L%d", L);
            CHECK(ds4_qwen_pack_writer_append(wm, &dd, bd, dd.file_bytes),
                  "mix down append L%d", L);
            free(bg); free(bu); free(bd);
        }
        CHECK(ds4_qwen_pack_writer_commit(&wm, data_gen, man6), "mix commit");
        ds4_qwen_pack_manifest mx;
        CHECK(ds4_qwen_pack_manifest_parse(man6, &mx), "mix parse");
        ds4_qwen_pack_app_expect uni;
        memset(&uni, 0, sizeof(uni));
        uni.n_layers = 2;
        uni.n_experts = 2;
        uni.expert_ff = 640;
        uni.gate_row_bytes = 74;
        uni.down_rows = 8;
        uni.down_k_blocks = 20;
        uni.down_row_bytes = 192;
        uni.align = 64;
        uni.gate_type = 17;
        uni.up_type = 17;
        uni.down_type = 20;
        CHECK(!ds4_qwen_pack_manifest_validate_application(&mx, &uni),
              "uniform expect must reject mixed layers");
        ds4_qwen_pack_app_expect mix = uni;
        mix.layer_gate_row_b[1] = 98;
        mix.layer_up_row_b[1] = 98;
        mix.layer_gate_type[1] = 18;
        mix.layer_up_type[1] = 18;
        CHECK(ds4_qwen_pack_manifest_validate_application(&mx, &mix),
              "per-layer overrides must pass");
        remove(data_gen);
        remove(man6);
    }

    remove(data);
    remove(man);
    rmdir(dir);

    if (failures == 0) printf("RESULT=PASS\n");
    else printf("RESULT=FAIL failures=%d\n", failures);
    return failures != 0;
}
