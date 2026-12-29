/* Qwen rank-pack contract (see ds4_qwen_pack.h).  Pure libc. */
#include "ds4_qwen_pack.h"

#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>

uint64_t ds4_qwen_pack_fnv(const void *data, uint64_t len) {
    const uint8_t *p = data;
    uint64_t h = UINT64_C(14695981039346656037);
    for (uint64_t i = 0; i < len; i++) {
        h ^= p[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

static uint64_t align_up_u64(uint64_t v, uint64_t a) {
    if (a == 0) return v;
    const uint64_t m = a - 1u;
    if (v > UINT64_MAX - m) return 0; /* overflow sentinel */
    return (v + m) & ~m;
}

static bool mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0 && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

bool ds4_qwen_pack_expert_gate_up_layout(uint32_t rank, uint32_t expert_begin,
                                          uint32_t expert_end,
                                          uint64_t row_bytes,
                                          ds4_qwen_pack_entry *out) {
    if (!out || rank > 1u)
        return false;
    return ds4_qwen_pack_expert_rows_layout(
        DS4_QWEN_PACK_KIND_EXPERT_GATE, 0, expert_begin, expert_end,
        DS4_QWEN_PACK_EXPERT_FF, 0u,
        (uint64_t)rank * DS4_QWEN_PACK_EXPERT_FF_HALF,
        DS4_QWEN_PACK_EXPERT_FF_HALF, DS4_QWEN_PACK_EXPERT_FF, row_bytes,
        out);
}

bool ds4_qwen_pack_expert_up_layout(uint32_t rank, uint32_t expert_begin,
                                     uint32_t expert_end, uint64_t row_bytes,
                                     ds4_qwen_pack_entry *out) {
    if (!out || rank > 1u)
        return false;
    return ds4_qwen_pack_expert_rows_layout(
        DS4_QWEN_PACK_KIND_EXPERT_UP, 0, expert_begin, expert_end,
        DS4_QWEN_PACK_EXPERT_FF, 0u,
        (uint64_t)rank * DS4_QWEN_PACK_EXPERT_FF_HALF,
        DS4_QWEN_PACK_EXPERT_FF_HALF, DS4_QWEN_PACK_EXPERT_FF, row_bytes,
        out);
}

bool ds4_qwen_pack_expert_rows_layout(uint32_t kind, uint32_t layer,
                                       uint32_t expert_begin,
                                       uint32_t expert_end, uint64_t src_rows,
                                       uint64_t src_base, uint64_t row_begin,
                                       uint64_t local_rows,
                                       uint64_t section_rows,
                                       uint64_t row_bytes,
                                       ds4_qwen_pack_entry *out) {
    if (!out || (kind != DS4_QWEN_PACK_KIND_EXPERT_GATE &&
                 kind != DS4_QWEN_PACK_KIND_EXPERT_UP) ||
        expert_begin >= expert_end || src_rows == 0 || section_rows == 0 ||
        local_rows == 0 || row_bytes == 0 || src_base > src_rows ||
        section_rows > src_rows - src_base || row_begin > section_rows ||
        local_rows > section_rows - row_begin)
        return false;
    const uint64_t n_exp = (uint64_t)expert_end - expert_begin;
    uint64_t half_bytes = 0, total = 0;
    if (!mul_u64(local_rows, row_bytes, &half_bytes) ||
        !mul_u64(n_exp, half_bytes, &total))
        return false;
    memset(out, 0, sizeof(*out));
    out->kind = kind;
    out->layer_begin = layer;
    out->layer_end = layer + 1u;
    out->expert_begin = expert_begin;
    out->expert_end = expert_end;
    out->src_rows = src_rows;
    out->src_base = src_base;
    out->row_begin = row_begin;
    out->global_rows = section_rows;
    out->src_row_bytes = row_bytes;
    out->local_rows = local_rows;
    out->local_row_bytes = row_bytes; /* verbatim copy, stride preserved */
    out->file_bytes = total;
    return true;
}

bool ds4_qwen_pack_expert_down_layout(uint32_t rank, uint32_t layer,
                                       uint32_t expert_begin,
                                       uint32_t expert_end,
                                       uint64_t global_rows,
                                       uint64_t k_blocks_global,
                                       uint32_t align,
                                       ds4_qwen_pack_entry *out) {
    if (!out || rank > 1u || expert_begin >= expert_end || global_rows == 0 ||
        k_blocks_global == 0 || (k_blocks_global & 1u) != 0u || align == 0)
        return false;
    const uint64_t k_local = k_blocks_global / 2u;
    uint64_t row_unaligned = 0;
    if (!mul_u64(k_local, DS4_QWEN_PACK_IQ4_NL_BLOCK_BYTES, &row_unaligned))
        return false;
    const uint64_t row_stride = align_up_u64(row_unaligned, align);
    if (row_stride == 0) return false;
    uint64_t per_expert = 0, total = 0;
    const uint64_t n_exp = (uint64_t)expert_end - expert_begin;
    uint64_t src_row = 0;
    if (!mul_u64(k_blocks_global, DS4_QWEN_PACK_IQ4_NL_BLOCK_BYTES, &src_row) ||
        !mul_u64(global_rows, row_stride, &per_expert) ||
        !mul_u64(n_exp, per_expert, &total))
        return false;
    memset(out, 0, sizeof(*out));
    out->kind = DS4_QWEN_PACK_KIND_EXPERT_DOWN;
    out->layer_begin = layer;
    out->layer_end = layer + 1u;
    out->expert_begin = expert_begin;
    out->expert_end = expert_end;
    out->src_rows = global_rows;
    out->src_base = 0u;
    out->row_begin = 0u;
    out->global_rows = global_rows;
    out->src_row_bytes = src_row;
    out->local_rows = global_rows;
    out->local_row_bytes = row_stride;
    out->k_blocks_global = k_blocks_global;
    out->k_blocks_local = k_local;
    out->file_bytes = total;
    (void)rank; /* halves share geometry; rank selects blocks at copy */
    return true;
}

static bool entry_bytes_ok(const ds4_qwen_pack_entry *e) {
    uint64_t per_expert = 0, total = 0;
    const uint64_t n_exp =
        e->expert_end > e->expert_begin
            ? (uint64_t)e->expert_end - e->expert_begin
            : 0u;
    if (n_exp == 0 || e->local_rows == 0 || e->local_row_bytes == 0)
        return false;
    if (e->layer_end <= e->layer_begin) return false;
    if (!mul_u64(e->local_rows, e->local_row_bytes, &per_expert) ||
        !mul_u64(n_exp, per_expert, &total))
        return false;
    if (total != e->file_bytes) return false;
    if (e->kind == DS4_QWEN_PACK_KIND_EXPERT_DOWN) {
        uint64_t want = 0;
        if (e->k_blocks_global == 0 || (e->k_blocks_global & 1u) != 0u ||
            e->k_blocks_local != e->k_blocks_global / 2u)
            return false;
        if (!mul_u64(e->k_blocks_global, DS4_QWEN_PACK_IQ4_NL_BLOCK_BYTES,
                     &want) ||
            want != e->src_row_bytes)
            return false;
        uint64_t unaligned = 0;
        if (!mul_u64(e->k_blocks_local, DS4_QWEN_PACK_IQ4_NL_BLOCK_BYTES,
                     &unaligned) ||
            unaligned > e->local_row_bytes)
            return false;
        /* Down owns every output row: no row sub-ranges. */
        if (e->src_base != 0 || e->row_begin != 0 ||
            e->local_rows != e->global_rows || e->src_rows != e->global_rows)
            return false;
    }
    if (e->kind == DS4_QWEN_PACK_KIND_EXPERT_GATE ||
        e->kind == DS4_QWEN_PACK_KIND_EXPERT_UP) {
        /* Owned rows [src_base+row_begin, +local) inside the section
         * [src_base, +global), itself inside src_rows source rows. */
        if (e->src_base > e->src_rows ||
            e->global_rows > e->src_rows - e->src_base ||
            e->row_begin > e->global_rows ||
            e->local_rows > e->global_rows - e->row_begin)
            return false;
        if (e->src_row_bytes != e->local_row_bytes) return false;
    }
    return true;
}

bool ds4_qwen_pack_manifest_validate(const ds4_qwen_pack_manifest *m,
                                     uint64_t data_bytes,
                                     uint32_t expect_rank,
                                     uint32_t expect_world) {
    if (!m || m->entry_count > DS4_QWEN_PACK_MAX_ENTRIES) return false;
    if (strcmp(m->magic, DS4_QWEN_PACK_MAGIC) != 0) return false;
    if (m->abi != DS4_QWEN_PACK_ABI_V1) return false;
    if (m->rank != expect_rank || m->world != expect_world) return false;
    if (m->world != 2u || m->rank > 1u) return false;
    if (strcmp(m->mode, "expert_tp") != 0) return false;
    if (m->align == 0 || (m->align & (m->align - 1u)) != 0u) return false;
    if (m->entry_count == 0) return false;
    for (uint32_t i = 0; i < m->entry_count; i++) {
        const ds4_qwen_pack_entry *e = &m->entries[i];
        if (e->kind < DS4_QWEN_PACK_KIND_EXPERT_GATE ||
            e->kind > DS4_QWEN_PACK_KIND_EXPERT_UP)
            return false;
        if (!entry_bytes_ok(e)) return false;
        if (e->file_offset % m->align != 0u) return false;
        if (e->file_bytes == 0 ||
            e->file_offset > data_bytes ||
            e->file_bytes > data_bytes - e->file_offset)
            return false;
        for (uint32_t j = i + 1u; j < m->entry_count; j++) {
            const ds4_qwen_pack_entry *f = &m->entries[j];
            const uint64_t a0 = e->file_offset, a1 = a0 + e->file_bytes;
            const uint64_t b0 = f->file_offset, b1 = b0 + f->file_bytes;
            if (a0 < b1 && b0 < a1) return false; /* overlap */
        }
    }
    return true;
}

void ds4_qwen_pack_manifest_path(const char *data_path, char *out,
                                 size_t out_len) {
    if (!out || out_len == 0) return;
    snprintf(out, out_len, "%s.manifest", data_path ? data_path : "pack");
}

/* --- sidecar text format --- */

static bool put_kv(FILE *f, const char *k, const char *v) {
    return fprintf(f, "%s=%s\n", k, v) > 0;
}

static bool put_kv_u64(FILE *f, const char *k, uint64_t v) {
    return fprintf(f, "%s=%llu\n", k, (unsigned long long)v) > 0;
}

bool ds4_qwen_pack_manifest_write(const char *path,
                                  const ds4_qwen_pack_manifest *m) {
    if (!path || !m) return false;
    FILE *f = fopen(path, "w");
    if (!f) return false;
    bool ok = put_kv(f, "magic", m->magic) && put_kv_u64(f, "abi", m->abi) &&
              put_kv_u64(f, "rank", m->rank) &&
              put_kv_u64(f, "world", m->world) && put_kv(f, "mode", m->mode) &&
              put_kv(f, "origin_desc", m->origin_desc[0] ? m->origin_desc : "-") &&
              put_kv_u64(f, "origin_bytes", m->origin_bytes) &&
              put_kv_u64(f, "origin_fnv", m->origin_fnv) &&
              put_kv_u64(f, "align", m->align) &&
              put_kv_u64(f, "layout_version",
                         m->layout_version ? m->layout_version :
                                             DS4_QWEN_PACK_LAYOUT_V2) &&
              put_kv(f, "origin_id", m->origin_id[0] ? m->origin_id : "-") &&
              put_kv_u64(f, "entry_count", m->entry_count);
    for (uint32_t i = 0; ok && i < m->entry_count; i++) {
        const ds4_qwen_pack_entry *e = &m->entries[i];
        ok = ok && fprintf(f, "[entry%u]\n", i) > 0 &&
             put_kv_u64(f, "kind", e->kind) &&
             put_kv_u64(f, "layer_begin", e->layer_begin) &&
             put_kv_u64(f, "layer_end", e->layer_end) &&
             put_kv_u64(f, "expert_begin", e->expert_begin) &&
             put_kv_u64(f, "expert_end", e->expert_end) &&
             put_kv_u64(f, "src_rows", e->src_rows) &&
             put_kv_u64(f, "src_base", e->src_base) &&
             put_kv_u64(f, "row_begin", e->row_begin) &&
             put_kv_u64(f, "global_rows", e->global_rows) &&
             put_kv_u64(f, "src_row_bytes", e->src_row_bytes) &&
             put_kv_u64(f, "local_rows", e->local_rows) &&
             put_kv_u64(f, "local_row_bytes", e->local_row_bytes) &&
             put_kv_u64(f, "k_blocks_global", e->k_blocks_global) &&
             put_kv_u64(f, "k_blocks_local", e->k_blocks_local) &&
             put_kv_u64(f, "offset", e->file_offset) &&
             put_kv_u64(f, "bytes", e->file_bytes) &&
             put_kv_u64(f, "type", e->type) &&
             fprintf(f, "fnv=%016llx\n", (unsigned long long)e->fnv) > 0;
    }
    if (fclose(f) != 0) ok = false;
    return ok;
}

static void strip_nl(char *s) {
    /* R02: mutable length; a lone-newline line yields an empty string,
     * never an out-of-bounds read of s[-1]. */
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1u] == '\n' || s[n - 1u] == '\r')) {
        s[--n] = '\0';
    }
}

static bool parse_u64(const char *v, uint64_t *out) {
    if (!v || !*v) return false;
    uint64_t acc = 0;
    if (v[0] == 'x' || v[0] == '-') return false;
    /* Accept decimal or 0x-hex (fnv is written hex without prefix; the
     * fnv line is parsed separately — here decimal only, plus plain hex
     * with a-f digits rejected to stay strict). */
    for (const char *p = v; *p; p++) {
        if (*p < '0' || *p > '9') return false;
        const uint64_t d = (uint64_t)(*p - '0');
        if (acc > (UINT64_MAX - d) / 10u) return false;
        acc = acc * 10u + d;
    }
    *out = acc;
    return true;
}

/* R03: parse a u32 field with an explicit range check before the cast
 * (a value that does not fit must fail, not silently truncate). */
static bool parse_u32(const char *v, uint32_t *out) {
    uint64_t n = 0;
    if (!parse_u64(v, &n) || n > UINT32_MAX) return false;
    *out = (uint32_t)n;
    return true;
}

static bool parse_hex64(const char *v, uint64_t *out) {
    if (!v) return false;
    uint64_t acc = 0;
    size_t n = 0;
    for (const char *p = v; *p; p++, n++) {
        unsigned d;
        if (*p >= '0' && *p <= '9') d = (unsigned)(*p - '0');
        else if (*p >= 'a' && *p <= 'f') d = (unsigned)(*p - 'a' + 10);
        else if (*p >= 'A' && *p <= 'F') d = (unsigned)(*p - 'A' + 10);
        else return false;
        if (n >= 16) return false;
        acc = (acc << 4) | d;
    }
    if (n == 0) return false;
    *out = acc;
    return true;
}

/* Per-entry mandatory key tracking (R03): every key the writer emits for
 * an entry must appear exactly once.  'type' is optional (legacy v1
 * manifests predate it).  Bit positions match ds4_qwen_pack_entry. */
#define ENTRY_KEY_KIND         (1u << 0)
#define ENTRY_KEY_LAYER_BEGIN  (1u << 1)
#define ENTRY_KEY_LAYER_END    (1u << 2)
#define ENTRY_KEY_EXPERT_BEGIN (1u << 3)
#define ENTRY_KEY_EXPERT_END   (1u << 4)
#define ENTRY_KEY_SRC_ROWS     (1u << 5)
#define ENTRY_KEY_SRC_BASE     (1u << 6)
#define ENTRY_KEY_ROW_BEGIN    (1u << 7)
#define ENTRY_KEY_GLOBAL_ROWS  (1u << 8)
#define ENTRY_KEY_SRC_ROW_B    (1u << 9)
#define ENTRY_KEY_LOCAL_ROWS   (1u << 10)
#define ENTRY_KEY_LOCAL_ROW_B  (1u << 11)
#define ENTRY_KEY_K_BLOCKS_G   (1u << 12)
#define ENTRY_KEY_K_BLOCKS_L   (1u << 13)
#define ENTRY_KEY_OFFSET       (1u << 14)
#define ENTRY_KEY_BYTES        (1u << 15)
#define ENTRY_KEY_FNV          (1u << 16)
#define ENTRY_KEY_TYPE         (1u << 17)
#define ENTRY_KEY_MANDATORY             \
    (ENTRY_KEY_KIND | ENTRY_KEY_LAYER_BEGIN | ENTRY_KEY_LAYER_END |    \
     ENTRY_KEY_EXPERT_BEGIN | ENTRY_KEY_EXPERT_END | ENTRY_KEY_SRC_ROWS | \
     ENTRY_KEY_SRC_BASE | ENTRY_KEY_ROW_BEGIN | ENTRY_KEY_GLOBAL_ROWS |  \
     ENTRY_KEY_SRC_ROW_B | ENTRY_KEY_LOCAL_ROWS | ENTRY_KEY_LOCAL_ROW_B | \
     ENTRY_KEY_K_BLOCKS_G | ENTRY_KEY_K_BLOCKS_L | ENTRY_KEY_OFFSET |    \
     ENTRY_KEY_BYTES | ENTRY_KEY_FNV)

/* Exact "[entry<N>]" section header (R03): rejects "[entry0garbage",
 * "[entry0]"]", or any trailing content. */
static bool parse_section_header(const char *line, unsigned *idx) {
    if (line[0] != '[' || strncmp(line, "[entry", 6) != 0) return false;
    const char *p = line + 6;
    if (*p < '0' || *p > '9') return false;
    unsigned acc = 0;
    while (*p >= '0' && *p <= '9') {
        const unsigned d = (unsigned)(*p - '0');
        if (acc > (UINT32_MAX - d) / 10u) return false;
        acc = acc * 10u + d;
        p++;
    }
    if (*p != ']' || p[1] != '\0') return false;
    *idx = acc;
    return true;
}

bool ds4_qwen_pack_manifest_parse(const char *path,
                                  ds4_qwen_pack_manifest *out) {
    if (!path || !out) return false;
    FILE *f = fopen(path, "r");
    if (!f) return false;
    ds4_qwen_pack_manifest m;
    memset(&m, 0, sizeof(m));
    strcpy(m.origin_id, "-");
    char line[512];
    int cur = -1;
    uint32_t header_seen = 0;
    uint32_t entry_seen[DS4_QWEN_PACK_MAX_ENTRIES] = {0};
    uint32_t sections_seen = 0;
    bool have_magic = false, have_abi = false, have_rank = false,
         have_world = false, have_mode = false, have_count = false,
         have_align = false;
    bool ok = true;
    while (ok && fgets(line, sizeof(line), f)) {
        /* R03: a line that did not end at EOF but carries no newline is an
         * overlong line (truncated read) — reject instead of parsing a
         * partial key/value. */
        if (!strchr(line, '\n') && !feof(f)) {
            ok = false;
            break;
        }
        strip_nl(line);
        if (!line[0] || line[0] == '#') continue;
        if (line[0] == '[') {
            unsigned idx = 0;
            if (!parse_section_header(line, &idx) ||
                idx >= DS4_QWEN_PACK_MAX_ENTRIES) {
                ok = false;
                break;
            }
            cur = (int)idx;
            sections_seen++;
            continue;
        }
        char *eq = strchr(line, '=');
        if (!eq || eq == line || eq[1] == '\0') {
            ok = false;
            break;
        }
        *eq = '\0';
        const char *k = line, *v = eq + 1;
        if (strchr(v, '=') || strlen(line) >= sizeof(line)) {
            ok = false;
            break;
        }
        if (cur < 0) {
            uint32_t hbit = 0;
            if (!strcmp(k, "magic")) hbit = 1u << 0;
            else if (!strcmp(k, "abi")) hbit = 1u << 1;
            else if (!strcmp(k, "rank")) hbit = 1u << 2;
            else if (!strcmp(k, "world")) hbit = 1u << 3;
            else if (!strcmp(k, "mode")) hbit = 1u << 4;
            else if (!strcmp(k, "origin_desc")) hbit = 1u << 5;
            else if (!strcmp(k, "origin_bytes")) hbit = 1u << 6;
            else if (!strcmp(k, "origin_fnv")) hbit = 1u << 7;
            else if (!strcmp(k, "align")) hbit = 1u << 8;
            else if (!strcmp(k, "entry_count")) hbit = 1u << 9;
            else if (!strcmp(k, "layout_version")) hbit = 1u << 10;
            else if (!strcmp(k, "origin_id")) hbit = 1u << 11;
            else {
                ok = false; /* strict: unknown header key */
                break;
            }
            /* R03: duplicate header keys are rejected. */
            if ((header_seen & hbit) != 0u) {
                ok = false;
                break;
            }
            header_seen |= hbit;
            uint64_t n = 0;
            if (!strcmp(k, "magic")) {
                if (strlen(v) >= sizeof(m.magic)) ok = false;
                else {
                    strcpy(m.magic, v);
                    have_magic = true;
                }
            } else if (!strcmp(k, "abi")) {
                ok = parse_u64(v, &n) && n == DS4_QWEN_PACK_ABI_V1;
                if (ok) {
                    m.abi = (uint32_t)n;
                    have_abi = true;
                }
            } else if (!strcmp(k, "rank")) {
                ok = parse_u64(v, &n) && n <= 1u;
                if (ok) {
                    m.rank = (uint32_t)n;
                    have_rank = true;
                }
            } else if (!strcmp(k, "world")) {
                ok = parse_u64(v, &n) && n == 2u;
                if (ok) {
                    m.world = (uint32_t)n;
                    have_world = true;
                }
            } else if (!strcmp(k, "mode")) {
                if (strlen(v) >= sizeof(m.mode)) ok = false;
                else {
                    strcpy(m.mode, v);
                    have_mode = true;
                }
            } else if (!strcmp(k, "origin_desc")) {
                if (strlen(v) >= sizeof(m.origin_desc)) ok = false;
                else strcpy(m.origin_desc, v);
            } else if (!strcmp(k, "origin_bytes")) {
                ok = parse_u64(v, &n);
                if (ok) m.origin_bytes = n;
            } else if (!strcmp(k, "origin_fnv")) {
                ok = parse_u64(v, &n);
                if (ok) m.origin_fnv = n;
            } else if (!strcmp(k, "align")) {
                ok = parse_u64(v, &n) && n != 0 && (n & (n - 1u)) == 0 &&
                     n <= 4096u;
                if (ok) {
                    m.align = (uint32_t)n;
                    have_align = true;
                }
            } else if (!strcmp(k, "entry_count")) {
                ok = parse_u64(v, &n) && n <= DS4_QWEN_PACK_MAX_ENTRIES;
                if (ok) {
                    m.entry_count = (uint32_t)n;
                    have_count = true;
                }
            } else if (!strcmp(k, "layout_version")) {
                ok = parse_u64(v, &n) && n <= 64u;
                if (ok) m.layout_version = (uint32_t)n;
            } else if (!strcmp(k, "origin_id")) {
                const size_t ol = strlen(v);
                bool hex_only;
                if (strcmp(v, "-") == 0) {
                    hex_only = true;
                } else {
                    hex_only = (ol == 16u || ol == 64u) && ol < sizeof(m.origin_id);
                    for (size_t i = 0; hex_only && i < ol; i++) {
                        const char c = v[i];
                        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
                              (c >= 'A' && c <= 'F')))
                            hex_only = false;
                    }
                }
                if (strlen(v) >= sizeof(m.origin_id) || !hex_only)
                    ok = false;
                else
                    strcpy(m.origin_id, v);
            }
        } else {
            ds4_qwen_pack_entry *e = &m.entries[cur];
            uint32_t ebit = 0;
            if (!strcmp(k, "kind")) ebit = ENTRY_KEY_KIND;
            else if (!strcmp(k, "layer_begin")) ebit = ENTRY_KEY_LAYER_BEGIN;
            else if (!strcmp(k, "layer_end")) ebit = ENTRY_KEY_LAYER_END;
            else if (!strcmp(k, "expert_begin")) ebit = ENTRY_KEY_EXPERT_BEGIN;
            else if (!strcmp(k, "expert_end")) ebit = ENTRY_KEY_EXPERT_END;
            else if (!strcmp(k, "src_rows")) ebit = ENTRY_KEY_SRC_ROWS;
            else if (!strcmp(k, "src_base")) ebit = ENTRY_KEY_SRC_BASE;
            else if (!strcmp(k, "row_begin")) ebit = ENTRY_KEY_ROW_BEGIN;
            else if (!strcmp(k, "global_rows")) ebit = ENTRY_KEY_GLOBAL_ROWS;
            else if (!strcmp(k, "src_row_bytes")) ebit = ENTRY_KEY_SRC_ROW_B;
            else if (!strcmp(k, "local_rows")) ebit = ENTRY_KEY_LOCAL_ROWS;
            else if (!strcmp(k, "local_row_bytes")) ebit = ENTRY_KEY_LOCAL_ROW_B;
            else if (!strcmp(k, "k_blocks_global")) ebit = ENTRY_KEY_K_BLOCKS_G;
            else if (!strcmp(k, "k_blocks_local")) ebit = ENTRY_KEY_K_BLOCKS_L;
            else if (!strcmp(k, "offset")) ebit = ENTRY_KEY_OFFSET;
            else if (!strcmp(k, "bytes")) ebit = ENTRY_KEY_BYTES;
            else if (!strcmp(k, "fnv")) ebit = ENTRY_KEY_FNV;
            else if (!strcmp(k, "type")) ebit = ENTRY_KEY_TYPE;
            else {
                ok = false;
                break;
            }
            /* R03: duplicate keys within one entry are rejected. */
            if ((entry_seen[cur] & ebit) != 0u) {
                ok = false;
                break;
            }
            entry_seen[cur] |= ebit;
            uint32_t u = 0;
            uint64_t n = 0;
            if (!strcmp(k, "kind")) {
                ok = parse_u32(v, &u) && u >= 1 && u <= 4;
                if (ok) e->kind = u;
            } else if (!strcmp(k, "layer_begin")) {
                ok = parse_u32(v, &u);
                if (ok) e->layer_begin = u;
            } else if (!strcmp(k, "layer_end")) {
                ok = parse_u32(v, &u);
                if (ok) e->layer_end = u;
            } else if (!strcmp(k, "expert_begin")) {
                ok = parse_u32(v, &u);
                if (ok) e->expert_begin = u;
            } else if (!strcmp(k, "expert_end")) {
                ok = parse_u32(v, &u);
                if (ok) e->expert_end = u;
            } else if (!strcmp(k, "type")) {
                ok = parse_u32(v, &u);
                if (ok) e->type = u;
            } else if (!strcmp(k, "src_rows")) {
                ok = parse_u64(v, &n);
                if (ok) e->src_rows = n;
            } else if (!strcmp(k, "src_base")) {
                ok = parse_u64(v, &n);
                if (ok) e->src_base = n;
            } else if (!strcmp(k, "row_begin")) {
                ok = parse_u64(v, &n);
                if (ok) e->row_begin = n;
            } else if (!strcmp(k, "global_rows")) {
                ok = parse_u64(v, &n);
                if (ok) e->global_rows = n;
            } else if (!strcmp(k, "src_row_bytes")) {
                ok = parse_u64(v, &n);
                if (ok) e->src_row_bytes = n;
            } else if (!strcmp(k, "local_rows")) {
                ok = parse_u64(v, &n);
                if (ok) e->local_rows = n;
            } else if (!strcmp(k, "local_row_bytes")) {
                ok = parse_u64(v, &n);
                if (ok) e->local_row_bytes = n;
            } else if (!strcmp(k, "k_blocks_global")) {
                ok = parse_u64(v, &n);
                if (ok) e->k_blocks_global = n;
            } else if (!strcmp(k, "k_blocks_local")) {
                ok = parse_u64(v, &n);
                if (ok) e->k_blocks_local = n;
            } else if (!strcmp(k, "offset")) {
                ok = parse_u64(v, &n);
                if (ok) e->file_offset = n;
            } else if (!strcmp(k, "bytes")) {
                ok = parse_u64(v, &n);
                if (ok) e->file_bytes = n;
            } else if (!strcmp(k, "fnv")) {
                ok = parse_hex64(v, &n);
                if (ok) e->fnv = n;
            }
        }
    }
    if (fclose(f) != 0) ok = false;
    /* entry sections must be exactly [entry0..entryN) in order of use:
     * require count present and every used slot to carry bytes. */
    if (ok && (!have_magic || !have_abi || !have_rank || !have_world ||
               !have_mode || !have_count || !have_align))
        ok = false;
    if (ok && m.entry_count == 0) ok = false;
    if (ok) {
        /* R03: every section must be within [0, entry_count), each used
         * exactly once, and all mandatory keys present per entry. */
        if (sections_seen != m.entry_count) ok = false;
        for (uint32_t i = 0; ok && i < m.entry_count; i++) {
            if ((entry_seen[i] & ENTRY_KEY_MANDATORY) !=
                ENTRY_KEY_MANDATORY)
                ok = false;
            if (m.entries[i].file_bytes == 0 || m.entries[i].kind == 0)
                ok = false;
        }
        if (cur + 1 > (int)m.entry_count) ok = false;
    }
    if (ok) *out = m;
    return ok;
}

/* --- streaming writer --- */

struct ds4_qwen_pack_writer {
    FILE *data;
    char tmp_path[512];
    ds4_qwen_pack_manifest hdr;
    uint64_t cursor;
};

bool ds4_qwen_pack_writer_begin(ds4_qwen_pack_writer **out,
                                const char *tmp_data_path,
                                const ds4_qwen_pack_manifest *header) {
    if (!out || !tmp_data_path || !header) return false;
    if (strcmp(header->magic, DS4_QWEN_PACK_MAGIC) != 0 ||
        header->abi != DS4_QWEN_PACK_ABI_V1 ||
        header->entry_count != 0 || header->align == 0)
        return false;
    ds4_qwen_pack_writer *w = calloc(1, sizeof(*w));
    if (!w) return false;
    snprintf(w->tmp_path, sizeof(w->tmp_path), "%s", tmp_data_path);
    w->data = fopen(tmp_data_path, "wb");
    if (!w->data) {
        free(w);
        return false;
    }
    w->hdr = *header;
    w->cursor = 0;
    *out = w;
    return true;
}

bool ds4_qwen_pack_writer_append(ds4_qwen_pack_writer *w,
                                 const ds4_qwen_pack_entry *tpl,
                                 const void *data, uint64_t len) {
    if (!w || !w->data || !tpl || (!data && len != 0)) return false;
    if (w->hdr.entry_count >= DS4_QWEN_PACK_MAX_ENTRIES) return false;
    if (len != tpl->file_bytes) return false;
    const uint64_t pad =
        (w->cursor % w->hdr.align == 0)
            ? 0
            : w->hdr.align - (w->cursor % w->hdr.align);
    static const uint8_t zeros[4096] = {0};
    uint64_t left = pad;
    while (left > 0) {
        const size_t n = left > sizeof(zeros) ? sizeof(zeros) : (size_t)left;
        if (fwrite(zeros, 1, n, w->data) != n) return false;
        left -= n;
    }
    w->cursor += pad;
    ds4_qwen_pack_entry e = *tpl;
    e.file_offset = w->cursor;
    e.fnv = ds4_qwen_pack_fnv(data, len);
    /* Scaffold cap: blobs must fit size_t for a single fwrite. */
    if (len > (uint64_t)SIZE_MAX || len > (uint64_t)(1u << 30)) return false;
    if (len > 0 && fwrite(data, 1, (size_t)len, w->data) != (size_t)len)
        return false;
    w->cursor += len;
    w->hdr.entries[w->hdr.entry_count++] = e;
    return true;
}

bool ds4_qwen_pack_writer_commit(ds4_qwen_pack_writer **w,
                                 const char *final_data_path,
                                 const char *manifest_path) {
    if (!w || !*w || !final_data_path || !manifest_path) return false;
    ds4_qwen_pack_writer *wr = *w;
    bool ok = fclose(wr->data) == 0;
    wr->data = NULL;
    char man_tmp[1024];
    snprintf(man_tmp, sizeof(man_tmp), "%s.tmp", manifest_path);
    if (ok) ok = ds4_qwen_pack_manifest_write(man_tmp, &wr->hdr);
    if (ok) ok = rename(wr->tmp_path, final_data_path) == 0;
    if (ok) ok = rename(man_tmp, manifest_path) == 0;
    if (!ok) {
        remove(wr->tmp_path);
        remove(man_tmp);
    }
    free(wr);
    *w = NULL;
    return ok;
}

void ds4_qwen_pack_writer_abort(ds4_qwen_pack_writer **w) {
    if (!w || !*w) return;
    ds4_qwen_pack_writer *wr = *w;
    if (wr->data) fclose(wr->data);
    remove(wr->tmp_path);
    free(wr);
    *w = NULL;
}

bool ds4_qwen_pack_manifest_validate_application(
        const ds4_qwen_pack_manifest *m,
        const ds4_qwen_pack_app_expect *e) {
    /* R04: ownership/layout validation at the consumer, before any
     * allocation/registration for inference.  Structural checks are a
     * prerequisite (call ds4_qwen_pack_manifest_validate first). */
    if (!m || !e || e->n_layers == 0u || e->n_experts == 0u ||
        e->n_experts > 512u || e->expert_ff == 0u ||
        (e->expert_ff & 63u) != 0u || e->gate_row_bytes == 0u ||
        e->down_rows == 0u || e->down_k_blocks == 0u ||
        (e->down_k_blocks & 1u) != 0u || e->down_row_bytes == 0u ||
        e->align == 0u || (e->align & (e->align - 1u)) != 0u)
        return false;
    const uint64_t half = e->expert_ff / 2u;
    const uint64_t want_halves = DS4_QWEN_PACK_MAX_ENTRIES; /* silence */
    (void)want_halves;
    if (m->entry_count != 3u * e->n_layers) return false;
    for (uint32_t i = 0; i < m->entry_count; i++) {
        const ds4_qwen_pack_entry *en = &m->entries[i];
        if (en->layer_end != en->layer_begin + 1u ||
            en->layer_begin >= e->n_layers)
            return false;
        if (en->expert_begin != 0u || en->expert_end != e->n_experts)
            return false;
        /* One entry per (kind, layer): reject pairs whose kinds coincide
         * with an earlier entry of the same layer. */
        for (uint32_t j = 0; j < i; j++) {
            if (m->entries[j].kind == en->kind &&
                m->entries[j].layer_begin == en->layer_begin)
                return false;
        }
        const uint64_t rank_half = (uint64_t)m->rank * half;
        if (en->kind == DS4_QWEN_PACK_KIND_EXPERT_GATE ||
            en->kind == DS4_QWEN_PACK_KIND_EXPERT_UP) {
            const uint32_t l = en->layer_begin;
            const uint64_t want_row =
                l < 64u && en->kind == DS4_QWEN_PACK_KIND_EXPERT_GATE
                    ? (e->layer_gate_row_b[l] ? e->layer_gate_row_b[l]
                                              : e->gate_row_bytes)
                    : (l < 64u && e->layer_up_row_b[l]
                           ? e->layer_up_row_b[l] : e->gate_row_bytes);
            if (en->src_rows != e->expert_ff || en->src_base != 0u ||
                en->global_rows != e->expert_ff ||
                en->row_begin != rank_half ||
                en->local_rows != half ||
                en->src_row_bytes != want_row ||
                en->local_row_bytes != want_row)
                return false;
            /* Types must match the engine's tensors when recorded; the
             * real model mixes IQ2_XS (17) and IQ3_XXS (18) layers. */
            uint32_t want_t = en->kind == DS4_QWEN_PACK_KIND_EXPERT_GATE
                ? e->gate_type : e->up_type;
            if (l < 64u) {
                const uint16_t ov = en->kind == DS4_QWEN_PACK_KIND_EXPERT_GATE
                    ? e->layer_gate_type[l] : e->layer_up_type[l];
                if (ov != 0u) want_t = ov;
            }
            if (en->type != 0u && en->type != want_t) return false;
        } else if (en->kind == DS4_QWEN_PACK_KIND_EXPERT_DOWN) {
            if (en->src_rows != e->down_rows || en->src_base != 0u ||
                en->row_begin != 0u || en->global_rows != e->down_rows ||
                en->local_rows != e->down_rows ||
                en->src_row_bytes != e->down_k_blocks * 18u ||
                en->local_row_bytes != e->down_row_bytes ||
                en->k_blocks_global != e->down_k_blocks ||
                en->k_blocks_local != e->down_k_blocks / 2u)
                return false;
            if (en->type != 0u && en->type != e->down_type) return false;
        } else {
            return false; /* only GATE/UP/DOWN make a consumable pack */
        }
    }
    return true;
}

/* R05: generation-pointer resolution.  Reads <base>.r<rank>.current (a
 * single line with the generation id) and derives the two final paths.
 * Only that small file is read; never the 22 GiB data. */
bool ds4_qwen_pack_resolve_current(const char *base_path, uint32_t rank,
                                   char *data_path, size_t data_len,
                                   char *manifest_path, size_t man_len) {
    if (!base_path || !data_path || !manifest_path || data_len == 0 ||
        man_len == 0 || rank > 1u)
        return false;
    char cur_path[1024];
    if (snprintf(cur_path, sizeof(cur_path), "%s.r%u.current",
                 base_path, rank) >= (int)sizeof(cur_path))
        return false;
    FILE *f = fopen(cur_path, "r");
    if (!f) return false;
    char gen[128] = {0};
    const size_t got = fread(gen, 1, sizeof(gen) - 1u, f);
    fclose(f);
    for (size_t i = 0; i < got; i++) {
        const char c = gen[i];
        if (c == '\n' || c == '\r') {
            gen[i] = '\0';
            break;
        }
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') ||
              (c >= 'A' && c <= 'Z') || c == '-' || c == '_' || c == '.'))
            return false; /* strict: no path tricks through the pointer */
    }
    if (gen[0] == '\0' || got == sizeof(gen) - 1u) return false;
    const int dn = snprintf(data_path, data_len, "%s.r%u.%s",
                            base_path, rank, gen);
    const int mn = snprintf(manifest_path, man_len, "%s.r%u.%s.manifest",
                            base_path, rank, gen);
    if (dn < 0 || (size_t)dn >= data_len || mn < 0 ||
        (size_t)mn >= man_len)
        return false;
    return true;
}

bool ds4_qwen_pack_verify_files(const char *manifest_path,
                                const char *data_path,
                                uint32_t expect_rank,
                                uint32_t expect_world) {
    if (!manifest_path || !data_path) return false;
    ds4_qwen_pack_manifest m;
    if (!ds4_qwen_pack_manifest_parse(manifest_path, &m)) return false;
    FILE *f = fopen(data_path, "rb");
    if (!f) return false;
    bool ok = true;
    if (fseek(f, 0, SEEK_END) != 0) ok = false;
    const long sz = ok ? ftell(f) : -1;
    if (sz < 0) ok = false;
    if (ok && !ds4_qwen_pack_manifest_validate(&m, (uint64_t)sz, expect_rank,
                                               expect_world))
        ok = false;
    static uint8_t buf[65536];
    for (uint32_t i = 0; ok && i < m.entry_count; i++) {
        const ds4_qwen_pack_entry *e = &m.entries[i];
        if (fseek(f, (long)e->file_offset, SEEK_SET) != 0) {
            ok = false;
            break;
        }
        /* Recompute FNV streaming (entry sizes in tests are small; the
         * loop is still chunked so real packs never need full residency). */
        uint64_t h = UINT64_C(14695981039346656037);
        uint64_t left = e->file_bytes;
        while (left > 0) {
            const size_t n =
                left > sizeof(buf) ? sizeof(buf) : (size_t)left;
            if (fread(buf, 1, n, f) != n) {
                ok = false;
                break;
            }
            for (size_t k = 0; k < n; k++) {
                h ^= buf[k];
                h *= UINT64_C(1099511628211);
            }
            left -= n;
        }
        if (ok && h != e->fnv) ok = false;
    }
    fclose(f);
    return ok;
}

/* --- runtime loader (mmap) --- */

struct ds4_qwen_pack_loader {
    ds4_qwen_pack_manifest m;
    uint8_t *map;
    uint64_t map_bytes;
};

bool ds4_qwen_pack_loader_open(const char *manifest_path,
                               const char *data_path,
                               uint32_t expect_rank, uint32_t expect_world,
                               bool verify_fnv,
                               ds4_qwen_pack_loader **out) {
    return ds4_qwen_pack_loader_open_ex(manifest_path, data_path,
                                        expect_rank, expect_world,
                                        verify_fnv, NULL, out);
}

bool ds4_qwen_pack_loader_open_ex(const char *manifest_path,
                                  const char *data_path,
                                  uint32_t expect_rank,
                                  uint32_t expect_world,
                                  bool verify_fnv,
                                  const ds4_qwen_pack_app_expect *app,
                                  ds4_qwen_pack_loader **out) {
    if (!out || !manifest_path || !data_path) return false;
    ds4_qwen_pack_manifest m;
    if (!ds4_qwen_pack_manifest_parse(manifest_path, &m)) return false;
    FILE *f = fopen(data_path, "rb");
    if (!f) return false;
    bool ok = fseek(f, 0, SEEK_END) == 0;
    const long sz = ok ? ftell(f) : -1;
    if (fclose(f) != 0) ok = false;
    if (!ok || sz < 0) return false;
    if (!ds4_qwen_pack_manifest_validate(&m, (uint64_t)sz, expect_rank,
                                         expect_world))
        return false;
    /* R04: application-level validation (ownership halves, per-layer
     * triples, types, expert coverage) before any mmap/registration. */
    if (app && !ds4_qwen_pack_manifest_validate_application(&m, app))
        return false;
    if (verify_fnv && !ds4_qwen_pack_verify_files(manifest_path, data_path,
                                                  expect_rank, expect_world))
        return false;
    const int fd = open(data_path, O_RDONLY);
    if (fd < 0) return false;
    void *map = mmap(NULL, (size_t)sz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) return false;
    /* Read-ahead the manifest-declared bytes so the first kernels do not
     * pay per-page faults on 22 GiB; advisory only, RSS stays demand-       
     * paged (R07/P04: this is not a bounded window, so keep MADV_WILLNEED   
     * opt-in via verify_fnv semantics is NOT implied; the engine admission  
     * accounts the pack as mapped, not resident). */
    if (madvise(map, (size_t)sz, MADV_WILLNEED) != 0) {
        /* Advisory only: pages are fetched on demand anyway. */
    }
    ds4_qwen_pack_loader *l = calloc(1, sizeof(*l));
    if (!l) {
        munmap(map, (size_t)sz);
        return false;
    }
    l->m = m;
    l->map = map;
    l->map_bytes = (uint64_t)sz;
    *out = l;
    return true;
}

void ds4_qwen_pack_loader_close(ds4_qwen_pack_loader *l) {
    if (!l) return;
    if (l->map && l->map_bytes) munmap(l->map, (size_t)l->map_bytes);
    free(l);
}

uint32_t ds4_qwen_pack_loader_find(const ds4_qwen_pack_loader *l,
                                   uint32_t kind, uint32_t layer) {
    if (!l) return 0;
    for (uint32_t i = 0; i < l->m.entry_count; i++)
        if (l->m.entries[i].kind == kind &&
            l->m.entries[i].layer_begin == layer)
            return i;
    return l->m.entry_count;
}

const ds4_qwen_pack_entry *ds4_qwen_pack_loader_entry(
        const ds4_qwen_pack_loader *l, uint32_t index) {
    if (!l || index >= l->m.entry_count) return NULL;
    return &l->m.entries[index];
}

bool ds4_qwen_pack_loader_expert_offset(const ds4_qwen_pack_loader *l,
                                        uint32_t index, uint32_t expert,
                                        uint64_t *offset_out) {
    if (!l || !offset_out || index >= l->m.entry_count) return false;
    const ds4_qwen_pack_entry *e = &l->m.entries[index];
    if (expert < e->expert_begin || expert >= e->expert_end) return false;
    uint64_t section = 0;
    if (!mul_u64(e->local_rows, e->local_row_bytes, &section)) return false;
    uint64_t expert_span = 0;
    if (section != 0 && expert - e->expert_begin > UINT64_MAX / section)
        return false;
    expert_span = (uint64_t)(expert - e->expert_begin) * section;
    if (expert_span > e->file_bytes) return false;
    if (e->file_offset > l->map_bytes ||
        expert_span > l->map_bytes - e->file_offset)
        return false;
    *offset_out = e->file_offset + expert_span;
    return true;
}

const void *ds4_qwen_pack_loader_map(const ds4_qwen_pack_loader *l) {
    return l ? (const void *)l->map : NULL;
}

uint64_t ds4_qwen_pack_loader_bytes(const ds4_qwen_pack_loader *l) {
    return l ? l->map_bytes : 0u;
}

const ds4_qwen_pack_manifest *ds4_qwen_pack_loader_manifest(
        const ds4_qwen_pack_loader *l) {
    return l ? &l->m : NULL;
}
