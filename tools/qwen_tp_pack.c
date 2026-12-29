/* Qwen expert-TP rank packer (AUDIT-2026-09-14 P2.1).
 *
 * Reads 1..N GGUF shards by blocks and writes the compact per-rank pack
 * WITHOUT dequantizing/requantizing the weights.  Only the owned halves
 * are ever copied: gate/up rows [rank*half, +half) verbatim, down K-block
 * halves per output row.  Model bytes are touched once via pread; the only
 * resident buffers are one blob at a time (largest: one down shard,
 * 512 experts * 2560 rows * 192 B = 240 MiB) — never model + full copy.
 *
 * Pure CPU + libc + ds4_qwen_pack.c.  No GPU, no ds4 linkage, no execution
 * path.  DeepSeek-agnostic (Qwen tensor names only).
 *
 * usage:
 *   qwen_tp_pack --rank 0|1 --out PACK[.rN] [--manifest MAN]
 *                [--origin-desc DESC] [--list] PART.gguf [PART.gguf ...]
 *   qwen_tp_pack --verify MANIFEST PACK
 *   qwen_tp_pack --verify-current BASE RANK
 *   --gen ID publishes an immutable generation: data/manifest become
 *   BASE.r<rank>.ID(+.manifest) and a single atomic BASE.r<rank>.current
 *   pointer is written last (R05).  With --gen, --out names the BASE
 *   (do not append .rN).  --origin-file reads one 64-hex sha256 per GGUF
 *   part and folds them (FNV-1a64 over the concatenation) into the 16-hex
 *   origin_id recorded in the manifest (R06).
 *   --list discovers layers/tensors and prints the pack plan without writing.
 *   --verify parses the manifest, structural-validates it and recomputes
 *   every entry FNV over PACK (expected rank/world come from the manifest).
 *   --verify-current resolves the current pointer of a base/rank and
 *   verifies that generation (runtime readiness pre-check).
 */
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "ds4_qwen_pack.h"

#define MAX_PARTS 8u
#define MAX_LAYERS 256u
#define BOUNCE_MAX ((uint64_t)1 << 30) /* per-blob assembly cap: 1 GiB */

typedef struct {
    const uint8_t *data;
    uint64_t size;
    uint64_t pos;
    const char *path;
    bool failed;
} cur;

static void c_fail(cur *c, const char *what) {
    fprintf(stderr, "qwen_tp_pack: %s: %s\n", c->path, what);
    c->failed = true;
}

static bool c_need(cur *c, uint64_t n) {
    if (n > c->size || c->pos > c->size - n) {
        c_fail(c, "truncated GGUF header/directory");
        return false;
    }
    return true;
}

static uint32_t c_u32(cur *c) {
    uint32_t v = 0;
    if (!c_need(c, 4)) return 0;
    for (unsigned i = 0; i < 4; i++) v |= (uint32_t)c->data[c->pos + i] << (8u * i);
    c->pos += 4;
    return v;
}

static uint64_t c_u64(cur *c) {
    uint64_t v = 0;
    if (!c_need(c, 8)) return 0;
    for (unsigned i = 0; i < 8; i++) v |= (uint64_t)c->data[c->pos + i] << (8u * i);
    c->pos += 8;
    return v;
}

/* GGUF metadata value skipper (mirror of the engine's; strings/arrays). */
static bool c_skip_value(cur *c, uint32_t type, int depth, uint32_t *align_out,
                         const char *key) {
    static const uint8_t sb[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
    if (depth > 8) {
        c_fail(c, "metadata nesting too deep");
        return false;
    }
    if (type <= 12 && sb[type] != 0) {
        if (align_out && key && strcmp(key, "general.alignment") == 0 && type == 4) {
            uint32_t a = c_u32(c);
            if (!c->failed && a != 0 && (a & (a - 1u)) == 0 && a <= 4096u)
                *align_out = a;
            return !c->failed;
        }
        if (!c_need(c, sb[type])) return false;
        c->pos += sb[type];
        return true;
    }
    if (type == 8) {
        const uint64_t n = c_u64(c);
        if (c->failed || !c_need(c, n)) return false;
        c->pos += n;
        return true;
    }
    if (type == 9) {
        const uint32_t et = c_u32(c);
        const uint64_t n = c_u64(c);
        if (c->failed) return false;
        for (uint64_t i = 0; i < n; i++)
            if (!c_skip_value(c, et, depth + 1, NULL, NULL)) return false;
        return true;
    }
    c_fail(c, "unsupported metadata type");
    return false;
}

/* Quant block facts: full engine table mirror (directory parsing must
 * accept every type the model contains; packing itself only needs the
 * expert row/block math, which is generic over elems/bytes). */
typedef struct {
    const char *name;
    uint32_t elems;
    uint32_t bytes;
} qinfo;

static bool quant_info(uint32_t type, qinfo *out) {
    static const qinfo table[] = {
        [0] = {"f32", 1, 4},    [1] = {"f16", 1, 2},
        [2] = {"q4_0", 32, 18}, [3] = {"q4_1", 32, 20},
        [6] = {"q5_0", 32, 22}, [7] = {"q5_1", 32, 24},
        [8] = {"q8_0", 32, 34}, [9] = {"q8_1", 32, 40},
        [10] = {"q2_k", 256, 84}, [11] = {"q3_k", 256, 110},
        [12] = {"q4_k", 256, 144}, [13] = {"q5_k", 256, 176},
        [14] = {"q6_k", 256, 210}, [15] = {"q8_k", 256, 292},
        [16] = {"iq2_xxs", 256, 66}, [17] = {"iq2_xs", 256, 74},
        [18] = {"iq3_xxs", 256, 98}, [19] = {"iq1_s", 256, 110},
        [20] = {"iq4_nl", 32, 18}, [21] = {"iq3_s", 256, 110},
        [22] = {"iq2_s", 256, 82}, [23] = {"iq4_xs", 256, 136},
        [24] = {"i8", 1, 1}, [25] = {"i16", 1, 2},
        [26] = {"i32", 1, 4}, [27] = {"i64", 1, 8},
        [28] = {"f64", 1, 8}, [29] = {"iq1_m", 256, 56},
        [30] = {"bf16", 1, 2}, [39] = {"mxfp4", 32, 17},
    };
    if (type >= sizeof(table) / sizeof(table[0]) || !table[type].name)
        return false;
    *out = table[type];
    return true;
}

typedef struct {
    char name[192];
    uint32_t ndim;
    uint64_t dim[4];
    uint32_t type;
    uint64_t data_off; /* absolute file offset of tensor bytes */
    uint64_t nbytes;
} tinfo;

typedef struct {
    const char *path;
    int fd;
    uint64_t size;
    uint32_t align;
    tinfo *tensors;
    uint64_t ntensors;
} part;

static void part_close(part *p) {
    if (p->fd >= 0) close(p->fd);
    free(p->tensors);
    memset(p, 0, sizeof(*p));
    p->fd = -1;
}

/* Parse one shard header+directory.  Only the directory is read (two
 * bounded preads); payloads stay on disk until the copy phase. */
static bool part_open(const char *path, part *p) {
    memset(p, 0, sizeof(*p));
    p->fd = -1;
    p->path = path;
    p->align = 32;
    const int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "qwen_tp_pack: %s: %s\n", path, strerror(errno));
        return false;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 24) {
        fprintf(stderr, "qwen_tp_pack: %s: cannot stat\n", path);
        close(fd);
        return false;
    }
    /* Directory bound: 32 MiB covers the frozen headers; larger ones abort
     * loudly instead of mapping the world. */
    const uint64_t dir_cap = (uint64_t)32 << 20;
    const uint64_t want = (uint64_t)st.st_size < dir_cap ? (uint64_t)st.st_size : dir_cap;
    uint8_t *dir = malloc((size_t)want);
    if (!dir) {
        fprintf(stderr, "qwen_tp_pack: out of memory\n");
        close(fd);
        return false;
    }
    uint64_t got = 0;
    while (got < want) {
        const ssize_t n = pread(fd, dir + got, (size_t)(want - got), (off_t)got);
        if (n <= 0) {
            fprintf(stderr, "qwen_tp_pack: %s: short read: %s\n", path,
                    n == 0 ? "eof" : strerror(errno));
            free(dir);
            close(fd);
            return false;
        }
        got += (uint64_t)n;
    }
    cur c = {.data = dir, .size = want, .pos = 0, .path = path};
    if (c_u32(&c) != UINT32_C(0x46554747) || c.failed) {
        fprintf(stderr, "qwen_tp_pack: %s: not a GGUF file\n", path);
        free(dir);
        close(fd);
        return false;
    }
    if (c_u32(&c) != 3 || c.failed) {
        fprintf(stderr, "qwen_tp_pack: %s: only GGUF v3\n", path);
        free(dir);
        close(fd);
        return false;
    }
    const uint64_t n_tensors = c_u64(&c);
    const uint64_t n_kv = c_u64(&c);
    if (c.failed || n_tensors > 1000000u || n_kv > 1000000u) {
        fprintf(stderr, "qwen_tp_pack: %s: insane counts\n", path);
        free(dir);
        close(fd);
        return false;
    }
    for (uint64_t i = 0; i < n_kv && !c.failed; i++) {
        const uint64_t kl = c_u64(&c);
        if (c.failed || kl > 256 || !c_need(&c, kl)) break;
        char key[257];
        memcpy(key, c.data + c.pos, (size_t)kl);
        key[kl] = '\0';
        c.pos += kl;
        const uint32_t t = c_u32(&c);
        if (!c_skip_value(&c, t, 0, &p->align, key)) break;
    }
    tinfo *tensors = NULL;
    if (!c.failed) {
        tensors = calloc(n_tensors > 0 ? (size_t)n_tensors : 1, sizeof(*tensors));
        if (!tensors) {
            fprintf(stderr, "qwen_tp_pack: out of memory\n");
            free(dir);
            close(fd);
            return false;
        }
    }
    for (uint64_t i = 0; i < n_tensors && !c.failed; i++) {
        const uint64_t nl = c_u64(&c);
        if (c.failed || nl == 0 || nl >= sizeof(tensors[i].name) || !c_need(&c, nl)) {
            c_fail(&c, "bad tensor name");
            break;
        }
        memcpy(tensors[i].name, c.data + c.pos, (size_t)nl);
        tensors[i].name[nl] = '\0';
        c.pos += nl;
        tensors[i].ndim = c_u32(&c);
        if (c.failed || tensors[i].ndim == 0 || tensors[i].ndim > 4) {
            c_fail(&c, "bad tensor ndim");
            break;
        }
        for (uint32_t d = 0; d < tensors[i].ndim; d++) tensors[i].dim[d] = c_u64(&c);
        tensors[i].type = c_u32(&c);
        const uint64_t rel = c_u64(&c);
        if (c.failed) break;
        qinfo qi;
        if (!quant_info(tensors[i].type, &qi)) {
            fprintf(stderr, "qwen_tp_pack: %s: tensor %s has unsupported type %u\n",
                    path, tensors[i].name, tensors[i].type);
            c.failed = true;
            break;
        }
        /* Byte size from dims (dim0 must be block-aligned). */
        uint64_t blocks = 0, elems = 1;
        if (tensors[i].dim[0] % qi.elems != 0) {
            fprintf(stderr, "qwen_tp_pack: %s: tensor %s dim0 not block aligned\n",
                    path, tensors[i].name);
            c.failed = true;
            break;
        }
        blocks = tensors[i].dim[0] / qi.elems;
        for (uint32_t d = 1; d < tensors[i].ndim; d++) {
            if (tensors[i].dim[d] != 0 && elems > UINT64_MAX / tensors[i].dim[d]) {
                c_fail(&c, "tensor size overflow");
                break;
            }
            elems *= tensors[i].dim[d];
        }
        if (c.failed) break;
        if (blocks != 0 && elems > UINT64_MAX / blocks / qi.bytes) {
            c_fail(&c, "tensor size overflow");
            break;
        }
        tensors[i].nbytes = blocks * elems * qi.bytes;
        tensors[i].data_off = rel; /* relative for now; absolutized below */
    }
    /* Tensor payloads start once, after the whole directory, at the file
     * alignment — never per-tensor from the evolving cursor. */
    const uint64_t data_start =
        (c.pos + p->align - 1u) & ~(uint64_t)(p->align - 1u);
    for (uint64_t i = 0; i < n_tensors && !c.failed; i++) {
        const uint64_t rel = tensors[i].data_off;
        if (rel > UINT64_MAX - data_start ||
            data_start + rel > (uint64_t)st.st_size ||
            tensors[i].nbytes > (uint64_t)st.st_size - data_start - rel) {
            fprintf(stderr, "qwen_tp_pack: %s: tensor %s out of file bounds\n",
                    path, tensors[i].name);
            c.failed = true;
            break;
        }
        tensors[i].data_off = data_start + rel;
    }
    free(dir);
    if (c.failed) {
        free(tensors);
        close(fd);
        return false;
    }
    p->fd = fd;
    p->size = (uint64_t)st.st_size;
    p->tensors = tensors;
    p->ntensors = n_tensors;
    return true;
}

static const tinfo *part_find(const part *p, const char *name) {
    for (uint64_t i = 0; i < p->ntensors; i++)
        if (!strcmp(p->tensors[i].name, name)) return &p->tensors[i];
    return NULL;
}

/* Cross-shard lookup: exactly one home per tensor (multipart duplicates abort). */
static bool find_tensor(part *parts, uint32_t nparts, const char *name,
                        const tinfo **out, uint32_t *part_idx) {
    const tinfo *hit = NULL;
    uint32_t at = 0;
    for (uint32_t i = 0; i < nparts; i++) {
        const tinfo *t = part_find(&parts[i], name);
        if (t) {
            if (hit) {
                fprintf(stderr, "qwen_tp_pack: duplicate tensor %s\n", name);
                return false;
            }
            hit = t;
            at = i;
        }
    }
    if (!hit) return false;
    *out = hit;
    *part_idx = at;
    return true;
}

static bool read_full(int fd, uint64_t off, void *dst, uint64_t n, const char *what) {
    uint8_t *p = dst;
    while (n > 0) {
        const ssize_t r = pread(fd, p, n > INT32_MAX ? INT32_MAX : (size_t)n, (off_t)off);
        if (r <= 0) {
            fprintf(stderr, "qwen_tp_pack: short read %s: %s\n", what,
                    r == 0 ? "eof" : strerror(errno));
            return false;
        }
        p += r;
        off += (uint64_t)r;
        n -= (uint64_t)r;
    }
    return true;
}

static void usage(const char *prog) {
    fprintf(stderr,
            "usage: %s --rank 0|1 --out PACK [--manifest MAN] [--origin-desc DESC]\n"
            "                [--gen ID] [--origin-file FILE] [--origin-id HEX16]\n"
            "                [--list] PART.gguf [PART.gguf ...]\n"
            "       %s --verify MANIFEST PACK\n"
            "       %s --verify-current BASE RANK\n",
            prog, prog, prog);
}

int main(int argc, char **argv) {
    uint32_t rank = 2u;
    const char *out_path = NULL, *man_path = NULL, *origin_desc = "gguf-multipart";
    const char *gen_id = NULL, *origin_file = NULL, *origin_id_arg = NULL;
    bool list_only = false, verify_only = false;
    const char *verify_man = NULL, *verify_data = NULL;
    char man_buf[1024];
    char verify_data_buf[1024], verify_man_buf[1024];
    int first_part = 1;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--rank") && i + 1 < argc) {
            rank = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (!strcmp(argv[i], "--out") && i + 1 < argc) {
            out_path = argv[++i];
        } else if (!strcmp(argv[i], "--manifest") && i + 1 < argc) {
            man_path = argv[++i];
        } else if (!strcmp(argv[i], "--origin-desc") && i + 1 < argc) {
            origin_desc = argv[++i];
        } else if (!strcmp(argv[i], "--gen") && i + 1 < argc) {
            gen_id = argv[++i];
        } else if (!strcmp(argv[i], "--origin-file") && i + 1 < argc) {
            origin_file = argv[++i];
        } else if (!strcmp(argv[i], "--origin-id") && i + 1 < argc) {
            origin_id_arg = argv[++i];
        } else if (!strcmp(argv[i], "--list")) {
            list_only = true;
        } else if (!strcmp(argv[i], "--verify") && i + 2 < argc) {
            verify_only = true;
            verify_man = argv[++i];
            verify_data = argv[++i];
        } else if (!strcmp(argv[i], "--verify-current") && i + 2 < argc) {
            verify_only = true;
            char base[1024];
            snprintf(base, sizeof(base), "%s", argv[++i]);
            const uint32_t vrank = (uint32_t)strtoul(argv[++i], NULL, 10);
            if (vrank > 1u ||
                !ds4_qwen_pack_resolve_current(base, vrank, verify_data_buf,
                                               sizeof(verify_data_buf),
                                               verify_man_buf,
                                               sizeof(verify_man_buf))) {
                fprintf(stderr,
                        "qwen_tp_pack: cannot resolve %s.r%u.current\n",
                        base, vrank);
                return 1;
            }
            verify_man = verify_man_buf;
            verify_data = verify_data_buf;
        } else if (argv[i][0] == '-') {
            usage(argv[0]);
            return 2;
        } else {
            first_part = i;
            break;
        }
    }
    if (verify_only) {
        ds4_qwen_pack_manifest m;
        if (!ds4_qwen_pack_manifest_parse(verify_man, &m)) {
            fprintf(stderr, "qwen_tp_pack: cannot parse %s\n", verify_man);
            return 1;
        }
        printf("qwen_tp_pack: manifest rank=%u world=%u mode=%s entries=%u origin=%s (%llu bytes) origin_id=%s\n",
               m.rank, m.world, m.mode, m.entry_count, m.origin_desc,
               (unsigned long long)m.origin_bytes, m.origin_id[0] ? m.origin_id : "-");
        if (!ds4_qwen_pack_verify_files(verify_man, verify_data, m.rank, m.world)) {
            fprintf(stderr, "qwen_tp_pack: VERIFY FAILED %s\n", verify_data);
            return 1;
        }
        printf("qwen_tp_pack: VERIFY OK %s\n", verify_data);
        return 0;
    }
    if ((list_only && rank != 2u && rank > 1u) || (!list_only && rank > 1u) ||
        (!list_only && !out_path) || first_part >= argc) {
        usage(argv[0]);
        return 2;
    }
    if (gen_id) {
        for (const char *p = gen_id; *p; p++) {
            if (!((*p >= '0' && *p <= '9') || (*p >= 'a' && *p <= 'z') ||
                  (*p >= 'A' && *p <= 'Z') || *p == '-' || *p == '_' ||
                  *p == '.')) {
                fprintf(stderr, "qwen_tp_pack: --gen id must be [0-9a-zA-Z-_.]\n");
                return 2;
            }
        }
    }
    const uint32_t nparts = (uint32_t)(argc - first_part);
    if (nparts > MAX_PARTS) {
        fprintf(stderr, "qwen_tp_pack: too many parts (max %u)\n", MAX_PARTS);
        return 1;
    }
    if (!man_path && out_path) {
        if (gen_id) {
            /* Generation flow: --out is the BASE; final paths carry
             * .r<rank>.<gen> (+ .manifest). */
            snprintf(man_buf, sizeof(man_buf), "%s.r%u.%s.manifest",
                     out_path, rank, gen_id);
        } else {
            snprintf(man_buf, sizeof(man_buf), "%s.manifest", out_path);
        }
        man_path = man_buf;
    }
    static char base_out[1024];
    snprintf(base_out, sizeof(base_out), "%s", out_path);
    if (gen_id) {
        /* The data path is derived identically to the manifest path. */
        static char gen_data_buf[1024];
        snprintf(gen_data_buf, sizeof(gen_data_buf), "%s.r%u.%s",
                 base_out, rank, gen_id);
        out_path = gen_data_buf;
    }

    part parts[MAX_PARTS];
    memset(parts, 0, sizeof(parts));
    for (uint32_t i = 0; i < nparts; i++)
        if (!part_open(argv[first_part + (int)i], &parts[i])) {
            for (uint32_t j = 0; j < i; j++) part_close(&parts[j]);
            return 1;
        }

    /* Layer discovery over the required down tensors. */
    uint32_t layers[MAX_LAYERS];
    uint32_t nlayers = 0;
    for (uint32_t L = 0; L < MAX_LAYERS; L++) {
        char name[128];
        snprintf(name, sizeof(name), "blk.%u.ffn_down_exps.weight", L);
        const tinfo *t = NULL;
        uint32_t at = 0;
        if (!find_tensor(parts, nparts, name, &t, &at)) break;
        layers[nlayers++] = L;
    }
    if (nlayers == 0) {
        fprintf(stderr, "qwen_tp_pack: no blk.N.ffn_down_exps.weight found\n");
        for (uint32_t i = 0; i < nparts; i++) part_close(&parts[i]);
        return 1;
    }
    /* Origin identity: sizes + tensor counts + first 64 KiB of each part,
     * plus --origin-file per-part sha256 folded into origin_id (R06). */
    uint64_t origin_bytes = 0;
    uint64_t origin_fnv = UINT64_C(14695981039346656037);
    char origin_id[96] = "-";
    if (origin_id_arg) {
        if (strlen(origin_id_arg) == 16u) {
            snprintf(origin_id, sizeof(origin_id), "%s", origin_id_arg);
        } else {
            fprintf(stderr, "qwen_tp_pack: --origin-id must be 16 hex chars\n");
            for (uint32_t j = 0; j < nparts; j++) part_close(&parts[j]);
            return 2;
        }
    } else if (origin_file) {
        FILE *of = fopen(origin_file, "r");
        if (!of) {
            fprintf(stderr, "qwen_tp_pack: cannot open --origin-file %s\n",
                    origin_file);
            for (uint32_t j = 0; j < nparts; j++) part_close(&parts[j]);
            return 2;
        }
        char line[256];
        uint64_t h = UINT64_C(14695981039346656037);
        uint32_t n_hashes = 0;
        while (fgets(line, sizeof(line), of)) {
            size_t ln = strlen(line);
            while (ln > 0 && (line[ln - 1u] == '\n' || line[ln - 1u] == '\r'))
                line[--ln] = '\0';
            if (ln == 0) continue;
            if (ln != 64u) {
                fprintf(stderr,
                        "qwen_tp_pack: --origin-file line must be 64 hex\n");
                fclose(of);
                for (uint32_t j = 0; j < nparts; j++) part_close(&parts[j]);
                return 2;
            }
            for (size_t i = 0; i < ln; i++) {
                const char c = line[i];
                if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
                      (c >= 'A' && c <= 'F'))) {
                    fprintf(stderr,
                            "qwen_tp_pack: --origin-file has non-hex\n");
                    fclose(of);
                    for (uint32_t j = 0; j < nparts; j++)
                        part_close(&parts[j]);
                    return 2;
                }
                h ^= (uint8_t)c;
                h *= UINT64_C(1099511628211);
            }
            h ^= (uint8_t)'\n';
            h *= UINT64_C(1099511628211);
            n_hashes++;
        }
        fclose(of);
        if (n_hashes == 0 || n_hashes != nparts) {
            fprintf(stderr,
                    "qwen_tp_pack: --origin-file must have one sha256 per "
                    "part (%u parts)\n", nparts);
            for (uint32_t j = 0; j < nparts; j++) part_close(&parts[j]);
            return 2;
        }
        snprintf(origin_id, sizeof(origin_id), "%016llx",
                 (unsigned long long)h);
    }
    for (uint32_t i = 0; i < nparts; i++) {
        origin_bytes += parts[i].size;
        uint8_t head[65536];
        uint64_t n = parts[i].size < sizeof(head) ? parts[i].size : sizeof(head);
        if (!read_full(parts[i].fd, 0, head, n, "origin head")) {
            for (uint32_t j = 0; j < nparts; j++) part_close(&parts[j]);
            return 1;
        }
        origin_fnv = ds4_qwen_pack_fnv(&parts[i].size, sizeof(parts[i].size)) ^
                     (origin_fnv * UINT64_C(1099511628211));
        origin_fnv = ds4_qwen_pack_fnv(&parts[i].ntensors, sizeof(parts[i].ntensors)) ^
                     (origin_fnv * UINT64_C(1099511628211));
        /* Fold head bytes through the same FNV core. */
        uint64_t h = origin_fnv;
        for (uint64_t k = 0; k < n; k++) {
            h ^= head[k];
            h *= UINT64_C(1099511628211);
        }
        origin_fnv = h;
    }

    /* Plan entries first (validates geometry before any output exists). */
    typedef struct {
        ds4_qwen_pack_entry e;
        const tinfo *t;
        uint32_t part_idx;
        uint64_t src_base_bytes; /* section base within tensor bytes */
    } plan;
    plan plans[MAX_LAYERS * 3];
    uint32_t nplans = 0;
    bool plan_ok = true;
    /* --list plans rank 0 for display (geometry is rank-symmetric except
     * the implied half, which the copy phase asserts with the real rank). */
    const uint32_t plan_rank = list_only ? 0u : rank;
    for (uint32_t li = 0; plan_ok && li < nlayers; li++) {
        const uint32_t L = layers[li];
        char gname[128], uname[128], dname[128], funame[128];
        snprintf(gname, sizeof(gname), "blk.%u.ffn_gate_exps.weight", L);
        snprintf(uname, sizeof(uname), "blk.%u.ffn_up_exps.weight", L);
        snprintf(dname, sizeof(dname), "blk.%u.ffn_down_exps.weight", L);
        snprintf(funame, sizeof(funame), "blk.%u.ffn_gate_up_exps.weight", L);
        const tinfo *g = NULL, *u = NULL, *d = NULL, *fu = NULL;
        uint32_t gi = 0, ui = 0, di = 0, fui = 0;
        bool has_g = find_tensor(parts, nparts, gname, &g, &gi);
        bool has_u = find_tensor(parts, nparts, uname, &u, &ui);
        bool has_fu = find_tensor(parts, nparts, funame, &fu, &fui);
        if (!find_tensor(parts, nparts, dname, &d, &di)) {
            fprintf(stderr, "qwen_tp_pack: layer %u: missing %s\n", L, dname);
            plan_ok = false;
            break;
        }
        if (d->ndim != 3 || d->type != 20) {
            fprintf(stderr, "qwen_tp_pack: layer %u: down must be 3-D IQ4_NL\n", L);
            plan_ok = false;
            break;
        }
        const uint64_t n_exp = d->dim[2];
        const uint64_t down_rows = d->dim[1];
        if (d->dim[0] % 32u != 0 || (d->dim[0] / 32u) % 2u != 0 || n_exp == 0 ||
            down_rows == 0) {
            fprintf(stderr, "qwen_tp_pack: layer %u: down geometry not halvable\n", L);
            plan_ok = false;
            break;
        }
        /* Gate/up: fused preferred when present (production contract). */
        uint64_t up_out = 0, up_row = 0, gate_out = 0, gate_row = 0;
        const tinfo *gt = NULL, *ut = NULL;
        uint64_t gbase_rows = 0, ubase_rows = 0;
        uint32_t gpi = 0, upi = 0;
        if (has_fu) {
            if (fu->ndim != 3 || fu->dim[1] % 2u != 0) {
                fprintf(stderr, "qwen_tp_pack: layer %u: fused dim not splittable\n", L);
                plan_ok = false;
                break;
            }
            qinfo qi;
            if (!quant_info(fu->type, &qi) || fu->dim[0] % qi.elems != 0) {
                fprintf(stderr, "qwen_tp_pack: layer %u: fused bad type/dim\n", L);
                plan_ok = false;
                break;
            }
            gate_out = up_out = fu->dim[1] / 2u;
            gate_row = up_row = fu->dim[0] / qi.elems * qi.bytes;
            gt = ut = fu;
            gpi = upi = fui;
            gbase_rows = 0;
            ubase_rows = gate_out;
            if (has_g || has_u)
                fprintf(stderr, "qwen_tp_pack: layer %u: fused + separate coexist; using fused\n", L);
        } else {
            if (!has_g || !has_u) {
                fprintf(stderr, "qwen_tp_pack: layer %u: need gate+up or fused\n", L);
                plan_ok = false;
                break;
            }
            if (g->ndim != 3 || u->ndim != 3 || g->dim[1] % 2u != 0 ||
                u->dim[1] % 2u != 0) {
                fprintf(stderr, "qwen_tp_pack: layer %u: gate/up rows not halvable\n", L);
                plan_ok = false;
                break;
            }
            qinfo qg, qu;
            if (!quant_info(g->type, &qg) || !quant_info(u->type, &qu) ||
                g->dim[0] % qg.elems != 0 || u->dim[0] % qu.elems != 0) {
                fprintf(stderr, "qwen_tp_pack: layer %u: gate/up bad type/dim\n", L);
                plan_ok = false;
                break;
            }
            gate_out = g->dim[1];
            gate_row = g->dim[0] / qg.elems * qg.bytes;
            up_out = u->dim[1];
            up_row = u->dim[0] / qu.elems * qu.bytes;
            gt = g;
            ut = u;
            gpi = gi;
            upi = ui;
        }
        if (gt->dim[2] != n_exp || ut->dim[2] != n_exp) {
            fprintf(stderr, "qwen_tp_pack: layer %u: expert count mismatch\n", L);
            plan_ok = false;
            break;
        }
        if (n_exp > 4096u || gate_out > (1u << 20) || up_out > (1u << 20) ||
            down_rows > (1u << 20)) {
            fprintf(stderr, "qwen_tp_pack: layer %u: insane dims\n", L);
            plan_ok = false;
            break;
        }
        /* Sanity: tensor byte size matches dims (overflow-safe). */
        {
            qinfo qd;
            if (!quant_info(d->type, &qd)) {
                fprintf(stderr, "qwen_tp_pack: layer %u: down bad type\n", L);
                plan_ok = false;
                break;
            }
            const uint64_t drow = d->dim[0] / qd.elems * qd.bytes;
            bool size_ok = drow != 0 && down_rows != 0 && n_exp != 0 &&
                           gate_row != 0 && gate_out != 0 && up_row != 0 &&
                           up_out != 0 &&
                           drow <= UINT64_MAX / down_rows &&
                           drow * down_rows <= UINT64_MAX / n_exp &&
                           drow * down_rows * n_exp == d->nbytes &&
                           gate_row <= UINT64_MAX / gate_out &&
                           gate_row * gate_out <= UINT64_MAX / n_exp &&
                           gate_row * gate_out * n_exp == gt->nbytes &&
                           up_row <= UINT64_MAX / up_out &&
                           up_row * up_out <= UINT64_MAX / n_exp &&
                           up_row * up_out * n_exp == ut->nbytes;
            if (!size_ok) {
                fprintf(stderr, "qwen_tp_pack: layer %u: tensor size mismatch\n", L);
                plan_ok = false;
                break;
            }
        }
        if (nplans + 3 > sizeof(plans) / sizeof(plans[0])) {
            fprintf(stderr, "qwen_tp_pack: too many entries\n");
            plan_ok = false;
            break;
        }
        plan *pg = &plans[nplans++];
        if (!ds4_qwen_pack_expert_rows_layout(DS4_QWEN_PACK_KIND_EXPERT_GATE, L, 0,
                                              (uint32_t)n_exp, gt->dim[1], gbase_rows,
                                              (uint64_t)plan_rank * (gate_out / 2u), gate_out / 2u,
                                              gate_out, gate_row, &pg->e)) {
            fprintf(stderr, "qwen_tp_pack: layer %u: gate layout failed\n", L);
            plan_ok = false;
            break;
        }
        pg->e.type = gt->type;
        pg->t = gt;
        pg->part_idx = gpi;
        pg->src_base_bytes = gbase_rows * gate_row;
        plan *pu = &plans[nplans++];
        if (!ds4_qwen_pack_expert_rows_layout(DS4_QWEN_PACK_KIND_EXPERT_UP, L, 0,
                                              (uint32_t)n_exp, ut->dim[1], ubase_rows,
                                              (uint64_t)plan_rank * (up_out / 2u), up_out / 2u,
                                              up_out, up_row, &pu->e)) {
            fprintf(stderr, "qwen_tp_pack: layer %u: up layout failed\n", L);
            plan_ok = false;
            break;
        }
        pu->e.type = ut->type;
        pu->t = ut;
        pu->part_idx = upi;
        pu->src_base_bytes = ubase_rows * up_row;
        plan *pd = &plans[nplans++];
        if (!ds4_qwen_pack_expert_down_layout(plan_rank, L, 0, (uint32_t)n_exp, down_rows,
                                              d->dim[0] / 32u, DS4_QWEN_PACK_ALIGN_DEFAULT,
                                              &pd->e)) {
            fprintf(stderr, "qwen_tp_pack: layer %u: down layout failed\n", L);
            plan_ok = false;
            break;
        }
        pd->e.type = d->type;
        pd->t = d;
        pd->part_idx = di;
        pd->src_base_bytes = 0;
    }
    if (!plan_ok) {
        for (uint32_t i = 0; i < nparts; i++) part_close(&parts[i]);
        return 1;
    }

    uint64_t total = 0;
    for (uint32_t i = 0; i < nplans; i++) total += plans[i].e.file_bytes;
    printf("qwen_tp_pack: layers=%u experts/layer=%llu rank=%u entries=%u bytes=%llu\n",
           nlayers, (unsigned long long)(plans[0].e.expert_end), plan_rank, nplans,
           (unsigned long long)total);
    for (uint32_t i = 0; i < nplans; i++) {
        const char *k = plans[i].e.kind == DS4_QWEN_PACK_KIND_EXPERT_GATE ? "gate"
            : plans[i].e.kind == DS4_QWEN_PACK_KIND_EXPERT_UP ? "up" : "down";
        printf("  entry%u kind=%s layer=%u rows=%llu stride=%llu bytes=%llu\n", i, k,
               plans[i].e.layer_begin, (unsigned long long)plans[i].e.local_rows,
               (unsigned long long)plans[i].e.local_row_bytes,
               (unsigned long long)plans[i].e.file_bytes);
        if (list_only && i >= 11) {
            printf("  ... (%u more)\n", nplans - i - 1);
            break;
        }
    }
    if (list_only) {
        for (uint32_t i = 0; i < nparts; i++) part_close(&parts[i]);
        return 0;
    }

    ds4_qwen_pack_manifest hdr;
    memset(&hdr, 0, sizeof(hdr));
    strcpy(hdr.magic, DS4_QWEN_PACK_MAGIC);
    hdr.abi = DS4_QWEN_PACK_ABI_V1;
    hdr.rank = rank;
    hdr.world = 2;
    strcpy(hdr.mode, "expert_tp");
    snprintf(hdr.origin_desc, sizeof(hdr.origin_desc), "%s", origin_desc);
    hdr.origin_bytes = origin_bytes;
    hdr.origin_fnv = origin_fnv;
    hdr.align = DS4_QWEN_PACK_ALIGN_DEFAULT;
    hdr.layout_version = DS4_QWEN_PACK_LAYOUT_V2;
    snprintf(hdr.origin_id, sizeof(hdr.origin_id), "%s", origin_id);

    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s.tmp", out_path);
    ds4_qwen_pack_writer *w = NULL;
    if (!ds4_qwen_pack_writer_begin(&w, tmp, &hdr)) {
        fprintf(stderr, "qwen_tp_pack: cannot open %s\n", tmp);
        for (uint32_t i = 0; i < nparts; i++) part_close(&parts[i]);
        return 1;
    }
    bool ok = true;
    uint8_t *blob = NULL;
    uint64_t blob_cap = 0;
    for (uint32_t i = 0; ok && i < nplans; i++) {
        const plan *pl = &plans[i];
        if (pl->e.file_bytes > BOUNCE_MAX || pl->e.file_bytes > SIZE_MAX) {
            fprintf(stderr, "qwen_tp_pack: entry%u too large\n", i);
            ok = false;
            break;
        }
        if (pl->e.file_bytes > blob_cap) {
            free(blob);
            blob = malloc((size_t)pl->e.file_bytes);
            blob_cap = blob ? pl->e.file_bytes : 0;
            if (!blob) {
                fprintf(stderr, "qwen_tp_pack: out of memory for blob\n");
                ok = false;
                break;
            }
        }
        /* Assemble the owned bytes: gate/up copy row ranges verbatim;
         * down copies the owned K-block half of every output row. */
        uint64_t dst = 0;
        const uint64_t n_exp = pl->e.expert_end - pl->e.expert_begin;
        if (pl->e.kind == DS4_QWEN_PACK_KIND_EXPERT_DOWN) {
            const uint64_t rows = pl->e.local_rows;
            const uint64_t half_b = pl->e.k_blocks_local *
                                    DS4_QWEN_PACK_IQ4_NL_BLOCK_BYTES;
            const uint64_t stride = pl->e.local_row_bytes;
            const uint64_t src_stride = pl->e.src_row_bytes;
            const uint64_t k_off = (uint64_t)rank * half_b;
            const uint64_t exp_b = rows * src_stride;
            for (uint64_t e = 0; e < n_exp && ok; e++) {
                const uint64_t base =
                    pl->t->data_off + e * exp_b;
                for (uint64_t r = 0; r < rows && ok; r++) {
                    if (!read_full(parts[pl->part_idx].fd, base + r * src_stride + k_off,
                                   blob + dst + r * stride, half_b, "down half")) {
                        ok = false;
                        break;
                    }
                    if (stride > half_b)
                        memset(blob + dst + r * stride + half_b, 0, (size_t)(stride - half_b));
                }
                dst += rows * stride;
            }
        } else {
            const uint64_t rows = pl->e.local_rows;
            const uint64_t rb = pl->e.local_row_bytes;
            const uint64_t abs_row =
                pl->src_base_bytes / rb + pl->e.row_begin;
            const uint64_t exp_b = pl->e.src_rows * rb;
            for (uint64_t e = 0; e < n_exp && ok; e++) {
                const uint64_t off =
                    pl->t->data_off + e * exp_b + abs_row * rb;
                if (!read_full(parts[pl->part_idx].fd, off, blob + dst, rows * rb,
                               "row half")) {
                    ok = false;
                    break;
                }
                dst += rows * rb;
            }
        }
        if (ok && !ds4_qwen_pack_writer_append(w, &pl->e, blob, pl->e.file_bytes)) {
            fprintf(stderr, "qwen_tp_pack: append entry%u failed\n", i);
            ok = false;
        }
        if ((i & 15u) == 0u) {
            printf("qwen_tp_pack: %u/%u entries\r", i, nplans);
            fflush(stdout);
        }
    }
    printf("qwen_tp_pack: %u/%u entries\n", nplans, nplans);
    free(blob);
    for (uint32_t i = 0; i < nparts; i++) part_close(&parts[i]);
    if (!ok) {
        ds4_qwen_pack_writer_abort(&w);
        return 1;
    }
    if (!ds4_qwen_pack_writer_commit(&w, out_path, man_path)) {
        fprintf(stderr, "qwen_tp_pack: commit failed\n");
        return 1;
    }
    /* R05: the two renames above publish immutable generation files; the
     * atomic switch happens NOW with the single .current pointer.  Old
     * generations are never overwritten, so a crash before this rename
     * leaves the previous generation fully valid. */
    if (gen_id) {
        char cur_tmp[1024];
        snprintf(cur_tmp, sizeof(cur_tmp), "%s.r%u.current.tmp",
                 base_out, rank);
        char cur_final[1024];
        snprintf(cur_final, sizeof(cur_final), "%s.r%u.current",
                 base_out, rank);
        FILE *cf = fopen(cur_tmp, "w");
        if (!cf || fprintf(cf, "%s\n", gen_id) < 0 || fclose(cf) != 0 ||
            rename(cur_tmp, cur_final) != 0) {
            fprintf(stderr, "qwen_tp_pack: current-pointer publish failed\n");
            return 1;
        }
        printf("qwen_tp_pack: published %s -> %s\n", cur_final, gen_id);
    }
    printf("qwen_tp_pack: wrote %s + %s\n", out_path, man_path);
    return 0;
}
