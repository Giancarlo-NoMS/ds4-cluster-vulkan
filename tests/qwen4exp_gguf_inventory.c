/*
 * Inspect GGUF shard headers without touching tensor payloads.
 *
 * Qwen3.8-Flash-Next quantizations are multipart GGUFs.  The first shard
 * can contain only model metadata while later shards contain tensor
 * directories with only split metadata.  This utility deliberately parses
 * the GGUF header and tensor directory directly so the inventory can be
 * generated before downloading/resident-loading the model.
 */

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum {
    GGUF_UINT8 = 0,
    GGUF_INT8 = 1,
    GGUF_UINT16 = 2,
    GGUF_INT16 = 3,
    GGUF_UINT32 = 4,
    GGUF_INT32 = 5,
    GGUF_FLOAT32 = 6,
    GGUF_BOOL = 7,
    GGUF_STRING = 8,
    GGUF_ARRAY = 9,
    GGUF_UINT64 = 10,
    GGUF_INT64 = 11,
    GGUF_FLOAT64 = 12,
};

typedef struct {
    const uint8_t *data;
    size_t size;
    size_t pos;
} cursor;

typedef struct {
    uint64_t tensors;
    uint64_t kv;
    uint64_t type_count[64];
} inventory;

typedef struct {
    bool has_split_no;
    bool has_split_count;
    bool has_split_tensors_count;
    uint64_t split_no;
    uint64_t split_count;
    uint64_t split_tensors_count;
    bool has_architecture;
    char architecture[64];
} shard_metadata;

typedef struct {
    char **items;
    size_t count;
    size_t capacity;
} name_set;

static bool dump_metadata;
static void fail(const char *path, const char *what);

typedef struct {
    uint32_t state[8];
    uint64_t bits;
    uint8_t block[64];
    size_t block_len;
} sha256_ctx;

static uint32_t sha256_rotr(uint32_t value, unsigned count) {
    return (value >> count) | (value << (32u - count));
}

static void sha256_init(sha256_ctx *ctx) {
    static const uint32_t initial[8] = {
        UINT32_C(0x6a09e667), UINT32_C(0xbb67ae85), UINT32_C(0x3c6ef372),
        UINT32_C(0xa54ff53a), UINT32_C(0x510e527f), UINT32_C(0x9b05688c),
        UINT32_C(0x1f83d9ab), UINT32_C(0x5be0cd19),
    };
    memcpy(ctx->state, initial, sizeof(initial));
    ctx->bits = 0;
    ctx->block_len = 0;
}

static void sha256_transform(sha256_ctx *ctx, const uint8_t block[64]) {
    static const uint32_t k[64] = {
        UINT32_C(0x428a2f98), UINT32_C(0x71374491), UINT32_C(0xb5c0fbcf), UINT32_C(0xe9b5dba5),
        UINT32_C(0x3956c25b), UINT32_C(0x59f111f1), UINT32_C(0x923f82a4), UINT32_C(0xab1c5ed5),
        UINT32_C(0xd807aa98), UINT32_C(0x12835b01), UINT32_C(0x243185be), UINT32_C(0x550c7dc3),
        UINT32_C(0x72be5d74), UINT32_C(0x80deb1fe), UINT32_C(0x9bdc06a7), UINT32_C(0xc19bf174),
        UINT32_C(0xe49b69c1), UINT32_C(0xefbe4786), UINT32_C(0x0fc19dc6), UINT32_C(0x240ca1cc),
        UINT32_C(0x2de92c6f), UINT32_C(0x4a7484aa), UINT32_C(0x5cb0a9dc), UINT32_C(0x76f988da),
        UINT32_C(0x983e5152), UINT32_C(0xa831c66d), UINT32_C(0xb00327c8), UINT32_C(0xbf597fc7),
        UINT32_C(0xc6e00bf3), UINT32_C(0xd5a79147), UINT32_C(0x06ca6351), UINT32_C(0x14292967),
        UINT32_C(0x27b70a85), UINT32_C(0x2e1b2138), UINT32_C(0x4d2c6dfc), UINT32_C(0x53380d13),
        UINT32_C(0x650a7354), UINT32_C(0x766a0abb), UINT32_C(0x81c2c92e), UINT32_C(0x92722c85),
        UINT32_C(0xa2bfe8a1), UINT32_C(0xa81a664b), UINT32_C(0xc24b8b70), UINT32_C(0xc76c51a3),
        UINT32_C(0xd192e819), UINT32_C(0xd6990624), UINT32_C(0xf40e3585), UINT32_C(0x106aa070),
        UINT32_C(0x19a4c116), UINT32_C(0x1e376c08), UINT32_C(0x2748774c), UINT32_C(0x34b0bcb5),
        UINT32_C(0x391c0cb3), UINT32_C(0x4ed8aa4a), UINT32_C(0x5b9cca4f), UINT32_C(0x682e6ff3),
        UINT32_C(0x748f82ee), UINT32_C(0x78a5636f), UINT32_C(0x84c87814), UINT32_C(0x8cc70208),
        UINT32_C(0x90befffa), UINT32_C(0xa4506ceb), UINT32_C(0xbef9a3f7), UINT32_C(0xc67178f2),
    };
    uint32_t w[64];
    for (unsigned i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[4u * i] << 24) |
               ((uint32_t)block[4u * i + 1] << 16) |
               ((uint32_t)block[4u * i + 2] << 8) |
               (uint32_t)block[4u * i + 3];
    }
    for (unsigned i = 16; i < 64; i++) {
        const uint32_t s0 = sha256_rotr(w[i - 15], 7) ^
                             sha256_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = sha256_rotr(w[i - 2], 17) ^
                             sha256_rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2];
    uint32_t d = ctx->state[3], e = ctx->state[4], f = ctx->state[5];
    uint32_t g = ctx->state[6], h = ctx->state[7];
    for (unsigned i = 0; i < 64; i++) {
        const uint32_t s1 = sha256_rotr(e, 6) ^ sha256_rotr(e, 11) ^ sha256_rotr(e, 25);
        const uint32_t choose = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + s1 + choose + k[i] + w[i];
        const uint32_t s0 = sha256_rotr(a, 2) ^ sha256_rotr(a, 13) ^ sha256_rotr(a, 22);
        const uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = s0 + majority;
        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }
    ctx->state[0] += a;
    ctx->state[1] += b;
    ctx->state[2] += c;
    ctx->state[3] += d;
    ctx->state[4] += e;
    ctx->state[5] += f;
    ctx->state[6] += g;
    ctx->state[7] += h;
}

static void sha256_update(sha256_ctx *ctx, const uint8_t *data, size_t bytes) {
    ctx->bits += (uint64_t)bytes * 8u;
    while (bytes != 0) {
        const size_t room = sizeof(ctx->block) - ctx->block_len;
        const size_t take = bytes < room ? bytes : room;
        memcpy(ctx->block + ctx->block_len, data, take);
        ctx->block_len += take;
        data += take;
        bytes -= take;
        if (ctx->block_len == sizeof(ctx->block)) {
            sha256_transform(ctx, ctx->block);
            ctx->block_len = 0;
        }
    }
}

static void sha256_final(sha256_ctx *ctx, uint8_t digest[32]) {
    const uint64_t bits = ctx->bits;
    const uint8_t one = 0x80;
    sha256_update(ctx, &one, 1);
    const uint8_t zero = 0;
    while (ctx->block_len != 56) sha256_update(ctx, &zero, 1);
    uint8_t length[8];
    for (unsigned i = 0; i < sizeof(length); i++) {
        length[sizeof(length) - 1u - i] = (uint8_t)(bits >> (8u * i));
    }
    sha256_update(ctx, length, sizeof(length));
    for (unsigned i = 0; i < 8; i++) {
        digest[4u * i] = (uint8_t)(ctx->state[i] >> 24);
        digest[4u * i + 1] = (uint8_t)(ctx->state[i] >> 16);
        digest[4u * i + 2] = (uint8_t)(ctx->state[i] >> 8);
        digest[4u * i + 3] = (uint8_t)ctx->state[i];
    }
}

static void sha256_file(int fd, uint64_t size, uint8_t digest[32],
                        const char *path) {
    uint8_t buffer[1024 * 1024];
    sha256_ctx ctx;
    sha256_init(&ctx);
    uint64_t offset = 0;
    while (offset < size) {
        const size_t requested = size - offset < sizeof(buffer) ?
                                 (size_t)(size - offset) : sizeof(buffer);
        const ssize_t n = pread(fd, buffer, requested, (off_t)offset);
        if (n <= 0) fail(path, n == 0 ? "unexpected EOF while hashing" : strerror(errno));
        sha256_update(&ctx, buffer, (size_t)n);
        offset += (uint64_t)n;
    }
    sha256_final(&ctx, digest);
}

static void sha256_hex(const uint8_t digest[32], char out[65]) {
    static const char hex[] = "0123456789abcdef";
    for (unsigned i = 0; i < 32; i++) {
        out[2u * i] = hex[digest[i] >> 4];
        out[2u * i + 1] = hex[digest[i] & 15u];
    }
    out[64] = '\0';
}

static void fail(const char *path, const char *what) {
    fprintf(stderr, "qwen4exp-gguf-inventory: %s: %s\n", path, what);
    exit(EXIT_FAILURE);
}

static void need(cursor *c, size_t bytes, const char *path) {
    if (bytes > c->size - c->pos) fail(path, "truncated GGUF header");
}

static uint32_t read_u32(cursor *c, const char *path) {
    need(c, 4, path);
    const uint32_t v = (uint32_t)c->data[c->pos] |
                       ((uint32_t)c->data[c->pos + 1] << 8) |
                       ((uint32_t)c->data[c->pos + 2] << 16) |
                       ((uint32_t)c->data[c->pos + 3] << 24);
    c->pos += 4;
    return v;
}

static uint64_t read_u64(cursor *c, const char *path) {
    need(c, 8, path);
    uint64_t v = 0;
    for (unsigned i = 0; i < 8; i++) {
        v |= (uint64_t)c->data[c->pos + i] << (8u * i);
    }
    c->pos += 8;
    return v;
}

static void skip_bytes(cursor *c, uint64_t bytes, const char *path) {
    if (bytes > SIZE_MAX || (size_t)bytes > c->size - c->pos) {
        fail(path, "GGUF value exceeds mapped file");
    }
    c->pos += (size_t)bytes;
}

static void skip_string(cursor *c, const char *path) {
    skip_bytes(c, read_u64(c, path), path);
}

static void skip_value(cursor *c, uint32_t type, const char *path);

static bool read_scalar_u64(cursor *c, uint32_t type, uint64_t *out,
                            const char *path) {
    switch (type) {
    case GGUF_UINT8:
    case GGUF_INT8:
    case GGUF_BOOL:
        need(c, 1, path);
        *out = c->data[c->pos++];
        return true;
    case GGUF_UINT16:
    case GGUF_INT16:
        need(c, 2, path);
        *out = (uint64_t)c->data[c->pos] |
               ((uint64_t)c->data[c->pos + 1] << 8);
        c->pos += 2;
        return true;
    case GGUF_UINT32:
    case GGUF_INT32:
        *out = read_u32(c, path);
        return true;
    case GGUF_UINT64:
    case GGUF_INT64:
        *out = read_u64(c, path);
        return true;
    default:
        return false;
    }
}

static void read_metadata(cursor *c, uint32_t type, const char *key,
                          shard_metadata *metadata, const char *path) {
    uint64_t value = 0;
    if (strcmp(key, "general.architecture") == 0 && type == GGUF_STRING) {
        const uint64_t len = read_u64(c, path);
        if (len >= sizeof(metadata->architecture)) {
            skip_bytes(c, len, path);
            fail(path, "general.architecture is too long");
        }
        need(c, len, path);
        memcpy(metadata->architecture, c->data + c->pos, (size_t)len);
        metadata->architecture[len] = '\0';
        metadata->has_architecture = true;
        c->pos += (size_t)len;
        return;
    }
    if (strcmp(key, "split.no") == 0 ||
        strcmp(key, "split.count") == 0 ||
        strcmp(key, "split.tensors.count") == 0) {
        if (read_scalar_u64(c, type, &value, path)) {
            if (strcmp(key, "split.no") == 0) {
                metadata->has_split_no = true;
                metadata->split_no = value;
            } else if (strcmp(key, "split.count") == 0) {
                metadata->has_split_count = true;
                metadata->split_count = value;
            } else {
                metadata->has_split_tensors_count = true;
                metadata->split_tensors_count = value;
            }
            return;
        }
    }
    skip_value(c, type, path);
}

static void skip_value(cursor *c, uint32_t type, const char *path) {
    static const uint8_t scalar_bytes[] = {
        [GGUF_UINT8] = 1, [GGUF_INT8] = 1,
        [GGUF_UINT16] = 2, [GGUF_INT16] = 2,
        [GGUF_UINT32] = 4, [GGUF_INT32] = 4,
        [GGUF_FLOAT32] = 4, [GGUF_BOOL] = 1,
        [GGUF_UINT64] = 8, [GGUF_INT64] = 8,
        [GGUF_FLOAT64] = 8,
    };

    if (type == GGUF_STRING) {
        skip_string(c, path);
        return;
    }
    if (type == GGUF_ARRAY) {
        const uint32_t element_type = read_u32(c, path);
        const uint64_t count = read_u64(c, path);
        for (uint64_t i = 0; i < count; i++) {
            skip_value(c, element_type, path);
        }
        return;
    }
    if (type >= sizeof(scalar_bytes) || scalar_bytes[type] == 0) {
        fail(path, "unsupported GGUF metadata type");
    }
    skip_bytes(c, scalar_bytes[type], path);
}

static void read_key_and_value(cursor *c, shard_metadata *metadata,
                               const char *path) {
    const uint64_t len = read_u64(c, path);
    if (len > SIZE_MAX - 1) fail(path, "metadata key is too long");
    char *key = malloc((size_t)len + 1);
    if (!key) fail(path, "out of memory for metadata key");
    need(c, len, path);
    memcpy(key, c->data + c->pos, (size_t)len);
    key[len] = '\0';
    c->pos += (size_t)len;
    const uint32_t type = read_u32(c, path);
    if (dump_metadata &&
        (strncmp(key, "qwen4exp.", 9) == 0 ||
         strcmp(key, "split.no") == 0 ||
         strcmp(key, "split.count") == 0 ||
         strcmp(key, "split.tensors.count") == 0)) {
        if (type == GGUF_ARRAY) {
            cursor value = *c;
            const uint32_t element_type = read_u32(&value, path);
            const uint64_t count = read_u64(&value, path);
            printf("metadata key=%s type=array element_type=%u count=%" PRIu64 "\n",
                   key, element_type, count);
        } else {
            cursor value = *c;
            uint64_t scalar = 0;
            if (read_scalar_u64(&value, type, &scalar, path)) {
                printf("metadata key=%s type=%u value=%" PRIu64 "\n",
                       key, type, scalar);
            } else {
                printf("metadata key=%s type=%u\n", key, type);
            }
        }
    }
    read_metadata(c, type, key, metadata, path);
    free(key);
}

static void name_set_add(name_set *set, const char *name, size_t len,
                         const char *path) {
    for (size_t i = 0; i < set->count; i++) {
        if (strlen(set->items[i]) == len && memcmp(set->items[i], name, len) == 0) {
            fprintf(stderr, "qwen4exp-gguf-inventory: %s: duplicate tensor name: %.*s\n",
                    path, (int)len, name);
            exit(EXIT_FAILURE);
        }
    }
    if (set->count == set->capacity) {
        const size_t next = set->capacity == 0 ? 256 : set->capacity * 2;
        char **items = realloc(set->items, next * sizeof(*items));
        if (!items) fail(path, "out of memory for tensor names");
        set->items = items;
        set->capacity = next;
    }
    char *copy = malloc(len + 1);
    if (!copy) fail(path, "out of memory for tensor name");
    memcpy(copy, name, len);
    copy[len] = '\0';
    set->items[set->count++] = copy;
}

static void name_set_free(name_set *set) {
    for (size_t i = 0; i < set->count; i++) free(set->items[i]);
    free(set->items);
    memset(set, 0, sizeof(*set));
}

static const char *type_name(uint32_t type) {
    static const char *const names[] = {
        [0] = "f32", [1] = "f16", [2] = "q4_0", [3] = "q4_1",
        [6] = "q5_0", [7] = "q5_1", [8] = "q8_0", [9] = "q8_1",
        [10] = "q2_k", [11] = "q3_k", [12] = "q4_k", [13] = "q5_k",
        [14] = "q6_k", [15] = "q8_k", [16] = "iq2_xxs",
        [17] = "iq2_xs", [18] = "iq3_xxs", [19] = "iq1_s",
        [20] = "iq4_nl", [21] = "iq3_s", [22] = "iq2_s",
        [23] = "iq4_xs", [24] = "i8", [25] = "i16", [26] = "i32",
        [27] = "i64", [28] = "f64", [29] = "iq1_m", [30] = "bf16",
        [39] = "mxfp4",
    };
    return type < sizeof(names) / sizeof(names[0]) && names[type]
               ? names[type]
               : "unknown";
}

static void inspect(const char *path, inventory *out, bool list_names,
                    bool calculate_sha256, shard_metadata *metadata,
                    name_set *names) {
    const int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "qwen4exp-gguf-inventory: %s: %s\n", path, strerror(errno));
        exit(EXIT_FAILURE);
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 24) fail(path, "cannot stat GGUF shard");
    const size_t size = (size_t)st.st_size;
    const uint8_t *map = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) fail(path, "cannot map GGUF shard");

    cursor c = { .data = map, .size = size, .pos = 0 };
    if (read_u32(&c, path) != UINT32_C(0x46554747)) fail(path, "not a GGUF file");
    if (read_u32(&c, path) != 3) fail(path, "only GGUF version 3 is supported");

    const uint64_t n_tensors = read_u64(&c, path);
    const uint64_t n_kv = read_u64(&c, path);
    if (n_tensors > UINT64_MAX / 40u) fail(path, "tensor count overflow");

    inventory current = { .tensors = n_tensors, .kv = n_kv };
    for (uint64_t i = 0; i < n_kv; i++) read_key_and_value(&c, metadata, path);

    for (uint64_t i = 0; i < n_tensors; i++) {
        const uint64_t name_len = read_u64(&c, path);
        need(&c, name_len, path);
        const char *name = (const char *)(c.data + c.pos);
        skip_bytes(&c, name_len, path);
        if (names) name_set_add(names, name, (size_t)name_len, path);
        const uint32_t n_dims = read_u32(&c, path);
        if (n_dims > 4) fail(path, "tensor has too many dimensions");
        uint64_t dims[4] = {0};
        for (uint32_t dim = 0; dim < n_dims; dim++) dims[dim] = read_u64(&c, path);
        const uint32_t type = read_u32(&c, path);
        const uint64_t offset = read_u64(&c, path);
        if (type >= sizeof(current.type_count) / sizeof(current.type_count[0])) {
            fail(path, "tensor type is outside inventory range");
        }
        current.type_count[type]++;
        if (list_names) {
            printf("tensor file=%s name=%.*s type=%u name_type=%s dims=",
                   path, (int)name_len, name, type, type_name(type));
            for (uint32_t dim = 0; dim < n_dims; dim++) {
                printf("%s%" PRIu64, dim == 0 ? "" : "x", dims[dim]);
            }
            printf(" offset=%" PRIu64 "\n", offset);
        }
    }

    printf("file=%s tensors=%" PRIu64 " kv=%" PRIu64 " directory_bytes=%zu\n",
           path, current.tensors, current.kv, c.pos);
    for (uint32_t type = 0; type < sizeof(current.type_count) / sizeof(current.type_count[0]); type++) {
        if (current.type_count[type] != 0) {
            printf("type=%u name=%s tensors=%" PRIu64 "\n",
                   type, type_name(type), current.type_count[type]);
            out->type_count[type] += current.type_count[type];
        }
    }
    out->tensors += current.tensors;
    out->kv += current.kv;
    if (calculate_sha256) {
        uint8_t digest[32];
        char hex[65];
        sha256_file(fd, size, digest, path);
        sha256_hex(digest, hex);
        printf("sha256 file=%s value=%s\n", path, hex);
    }
    munmap((void *)map, size);
    close(fd);
}

int main(int argc, char **argv) {
    bool list_names = false;
    bool multipart = false;
    bool calculate_sha256 = false;
    int first_path = 1;
    while (first_path < argc && argv[first_path][0] == '-') {
        if (strcmp(argv[first_path], "--names") == 0) {
            list_names = true;
        } else if (strcmp(argv[first_path], "--metadata") == 0) {
            dump_metadata = true;
        } else if (strcmp(argv[first_path], "--multipart") == 0) {
            multipart = true;
        } else if (strcmp(argv[first_path], "--sha256") == 0) {
            calculate_sha256 = true;
        } else {
            fprintf(stderr, "usage: %s [--multipart] [--metadata] [--names] [--sha256] SHARD.gguf [SHARD.gguf ...]\n", argv[0]);
            return EXIT_FAILURE;
        }
        first_path++;
    }
    if (argc <= first_path) {
        fprintf(stderr, "usage: %s [--names] SHARD.gguf [SHARD.gguf ...]\n", argv[0]);
        return EXIT_FAILURE;
    }

    if (multipart && argc - first_path < 2) {
        fprintf(stderr, "qwen4exp-gguf-inventory: --multipart needs at least two shards\n");
        return EXIT_FAILURE;
    }

    inventory total = {0};
    name_set names = {0};
    shard_metadata *metadata = calloc((size_t)(argc - first_path), sizeof(*metadata));
    if (!metadata) {
        fprintf(stderr, "qwen4exp-gguf-inventory: out of memory for shard metadata\n");
        return EXIT_FAILURE;
    }
    for (int i = first_path; i < argc; i++) {
        inspect(argv[i], &total, list_names, calculate_sha256,
                &metadata[i - first_path], multipart ? &names : NULL);
    }
    if (multipart) {
        const size_t shard_count = (size_t)(argc - first_path);
        const char *architecture = NULL;
        uint64_t expected_tensors = 0;
        bool *seen = calloc(shard_count, sizeof(*seen));
        if (!seen) {
            fprintf(stderr, "qwen4exp-gguf-inventory: out of memory for split IDs\n");
            name_set_free(&names);
            free(metadata);
            return EXIT_FAILURE;
        }
        for (size_t i = 0; i < shard_count; i++) {
            const shard_metadata *m = &metadata[i];
            if (!m->has_split_no || !m->has_split_count ||
                !m->has_split_tensors_count) {
                fprintf(stderr,
                        "qwen4exp-gguf-inventory: %s: missing split metadata\n",
                        argv[first_path + (int)i]);
                name_set_free(&names);
                free(metadata);
                free(seen);
                return EXIT_FAILURE;
            }
            if (m->split_count != shard_count || m->split_no >= shard_count ||
                seen[m->split_no]) {
                fprintf(stderr,
                        "qwen4exp-gguf-inventory: %s: split identity is no=%" PRIu64
                        " count=%" PRIu64 ", expected unique no in [0,%zu) count=%zu\n",
                        argv[first_path + (int)i], m->split_no, m->split_count,
                        shard_count, shard_count);
                name_set_free(&names);
                free(metadata);
                free(seen);
                return EXIT_FAILURE;
            }
            seen[m->split_no] = true;
            if (expected_tensors == 0) expected_tensors = m->split_tensors_count;
            if (m->split_tensors_count != expected_tensors) {
                fprintf(stderr,
                        "qwen4exp-gguf-inventory: %s: split.tensors.count=%" PRIu64
                        ", expected=%" PRIu64 "\n",
                        argv[first_path + (int)i], m->split_tensors_count,
                        expected_tensors);
                name_set_free(&names);
                free(metadata);
                free(seen);
                return EXIT_FAILURE;
            }
            if (m->has_architecture) {
                if (!architecture) architecture = m->architecture;
                if (strcmp(m->architecture, architecture) != 0) {
                    fprintf(stderr,
                            "qwen4exp-gguf-inventory: architecture differs between shards\n");
                    name_set_free(&names);
                    free(metadata);
                    free(seen);
                    return EXIT_FAILURE;
                }
            }
        }
        for (size_t i = 0; i < shard_count; i++) {
            if (!seen[i]) {
                fprintf(stderr,
                        "qwen4exp-gguf-inventory: missing split shard no=%zu\n", i);
                name_set_free(&names);
                free(metadata);
                free(seen);
                return EXIT_FAILURE;
            }
        }
        if (total.tensors != expected_tensors) {
            fprintf(stderr,
                    "qwen4exp-gguf-inventory: aggregate tensors=%" PRIu64
                    ", split.tensors.count=%" PRIu64 "\n",
                    total.tensors, expected_tensors);
            name_set_free(&names);
            free(metadata);
            free(seen);
            return EXIT_FAILURE;
        }
        printf("multipart=valid shards=%zu tensors=%" PRIu64 " architecture=%s\n",
               shard_count, expected_tensors, architecture ? architecture : "(not repeated)");
        free(seen);
    }
    printf("total tensors=%" PRIu64 " kv=%" PRIu64 "\n", total.tensors, total.kv);
    for (uint32_t type = 0; type < sizeof(total.type_count) / sizeof(total.type_count[0]); type++) {
        if (total.type_count[type] != 0) {
            printf("total_type=%u name=%s tensors=%" PRIu64 "\n",
                   type, type_name(type), total.type_count[type]);
        }
    }
    name_set_free(&names);
    free(metadata);
    return EXIT_SUCCESS;
}
