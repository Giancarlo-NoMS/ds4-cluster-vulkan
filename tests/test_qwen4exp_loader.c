/*
 * Loader-only multipart GGUF regression tests.
 *
 * The fixtures are deliberately tiny: model_open() is exercised directly
 * through its DS4_TEST_HOOKS boundary, so these tests never initialize a GPU
 * or bind a real Qwen model.  Every malformed case runs in a child because
 * the production loader fails closed through ds4_die().
 */

#include "ds4.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

enum {
    GGUF_F32 = 0,
    GGUF_UINT32 = 4,
    GGUF_UINT64 = 10,
    GGUF_STRING = 8,
};

typedef struct {
    const char *name;
    uint64_t offset;
} tensor_spec;

typedef struct {
    uint64_t split_no;
    uint64_t split_count;
    uint64_t tensor_total;
    const char *architecture;
    uint32_t tensor_count;
    tensor_spec tensors[2];
    unsigned char payload_seed;
    bool truncate_payload;
} shard_spec;

static void die(const char *what) {
    fprintf(stderr, "qwen4exp-loader-test: %s: %s\n", what, strerror(errno));
    exit(EXIT_FAILURE);
}

static void write_bytes(FILE *fp, const void *data, size_t bytes) {
    if (bytes != 0 && fwrite(data, 1, bytes, fp) != bytes) die("write");
}

static void write_u32(FILE *fp, uint32_t value) {
    unsigned char bytes[4] = {
        (unsigned char)value,
        (unsigned char)(value >> 8),
        (unsigned char)(value >> 16),
        (unsigned char)(value >> 24),
    };
    write_bytes(fp, bytes, sizeof(bytes));
}

static void write_u64(FILE *fp, uint64_t value) {
    unsigned char bytes[8];
    for (unsigned i = 0; i < sizeof(bytes); i++) {
        bytes[i] = (unsigned char)(value >> (8u * i));
    }
    write_bytes(fp, bytes, sizeof(bytes));
}

static void write_string(FILE *fp, const char *value) {
    const size_t len = strlen(value);
    write_u64(fp, len);
    write_bytes(fp, value, len);
}

static long tell(FILE *fp) {
    const long pos = ftell(fp);
    if (pos < 0) die("ftell");
    return pos;
}

static void pad_to(FILE *fp, uint64_t alignment) {
    const uint64_t pos = (uint64_t)tell(fp);
    const uint64_t padded = (pos + alignment - 1u) / alignment * alignment;
    unsigned char zeroes[32] = {0};
    uint64_t remaining = padded - pos;
    while (remaining != 0) {
        const size_t chunk = remaining < sizeof(zeroes) ?
                             (size_t)remaining : sizeof(zeroes);
        write_bytes(fp, zeroes, chunk);
        remaining -= chunk;
    }
}

static void write_kv_u32(FILE *fp, const char *key, uint32_t value) {
    write_string(fp, key);
    write_u32(fp, GGUF_UINT32);
    write_u32(fp, value);
}

static void write_kv_u64(FILE *fp, const char *key, uint64_t value) {
    write_string(fp, key);
    write_u32(fp, GGUF_UINT64);
    write_u64(fp, value);
}

static void write_kv_string(FILE *fp, const char *key, const char *value) {
    write_string(fp, key);
    write_u32(fp, GGUF_STRING);
    write_string(fp, value);
}

static void write_shard(const char *path, const shard_spec *spec) {
    FILE *fp = fopen(path, "wb");
    if (!fp) die(path);

    const uint32_t n_kv = spec->architecture ? 5u : 4u;
    write_u32(fp, UINT32_C(0x46554747));
    write_u32(fp, 3);
    write_u64(fp, spec->tensor_count);
    write_u64(fp, n_kv);
    if (spec->architecture) {
        write_kv_string(fp, "general.architecture", spec->architecture);
    }
    write_kv_u32(fp, "general.alignment", 32);
    write_kv_u32(fp, "split.no", (uint32_t)spec->split_no);
    write_kv_u32(fp, "split.count", (uint32_t)spec->split_count);
    write_kv_u64(fp, "split.tensors.count", spec->tensor_total);

    for (uint32_t i = 0; i < spec->tensor_count; i++) {
        write_string(fp, spec->tensors[i].name);
        write_u32(fp, 1);
        write_u64(fp, 32);
        write_u32(fp, GGUF_F32);
        write_u64(fp, spec->tensors[i].offset);
    }
    pad_to(fp, 32);

    if (!spec->truncate_payload) {
        for (uint32_t i = 0; i < spec->tensor_count; i++) {
            unsigned char payload[128];
            for (size_t j = 0; j < sizeof(payload); j++) {
                payload[j] = (unsigned char)(spec->payload_seed + i + j);
            }
            write_bytes(fp, payload, sizeof(payload));
        }
    }
    if (fclose(fp) != 0) die("close");
}

static void make_path(char *out, size_t cap, const char *dir, unsigned no,
                      unsigned count) {
    const int n = snprintf(out, cap, "%s/model-%05u-of-%05u.gguf",
                           dir, no, count);
    if (n < 0 || (size_t)n >= cap) {
        fprintf(stderr, "qwen4exp-loader-test: fixture path is too long\n");
        exit(EXIT_FAILURE);
    }
}

static void remove_fixture(const char *first, const char *second,
                           const char *dir) {
    (void)unlink(first);
    (void)unlink(second);
    if (rmdir(dir) != 0) die("rmdir");
}

static char *new_fixture_dir(void) {
    char *dir = strdup("/tmp/ds4-qwen-loader-XXXXXX");
    if (!dir || !mkdtemp(dir)) die("mkdtemp");
    return dir;
}

static void write_valid_pair(const char *dir, unsigned char seed,
                             const char *architecture,
                             uint64_t second_split_count,
                             const char *second_name,
                             bool duplicate_first_pair,
                             bool truncate_second) {
    char first[512], second[512];
    make_path(first, sizeof(first), dir, 1, 2);
    make_path(second, sizeof(second), dir, 2, 2);

    shard_spec a = {
        .split_no = 0,
        .split_count = 2,
        .tensor_total = duplicate_first_pair ? 2 : 2,
        .architecture = architecture,
        .tensor_count = duplicate_first_pair ? 2 : 1,
        .payload_seed = seed,
    };
    a.tensors[0] = (tensor_spec){"blk.0.weight", 0};
    a.tensors[1] = (tensor_spec){"blk.1.weight", duplicate_first_pair ? 0 : 128};

    shard_spec b = {
        .split_no = 1,
        .split_count = second_split_count,
        .tensor_total = 2,
        .architecture = NULL,
        .tensor_count = 1,
        .tensors = {{second_name, 0}},
        .payload_seed = (unsigned char)(seed + 17u),
        .truncate_payload = truncate_second,
    };
    write_shard(first, &a);
    write_shard(second, &b);
}

static void expect_loader_failure(const char *path, const char *label) {
    const pid_t pid = fork();
    if (pid < 0) die("fork");
    if (pid == 0) {
        const int null_fd = open("/dev/null", O_WRONLY);
        if (null_fd >= 0) {
            (void)dup2(null_fd, STDERR_FILENO);
            close(null_fd);
        }
        (void)ds4_test_open_model_headers(path, NULL, NULL, NULL);
        _exit(0);
    }

    int status = 0;
    if (waitpid(pid, &status, 0) < 0) die("waitpid");
    if (!WIFEXITED(status) || WEXITSTATUS(status) == 0) {
        fprintf(stderr, "qwen4exp-loader-test: expected rejection: %s\n", label);
        exit(EXIT_FAILURE);
    }
}

static void test_valid_identity(void) {
    char *dir = new_fixture_dir();
    char first[512], second[512];
    make_path(first, sizeof(first), dir, 1, 2);
    make_path(second, sizeof(second), dir, 2, 2);
    write_valid_pair(dir, 0x11, "qwen4exp", 2, "blk.2.weight", false, false);

    uint32_t parts = 0;
    uint64_t tensors = 0;
    uint64_t identity_a = 0;
    if (ds4_test_open_model_headers(first, &parts, &tensors, &identity_a) != 0 ||
        parts != 2 || tensors != 2 || identity_a == 0) {
        fprintf(stderr, "qwen4exp-loader-test: valid multipart fixture rejected\n");
        exit(EXIT_FAILURE);
    }

    /* Structural identity intentionally ignores tensor payload bytes. */
    write_valid_pair(dir, 0x77, "qwen4exp", 2, "blk.2.weight", false, false);
    uint64_t identity_b = 0;
    if (ds4_test_open_model_headers(first, NULL, NULL, &identity_b) != 0 ||
        identity_a != identity_b) {
        fprintf(stderr, "qwen4exp-loader-test: payload changed structural identity\n");
        exit(EXIT_FAILURE);
    }

    write_valid_pair(dir, 0x77, "qwen4exp-alt", 2, "blk.2.weight", false, false);
    uint64_t identity_c = 0;
    if (ds4_test_open_model_headers(first, NULL, NULL, &identity_c) != 0 ||
        identity_b == identity_c) {
        fprintf(stderr, "qwen4exp-loader-test: header change kept structural identity\n");
        exit(EXIT_FAILURE);
    }
    remove_fixture(first, second, dir);
    free(dir);
}

static void test_rejections(void) {
    char *dir = new_fixture_dir();
    char first[512], second[512];
    make_path(first, sizeof(first), dir, 1, 2);
    make_path(second, sizeof(second), dir, 2, 2);

    write_valid_pair(dir, 0x01, "qwen4exp", 2, "blk.2.weight", false, false);
    if (unlink(second) != 0) die("unlink missing-shard fixture");
    expect_loader_failure(first, "missing shard");

    write_valid_pair(dir, 0x02, "qwen4exp", 3, "blk.2.weight", false, false);
    expect_loader_failure(first, "split.count mismatch");

    write_valid_pair(dir, 0x03, "qwen4exp", 2, "blk.0.weight", false, false);
    expect_loader_failure(first, "duplicate tensor name");

    write_valid_pair(dir, 0x04, "qwen4exp", 2, "blk.2.weight", true, false);
    expect_loader_failure(first, "overlapping tensors");

    write_valid_pair(dir, 0x05, "qwen4exp", 2, "blk.2.weight", false, true);
    expect_loader_failure(first, "tensor outside shard");

    remove_fixture(first, second, dir);
    free(dir);
}

int main(void) {
    test_valid_identity();
    test_rejections();
    puts("qwen4exp loader: ok");
    return EXIT_SUCCESS;
}
