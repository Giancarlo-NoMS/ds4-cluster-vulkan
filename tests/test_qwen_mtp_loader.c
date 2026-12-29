/*
 * Qwen MTP predictor loader tests (plan_mtp.md §2, phase 1).
 *
 * Builds synthetic sparse support GGUFs with the exact 34-tensor directory
 * and the §2.1 metadata contract, then drives ds4_test_qwen_mtp_probe().
 * Malformed variants must fail closed; because the production binder exits
 * through ds4_die(), rejection cases run in a forked child.
 *
 * The fixture payload is a sparse hole: only the GGUF header/directory and
 * the handful of F32 readback pages are real blocks, so each 4.14 GB fixture
 * costs almost no disk.  Optionally, DS4_QWEN_MTP_FILE / DS4_QWEN_MTP_TARGET
 * validate the real supplied artifact.
 */

#include "ds4.h"
#include "ds4_qwen4exp.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

enum {
    GGUF_VALUE_UINT32 = 4,
    GGUF_VALUE_INT32  = 5,
    GGUF_VALUE_FLOAT32 = 6,
    GGUF_VALUE_BOOL   = 7,
    GGUF_VALUE_STRING = 8,
    GGUF_VALUE_ARRAY  = 9,
    GGUF_VALUE_UINT64 = 10,
};

enum {
    T_F32  = 0,
    T_Q8_0 = 8,
    T_BF16 = 30,
};

/* Deliberate corruptions.  Each maps to one rejection the plan requires. */
enum {
    V_ARCH_WRONG     = 1u << 0,  /* general.architecture != qwen4exp */
    V_MISSING_NEXTN  = 1u << 1,  /* no nextn_predict_layers metadata */
    V_BLOCKCOUNT_48  = 1u << 2,  /* wrong base dimension (target count) */
    V_COMPRESS_TAIL  = 1u << 3,  /* compress_ratios[48] != 0 */
    V_SECTIONS_WRONG = 1u << 4,  /* rope.dimension_sections mutated */
    V_MISSING_TENSOR = 1u << 5,  /* drop nextn.eh_proj */
    V_WRONG_DIM      = 1u << 6,  /* embedding_length / token_embd dim0 */
    V_WRONG_TYPE     = 1u << 7,  /* attn_k declared F32 */
    V_DUP_NAME       = 1u << 8,  /* two tensors with the same name */
    V_WRONG_BLOCK_ID = 1u << 9,  /* blk.47 instead of blk.48 */
    V_MISALIGNED     = 1u << 10, /* rel_offset not 32-byte aligned */
    V_NAN_F32        = 1u << 11, /* non-finite norm value */
    V_TOKEN_MISMATCH = 1u << 12, /* tokenizer entry differs */
    V_NEXTN_WRONG    = 1u << 13, /* nextn_predict_layers != 1 */
};

#define MTP_TENSOR_COUNT 34u
#define MTP_PAYLOAD_BYTES UINT64_C(4126482432)

typedef struct {
    const char *name;
    uint8_t     ndim;
    uint8_t     type;
    uint64_t    ne[3];
} mtp_tensor_spec;

/* §2.2 directory, GGUF ne[0]-first. */
static const mtp_tensor_spec g_tensors[MTP_TENSOR_COUNT] = {
    {"token_embd.weight",                       2, T_Q8_0, {2560, 248320, 0}},
    {"output.weight",                           2, T_Q8_0, {2560, 248320, 0}},
    {"blk.48.attn_k.weight",                    2, T_Q8_0, {2560, 512, 0}},
    {"blk.48.attn_k_norm.weight",               1, T_F32,  {256, 0, 0}},
    {"blk.48.attn_output.weight",               2, T_Q8_0, {6144, 2560, 0}},
    {"blk.48.attn_q.weight",                    2, T_Q8_0, {2560, 12288, 0}},
    {"blk.48.attn_q_norm.weight",               1, T_F32,  {256, 0, 0}},
    {"blk.48.attn_v.weight",                    2, T_Q8_0, {2560, 512, 0}},
    {"blk.48.ffn_down_exps.weight",             3, T_Q8_0, {640, 2560, 512}},
    {"blk.48.ffn_down_shexp.weight",            2, T_Q8_0, {640, 2560, 0}},
    {"blk.48.ffn_gate_exps.weight",             3, T_Q8_0, {2560, 640, 512}},
    {"blk.48.ffn_gate_inp.weight",              2, T_F32,  {2560, 512, 0}},
    {"blk.48.ffn_gate_inp_shexp.weight",        1, T_F32,  {2560, 0, 0}},
    {"blk.48.ffn_gate_shexp.weight",            2, T_Q8_0, {2560, 640, 0}},
    {"blk.48.ffn_up_exps.weight",               3, T_Q8_0, {2560, 640, 512}},
    {"blk.48.ffn_up_shexp.weight",              2, T_Q8_0, {2560, 640, 0}},
    {"blk.48.hc_attn_down.weight",              2, T_Q8_0, {10240, 320, 0}},
    {"blk.48.hc_attn_inject.weight",            2, T_Q8_0, {10240, 4, 0}},
    {"blk.48.hc_attn_norm.weight",              1, T_F32,  {10240, 0, 0}},
    {"blk.48.hc_attn_up.weight",                2, T_Q8_0, {320, 10240, 0}},
    {"blk.48.hc_ffn_down.weight",               2, T_Q8_0, {10240, 320, 0}},
    {"blk.48.hc_ffn_inject.weight",             2, T_Q8_0, {10240, 4, 0}},
    {"blk.48.hc_ffn_norm.weight",               1, T_F32,  {10240, 0, 0}},
    {"blk.48.hc_ffn_up.weight",                 2, T_Q8_0, {320, 10240, 0}},
    {"blk.48.indexer.k_norm.weight",            1, T_F32,  {128, 0, 0}},
    {"blk.48.indexer.k_proj.weight",            2, T_BF16, {2560, 128, 0}},
    {"blk.48.indexer.q_norm.weight",            1, T_F32,  {128, 0, 0}},
    {"blk.48.indexer.q_proj.weight",            2, T_BF16, {2560, 512, 0}},
    {"blk.48.nextn.eh_proj.weight",             2, T_Q8_0, {5120, 2560, 0}},
    {"blk.48.nextn.enorm.weight",               1, T_F32,  {2560, 0, 0}},
    {"blk.48.nextn.hc_head_down.weight",        2, T_Q8_0, {10240, 320, 0}},
    {"blk.48.nextn.hc_head_norm.weight",        1, T_F32,  {10240, 0, 0}},
    {"blk.48.nextn.hc_head_up.weight",          2, T_Q8_0, {320, 10240, 0}},
    {"blk.48.nextn.hnorm.weight",               1, T_F32,  {10240, 0, 0}},
};

static const char *g_fixture_dir;
static char g_fixture_path[512];
static char g_mismatch_path[512];
static char g_target_path[512];

static void die(const char *what) {
    fprintf(stderr, "qwen-mtp-loader-test: %s: %s\n", what, strerror(errno));
    exit(EXIT_FAILURE);
}

static void write_bytes(FILE *fp, const void *data, size_t n) {
    if (n != 0 && fwrite(data, 1, n, fp) != n) die("fwrite");
}

static void write_u32(FILE *fp, uint32_t v) {
    unsigned char b[4] = {(unsigned char)v, (unsigned char)(v >> 8),
                          (unsigned char)(v >> 16), (unsigned char)(v >> 24)};
    write_bytes(fp, b, sizeof(b));
}

static void write_u64(FILE *fp, uint64_t v) {
    unsigned char b[8];
    for (unsigned i = 0; i < 8; i++) b[i] = (unsigned char)(v >> (8u * i));
    write_bytes(fp, b, sizeof(b));
}

static void write_f32(FILE *fp, float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    write_u32(fp, bits);
}

static void write_string(FILE *fp, const char *s) {
    const size_t n = strlen(s);
    write_u64(fp, n);
    write_bytes(fp, s, n);
}

static void write_kv_u32(FILE *fp, const char *key, uint32_t v) {
    write_string(fp, key);
    write_u32(fp, GGUF_VALUE_UINT32);
    write_u32(fp, v);
}

static void write_kv_f32(FILE *fp, const char *key, float v) {
    write_string(fp, key);
    write_u32(fp, GGUF_VALUE_FLOAT32);
    write_f32(fp, v);
}

static void write_kv_bool(FILE *fp, const char *key, bool v) {
    write_string(fp, key);
    write_u32(fp, GGUF_VALUE_BOOL);
    unsigned char b = v ? 1u : 0u;
    write_bytes(fp, &b, 1);
}

static void write_kv_string(FILE *fp, const char *key, const char *v) {
    write_string(fp, key);
    write_u32(fp, GGUF_VALUE_STRING);
    write_string(fp, v);
}

static void write_kv_i32_array(FILE *fp, const char *key,
                               const int32_t *values, uint32_t n) {
    write_string(fp, key);
    write_u32(fp, GGUF_VALUE_ARRAY);
    write_u32(fp, GGUF_VALUE_INT32);
    write_u64(fp, n);
    for (uint32_t i = 0; i < n; i++) write_u32(fp, (uint32_t)values[i]);
}

static void write_kv_string_array(FILE *fp, const char *key,
                                  const char *const *values, uint32_t n) {
    write_string(fp, key);
    write_u32(fp, GGUF_VALUE_ARRAY);
    write_u32(fp, GGUF_VALUE_STRING);
    write_u64(fp, n);
    for (uint32_t i = 0; i < n; i++) write_string(fp, values[i]);
}

static void pad_to(FILE *fp, uint64_t alignment) {
    const long pos = ftell(fp);
    if (pos < 0) die("ftell");
    const uint64_t padded =
        ((uint64_t)pos + alignment - 1u) / alignment * alignment;
    unsigned char zeros[32] = {0};
    uint64_t remaining = padded - (uint64_t)pos;
    while (remaining != 0) {
        const size_t chunk = remaining < sizeof(zeros) ?
                             (size_t)remaining : sizeof(zeros);
        write_bytes(fp, zeros, chunk);
        remaining -= chunk;
    }
}

static uint64_t tensor_payload_bytes(const mtp_tensor_spec *t) {
    uint64_t elements = 1;
    for (uint32_t d = 0; d < t->ndim; d++) elements *= t->ne[d];
    switch (t->type) {
    case T_F32:  return elements * 4u;
    case T_BF16: return elements * 2u;
    case T_Q8_0: return (elements / 32u) * 34u;
    default:     return 0;
    }
}

/* Tiny tokenizer tables shared by the synthetic target and the positive
 * support fixture.  Lengths stay tiny so tokenizer mismatch cases can use a
 * different string of identical length. */
static const char *const g_tokens[] = {"a", "b", "x"};
static const char *const g_tokens_other[] = {"a", "c", "x"};
static const char *const g_merges[] = {"a b"};
static const int32_t g_token_types[] = {1, 1, 1};

static void write_tokenizer(FILE *fp, bool other) {
    write_kv_string(fp, "tokenizer.ggml.model", "gpt2");
    write_kv_string(fp, "tokenizer.ggml.pre", "qwen35");
    write_kv_string_array(fp, "tokenizer.ggml.tokens",
                          other ? g_tokens_other : g_tokens, 3);
    write_kv_string_array(fp, "tokenizer.ggml.merges", g_merges, 1);
    write_string(fp, "tokenizer.ggml.token_type");
    write_u32(fp, GGUF_VALUE_ARRAY);
    write_u32(fp, GGUF_VALUE_INT32);
    write_u64(fp, 3);
    for (uint32_t i = 0; i < 3; i++) write_u32(fp, (uint32_t)g_token_types[i]);
    write_kv_u32(fp, "tokenizer.ggml.eos_token_id", 2);
    write_kv_u32(fp, "tokenizer.ggml.padding_token_id", 0);
    write_kv_u32(fp, "tokenizer.ggml.bos_token_id", 0);
    write_kv_bool(fp, "tokenizer.ggml.add_bos_token", false);
}

/* Sparse single-file support GGUF. */
static void make_support_fixture(const char *path, uint32_t variant) {
    FILE *fp = fopen(path, "w+b");
    if (!fp) die(path);

    const uint32_t n_tensors =
        MTP_TENSOR_COUNT - ((variant & V_MISSING_TENSOR) ? 1u : 0u);
    /* 38 fixed metadata keys + the conditional nextn key. */
    const uint64_t n_kv = (variant & V_MISSING_NEXTN) ? 38u : 39u;

    write_u32(fp, UINT32_C(0x46554747));
    write_u32(fp, 3);
    write_u64(fp, n_tensors);
    write_u64(fp, n_kv);

    write_kv_string(fp, "general.architecture",
                    (variant & V_ARCH_WRONG) ? "qwen3" : "qwen4exp");
    write_kv_u32(fp, "general.alignment", 32);
    write_kv_u32(fp, "qwen4exp.block_count",
                 (variant & V_BLOCKCOUNT_48) ? 48u : 49u);
    if (!(variant & V_MISSING_NEXTN)) {
        write_kv_u32(fp, "qwen4exp.nextn_predict_layers",
                     (variant & V_NEXTN_WRONG) ? 2u : 1u);
    }
    write_kv_u32(fp, "qwen4exp.context_length", 262144);
    write_kv_u32(fp, "qwen4exp.embedding_length",
                 (variant & V_WRONG_DIM) ? 2304u : 2560u);
    write_kv_u32(fp, "qwen4exp.attention.head_count", 24);
    write_kv_u32(fp, "qwen4exp.attention.head_count_kv", 2);
    write_kv_u32(fp, "qwen4exp.attention.key_length", 256);
    write_kv_u32(fp, "qwen4exp.attention.value_length", 256);
    write_kv_u32(fp, "qwen4exp.rope.dimension_count", 64);
    write_kv_f32(fp, "qwen4exp.rope.freq_base", 10000000.0f);
    write_kv_f32(fp, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    write_kv_u32(fp, "qwen4exp.expert_count", 512);
    write_kv_u32(fp, "qwen4exp.expert_used_count", 10);
    write_kv_u32(fp, "qwen4exp.expert_feed_forward_length", 640);
    write_kv_u32(fp, "qwen4exp.expert_shared_feed_forward_length", 640);
    write_kv_u32(fp, "qwen4exp.hyper_connection.count", 4);
    write_kv_u32(fp, "qwen4exp.hyper_connection.low_rank", 320);
    write_kv_u32(fp, "qwen4exp.ssm.conv_kernel", 4);
    write_kv_u32(fp, "qwen4exp.ssm.state_size", 128);
    write_kv_u32(fp, "qwen4exp.ssm.group_count", 16);
    write_kv_u32(fp, "qwen4exp.ssm.time_step_rank", 48);
    write_kv_u32(fp, "qwen4exp.ssm.inner_size", 6144);
    write_kv_u32(fp, "qwen4exp.full_attention_interval", 4);
    write_kv_u32(fp, "qwen4exp.attention.indexer.head_count", 4);
    write_kv_u32(fp, "qwen4exp.attention.indexer.key_length", 128);
    write_kv_u32(fp, "qwen4exp.attention.indexer.top_k", 2048);

    const int32_t sections[4] = {
        (variant & V_SECTIONS_WRONG) ? 12 : 11, 11, 10, 0,
    };
    write_kv_i32_array(fp, "qwen4exp.rope.dimension_sections", sections, 4);

    int32_t ratios[49];
    for (uint32_t i = 0; i < 48; i++) ratios[i] = (int32_t)(i % 4u) == 3 ? 4 : 0;
    ratios[48] = (variant & V_COMPRESS_TAIL) ? 4 : 0;
    write_kv_i32_array(fp, "qwen4exp.attention.compress_ratios", ratios, 49);

    write_tokenizer(fp, (variant & V_TOKEN_MISMATCH) != 0);

    /* Tensor directory with cumulative 32-byte-aligned offsets. */
    uint64_t offset = 0;
    uint64_t nan_abs = 0;
    uint64_t nan_size = 0;
    for (uint32_t i = 0; i < MTP_TENSOR_COUNT; i++) {
        const mtp_tensor_spec *t = &g_tensors[i];
        if ((variant & V_MISSING_TENSOR) &&
            strcmp(t->name, "blk.48.nextn.hnorm.weight") == 0) {
            continue;
        }
        const char *name = t->name;
        uint8_t type = t->type;
        uint64_t ne0 = t->ne[0];
        if ((variant & V_WRONG_TYPE) &&
            strcmp(name, "blk.48.attn_k.weight") == 0) {
            type = T_F32;
        }
        if ((variant & V_WRONG_DIM) &&
            strcmp(name, "token_embd.weight") == 0) {
            ne0 = 2304;
        }
        if ((variant & V_DUP_NAME) &&
            strcmp(name, "blk.48.nextn.hc_head_up.weight") == 0) {
            name = "blk.48.nextn.hc_head_down.weight";
        }
        if ((variant & V_WRONG_BLOCK_ID) &&
            strcmp(name, "blk.48.attn_v.weight") == 0) {
            name = "blk.47.attn_v.weight";
        }

        mtp_tensor_spec effective = *t;
        effective.type = type;
        effective.ne[0] = ne0;
        uint64_t bytes = tensor_payload_bytes(&effective);
        offset = (offset + 31u) / 32u * 32u;
        if ((variant & V_MISALIGNED) &&
            strcmp(t->name, "blk.48.attn_k.weight") == 0) {
            offset += 16u;
        }
        if ((variant & V_NAN_F32) &&
            strcmp(t->name, "blk.48.indexer.k_norm.weight") == 0) {
            nan_abs = offset;
            nan_size = bytes;
        }

        write_string(fp, name);
        write_u32(fp, t->ndim);
        for (uint32_t d = 0; d < t->ndim; d++) {
            write_u64(fp, d == 0 ? ne0 : t->ne[d]);
        }
        write_u32(fp, type);
        write_u64(fp, offset);
        offset += bytes;
    }

    pad_to(fp, 32);
    const long data_start = ftell(fp);
    if (data_start < 0) die("ftell");
    if (fflush(fp) != 0) die("fflush");
    if (ftruncate(fileno(fp), (off_t)((uint64_t)data_start + offset)) != 0) {
        die("ftruncate fixture");
    }

    if ((variant & V_NAN_F32) && nan_size >= sizeof(float)) {
        const float nan_value = NAN;
        if (pwrite(fileno(fp), &nan_value, sizeof(nan_value),
                   (off_t)((uint64_t)data_start + nan_abs)) !=
            (ssize_t)sizeof(nan_value)) {
            die("pwrite nan");
        }
    }

    if (fclose(fp) != 0) die("fclose fixture");
}

/* Minimal tokenizer-only target accepted by model_open(). */
static void make_target_fixture(const char *path) {
    FILE *fp = fopen(path, "w+b");
    if (!fp) die(path);

    write_u32(fp, UINT32_C(0x46554747));
    write_u32(fp, 3);
    write_u64(fp, 1);
    write_u64(fp, 9);
    write_tokenizer(fp, false);

    write_string(fp, "dummy.weight");
    write_u32(fp, 1);
    write_u64(fp, 32);
    write_u32(fp, T_F32);
    write_u64(fp, 0);
    pad_to(fp, 32);
    const long data_start = ftell(fp);
    if (data_start < 0) die("ftell");
    if (ftruncate(fileno(fp), data_start + 32 * 4) != 0) die("ftruncate target");
    if (fclose(fp) != 0) die("fclose target");
}

/* Returns the probe rc from a child; -1 means the child died (expected for
 * malformed files that fail through ds4_die). */
static int probe_in_child(const char *target, const char *support) {
    const pid_t pid = fork();
    if (pid < 0) die("fork");
    if (pid == 0) {
        /* Redirect both streams: the production binder fails through
         * ds4_die()/exit(), which would flush inherited stdio buffers into
         * the parent's pipe (duplicating the parent's earlier output).
         * DS4_QWEN_MTP_TEST_VERBOSE=1 keeps the child's stderr so the
         * rejection reason can be inspected. */
        if (!getenv("DS4_QWEN_MTP_TEST_VERBOSE")) {
            const int null_fd = open("/dev/null", O_WRONLY);
            if (null_fd >= 0) {
                (void)dup2(null_fd, STDOUT_FILENO);
                (void)dup2(null_fd, STDERR_FILENO);
                close(null_fd);
            }
        } else {
            /* Keep stderr, but never let an exiting child flush the parent's
             * buffered stdout a second time. */
            const int null_fd = open("/dev/null", O_WRONLY);
            if (null_fd >= 0) {
                (void)dup2(null_fd, STDOUT_FILENO);
                close(null_fd);
            }
        }
        int kind = -1;
        const int rc = ds4_test_qwen_mtp_probe(target, support, &kind,
                                               NULL, NULL, NULL, 0);
        _exit(rc == 0 ? 0 : (rc + 10));
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) die("waitpid");
    if (!WIFEXITED(status)) return -1;
    const int code = WEXITSTATUS(status);
    if (code == 0) return 0;
    if (code >= 10) return code - 10;
    return -1;
}

static void expect_rejected(uint32_t variant, const char *label) {
    const char *name = "reject.gguf";
    snprintf(g_fixture_path, sizeof(g_fixture_path), "%s/%s",
             g_fixture_dir, name);
    make_support_fixture(g_fixture_path, variant);
    const int rc = probe_in_child(NULL, g_fixture_path);
    if (rc == 0) {
        fprintf(stderr, "qwen-mtp-loader-test: %s was accepted\n", label);
        exit(EXIT_FAILURE);
    }
    unlink(g_fixture_path);
}

/* Structural candidates that must not even be detected as Qwen MTP. */
static void expect_not_detected(uint32_t variant, const char *label) {
    snprintf(g_fixture_path, sizeof(g_fixture_path), "%s/notdet.gguf",
             g_fixture_dir);
    make_support_fixture(g_fixture_path, variant);
    int kind = -1;
    const int rc = ds4_test_qwen_mtp_probe(NULL, g_fixture_path, &kind,
                                           NULL, NULL, NULL, 0);
    if (rc != 2) {
        fprintf(stderr,
                "qwen-mtp-loader-test: %s rc=%d (expected detection=none)\n",
                label, rc);
        exit(EXIT_FAILURE);
    }
    unlink(g_fixture_path);
}

static void test_positive_binder(void) {
    snprintf(g_fixture_path, sizeof(g_fixture_path), "%s/valid.gguf",
             g_fixture_dir);
    make_support_fixture(g_fixture_path, 0);
    int kind = -1;
    uint64_t tensors = 0, payload = 0;
    const int rc = ds4_test_qwen_mtp_probe(NULL, g_fixture_path, &kind,
                                           &tensors, &payload, NULL, 0);
    if (rc != 0) {
        fprintf(stderr, "qwen-mtp-loader-test: valid binder rejected (rc=%d kind=%d)\n",
                rc, kind);
        exit(EXIT_FAILURE);
    }
    if (tensors != MTP_TENSOR_COUNT || payload != MTP_PAYLOAD_BYTES) {
        fprintf(stderr,
                "qwen-mtp-loader-test: binder inventory tensors=%" PRIu64
                " payload=%" PRIu64 "\n",
                tensors, payload);
        exit(EXIT_FAILURE);
    }
    puts("qwen-mtp loader: sparse fixture binder ok (34 tensors, 3.84 GiB)");
}

static void test_tokenizer_identity(void) {
    snprintf(g_target_path, sizeof(g_target_path), "%s/target.gguf",
             g_fixture_dir);
    make_target_fixture(g_target_path);

    int kind = -1;
    const int ok = ds4_test_qwen_mtp_probe(g_target_path, g_fixture_path,
                                           &kind, NULL, NULL, NULL, 0);
    if (ok != 0) {
        fprintf(stderr, "qwen-mtp-loader-test: tokenizer identity failed rc=%d\n",
                ok);
        exit(EXIT_FAILURE);
    }

    char mismatch_path[512];
    snprintf(mismatch_path, sizeof(mismatch_path), "%s/mismatch.gguf",
             g_fixture_dir);
    snprintf(g_mismatch_path, sizeof(g_mismatch_path), "%s", mismatch_path);
    make_support_fixture(mismatch_path, V_TOKEN_MISMATCH);
    char err[256] = {0};
    const int mismatch = ds4_test_qwen_mtp_probe(g_target_path, mismatch_path,
                                                 &kind, NULL, NULL,
                                                 err, sizeof(err));
    if (mismatch != 3) {
        fprintf(stderr,
                "qwen-mtp-loader-test: tokenizer mismatch rc=%d (expected 3)\n",
                mismatch);
        exit(EXIT_FAILURE);
    }
    puts("qwen-mtp loader: tokenizer identity and mismatch detection ok");
}

static void test_real_artifact(void) {
    const char *mtp = getenv("DS4_QWEN_MTP_FILE");
    const char *target = getenv("DS4_QWEN_MTP_TARGET");
    if (!mtp || !mtp[0] || !target || !target[0]) {
        puts("qwen-mtp loader: real artifact test skipped "
             "(set DS4_QWEN_MTP_FILE and DS4_QWEN_MTP_TARGET)");
        return;
    }
    if (access(mtp, R_OK) != 0 || access(target, R_OK) != 0) {
        fprintf(stderr, "qwen-mtp-loader-test: artifact paths are not readable\n");
        exit(EXIT_FAILURE);
    }
    int kind = -1;
    uint64_t tensors = 0, payload = 0;
    char err[256] = {0};
    const int rc = ds4_test_qwen_mtp_probe(target, mtp, &kind, &tensors,
                                           &payload, err, sizeof(err));
    if (rc != 0 ||
        tensors != MTP_TENSOR_COUNT || payload != MTP_PAYLOAD_BYTES) {
        fprintf(stderr,
                "qwen-mtp-loader-test: real artifact rejected rc=%d kind=%d "
                "tensors=%" PRIu64 " payload=%" PRIu64 " err=%s\n",
                rc, kind, tensors, payload, err);
        exit(EXIT_FAILURE);
    }
    printf("qwen-mtp loader: real artifact ok (%" PRIu64 " tensors, %" PRIu64
           " payload bytes)\n", tensors, payload);

    /* Phase 2A: one fixed-input CPU predictor step over the real weights.
     * This is the golden for the later fixed-input GPU comparison. */
    enum { hc_dim = 2560 * 4, n_vocab = 248320 };
    float *R = (float *)malloc(hc_dim * sizeof(float));
    float *logits = (float *)malloc(n_vocab * sizeof(float));
    float *logits2 = (float *)malloc(n_vocab * sizeof(float));
    float *streams = (float *)malloc(hc_dim * sizeof(float));
    if (!R || !logits || !logits2 || !streams) die("oracle buffers");
    uint32_t lcg = 0x12345678u;
    for (int i = 0; i < hc_dim; i++) {
        lcg = lcg * 1664525u + 1013904223u;
        R[i] = (float)((lcg >> 16) & 0x3ffu) / 512.0f - 1.0f;
    }
    char oracle_err[256] = {0};
    const uint32_t token = 9707u;
    int rc_step = ds4_test_qwen_mtp_ref_step(
        target, mtp, R, token, 0u, 64u, logits, streams, oracle_err,
        sizeof(oracle_err));
    if (rc_step != 0) {
        fprintf(stderr,
                "qwen-mtp-loader-test: real predictor step rc=%d err=%s\n",
                rc_step, oracle_err);
        exit(EXIT_FAILURE);
    }
    for (int i = 0; i < n_vocab; i++) {
        if (!isfinite(logits[i])) {
            fprintf(stderr,
                    "qwen-mtp-loader-test: real predictor logits non-finite "
                    "at %d\n", i);
            exit(EXIT_FAILURE);
        }
    }
    for (int i = 0; i < hc_dim; i++) {
        if (!isfinite(streams[i])) {
            fprintf(stderr,
                    "qwen-mtp-loader-test: real predictor streams "
                    "non-finite at %d\n", i);
            exit(EXIT_FAILURE);
        }
    }
    const uint32_t best = ds4_qwen4exp_mtp_argmax(logits, n_vocab);
    if (best >= (uint32_t)n_vocab) {
        fprintf(stderr, "qwen-mtp-loader-test: predictor argmax out of range\n");
        exit(EXIT_FAILURE);
    }
    rc_step = ds4_test_qwen_mtp_ref_step(target, mtp, R, token, 0u, 64u,
                                         logits2, NULL, oracle_err,
                                         sizeof(oracle_err));
    if (rc_step != 0 ||
        memcmp(logits, logits2, (size_t)n_vocab * sizeof(float)) != 0) {
        fprintf(stderr,
                "qwen-mtp-loader-test: predictor step is not deterministic\n");
        exit(EXIT_FAILURE);
    }
    const char *dump = getenv("DS4_QWEN_MTP_REF_OUT");
    if (dump && dump[0]) {
        FILE *fp = fopen(dump, "wb");
        if (!fp) die("open DS4_QWEN_MTP_REF_OUT");
        const uint32_t header[4] = {0x4d545052u /* "MTPR" */, 1u, n_vocab,
                                    hc_dim};
        write_bytes(fp, header, sizeof(header));
        write_bytes(fp, logits, (size_t)n_vocab * sizeof(float));
        write_bytes(fp, streams, (size_t)hc_dim * sizeof(float));
        if (fclose(fp) != 0) die("close DS4_QWEN_MTP_REF_OUT");
        printf("qwen-mtp loader: predictor oracle dumped to %s\n", dump);
    }
    printf("qwen-mtp loader: real predictor step ok (argmax=%u)\n", best);
    free(R);
    free(logits);
    free(logits2);
    free(streams);
}

static void test_real_artifact_gpu(void) {
    const char *mtp = getenv("DS4_QWEN_MTP_FILE");
    const char *target = getenv("DS4_QWEN_MTP_TARGET");
    const char *gpu_env = getenv("DS4_QWEN_MTP_GPU");
    if (!gpu_env || !gpu_env[0] || strcmp(gpu_env, "0") == 0) {
        puts("qwen-mtp loader: GPU step test skipped "
             "(set DS4_QWEN_MTP_GPU=1)");
        return;
    }
    if (!mtp || !mtp[0] || !target || !target[0] ||
        access(mtp, R_OK) != 0 || access(target, R_OK) != 0) {
        fprintf(stderr, "qwen-mtp-loader-test: GPU test needs readable "
                        "DS4_QWEN_MTP_FILE and DS4_QWEN_MTP_TARGET\n");
        exit(EXIT_FAILURE);
    }
    enum { hc_dim = 2560 * 4, n_vocab = 248320 };
    float *R = (float *)malloc(hc_dim * sizeof(float));
    float *cpu_logits = (float *)malloc(n_vocab * sizeof(float));
    float *cpu_streams = (float *)malloc(hc_dim * sizeof(float));
    float *gpu_logits = (float *)malloc(n_vocab * sizeof(float));
    float *gpu_logits2 = (float *)malloc(n_vocab * sizeof(float));
    float *gpu_streams = (float *)malloc(hc_dim * sizeof(float));
    if (!R || !cpu_logits || !cpu_streams || !gpu_logits || !gpu_logits2 ||
        !gpu_streams) {
        die("GPU test buffers");
    }
    uint32_t lcg = 0x12345678u;
    for (int i = 0; i < hc_dim; i++) {
        lcg = lcg * 1664525u + 1013904223u;
        R[i] = (float)((lcg >> 16) & 0x3ffu) / 512.0f - 1.0f;
    }
    const uint32_t token = 9707u;
    char err[256] = {0};
    int rc = ds4_test_qwen_mtp_ref_step(target, mtp, R, token, 0u, 64u,
                                        cpu_logits, cpu_streams, err,
                                        sizeof(err));
    if (rc != 0) {
        fprintf(stderr, "qwen-mtp-loader-test: CPU oracle rc=%d err=%s\n",
                rc, err);
        exit(EXIT_FAILURE);
    }
    rc = ds4_test_qwen_mtp_gpu_step(mtp, R, token, 0u, 64u, gpu_logits,
                                    gpu_streams, err, sizeof(err));
    if (rc != 0) {
        fprintf(stderr, "qwen-mtp-loader-test: GPU step rc=%d err=%s\n",
                rc, err);
        exit(EXIT_FAILURE);
    }
    rc = ds4_test_qwen_mtp_gpu_step(mtp, R, token, 0u, 64u, gpu_logits2,
                                    NULL, err, sizeof(err));
    if (rc != 0) {
        fprintf(stderr, "qwen-mtp-loader-test: GPU rerun rc=%d err=%s\n",
                rc, err);
        exit(EXIT_FAILURE);
    }
    if (memcmp(gpu_logits, gpu_logits2, (size_t)n_vocab * sizeof(float)) !=
        0) {
        fprintf(stderr,
                "qwen-mtp-loader-test: GPU step is not deterministic\n");
        exit(EXIT_FAILURE);
    }
    double lmax = 0.0, lsq = 0.0;
    for (int i = 0; i < n_vocab; i++) {
        const double d = (double)gpu_logits[i] - (double)cpu_logits[i];
        const double a = fabs(d);
        if (a > lmax) lmax = a;
        lsq += d * d;
    }
    double smax = 0.0, ssq = 0.0;
    for (int i = 0; i < hc_dim; i++) {
        const double d = (double)gpu_streams[i] - (double)cpu_streams[i];
        const double a = fabs(d);
        if (a > smax) smax = a;
        ssq += d * d;
    }
    const uint32_t cpu_top = ds4_qwen4exp_mtp_argmax(cpu_logits, n_vocab);
    const uint32_t gpu_top = ds4_qwen4exp_mtp_argmax(gpu_logits, n_vocab);
    printf("qwen-mtp loader: GPU vs CPU logits max_abs=%.6g rms=%.6g "
           "top1=%u/%u\n", lmax, sqrt(lsq / (double)n_vocab), cpu_top,
           gpu_top);
    printf("qwen-mtp loader: GPU vs CPU streams max_abs=%.6g rms=%.6g\n",
           smax, sqrt(ssq / (double)hc_dim));
    if (cpu_top != gpu_top) {
        fprintf(stderr, "qwen-mtp-loader-test: GPU/CPU top-1 mismatch\n");
        exit(EXIT_FAILURE);
    }
    /* Declared fixed-input tolerance: the GPU F32 accumulation over the
     * 2560/10240-wide dots differs from the CPU oracle's double accumulation
     * by ~1e-3 worst case on the real weights (measured 5.5e-5 at position 0
     * and 1.02e-3 across an 8-step sequence).  0.01 leaves 10x headroom while
     * still catching a wrong selector/route/head. */
    if (!(lmax <= 0.01)) {
        fprintf(stderr,
                "qwen-mtp-loader-test: GPU logits exceed declared tolerance "
                "(max_abs=%g)\n", lmax);
        exit(EXIT_FAILURE);
    }
    printf("qwen-mtp loader: real predictor GPU step ok\n");
    free(R);
    free(cpu_logits);
    free(cpu_streams);
    free(gpu_logits);
    free(gpu_logits2);
    free(gpu_streams);
}

/* Multi-step teacher forcing: both predictors advance their own QSA caches
 * over the same (R_i, x_{i+1}) schedule, so this covers n_kv > 1, multi-block
 * selection and the per-position RoPE path that a single position-0 step
 * cannot reach. */
static void test_real_artifact_gpu_sequence(void) {
    const char *mtp = getenv("DS4_QWEN_MTP_FILE");
    const char *target = getenv("DS4_QWEN_MTP_TARGET");
    const char *gpu_env = getenv("DS4_QWEN_MTP_GPU");
    if (!gpu_env || !gpu_env[0] || strcmp(gpu_env, "0") == 0) return;
    if (!mtp || !target || access(mtp, R_OK) != 0 ||
        access(target, R_OK) != 0) {
        fprintf(stderr, "qwen-mtp-loader-test: GPU sequence needs readable "
                        "artifacts\n");
        exit(EXIT_FAILURE);
    }
    enum { hc_dim = 2560 * 4, n_vocab = 248320, steps = 8 };
    float *R = (float *)malloc(hc_dim * sizeof(float));
    float *cpu_logits = (float *)malloc(n_vocab * sizeof(float));
    float *cpu_streams = (float *)malloc(hc_dim * sizeof(float));
    float *gpu_logits = (float *)malloc(n_vocab * sizeof(float));
    float *gpu_streams = (float *)malloc(hc_dim * sizeof(float));
    if (!R || !cpu_logits || !cpu_streams || !gpu_logits || !gpu_streams) {
        die("GPU sequence buffers");
    }
    char err[256] = {0};
    int rc = ds4_test_qwen_mtp_ref_open(target, mtp, 64u);
    if (rc != 0) {
        fprintf(stderr, "qwen-mtp-loader-test: CPU ctx open rc=%d\n", rc);
        exit(EXIT_FAILURE);
    }
    double worst = 0.0;
    for (uint32_t i = 0; i < (uint32_t)steps; i++) {
        uint32_t lcg = 0x9e3779b9u ^ (i * 2654435761u);
        for (int d = 0; d < hc_dim; d++) {
            lcg = lcg * 1664525u + 1013904223u;
            R[d] = (float)((lcg >> 16) & 0x3ffu) / 512.0f - 1.0f;
        }
        const uint32_t tok = (9707u + i * 131u) % (uint32_t)n_vocab;
        rc = ds4_test_qwen_mtp_ref_run(R, tok, i, cpu_logits, cpu_streams);
        if (rc != 0) {
            fprintf(stderr, "qwen-mtp-loader-test: CPU step %u rc=%d\n", i,
                    rc);
            exit(EXIT_FAILURE);
        }
        rc = ds4_test_qwen_mtp_gpu_step(mtp, R, tok, i, 64u, gpu_logits,
                                        gpu_streams, err, sizeof(err));
        if (rc != 0) {
            fprintf(stderr, "qwen-mtp-loader-test: GPU step %u rc=%d err=%s\n",
                    i, rc, err);
            exit(EXIT_FAILURE);
        }
        double lmax = 0.0;
        for (int v = 0; v < n_vocab; v++) {
            const double d = fabs((double)gpu_logits[v] -
                                  (double)cpu_logits[v]);
            if (d > lmax) lmax = d;
        }
        double smax = 0.0;
        for (int d = 0; d < hc_dim; d++) {
            const double diff = fabs((double)gpu_streams[d] -
                                     (double)cpu_streams[d]);
            if (diff > smax) smax = diff;
        }
        const uint32_t cpu_top =
            ds4_qwen4exp_mtp_argmax(cpu_logits, n_vocab);
        const uint32_t gpu_top =
            ds4_qwen4exp_mtp_argmax(gpu_logits, n_vocab);
        printf("qwen-mtp loader: seq step %u logits max_abs=%.6g "
               "streams=%.6g top1=%u/%u\n", i, lmax, smax, cpu_top, gpu_top);
        if (cpu_top != gpu_top) {
            fprintf(stderr,
                    "qwen-mtp-loader-test: step %u top-1 mismatch\n", i);
            exit(EXIT_FAILURE);
        }
        if (lmax > worst) worst = lmax;
    }
    ds4_test_qwen_mtp_ref_close();
    if (!(worst <= 0.01)) {
        fprintf(stderr,
                "qwen-mtp-loader-test: sequence exceeds declared tolerance "
                "(worst=%g)\n", worst);
        exit(EXIT_FAILURE);
    }
    printf("qwen-mtp loader: GPU sequence matches the CPU oracle "
           "(worst max_abs=%.6g)\n", worst);
    free(R);
    free(cpu_logits);
    free(cpu_streams);
    free(gpu_logits);
    free(gpu_streams);
}

/* Recursive proposal chain (plan_mtp.md §3.1): d1 comes from an external
 * residual/token pair, then every later draft consumes the previous
 * predictor feedback plus its own argmax in a closed loop.  K=1..4 covers
 * the full supported depth in one run, so a divergence in the recursion
 * cannot be masked by open-loop inputs. */
static void test_real_artifact_gpu_chain(void) {
    const char *mtp = getenv("DS4_QWEN_MTP_FILE");
    const char *target = getenv("DS4_QWEN_MTP_TARGET");
    const char *gpu_env = getenv("DS4_QWEN_MTP_GPU");
    if (!gpu_env || !gpu_env[0] || strcmp(gpu_env, "0") == 0) return;
    if (!mtp || !target || access(mtp, R_OK) != 0 ||
        access(target, R_OK) != 0) {
        fprintf(stderr, "qwen-mtp-loader-test: GPU chain needs readable "
                        "artifacts\n");
        exit(EXIT_FAILURE);
    }
    enum { hc_dim = 2560 * 4, n_vocab = 248320, max_k = 4 };
    float *R = (float *)malloc(hc_dim * sizeof(float));
    float *cpu_logits = (float *)malloc(n_vocab * sizeof(float));
    float *cpu_streams = (float *)malloc(hc_dim * sizeof(float));
    float *gpu_logits = (float *)malloc(n_vocab * sizeof(float));
    float *gpu_streams = (float *)malloc(hc_dim * sizeof(float));
    if (!R || !cpu_logits || !cpu_streams || !gpu_logits || !gpu_streams) {
        die("GPU chain buffers");
    }
    char err[256] = {0};
    int rc = ds4_test_qwen_mtp_ref_open(target, mtp, 64u);
    if (rc != 0) {
        fprintf(stderr, "qwen-mtp-loader-test: chain CPU ctx rc=%d\n", rc);
        exit(EXIT_FAILURE);
    }
    uint32_t pos = 0;
    uint32_t seed = 0;
    for (uint32_t K = 1; K <= (uint32_t)max_k; K++) {
        uint32_t cpu_draft[max_k], gpu_draft[max_k];
        uint32_t lcg = 0x2545f491u ^ (K * 2654435761u);
        for (int d = 0; d < hc_dim; d++) {
            lcg = lcg * 1664525u + 1013904223u;
            R[d] = (float)((lcg >> 16) & 0x3ffu) / 512.0f - 1.0f;
        }
        uint32_t cpu_token = (9001u + seed * 977u) % (uint32_t)n_vocab;
        uint32_t gpu_token = cpu_token;
        double worst = 0.0;
        for (uint32_t i = 0; i < K; i++) {
            if (i > 0) {
                memcpy(R, cpu_streams, hc_dim * sizeof(float));
            }
            rc = ds4_test_qwen_mtp_ref_run(R, cpu_token, pos, cpu_logits,
                                           cpu_streams);
            if (rc != 0) {
                fprintf(stderr,
                        "qwen-mtp-loader-test: chain CPU rc=%d K=%u i=%u\n",
                        rc, K, i);
                exit(EXIT_FAILURE);
            }
            if (i > 0) memcpy(R, gpu_streams, hc_dim * sizeof(float));
            rc = ds4_test_qwen_mtp_gpu_step(mtp, R, gpu_token, pos, 64u,
                                            gpu_logits, gpu_streams, err,
                                            sizeof(err));
            if (rc != 0) {
                fprintf(stderr,
                        "qwen-mtp-loader-test: chain GPU rc=%d K=%u i=%u "
                        "err=%s\n", rc, K, i, err);
                exit(EXIT_FAILURE);
            }
            const uint32_t cpu_top =
                ds4_qwen4exp_mtp_argmax(cpu_logits, n_vocab);
            const uint32_t gpu_top =
                ds4_qwen4exp_mtp_argmax(gpu_logits, n_vocab);
            double lmax = 0.0;
            for (int v = 0; v < n_vocab; v++) {
                const double diff = fabs((double)gpu_logits[v] -
                                         (double)cpu_logits[v]);
                if (diff > lmax) lmax = diff;
            }
            if (lmax > worst) worst = lmax;
            if (cpu_top != gpu_top) {
                fprintf(stderr,
                        "qwen-mtp-loader-test: chain top-1 mismatch "
                        "K=%u depth=%u\n", K, i);
                exit(EXIT_FAILURE);
            }
            cpu_draft[i] = cpu_top;
            gpu_draft[i] = gpu_top;
            cpu_token = cpu_top;
            gpu_token = gpu_top;
            pos++;
        }
        for (uint32_t i = 0; i < K; i++) {
            if (cpu_draft[i] != gpu_draft[i]) {
                fprintf(stderr,
                        "qwen-mtp-loader-test: draft mismatch K=%u i=%u\n",
                        K, i);
                exit(EXIT_FAILURE);
            }
        }
        printf("qwen-mtp loader: chain K=%u drafts=", K);
        for (uint32_t i = 0; i < K; i++) {
            printf("%s%u", i ? "," : "", cpu_draft[i]);
        }
        printf(" worst_logits_max_abs=%.6g\n", worst);
        /* Closed-loop recursion compounds the F32-vs-double accumulation
         * difference (~2x per depth: 2e-5 / 8e-4 / 4e-3 / 7.4e-3 measured).
         * Draft-token equality above is the hard gate; this bound only
         * catches structural drift. */
        if (!(worst <= 0.02)) {
            fprintf(stderr,
                    "qwen-mtp-loader-test: chain K=%u exceeds tolerance "
                    "(worst=%g)\n", K, worst);
            exit(EXIT_FAILURE);
        }
        seed++;
    }
    ds4_test_qwen_mtp_ref_close();
    printf("qwen-mtp loader: recursive draft chain matches the CPU oracle\n");
    free(R);
    free(cpu_logits);
    free(cpu_streams);
    free(gpu_logits);
    free(gpu_streams);
}

int main(void) {
    char tmpl[] = "/tmp/ds4-qwen-mtp-XXXXXX";
    g_fixture_dir = mkdtemp(tmpl);
    if (!g_fixture_dir) die("mkdtemp");

    test_positive_binder();
    test_tokenizer_identity();
    expect_not_detected(V_ARCH_WRONG, "wrong architecture");
    expect_not_detected(V_MISSING_NEXTN, "missing nextn metadata");
    expect_rejected(V_NEXTN_WRONG, "nextn_predict_layers != 1");
    expect_rejected(V_BLOCKCOUNT_48, "wrong block_count");
    expect_rejected(V_COMPRESS_TAIL, "nonzero compress tail");
    expect_rejected(V_SECTIONS_WRONG, "wrong rope sections");
    expect_rejected(V_MISSING_TENSOR, "missing nextn tensor");
    expect_rejected(V_WRONG_DIM, "wrong base dimension");
    expect_rejected(V_WRONG_TYPE, "wrong tensor type");
    expect_rejected(V_DUP_NAME, "duplicate tensor name");
    expect_rejected(V_WRONG_BLOCK_ID, "unexpected block id");
    expect_rejected(V_MISALIGNED, "misaligned tensor offset");
    expect_rejected(V_NAN_F32, "non-finite f32 norm");
    test_real_artifact();
    test_real_artifact_gpu();
    test_real_artifact_gpu_sequence();
    test_real_artifact_gpu_chain();

    unlink(g_mismatch_path);
    unlink(g_target_path);
    snprintf(g_fixture_path, sizeof(g_fixture_path), "%s/valid.gguf",
             g_fixture_dir);
    unlink(g_fixture_path);
    if (rmdir(g_fixture_dir) != 0) die("rmdir fixture dir");
    puts("qwen-mtp loader: ok");
    return EXIT_SUCCESS;
}
