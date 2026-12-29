/* tests/test_tp_rdma_bulk.c — RDMA big-gate multi-round transport test.
 *
 * Exercises ds4_tp_big_gate_exchange()'s bulk RDMA path (pre-drain recv
 * post, receive-window drain, multi-round exchange with the ahead-posted
 * next-round recvs + double-buffered staging, status sync and the
 * coordinated TCP fallback) on the REAL verbs device over loopback.
 *
 * Deliberately GPU-FREE: the exchange is pure CPU code — the payload is
 * verified directly in the registered slab, so the shared-iGPU spin
 * artifact that makes test_vk_tp's FULL mode flaky locally does not
 * apply. The slab layout uses n_layer=16 / n_embd=4096 so the batch
 * region is exactly 2 MiB (double-buffered staging + 2 rounds of 1 MiB
 * for a 2 MiB payload).
 *
 * Safe anytime: tiny mmap slab, no model, no Vulkan, no heavy run.
 *
 * Usage: tests/test_tp_rdma_bulk [rounds]
 *   DS4_TP_TEST_RDMA_FAIL=1  asymmetric fallback (worker reports failure)
 *   DS4_TP_RDMA_RC=1         RC QP instead of UC
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/wait.h>

#include "ds4_tp.h"

#define TP_TEST_PORT 19432

static ds4_tp *g_tp;
static uint8_t *g_slab;
static uint64_t g_slab_bytes;
static const uint32_t g_n_layer = 48;
static const uint32_t g_n_embd = 2560;   /* Qwen vec = 10 KiB */

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static int dbl_cmp(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static int run_rank(int rank, const ds4_tp_options *opt, int rounds) {
    char err[256] = "";
    ds4_tp_identity id = {
        .gguf_bytes = 987654321,
        .model_id = 7,
        .n_layer = g_n_layer,
        .n_embd = g_n_embd,
        .n_vocab = 512,
        .quant_bits = 2,
        .ctx_size = 512,
        .expert_percent = 60,
    };
    if (!ds4_tp_create(&g_tp, opt, &id, err, sizeof(err))) {
        fprintf(stderr, "rdma-bulk: rank %d create: %s\n", rank, err);
        return 1;
    }
    g_slab_bytes = ds4_tp_slab_bytes(g_n_layer, g_n_embd);
    g_slab = mmap(NULL, g_slab_bytes, PROT_READ | PROT_WRITE,
                  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (g_slab == MAP_FAILED) {
        fprintf(stderr, "rdma-bulk: rank %d slab mmap failed\n", rank);
        return 1;
    }
    const char *seq_env = getenv("DS4_TP_TEST_SEQUENTIAL");
    const bool sequential = seq_env && seq_env[0] && strcmp(seq_env, "0") != 0;
    const char *bytes_env = getenv("DS4_TP_TEST_BYTES");
    uint64_t bytes = bytes_env && bytes_env[0]
        ? strtoull(bytes_env, NULL, 0) : 2ull * 1024ull * 1024ull;
    if (sequential) {
        bytes = (uint64_t)g_n_embd * sizeof(float);
        rounds = 48;
    }
    if (bytes == 0 || bytes > 64ull * 1024ull * 1024ull) {
        fprintf(stderr, "rdma-bulk: invalid payload bytes=%llu\n",
                (unsigned long long)bytes);
        return 1;
    }
    const uint64_t out_off = ds4_tp_slab_batch_out_offset(g_tp, 0);
    const uint64_t in_off = ds4_tp_slab_batch_in_offset(g_tp, 0);
    if (out_off + bytes > g_slab_bytes || in_off + bytes > g_slab_bytes) {
        fprintf(stderr, "rdma-bulk: rank %d slab too small\n", rank);
        return 1;
    }
    if (!ds4_tp_attach_slab(g_tp, g_slab, err, sizeof(err))) {
        fprintf(stderr, "rdma-bulk: rank %d attach: %s\n", rank, err);
        return 1;
    }
    const bool want_rdma = opt->transport != DS4_TP_TRANSPORT_TCP;
    fprintf(stderr,
            "rdma-bulk: rank %d attached (%s), bytes=%llu messages=%d%s\n",
            rank, ds4_tp_is_rdma(g_tp) ? "rdma" : "tcp",
            (unsigned long long)bytes, rounds,
            sequential ? " sequential" : "");
    if (ds4_tp_is_rdma(g_tp) != want_rdma) {
        fprintf(stderr,
                "rdma-bulk: rank %d FAIL — transport mismatch (want %s)\n",
                rank, want_rdma ? "rdma" : "tcp");
        return 1;
    }

    double samples[1024];
    size_t nsamples = 0;

    for (int r = 1; r <= rounds; r++) {
        /* rank 0 sends (i * 3) + 1, rank 1 sends (i * 3) + 2 — distinct
         * per byte and per round so any mix-up is caught. */
        const float *outf = (const float *)(g_slab + out_off);
        const uint32_t nf = (uint32_t)(bytes / 4);
        for (uint32_t i = 0; i < nf; i++)
            ((float *)(g_slab + out_off))[i] =
                (float)((int32_t)(i * 3) + rank + 1 + (r - 1) * 1000000);
        (void)outf;
        const double t0 = now_ms();
        if (!ds4_tp_big_gate_exchange(g_tp,
                                      sequential ? (uint32_t)((r - 1) % (int)g_n_layer) : 0u,
                                      (uint64_t)r,
                                      g_slab + out_off, g_slab + in_off,
                                      bytes)) {
            fprintf(stderr, "rdma-bulk: rank %d round %d exchange FAILED\n",
                    rank, r);
            return 1;
        }
        if (nsamples < sizeof(samples) / sizeof(samples[0]))
            samples[nsamples++] = now_ms() - t0;
        const float *inf = (const float *)(g_slab + in_off);
        const float want = (float)((int32_t)(0 * 3) + (1 - rank) + 1 +
                                   (r - 1) * 1000000);
        if (inf[0] != want) {
            fprintf(stderr,
                    "rdma-bulk: rank %d round %d in[0]=%f want %f "
                    "(peer payload mismatch)\n",
                    rank, r, inf[0], want);
            return 1;
        }
        /* Spot-check the middle and final float of the configured payload;
         * the old harness used fixed 2 MiB offsets and was invalid for the
         * Qwen 160 KiB audit shape. */
        const uint32_t nf_check = (uint32_t)(bytes / sizeof(float));
        const uint32_t chk[] = { nf_check / 2u, nf_check - 1u };
        for (uint32_t c = 0; c < 2u; c++) {
            const float w = (float)((int32_t)(chk[c] * 3) + (1 - rank) + 1 +
                                    (r - 1) * 1000000);
            if (inf[chk[c]] != w) {
                fprintf(stderr,
                        "rdma-bulk: rank %d round %d in[%u]=%f want %f\n",
                        rank, r, chk[c], inf[chk[c]], w);
                return 1;
            }
        }
        if (sequential || r <= 3)
            fprintf(stderr,
                    "rdma-bulk: rank %d message %d OK (%.3f ms, %llu bytes)\n",
                    rank, r, samples[nsamples - 1],
                    (unsigned long long)bytes);
    }
    if (nsamples) {
        qsort(samples, nsamples, sizeof(samples[0]), dbl_cmp);
        double sum = 0.0;
        for (size_t i = 0; i < nsamples; i++) sum += samples[i];
        const size_t p50i = (nsamples - 1u) / 2u;
        const size_t p95i = (nsamples * 95u + 99u) / 100u - 1u;
        fprintf(stderr,
                "rdma-bulk: rank %d summary transport=%s bytes=%llu "
                "messages=%zu avg=%.3f p50=%.3f p95=%.3f min=%.3f max=%.3f ms\n",
                rank, ds4_tp_is_rdma(g_tp) ? "rdma" : "tcp",
                (unsigned long long)bytes, nsamples, sum / (double)nsamples,
                samples[p50i], samples[p95i < nsamples ? p95i : nsamples - 1u],
                samples[0], samples[nsamples - 1u]);
    }
    munmap(g_slab, g_slab_bytes);
    ds4_tp_free(g_tp);
    return 0;
}

int main(int argc, char **argv) {
    int rounds = argc > 1 ? atoi(argv[1]) : 3;
    if (rounds < 1 || rounds > 1024) rounds = 3;

    ds4_tp_options opt0 = {0};
    opt0.role = DS4_TP_LEADER;
    opt0.requested = true;
    opt0.listen_host = "127.0.0.1";
    opt0.listen_port = TP_TEST_PORT;
    const char *transport_env = getenv("DS4_TP_TEST_TRANSPORT");
    opt0.transport = transport_env && strcmp(transport_env, "tcp") == 0
        ? DS4_TP_TRANSPORT_TCP : DS4_TP_TRANSPORT_RDMA;
    opt0.rdma_device = "rocep1s0f0";
    opt0.rdma_gid_index = 4;
    opt0.rdma_gid_index_set = true;
    opt0.expert_percent = 60;

    ds4_tp_options opt1 = opt0;
    opt1.role = DS4_TP_WORKER;
    opt1.leader_host = "127.0.0.1";
    opt1.leader_port = TP_TEST_PORT;

    const pid_t pid = fork();
    if (pid < 0) {
        fprintf(stderr, "rdma-bulk: fork failed\n");
        return 1;
    }
    if (pid == 0) {
        if (getenv("DS4_TP_TEST_RDMA_FAIL"))
            setenv("DS4_TP_RDMA_FAIL", "1", 1);
        _exit(run_rank(1, &opt1, rounds));
    }
    const int rc = run_rank(0, &opt0, rounds);
    int wstatus = 0;
    waitpid(pid, &wstatus, 0);
    const int wrc = WIFEXITED(wstatus) ? WEXITSTATUS(wstatus) : 1;
    if (rc == 0 && wrc == 0) {
        fprintf(stderr, "rdma-bulk: ALL OK (%d rounds, RDMA multi-round)\n",
                rounds);
        return 0;
    }
    fprintf(stderr, "rdma-bulk: FAILED (leader rc=%d worker rc=%d)\n", rc, wrc);
    return 1;
}
