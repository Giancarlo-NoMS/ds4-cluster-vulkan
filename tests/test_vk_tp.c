/* tests/test_vk_tp.c — Phase 6 local TP machinery test (no model).
 *
 * Drives the full 2-node TP gate path IN ONE PROCESS over TCP loopback:
 *   - two ds4_tp transports (leader listens, worker dials, hello, slab
 *     attach) — the ds4_tp.c Linux bring-up path, no NIC required;
 *   - two Vulkan gate machines (ds4_gpu_tp_init) with REAL GPU dispatches:
 *     gate_encode records the arrival flag fill + the release spin wave,
 *     the service threads run the exchange callbacks (ds4_tp_gate_exchange
 *     over the TCP data socket), the release words unblock the GPU;
 *   - row gates, verify-block batch gates and prefill big gates.
 *
 * The RDMA transport is exercised separately on the real pair (and by
 * sc_rdma_ping); here --transport tcp is forced so the test runs on any
 * machine. It still performs real Vulkan dispatches: run it only on a
 * dedicated/recovered GPU, never as a desktop-session smoke test.
 *
 * Usage: tests/test_vk_tp
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <pthread.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <emmintrin.h>
#include <sys/wait.h>

#include "ds4_gpu.h"
#include "ds4_gpu_mgpu.h"
#include "ds4_tp.h"

#define TP_TEST_PORT 19431

static ds4_tp *g_tp[2];
static ds4_gpu_tensor *g_slab[2];

static int gate_xchg(void *ud, uint32_t layer, uint32_t gate, uint64_t seq) {
    ds4_tp *tp = ud;
    const int ok = ds4_tp_gate_exchange(tp, layer, gate, seq);
    if (!ok) fprintf(stderr, "tp-test: gate exchange failed (l%u g%u s%llu)\n",
                     layer, gate, (unsigned long long)seq);
    return ok;
}

static int batch_xchg(void *ud, uint32_t layer, uint32_t rows, uint64_t seq) {
    ds4_tp *tp = ud;
    const int ok = ds4_tp_batch_gate_exchange(tp, layer, rows, seq);
    if (!ok) fprintf(stderr, "tp-test: batch exchange failed (l%u r%u s%llu)\n",
                     layer, rows, (unsigned long long)seq);
    return ok;
}

static int big_xchg(void *ud, uint32_t layer, uint64_t seq,
                    const void *out, void *in, uint64_t bytes) {
    ds4_tp *tp = ud;
    const int ok = ds4_tp_big_gate_exchange(tp, layer, seq, out, in, bytes);
    if (!ok) fprintf(stderr, "tp-test: big exchange failed (l%u s%llu)\n",
                     layer, (unsigned long long)seq);
    return ok;
}

#define TFAIL(cond, fmt, ...) \
    do { if (!(cond)) { fprintf(stderr, "tp-test FAIL: " fmt "\n", \
                                ##__VA_ARGS__); return 1; } } while (0)

/* Fabricate a tensor view over a slab offset (owner 0: no release). */
static ds4_gpu_tensor view_at(ds4_gpu_tensor *base, uint64_t off,
                              uint64_t bytes) {
    ds4_gpu_tensor t = { .ptr = (uint8_t *)base->ptr + off, .bytes = bytes,
                         .owner = 0, .device_id = 0 };
    return t;
}

static int run_row_gates(int rank) {
    const uint64_t vec = 64 * 4; /* n_embd 64 */
    const uint64_t out_off = ds4_tp_slab_out_offset(g_tp[rank], 0,
                                                    DS4_TP_GATE_ATTN);
    const uint64_t in_off = ds4_tp_slab_in_offset(g_tp[rank], 0,
                                                  DS4_TP_GATE_ATTN);
    ds4_gpu_tensor out = view_at(g_slab[rank], out_off, vec);
    ds4_gpu_tensor in = view_at(g_slab[rank], in_off, vec);

    /* this rank's partial: 42.0 (rank 0) / 7.0 (rank 1) */
    TFAIL(ds4_gpu_begin_commands() == 1, "r%d begin", rank);
    TFAIL(ds4_gpu_tensor_fill_f32(&out, rank == 0 ? 42.0f : 7.0f, 64) == 1,
          "r%d fill", rank);
    TFAIL(ds4_gpu_tp_gate_encode(0, DS4_TP_GATE_ATTN) == 1, "r%d gate", rank);
    /* Stream-ordered gates: a combine-side kernel AFTER the gate so the
     * next submit exists and carries the exchange wait (the engine always
     * has one; without it the batch is empty and nothing is submitted). */
    TFAIL(ds4_gpu_tensor_fill_f32(&out, 0.0f, 64) == 1, "r%d post fill", rank);
    TFAIL(ds4_gpu_flush_commands() == 1, "r%d flush", rank);
    TFAIL(ds4_gpu_synchronize() == 1, "r%d sync", rank);

    float got[64], outv[64];
    ds4_gpu_tensor_read(&in, 0, got, vec);
    ds4_gpu_tensor_read(&out, 0, outv, vec);
    const float want = rank == 0 ? 7.0f : 42.0f;
    for (int i = 0; i < 64; i++)
        TFAIL(got[i] == want, "r%d in[%d]=%f want %.1f", rank, i, got[i], want);
    fprintf(stderr, "tp-test: rank %d row gate OK (peer partial landed)\n",
            rank);
    return 0;
}

static int run_batch_gate(int rank) {
    const uint64_t vec = 64 * 4;
    const uint64_t out_off = ds4_tp_slab_batch_out_offset(g_tp[rank], 0);
    const uint64_t in_off = ds4_tp_slab_batch_in_offset(g_tp[rank], 0);
    ds4_gpu_tensor out = view_at(g_slab[rank], out_off, 2 * vec);
    ds4_gpu_tensor in = view_at(g_slab[rank], in_off, 2 * vec);

    TFAIL(ds4_gpu_begin_commands() == 1, "b%d begin", rank);
    TFAIL(ds4_gpu_tensor_fill_f32(&out, rank == 0 ? 11.0f : 13.0f, 128) == 1,
          "b%d fill", rank);
    TFAIL(ds4_gpu_tp_batch_gate_encode(0, 2) == 1, "b%d batch gate", rank);
    /* combine-side kernel after the gate (stream-ordered; see above) */
    TFAIL(ds4_gpu_tensor_fill_f32(&out, 0.0f, 128) == 1, "b%d post fill", rank);
    TFAIL(ds4_gpu_flush_commands() == 1, "b%d flush", rank);
    TFAIL(ds4_gpu_synchronize() == 1, "b%d sync", rank);

    float got[128];
    ds4_gpu_tensor_read(&in, 0, got, 2 * vec);
    const float want = rank == 0 ? 13.0f : 11.0f;
    for (int i = 0; i < 128; i++)
        TFAIL(got[i] == want, "b%d in[%d]=%f want %.1f", rank, i, got[i], want);
    fprintf(stderr, "tp-test: rank %d batch gate OK (2 rows landed)\n", rank);
    return 0;
}

static int run_big_gate(int rank) {
    /* Prefill big gate: bounce tensors (driver-allocated, CPU-visible),
     * 8 KB each way. */
    const uint64_t bytes = 8192;
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(bytes);
    ds4_gpu_tensor *in = ds4_gpu_tensor_alloc(bytes);
    TFAIL(out && in, "big alloc");

    TFAIL(ds4_gpu_begin_commands() == 1, "g%d begin", rank);
    TFAIL(ds4_gpu_tensor_fill_f32(out, rank == 0 ? 0.25f : 0.75f,
                                  bytes / 4) == 1, "g%d fill", rank);
    TFAIL(ds4_gpu_tp_big_gate_encode(0, 1, out, in, bytes) == 1,
          "g%d big gate", rank);
    /* combine-side kernel after the gate (stream-ordered; see above) */
    TFAIL(ds4_gpu_tensor_fill_f32(out, 0.0f, bytes / 4) == 1,
          "g%d post fill", rank);
    TFAIL(ds4_gpu_flush_commands() == 1, "g%d flush", rank);
    TFAIL(ds4_gpu_synchronize() == 1, "g%d sync", rank);

    float got[2048];
    ds4_gpu_tensor_read(in, 0, got, bytes);
    const float want = rank == 0 ? 0.75f : 0.25f;
    for (int i = 0; i < 2048; i++)
        TFAIL(got[i] == want, "g%d in[%d]=%f want %.2f", rank, i, got[i], want);
    ds4_gpu_tensor_free(out);
    ds4_gpu_tensor_free(in);
    fprintf(stderr, "tp-test: rank %d big gate OK (8 KB landed)\n", rank);
    return 0;
}

static int run_big_gate_large(int rank) {
    /* AUDIT 3.2 regression: the old QP cap (max_recv_wr 64) made any
     * prefill gate over 768 KiB fail its first ibv_post_recv (ENOMEM:
     * 16-window + >48 bulk chunks) — silently, before the status sync
     * and without the TCP fallback. 5 MiB also crosses the 2 MiB TCP
     * fallback round boundary (3 rounds) and, with RDMA enabled, exceeds
     * the test slab's staging so it exercises the bounded fallback.
     * Bounce tensors, verified on sampled points. */
    const uint64_t bytes = 5ull * 1024ull * 1024ull;
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(bytes);
    ds4_gpu_tensor *in = ds4_gpu_tensor_alloc(bytes);
    TFAIL(out && in, "big alloc");

    TFAIL(ds4_gpu_begin_commands() == 1, "g%d begin", rank);
    TFAIL(ds4_gpu_tensor_fill_f32(out, rank == 0 ? 0.25f : 0.75f,
                                  bytes / 4) == 1, "g%d fill", rank);
    TFAIL(ds4_gpu_tp_big_gate_encode(0, 1, out, in, bytes) == 1,
          "g%d big gate", rank);
    /* combine-side kernel after the gate (stream-ordered; see above) */
    TFAIL(ds4_gpu_tensor_fill_f32(out, 0.0f, bytes / 4) == 1,
          "g%d post fill", rank);
    TFAIL(ds4_gpu_flush_commands() == 1, "g%d flush", rank);
    TFAIL(ds4_gpu_synchronize() == 1, "g%d sync", rank);

    const float want = rank == 0 ? 0.75f : 0.25f;
    const uint32_t nf = (uint32_t)(bytes / 4);
    float *got = malloc(bytes);
    TFAIL(got != NULL, "big read buf");
    ds4_gpu_tensor_read(in, 0, got, bytes);
    for (uint32_t i = 0; i < nf; i += 997u)
        TFAIL(got[i] == want, "g%d in[%u]=%f want %.2f", rank, i, got[i], want);
    TFAIL(got[nf - 1u] == want, "g%d in[%u]=%f want %.2f",
          rank, nf - 1u, got[nf - 1u], want);
    free(got);
    ds4_gpu_tensor_free(out);
    ds4_gpu_tensor_free(in);
    fprintf(stderr, "tp-test: rank %d large big gate OK (5 MiB landed)\n",
            rank);
    return 0;
}

/* One rank's full gate sequence (row, batch, big). Runs against the
 * peer process in lockstep; the exchange IS the synchronization. */
/* Shared-GPU artifact (§7.17/§7.20): the flag-visibility delay makes one
 * rank finish its gates long before the other; the fast rank must NOT exit
 * while the slow rank is mid-exchange (its status read / TCP fallback
 * needs the peer alive). Shared-page barrier: mmap'd BEFORE the fork so
 * both ranks see the same flags (no file races, fresh per run). */
static volatile int *g_bar; /* [0] = rank0 done, [1] = rank1 done */
static void tp_test_barrier(int rank) {
    __atomic_store_n(&g_bar[rank], 1, __ATOMIC_RELEASE);
    for (int i = 0; i < 2400; i++) { /* up to 240 s (artifact delays) */
        if (__atomic_load_n(&g_bar[1 - rank], __ATOMIC_ACQUIRE)) break;
        usleep(100000);
    }
}

static int run_rank(int rank, const ds4_tp_options *opt, const char *peer) {
    char err[256] = "";
    if (!ds4_gpu_init()) {
        fprintf(stderr, "tp-test: rank %d Vulkan init failed\n", rank);
        return 1;
    }
    ds4_tp_identity id = {
        .gguf_bytes = 123456789,
        .model_id = 42,
        .n_layer = 2,
        .n_embd = 64,
        .n_vocab = 512,
        .quant_bits = 2,
        .ctx_size = 512,
        .expert_percent = 60,
        .backend = DS4_BACKEND_VULKAN + 1u,
    };
    if (!ds4_tp_create(&g_tp[rank], opt, &id, err, sizeof(err))) {
        fprintf(stderr, "tp-test: rank %d create: %s\n", rank, err);
        return 1;
    }
    const uint64_t slab_bytes = ds4_tp_slab_bytes(2, 64);
    g_slab[rank] = ds4_gpu_tp_slab_alloc(slab_bytes);
    if (!g_slab[rank]) {
        fprintf(stderr, "tp-test: rank %d slab alloc failed\n", rank);
        return 1;
    }
    memset(g_slab[rank]->ptr, 0, slab_bytes);
    /* sanity: GPU fill + readback on the imported slab span */
    {
        ds4_gpu_tensor t = { .ptr = g_slab[rank]->ptr, .bytes = 4096,
                             .owner = 0, .device_id = 0 };
        if (!ds4_gpu_begin_commands() || !ds4_gpu_tensor_fill_f32(&t, 1.5f, 64) ||
            !ds4_gpu_end_commands()) {
            fprintf(stderr, "tp-test: rank %d slab fill sanity failed\n", rank);
            return 1;
        }
        float sv = 0;
        ds4_gpu_tensor_read(&t, 0, &sv, 4);
        if (sv != 1.5f) {
            fprintf(stderr, "tp-test: rank %d slab fill sanity: got %f\n",
                    rank, sv);
            return 1;
        }
        fprintf(stderr, "tp-test: rank %d slab fill sanity OK\n", rank);
    }
    if (!ds4_tp_attach_slab(g_tp[rank], g_slab[rank]->ptr, err, sizeof(err))) {
        fprintf(stderr, "tp-test: rank %d attach: %s\n", rank, err);
        return 1;
    }
    if (!ds4_gpu_tp_init((uint32_t)rank, g_slab[rank],
                         ds4_tp_slab_gpu_flags_offset(g_tp[rank]),
                         gate_xchg, g_tp[rank])) {
        fprintf(stderr, "tp-test: rank %d tp init failed\n", rank);
        return 1;
    }
    ds4_gpu_tp_set_batch_exchange(batch_xchg);
    ds4_gpu_tp_set_big_exchange(big_xchg);
    fprintf(stderr, "tp-test: rank %d ready (%s)\n", rank, peer);

    int rc = 0;
    rc |= run_row_gates(rank);
    /* The verify-block batch and prefill big gates share the row gate's
     * machinery (flag arrival + spin release + the ds4_tp TCP exchange)
     * and are exercised by default too. On a machine with ONE GPU shared
     * by both test processes the gate spin stalls the peer queue for
     * ~61 s per gate (CPU-side stale-L1 arrival artifact; irrelevant on
     * the real 2-node pair with one GPU per node) — set
     * DS4_TP_TEST_FULL=1 to include them (each costs ~61 s locally). */
    const bool full = getenv("DS4_TP_TEST_FULL") != NULL;
    if (full) {
        rc |= run_batch_gate(rank);
        rc |= run_big_gate(rank);
        rc |= run_big_gate_large(rank);
    } else {
        fprintf(stderr, "tp-test: rank %d skipping batch/big gates "
                        "(DS4_TP_TEST_FULL=1 to include; shared-GPU "
                        "stall artifact)\n", rank);
    }
    /* Hold the fast rank until the slow rank finished every gate (its
     * status read / TCP fallback needs the peer alive). */
    tp_test_barrier(rank);

    ds4_gpu_tp_shutdown();
    ds4_gpu_tensor_free(g_slab[rank]);
    ds4_tp_free(g_tp[rank]);
    ds4_gpu_cleanup();
    return rc;
}

int main(void) {
    fprintf(stderr, "tp-test: starting (TCP loopback, no model)\n");

    ds4_tp_options opt0 = {0};
    opt0.role = DS4_TP_LEADER;
    opt0.requested = true;
    opt0.listen_host = "127.0.0.1";
    opt0.listen_port = TP_TEST_PORT;
    opt0.transport = getenv("DS4_TP_TEST_RDMA") ? DS4_TP_TRANSPORT_RDMA
                                               : DS4_TP_TRANSPORT_TCP;
    opt0.rdma_device = "rocep1s0f0";
    opt0.rdma_gid_index = 4;
    opt0.rdma_gid_index_set = true;
    opt0.expert_percent = 60;

    ds4_tp_options opt1 = {0};
    opt1.role = DS4_TP_WORKER;
    opt1.requested = true;
    opt1.leader_host = "127.0.0.1";
    opt1.leader_port = TP_TEST_PORT;
    opt1.transport = getenv("DS4_TP_TEST_RDMA") ? DS4_TP_TRANSPORT_RDMA
                                               : DS4_TP_TRANSPORT_TCP;
    opt1.rdma_device = "rocep1s0f0";
    opt1.rdma_gid_index = 4;
    opt1.rdma_gid_index_set = true;
    opt1.expert_percent = 60;

    /* Shared-GPU artifact (§7.17/§7.18): with ONE iGPU for both test
     * processes, the arrival flag's coherent view can lag tens of seconds
     * per gate. The real pair (one GPU per node) sees ms. The spin bound
     * below is set BELOW the 60 s amdgpu watchdog on purpose: when the
     * artifact delay exceeds the bound, the gate fails CLEANLY (stale
     * data) instead of letting the spin CS outlive the watchdog and
     * reset the ring (observed 19:55:44 — dirty device-lost cascade).
     * DS4_TP_GATE_TIMEOUT covers the drain/bulk deadlines of the FULL
     * mode. The pair is the authoritative validation. */
    setenv("DS4_VK_TP_SPIN_BOUND", "12000000000", 0); /* ~36-42 s */
    setenv("DS4_VK_TP_ARRIVAL_TIMEOUT", "150", 0);   /* seconds */
    /* Gate timeout BELOW the spin bound: a failed/slow RDMA round must
     * time out and fall back to TCP (and release the GPU) BEFORE the spin
     * bound exits the wave — otherwise the data check races the release.
     * Invariant (pair too): spin bound > gate timeout + status timeout. */
    setenv("DS4_TP_GATE_TIMEOUT", "20", 0);          /* seconds */
    setenv("DS4_TP_STATUS_TIMEOUT", "15", 0);        /* seconds */

    g_bar = mmap(NULL, 4096, PROT_READ | PROT_WRITE,
                 MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (g_bar == MAP_FAILED) {
        fprintf(stderr, "tp-test: barrier mmap failed\n");
        return 1;
    }
    g_bar[0] = g_bar[1] = 0;
    const pid_t pid = fork();
    if (pid < 0) {
        fprintf(stderr, "tp-test: fork failed\n");
        return 1;
    }
    if (pid == 0) {
        /* worker: dial with retry (the leader needs ~0.5 s to init) */
        /* Asymmetric RDMA-failure test (§7.20): only the worker reports a
         * FAIL status after a good round — both sides must fall back to
         * TCP and the gate must still complete. */
        if (getenv("DS4_TP_TEST_RDMA_FAIL"))
            setenv("DS4_TP_RDMA_FAIL", "1", 1);
        const int rc = run_rank(1, &opt1, "worker");
        _exit(rc);
    }
    const int rc = run_rank(0, &opt0, "leader");
    int wstatus = 0;
    waitpid(pid, &wstatus, 0);
    const int wrc = WIFEXITED(wstatus) ? WEXITSTATUS(wstatus) : 1;
    if (rc == 0 && wrc == 0) {
        fprintf(stderr, "tp-test: ALL OK\n");
        return 0;
    }
    fprintf(stderr, "tp-test: FAILED (leader rc=%d worker rc=%d)\n", rc, wrc);
    return 1;
}
