/* CPU-only framing tests for the verify transports.
 *
 * Part 1 is the legacy safe dSpark verify-step protocol (unchanged).
 * Part 2 is the phase 7a Qwen MTP EP transaction transport: versioned
 * hello ABI negotiation, BEGIN_VERIFY/READY/VERIFY_RESULT/COMMIT_PREFIX/
 * COMMIT_ACK ordering, consecutive partial commits, mid-gate error and the
 * pure validation matrix (READY rejection, position/cycle/M/ABI mismatch,
 * duplicate/stale commit, invalid c, disposition and token checks).
 *
 * This deliberately creates only the TCP control/data pair. It does not load
 * a model, create an engine, bind a slab, initialize Vulkan, or touch RDMA.
 */

#include <math.h>
#include <errno.h>
#include <arpa/inet.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <netinet/in.h>
#include <time.h>
#include <unistd.h>

#include "ds4_tp.h"
#include "ds4_tp_wire.h"

#define VERIFY_TEST_PORT 50052
#define TP_V13_TEST_PORT 50054
#define QWEN_TX_PORT_BASE 50060

static const ds4_tp_identity k_identity = {
    .gguf_bytes = UINT64_C(0x12345678),
    .model_id = 7,
    .n_layer = 4,
    .n_embd = 64,
    .n_vocab = 512,
    .quant_bits = 2,
    .ctx_size = 512,
    .expert_percent = 65,
};

static double tx_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int test_read_full(int fd, void *dst, size_t bytes) {
    uint8_t *p = dst;
    size_t done = 0;
    while (done < bytes) {
        const ssize_t n = recv(fd, p + done, bytes - done, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return 0;
        done += (size_t)n;
    }
    return 1;
}

static int test_write_full(int fd, const void *src, size_t bytes) {
    const uint8_t *p = src;
    size_t done = 0;
    while (done < bytes) {
        const ssize_t n = send(fd, p + done, bytes - done, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return 0;
        done += (size_t)n;
    }
    return 1;
}

/* v13 and v14 both use a 144-byte hello. v14 reassigns the old padding word
 * at offset 136 to qwen_fast_frags and moves flags to offset 140, so a stale
 * v13 peer must be rejected by version before field interpretation. */
static int test_v13_peer_case(uint16_t port) {
    const int listener = socket(AF_INET, SOCK_STREAM, 0);
    if (listener < 0) { perror("tp-v13: socket"); return 1; }
    int one = 1;
    (void)setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);
    if (bind(listener, (struct sockaddr *)&addr, sizeof(addr)) != 0 ||
        listen(listener, 1) != 0) {
        perror("tp-v13: bind/listen"); close(listener); return 1;
    }

    const pid_t child = fork();
    if (child < 0) {
        perror("tp-v13: fork"); close(listener); return 1;
    }
    if (child == 0) {
        const int fd = accept(listener, NULL, NULL);
        close(listener);
        if (fd < 0) _exit(2);
        uint8_t current[144];
        if (!test_read_full(fd, current, 144u)) {
            close(fd); _exit(3);
        }
        uint32_t magic = 0, version = 0;
        memcpy(&magic, current, sizeof(magic));
        memcpy(&version, current + sizeof(magic), sizeof(version));
        if (magic != UINT32_C(0x44533454) ||
            version != DS4_TP_PROTOCOL_VERSION) {
            close(fd); _exit(4);
        }
        uint8_t old[144] = {0};
        magic = UINT32_C(0x44533454);
        version = DS4_TP_PROTOCOL_VERSION - 1u;
        memcpy(old, &magic, sizeof(magic));
        memcpy(old + sizeof(magic), &version, sizeof(version));
        const int ok = test_write_full(fd, old, sizeof(old));
        (void)shutdown(fd, SHUT_RDWR);
        close(fd);
        _exit(ok ? 0 : 5);
    }
    close(listener);

    ds4_tp_options opt = {0};
    opt.role = DS4_TP_WORKER;
    opt.requested = true;
    opt.leader_host = "127.0.0.1";
    opt.leader_port = port;
    opt.transport = DS4_TP_TRANSPORT_TCP;
    ds4_tp *tp = NULL;
    char err[256] = "";
    const int created = ds4_tp_create(&tp, &opt, &k_identity,
                                      err, sizeof(err));
    int rc = 0;
    if (created || tp) {
        fprintf(stderr, "tp-v13: stale peer unexpectedly accepted\n");
        rc = 1;
    } else if (!strstr(err, "protocol version")) {
        fprintf(stderr, "tp-v13: wanted version rejection, got: %s\n", err);
        rc = 1;
    }

    int status = 0;
    if (waitpid(child, &status, 0) < 0 || !WIFEXITED(status) ||
        WEXITSTATUS(status) != 0) {
        fprintf(stderr, "tp-v13: fake old peer failed\n");
        rc = 1;
    }
    return rc;
}

static int test_v13_peer_rejected(void) {
    if (test_v13_peer_case(TP_V13_TEST_PORT) != 0) return 1;
    fprintf(stderr, "tp-v13: stale 144-byte peer rejected before gate\n");
    return 0;
}

static int test_qwen_fast_fragment_helpers(void) {
    int rc = 0;
#define QFRAG_CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "qwen-frag:%d failed: %s\n", __LINE__, #expr); \
        rc = 1; \
    } \
} while (0)
    const uint32_t batch_magic = UINT32_C(0x44533442);
    const uint32_t layer = 9u;
    const uint64_t seq = 17u, session = UINT64_C(0x11112222);
    const uint64_t epoch = 3u, op = 4u, proposal = 5u, digest = 6u;
    const uint32_t header_bytes = (uint32_t)sizeof(ds4_tp_gate_header);
    static const uint32_t row_cases[] = { 1u, 64u, 65u, 127u, 128u };
    for (size_t i = 0; i < sizeof(row_cases) / sizeof(row_cases[0]); i++) {
        const uint32_t rows = row_cases[i];
        ds4_tp_qwen_fast_fragment_plan plan = {0};
        QFRAG_CHECK(ds4_tp_qwen_fast_fragment_plan_make(
            rows, 64u, 64u, 2u, header_bytes, seq, 8u, &plan));
        const uint64_t f0rows = rows < 64u ? rows : 64u;
        const uint64_t f1rows = rows - f0rows;
        QFRAG_CHECK(plan.f0_payload_bytes == f0rows * 64u);
        QFRAG_CHECK(plan.f1_payload_bytes == f1rows * 64u);
        QFRAG_CHECK(plan.message_bytes[0] == header_bytes + f0rows * 64u);
        QFRAG_CHECK(plan.message_bytes[1] == header_bytes + f1rows * 64u);

        for (uint32_t f = 0; f < 2u; f++) {
            ds4_tp_gate_header h = {
                .magic = batch_magic, .layer = (uint16_t)layer,
                .gate = (uint16_t)(UINT32_C(0xB16) + f), .seq = seq,
                .session_id = session, .epoch = epoch, .op_id = op,
                .proposal_id = proposal, .route_digest = digest,
            };
            QFRAG_CHECK(ds4_tp_qwen_fast_fragment_valid(
                &h, (uint32_t)plan.message_bytes[f], plan.message_bytes[f],
                batch_magic, layer, f, seq, session, epoch, op, proposal,
                digest));
            QFRAG_CHECK(!ds4_tp_qwen_fast_fragment_valid(
                &h, (uint32_t)plan.message_bytes[f] - 1u,
                plan.message_bytes[f], batch_magic, layer, f, seq, session,
                epoch, op, proposal, digest));
            QFRAG_CHECK(!ds4_tp_qwen_fast_fragment_valid(
                &h, (uint32_t)plan.message_bytes[f] + 1u,
                plan.message_bytes[f], batch_magic, layer, f, seq, session,
                epoch, op, proposal, digest));
            if (f == 1u && rows > 64u)
                QFRAG_CHECK(!ds4_tp_qwen_fast_fragment_valid(
                    &h, header_bytes, plan.message_bytes[f], batch_magic,
                    layer, f, seq, session, epoch, op, proposal, digest));

            ds4_tp_gate_header bad = h;
            bad.gate = (uint16_t)(UINT32_C(0xB16) + (1u - f));
            QFRAG_CHECK(!ds4_tp_qwen_fast_fragment_valid(
                &bad, (uint32_t)plan.message_bytes[f], plan.message_bytes[f],
                batch_magic, layer, f, seq, session, epoch, op, proposal,
                digest));
            bad = h; bad.magic ^= 1u;
            QFRAG_CHECK(!ds4_tp_qwen_fast_fragment_valid(
                &bad, (uint32_t)plan.message_bytes[f], plan.message_bytes[f],
                batch_magic, layer, f, seq, session, epoch, op, proposal,
                digest));
            bad = h; bad.layer++;
            QFRAG_CHECK(!ds4_tp_qwen_fast_fragment_valid(
                &bad, (uint32_t)plan.message_bytes[f], plan.message_bytes[f],
                batch_magic, layer, f, seq, session, epoch, op, proposal,
                digest));
            bad = h; bad.seq++;
            QFRAG_CHECK(!ds4_tp_qwen_fast_fragment_valid(
                &bad, (uint32_t)plan.message_bytes[f], plan.message_bytes[f],
                batch_magic, layer, f, seq, session, epoch, op, proposal,
                digest));
            bad = h; bad.session_id++;
            QFRAG_CHECK(!ds4_tp_qwen_fast_fragment_valid(
                &bad, (uint32_t)plan.message_bytes[f], plan.message_bytes[f],
                batch_magic, layer, f, seq, session, epoch, op, proposal,
                digest));
            bad = h; bad.epoch++;
            QFRAG_CHECK(!ds4_tp_qwen_fast_fragment_valid(
                &bad, (uint32_t)plan.message_bytes[f], plan.message_bytes[f],
                batch_magic, layer, f, seq, session, epoch, op, proposal,
                digest));
            bad = h; bad.op_id++;
            QFRAG_CHECK(!ds4_tp_qwen_fast_fragment_valid(
                &bad, (uint32_t)plan.message_bytes[f], plan.message_bytes[f],
                batch_magic, layer, f, seq, session, epoch, op, proposal,
                digest));
            bad = h; bad.proposal_id++;
            QFRAG_CHECK(!ds4_tp_qwen_fast_fragment_valid(
                &bad, (uint32_t)plan.message_bytes[f], plan.message_bytes[f],
                batch_magic, layer, f, seq, session, epoch, op, proposal,
                digest));
            bad = h; bad.route_digest++;
            QFRAG_CHECK(!ds4_tp_qwen_fast_fragment_valid(
                &bad, (uint32_t)plan.message_bytes[f], plan.message_bytes[f],
                batch_magic, layer, f, seq, session, epoch, op, proposal,
                digest));
        }
    }

    ds4_tp_qwen_fast_fragment_plan plan = {0};
    QFRAG_CHECK(ds4_tp_qwen_fast_fragment_plan_make(
        64u, 64u, 64u, 1u, header_bytes, 1u, 4u, &plan));
    QFRAG_CHECK(!ds4_tp_qwen_fast_fragment_plan_make(
        65u, 64u, 64u, 1u, header_bytes, 1u, 4u, &plan));
    QFRAG_CHECK(!ds4_tp_qwen_fast_fragment_plan_make(
        129u, 64u, 64u, 2u, header_bytes, 1u, 4u, &plan));
    QFRAG_CHECK(!ds4_tp_qwen_fast_fragment_plan_make(
        1u, 64u, 64u, 3u, header_bytes, 1u, 4u, &plan));
    QFRAG_CHECK(!ds4_tp_qwen_fast_fragment_plan_make(
        0u, 64u, 64u, 2u, header_bytes, 1u, 4u, &plan));

    /* A four-slot receive ring wraps between seq=3 and seq=4 for two
     * messages per gate. Both wrapped slots are the exact ones posted. */
    QFRAG_CHECK(ds4_tp_qwen_fast_fragment_plan_make(
        65u, 64u, 64u, 2u, header_bytes, 3u, 4u, &plan));
    QFRAG_CHECK(plan.msg_base == 6u && plan.post_until == 10u);
    for (uint32_t f = 0; f < 2u; f++) {
        uint64_t msg = 0; uint32_t slot = UINT32_MAX;
        QFRAG_CHECK(ds4_tp_qwen_fast_fragment_msg_slot(
            plan.msg_base, f, 2u, 4u, &msg, &slot));
        QFRAG_CHECK(msg == 6u + f && slot == 2u + f);
    }
    QFRAG_CHECK(ds4_tp_qwen_fast_fragment_plan_make(
        65u, 64u, 64u, 2u, header_bytes, 4u, 4u, &plan));
    QFRAG_CHECK(plan.msg_base == 8u);
    for (uint32_t f = 0; f < 2u; f++) {
        uint64_t msg = 0; uint32_t slot = UINT32_MAX;
        QFRAG_CHECK(ds4_tp_qwen_fast_fragment_msg_slot(
            plan.msg_base, f, 2u, 4u, &msg, &slot));
        QFRAG_CHECK(msg == 8u + f && slot == f);
    }
    QFRAG_CHECK(!ds4_tp_qwen_fast_fragment_msg_slot(
        0u, 2u, 2u, 4u, &(uint64_t){0}, &(uint32_t){0}));
    if (rc == 0)
        fprintf(stderr,
                "qwen-fast-frag: boundaries, malformed headers/lengths, "
                "fallback and ring wrap ok\n");
#undef QFRAG_CHECK
    return rc;
}

/* ------------------------------------------------------------------ */
/* Legacy safe dSpark verify-step protocol (phase-6 regression).      */
/* ------------------------------------------------------------------ */

static int run_worker(void) {
    ds4_tp_options opt = {0};
    opt.role = DS4_TP_WORKER;
    opt.requested = true;
    opt.leader_host = "127.0.0.1";
    opt.leader_port = VERIFY_TEST_PORT;
    opt.transport = DS4_TP_TRANSPORT_TCP;

    ds4_tp *tp = NULL;
    char err[256] = "";
    if (!ds4_tp_create(&tp, &opt, &k_identity, err, sizeof(err))) {
        fprintf(stderr, "verify-protocol: worker create failed: %s\n", err);
        return 1;
    }

    const int32_t expected[][2] = {{1, 0}, {1, 1}, {0, 2}};
    int rc = 0;
    for (size_t i = 0; i < sizeof(expected) / sizeof(expected[0]); i++) {
        int kind = 0;
        int32_t first = -1;
        int32_t second = -1;
        if (!ds4_tp_recv_verify_control(tp, &kind, &first, &second) ||
            kind != 2 || first != expected[i][0] || second != expected[i][1]) {
            fprintf(stderr,
                    "verify-protocol: worker got kind=%d first=%d second=%d; "
                    "want kind=2 first=%d second=%d\n",
                    kind, first, second, expected[i][0], expected[i][1]);
            rc = 1;
            break;
        }
    }
    ds4_tp_free(tp);
    return rc;
}

static int test_legacy_verify_step(void) {
    ds4_tp_options leader_opt = {0};
    leader_opt.role = DS4_TP_LEADER;
    leader_opt.requested = true;
    leader_opt.listen_host = "127.0.0.1";
    leader_opt.listen_port = VERIFY_TEST_PORT;
    leader_opt.transport = DS4_TP_TRANSPORT_TCP;

    const pid_t child = fork();
    if (child < 0) {
        perror("verify-protocol: fork");
        return 1;
    }
    if (child == 0) _exit(run_worker());

    ds4_tp *tp = NULL;
    char err[256] = "";
    if (!ds4_tp_create(&tp, &leader_opt, &k_identity, err, sizeof(err))) {
        fprintf(stderr, "verify-protocol: leader create failed: %s\n", err);
        (void)waitpid(child, NULL, 0);
        return 1;
    }

    int rc = 0;
    if (ds4_tp_send_verify_step(tp, 2, 0) != 0 ||
        ds4_tp_send_verify_step(tp, 1, 0) == 0 ||
        ds4_tp_send_verify_step(tp, 1, 1) == 0 ||
        ds4_tp_send_verify_step(tp, 0, 2) == 0) {
        fprintf(stderr, "verify-protocol: leader framing validation failed\n");
        rc = 1;
    }
    ds4_tp_free(tp);

    int status = 0;
    if (waitpid(child, &status, 0) < 0 ||
        !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "verify-protocol: worker failed\n");
        rc = 1;
    }
    return rc;
}

/* ------------------------------------------------------------------ */
/* AUDIT-2026-09-29 A03: typed DSpark verify-commit framing.          */
/* ------------------------------------------------------------------ */

#define DSPARK_COMMIT_TEST_PORT 50053

static uint32_t g_dspark_worker_caps;
static int32_t g_dspark_expect_mode;
static int32_t g_dspark_expect_n;

static int run_dspark_commit_worker(void) {
    ds4_tp_options opt = {0};
    opt.role = DS4_TP_WORKER;
    opt.requested = true;
    opt.leader_host = "127.0.0.1";
    opt.leader_port = DSPARK_COMMIT_TEST_PORT;
    opt.transport = DS4_TP_TRANSPORT_TCP;

    ds4_tp_identity id = k_identity;
    id.dspark_caps = g_dspark_worker_caps;

    ds4_tp *tp = NULL;
    char err[256] = "";
    if (!ds4_tp_create(&tp, &opt, &id, err, sizeof(err))) {
        fprintf(stderr, "ds4-commit: worker create failed: %s\n", err);
        return 1;
    }
    int32_t mode = -1, n = -1;
    int rc = 0;
    if (!ds4_tp_recv_verify_commit(tp, &mode, &n) ||
        mode != g_dspark_expect_mode || n != g_dspark_expect_n) {
        fprintf(stderr,
                "ds4-commit: worker got mode=%d n=%d; want mode=%d n=%d\n",
                mode, n, g_dspark_expect_mode, g_dspark_expect_n);
        rc = 1;
    }
    ds4_tp_free(tp);
    return rc;
}

/* One leader/worker pair for a typed commit.  `refuse_prefix` also asserts
 * that PREFIX is refused end-to-end when the worker did not advertise the
 * capability (no frame may be written). */
static int dspark_commit_pair(uint32_t worker_caps, int32_t expect_mode,
                              int32_t expect_n, int refuse_prefix) {
    ds4_tp_options leader_opt = {0};
    leader_opt.role = DS4_TP_LEADER;
    leader_opt.requested = true;
    leader_opt.listen_host = "127.0.0.1";
    leader_opt.listen_port = DSPARK_COMMIT_TEST_PORT;
    leader_opt.transport = DS4_TP_TRANSPORT_TCP;

    g_dspark_worker_caps = worker_caps;
    g_dspark_expect_mode = expect_mode;
    g_dspark_expect_n = expect_n;

    const pid_t child = fork();
    if (child < 0) {
        perror("ds4-commit: fork");
        return 1;
    }
    if (child == 0) _exit(run_dspark_commit_worker());

    ds4_tp_identity id = k_identity;
    id.dspark_caps = DS4_TP_DSPARK_CAP_PREFIX_COMMIT;
    ds4_tp *tp = NULL;
    char err[256] = "";
    if (!ds4_tp_create(&tp, &leader_opt, &id, err, sizeof(err))) {
        fprintf(stderr, "ds4-commit: leader create failed: %s\n", err);
        (void)waitpid(child, NULL, 0);
        return 1;
    }
    int rc = 0;
    if (ds4_tp_dspark_caps_peer(tp) != worker_caps) {
        fprintf(stderr, "ds4-commit: peer caps=%08x want %08x\n",
                ds4_tp_dspark_caps_peer(tp), worker_caps);
        rc = 1;
    }
    /* Out-of-range modes and inconsistent n are refused locally, before
     * any frame is written. */
    if (ds4_tp_send_verify_commit(tp, 3, 0) != 0 ||
        ds4_tp_send_verify_commit(tp, -1, 0) != 0 ||
        ds4_tp_send_verify_commit(tp, DS4_TP_DSPARK_COMMIT_FULL, 2) != 0 ||
        ds4_tp_send_verify_commit(tp, DS4_TP_DSPARK_COMMIT_PREFIX, 0) != 0) {
        fprintf(stderr, "ds4-commit: leader framing validation failed\n");
        rc = 1;
    }
    if (refuse_prefix &&
        ds4_tp_send_verify_commit(tp, DS4_TP_DSPARK_COMMIT_PREFIX, 2) != 0) {
        fprintf(stderr, "ds4-commit: PREFIX accepted without peer cap\n");
        rc = 1;
    }
    if (rc == 0 &&
        ds4_tp_send_verify_commit(tp, expect_mode, expect_n) != 1) {
        fprintf(stderr, "ds4-commit: leader send failed\n");
        rc = 1;
    }
    ds4_tp_free(tp);

    int status = 0;
    if (waitpid(child, &status, 0) < 0 ||
        !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "ds4-commit: worker failed\n");
        rc = 1;
    }
    return rc;
}

static int test_dspark_prefix_commit(void) {
    int rc = 0;
    if (dspark_commit_pair(DS4_TP_DSPARK_CAP_PREFIX_COMMIT,
                           DS4_TP_DSPARK_COMMIT_PREFIX, 3, 0) != 0)
        rc = 1;
    if (rc == 0) fprintf(stderr, "ds4-commit: prefix round-trip ok\n");
    return rc;
}

static int test_dspark_rollback_no_cap(void) {
    int rc = 0;
    /* No capability: the leader must refuse PREFIX and fall back to the
     * legacy rollback frame the worker still understands. */
    if (dspark_commit_pair(0u, DS4_TP_DSPARK_COMMIT_ROLLBACK, 0, 1) != 0)
        rc = 1;
    if (rc == 0) fprintf(stderr, "ds4-commit: no-cap rollback ok\n");
    return rc;
}

/* ------------------------------------------------------------------ */
/* Phase 7a Qwen MTP EP transaction transport.                        */
/* ------------------------------------------------------------------ */

#define QWEN_TEST_VOCAB 248320u
#define QWEN_TEST_N 26u
#define QWEN_TEST_SESSION UINT64_C(0x5157)

static int g_qwen_port;

static ds4_tp_identity qwen_identity(uint32_t abi, uint32_t max_m,
                                     uint32_t extra_caps,
                                     uint32_t extra_policies) {
    ds4_tp_identity id;
    memset(&id, 0, sizeof(id));
    id.gguf_bytes = UINT64_C(0x9876543210);
    id.model_id = 38;
    id.n_layer = 48;
    id.n_embd = 2560;
    id.n_vocab = QWEN_TEST_VOCAB;
    id.quant_bits = 2;
    id.ctx_size = 9216;
    id.expert_percent = 50;
    id.backend = 2; /* both ranks must agree; opaque to the framing test */
    id.model_family = DS4_TP_MODEL_FAMILY_QWEN4_EXP;
    id.partition_abi = DS4_TP_PARTITION_ABI_QWEN_CONTIGUOUS_V1;
    id.model_identity_hash = UINT64_C(0x51575031414249);
    id.world_size = 2;
    id.max_verify_rows = DS4_TP_BATCH_MAX_ROWS;
    id.tp_contract = DS4_TP_CONTRACT_QWEN_TP_EP_V1;
    id.vocab_split = 1;
    id.gate_slot_start = DS4_TP_GATE_FFN;
    id.gate_slot_step = DS4_TP_GATES_PER_LAYER;
    id.gates_per_token = 48;
    ds4_tp_identity_qwen_verify_defaults(&id);
    if (abi != 0) id.qwen_mtp_abi = abi;
    if (max_m != 0) id.qwen_max_m = max_m;
    id.qwen_verify_caps |= extra_caps;
    id.qwen_verify_policies |= extra_policies;
    return id;
}

static ds4_tp *qwen_create(int rank, const ds4_tp_identity *id) {
    char err[256] = "";
    ds4_tp_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.role = rank == 0 ? DS4_TP_LEADER : DS4_TP_WORKER;
    opt.requested = true;
    opt.listen_host = "127.0.0.1";
    opt.listen_port = g_qwen_port;
    opt.leader_host = "127.0.0.1";
    opt.leader_port = g_qwen_port;
    opt.transport = DS4_TP_TRANSPORT_TCP;
    ds4_tp *tp = NULL;
    if (!ds4_tp_create(&tp, &opt, id, err, sizeof(err))) {
        fprintf(stderr, "qwen-tx: rank %d create failed: %s\n", rank, err);
        return NULL;
    }
    return tp;
}

/* Parent-side pair runner: forks `worker_main`, then runs `leader_main` in
 * the current process and requires both to succeed. */
typedef int (*qwen_main_fn)(void);

static int qwen_run_pair(qwen_main_fn worker_main, qwen_main_fn leader_main) {
    const pid_t child = fork();
    if (child < 0) {
        perror("qwen-tx: fork");
        return 1;
    }
    if (child == 0) _exit(worker_main());

    int rc = leader_main();
    int status = 0;
    if (waitpid(child, &status, 0) < 0 ||
        !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "qwen-tx: worker subprocess failed (status %d)\n",
                WIFEXITED(status) ? WEXITSTATUS(status) : -1);
        rc = 1;
    }
    return rc;
}

/* -- hello ABI negotiation ----------------------------------------- */

static int qwen_hello_worker_ok(void) {
    ds4_tp_identity id = qwen_identity(0, 0, 0, 0);
    ds4_tp *tp = qwen_create(1, &id);
    if (!tp) return 1;
    ds4_tp_free(tp);
    return 0;
}

static int qwen_hello_leader_ok(void) {
    ds4_tp_identity id = qwen_identity(0, 0, 0, 0);
    ds4_tp *tp = qwen_create(0, &id);
    if (!tp) return 1;
    ds4_tp_free(tp);
    return 0;
}

static int test_qwen_hello_ok(void) {
    g_qwen_port = QWEN_TX_PORT_BASE;
    if (qwen_run_pair(qwen_hello_worker_ok, qwen_hello_leader_ok) != 0) {
        fprintf(stderr, "qwen-tx: hello defaults FAILED\n");
        return 1;
    }
    return 0;
}

static int qwen_hello_mismatch_worker(void) {
    /* Contract-valid locally (ABI v1, M=4) but different from the leader. */
    ds4_tp_identity id = qwen_identity(0, 4, 0, 0);
    ds4_tp *tp = qwen_create(1, &id);
    if (tp) {
        ds4_tp_free(tp);
        fprintf(stderr, "qwen-tx: mismatched worker was accepted\n");
        return 1;
    }
    return 0;
}

static int qwen_hello_mismatch_leader(void) {
    ds4_tp_identity id = qwen_identity(0, 5, 0, 0);
    ds4_tp *tp = qwen_create(0, &id);
    if (tp) {
        ds4_tp_free(tp);
        fprintf(stderr, "qwen-tx: mismatched leader was accepted\n");
        return 1;
    }
    return 0;
}

static int test_qwen_hello_mismatch(void) {
    g_qwen_port = QWEN_TX_PORT_BASE + 1;
    if (qwen_run_pair(qwen_hello_mismatch_worker,
                      qwen_hello_mismatch_leader) != 0) {
        fprintf(stderr, "qwen-tx: hello mismatch FAILED\n");
        return 1;
    }
    return 0;
}

static int qwen_hello_bad_abi_worker(void) {
    ds4_tp_identity id = qwen_identity(0, 0, 0, 0);
    id.qwen_mtp_abi = DS4_TP_QWEN_MTP_ABI_V1 + 1u;
    ds4_tp *tp = qwen_create(1, &id);
    if (tp) {
        ds4_tp_free(tp);
        fprintf(stderr, "qwen-tx: bad-ABI worker was accepted\n");
        return 1;
    }
    return 0;
}

static int qwen_hello_bad_abi_leader(void) {
    ds4_tp_identity id = qwen_identity(0, 0, 0, 0);
    ds4_tp *tp = qwen_create(0, &id);
    if (tp) {
        ds4_tp_free(tp);
        fprintf(stderr, "qwen-tx: bad-ABI leader was accepted\n");
        return 1;
    }
    return 0;
}

static int test_qwen_hello_bad_abi(void) {
    g_qwen_port = QWEN_TX_PORT_BASE + 2;
    if (qwen_run_pair(qwen_hello_bad_abi_worker,
                      qwen_hello_bad_abi_leader) != 0) {
        fprintf(stderr, "qwen-tx: hello bad ABI FAILED\n");
        return 1;
    }
    return 0;
}

/* -- happy path: 3 consecutive cycles with partial commits ---------- */

/* Commit callback: the worker must apply the retained prefix (or the c=0
 * abort) before COMMIT_ACK leaves.  The counter is checked after each
 * serve() run so a missing/extra callback is a hard failure. */
static uint32_t g_qwen_commit_calls;
static uint32_t g_qwen_commit_last_c;
static int qwen_worker_commit(void *ud, const ds4_tp_qwen_commit *commit,
                              char *err, size_t errlen) {
    (void)ud;
    (void)err;
    (void)errlen;
    g_qwen_commit_calls++;
    g_qwen_commit_last_c = commit->c;
    return 1;
}

static int qwen_worker_verify(void *ud, const ds4_tp_qwen_begin *begin,
                              ds4_tp_qwen_row *rows,
                              char *err, size_t errlen) {
    (void)ud;
    (void)err;
    (void)errlen;
    const int32_t vhalf = (int32_t)(QWEN_TEST_VOCAB / 2u);
    for (uint32_t i = 0; i < begin->m; i++) {
        rows[i].argmax =
            vhalf + 100 + (int32_t)begin->cycle * 10 + (int32_t)i;
        rows[i].value = 1.0f - 0.125f * (float)i;
    }
    return 1;
}

static int qwen_worker_serve(const ds4_tp_qwen_tx_cfg *cfg, uint32_t cycles,
                             int fail_verify, uint32_t expect_frontier) {
    ds4_tp_identity id = qwen_identity(0, 0, 0, 0);
    ds4_tp *tp = qwen_create(1, &id);
    if (!tp) return 1;
    ds4_tp_qwen_tx tx;
    ds4_tp_qwen_tx_init(&tx, cfg);
    g_qwen_commit_calls = 0;
    g_qwen_commit_last_c = UINT32_MAX;
    int rc = 0;
    for (uint32_t i = 0; i < cycles; i++) {
        char err[256] = "";
        uint32_t status = UINT32_MAX;
        if (!ds4_tp_qwen_worker_transaction(
                tp, &tx, fail_verify ? NULL : qwen_worker_verify,
                qwen_worker_commit, NULL, &status, err, sizeof(err))) {
            fprintf(stderr, "qwen-tx worker: transport failure in cycle %u: %s\n",
                    i + 1u, err);
            rc = 1;
            break;
        }
        if (status != DS4_TP_QWEN_STATUS_OK) {
            fprintf(stderr, "qwen-tx worker: cycle %u rejected status %u\n",
                    i + 1u, status);
            rc = 1;
            break;
        }
    }
    if (rc == 0 && g_qwen_commit_calls != cycles) {
        fprintf(stderr, "qwen-tx worker: commit callback calls=%u want %u\n",
                g_qwen_commit_calls, cycles);
        rc = 1;
    }
    if (rc == 0 && tx.cfg.committed_n != expect_frontier) {
        fprintf(stderr, "qwen-tx worker: committed_n=%u want %u\n",
                tx.cfg.committed_n, expect_frontier);
        rc = 1;
    }
    ds4_tp_free(tp);
    return rc;
}

static int qwen_happy_worker(void) {
    ds4_tp_qwen_tx_cfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.session_id = QWEN_TEST_SESSION;
    cfg.max_m = DS4_TP_QWEN_VERIFY_MAX_ROWS;
    cfg.n_vocab = QWEN_TEST_VOCAB;
    cfg.supported_modes = 1u;
    cfg.supported_policies =
        DS4_TP_QWEN_POLICY_MASK(DS4_TP_QWEN_POLICY_EXACT_M1);
    cfg.vocab_split = 1;
    cfg.committed_n = QWEN_TEST_N;
    return qwen_worker_serve(&cfg, 3u, 0, QWEN_TEST_N + 3u);
}

static int qwen_happy_leader(void) {
    ds4_tp_identity id = qwen_identity(0, 0, 0, 0);
    ds4_tp *tp = qwen_create(0, &id);
    if (!tp) return 1;
    ds4_tp_qwen_tx_cfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.session_id = QWEN_TEST_SESSION;
    cfg.max_m = DS4_TP_QWEN_VERIFY_MAX_ROWS;
    cfg.n_vocab = QWEN_TEST_VOCAB;
    cfg.supported_modes = 1u;
    cfg.supported_policies =
        DS4_TP_QWEN_POLICY_MASK(DS4_TP_QWEN_POLICY_EXACT_M1);
    cfg.vocab_split = 1;
    cfg.committed_n = QWEN_TEST_N;
    ds4_tp_qwen_tx tx;
    ds4_tp_qwen_tx_init(&tx, &cfg);

    ds4_tp_qwen_big_gate_stats gates_before, gates_after;
    ds4_tp_qwen_big_gate_stats_get(tp, &gates_before);

    /* cycle, n, m, c, disposition */
    const struct {
        uint32_t cycle, n, m, c, disposition;
    } plan[] = {
        {1u, QWEN_TEST_N, 2u, 2u, 0u},
        {2u, QWEN_TEST_N + 2u, 3u, 1u, DS4_TP_QWEN_DISPOSITION_STOP},
        {3u, QWEN_TEST_N + 3u, 2u, 0u, DS4_TP_QWEN_DISPOSITION_ABORT},
    };
    double total_ms = 0.0;
    int rc = 0;
    for (size_t i = 0; i < sizeof(plan) / sizeof(plan[0]); i++) {
        const uint32_t m = plan[i].m;
        int32_t tokens[DS4_TP_QWEN_VERIFY_MAX_ROWS] = {0};
        for (uint32_t j = 0; j < m; j++) {
            tokens[j] = 50 + (int32_t)plan[i].cycle * 10 + (int32_t)j;
        }
        const double t0 = tx_now_ms();
        ds4_tp_qwen_ready ready;
        memset(&ready, 0, sizeof(ready));
        if (!ds4_tp_qwen_leader_begin(
                tp, &tx, plan[i].cycle, plan[i].n, m, tokens, 0u,
                DS4_TP_QWEN_POLICY_EXACT_M1, UINT64_C(0xf00dfeed), &ready,
                NULL, 0) ||
            ready.status != DS4_TP_QWEN_STATUS_OK ||
            ready.max_m != DS4_TP_QWEN_VERIFY_MAX_ROWS) {
            fprintf(stderr, "qwen-tx: cycle %u not READY (status %u)\n",
                    plan[i].cycle, ready.status);
            rc = 1;
            break;
        }
        ds4_tp_qwen_result result;
        if (!ds4_tp_qwen_leader_result(tp, &tx, &result, NULL, 0) ||
            (result.flags & DS4_TP_QWEN_RESULT_FLAG_ERROR) ||
            result.count != m) {
            fprintf(stderr, "qwen-tx: cycle %u bad result (count %u)\n",
                    plan[i].cycle, result.count);
            rc = 1;
            break;
        }
        for (uint32_t j = 0; j < result.count; j++) {
            if (result.rows[j].argmax <
                    (int32_t)(QWEN_TEST_VOCAB / 2u) ||
                result.rows[j].argmax >= (int32_t)QWEN_TEST_VOCAB) {
                fprintf(stderr, "qwen-tx: cycle %u row %u argmax %d out of "
                        "peer half\n", plan[i].cycle, j,
                        result.rows[j].argmax);
                rc = 1;
            }
        }
        if (rc) break;
        ds4_tp_qwen_ack ack;
        memset(&ack, 0, sizeof(ack));
        if (!ds4_tp_qwen_leader_commit(
                tp, &tx, plan[i].c, plan[i].disposition, 0, 0u, &ack,
                NULL, 0) ||
            ack.status != DS4_TP_QWEN_STATUS_OK || ack.c != plan[i].c) {
            fprintf(stderr, "qwen-tx: cycle %u commit rejected (status %u)\n",
                    plan[i].cycle, ack.status);
            rc = 1;
            break;
        }
        total_ms += tx_now_ms() - t0;
        if (tx.cfg.committed_n != plan[i].n + plan[i].c) {
            fprintf(stderr, "qwen-tx: cycle %u frontier %u want %u\n",
                    plan[i].cycle, tx.cfg.committed_n,
                    plan[i].n + plan[i].c);
            rc = 1;
            break;
        }
    }
    ds4_tp_qwen_big_gate_stats_get(tp, &gates_after);
    if (gates_before.fast_gates != gates_after.fast_gates ||
        gates_before.bulk_gates != gates_after.bulk_gates ||
        gates_before.tcp_gates != gates_after.tcp_gates) {
        fprintf(stderr, "qwen-tx: transport emitted data-plane gates\n");
        rc = 1;
    }
    if (rc == 0) {
        fprintf(stderr,
                "qwen-tx: happy cycles=3 tgates=%llu avg_ms=%.3f frontier=%u\n",
                (unsigned long long)gates_after.fast_gates,
                total_ms / 3.0, tx.cfg.committed_n);
    }
    ds4_tp_free(tp);
    return rc;
}

static int test_qwen_tx_happy(void) {
    g_qwen_port = QWEN_TX_PORT_BASE + 3;
    if (qwen_run_pair(qwen_happy_worker, qwen_happy_leader) != 0) {
        fprintf(stderr, "qwen-tx: happy path FAILED\n");
        return 1;
    }
    return 0;
}

/* -- mid-gate error: error RESULT then an explicit ABORT commit ------- */

static int qwen_error_worker(void) {
    ds4_tp_qwen_tx_cfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.session_id = QWEN_TEST_SESSION;
    cfg.max_m = DS4_TP_QWEN_VERIFY_MAX_ROWS;
    cfg.n_vocab = QWEN_TEST_VOCAB;
    cfg.supported_modes = 1u;
    cfg.supported_policies =
        DS4_TP_QWEN_POLICY_MASK(DS4_TP_QWEN_POLICY_EXACT_M1);
    cfg.vocab_split = 1;
    cfg.committed_n = QWEN_TEST_N;
    return qwen_worker_serve(&cfg, 1u, 1, QWEN_TEST_N);
}

static int qwen_error_leader(void) {
    ds4_tp_identity id = qwen_identity(0, 0, 0, 0);
    ds4_tp *tp = qwen_create(0, &id);
    if (!tp) return 1;
    ds4_tp_qwen_tx_cfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.session_id = QWEN_TEST_SESSION;
    cfg.max_m = DS4_TP_QWEN_VERIFY_MAX_ROWS;
    cfg.n_vocab = QWEN_TEST_VOCAB;
    cfg.supported_modes = 1u;
    cfg.supported_policies =
        DS4_TP_QWEN_POLICY_MASK(DS4_TP_QWEN_POLICY_EXACT_M1);
    cfg.vocab_split = 1;
    cfg.committed_n = QWEN_TEST_N;
    ds4_tp_qwen_tx tx;
    ds4_tp_qwen_tx_init(&tx, &cfg);

    int32_t tokens[2] = {7, 8};
    ds4_tp_qwen_ready ready;
    memset(&ready, 0, sizeof(ready));
    int rc = 0;
    if (!ds4_tp_qwen_leader_begin(tp, &tx, 1u, QWEN_TEST_N, 2u, tokens, 0u,
                                  DS4_TP_QWEN_POLICY_EXACT_M1, 0, &ready,
                                  NULL, 0) ||
        ready.status != DS4_TP_QWEN_STATUS_OK) {
        rc = 1;
    }
    ds4_tp_qwen_result result;
    memset(&result, 0, sizeof(result));
    if (rc == 0 &&
        (!ds4_tp_qwen_leader_result(tp, &tx, &result, NULL, 0) ||
         !(result.flags & DS4_TP_QWEN_RESULT_FLAG_ERROR) ||
         result.count != 0u)) {
        fprintf(stderr, "qwen-tx: expected an error RESULT\n");
        rc = 1;
    }
    ds4_tp_qwen_ack ack;
    memset(&ack, 0, sizeof(ack));
    if (rc == 0 &&
        (!ds4_tp_qwen_leader_commit(
                tp, &tx, 0u, DS4_TP_QWEN_DISPOSITION_ABORT, 0, 0u, &ack,
                NULL, 0) ||
         ack.status != DS4_TP_QWEN_STATUS_OK)) {
        fprintf(stderr, "qwen-tx: abort commit not acknowledged\n");
        rc = 1;
    }
    if (rc == 0 && tx.cfg.committed_n != QWEN_TEST_N) {
        fprintf(stderr, "qwen-tx: abort moved the frontier to %u\n",
                tx.cfg.committed_n);
        rc = 1;
    }
    if (rc == 0) fprintf(stderr, "qwen-tx: mid-gate error abort ok\n");
    ds4_tp_free(tp);
    return rc;
}

static int test_qwen_tx_mid_gate_error(void) {
    g_qwen_port = QWEN_TX_PORT_BASE + 4;
    if (qwen_run_pair(qwen_error_worker, qwen_error_leader) != 0) {
        fprintf(stderr, "qwen-tx: mid-gate error FAILED\n");
        return 1;
    }
    return 0;
}

/* -- pure validation matrix (no IPC) ---------------------------------- */

static ds4_tp_qwen_tx_cfg qwen_validation_cfg(void) {
    ds4_tp_qwen_tx_cfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.session_id = QWEN_TEST_SESSION;
    cfg.max_m = DS4_TP_QWEN_VERIFY_MAX_ROWS;
    cfg.n_vocab = 1000u;
    cfg.supported_modes = 1u;
    cfg.supported_policies =
        DS4_TP_QWEN_POLICY_MASK(DS4_TP_QWEN_POLICY_EXACT_M1);
    cfg.vocab_split = 1;
    cfg.committed_n = 10u;
    return cfg;
}

static int expect_status(const char *what, uint32_t got, uint32_t want) {
    if (got == want) return 1;
    fprintf(stderr, "qwen-tx validation: %s status=%u want=%u\n", what, got,
            want);
    return 0;
}

static int test_qwen_tx_validation(void) {
    const ds4_tp_qwen_tx_cfg cfg = qwen_validation_cfg();
    ds4_tp_qwen_tx tx;
    ds4_tp_qwen_tx_init(&tx, &cfg);
    int rc = 0;

    ds4_tp_qwen_begin b;
    memset(&b, 0, sizeof(b));
    b.session_id = QWEN_TEST_SESSION;
    b.abi = DS4_TP_QWEN_MTP_ABI_V1;
    b.cycle = 1u;
    b.n = 10u;
    b.m = 2u;
    b.mode = 0u;
    b.policy = DS4_TP_QWEN_POLICY_EXACT_M1;
    b.predictor_fingerprint = UINT64_C(0x1234);
    b.tokens[0] = 5;
    b.tokens[1] = 6;

    rc |= !expect_status("valid begin",
                         ds4_tp_qwen_validate_begin(&tx, &b),
                         DS4_TP_QWEN_STATUS_OK);

    ds4_tp_qwen_begin bad = b;
    bad.abi = DS4_TP_QWEN_MTP_ABI_V1 + 1u;
    rc |= !expect_status("abi", ds4_tp_qwen_validate_begin(&tx, &bad),
                         DS4_TP_QWEN_STATUS_ERR_ABI);
    bad = b;
    bad.session_id = QWEN_TEST_SESSION + 1u;
    rc |= !expect_status("session", ds4_tp_qwen_validate_begin(&tx, &bad),
                         DS4_TP_QWEN_STATUS_ERR_STATE);
    bad = b;
    bad.flags = 1u;
    rc |= !expect_status("flags", ds4_tp_qwen_validate_begin(&tx, &bad),
                         DS4_TP_QWEN_STATUS_ERR_ABI);
    bad = b;
    bad.m = 1u;
    rc |= !expect_status("m low", ds4_tp_qwen_validate_begin(&tx, &bad),
                         DS4_TP_QWEN_STATUS_ERR_M);
    bad = b;
    bad.m = 6u;
    rc |= !expect_status("m high", ds4_tp_qwen_validate_begin(&tx, &bad),
                         DS4_TP_QWEN_STATUS_ERR_M);
    bad = b;
    bad.n = 11u;
    rc |= !expect_status("n", ds4_tp_qwen_validate_begin(&tx, &bad),
                         DS4_TP_QWEN_STATUS_ERR_N);
    bad = b;
    bad.cycle = 0u;
    rc |= !expect_status("cycle zero", ds4_tp_qwen_validate_begin(&tx, &bad),
                         DS4_TP_QWEN_STATUS_ERR_STATE);
    bad = b;
    bad.mode = 1u;
    rc |= !expect_status("mode", ds4_tp_qwen_validate_begin(&tx, &bad),
                         DS4_TP_QWEN_STATUS_ERR_MODE);
    bad = b;
    bad.policy = DS4_TP_QWEN_POLICY_BAND_HC_PLE;
    rc |= !expect_status("policy", ds4_tp_qwen_validate_begin(&tx, &bad),
                         DS4_TP_QWEN_STATUS_ERR_POLICY);
    bad = b;
    bad.tokens[1] = 1000;
    rc |= !expect_status("token", ds4_tp_qwen_validate_begin(&tx, &bad),
                         DS4_TP_QWEN_STATUS_ERR_TOKEN);

    /* Stale and busy begins: simulate an accepted cycle 1. */
    tx.active = 1u;
    tx.last_cycle = 1u;
    tx.req = b;
    rc |= !expect_status("busy", ds4_tp_qwen_validate_begin(&tx, &b),
                         DS4_TP_QWEN_STATUS_ERR_BUSY);
    tx.active = 0u;
    bad = b;
    bad.cycle = 1u;
    rc |= !expect_status("stale cycle", ds4_tp_qwen_validate_begin(&tx, &bad),
                         DS4_TP_QWEN_STATUS_ERR_STATE);
    tx.predictor_fingerprint = UINT64_C(0x1234);
    tx.predictor_fingerprint_set = 1u;
    bad = b;
    bad.cycle = 2u;
    bad.predictor_fingerprint = UINT64_C(0x9999);
    rc |= !expect_status("fingerprint change",
                         ds4_tp_qwen_validate_begin(&tx, &bad),
                         DS4_TP_QWEN_STATUS_ERR_STATE);

    /* Commit validation on an open cycle 1. */
    tx.active = 1u;
    tx.last_cycle = 1u;
    tx.req = b;
    ds4_tp_qwen_commit cm;
    memset(&cm, 0, sizeof(cm));
    cm.session_id = QWEN_TEST_SESSION;
    cm.abi = DS4_TP_QWEN_MTP_ABI_V1;
    cm.cycle = 1u;
    cm.n = 10u;
    cm.m = 2u;
    cm.c = 2u;
    rc |= !expect_status("valid commit",
                         ds4_tp_qwen_validate_commit(&tx, &cm),
                         DS4_TP_QWEN_STATUS_OK);
    cm.c = 3u;
    rc |= !expect_status("c high", ds4_tp_qwen_validate_commit(&tx, &cm),
                         DS4_TP_QWEN_STATUS_ERR_C);
    cm.c = 2u;
    cm.disposition = 0x80u;
    rc |= !expect_status("disposition bits",
                         ds4_tp_qwen_validate_commit(&tx, &cm),
                         DS4_TP_QWEN_STATUS_ERR_DISPOSITION);
    cm.disposition = DS4_TP_QWEN_DISPOSITION_ABORT;
    rc |= !expect_status("abort with c",
                         ds4_tp_qwen_validate_commit(&tx, &cm),
                         DS4_TP_QWEN_STATUS_ERR_DISPOSITION);
    cm.c = 0u;
    cm.disposition = DS4_TP_QWEN_DISPOSITION_ABORT;
    rc |= !expect_status("valid abort",
                         ds4_tp_qwen_validate_commit(&tx, &cm),
                         DS4_TP_QWEN_STATUS_OK);
    cm.disposition = DS4_TP_QWEN_DISPOSITION_PENDING;
    cm.pending_valid = 0u;
    rc |= !expect_status("pending without flag",
                         ds4_tp_qwen_validate_commit(&tx, &cm),
                         DS4_TP_QWEN_STATUS_ERR_DISPOSITION);
    cm.pending_valid = 1u;
    cm.pending_token = 1000;
    rc |= !expect_status("pending token",
                         ds4_tp_qwen_validate_commit(&tx, &cm),
                         DS4_TP_QWEN_STATUS_ERR_DISPOSITION);
    cm.pending_token = 7;
    cm.pending_valid = 2u;
    rc |= !expect_status("pending validity",
                         ds4_tp_qwen_validate_commit(&tx, &cm),
                         DS4_TP_QWEN_STATUS_ERR_DISPOSITION);
    cm.pending_valid = 0u;
    cm.disposition = 0u;
    cm.cycle = 2u;
    rc |= !expect_status("stale commit",
                         ds4_tp_qwen_validate_commit(&tx, &cm),
                         DS4_TP_QWEN_STATUS_ERR_STATE);

    tx.active = 0u;
    cm.cycle = 1u;
    rc |= !expect_status("duplicate commit",
                         ds4_tp_qwen_validate_commit(&tx, &cm),
                         DS4_TP_QWEN_STATUS_ERR_STATE);

    if (rc == 0) fprintf(stderr, "qwen-tx validation: matrix ok\n");
    return rc;
}

int main(void) {
    int rc = 0;
    if (test_qwen_fast_fragment_helpers() != 0) rc = 1;
    if (test_v13_peer_rejected() != 0) rc = 1;
    if (test_legacy_verify_step() != 0) rc = 1;
    if (test_dspark_prefix_commit() != 0) rc = 1;
    if (test_dspark_rollback_no_cap() != 0) rc = 1;
    if (test_qwen_hello_ok() != 0) rc = 1;
    if (test_qwen_hello_mismatch() != 0) rc = 1;
    if (test_qwen_hello_bad_abi() != 0) rc = 1;
    if (test_qwen_tx_happy() != 0) rc = 1;
    if (test_qwen_tx_mid_gate_error() != 0) rc = 1;
    if (test_qwen_tx_validation() != 0) rc = 1;
    if (rc == 0) {
        fprintf(stderr,
                "verify-protocol: ALL OK (TCP framing, no model, no GPU)\n");
    }
    return rc;
}
