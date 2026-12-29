/* Tensor-parallel transport and lockstep protocol.  See ds4_tp.h and
 * misc/METAL_TENSOR_PARALLELISM.md for the design.
 *
 * Wire notes: both ranks are identical Apple Silicon machines by
 * definition, so the wire format is host little-endian; the hello magic
 * doubles as a byte-order check.  The control socket is a plain blocking
 * TCP stream carrying framed commands.  Gate traffic goes over RDMA
 * (Thunderbolt UC queue pair, two-sided send/recv — see the driver quirks
 * note at ds4_tp_rdma) or over a dedicated full-duplex TCP socket at 16KB
 * per direction as the fallback. */

#include <errno.h>
#include <emmintrin.h>   /* _mm_clflush: TCP-recv data must reach the L2 */
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <netdb.h>
#include <stdarg.h>
#include <sys/uio.h>
#include <poll.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "ds4_tp.h"
#include "ds4_tp_wire.h"

/* Optional Vulkan-side gate audit callback.  The transport library is also
 * built by GPU-free tests, so keep this weak and completely inert there. */
extern void ds4_gpu_tp_audit_mark(int phase) __attribute__((weak));
extern void ds4_gpu_tp_audit_mark_at(int phase, double ms)
    __attribute__((weak));
static void tp_audit_mark(int phase) {
    if (ds4_gpu_tp_audit_mark) ds4_gpu_tp_audit_mark(phase);
}
static void tp_audit_mark_at(int phase, double ms) {
    if (ds4_gpu_tp_audit_mark_at) ds4_gpu_tp_audit_mark_at(phase, ms);
}
/* Mirrors ds4_gpu.h ds4_tp_audit_phase (the transport file stays GPU-free,
 * so the few Phase-1b numbers it stamps are repeated here). */
enum {
    TP_AUDIT_T8_POST_BEGIN = 8,
    TP_AUDIT_T9_POST_RETURN = 9,
    TP_AUDIT_T10_PEER_RECV = 10,
    TP_AUDIT_T9B_SEND_CQ = 21,
    TP_AUDIT_T10B_COPY_OUT_DONE = 22,
    TP_AUDIT_T7A_FAST_ENTRY = 24,
    TP_AUDIT_T7B_RING_READY = 25,
    TP_AUDIT_T7C_STAGE_READY = 26,
    TP_AUDIT_T10C_IO_PRINT_DONE = 27,
};

#if defined(__SSE4_1__)
#include <smmintrin.h>
#define DS4_TP_HAVE_WC_STREAM 1
#endif

/* The GPU partials handed to the transport live in host-visible GTT memory
 * that RADV maps write-combined, so a plain memcpy reads them with ordinary
 * loads: one stalled WC transaction per line (~0.4 GB/s measured by the
 * T7B->T7C gate-audit phase).  MOVNTDQA is the streaming load defined for
 * WC memory; it fetches whole lines and restores memcpy-class throughput.
 * Opt-in during validation: DS4_TP_WC_STAGE=1 enables it, unset/0 keeps the
 * byte-identical memcpy (explicit rollback). */
static void tp_stage_copy_tx(void *dst, const void *src, size_t bytes) {
#ifdef DS4_TP_HAVE_WC_STREAM
    static int wc_stage = -1;
    if (wc_stage < 0) {
        /* Promoted to the Qwen fast-gate default (2026-09-17, E4d/Phase
         * 1b): the WC streaming read is byte-identical and removes ~23 us
         * per gate.  DS4_TP_WC_STAGE=0/false/off/no restores the plain
         * memcpy for rollback/A-B. */
        const char *e = getenv("DS4_TP_WC_STAGE");
        if (!e || !e[0]) {
            wc_stage = 1;
        } else {
            wc_stage = strcmp(e, "0") != 0 &&
                       strcasecmp(e, "false") != 0 &&
                       strcasecmp(e, "off") != 0 &&
                       strcasecmp(e, "no") != 0;
        }
    }
    if (wc_stage) {
        uint8_t *d = (uint8_t *)dst;
        const uint8_t *s = (const uint8_t *)src;
        size_t head = (size_t)((uintptr_t)s & 15u);
        if (head) {
            head = 16u - head;
            if (head > bytes) head = bytes;
            memcpy(d, s, head);
            d += head; s += head; bytes -= head;
        }
        while (bytes >= 64u) {
            const __m128i a =
                _mm_stream_load_si128((const __m128i *)(s + 0));
            const __m128i b =
                _mm_stream_load_si128((const __m128i *)(s + 16));
            const __m128i c =
                _mm_stream_load_si128((const __m128i *)(s + 32));
            const __m128i e =
                _mm_stream_load_si128((const __m128i *)(s + 48));
            _mm_storeu_si128((__m128i *)(d + 0), a);
            _mm_storeu_si128((__m128i *)(d + 16), b);
            _mm_storeu_si128((__m128i *)(d + 32), c);
            _mm_storeu_si128((__m128i *)(d + 48), e);
            s += 64; d += 64; bytes -= 64;
        }
        while (bytes >= 16u) {
            const __m128i a = _mm_stream_load_si128((const __m128i *)s);
            _mm_storeu_si128((__m128i *)d, a);
            s += 16; d += 16; bytes -= 16;
        }
        if (bytes) memcpy(d, s, bytes);
        return;
    }
#endif
    memcpy(dst, src, bytes);
}

/* P0-1 (AUDIT-2026-09-28 §9): big-gate send staging.  The prefill payloads
 * are read out of host-visible GTT memory that RADV maps write-combined,
 * and the plain memcpy showed a bimodal 39 ms / 1.7-1.8 s per F1024 chunk
 * on the leader for the same 1.07 GB.  The Qwen fast gate already reads
 * WC memory with the MOVNTDQA streaming path above (tp_stage_copy_tx);
 * this wrapper reuses it for the DeepSeek prefill send copy.  A/B ABBA
 * (6+6 runs F1024 65/35): OFF had one 65,24 t/s run with send=1743,8 ms;
 * ON stayed at 72,79-72,97 t/s with send=34,0-34,9 ms (no slow mode).
 * PROMOVIDO default ON; kill switch DS4_TP_BIG_STAGE_STREAM=0 restores
 * the plain memcpy (DS4_TP_WC_STAGE=0 inside tp_stage_copy_tx também). */
static void tp_big_stage_copy_tx(void *dst, const void *src, size_t bytes) {
    static int stream = -1;
    if (stream < 0) {
        const char *e = getenv("DS4_TP_BIG_STAGE_STREAM");
        stream = !(e && e[0] == '0' && e[1] == '\0');
    }
    if (stream) tp_stage_copy_tx(dst, src, bytes);
    else memcpy(dst, src, bytes);
}

#if defined(__has_include)
#if __has_include(<infiniband/verbs.h>)
#include <infiniband/verbs.h>
#include <dlfcn.h>
#define DS4_TP_HAVE_VERBS 1
#endif
#endif

#define DS4_TP_MAGIC UINT32_C(0x44533454) /* "DS4T" */
#define DS4_TP_BATCH_MAGIC UINT32_C(0x44533442) /* "DS4B" */
/* v11 (2026-09-18): Qwen MTP EP transaction transport ABI (phase 7a).
 * The fixed hello gains the Qwen verify ABI/capability/policy fields and
 * the negotiated FAST limit snapshot, so a pre-7a peer is rejected before
 * any GPU work instead of being accepted into the new BEGIN_VERIFY family.
 * v10 (2026-09-05): Qwen TP-EP contract identity (family, partition ABI,
 * structural model hash, world/verify limits and output policy) is part of
 * the fixed hello. A mixed pair aborts at the version check rather than
 * silently treating a Qwen sharded map as the legacy full-expert graph. v9
 * already carried backend and fast-status negotiation; v10 extends the fixed
 * hello and gate key without changing the legacy data semantics. */
/* ABORT byte value on the data_fd: a failed RDMA round announces itself
 * with this byte (2) BEFORE its status byte, so the peer can bail its
 * round wait early. Status bytes are 0/1, so 2 is unambiguous. */
#define DS4_TP_RDMA_ABORT 2

/* Default gate timeout is generous: the first gate after a sync waits for
 * the peer's whole (possibly cold page cache) prefill. */
#define DS4_TP_DEFAULT_TIMEOUT_SEC 300
/* Gate-exchange deadline (seconds): the release word must land LONG before
 * the amdgpu watchdog (lockup_timeout=60000 on the leader) or a failed
 * exchange hangs the ring and kills the display session (§7.18). The wire
 * exchange itself takes us-ms; 20 s is a 1000x margin. Dials keep the
 * 300 s timeout. DS4_TP_GATE_TIMEOUT env overrides (test harness).
 * 43 s default (pair runs 25-26): the first-touch of a node's newly
 * reached model pages can stall the peer's exchange for 40+ s (the
 * worker's layer-16 ratio-128 first-touch took ~42 s while the leader
 * waited); the exchange deadline (gate + status = 58 s) must cover the
 * arrival timeout (60 s) minus the header slack. */
#define DS4_TP_GATE_TIMEOUT_SEC 43

/* Status-sync deadline (seconds): the two-phase RDMA->TCP fallback sync
 * must complete within the exchange total (gate timeout + status timeout
 * = 35 s) which is anchored at the exchange start and must stay below the
 * GPU spin bound (40 s default) — a gate either completes with correct
 * data or fails cleanly, never corrupts (§7.20-§7.21). DS4_TP_STATUS_TIMEOUT
 * env overrides (test harness). */
#define DS4_TP_STATUS_TIMEOUT_SEC 15

typedef struct {
    uint32_t magic;
    uint32_t type;
    uint32_t bytes;
} ds4_tp_frame_header;

typedef struct {
    uint32_t magic;      /* also detects byte-order mismatch */
    uint32_t version;
    uint32_t role;
    uint32_t rdma_ok;    /* this side has a usable verbs device */
    uint64_t gguf_bytes;
    uint32_t model_id;
    uint32_t n_layer;
    uint32_t n_embd;
    uint32_t n_vocab;
    uint32_t quant_bits;
    uint32_t ctx_size;
    uint32_t gate_slot_start;
    uint32_t gate_slot_step;
    uint32_t gates_per_token;
    /* Leader-owned expert-id percent (Phase 6.2 unbalanced split). 0 = the
     * 50/50 default. Both sides must agree or the pair aborts. */
    uint32_t expert_percent;
    /* Wire-encoded backend identity: ds4_tp_identity.backend. */
    uint32_t backend;
    uint32_t model_family;
    uint32_t partition_abi;
    uint64_t model_identity_hash;
    uint32_t world_size;
    uint32_t max_verify_rows;
    uint32_t tp_contract;
    uint32_t vocab_split;
    /* A13: continuation chunk cap (see ds4_tp_identity). */
    uint32_t continuation_cap;
    /* Qwen MTP verify ABI + capability negotiation (phase 7a).  Zero for
     * non-Qwen families; the Qwen contract check requires the exact ABI,
     * an identical capability/policy set and the same FAST limit snapshot. */
    uint32_t qwen_mtp_abi;
    uint32_t qwen_verify_caps;
    uint32_t qwen_verify_policies;
    uint32_t qwen_max_m;
    /* A03: DSpark verify-commit capabilities (DeepSeek only; 0 = Qwen). */
    uint32_t dspark_caps;
    uint32_t qwen_fast_rows;
    uint32_t qwen_fast_ring;
    /* AUDIT-2026-10-10 §5 Q2: messages per fast gate (1 or 2). */
    uint32_t qwen_fast_frags;
    /* Transport-optimization negotiation bits (DS4_TP_HELLO_*). Both
     * sides must set a bit for its protocol to be active. */
    uint32_t flags;
} ds4_tp_hello_fixed;

static bool tp_hello_contract_valid(const ds4_tp_hello_fixed *h) {
    if (!h) return false;
    if (h->model_family == DS4_TP_MODEL_FAMILY_QWEN4_EXP) {
        /* vocab_split 0 (replicated head) and 1 (split output head) are
         * both valid; the identity equality check below still requires the
         * two ranks to agree, so a one-sided env aborts.  The Qwen MTP EP
         * transport requires the exact phase-7a ABI and the target-verify
         * capability; pre-7a peers cannot pass the version check anyway. */
        return h->world_size == 2u &&
               h->partition_abi == DS4_TP_PARTITION_ABI_QWEN_CONTIGUOUS_V1 &&
               h->tp_contract == DS4_TP_CONTRACT_QWEN_TP_EP_V1 &&
               h->vocab_split <= 1u &&
               h->qwen_mtp_abi == DS4_TP_QWEN_MTP_ABI_V1 &&
               h->qwen_max_m >= 2u &&
               h->qwen_max_m <= DS4_TP_QWEN_VERIFY_MAX_ROWS &&
               h->max_verify_rows >= h->qwen_max_m &&
               (h->qwen_verify_caps & DS4_TP_QWEN_CAP_TARGET_VERIFY) != 0u &&
               (h->qwen_verify_caps & DS4_TP_QWEN_CAP_PREFIX_BANKS) != 0u &&
               (h->qwen_verify_caps & DS4_TP_QWEN_CAP_KV_APPEND) != 0u &&
               (h->qwen_verify_policies &
                    DS4_TP_QWEN_POLICY_MASK(DS4_TP_QWEN_POLICY_EXACT_M1)) != 0u &&
               h->n_layer != 0u && h->n_embd != 0u && h->n_vocab != 0u &&
               h->gate_slot_start == DS4_TP_GATE_FFN &&
               h->gate_slot_step == DS4_TP_GATES_PER_LAYER &&
               h->gates_per_token == h->n_layer &&
               h->max_verify_rows != 0u &&
               h->max_verify_rows <= DS4_TP_BATCH_MAX_ROWS;
    }
    return true;
}

/* Hello negotiation bit: fast-status protocol (AUDIT-2026-08-17 F1/F2).
 * A successful RDMA round skips the TCP status sync entirely (F1, RC QP)
 * or collapses it to 1 RTT (F2, UC); a failed round announces with the
 * ABORT byte and both sides run the current 4-message sync + TCP
 * fallback. DS4_TP_RDMA_PIGGYBACK=0 forces it off (bring-up safety
 * net); the pair always runs identical binaries, so the version-8
 * gate above is what actually protects a mixed pair. */
#define DS4_TP_HELLO_RDMA_FAST_STATUS (1u << 0)
/* Qwen-only experimental gate framing.  This bit is deliberately separate
 * from the model-agnostic fast-status negotiation: DeepSeek must continue
 * to use its established row-gate protocol even when RDMA is active. */
#define DS4_TP_HELLO_QWEN_FAST_GATE  (1u << 1)
/* AUDIT-2026-09-13 A6: the Qwen ATTN dense split changes the gate schedule
 * (one extra ATTN gate per attention layer).  Both ranks must agree before
 * the first exchange; a mismatch is rejected at hello instead of desyncing
 * the pair mid-prefill. */
#define DS4_TP_HELLO_QWEN_ATTN_SPLIT (1u << 2)
/* Same contract for the GDN dense split (ssm_out Q6_K k-window + one gate
 * per GDN layer/chunk): an asymmetric env would desync the pair, so the
 * hello rejects it before the first prefill chunk. */
#define DS4_TP_HELLO_QWEN_GDN_SPLIT  (1u << 3)
/* AUDIT-2026-09-14 A8/P0: the shared-expert split rides the existing FFN
 * gate (no extra slot, no extra bytes), but a one-sided env still changes
 * numerics: rank 0 would halve its shared mid while the peer runs full.
 * Negotiate it like the dense splits so the pair fails fast at hello.
 * Qwen-only: DeepSeek never sets this bit (model_family gate below), so
 * its established TP-EP handshake is bit-identical to before. */
#define DS4_TP_HELLO_QWEN_SHARED_SPLIT (1u << 4)
/* AUDIT-2026-09-14 §7.1/P2: integral-TP mode selectors (Qwen-only).
 * Defaults (bits clear) reproduce production: EP + replicated dense +
 * replicated HC.  Non-default modes are negotiated here (mismatch aborts)
 * and then rejected loudly at engine init until their delivery lands —
 * never a silent fallback.  DeepSeek never sets these bits. */
#define DS4_TP_HELLO_QWEN_EXPERT_TP   (1u << 5)
#define DS4_TP_HELLO_QWEN_DENSE_HEADS (1u << 6)
#define DS4_TP_HELLO_QWEN_HC_DISTRIBUTED (1u << 7)

typedef struct {
    uint64_t slab_base;
    uint32_t rkey;
    uint32_t qpn;
    uint32_t psn;
    uint32_t mtu;
    uint16_t lid;
    uint8_t gid[16];
    uint8_t link_layer;
} ds4_tp_rdma_info;

/* TCP gate frames carry a small header so a desynchronized pair fails loudly
 * instead of silently mixing partials. */
#ifdef DS4_TP_HAVE_VERBS
/* librdma is loaded at runtime so builds and machines without the RDMA
 * stack (or with it disabled) fall back to TCP with no link-time cost.
 * ibv_post_send()/ibv_poll_cq() are header inlines over context->ops, so
 * only the setup entry points need dlsym. */
typedef struct {
    void *handle;
    struct ibv_device **(*get_device_list)(int *);
    void (*free_device_list)(struct ibv_device **);
    const char *(*get_device_name)(struct ibv_device *);
    struct ibv_context *(*open_device)(struct ibv_device *);
    int (*close_device)(struct ibv_context *);
    int (*query_device)(struct ibv_context *, struct ibv_device_attr *);
    int (*query_port)(struct ibv_context *, uint8_t, struct ibv_port_attr *);
    int (*query_gid)(struct ibv_context *, uint8_t, int, union ibv_gid *);
    struct ibv_pd *(*alloc_pd)(struct ibv_context *);
    int (*dealloc_pd)(struct ibv_pd *);
    struct ibv_mr *(*reg_mr)(struct ibv_pd *, void *, size_t, int);
    int (*dereg_mr)(struct ibv_mr *);
    struct ibv_cq *(*create_cq)(struct ibv_context *, int, void *, struct ibv_comp_channel *, int);
    int (*destroy_cq)(struct ibv_cq *);
    struct ibv_qp *(*create_qp)(struct ibv_pd *, struct ibv_qp_init_attr *);
    int (*destroy_qp)(struct ibv_qp *);
    int (*modify_qp)(struct ibv_qp *, struct ibv_qp_attr *, int);
} ds4_tp_verbs_api;

/* AppleThunderboltRDMA quirks (validated with scratchpad probes,
 * 2026-07-06): only UC queue pairs exist (RC/UD: ENOTSUP); RDMA WRITE work
 * requests are accepted but never execute, so the data plane is two-sided
 * SEND/RECV like Apple's own JACCL; messages above 16KB are not delivered;
 * RTR requires GRH addressing with the IPv4-mapped GID that appears only
 * once the Thunderbolt member interface has an IPv4 address of its own.
 * UC delivery is in-order and the gate sequence is globally deterministic
 * (86 gates per token, fixed order). After any initial bulk prefill, decode
 * keeps a receive window posted by sequence number: recv for seq s lands in
 * the slab in-slot (s-1) % slots and its completion IS the arrival signal. */
#define DS4_TP_RDMA_MAX_MSG 16384
#define DS4_TP_RDMA_RECV_WINDOW 16
#define DS4_TP_RDMA_BULK_SLOTS 64
#define DS4_TP_RDMA_BULK_WR_TAG (UINT64_C(1) << 63)
#define DS4_TP_RDMA_BULK_BYTES (DS4_TP_RDMA_BULK_SLOTS * DS4_TP_RDMA_MAX_MSG)
/* QP receive-queue / CQ sizing (AUDIT-2026-08-15-2node-code 3.2): the
 * decode window (RECV_WINDOW * chunks_per_gate <= 32) plus the pre-posted
 * first-round recvs (BULK_SLOTS) plus the next-round recvs posted ahead
 * (BULK_SLOTS, 3.6) must all fit in max_recv_wr. The old cap of 64 made
 * every prefill gate over 768 KiB fail its FIRST ibv_post_recv (ENOMEM:
 * only 48 bulk chunks left after the 16-window), silently, before the
 * status sync and without the TCP fallback. 1024/2048 covers 16 KiB
 * chunked payloads up to ~16 MiB (1024-token prefill chunks) with the
 * window + ahead-post headroom; the CQ must cover send + recv WRs. */
#define DS4_TP_RDMA_QP_RECV_WR 1024
#define DS4_TP_RDMA_CQ_SIZE 2048

typedef struct {
    ds4_tp_verbs_api api;
    struct ibv_context *ctx;
    struct ibv_pd *pd;
    struct ibv_cq *cq;
    struct ibv_qp *qp;
    struct ibv_mr *mr;
    struct ibv_port_attr port;
    union ibv_gid gid;
    int gid_index;
    uint32_t max_inline;
    bool rc_qp;               /* RC (retransmit) vs UC (Thunderbolt legacy) */
    bool peer_abort_seen;     /* F1: the peer's ABORT byte was consumed by
                                 a round check (suppresses our own ABORT so
                                 the sync stream stays balanced) */
    ds4_tp_rdma_info peer;
    uint32_t send_outstanding;  /* signaled sends not yet reaped */
    uint64_t recv_done;         /* highest gate seq whose recv completed */
    uint64_t bulk_recv_done;    /* monotonic bulk round recv completions */
    uint64_t last_gate_seq;     /* last real decode receive consumed */
    bool recv_window_active;    /* decode recvs are queued ahead */
    /* Qwen fast-gate receive ring.  The RC fast path pre-posts a small,
     * deterministic window so removing the TCP header barrier does not turn
     * every SEND into an RNR retry. */
    uint64_t qwen_fast_recv_posted_until;
    uint64_t qwen_fast_recv_done;
    uint32_t qwen_fast_ring_size;
    uint32_t qwen_fast_stride;   /* fixed slot stride: max header+payload */
    uint32_t qwen_fast_recv_len[16]; /* completed byte_len per ring slot */
    uint64_t fast_max_msg;       /* Qwen fast framing message cap */
    pthread_mutex_t post_lock;
} ds4_tp_rdma;

#endif

struct ds4_tp {
    ds4_tp_options opt;
    int rank;                   /* 0 leader, 1 worker */
    int control_fd;
    int data_fd;                /* TCP fallback, headers, and verify gates */
    bool rdma_active;
    bool rdma_fail_test;    /* DS4_TP_RDMA_FAIL=1: report a failed status
                               after a good round (fallback test hook) */
    bool rdma_fast_status;  /* negotiated fast-status protocol (F1/F2,
                               AUDIT-2026-08-17): skip/collapse the TCP
                               status sync on a successful round */
    bool qwen_fast_gate;    /* Qwen-only RDMA header+payload path; default
                               for Qwen RC, DS4_QWEN_RDMA_FAST_GATE=0 is
                               rollback; never selected by DeepSeek */
    uint32_t peer_ctx;
    uint32_t n_layer;
    uint32_t n_embd;
    uint64_t vec_bytes;
    uint32_t n_slots;
    /* Decode gate schedule (see ds4_tp_identity). */
    uint32_t gate_slot_start;
    uint32_t gate_slot_step;
    uint32_t gates_per_token;
    uint32_t model_family;
    /* A03: DSpark verify-commit capabilities advertised by the peer. */
    uint32_t dspark_caps_peer;
    uint64_t active_session_id;
    uint64_t epoch;
    uint64_t op_id;
    uint64_t gate_route_digest;
    uint64_t gate_proposal_id;
    uint8_t *slab;
    uint64_t slab_bytes;
    /* Slab regions, see ds4_tp.h layout comment. */
    uint64_t out_off;
    uint64_t in_off;
    uint64_t in_flags_off;
    uint64_t token_off;
    uint64_t out_flags_off;     /* local staging for RDMA flag writes */
    uint64_t gpu_flags_off;     /* GPU-written gate-ready flags (u32/slot) */
    uint64_t batch_out_off;     /* [layer][row] verify-block local partials */
    uint64_t batch_in_off;      /* [layer][row] verify-block peer partials */
    uint64_t timeout_sec;
    uint64_t gate_timeout_sec;
    atomic_bool failed;
    /* P1 observability (Qwen big-gate only; DeepSeek row/batch gates never
     * touch these).  Cumulative path selection for the prefill big-gate. */
    uint64_t qwen_big_fast_gates;
    uint64_t qwen_big_bulk_gates;
    uint64_t qwen_big_tcp_gates;
    uint64_t qwen_big_fast_bytes;
    uint64_t qwen_big_bulk_bytes;
    uint64_t qwen_big_tcp_bytes;
#ifdef DS4_TP_HAVE_VERBS
    ds4_tp_rdma rdma;
#endif
};

/* ------------------------------------------------------------------------
 * Small socket helpers (same conventions as ds4_distributed.c).
 * --------------------------------------------------------------------- */

static double tp_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static void tp_set_err(char *err, size_t errlen, const char *fmt, ...) {
    if (!err || !errlen) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
}

static int tp_write_full(int fd, const void *buf, size_t len) {
    const char *p = buf;
    while (len) {
#ifdef MSG_NOSIGNAL
        ssize_t w = send(fd, p, len, MSG_NOSIGNAL);
#else
        ssize_t w = send(fd, p, len, 0);
#endif
        if (w < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (w == 0) return 0;
        p += w;
        len -= (size_t)w;
    }
    return 1;
}

static int tp_read_full(int fd, void *buf, size_t len) {
    char *p = buf;
    while (len) {
        ssize_t r = read(fd, p, len);
        if (r < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (r == 0) return 0;
        p += r;
        len -= (size_t)r;
    }
    return 1;
}

/* Deadline-bounded socket I/O for the TCP fallback phases (§7.21): the
 * fallback's reads/writes must complete within the exchange deadline
 * (gate timeout + status timeout, anchored at the exchange start) or the
 * gate fails CLEANLY. Before 25108fd-adjacent hardening these were plain
 * blocking reads: with the peer's round still running (its own 20 s
 * timeout) a fast side's 15 s status-sync deadline expired first, it
 * bailed into the TCP payload while the slow side was still in its sync,
 * and the slow side's pending 1-byte status/ack reads consumed the fast
 * side's payload bytes — a 1-byte stream desync that shifted every
 * fallback chunk and fed the combine garbage (run 5: leader layer 18 /
 * worker layer 14 GPUVM faults). The absolute deadline keeps both sides
 * in the sync until both rounds are decided, so the fallback stays
 * symmetric and the ack protects the payload. */
static double tp_status_timeout_sec(void) {
    /* AUDIT-2026-08-17 (F4): cached — getenv is a linear environ scan and
     * this runs per gate. */
    static double v = -1.0;
    if (v < 0) {
        const char *tenv = getenv("DS4_TP_STATUS_TIMEOUT");
        v = tenv ? (double)atoi(tenv) : DS4_TP_STATUS_TIMEOUT_SEC;
    }
    return v;
}

/* AUDIT-2026-08-15-fase6-stream-ordered §5.2: the header handshake
 * timeout must scale with the gate arrival timeout (DS4_VK_TP_ARRIVAL_
 * TIMEOUT, default 60 s) — a healthy node must never beat its header
 * deadline before the slow peer had a chance to reach the gate or fail
 * on its own (run 27: the worker's 15 s header read gave up while the
 * leader was still 42 s from its arrival; the asymmetry alone killed
 * the pair even though the leader was ready to wait). Default: arrival
 * + 10 s. The header wait is CPU-side (the local GPU is idle), so the
 * amdgpu 60 s watchdog does not apply to it; the exchange deadline
 * (gate + status = 58 s) stays anchored AFTER the header handshake, so
 * the total worst case (header + exchange) is bounded by the two
 * timeouts, not by the watchdog. DS4_TP_HEADER_TIMEOUT overrides. */
static double ds4_tp_header_timeout(void) {
    /* AUDIT-2026-08-17 (F4): cached — per-gate in the big-gate path. */
    static double v = -1.0;
    if (v < 0) {
        const char *henv = getenv("DS4_TP_HEADER_TIMEOUT");
        if (henv) {
            v = (double)atoi(henv);
        } else {
            double arrival = 60.0;
            const char *aenv = getenv("DS4_VK_TP_ARRIVAL_TIMEOUT");
            if (aenv) arrival = (double)atoi(aenv);
            v = arrival + 10.0;
        }
    }
    return v;
}

/* AUDIT 3.9 / §7.23: the direct-link UC QP drops bulk chunks in bursts
 * (no PFC on the CX-4 pair), so a round that does not complete within a
 * few seconds is LOST, not slow — the round itself is wire-bound (1 MiB at
 * 2.8 GB/s ≈ 0.4 ms). Waiting out the whole exchange deadline (35 s) on a
 * lost chunk leaves the TCP fallback NO time and fails the gate cleanly
 * (observed on the pair: leader 10/11 recvs, round ate the deadline, TCP
 * fallback could not finish). Failing the round fast gives the fallback
 * ~30 s to carry the payload. DS4_TP_RDMA_ROUND_TIMEOUT overrides. */
static double tp_rdma_round_timeout_sec(void) {
    /* AUDIT-2026-08-17 (F4): cached — per round in the bulk path. */
    static double v = -1.0;
    if (v < 0) {
        const char *tenv = getenv("DS4_TP_RDMA_ROUND_TIMEOUT");
        v = tenv ? (double)atoi(tenv) : 5.0;
    }
    return v;
}

/* AUDIT-2026-08-17 (F4): DS4_TP_GATE_TRACE cached once per process (was
 * a getenv per gate in the row path and per big gate). */
static int tp_gate_trace(void) {
    static int v = -1;
    if (v < 0) v = getenv("DS4_TP_GATE_TRACE") != NULL;
    return v;
}

typedef struct {
    int active;
    int transport_rdma;
    uint64_t bytes;
    uint64_t rdma_post_send;
    uint64_t rdma_post_recv;
    uint64_t rdma_poll_cq;
    uint64_t rdma_cq_wc;
    uint64_t rdma_poll_iterations;
    uint64_t tcp_send_calls;
    uint64_t tcp_recv_calls;
    uint64_t tcp_sendmsg_calls;
    uint64_t tcp_poll_calls;
    double tcp_send_ms;
    double tcp_recv_ms;
    double tcp_sendmsg_ms;
    double rdma_post_ms;
    double rdma_cq_ms;
    double rdma_cq_cpu_ms;
    double rdma_prepare_ms;
    double rdma_sync_ms;
    double rdma_copy_ms;
    double rdma_header_ms;
    double rdma_drain_ms;
    double tcp_flush_ms;
} ds4_tp_gate_audit_io;

static _Thread_local ds4_tp_gate_audit_io g_tp_gate_audit_io;

static double tp_audit_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

/* CPU time is intentionally collected only while the gate audit is enabled.
 * CLOCK_THREAD_CPUTIME_ID attributes the verbs polling cost to the transport
 * service thread, without changing the production path. */
static double tp_audit_now_cpu_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int tp_audit_enabled(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("DS4_QWEN_GATE_AUDIT");
        v = e && e[0] && strcmp(e, "0") != 0;
    }
    return v;
}

static void tp_audit_io_begin(int rdma, uint64_t bytes) {
    memset(&g_tp_gate_audit_io, 0, sizeof(g_tp_gate_audit_io));
    g_tp_gate_audit_io.active = tp_audit_enabled();
    g_tp_gate_audit_io.transport_rdma = rdma;
    g_tp_gate_audit_io.bytes = bytes;
}

static void tp_audit_io_print(const ds4_tp *tp, uint32_t layer,
                              uint64_t seq, int ok) {
    if (!g_tp_gate_audit_io.active) return;
    const ds4_tp_gate_audit_io *a = &g_tp_gate_audit_io;
    fprintf(stderr,
            "ds4-tp: qwen-gate-transport rank=%d layer=%u seq=%llu "
            "transport=%s bytes=%llu ok=%d "
            "rdma_post_send=%llu rdma_post_recv=%llu rdma_poll_cq=%llu "
            "rdma_cq_wc=%llu rdma_poll_iter=%llu rdma_post_ms=%.3f "
            "rdma_cq_ms=%.3f rdma_cq_cpu_ms=%.3f rdma_prepare_ms=%.3f rdma_drain_ms=%.3f "
            "rdma_sync_ms=%.3f rdma_copy_ms=%.3f rdma_header_ms=%.3f "
            "tcp_send=%llu tcp_recv=%llu tcp_sendmsg=%llu tcp_poll=%llu "
            "tcp_send_ms=%.3f tcp_recv_ms=%.3f tcp_sendmsg_ms=%.3f "
            "tcp_flush_ms=%.3f\n",
            tp ? ds4_tp_rank(tp) : -1, layer, (unsigned long long)seq,
            a->transport_rdma ? "rdma" : "tcp",
            (unsigned long long)a->bytes, ok,
            (unsigned long long)a->rdma_post_send,
            (unsigned long long)a->rdma_post_recv,
            (unsigned long long)a->rdma_poll_cq,
            (unsigned long long)a->rdma_cq_wc,
            (unsigned long long)a->rdma_poll_iterations,
            a->rdma_post_ms, a->rdma_cq_ms, a->rdma_cq_cpu_ms,
            a->rdma_prepare_ms,
            a->rdma_drain_ms, a->rdma_sync_ms, a->rdma_copy_ms,
            a->rdma_header_ms, (unsigned long long)a->tcp_send_calls,
            (unsigned long long)a->tcp_recv_calls,
            (unsigned long long)a->tcp_sendmsg_calls,
            (unsigned long long)a->tcp_poll_calls, a->tcp_send_ms,
            a->tcp_recv_ms, a->tcp_sendmsg_ms, a->tcp_flush_ms);
}

#ifdef DS4_TP_HAVE_VERBS
static int tp_audit_post_recv(struct ibv_qp *qp, struct ibv_recv_wr *wr,
                              struct ibv_recv_wr **bad) {
    const double t0 = g_tp_gate_audit_io.active ? tp_audit_now_ms() : 0.0;
    const int rc = ibv_post_recv(qp, wr, bad);
    if (g_tp_gate_audit_io.active) {
        g_tp_gate_audit_io.rdma_post_recv++;
        g_tp_gate_audit_io.rdma_post_ms += tp_audit_now_ms() - t0;
    }
    return rc;
}

static int tp_audit_post_send(struct ibv_qp *qp, struct ibv_send_wr *wr,
                              struct ibv_send_wr **bad) {
    const double t0 = g_tp_gate_audit_io.active ? tp_audit_now_ms() : 0.0;
    const int rc = ibv_post_send(qp, wr, bad);
    if (g_tp_gate_audit_io.active) {
        g_tp_gate_audit_io.rdma_post_send++;
        g_tp_gate_audit_io.rdma_post_ms += tp_audit_now_ms() - t0;
    }
    return rc;
}

static int tp_audit_poll_cq(struct ibv_cq *cq, int n, struct ibv_wc *wc) {
    const double t0 = g_tp_gate_audit_io.active ? tp_audit_now_ms() : 0.0;
    const double c0 = g_tp_gate_audit_io.active ? tp_audit_now_cpu_ms() : 0.0;
    const int rc = ibv_poll_cq(cq, n, wc);
    if (g_tp_gate_audit_io.active) {
        g_tp_gate_audit_io.rdma_poll_cq++;
        g_tp_gate_audit_io.rdma_poll_iterations++;
        if (rc > 0) g_tp_gate_audit_io.rdma_cq_wc += (uint64_t)rc;
        g_tp_gate_audit_io.rdma_cq_ms += tp_audit_now_ms() - t0;
        g_tp_gate_audit_io.rdma_cq_cpu_ms += tp_audit_now_cpu_ms() - c0;
    }
    return rc;
}
#endif

static int tp_io_wait(int fd, short events, double deadline) {
    for (;;) {
        const int ms = (int)((deadline - tp_now_sec()) * 1000.0);
        if (ms <= 0) return 0;
        struct pollfd pfd = { .fd = fd, .events = events };
        if (g_tp_gate_audit_io.active) g_tp_gate_audit_io.tcp_poll_calls++;
        const int pr = poll(&pfd, 1, ms > 500 ? 500 : ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (pr == 0) continue; /* re-check the deadline */
        return 1;
    }
}

static int tp_write_full_dl(int fd, const void *buf, size_t len,
                            double deadline) {
    const char *p = buf;
    while (len) {
        /* AUDIT-2026-08-17 (F3): fast path — send first, poll only on
         * EAGAIN. The old unconditional poll cost one syscall per message
         * (the 4 MB SO_SNDBUF is always ready for 1-16 KB). The deadline
         * stays enforced on the slow path. */
#ifdef MSG_NOSIGNAL
        const double io_t0 = g_tp_gate_audit_io.active ? tp_audit_now_ms() : 0.0;
        const ssize_t w = send(fd, p, len, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (g_tp_gate_audit_io.active) {
            g_tp_gate_audit_io.tcp_send_calls++;
            g_tp_gate_audit_io.tcp_send_ms += tp_audit_now_ms() - io_t0;
        }
#else
        const double io_t0 = g_tp_gate_audit_io.active ? tp_audit_now_ms() : 0.0;
        const ssize_t w = send(fd, p, len, MSG_DONTWAIT);
        if (g_tp_gate_audit_io.active) {
            g_tp_gate_audit_io.tcp_send_calls++;
            g_tp_gate_audit_io.tcp_send_ms += tp_audit_now_ms() - io_t0;
        }
#endif
        if (w >= 0) {
            if (w == 0) return 0;
            p += w;
            len -= (size_t)w;
            continue;
        }
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK) return 0;
        if (!tp_io_wait(fd, POLLOUT, deadline)) return 0;
    }
    return 1;
}

static int tp_read_full_dl(int fd, void *buf, size_t len, double deadline) {
    char *p = buf;
    while (len) {
        /* AUDIT-2026-08-17 (F3): recv first (non-blocking), poll only on
         * EAGAIN — the socket is almost always already readable when the
         * peer's exchange is in flight. */
        const double io_t0 = g_tp_gate_audit_io.active ? tp_audit_now_ms() : 0.0;
        const ssize_t r = recv(fd, p, len, MSG_DONTWAIT);
        if (g_tp_gate_audit_io.active) {
            g_tp_gate_audit_io.tcp_recv_calls++;
            g_tp_gate_audit_io.tcp_recv_ms += tp_audit_now_ms() - io_t0;
        }
        if (r >= 0) {
            if (r == 0) return 0;
            p += r;
            len -= (size_t)r;
            continue;
        }
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK) return 0;
        if (!tp_io_wait(fd, POLLIN, deadline)) return 0;
    }
    return 1;
}

/* The TCP recv lands the peer's partials in THIS thread's L1. The GPU's
 * combine kernels read them through the shared L2 (and the CPU's own
 * reads on other cores can hold stale lines): flush the received range
 * so the write-back reaches the L2 before the gate signal releases the
 * combine batch (pair runs 19-21: exchanged data arrived up to ~200 ms
 * after the sync — the same CPU-L1-visibility class as the old release
 * flag). The RDMA path needs no flush: the NIC DMA writes the L2. */
static void tp_flush_range(void *p, size_t bytes) {
    if (!p || bytes == 0) return;
    const double t0 = g_tp_gate_audit_io.active ? tp_audit_now_ms() : 0.0;
    const char *c = (const char *)p;
    const uintptr_t lo = (uintptr_t)c & ~(uintptr_t)63u;
    const uintptr_t hi = (uintptr_t)(c + bytes);
    for (uintptr_t a = lo; a < hi; a += 64u)
        _mm_clflush((const void *)a);
    /* AUDIT-2026-08-15-fase6 §5.7: clflush is ordered but not a fence;
     * the sfence closes the "write-back visible before the signal"
     * contract (the caller signals the peer after this returns). */
    _mm_sfence();
    if (g_tp_gate_audit_io.active)
        g_tp_gate_audit_io.tcp_flush_ms += tp_audit_now_ms() - t0;
}

static void tp_socket_tune(int fd) {
    int one = 1;
#ifdef SO_NOSIGPIPE
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    /* Gate exchanges are latency-critical 16KB messages; large socket
     * buffers only matter for the TCP fallback's pipelining. */
    int sz = 4 * 1024 * 1024;
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sz, sizeof(sz));
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &sz, sizeof(sz));
}

#ifdef DS4_TP_HAVE_VERBS
/* UC queue pairs do not report a dead remote reliably.  The control socket
 * does, so sample it while polling an RDMA completion and abort before the
 * Metal command-buffer watchdog fires. */
static int tp_peer_closed(const ds4_tp *tp) {
    char byte;
    const ssize_t n = recv(tp->control_fd, &byte, 1,
                           MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return 1;
    if (n > 0) return 0;
    return errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR;
}
#endif

static int tp_listen(const char *host, int port, char *err, size_t errlen) {
    char portbuf[16];
    snprintf(portbuf, sizeof(portbuf), "%d", port);
    struct addrinfo hints = {0}, *res = NULL;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    int rc = getaddrinfo(host && host[0] ? host : NULL, portbuf, &hints, &res);
    if (rc != 0) {
        tp_set_err(err, errlen, "tp listen resolve %s:%d: %s", host, port, gai_strerror(rc));
        return -1;
    }
    int fd = -1;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        int one = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 && listen(fd, 2) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0) tp_set_err(err, errlen, "tp listen %s:%d: %s", host, port, strerror(errno));
    return fd;
}

static int tp_dial(const char *host, int port, double timeout_sec, char *err, size_t errlen) {
    char portbuf[16];
    snprintf(portbuf, sizeof(portbuf), "%d", port);
    double deadline = tp_now_sec() + timeout_sec;
    int last_errno = 0;
    uint32_t attempts = 0;
    do {
        struct addrinfo hints = {0}, *res = NULL;
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        int gai = getaddrinfo(host, portbuf, &hints, &res);
        if (gai == 0) {
            for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
                int fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
                if (fd < 0) continue;
                if (connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) {
                    freeaddrinfo(res);
                    return fd;
                }
                last_errno = errno;
                close(fd);
            }
            freeaddrinfo(res);
        }
        /* Retrying is normal while the peer loads its model; still say why
         * every ~10s so a wrong address or a policy block is visible. */
        if (attempts++ % 50 == 0) {
            fprintf(stderr, "ds4-tp: connecting to %s:%d ... (%s)\n", host, port,
                    gai != 0 ? gai_strerror(gai) :
                    last_errno ? strerror(last_errno) : "no address worked");
        }
        usleep(200 * 1000);
    } while (tp_now_sec() < deadline);
    tp_set_err(err, errlen, "tp connect %s:%d: %s", host, port,
               last_errno ? strerror(last_errno) : "unreachable");
    return -1;
}

static int tp_send_frame(int fd, uint32_t type, const void *payload, uint32_t bytes) {
    ds4_tp_frame_header h = { DS4_TP_MAGIC, type, bytes };
    if (!tp_write_full(fd, &h, sizeof(h))) return 0;
    if (bytes && !tp_write_full(fd, payload, bytes)) return 0;
    return 1;
}

static int tp_read_frame_header(int fd, uint32_t *type, uint32_t *bytes) {
    ds4_tp_frame_header h;
    if (!tp_read_full(fd, &h, sizeof(h))) return 0;
    if (h.magic != DS4_TP_MAGIC) return 0;
    *type = h.type;
    *bytes = h.bytes;
    return 1;
}

/* ------------------------------------------------------------------------
 * Options and CLI.
 * --------------------------------------------------------------------- */

bool ds4_tp_enabled(const ds4_tp_options *opt) {
    return opt && opt->role != DS4_TP_NONE;
}

/* Qwen output-head split (3.423 -> 1.718 ms/token in batch_logits).
 * Temporarily opt-in again (default 0): the greedy 8-byte argmax exchange
 * showed rare run-to-run nondeterminism under load on 13/09 (plan §143.29),
 * so the replicated head remains the deterministic default until the race
 * is fixed.  Both ranks must resolve the same value: the hello compares the
 * identity field, so a one-sided switch aborts before any inference (the
 * model-map slice is built before the hello, so a mismatched pair also
 * fails loudly on the first pair run).  Enable with
 * DS4_QWEN_TP_VOCAB_SPLIT=1 (or true/on/yes). */
/* E4b promoted 2026-09-16 (REFERENCE-2026-09-15 §8 E4b): the vocab split is
 * the new EP baseline.  On EP+shared at N=128 it wins decode 2/2 pairs
 * (14,25/14,33 -> 14,72/14,63 t/s), the p50 drops 0.8-1.5 ms/token with a
 * lower p95, greedy output is byte-identical to the control (md5
 * b093c50e...), temp=1 sampling with the lazy full-logits fetch is also
 * byte-identical, and the argmax exchange costs 32-48 us/token.  The 2026-09
 * flake under the old transport was not reproduced (vocab runs deterministic
 * 2/2 at N=128 and 4/4 across greedy/sampling).
 * Rollback: DS4_QWEN_TP_VOCAB_SPLIT=0, symmetric on both ranks. */
bool ds4_tp_qwen_vocab_split_requested(void) {
    const char *env = getenv("DS4_QWEN_TP_VOCAB_SPLIT");
    if (!env || !env[0]) return true;
    return strcmp(env, "0") != 0 && strcasecmp(env, "false") != 0 &&
           strcasecmp(env, "off") != 0 && strcasecmp(env, "no") != 0;
}

/* AUDIT-2026-09-14 P0/P1: single source of truth for Qwen opt-in splits
 * and fast-gate limits.  DeepSeek never calls these (its gate schedule
 * and row/batch paths do not consult Qwen env), so its TP-EP behaviour
 * is unchanged by construction. */
static bool qwen_env_is_on(const char *name) {
    const char *env = getenv(name);
    if (!env || !env[0]) return false;
    return strcmp(env, "0") != 0 && strcasecmp(env, "false") != 0 &&
           strcasecmp(env, "off") != 0 && strcasecmp(env, "no") != 0;
}

bool ds4_tp_qwen_attn_split_requested(void) {
    return qwen_env_is_on("DS4_QWEN_TP_ATTN_SPLIT");
}

bool ds4_tp_qwen_gdn_split_requested(void) {
    return qwen_env_is_on("DS4_QWEN_TP_GDN_SPLIT");
}

/* E2a promoted 2026-09-16 (REFERENCE-2026-09-15 §8 E2a): the shared split is
 * the new EP baseline.  It wins prefill in 3/3 interleaved pairs (+1.35%)
 * with decode neutral (-0.07%), all stops limit/32, and it rides the
 * existing FFN reduction (no new collective).  Applies to EP only: the
 * expert-TP line stays frozen, and an explicit DS4_QWEN_TP_SHARED_SPLIT=0
 * restores the replicated shared expert on both ranks symmetrically. */
bool ds4_tp_qwen_shared_split_requested(void) {
    const char *env = getenv("DS4_QWEN_TP_SHARED_SPLIT");
    if (env && env[0]) return qwen_env_is_on("DS4_QWEN_TP_SHARED_SPLIT");
    return !ds4_tp_qwen_expert_tp_requested();
}

/* AUDIT-2026-09-14 §7.1/P2: integral-TP mode selectors.  Value-based
 * (not bare on/off) so a typo fails closed to the default instead of
 * silently enabling a layout that does not exist yet. */
bool ds4_tp_qwen_expert_tp_requested(void) {
    const char *env = getenv("DS4_QWEN_EXPERT_MODE");
    if (!env || !env[0]) return false;
    if (!strcasecmp(env, "tp") || !strcasecmp(env, "tensor")) return true;
    if (!strcasecmp(env, "ep") || !strcasecmp(env, "expert") ||
        !strcasecmp(env, "0") || !strcasecmp(env, "false") ||
        !strcasecmp(env, "off") || !strcasecmp(env, "no"))
        return false;
    /* Unknown value: fail closed (treat as not-TP here; the engine
     * validator rejects it loudly with the accepted spellings). */
    return false;
}

bool ds4_tp_qwen_dense_heads_requested(void) {
    const char *env = getenv("DS4_QWEN_DENSE_MODE");
    if (!env || !env[0]) return false;
    if (!strcasecmp(env, "heads") || !strcasecmp(env, "head") ||
        !strcasecmp(env, "tp") || !strcasecmp(env, "1"))
        return true;
    return false;
}

bool ds4_tp_qwen_hc_distributed_requested(void) {
    const char *env = getenv("DS4_QWEN_HC_MODE");
    if (!env || !env[0]) return false;
    if (!strcasecmp(env, "replicated") || !strcasecmp(env, "0") ||
        !strcasecmp(env, "false") || !strcasecmp(env, "off") ||
        !strcasecmp(env, "no"))
        return false;
    /* Any other value claims a distributed HC layout (A/B/C or future):
     * negotiated, then rejected until P5 lands. */
    return true;
}

void ds4_tp_qwen_big_gate_stats_get(const ds4_tp *tp,
                                    ds4_tp_qwen_big_gate_stats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!tp) return;
    out->fast_gates = tp->qwen_big_fast_gates;
    out->bulk_gates = tp->qwen_big_bulk_gates;
    out->tcp_gates = tp->qwen_big_tcp_gates;
    out->fast_bytes = tp->qwen_big_fast_bytes;
    out->bulk_bytes = tp->qwen_big_bulk_bytes;
    out->tcp_bytes = tp->qwen_big_tcp_bytes;
}

void ds4_tp_qwen_fast_limits(uint32_t *rows_out, uint32_t *ring_out,
                             uint64_t *max_msg_out) {
    /* 64 rows cover the Qwen executor batch cap (`batch_cap=64`) in a
     * single RC message, so continuation batches never fall back to the
     * legacy big gate (whose first large round can lose chunks and pay a
     * 5 s TCP fallback).  The 4-slot ring keeps the strided receive ring
     * inside the slab's batch_in region (DS4_TP_BATCH_MAX_ROWS=8: 48
     * layers x 8 rows x 10240 B = 3.93 MB >= 4 x 655400 B); with ring 8
     * the 64-row stride does not fit and the fast gate self-disables. */
    uint32_t rows = 64u;
    const char *re = getenv("DS4_QWEN_RDMA_FAST_MAX_ROWS");
    if (re && re[0]) {
        const unsigned long rv = strtoul(re, NULL, 10);
        if (rv >= 1u && rv <= 128u) rows = (uint32_t)rv;
    }
    uint32_t ring = 4u;
    const char *ge = getenv("DS4_QWEN_RDMA_FAST_RING");
    if (ge && ge[0]) {
        const unsigned long gv = strtoul(ge, NULL, 10);
        if (gv == 2u || gv == 4u || gv == 8u || gv == 16u)
            ring = (uint32_t)gv;
    }
    if (rows_out) *rows_out = rows;
    if (ring_out) *ring_out = ring;
    if (max_msg_out) {
#ifdef DS4_TP_HAVE_VERBS
        *max_msg_out = 1024u * 1024u;
#else
        *max_msg_out = 0u;
#endif
    }
}

size_t ds4_tp_gate_header_bytes(void) {
    return sizeof(ds4_tp_gate_header);
}

uint32_t ds4_tp_qwen_fragments_for_rows(uint32_t rows) {
    uint32_t cap = 0;
    uint64_t max_msg = 0;
    ds4_tp_qwen_fast_limits(&cap, NULL, &max_msg);
    if (cap == 0u) return 1u;
    uint32_t by_rows = rows <= cap ? 1u : (rows + cap - 1u) / cap;
    /* R08: the planner must ALSO respect the byte ceiling of the framing
     * (1 MiB per message when verbs are available).  A single [128][2560]
     * F32 payload exceeds 1 MiB even when 128 == fast rows; counting it
     * as one fragment would let the helper lie about P1.3 readiness. */
    uint32_t by_bytes = 1u;
    if (max_msg != 0u) {
        const uint64_t b = (uint64_t)rows * 2560u * sizeof(float);
        const uint64_t payload = b + ds4_tp_gate_header_bytes();
        by_bytes = (uint32_t)((payload + max_msg - 1u) / max_msg);
    }
    return by_rows > by_bytes ? by_rows : by_bytes;
}

void ds4_tp_qwen_collective_format(const ds4_qwen_collective_desc *d,
                                   uint32_t n_embd,
                                   char *out, size_t out_len) {
    if (!out || out_len == 0) return;
    if (!d) {
        snprintf(out, out_len, "qwen-collective(null)");
        return;
    }
    snprintf(out, out_len,
             "qwen-collective(role=%s layer=%u rows=%u frag=%u/%u "
             "bytes_logical=%llu bytes_frag=%llu sess=%llu epoch=%llu "
             "op=%llu seq=%llu n_embd=%u dtype=F32 gen=%u)",
             d->role == DS4_QWEN_COLLECTIVE_ROLE_ATTN ? "attn" : "ffn",
             d->layer, d->rows, d->frag_index + 1u,
             d->frag_count ? d->frag_count : 1u,
             (unsigned long long)d->bytes_logical,
             (unsigned long long)d->bytes_frag,
             (unsigned long long)d->session_id,
             (unsigned long long)d->epoch,
             (unsigned long long)d->op_id,
             (unsigned long long)d->seq, n_embd, d->layout_gen);
}

void ds4_tp_usage(FILE *fp) {
    fprintf(fp,
        "Tensor parallelism (two identical machines):\n"
        "  --tensor-parallel           Use --role/--listen/--coordinator for a TP pair.\n"
        "  --transport <auto|rdma|tcp> Gate transport (default auto).\n"
        "  --rdma-device <name>        Select a verbs device such as rocep1s0f0.\n"
        "  --rdma-gid-index <n>        Select the local verbs GID index (CX-4 pair: 4).\n"
        "  --tp-expert-percent <pct>   Leader-owned expert-id percent (Phase 6.2\n"
        "                              unbalanced split; 0 = 50/50 default, 60 = 60/40).\n"
        "                              Both ranks must set the same value.\n"
        "  --tensor-parallel-token-prefill\n"
        "                              GLM diagnostic: prefill one token at a time.\n"
        "  --debug-hash <n>            Cross-check hidden state every n tokens.\n");
}

int ds4_tp_parse_cli_arg(
        const char *arg,
        int *index,
        int argc,
        char **argv,
        ds4_tp_options *opt,
        char *err,
        size_t errlen)
{
    int i = *index;
    if (!strcmp(arg, "--tensor-parallel")) {
        opt->requested = true;
    } else if (!strcmp(arg, "--transport")) {
        if (i + 1 >= argc) goto missing;
        const char *v = argv[++i];
        if (!strcmp(v, "auto")) opt->transport = DS4_TP_TRANSPORT_AUTO;
        else if (!strcmp(v, "rdma")) opt->transport = DS4_TP_TRANSPORT_RDMA;
        else if (!strcmp(v, "tcp")) opt->transport = DS4_TP_TRANSPORT_TCP;
        else {
            tp_set_err(err, errlen, "invalid %s value: %s", arg, v);
            return DS4_TP_CLI_ERROR;
        }
    } else if (!strcmp(arg, "--rdma-device")) {
        if (i + 1 >= argc) goto missing;
        opt->rdma_device = argv[++i];
    } else if (!strcmp(arg, "--tp-expert-percent")) {
        if (i + 1 >= argc) goto missing;
        char *end = NULL;
        errno = 0;
        long value = strtol(argv[++i], &end, 10);
        if (errno != 0 || !end || *end != '\0' || value < 0 || value > 99) {
            tp_set_err(err, errlen,
                       "invalid --tp-expert-percent %s (0..99; 0 = 50/50)",
                       argv[i]);
            return DS4_TP_CLI_ERROR;
        }
        opt->expert_percent = (int)value;
    } else if (!strcmp(arg, "--rdma-gid-index")) {
        if (i + 1 >= argc) goto missing;
        char *end = NULL;
        errno = 0;
        long value = strtol(argv[++i], &end, 10);
        if (errno != 0 || !end || *end != '\0' || value < 0 || value > INT_MAX) {
            tp_set_err(err, errlen, "invalid --rdma-gid-index %s", argv[i]);
            return DS4_TP_CLI_ERROR;
        }
        opt->rdma_gid_index = (int)value;
        opt->rdma_gid_index_set = true;
    } else if (!strcmp(arg, "--tensor-parallel-token-prefill")) {
        opt->glm_token_prefill = true;
    } else if (!strcmp(arg, "--debug-hash")) {
        if (i + 1 >= argc) goto missing;
        opt->debug_hash = atoi(argv[++i]);
    } else {
        return DS4_TP_CLI_NOT_MATCHED;
    }
    *index = i;
    return DS4_TP_CLI_MATCHED;
missing:
    tp_set_err(err, errlen, "%s requires an argument", arg);
    return DS4_TP_CLI_ERROR;
}

int ds4_tp_adopt_distributed_options(
        ds4_tp_options *tp,
        ds4_distributed_options *dist,
        char *err,
        size_t errlen)
{
    if (!tp || !dist || !tp->requested) return 1;
    if (tp->role != DS4_TP_NONE) {
        tp_set_err(err, errlen,
                   "--tensor-parallel selects its role through --role");
        return 0;
    }
    if (dist->role == DS4_DISTRIBUTED_NONE) {
        tp_set_err(err, errlen,
                   "--tensor-parallel requires --role coordinator or --role worker");
        return 0;
    }
    if (dist->layers.set) {
        tp_set_err(err, errlen,
                   "tensor parallelism always uses one worker; omit --layers");
        return 0;
    }
    if (dist->prefill_chunk || dist->prefill_window || dist->activation_bits ||
        dist->replay_check || dist->debug) {
        tp_set_err(err, errlen,
                   "--dist-* and distributed debug options cannot be used with --tensor-parallel");
        return 0;
    }

    if (dist->role == DS4_DISTRIBUTED_COORDINATOR) {
        if (!dist->listen_host || dist->listen_port <= 0) {
            tp_set_err(err, errlen,
                       "--role coordinator --tensor-parallel requires --listen HOST PORT");
            return 0;
        }
        if (dist->coordinator_host || dist->coordinator_port) {
            tp_set_err(err, errlen,
                       "--role coordinator must not use --coordinator");
            return 0;
        }
        tp->role = DS4_TP_LEADER;
        tp->listen_host = dist->listen_host;
        tp->listen_port = dist->listen_port;
    } else if (dist->role == DS4_DISTRIBUTED_WORKER) {
        if (!dist->coordinator_host || dist->coordinator_port <= 0) {
            tp_set_err(err, errlen,
                       "--role worker --tensor-parallel requires --coordinator HOST PORT");
            return 0;
        }
        if (dist->listen_host || dist->listen_port) {
            tp_set_err(err, errlen,
                       "--role worker --tensor-parallel must not use --listen");
            return 0;
        }
        tp->role = DS4_TP_WORKER;
        tp->leader_host = dist->coordinator_host;
        tp->leader_port = dist->coordinator_port;
    } else {
        tp_set_err(err, errlen, "invalid tensor-parallel role");
        return 0;
    }

    memset(dist, 0, sizeof(*dist));
    return 1;
}

int ds4_tp_validate_engine_options(
        const ds4_engine_options *opt,
        char *err,
        size_t errlen)
{
    if (!ds4_tp_enabled(&opt->tp)) {
        if (opt->tp.requested || opt->tp.transport != DS4_TP_TRANSPORT_AUTO ||
            opt->tp.rdma_device || opt->tp.rdma_gid_index_set ||
            opt->tp.expert_percent != 0 || opt->tp.glm_token_prefill ||
            opt->tp.debug_hash != 0) {
            tp_set_err(err, errlen,
                       "tensor-parallel options require --tensor-parallel and --role");
            return 0;
        }
        return 1;
    }
    if (opt->backend != DS4_BACKEND_METAL &&
        opt->backend != DS4_BACKEND_VULKAN) {
        tp_set_err(err, errlen,
                   "tensor parallelism requires the Metal or Vulkan backend");
        return 0;
    }
    if (opt->ssd_streaming) {
        tp_set_err(err, errlen, "tensor parallelism requires resident weights (no --ssd-streaming)");
        return 0;
    }
    if (opt->distributed.role != DS4_DISTRIBUTED_NONE) {
        tp_set_err(err, errlen, "tensor parallelism and --role distributed modes are exclusive");
        return 0;
    }
    /* Non-Qwen speculative drafting remains available to the existing TP
     * families: verify blocks are mirrored to the worker.  Qwen is held back
     * by the model-family contract in ds4_engine_open() until its
     * PREPARED/DECISION/ACK verifier is implemented. */
    if (opt->load_slice) {
        tp_set_err(err, errlen, "tensor parallelism does not use distributed layer slices");
        return 0;
    }
    return 1;
}

/* ------------------------------------------------------------------------
 * Slab layout.
 * --------------------------------------------------------------------- */

uint64_t ds4_tp_slab_bytes(uint32_t n_layer, uint32_t n_embd) {
    uint64_t vec = (uint64_t)n_embd * sizeof(float);
    uint64_t slots = (uint64_t)n_layer * DS4_TP_GATES_PER_LAYER;
    return slots * vec * 2 +    /* out + in vectors */
           slots * 8 * 2 +      /* in flags + out flag staging */
           16 +                 /* token slot */
           slots * 4 +          /* GPU-written gate-ready flags */
           (uint64_t)n_layer * DS4_TP_BATCH_MAX_ROWS * vec * 2; /* batch out+in */
}

static void tp_slab_layout(ds4_tp *tp) {
    uint64_t vec = tp->vec_bytes;
    uint64_t slots = tp->n_slots;
    tp->out_off = 0;
    tp->in_off = slots * vec;
    tp->in_flags_off = tp->in_off + slots * vec;
    tp->token_off = tp->in_flags_off + slots * 8;
    tp->out_flags_off = tp->token_off + 16;
    tp->gpu_flags_off = tp->out_flags_off + slots * 8;
    tp->batch_out_off = tp->gpu_flags_off + slots * 4;
    tp->batch_in_off = tp->batch_out_off +
                       (uint64_t)tp->n_layer * DS4_TP_BATCH_MAX_ROWS * vec;
    tp->slab_bytes = tp->batch_in_off +
                     (uint64_t)tp->n_layer * DS4_TP_BATCH_MAX_ROWS * vec;
}

uint64_t ds4_tp_slab_gpu_flags_offset(const ds4_tp *tp) {
    return tp->gpu_flags_off;
}

static uint32_t tp_slot(const ds4_tp *tp, uint32_t layer, uint32_t gate) {
    (void)tp;
    return layer * DS4_TP_GATES_PER_LAYER + gate;
}

uint64_t ds4_tp_slab_out_offset(const ds4_tp *tp, uint32_t layer, uint32_t gate) {
    return tp->out_off + (uint64_t)tp_slot(tp, layer, gate) * tp->vec_bytes;
}

uint64_t ds4_tp_slab_in_offset(const ds4_tp *tp, uint32_t layer, uint32_t gate) {
    return tp->in_off + (uint64_t)tp_slot(tp, layer, gate) * tp->vec_bytes;
}

uint64_t ds4_tp_slab_batch_out_offset(const ds4_tp *tp, uint32_t layer) {
    return tp->batch_out_off +
           (uint64_t)layer * DS4_TP_BATCH_MAX_ROWS * tp->vec_bytes;
}

uint64_t ds4_tp_slab_batch_in_offset(const ds4_tp *tp, uint32_t layer) {
    return tp->batch_in_off +
           (uint64_t)layer * DS4_TP_BATCH_MAX_ROWS * tp->vec_bytes;
}

/* ------------------------------------------------------------------------
 * RDMA path.
 * --------------------------------------------------------------------- */

#ifdef DS4_TP_HAVE_VERBS

static int tp_rdma_load_api(ds4_tp_verbs_api *api) {
    if (api->handle) return 1;
    void *h = dlopen("/usr/lib/librdma.dylib", RTLD_NOW | RTLD_LOCAL);
    if (!h) h = dlopen("librdma.dylib", RTLD_NOW | RTLD_LOCAL);
    /* Linux (Phase 6.2 pair): rdma-core ships libibverbs.so.1 */
    if (!h) h = dlopen("libibverbs.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!h) h = dlopen("libibverbs.so", RTLD_NOW | RTLD_LOCAL);
    if (!h) return 0;
#define TP_SYM(field, name) \
    do { \
        api->field = (__typeof__(api->field))dlsym(h, name); \
        if (!api->field) { dlclose(h); return 0; } \
    } while (0)
    TP_SYM(get_device_list, "ibv_get_device_list");
    TP_SYM(free_device_list, "ibv_free_device_list");
    TP_SYM(get_device_name, "ibv_get_device_name");
    TP_SYM(open_device, "ibv_open_device");
    TP_SYM(close_device, "ibv_close_device");
    TP_SYM(query_device, "ibv_query_device");
    TP_SYM(query_port, "ibv_query_port");
    TP_SYM(query_gid, "ibv_query_gid");
    TP_SYM(alloc_pd, "ibv_alloc_pd");
    TP_SYM(dealloc_pd, "ibv_dealloc_pd");
    TP_SYM(reg_mr, "ibv_reg_mr");
    TP_SYM(dereg_mr, "ibv_dereg_mr");
    TP_SYM(create_cq, "ibv_create_cq");
    TP_SYM(destroy_cq, "ibv_destroy_cq");
    TP_SYM(create_qp, "ibv_create_qp");
    TP_SYM(destroy_qp, "ibv_destroy_qp");
    TP_SYM(modify_qp, "ibv_modify_qp");
#undef TP_SYM
    api->handle = h;
    return 1;
}

/* Probe only: does this machine expose a verbs device right now? */
static int tp_rdma_probe(ds4_tp_verbs_api *api) {
    if (!tp_rdma_load_api(api)) return 0;
    int num = 0;
    struct ibv_device **devs = api->get_device_list(&num);
    if (!devs) return 0;
    api->free_device_list(devs);
    return num > 0;
}

static int tp_rdma_open(ds4_tp *tp, char *err, size_t errlen) {
    ds4_tp_rdma *r = &tp->rdma;
    int num = 0;
    struct ibv_device **devs = r->api.get_device_list(&num);
    if (!devs || num == 0) {
        tp_set_err(err, errlen, "tp rdma: no verbs devices");
        if (devs) r->api.free_device_list(devs);
        return 0;
    }
    /* One verbs device per Thunderbolt port (rdma_enN); pick the active one
     * unless the caller selected a device explicitly. */
    const char *want_name = tp->opt.rdma_device;
    char states[256] = "";
    for (int i = 0; i < num && !r->ctx; i++) {
        const char *name = r->api.get_device_name(devs[i]);
        if (want_name && strcmp(want_name, name) != 0) continue;
        struct ibv_context *ctx = r->api.open_device(devs[i]);
        if (!ctx) continue;
        struct ibv_port_attr pa;
        if (r->api.query_port(ctx, 1, &pa) == 0 &&
            (pa.state == IBV_PORT_ACTIVE || want_name)) {
            r->ctx = ctx;
            r->port = pa;
            fprintf(stderr, "ds4-tp: rdma device %s (port state %d)\n", name, (int)pa.state);
            break;
        }
        size_t off = strlen(states);
        snprintf(states + off, sizeof(states) - off, "%s%s=%d",
                 off ? ", " : "", name, (int)pa.state);
        r->api.close_device(ctx);
    }
    r->api.free_device_list(devs);
    if (!r->ctx) {
        tp_set_err(err, errlen,
                   "tp rdma: no device with an active port (%s); is the peer up "
                   "and rdma_ctl enabled on both machines?", states);
        return 0;
    }
    /* The driver only connects through the IPv4-mapped GID
     * (::ffff:a.b.c.d), which exists only when the Thunderbolt member
     * interface carries an IPv4 address (the bridge's address does not
     * count). */
    r->gid_index = -1;
    if (tp->opt.rdma_gid_index_set) {
        r->gid_index = tp->opt.rdma_gid_index;
        if (r->api.query_gid(r->ctx, 1, r->gid_index, &r->gid) != 0) {
            tp_set_err(err, errlen, "tp rdma: query_gid(%d): %s",
                       r->gid_index, strerror(errno));
            return 0;
        }
    } else {
        for (int i = 0; i < r->port.gid_tbl_len; i++) {
            union ibv_gid tmp;
            if (r->api.query_gid(r->ctx, 1, i, &tmp) != 0) continue;
            uint64_t hi;
            uint16_t mid, v4tag;
            memcpy(&hi, &tmp.raw[0], 8);
            memcpy(&mid, &tmp.raw[8], 2);
            memcpy(&v4tag, &tmp.raw[10], 2);
            if (hi == 0 && mid == 0 && v4tag == 0xffff) {
                r->gid = tmp;
                r->gid_index = i;
                break;
            }
        }
        if (r->gid_index < 0) {
            tp_set_err(err, errlen,
                       "tp rdma: no IPv4-mapped GID on the active port; give the "
                       "Thunderbolt interface its own IPv4 (e.g. sudo ifconfig en1 "
                       "inet 10.99.0.2/30 alias) on both machines");
            return 0;
        }
    }
    r->pd = r->api.alloc_pd(r->ctx);
    if (!r->pd) {
        tp_set_err(err, errlen, "tp rdma: alloc_pd failed");
        return 0;
    }
    /* CQ sized for the QP's send + receive WRs (see DS4_TP_RDMA_CQ_SIZE). */
    r->cq = r->api.create_cq(r->ctx, DS4_TP_RDMA_CQ_SIZE, NULL, NULL, 0);
    if (!r->cq) {
        tp_set_err(err, errlen, "tp rdma: create_cq failed");
        return 0;
    }
    struct ibv_qp_init_attr qia = {0};
    qia.send_cq = r->cq;
    qia.recv_cq = r->cq;
    /* AUDIT-2026-08-18: RC is now the DEFAULT for the RDMA transport.
     * The 2026-08-14 probe that rejected raw-verbs RC RTR with EINVAL
     * was a mis-attribution of the retry policy: setting
     * IBV_QP_TIMEOUT|RETRY_CNT|RNR_RETRY on RTR is what mlx5 rejected;
     * the canonical ibv_rc_pingpong recipe puts the retry policy on RTS
     * (fix 2026-08-17) and RC works. RC was kept opt-in until validated
     * on the pair — done (2026-08-17 rc-validated + 2026-08-18 session:
     * 602 gates, sync=0, the F1 fast path which REQUIRES rc_qp). UC
     * (Thunderbolt legacy) stays reachable via DS4_TP_RDMA_UC=1, or
     * DS4_TP_RDMA_RC=0 (legacy opt-out). */
    bool rc_off = false;
    const char *rc_env = getenv("DS4_TP_RDMA_RC");
    if (rc_env && strcmp(rc_env, "0") == 0) rc_off = true;
    const char *uc_env = getenv("DS4_TP_RDMA_UC");
    if (uc_env && strcmp(uc_env, "1") == 0) rc_off = true;
    r->rc_qp = !rc_off;
    qia.qp_type = r->rc_qp ? IBV_QPT_RC : IBV_QPT_UC;
    qia.cap.max_send_wr = 256;
    /* Must hold window + pre-posted round recvs + ahead-posted next round
     * (see DS4_TP_RDMA_QP_RECV_WR; AUDIT 3.2/3.6). */
    qia.cap.max_recv_wr = DS4_TP_RDMA_QP_RECV_WR;
    qia.cap.max_send_sge = 1;
    qia.cap.max_recv_sge = 1;
    qia.cap.max_inline_data = 0;
    r->qp = r->api.create_qp(r->pd, &qia);
    if (!r->qp) {
        tp_set_err(err, errlen, "tp rdma: create_qp(%s): %s",
                   r->rc_qp ? "RC" : "UC", strerror(errno));
        return 0;
    }
    r->max_inline = qia.cap.max_inline_data;

    pthread_mutex_init(&r->post_lock, NULL);
    return 1;
}

static int tp_rdma_post_gate_recv(ds4_tp *tp, uint64_t seq);

static int tp_rdma_register_and_exchange(ds4_tp *tp, char *err, size_t errlen) {
    ds4_tp_rdma *r = &tp->rdma;
    r->mr = r->api.reg_mr(r->pd, tp->slab, tp->slab_bytes,
                          IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ |
                          IBV_ACCESS_REMOTE_WRITE);
    if (!r->mr) {
        tp_set_err(err, errlen, "tp rdma: reg_mr(%llu bytes): %s",
                   (unsigned long long)tp->slab_bytes, strerror(errno));
        return 0;
    }
    ds4_tp_rdma_info mine = {0};
    mine.slab_base = (uint64_t)(uintptr_t)tp->slab;
    mine.rkey = r->mr->rkey;
    mine.qpn = r->qp->qp_num;
    mine.psn = (uint32_t)(getpid() ^ (uintptr_t)tp) & 0xffffff;
    mine.mtu = (uint32_t)r->port.active_mtu;
    mine.lid = r->port.lid;
    memcpy(mine.gid, r->gid.raw, 16);
    mine.link_layer = r->port.link_layer;
    if (!tp_send_frame(tp->control_fd, DS4_TP_FRAME_RDMA_INFO, &mine, sizeof(mine))) {
        tp_set_err(err, errlen, "tp rdma: info send failed");
        return 0;
    }
    uint32_t type = 0, bytes = 0;
    if (!tp_read_frame_header(tp->control_fd, &type, &bytes) ||
        type != DS4_TP_FRAME_RDMA_INFO || bytes != sizeof(r->peer) ||
        !tp_read_full(tp->control_fd, &r->peer, sizeof(r->peer))) {
        tp_set_err(err, errlen, "tp rdma: info recv failed");
        return 0;
    }

    /* INIT -> RTR -> RTS with the exact recipe the driver accepts (same as
     * JACCL): MTU 1024 and GRH via the IPv4-mapped GID. */
    struct ibv_qp_attr a = {0};
    a.qp_state = IBV_QPS_INIT;
    a.pkey_index = 0;
    a.port_num = 1;
    a.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ |
                        IBV_ACCESS_REMOTE_WRITE;
    if (r->api.modify_qp(r->qp, &a,
            IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
        tp_set_err(err, errlen, "tp rdma: modify INIT: %s", strerror(errno));
        return 0;
    }
    memset(&a, 0, sizeof(a));
    a.qp_state = IBV_QPS_RTR;
    a.path_mtu = IBV_MTU_1024;
    a.dest_qp_num = r->peer.qpn;
    a.rq_psn = r->peer.psn;
    if (r->rc_qp) {
        /* RC retransmission policy: timeout 14 (~135 ms), 7 retries, RNR
         * 7 with min_rnr_timer 1 — covers both wire loss (no PFC) and the
         * peer-posts-recvs-late race without giving up. UC rejects these
         * attrs, so they are RC-only.
         *
         * NOTE (2026-08-17): only min_rnr_timer + max_dest_rd_atomic ride
         * the RTR transition — the retry policy (timeout/retry_cnt/
         * rnr_retry/max_rd_atomic) belongs to RTS per the canonical
         * raw-verbs recipe (rdma-core ibv_rc_pingpong). Setting
         * IBV_QP_TIMEOUT|RETRY_CNT|RNR_RETRY on the RTR transition is
         * what mlx5 rejected with EINVAL (probe 2026-08-14 persisted the
         * wrong attribution; confirmed 2026-08-17: ibv_rc_pingpong RC
         * works on this NIC, and DS4_TP_RDMA_RC=1 failed only at RTR). */
        a.min_rnr_timer = 1;
        a.max_dest_rd_atomic = 1;
    }
    a.ah_attr.dlid = (uint16_t)r->peer.lid;
    a.ah_attr.port_num = 1;
    a.ah_attr.is_global = 1;
    memcpy(a.ah_attr.grh.dgid.raw, r->peer.gid, 16);
    a.ah_attr.grh.sgid_index = (uint8_t)r->gid_index;
    a.ah_attr.grh.hop_limit = 1;
    if (r->api.modify_qp(r->qp, &a,
            IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
            IBV_QP_RQ_PSN |
            (r->rc_qp ? (IBV_QP_MIN_RNR_TIMER |
                         IBV_QP_MAX_DEST_RD_ATOMIC) : 0)) != 0) {
        fprintf(stderr,
                "ds4-tp: RTR debug: type=%s peer qpn=%u psn=0x%x lid=%u "
                "gid_idx=%u mtu=%u timeout=%u retry=%u rnr=%u min_rnr=%u "
                "port=%u errno=%d\n",
                r->rc_qp ? "RC" : "UC", r->peer.qpn, r->peer.psn,
                r->peer.lid, r->gid_index, a.path_mtu, a.timeout, a.retry_cnt,
                a.rnr_retry, a.min_rnr_timer, a.ah_attr.port_num, errno);
        tp_set_err(err, errlen, "tp rdma: modify RTR: %s", strerror(errno));
        return 0;
    }
    memset(&a, 0, sizeof(a));
    a.qp_state = IBV_QPS_RTS;
    a.sq_psn = mine.psn;
    if (r->rc_qp) {
        /* RC retry policy lands here (canonical raw-verbs recipe; see the
         * RTR note above). timeout 14 (~135 ms), 7 retries, RNR 7 with
         * min_rnr_timer 1 (set at RTR) + max_rd_atomic — the same policy
         * ds4_tp previously tried to set on RTR, which mlx5 rejects. */
        a.timeout = 14;
        a.retry_cnt = 7;
        a.rnr_retry = 7;
        a.max_rd_atomic = 1;
    }
    if (r->api.modify_qp(r->qp, &a,
            IBV_QP_STATE | IBV_QP_SQ_PSN |
            (r->rc_qp ? (IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                         IBV_QP_RNR_RETRY | IBV_QP_MAX_QP_RD_ATOMIC) : 0)) != 0) {
        tp_set_err(err, errlen, "tp rdma: modify RTS: %s", strerror(errno));
        return 0;
    }
    /* The fast Qwen framing carries the guarded header and the routed
     * payload as one contiguous registered-SGE message.  Its bound is the
     * QP/device message size, not the 16-KiB bulk chunk constant: the probe
     * on this NIC reports max_msg_sz = 1 GiB, and the 16-row TP prefill
     * payload is ~160 KiB.  Keep a conservative 1-MiB software cap so the
     * receive ring stays inside the slab; a smaller device would fail the
     * post and fall back to the legacy TCP-header path. */
    r->fast_max_msg = 1024u * 1024u;
    if (tp->vec_bytes > 2ull * DS4_TP_RDMA_MAX_MSG) {
        tp_set_err(err, errlen,
                   "tp rdma: gate vector %llu bytes exceeds twice the driver's "
                   "%u message limit",
                   (unsigned long long)tp->vec_bytes, DS4_TP_RDMA_MAX_MSG);
        return 0;
    }
    if (tp->vec_bytes > DS4_TP_RDMA_MAX_MSG) {
        fprintf(stderr,
                "ds4-tp: rdma gate vectors ride as 2 chunked messages "
                "(%llu bytes > %u limit)\n",
                (unsigned long long)tp->vec_bytes, DS4_TP_RDMA_MAX_MSG);
    }
    /* Arm the row-gate lookahead window NOW (§7.20): the first decode
     * gate used to arm it, but the faster rank's first message could then
     * arrive before the slower rank armed its window — UC drops it
     * silently and the round times out (observed locally every run;
     * the same race is possible on the pair when one node lags). The
     * bulk-gate path drains this window before posting its own recvs
     * (drain_decode_window), so arming early is safe for prefills too. */
    if (!r->recv_window_active) {
        int ok = 1;
        for (uint64_t s = 1; ok && s <= DS4_TP_RDMA_RECV_WINDOW; s++)
            ok = tp_rdma_post_gate_recv(tp, s);
        if (ok) r->recv_window_active = true;
    }
    if (!tp_send_frame(tp->control_fd, DS4_TP_FRAME_RDMA_READY, NULL, 0)) {
        tp_set_err(err, errlen, "tp rdma: ready send failed");
        return 0;
    }
    uint32_t rtype = 0, rbytes = 0;
    if (!tp_read_frame_header(tp->control_fd, &rtype, &rbytes) ||
        rtype != DS4_TP_FRAME_RDMA_READY || rbytes != 0) {
        tp_set_err(err, errlen, "tp rdma: ready barrier failed");
        return 0;
    }
    return 1;
}

/* ibv_wc_status_str lives in librdma; resolve lazily to keep the dlopen-only
 * linkage discipline. */
static const char *tp_wc_status_str(int status) {
    static char buf[64];
    static const char *(*str_fn)(int);
    static int str_fn_loaded;
    if (!str_fn_loaded) {
        str_fn_loaded = 1;
        void *h = dlopen("libibverbs.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!h) h = dlopen("libibverbs.so", RTLD_NOW | RTLD_LOCAL);
        if (h) {
            str_fn = (const char *(*)(int))dlsym(h, "ibv_wc_status_str");
            /* handle intentionally leaked: the function pointer must stay
             * valid for the process lifetime */
        }
    }
    if (str_fn) return str_fn(status);
    snprintf(buf, sizeof(buf), "wc status %d", status);
    return buf;
}

/* Slab slot a given gate seq lands in.  DS4 fires every slot in order
 * (identity mapping); GLM's schedule from the hello skips dense layers
 * and the ATTN slots. */
static uint32_t tp_gate_slot(const ds4_tp *tp, uint64_t seq) {
    if (tp->gates_per_token == 0)
        return (uint32_t)((seq - 1) % tp->n_slots);
    return tp->gate_slot_start +
           (uint32_t)((seq - 1) % tp->gates_per_token) * tp->gate_slot_step;
}

/* Reap completions: send CQEs free send-queue slots, recv CQEs advance the
 * arrival watermark (UC is in-order, so gate seq recv completions arrive
 * monotonically).  Returns 0 on any completion error. */
static int tp_rdma_drain_cq(ds4_tp *tp) {
    ds4_tp_rdma *r = &tp->rdma;
    struct ibv_wc wc[16];
    int n = tp_audit_poll_cq(r->cq, 16, wc);
    if (n < 0) return 0;
    for (int i = 0; i < n; i++) {
        if (wc[i].status != IBV_WC_SUCCESS) {
            fprintf(stderr, "ds4-tp: rdma completion error: %s (wr_id %llu)\n",
                    tp_wc_status_str(wc[i].status),
                    (unsigned long long)wc[i].wr_id);
            return 0;
        }
        if (wc[i].opcode & IBV_WC_RECV) {
            if (wc[i].wr_id > r->recv_done) r->recv_done = wc[i].wr_id;
        } else if (r->send_outstanding > 0) {
            r->send_outstanding--;
        }
    }
    return 1;
}

/* Arm the receive for gate seq: UC delivery order pairs the peer's seq'th
 * send with our seq'th posted recv, landing it in the in-slot the combine
 * kernel reads. */
static int tp_rdma_post_gate_recv(ds4_tp *tp, uint64_t seq) {
    ds4_tp_rdma *r = &tp->rdma;
    const uint32_t slot = tp_gate_slot(tp, seq);
    const uintptr_t base =
        (uintptr_t)(tp->slab + tp->in_off + (uint64_t)slot * tp->vec_bytes);
    /* Vectors above the driver's 16KB message cap ride as two chunks
     * landing contiguously in the slot. UC delivery is in-order and both
     * sides post/send strictly in seq order, so the k'th send always
     * matches the k'th recv; only the FINAL chunk carries the seq as
     * wr_id, so the arrival watermark advances when the slot is whole. */
    uint64_t off = 0;
    while (off < tp->vec_bytes) {
        const uint64_t len = tp->vec_bytes - off > DS4_TP_RDMA_MAX_MSG ?
            DS4_TP_RDMA_MAX_MSG : tp->vec_bytes - off;
        const int last = off + len == tp->vec_bytes;
        struct ibv_sge sge;
        struct ibv_recv_wr wr, *bad = NULL;
        memset(&wr, 0, sizeof(wr));
        sge.addr = base + off;
        sge.length = (uint32_t)len;
        sge.lkey = r->mr->lkey;
        wr.wr_id = last ? seq : 0;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        if (tp_audit_post_recv(r->qp, &wr, &bad) != 0) {
            fprintf(stderr, "ds4-tp: rdma post_recv(seq %llu off %llu): %s\n",
                    (unsigned long long)seq, (unsigned long long)off,
                    strerror(errno));
            return 0;
        }
        off += len;
    }
    return 1;
}

/* One decode gate: ensure the receive window is armed, send our partial,
 * wait for the peer's receive completion, and advance the window. */
/* Forward decls (AUDIT-2026-08-17 F1 helpers defined with the sync code
 * below the exchange functions). */
static int tp_rdma_peer_aborted(ds4_tp *tp);
static int tp_rdma_gate_sync(ds4_tp *tp, int round_ok, double deadline);

/* One decode gate: ensure the receive window is armed, send our partial,
 * wait for the peer's receive completion, and advance the window. */
static int tp_rdma_gate_exchange(ds4_tp *tp, uint32_t layer, uint32_t gate, uint64_t seq) {
    ds4_tp_rdma *r = &tp->rdma;
    const uint32_t slot = layer * DS4_TP_GATES_PER_LAYER + gate;
    r->peer_abort_seen = false;
    if (tp_gate_trace()) {
        fprintf(stderr, "ds4-tp: gate trace l=%u g=%u seq=%llu want_slot=%u\n",
                layer, gate, (unsigned long long)seq, tp_gate_slot(tp, seq));
    }
    if (slot != tp_gate_slot(tp, seq)) {
        fprintf(stderr, "ds4-tp: gate order broke: layer %u gate %u vs seq %llu\n",
                layer, gate, (unsigned long long)seq);
        return 0;
    }
    /* AUDIT-2026-08-17 (F1): DS4_TP_RDMA_FAIL=1 injects the failure INTO
     * the round when the fast-status protocol is negotiated: the ABORT
     * byte goes out BEFORE any send, so the peer's recv can never
     * complete and its round wait must see the ABORT — deterministic
     * fallback, and it exercises the real abort path instead of a
     * post-hoc status lie. Legacy mode (no fast status) keeps the old
     * status-lie semantics via the sync's my_ok=0. */
    if (tp->rdma_fail_test && tp->rdma_fast_status) {
        const char abort = DS4_TP_RDMA_ABORT;
        const double dl = tp_now_sec() + (double)tp->gate_timeout_sec +
                          tp_status_timeout_sec();
        if (!tp_write_full_dl(tp->data_fd, &abort, 1, dl)) {
            fprintf(stderr, "ds4-tp: rdma_fail_test abort write failed\n");
            return 0;
        }
        return 0;
    }
    const uintptr_t send_base =
        (uintptr_t)(tp->slab + tp->out_off + (uint64_t)slot * tp->vec_bytes);
    pthread_mutex_lock(&r->post_lock);
    int ok = 1;
    if (!r->recv_window_active) {
        for (uint64_t s = seq; ok && s < seq + DS4_TP_RDMA_RECV_WINDOW; s++)
            ok = tp_rdma_post_gate_recv(tp, s);
        if (ok) r->recv_window_active = true;
    }
    for (uint64_t off = 0; ok && off < tp->vec_bytes; ) {
        const uint64_t len = tp->vec_bytes - off > DS4_TP_RDMA_MAX_MSG ?
            DS4_TP_RDMA_MAX_MSG : tp->vec_bytes - off;
        struct ibv_sge sge;
        struct ibv_send_wr wr, *bad = NULL;
        memset(&wr, 0, sizeof(wr));
        sge.addr = send_base + off;
        sge.length = (uint32_t)len;
        sge.lkey = r->mr->lkey;
        wr.wr_id = seq;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_SEND;
        wr.send_flags = IBV_SEND_SIGNALED;
        ok = tp_audit_post_send(r->qp, &wr, &bad) == 0;
        if (!ok) {
            fprintf(stderr, "ds4-tp: rdma post_send: %s\n", strerror(errno));
        } else {
            r->send_outstanding++;
        }
        off += len;
    }

    double deadline = 0.0;
    uint32_t peer_poll = 0;
    while (ok && r->recv_done < seq) {
        ok = tp_rdma_drain_cq(tp);
        if (!ok) break;
        /* F1: the peer's ABORT (its round failed, or the test hook)
         * must bail this wait early — its recv will never complete.
         * Checked at a tighter cadence than tp_peer_closed so the
         * fallback's TCP exchange has the whole deadline left. */
        if (tp->rdma_fast_status && (peer_poll & 0xfffu) == 0 &&
            tp_rdma_peer_aborted(tp)) {
            fprintf(stderr,
                    "ds4-tp: peer aborted RDMA gate seq %llu\n",
                    (unsigned long long)seq);
            ok = 0;
            break;
        }
        if ((peer_poll++ & 0x3fffu) == 0 && tp_peer_closed(tp)) {
            fprintf(stderr, "ds4-tp: peer disconnected during RDMA gate\n");
            ok = 0;
        }
        if (deadline == 0.0) deadline = tp_now_sec() + (double)tp->gate_timeout_sec;
        else if (tp_now_sec() > deadline) {
            fprintf(stderr, "ds4-tp: timeout waiting gate seq %llu (recv_done %llu)\n",
                    (unsigned long long)seq, (unsigned long long)r->recv_done);
            ok = 0;
        }
    }
    if (ok) ok = tp_rdma_post_gate_recv(tp, seq + DS4_TP_RDMA_RECV_WINDOW);
    if (ok) r->last_gate_seq = seq;
    /* F1: the peer's ABORT can land while the round is finishing (it
     * failed after its own send landed). The fast path skips the status
     * sync, so a missed abort would desync the fallback — check once more
     * before declaring success. */
    if (ok && tp->rdma_fast_status && tp_rdma_peer_aborted(tp)) {
        fprintf(stderr,
                "ds4-tp: peer aborted RDMA gate seq %llu (post-round)\n",
                (unsigned long long)seq);
        ok = 0;
    }
    pthread_mutex_unlock(&r->post_lock);
    return ok;
}

static int tp_rdma_big_gate_capable(const ds4_tp *tp) {
    const uint64_t stage_bytes =
        (uint64_t)DS4_TP_RDMA_BULK_SLOTS * DS4_TP_RDMA_MAX_MSG;
    const uint64_t batch_region_bytes =
        (uint64_t)tp->n_layer * DS4_TP_BATCH_MAX_ROWS * tp->vec_bytes;
    return tp->rdma.qp && tp->rdma.mr && batch_region_bytes >= stage_bytes;
}

/* Decode keeps a lookahead window of receives on the latency QP. Before a
 * later prompt can reuse that QP for bulk rows, consume those receives with
 * dummy sends on both ranks. The TCP big-gate header exchange is the barrier
 * that guarantees both sides have reached this transition. */
static int tp_rdma_drain_decode_window(ds4_tp *tp) {
    ds4_tp_rdma *r = &tp->rdma;
    if (!r->recv_window_active) return 1;
    /* AUDIT-2026-08-24: the three pair failures (retire5 seq 818, E2 seq
     * 174, E3 seq 44) all stalled the LEADER's bulk round with its sends
     * completed and ZERO peer chunks received — the signature of rank
     * divergence in the decode-window state across the row→bulk gate
     * transition. Trace the drain decision and counts so a failing rerun
     * pins which side skipped or mis-counted. */
    if (tp_gate_trace())
        fprintf(stderr,
                "ds4-tp: trace drain start window=%d bulk_done=%llu "
                "latency_recv=%llu\n",
                r->recv_window_active,
                (unsigned long long)r->bulk_recv_done,
                (unsigned long long)r->recv_done);

    const uint32_t chunks_per_gate =
        (uint32_t)((tp->vec_bytes + DS4_TP_RDMA_MAX_MSG - 1u) /
                   DS4_TP_RDMA_MAX_MSG);
    const uint32_t nwr = DS4_TP_RDMA_RECV_WINDOW * chunks_per_gate;
    struct ibv_sge sge[DS4_TP_RDMA_RECV_WINDOW * 2u];
    struct ibv_send_wr wr[DS4_TP_RDMA_RECV_WINDOW * 2u];
    memset(wr, 0, sizeof(wr));
    uint8_t *scratch = tp->slab + tp->batch_out_off;
    uint32_t wi = 0;
    for (uint32_t gate = 0; gate < DS4_TP_RDMA_RECV_WINDOW; gate++) {
        for (uint64_t off = 0; off < tp->vec_bytes; ) {
            const uint64_t len = tp->vec_bytes - off > DS4_TP_RDMA_MAX_MSG ?
                DS4_TP_RDMA_MAX_MSG : tp->vec_bytes - off;
            sge[wi] = (struct ibv_sge) {
                .addr = (uintptr_t)(scratch + off),
                .length = (uint32_t)len,
                .lkey = r->mr->lkey,
            };
            wr[wi].wr_id = DS4_TP_RDMA_BULK_WR_TAG | ((uint64_t)wi + 1u);
            wr[wi].sg_list = &sge[wi];
            wr[wi].num_sge = 1;
            wr[wi].opcode = IBV_WR_SEND;
            wr[wi].send_flags = wi + 1u == nwr ? IBV_SEND_SIGNALED : 0;
            if (wi > 0) wr[wi - 1u].next = &wr[wi];
            wi++;
            off += len;
        }
    }

    pthread_mutex_lock(&r->post_lock);
    struct ibv_send_wr *bad = NULL;
    if (tp_audit_post_send(r->qp, wr, &bad) != 0) {
        fprintf(stderr, "ds4-tp: rdma receive-window drain post failed: %s\n",
                strerror(errno));
        pthread_mutex_unlock(&r->post_lock);
        return 0;
    }

    uint32_t recv_done = 0;
    int send_done = 0;
    const double deadline = tp_now_sec() + (double)tp->gate_timeout_sec;
    uint32_t peer_poll = 0;
    while (recv_done < nwr || !send_done) {
        struct ibv_wc wc[DS4_TP_RDMA_RECV_WINDOW * 2u + 1u];
        int n = tp_audit_poll_cq(r->cq,
                           (int)(DS4_TP_RDMA_RECV_WINDOW * 2u + 1u), wc);
        if (n < 0) {
            pthread_mutex_unlock(&r->post_lock);
            return 0;
        }
        for (int i = 0; i < n; i++) {
            if (wc[i].status != IBV_WC_SUCCESS) {
                fprintf(stderr, "ds4-tp: rdma receive-window drain: %s\n",
                        tp_wc_status_str(wc[i].status));
                pthread_mutex_unlock(&r->post_lock);
                return 0;
            }
            if (wc[i].opcode & IBV_WC_RECV) {
                /* Only the WINDOW recvs (gate-seq wr_ids) count toward the
                 * drain. The pre-posted ROUND recvs (BULK-tagged) can also
                 * complete here when the peer finished ITS drain early
                 * (gate-1 skew, run 6): they are credited to the round's
                 * monotonic counter instead, or the round would time out on
                 * WCs the drain already consumed (AUDIT 3.5). */
                if (wc[i].wr_id & DS4_TP_RDMA_BULK_WR_TAG)
                    r->bulk_recv_done++;
                else
                    recv_done++;
            } else if (wc[i].wr_id & DS4_TP_RDMA_BULK_WR_TAG) {
                send_done = 1;
            } else if (r->send_outstanding > 0) {
                r->send_outstanding--;
            }
        }
        if ((peer_poll++ & 0x3fffu) == 0 && tp_peer_closed(tp)) {
            fprintf(stderr,
                    "ds4-tp: peer disconnected while draining RDMA receives\n");
            pthread_mutex_unlock(&r->post_lock);
            return 0;
        }
        if (tp_now_sec() > deadline) {
            fprintf(stderr,
                    "ds4-tp: timeout draining RDMA receive window (%u/%u)\n",
                    recv_done, nwr);
            pthread_mutex_unlock(&r->post_lock);
            return 0;
        }
    }
    r->recv_done = r->last_gate_seq;
    r->recv_window_active = false;
    if (tp_gate_trace())
        fprintf(stderr,
                "ds4-tp: trace drain done nwr=%u\n", nwr);
    pthread_mutex_unlock(&r->post_lock);
    return 1;
}

/* Pre-post the big/batch gate round's recvs BEFORE the drain (§7.22).
 * The gate-1 skew (worker's smaller pipeline cache → later arrival, 10+
 * s behind the leader, run 6) lets the peer complete ITS drain
 * instantly (its window recvs were already filled by our dummy sends
 * during the skew) and post its round sends before we post our round
 * recvs — UC drops sends with no recv posted, silently (run 6: leader
 * 0/11 recvs, worker 11/11, no timeout line on the worker). Posting our
 * round recvs before the drain's dummy sends keeps the QP FIFO aligned:
 * window recvs (setup) → round recvs → drain dummy sends → round sends,
 * so the peer's round sends always find a posted recv. The round then
 * skips its own recv post for the first chunk batch. */
static int tp_rdma_big_gate_post_first_recvs(ds4_tp *tp, const void *in,
                                             uint64_t bytes) {
    ds4_tp_rdma *r = &tp->rdma;
    /* NOTE: do NOT reject when recv_window_active is set — this runs
     * BEFORE tp_rdma_drain_decode_window, when the decode window is still
     * armed (it was armed at transport setup, §7.20). The round recvs are
     * posted AFTER the window recvs in the QP, and UC FIFO matches the
     * peer's drain dummy sends to the window recvs and its round sends to
     * the round recvs — the pre-drain post is exactly what closes the
     * §7.22 race. Only the RDMA capability gate applies here. */
    if (!tp_rdma_big_gate_capable(tp)) return 0;
    const uintptr_t slab_lo = (uintptr_t)tp->slab;
    const uintptr_t slab_hi = slab_lo + tp->slab_bytes;
    const uintptr_t in_lo = (uintptr_t)in;
    const bool direct =
        in_lo >= slab_lo && in_lo <= slab_hi && bytes <= slab_hi - in_lo;
    uint8_t *stage_recv = tp->slab + tp->batch_in_off;
    uint32_t chunks = (uint32_t)((bytes + DS4_TP_RDMA_MAX_MSG - 1u) /
                                 DS4_TP_RDMA_MAX_MSG);
    if (chunks > DS4_TP_RDMA_BULK_SLOTS)
        chunks = DS4_TP_RDMA_BULK_SLOTS;
    struct ibv_sge sge[DS4_TP_RDMA_BULK_SLOTS];
    struct ibv_recv_wr wr[DS4_TP_RDMA_BULK_SLOTS];
    memset(wr, 0, sizeof(wr));
    uint64_t off = 0;
    for (uint32_t i = 0; i < chunks; i++) {
        const uint64_t left = bytes - off;
        const uint32_t len = left > DS4_TP_RDMA_MAX_MSG ?
            DS4_TP_RDMA_MAX_MSG : (uint32_t)left;
        sge[i] = (struct ibv_sge) {
            .addr = direct ? in_lo + off :
                             (uintptr_t)(stage_recv +
                                         (uint64_t)i * DS4_TP_RDMA_MAX_MSG),
            .length = len,
            .lkey = r->mr->lkey,
        };
        wr[i].wr_id = DS4_TP_RDMA_BULK_WR_TAG | ((uint64_t)i + 1u);
        wr[i].sg_list = &sge[i];
        wr[i].num_sge = 1;
        wr[i].next = i + 1u < chunks ? &wr[i + 1u] : NULL;
        off += len;
    }
    struct ibv_recv_wr *bad = NULL;
    if (tp_audit_post_recv(r->qp, wr, &bad) != 0) {
        fprintf(stderr, "ds4-tp: bulk rdma pre-drain post_recv: %s\n",
                strerror(errno));
        return 0;
    }
    return 1;
}

/* Large prefill row swaps share the latency QP.  No future decode receives
 * are queued, so each round can post its 1 MiB receive window before sending
 * the matching 16 KiB messages.  Verify scratch provides already-registered
 * staging memory and is idle during normal prefill.  `first_recvs_posted`
 * skips the recv post of the first chunk batch (the caller pre-posted them
 * before the drain, §7.22).  `deadline` is the exchange deadline anchored at
 * the header handshake completion (AUDIT 3.3): every round, the status sync
 * and the fallback must finish inside it, or the GPU spin bound could exit
 * with stale partials while the exchange still runs (run-5 cascade). */
static int tp_rdma_big_gate_exchange(ds4_tp *tp,
                                     const void *out,
                                     void *in,
                                     uint64_t bytes,
                                     int first_recvs_posted,
                                     uint64_t recv_anchor_base,
                                     double deadline) {
    ds4_tp_rdma *r = &tp->rdma;
    if (!tp_rdma_big_gate_capable(tp) || r->recv_window_active) return 0;
    r->peer_abort_seen = false;
    /* AUDIT-2026-08-17 (F1): DS4_TP_RDMA_FAIL=1 injects the failure into
     * the round (ABORT byte before any send — the peer's round cannot
     * complete and must see the abort; deterministic fallback). Same
     * semantics as the row-gate hook. */
    if (tp->rdma_fail_test && tp->rdma_fast_status) {
        const char abort = DS4_TP_RDMA_ABORT;
        if (!tp_write_full_dl(tp->data_fd, &abort, 1, deadline)) return 0;
        return 0;
    }

    /* Payloads already inside the registered slab (verify batches) can ride
     * directly. Ordinary prefill tensors use the idle verify regions as
     * registered staging because their standalone MTLBuffers are not in the
     * NIC memory region. */
    const uintptr_t slab_lo = (uintptr_t)tp->slab;
    const uintptr_t slab_hi = slab_lo + tp->slab_bytes;
    const uintptr_t out_lo = (uintptr_t)out;
    const uintptr_t in_lo = (uintptr_t)in;
    const bool direct =
        out_lo >= slab_lo && out_lo <= slab_hi && bytes <= slab_hi - out_lo &&
        in_lo >= slab_lo && in_lo <= slab_hi && bytes <= slab_hi - in_lo;
    uint8_t *stage_send = tp->slab + tp->batch_out_off;
    uint8_t *stage_recv = tp->slab + tp->batch_in_off;
    /* Double-buffered recv staging (AUDIT 3.6): when the batch region is at
     * least 2 MiB, each round posts the NEXT round's recvs right after its
     * own sends. The peer can only send round N+1 after OUR round N sends
     * land (its recv target) and our round N+1 sends leave our NIC after
     * our round N sends, so in-order UC always finds the peer's recvs
     * posted — and vice versa. The alternate 1 MiB half keeps the
     * ahead-post from overwriting this round's data before the copy-out.
     * Small slabs (batch region < 2 MiB) fall back to posting each round's
     * recvs at its start (old behavior; the race window is theoretical for
     * sub-MiB payloads). */
    const uint64_t batch_region =
        (uint64_t)tp->n_layer * DS4_TP_BATCH_MAX_ROWS * tp->vec_bytes;
    const bool double_buf = batch_region >= 2ull * DS4_TP_RDMA_BULK_BYTES;
    uint64_t off = 0;
    uint64_t target = 0;      /* cumulative bulk-recv completion target */
    double stage_send_ms = 0.0;
    double stage_recv_ms = 0.0;
    /* bulk_recv_done is monotonic across exchanges. AUDIT-2026-08-24: the
     * anchor MUST be the counter value from BEFORE this gate's
     * post_first_recvs (passed in by the caller) — NOT re-read here after
     * the drain. When a fast peer completes its whole gate while our
     * drain is still running (the E4 shape: leader blocked ~2 s in the
     * header handshake, worker blasted its chunks through), the drain
     * counts those chunk WCs as "extra" bulk completions (AUDIT 3.5
     * credit) and an after-drain anchor then waits for DUPLICATE
     * completions that never come: timeout with the correct data already
     * sitting in the round-0 staging (E4 seq 818: leader anchor 2195
     * waiting for 2197, worker ok in 0.5 ms). */
    const uint64_t recv_anchor = recv_anchor_base;
    if (tp_gate_trace())
        fprintf(stderr,
                "ds4-tp: trace big/batch exchange bytes=%llu direct=%d "
                "first_recvs=%d anchor=%llu(after-drain %llu) window_active=%d\n",
                (unsigned long long)bytes, direct, first_recvs_posted,
                (unsigned long long)recv_anchor,
                (unsigned long long)r->bulk_recv_done,
                r->recv_window_active);
    uint32_t round_idx = 0;   /* 0-based; recv staging half = round_idx & 1 */
    int recvs_pending = first_recvs_posted; /* round 0 recvs pre-posted */
    while (off < bytes) {
        const uint64_t remaining = bytes - off;
        uint32_t chunks = (uint32_t)((remaining + DS4_TP_RDMA_MAX_MSG - 1u) /
                                     DS4_TP_RDMA_MAX_MSG);
        if (chunks > DS4_TP_RDMA_BULK_SLOTS)
            chunks = DS4_TP_RDMA_BULK_SLOTS;

        uint32_t lens[DS4_TP_RDMA_BULK_SLOTS];
        uint64_t chunk_off[DS4_TP_RDMA_BULK_SLOTS];
        uint64_t round_bytes = 0;
        for (uint32_t i = 0; i < chunks; i++) {
            const uint64_t left = remaining - round_bytes;
            lens[i] = (uint32_t)(left > DS4_TP_RDMA_MAX_MSG ?
                                 DS4_TP_RDMA_MAX_MSG : left);
            chunk_off[i] = direct ? round_bytes :
                (uint64_t)i * DS4_TP_RDMA_MAX_MSG;
            if (!direct) {
                const double copy_t0 = tp_now_sec();
                /* P0-1: ponte de cópia com kill switch (default ON). */
                tp_big_stage_copy_tx(stage_send + chunk_off[i],
                                     (const uint8_t *)out + off + round_bytes,
                                     lens[i]);
                stage_send_ms += (tp_now_sec() - copy_t0) * 1e3;
            }
            round_bytes += lens[i];
        }
        const uintptr_t recv_half = double_buf ?
            (uintptr_t)(round_idx & 1u) * DS4_TP_RDMA_BULK_BYTES : 0;

        if (!recvs_pending) {
            /* First chunk batch: the caller pre-posted the recvs before the
             * drain (§7.22) so the peer's round sends can never arrive with
             * no recv posted (UC drops them silently — run 6: leader 0/11).
             * Later rounds were posted ahead when double_buf, or land here. */
            struct ibv_sge recv_sge[DS4_TP_RDMA_BULK_SLOTS];
            struct ibv_recv_wr recv_wr[DS4_TP_RDMA_BULK_SLOTS];
            memset(recv_wr, 0, sizeof(recv_wr));
            for (uint32_t i = 0; i < chunks; i++) {
                recv_sge[i] = (struct ibv_sge) {
                    .addr = direct ? in_lo + off + chunk_off[i] :
                             (uintptr_t)(stage_recv + recv_half +
                                         chunk_off[i]),
                    .length = lens[i],
                    .lkey = r->mr->lkey,
                };
                recv_wr[i].wr_id = DS4_TP_RDMA_BULK_WR_TAG | ((uint64_t)i + 1u);
                recv_wr[i].sg_list = &recv_sge[i];
                recv_wr[i].num_sge = 1;
                recv_wr[i].next = i + 1u < chunks ? &recv_wr[i + 1u] : NULL;
            }
            struct ibv_recv_wr *bad_recv = NULL;
            if (tp_audit_post_recv(r->qp, recv_wr, &bad_recv) != 0) {
                fprintf(stderr, "ds4-tp: bulk rdma post_recv: %s\n",
                        strerror(errno));
                return 0;
            }
        }
        recvs_pending = 0;
        atomic_thread_fence(memory_order_release);
        struct ibv_sge send_sge[DS4_TP_RDMA_BULK_SLOTS];
        struct ibv_send_wr send_wr[DS4_TP_RDMA_BULK_SLOTS];
        memset(send_wr, 0, sizeof(send_wr));
        for (uint32_t i = 0; i < chunks; i++) {
            send_sge[i] = (struct ibv_sge) {
                .addr = direct ? out_lo + off + chunk_off[i] :
                                 (uintptr_t)(stage_send + chunk_off[i]),
                .length = lens[i],
                .lkey = r->mr->lkey,
            };
            send_wr[i].wr_id = DS4_TP_RDMA_BULK_WR_TAG | ((uint64_t)i + 1u);
            send_wr[i].sg_list = &send_sge[i];
            send_wr[i].num_sge = 1;
            send_wr[i].opcode = IBV_WR_SEND;
            send_wr[i].send_flags = i + 1u == chunks ? IBV_SEND_SIGNALED : 0;
            send_wr[i].next = i + 1u < chunks ? &send_wr[i + 1u] : NULL;
        }
        struct ibv_send_wr *bad_send = NULL;
        if (tp_audit_post_send(r->qp, send_wr, &bad_send) != 0) {
            fprintf(stderr, "ds4-tp: bulk rdma post_send: %s\n",
                    strerror(errno));
            return 0;
        }

        /* Post the NEXT round's recvs ahead of its sends (AUDIT 3.6): see
         * the double_buf comment. The ahead-posted recvs land in the other
         * staging half; their completions only advance the monotonic target
         * of the next round. */
        if (double_buf && off + round_bytes < bytes) {
            const uint64_t rem2 = bytes - off - round_bytes;
            uint32_t chunks2 = (uint32_t)((rem2 + DS4_TP_RDMA_MAX_MSG - 1u) /
                                          DS4_TP_RDMA_MAX_MSG);
            if (chunks2 > DS4_TP_RDMA_BULK_SLOTS)
                chunks2 = DS4_TP_RDMA_BULK_SLOTS;
            struct ibv_sge recv_sge[DS4_TP_RDMA_BULK_SLOTS];
            struct ibv_recv_wr recv_wr[DS4_TP_RDMA_BULK_SLOTS];
            memset(recv_wr, 0, sizeof(recv_wr));
            const uintptr_t base2 = direct ? in_lo + off + round_bytes :
                (uintptr_t)(stage_recv +
                            (uint64_t)((round_idx + 1u) & 1u) *
                                DS4_TP_RDMA_BULK_BYTES);
            uint64_t rb2 = 0;
            for (uint32_t i = 0; i < chunks2; i++) {
                const uint64_t left = rem2 - rb2;
                const uint32_t len2 = (uint32_t)(left > DS4_TP_RDMA_MAX_MSG ?
                                                 DS4_TP_RDMA_MAX_MSG : left);
                recv_sge[i] = (struct ibv_sge) {
                    .addr = base2 + (direct ? rb2 :
                                     (uint64_t)i * DS4_TP_RDMA_MAX_MSG),
                    .length = len2,
                    .lkey = r->mr->lkey,
                };
                recv_wr[i].wr_id = DS4_TP_RDMA_BULK_WR_TAG | ((uint64_t)i + 1u);
                recv_wr[i].sg_list = &recv_sge[i];
                recv_wr[i].num_sge = 1;
                recv_wr[i].next = i + 1u < chunks2 ? &recv_wr[i + 1u] : NULL;
                rb2 += len2;
            }
            struct ibv_recv_wr *bad_recv = NULL;
            if (tp_audit_post_recv(r->qp, recv_wr, &bad_recv) != 0) {
                fprintf(stderr, "ds4-tp: bulk rdma ahead-post_recv: %s\n",
                        strerror(errno));
                return 0;
            }
            recvs_pending = 1;
        }

        /* Round completion: the monotonic bulk_recv_done counts EVERY bulk
         * recv completion polled so far (including ones the drain consumed
         * and this round's ahead-posted next-round recvs), so per-round
         * wr_id filtering is unnecessary — the target is cumulative and
         * anchored at the exchange start (recv_anchor). The round deadline
         * is the exchange deadline but capped at a few seconds: a round
         * that stalls that long on UC is lost, not slow (see
         * tp_rdma_round_timeout_sec) — fail it and let the TCP fallback
         * carry the payload while the exchange deadline still has room. */
        target += chunks;
        int send_done = 0;
        uint32_t peer_poll = 0;
        const double round_deadline =
            tp_now_sec() + tp_rdma_round_timeout_sec();
        while (r->bulk_recv_done < recv_anchor + target || !send_done) {
            struct ibv_wc wc[DS4_TP_RDMA_BULK_SLOTS + 1u];
            int n = tp_audit_poll_cq(r->cq,
                               (int)(DS4_TP_RDMA_BULK_SLOTS + 1u), wc);
            if (n < 0) return 0;
            for (int i = 0; i < n; i++) {
                if (wc[i].status != IBV_WC_SUCCESS) {
                    fprintf(stderr,
                            "ds4-tp: bulk rdma completion error: %s\n",
                            tp_wc_status_str(wc[i].status));
                    return 0;
                }
                if ((wc[i].wr_id & DS4_TP_RDMA_BULK_WR_TAG) == 0) {
                    /* A final latency-QP send completion can remain queued
                     * when a later prompt starts a bulk gate. */
                    if (wc[i].opcode & IBV_WC_RECV) {
                        if (wc[i].wr_id > r->recv_done)
                            r->recv_done = wc[i].wr_id;
                    } else if (r->send_outstanding > 0) {
                        r->send_outstanding--;
                    }
                    continue;
                }
                if (wc[i].opcode & IBV_WC_RECV) r->bulk_recv_done++;
                else send_done = 1;
            }
            /* F1: the peer's ABORT (its round failed, or the test hook)
             * bails this round early so the fallback keeps its deadline. */
            if (tp->rdma_fast_status && (peer_poll & 0xfffu) == 0 &&
                tp_rdma_peer_aborted(tp)) {
                fprintf(stderr,
                        "ds4-tp: peer aborted bulk RDMA gate\n");
                return 0;
            }
            if ((peer_poll++ & 0x3fffu) == 0 && tp_peer_closed(tp)) {
                fprintf(stderr,
                        "ds4-tp: peer disconnected during bulk RDMA gate\n");
                return 0;
            }
            if (tp_now_sec() > round_deadline || tp_now_sec() > deadline) {
                fprintf(stderr,
                        "ds4-tp: timeout waiting for bulk RDMA round "
                        "(%llu/%llu recvs, send=%d)\n",
                        (unsigned long long)(r->bulk_recv_done - recv_anchor),
                        (unsigned long long)target, send_done);
                return 0;
            }
        }
        atomic_thread_fence(memory_order_acquire);
        if (!direct) {
            const double copy_t0 = tp_now_sec();
            round_bytes = 0;
            for (uint32_t i = 0; i < chunks; i++) {
                memcpy((uint8_t *)in + off + round_bytes,
                       stage_recv + recv_half + chunk_off[i], lens[i]);
                round_bytes += lens[i];
            }
            stage_recv_ms += (tp_now_sec() - copy_t0) * 1e3;
        }
        off += round_bytes;
        round_idx++;
    }
    if (tp_gate_trace() && !direct)
        fprintf(stderr,
                "ds4-tp: trace rdma staging send=%.3fms recv=%.3fms "
                "bytes=%llu\n",
                stage_send_ms, stage_recv_ms,
                (unsigned long long)bytes);
    if (g_tp_gate_audit_io.active)
        g_tp_gate_audit_io.rdma_copy_ms += stage_send_ms + stage_recv_ms;
    return 1;
}

static void tp_rdma_close(ds4_tp *tp) {
    ds4_tp_rdma *r = &tp->rdma;
    if (r->qp) r->api.destroy_qp(r->qp);
    if (r->mr) r->api.dereg_mr(r->mr);
    if (r->cq) r->api.destroy_cq(r->cq);
    if (r->pd) r->api.dealloc_pd(r->pd);
    if (r->ctx) r->api.close_device(r->ctx);
    r->qp = NULL; r->mr = NULL; r->cq = NULL; r->pd = NULL; r->ctx = NULL;
}

#endif /* DS4_TP_HAVE_VERBS */

/* ------------------------------------------------------------------------
 * Bring-up.
 * --------------------------------------------------------------------- */

static int tp_hello_exchange(ds4_tp *tp, const ds4_tp_identity *id, int rdma_ok,
                             char *err, size_t errlen) {
    const char *qwen_fast_env = getenv("DS4_QWEN_RDMA_FAST_GATE");
    /* The Qwen full-gate RC framing is now the production Qwen default.  A
     * paired `DS4_QWEN_RDMA_FAST_GATE=0` remains the explicit rollback for
     * A/B and incident recovery.  DeepSeek never reaches this branch because
     * its model-family bit is not Qwen. */
    const bool qwen_fast_requested =
        id->model_family == DS4_TP_MODEL_FAMILY_QWEN4_EXP &&
        !(qwen_fast_env && qwen_fast_env[0] &&
          (!strcmp(qwen_fast_env, "0") ||
           !strcasecmp(qwen_fast_env, "false") ||
           !strcasecmp(qwen_fast_env, "off")));
    /* AUDIT-2026-09-13 A6 + AUDIT-2026-09-14 A8/P0: dense-split schedule
     * contract.  ATTN/GDN change the gate count (one extra ATTN-role gate
     * per dense layer/chunk); SHARED rides the existing FFN gate but still
     * changes numerics, so all three must agree before the first exchange.
     * Unified parsing (ds4_tp_qwen_*_requested) is the single source of
     * truth shared with the ds4.c engine guard — no duplicated env rules.
     * Qwen-only: DeepSeek (model_family != QWEN4_EXP) never sets these
     * bits, so its handshake is unchanged. */
    const bool qwen_is_qwen =
        id->model_family == DS4_TP_MODEL_FAMILY_QWEN4_EXP;
    /* Fast-limit snapshot for the Qwen MTP verify ABI: both ranks must
     * resolve the same rows/ring from the shared env before any gate is
     * posted (a one-sided ring size would desync the receive slots). */
    uint32_t qwen_fast_rows = 0, qwen_fast_ring = 0;
    if (qwen_is_qwen)
        ds4_tp_qwen_fast_limits(&qwen_fast_rows, &qwen_fast_ring, NULL);
    const bool qwen_attn_split_requested =
        qwen_is_qwen && ds4_tp_qwen_attn_split_requested();
    const bool qwen_gdn_split_requested =
        qwen_is_qwen && ds4_tp_qwen_gdn_split_requested();
    const bool qwen_shared_split_requested =
        qwen_is_qwen && ds4_tp_qwen_shared_split_requested();
    /* AUDIT-2026-09-14 §7.1/P2: integral-TP modes.  Bits clear = current
     * production (EP + replicated dense/HC).  Qwen-only like the splits
     * above; DeepSeek handshake unchanged. */
    const bool qwen_expert_tp_requested =
        qwen_is_qwen && ds4_tp_qwen_expert_tp_requested();
    const bool qwen_dense_heads_requested =
        qwen_is_qwen && ds4_tp_qwen_dense_heads_requested();
    const bool qwen_hc_dist_requested =
        qwen_is_qwen && ds4_tp_qwen_hc_distributed_requested();
    ds4_tp_hello_fixed mine = {
        .magic = DS4_TP_MAGIC,
        .version = DS4_TP_PROTOCOL_VERSION,
        .role = (uint32_t)tp->opt.role,
        .rdma_ok = (uint32_t)rdma_ok,
        .gguf_bytes = id->gguf_bytes,
        .model_id = id->model_id,
        .n_layer = id->n_layer,
        .n_embd = id->n_embd,
        .n_vocab = id->n_vocab,
        .quant_bits = id->quant_bits,
        .ctx_size = id->ctx_size,
        .gate_slot_start = id->gate_slot_start,
        .gate_slot_step = id->gate_slot_step,
        .gates_per_token = id->gates_per_token,
        .expert_percent = id->expert_percent,
        .backend = id->backend,
        .model_family = id->model_family,
        .partition_abi = id->partition_abi,
        .model_identity_hash = id->model_identity_hash,
        .world_size = id->world_size,
        .max_verify_rows = id->max_verify_rows,
        .tp_contract = id->tp_contract,
        .vocab_split = id->vocab_split,
        .continuation_cap = id->continuation_cap,
        .qwen_mtp_abi = qwen_is_qwen ? id->qwen_mtp_abi : 0u,
        .qwen_verify_caps = qwen_is_qwen ? id->qwen_verify_caps : 0u,
        .qwen_verify_policies = qwen_is_qwen ? id->qwen_verify_policies : 0u,
        .qwen_max_m = qwen_is_qwen ? id->qwen_max_m : 0u,
        .dspark_caps = qwen_is_qwen ? 0u : id->dspark_caps,
        .qwen_fast_rows = qwen_is_qwen ? qwen_fast_rows : 0u,
        .qwen_fast_frags = qwen_is_qwen ? ds4_tp_qwen_fast_fragments() : 0u,
        .qwen_fast_ring = qwen_is_qwen ? qwen_fast_ring : 0u,
        .flags = DS4_TP_HELLO_RDMA_FAST_STATUS |
                 (qwen_fast_requested ? DS4_TP_HELLO_QWEN_FAST_GATE : 0u) |
                 (qwen_attn_split_requested ?
                      DS4_TP_HELLO_QWEN_ATTN_SPLIT : 0u) |
                 (qwen_gdn_split_requested ?
                      DS4_TP_HELLO_QWEN_GDN_SPLIT : 0u) |
                 (qwen_shared_split_requested ?
                      DS4_TP_HELLO_QWEN_SHARED_SPLIT : 0u) |
                 (qwen_expert_tp_requested ?
                      DS4_TP_HELLO_QWEN_EXPERT_TP : 0u) |
                 (qwen_dense_heads_requested ?
                      DS4_TP_HELLO_QWEN_DENSE_HEADS : 0u) |
                 (qwen_hc_dist_requested ?
                      DS4_TP_HELLO_QWEN_HC_DISTRIBUTED : 0u),
    };
    ds4_tp_hello_fixed theirs;
    if (!tp_write_full(tp->control_fd, &mine, sizeof(mine)) ||
        !tp_read_full(tp->control_fd, &theirs, sizeof(theirs))) {
        tp_set_err(err, errlen, "tp hello exchange failed");
        return 0;
    }
    if (theirs.magic != DS4_TP_MAGIC) {
        tp_set_err(err, errlen, "tp hello: bad magic (mixed byte order or wrong peer?)");
        return 0;
    }
    if (theirs.version != DS4_TP_PROTOCOL_VERSION) {
        tp_set_err(err, errlen, "tp hello: protocol version %u != %u",
                   theirs.version, DS4_TP_PROTOCOL_VERSION);
        return 0;
    }
    if (!tp_hello_contract_valid(&mine) || !tp_hello_contract_valid(&theirs)) {
        tp_set_err(err, errlen,
                   "tp hello: invalid model contract (Qwen requires "
                   "world=2, contiguous partition ABI and vocab_split 0/1)");
        return 0;
    }
    if (theirs.backend != 0 && mine.backend != 0 &&
        theirs.backend != mine.backend) {
        tp_set_err(err, errlen,
                   "tp hello: backend mismatch (peer %s vs %s); run both "
                   "ranks with --cuda or both with --vulkan",
                   ds4_backend_name((ds4_backend)(theirs.backend - 1u)),
                   ds4_backend_name((ds4_backend)(mine.backend - 1u)));
        return 0;
    }
    if (theirs.role == mine.role) {
        tp_set_err(err, errlen, "tp hello: both sides claim role %u", mine.role);
        return 0;
    }
    /* Phase 7a: the Qwen MTP verify ABI is part of the frozen contract, so
     * capability/policy drift is rejected here instead of surfacing as a
     * mid-transaction frame error.  Non-Qwen pairs carry all-zero fields. */
    if (theirs.qwen_mtp_abi != mine.qwen_mtp_abi ||
        theirs.qwen_verify_caps != mine.qwen_verify_caps ||
        theirs.qwen_verify_policies != mine.qwen_verify_policies ||
        theirs.qwen_max_m != mine.qwen_max_m ||
        theirs.qwen_fast_rows != mine.qwen_fast_rows ||
        theirs.qwen_fast_ring != mine.qwen_fast_ring ||
        theirs.qwen_fast_frags != mine.qwen_fast_frags) {
        tp_set_err(err, errlen,
                   "tp hello: Qwen verify ABI mismatch (abi %u vs %u, "
                   "caps %08x vs %08x, policies %08x vs %08x, max_m %u vs "
                   "%u, fast %u/%u/%u vs %u/%u/%u)",
                   theirs.qwen_mtp_abi, mine.qwen_mtp_abi,
                   theirs.qwen_verify_caps, mine.qwen_verify_caps,
                   theirs.qwen_verify_policies, mine.qwen_verify_policies,
                   theirs.qwen_max_m, mine.qwen_max_m,
                   theirs.qwen_fast_rows, theirs.qwen_fast_ring,
                   theirs.qwen_fast_frags,
                   mine.qwen_fast_rows, mine.qwen_fast_ring,
                   mine.qwen_fast_frags);
        return 0;
    }
    if (theirs.gguf_bytes != mine.gguf_bytes || theirs.model_id != mine.model_id ||
        theirs.n_layer != mine.n_layer || theirs.n_embd != mine.n_embd ||
        theirs.n_vocab != mine.n_vocab || theirs.quant_bits != mine.quant_bits ||
        theirs.gate_slot_start != mine.gate_slot_start ||
        theirs.gate_slot_step != mine.gate_slot_step ||
        theirs.gates_per_token != mine.gates_per_token ||
        theirs.expert_percent != mine.expert_percent ||
        theirs.model_family != mine.model_family ||
        theirs.partition_abi != mine.partition_abi ||
        theirs.model_identity_hash != mine.model_identity_hash ||
        theirs.world_size != mine.world_size ||
        theirs.max_verify_rows != mine.max_verify_rows ||
        theirs.tp_contract != mine.tp_contract ||
        theirs.vocab_split != mine.vocab_split) {
        tp_set_err(err, errlen,
                   "tp hello: model/contract mismatch (peer gguf=%llu id=%u "
                   "family=%u contract=%08x hash=%016llx layers=%u embd=%u "
                   "vocab=%u qbits=%u expert_split=%u vs %u)",
                   (unsigned long long)theirs.gguf_bytes, theirs.model_id,
                   theirs.model_family, theirs.tp_contract,
                   (unsigned long long)theirs.model_identity_hash,
                   theirs.n_layer, theirs.n_embd, theirs.n_vocab,
                   theirs.quant_bits, theirs.expert_percent,
                   mine.expert_percent);
        return 0;
    }
    /* AUDIT 3.8: a ctx_size divergence (runs 3/5: 512 vs 32768) passed
     * silently and can desync the prefill gate count when chunking
     * thresholds differ (n_tokens > 2048, split_commands). 0 = unset
     * (the worker adopts the leader's); both set and different = abort. */
    if (theirs.ctx_size != 0 && mine.ctx_size != 0 &&
        theirs.ctx_size != mine.ctx_size) {
        tp_set_err(err, errlen,
                   "tp hello: ctx_size mismatch (peer %u vs %u) — run both "
                   "ranks with the same -c context",
                   theirs.ctx_size, mine.ctx_size);
        return 0;
    }
    /* A13: a one-sided continuation cap changes the chunk sequence and
     * desyncs the gate stream; abort here, before any prefill work. */
    if (theirs.continuation_cap != mine.continuation_cap) {
        tp_set_err(err, errlen,
                   "tp hello: continuation cap mismatch (peer %u vs %u) — "
                   "run both ranks with the same "
                   "DS4_PREFILL_CONTINUATION_CHUNK",
                   theirs.continuation_cap, mine.continuation_cap);
        return 0;
    }
    if (((mine.flags ^ theirs.flags) & DS4_TP_HELLO_QWEN_ATTN_SPLIT) != 0) {
        tp_set_err(err, errlen,
                   "tp hello: Qwen attn split mismatch (this rank=%u "
                   "peer=%u) — run both ranks with the same "
                   "DS4_QWEN_TP_ATTN_SPLIT",
                   (mine.flags & DS4_TP_HELLO_QWEN_ATTN_SPLIT) ? 1u : 0u,
                   (theirs.flags & DS4_TP_HELLO_QWEN_ATTN_SPLIT) ? 1u : 0u);
        return 0;
    }
    if (((mine.flags ^ theirs.flags) & DS4_TP_HELLO_QWEN_GDN_SPLIT) != 0) {
        tp_set_err(err, errlen,
                   "tp hello: Qwen GDN split mismatch (this rank=%u "
                   "peer=%u) — run both ranks with the same "
                   "DS4_QWEN_TP_GDN_SPLIT",
                   (mine.flags & DS4_TP_HELLO_QWEN_GDN_SPLIT) ? 1u : 0u,
                   (theirs.flags & DS4_TP_HELLO_QWEN_GDN_SPLIT) ? 1u : 0u);
        return 0;
    }
    if (((mine.flags ^ theirs.flags) & DS4_TP_HELLO_QWEN_SHARED_SPLIT) != 0) {
        tp_set_err(err, errlen,
                   "tp hello: Qwen shared split mismatch (this rank=%u "
                   "peer=%u) — run both ranks with the same "
                   "DS4_QWEN_TP_SHARED_SPLIT",
                   (mine.flags & DS4_TP_HELLO_QWEN_SHARED_SPLIT) ? 1u : 0u,
                   (theirs.flags & DS4_TP_HELLO_QWEN_SHARED_SPLIT) ? 1u : 0u);
        return 0;
    }
    if (((mine.flags ^ theirs.flags) & DS4_TP_HELLO_QWEN_EXPERT_TP) != 0) {
        tp_set_err(err, errlen,
                   "tp hello: Qwen expert-mode mismatch (this rank=%u "
                   "peer=%u) — run both ranks with the same "
                   "DS4_QWEN_EXPERT_MODE",
                   (mine.flags & DS4_TP_HELLO_QWEN_EXPERT_TP) ? 1u : 0u,
                   (theirs.flags & DS4_TP_HELLO_QWEN_EXPERT_TP) ? 1u : 0u);
        return 0;
    }
    if (((mine.flags ^ theirs.flags) & DS4_TP_HELLO_QWEN_DENSE_HEADS) != 0) {
        tp_set_err(err, errlen,
                   "tp hello: Qwen dense-mode mismatch (this rank=%u "
                   "peer=%u) — run both ranks with the same "
                   "DS4_QWEN_DENSE_MODE",
                   (mine.flags & DS4_TP_HELLO_QWEN_DENSE_HEADS) ? 1u : 0u,
                   (theirs.flags & DS4_TP_HELLO_QWEN_DENSE_HEADS) ? 1u : 0u);
        return 0;
    }
    if (((mine.flags ^ theirs.flags) & DS4_TP_HELLO_QWEN_HC_DISTRIBUTED) != 0) {
        tp_set_err(err, errlen,
                   "tp hello: Qwen HC-mode mismatch (this rank=%u "
                   "peer=%u) — run both ranks with the same "
                   "DS4_QWEN_HC_MODE",
                   (mine.flags & DS4_TP_HELLO_QWEN_HC_DISTRIBUTED) ? 1u : 0u,
                   (theirs.flags & DS4_TP_HELLO_QWEN_HC_DISTRIBUTED) ? 1u : 0u);
        return 0;
    }
    tp->peer_ctx = theirs.ctx_size ? theirs.ctx_size : mine.ctx_size;
    tp->dspark_caps_peer = theirs.dspark_caps;
    tp->n_layer = id->n_layer;
    tp->n_embd = id->n_embd;
    tp->vec_bytes = (uint64_t)id->n_embd * sizeof(float);
    tp->model_family = id->model_family;
    tp->n_slots = id->n_layer * DS4_TP_GATES_PER_LAYER;
    tp->gate_slot_start = id->gate_slot_start;
    tp->gate_slot_step = id->gate_slot_step;
    tp->gates_per_token = id->gates_per_token;
    tp_slab_layout(tp);
    /* Transport decision: AUTO is RDMA-first when both sides have an active
     * verbs device; an explicit TCP selection remains available as the
     * deterministic fallback/baseline.  This is intentionally model
     * agnostic so a Qwen change cannot regress the established DeepSeek
     * default. */
    int want_rdma = tp->opt.transport != DS4_TP_TRANSPORT_TCP;
    tp->rdma_active = want_rdma && rdma_ok && theirs.rdma_ok;
    tp->rdma_fail_test = getenv("DS4_TP_RDMA_FAIL") != NULL;
    /* AUDIT-2026-08-17 (F1/F2): fast-status protocol negotiation. Both
     * sides must set the hello bit (version 10 guarantees the field
     * exists); DS4_TP_RDMA_PIGGYBACK=0 forces the legacy unconditional
     * 4-message sync (bring-up safety net). The F1 zero-TCP fast path
     * additionally requires an RC QP (see tp_rdma_gate_sync); UC pairs
     * get the F2 1-RTT collapse. */
    const char *piggy = getenv("DS4_TP_RDMA_PIGGYBACK");
    tp->rdma_fast_status =
        tp->rdma_active &&
        (mine.flags & theirs.flags & DS4_TP_HELLO_RDMA_FAST_STATUS) != 0 &&
        !(piggy && piggy[0] == '0');
    tp->qwen_fast_gate =
        tp->rdma_active &&
        id->model_family == DS4_TP_MODEL_FAMILY_QWEN4_EXP &&
        (mine.flags & theirs.flags & DS4_TP_HELLO_QWEN_FAST_GATE) != 0;
    if (tp->rdma_fast_status)
        fprintf(stderr, "ds4-tp: fast-status protocol negotiated "
                        "(RDMA status sync skipped on success)\n");
    if (qwen_fast_requested && !tp->qwen_fast_gate)
        fprintf(stderr,
                "ds4-tp: Qwen fast-gate requested but peer did not negotiate; "
                "using TCP-assisted RDMA\n");
    if (tp->opt.transport == DS4_TP_TRANSPORT_RDMA && !tp->rdma_active) {
        tp_set_err(err, errlen, "tp: --transport rdma but %s side has no active device",
                   rdma_ok ? "the peer" : "this");
        return 0;
    }
    return 1;
}

int ds4_tp_create(
        ds4_tp **out,
        const ds4_tp_options *opt,
        const ds4_tp_identity *id,
        char *err,
        size_t errlen)
{
    *out = NULL;
    ds4_tp *tp = calloc(1, sizeof(*tp));
    if (!tp) {
        tp_set_err(err, errlen, "tp: out of memory");
        return 0;
    }
    tp->opt = *opt;
    tp->rank = opt->role == DS4_TP_LEADER ? 0 : 1;
    tp->control_fd = -1;
    tp->data_fd = -1;
    tp->timeout_sec = DS4_TP_DEFAULT_TIMEOUT_SEC;
    tp->gate_timeout_sec = DS4_TP_GATE_TIMEOUT_SEC;
    const char *tmo = getenv("DS4_TP_TIMEOUT_SEC");
    if (tmo) tp->timeout_sec = (uint64_t)atoi(tmo);
    /* Env name predates the _SEC suffix; kept for the test harness
     * (AUDIT 3.10). */
    const char *gtmo = getenv("DS4_TP_GATE_TIMEOUT");
    if (gtmo) tp->gate_timeout_sec = (uint64_t)atoi(gtmo);

    int rdma_ok = 0;
#ifdef DS4_TP_HAVE_VERBS
    if (opt->transport != DS4_TP_TRANSPORT_TCP &&
        (uint64_t)id->n_embd * sizeof(float) <= 2ull * DS4_TP_RDMA_MAX_MSG)
        rdma_ok = tp_rdma_probe(&tp->rdma.api);
#endif

    int listener = -1;
    if (tp->rank == 0) {
        listener = tp_listen(opt->listen_host, opt->listen_port, err, errlen);
        if (listener < 0) goto fail;
        fprintf(stderr, "ds4-tp: waiting for worker on %s:%d ...\n",
                opt->listen_host ? opt->listen_host : "0.0.0.0", opt->listen_port);
        tp->control_fd = accept(listener, NULL, NULL);
        if (tp->control_fd < 0) {
            tp_set_err(err, errlen, "tp accept: %s", strerror(errno));
            goto fail;
        }
    } else {
        tp->control_fd = tp_dial(opt->leader_host, opt->leader_port,
                                 (double)tp->timeout_sec, err, errlen);
        if (tp->control_fd < 0) goto fail;
    }
    tp_socket_tune(tp->control_fd);

    if (!tp_hello_exchange(tp, id, rdma_ok, err, errlen)) goto fail;

#ifdef DS4_TP_HAVE_VERBS
    if (tp->rdma_active) {
        if (!tp_rdma_open(tp, err, errlen)) goto fail;
        /* The fast Qwen framing relies on RC RNR retry while the peer drains
         * its initial receive window.  UC remains a supported rollback path,
         * but it must never enter a framing mode that can drop the first
         * combined header+payload message. */
        if (tp->qwen_fast_gate && !tp->rdma.rc_qp) {
            fprintf(stderr,
                    "ds4-tp: Qwen fast-gate disabled on UC QP; "
                    "using TCP-assisted RDMA\n");
            tp->qwen_fast_gate = false;
        }
    }
#endif
    {
        /* Second socket dedicated to gate traffic so control frames never
         * interleave with gate payloads.  Created under RDMA too for
         * headers, verify-block gates, and transport fallback. */
        if (tp->rank == 0) {
            tp->data_fd = accept(listener, NULL, NULL);
            if (tp->data_fd < 0) {
                tp_set_err(err, errlen, "tp data accept: %s", strerror(errno));
                goto fail;
            }
        } else {
            tp->data_fd = tp_dial(opt->leader_host, opt->leader_port,
                                  (double)tp->timeout_sec, err, errlen);
            if (tp->data_fd < 0) goto fail;
        }
        tp_socket_tune(tp->data_fd);
    }
    if (listener >= 0) close(listener);
    fprintf(stderr, "ds4-tp: %s connected, transport=%s\n",
            tp->rank == 0 ? "worker" : "leader",
            tp->rdma_active ? "rdma" : "tcp");
    *out = tp;
    return 1;
fail:
    if (listener >= 0) close(listener);
    ds4_tp_free(tp);
    return 0;
}

int ds4_tp_attach_slab(ds4_tp *tp, void *base, char *err, size_t errlen) {
    tp->slab = base;
    memset(tp->slab + tp->in_flags_off, 0, (uint64_t)tp->n_slots * 8);
    memset(tp->slab + tp->token_off, 0, 16);
#ifdef DS4_TP_HAVE_VERBS
    if (tp->rdma_active) return tp_rdma_register_and_exchange(tp, err, errlen);
#endif
    (void)err; (void)errlen;
    return 1;
}

void ds4_tp_free(ds4_tp *tp) {
    if (!tp) return;
    /* P1 observability: cumulative big-gate path mix (Qwen only, additive).
     * DeepSeek row/batch gates never touch these counters. */
    if (tp->model_family == DS4_TP_MODEL_FAMILY_QWEN4_EXP &&
        (tp->qwen_big_fast_gates | tp->qwen_big_bulk_gates |
         tp->qwen_big_tcp_gates) != 0u &&
        getenv("DS4_QWEN_TP_EP_TRACE") != NULL) {
        fprintf(stderr,
                "ds4-tp: qwen big-gate path mix: fast=%llu (%llu bytes) "
                "bulk=%llu (%llu bytes) tcp=%llu (%llu bytes)\n",
                (unsigned long long)tp->qwen_big_fast_gates,
                (unsigned long long)tp->qwen_big_fast_bytes,
                (unsigned long long)tp->qwen_big_bulk_gates,
                (unsigned long long)tp->qwen_big_bulk_bytes,
                (unsigned long long)tp->qwen_big_tcp_gates,
                (unsigned long long)tp->qwen_big_tcp_bytes);
    }
#ifdef DS4_TP_HAVE_VERBS
    tp_rdma_close(tp);
#endif
    if (tp->control_fd >= 0) close(tp->control_fd);
    if (tp->data_fd >= 0) close(tp->data_fd);
    free(tp);
}

int ds4_tp_rank(const ds4_tp *tp) { return tp->rank; }
void ds4_tp_activate_session(ds4_tp *tp, uint64_t session_id) {
    if (!tp || session_id == 0) return;
    tp->active_session_id = session_id;
    tp->epoch = 1;
    tp->op_id = 0;
    tp->gate_route_digest = 0;
    tp->gate_proposal_id = 0;
}

void ds4_tp_deactivate_session(ds4_tp *tp, uint64_t session_id) {
    if (!tp || session_id == 0 || tp->active_session_id != session_id) return;
    tp->active_session_id = 0;
    tp->epoch = 0;
    tp->op_id = 0;
    tp->gate_route_digest = 0;
    tp->gate_proposal_id = 0;
}

void ds4_tp_advance_epoch(ds4_tp *tp, uint64_t session_id) {
    if (!tp || session_id == 0 || tp->active_session_id != session_id) return;
    if (tp->epoch == UINT64_MAX) {
        ds4_tp_mark_failed(tp);
        return;
    }
    tp->epoch++;
    tp->op_id = 0;
    tp->gate_route_digest = 0;
    tp->gate_proposal_id = 0;
}

void ds4_tp_begin_operation(ds4_tp *tp, uint64_t session_id) {
    if (!tp || session_id == 0 || tp->active_session_id != session_id) return;
    if (tp->op_id == UINT64_MAX) {
        ds4_tp_mark_failed(tp);
        return;
    }
    tp->op_id++;
}

void ds4_tp_set_gate_metadata(ds4_tp *tp, uint64_t route_digest,
                              uint64_t proposal_id) {
    if (!tp) return;
    tp->gate_route_digest = route_digest;
    tp->gate_proposal_id = proposal_id;
}
int ds4_tp_expert_percent(const ds4_tp *tp) { return tp->opt.expert_percent; }

/* Etapa 3: bytes of one row vector (f32 partials, never quantized on the
 * wire); used by the DS4_TP_PROFILE=1 gate accounting. */
uint64_t ds4_tp_vec_bytes(const ds4_tp *tp) {
    return tp ? tp->vec_bytes : 0;
}
bool ds4_tp_is_rdma(const ds4_tp *tp) { return tp->rdma_active; }
uint32_t ds4_tp_peer_ctx(const ds4_tp *tp) { return tp->peer_ctx; }
bool ds4_tp_failed(const ds4_tp *tp) {
    return tp && atomic_load_explicit(&tp->failed, memory_order_acquire);
}
void ds4_tp_mark_failed(ds4_tp *tp) {
    if (tp) atomic_store_explicit(&tp->failed, true, memory_order_release);
}

/* ------------------------------------------------------------------------
 * Gate exchange.
 * --------------------------------------------------------------------- */

/* Coordinated RDMA→TCP fallback (§7.20): the direct-link UC QP drops
 * chunks silently (no PFC; runs 1-3 lost 11/11, 11/11, 5/11 bulk chunks),
 * so a failed RDMA round must NOT fail the gate — both sides redo the
 * payload over the reliable TCP data channel. The status byte makes the
 * fallback symmetric: each side reports its own round result AFTER the
 * attempt, and if EITHER failed both fall back (otherwise the peer would
 * proceed on RDMA while we read TCP → desync). The fallback ALSO disables
 * RDMA for the rest of the session: a UC round with dropped messages
 * leaves pending recvs whose FIFO slots would swallow the NEXT round's
 * messages (wrong-slot corruption). One status byte on the data_fd is
 * safe (serialized with the other exchanges on the service thread) and
 * cannot deadlock (both sides write then read 1 byte). */
/* Deadline for the status sync reads (seconds): the peer's round may still
 * be running when ours failed (per-side round timeouts + start skew); the
 * sync read must give up and FAIL THE GATE cleanly instead of letting the
 * caller's GPU spin-wave hit its bound and combine stale partials SILENTLY
 * (§7.20). The bound is: spin bound > gate timeout + status timeout, so a
 * gate either completes or fails cleanly — never corrupts. */

static int tp_rdma_status_read(ds4_tp *tp, char *out, double deadline) {
    for (;;) {
        /* AUDIT-2026-08-17 (F3): recv first, poll only on EAGAIN. */
        const ssize_t n = recv(tp->data_fd, out, 1, MSG_DONTWAIT);
        if (n == 1) return 1;
        if (n == 0) return 0;
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK) return 0;
        int ms = (int)((deadline - tp_now_sec()) * 1000.0);
        if (ms <= 0) return 0;
        struct pollfd pfd = { .fd = tp->data_fd, .events = POLLIN };
        const int pr = poll(&pfd, 1, ms > 500 ? 500 : ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (pr == 0) continue; /* re-check the deadline */
    }
}

static int tp_rdma_status_sync(ds4_tp *tp, int my_ok, double deadline) {
    /* Two-phase: write my status, read the peer's, echo an ack, read the
     * peer's ack. The ack guarantees the peer FINISHED its status read
     * before the caller starts the TCP fallback payload — otherwise the
     * peer's pending 1-byte status read would eat the first byte of the
     * fallback header (desync observed 2026-08-14). 1-byte messages
     * cannot deadlock. Reads are deadline-bounded: the peer's round may
     * still be running when ours failed (per-side round timeouts + start
     * skew); a stuck sync must FAIL THE GATE cleanly instead of letting
     * the caller's GPU spin-wave hit its bound and combine stale partials
     * SILENTLY. Invariant: spin bound > gate timeout + status timeout.
     *
     * AUDIT-2026-08-17 (F1/F2): the fast-status protocol adds two
     * extensions. (a) ABORT bytes: a failed round announces itself with
     * byte 2 BEFORE its status byte. When this side did not consume it in
     * its round checks (the peer failed after its send landed, or both
     * sides' test hooks injected one), the sync reads it here: the ABORT
     * displaces the status read by one byte, so consume the real status
     * AND the peer's echo, and write our own echo, keeping the byte
     * stream exactly balanced for the TCP fallback that follows. (b) F2
     * collapse: when both rounds succeeded no payload will flow, so the
     * echo/ack pair is unnecessary — 1 RTT instead of 2. Symmetry proof:
     * both sides skip iff my_ok_A == my_ok_B == 1; any failure runs the
     * full 4-message sync. */
    const char out = my_ok ? 1 : 0;
    char in = 0, ack = 0;
    if (!tp_write_full_dl(tp->data_fd, &out, 1, deadline)) return 0;
    if (!tp_rdma_status_read(tp, &in, deadline)) return 0;
    if (in == DS4_TP_RDMA_ABORT) {
        /* The peer's round failed: read its real status + echo, echo ours
         * (value ignored — the peer's return only uses my_ok && in), and
         * fail the gate: the peer cannot be clean. */
        if (!tp_rdma_status_read(tp, &in, deadline)) return 0;
        if (!tp_write_full_dl(tp->data_fd, &in, 1, deadline)) return 0;
        if (!tp_rdma_status_read(tp, &ack, deadline)) return 0;
        (void)ack;
        return 0;
    }
    /* F2: both rounds succeeded → no TCP payload can flow → the echo/ack
     * that would order it are unnecessary. Both sides take this branch
     * iff both statuses are 1. */
    if (tp->rdma_fast_status && my_ok && in == 1) return 1;
    if (!tp_write_full_dl(tp->data_fd, &in, 1, deadline)) return 0;
    if (!tp_rdma_status_read(tp, &ack, deadline)) return 0;
    return my_ok && in == 1;
}

static void tp_rdma_fall_back(ds4_tp *tp, const char *kind, uint64_t seq) {
    if (tp->rdma_active) {
        fprintf(stderr,
                "ds4-tp: RDMA %s gate seq %llu failed — TCP fallback, "
                "RDMA disabled for the session\n",
                kind, (unsigned long long)seq);
        tp->rdma_active = 0;
    }
}

#ifdef DS4_TP_HAVE_VERBS
/* AUDIT-2026-08-17 (F1): non-blocking peek for the peer's ABORT byte
 * (2). Consumes it on sight and remembers it in peer_abort_seen, so this
 * side does NOT write its own ABORT (the peer already knows) and the sync
 * stream stays balanced. A non-ABORT pending byte is left in the stream
 * for the sync to consume as the peer's status. */
static int tp_rdma_peer_aborted(ds4_tp *tp) {
    char b = 0;
    const ssize_t n = recv(tp->data_fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n != 1 || b != DS4_TP_RDMA_ABORT) return 0;
    (void)recv(tp->data_fd, &b, 1, MSG_DONTWAIT); /* consume it */
    tp->rdma.peer_abort_seen = true;
    return 1;
}

/* AUDIT-2026-08-17 (F1/F2): the negotiated fast-status sync. F1 (RC QP):
 * a successful round returns with ZERO TCP traffic — the peer's recv
 * completion plus our accepted send mean both partials landed (RC
 * retransmits, so silent loss is not a failure class here; the residual
 * local-error race — the peer failing after its send landed — is covered
 * by the ABORT byte + the sync's ABORT branch below, and by the deadline
 * bounds: a gate either completes with correct data or fails cleanly).
 * F2 (UC QP): the sync collapses to 1 RTT when both rounds succeeded
 * (inside tp_rdma_status_sync). Failure: write the ABORT byte so the
 * peer can bail its round wait early, then run the current 4-message
 * sync (with the ABORT-aware reads) and let the caller fall back to TCP.
 * DS4_TP_RDMA_FAIL=1 (test hook) injects the failure INTO the round
 * (see tp_rdma_gate_exchange / tp_rdma_big_gate_exchange) — never the
 * F1 fast path. */
static int tp_rdma_gate_sync(ds4_tp *tp, int round_ok, double deadline) {
    if (!tp->rdma_fast_status)
        return tp_rdma_status_sync(tp, !tp->rdma_fail_test && round_ok,
                                   deadline);
    if (round_ok && tp->rdma.rc_qp && !tp->rdma_fail_test) return 1; /* F1 */
    if (!round_ok && !tp->rdma.peer_abort_seen && !tp->rdma_fail_test) {
        const char abort = DS4_TP_RDMA_ABORT;
        if (!tp_write_full_dl(tp->data_fd, &abort, 1, deadline)) return 0;
    }
    return tp_rdma_status_sync(tp, !tp->rdma_fail_test && round_ok,
                               deadline);
}
#endif /* DS4_TP_HAVE_VERBS */

/* AUDIT-2026-08-17 (F3): one-shot header+payload send via
 * sendmsg(MSG_DONTWAIT) — skips the poll syscall when the socket is ready
 * (always: 16 KB into 4 MB SO_SNDBUF), polling only on EAGAIN. On a
 * partial send it finishes with the deadline-bounded byte path. iov[0]
 * must be the gate header and iov[1] the payload (both call sites have
 * exactly this shape). */
static int tp_sendv_full_dl(int fd, struct iovec *iov, int iovcnt,
                            size_t len, double deadline) {
    for (;;) {
        struct msghdr mh = { .msg_iov = iov,
                             .msg_iovlen = (size_t)iovcnt };
        const double io_t0 = g_tp_gate_audit_io.active ? tp_audit_now_ms() : 0.0;
#ifdef MSG_NOSIGNAL
        const ssize_t w = sendmsg(fd, &mh, MSG_DONTWAIT | MSG_NOSIGNAL);
#else
        const ssize_t w = sendmsg(fd, &mh, MSG_DONTWAIT);
#endif
        if (g_tp_gate_audit_io.active) {
            g_tp_gate_audit_io.tcp_sendmsg_calls++;
            g_tp_gate_audit_io.tcp_sendmsg_ms += tp_audit_now_ms() - io_t0;
        }
        if (w >= 0) {
            if ((size_t)w == len) return 1;
            /* Short sendmsg: finish with the deadline path. */
            size_t done = (size_t)w;
            if (done < sizeof(ds4_tp_gate_header)) {
                if (!tp_write_full_dl(fd, (char *)iov[0].iov_base + done,
                                      sizeof(ds4_tp_gate_header) - done,
                                      deadline))
                    return 0;
                done = sizeof(ds4_tp_gate_header);
            }
            const uint64_t payload_done = done - sizeof(ds4_tp_gate_header);
            return tp_write_full_dl(fd, (char *)iov[1].iov_base + payload_done,
                                    iov[1].iov_len - payload_done, deadline);
        }
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK) return 0;
        if (!tp_io_wait(fd, POLLOUT, deadline)) return 0;
    }
}

static ds4_tp_gate_header tp_gate_header_make(const ds4_tp *tp,
                                              uint32_t layer,
                                              uint32_t gate,
                                              uint64_t seq) {
    ds4_tp_gate_header h;
    memset(&h, 0, sizeof(h));
    h.magic = DS4_TP_MAGIC;
    h.layer = (uint16_t)layer;
    h.gate = (uint16_t)gate;
    h.seq = seq;
    h.session_id = tp ? tp->active_session_id : 0;
    h.epoch = tp ? tp->epoch : 0;
    h.op_id = tp ? tp->op_id : 0;
    h.proposal_id = tp ? tp->gate_proposal_id : 0;
    h.route_digest = tp ? tp->gate_route_digest : 0;
    return h;
}

static int tp_gate_header_matches(const ds4_tp *tp,
                                  const ds4_tp_gate_header *h,
                                  uint32_t expected_magic,
                                  uint32_t layer, uint32_t gate,
                                  uint64_t seq) {
    /* Qwen's TP-EP contract: a non-zero route digest, when present on either
     * side, must match.  The ownership-aware device selector runs without a
     * host route, so both ranks use digest 0 in the production default
     * (registered policy, AUDIT-2026-09-11 §143.19);
     * DS4_QWEN_TP_EXACT_ROUTE_DIGEST=1 restores the per-gate check through
     * the legacy host-route bridge.  A one-sided zero still fails below. */
    return tp && ds4_tp_gate_header_matches_fields(
        h, expected_magic, layer, gate, seq, tp->active_session_id,
        tp->epoch, tp->op_id, tp->gate_proposal_id, tp->gate_route_digest);
}

#ifdef DS4_TP_HAVE_VERBS
/* AUDIT-2026-09-14 P1: thin cached wrappers over the single source of
 * truth (ds4_tp_qwen_fast_limits).  DeepSeek never calls these; the
 * Qwen fast gate and the engine guard now share identical values. */
static uint32_t tp_qwen_fast_ring_size(void) {
    static uint32_t cached;
    if (cached != 0) return cached;
    uint32_t ring = 8u;
    ds4_tp_qwen_fast_limits(NULL, &ring, NULL);
    cached = ring;
    return cached;
}

/* Largest routed payload the fast gate may carry, in rows.  The TP prefill
 * cap is 64 rows (auto); a larger explicit chunk override falls back to the
 * legacy TCP-header path for that gate instead of growing the slab ring.
 * (Historical comment cited cap 16 — obsolete since §143.30.) */
static uint32_t tp_qwen_fast_max_rows(void) {
    static uint32_t cached;
    if (cached != 0) return cached;
    uint32_t rows = 16u;
    ds4_tp_qwen_fast_limits(&rows, NULL, NULL);
    cached = rows;
    return cached;
}

/* Largest routed payload the fast gate may carry: bounded by the receive
 * ring stride (rows) and by the fast framing message cap. */
/* AUDIT-2026-10-10 §5 Q2: number of messages per fast gate.  2 enables
 * the 128-row (M128) payload as two 64-row fragments; 0/false forces the
 * historical single-message framing for A/B and rollback. */
uint32_t ds4_tp_qwen_fast_fragments(void) {
    const char *env = getenv("DS4_QWEN_RDMA_FAST_FRAG");
    const bool off = env && env[0] &&
        (strcmp(env, "0") == 0 || !strcasecmp(env, "false") ||
         !strcasecmp(env, "off") || !strcasecmp(env, "no"));
    return off ? 1u : 2u;
}

static uint64_t tp_qwen_fast_max_payload(const ds4_tp *tp) {
#ifdef DS4_TP_HAVE_VERBS
    /* AUDIT-2026-10-10 §5 Q2: the fast gate carries up to two messages per
     * gate (fragment 0 up to fast_rows, fragment 1 the remainder), so the
     * logical payload cap doubles to 128 rows while every individual
     * message still respects the framing cap. */
    const uint64_t nfrag = ds4_tp_qwen_fast_fragments();
    const uint64_t by_rows =
        (uint64_t)tp_qwen_fast_max_rows() * nfrag * tp->vec_bytes;
    const uint64_t per_msg =
        tp->rdma.fast_max_msg > sizeof(ds4_tp_gate_header)
            ? tp->rdma.fast_max_msg - sizeof(ds4_tp_gate_header) : 0;
    const uint64_t by_msg = nfrag * per_msg;
    return by_rows < by_msg ? by_rows : by_msg;
#else
    (void)tp;
    return 0;
#endif
}

static int tp_rdma_qwen_fast_post_recv(ds4_tp *tp, uint64_t msg,
                                       uint64_t message_bytes) {
    ds4_tp_rdma *r = &tp->rdma;
    uint64_t planned_msg = 0;
    uint32_t slot = 0;
    if (!ds4_tp_qwen_fast_fragment_msg_slot(
            msg, 0u, 1u, r->qwen_fast_ring_size, &planned_msg, &slot) ||
        planned_msg != msg)
        return 0;
    uint8_t *base = tp->slab + tp->batch_in_off +
                    slot * (uint64_t)r->qwen_fast_stride;
    struct ibv_sge sge = {
        .addr = (uintptr_t)base,
        .length = (uint32_t)message_bytes,
        .lkey = r->mr->lkey,
    };
    struct ibv_recv_wr wr = {0}, *bad = NULL;
    wr.wr_id = msg;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    if (tp_audit_post_recv(r->qp, &wr, &bad) != 0) {
        fprintf(stderr,
                "ds4-tp: Qwen fast post_recv msg=%llu: %s\n",
                (unsigned long long)msg, strerror(errno));
        return 0;
    }
    r->qwen_fast_recv_len[slot] = 0;   /* pending until the CQ reports it */
    r->qwen_fast_recv_posted_until = msg + 1u;
    return 1;
}

/* Qwen-only fast gate.  The normal Qwen gate performs a TCP header exchange
 * and then sends the routed vector through verbs.  The Qwen schedule is
 * deterministic and the header already contains all of the per-gate guards,
 * so an RC SEND can carry the exact same header immediately before the
 * payload.  The message is staged in the persistent registered slab as one
 * contiguous SGE; this keeps the existing QP capability
 * (max_{send,recv}_sge == 1) and leaves the DeepSeek row path untouched.
 *
 * The receive ring uses a fixed stride sized for the largest routed payload
 * (16 rows by default, `DS4_QWEN_RDMA_FAST_MAX_ROWS`), while each gate posts
 * the exact byte_len it expects on completion.  That extends the fast path
 * from the 1-row decode vector to the variable-size grouped-prefill gates
 * without a TCP header round trip per layer.  A payload above the stride
 * returns 0 and falls back to the legacy path for that gate.
 *
 * This is intentionally not a generic transport mode.  It is enabled only
 * after both Qwen ranks negotiate DS4_TP_HELLO_QWEN_FAST_GATE, and only on
 * an RC QP.  A failed round returns 0 to the caller, which runs the existing
 * status/rollback and TCP fallback path.  DS4_QWEN_RDMA_FAST_GATE=0 selects
 * the old TCP-assisted framing for rollback/A-B; DeepSeek never enters it. */
static int tp_rdma_qwen_fast_gate_exchange(ds4_tp *tp,
                                           uint32_t layer,
                                           uint64_t seq,
                                           const void *out,
                                           void *in,
                                           uint64_t bytes,
                                           double deadline) {
    ds4_tp_rdma *r = &tp->rdma;
    const size_t header_bytes = sizeof(ds4_tp_gate_header);
    const uint64_t vec = tp->vec_bytes;
    if (!tp->qwen_fast_gate || !r->qp || !r->mr || !r->rc_qp ||
        !out || !in || bytes == 0 || vec == 0 || (bytes % vec) != 0)
        return 0;
    /* AUDIT-2026-10-10 §5 Q2: two messages per gate.  Fragment 0 carries up
     * to fast_rows rows and fragment 1 the remainder (header-only when the
     * payload fits one fragment).  The message index is a pure function of
     * the gate seq (msg_base = seq * 2), so a failed round can never
     * desynchronize the receive ring. */
    const uint64_t rows = bytes / vec;
    const uint64_t fast_rows = tp_qwen_fast_max_rows();
    const uint32_t nfrag = ds4_tp_qwen_fast_fragments();
    const uint32_t ring_size = tp_qwen_fast_ring_size();
    ds4_tp_qwen_fast_fragment_plan plan;
    if (!ds4_tp_qwen_fast_fragment_plan_make(
            rows, vec, (uint32_t)fast_rows, nfrag, (uint32_t)header_bytes,
            seq, ring_size, &plan))
        return 0;
    const uint64_t f0_bytes = plan.f0_payload_bytes;
    const uint64_t f1_bytes = plan.f1_payload_bytes;
    const uint64_t max_message = plan.max_message_bytes;
    const uint64_t *msg_bytes = plan.message_bytes;
    if (max_message > r->fast_max_msg ||
        tp->batch_out_off + (uint64_t)nfrag * max_message >
            tp->batch_in_off)
        return 0;

    const uint64_t ring_bytes = (uint64_t)ring_size * max_message;
    if (tp->batch_in_off + ring_bytes > tp->slab_bytes)
        return 0;

    const uint64_t msg_base = plan.msg_base;
    if (r->qwen_fast_stride == 0) {
        r->qwen_fast_ring_size = ring_size;
        r->qwen_fast_stride = (uint32_t)max_message;
        r->qwen_fast_recv_posted_until = msg_base;
        memset(r->qwen_fast_recv_len, 0, sizeof(r->qwen_fast_recv_len));
    }
    if (r->qwen_fast_ring_size != ring_size ||
        r->qwen_fast_stride != (uint32_t)max_message)
        return 0;

    const int audit_on = tp_audit_enabled();
    if (audit_on) tp_audit_mark(TP_AUDIT_T7A_FAST_ENTRY);
    if (r->recv_window_active && !tp_rdma_drain_decode_window(tp))
        return 0;

    /* Pre-post the whole message window (both fragments of the next
     * ring_size/2 gates). */
    const uint64_t post_until = plan.post_until;
    pthread_mutex_lock(&r->post_lock);
    while (r->qwen_fast_recv_posted_until < post_until) {
        if (!tp_rdma_qwen_fast_post_recv(
                tp, r->qwen_fast_recv_posted_until, max_message)) {
            pthread_mutex_unlock(&r->post_lock);
            return 0;
        }
    }
    pthread_mutex_unlock(&r->post_lock);
    if (audit_on) tp_audit_mark(TP_AUDIT_T7B_RING_READY);

    uint8_t *send_stage = tp->slab + tp->batch_out_off;
    const char *src = (const char *)out;
    for (uint32_t f = 0u; f < nfrag; f++) {
        ds4_tp_gate_header h = tp_gate_header_make(tp, layer,
                                                   0xB16u + f, seq);
        h.magic = DS4_TP_BATCH_MAGIC;
        uint8_t *frag = send_stage + (uint64_t)f * max_message;
        memcpy(frag, &h, header_bytes);
        const uint64_t fb = f == 0u ? f0_bytes : f1_bytes;
        if (fb != 0u)
            tp_stage_copy_tx(frag + header_bytes,
                             src + (f == 0u ? 0u : f0_bytes), fb);
    }
    atomic_thread_fence(memory_order_release);
    if (audit_on) tp_audit_mark(TP_AUDIT_T7C_STAGE_READY);

    struct ibv_sge send_sges[2];
    struct ibv_send_wr send_wr[2], *bad_send = NULL;
    memset(send_wr, 0, sizeof(send_wr));
    for (uint32_t f = 0u; f < nfrag; f++) {
        send_sges[f].addr =
            (uintptr_t)(send_stage + (uint64_t)f * max_message);
        send_sges[f].length = (uint32_t)msg_bytes[f];
        send_sges[f].lkey = r->mr->lkey;
        send_wr[f].wr_id = msg_base + f;
        send_wr[f].opcode = IBV_WR_SEND;
        send_wr[f].send_flags = IBV_SEND_SIGNALED;
        send_wr[f].num_sge = 1;
        send_wr[f].sg_list = &send_sges[f];
    }
    if (nfrag > 1u) send_wr[0].next = &send_wr[1];

    double t_send_cq = 0.0, t_recv_cq = 0.0;
    pthread_mutex_lock(&r->post_lock);
    if (audit_on) tp_audit_mark(TP_AUDIT_T8_POST_BEGIN);
    int ok = tp_audit_post_send(r->qp, &send_wr[0], &bad_send) == 0;
    if (audit_on) tp_audit_mark(TP_AUDIT_T9_POST_RETURN);
    if (ok) r->send_outstanding += nfrag;

    uint32_t send_done = 0u;
    uint32_t peer_poll = 0;
    bool recv_all = true;
    for (uint32_t f = 0u; f < nfrag; f++)
        if (r->qwen_fast_recv_len[(msg_base + f) % ring_size] == 0)
            recv_all = false;
    while (ok && (send_done < nfrag || !recv_all)) {
        struct ibv_wc wc[16];
        const int n = tp_audit_poll_cq(r->cq, 16, wc);
        if (n < 0) {
            ok = 0;
            break;
        }
        const double t_poll = audit_on ? tp_now_sec() * 1e3 : 0.0;
        for (int i = 0; i < n; i++) {
            if (wc[i].status != IBV_WC_SUCCESS) {
                fprintf(stderr,
                        "ds4-tp: Qwen fast RDMA completion error: %s\n",
                        tp_wc_status_str(wc[i].status));
                ok = 0;
                break;
            }
            if (wc[i].opcode & IBV_WC_RECV) {
                const uint64_t m = wc[i].wr_id;
                if (m >= msg_base && m < post_until) {
                    r->qwen_fast_recv_len[m % ring_size] = wc[i].byte_len;
                    if (audit_on && t_recv_cq == 0.0) t_recv_cq = t_poll;
                }
            } else if (wc[i].wr_id >= msg_base &&
                       wc[i].wr_id < msg_base + (uint64_t)nfrag) {
                if (audit_on && send_done == 0u && t_send_cq == 0.0)
                    t_send_cq = t_poll;
                send_done++;
                if (r->send_outstanding > 0u) r->send_outstanding--;
            } else if (r->send_outstanding > 0u) {
                r->send_outstanding--;
            }
        }
        if (!ok) break;
        recv_all = true;
        for (uint32_t f = 0u; f < nfrag; f++)
            if (r->qwen_fast_recv_len[(msg_base + f) % ring_size] == 0)
                recv_all = false;
        if (tp->rdma_fast_status && (peer_poll++ & 0xfffu) == 0 &&
            tp_rdma_peer_aborted(tp)) {
            fprintf(stderr,
                    "ds4-tp: peer aborted Qwen fast RDMA gate seq %llu\n",
                    (unsigned long long)seq);
            ok = 0;
            break;
        }
        if ((peer_poll++ & 0x3fffu) == 0 && tp_peer_closed(tp)) {
            fprintf(stderr,
                    "ds4-tp: peer disconnected during Qwen fast RDMA gate\n");
            ok = 0;
            break;
        }
        if (tp_now_sec() > deadline) {
            fprintf(stderr,
                    "ds4-tp: timeout waiting Qwen fast RDMA gate seq %llu\n",
                    (unsigned long long)seq);
            ok = 0;
            break;
        }
    }
    if (audit_on) {
        if (t_send_cq > 0.0)
            tp_audit_mark_at(TP_AUDIT_T9B_SEND_CQ, t_send_cq);
        if (t_recv_cq > 0.0)
            tp_audit_mark_at(TP_AUDIT_T10_PEER_RECV, t_recv_cq);
    }
    if (ok) {
        atomic_thread_fence(memory_order_acquire);
        for (uint32_t f = 0u; f < nfrag; f++) {
            const uint64_t m = msg_base + f;
            const uint64_t slot = m % ring_size;
            if (r->qwen_fast_recv_len[slot] != (uint32_t)msg_bytes[f]) {
                fprintf(stderr,
                        "ds4-tp: Qwen fast RDMA fragment length mismatch "
                        "seq=%llu frag=%u got=%u want=%llu\n",
                        (unsigned long long)seq, f,
                        r->qwen_fast_recv_len[slot],
                        (unsigned long long)msg_bytes[f]);
                ok = 0;
                break;
            }
            uint8_t *frag = tp->slab + tp->batch_in_off +
                            slot * (uint64_t)r->qwen_fast_stride;
            ds4_tp_gate_header ph;
            memcpy(&ph, frag, header_bytes);
            if (!ds4_tp_qwen_fast_fragment_valid(
                    &ph, r->qwen_fast_recv_len[slot], msg_bytes[f],
                    DS4_TP_BATCH_MAGIC, layer, f, seq,
                    tp->active_session_id, tp->epoch, tp->op_id,
                    tp->gate_proposal_id, tp->gate_route_digest)) {
                fprintf(stderr,
                        "ds4-tp: Qwen fast RDMA header guard failed "
                        "frag=%u got={magic=%08x layer=%u gate=%x seq=%llu "
                        "sid=%llu epoch=%llu op=%llu proposal=%llu "
                        "digest=%llu} want={magic=%08x layer=%u gate=%x "
                        "seq=%llu sid=%llu epoch=%llu op=%llu proposal=%llu "
                        "digest=%llu}\n",
                        f, ph.magic, ph.layer, ph.gate,
                        (unsigned long long)ph.seq,
                        (unsigned long long)ph.session_id,
                        (unsigned long long)ph.epoch,
                        (unsigned long long)ph.op_id,
                        (unsigned long long)ph.proposal_id,
                        (unsigned long long)ph.route_digest,
                        DS4_TP_BATCH_MAGIC, layer,
                        UINT32_C(0xB16) + f,
                        (unsigned long long)seq,
                        (unsigned long long)tp->active_session_id,
                        (unsigned long long)tp->epoch,
                        (unsigned long long)tp->op_id,
                        (unsigned long long)tp->gate_proposal_id,
                        (unsigned long long)tp->gate_route_digest);
                ok = 0;
                break;
            }
            const uint64_t fb = f == 0u ? f0_bytes : f1_bytes;
            if (fb != 0u)
                memcpy((char *)in + (f == 0u ? 0u : f0_bytes),
                       frag + header_bytes, fb);
        }
        if (ok) {
            atomic_thread_fence(memory_order_acquire);
            r->qwen_fast_recv_done = msg_base + (uint64_t)nfrag - 1u;
            r->recv_done = seq;
            if (audit_on) tp_audit_mark(TP_AUDIT_T10B_COPY_OUT_DONE);
        }
    }
    if (ok && tp->rdma_fast_status && tp_rdma_peer_aborted(tp))
        ok = 0;
    pthread_mutex_unlock(&r->post_lock);
    return ok;
}

#endif /* DS4_TP_HAVE_VERBS */

int ds4_tp_gate_exchange(ds4_tp *tp, uint32_t layer, uint32_t gate, uint64_t seq) {
#ifdef DS4_TP_HAVE_VERBS
    if (tp->rdma_active) {
        /* Exchange deadline anchored at the ROUND START: the peer's round
         * may legitimately take its full gate_timeout (its recvs were
         * dropped on the wire, run 5: 4/11 on the leader while the worker
         * completed 11/11 in ~2 s). A 15 s-from-sync-start deadline let
         * the fast side bail into the TCP fallback while the slow side
         * was still in its round — the slow side's pending 1-byte sync
         * reads then ate the fast side's payload (desync, §7.21).
         * Anchoring at the exchange start: total = gate_timeout +
         * status_timeout = 35 s < spin bound 40 s, so the gate either
         * completes with correct data or fails cleanly. */
        const double deadline =
            tp_now_sec() + (double)tp->gate_timeout_sec +
            tp_status_timeout_sec();
        /* AUDIT-2026-08-17 (F1/F2): tp_rdma_gate_sync replaces the
         * unconditional sync — a successful RC round skips it entirely
         * (0 TCP bytes), a UC round collapses it to 1 RTT, and a failed
         * round announces with the ABORT byte before the current
         * 4-message sync (the peer is still guaranteed to read our
         * status byte — never our TCP header — so the fallback stays
         * symmetric; §7.20-§7.21 invariants preserved). */
        const double t_round0 = tp_now_sec();
        const int round_ok = tp_rdma_gate_exchange(tp, layer, gate, seq);
        const double t_sync0 = tp_now_sec();
        const int sync_ok = tp_rdma_gate_sync(tp, round_ok, deadline);
        const double t_done = tp_now_sec();
        const int ok = round_ok && sync_ok;
        /* AUDIT-2026-08-17 (F5): decompose round × sync like the big
         * gates so F1/F2 are measurable in the 602-gate harness. */
        if (tp_gate_trace())
            fprintf(stderr,
                    "ds4-tp: row gate l=%u g=%u seq=%llu rdma "
                    "round=%.3fms sync=%.3fms ok=%d\n",
                    layer, gate, (unsigned long long)seq,
                    (t_sync0 - t_round0) * 1e3, (t_done - t_sync0) * 1e3,
                    ok);
        if (ok) return 1;
        tp_rdma_fall_back(tp, "row", seq);
    }
#endif
    /* TCP: both sides write their partial then read the peer's.  16KB per
     * direction fits comfortably in the socket buffers, so the symmetric
     * write-then-read cannot deadlock.  Header and payload go out in one
     * writev so NODELAY does not split them into two segments.  All I/O
     * is deadline-bounded: the fallback must complete before the spin
     * bound (unbounded reads let a stuck peer outlive the spin and
     * combine stale partials — run 5). */
    const double deadline =
        tp_now_sec() + (double)tp->gate_timeout_sec +
        tp_status_timeout_sec();
    ds4_tp_gate_header h = tp_gate_header_make(tp, layer, gate, seq);
    struct iovec iov[2] = {
        { &h, sizeof(h) },
        { tp->slab + ds4_tp_slab_out_offset(tp, layer, gate), tp->vec_bytes },
    };
    size_t want = sizeof(h) + tp->vec_bytes;
    /* AUDIT-2026-08-17 (F3): no poll before the writev — sendmsg fast
     * path with the deadline on EAGAIN only. */
    if (!tp_sendv_full_dl(tp->data_fd, iov, 2, want, deadline)) return 0;
    ds4_tp_gate_header ph;
    if (!tp_read_full_dl(tp->data_fd, &ph, sizeof(ph), deadline)) return 0;
    if (!tp_gate_header_matches(tp, &ph, DS4_TP_MAGIC, layer, gate, seq)) {
        fprintf(stderr, "ds4-tp: gate desync: got l=%u g=%u seq=%llu, want l=%u g=%u seq=%llu\n",
                ph.layer, ph.gate, (unsigned long long)ph.seq,
                layer, gate, (unsigned long long)seq);
        return 0;
    }
    if (!tp_read_full_dl(tp->data_fd, tp->slab + ds4_tp_slab_in_offset(tp, layer, gate),
                         tp->vec_bytes, deadline)) {
        fprintf(stderr, "DBG tcp payload read FAILED\n");
        return 0;
    }
    tp_flush_range(tp->slab + ds4_tp_slab_in_offset(tp, layer, gate),
                   tp->vec_bytes);
    return 1;
}

/* Verify-block batch gate: one exchange per layer moving all block rows at
 * once. The payload lives in the registered slab, so RDMA sends it directly;
 * TCP remains the symmetric write-then-read fallback. */
int ds4_tp_batch_gate_exchange(ds4_tp *tp, uint32_t layer, uint32_t rows,
                               uint64_t seq) {
    if (tp->data_fd < 0 || rows == 0 || rows > DS4_TP_BATCH_MAX_ROWS) return 0;
    const uint64_t bytes = (uint64_t)rows * tp->vec_bytes;
    /* Exchange deadline for the plain-TCP path (no RDMA, no gate-1
     * skew exposure): anchored at the exchange start, total = gate_timeout
     * + status_timeout = 35 s. The RDMA path re-anchors it after the
     * header handshake (below). */
    double deadline =
        tp_now_sec() + (double)tp->gate_timeout_sec +
        tp_status_timeout_sec();
    ds4_tp_gate_header h = tp_gate_header_make(tp, layer, rows, seq);
    h.magic = DS4_TP_BATCH_MAGIC;
#ifdef DS4_TP_HAVE_VERBS
    if (tp->rdma_active && tp_rdma_big_gate_capable(tp)) {
        /* Header handshake deadline: generous enough for the worker's
         * gate-1 skew (10+ s, smaller pipeline cache) but bounded by the
         * time invariant (AUDIT 3.3): spin bound (55 s) > header + 35 s
         * exchange. Default 15 s keeps 15 + 35 = 50 s < 55 s; a longer
         * skew fails the header cleanly (gate abort) instead of letting
         * the GPU spin exit with stale partials mid-exchange. Anchor the
         * exchange deadline separately from the header (see the big-gate
         * comment and §7.22). DS4_TP_HEADER_TIMEOUT overrides. */
        double hdr_tmo = ds4_tp_header_timeout();
        const double hdr_deadline = tp_now_sec() + hdr_tmo;
        if (!tp_write_full_dl(tp->data_fd, &h, sizeof(h), hdr_deadline)) return 0;
        ds4_tp_gate_header ph;
        if (!tp_read_full_dl(tp->data_fd, &ph, sizeof(ph), hdr_deadline)) return 0;
        if (!tp_gate_header_matches(tp, &ph, DS4_TP_BATCH_MAGIC,
                                    layer, rows, seq)) {
            fprintf(stderr,
                    "ds4-tp: batch gate desync: got l=%u rows=%u seq=%llu, "
                    "want l=%u rows=%u seq=%llu\n",
                    ph.layer, ph.gate, (unsigned long long)ph.seq,
                    layer, rows, (unsigned long long)seq);
            return 0;
        }
        /* Exchange deadline anchored at the header handshake completion
         * (see the big-gate comment and §7.21-§7.22): total = gate_timeout
         * + status_timeout = 35 s < spin bound 55 s.  Bounds the drain,
         * the status sync, and the TCP fallback below. */
        deadline =
            tp_now_sec() + (double)tp->gate_timeout_sec +
            tp_status_timeout_sec();
        /* Pre-post the round recvs BEFORE the drain (§7.22): the peer's
         * drain completes instantly when its window recvs were already
         * filled by our dummy sends (gate-1 skew), so it can post its
         * round sends before we post our round recvs — UC drops sends
         * with no recv posted (run 6: leader 0/11). */
        const double t_round0 = tp_now_sec(); /* AUDIT-2026-08-17 (F5) */
        int round_ok = 1;
        /* AUDIT-2026-08-24: capture the bulk counter BEFORE posting this
         * gate's round recvs — chunks the fast peer delivers during our
         * drain land in those recvs and their WCs bump the counter; the
         * exchange must treat them as its own round-0 completions, not
         * wait for duplicates (see tp_rdma_big_gate_exchange comment). */
        const uint64_t recv_anchor_base = tp->rdma.bulk_recv_done;
        if (tp_gate_trace())
            fprintf(stderr,
                    "ds4-tp: trace batch gate l=%u rows=%u seq=%llu "
                    "window_active=%d bulk_done=%llu\n",
                    layer, rows, (unsigned long long)seq,
                    tp->rdma.recv_window_active,
                    (unsigned long long)recv_anchor_base);
        if (!tp_rdma_big_gate_post_first_recvs(
                tp, tp->slab + ds4_tp_slab_batch_in_offset(tp, layer),
                bytes)) {
            /* AUDIT 3.4: never bail before the status sync — the peer is
             * blocked reading our status byte. A broken pre-post / drain
             * counts as a failed round and falls through to the symmetric
             * sync + bounded TCP fallback (the QP is disabled for the
             * session either way). */
            fprintf(stderr,
                    "ds4-tp: bulk pre-drain post_recv failed — "
                    "TCP fallback\n");
            round_ok = 0;
        } else if (!tp_rdma_drain_decode_window(tp)) {
            fprintf(stderr,
                    "ds4-tp: RDMA receive-window drain failed — "
                    "TCP fallback\n");
            round_ok = 0;
        }
        if (round_ok)
            round_ok = tp_rdma_big_gate_exchange(
                    tp,
                    tp->slab + ds4_tp_slab_batch_out_offset(tp, layer),
                    tp->slab + ds4_tp_slab_batch_in_offset(tp, layer),
                    bytes, 1, recv_anchor_base, deadline);
        /* AUDIT-2026-08-17 (F1/F2): fast-status sync (see the row gate). */
        const double t_sync0 = tp_now_sec();
        const int sync_ok = tp_rdma_gate_sync(tp, round_ok, deadline);
        const double t_done = tp_now_sec();
        const int ok = round_ok && sync_ok;
        if (tp_gate_trace())
            fprintf(stderr,
                    "ds4-tp: batch gate l=%u rows=%u seq=%llu rdma "
                    "round=%.3fms sync=%.3fms ok=%d\n",
                    layer, rows, (unsigned long long)seq,
                    (t_sync0 - t_round0) * 1e3, (t_done - t_sync0) * 1e3,
                    ok);
        if (ok) return 1;
        /* Fall through to the TCP path below (its header is idempotent:
         * both sides re-send the same header, the reads validate it).
         * The TCP fallback inherits the exchange deadline; if the RDMA
         * path already burned most of it, the fallback fails cleanly
         * instead of outliving the spin. */
        tp_rdma_fall_back(tp, "batch", seq);
    }
#endif
    struct iovec iov[2] = {
        { &h, sizeof(h) },
        { tp->slab + ds4_tp_slab_batch_out_offset(tp, layer), bytes },
    };
    size_t want = sizeof(h) + bytes;
    /* AUDIT-2026-08-17 (F3): no poll before the writev. */
    if (!tp_sendv_full_dl(tp->data_fd, iov, 2, want, deadline)) return 0;
    ds4_tp_gate_header ph;
    if (!tp_read_full_dl(tp->data_fd, &ph, sizeof(ph), deadline)) return 0;
    if (!tp_gate_header_matches(tp, &ph, DS4_TP_BATCH_MAGIC,
                                layer, rows, seq)) {
        fprintf(stderr,
                "ds4-tp: batch gate desync: got l=%u rows=%u seq=%llu, "
                "want l=%u rows=%u seq=%llu\n",
                ph.layer, ph.gate, (unsigned long long)ph.seq,
                layer, rows, (unsigned long long)seq);
        return 0;
    }
    if (!tp_read_full_dl(tp->data_fd,
                         tp->slab + ds4_tp_slab_batch_in_offset(tp, layer),
                         bytes, deadline))
        return 0;
    tp_flush_range(tp->slab + ds4_tp_slab_batch_in_offset(tp, layer), bytes);
    return 1;
}

/* AUDIT-2026-09-13 Etapa 2: ATTN-gate local/peer checksum trace.  The
 * engine tags ATTN exchanges through the gate metadata proposal id; this
 * hook records the producer partial and the received peer payload after the
 * exchange completed, keyed by (seq, rank, layer, position, bytes).  The
 * records stay in memory and are dumped once at exit, so the steady-state
 * cost is a tagged check per gate and only tracing runs pay the checksum. */
typedef struct {
    uint64_t seq;
    uint64_t fnv_out;
    uint64_t fnv_in;
    float out0, out1, in0, in1;
    uint32_t layer;
    uint32_t position;
    uint32_t bytes;
    int32_t rank;
    int32_t ok;
} ds4_tp_attn_trace_rec;

#define DS4_TP_ATTN_TRACE_CAP 8192u
static ds4_tp_attn_trace_rec g_tp_attn_trace[DS4_TP_ATTN_TRACE_CAP];
static uint32_t g_tp_attn_trace_len;
static const char *g_tp_attn_trace_path;
static int g_tp_attn_trace_armed;

static uint64_t ds4_tp_attn_trace_fnv(const void *data, uint64_t bytes) {
    const uint8_t *p = data;
    uint64_t h = UINT64_C(1469598103934665603);
    for (uint64_t i = 0; i < bytes; i++) {
        h ^= p[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

static void ds4_tp_attn_trace_dump(void) {
    if (!g_tp_attn_trace_path || !g_tp_attn_trace_path[0]) return;
    FILE *f = strcmp(g_tp_attn_trace_path, "-") == 0
        ? stderr : fopen(g_tp_attn_trace_path, "w");
    if (!f) return;
    fprintf(f, "seq rank layer position bytes ok local_fnv peer_fnv "
               "local0 local1 peer0 peer1\n");
    for (uint32_t i = 0; i < g_tp_attn_trace_len; i++) {
        const ds4_tp_attn_trace_rec *r = &g_tp_attn_trace[i];
        fprintf(f,
                "%llu %d %u %u %u %d %016llx %016llx "
                "%.9g %.9g %.9g %.9g\n",
                (unsigned long long)r->seq, r->rank, r->layer, r->position,
                r->bytes, r->ok,
                (unsigned long long)r->fnv_out,
                (unsigned long long)r->fnv_in,
                (double)r->out0, (double)r->out1,
                (double)r->in0, (double)r->in1);
    }
    if (f != stderr) fclose(f);
}

void ds4_tp_attn_trace_record(const ds4_tp *tp, uint64_t tag,
                              uint32_t layer, uint64_t seq,
                              const void *out, const void *in,
                              uint64_t bytes, int ok) {
    if (!ds4_tp_attn_trace_tagged(tag)) return;
    if (!g_tp_attn_trace_armed) {
        g_tp_attn_trace_path = getenv("DS4_QWEN_TP_ATTN_TRACE");
        if (!g_tp_attn_trace_path || !g_tp_attn_trace_path[0]) return;
        g_tp_attn_trace_armed = 1;
        atexit(ds4_tp_attn_trace_dump);
    }
    if (g_tp_attn_trace_len >= DS4_TP_ATTN_TRACE_CAP) return;
    ds4_tp_attn_trace_rec *r = &g_tp_attn_trace[g_tp_attn_trace_len++];
    memset(r, 0, sizeof(*r));
    r->seq = seq;
    r->layer = layer;
    r->position = (uint32_t)(tag & UINT64_C(0xffffffff));
    r->bytes = bytes > UINT32_MAX ? UINT32_MAX : (uint32_t)bytes;
    r->rank = tp ? ds4_tp_rank(tp) : -1;
    r->ok = ok ? 1 : 0;
    if (out && bytes >= sizeof(float)) {
        r->fnv_out = ds4_tp_attn_trace_fnv(out, bytes);
        memcpy(&r->out0, out, sizeof(float));
        if (bytes >= 2u * sizeof(float))
            memcpy(&r->out1, (const char *)out + sizeof(float),
                   sizeof(float));
    }
    if (in && ok && bytes >= sizeof(float)) {
        r->fnv_in = ds4_tp_attn_trace_fnv(in, bytes);
        memcpy(&r->in0, in, sizeof(float));
        if (bytes >= 2u * sizeof(float))
            memcpy(&r->in1, (const char *)in + sizeof(float),
                   sizeof(float));
    }
}

/* Prefill batch gate: RDMA uses the pipelined registered-slab path above.
 * The fallback alternates 2MB TCP write/read rounds in the same order, so
 * neither side can fill its send buffer while the peer is also only writing
 * (the 4MB socket buffers absorb one round). */
#define DS4_TP_BIG_CHUNK (2ull * 1024ull * 1024ull)

int ds4_tp_big_gate_exchange(ds4_tp *tp, uint32_t layer, uint64_t seq,
                             const void *out, void *in, uint64_t bytes) {
    if (tp->data_fd < 0 || !out || !in || bytes == 0) return 0;
    tp_audit_io_begin(tp->rdma_active && tp_rdma_big_gate_capable(tp), bytes);
    const double gate_audit_t0 = tp_audit_now_ms();
    /* Header handshake deadline: generous, and ANCHORED SEPARATELY from
     * the exchange deadline (§7.22). The worker's gate-1 skew (10+ s —
     * its pipeline cache is 4x smaller than the leader's, so the first
     * prefill compiles far more shaders and it reaches gate 1 late) is
     * absorbed by the header read; the exchange deadline (round + sync +
     * TCP fallback = 35 s) starts only after BOTH sides are synchronized
     * on the header. The old deadline-from-exchange-start counted the
     * skew against the exchange: run 6's leader spent 15 s in the header
     * read, then its 20 s round timeout blew the 35 s deadline before the
     * sync/TCP fallback could run — the gate failed even though the
     * fallback was bounded. Scales with the arrival timeout (§5.2,
     * ds4_tp_header_timeout): a healthy node never beats its header
     * deadline before the slow peer reached the gate or failed on its
     * own. DS4_TP_HEADER_TIMEOUT overrides (default arrival + 10 s). */
    /* The fast Qwen framing carries the guarded header together with the
     * routed payload, from the 1-row decode vector up to the grouped-prefill
     * rows (strided receive ring, exact byte_len validated per gate). */
#ifdef DS4_TP_HAVE_VERBS
    const uint64_t qwen_fast_max_payload = tp_qwen_fast_max_payload(tp);
#else
    const uint64_t qwen_fast_max_payload = 0;
#endif
    /* `rdma_active` is mandatory here: the coordinated TCP fallback (legacy
     * big/batch gate or a failed fast gate) disables RDMA for the session
     * but does not clear qwen_fast_gate, so without this check the next
     * small gate retries RDMA against a peer already on TCP and hangs
     * (observed 2026-10-07: Qwen REPL turn 2 — the 22-token batch gate at
     * seq 385 fell back via the legacy big gate, then the 1-token decode
     * gate at seq 433 re-entered the fast RDMA path and timed out 58 s). */
    const bool qwen_fast_attempt =
        tp->rdma_active && tp->qwen_fast_gate && bytes != 0 &&
        bytes <= qwen_fast_max_payload;
    double hdr_tmo = ds4_tp_header_timeout();
    const double hdr_deadline = tp_now_sec() + hdr_tmo;
    ds4_tp_gate_header h = tp_gate_header_make(tp, layer, 0xB16u, seq);
    h.magic = DS4_TP_BATCH_MAGIC;
    if (!qwen_fast_attempt) {
        if (!tp_write_full_dl(tp->data_fd, &h, sizeof(h), hdr_deadline)) return 0;
        ds4_tp_gate_header ph;
        if (!tp_read_full_dl(tp->data_fd, &ph, sizeof(ph), hdr_deadline)) return 0;
        if (!tp_gate_header_matches(tp, &ph, DS4_TP_BATCH_MAGIC,
                                    layer, 0xB16u, seq)) {
            fprintf(stderr,
                    "ds4-tp: big gate desync: got l=%u tag=%x seq=%llu, want l=%u seq=%llu\n",
                    ph.layer, ph.gate, (unsigned long long)ph.seq,
                    layer, (unsigned long long)seq);
            return 0;
        }
        if (g_tp_gate_audit_io.active)
            g_tp_gate_audit_io.rdma_header_ms = tp_audit_now_ms() - gate_audit_t0;
    } else if (tp_gate_trace()) {
        fprintf(stderr,
                "ds4-tp: Qwen fast RDMA gate l=%u seq=%llu "
                "skipping TCP header\n",
                layer, (unsigned long long)seq);
    }
    /* Exchange deadline anchored at the header handshake completion
     * (see §7.21-§7.22): total = gate_timeout + status_timeout = 35 s <
     * spin bound 55 s. Bounds the drain, every RDMA round, the status
     * sync, and the TCP fallback chunked loop below — the fallback must
     * never outlive the spin. The pre-fix unbounded blocking reads let a
     * skewed peer's round (run 5) push the exchange past the spin bound,
     * which exited with stale partials and cascaded into GPUVM faults on
     * BOTH nodes. */
    const double deadline =
        tp_now_sec() + (double)tp->gate_timeout_sec +
        tp_status_timeout_sec();
    const bool trace = tp_gate_trace() != 0;
    if (trace)
        fprintf(stderr, "ds4-tp: big gate l=%u seq=%llu header done t=%.3f\n",
                layer, (unsigned long long)seq, tp_now_sec());
#ifdef DS4_TP_HAVE_VERBS
    if (qwen_fast_attempt) {
        const double t_round0 = tp_now_sec();
        const int round_ok = tp_rdma_qwen_fast_gate_exchange(
            tp, layer, seq, out, in, bytes, deadline);
        const double t_sync0 = tp_now_sec();
        const int sync_ok = tp_rdma_gate_sync(tp, round_ok, deadline);
        const double t_done = tp_now_sec();
        if (g_tp_gate_audit_io.active)
            g_tp_gate_audit_io.rdma_sync_ms = (t_done - t_sync0) * 1e3;
        const int ok = round_ok && sync_ok;
        if (tp_gate_trace())
            fprintf(stderr,
                    "ds4-tp: Qwen fast RDMA gate l=%u seq=%llu "
                    "round=%d sync=%d ok=%d round=%.3fms sync=%.3fms\n",
                    layer, (unsigned long long)seq, round_ok, sync_ok, ok,
                    (t_sync0 - t_round0) * 1e3,
                    (t_done - t_sync0) * 1e3);
        if (ok) {
            tp_audit_io_print(tp, layer, seq, 1);
            tp_audit_mark(TP_AUDIT_T10C_IO_PRINT_DONE);
            if (tp->model_family == DS4_TP_MODEL_FAMILY_QWEN4_EXP) {
                tp->qwen_big_fast_gates++;
                tp->qwen_big_fast_bytes += bytes;
            }
            return 1;
        }
        /* Both peers have completed the guarded status exchange before this
         * point.  Disable RDMA for the session and establish the ordinary TCP
         * header barrier before carrying this same payload over the existing
         * fallback; the old path remains the recovery mechanism. */
        tp_rdma_fall_back(tp, "Qwen fast", seq);
        tp->qwen_fast_gate = false;
        const double fallback_hdr_deadline = tp_now_sec() + hdr_tmo;
        if (!tp_write_full_dl(tp->data_fd, &h, sizeof(h), fallback_hdr_deadline))
            return 0;
        ds4_tp_gate_header ph;
        if (!tp_read_full_dl(tp->data_fd, &ph, sizeof(ph), fallback_hdr_deadline))
            return 0;
        if (!tp_gate_header_matches(tp, &ph, DS4_TP_BATCH_MAGIC,
                                    layer, 0xB16u, seq))
            return 0;
        if (g_tp_gate_audit_io.active)
            g_tp_gate_audit_io.rdma_header_ms =
                tp_audit_now_ms() - gate_audit_t0;
    }
    if (tp->rdma_active && tp_rdma_big_gate_capable(tp)) {
        /* Pre-post the round recvs BEFORE the drain (§7.22) — see the
         * batch gate path: the peer's round sends must always find a
         * posted recv or UC drops them (run 6: leader 0/11 recvs). */
        const double t_round0 = tp_now_sec(); /* AUDIT-2026-08-17 (F5) */
        int round_ok = 1;
        /* AUDIT-2026-08-24: same pre-post anchor rule as the batch gate. */
        const uint64_t recv_anchor_base = tp->rdma.bulk_recv_done;
        const double drain_t0 = tp_audit_now_ms();
        if (!tp_rdma_big_gate_post_first_recvs(tp, in, bytes)) {
            /* AUDIT 3.4: never bail before the status sync — the peer is
             * blocked reading our status byte. A broken pre-post / drain
             * counts as a failed round and falls through to the symmetric
             * sync + bounded TCP fallback. */
            fprintf(stderr,
                    "ds4-tp: bulk pre-drain post_recv failed — "
                    "TCP fallback\n");
            round_ok = 0;
        } else if (!tp_rdma_drain_decode_window(tp)) {
            fprintf(stderr,
                    "ds4-tp: RDMA receive-window drain failed — "
                    "TCP fallback\n");
            round_ok = 0;
        }
        if (g_tp_gate_audit_io.active)
            g_tp_gate_audit_io.rdma_drain_ms = tp_audit_now_ms() - drain_t0;
        tp_audit_mark(8);
        if (round_ok)
            round_ok =
                tp_rdma_big_gate_exchange(tp, out, in, bytes, 1,
                                          recv_anchor_base, deadline);
        tp_audit_mark(9);
        /* AUDIT-2026-08-17 (F1/F2): fast-status sync (see the row gate). */
        const double t_sync0 = tp_now_sec();
        const int sync_ok = tp_rdma_gate_sync(tp, round_ok, deadline);
        const double t_done = tp_now_sec();
        if (g_tp_gate_audit_io.active)
            g_tp_gate_audit_io.rdma_sync_ms = (t_done - t_sync0) * 1e3;
        tp_audit_mark(10);
        const int ok = round_ok && sync_ok;
        if (trace)
            fprintf(stderr,
                    "ds4-tp: big gate l=%u seq=%llu rdma round=%d sync=%d "
                    "ok=%d t=%.3f round=%.3fms sync=%.3fms\n",
                    layer, (unsigned long long)seq, round_ok, sync_ok, ok,
                    t_done, (t_sync0 - t_round0) * 1e3,
                    (t_done - t_sync0) * 1e3);
        if (ok) {
            tp_audit_io_print(tp, layer, seq, 1);
            if (tp->model_family == DS4_TP_MODEL_FAMILY_QWEN4_EXP) {
                tp->qwen_big_bulk_gates++;
                tp->qwen_big_bulk_bytes += bytes;
            }
            return 1;
        }
        tp_rdma_fall_back(tp, "big", seq);
        /* The TCP chunked loop below starts with the payload (the header
         * handshake above already consumed both headers). */
    }
#endif
    uint64_t off = 0;
    tp_audit_mark(8);
    int tcp_first = 1;
    if (trace)
        fprintf(stderr, "ds4-tp: big gate l=%u seq=%llu tcp fallback start "
                        "t=%.3f\n",
                layer, (unsigned long long)seq, tp_now_sec());
    while (off < bytes) {
        const uint64_t n = bytes - off > DS4_TP_BIG_CHUNK ?
                           DS4_TP_BIG_CHUNK : bytes - off;
        if (!tp_write_full_dl(tp->data_fd, (const char *)out + off, n,
                              deadline)) return 0;
        if (tcp_first) { tp_audit_mark(9); tcp_first = 0; }
        if (!tp_read_full_dl(tp->data_fd, (char *)in + off, n, deadline))
            return 0;
        tp_audit_mark(10);
        off += n;
    }
    tp_flush_range(in, bytes);
    if (trace)
        fprintf(stderr, "ds4-tp: big gate l=%u seq=%llu tcp fallback done "
                        "t=%.3f\n",
                layer, (unsigned long long)seq, tp_now_sec());
    tp_audit_io_print(tp, layer, seq, 1);
    if (tp->model_family == DS4_TP_MODEL_FAMILY_QWEN4_EXP) {
        tp->qwen_big_tcp_gates++;
        tp->qwen_big_tcp_bytes += bytes;
    }
    if (getenv("DS4_GLM_TP_DEBUG")) {
        const float *o = (const float *)out, *i = (const float *)in;
        fprintf(stderr,
                "ds4-tp: big gate l=%u seq=%llu out[0..3]=%g %g %g %g in[0..3]=%g %g %g %g\n",
                layer, (unsigned long long)seq,
                o[0], o[1], o[2], o[3], i[0], i[1], i[2], i[3]);
    }
    return 1;
}

/* ------------------------------------------------------------------------
 * Lockstep control plane.
 * --------------------------------------------------------------------- */

typedef struct {
    uint64_t session_id;
    uint32_t count;
    uint32_t reserved;
} ds4_tp_token_command_header;

typedef struct {
    uint64_t session_id;
    int32_t value;
    uint32_t reserved;
} ds4_tp_value_command;

typedef struct {
    uint64_t session_id;
    uint64_t seq;
    int32_t token;
    uint32_t reserved;
} ds4_tp_eval_command;

typedef struct {
    uint32_t count;
    uint32_t reserved;
} ds4_tp_batch_command_header;

typedef struct {
    uint64_t prefill_session_id;
    uint32_t prompt_count;
    uint32_t item_count;
} ds4_tp_mixed_command_header;

typedef struct {
    uint64_t session_id;
    int32_t status;
    uint32_t reserved;
} ds4_tp_command_ack;

static int tp_send_token_command(ds4_tp *tp, uint32_t type,
                                 uint64_t session_id, const int *tokens,
                                 uint32_t count, uint32_t flags) {
    const uint64_t bytes64 = sizeof(ds4_tp_token_command_header) +
                             (uint64_t)count * sizeof(int32_t);
    if (!tp || (!tokens && count != 0) || bytes64 > UINT32_MAX) return 0;
    const uint32_t bytes = (uint32_t)bytes64;
    uint8_t *payload = malloc(bytes ? bytes : 1u);
    if (!payload) return 0;
    ds4_tp_token_command_header h = { session_id, count, flags };
    memcpy(payload, &h, sizeof(h));
    int32_t *wire_tokens = (int32_t *)(payload + sizeof(h));
    for (uint32_t i = 0; i < count; i++) wire_tokens[i] = (int32_t)tokens[i];
    const int ok = tp_send_frame(tp->control_fd, type, payload, bytes);
    free(payload);
    return ok;
}

int ds4_tp_send_session_create(ds4_tp *tp, uint64_t session_id, int ctx_size) {
    ds4_tp_value_command msg = { session_id, (int32_t)ctx_size, 0 };
    return tp_send_frame(tp->control_fd, DS4_TP_FRAME_SESSION_CREATE,
                         &msg, sizeof(msg));
}

int ds4_tp_send_session_destroy(ds4_tp *tp, uint64_t session_id) {
    return tp_send_frame(tp->control_fd, DS4_TP_FRAME_SESSION_DESTROY,
                         &session_id, sizeof(session_id));
}

int ds4_tp_send_sync(ds4_tp *tp, uint64_t session_id,
                     const int *tokens, uint32_t n_tokens) {
    if (!tp) return 0;
    ds4_tp_begin_operation(tp, session_id);
    const int ok = tp_send_token_command(tp, DS4_TP_FRAME_SYNC, session_id,
                                         tokens, n_tokens, 0);
    if (!ok) ds4_tp_mark_failed(tp);
    return ok;
}

int ds4_tp_send_eval(ds4_tp *tp, uint64_t session_id,
                     uint64_t seq, int token) {
    if (!tp) return 0;
    ds4_tp_begin_operation(tp, session_id);
    ds4_tp_eval_command msg = { session_id, seq, (int32_t)token, 0 };
    const int ok = tp_send_frame(tp->control_fd, DS4_TP_FRAME_EVAL,
                                 &msg, sizeof(msg));
    if (!ok) ds4_tp_mark_failed(tp);
    return ok;
}

int ds4_tp_send_rewind(ds4_tp *tp, uint64_t session_id, int pos) {
    if (!tp) return 0;
    ds4_tp_advance_epoch(tp, session_id);
    ds4_tp_value_command msg = { session_id, (int32_t)pos, 0 };
    const int ok = tp_send_frame(tp->control_fd, DS4_TP_FRAME_REWIND,
                                 &msg, sizeof(msg));
    if (!ok) ds4_tp_mark_failed(tp);
    return ok;
}

int ds4_tp_send_invalidate(ds4_tp *tp, uint64_t session_id) {
    if (!tp) return 0;
    ds4_tp_advance_epoch(tp, session_id);
    const int ok = tp_send_frame(tp->control_fd, DS4_TP_FRAME_INVALIDATE,
                                 &session_id, sizeof(session_id));
    if (!ok) ds4_tp_mark_failed(tp);
    return ok;
}

int ds4_tp_send_eval_batch(ds4_tp *tp, const ds4_tp_batch_item *items,
                           uint32_t count) {
    const uint64_t bytes64 = sizeof(ds4_tp_batch_command_header) +
                             (uint64_t)count * sizeof(*items);
    if (!tp || !items || count == 0 || bytes64 > UINT32_MAX) return 0;
    if (tp->active_session_id != 0)
        ds4_tp_begin_operation(tp, tp->active_session_id);
    const uint32_t bytes = (uint32_t)bytes64;
    uint8_t *payload = malloc(bytes);
    if (!payload) return 0;
    ds4_tp_batch_command_header h = { count, 0 };
    memcpy(payload, &h, sizeof(h));
    memcpy(payload + sizeof(h), items, (size_t)count * sizeof(*items));
    const int ok = tp_send_frame(tp->control_fd, DS4_TP_FRAME_EVAL_BATCH,
                                 payload, bytes);
    free(payload);
    if (!ok) ds4_tp_mark_failed(tp);
    return ok;
}

int ds4_tp_send_mixed_batch(ds4_tp *tp, uint64_t prefill_session_id,
                            const int *prompt, uint32_t prompt_count,
                            const ds4_tp_batch_item *items,
                            uint32_t count) {
    const uint64_t prompt_bytes = (uint64_t)prompt_count * sizeof(int32_t);
    const uint64_t item_bytes = (uint64_t)count * sizeof(*items);
    const uint64_t bytes64 = sizeof(ds4_tp_mixed_command_header) +
                             prompt_bytes + item_bytes;
    if (!tp || !prompt || prompt_count == 0 || !items || count == 0 ||
        bytes64 > UINT32_MAX) return 0;
    if (tp->active_session_id != 0)
        ds4_tp_begin_operation(tp, tp->active_session_id);
    const uint32_t bytes = (uint32_t)bytes64;
    uint8_t *payload = malloc(bytes);
    if (!payload) return 0;
    ds4_tp_mixed_command_header h = {
        prefill_session_id, prompt_count, count
    };
    memcpy(payload, &h, sizeof(h));
    int32_t *wire_tokens = (int32_t *)(payload + sizeof(h));
    for (uint32_t i = 0; i < prompt_count; i++) {
        wire_tokens[i] = (int32_t)prompt[i];
    }
    memcpy(payload + sizeof(h) + prompt_bytes, items, (size_t)item_bytes);
    const int ok = tp_send_frame(tp->control_fd, DS4_TP_FRAME_MIXED_BATCH,
                                 payload, bytes);
    free(payload);
    if (!ok) ds4_tp_mark_failed(tp);
    return ok;
}

int ds4_tp_send_command_ack(ds4_tp *tp, uint64_t session_id, int status) {
    ds4_tp_command_ack ack = { session_id, (int32_t)status, 0 };
    return tp_send_frame(tp->control_fd, DS4_TP_FRAME_COMMAND_ACK,
                         &ack, sizeof(ack));
}

int ds4_tp_wait_command_ack(ds4_tp *tp, uint64_t session_id,
                            const char *operation, char *err, size_t errlen) {
    uint32_t type = 0, bytes = 0;
    ds4_tp_command_ack ack;
    if (!tp_read_frame_header(tp->control_fd, &type, &bytes) ||
        type != DS4_TP_FRAME_COMMAND_ACK || bytes != sizeof(ack) ||
        !tp_read_full(tp->control_fd, &ack, sizeof(ack))) {
        ds4_tp_mark_failed(tp);
        tp_set_err(err, errlen, "tp: worker failed during %s",
                   operation ? operation : "command");
        return 0;
    }
    if (ack.session_id != session_id || ack.status != 0) {
        tp_set_err(err, errlen,
                   "tp: worker %s failed (session %llu, status %d)",
                   operation ? operation : "command",
                   (unsigned long long)ack.session_id, (int)ack.status);
        return 0;
    }
    return 1;
}

int ds4_tp_send_stop(ds4_tp *tp) {
    return tp_send_frame(tp->control_fd, DS4_TP_FRAME_STOP, NULL, 0);
}

void ds4_tp_command_free(ds4_tp_command *command) {
    if (!command) return;
    free(command->tokens);
    free(command->items);
    memset(command, 0, sizeof(*command));
    command->type = DS4_TP_FRAME_ERROR;
}

static int tp_command_decode_tokens(ds4_tp_command *command,
                                    const uint8_t *payload,
                                    uint32_t bytes,
                                    char *err, size_t errlen) {
    if (bytes < sizeof(ds4_tp_token_command_header)) return 0;
    ds4_tp_token_command_header h;
    memcpy(&h, payload, sizeof(h));
    const uint64_t want = sizeof(h) + (uint64_t)h.count * sizeof(int32_t);
    if (want != bytes) return 0;
    int *tokens = malloc(h.count ? (size_t)h.count * sizeof(*tokens) : 1u);
    if (!tokens) {
        tp_set_err(err, errlen, "tp: command token allocation failed");
        return -1;
    }
    const int32_t *wire_tokens = (const int32_t *)(payload + sizeof(h));
    for (uint32_t i = 0; i < h.count; i++) tokens[i] = wire_tokens[i];
    command->session_id = h.session_id;
    command->tokens = tokens;
    command->n_tokens = h.count;
    command->value = (int)h.reserved;
    return 1;
}

int ds4_tp_recv_command(ds4_tp *tp, ds4_tp_command *command,
                        char *err, size_t errlen) {
    memset(command, 0, sizeof(*command));
    command->type = DS4_TP_FRAME_ERROR;
    uint32_t ftype = 0, bytes = 0;
    if (!tp_read_frame_header(tp->control_fd, &ftype, &bytes)) {
        tp_set_err(err, errlen, "tp: control channel closed");
        return 0;
    }
    uint8_t *payload = NULL;
    if (bytes != 0) {
        payload = malloc(bytes);
        if (!payload || !tp_read_full(tp->control_fd, payload, bytes)) {
            free(payload);
            tp_set_err(err, errlen, "tp: truncated command frame");
            return 0;
        }
    }
    int ok = 1;
    switch (ftype) {
    case DS4_TP_FRAME_SYNC:
    case DS4_TP_FRAME_VERIFY:
        ok = tp_command_decode_tokens(command, payload, bytes, err, errlen);
        break;
    case DS4_TP_FRAME_SESSION_CREATE:
    case DS4_TP_FRAME_REWIND: {
        ds4_tp_value_command msg;
        if (bytes != sizeof(msg)) { ok = 0; break; }
        memcpy(&msg, payload, sizeof(msg));
        command->session_id = msg.session_id;
        command->value = msg.value;
        break;
    }
    case DS4_TP_FRAME_SESSION_DESTROY:
    case DS4_TP_FRAME_INVALIDATE:
    case DS4_TP_FRAME_LOGITS_REQUEST:
        if (bytes != sizeof(command->session_id)) { ok = 0; break; }
        memcpy(&command->session_id, payload, sizeof(command->session_id));
        break;
    case DS4_TP_FRAME_EVAL: {
        ds4_tp_eval_command msg;
        if (bytes != sizeof(msg)) { ok = 0; break; }
        memcpy(&msg, payload, sizeof(msg));
        command->session_id = msg.session_id;
        command->seq = msg.seq;
        command->value = msg.token;
        break;
    }
    case DS4_TP_FRAME_EVAL_BATCH: {
        ds4_tp_batch_command_header h;
        if (bytes < sizeof(h)) { ok = 0; break; }
        memcpy(&h, payload, sizeof(h));
        const uint64_t want = sizeof(h) +
                              (uint64_t)h.count * sizeof(ds4_tp_batch_item);
        if (h.count == 0 || want != bytes) { ok = 0; break; }
        command->items = malloc((size_t)h.count * sizeof(*command->items));
        if (!command->items) { ok = -1; break; }
        memcpy(command->items, payload + sizeof(h),
               (size_t)h.count * sizeof(*command->items));
        command->n_items = h.count;
        break;
    }
    case DS4_TP_FRAME_MIXED_BATCH: {
        ds4_tp_mixed_command_header h;
        if (bytes < sizeof(h)) { ok = 0; break; }
        memcpy(&h, payload, sizeof(h));
        const uint64_t token_bytes =
            (uint64_t)h.prompt_count * sizeof(int32_t);
        const uint64_t item_bytes =
            (uint64_t)h.item_count * sizeof(ds4_tp_batch_item);
        const uint64_t want = sizeof(h) + token_bytes + item_bytes;
        if (h.prompt_count == 0 || h.item_count == 0 || want != bytes) {
            ok = 0;
            break;
        }
        command->tokens = malloc((size_t)h.prompt_count *
                                 sizeof(*command->tokens));
        command->items = malloc((size_t)h.item_count *
                                sizeof(*command->items));
        if (!command->tokens || !command->items) { ok = -1; break; }
        const int32_t *wire_tokens =
            (const int32_t *)(payload + sizeof(h));
        for (uint32_t i = 0; i < h.prompt_count; i++) {
            command->tokens[i] = wire_tokens[i];
        }
        memcpy(command->items, payload + sizeof(h) + token_bytes,
               (size_t)item_bytes);
        command->session_id = h.prefill_session_id;
        command->n_tokens = h.prompt_count;
        command->n_items = h.item_count;
        break;
    }
    case DS4_TP_FRAME_QWEN_VERIFY_BEGIN:
        if (bytes != sizeof(command->qwen_begin)) { ok = 0; break; }
        memcpy(&command->qwen_begin, payload, sizeof(command->qwen_begin));
        command->session_id = command->qwen_begin.session_id;
        break;
    case DS4_TP_FRAME_STOP:
        if (bytes != 0) ok = 0;
        break;
    default:
        ok = 0;
        break;
    }
    free(payload);
    if (ok <= 0) {
        ds4_tp_command_free(command);
        if (ok == 0) {
            tp_set_err(err, errlen, "tp: invalid command frame type %u (%u bytes)",
                       ftype, bytes);
        } else if (!err || !err[0]) {
            tp_set_err(err, errlen, "tp: command allocation failed");
        }
        return 0;
    }
    command->type = (ds4_tp_frame_type)ftype;
    return 1;
}

int ds4_tp_send_logits_half(ds4_tp *tp, const float *half, uint32_t count) {
    return tp_send_frame(tp->control_fd, DS4_TP_FRAME_LOGITS,
                         half, count * sizeof(float));
}

int ds4_tp_send_argmax_half(ds4_tp *tp, int32_t index, float value) {
    struct { int32_t index; float value; } msg = { index, value };
    return tp_send_frame(tp->control_fd, DS4_TP_FRAME_ARGMAX,
                         &msg, sizeof(msg));
}

int ds4_tp_recv_argmax_half(ds4_tp *tp, int32_t *index, float *value) {
    uint32_t type = 0, bytes = 0;
    struct { int32_t index; float value; } msg;
    if (!tp_read_frame_header(tp->control_fd, &type, &bytes) ||
        type != DS4_TP_FRAME_ARGMAX || bytes != sizeof(msg) ||
        !tp_read_full(tp->control_fd, &msg, sizeof(msg))) {
        fprintf(stderr, "ds4-tp: bad argmax frame (type %u bytes %u)\n",
                type, bytes);
        return 0;
    }
    if (index) *index = msg.index;
    if (value) *value = msg.value;
    return 1;
}

int ds4_tp_send_logits_request(ds4_tp *tp, uint64_t session_id) {
    return tp_send_frame(tp->control_fd, DS4_TP_FRAME_LOGITS_REQUEST,
                         &session_id, sizeof(session_id));
}

int ds4_tp_recv_logits_half(ds4_tp *tp, float *half, uint32_t count) {
    uint32_t type = 0, bytes = 0;
    if (!tp_read_frame_header(tp->control_fd, &type, &bytes) ||
        type != DS4_TP_FRAME_LOGITS || bytes != count * sizeof(float)) {
        fprintf(stderr, "ds4-tp: bad logits frame (type %u bytes %u)\n", type, bytes);
        return 0;
    }
    return tp_read_full(tp->control_fd, half, bytes);
}

int ds4_tp_send_verify(ds4_tp *tp, uint64_t session_id,
                       const int *drafts, uint32_t n, uint32_t flags) {
    if (!tp) return 0;
    ds4_tp_begin_operation(tp, session_id);
    const int ok = tp_send_token_command(tp, DS4_TP_FRAME_VERIFY, session_id,
                                         drafts, n, flags);
    if (!ok) ds4_tp_mark_failed(tp);
    return ok;
}

int ds4_tp_send_verify_step(ds4_tp *tp, int32_t action, int32_t index) {
    if (!tp || (action != 0 && action != 1) || index < 0) {
        fprintf(stderr,
                "ds4-tp: refusing invalid verify-step action=%d index=%d\n",
                action, index);
        return 0;
    }
    struct { int32_t action; int32_t index; } msg = { action, index };
    return tp_send_frame(tp->control_fd, DS4_TP_FRAME_VERIFY_STEP,
                         &msg, sizeof(msg));
}

int ds4_tp_recv_verify_control(ds4_tp *tp, int *kind,
                               int32_t *first, int32_t *second) {
    uint32_t type = 0, bytes = 0;
    struct { int32_t first; int32_t second; } msg;
    if (!tp || !kind || !first || !second ||
        !tp_read_frame_header(tp->control_fd, &type, &bytes)) {
        return 0;
    }
    if (type == DS4_TP_FRAME_VERIFY_COMMIT) {
        if (bytes != sizeof(msg) || !tp_read_full(tp->control_fd, &msg, sizeof(msg))) {
            fprintf(stderr, "ds4-tp: bad verify-commit frame (type %u bytes %u)\n",
                    type, bytes);
            return 0;
        }
        *kind = 1;
    } else if (type == DS4_TP_FRAME_VERIFY_STEP) {
        if (bytes != sizeof(msg) || !tp_read_full(tp->control_fd, &msg, sizeof(msg))) {
            fprintf(stderr, "ds4-tp: bad verify-step frame (type %u bytes %u)\n",
                    type, bytes);
            return 0;
        }
        *kind = 2;
    } else {
        fprintf(stderr, "ds4-tp: unexpected verify control frame (type %u bytes %u)\n",
                type, bytes);
        return 0;
    }
    *first = msg.first;
    *second = msg.second;
    return 1;
}

int ds4_tp_send_verify_commit(ds4_tp *tp, int32_t mode, int32_t n) {
    if (!tp || mode < DS4_TP_DSPARK_COMMIT_ROLLBACK ||
        mode > DS4_TP_DSPARK_COMMIT_PREFIX || n < 0 ||
        (mode == DS4_TP_DSPARK_COMMIT_FULL && n != 0) ||
        (mode == DS4_TP_DSPARK_COMMIT_PREFIX && n <= 0)) {
        fprintf(stderr,
                "ds4-tp: refusing invalid verify-commit mode=%d n=%d\n",
                mode, n);
        return 0;
    }
    if (mode == DS4_TP_DSPARK_COMMIT_PREFIX &&
        (tp->dspark_caps_peer & DS4_TP_DSPARK_CAP_PREFIX_COMMIT) == 0) {
        fprintf(stderr,
                "ds4-tp: peer lacks DSpark prefix-commit capability "
                "(caps=%08x); refusing commit mode=%d\n",
                tp->dspark_caps_peer, mode);
        return 0;
    }
    struct { int32_t mode; int32_t n; } msg = { mode, n };
    return tp_send_frame(tp->control_fd, DS4_TP_FRAME_VERIFY_COMMIT,
                         &msg, sizeof(msg));
}

int ds4_tp_recv_verify_commit(ds4_tp *tp, int32_t *mode, int32_t *n) {
    int kind = 0;
    if (!ds4_tp_recv_verify_control(tp, &kind, mode, n) || kind != 1) {
        fprintf(stderr, "ds4-tp: expected verify-commit control frame\n");
        return 0;
    }
    return 1;
}

uint32_t ds4_tp_dspark_caps_peer(const ds4_tp *tp) {
    return tp ? tp->dspark_caps_peer : 0u;
}

/* ------------------------------------------------------------------------
 * Qwen MTP EP transaction transport (plan_mtp.md §7.2, phase 7a).
 *
 * Fixed-size, exactly-framed messages on the control socket.  The receive
 * path trusts neither the sender's type nor its length: any mismatch is a
 * hard protocol error that poisons the pair instead of feeding an undersized
 * or oversized buffer.  State validation is separated from framing so a
 * rejected READY/COMMIT never mutates the frontier.  No function here posts
 * a data-plane gate or touches the GPU: the whole transaction is control
 * traffic until phase 7b plugs the M-row graph into the worker callback.
 * ------------------------------------------------------------------------ */

void ds4_tp_identity_qwen_verify_defaults(ds4_tp_identity *id) {
    if (!id || id->model_family != DS4_TP_MODEL_FAMILY_QWEN4_EXP) return;
    id->qwen_mtp_abi = DS4_TP_QWEN_MTP_ABI_V1;
    id->qwen_verify_caps =
        DS4_TP_QWEN_CAP_TARGET_VERIFY | DS4_TP_QWEN_CAP_PREFIX_BANKS |
        DS4_TP_QWEN_CAP_KV_APPEND | DS4_TP_QWEN_CAP_BF16_CACHE |
        DS4_TP_QWEN_CAP_SHARED_SPLIT | DS4_TP_QWEN_CAP_VOCAB_SPLIT |
        DS4_TP_QWEN_CAP_FAST_RING;
    id->qwen_verify_policies =
        DS4_TP_QWEN_POLICY_MASK(DS4_TP_QWEN_POLICY_EXACT_M1);
    id->qwen_max_m = DS4_TP_QWEN_VERIFY_MAX_ROWS;
}

void ds4_tp_qwen_tx_init(ds4_tp_qwen_tx *tx, const ds4_tp_qwen_tx_cfg *cfg) {
    if (!tx) return;
    memset(tx, 0, sizeof(*tx));
    if (cfg) tx->cfg = *cfg;
    if (tx->cfg.max_m == 0 ||
        tx->cfg.max_m > DS4_TP_QWEN_VERIFY_MAX_ROWS) {
        tx->cfg.max_m = DS4_TP_QWEN_VERIFY_MAX_ROWS;
    }
}

static int tp_qwen_send(ds4_tp *tp, uint32_t type, const void *msg,
                        uint32_t bytes) {
    if (!tp || !msg) return 0;
    if (!tp_send_frame(tp->control_fd, type, msg, bytes)) {
        ds4_tp_mark_failed(tp);
        return 0;
    }
    return 1;
}

static int tp_qwen_recv(ds4_tp *tp, uint32_t type, void *msg, uint32_t bytes,
                        const char *what, char *err, size_t errlen) {
    if (!tp || !msg) return 0;
    uint32_t rtype = 0, rbytes = 0;
    if (!tp_read_frame_header(tp->control_fd, &rtype, &rbytes) ||
        rtype != type || rbytes != bytes ||
        !tp_read_full(tp->control_fd, msg, bytes)) {
        ds4_tp_mark_failed(tp);
        tp_set_err(err, errlen,
                   "tp qwen: bad %s frame (type %u bytes %u; want %u/%u)",
                   what, rtype, rbytes, type, bytes);
        return 0;
    }
    return 1;
}

int ds4_tp_qwen_send_begin(ds4_tp *tp, const ds4_tp_qwen_begin *msg) {
    return tp_qwen_send(tp, DS4_TP_FRAME_QWEN_VERIFY_BEGIN, msg,
                        (uint32_t)sizeof(*msg));
}

int ds4_tp_qwen_recv_begin(ds4_tp *tp, ds4_tp_qwen_begin *msg,
                           char *err, size_t errlen) {
    return tp_qwen_recv(tp, DS4_TP_FRAME_QWEN_VERIFY_BEGIN, msg,
                        (uint32_t)sizeof(*msg), "BEGIN_VERIFY", err, errlen);
}

int ds4_tp_qwen_send_ready(ds4_tp *tp, const ds4_tp_qwen_ready *msg) {
    return tp_qwen_send(tp, DS4_TP_FRAME_QWEN_VERIFY_READY, msg,
                        (uint32_t)sizeof(*msg));
}

int ds4_tp_qwen_recv_ready(ds4_tp *tp, ds4_tp_qwen_ready *msg,
                           char *err, size_t errlen) {
    return tp_qwen_recv(tp, DS4_TP_FRAME_QWEN_VERIFY_READY, msg,
                        (uint32_t)sizeof(*msg), "READY", err, errlen);
}

int ds4_tp_qwen_send_result(ds4_tp *tp, const ds4_tp_qwen_result *msg) {
    return tp_qwen_send(tp, DS4_TP_FRAME_QWEN_VERIFY_RESULT, msg,
                        (uint32_t)sizeof(*msg));
}

int ds4_tp_qwen_recv_result(ds4_tp *tp, ds4_tp_qwen_result *msg,
                            char *err, size_t errlen) {
    return tp_qwen_recv(tp, DS4_TP_FRAME_QWEN_VERIFY_RESULT, msg,
                        (uint32_t)sizeof(*msg), "VERIFY_RESULT", err, errlen);
}

int ds4_tp_qwen_send_commit(ds4_tp *tp, const ds4_tp_qwen_commit *msg) {
    return tp_qwen_send(tp, DS4_TP_FRAME_QWEN_VERIFY_COMMIT, msg,
                        (uint32_t)sizeof(*msg));
}

int ds4_tp_qwen_recv_commit(ds4_tp *tp, ds4_tp_qwen_commit *msg,
                            char *err, size_t errlen) {
    return tp_qwen_recv(tp, DS4_TP_FRAME_QWEN_VERIFY_COMMIT, msg,
                        (uint32_t)sizeof(*msg), "COMMIT_PREFIX", err, errlen);
}

int ds4_tp_qwen_send_ack(ds4_tp *tp, const ds4_tp_qwen_ack *msg) {
    return tp_qwen_send(tp, DS4_TP_FRAME_QWEN_VERIFY_ACK, msg,
                        (uint32_t)sizeof(*msg));
}

int ds4_tp_qwen_recv_ack(ds4_tp *tp, ds4_tp_qwen_ack *msg,
                         char *err, size_t errlen) {
    return tp_qwen_recv(tp, DS4_TP_FRAME_QWEN_VERIFY_ACK, msg,
                        (uint32_t)sizeof(*msg), "COMMIT_ACK", err, errlen);
}

uint32_t ds4_tp_qwen_validate_begin(const ds4_tp_qwen_tx *tx,
                                    const ds4_tp_qwen_begin *begin) {
    if (!tx || !begin) return DS4_TP_QWEN_STATUS_ERR_STATE;
    if (begin->abi != DS4_TP_QWEN_MTP_ABI_V1 || begin->flags != 0u ||
        begin->reserved != 0u) {
        return DS4_TP_QWEN_STATUS_ERR_ABI;
    }
    if (begin->session_id == 0u || begin->session_id != tx->cfg.session_id) {
        return DS4_TP_QWEN_STATUS_ERR_STATE;
    }
    if (tx->active) return DS4_TP_QWEN_STATUS_ERR_BUSY;
    if (begin->m < 2u || begin->m > DS4_TP_QWEN_VERIFY_MAX_ROWS ||
        begin->m > tx->cfg.max_m) {
        return DS4_TP_QWEN_STATUS_ERR_M;
    }
    if (begin->n != tx->cfg.committed_n) return DS4_TP_QWEN_STATUS_ERR_N;
    if (begin->cycle == 0u ||
        (tx->last_cycle != 0u && begin->cycle <= tx->last_cycle)) {
        return DS4_TP_QWEN_STATUS_ERR_STATE;
    }
    if (begin->mode != 0u || (tx->cfg.supported_modes & 1u) == 0u) {
        return DS4_TP_QWEN_STATUS_ERR_MODE;
    }
    if (begin->policy >= 32u ||
        (tx->cfg.supported_policies &
             DS4_TP_QWEN_POLICY_MASK(begin->policy)) == 0u) {
        return DS4_TP_QWEN_STATUS_ERR_POLICY;
    }
    if (tx->predictor_fingerprint_set &&
        begin->predictor_fingerprint != tx->predictor_fingerprint) {
        return DS4_TP_QWEN_STATUS_ERR_STATE;
    }
    if (tx->cfg.n_vocab != 0u) {
        for (uint32_t i = 0; i < begin->m; i++) {
            if (begin->tokens[i] < 0 ||
                (uint32_t)begin->tokens[i] >= tx->cfg.n_vocab) {
                return DS4_TP_QWEN_STATUS_ERR_TOKEN;
            }
        }
    }
    return DS4_TP_QWEN_STATUS_OK;
}

uint32_t ds4_tp_qwen_validate_commit(const ds4_tp_qwen_tx *tx,
                                     const ds4_tp_qwen_commit *commit) {
    if (!tx || !commit) return DS4_TP_QWEN_STATUS_ERR_STATE;
    if (commit->abi != DS4_TP_QWEN_MTP_ABI_V1) {
        return DS4_TP_QWEN_STATUS_ERR_ABI;
    }
    if (!tx->active) return DS4_TP_QWEN_STATUS_ERR_STATE;
    if (commit->session_id != tx->req.session_id ||
        commit->cycle != tx->req.cycle || commit->n != tx->req.n ||
        commit->m != tx->req.m) {
        return DS4_TP_QWEN_STATUS_ERR_STATE;
    }
    if (commit->c > commit->m) return DS4_TP_QWEN_STATUS_ERR_C;
    if ((commit->disposition & ~DS4_TP_QWEN_DISPOSITION_MASK) != 0u ||
        commit->pending_valid > 1u) {
        return DS4_TP_QWEN_STATUS_ERR_DISPOSITION;
    }
    if ((commit->disposition & DS4_TP_QWEN_DISPOSITION_ABORT) != 0u &&
        commit->c != 0u) {
        return DS4_TP_QWEN_STATUS_ERR_DISPOSITION;
    }
    if ((commit->disposition & DS4_TP_QWEN_DISPOSITION_PENDING) !=
        (commit->pending_valid ? DS4_TP_QWEN_DISPOSITION_PENDING : 0u)) {
        return DS4_TP_QWEN_STATUS_ERR_DISPOSITION;
    }
    if (commit->pending_valid && tx->cfg.n_vocab != 0u &&
        (commit->pending_token < 0 ||
         (uint32_t)commit->pending_token >= tx->cfg.n_vocab)) {
        return DS4_TP_QWEN_STATUS_ERR_DISPOSITION;
    }
    return DS4_TP_QWEN_STATUS_OK;
}

/* Leader-side row-result validation.  When the vocab split is active the
 * peer (rank 1) owns [n_vocab/2, n_vocab); a result outside that half would
 * corrupt the merge tie rule, so it is a protocol error. */
static uint32_t tp_qwen_validate_result(const ds4_tp_qwen_tx *tx,
                                        const ds4_tp_qwen_result *result) {
    if (!tx || !result) return DS4_TP_QWEN_STATUS_ERR_STATE;
    if (result->abi != DS4_TP_QWEN_MTP_ABI_V1 ||
        (result->flags & ~DS4_TP_QWEN_RESULT_FLAG_ERROR) != 0u) {
        return DS4_TP_QWEN_STATUS_ERR_ABI;
    }
    if (!tx->active) return DS4_TP_QWEN_STATUS_ERR_STATE;
    if (result->session_id != tx->req.session_id ||
        result->cycle != tx->req.cycle || result->n != tx->req.n ||
        result->m != tx->req.m) {
        return DS4_TP_QWEN_STATUS_ERR_STATE;
    }
    const uint32_t error = result->flags & DS4_TP_QWEN_RESULT_FLAG_ERROR;
    if (error) {
        if (result->count != 0u) return DS4_TP_QWEN_STATUS_ERR_RESULT;
        return DS4_TP_QWEN_STATUS_OK;
    }
    if (result->count != result->m) return DS4_TP_QWEN_STATUS_ERR_RESULT;
    const uint32_t lo = tx->cfg.vocab_split && tx->cfg.n_vocab != 0u
        ? tx->cfg.n_vocab / 2u : 0u;
    const uint32_t hi = tx->cfg.n_vocab != 0u ? tx->cfg.n_vocab : UINT32_MAX;
    for (uint32_t i = 0; i < result->count; i++) {
        if (!isfinite(result->rows[i].value)) {
            return DS4_TP_QWEN_STATUS_ERR_RESULT;
        }
        if (tx->cfg.n_vocab != 0u &&
            (result->rows[i].argmax < 0 ||
             (uint32_t)result->rows[i].argmax < lo ||
             (uint32_t)result->rows[i].argmax >= hi)) {
            return DS4_TP_QWEN_STATUS_ERR_RESULT;
        }
    }
    return DS4_TP_QWEN_STATUS_OK;
}

int ds4_tp_qwen_leader_begin(ds4_tp *tp, ds4_tp_qwen_tx *tx, uint32_t cycle,
                             uint32_t n, uint32_t m, const int32_t *tokens,
                             uint32_t mode, uint32_t policy,
                             uint64_t predictor_fingerprint,
                             ds4_tp_qwen_ready *ready,
                             char *err, size_t errlen) {
    if (!tp || !tx || !tokens) return 0;
    if (m > DS4_TP_QWEN_VERIFY_MAX_ROWS) {
        tp_set_err(err, errlen, "tp qwen: local M=%u exceeds ABI maximum", m);
        return 0;
    }
    ds4_tp_qwen_begin begin;
    memset(&begin, 0, sizeof(begin));
    begin.session_id = tx->cfg.session_id;
    begin.abi = DS4_TP_QWEN_MTP_ABI_V1;
    begin.cycle = cycle;
    begin.n = n;
    begin.m = m;
    begin.mode = mode;
    begin.policy = policy;
    begin.predictor_fingerprint = predictor_fingerprint;
    for (uint32_t i = 0; i < m; i++) begin.tokens[i] = tokens[i];
    const uint32_t local = ds4_tp_qwen_validate_begin(tx, &begin);
    if (local != DS4_TP_QWEN_STATUS_OK) {
        tp_set_err(err, errlen,
                   "tp qwen: local BEGIN rejected (status %u) at n=%u m=%u "
                   "cycle=%u committed=%u",
                   local, n, m, cycle, tx->cfg.committed_n);
        return 0;
    }
    /* The attempt consumes the cycle even if the worker rejects it.  The
     * operation counter advances before BEGIN is on the wire so the peer's
     * 48 verify gates always observe the same op_id slot: the worker may
     * start issuing them as soon as it reads BEGIN, without waiting for the
     * leader to process READY. */
    tx->last_cycle = cycle;
    ds4_tp_begin_operation(tp, tx->cfg.session_id);
    if (!ds4_tp_qwen_send_begin(tp, &begin)) {
        tp_set_err(err, errlen, "tp qwen: BEGIN_VERIFY send failed");
        return 0;
    }
    ds4_tp_qwen_ready r;
    if (!ds4_tp_qwen_recv_ready(tp, &r, err, errlen)) return 0;
    if (r.abi != DS4_TP_QWEN_MTP_ABI_V1 || r.session_id != tx->cfg.session_id ||
        r.cycle != cycle || r.n != n || r.m != m || r.max_m < m) {
        ds4_tp_mark_failed(tp);
        tp_set_err(err, errlen,
                   "tp qwen: READY tag mismatch (abi %u cycle %u n %u m %u "
                   "max_m %u)",
                   r.abi, r.cycle, r.n, r.m, r.max_m);
        return 0;
    }
    if (r.status == DS4_TP_QWEN_STATUS_OK) {
        tx->active = 1;
        tx->result_sent = 0;
        tx->req = begin;
        tx->predictor_fingerprint = predictor_fingerprint;
        tx->predictor_fingerprint_set = 1;
    }
    if (ready) *ready = r;
    return 1;
}

int ds4_tp_qwen_leader_result(ds4_tp *tp, ds4_tp_qwen_tx *tx,
                              ds4_tp_qwen_result *result,
                              char *err, size_t errlen) {
    if (!tp || !tx || !result) return 0;
    if (!tx->active) {
        tp_set_err(err, errlen, "tp qwen: result without an open transaction");
        return 0;
    }
    ds4_tp_qwen_result r;
    if (!ds4_tp_qwen_recv_result(tp, &r, err, errlen)) return 0;
    const uint32_t status = tp_qwen_validate_result(tx, &r);
    if (status != DS4_TP_QWEN_STATUS_OK) {
        ds4_tp_mark_failed(tp);
        tp_set_err(err, errlen,
                   "tp qwen: VERIFY_RESULT rejected (status %u cycle %u m %u "
                   "count %u)",
                   status, r.cycle, r.m, r.count);
        return 0;
    }
    tx->result_sent = 1;
    *result = r;
    return 1;
}

int ds4_tp_qwen_leader_commit(ds4_tp *tp, ds4_tp_qwen_tx *tx, uint32_t c,
                              uint32_t disposition, int32_t pending_token,
                              uint32_t pending_valid, ds4_tp_qwen_ack *ack,
                              char *err, size_t errlen) {
    if (!tp || !tx) return 0;
    if (!tx->active || !tx->result_sent) {
        tp_set_err(err, errlen,
                   "tp qwen: commit without an open verified transaction");
        return 0;
    }
    ds4_tp_qwen_commit commit;
    memset(&commit, 0, sizeof(commit));
    commit.session_id = tx->req.session_id;
    commit.abi = DS4_TP_QWEN_MTP_ABI_V1;
    commit.cycle = tx->req.cycle;
    commit.n = tx->req.n;
    commit.m = tx->req.m;
    commit.c = c;
    commit.disposition = disposition;
    commit.pending_token = pending_token;
    commit.pending_valid = pending_valid;
    const uint32_t local = ds4_tp_qwen_validate_commit(tx, &commit);
    if (local != DS4_TP_QWEN_STATUS_OK) {
        tp_set_err(err, errlen,
                   "tp qwen: local COMMIT rejected (status %u c=%u m=%u)",
                   local, c, tx->req.m);
        return 0;
    }
    if (!ds4_tp_qwen_send_commit(tp, &commit)) {
        tp_set_err(err, errlen, "tp qwen: COMMIT_PREFIX send failed");
        return 0;
    }
    ds4_tp_qwen_ack a;
    if (!ds4_tp_qwen_recv_ack(tp, &a, err, errlen)) return 0;
    if (a.abi != DS4_TP_QWEN_MTP_ABI_V1 ||
        a.session_id != tx->cfg.session_id || a.cycle != commit.cycle ||
        a.n != commit.n || a.c != c) {
        ds4_tp_mark_failed(tp);
        tp_set_err(err, errlen,
                   "tp qwen: COMMIT_ACK tag mismatch (abi %u cycle %u n %u "
                   "c %u)", a.abi, a.cycle, a.n, a.c);
        return 0;
    }
    if (a.status == DS4_TP_QWEN_STATUS_OK) {
        tx->cfg.committed_n = commit.n + c;
    } else {
        ds4_tp_mark_failed(tp);
    }
    tx->active = 0;
    tx->result_sent = 0;
    if (ack) *ack = a;
    return 1;
}

int ds4_tp_qwen_worker_transaction(ds4_tp *tp, ds4_tp_qwen_tx *tx,
                                   ds4_tp_qwen_verify_local_fn verify,
                                   ds4_tp_qwen_commit_local_fn commit_fn,
                                   void *ud, uint32_t *status,
                                   char *err, size_t errlen) {
    if (!tp || !tx) return 0;
    ds4_tp_qwen_begin begin;
    if (!ds4_tp_qwen_recv_begin(tp, &begin, err, errlen)) return 0;
    return ds4_tp_qwen_worker_transaction_pre(
        tp, tx, &begin, verify, commit_fn, ud, status, err, errlen);
}

int ds4_tp_qwen_worker_transaction_pre(
        ds4_tp *tp, ds4_tp_qwen_tx *tx, const ds4_tp_qwen_begin *begin,
        ds4_tp_qwen_verify_local_fn verify,
        ds4_tp_qwen_commit_local_fn commit_fn,
        void *ud, uint32_t *status, char *err, size_t errlen) {
    if (!tp || !tx || !begin) return 0;
    uint32_t st = ds4_tp_qwen_validate_begin(tx, begin);
    ds4_tp_qwen_ready ready;
    memset(&ready, 0, sizeof(ready));
    ready.session_id = begin->session_id;
    ready.abi = DS4_TP_QWEN_MTP_ABI_V1;
    ready.cycle = begin->cycle;
    ready.n = begin->n;
    ready.m = begin->m;
    ready.status = st;
    ready.max_m = tx->cfg.max_m;
    ready.policy = begin->policy;
    if (!ds4_tp_qwen_send_ready(tp, &ready)) {
        if (status) *status = st;
        return 0;
    }
    /* Monotonic attempted-work counter: a rejected BEGIN still consumes its
     * cycle, exactly like the leader's pre-send bookkeeping. */
    if (begin->cycle > tx->last_cycle) tx->last_cycle = begin->cycle;
    if (st != DS4_TP_QWEN_STATUS_OK) {
        /* Rejected before any gate; the leader aborts without a commit. */
        if (status) *status = st;
        return 1;
    }
    tx->active = 1;
    tx->result_sent = 0;
    tx->req = *begin;
    tx->predictor_fingerprint = begin->predictor_fingerprint;
    tx->predictor_fingerprint_set = 1;
    /* Mirror the leader's per-cycle operation counter before the local
     * verify runs its 48 per-layer FFN gates. */
    ds4_tp_begin_operation(tp, begin->session_id);

    ds4_tp_qwen_result result;
    memset(&result, 0, sizeof(result));
    result.session_id = begin->session_id;
    result.abi = DS4_TP_QWEN_MTP_ABI_V1;
    result.cycle = begin->cycle;
    result.n = begin->n;
    result.m = begin->m;
    char verify_err[256] = "local verify callback unavailable";
    const int verify_ok =
        verify && verify(ud, begin, result.rows, verify_err,
                         sizeof(verify_err));
    if (verify_ok) {
        result.count = begin->m;
    } else {
        result.count = 0;
        result.flags = DS4_TP_QWEN_RESULT_FLAG_ERROR;
    }
    if (!ds4_tp_qwen_send_result(tp, &result)) {
        if (status) *status = DS4_TP_QWEN_STATUS_ERR_RESULT;
        return 0;
    }
    tx->result_sent = 1;

    ds4_tp_qwen_commit commit;
    if (!ds4_tp_qwen_recv_commit(tp, &commit, err, errlen)) {
        if (status) *status = DS4_TP_QWEN_STATUS_ERR_STATE;
        return 0;
    }
    st = ds4_tp_qwen_validate_commit(tx, &commit);
    if (st == DS4_TP_QWEN_STATUS_OK && !verify_ok &&
        ((commit.disposition & DS4_TP_QWEN_DISPOSITION_ABORT) == 0u ||
         commit.c != 0u)) {
        /* An error result can only be closed by an explicit c=0 abort. */
        st = DS4_TP_QWEN_STATUS_ERR_STATE;
    }
    /* Apply the retained prefix to the local target state before the ACK so
     * the leader only publishes after both ranks are at n+c.  A NULL
     * callback keeps the transport-only test behaviour. */
    char commit_err[256] = "";
    if (st == DS4_TP_QWEN_STATUS_OK && commit_fn) {
        if (!commit_fn(ud, &commit, commit_err, sizeof(commit_err))) {
            st = DS4_TP_QWEN_STATUS_ERR_STATE;
            if (errlen)
                snprintf(err, errlen, "tp qwen: local commit failed: %s",
                         commit_err[0] ? commit_err : "callback error");
        }
    }
    ds4_tp_qwen_ack ack;
    memset(&ack, 0, sizeof(ack));
    ack.session_id = commit.session_id;
    ack.abi = DS4_TP_QWEN_MTP_ABI_V1;
    ack.cycle = commit.cycle;
    ack.n = commit.n;
    ack.c = commit.c;
    ack.status = st;
    if (!ds4_tp_qwen_send_ack(tp, &ack)) {
        if (status) *status = st;
        return 0;
    }
    if (st == DS4_TP_QWEN_STATUS_OK) {
        tx->cfg.committed_n = commit.n + commit.c;
    } else {
        ds4_tp_mark_failed(tp);
    }
    tx->active = 0;
    tx->result_sent = 0;
    if (status) *status = st;
    return 1;
}

int ds4_tp_hash_check(ds4_tp *tp, uint64_t seq, uint64_t hash, char *err, size_t errlen) {
    struct { uint64_t seq; uint64_t hash; } mine = { seq, hash }, theirs;
    if (!tp_send_frame(tp->control_fd, DS4_TP_FRAME_HASH, &mine, sizeof(mine))) {
        tp_set_err(err, errlen, "tp: hash send failed");
        return 0;
    }
    uint32_t type = 0, bytes = 0;
    if (!tp_read_frame_header(tp->control_fd, &type, &bytes) ||
        type != DS4_TP_FRAME_HASH || bytes != sizeof(theirs) ||
        !tp_read_full(tp->control_fd, &theirs, sizeof(theirs))) {
        tp_set_err(err, errlen, "tp: hash recv failed");
        return 0;
    }
    if (theirs.seq != seq || theirs.hash != hash) {
        tp_set_err(err, errlen,
                   "tp: LOCKSTEP DIVERGENCE at seq %llu: local %016llx peer %016llx",
                   (unsigned long long)seq,
                   (unsigned long long)hash, (unsigned long long)theirs.hash);
        return -1;
    }
    return 1;
}

/* ------------------------------------------------------------------------
 * Worker main loop.
 * --------------------------------------------------------------------- */

typedef struct {
    uint64_t id;
    ds4_session *session;
    /* Phase 7b: per-session Qwen EP transaction transport state.  `ready`
     * flips on the first BEGIN_VERIFY; the frontier anchor is taken then. */
    ds4_tp_qwen_tx qwen_tx;
    bool qwen_tx_ready;
} ds4_tp_worker_session;

typedef struct {
    ds4_tp_worker_session *v;
    uint32_t len;
    uint32_t cap;
} ds4_tp_worker_sessions;

static int tp_worker_session_index(const ds4_tp_worker_sessions *sessions,
                                   uint64_t id) {
    if (!sessions || id == 0) return -1;
    for (uint32_t i = 0; i < sessions->len; i++) {
        if (sessions->v[i].id == id) return (int)i;
    }
    return -1;
}

static ds4_session *tp_worker_session_find(
        const ds4_tp_worker_sessions *sessions, uint64_t id) {
    const int index = tp_worker_session_index(sessions, id);
    return index >= 0 ? sessions->v[index].session : NULL;
}

static int tp_worker_session_add(ds4_tp_worker_sessions *sessions,
                                 uint64_t id, ds4_session *session) {
    if (!sessions || !session || id == 0 ||
        tp_worker_session_index(sessions, id) >= 0) return 0;
    if (sessions->len == sessions->cap) {
        uint32_t cap = sessions->cap ? sessions->cap * 2u : 8u;
        ds4_tp_worker_session *v =
            realloc(sessions->v, (size_t)cap * sizeof(*v));
        if (!v) return 0;
        sessions->v = v;
        sessions->cap = cap;
    }
    sessions->v[sessions->len++] = (ds4_tp_worker_session){ id, session };
    return 1;
}

static void tp_worker_session_remove(ds4_tp_worker_sessions *sessions,
                                     uint32_t index) {
    if (!sessions || index >= sessions->len) return;
    ds4_session_free(sessions->v[index].session);
    if (index + 1u < sessions->len) {
        memmove(&sessions->v[index], &sessions->v[index + 1u],
                (size_t)(sessions->len - index - 1u) * sizeof(sessions->v[0]));
    }
    sessions->len--;
}

static int tp_worker_qwen_verify_cb(void *ud,
                                    const ds4_tp_qwen_begin *begin,
                                    ds4_tp_qwen_row *rows, char *err,
                                    size_t errlen) {
    return ds4_session_qwen_mtp_worker_verify((ds4_session *)ud, begin, rows,
                                              err, errlen);
}

static int tp_worker_qwen_commit_cb(void *ud,
                                    const ds4_tp_qwen_commit *commit,
                                    char *err, size_t errlen) {
    return ds4_session_qwen_mtp_worker_commit((ds4_session *)ud, commit, err,
                                              errlen);
}

static int tp_worker_send_logits(ds4_tp *tp, ds4_session *session,
                                 float *logits, int vocab) {
    (void)tp;
    /* Family dispatch lives in ds4.c (the session/engine structs are opaque
     * here): DS4 copies + sends the half; Qwen v2 sends the 8-byte argmax
     * candidate, with sampling logits fetched lazily on request. */
    return ds4_session_tp_worker_send_logits(session, logits, vocab);
}

int ds4_tp_worker_run(ds4_engine *engine, const ds4_tp_options *opt) {
    char err[256] = "";
    ds4_tp_identity id = {
        .gguf_bytes = ds4_engine_model_bytes(engine),
        .model_id = (uint32_t)ds4_engine_model_id(engine),
        .n_layer = (uint32_t)ds4_engine_layer_count(engine),
        .n_embd = (uint32_t)ds4_engine_embd_dim(engine),
        .n_vocab = (uint32_t)ds4_engine_vocab_size(engine),
        .quant_bits = (uint32_t)ds4_engine_routed_quant_bits(engine),
        .ctx_size = (uint32_t)opt->ctx_size, /* 0 = adopt the leader's */
        .expert_percent = (uint32_t)opt->expert_percent,
        .backend = (uint32_t)ds4_engine_backend(engine) + 1u,
        .model_family = ds4_engine_is_qwen4exp(engine)
            ? DS4_TP_MODEL_FAMILY_QWEN4_EXP
            : (ds4_engine_is_glm_dsa(engine)
                ? DS4_TP_MODEL_FAMILY_GLM
                : DS4_TP_MODEL_FAMILY_DEEPSEEK),
        .partition_abi = ds4_engine_is_qwen4exp(engine)
            ? DS4_TP_PARTITION_ABI_QWEN_CONTIGUOUS_V1 : 0u,
        .model_identity_hash = ds4_engine_model_identity_hash(engine),
        .world_size = 2u,
        .max_verify_rows = DS4_TP_BATCH_MAX_ROWS,
        .tp_contract = ds4_engine_is_qwen4exp(engine)
            ? DS4_TP_CONTRACT_QWEN_TP_EP_V1 : 0u,
        .vocab_split = ds4_engine_is_qwen4exp(engine)
            ? (ds4_tp_qwen_vocab_split_requested() ? 1u : 0u)
            : 1u,
        /* A13: mesmo cap do líder (o hello aborta se divergir). */
        .continuation_cap = ds4_prefill_continuation_cap_get(),
        /* A03: prefix commit tipado do verify DSpark (DeepSeek). */
        .dspark_caps =
            (ds4_engine_is_qwen4exp(engine) ||
             ds4_engine_is_glm_dsa(engine))
                ? 0u : DS4_TP_DSPARK_CAP_PREFIX_COMMIT,
    };
    ds4_tp_identity_qwen_verify_defaults(&id);
    ds4_engine_tp_gate_schedule(engine,
                                &id.gate_slot_start,
                                &id.gate_slot_step,
                                &id.gates_per_token);

    ds4_tp *tp = NULL;
    if (!ds4_tp_create(&tp, opt, &id, err, sizeof(err))) {
        ds4_log(stderr, DS4_LOG_ERROR, "tp worker: %s", err);
        return 1;
    }
    if (!ds4_engine_tp_bind(engine, tp, err, sizeof(err))) {
        ds4_log(stderr, DS4_LOG_ERROR, "tp worker: %s", err);
        ds4_tp_free(tp);
        return 1;
    }
    ds4_tp_worker_sessions sessions = {0};
    const int vocab = ds4_engine_vocab_size(engine);
    float *logits = ds4_engine_tp_vocab_split(engine) ?
        malloc((size_t)vocab * sizeof(*logits)) : NULL;
    if (ds4_engine_tp_vocab_split(engine) && !logits) {
        ds4_log(stderr, DS4_LOG_ERROR, "tp worker: logits buffer allocation failed");
        ds4_tp_free(tp);
        return 1;
    }
    ds4_log(stderr, DS4_LOG_OK, "tp worker ready for mirrored sessions");

    int rc = 0;
    ds4_tokens prompt = {0};
    while (1) {
        ds4_tp_command command;
        if (!ds4_tp_recv_command(tp, &command, err, sizeof(err))) {
            ds4_log(stderr, DS4_LOG_ERROR, "tp worker: %s", err);
            rc = 1;
            break;
        }
        if (command.type == DS4_TP_FRAME_STOP) {
            ds4_log(stderr, DS4_LOG_DEFAULT, "tp worker: leader finished");
            ds4_tp_command_free(&command);
            break;
        }

        if (command.type == DS4_TP_FRAME_QWEN_VERIFY_BEGIN) {
            const int qidx =
                tp_worker_session_index(&sessions, command.session_id);
            if (qidx < 0) {
                ds4_log(stderr, DS4_LOG_ERROR,
                        "tp worker: Qwen verify for unknown session %llu",
                        (unsigned long long)command.session_id);
                ds4_tp_command_free(&command);
                rc = 1;
                break;
            }
            ds4_tp_worker_session *ws = &sessions.v[qidx];
            if (!ws->qwen_tx_ready) {
                ds4_tp_qwen_tx_cfg cfg;
                memset(&cfg, 0, sizeof(cfg));
                cfg.session_id = command.session_id;
                cfg.max_m = DS4_TP_QWEN_VERIFY_MAX_ROWS;
                cfg.n_vocab = (uint32_t)vocab;
                cfg.supported_modes = 1u;
                cfg.supported_policies = DS4_TP_QWEN_POLICY_MASK(
                    DS4_TP_QWEN_POLICY_EXACT_M1);
                cfg.vocab_split =
                    ds4_engine_tp_vocab_split(engine) ? 1u : 0u;
                cfg.committed_n = 0;
                ds4_tp_qwen_tx_init(&ws->qwen_tx, &cfg);
                ws->qwen_tx_ready = true;
            }
            if (ws->qwen_tx.last_cycle == 0u) {
                /* First transaction for this session: anchor the transport
                 * frontier at the local committed position.  Later cycles
                 * keep the monotonic counter advanced by commits. */
                ws->qwen_tx.cfg.committed_n =
                    ds4_session_qwen_mtp_worker_frontier(ws->session);
            }
            uint32_t st = DS4_TP_QWEN_STATUS_OK;
            if (!ds4_tp_qwen_worker_transaction_pre(
                    tp, &ws->qwen_tx, &command.qwen_begin,
                    tp_worker_qwen_verify_cb, tp_worker_qwen_commit_cb,
                    ws->session, &st, err, sizeof(err))) {
                ds4_log(stderr, DS4_LOG_ERROR, "tp worker qwen verify: %s",
                        err[0] ? err : "transaction failed");
                rc = 1;
            } else if (st != DS4_TP_QWEN_STATUS_OK) {
                ds4_log(stderr, DS4_LOG_ERROR,
                        "tp worker qwen verify rejected: status %u", st);
            }
            ds4_tp_command_free(&command);
            if (rc != 0) break;
            continue;
        }

        if (command.type == DS4_TP_FRAME_SESSION_CREATE) {
            ds4_session *session = NULL;
            int status = 1;
            if (command.session_id != 0 && command.value > 0 &&
                tp_worker_session_index(&sessions, command.session_id) < 0 &&
                ds4_session_create(&session, engine, command.value) == 0 &&
                tp_worker_session_add(&sessions, command.session_id, session)) {
                /* Pay the first-submit cost before acknowledging creation so
                 * it cannot land in the leader's first timed prefill. */
                ds4_session_gpu_warmup(session);
                ds4_tp_activate_session(tp, command.session_id);
                status = 0;
            } else if (session) {
                ds4_session_free(session);
            }
            if (!ds4_tp_send_command_ack(tp, command.session_id, status)) {
                rc = 1;
            }
            ds4_tp_command_free(&command);
            if (rc != 0) break;
            continue;
        }

        if (command.type == DS4_TP_FRAME_SESSION_DESTROY) {
            const int index = tp_worker_session_index(&sessions,
                                                      command.session_id);
            const int status = index >= 0 ? 0 : 1;
            if (index >= 0) {
                ds4_tp_deactivate_session(tp, command.session_id);
                tp_worker_session_remove(&sessions, (uint32_t)index);
            }
            if (!ds4_tp_send_command_ack(tp, command.session_id, status)) rc = 1;
            ds4_tp_command_free(&command);
            if (rc != 0) break;
            continue;
        }

        ds4_session *session =
            tp_worker_session_find(&sessions, command.session_id);
        if (command.type != DS4_TP_FRAME_EVAL_BATCH &&
            command.type != DS4_TP_FRAME_MIXED_BATCH && !session) {
            ds4_log(stderr, DS4_LOG_ERROR,
                    "tp worker: unknown session %llu for frame %d",
                    (unsigned long long)command.session_id,
                    (int)command.type);
            ds4_tp_command_free(&command);
            rc = 1;
            break;
        }

        if (command.type == DS4_TP_FRAME_LOGITS_REQUEST) {
            /* Qwen vocab split: the coordinator needs the worker's half of
             * the current token logits for sampling.  The device buffer
             * still holds them (both ranks are between evals), so this is
             * one readback plus one half frame. */
            if (!ds4_session_qwen_tp_send_logits_half(session)) {
                ds4_log(stderr, DS4_LOG_ERROR,
                        "tp worker: logits request failed");
                rc = 1;
            }
            ds4_tp_command_free(&command);
            if (rc != 0) break;
            continue;
        }

        if (command.type == DS4_TP_FRAME_SYNC) {
            ds4_tp_begin_operation(tp, command.session_id);
            prompt.len = 0;
            for (uint32_t i = 0; i < command.n_tokens; i++) {
                ds4_tokens_push(&prompt, command.tokens[i]);
            }
            int sync_rc = ds4_session_sync(session, &prompt, err, sizeof(err));
            if (!ds4_tp_send_command_ack(tp, command.session_id, sync_rc)) {
                rc = 1;
            } else if (sync_rc != 0) {
                ds4_log(stderr, DS4_LOG_ERROR, "tp worker sync: %s", err);
                rc = 1;
            } else if (ds4_engine_tp_vocab_split(engine) &&
                       !tp_worker_send_logits(tp, session, logits, vocab)) {
                rc = 1;
            }
        } else if (command.type == DS4_TP_FRAME_EVAL) {
            ds4_tp_begin_operation(tp, command.session_id);
            if (ds4_session_eval(session, command.value, err, sizeof(err)) != 0) {
                ds4_log(stderr, DS4_LOG_ERROR, "tp worker eval: %s", err);
                rc = 1;
            }
        } else if (command.type == DS4_TP_FRAME_VERIFY) {
            ds4_tp_begin_operation(tp, command.session_id);
            int spec_rc = ds4_session_tp_spec_cycle(session, command.tokens,
                                                    (int)command.n_tokens,
                                                    (uint32_t)command.value,
                                                    err, sizeof(err));
            if (spec_rc != 0) {
                ds4_log(stderr, DS4_LOG_ERROR, "tp worker verify: %s", err);
                rc = 1;
            }
        } else if (command.type == DS4_TP_FRAME_REWIND) {
            ds4_tp_advance_epoch(tp, command.session_id);
            ds4_session_rewind(session, command.value);
        } else if (command.type == DS4_TP_FRAME_INVALIDATE) {
            ds4_tp_advance_epoch(tp, command.session_id);
            ds4_session_invalidate(session);
        } else if (command.type == DS4_TP_FRAME_EVAL_BATCH ||
                   command.type == DS4_TP_FRAME_MIXED_BATCH) {
            if (tp->active_session_id != 0)
                ds4_tp_begin_operation(tp, tp->active_session_id);
            ds4_decode_item *items =
                calloc(command.n_items, sizeof(*items));
            bool mapped = items != NULL;
            for (uint32_t i = 0; mapped && i < command.n_items; i++) {
                items[i].session = tp_worker_session_find(
                    &sessions, command.items[i].session_id);
                items[i].token = command.items[i].token;
                mapped = items[i].session != NULL;
            }
            ds4_session *prefill = NULL;
            if (mapped && command.type == DS4_TP_FRAME_MIXED_BATCH) {
                prefill = tp_worker_session_find(&sessions,
                                                 command.session_id);
                mapped = prefill != NULL;
                prompt.len = 0;
                for (uint32_t i = 0; mapped && i < command.n_tokens; i++) {
                    ds4_tokens_push(&prompt, command.tokens[i]);
                }
            }
            int batch_rc = 1;
            if (mapped && command.type == DS4_TP_FRAME_EVAL_BATCH) {
                batch_rc = ds4_sessions_eval_batch(
                    items, (int)command.n_items, err, sizeof(err));
            } else if (mapped) {
                batch_rc = ds4_sessions_eval_batch_with_prefill(
                    items, (int)command.n_items, prefill, &prompt,
                    err, sizeof(err));
            }
            if (!ds4_tp_send_command_ack(tp, command.session_id, batch_rc)) {
                rc = 1;
            } else if (batch_rc != 0) {
                ds4_log(stderr, DS4_LOG_ERROR,
                        "tp worker batch: %s", err[0] ? err : "failed");
                rc = 1;
            } else if (ds4_engine_tp_vocab_split(engine)) {
                if (prefill &&
                    !tp_worker_send_logits(tp, prefill, logits, vocab)) {
                    rc = 1;
                }
                for (uint32_t i = 0; rc == 0 && i < command.n_items; i++) {
                    if (!tp_worker_send_logits(tp, items[i].session,
                                               logits, vocab)) rc = 1;
                }
            }
            free(items);
        } else {
            ds4_log(stderr, DS4_LOG_ERROR, "tp worker: unexpected frame %d",
                    (int)command.type);
            rc = 1;
        }
        ds4_tp_command_free(&command);
        if (rc != 0) break;
    }
    ds4_tokens_free(&prompt);
    while (sessions.len != 0) {
        tp_worker_session_remove(&sessions, sessions.len - 1u);
    }
    free(sessions.v);
    free(logits);
    ds4_tp_free(tp);
    return rc;
}
