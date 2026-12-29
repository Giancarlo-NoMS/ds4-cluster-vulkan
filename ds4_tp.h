#ifndef DS4_TP_H
#define DS4_TP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "ds4.h"

/* Tensor-parallel transport and lockstep protocol.
 *
 * Two ranks run the same logical model, each with one contiguous half of the
 * routed experts resident. Rank 0 (leader) is a normal frontend session that
 * mirrors every ds4_session_sync()/ds4_session_eval() call to rank 1 (worker)
 * over a TCP control socket, so both engines execute the identical graph
 * sequence.
 * Inside each decoded token, partial block outputs are exchanged through a
 * registered memory slab: two-sided RDMA SEND/RECV when RDMA over
 * Thunderbolt is available, or a full-duplex TCP exchange as fallback.
 *
 * Layering: ds4.c calls the session-mirroring and slab entry points;
 * ds4_metal.m only ever sees ds4_tp_gate_exchange() through a callback
 * registered with the GPU gate machinery.  Nothing here touches tensors.
 */

typedef struct ds4_tp ds4_tp;

/* Version of the fixed control hello carried by the TCP/RDMA peer handshake.
 * Increment when the fixed wire layout or its negotiated meaning changes. */
#define DS4_TP_PROTOCOL_VERSION 14u

enum {
    DS4_TP_GATE_ATTN = 0,
    DS4_TP_GATE_FFN = 1,
    DS4_TP_GATES_PER_LAYER = 2,
    /* Max rows in a verify-block batch gate (speculative blocks are <=5). */
    DS4_TP_BATCH_MAX_ROWS = 8,
};

/* Contract identifiers carried by the v10 hello.  Zero remains the neutral
 * value used by transport-only framing tests; real engine identities fill
 * these fields so a Qwen sharded map can never pair with a legacy TP graph. */
enum {
    DS4_TP_MODEL_FAMILY_DEEPSEEK = 0,
    DS4_TP_MODEL_FAMILY_GLM = 1,
    DS4_TP_MODEL_FAMILY_QWEN4_EXP = 2,
    DS4_TP_PARTITION_ABI_QWEN_CONTIGUOUS_V1 = 1,
    DS4_TP_CONTRACT_QWEN_TP_EP_V1 = UINT32_C(0x51575031), /* "QWP1" */
};

/* Engine identity exchanged in the hello so a mismatched pair aborts before
 * any inference runs. */
typedef struct {
    uint64_t gguf_bytes;
    uint32_t model_id;
    uint32_t n_layer;
    uint32_t n_embd;
    uint32_t n_vocab;
    uint32_t quant_bits;
    uint32_t ctx_size;
    /* Decode gate schedule, used to place RDMA recvs into the right slab
     * slot: slot(seq) = start + ((seq-1) % per_token) * step.
     * per_token 0 falls back to the identity mapping over all slots
     * (DS4: every layer fires ATTN then FFN). GLM fires one FFN gate per
     * sparse layer only, so its schedule skips the dense prefix and the
     * ATTN slots. Exchanged in the hello; both sides must agree. */
    uint32_t gate_slot_start;
    uint32_t gate_slot_step;
    uint32_t gates_per_token;
    /* Leader-owned expert-id percent for the unbalanced TP-EP split
     * (Phase 6.2). 0 = 50/50 default. Exchanged in the hello; both sides
     * must agree or the pair aborts (like gguf_bytes). */
    uint32_t expert_percent;
    /* Wire-encoded backend identity: enum value + 1.  0 is reserved for
     * transport-only test peers; real engine ranks exchange the concrete API
     * so even Metal/CUDA/Vulkan pairs fail before entering the gate protocol. */
    uint32_t backend;
    /* v10 contract identity.  The structural model hash covers the GGUF
     * header/tensor directory (including multipart ordering); the explicit
     * fields make the failure diagnostic and protect the Qwen TP-EP ABI from
     * being accepted by a peer that happens to share dimensions. */
    uint32_t model_family;
    uint32_t partition_abi;
    uint64_t model_identity_hash;
    uint32_t world_size;
    uint32_t max_verify_rows;
    uint32_t tp_contract;
    uint32_t vocab_split;
    /* A13: continuation chunk cap in effect on this rank (0 = off).
     * Exchanged in the hello so a one-sided
     * DS4_PREFILL_CONTINUATION_CHUNK aborts before the prefill instead of
     * desyncing the chunk/gate sequence. */
    uint32_t continuation_cap;
    /* Qwen MTP EP transaction transport ABI (plan_mtp.md §7.2).  These are
     * validated at hello before any GPU work: the worker advertises its
     * target-verify support without loading the MTP predictor, and the
     * leader carries its predictor fingerprint as per-session metadata.
     * Zero on non-Qwen families and on pre-phase-7a binaries; the Qwen
     * contract check requires the exact ABI so an old peer is rejected. */
    uint32_t qwen_mtp_abi;
    uint32_t qwen_verify_caps;
    uint32_t qwen_verify_policies;
    uint32_t qwen_max_m;
    /* AUDIT-2026-09-29 A03: DSpark (DeepSeek) VERIFY_COMMIT extensions.
     * The first int32 of the commit frame is the mode (0 rollback+replay,
     * 1 full, 2 prefix).  A rank without the bit must never receive mode 2.
     * Zero on non-DeepSeek families. */
    uint32_t dspark_caps;
} ds4_tp_identity;

/* Qwen MTP EP transaction transport (plan_mtp.md §7.2).  The predictor is
 * leader-local; the worker never loads the MTP GGUF.  The frames below are
 * a Qwen-specific, separately versioned family: they never enter the legacy
 * DSpark VERIFY/VERIFY_STEP/VERIFY_COMMIT state machine. */
#define DS4_TP_QWEN_MTP_ABI_V1 1u
#define DS4_TP_QWEN_VERIFY_MAX_ROWS 5u

/* Frozen execution options advertised in the hello; both ranks must agree
 * before the first BEGIN_VERIFY. */
enum {
    DS4_TP_QWEN_CAP_TARGET_VERIFY = 1u << 0, /* M-row target VERIFY executor */
    DS4_TP_QWEN_CAP_PREFIX_BANKS  = 1u << 1, /* per-row B_c state banks */
    DS4_TP_QWEN_CAP_KV_APPEND     = 1u << 2, /* absolute-row cache prefix rule */
    DS4_TP_QWEN_CAP_BF16_CACHE    = 1u << 3, /* frozen BF16 QSA cache */
    DS4_TP_QWEN_CAP_SHARED_SPLIT  = 1u << 4, /* one FFN exchange per layer */
    DS4_TP_QWEN_CAP_VOCAB_SPLIT   = 1u << 5, /* one output half per rank */
    DS4_TP_QWEN_CAP_FAST_RING     = 1u << 6, /* negotiated fast RDMA ring */
};

/* Verify execution policy IDs (BEGIN_VERIFY.policy).  Bit i of
 * qwen_verify_policies means the rank can serve policy i. */
enum {
    DS4_TP_QWEN_POLICY_EXACT_M1 = 0u,    /* phase 6a exact per-row tier */
    DS4_TP_QWEN_POLICY_BAND_HC_PLE = 1u, /* phase 6b qualified band tier */
};
#define DS4_TP_QWEN_POLICY_MASK(policy) (UINT32_C(1) << (policy))

/* READY/ACK status codes.  OK is the only success. */
enum {
    DS4_TP_QWEN_STATUS_OK = 0,
    DS4_TP_QWEN_STATUS_ERR_ABI = 1,
    DS4_TP_QWEN_STATUS_ERR_STATE = 2,
    DS4_TP_QWEN_STATUS_ERR_N = 3,
    DS4_TP_QWEN_STATUS_ERR_M = 4,
    DS4_TP_QWEN_STATUS_ERR_MODE = 5,
    DS4_TP_QWEN_STATUS_ERR_POLICY = 6,
    DS4_TP_QWEN_STATUS_ERR_TOKEN = 7,
    DS4_TP_QWEN_STATUS_ERR_C = 8,
    DS4_TP_QWEN_STATUS_ERR_DISPOSITION = 9,
    DS4_TP_QWEN_STATUS_ERR_BUSY = 10,
    DS4_TP_QWEN_STATUS_ERR_RESULT = 11,
};

/* COMMIT_PREFIX disposition bits. */
enum {
    DS4_TP_QWEN_DISPOSITION_STOP = 1u << 0,    /* frontend stop inside the block */
    DS4_TP_QWEN_DISPOSITION_PENDING = 1u << 1, /* pending correction/bonus valid */
    DS4_TP_QWEN_DISPOSITION_ABORT = 1u << 2,   /* explicit c=0 abort */
};
#define DS4_TP_QWEN_DISPOSITION_MASK \
    (DS4_TP_QWEN_DISPOSITION_STOP | DS4_TP_QWEN_DISPOSITION_PENDING | \
     DS4_TP_QWEN_DISPOSITION_ABORT)

/* VERIFY_RESULT flags.  ERROR is set with count=0 when the worker cannot
 * produce row results (mid-gate failure); the leader must answer with an
 * ABORT commit so both ranks close the same transaction. */
#define DS4_TP_QWEN_RESULT_FLAG_ERROR (UINT32_C(1) << 0)

/* BEGIN_VERIFY: session id, monotonic cycle id, committed position n,
 * actual M and the full candidate list v=[b,d1..dK].  Bounded by the fixed
 * ABI-v1 row count; the frame decoder rejects any size mismatch. */
typedef struct {
    uint64_t session_id;
    uint32_t abi;
    uint32_t cycle;     /* starts at 1, strictly increasing per session */
    uint32_t n;         /* committed target position of the transaction */
    uint32_t m;         /* actual verify rows, 2..5 */
    uint32_t mode;      /* 0 = greedy; ABI v1 has no stochastic mode */
    uint32_t policy;    /* DS4_TP_QWEN_POLICY_* execution tier */
    uint32_t flags;     /* reserved, must be 0 in ABI v1 */
    uint32_t reserved;
    uint64_t predictor_fingerprint; /* leader predictor session metadata */
    int32_t tokens[DS4_TP_QWEN_VERIFY_MAX_ROWS];
} ds4_tp_qwen_begin;

typedef struct {
    uint64_t session_id;
    uint32_t abi;
    uint32_t cycle;
    uint32_t n;
    uint32_t m;
    uint32_t status;   /* DS4_TP_QWEN_STATUS_* */
    uint32_t max_m;    /* worker supported maximum rows */
    uint32_t policy;   /* echoed accepted policy */
    uint32_t reserved;
} ds4_tp_qwen_ready;

typedef struct {
    int32_t argmax;    /* global token id; local half when vocab split */
    float value;
} ds4_tp_qwen_row;

typedef struct {
    uint64_t session_id;
    uint32_t abi;
    uint32_t cycle;
    uint32_t n;
    uint32_t m;
    uint32_t count;    /* == m, or 0 for an error result */
    uint32_t flags;    /* DS4_TP_QWEN_RESULT_FLAG_ERROR */
    uint64_t checksum; /* diagnostic digest; 0 = disabled */
    ds4_tp_qwen_row rows[DS4_TP_QWEN_VERIFY_MAX_ROWS];
} ds4_tp_qwen_result;

typedef struct {
    uint64_t session_id;
    uint32_t abi;
    uint32_t cycle;
    uint32_t n;
    uint32_t m;
    uint32_t c;           /* retained prefix length, 0..m */
    uint32_t disposition; /* DS4_TP_QWEN_DISPOSITION_* */
    int32_t pending_token;
    uint32_t pending_valid;
    uint32_t reserved;
} ds4_tp_qwen_commit;

typedef struct {
    uint64_t session_id;
    uint32_t abi;
    uint32_t cycle;
    uint32_t n;
    uint32_t c;
    uint32_t status;   /* DS4_TP_QWEN_STATUS_* */
    uint32_t reserved;
} ds4_tp_qwen_ack;

/* Per-session transport state.  committed_n advances only through a
 * validated COMMIT_PREFIX and never rewinds; last_cycle counts attempted
 * BEGINs so a rejected cycle can never be reused. */
typedef struct {
    uint64_t session_id;
    uint32_t max_m;
    uint32_t n_vocab;             /* 0 disables token range validation */
    uint32_t supported_modes;     /* bit 0 = greedy */
    uint32_t supported_policies;  /* DS4_TP_QWEN_POLICY_MASK(...) bits */
    uint32_t vocab_split;
    uint32_t committed_n;
} ds4_tp_qwen_tx_cfg;

typedef struct {
    ds4_tp_qwen_tx_cfg cfg;
    uint32_t last_cycle;   /* highest cycle attempted/seen, 0 = none */
    uint32_t active;       /* BEGIN accepted, transaction open */
    uint32_t result_sent;  /* VERIFY_RESULT sent for the active cycle */
    ds4_tp_qwen_begin req;
    uint64_t predictor_fingerprint;
    uint32_t predictor_fingerprint_set;
} ds4_tp_qwen_tx;

bool ds4_tp_enabled(const ds4_tp_options *opt);

typedef enum {
    DS4_TP_CLI_ERROR = -1,
    DS4_TP_CLI_NOT_MATCHED = 0,
    DS4_TP_CLI_MATCHED = 1,
} ds4_tp_cli_parse_result;

/* CLI parsing, same contract as ds4_dist_parse_cli_arg(): returns 1 when the
 * argument was consumed, 0 when not matched, -1 on error (err filled). */
int ds4_tp_parse_cli_arg(
        const char *arg,
        int *index,
        int argc,
        char **argv,
        ds4_tp_options *opt,
        char *err,
        size_t errlen);
int ds4_tp_adopt_distributed_options(
        ds4_tp_options *tp,
        ds4_distributed_options *dist,
        char *err,
        size_t errlen);
void ds4_tp_usage(FILE *fp);

/* Validates option combinations that TP cannot run with (SSD streaming,
 * distributed mode, CPU backend).  Model-specific gates (including the
 * Qwen MTP holdback until its transactional verifier is implemented) are
 * checked after the model family is known. */
int ds4_tp_validate_engine_options(
        const ds4_engine_options *opt,
        char *err,
        size_t errlen);

/* Connection bring-up.  The leader listens and accepts one worker; the
 * worker dials with retry.  Both then exchange and validate identities.
 * Blocking; call after the engine is loaded (identity needs the shape). */
int ds4_tp_create(
        ds4_tp **out,
        const ds4_tp_options *opt,
        const ds4_tp_identity *id,
        char *err,
        size_t errlen);
void ds4_tp_free(ds4_tp *tp);

int ds4_tp_rank(const ds4_tp *tp);
/* Lifecycle key used by every data-plane gate.  The leader calls activate
 * after SESSION_CREATE is acknowledged; the worker does the same before its
 * acknowledgement.  Rewind/invalidate advance the epoch on both ranks, and
 * each mirrored eval/sync advances the operation id. */
void ds4_tp_activate_session(ds4_tp *tp, uint64_t session_id);
void ds4_tp_deactivate_session(ds4_tp *tp, uint64_t session_id);
void ds4_tp_advance_epoch(ds4_tp *tp, uint64_t session_id);
void ds4_tp_begin_operation(ds4_tp *tp, uint64_t session_id);
void ds4_tp_set_gate_metadata(ds4_tp *tp, uint64_t route_digest,
                              uint64_t proposal_id);
/* Leader-owned expert-id percent (Phase 6.2 unbalanced split; 0 = 50/50). */
int ds4_tp_expert_percent(const ds4_tp *tp);
/* Etapa 3: bytes of one row gate vector (0 if tp is NULL). */
uint64_t ds4_tp_vec_bytes(const ds4_tp *tp);
bool ds4_tp_is_rdma(const ds4_tp *tp);
uint32_t ds4_tp_peer_ctx(const ds4_tp *tp);
bool ds4_tp_failed(const ds4_tp *tp);
void ds4_tp_mark_failed(ds4_tp *tp);

/* Gate slab.  The engine allocates one shared GPU-visible block and hands
 * its base VA here; ds4_tp registers it with the NIC (RDMA) and exchanges
 * remote keys.  Layout, all offsets from base, S = n_layer * 2 slots:
 *
 *   out vectors   S * vec_bytes   written by local GPU kernels
 *   in  vectors   S * vec_bytes   RDMA/TCP-written with the peer partials
 *   in  seq flags S * 8           written strictly after each in vector
 *   token slot    16              {seq u64, token i32, pad} leader->worker
 *   (gpu flags, then batch out/in: n_layer * BATCH_MAX_ROWS * vec_bytes
 *    each, row partials for the speculative verify-block gates)
 *
 * vec_bytes = n_embd * 4 (f32 partials, never quantized on the wire). */
uint64_t ds4_tp_slab_bytes(uint32_t n_layer, uint32_t n_embd);
uint64_t ds4_tp_slab_out_offset(const ds4_tp *tp, uint32_t layer, uint32_t gate);
uint64_t ds4_tp_slab_in_offset(const ds4_tp *tp, uint32_t layer, uint32_t gate);
uint64_t ds4_tp_slab_batch_out_offset(const ds4_tp *tp, uint32_t layer);
uint64_t ds4_tp_slab_batch_in_offset(const ds4_tp *tp, uint32_t layer);
uint64_t ds4_tp_slab_gpu_flags_offset(const ds4_tp *tp);
int ds4_tp_attach_slab(ds4_tp *tp, void *base, char *err, size_t errlen);

/* Exchange one gate: send out[layer][gate] to the peer's in[layer][gate]
 * and wait until the peer's partial for `seq` has fully landed locally.
 * Called from the GPU gate service thread.  Returns 0 on failure. */
int ds4_tp_gate_exchange(ds4_tp *tp, uint32_t layer, uint32_t gate, uint64_t seq);

/* Verify-block batch gate: exchange `rows` row partials for one layer in one
 * bulk RDMA transfer, with a symmetric TCP transfer as fallback. Called from
 * the GPU gate service thread. */
int ds4_tp_batch_gate_exchange(ds4_tp *tp, uint32_t layer, uint32_t rows,
                               uint64_t seq);

/* Prefill batch gate: arbitrary-size symmetric payload exchange over bulk
 * RDMA, with interleaved 2MB TCP rounds as fallback (see ds4_tp.c). */
int ds4_tp_big_gate_exchange(ds4_tp *tp, uint32_t layer, uint64_t seq,
                             const void *out, void *in, uint64_t bytes);

/* AUDIT-2026-09-13 A6/Etapa 2: Qwen attention-output gate role tag.  The
 * engine packs the role bit + layer + prefill position into the gate
 * metadata proposal id, so the transport header guard validates the gate
 * role (ATTN vs FFN) in addition to layer/seq, and
 * ds4_tp_attn_trace_record() can identify the gate when
 * DS4_QWEN_TP_ATTN_TRACE is armed. */
#define DS4_TP_ATTN_TRACE_TAG UINT64_C(0x8000000000000000)
static inline uint64_t ds4_tp_attn_trace_tag(uint32_t layer,
                                             uint32_t position) {
    return DS4_TP_ATTN_TRACE_TAG |
           ((uint64_t)(layer & 0xffffu) << 32) | (uint64_t)position;
}
static inline int ds4_tp_attn_trace_tagged(uint64_t tag) {
    return (tag & DS4_TP_ATTN_TRACE_TAG) != 0;
}

/* Non-perturbing trace hook for the ATTN gate: records the local partial
 * (already produced when the service thread reaches the exchange) and the
 * peer payload received, keyed by seq/layer/position/rank.  Inert unless
 * DS4_QWEN_TP_ATTN_TRACE names a file (or "-" for stderr); records live in
 * memory and are dumped once at exit. */
void ds4_tp_attn_trace_record(const ds4_tp *tp, uint64_t tag,
                              uint32_t layer, uint64_t seq,
                              const void *out, const void *in,
                              uint64_t bytes, int ok);

/* Lockstep mirroring (leader side) and worker loop primitives. */
typedef struct {
    uint64_t session_id;
    int32_t token;
    uint32_t reserved;
} ds4_tp_batch_item;

int ds4_tp_send_session_create(ds4_tp *tp, uint64_t session_id, int ctx_size);
int ds4_tp_send_session_destroy(ds4_tp *tp, uint64_t session_id);
int ds4_tp_send_sync(ds4_tp *tp, uint64_t session_id,
                     const int *tokens, uint32_t n_tokens);
int ds4_tp_send_eval(ds4_tp *tp, uint64_t session_id,
                     uint64_t seq, int token);
int ds4_tp_send_rewind(ds4_tp *tp, uint64_t session_id, int pos);
int ds4_tp_send_invalidate(ds4_tp *tp, uint64_t session_id);
int ds4_tp_send_eval_batch(ds4_tp *tp, const ds4_tp_batch_item *items,
                           uint32_t count);
int ds4_tp_send_mixed_batch(ds4_tp *tp, uint64_t prefill_session_id,
                            const int *prompt, uint32_t prompt_count,
                            const ds4_tp_batch_item *items,
                            uint32_t count);
int ds4_tp_send_command_ack(ds4_tp *tp, uint64_t session_id, int status);
int ds4_tp_wait_command_ack(ds4_tp *tp, uint64_t session_id,
                            const char *operation, char *err, size_t errlen);
int ds4_tp_send_stop(ds4_tp *tp);

/* Qwen vocab-split exchange (DS4_QWEN_TP_VOCAB_SPLIT, default 1 since
 * 13/09/2026; set 0 to restore the replicated output head).
 *
 * The greedy path ships one 8-byte candidate per rank: the local argmax
 * index (already global for rank 1) and its value.  The coordinator merges
 * with ds4_tp_argmax_merge_half(), which resolves ties to rank 0 exactly
 * like a full-vocabulary argmax (lowest index wins).
 *
 * Sampling needs the real half-vocabulary logits, so the coordinator asks
 * for them lazily: ds4_tp_send_logits_request() is answered by the worker
 * with the ordinary DS4_TP_FRAME_LOGITS half used by the DeepSeek split. */
int ds4_tp_send_argmax_half(ds4_tp *tp, int32_t index, float value);
int ds4_tp_recv_argmax_half(ds4_tp *tp, int32_t *index, float *value);
int ds4_tp_send_logits_request(ds4_tp *tp, uint64_t session_id);

/* Merge the two half-vocabulary argmax candidates into the global argmax.
 * idx0/val0 come from rank 0 ([0, vhalf)); idx1/val1 from rank 1
 * ([vhalf, n_vocab)) with idx1 already offset to global vocabulary space.
 * Ties go to rank 0, i.e. the lowest global index, matching the full
 * GPU (vk_argmax subgroupMin on packed (index,lane)) and CPU (> scan)
 * argmax semantics. */
static inline int32_t ds4_tp_argmax_merge_half(int32_t idx0, float val0,
                                               int32_t idx1, float val1) {
    return val1 > val0 ? idx1 : idx0;
}

/* Env switch shared by both ranks: DS4_QWEN_TP_VOCAB_SPLIT (default 1;
 * 0/false/off/no restores the replicated output head). */
bool ds4_tp_qwen_vocab_split_requested(void);

/* AUDIT-2026-09-14 P0/P1 — Qwen-only collective contract helpers.
 *
 * These never touch the DeepSeek row/batch/big paths: they only unify the
 * Qwen env parsing (previously duplicated between ds4_tp.c fast gating and
 * the ds4.c dense-gate guard) and describe one logical collective for
 * logging/manifests.  The wire protocol itself is unchanged.
 *
 * Roles: 0 = FFN (routed+shared aggregated), 1 = ATTN (QSA output or GDN
 * ssm_out dense split).  Both dense splits reuse the ATTN slot: a GDN
 * layer never fires ATTN, so there is exactly one dense reduction per
 * layer/chunk plus the FFN reduction. */
enum {
    DS4_QWEN_COLLECTIVE_ROLE_FFN = 0,
    DS4_QWEN_COLLECTIVE_ROLE_ATTN = 1,
};

typedef struct {
    uint64_t session_id;
    uint64_t epoch;
    uint64_t op_id;
    uint64_t seq;
    uint32_t layer;
    uint32_t role;         /* FFN or ATTN above */
    uint32_t rows;         /* logical rows (tokens) in this collective */
    uint32_t frag_index;   /* 0-based fragment when chunk > fast cap */
    uint32_t frag_count;   /* total fragments for the logical payload */
    uint64_t bytes_logical;/* rows * n_embd * 4 */
    uint64_t bytes_frag;   /* bytes carried by this fragment */
    uint32_t dtype;        /* 0 = F32 partials on the wire */
    uint32_t layout_gen;   /* transport framing generation (0 = current) */
} ds4_qwen_collective_desc;

/* Single source of truth for the Qwen fast-gate env.  Returns effective
 * rows/ring after clamping; max_msg is the RDMA framing cap (1 MiB) or 0
 * when verbs are unavailable.  Never reads per-rank memory state: both
 * ranks compute the same values from the same env, so the result is
 * symmetric by construction. */
void ds4_tp_qwen_fast_limits(uint32_t *rows_out, uint32_t *ring_out,
                             uint64_t *max_msg_out);
/* Exact on-wire gate header size (no 64-byte estimate). */
size_t ds4_tp_gate_header_bytes(void);
/* Unified opt-in parsing for the three Qwen dense splits.  Each returns
 * true only for Qwen pairs (checked by the caller via model family) with
 * an explicit non-zero env.  SHARED_SPLIT rides the existing FFN gate, so
 * it needs no extra slot — but it is still negotiated to reject a
 * one-sided env before the first layer. */
bool ds4_tp_qwen_attn_split_requested(void);
bool ds4_tp_qwen_gdn_split_requested(void);
bool ds4_tp_qwen_shared_split_requested(void);
/* Fragment count for a logical payload of `rows` under the negotiated fast
 * cap: 1 when it fits, N when P1.3 fragmentation would split it.  The
 * current transport still carries one fragment per gate; N > 1 tells the
 * engine guard to keep the replicated path until fragmentation lands. */
uint32_t ds4_tp_qwen_fragments_for_rows(uint32_t rows);
uint32_t ds4_tp_qwen_fast_fragments(void);
/* Human-readable one-line descriptor for logs/manifests. */
void ds4_tp_qwen_collective_format(const ds4_qwen_collective_desc *d,
                                   uint32_t n_embd,
                                   char *out, size_t out_len);

/* AUDIT-2026-09-14 §7.1/P2 — Qwen-only integral-TP mode selectors.
 * Independent knobs with proposed config names; defaults reproduce the
 * current production behaviour (EP + replicated dense + replicated HC).
 *
 *   DS4_QWEN_EXPERT_MODE=ep|tp        (default ep)
 *   DS4_QWEN_DENSE_MODE=replicated|heads (default replicated)
 *   DS4_QWEN_HC_MODE=replicated|...   (only replicated accepted for now)
 *
 * DeepSeek never consults these: its TP-EP path does not call them and
 * its hello bits stay 0, so its handshake is unchanged.  Non-default
 * modes are negotiated in the hello (mismatch aborts) and then rejected
 * loudly at engine init until their delivery lands (P2/P3/P5) — never a
 * silent fallback that could mislabel EP numbers as TP. */
bool ds4_tp_qwen_expert_tp_requested(void);
bool ds4_tp_qwen_dense_heads_requested(void);
bool ds4_tp_qwen_hc_distributed_requested(void);

/* P1 observability (additive, Qwen big-gate only).  Cumulative path
 * counters for the prefill big-gate: fast vs bulk-RDMA vs TCP fallback.
 * DeepSeek row/batch gates never touch these.  Dumped at teardown when
 * DS4_QWEN_TP_EP_TRACE is set. */
typedef struct {
    uint64_t fast_gates;
    uint64_t bulk_gates;
    uint64_t tcp_gates;
    uint64_t fast_bytes;
    uint64_t bulk_bytes;
    uint64_t tcp_bytes;
} ds4_tp_qwen_big_gate_stats;
void ds4_tp_qwen_big_gate_stats_get(const ds4_tp *tp,
                                    ds4_tp_qwen_big_gate_stats *out);

/* Worker: blocks for the next mirrored command.  Frame types below; for
 * DS4_TP_FRAME_SYNC the token array is returned in *tokens / *n_tokens
 * (malloc'd, caller frees), for DS4_TP_FRAME_EVAL seq/token are filled. */
typedef enum {
    DS4_TP_FRAME_ERROR = -1,
    DS4_TP_FRAME_SYNC = 1,
    DS4_TP_FRAME_EVAL = 2,
    DS4_TP_FRAME_REWIND = 3,
    DS4_TP_FRAME_INVALIDATE = 4,
    DS4_TP_FRAME_STOP = 5,
    DS4_TP_FRAME_HASH = 6,
    DS4_TP_FRAME_RDMA_INFO = 7,
    DS4_TP_FRAME_SYNC_ACK = 8,
    DS4_TP_FRAME_RDMA_READY = 9,
    DS4_TP_FRAME_LOGITS = 10,
    DS4_TP_FRAME_VERIFY = 11,
    DS4_TP_FRAME_VERIFY_COMMIT = 12,
    DS4_TP_FRAME_SESSION_CREATE = 13,
    DS4_TP_FRAME_SESSION_DESTROY = 14,
    DS4_TP_FRAME_EVAL_BATCH = 15,
    DS4_TP_FRAME_MIXED_BATCH = 16,
    DS4_TP_FRAME_COMMAND_ACK = 17,
    /* Safe DSpark replay: the leader and worker evaluate one accepted draft
     * at a time before the next decision is made. */
    DS4_TP_FRAME_VERIFY_STEP = 18,
    /* Qwen vocab split: leader -> worker request for the worker's half of
     * the current token logits (answered with DS4_TP_FRAME_LOGITS). */
    DS4_TP_FRAME_LOGITS_REQUEST = 19,
    /* Qwen vocab split: worker -> leader local argmax candidate (8 bytes). */
    DS4_TP_FRAME_ARGMAX = 20,
    /* Qwen MTP EP transaction transport (ABI v1, plan_mtp.md §7.2).  These
     * are a separate family from DS4_TP_FRAME_VERIFY/VERIFY_STEP/
     * VERIFY_COMMIT above: a Qwen session never dispatches them into
     * ds4_session_tp_spec_cycle. */
    DS4_TP_FRAME_QWEN_VERIFY_BEGIN = 21,
    DS4_TP_FRAME_QWEN_VERIFY_READY = 22,
    DS4_TP_FRAME_QWEN_VERIFY_RESULT = 23,
    DS4_TP_FRAME_QWEN_VERIFY_COMMIT = 24,
    DS4_TP_FRAME_QWEN_VERIFY_ACK = 25,
} ds4_tp_frame_type;

typedef struct {
    ds4_tp_frame_type type;
    uint64_t session_id;
    uint64_t seq;
    int value;
    int *tokens;
    uint32_t n_tokens;
    ds4_tp_batch_item *items;
    uint32_t n_items;
    /* Decoded QWEN_VERIFY_BEGIN payload; only read when type ==
     * DS4_TP_FRAME_QWEN_VERIFY_BEGIN.  Fixed-size, no owned pointers. */
    ds4_tp_qwen_begin qwen_begin;
} ds4_tp_command;

int ds4_tp_recv_command(
        ds4_tp *tp,
        ds4_tp_command *command,
        char *err,
        size_t errlen);
void ds4_tp_command_free(ds4_tp_command *command);

/* Debug lockstep check: both sides send their hidden-state hash for a token
 * and compare.  Returns 0 on transport failure, -1 on hash mismatch. */
int ds4_tp_hash_check(ds4_tp *tp, uint64_t seq, uint64_t hash, char *err, size_t errlen);

/* Vocab-split output head: the worker ships its logits half to the leader
 * after every eval (and after a sync) on the control socket. */
int ds4_tp_send_logits_half(ds4_tp *tp, const float *half, uint32_t count);
int ds4_tp_recv_logits_half(ds4_tp *tp, float *half, uint32_t count);

/* Speculative verify mirroring.  The leader announces a draft block right
 * before both ranks run the expert-split batch verify; the worker then blocks
 * on the commit frame, which carries the leader's decision: full_accept keeps
 * the pushed rows, otherwise both sides roll back and replay replay_n tokens
 * through the gated single-token decode in lockstep. */
int ds4_tp_send_verify(ds4_tp *tp, uint64_t session_id,
                       const int *drafts, uint32_t n, uint32_t flags);
/* VERIFY flags: bit 0 asks the worker to capture the per-prefix compressor
 * state banks while running the mirrored verify (A03 PREFIX commits). */
#define DS4_TP_VERIFY_FLAG_CAPTURE_PREFIX (1u << 0)
/* action=1 asks the worker to evaluate drafts[index]; action=0 ends the
 * safe replay phase without evaluating another token. */
int ds4_tp_send_verify_step(ds4_tp *tp, int32_t action, int32_t index);
/* kind is 1 for the legacy VERIFY_COMMIT frame and 2 for VERIFY_STEP. */
int ds4_tp_recv_verify_control(ds4_tp *tp, int *kind,
                               int32_t *first, int32_t *second);

/* AUDIT-2026-09-29 A03: typed commit for the DSpark verify block.
 *
 *   DS4_TP_DSPARK_COMMIT_ROLLBACK (0): both ranks restore the pre-block
 *     frontier and replay `n` accepted tokens through the exact decode.
 *   DS4_TP_DSPARK_COMMIT_FULL (1): both ranks keep the verifier state;
 *     `n` must be 0.
 *   DS4_TP_DSPARK_COMMIT_PREFIX (2): both ranks rewind the compressor
 *     frontier to the captured prefix `n` (1..block size) and discard the
 *     rejected tail; the raw rows beyond the prefix stay as invisible
 *     append-only garbage.  Requires DS4_TP_DSPARK_CAP_PREFIX_COMMIT on
 *     both ranks.
 */
enum {
    DS4_TP_DSPARK_CAP_PREFIX_COMMIT = 1u << 0,
};
enum {
    DS4_TP_DSPARK_COMMIT_ROLLBACK = 0,
    DS4_TP_DSPARK_COMMIT_FULL = 1,
    DS4_TP_DSPARK_COMMIT_PREFIX = 2,
};
int ds4_tp_send_verify_commit(ds4_tp *tp, int32_t mode, int32_t n);
int ds4_tp_recv_verify_commit(ds4_tp *tp, int32_t *mode, int32_t *n);
/* Capability mask advertised by the peer in the hello (0 when the peer
 * predates the field; the protocol version gate rejects that anyway). */
uint32_t ds4_tp_dspark_caps_peer(const ds4_tp *tp);

/* ------------------------------------------------------------------------
 * Qwen MTP EP transaction transport (plan_mtp.md §7.2).
 *
 * The network contract is layered: the low-level send/recv functions move
 * one fixed-size, exactly-framed message each (a size or type mismatch is a
 * hard protocol error: there is no length field to trust and no unbounded
 * allocation); the validation helpers are pure state checks; the leader
 * helpers and the worker transaction helper compose them into one verify
 * cycle.  All messages travel on the control socket, so a transaction never
 * enters the ordinary one-row logits loop and never depends on the data
 * plane being idle.  Return convention: 1 = success, 0 = transport failure
 * (the pair must be torn down).
 * ------------------------------------------------------------------------ */

/* Fill this rank's Qwen MTP verify capability fields with the binary's
 * defaults.  No-op for non-Qwen identities.  Both engine call sites and the
 * protocol tests call this before ds4_tp_create(). */
void ds4_tp_identity_qwen_verify_defaults(ds4_tp_identity *id);

/* Pure validation against the per-session state; returns a
 * DS4_TP_QWEN_STATUS_* code.  These never mutate `tx`. */
uint32_t ds4_tp_qwen_validate_begin(const ds4_tp_qwen_tx *tx,
                                    const ds4_tp_qwen_begin *begin);
uint32_t ds4_tp_qwen_validate_commit(const ds4_tp_qwen_tx *tx,
                                     const ds4_tp_qwen_commit *commit);

void ds4_tp_qwen_tx_init(ds4_tp_qwen_tx *tx, const ds4_tp_qwen_tx_cfg *cfg);

/* Low-level framed messages. */
int ds4_tp_qwen_send_begin(ds4_tp *tp, const ds4_tp_qwen_begin *msg);
int ds4_tp_qwen_recv_begin(ds4_tp *tp, ds4_tp_qwen_begin *msg,
                           char *err, size_t errlen);
int ds4_tp_qwen_send_ready(ds4_tp *tp, const ds4_tp_qwen_ready *msg);
int ds4_tp_qwen_recv_ready(ds4_tp *tp, ds4_tp_qwen_ready *msg,
                           char *err, size_t errlen);
int ds4_tp_qwen_send_result(ds4_tp *tp, const ds4_tp_qwen_result *msg);
int ds4_tp_qwen_recv_result(ds4_tp *tp, ds4_tp_qwen_result *msg,
                            char *err, size_t errlen);
int ds4_tp_qwen_send_commit(ds4_tp *tp, const ds4_tp_qwen_commit *msg);
int ds4_tp_qwen_recv_commit(ds4_tp *tp, ds4_tp_qwen_commit *msg,
                            char *err, size_t errlen);
int ds4_tp_qwen_send_ack(ds4_tp *tp, const ds4_tp_qwen_ack *msg);
int ds4_tp_qwen_recv_ack(ds4_tp *tp, ds4_tp_qwen_ack *msg,
                         char *err, size_t errlen);

/* Leader side: send BEGIN_VERIFY and wait for READY.  `tokens` holds the m
 * values v[0]=b, v[1..m-1]=d1..dK.  The cycle is consumed even when the
 * worker rejects the request (monotonic attempted-work counter).  On 
 * success `ready->status` carries the worker decision; a non-OK status
 * leaves the transaction closed and the leader must not send a commit. */
int ds4_tp_qwen_leader_begin(ds4_tp *tp, ds4_tp_qwen_tx *tx, uint32_t cycle,
                             uint32_t n, uint32_t m, const int32_t *tokens,
                             uint32_t mode, uint32_t policy,
                             uint64_t predictor_fingerprint,
                             ds4_tp_qwen_ready *ready,
                             char *err, size_t errlen);

/* Leader side: wait for the worker's M row results.  A result with
 * DS4_TP_QWEN_RESULT_FLAG_ERROR carries count=0 and requires an ABORT
 * commit; the caller checks result->flags before accepting rows. */
int ds4_tp_qwen_leader_result(ds4_tp *tp, ds4_tp_qwen_tx *tx,
                              ds4_tp_qwen_result *result,
                              char *err, size_t errlen);

/* Leader side: send COMMIT_PREFIX and wait for COMMIT_ACK.  c=M keeps the
 * live state; c=0 aborts.  `disposition` carries the stop/pending bits from
 * the frontend decision. */
int ds4_tp_qwen_leader_commit(ds4_tp *tp, ds4_tp_qwen_tx *tx, uint32_t c,
                              uint32_t disposition, int32_t pending_token,
                              uint32_t pending_valid, ds4_tp_qwen_ack *ack,
                              char *err, size_t errlen);

/* Worker side local verify callback: fill `rows[0..begin->m-1]` with the
 * rank's (global argmax, value) candidates and return 1, or return 0 to
 * report an unrecoverable mid-gate error. */
typedef int (*ds4_tp_qwen_verify_local_fn)(
        void *ud, const ds4_tp_qwen_begin *begin,
        ds4_tp_qwen_row *rows, char *err, size_t errlen);

/* Worker side commit callback: apply the retained prefix to the local target
 * state (restore B_c, never replay) before COMMIT_ACK is sent.  Returning 0
 * turns the ACK into ERR_STATE.  NULL keeps the transport-only behaviour used
 * by the framing tests. */
typedef int (*ds4_tp_qwen_commit_local_fn)(
        void *ud, const ds4_tp_qwen_commit *commit,
        char *err, size_t errlen);

/* Worker side: serve exactly one transaction on the control socket:
 * BEGIN_VERIFY -> READY -> local verify -> VERIFY_RESULT -> COMMIT_PREFIX ->
 * COMMIT_ACK.  The transaction is opened only after READY=OK.  A NULL verify
 * callback fails the transaction read-only (READY=OK, RESULT error) so the
 * optional M-row graph can be plugged in without changing the framing. */
int ds4_tp_qwen_worker_transaction(ds4_tp *tp, ds4_tp_qwen_tx *tx,
                                   ds4_tp_qwen_verify_local_fn verify,
                                   ds4_tp_qwen_commit_local_fn commit,
                                   void *ud, uint32_t *status,
                                   char *err, size_t errlen);

/* Same as above but with the BEGIN already decoded by the worker command
 * loop (the loop must classify the frame before the generic command decoder
 * sees it).  `begin` is borrowed and never mutated. */
int ds4_tp_qwen_worker_transaction_pre(
        ds4_tp *tp, ds4_tp_qwen_tx *tx, const ds4_tp_qwen_begin *begin,
        ds4_tp_qwen_verify_local_fn verify,
        ds4_tp_qwen_commit_local_fn commit,
        void *ud, uint32_t *status, char *err, size_t errlen);

/* Phase 7b worker-side hooks implemented in ds4.c: the worker owns its own
 * target transaction banks and mirrors the leader's retained prefix on
 * COMMIT_PREFIX.  `frontier` returns the local committed target position. */
uint32_t ds4_session_qwen_mtp_worker_frontier(const ds4_session *s);
int ds4_session_qwen_mtp_worker_verify(ds4_session *s,
                                       const ds4_tp_qwen_begin *begin,
                                       ds4_tp_qwen_row *rows,
                                       char *err, size_t errlen);
int ds4_session_qwen_mtp_worker_commit(ds4_session *s,
                                       const ds4_tp_qwen_commit *commit,
                                       char *err, size_t errlen);

/* Standalone worker mode entry. Loads nothing itself: the engine is already
 * open. */
int ds4_tp_worker_run(ds4_engine *engine, const ds4_tp_options *opt);

#endif
