#ifndef DS4_TP_WIRE_H
#define DS4_TP_WIRE_H

#include <stdint.h>

/* Fixed gate frame shared by TCP and the Qwen fast RDMA-fragment path. */
typedef struct {
    uint32_t magic;
    uint16_t layer;
    uint16_t gate;
    uint64_t seq;
    uint64_t session_id;
    uint64_t epoch;
    uint64_t op_id;
    uint64_t proposal_id;
    uint64_t route_digest;
} ds4_tp_gate_header;

static inline int ds4_tp_gate_header_matches_fields(
        const ds4_tp_gate_header *h, uint32_t expected_magic,
        uint32_t layer, uint32_t gate, uint64_t seq,
        uint64_t session_id, uint64_t epoch, uint64_t op_id,
        uint64_t proposal_id, uint64_t route_digest) {
    return h && h->magic == expected_magic && h->layer == layer &&
           h->gate == gate && h->seq == seq &&
           h->session_id == session_id && h->epoch == epoch &&
           h->op_id == op_id && h->proposal_id == proposal_id &&
           h->route_digest == route_digest;
}

typedef struct {
    uint64_t f0_payload_bytes;
    uint64_t f1_payload_bytes;
    uint64_t max_message_bytes;
    uint64_t message_bytes[2];
    uint64_t msg_base;
    uint64_t post_until;
} ds4_tp_qwen_fast_fragment_plan;

/* Shared production/test planner for the fixed one- or two-message Qwen
 * fast gate. Fragment 1 is header-only when all rows fit in fragment 0. */
static inline int ds4_tp_qwen_fast_fragment_plan_make(
        uint64_t rows, uint64_t vec_bytes, uint32_t fast_rows,
        uint32_t nfrag, uint32_t header_bytes, uint64_t seq,
        uint32_t ring_size, ds4_tp_qwen_fast_fragment_plan *plan) {
    if (!plan || rows == 0u || vec_bytes == 0u || fast_rows == 0u ||
        nfrag == 0u || nfrag > 2u || header_bytes == 0u || ring_size == 0u ||
        rows > (uint64_t)fast_rows * nfrag ||
        (uint64_t)fast_rows > (UINT64_MAX - header_bytes) / vec_bytes ||
        rows > UINT64_MAX / vec_bytes ||
        seq > UINT64_MAX / nfrag)
        return 0;
    const uint64_t f0_rows = rows < fast_rows ? rows : fast_rows;
    const uint64_t f1_rows = rows - f0_rows;
    if (f0_rows > UINT64_MAX / vec_bytes ||
        f1_rows > UINT64_MAX / vec_bytes)
        return 0;
    const uint64_t f0_bytes = f0_rows * vec_bytes;
    const uint64_t f1_bytes = f1_rows * vec_bytes;
    const uint64_t max_message = (uint64_t)header_bytes +
                                 (uint64_t)fast_rows * vec_bytes;
    if (max_message > UINT32_MAX ||
        f0_bytes > UINT64_MAX - header_bytes ||
        f1_bytes > UINT64_MAX - header_bytes)
        return 0;
    const uint64_t msg_base = seq * nfrag;
    if (msg_base > UINT64_MAX - ring_size) return 0;
    plan->f0_payload_bytes = f0_bytes;
    plan->f1_payload_bytes = f1_bytes;
    plan->max_message_bytes = max_message;
    plan->message_bytes[0] = (uint64_t)header_bytes + f0_bytes;
    plan->message_bytes[1] = (uint64_t)header_bytes + f1_bytes;
    plan->msg_base = msg_base;
    plan->post_until = msg_base + ring_size;
    return 1;
}

static inline int ds4_tp_qwen_fast_fragment_msg_slot(
        uint64_t msg_base, uint32_t fragment, uint32_t nfrag,
        uint32_t ring_size, uint64_t *message, uint32_t *slot) {
    if (!message || !slot || nfrag == 0u || nfrag > 2u ||
        fragment >= nfrag || ring_size == 0u ||
        msg_base > UINT64_MAX - fragment)
        return 0;
    *message = msg_base + fragment;
    *slot = (uint32_t)(*message % ring_size);
    return 1;
}

/* Production guard and malformed-frame CPU tests share the same exact
 * length, tag/order, and gate identity check. */
static inline int ds4_tp_qwen_fast_fragment_valid(
        const ds4_tp_gate_header *h, uint32_t got_bytes,
        uint64_t expected_bytes, uint32_t batch_magic,
        uint32_t layer, uint32_t fragment, uint64_t seq,
        uint64_t session_id, uint64_t epoch, uint64_t op_id,
        uint64_t proposal_id, uint64_t route_digest) {
    if (fragment > 1u || expected_bytes > UINT32_MAX ||
        got_bytes != expected_bytes)
        return 0;
    return ds4_tp_gate_header_matches_fields(
        h, batch_magic, layer, UINT32_C(0xB16) + fragment, seq,
        session_id, epoch, op_id, proposal_id, route_digest);
}

#endif
