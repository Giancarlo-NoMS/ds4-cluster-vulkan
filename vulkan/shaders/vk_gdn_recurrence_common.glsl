// vk_gdn_recurrence_common.glsl — Gated DeltaNet column-shard recurrence.
// Fase 3 (audit llama.cpp 2026-09-02): port of the gated_delta_net.comp
// register-resident structure to the DS4 math contract.
//
//  - state layout is TRANSPOSED to column-major: stateT[col][row] at
//    address col*S_V + row (the bridge/tests transpose at the CPU edges);
//  - one workgroup per (value head, column); 32 lanes per column;
//    ROWS_PER_LANE = key_dim/32 rows held in VGPRs across the whole token
//    loop: state is loaded ONCE and written ONCE (1R+1W total, no per-token
//    global state traffic — the pre-Fase-3 loop reread state per token and
//    cost ~288 ms per 75-token chunk);
//  - q/k arrive PRE-NORMALIZED (vk_gdn_norm_prepass) so the per-token path
//    needs no workgroup reduction for norms; the algebra term qk_dot is
//    read from the prepass output;
//  - per token: kv_shard (4 FMAs), subgroupClusteredAdd(32) -> prediction,
//    delta, register update s[r] = d*s[r] + kn*delta, attn shard, second
//    clustered reduce -> core output; ordering matches the llama tree
//    reduce (deterministic; tolerance-gated parity, see §142.17);
//  - the RMS/norm/z gate epilogue runs in a SEPARATE dispatch (per token,
//    per head) because a column workgroup only owns one column;
//  - K==1 semantics: the state is written back exactly once after the loop
//    (snapshot slots for MTP/rollback are a future API, see audit §11.4).

#ifndef DS4_GDN_COMMON_INCLUDED
#define DS4_GDN_COMMON_INCLUDED

// TP dense value-head window (audit #3 etapa 2).  The decode/prefill shard
// kernels expose head_base/head_stride/qk_head_base so a rank can advance
// its 24 value heads directly on the full-width batch buffers; the snap
// kernel (MTP direct banks) opts out with DS4_GDN_NO_HEAD_WINDOW and keeps
// the replicated contract.  head_stride 0 means "compact window"
// (value_heads), which is what the decode per-block views already pass.
#ifdef DS4_GDN_NO_HEAD_WINDOW
#define DS4_GDN_HEAD_STRIDE (pc.value_heads)
#define DS4_GDN_GLOBAL_HEAD(h) (h)
#define DS4_GDN_QK_HEAD(h) ((h) % pc.qk_heads)
#else
#define DS4_GDN_HEAD_STRIDE \
    (pc.head_stride != 0u ? pc.head_stride : pc.value_heads)
#define DS4_GDN_GLOBAL_HEAD(h) (pc.head_base + (h))
#define DS4_GDN_QK_HEAD(h) ((pc.qk_head_base + (h)) % pc.qk_heads)
#endif

// The includer must declare the same PC block and shared arrays:
//   shared float q_inv_s; shared float k_inv_s; shared float qk_dot_s;
//   shared float sq_part[32]; shared float sk_part[32];
// and the PC fields:
//   q,k,v,decay,beta,z,norm (refs), state, core, qk_dot (writable refs),
//   qk_heads, value_heads, key_dim, value_dim, n_tokens, eps.

#define DS4_GDN_ROWS_PER_LANE 4u

float gdn_stable_sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + exp(-x));
    float e = exp(x);
    return e / (1.0f + e);
}

// Loads the workgroup's column shard from the transposed state. Call once
// before the token loop.
void gdn_shard_load_state(out float s_shard[DS4_GDN_ROWS_PER_LANE]) {
    const uint head = gl_WorkGroupID.x % pc.value_heads;
    const uint col = gl_WorkGroupID.x / pc.value_heads;
    const uint lane = gl_LocalInvocationID.x;
    const uint state_base = head * pc.key_dim * pc.value_dim;
    const uint row_base = col * pc.key_dim;             // transposed layout
    const uint state_elems = pc.key_dim * pc.value_dim; // per head
    for (uint r = 0u; r < DS4_GDN_ROWS_PER_LANE; r++) {
        const uint idx = row_base + r * 32u + lane;
        s_shard[r] = (idx < state_elems)
            ? pc.state.data[state_base + idx] : 0.0f;
    }
}

// Advances the shard by one token. cur_token selects the token row of the
// (pre-normalized) q/k, v, decay/beta and the qk_dot/qk_heads term; core
// receives the pre-RMS activation for this column.
void gdn_shard_token(uint cur_token, inout float s_shard[DS4_GDN_ROWS_PER_LANE]) {
    const uint head = gl_WorkGroupID.x % pc.value_heads;
    const uint col = gl_WorkGroupID.x / pc.value_heads;
    const uint lane = gl_LocalInvocationID.x;
    const uint qk_head = DS4_GDN_QK_HEAD(head);
    const uint q_base = cur_token * pc.qk_heads * pc.key_dim +
                        qk_head * pc.key_dim;
    const uint value_token_base =
        cur_token * DS4_GDN_HEAD_STRIDE * pc.value_dim +
        DS4_GDN_GLOBAL_HEAD(head) * pc.value_dim;
    const uint coeff_base = cur_token * DS4_GDN_HEAD_STRIDE +
                            DS4_GDN_GLOBAL_HEAD(head);
    const float d = pc.decay.data[coeff_base];
    const float b = pc.beta.data[coeff_base];
    const float qk_dot = pc.qk_dot.data[cur_token * pc.qk_heads + qk_head];

    // Per-lane shards of the normalized vectors (rows r*32+lane).
    float k_reg[DS4_GDN_ROWS_PER_LANE];
    float q_reg[DS4_GDN_ROWS_PER_LANE];
    for (uint r = 0u; r < DS4_GDN_ROWS_PER_LANE; r++) {
        const uint i = r * 32u + lane;
        k_reg[r] = (i < pc.key_dim) ? pc.k.data[q_base + i] : 0.0f;
        q_reg[r] = (i < pc.key_dim) ? pc.q.data[q_base + i] : 0.0f;
    }

    // prediction shard: sum over this lane's rows of d*s*kn (same FMA
    // shape as the pre-Fase-3 loop1).
    float kv_shard = 0.0f;
    float qd_shard = 0.0f;
    for (uint r = 0u; r < DS4_GDN_ROWS_PER_LANE; r++) {
        const float sd = d * s_shard[r];
        kv_shard += sd * k_reg[r];
        qd_shard += sd * q_reg[r];
    }
    const float prediction = subgroupAdd(kv_shard);
    const float q_dot_s_d = subgroupAdd(qd_shard);
    const float delta = (pc.v.data[value_token_base + col] - prediction) * b;

    for (uint r = 0u; r < DS4_GDN_ROWS_PER_LANE; r++) {
        s_shard[r] = d * s_shard[r] + k_reg[r] * delta;
    }

    // algebra: q^T S' = q^T S_d + qk_dot*delta
    const float sum = q_dot_s_d + qk_dot * delta;
    pc.core.data[value_token_base + col] = sum / sqrt(float(pc.key_dim));
}

// Writes the final shard back to the transposed state (K==1 semantics:
// exactly one global write after the loop).
void gdn_shard_store(const float s_shard[DS4_GDN_ROWS_PER_LANE]) {
    const uint head = gl_WorkGroupID.x % pc.value_heads;
    const uint col = gl_WorkGroupID.x / pc.value_heads;
    const uint lane = gl_LocalInvocationID.x;
    const uint state_base = head * pc.key_dim * pc.value_dim;
    const uint row_base = col * pc.key_dim;
    const uint state_elems = pc.key_dim * pc.value_dim;
    for (uint r = 0u; r < DS4_GDN_ROWS_PER_LANE; r++) {
        const uint idx = row_base + r * 32u + lane;
        if (idx < state_elems)
            pc.state.data[state_base + idx] = s_shard[r];
    }
}

#endif // DS4_GDN_COMMON_INCLUDED