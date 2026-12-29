#ifndef DS4_QWEN4EXP_H
#define DS4_QWEN4EXP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* The GGUF architecture name is part of the on-disk contract.  Keep the
 * aliases explicit: accepting arbitrary/fuzzy Qwen names would make a model
 * with a different graph look loadable. */
#define DS4_QWEN4EXP_CANONICAL_ARCH "qwen4exp"

typedef struct {
    uint32_t n_layer;
    uint32_t n_embd;
    uint32_t n_vocab;
    uint64_t context_length;

    uint32_t n_hc;
    uint32_t hc_low_rank;
    uint32_t n_expert;
    uint32_t n_expert_used;
    uint32_t n_expert_ff;
    uint32_t n_expert_shared_ff;

    uint32_t n_attention_head;
    uint32_t n_attention_head_kv;
    uint32_t attention_head_dim;
    uint32_t attention_rotary_dim;
    uint32_t full_attention_interval;
    uint32_t n_recurrent_layers;

    uint32_t ssm_conv_kernel;
    uint32_t ssm_qk_head_count;
    uint32_t ssm_value_head_count;
    uint32_t ssm_state_size;
    uint32_t ssm_time_step_rank;
    uint32_t ssm_group_count;
    uint32_t ssm_inner_size;
    uint32_t embedding_length_per_layer;

    uint32_t n_indexer_head;
    uint32_t indexer_head_dim;
    uint32_t indexer_top_k;
    uint32_t indexer_compress_ratio;

    uint32_t ple_layer;
    uint32_t ple_ngram_size;
    uint32_t ple_heads_per_ngram;
    uint32_t ple_conv_kernel;
    uint32_t ple_conv_dilation;
    uint32_t ple_eos_token_id;
} ds4_qwen4exp_profile;

/* Values from the frozen design reference in plan_qwen.md. */
const ds4_qwen4exp_profile *ds4_qwen4exp_default_profile(void);

/* Exact match against the aliases documented by the plan. */
bool ds4_qwen4exp_architecture_matches(const char *arch, size_t len);

/* Reference projection used by the CPU graph bring-up.  input is
 * [n_tokens][input_dim], weight is an output-row GGUF matrix
 * [output_dim][input_dim], and output is [n_tokens][output_dim].  The
 * accumulator is F32 and the function rejects layouts whose byte ranges
 * cannot be represented safely. */
bool ds4_qwen4exp_matmul_f32(
        const float *input,
        uint32_t     n_tokens,
        uint32_t     input_dim,
        const float *weight,
        uint32_t     output_dim,
        float       *output);

/* Compute the host-side PLE row indices.  The caller supplies the exact
 * UINT64 hash multipliers and per-head table layout read from GGUF.  Output is
 * row-major by token, then head: [n_tokens][(ngram_size - 1) * heads_per_ngram].
 * Returns false for an invalid layout or a row that cannot be represented by
 * the I32 graph input. */
bool ds4_qwen4exp_ple_hash_rows(
        const uint32_t *tokens,
        uint32_t        n_tokens,
        uint32_t        eos_token,
        uint32_t        ngram_size,
        uint32_t        heads_per_ngram,
        const uint64_t  *multipliers,
        const uint64_t  *head_offsets,
        const uint64_t  *head_vocab_sizes,
        int32_t         *rows);

/* Qwen4Exp hyper-connection reference path.
 *
 * Activations use token-major storage: residual[token][stream][hidden].
 * GGUF matrices use the usual GGML row-major output layout: down is
 * [low_rank][n_streams * hidden], up is [n_streams * hidden][low_rank],
 * and inject is [n_streams][n_streams * hidden].  The output mixed vector
 * is [token][hidden], and inject_out is [token][stream].  inject may be
 * NULL for the final output mixer.
 *
 * This is intentionally a small, deterministic F32 oracle.  It is used to
 * validate the graph implementation before adding quantized/GPU kernels. */
bool ds4_qwen4exp_hc_mix_f32(
        const float *residual,
        uint32_t     n_tokens,
        uint32_t     n_streams,
        uint32_t     hidden,
        const float *norm,
        const float *down,
        const float *up,
        const float *inject,
        uint32_t     low_rank,
        float        eps,
        float       *mixed,
        float       *inject_out);

/* Apply the Qwen4Exp residual combine after one token mixer/FFN block. */
bool ds4_qwen4exp_hc_combine_f32(
        const float *residual,
        const float *block_out,
        const float *inject,
        uint32_t     n_tokens,
        uint32_t     n_streams,
        uint32_t     hidden,
        float       *out);

/* Final Qwen4Exp output path: HC output mixer followed by the output-row
 * vocabulary projection.  hidden_out is [n_tokens][hidden] and logits is
 * [n_tokens][n_vocab]. */
bool ds4_qwen4exp_output_f32(
        const float *residual,
        uint32_t     n_tokens,
        uint32_t     n_streams,
        uint32_t     hidden,
        const float *norm,
        const float *down,
        const float *up,
        uint32_t     low_rank,
        float        eps,
        const float *output_weight,
        uint32_t     n_vocab,
        float       *hidden_out,
        float       *logits);

/* CPU MoE reference for the Qwen4Exp FFN.  router_logits is token-major
 * [token][expert].  Expert gate/up are packed as output-row matrices
 * [expert][expert_ff][hidden], and down as [expert][hidden][expert_ff].
 * The selected routes use deterministic score-descending/expert-id-ascending
 * top-k followed by a stable softmax over the selected logits.  The routed
 * contribution is multiplied by expert_weight_scale.
 *
 * The optional shared expert uses output-row matrices
 * [shared_ff][hidden], [shared_ff][hidden], [hidden][shared_ff] and a
 * [hidden] router vector.  Its output is multiplied by sigmoid(router*x) and
 * added after the routed experts.  This API intentionally consumes F32
 * matrices; quantized tensor dispatch and Vulkan execution are separate
 * stages. */
bool ds4_qwen4exp_moe_f32(
        const float *hidden_in,
        const float *router_logits,
        uint32_t     n_tokens,
        uint32_t     hidden,
        uint32_t     n_experts,
        uint32_t     top_k,
        uint32_t     expert_ff,
        const float *gate_experts,
        const float *up_experts,
        const float *down_experts,
        float        expert_weight_scale,
        uint32_t     shared_ff,
        const float *shared_router,
        const float *shared_gate,
        const float *shared_up,
        const float *shared_down,
        float       *out);

/* CPU QSA/indexer selection after the query and cache keys have already gone
 * through their model-specific projections, RMSNorm and RoPE.  keys is
 * [n_kv][key_dim], query is [n_query_tokens][n_query_heads][key_dim], and
 * cell_block maps each cache cell to a block.  Blocks are mean-pooled, each
 * query-head dot is rectified, and the head scores are summed.  bias, when
 * present, is [n_query_tokens][n_kv] and may contain -INFINITY for masked
 * cells.  The output is [n_query_tokens][min(n_kv, top_k + ratio - 1)] cell
 * indices sorted by descending score and ascending cell id on ties. */
bool ds4_qwen4exp_qsa_select_f32(
        const float *query,
        const float *keys,
        const uint32_t *cell_block,
        const float *bias,
        uint32_t     n_query_tokens,
        uint32_t     n_query_heads,
        uint32_t     n_kv,
        uint32_t     n_blocks,
        uint32_t     compress_ratio,
        uint32_t     key_dim,
        uint32_t     top_k,
        uint32_t    *selected_cells);

/* Decode rows from the IQ4_NL PLE table used by UD-Q2_K_XL.  row_ids and
 * output are row-major [token][head][row_dim].  The byte-size argument is
 * checked so a malformed row id cannot turn into an out-of-range read. */
bool ds4_qwen4exp_ple_gather_iq4_nl_f32(
        const void    *table,
        uint64_t       table_bytes,
        uint64_t       table_rows,
        const int32_t *row_ids,
        uint32_t       n_tokens,
        uint32_t       n_heads,
        uint32_t       row_dim,
        float         *out);

/* CPU PLE reference block.  All matrices use output-row storage.  hidden and
 * gathered_rows are token-major: [token][stream][hidden] and
 * [token][head][row_dim], respectively.  history contains the most recent
 * normalized/gated PLE vectors, oldest first, and history_out receives the
 * last conv_history_tokens vectors for the next chunk. */
bool ds4_qwen4exp_ple_apply_f32(
        const float *hidden,
        const float *gathered_rows,
        uint32_t     n_tokens,
        uint32_t     n_streams,
        uint32_t     hidden_dim,
        uint32_t     n_heads,
        uint32_t     row_dim,
        const float *ple_key,
        const float *ple_value,
        const float *norm_key,
        const float *norm_query,
        const float *norm_conv,
        const float *conv1d,
        uint32_t     conv_kernel,
        uint32_t     dilation,
        const float *history,
        uint32_t     history_tokens,
        float        eps,
        float       *history_out,
        float       *out);

/* Gated DeltaNet recurrence after the Q/K/V convolution and projections.
 * The grouped form accepts separate Q/K and value head counts.  Each value
 * head maps to qk_head = value_head / (value_heads / qk_heads); this is the
 * 16-to-48 grouping in the frozen Qwen profile.  Inputs are token-major:
 * q/k=[token][qk_head][key_dim], v/z=[token][value_head][value_dim], and
 * decay/beta=[token][value_head].  state is persistent row-major
 * [value_head][key_dim][value_dim] and is updated in place; out is
 * [token][value_head][value_dim] after value-head RMSNorm and sigmoid(z). */
bool ds4_qwen4exp_gdn_run_grouped_f32(
        const float *q,
        const float *k,
        const float *v,
        const float *decay,
        const float *beta,
        const float *z,
        uint32_t     n_tokens,
        uint32_t     qk_heads,
        uint32_t     value_heads,
        uint32_t     key_dim,
        uint32_t     value_dim,
        float        eps,
        const float *norm,
        float       *state,
        float       *out);

/* Compatibility wrapper for the equal-head oracle used by the first tests. */
bool ds4_qwen4exp_gdn_run_f32(
        const float *q,
        const float *k,
        const float *v,
        const float *decay,
        const float *beta,
        const float *z,
        uint32_t     n_tokens,
        uint32_t     n_heads,
        uint32_t     key_dim,
        uint32_t     value_dim,
        float        eps,
        const float *norm,
        float       *state,
        float       *out);

/* Depthwise causal convolution for the projected QKV stream.  qkv is
 * token-major as [Q(qk heads), K(qk heads), V(value heads)], conv1d is
 * channel-major [channel][tap], and history is the persistent raw-QKV
 * window [oldest token][channel].  The effective history is
 * (conv_kernel - 1) * dilation; on success history is updated in place and
 * out contains SiLU(conv(qkv)). */
bool ds4_qwen4exp_gdn_conv_f32(
        const float *qkv,
        uint32_t     n_tokens,
        uint32_t     qk_heads,
        uint32_t     value_heads,
        uint32_t     key_dim,
        uint32_t     value_dim,
        const float *conv1d,
        uint32_t     conv_kernel,
        uint32_t     dilation,
        uint32_t     history_tokens,
        float       *history,
        float       *out);

/* CPU graph front-end for a recurrent block: output-row QKV and gate
 * projections, followed by the persistent QKV convolution.  The QKV matrix
 * is laid out contiguously as Q, K, V; z is projected separately and is not
 * convolved.  Outputs are ready for the grouped recurrence oracle. */
bool ds4_qwen4exp_gdn_project_conv_f32(
        const float *input,
        uint32_t     n_tokens,
        uint32_t     input_dim,
        const float *qkv_weight,
        const float *gate_weight,
        uint32_t     qk_heads,
        uint32_t     value_heads,
        uint32_t     key_dim,
        uint32_t     value_dim,
        const float *conv1d,
        uint32_t     conv_kernel,
        uint32_t     dilation,
        uint32_t     history_tokens,
        float       *history,
        float       *q,
        float       *k,
        float       *v,
        float       *z);

/* Transform projected recurrent parameters into the coefficients consumed
 * by the grouped recurrence.  alpha_logits and beta_logits are token-major
 * [token][head].  The model's a vector is the folded per-head value
 * -exp(A_log), despite the historical a_log parameter name; decay is
 * exp(a[head] * softplus(alpha_logits + dt_bias)), and beta is sigmoid of
 * beta_logits. */
bool ds4_qwen4exp_gdn_transform_coefficients_f32(
        const float *alpha_logits,
        const float *beta_logits,
        uint32_t     n_tokens,
        uint32_t     n_heads,
        const float *a_neg_exp,
        const float *dt_bias,
        float       *decay,
        float       *beta);

/* Complete recurrent front-end: project QKV, z, alpha and beta from the
 * block input, transform alpha/beta, then run the persistent QKV conv.  On
 * success q/k/v/z/decay/beta are directly consumable by the grouped GDN
 * oracle. */
bool ds4_qwen4exp_gdn_prepare_f32(
        const float *input,
        uint32_t     n_tokens,
        uint32_t     input_dim,
        const float *qkv_weight,
        const float *gate_weight,
        const float *alpha_weight,
        const float *beta_weight,
        uint32_t     qk_heads,
        uint32_t     value_heads,
        uint32_t     key_dim,
        uint32_t     value_dim,
        const float *a_neg_exp,
        const float *dt_bias,
        const float *conv1d,
        uint32_t     conv_kernel,
        uint32_t     dilation,
        uint32_t     history_tokens,
        float       *history,
        float       *q,
        float       *k,
        float       *v,
        float       *z,
        float       *decay,
        float       *beta);

/* -------------------------------------------------------------------------
 * Transactional Qwen4Exp session state.
 *
 * This is the CPU/reference state container used by the graph bring-up.  It
 * deliberately keeps mutable recurrent/cache data out of the weight binder:
 * the same layout can later be mirrored by the Vulkan session.  All lengths
 * are element counts, not byte counts.  The reference representation uses
 * F32 for GDN/PLE/QSA vectors and is therefore not intended to be the final
 * VRAM layout.
 */
#define DS4_QWEN4EXP_STATE_VERSION UINT32_C(2)

typedef struct {
    uint32_t context_length;

    uint32_t n_gdn_layers;
    uint32_t gdn_heads; /* recurrent/value heads represented in the state */
    uint32_t gdn_key_dim;
    uint32_t gdn_value_dim;
    uint32_t gdn_conv_channels;
    uint32_t gdn_conv_history_tokens;

    uint32_t n_qsa_layers;
    uint32_t qsa_key_dim;
    uint32_t qsa_cache_capacity;

    uint32_t ple_ngram_size;
    uint32_t ple_heads_per_ngram;
    uint32_t ple_conv_channels;
    uint32_t ple_conv_history_tokens;
    uint32_t ple_eos_token_id;
} ds4_qwen4exp_state_config;

/* Fill the reference-state dimensions from the frozen Qwen profile.  The
 * context capacity is caller-selected and is intentionally bounded by the
 * state API's uint32_t indices. */
bool ds4_qwen4exp_default_state_config(
        uint32_t context_length,
        ds4_qwen4exp_state_config *out);

typedef struct ds4_qwen4exp_state ds4_qwen4exp_state;

typedef struct {
    uint8_t *data;
    uint64_t size;
} ds4_qwen4exp_state_checkpoint;

ds4_qwen4exp_state *ds4_qwen4exp_state_create(
        const ds4_qwen4exp_state_config *config);
void ds4_qwen4exp_state_free(ds4_qwen4exp_state *state);
void ds4_qwen4exp_state_reset(ds4_qwen4exp_state *state);
const ds4_qwen4exp_state_config *ds4_qwen4exp_state_config_get(
        const ds4_qwen4exp_state *state);
uint32_t ds4_qwen4exp_state_position(const ds4_qwen4exp_state *state);

/* Metadata-only shadow for the Qwen transaction API (plan_mtp.md \u00a74).
 * The heavy F32 state buffers live in device banks; this shadow carries the
 * CPU scalars/length arrays the executor consults between evals so a prefix
 * rollback can restore them without a full serialization. */
#define DS4_QWEN4EXP_PLE_HISTORY_MAX 31u

typedef struct {
    uint32_t position;
    uint32_t ple_history_len;
    /* PLE n-gram ring contents.  Restoring only the length is not enough:
     * a temporary commit shifts the ring, so the stale entries must come
     * back before the next sequence of commits. */
    uint32_t ple_history[DS4_QWEN4EXP_PLE_HISTORY_MAX];
} ds4_qwen4exp_state_shadow;

bool ds4_qwen4exp_state_shadow_capture(
        const ds4_qwen4exp_state *state,
        ds4_qwen4exp_state_shadow *shadow);
bool ds4_qwen4exp_state_shadow_restore(
        ds4_qwen4exp_state *state,
        const ds4_qwen4exp_state_shadow *shadow);
/* Mutable views for prefix rollback; owned by state. */
uint32_t *ds4_qwen4exp_state_ple_history_view(
        ds4_qwen4exp_state *state);
uint32_t *ds4_qwen4exp_state_qsa_lengths_view(
        ds4_qwen4exp_state *state);

/* Mutable views used by the component graph.  The pointers remain owned by
 * state and are invalid after free; callers must use the corresponding shape
 * from ds4_qwen4exp_state_config_get(). */
float *ds4_qwen4exp_state_gdn_state(ds4_qwen4exp_state *state,
                                    uint32_t layer);
float *ds4_qwen4exp_state_gdn_conv_history(ds4_qwen4exp_state *state,
                                           uint32_t layer);
float *ds4_qwen4exp_state_ple_conv_history(ds4_qwen4exp_state *state);
float *ds4_qwen4exp_state_qsa_raw_key(ds4_qwen4exp_state *state,
                                      uint32_t layer,
                                      uint32_t slot);
uint32_t ds4_qwen4exp_state_qsa_length(
        const ds4_qwen4exp_state *state, uint32_t layer);
bool ds4_qwen4exp_state_qsa_store_raw_key(
        ds4_qwen4exp_state *state,
        uint32_t layer,
        uint32_t slot,
        const float *key);

/* Calculate PLE rows for one token using the history currently committed in
 * state.  This call is read-only; commit the token only after its graph
 * evaluation succeeds. */
bool ds4_qwen4exp_state_ple_hash_next(
        const ds4_qwen4exp_state *state,
        uint32_t token,
        const uint64_t *multipliers,
        const uint64_t *head_offsets,
        const uint64_t *head_vocab_sizes,
        int32_t *rows);
/* Optional profile-only breakdown for the read-only predecessor/hash path.
 * The ordinary API above remains allocation-free and untimed. */
typedef struct {
    double predecessor_us;
    double key_index_us;
    uint64_t predecessor_queries;
    uint64_t history_entries_examined;
} ds4_qwen4exp_ple_timing;
bool ds4_qwen4exp_state_ple_hash_next_profile(
        const ds4_qwen4exp_state *state,
        uint32_t token,
        const uint64_t *multipliers,
        const uint64_t *head_offsets,
        const uint64_t *head_vocab_sizes,
        int32_t *rows,
        ds4_qwen4exp_ple_timing *timing);
/* Read-only sequence variant. It computes rows as if the supplied tokens
 * were committed consecutively, without mutating position or PLE history. */
bool ds4_qwen4exp_state_ple_hash_batch(
        const ds4_qwen4exp_state *state,
        const uint32_t *tokens,
        uint32_t n_tokens,
        const uint64_t *multipliers,
        const uint64_t *head_offsets,
        const uint64_t *head_vocab_sizes,
        int32_t *rows);
bool ds4_qwen4exp_state_commit_token(ds4_qwen4exp_state *state,
                                     uint32_t token);

/* Portable little-endian state serialization.  The serialized form contains
 * the model-independent dimensions, token prefix, PLE history, QSA lengths,
 * and every mutable F32 buffer. */
uint64_t ds4_qwen4exp_state_serialized_size(
        const ds4_qwen4exp_state *state);
bool ds4_qwen4exp_state_serialize(
        const ds4_qwen4exp_state *state,
        void *data,
        uint64_t data_size);
bool ds4_qwen4exp_state_deserialize(
        ds4_qwen4exp_state *state,
        const void *data,
        uint64_t data_size);

/* checkpoint must be zero-initialized or owned by a previous checkpoint_save. */
bool ds4_qwen4exp_state_checkpoint_save(
        const ds4_qwen4exp_state *state,
        ds4_qwen4exp_state_checkpoint *checkpoint);
bool ds4_qwen4exp_state_rewind(
        ds4_qwen4exp_state *state,
        const ds4_qwen4exp_state_checkpoint *checkpoint);
void ds4_qwen4exp_state_checkpoint_free(
        ds4_qwen4exp_state_checkpoint *checkpoint);

/* AUDIT-2026-09-14 §7.3/§7.4 + P3/P4 prerequisite: integral-TP head
 * partitions.  Pure functions of (rank, dims) — no GPU, no transport, no
 * execution change.  DeepSeek never calls these.
 *
 * GDN first delivery: 24 contiguous value heads per rank, Q/K replicated.
 * The shader maps value head v to `qk_head = v % qk_heads`, so splitting
 * values [0,24)/[24,48) while replicating all 16 Q/K heads is correct;
 * splitting Q/K into two contiguous halves of eight would be WRONG (each
 * value half uses every Q/K head).  Second delivery (grouped, opt-in
 * later): rank 0 owns Q/K 0..7 and values {0..7,16..23,32..39} (v%16<8).
 *
 * QSA: 12 query heads + the matching KV head per rank (GQA groups).
 *
 * Alignment encoded by the audit: two 128-dim value heads make one 256-v
 * Q8_K block (keep head pairs together, preserve intra-pair order); each
 * 8-head Q/K span is 1024 values = 4 full Q8_K blocks; QSA local 3072 is
 * 12 Q8_K blocks and half of the Q5_K attn_output K. */
typedef struct {
    uint32_t value_begin; /* inclusive value-head index */
    uint32_t value_end;   /* exclusive */
    uint32_t qk_begin;    /* inclusive Q/K-head index (local view) */
    uint32_t qk_end;      /* exclusive */
    int qk_replicated;    /* 1 = full Q/K set present locally */
} ds4_qwen_gdn_head_part;

/* Contiguous first delivery.  world must be 2, rank 0/1, value_count even,
 * each half a multiple of 2 heads (one 256-v Q8_K block per pair). */
bool ds4_qwen_gdn_head_partition_contiguous(uint32_t rank, uint32_t world,
                                             uint32_t value_head_count,
                                             uint32_t qk_head_count,
                                             ds4_qwen_gdn_head_part *out);
/* Grouped second delivery: value ownership bitmask (bit v = rank owns
 * value head v), valid for value_head_count <= 64.  Rank 0 owns v%qk==q
 * for q in [0,qk/2), rank 1 the complement. */
bool ds4_qwen_gdn_value_mask_grouped(uint32_t rank, uint32_t world,
                                      uint32_t value_head_count,
                                      uint32_t qk_head_count,
                                      uint64_t *mask_out);

typedef struct {
    uint32_t q_begin;  /* inclusive query-head index */
    uint32_t q_end;    /* exclusive */
    uint32_t kv_head;  /* the single KV head owned by this rank */
} ds4_qwen_qsa_head_part;

/* world must be 2, rank 0/1; q_count even, kv_count == 2 for the frozen
 * profile (generic: q split contiguous halves, kv rank-th head). */
bool ds4_qwen_qsa_head_partition(uint32_t rank, uint32_t world,
                                 uint32_t q_head_count,
                                 uint32_t kv_head_count,
                                 ds4_qwen_qsa_head_part *out);

/* -------------------------------------------------------------------------
 * Qwen MTP predictor reference (plan_mtp.md §3).
 *
 * A standalone nextn block consumes the target's 10240-element post-FFN
 * residual R_i and the token embedding x_{i+1}, runs its own QSA attention,
 * HC mixers and Q8 shared/routed MoE, and predicts x_{i+2}.  It has no GDN
 * recurrence and no PLE.  This dimension-generic F32 oracle is the
 * correctness anchor for the Vulkan graph: it dequantizes GGUF rows on
 * demand (Q8_0/BF16/F32) so the full 3.84 GiB weight set is never
 * materialized, and its state carries only the predictor's own QSA/indexer
 * caches plus the committed length.
 * ------------------------------------------------------------------------- */

/* Same order as the loader spec table: changing it breaks callers. */
typedef enum {
    DS4_QWEN4EXP_MTP_TOKEN_EMBD = 0,
    DS4_QWEN4EXP_MTP_OUTPUT,
    DS4_QWEN4EXP_MTP_ATTN_K,
    DS4_QWEN4EXP_MTP_ATTN_K_NORM,
    DS4_QWEN4EXP_MTP_ATTN_OUTPUT,
    DS4_QWEN4EXP_MTP_ATTN_Q,
    DS4_QWEN4EXP_MTP_ATTN_Q_NORM,
    DS4_QWEN4EXP_MTP_ATTN_V,
    DS4_QWEN4EXP_MTP_FFN_DOWN_EXPS,
    DS4_QWEN4EXP_MTP_FFN_DOWN_SHEXP,
    DS4_QWEN4EXP_MTP_FFN_GATE_EXPS,
    DS4_QWEN4EXP_MTP_FFN_GATE_INP,
    DS4_QWEN4EXP_MTP_FFN_GATE_INP_SHEXP,
    DS4_QWEN4EXP_MTP_FFN_GATE_SHEXP,
    DS4_QWEN4EXP_MTP_FFN_UP_EXPS,
    DS4_QWEN4EXP_MTP_FFN_UP_SHEXP,
    DS4_QWEN4EXP_MTP_HC_ATTN_DOWN,
    DS4_QWEN4EXP_MTP_HC_ATTN_INJECT,
    DS4_QWEN4EXP_MTP_HC_ATTN_NORM,
    DS4_QWEN4EXP_MTP_HC_ATTN_UP,
    DS4_QWEN4EXP_MTP_HC_FFN_DOWN,
    DS4_QWEN4EXP_MTP_HC_FFN_INJECT,
    DS4_QWEN4EXP_MTP_HC_FFN_NORM,
    DS4_QWEN4EXP_MTP_HC_FFN_UP,
    DS4_QWEN4EXP_MTP_INDEXER_K_NORM,
    DS4_QWEN4EXP_MTP_INDEXER_K_PROJ,
    DS4_QWEN4EXP_MTP_INDEXER_Q_NORM,
    DS4_QWEN4EXP_MTP_INDEXER_Q_PROJ,
    DS4_QWEN4EXP_MTP_NEXTN_EH_PROJ,
    DS4_QWEN4EXP_MTP_NEXTN_ENORM,
    DS4_QWEN4EXP_MTP_NEXTN_HC_HEAD_DOWN,
    DS4_QWEN4EXP_MTP_NEXTN_HC_HEAD_NORM,
    DS4_QWEN4EXP_MTP_NEXTN_HC_HEAD_UP,
    DS4_QWEN4EXP_MTP_NEXTN_HNORM,
    DS4_QWEN4EXP_MTP_TENSOR_KIND_COUNT,
} ds4_qwen4exp_mtp_tensor_kind;

typedef enum {
    DS4_QWEN4EXP_MTP_DTYPE_Q8_0 = 0,
    DS4_QWEN4EXP_MTP_DTYPE_F32  = 1,
    DS4_QWEN4EXP_MTP_DTYPE_BF16 = 2,
} ds4_qwen4exp_mtp_dtype;

/* One raw GGUF tensor payload.  `bytes` must match the declared dtype and
 * the config dimensions exactly; the reference validates before use. */
typedef struct {
    const void *data;
    uint64_t    bytes;
    uint32_t    dtype;
} ds4_qwen4exp_mtp_tensor;

/* Predictor geometry.  ds4_qwen4exp_default_mtp_config() fills the frozen
 * Qwen3.8-Flash-Next values; tests may shrink them. */
typedef struct {
    uint32_t n_embd;
    uint32_t n_streams;
    uint32_t hc_low_rank;
    uint32_t n_vocab;

    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t head_dim;
    uint32_t rotary_dim;
    float    rope_freq_base;

    uint32_t n_indexer_head;
    uint32_t indexer_head_dim;
    uint32_t indexer_top_k;
    uint32_t indexer_compress_ratio;

    uint32_t n_expert;
    uint32_t n_expert_used;
    uint32_t n_expert_ff;
    uint32_t n_expert_shared_ff;

    uint32_t context_length; /* predictor cache capacity */
    float    eps;
} ds4_qwen4exp_mtp_config;

bool ds4_qwen4exp_default_mtp_config(ds4_qwen4exp_mtp_config *out);

/* Raw row decode and matvec oracle shared by the CPU predictor reference and
 * the fixed-input GPU parity tests.  `data`/`bytes` is one exact GGUF tensor
 * span; `dtype` is one of ds4_qwen4exp_mtp_dtype.  `rowbuf` must hold
 * `in_dim` floats and is caller-owned so hot loops never allocate. */
bool ds4_qwen4exp_mtp_row_f32(const void *data, uint64_t bytes,
                              uint32_t dtype, uint64_t row, uint32_t in_dim,
                              float *out);
bool ds4_qwen4exp_mtp_matvec_rows_f32(const void *data, uint64_t bytes,
                                      uint32_t dtype, uint64_t row0,
                                      uint64_t n_rows, uint32_t in_dim,
                                      const float *x, float *out,
                                      float *rowbuf);

/* Weighted RMSNorm oracle (weight may be NULL). */
bool ds4_qwen4exp_rms_norm_weight_f32(const float *x, const float *weight,
                                      uint32_t n, float eps, float *out);

/* Predictor session state: committed length, QSA K/V, raw indexer keys and
 * the selected-cell scratch.  Proposal-only rows are overwritten by the
 * next step because `position` must equal the committed length. */
typedef struct ds4_qwen4exp_mtp_state ds4_qwen4exp_mtp_state;

ds4_qwen4exp_mtp_state *ds4_qwen4exp_mtp_state_create(
        const ds4_qwen4exp_mtp_config *config);
void ds4_qwen4exp_mtp_state_free(ds4_qwen4exp_mtp_state *state);
void ds4_qwen4exp_mtp_state_reset(ds4_qwen4exp_mtp_state *state);
uint32_t ds4_qwen4exp_mtp_state_position(
        const ds4_qwen4exp_mtp_state *state);

/* One teacher-forced or recursive predictor step.
 *
 *   R          [n_streams * n_embd] target residual after trunk layer 47
 *   next_token embedding row of x_{position+1}, 0 <= next_token < n_vocab
 *   position   logical/RoPE index; must equal the committed state length
 *   out_logits [n_vocab] optional, x_{position+2} distribution
 *   out_streams [n_streams * n_embd] optional predictor feedback
 *
 * Returns false on malformed geometry, an out-of-capacity position or a
 * non-representable tensor payload.  The state advances only on success. */
bool ds4_qwen4exp_mtp_step_f32(
        const ds4_qwen4exp_mtp_config *config,
        const ds4_qwen4exp_mtp_tensor *tensors,
        ds4_qwen4exp_mtp_state *state,
        const float *R,
        uint32_t     next_token,
        uint32_t     position,
        float       *out_logits,
        float       *out_streams);

/* Greedy argmax with lowest-token-id tie break (plan_mtp.md §3 item 6). */
uint32_t ds4_qwen4exp_mtp_argmax(const float *logits, uint32_t n_vocab);

#endif /* DS4_QWEN4EXP_H */
