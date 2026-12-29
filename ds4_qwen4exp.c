#include "ds4_qwen4exp.h"
#include "ds4_iq_tables.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const ds4_qwen4exp_profile g_profile = {
    .n_layer = 48,
    .n_embd = 2560,
    .n_vocab = 248320,
    .context_length = UINT64_C(262144),
    .n_hc = 4,
    .hc_low_rank = 320,
    .n_expert = 512,
    .n_expert_used = 10,
    .n_expert_ff = 640,
    .n_expert_shared_ff = 640,
    .n_attention_head = 24,
    .n_attention_head_kv = 2,
    .attention_head_dim = 256,
    .attention_rotary_dim = 64,
    .full_attention_interval = 4,
    .n_recurrent_layers = 36,
    .ssm_conv_kernel = 4,
    .ssm_qk_head_count = 16,
    .ssm_value_head_count = 48,
    .ssm_state_size = 128,
    .ssm_time_step_rank = 48,
    .ssm_group_count = 16,
    .ssm_inner_size = 6144,
    .embedding_length_per_layer = 160,
    .n_indexer_head = 4,
    .indexer_head_dim = 128,
    .indexer_top_k = 2048,
    .indexer_compress_ratio = 4,
    /* The upstream config describes the PLE layer as 1-based; GGUF block
     * names use zero-based indexing, hence blk.1 here. */
    .ple_layer = 1,
    .ple_ngram_size = 3,
    .ple_heads_per_ngram = 8,
    .ple_conv_kernel = 4,
    .ple_conv_dilation = 3,
    .ple_eos_token_id = 248044,
};

const ds4_qwen4exp_profile *ds4_qwen4exp_default_profile(void) {
    return &g_profile;
}

bool ds4_qwen4exp_architecture_matches(const char *arch, size_t len) {
    static const char *const aliases[] = {
        "qwen4_exp",
        "qwen4exp",
        "qwen4_exp_text",
    };

    if (!arch) return false;
    for (size_t i = 0; i < sizeof(aliases) / sizeof(aliases[0]); i++) {
        const size_t alias_len = strlen(aliases[i]);
        if (len == alias_len && memcmp(arch, aliases[i], alias_len) == 0) {
            return true;
        }
    }
    return false;
}

bool ds4_qwen4exp_default_state_config(
        uint32_t context_length,
        ds4_qwen4exp_state_config *out) {
    const ds4_qwen4exp_profile *p = ds4_qwen4exp_default_profile();
    if (!out || context_length == 0 || p->full_attention_interval == 0 ||
        p->n_recurrent_layers == 0 || p->ssm_qk_head_count == 0 ||
        p->ssm_value_head_count == 0 || p->ssm_state_size == 0 ||
        p->ssm_conv_kernel < 2 || p->ssm_inner_size == 0 ||
        p->n_hc == 0 || p->n_embd == 0 || p->n_indexer_head == 0 ||
        p->indexer_head_dim == 0 || p->ple_ngram_size < 2 ||
        p->ple_heads_per_ngram == 0 || p->ple_conv_kernel < 2 ||
        p->ple_conv_dilation == 0) {
        return false;
    }

    const uint64_t qk_channels =
            (uint64_t)p->ssm_qk_head_count * p->ssm_state_size;
    const uint64_t value_channels =
            (uint64_t)p->ssm_value_head_count * p->ssm_state_size;
    const uint64_t qkv_channels = 2u * qk_channels + value_channels;
    const uint64_t hc_channels = (uint64_t)p->n_hc * p->n_embd;
    const uint64_t ple_history =
            (uint64_t)(p->ple_conv_kernel - 1u) * p->ple_conv_dilation;
    const uint64_t qsa_layers =
            ((uint64_t)p->n_layer + p->full_attention_interval - 1u) /
            p->full_attention_interval;
    if (value_channels != p->ssm_inner_size ||
        qkv_channels > UINT32_MAX || hc_channels > UINT32_MAX ||
        ple_history > UINT32_MAX || qsa_layers > UINT32_MAX) {
        return false;
    }

    memset(out, 0, sizeof(*out));
    out->context_length = context_length;
    out->n_gdn_layers = p->n_recurrent_layers;
    out->gdn_heads = p->ssm_value_head_count;
    out->gdn_key_dim = p->ssm_state_size;
    out->gdn_value_dim = p->ssm_state_size;
    out->gdn_conv_channels = (uint32_t)qkv_channels;
    out->gdn_conv_history_tokens = p->ssm_conv_kernel - 1u;
    out->n_qsa_layers = (uint32_t)qsa_layers;
    out->qsa_key_dim = p->indexer_head_dim;
    out->qsa_cache_capacity = context_length;
    out->ple_ngram_size = p->ple_ngram_size;
    out->ple_heads_per_ngram = p->ple_heads_per_ngram;
    out->ple_conv_channels = (uint32_t)hc_channels;
    out->ple_conv_history_tokens = (uint32_t)ple_history;
    out->ple_eos_token_id = p->ple_eos_token_id;
    return true;
}

bool ds4_qwen4exp_matmul_f32(
        const float *input,
        uint32_t     n_tokens,
        uint32_t     input_dim,
        const float *weight,
        uint32_t     output_dim,
        float       *output) {
    if ((!input && n_tokens != 0) || input_dim == 0 ||
        (!weight && output_dim != 0) || output_dim == 0 ||
        (!output && n_tokens != 0)) {
        return false;
    }
    if ((uint64_t)n_tokens * input_dim > SIZE_MAX / sizeof(float) ||
        (uint64_t)output_dim * input_dim > SIZE_MAX / sizeof(float) ||
        (uint64_t)n_tokens * output_dim > SIZE_MAX / sizeof(float)) {
        return false;
    }

    for (uint32_t token = 0; token < n_tokens; token++) {
        const float *x = input + (uint64_t)token * input_dim;
        float *y = output + (uint64_t)token * output_dim;
        for (uint32_t row = 0; row < output_dim; row++) {
            const float *w = weight + (uint64_t)row * input_dim;
            double sum = 0.0;
            for (uint32_t col = 0; col < input_dim; col++) {
                sum += (double)w[col] * x[col];
            }
            y[row] = (float)sum;
        }
    }
    return true;
}

bool ds4_qwen4exp_ple_hash_rows(
        const uint32_t *tokens,
        uint32_t        n_tokens,
        uint32_t        eos_token,
        uint32_t        ngram_size,
        uint32_t        heads_per_ngram,
        const uint64_t  *multipliers,
        const uint64_t  *head_offsets,
        const uint64_t  *head_vocab_sizes,
        int32_t         *rows) {
    if ((!tokens && n_tokens != 0) || !multipliers || !head_offsets ||
        !head_vocab_sizes || (!rows && n_tokens != 0) ||
        ngram_size < 2 || ngram_size > 32 || heads_per_ngram == 0) {
        return false;
    }

    const uint64_t n_heads = (uint64_t)(ngram_size - 1u) * heads_per_ngram;
    if (n_heads > 1024u) return false;
    for (uint64_t h = 0; h < n_heads; h++) {
        if (head_vocab_sizes[h] == 0 ||
            head_offsets[h] > UINT64_MAX - head_vocab_sizes[h] ||
            head_offsets[h] + head_vocab_sizes[h] > (uint64_t)INT32_MAX + 1u) {
            return false;
        }
    }

    for (uint32_t i = 0; i < n_tokens; i++) {
        uint32_t context[32] = {0};
        context[0] = tokens[i];
        bool cut = false;
        for (uint32_t s = 1; s < ngram_size; s++) {
            if (cut || s > i) {
                context[s] = eos_token;
            } else {
                context[s] = tokens[i - s];
            }
            if (context[s] == eos_token) cut = true;
        }

        for (uint32_t n = 2; n <= ngram_size; n++) {
            uint64_t mixed = (uint64_t)context[0] * multipliers[0];
            for (uint32_t j = 1; j < n; j++) {
                mixed ^= (uint64_t)context[j] * multipliers[j];
            }
            const uint32_t head_base = (n - 2u) * heads_per_ngram;
            for (uint32_t g = 0; g < heads_per_ngram; g++) {
                const uint32_t h = head_base + g;
                const uint64_t row = mixed % head_vocab_sizes[h] + head_offsets[h];
                rows[(uint64_t)i * n_heads + h] = (int32_t)row;
            }
        }
    }
    return true;
}

static float qwen4exp_sigmoid(float x) {
    if (x >= 0.0f) {
        const float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = expf(x);
    return e / (1.0f + e);
}

static bool qwen4exp_hc_layout_valid(
        uint32_t n_tokens,
        uint32_t n_streams,
        uint32_t hidden,
        uint32_t low_rank,
        float eps) {
    if (n_streams == 0 || n_streams > 16 || hidden == 0 || low_rank == 0 ||
        !isfinite(eps) || eps < 0.0f) {
        return false;
    }
    if ((uint64_t)n_streams > SIZE_MAX / hidden) return false;
    const uint64_t hc_dim = (uint64_t)n_streams * hidden;
    if (hc_dim > SIZE_MAX / sizeof(float) ||
        (uint64_t)n_tokens > SIZE_MAX / hc_dim ||
        (uint64_t)n_tokens > SIZE_MAX / hidden ||
        (uint64_t)n_tokens > SIZE_MAX / n_streams ||
        (uint64_t)low_rank > SIZE_MAX / hc_dim) {
        return false;
    }
    return true;
}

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
        float       *inject_out) {
    if (!qwen4exp_hc_layout_valid(n_tokens, n_streams, hidden, low_rank, eps) ||
        (!residual && n_tokens != 0) || !norm || !down || !up ||
        (!mixed && n_tokens != 0) || (inject && !inject_out && n_tokens != 0)) {
        return false;
    }

    const uint64_t hc_dim = (uint64_t)n_streams * hidden;
    float *xn = NULL;
    float *lo = NULL;
    if (hc_dim != 0) xn = (float *)malloc((size_t)hc_dim * sizeof(*xn));
    if (low_rank != 0) lo = (float *)malloc((size_t)low_rank * sizeof(*lo));
    if (!xn || !lo) {
        free(xn);
        free(lo);
        return false;
    }

    for (uint32_t token = 0; token < n_tokens; token++) {
        const float *x = residual + (uint64_t)token * hc_dim;

        /* ggml_rms_norm is applied while the state still has shape
         * [hidden, streams, tokens], so each stream gets its own RMS. */
        for (uint32_t stream = 0; stream < n_streams; stream++) {
            const float *src = x + (uint64_t)stream * hidden;
            float *dst = xn + (uint64_t)stream * hidden;
            double sum = 0.0;
            for (uint32_t d = 0; d < hidden; d++) {
                sum += (double)src[d] * src[d];
            }
            const float inv = 1.0f / sqrtf((float)(sum / hidden) + eps);
            for (uint32_t d = 0; d < hidden; d++) {
                const uint64_t i = (uint64_t)stream * hidden + d;
                dst[d] = src[d] * inv * norm[i];
            }
        }

        /* down -> SiLU(/n_streams).  Matrix rows are output rows. */
        for (uint32_t k = 0; k < low_rank; k++) {
            const float *row = down + (uint64_t)k * hc_dim;
            float z = 0.0f;
            for (uint64_t i = 0; i < hc_dim; i++) z += row[i] * xn[i];
            z /= (float)n_streams;
            lo[k] = z / (1.0f + expf(-z));
        }

        /* The gate is per residual stream and hidden channel. */
        float *mixed_token = mixed + (uint64_t)token * hidden;
        for (uint32_t d = 0; d < hidden; d++) {
            float sum = 0.0f;
            for (uint32_t stream = 0; stream < n_streams; stream++) {
                const uint64_t o = (uint64_t)stream * hidden + d;
                const float *row = up + o * low_rank;
                float z = 0.0f;
                for (uint32_t k = 0; k < low_rank; k++) z += row[k] * lo[k];
                sum += xn[o] * qwen4exp_sigmoid(z);
            }
            mixed_token[d] = sum / (float)n_streams;
        }

        if (inject) {
            float *inject_token = inject_out + (uint64_t)token * n_streams;
            for (uint32_t stream = 0; stream < n_streams; stream++) {
                const float *row = inject + (uint64_t)stream * hc_dim;
                float z = 0.0f;
                for (uint64_t i = 0; i < hc_dim; i++) z += row[i] * xn[i];
                inject_token[stream] = z;
            }
        }
    }

    free(xn);
    free(lo);
    return true;
}

bool ds4_qwen4exp_hc_combine_f32(
        const float *residual,
        const float *block_out,
        const float *inject,
        uint32_t     n_tokens,
        uint32_t     n_streams,
        uint32_t     hidden,
        float       *out) {
    if (!qwen4exp_hc_layout_valid(n_tokens, n_streams, hidden, 1, 0.0f) ||
        (!residual && n_tokens != 0) || (!block_out && n_tokens != 0) ||
        (!inject && n_tokens != 0) || (!out && n_tokens != 0)) {
        return false;
    }

    const uint64_t hc_dim = (uint64_t)n_streams * hidden;
    for (uint32_t token = 0; token < n_tokens; token++) {
        const float *r = residual + (uint64_t)token * hc_dim;
        const float *b = block_out + (uint64_t)token * hidden;
        const float *w = inject + (uint64_t)token * n_streams;
        float *dst = out + (uint64_t)token * hc_dim;
        for (uint32_t stream = 0; stream < n_streams; stream++) {
            const float scale = 2.0f * qwen4exp_sigmoid(w[stream] / n_streams);
            for (uint32_t d = 0; d < hidden; d++) {
                const uint64_t i = (uint64_t)stream * hidden + d;
                dst[i] = r[i] + b[d] * scale;
            }
        }
    }
    return true;
}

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
        float       *logits) {
    if (n_vocab == 0 || (!hidden_out && n_tokens != 0) ||
        (!logits && n_tokens != 0) ||
        (uint64_t)n_tokens * n_vocab > SIZE_MAX / sizeof(float)) {
        return false;
    }
    if (!ds4_qwen4exp_hc_mix_f32(residual, n_tokens, n_streams, hidden,
                                 norm, down, up, NULL, low_rank, eps,
                                 hidden_out, NULL)) {
        return false;
    }
    return ds4_qwen4exp_matmul_f32(hidden_out, n_tokens, hidden,
                                   output_weight, n_vocab, logits);
}

static float qwen4exp_silu(float x) {
    if (x >= 0.0f) {
        return x / (1.0f + expf(-x));
    }
    const float e = expf(x);
    return x * e / (1.0f + e);
}

static bool qwen4exp_moe_shape_valid(
        uint32_t n_tokens, uint32_t hidden, uint32_t n_experts,
        uint32_t top_k, uint32_t expert_ff, uint32_t shared_ff,
        float expert_weight_scale) {
    if (hidden == 0 || n_experts == 0 || n_experts > 4096 || top_k == 0 ||
        top_k > n_experts || expert_ff == 0 ||
        !isfinite(expert_weight_scale)) {
        return false;
    }
    if ((uint64_t)n_tokens > SIZE_MAX / hidden ||
        (uint64_t)n_tokens > SIZE_MAX / n_experts ||
        (uint64_t)n_experts > SIZE_MAX / expert_ff ||
        (uint64_t)n_experts * expert_ff > SIZE_MAX / hidden ||
        (uint64_t)n_experts * hidden > SIZE_MAX / expert_ff ||
        (shared_ff > 0 && ((uint64_t)shared_ff > SIZE_MAX / hidden ||
                           (uint64_t)hidden > SIZE_MAX / shared_ff))) {
        return false;
    }
    return true;
}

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
        float       *out) {
    if (!qwen4exp_moe_shape_valid(n_tokens, hidden, n_experts, top_k,
                                 expert_ff, shared_ff, expert_weight_scale) ||
        (!hidden_in && n_tokens != 0) ||
        (!router_logits && n_tokens != 0) ||
        (!out && n_tokens != 0) || !gate_experts || !up_experts ||
        !down_experts) {
        return false;
    }

    const bool has_shared = shared_ff != 0;
    if (has_shared != (shared_router && shared_gate && shared_up && shared_down)) {
        return false;
    }

    uint32_t *selected = (uint32_t *)malloc((size_t)top_k * sizeof(*selected));
    float *route_weight = (float *)malloc((size_t)top_k * sizeof(*route_weight));
    float *gate = (float *)malloc((size_t)expert_ff * sizeof(*gate));
    float *up = (float *)malloc((size_t)expert_ff * sizeof(*up));
    float *shared_gate_value = has_shared
        ? (float *)malloc((size_t)shared_ff * sizeof(*shared_gate_value)) : NULL;
    float *shared_up_value = has_shared
        ? (float *)malloc((size_t)shared_ff * sizeof(*shared_up_value)) : NULL;
    if (!selected || !route_weight || !gate || !up ||
        (has_shared && (!shared_gate_value || !shared_up_value))) {
        free(selected);
        free(route_weight);
        free(gate);
        free(up);
        free(shared_gate_value);
        free(shared_up_value);
        return false;
    }

    for (uint32_t token = 0; token < n_tokens; token++) {
        const float *x = hidden_in + (uint64_t)token * hidden;
        const float *logits = router_logits + (uint64_t)token * n_experts;
        float *dst = out + (uint64_t)token * hidden;
        for (uint32_t d = 0; d < hidden; d++) dst[d] = 0.0f;

        /* Select without qsort so the tie-break is explicit and stable. */
        for (uint32_t slot = 0; slot < top_k; slot++) {
            uint32_t best = n_experts;
            float best_score = -INFINITY;
            for (uint32_t expert = 0; expert < n_experts; expert++) {
                const float score = logits[expert];
                if (!isfinite(score)) {
                    free(selected);
                    free(route_weight);
                    free(gate);
                    free(up);
                    free(shared_gate_value);
                    free(shared_up_value);
                    return false;
                }
                bool already = false;
                for (uint32_t prior = 0; prior < slot; prior++) {
                    already |= selected[prior] == expert;
                }
                if (already) continue;
                if (best == n_experts || score > best_score ||
                    (score == best_score && expert < best)) {
                    best = expert;
                    best_score = score;
                }
            }
            if (best == n_experts) {
                free(selected);
                free(route_weight);
                free(gate);
                free(up);
                free(shared_gate_value);
                free(shared_up_value);
                return false;
            }
            selected[slot] = best;
        }

        float max_score = logits[selected[0]];
        for (uint32_t slot = 1; slot < top_k; slot++) {
            if (logits[selected[slot]] > max_score) {
                max_score = logits[selected[slot]];
            }
        }
        float route_sum = 0.0f;
        for (uint32_t slot = 0; slot < top_k; slot++) {
            route_weight[slot] = expf(logits[selected[slot]] - max_score);
            route_sum += route_weight[slot];
        }
        if (!isfinite(route_sum) || route_sum <= 0.0f) {
            free(selected);
            free(route_weight);
            free(gate);
            free(up);
            free(shared_gate_value);
            free(shared_up_value);
            return false;
        }
        for (uint32_t slot = 0; slot < top_k; slot++) {
            route_weight[slot] /= route_sum;
        }

        for (uint32_t slot = 0; slot < top_k; slot++) {
            const uint32_t expert = selected[slot];
            const uint64_t expert_base = (uint64_t)expert * expert_ff * hidden;
            const float *gate_matrix = gate_experts + expert_base;
            const float *up_matrix = up_experts + expert_base;
            for (uint32_t j = 0; j < expert_ff; j++) {
                const float *gate_row = gate_matrix + (uint64_t)j * hidden;
                const float *up_row = up_matrix + (uint64_t)j * hidden;
                float gate_sum = 0.0f;
                float up_sum = 0.0f;
                for (uint32_t d = 0; d < hidden; d++) {
                    gate_sum += gate_row[d] * x[d];
                    up_sum += up_row[d] * x[d];
                }
                gate[j] = qwen4exp_silu(gate_sum);
                up[j] = up_sum;
            }

            const float weight = route_weight[slot] * expert_weight_scale;
            const float *down_matrix = down_experts +
                (uint64_t)expert * hidden * expert_ff;
            for (uint32_t d = 0; d < hidden; d++) {
                const float *down_row = down_matrix + (uint64_t)d * expert_ff;
                float sum = 0.0f;
                for (uint32_t j = 0; j < expert_ff; j++) {
                    sum += down_row[j] * gate[j] * up[j];
                }
                dst[d] += weight * sum;
            }
        }

        if (has_shared) {
            float shared_logit = 0.0f;
            for (uint32_t d = 0; d < hidden; d++) {
                shared_logit += shared_router[d] * x[d];
            }
            const float shared_weight = qwen4exp_sigmoid(shared_logit);
            for (uint32_t j = 0; j < shared_ff; j++) {
                const float *gate_row = shared_gate + (uint64_t)j * hidden;
                const float *up_row = shared_up + (uint64_t)j * hidden;
                float gate_sum = 0.0f;
                float up_sum = 0.0f;
                for (uint32_t d = 0; d < hidden; d++) {
                    gate_sum += gate_row[d] * x[d];
                    up_sum += up_row[d] * x[d];
                }
                shared_gate_value[j] = qwen4exp_silu(gate_sum);
                shared_up_value[j] = up_sum;
            }
            for (uint32_t d = 0; d < hidden; d++) {
                const float *down_row = shared_down + (uint64_t)d * shared_ff;
                float sum = 0.0f;
                for (uint32_t j = 0; j < shared_ff; j++) {
                    sum += down_row[j] * shared_gate_value[j] * shared_up_value[j];
                }
                dst[d] += shared_weight * sum;
            }
        }
    }

    free(selected);
    free(route_weight);
    free(gate);
    free(up);
    free(shared_gate_value);
    free(shared_up_value);
    return true;
}

static bool qwen4exp_qsa_shape_valid(
        uint32_t n_query_tokens, uint32_t n_query_heads, uint32_t n_kv,
        uint32_t n_blocks, uint32_t compress_ratio, uint32_t key_dim,
        uint32_t top_k) {
    if (n_query_tokens == 0 || n_query_heads == 0 || n_query_heads > 64 ||
        n_kv == 0 || n_blocks == 0 || compress_ratio == 0 || key_dim == 0 ||
        top_k == 0 || (uint64_t)n_query_heads * key_dim > SIZE_MAX / sizeof(float) ||
        (uint64_t)n_query_tokens > SIZE_MAX / n_kv ||
        (uint64_t)n_query_tokens > SIZE_MAX / n_query_heads ||
        (uint64_t)n_kv > SIZE_MAX / key_dim ||
        (uint64_t)n_blocks > SIZE_MAX / key_dim ||
        (uint64_t)n_query_heads * key_dim > SIZE_MAX / sizeof(float) ||
        (uint64_t)n_kv * key_dim > SIZE_MAX / sizeof(float) ||
        (uint64_t)n_blocks * key_dim > SIZE_MAX / sizeof(float)) {
        return false;
    }
    return true;
}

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
        uint32_t    *selected_cells) {
    if (!qwen4exp_qsa_shape_valid(n_query_tokens, n_query_heads, n_kv,
                                 n_blocks, compress_ratio, key_dim, top_k) ||
        !query || !keys || !cell_block || !selected_cells) {
        return false;
    }

    const uint64_t width64 = (uint64_t)top_k + compress_ratio - 1u;
    const uint32_t width = width64 < n_kv ? (uint32_t)width64 : n_kv;
    const uint64_t pooled_elements = (uint64_t)n_blocks * key_dim;
    if (width64 > SIZE_MAX / sizeof(selected_cells[0]) ||
        (uint64_t)n_query_tokens * width >
            SIZE_MAX / sizeof(selected_cells[0])) {
        return false;
    }

    float *pooled = (float *)calloc((size_t)pooled_elements, sizeof(*pooled));
    uint32_t *counts = (uint32_t *)calloc((size_t)n_blocks, sizeof(*counts));
    float *cell_scores = (float *)malloc((size_t)n_kv * sizeof(*cell_scores));
    uint8_t *used = (uint8_t *)calloc((size_t)n_kv, sizeof(*used));
    if (!pooled || !counts || !cell_scores || !used) {
        free(pooled);
        free(counts);
        free(cell_scores);
        free(used);
        return false;
    }

    for (uint32_t cell = 0; cell < n_kv; cell++) {
        const uint32_t block = cell_block[cell];
        if (block >= n_blocks) {
            free(pooled);
            free(counts);
            free(cell_scores);
            free(used);
            return false;
        }
        counts[block]++;
        const float *src = keys + (uint64_t)cell * key_dim;
        float *dst = pooled + (uint64_t)block * key_dim;
        for (uint32_t d = 0; d < key_dim; d++) {
            if (!isfinite(src[d])) {
                free(pooled);
                free(counts);
                free(cell_scores);
                free(used);
                return false;
            }
            dst[d] += src[d];
        }
    }
    for (uint32_t block = 0; block < n_blocks; block++) {
        if (counts[block] == 0) {
            free(pooled);
            free(counts);
            free(cell_scores);
            free(used);
            return false;
        }
        const float inv = 1.0f / (float)counts[block];
        for (uint32_t d = 0; d < key_dim; d++) {
            pooled[(uint64_t)block * key_dim + d] *= inv;
        }
    }

    for (uint32_t token = 0; token < n_query_tokens; token++) {
        const float *q = query + (uint64_t)token * n_query_heads * key_dim;
        for (uint32_t cell = 0; cell < n_kv; cell++) {
            const uint32_t block = cell_block[cell];
            const float *p = pooled + (uint64_t)block * key_dim;
            float score = 0.0f;
            for (uint32_t head = 0; head < n_query_heads; head++) {
                const float *qh = q + (uint64_t)head * key_dim;
                float dot = 0.0f;
                for (uint32_t d = 0; d < key_dim; d++) {
                    if (!isfinite(qh[d])) {
                        free(pooled);
                        free(counts);
                        free(cell_scores);
                        free(used);
                        return false;
                    }
                    dot += qh[d] * p[d];
                }
                if (dot > 0.0f) score += dot;
            }
            if (bias) {
                const float b = bias[(uint64_t)token * n_kv + cell];
                if (isnan(b)) {
                    free(pooled);
                    free(counts);
                    free(cell_scores);
                    free(used);
                    return false;
                }
                score += b;
            }
            cell_scores[cell] = score;
            used[cell] = 0;
        }

        for (uint32_t slot = 0; slot < width; slot++) {
            uint32_t best = n_kv;
            float best_score = -INFINITY;
            for (uint32_t cell = 0; cell < n_kv; cell++) {
                if (used[cell]) continue;
                const float score = cell_scores[cell];
                if (best == n_kv || score > best_score ||
                    (score == best_score && cell < best)) {
                    best = cell;
                    best_score = score;
                }
            }
            if (best == n_kv) {
                free(pooled);
                free(counts);
                free(cell_scores);
                free(used);
                return false;
            }
            used[best] = 1;
            selected_cells[(uint64_t)token * width + slot] = best;
        }
    }

    free(pooled);
    free(counts);
    free(cell_scores);
    free(used);
    return true;
}

typedef struct {
    uint16_t d;
    uint8_t  qs[16];
} qwen4exp_block_iq4_nl;

typedef char qwen4exp_iq4_nl_size_check[
    (sizeof(qwen4exp_block_iq4_nl) == 18) ? 1 : -1];

static float qwen4exp_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t bits;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03ffu;
            bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }

    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

bool ds4_qwen4exp_ple_gather_iq4_nl_f32(
        const void    *table,
        uint64_t       table_bytes,
        uint64_t       table_rows,
        const int32_t *row_ids,
        uint32_t       n_tokens,
        uint32_t       n_heads,
        uint32_t       row_dim,
        float         *out) {
    if (!table || !row_ids || !out || n_heads == 0 || row_dim == 0 ||
        (row_dim % 32u) != 0) {
        return false;
    }
    const uint64_t row_bytes = (uint64_t)(row_dim / 32u) * 18u;
    const uint64_t lookups = (uint64_t)n_tokens * n_heads;
    if (table_rows > UINT64_MAX / row_bytes ||
        table_rows * row_bytes > table_bytes ||
        lookups > SIZE_MAX / sizeof(row_ids[0]) ||
        lookups > SIZE_MAX / row_dim ||
        lookups * row_dim > SIZE_MAX / sizeof(float)) {
        return false;
    }

    const uint8_t *base = (const uint8_t *)table;
    for (uint32_t token = 0; token < n_tokens; token++) {
        for (uint32_t head = 0; head < n_heads; head++) {
            const uint64_t lookup = (uint64_t)token * n_heads + head;
            const int32_t id = row_ids[lookup];
            if (id < 0 || (uint64_t)id >= table_rows) return false;

            const uint8_t *row = base + (uint64_t)id * row_bytes;
            float *dst = out + lookup * row_dim;
            for (uint32_t block = 0; block < row_dim / 32u; block++) {
                const qwen4exp_block_iq4_nl *q =
                    (const qwen4exp_block_iq4_nl *)(row + block * 18u);
                const float d = qwen4exp_f16_to_f32(q->d);
                for (uint32_t byte = 0; byte < 16u; byte++) {
                    const uint8_t packed = q->qs[byte];
                    dst[block * 32u + 2u * byte + 0u] =
                        d * (float)kvalues_iq4nl[packed & 0x0fu];
                    dst[block * 32u + 2u * byte + 1u] =
                        d * (float)kvalues_iq4nl[packed >> 4];
                }
            }
        }
    }
    return true;
}

static void qwen4exp_matvec_f32(float *out, const float *matrix,
                                const float *x, uint32_t in_dim,
                                uint32_t out_dim) {
    for (uint32_t row = 0; row < out_dim; row++) {
        const float *w = matrix + (uint64_t)row * in_dim;
        float sum = 0.0f;
        for (uint32_t i = 0; i < in_dim; i++) sum += w[i] * x[i];
        out[row] = sum;
    }
}

static void qwen4exp_grouped_norm_f32(
        float *out, const float *x, const float *weight,
        uint32_t n_streams, uint32_t hidden, float eps) {
    for (uint32_t stream = 0; stream < n_streams; stream++) {
        const uint64_t base = (uint64_t)stream * hidden;
        double sum = 0.0;
        for (uint32_t d = 0; d < hidden; d++) {
            sum += (double)x[base + d] * x[base + d];
        }
        const float inv = 1.0f / sqrtf((float)(sum / hidden) + eps);
        for (uint32_t d = 0; d < hidden; d++) {
            out[base + d] = x[base + d] * inv * weight[base + d];
        }
    }
}

static bool qwen4exp_ple_shape_valid(
        uint32_t n_tokens, uint32_t n_streams, uint32_t hidden_dim,
        uint32_t n_heads, uint32_t row_dim, uint32_t conv_kernel,
        uint32_t dilation, uint32_t history_tokens, float eps) {
    if (n_streams == 0 || n_streams > 16 || hidden_dim == 0 ||
        n_heads == 0 || row_dim == 0 || conv_kernel == 0 ||
        conv_kernel > 32 || dilation == 0 || dilation > 32 ||
        !isfinite(eps) || eps < 0.0f ||
        (uint64_t)n_heads * row_dim != hidden_dim) {
        return false;
    }
    const uint64_t hc_dim = (uint64_t)n_streams * hidden_dim;
    const uint64_t hist = (uint64_t)(conv_kernel - 1u) * dilation;
    if (history_tokens > hist || hc_dim > SIZE_MAX / sizeof(float)) {
        return false;
    }
    const uint64_t hc_bytes = hc_dim * sizeof(float);
    if ((uint64_t)n_tokens > SIZE_MAX / hc_bytes ||
        (uint64_t)n_tokens > SIZE_MAX / hidden_dim / sizeof(float) ||
        (uint64_t)n_heads * row_dim > SIZE_MAX / sizeof(float) ||
        hist > UINT64_MAX - n_tokens ||
        hist + n_tokens > SIZE_MAX / hc_bytes) {
        return false;
    }
    return true;
}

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
        float       *out) {
    if (!qwen4exp_ple_shape_valid(n_tokens, n_streams, hidden_dim,
                                 n_heads, row_dim, conv_kernel, dilation,
                                 history_tokens, eps) ||
        (!hidden && n_tokens != 0) || (!gathered_rows && n_tokens != 0) ||
        !ple_key || !ple_value || !norm_key || !norm_query || !norm_conv ||
        !conv1d || (!history && history_tokens != 0) ||
        (!out && n_tokens != 0)) {
        return false;
    }

    const uint64_t hc_dim = (uint64_t)n_streams * hidden_dim;
    const uint64_t hist = (uint64_t)(conv_kernel - 1u) * dilation;
    if (history_out && hist > SIZE_MAX / hc_dim) return false;

    float *key = (float *)malloc((size_t)hc_dim * sizeof(*key));
    float *query = (float *)malloc((size_t)hc_dim * sizeof(*query));
    float *value = (float *)malloc((size_t)hidden_dim * sizeof(*value));
    float *gated = (float *)malloc((size_t)hc_dim * sizeof(*gated));
    float *normalized = (float *)malloc((size_t)hc_dim * sizeof(*normalized));
    const uint64_t conv_len = hist + n_tokens;
    float *conv_input = (float *)calloc((size_t)conv_len * hc_dim,
                                        sizeof(*conv_input));
    if (!key || !query || !value || !gated || !normalized || !conv_input) {
        free(key);
        free(query);
        free(value);
        free(gated);
        free(normalized);
        free(conv_input);
        return false;
    }

    if (history_tokens != 0) {
        memcpy(conv_input + (hist - history_tokens) * hc_dim,
               history,
               (size_t)history_tokens * hc_dim * sizeof(*history));
    }

    for (uint32_t token = 0; token < n_tokens; token++) {
        const float *rows = gathered_rows + (uint64_t)token * hidden_dim;
        const float *x = hidden + (uint64_t)token * hc_dim;
        qwen4exp_matvec_f32(key, ple_key, rows, hidden_dim,
                            (uint32_t)hc_dim);
        qwen4exp_grouped_norm_f32(key, key, norm_key,
                                  n_streams, hidden_dim, eps);

        qwen4exp_grouped_norm_f32(query, x, norm_query,
                                  n_streams, hidden_dim, eps);
        qwen4exp_matvec_f32(value, ple_value, rows, hidden_dim, hidden_dim);

        float gates[16];
        for (uint32_t stream = 0; stream < n_streams; stream++) {
            const uint64_t base = (uint64_t)stream * hidden_dim;
            float score = 0.0f;
            for (uint32_t d = 0; d < hidden_dim; d++) {
                score += key[base + d] * query[base + d];
            }
            score /= sqrtf((float)hidden_dim);
            const float mag = sqrtf(fmaxf(fabsf(score), 1.0e-6f));
            const float signed_mag = score > 0.0f ? mag : score < 0.0f ? -mag : 0.0f;
            gates[stream] = qwen4exp_sigmoid(signed_mag);
            for (uint32_t d = 0; d < hidden_dim; d++) {
                gated[base + d] = value[d] * gates[stream];
            }
        }

        qwen4exp_grouped_norm_f32(normalized, gated, norm_conv,
                                  n_streams, hidden_dim, eps);
        memcpy(conv_input + (hist + token) * hc_dim,
               normalized, (size_t)hc_dim * sizeof(*normalized));

        float *dst = out + (uint64_t)token * hc_dim;
        for (uint32_t stream = 0; stream < n_streams; stream++) {
            const uint64_t base = (uint64_t)stream * hidden_dim;
            for (uint32_t d = 0; d < hidden_dim; d++) {
                float conv = 0.0f;
                const uint64_t channel = base + d;
                for (uint32_t k = 0; k < conv_kernel; k++) {
                    const int64_t source = (int64_t)hist + token -
                        (int64_t)(conv_kernel - 1u - k) * dilation;
                    if (source >= 0) {
                        conv += conv1d[(uint64_t)d * conv_kernel + k] *
                            conv_input[(uint64_t)source * hc_dim + channel];
                    }
                }
                const float silu = conv / (1.0f + expf(-conv));
                dst[channel] = x[channel] + gated[channel] + silu;
            }
        }
    }

    if (history_out) {
        if (n_tokens >= hist) {
            memcpy(history_out,
                   conv_input + (uint64_t)n_tokens * hc_dim,
                   (size_t)hist * hc_dim * sizeof(*history_out));
        } else {
            const uint64_t start = hist + n_tokens - hist;
            memcpy(history_out,
                   conv_input + start * hc_dim,
                   (size_t)hist * hc_dim * sizeof(*history_out));
        }
    }

    free(key);
    free(query);
    free(value);
    free(gated);
    free(normalized);
    free(conv_input);
    return true;
}

static bool qwen4exp_gdn_grouped_shape_valid(
        uint32_t n_tokens, uint32_t qk_heads, uint32_t value_heads,
        uint32_t key_dim, uint32_t value_dim, float eps) {
    if (qk_heads == 0 || qk_heads > 256 || value_heads == 0 ||
        value_heads > 256 || value_heads % qk_heads != 0 || key_dim == 0 ||
        value_dim == 0 || !isfinite(eps) || eps < 0.0f) return false;
    if ((uint64_t)qk_heads > SIZE_MAX / key_dim ||
        (uint64_t)value_heads > SIZE_MAX / value_dim ||
        (uint64_t)value_heads > SIZE_MAX / key_dim) return false;
    const uint64_t head_key = (uint64_t)qk_heads * key_dim;
    const uint64_t head_value = (uint64_t)value_heads * value_dim;
    const uint64_t state_rows = (uint64_t)value_heads * key_dim;
    if (state_rows > SIZE_MAX / value_dim) return false;
    const uint64_t state_elements = state_rows * value_dim;
    return head_key <= SIZE_MAX / sizeof(float) &&
           head_value <= SIZE_MAX / sizeof(float) &&
           state_elements <= SIZE_MAX / sizeof(float) &&
           (uint64_t)n_tokens <= SIZE_MAX / head_key &&
           (uint64_t)n_tokens <= SIZE_MAX / head_value &&
           (uint64_t)n_tokens <= SIZE_MAX / value_heads &&
           (uint64_t)n_tokens * head_key <= SIZE_MAX / sizeof(float) &&
           (uint64_t)n_tokens * head_value <= SIZE_MAX / sizeof(float) &&
           (uint64_t)n_tokens * value_heads <= SIZE_MAX / sizeof(float);
}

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
        float       *out) {
    if (!qwen4exp_gdn_grouped_shape_valid(
                n_tokens, qk_heads, value_heads, key_dim, value_dim, eps) ||
        (!q && n_tokens != 0) || (!k && n_tokens != 0) ||
        (!v && n_tokens != 0) || (!decay && n_tokens != 0) ||
        (!beta && n_tokens != 0) || (!z && n_tokens != 0) || !norm ||
        !state || (!out && n_tokens != 0)) {
        return false;
    }

    const uint64_t head_key = (uint64_t)qk_heads * key_dim;
    const uint64_t head_value = (uint64_t)value_heads * value_dim;
    /* The llama.cpp DeltaNet path applies the attention scale after the
     * recurrent read.  Keep Q as the exact L2-normalized vector here and
     * apply the scale at the output, matching ggml's operation order. */
    const float q_scale = 1.0f / sqrtf((float)key_dim);
    float *qn = (float *)malloc((size_t)head_key * sizeof(*qn));
    float *kn = (float *)malloc((size_t)head_key * sizeof(*kn));
    float *core = (float *)malloc((size_t)head_value * sizeof(*core));
    if (!qn || !kn || !core) {
        free(qn);
        free(kn);
        free(core);
        return false;
    }

    for (uint32_t token = 0; token < n_tokens; token++) {
        const float *qt = q + (uint64_t)token * head_key;
        const float *kt = k + (uint64_t)token * head_key;
        const float *vt = v + (uint64_t)token * head_value;
        const float *zt = z + (uint64_t)token * head_value;
        const float *decay_t = decay + (uint64_t)token * value_heads;
        const float *beta_t = beta + (uint64_t)token * value_heads;

        for (uint32_t head = 0; head < qk_heads; head++) {
            const uint64_t key_base = (uint64_t)head * key_dim;
            const float *q_head = qt + key_base;
            const float *k_head = kt + key_base;
            double q_ss = 0.0;
            double k_ss = 0.0;
            for (uint32_t i = 0; i < key_dim; i++) {
                q_ss += (double)q_head[i] * q_head[i];
                k_ss += (double)k_head[i] * k_head[i];
            }
            const float q_inv = 1.0f / fmaxf(sqrtf((float)q_ss), eps);
            const float k_inv = 1.0f / fmaxf(sqrtf((float)k_ss), eps);
            for (uint32_t i = 0; i < key_dim; i++) {
                qn[key_base + i] = q_head[i] * q_inv;
                kn[key_base + i] = k_head[i] * k_inv;
            }
        }

        for (uint32_t head = 0; head < value_heads; head++) {
            /* ggml broadcasts the [S, 1, H_k] Q/K tensors over the
             * [S, S, H_v] state by modulo on the head dimension.  For the
             * Qwen4Exp layout this is h % 16, not three contiguous value
             * heads per Q/K head. */
            const uint32_t qk_head = head % qk_heads;
            const uint64_t key_base = (uint64_t)qk_head * key_dim;
            const uint64_t state_base = (uint64_t)head * key_dim * value_dim;
            const uint64_t value_base = (uint64_t)head * value_dim;
            /* Match ggml's gated-delta-net ordering: decay the state first,
             * then form the prediction error from that decayed state. */
            for (uint32_t j = 0; j < value_dim; j++) {
                for (uint32_t i = 0; i < key_dim; i++) {
                    state[state_base + (uint64_t)i * value_dim + j] *=
                        decay_t[head];
                }
                float prediction = 0.0f;
                for (uint32_t i = 0; i < key_dim; i++) {
                    prediction += state[state_base + (uint64_t)i * value_dim + j] *
                                  kn[key_base + i];
                }
                const float delta = (vt[value_base + j] - prediction) * beta_t[head];
                for (uint32_t i = 0; i < key_dim; i++) {
                    float *cell = &state[state_base + (uint64_t)i * value_dim + j];
                    *cell += kn[key_base + i] * delta;
                }
            }

            for (uint32_t j = 0; j < value_dim; j++) {
                float sum = 0.0f;
                for (uint32_t i = 0; i < key_dim; i++) {
                    sum += state[state_base + (uint64_t)i * value_dim + j] *
                           qn[key_base + i];
                }
                core[value_base + j] = sum * q_scale;
            }
        }

        for (uint32_t head = 0; head < value_heads; head++) {
            const uint64_t value_base = (uint64_t)head * value_dim;
            double ss = 0.0;
            for (uint32_t j = 0; j < value_dim; j++) {
                const float value = core[value_base + j];
                ss += (double)value * value;
            }
            const float inv = 1.0f / sqrtf((float)(ss / value_dim) + eps);
            for (uint32_t j = 0; j < value_dim; j++) {
                out[(uint64_t)token * head_value + value_base + j] =
                    core[value_base + j] * inv * norm[j] *
                    qwen4exp_sigmoid(zt[value_base + j]);
            }
        }
    }

    free(qn);
    free(kn);
    free(core);
    return true;
}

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
        float       *out) {
    return ds4_qwen4exp_gdn_run_grouped_f32(
            q, k, v, decay, beta, z, n_tokens, n_heads, n_heads, key_dim,
            value_dim, eps, norm, state, out);
}

static bool qwen4exp_gdn_conv_shape_valid(
        uint32_t n_tokens, uint32_t qk_heads, uint32_t value_heads,
        uint32_t key_dim, uint32_t value_dim, uint32_t conv_kernel,
        uint32_t dilation, uint32_t history_tokens) {
    if (qk_heads == 0 || qk_heads > 256 || value_heads == 0 ||
        value_heads > 256 || key_dim == 0 || value_dim == 0 ||
        conv_kernel == 0 || conv_kernel > 32 || dilation == 0 ||
        dilation > 32 || value_heads % qk_heads != 0) return false;
    const uint64_t qk_channels = (uint64_t)qk_heads * key_dim;
    const uint64_t value_channels = (uint64_t)value_heads * value_dim;
    if (qk_channels > (UINT64_MAX - value_channels) / 2u) return false;
    const uint64_t channels = 2u * qk_channels + value_channels;
    const uint64_t effective_history =
            (uint64_t)(conv_kernel - 1u) * dilation;
    const uint64_t total_tokens = effective_history + n_tokens;
    const uint64_t conv_weight_elements =
            channels <= UINT64_MAX / conv_kernel ? channels * conv_kernel : 0;
    if (effective_history > UINT32_MAX || history_tokens > effective_history ||
        conv_weight_elements == 0 ||
        conv_weight_elements > SIZE_MAX / sizeof(float) ||
        (uint64_t)n_tokens > SIZE_MAX / channels ||
        effective_history > SIZE_MAX / channels ||
        total_tokens > SIZE_MAX / channels ||
        total_tokens * channels > SIZE_MAX / sizeof(float)) {
        return false;
    }
    return true;
}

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
        float       *out) {
    if (!qwen4exp_gdn_conv_shape_valid(
                n_tokens, qk_heads, value_heads, key_dim, value_dim,
                conv_kernel, dilation, history_tokens) ||
        (!qkv && n_tokens != 0) || !conv1d ||
        (!history && history_tokens != 0) || (!out && n_tokens != 0)) {
        return false;
    }

    const uint64_t qk_channels = (uint64_t)qk_heads * key_dim;
    const uint64_t value_channels = (uint64_t)value_heads * value_dim;
    const uint64_t channels = 2u * qk_channels + value_channels;
    const uint32_t effective_history = (conv_kernel - 1u) * dilation;
    const uint64_t conv_len = (uint64_t)effective_history + n_tokens;
    float *conv_input = calloc((size_t)(conv_len * channels), sizeof(float));
    if (!conv_input) return false;

    if (history_tokens != 0) {
        memcpy(conv_input + (effective_history - history_tokens) * channels,
               history, (size_t)history_tokens * channels * sizeof(float));
    }
    if (n_tokens != 0) {
        memcpy(conv_input + (uint64_t)effective_history * channels,
               qkv, (size_t)n_tokens * channels * sizeof(float));
    }

    for (uint32_t token = 0; token < n_tokens; token++) {
        float *dst = out + (uint64_t)token * channels;
        for (uint64_t channel = 0; channel < channels; channel++) {
            float conv = 0.0f;
            for (uint32_t tap = 0; tap < conv_kernel; tap++) {
                const int64_t source = (int64_t)effective_history + token -
                    (int64_t)(conv_kernel - 1u - tap) * dilation;
                if (source >= 0) {
                    conv += conv1d[channel * conv_kernel + tap] *
                            conv_input[(uint64_t)source * channels + channel];
                }
            }
            dst[channel] = qwen4exp_silu(conv);
        }
    }

    if (history && effective_history != 0) {
        const uint64_t start = n_tokens;
        memcpy(history, conv_input + start * channels,
               (size_t)effective_history * channels * sizeof(float));
    }
    free(conv_input);
    return true;
}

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
        float       *z) {
    if (!qwen4exp_gdn_conv_shape_valid(
                n_tokens, qk_heads, value_heads, key_dim, value_dim,
                conv_kernel, dilation, history_tokens) || input_dim == 0 ||
        (uint64_t)qk_heads * key_dim > UINT32_MAX ||
        (uint64_t)value_heads * value_dim > UINT32_MAX ||
        (!input && n_tokens != 0) || !qkv_weight || !gate_weight ||
        (!q && n_tokens != 0) || (!k && n_tokens != 0) ||
        (!v && n_tokens != 0) || (!z && n_tokens != 0)) {
        return false;
    }

    const uint64_t qk_channels = (uint64_t)qk_heads * key_dim;
    const uint64_t value_channels = (uint64_t)value_heads * value_dim;
    const uint64_t channels = 2u * qk_channels + value_channels;
    if (channels > UINT32_MAX ||
        (uint64_t)n_tokens > SIZE_MAX / channels ||
        (uint64_t)n_tokens * channels > SIZE_MAX / sizeof(float)) {
        return false;
    }
    float *projected = calloc((size_t)((uint64_t)n_tokens * channels),
                              sizeof(*projected));
    float *convolved = calloc((size_t)((uint64_t)n_tokens * channels),
                              sizeof(*convolved));
    if ((n_tokens != 0 && (!projected || !convolved)) ||
        !ds4_qwen4exp_matmul_f32(input, n_tokens, input_dim, qkv_weight,
                                 (uint32_t)channels, projected) ||
        !ds4_qwen4exp_matmul_f32(input, n_tokens, input_dim, gate_weight,
                                 (uint32_t)value_channels, z) ||
        !ds4_qwen4exp_gdn_conv_f32(
                projected, n_tokens, qk_heads, value_heads, key_dim, value_dim,
                conv1d, conv_kernel, dilation, history_tokens, history,
                convolved)) {
        free(projected);
        free(convolved);
        return false;
    }

    for (uint32_t token = 0; token < n_tokens; token++) {
        const float *src = convolved + (uint64_t)token * channels;
        memcpy(q + (uint64_t)token * qk_channels, src,
               (size_t)qk_channels * sizeof(float));
        memcpy(k + (uint64_t)token * qk_channels,
               src + qk_channels, (size_t)qk_channels * sizeof(float));
        memcpy(v + (uint64_t)token * value_channels,
               src + 2u * qk_channels,
               (size_t)value_channels * sizeof(float));
    }
    free(projected);
    free(convolved);
    return true;
}

static float qwen4exp_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

bool ds4_qwen4exp_gdn_transform_coefficients_f32(
        const float *alpha_logits,
        const float *beta_logits,
        uint32_t     n_tokens,
        uint32_t     n_heads,
        const float *a_neg_exp,
        const float *dt_bias,
        float       *decay,
        float       *beta) {
    if (n_heads == 0 || n_heads > 256 || !a_neg_exp || !dt_bias ||
        (!alpha_logits && n_tokens != 0) ||
        (!beta_logits && n_tokens != 0) || (!decay && n_tokens != 0) ||
        (!beta && n_tokens != 0) ||
        (uint64_t)n_tokens * n_heads > SIZE_MAX / sizeof(float)) {
        return false;
    }
    /* Qwen's GGUF stores ssm_a in its folded form -exp(A_log), not the
     * logarithm itself.  llama.cpp multiplies softplus(alpha + dt) by this
     * negative value directly; recover the positive magnitude only for the
     * exp(-step) form used by this API. */
    float a_exp[256];
    for (uint32_t head = 0; head < n_heads; head++) {
        if (!isfinite(a_neg_exp[head]) || !isfinite(dt_bias[head])) return false;
        a_exp[head] = -a_neg_exp[head];
        if (!isfinite(a_exp[head])) return false;
    }
    for (uint32_t token = 0; token < n_tokens; token++) {
        for (uint32_t head = 0; head < n_heads; head++) {
            const uint64_t index = (uint64_t)token * n_heads + head;
            const float alpha = alpha_logits[index];
            const float beta_logit = beta_logits[index];
            if (!isfinite(alpha) || !isfinite(beta_logit)) return false;
            const float step = a_exp[head] *
                               qwen4exp_softplus(alpha + dt_bias[head]);
            if (!isfinite(step)) return false;
            decay[index] = expf(-step);
            beta[index] = qwen4exp_sigmoid(beta_logit);
            if (!isfinite(decay[index]) || !isfinite(beta[index])) return false;
        }
    }
    return true;
}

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
        float       *beta) {
    if (input_dim == 0 || !alpha_weight || !beta_weight ||
        !a_neg_exp || !dt_bias ||
        !qwen4exp_gdn_conv_shape_valid(
                n_tokens, qk_heads, value_heads, key_dim, value_dim,
                conv_kernel, dilation, history_tokens)) {
        return false;
    }
    const uint64_t coefficient_elements = (uint64_t)n_tokens * value_heads;
    if (coefficient_elements > SIZE_MAX / sizeof(float)) return false;
    float *alpha_logits = calloc((size_t)coefficient_elements,
                                 sizeof(*alpha_logits));
    float *beta_logits = calloc((size_t)coefficient_elements,
                                sizeof(*beta_logits));
    if (n_tokens != 0 && (!alpha_logits || !beta_logits)) {
        free(alpha_logits);
        free(beta_logits);
        return false;
    }
    const bool ok =
        ds4_qwen4exp_matmul_f32(input, n_tokens, input_dim, alpha_weight,
                                value_heads, alpha_logits) &&
        ds4_qwen4exp_matmul_f32(input, n_tokens, input_dim, beta_weight,
                                value_heads, beta_logits) &&
        ds4_qwen4exp_gdn_transform_coefficients_f32(
                alpha_logits, beta_logits, n_tokens, value_heads, a_neg_exp,
                dt_bias, decay, beta) &&
        ds4_qwen4exp_gdn_project_conv_f32(
                input, n_tokens, input_dim, qkv_weight, gate_weight,
                qk_heads, value_heads, key_dim, value_dim, conv1d,
                conv_kernel, dilation, history_tokens, history, q, k, v, z);
    free(alpha_logits);
    free(beta_logits);
    return ok;
}

/* -------------------------------------------------------------------------
 * Transactional Qwen4Exp state
 * ------------------------------------------------------------------------- */

#define DS4_QWEN4EXP_STATE_MAGIC UINT32_C(0x31535751) /* "QWS1" */
#define DS4_QWEN4EXP_STATE_FIXED_BYTES UINT64_C(92)

struct ds4_qwen4exp_state {
    ds4_qwen4exp_state_config config;
    uint32_t position;
    uint32_t ple_history_len;

    uint32_t *tokens;
    uint32_t *ple_history;
    uint32_t *qsa_lengths;
    float *gdn_state;
    float *gdn_conv_history;
    float *qsa_raw_keys;
    float *ple_conv_history;
};

static bool qwen4exp_size_mul(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0 && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

static bool qwen4exp_size_add(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return false;
    *out = a + b;
    return true;
}

static bool qwen4exp_state_config_valid(
        const ds4_qwen4exp_state_config *c) {
    if (!c || c->context_length == 0) return false;

    if (c->n_gdn_layers == 0) {
        if (c->gdn_heads != 0 || c->gdn_key_dim != 0 ||
            c->gdn_value_dim != 0 || c->gdn_conv_channels != 0 ||
            c->gdn_conv_history_tokens != 0) return false;
    } else if (c->gdn_heads == 0 || c->gdn_key_dim == 0 ||
               c->gdn_value_dim == 0 || c->gdn_conv_channels == 0 ||
               c->gdn_conv_history_tokens == 0) {
        return false;
    }

    if (c->n_qsa_layers == 0) {
        if (c->qsa_key_dim != 0 || c->qsa_cache_capacity != 0) return false;
    } else if (c->qsa_key_dim == 0 || c->qsa_cache_capacity == 0) {
        return false;
    }

    if (c->ple_ngram_size == 0) {
        if (c->ple_heads_per_ngram != 0 || c->ple_conv_channels != 0 ||
            c->ple_conv_history_tokens != 0) return false;
    } else if (c->ple_ngram_size < 2 || c->ple_ngram_size > 32 ||
               c->ple_heads_per_ngram == 0 || c->ple_conv_channels == 0 ||
               c->ple_conv_history_tokens == 0) {
        return false;
    }
    if (c->ple_ngram_size > 1 &&
        c->ple_heads_per_ngram > UINT32_MAX / (c->ple_ngram_size - 1u)) {
        return false;
    }

    uint64_t value = 0;
    if (!qwen4exp_size_mul(c->n_gdn_layers, c->gdn_heads, &value) ||
        !qwen4exp_size_mul(value, c->gdn_key_dim, &value) ||
        !qwen4exp_size_mul(value, c->gdn_value_dim, &value) ||
        !qwen4exp_size_mul(c->n_gdn_layers, c->gdn_conv_channels, &value) ||
        !qwen4exp_size_mul(value, c->gdn_conv_history_tokens, &value) ||
        !qwen4exp_size_mul(c->n_qsa_layers, c->qsa_cache_capacity, &value) ||
        !qwen4exp_size_mul(value, c->qsa_key_dim, &value) ||
        !qwen4exp_size_mul(c->ple_heads_per_ngram,
                           c->ple_ngram_size ? c->ple_ngram_size - 1u : 0u,
                           &value) ||
        !qwen4exp_size_mul(c->ple_conv_channels,
                           c->ple_conv_history_tokens, &value)) {
        return false;
    }
    return true;
}

static uint32_t qwen4exp_state_ple_history_capacity(
        const ds4_qwen4exp_state_config *c) {
    return c && c->ple_ngram_size > 0 ? c->ple_ngram_size - 1u : 0;
}

static bool qwen4exp_state_element_counts(
        const ds4_qwen4exp_state_config *c,
        uint64_t *gdn_state,
        uint64_t *gdn_conv,
        uint64_t *qsa_keys,
        uint64_t *ple_conv) {
    if (!qwen4exp_state_config_valid(c)) return false;
    if (!qwen4exp_size_mul(c->n_gdn_layers, c->gdn_heads, gdn_state) ||
        !qwen4exp_size_mul(*gdn_state, c->gdn_key_dim, gdn_state) ||
        !qwen4exp_size_mul(*gdn_state, c->gdn_value_dim, gdn_state) ||
        !qwen4exp_size_mul(c->n_gdn_layers, c->gdn_conv_channels, gdn_conv) ||
        !qwen4exp_size_mul(*gdn_conv, c->gdn_conv_history_tokens, gdn_conv) ||
        !qwen4exp_size_mul(c->n_qsa_layers, c->qsa_cache_capacity, qsa_keys) ||
        !qwen4exp_size_mul(*qsa_keys, c->qsa_key_dim, qsa_keys) ||
        !qwen4exp_size_mul(c->ple_conv_channels,
                           c->ple_conv_history_tokens, ple_conv)) {
        return false;
    }
    return true;
}

static void *qwen4exp_calloc_elements(uint64_t n, uint64_t elem_size) {
    uint64_t bytes = 0;
    if (!qwen4exp_size_mul(n, elem_size, &bytes) || bytes > SIZE_MAX) {
        return NULL;
    }
    return bytes == 0 ? NULL : calloc(1, (size_t)bytes);
}

static bool qwen4exp_state_serialized_size_for(
        const ds4_qwen4exp_state_config *c,
        uint32_t position,
        uint64_t *out) {
    uint64_t gdn_state = 0, gdn_conv = 0, qsa_keys = 0, ple_conv = 0;
    if (!qwen4exp_state_element_counts(c, &gdn_state, &gdn_conv,
                                       &qsa_keys, &ple_conv) ||
        position > c->context_length) return false;

    uint64_t size = DS4_QWEN4EXP_STATE_FIXED_BYTES;
    uint64_t add = 0;
#define QWEN4EXP_ADD_BYTES(count, elem) \
    do { \
        if (!qwen4exp_size_mul((count), (elem), &add) || \
            !qwen4exp_size_add(size, add, &size)) return false; \
    } while (0)
    QWEN4EXP_ADD_BYTES(c->n_qsa_layers, sizeof(uint32_t));
    QWEN4EXP_ADD_BYTES(position, sizeof(uint32_t));
    QWEN4EXP_ADD_BYTES(qwen4exp_state_ple_history_capacity(c), sizeof(uint32_t));
    QWEN4EXP_ADD_BYTES(gdn_state, sizeof(float));
    QWEN4EXP_ADD_BYTES(gdn_conv, sizeof(float));
    QWEN4EXP_ADD_BYTES(qsa_keys, sizeof(float));
    QWEN4EXP_ADD_BYTES(ple_conv, sizeof(float));
#undef QWEN4EXP_ADD_BYTES
    *out = size;
    return true;
}

static bool qwen4exp_state_config_equal(
        const ds4_qwen4exp_state_config *a,
        const ds4_qwen4exp_state_config *b) {
    return a && b &&
           a->context_length == b->context_length &&
           a->n_gdn_layers == b->n_gdn_layers &&
           a->gdn_heads == b->gdn_heads &&
           a->gdn_key_dim == b->gdn_key_dim &&
           a->gdn_value_dim == b->gdn_value_dim &&
           a->gdn_conv_channels == b->gdn_conv_channels &&
           a->gdn_conv_history_tokens == b->gdn_conv_history_tokens &&
           a->n_qsa_layers == b->n_qsa_layers &&
           a->qsa_key_dim == b->qsa_key_dim &&
           a->qsa_cache_capacity == b->qsa_cache_capacity &&
           a->ple_ngram_size == b->ple_ngram_size &&
           a->ple_heads_per_ngram == b->ple_heads_per_ngram &&
           a->ple_conv_channels == b->ple_conv_channels &&
           a->ple_conv_history_tokens == b->ple_conv_history_tokens &&
           a->ple_eos_token_id == b->ple_eos_token_id;
}

ds4_qwen4exp_state *ds4_qwen4exp_state_create(
        const ds4_qwen4exp_state_config *config) {
    uint64_t gdn_state = 0, gdn_conv = 0, qsa_keys = 0, ple_conv = 0;
    if (!qwen4exp_state_element_counts(config, &gdn_state, &gdn_conv,
                                       &qsa_keys, &ple_conv)) return NULL;

    ds4_qwen4exp_state *state = calloc(1, sizeof(*state));
    if (!state) return NULL;
    state->config = *config;
    state->tokens = qwen4exp_calloc_elements(config->context_length,
                                             sizeof(uint32_t));
    state->ple_history = qwen4exp_calloc_elements(
            qwen4exp_state_ple_history_capacity(config), sizeof(uint32_t));
    state->qsa_lengths = qwen4exp_calloc_elements(config->n_qsa_layers,
                                                   sizeof(uint32_t));
    state->gdn_state = qwen4exp_calloc_elements(gdn_state, sizeof(float));
    state->gdn_conv_history = qwen4exp_calloc_elements(gdn_conv, sizeof(float));
    state->qsa_raw_keys = qwen4exp_calloc_elements(qsa_keys, sizeof(float));
    state->ple_conv_history = qwen4exp_calloc_elements(ple_conv, sizeof(float));

    if ((config->context_length && !state->tokens) ||
        (qwen4exp_state_ple_history_capacity(config) && !state->ple_history) ||
        (config->n_qsa_layers && !state->qsa_lengths) ||
        (gdn_state && !state->gdn_state) ||
        (gdn_conv && !state->gdn_conv_history) ||
        (qsa_keys && !state->qsa_raw_keys) ||
        (ple_conv && !state->ple_conv_history)) {
        ds4_qwen4exp_state_free(state);
        return NULL;
    }
    return state;
}

void ds4_qwen4exp_state_free(ds4_qwen4exp_state *state) {
    if (!state) return;
    free(state->tokens);
    free(state->ple_history);
    free(state->qsa_lengths);
    free(state->gdn_state);
    free(state->gdn_conv_history);
    free(state->qsa_raw_keys);
    free(state->ple_conv_history);
    free(state);
}

void ds4_qwen4exp_state_reset(ds4_qwen4exp_state *state) {
    if (!state) return;
    const ds4_qwen4exp_state_config *c = &state->config;
    uint64_t gdn_state = 0, gdn_conv = 0, qsa_keys = 0, ple_conv = 0;
    if (!qwen4exp_state_element_counts(c, &gdn_state, &gdn_conv,
                                       &qsa_keys, &ple_conv)) return;
    memset(state->tokens, 0, (size_t)c->context_length * sizeof(uint32_t));
    memset(state->ple_history, 0,
           (size_t)qwen4exp_state_ple_history_capacity(c) * sizeof(uint32_t));
    memset(state->qsa_lengths, 0,
           (size_t)c->n_qsa_layers * sizeof(uint32_t));
    if (gdn_state) memset(state->gdn_state, 0, (size_t)gdn_state * sizeof(float));
    if (gdn_conv) memset(state->gdn_conv_history, 0,
                         (size_t)gdn_conv * sizeof(float));
    if (qsa_keys) memset(state->qsa_raw_keys, 0,
                          (size_t)qsa_keys * sizeof(float));
    if (ple_conv) memset(state->ple_conv_history, 0,
                         (size_t)ple_conv * sizeof(float));
    state->position = 0;
    state->ple_history_len = 0;
}

const ds4_qwen4exp_state_config *ds4_qwen4exp_state_config_get(
        const ds4_qwen4exp_state *state) {
    return state ? &state->config : NULL;
}

uint32_t ds4_qwen4exp_state_position(const ds4_qwen4exp_state *state) {
    return state ? state->position : 0;
}

float *ds4_qwen4exp_state_gdn_state(ds4_qwen4exp_state *state,
                                    uint32_t layer) {
    if (!state || layer >= state->config.n_gdn_layers) return NULL;
    const uint64_t stride = (uint64_t)state->config.gdn_heads *
                            state->config.gdn_key_dim *
                            state->config.gdn_value_dim;
    return state->gdn_state + (uint64_t)layer * stride;
}

float *ds4_qwen4exp_state_gdn_conv_history(ds4_qwen4exp_state *state,
                                           uint32_t layer) {
    if (!state || layer >= state->config.n_gdn_layers) return NULL;
    const uint64_t stride = (uint64_t)state->config.gdn_conv_channels *
                            state->config.gdn_conv_history_tokens;
    return state->gdn_conv_history + (uint64_t)layer * stride;
}

float *ds4_qwen4exp_state_ple_conv_history(ds4_qwen4exp_state *state) {
    return state ? state->ple_conv_history : NULL;
}

float *ds4_qwen4exp_state_qsa_raw_key(ds4_qwen4exp_state *state,
                                      uint32_t layer,
                                      uint32_t slot) {
    if (!state || layer >= state->config.n_qsa_layers ||
        slot >= state->config.qsa_cache_capacity) return NULL;
    const uint64_t layer_stride = (uint64_t)state->config.qsa_cache_capacity *
                                  state->config.qsa_key_dim;
    return state->qsa_raw_keys + (uint64_t)layer * layer_stride +
           (uint64_t)slot * state->config.qsa_key_dim;
}

uint32_t ds4_qwen4exp_state_qsa_length(
        const ds4_qwen4exp_state *state, uint32_t layer) {
    if (!state || layer >= state->config.n_qsa_layers) return 0;
    return state->qsa_lengths[layer];
}

/* Metadata-only shadow used by the Qwen transaction API (plan_mtp.md \u00a74).
 * The heavy F32 buffers are device banks; this carries exactly the CPU
 * scalars/length arrays the executor consults between evals. */
bool ds4_qwen4exp_state_shadow_capture(
        const ds4_qwen4exp_state *state,
        ds4_qwen4exp_state_shadow *shadow) {
    if (!state || !shadow) return false;
    shadow->position = state->position;
    shadow->ple_history_len = state->ple_history_len;
    const uint32_t cap = qwen4exp_state_ple_history_capacity(&state->config);
    memset(shadow->ple_history, 0, sizeof(shadow->ple_history));
    if (cap != 0) {
        if (!state->ple_history ||
            cap > DS4_QWEN4EXP_PLE_HISTORY_MAX) return false;
        memcpy(shadow->ple_history, state->ple_history,
               (size_t)cap * sizeof(shadow->ple_history[0]));
    }
    return true;
}

bool ds4_qwen4exp_state_shadow_restore(
        ds4_qwen4exp_state *state,
        const ds4_qwen4exp_state_shadow *shadow) {
    if (!state || !shadow ||
        shadow->position > state->config.context_length ||
        shadow->ple_history_len >
            qwen4exp_state_ple_history_capacity(&state->config)) {
        return false;
    }
    state->position = shadow->position;
    state->ple_history_len = shadow->ple_history_len;
    const uint32_t cap = qwen4exp_state_ple_history_capacity(&state->config);
    if (cap != 0) {
        if (!state->ple_history ||
            cap > DS4_QWEN4EXP_PLE_HISTORY_MAX) return false;
        memcpy(state->ple_history, shadow->ple_history,
               (size_t)cap * sizeof(state->ple_history[0]));
    }
    return true;
}

uint32_t *ds4_qwen4exp_state_ple_history_view(
        ds4_qwen4exp_state *state) {
    return state ? state->ple_history : NULL;
}

uint32_t *ds4_qwen4exp_state_qsa_lengths_view(
        ds4_qwen4exp_state *state) {
    return state ? state->qsa_lengths : NULL;
}

bool ds4_qwen4exp_state_qsa_store_raw_key(
        ds4_qwen4exp_state *state,
        uint32_t layer,
        uint32_t slot,
        const float *key) {
    float *dst = ds4_qwen4exp_state_qsa_raw_key(state, layer, slot);
    if (!dst || !key) return false;
    memcpy(dst, key, (size_t)state->config.qsa_key_dim * sizeof(float));
    if (slot == UINT32_MAX || slot + 1u > state->qsa_lengths[layer]) {
        state->qsa_lengths[layer] = slot + 1u;
    }
    return true;
}

static double qwen4exp_ple_clock_us(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &ts) != 0) return 0.0;
    return (double)ts.tv_sec * 1000000.0 +
           (double)ts.tv_nsec / 1000.0;
}

bool ds4_qwen4exp_state_ple_hash_next(
        const ds4_qwen4exp_state *state,
        uint32_t token,
        const uint64_t *multipliers,
        const uint64_t *head_offsets,
        const uint64_t *head_vocab_sizes,
        int32_t *rows) {
    return ds4_qwen4exp_state_ple_hash_next_profile(
        state, token, multipliers, head_offsets, head_vocab_sizes, rows, NULL);
}

bool ds4_qwen4exp_state_ple_hash_next_profile(
        const ds4_qwen4exp_state *state,
        uint32_t token,
        const uint64_t *multipliers,
        const uint64_t *head_offsets,
        const uint64_t *head_vocab_sizes,
        int32_t *rows,
        ds4_qwen4exp_ple_timing *timing) {
    if (timing) memset(timing, 0, sizeof(*timing));
    if (!state || !multipliers || !head_offsets || !head_vocab_sizes ||
        !rows || state->config.ple_ngram_size == 0) return false;
    const uint32_t ngram = state->config.ple_ngram_size;
    const uint32_t heads = (ngram - 1u) * state->config.ple_heads_per_ngram;
    for (uint32_t h = 0; h < heads; h++) {
        if (head_vocab_sizes[h] == 0 ||
            head_offsets[h] > UINT64_MAX - head_vocab_sizes[h] ||
            head_offsets[h] + head_vocab_sizes[h] >
                (uint64_t)INT32_MAX + 1u) return false;
    }

    uint32_t context[32] = {0};
    context[0] = token;
    bool cut = false;
    const double predecessor_t0 = timing ? qwen4exp_ple_clock_us() : 0.0;
    for (uint32_t s = 1; s < ngram; s++) {
        if (timing) timing->predecessor_queries++;
        if (cut || s > state->ple_history_len) {
            context[s] = state->config.ple_eos_token_id;
        } else {
            if (timing) timing->history_entries_examined++;
            context[s] = state->ple_history[state->ple_history_len - s];
        }
        if (context[s] == state->config.ple_eos_token_id) cut = true;
    }
    if (timing) timing->predecessor_us +=
        qwen4exp_ple_clock_us() - predecessor_t0;

    const double key_index_t0 = timing ? qwen4exp_ple_clock_us() : 0.0;
    for (uint32_t n = 2; n <= ngram; n++) {
        uint64_t mixed = (uint64_t)context[0] * multipliers[0];
        for (uint32_t j = 1; j < n; j++) {
            mixed ^= (uint64_t)context[j] * multipliers[j];
        }
        const uint32_t base = (n - 2u) * state->config.ple_heads_per_ngram;
        for (uint32_t h = 0; h < state->config.ple_heads_per_ngram; h++) {
            const uint32_t head = base + h;
            const uint64_t row = mixed % head_vocab_sizes[head] +
                                 head_offsets[head];
            rows[head] = (int32_t)row;
        }
    }
    if (timing) timing->key_index_us +=
        qwen4exp_ple_clock_us() - key_index_t0;
    return true;
}

bool ds4_qwen4exp_state_ple_hash_batch(
        const ds4_qwen4exp_state *state,
        const uint32_t *tokens,
        uint32_t n_tokens,
        const uint64_t *multipliers,
        const uint64_t *head_offsets,
        const uint64_t *head_vocab_sizes,
        int32_t *rows) {
    if (!state || (!tokens && n_tokens != 0) ||
        (!rows && n_tokens != 0) || !multipliers || !head_offsets ||
        !head_vocab_sizes || n_tokens == 0 || state->config.ple_ngram_size < 2u ||
        state->config.ple_ngram_size > 32u)
        return false;
    const uint32_t ngram = state->config.ple_ngram_size;
    const uint32_t heads = (ngram - 1u) * state->config.ple_heads_per_ngram;
    const uint32_t history_cap = qwen4exp_state_ple_history_capacity(
        &state->config);
    if (heads == 0 || heads > 1024u || history_cap > 32u ||
        state->ple_history_len > history_cap)
        return false;
    for (uint32_t h = 0; h < heads; h++) {
        if (head_vocab_sizes[h] == 0 ||
            head_offsets[h] > UINT64_MAX - head_vocab_sizes[h] ||
            head_offsets[h] + head_vocab_sizes[h] >
                (uint64_t)INT32_MAX + 1u)
            return false;
    }

    uint32_t history[32] = {0};
    uint32_t history_len = state->ple_history_len;
    if (history_len != 0)
        memcpy(history, state->ple_history,
               (size_t)history_len * sizeof(history[0]));
    for (uint32_t i = 0; i < n_tokens; i++) {
        const uint32_t token = tokens[i];
        uint32_t context[32] = {0};
        context[0] = token;
        bool cut = false;
        for (uint32_t s = 1; s < ngram; s++) {
            if (cut || s > history_len)
                context[s] = state->config.ple_eos_token_id;
            else
                context[s] = history[history_len - s];
            if (context[s] == state->config.ple_eos_token_id) cut = true;
        }
        for (uint32_t n = 2; n <= ngram; n++) {
            uint64_t mixed = (uint64_t)context[0] * multipliers[0];
            for (uint32_t j = 1; j < n; j++)
                mixed ^= (uint64_t)context[j] * multipliers[j];
            const uint32_t base = (n - 2u) * state->config.ple_heads_per_ngram;
            for (uint32_t h = 0; h < state->config.ple_heads_per_ngram; h++) {
                const uint32_t head = base + h;
                const uint64_t row = mixed % head_vocab_sizes[head] +
                                     head_offsets[head];
                rows[(uint64_t)i * heads + head] = (int32_t)row;
            }
        }

        if (token == state->config.ple_eos_token_id) {
            history_len = 0;
        } else if (history_cap != 0) {
            if (history_len < history_cap) {
                history[history_len++] = token;
            } else {
                memmove(history, history + 1,
                        (size_t)(history_cap - 1u) * sizeof(history[0]));
                history[history_cap - 1u] = token;
            }
        }
    }
    return true;
}

bool ds4_qwen4exp_state_commit_token(ds4_qwen4exp_state *state,
                                     uint32_t token) {
    if (!state || state->position >= state->config.context_length) return false;
    state->tokens[state->position++] = token;
    const uint32_t history_cap = qwen4exp_state_ple_history_capacity(
            &state->config);
    if (history_cap == 0) return true;
    if (token == state->config.ple_eos_token_id) {
        state->ple_history_len = 0;
        return true;
    }
    if (state->ple_history_len < history_cap) {
        state->ple_history[state->ple_history_len++] = token;
    } else {
        memmove(state->ple_history, state->ple_history + 1,
                (size_t)(history_cap - 1u) * sizeof(uint32_t));
        state->ple_history[history_cap - 1u] = token;
    }
    return true;
}

typedef struct {
    uint8_t *data;
    uint64_t size;
    uint64_t offset;
} qwen4exp_state_writer;

typedef struct {
    const uint8_t *data;
    uint64_t size;
    uint64_t offset;
} qwen4exp_state_reader;

static bool qwen4exp_host_little_endian(void) {
    const uint16_t one = 1;
    return *(const uint8_t *)&one == 1;
}

static bool qwen4exp_state_write_bytes(qwen4exp_state_writer *writer,
                                       const void *data, uint64_t size) {
    if (!writer || (size != 0 && !data) || writer->offset > writer->size ||
        size > writer->size - writer->offset) return false;
    if (size != 0) memcpy(writer->data + writer->offset, data, (size_t)size);
    writer->offset += size;
    return true;
}

static bool qwen4exp_state_read_bytes(qwen4exp_state_reader *reader,
                                      void *data, uint64_t size) {
    if (!reader || (size != 0 && !data) || reader->offset > reader->size ||
        size > reader->size - reader->offset) return false;
    if (size != 0) memcpy(data, reader->data + reader->offset, (size_t)size);
    reader->offset += size;
    return true;
}

static bool qwen4exp_state_write_u32(qwen4exp_state_writer *writer,
                                     uint32_t value) {
    if (qwen4exp_host_little_endian()) {
        return qwen4exp_state_write_bytes(writer, &value, sizeof(value));
    }
    uint8_t bytes[4] = {
        (uint8_t)(value), (uint8_t)(value >> 8),
        (uint8_t)(value >> 16), (uint8_t)(value >> 24),
    };
    return qwen4exp_state_write_bytes(writer, bytes, sizeof(bytes));
}

static bool qwen4exp_state_write_u64(qwen4exp_state_writer *writer,
                                     uint64_t value) {
    if (qwen4exp_host_little_endian()) {
        return qwen4exp_state_write_bytes(writer, &value, sizeof(value));
    }
    uint8_t bytes[8];
    for (uint32_t i = 0; i < 8; i++) bytes[i] = (uint8_t)(value >> (8u * i));
    return qwen4exp_state_write_bytes(writer, bytes, sizeof(bytes));
}

static bool qwen4exp_state_read_u32(qwen4exp_state_reader *reader,
                                    uint32_t *value) {
    if (!value) return false;
    if (qwen4exp_host_little_endian()) {
        return qwen4exp_state_read_bytes(reader, value, sizeof(*value));
    }
    uint8_t bytes[4];
    if (!qwen4exp_state_read_bytes(reader, bytes, sizeof(bytes))) return false;
    *value = (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) |
             ((uint32_t)bytes[2] << 16) | ((uint32_t)bytes[3] << 24);
    return true;
}

static bool qwen4exp_state_read_u64(qwen4exp_state_reader *reader,
                                    uint64_t *value) {
    if (!value) return false;
    if (qwen4exp_host_little_endian()) {
        return qwen4exp_state_read_bytes(reader, value, sizeof(*value));
    }
    uint8_t bytes[8];
    if (!qwen4exp_state_read_bytes(reader, bytes, sizeof(bytes))) return false;
    *value = 0;
    for (uint32_t i = 0; i < 8; i++) *value |= (uint64_t)bytes[i] << (8u * i);
    return true;
}

static uint64_t qwen4exp_state_checksum(const uint8_t *data, uint64_t size) {
    uint64_t hash = UINT64_C(1469598103934665603);
    const uint64_t checksum_offset =
            DS4_QWEN4EXP_STATE_FIXED_BYTES - sizeof(uint64_t);
    for (uint64_t i = 0; i < size; i++) {
        if (i >= checksum_offset && i < checksum_offset + sizeof(uint64_t)) {
            continue;
        }
        hash ^= data[i];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

static bool qwen4exp_state_write_u32_array(qwen4exp_state_writer *writer,
                                           const uint32_t *values,
                                           uint64_t count) {
    if (count == 0) return true;
    if (!values || count > SIZE_MAX / sizeof(uint32_t)) return false;
    if (qwen4exp_host_little_endian()) {
        return qwen4exp_state_write_bytes(writer, values,
                                          count * sizeof(uint32_t));
    }
    for (uint64_t i = 0; i < count; i++) {
        if (!qwen4exp_state_write_u32(writer, values[i])) return false;
    }
    return true;
}

static bool qwen4exp_state_read_u32_array(qwen4exp_state_reader *reader,
                                          uint32_t *values,
                                          uint64_t count) {
    if (count == 0) return true;
    if (!values || count > SIZE_MAX / sizeof(uint32_t)) return false;
    if (qwen4exp_host_little_endian()) {
        return qwen4exp_state_read_bytes(reader, values,
                                         count * sizeof(uint32_t));
    }
    for (uint64_t i = 0; i < count; i++) {
        if (!qwen4exp_state_read_u32(reader, &values[i])) return false;
    }
    return true;
}

static bool qwen4exp_state_write_f32_array(qwen4exp_state_writer *writer,
                                           const float *values,
                                           uint64_t count) {
    if (count == 0) return true;
    if (!values || count > SIZE_MAX / sizeof(float)) return false;
    if (qwen4exp_host_little_endian()) {
        return qwen4exp_state_write_bytes(writer, values,
                                          count * sizeof(float));
    }
    for (uint64_t i = 0; i < count; i++) {
        uint32_t bits;
        memcpy(&bits, &values[i], sizeof(bits));
        if (!qwen4exp_state_write_u32(writer, bits)) return false;
    }
    return true;
}

static bool qwen4exp_state_read_f32_array(qwen4exp_state_reader *reader,
                                          float *values,
                                          uint64_t count) {
    if (count == 0) return true;
    if (!values || count > SIZE_MAX / sizeof(float)) return false;
    if (qwen4exp_host_little_endian()) {
        return qwen4exp_state_read_bytes(reader, values,
                                         count * sizeof(float));
    }
    for (uint64_t i = 0; i < count; i++) {
        uint32_t bits;
        if (!qwen4exp_state_read_u32(reader, &bits)) return false;
        memcpy(&values[i], &bits, sizeof(bits));
    }
    return true;
}

static bool qwen4exp_state_write_config(qwen4exp_state_writer *writer,
                                        const ds4_qwen4exp_state_config *c) {
    const uint32_t values[15] = {
        c->context_length,
        c->n_gdn_layers,
        c->gdn_heads,
        c->gdn_key_dim,
        c->gdn_value_dim,
        c->gdn_conv_channels,
        c->gdn_conv_history_tokens,
        c->n_qsa_layers,
        c->qsa_key_dim,
        c->qsa_cache_capacity,
        c->ple_ngram_size,
        c->ple_heads_per_ngram,
        c->ple_conv_channels,
        c->ple_conv_history_tokens,
        c->ple_eos_token_id,
    };
    return qwen4exp_state_write_u32_array(writer, values, 15);
}

static bool qwen4exp_state_read_config(qwen4exp_state_reader *reader,
                                       ds4_qwen4exp_state_config *c) {
    uint32_t values[15];
    if (!c || !qwen4exp_state_read_u32_array(reader, values, 15)) return false;
    c->context_length = values[0];
    c->n_gdn_layers = values[1];
    c->gdn_heads = values[2];
    c->gdn_key_dim = values[3];
    c->gdn_value_dim = values[4];
    c->gdn_conv_channels = values[5];
    c->gdn_conv_history_tokens = values[6];
    c->n_qsa_layers = values[7];
    c->qsa_key_dim = values[8];
    c->qsa_cache_capacity = values[9];
    c->ple_ngram_size = values[10];
    c->ple_heads_per_ngram = values[11];
    c->ple_conv_channels = values[12];
    c->ple_conv_history_tokens = values[13];
    c->ple_eos_token_id = values[14];
    return true;
}

static bool qwen4exp_state_write_payload(
        qwen4exp_state_writer *writer,
        const ds4_qwen4exp_state *state) {
    uint64_t gdn_state = 0, gdn_conv = 0, qsa_keys = 0, ple_conv = 0;
    if (!qwen4exp_state_element_counts(&state->config, &gdn_state, &gdn_conv,
                                       &qsa_keys, &ple_conv)) return false;
    return qwen4exp_state_write_u32_array(writer, state->qsa_lengths,
                                          state->config.n_qsa_layers) &&
           qwen4exp_state_write_u32_array(writer, state->tokens,
                                          state->position) &&
           qwen4exp_state_write_u32_array(
                   writer, state->ple_history,
                   qwen4exp_state_ple_history_capacity(&state->config)) &&
           qwen4exp_state_write_f32_array(writer, state->gdn_state,
                                           gdn_state) &&
           qwen4exp_state_write_f32_array(writer, state->gdn_conv_history,
                                           gdn_conv) &&
           qwen4exp_state_write_f32_array(writer, state->qsa_raw_keys,
                                           qsa_keys) &&
           qwen4exp_state_write_f32_array(writer, state->ple_conv_history,
                                           ple_conv);
}

static bool qwen4exp_state_read_payload(
        qwen4exp_state_reader *reader,
        ds4_qwen4exp_state *state) {
    uint64_t gdn_state = 0, gdn_conv = 0, qsa_keys = 0, ple_conv = 0;
    if (!qwen4exp_state_element_counts(&state->config, &gdn_state, &gdn_conv,
                                       &qsa_keys, &ple_conv)) return false;
    if (!qwen4exp_state_read_u32_array(reader, state->qsa_lengths,
                                       state->config.n_qsa_layers)) {
        return false;
    }
    for (uint32_t layer = 0; layer < state->config.n_qsa_layers; layer++) {
        if (state->qsa_lengths[layer] > state->config.qsa_cache_capacity) {
            return false;
        }
    }
    if (!qwen4exp_state_read_u32_array(reader, state->tokens,
                                       state->position) ||
        !qwen4exp_state_read_u32_array(
                reader, state->ple_history,
                qwen4exp_state_ple_history_capacity(&state->config)) ||
        !qwen4exp_state_read_f32_array(reader, state->gdn_state,
                                       gdn_state) ||
        !qwen4exp_state_read_f32_array(reader, state->gdn_conv_history,
                                       gdn_conv) ||
        !qwen4exp_state_read_f32_array(reader, state->qsa_raw_keys,
                                       qsa_keys) ||
        !qwen4exp_state_read_f32_array(reader, state->ple_conv_history,
                                       ple_conv)) return false;
    return true;
}

uint64_t ds4_qwen4exp_state_serialized_size(
        const ds4_qwen4exp_state *state) {
    if (!state) return 0;
    uint64_t size = 0;
    return qwen4exp_state_serialized_size_for(&state->config, state->position,
                                             &size) ? size : 0;
}

bool ds4_qwen4exp_state_serialize(
        const ds4_qwen4exp_state *state,
        void *data,
        uint64_t data_size) {
    if (!state || !data) return false;
    const uint64_t expected = ds4_qwen4exp_state_serialized_size(state);
    if (expected == 0 || expected > SIZE_MAX || data_size != expected) {
        return false;
    }

    qwen4exp_state_writer writer = {
        .data = data,
        .size = data_size,
        .offset = 0,
    };
    const bool ok = qwen4exp_state_write_u32(
                            &writer, DS4_QWEN4EXP_STATE_MAGIC) &&
                    qwen4exp_state_write_u32(
                            &writer, DS4_QWEN4EXP_STATE_VERSION) &&
                    qwen4exp_state_write_u64(&writer, expected) &&
                    qwen4exp_state_write_config(&writer, &state->config) &&
                    qwen4exp_state_write_u32(&writer, state->position) &&
                    qwen4exp_state_write_u32(&writer,
                                             state->ple_history_len) &&
                    qwen4exp_state_write_u64(&writer, 0) &&
                    qwen4exp_state_write_payload(&writer, state);
    if (!ok || writer.offset != expected) return false;

    const uint64_t checksum = qwen4exp_state_checksum(
            (const uint8_t *)data, expected);
    qwen4exp_state_writer checksum_writer = {
        .data = (uint8_t *)data +
                DS4_QWEN4EXP_STATE_FIXED_BYTES - sizeof(uint64_t),
        .size = sizeof(uint64_t),
        .offset = 0,
    };
    return qwen4exp_state_write_u64(&checksum_writer, checksum);
}

bool ds4_qwen4exp_state_deserialize(
        ds4_qwen4exp_state *state,
        const void *data,
        uint64_t data_size) {
    if (!state || !data || data_size > SIZE_MAX ||
        data_size < DS4_QWEN4EXP_STATE_FIXED_BYTES) {
        return false;
    }

    qwen4exp_state_reader reader = {
        .data = data,
        .size = data_size,
        .offset = 0,
    };
    uint32_t magic = 0, version = 0, position = 0, ple_history_len = 0;
    uint64_t encoded_size = 0, encoded_checksum = 0;
    ds4_qwen4exp_state_config config;
    uint64_t expected_size = 0;
    if (!qwen4exp_state_read_u32(&reader, &magic) ||
        !qwen4exp_state_read_u32(&reader, &version) ||
        !qwen4exp_state_read_u64(&reader, &encoded_size) ||
        !qwen4exp_state_read_config(&reader, &config) ||
        !qwen4exp_state_read_u32(&reader, &position) ||
        !qwen4exp_state_read_u32(&reader, &ple_history_len) ||
        !qwen4exp_state_read_u64(&reader, &encoded_checksum) ||
        magic != DS4_QWEN4EXP_STATE_MAGIC ||
        version != DS4_QWEN4EXP_STATE_VERSION || encoded_size != data_size ||
        !qwen4exp_state_config_valid(&config) ||
        !qwen4exp_state_config_equal(&config, &state->config) ||
        position > state->config.context_length ||
        ple_history_len > qwen4exp_state_ple_history_capacity(&config) ||
        !qwen4exp_state_serialized_size_for(&config, position, &expected_size) ||
        expected_size != data_size ||
        encoded_checksum != qwen4exp_state_checksum(
                (const uint8_t *)data, data_size)) {
        return false;
    }

    state->position = position;
    state->ple_history_len = ple_history_len;
    if (!qwen4exp_state_read_payload(&reader, state) ||
        reader.offset != data_size) return false;
    return true;
}

bool ds4_qwen4exp_state_checkpoint_save(
        const ds4_qwen4exp_state *state,
        ds4_qwen4exp_state_checkpoint *checkpoint) {
    if (!state || !checkpoint) return false;
    const uint64_t size = ds4_qwen4exp_state_serialized_size(state);
    if (size == 0 || size > SIZE_MAX) return false;
    uint8_t *data = malloc((size_t)size);
    if (!data || !ds4_qwen4exp_state_serialize(state, data, size)) {
        free(data);
        return false;
    }
    free(checkpoint->data);
    checkpoint->data = data;
    checkpoint->size = size;
    return true;
}

bool ds4_qwen4exp_state_rewind(
        ds4_qwen4exp_state *state,
        const ds4_qwen4exp_state_checkpoint *checkpoint) {
    if (!checkpoint || !checkpoint->data) return false;
    return ds4_qwen4exp_state_deserialize(state, checkpoint->data,
                                          checkpoint->size);
}

void ds4_qwen4exp_state_checkpoint_free(
        ds4_qwen4exp_state_checkpoint *checkpoint) {
    if (!checkpoint) return;
    free(checkpoint->data);
    checkpoint->data = NULL;
    checkpoint->size = 0;
}

/* AUDIT-2026-09-14 §7.3/P3: GDN head partitions (pure, Qwen-only).
 * First delivery splits value heads contiguously and replicates Q/K;
 * the modulo-16 Q/K mapping is what makes a contiguous Q/K halving wrong.
 * Not consulted by any execution path yet — scaffolding for P3. */
bool ds4_qwen_gdn_head_partition_contiguous(uint32_t rank, uint32_t world,
                                             uint32_t value_head_count,
                                             uint32_t qk_head_count,
                                             ds4_qwen_gdn_head_part *out) {
    if (!out || world != 2u || rank > 1u || value_head_count == 0u ||
        (value_head_count & 1u) != 0u || qk_head_count == 0u)
        return false;
    const uint32_t half = value_head_count / 2u;
    /* Q8_K output blocks are 256 values = 2 value heads of 128: each half
     * must hold whole pairs, i.e. an even head count per rank. */
    if ((half & 1u) != 0u) return false;
    out->value_begin = rank ? half : 0u;
    out->value_end = rank ? value_head_count : half;
    out->qk_begin = 0u;
    out->qk_end = qk_head_count;
    out->qk_replicated = 1;
    return true;
}

bool ds4_qwen_gdn_value_mask_grouped(uint32_t rank, uint32_t world,
                                      uint32_t value_head_count,
                                      uint32_t qk_head_count,
                                      uint64_t *mask_out) {
    if (!mask_out || world != 2u || rank > 1u || value_head_count == 0u ||
        value_head_count > 64u || qk_head_count == 0u ||
        (qk_head_count & 1u) != 0u)
        return false;
    const uint32_t qk_half = qk_head_count / 2u;
    uint64_t mask = 0u;
    for (uint32_t v = 0; v < value_head_count; v++) {
        const uint32_t q = v % qk_head_count;
        const int owned = (q < qk_half) ? (rank == 0u) : (rank == 1u);
        if (owned) mask |= (UINT64_C(1) << v);
    }
    *mask_out = mask;
    return true;
}

/* AUDIT-2026-09-14 §7.4/P4: QSA GQA partition (pure, Qwen-only).
 * 12 query heads + the matching KV head per rank.  Not consulted by any
 * execution path yet — scaffolding for P4. */
bool ds4_qwen_qsa_head_partition(uint32_t rank, uint32_t world,
                                 uint32_t q_head_count,
                                 uint32_t kv_head_count,
                                 ds4_qwen_qsa_head_part *out) {
    if (!out || world != 2u || rank > 1u || q_head_count == 0u ||
        (q_head_count & 1u) != 0u || kv_head_count != world)
        return false;
    const uint32_t half = q_head_count / 2u;
    out->q_begin = rank ? half : 0u;
    out->q_end = rank ? q_head_count : half;
    out->kv_head = rank;
    return true;
}

/* =========================================================================
 * Qwen MTP predictor reference (plan_mtp.md §3).
 * ========================================================================= */

struct ds4_qwen4exp_mtp_state {
    ds4_qwen4exp_mtp_config cfg;
    uint32_t position;
    uint32_t width;   /* selected-cell scratch capacity */

    float *en, *hn, *rprime, *ep, *cat, *xn, *low, *hc_gate, *inject;
    float *mixed, *block_out;
    float *qg, *q, *gate, *k, *v, *attn_out;
    float *index_q, *index_k, *index_keys, *index_raw;
    float *scores;
    float *router, *sel_weight, *exp_gate, *exp_up, *exp_out;
    float *logits;
    float *k_cache, *v_cache;
    float *rowbuf;
    uint32_t *cell_blocks, *selected, *sel_index;
};

bool ds4_qwen4exp_default_mtp_config(ds4_qwen4exp_mtp_config *out) {
    const ds4_qwen4exp_profile *p = ds4_qwen4exp_default_profile();
    if (!out) return false;
    memset(out, 0, sizeof(*out));
    out->n_embd = p->n_embd;
    out->n_streams = p->n_hc;
    out->hc_low_rank = p->hc_low_rank;
    out->n_vocab = p->n_vocab;
    out->n_head = p->n_attention_head;
    out->n_head_kv = p->n_attention_head_kv;
    out->head_dim = p->attention_head_dim;
    out->rotary_dim = p->attention_rotary_dim;
    out->rope_freq_base = 10000000.0f;
    out->n_indexer_head = p->n_indexer_head;
    out->indexer_head_dim = p->indexer_head_dim;
    out->indexer_top_k = p->indexer_top_k;
    out->indexer_compress_ratio = p->indexer_compress_ratio;
    out->n_expert = p->n_expert;
    out->n_expert_used = p->n_expert_used;
    out->n_expert_ff = p->n_expert_ff;
    out->n_expert_shared_ff = p->n_expert_shared_ff;
    /* The plan explicitly forbids defaulting to the GGUF's 262144 maximum:
     * the caller sizes the predictor cache with the requested context. */
    out->context_length = 9216u;
    out->eps = 1.0e-6f;
    return true;
}

static bool mtp_config_valid(const ds4_qwen4exp_mtp_config *c) {
    if (!c || c->n_embd == 0 || c->n_streams == 0 ||
        c->n_streams > 16u || c->hc_low_rank == 0 || c->n_vocab == 0 ||
        c->n_head == 0 || c->n_head_kv == 0 ||
        c->n_head % c->n_head_kv != 0 || c->head_dim == 0 ||
        (c->head_dim & 1u) != 0 || c->rotary_dim > c->head_dim ||
        (c->rotary_dim & 1u) != 0 || c->n_indexer_head == 0 ||
        c->indexer_head_dim == 0 || c->indexer_top_k == 0 ||
        c->indexer_compress_ratio == 0 || c->n_expert == 0 ||
        c->n_expert_used == 0 || c->n_expert_used > c->n_expert ||
        c->n_expert_ff == 0 || c->context_length == 0 ||
        !isfinite(c->rope_freq_base) || c->rope_freq_base <= 0.0f ||
        !isfinite(c->eps) || c->eps < 0.0f || (c->n_embd % 32u) != 0) {
        return false;
    }
    const uint64_t hc_dim = (uint64_t)c->n_streams * c->n_embd;
    const uint64_t q_dim = (uint64_t)c->n_head * c->head_dim;
    const uint64_t kv_dim = (uint64_t)c->n_head_kv * c->head_dim;
    const uint64_t idx_dim = (uint64_t)c->n_indexer_head * c->indexer_head_dim;
    if (hc_dim > UINT32_MAX || q_dim > UINT32_MAX || kv_dim > UINT32_MAX ||
        idx_dim > UINT32_MAX) {
        return false;
    }
    /* The selector width must fit the uint32 selected buffer. */
    const uint64_t width = (uint64_t)c->indexer_top_k +
                           c->indexer_compress_ratio - 1u;
    if (width > c->context_length && c->context_length > UINT32_MAX) {
        return false;
    }
    return true;
}

static float *mtp_alloc_f32(uint64_t n) {
    if (n == 0 || n > SIZE_MAX / sizeof(float)) return NULL;
    return (float *)calloc((size_t)n, sizeof(float));
}

static uint32_t *mtp_alloc_u32(uint64_t n) {
    if (n == 0 || n > SIZE_MAX / sizeof(uint32_t)) return NULL;
    return (uint32_t *)calloc((size_t)n, sizeof(uint32_t));
}

ds4_qwen4exp_mtp_state *ds4_qwen4exp_mtp_state_create(
        const ds4_qwen4exp_mtp_config *config) {
    if (!mtp_config_valid(config)) return NULL;
    ds4_qwen4exp_mtp_state *s =
        (ds4_qwen4exp_mtp_state *)calloc(1, sizeof(*s));
    if (!s) return NULL;
    s->cfg = *config;
    const uint64_t E = config->n_embd;
    const uint64_t HC = config->n_streams;
    const uint64_t rank = config->hc_low_rank;
    const uint64_t hc_dim = HC * E;
    const uint64_t q_dim = (uint64_t)config->n_head * config->head_dim;
    const uint64_t kv_dim = (uint64_t)config->n_head_kv * config->head_dim;
    const uint64_t idx_dim =
        (uint64_t)config->n_indexer_head * config->indexer_head_dim;
    const uint64_t Di = config->indexer_head_dim;
    const uint64_t ctx = config->context_length;
    const uint64_t width64 = (uint64_t)config->indexer_top_k +
                             config->indexer_compress_ratio - 1u;
    const uint32_t width =
        (uint32_t)(width64 < ctx ? width64 : ctx);
    const uint64_t max_ff = config->n_expert_ff > config->n_expert_shared_ff
        ? config->n_expert_ff : config->n_expert_shared_ff;
    uint64_t row = hc_dim;
    if (q_dim > row) row = q_dim;
    if (2u * E > row) row = 2u * E;
    if (max_ff > row) row = max_ff;
    if (rank > row) row = rank;
    if (Di > row) row = Di;
    s->width = width;

    s->en = mtp_alloc_f32(E);
    s->hn = mtp_alloc_f32(hc_dim);
    s->rprime = mtp_alloc_f32(hc_dim);
    s->ep = mtp_alloc_f32(E);
    s->cat = mtp_alloc_f32(2u * E);
    s->xn = mtp_alloc_f32(hc_dim);
    s->low = mtp_alloc_f32(rank);
    s->hc_gate = mtp_alloc_f32(hc_dim);
    s->inject = mtp_alloc_f32(HC);
    s->mixed = mtp_alloc_f32(E);
    s->block_out = mtp_alloc_f32(E);
    s->qg = mtp_alloc_f32(2u * q_dim);
    s->q = mtp_alloc_f32(q_dim);
    s->gate = mtp_alloc_f32(q_dim);
    s->k = mtp_alloc_f32(kv_dim);
    s->v = mtp_alloc_f32(kv_dim);
    s->attn_out = mtp_alloc_f32(q_dim);
    s->index_q = mtp_alloc_f32(idx_dim);
    s->index_k = mtp_alloc_f32(Di);
    s->index_keys = mtp_alloc_f32(ctx * Di);
    s->index_raw = mtp_alloc_f32(ctx * Di);
    s->scores = mtp_alloc_f32(width);
    s->router = mtp_alloc_f32(config->n_expert);
    s->sel_weight = mtp_alloc_f32(config->n_expert_used);
    s->exp_gate = mtp_alloc_f32(max_ff);
    s->exp_up = mtp_alloc_f32(max_ff);
    s->exp_out = mtp_alloc_f32(E);
    s->logits = mtp_alloc_f32(config->n_vocab);
    s->k_cache = mtp_alloc_f32(ctx * kv_dim);
    s->v_cache = mtp_alloc_f32(ctx * kv_dim);
    s->rowbuf = mtp_alloc_f32(row);
    s->cell_blocks = mtp_alloc_u32(ctx);
    s->selected = mtp_alloc_u32(width);
    s->sel_index = mtp_alloc_u32(config->n_expert_used);
    if (!s->en || !s->hn || !s->rprime || !s->ep || !s->cat || !s->xn ||
        !s->low || !s->hc_gate || !s->inject || !s->mixed || !s->block_out ||
        !s->qg || !s->q || !s->gate || !s->k || !s->v || !s->attn_out ||
        !s->index_q || !s->index_k || !s->index_keys || !s->index_raw ||
        !s->scores || !s->router || !s->sel_weight || !s->exp_gate ||
        !s->exp_up || !s->exp_out || !s->logits || !s->k_cache ||
        !s->v_cache || !s->rowbuf || !s->cell_blocks || !s->selected ||
        !s->sel_index) {
        ds4_qwen4exp_mtp_state_free(s);
        return NULL;
    }
    return s;
}

void ds4_qwen4exp_mtp_state_free(ds4_qwen4exp_mtp_state *s) {
    if (!s) return;
    free(s->en);
    free(s->hn);
    free(s->rprime);
    free(s->ep);
    free(s->cat);
    free(s->xn);
    free(s->low);
    free(s->hc_gate);
    free(s->inject);
    free(s->mixed);
    free(s->block_out);
    free(s->qg);
    free(s->q);
    free(s->gate);
    free(s->k);
    free(s->v);
    free(s->attn_out);
    free(s->index_q);
    free(s->index_k);
    free(s->index_keys);
    free(s->index_raw);
    free(s->scores);
    free(s->router);
    free(s->sel_weight);
    free(s->exp_gate);
    free(s->exp_up);
    free(s->exp_out);
    free(s->logits);
    free(s->k_cache);
    free(s->v_cache);
    free(s->rowbuf);
    free(s->cell_blocks);
    free(s->selected);
    free(s->sel_index);
    free(s);
}

void ds4_qwen4exp_mtp_state_reset(ds4_qwen4exp_mtp_state *state) {
    if (!state) return;
    state->position = 0;
    const uint64_t E = state->cfg.n_embd;
    const uint64_t HC = state->cfg.n_streams;
    const uint64_t hc_dim = HC * E;
    const uint64_t q_dim = (uint64_t)state->cfg.n_head * state->cfg.head_dim;
    const uint64_t kv_dim =
        (uint64_t)state->cfg.n_head_kv * state->cfg.head_dim;
    const uint64_t idx_dim = (uint64_t)state->cfg.n_indexer_head *
                             state->cfg.indexer_head_dim;
    const uint64_t ctx = state->cfg.context_length;
    memset(state->en, 0, (size_t)E * sizeof(float));
    memset(state->hn, 0, (size_t)hc_dim * sizeof(float));
    memset(state->rprime, 0, (size_t)hc_dim * sizeof(float));
    memset(state->ep, 0, (size_t)E * sizeof(float));
    memset(state->cat, 0, (size_t)(2u * E) * sizeof(float));
    memset(state->xn, 0, (size_t)hc_dim * sizeof(float));
    memset(state->low, 0, (size_t)state->cfg.hc_low_rank * sizeof(float));
    memset(state->hc_gate, 0, (size_t)hc_dim * sizeof(float));
    memset(state->inject, 0, (size_t)HC * sizeof(float));
    memset(state->mixed, 0, (size_t)E * sizeof(float));
    memset(state->block_out, 0, (size_t)E * sizeof(float));
    memset(state->qg, 0, (size_t)(2u * q_dim) * sizeof(float));
    memset(state->q, 0, (size_t)q_dim * sizeof(float));
    memset(state->gate, 0, (size_t)q_dim * sizeof(float));
    memset(state->k, 0, (size_t)kv_dim * sizeof(float));
    memset(state->v, 0, (size_t)kv_dim * sizeof(float));
    memset(state->attn_out, 0, (size_t)q_dim * sizeof(float));
    memset(state->index_q, 0, (size_t)idx_dim * sizeof(float));
    memset(state->k_cache, 0, (size_t)(ctx * kv_dim) * sizeof(float));
    memset(state->v_cache, 0, (size_t)(ctx * kv_dim) * sizeof(float));
    memset(state->index_raw, 0,
           (size_t)(ctx * state->cfg.indexer_head_dim) * sizeof(float));
}

uint32_t ds4_qwen4exp_mtp_state_position(
        const ds4_qwen4exp_mtp_state *state) {
    return state ? state->position : 0u;
}

static bool mtp_row_bytes(uint32_t dtype, uint32_t in_dim, uint64_t *out) {
    if (!out || in_dim == 0) return false;
    switch (dtype) {
    case DS4_QWEN4EXP_MTP_DTYPE_Q8_0:
        if ((in_dim % 32u) != 0u) return false;
        *out = (uint64_t)(in_dim / 32u) * 34u;
        return true;
    case DS4_QWEN4EXP_MTP_DTYPE_F32:
        *out = (uint64_t)in_dim * sizeof(float);
        return true;
    case DS4_QWEN4EXP_MTP_DTYPE_BF16:
        *out = (uint64_t)in_dim * sizeof(uint16_t);
        return true;
    default:
        return false;
    }
}

static bool mtp_decode_row(const ds4_qwen4exp_mtp_tensor *t, uint64_t row,
                           uint32_t in_dim, float *out) {
    uint64_t row_bytes = 0;
    if (!t || !t->data || !out ||
        !mtp_row_bytes(t->dtype, in_dim, &row_bytes)) {
        return false;
    }
    if (row > UINT64_MAX / row_bytes) return false;
    const uint64_t offset = row * row_bytes;
    if (offset > t->bytes || row_bytes > t->bytes - offset) return false;
    const uint8_t *p = (const uint8_t *)t->data + offset;
    switch (t->dtype) {
    case DS4_QWEN4EXP_MTP_DTYPE_F32:
        memcpy(out, p, (size_t)in_dim * sizeof(float));
        return true;
    case DS4_QWEN4EXP_MTP_DTYPE_BF16:
        for (uint32_t i = 0; i < in_dim; i++) {
            uint16_t h;
            memcpy(&h, p + (size_t)i * sizeof(h), sizeof(h));
            const uint32_t bits = (uint32_t)h << 16;
            memcpy(&out[i], &bits, sizeof(bits));
        }
        return true;
    case DS4_QWEN4EXP_MTP_DTYPE_Q8_0: {
        const uint32_t blocks = in_dim / 32u;
        for (uint32_t b = 0; b < blocks; b++, p += 34u) {
            uint16_t dh;
            memcpy(&dh, p, sizeof(dh));
            const float d = qwen4exp_f16_to_f32(dh);
            const int8_t *qs = (const int8_t *)(const void *)(p + 2u);
            for (uint32_t j = 0; j < 32u; j++) {
                out[b * 32u + j] = d * (float)qs[j];
            }
        }
        return true;
    }
    default:
        return false;
    }
}

/* Matrix-vector product over `n_rows` rows of `t` starting at `row0`.
 * `rowbuf` must hold `in_dim` floats; the caller owns it so hot loops never
 * allocate. */
static bool mtp_matvec_rows(const ds4_qwen4exp_mtp_tensor *t, uint64_t row0,
                            uint64_t n_rows, uint32_t in_dim,
                            const float *x, float *out, float *rowbuf) {
    uint64_t row_bytes = 0;
    if (!t || !x || !out || !rowbuf ||
        !mtp_row_bytes(t->dtype, in_dim, &row_bytes)) {
        return false;
    }
    if (t->bytes % row_bytes != 0) return false;
    const uint64_t total_rows = t->bytes / row_bytes;
    if (row0 > total_rows || n_rows > total_rows - row0) return false;
    for (uint64_t r = 0; r < n_rows; r++) {
        if (!mtp_decode_row(t, row0 + r, in_dim, rowbuf)) return false;
        double acc = 0.0;
        for (uint32_t i = 0; i < in_dim; i++) {
            acc += (double)rowbuf[i] * (double)x[i];
        }
        out[r] = (float)acc;
    }
    return true;
}

static bool mtp_rms_norm_weight(const float *x, const float *g, uint32_t n,
                                float eps, float *out) {
    if (!x || !out || n == 0) return false;
    double ss = 0.0;
    for (uint32_t i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    const float scale = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    for (uint32_t i = 0; i < n; i++) {
        out[i] = x[i] * scale * (g ? g[i] : 1.0f);
    }
    return true;
}

static uint16_t qwen4exp_f32_to_f16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = bits & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        const uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_mant = mant >> shift;
        const uint32_t round_bit = (mant >> (shift - 1)) & 1u;
        const uint32_t sticky = mant & ((1u << (shift - 1)) - 1u);
        if (round_bit && (sticky || (half_mant & 1u))) half_mant++;
        return (uint16_t)(sign | half_mant);
    }
    if (exp >= 31) {
        if (((bits >> 23) & 0xffu) == 0xffu && mant != 0) {
            return (uint16_t)(sign | 0x7e00u);
        }
        return (uint16_t)(sign | 0x7c00u);
    }
    if (mant & 0x1000u) {
        mant += 0x2000u;
        if (mant & 0x800000u) {
            mant = 0;
            exp++;
            if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static float qwen4exp_sigmoid_stable(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    const float e = expf(x);
    return e / (1.0f + e);
}

/* NEOX pairing identical to qwen_apply_rope_mrope in the executor: channel i
 * pairs with i + rotary_dim/2 inside the first rotary_dim channels, and text
 * uses one scalar position for every section. */
static void mtp_rope(float *values, uint32_t heads, uint32_t head_dim,
                     uint32_t rotary_dim, float freq_base,
                     uint32_t position) {
    if (rotary_dim > head_dim) rotary_dim = head_dim;
    if ((rotary_dim & 1u) != 0u) rotary_dim--;
    const uint32_t half = rotary_dim / 2u;
    for (uint32_t h = 0; h < heads; h++) {
        float *v = values + (uint64_t)h * head_dim;
        for (uint32_t i = 0; i < half; i++) {
            const float exponent = -2.0f * (float)i / (float)rotary_dim;
            const float theta = powf(freq_base, exponent);
            const float angle = (float)position * theta;
            const float c = cosf(angle);
            const float s = sinf(angle);
            const float a = v[i];
            const float b = v[i + half];
            v[i] = a * c - b * s;
            v[i + half] = a * s + b * c;
        }
    }
}

static bool mtp_check_2d(const ds4_qwen4exp_mtp_tensor *t, uint32_t dtype,
                         uint32_t in_dim, uint64_t out_dim) {
    uint64_t row_bytes = 0;
    if (!t || !t->data || t->dtype != dtype ||
        !mtp_row_bytes(dtype, in_dim, &row_bytes)) {
        return false;
    }
    return out_dim <= UINT64_MAX / row_bytes &&
           t->bytes == out_dim * row_bytes;
}

static bool mtp_check_experts(const ds4_qwen4exp_mtp_tensor *t, uint32_t dtype,
                              uint32_t in_dim, uint64_t ff,
                              uint64_t n_experts) {
    uint64_t row_bytes = 0;
    if (!t || !t->data || t->dtype != dtype ||
        !mtp_row_bytes(dtype, in_dim, &row_bytes)) {
        return false;
    }
    return ff <= UINT64_MAX / n_experts &&
           ff * n_experts <= UINT64_MAX / row_bytes &&
           t->bytes == ff * n_experts * row_bytes;
}

static bool mtp_check_f32_1d(const ds4_qwen4exp_mtp_tensor *t, uint64_t n) {
    return t && t->data && t->dtype == DS4_QWEN4EXP_MTP_DTYPE_F32 &&
           n <= UINT64_MAX / sizeof(float) &&
           t->bytes == n * sizeof(float);
}

/* Validate the whole 34-tensor predictor contract before any arithmetic. */
static bool mtp_check_tensors(const ds4_qwen4exp_mtp_config *c,
                              const ds4_qwen4exp_mtp_tensor *t) {
    const uint32_t E = c->n_embd;
    const uint64_t HC = c->n_streams;
    const uint32_t hc_dim = (uint32_t)(HC * E);
    const uint32_t q_dim = c->n_head * c->head_dim;
    const uint32_t kv_dim = c->n_head_kv * c->head_dim;
    const uint32_t idx_dim = c->n_indexer_head * c->indexer_head_dim;
    const uint32_t Di = c->indexer_head_dim;
    return mtp_check_2d(&t[DS4_QWEN4EXP_MTP_TOKEN_EMBD],
                        DS4_QWEN4EXP_MTP_DTYPE_Q8_0, E, c->n_vocab) &&
           mtp_check_2d(&t[DS4_QWEN4EXP_MTP_OUTPUT],
                        DS4_QWEN4EXP_MTP_DTYPE_Q8_0, E, c->n_vocab) &&
           mtp_check_2d(&t[DS4_QWEN4EXP_MTP_ATTN_K],
                        DS4_QWEN4EXP_MTP_DTYPE_Q8_0, E, kv_dim) &&
           mtp_check_2d(&t[DS4_QWEN4EXP_MTP_ATTN_Q],
                        DS4_QWEN4EXP_MTP_DTYPE_Q8_0, E, 2u * q_dim) &&
           mtp_check_2d(&t[DS4_QWEN4EXP_MTP_ATTN_V],
                        DS4_QWEN4EXP_MTP_DTYPE_Q8_0, E, kv_dim) &&
           mtp_check_2d(&t[DS4_QWEN4EXP_MTP_ATTN_OUTPUT],
                        DS4_QWEN4EXP_MTP_DTYPE_Q8_0, q_dim, E) &&
           mtp_check_2d(&t[DS4_QWEN4EXP_MTP_FFN_GATE_INP],
                        DS4_QWEN4EXP_MTP_DTYPE_F32, E, c->n_expert) &&
           mtp_check_2d(&t[DS4_QWEN4EXP_MTP_FFN_GATE_SHEXP],
                        DS4_QWEN4EXP_MTP_DTYPE_Q8_0, E,
                        c->n_expert_shared_ff) &&
           mtp_check_2d(&t[DS4_QWEN4EXP_MTP_FFN_UP_SHEXP],
                        DS4_QWEN4EXP_MTP_DTYPE_Q8_0, E,
                        c->n_expert_shared_ff) &&
           mtp_check_2d(&t[DS4_QWEN4EXP_MTP_FFN_DOWN_SHEXP],
                        DS4_QWEN4EXP_MTP_DTYPE_Q8_0,
                        c->n_expert_shared_ff, E) &&
           mtp_check_experts(&t[DS4_QWEN4EXP_MTP_FFN_GATE_EXPS],
                             DS4_QWEN4EXP_MTP_DTYPE_Q8_0, E,
                             c->n_expert_ff, c->n_expert) &&
           mtp_check_experts(&t[DS4_QWEN4EXP_MTP_FFN_UP_EXPS],
                             DS4_QWEN4EXP_MTP_DTYPE_Q8_0, E,
                             c->n_expert_ff, c->n_expert) &&
           mtp_check_experts(&t[DS4_QWEN4EXP_MTP_FFN_DOWN_EXPS],
                             DS4_QWEN4EXP_MTP_DTYPE_Q8_0, c->n_expert_ff,
                             E, c->n_expert) &&
           mtp_check_2d(&t[DS4_QWEN4EXP_MTP_HC_ATTN_DOWN],
                        DS4_QWEN4EXP_MTP_DTYPE_Q8_0, hc_dim,
                        c->hc_low_rank) &&
           mtp_check_2d(&t[DS4_QWEN4EXP_MTP_HC_ATTN_UP],
                        DS4_QWEN4EXP_MTP_DTYPE_Q8_0, c->hc_low_rank,
                        hc_dim) &&
           mtp_check_2d(&t[DS4_QWEN4EXP_MTP_HC_ATTN_INJECT],
                        DS4_QWEN4EXP_MTP_DTYPE_Q8_0, hc_dim, HC) &&
           mtp_check_2d(&t[DS4_QWEN4EXP_MTP_HC_FFN_DOWN],
                        DS4_QWEN4EXP_MTP_DTYPE_Q8_0, hc_dim,
                        c->hc_low_rank) &&
           mtp_check_2d(&t[DS4_QWEN4EXP_MTP_HC_FFN_UP],
                        DS4_QWEN4EXP_MTP_DTYPE_Q8_0, c->hc_low_rank,
                        hc_dim) &&
           mtp_check_2d(&t[DS4_QWEN4EXP_MTP_HC_FFN_INJECT],
                        DS4_QWEN4EXP_MTP_DTYPE_Q8_0, hc_dim, HC) &&
           mtp_check_2d(&t[DS4_QWEN4EXP_MTP_NEXTN_HC_HEAD_DOWN],
                        DS4_QWEN4EXP_MTP_DTYPE_Q8_0, hc_dim,
                        c->hc_low_rank) &&
           mtp_check_2d(&t[DS4_QWEN4EXP_MTP_NEXTN_HC_HEAD_UP],
                        DS4_QWEN4EXP_MTP_DTYPE_Q8_0, c->hc_low_rank,
                        hc_dim) &&
           mtp_check_2d(&t[DS4_QWEN4EXP_MTP_NEXTN_EH_PROJ],
                        DS4_QWEN4EXP_MTP_DTYPE_Q8_0, 2u * E, E) &&
           mtp_check_2d(&t[DS4_QWEN4EXP_MTP_INDEXER_K_PROJ],
                        DS4_QWEN4EXP_MTP_DTYPE_BF16, E, Di) &&
           mtp_check_2d(&t[DS4_QWEN4EXP_MTP_INDEXER_Q_PROJ],
                        DS4_QWEN4EXP_MTP_DTYPE_BF16, E, idx_dim) &&
           mtp_check_f32_1d(&t[DS4_QWEN4EXP_MTP_ATTN_K_NORM],
                           c->head_dim) &&
           mtp_check_f32_1d(&t[DS4_QWEN4EXP_MTP_ATTN_Q_NORM],
                           c->head_dim) &&
           mtp_check_f32_1d(&t[DS4_QWEN4EXP_MTP_HC_ATTN_NORM], hc_dim) &&
           mtp_check_f32_1d(&t[DS4_QWEN4EXP_MTP_HC_FFN_NORM], hc_dim) &&
           mtp_check_f32_1d(&t[DS4_QWEN4EXP_MTP_NEXTN_HC_HEAD_NORM],
                           hc_dim) &&
           mtp_check_f32_1d(&t[DS4_QWEN4EXP_MTP_NEXTN_ENORM], E) &&
           mtp_check_f32_1d(&t[DS4_QWEN4EXP_MTP_NEXTN_HNORM], hc_dim) &&
           mtp_check_f32_1d(&t[DS4_QWEN4EXP_MTP_FFN_GATE_INP_SHEXP], E) &&
           mtp_check_f32_1d(&t[DS4_QWEN4EXP_MTP_INDEXER_K_NORM], Di) &&
           mtp_check_f32_1d(&t[DS4_QWEN4EXP_MTP_INDEXER_Q_NORM], Di);
}

/* Hyper-connection mix with an optional scatter inject.  Mirrors
 * ds4_qwen4exp_hc_mix_f32 but reads quantized weights on demand. */
static bool mtp_hc_mix(const ds4_qwen4exp_mtp_config *c,
                       const ds4_qwen4exp_mtp_tensor *norm_t,
                       const ds4_qwen4exp_mtp_tensor *down_t,
                       const ds4_qwen4exp_mtp_tensor *up_t,
                       const ds4_qwen4exp_mtp_tensor *inject_t,
                       const float *residual,
                       ds4_qwen4exp_mtp_state *s,
                       float *mixed, float *inject_out) {
    const uint32_t E = c->n_embd;
    const uint32_t HC = c->n_streams;
    const uint32_t rank = c->hc_low_rank;
    const uint32_t hc_dim = HC * E;
    const float *norm = (const float *)norm_t->data;
    for (uint32_t stream = 0; stream < HC; stream++) {
        const uint64_t base = (uint64_t)stream * E;
        if (!mtp_rms_norm_weight(residual + base, norm + base, E, c->eps,
                                 s->xn + base)) {
            return false;
        }
    }
    if (!mtp_matvec_rows(down_t, 0, rank, hc_dim, s->xn, s->low,
                         s->rowbuf)) {
        return false;
    }
    for (uint32_t r = 0; r < rank; r++) {
        const float v = s->low[r] / (float)HC;
        s->low[r] = v / (1.0f + expf(-v));
    }
    if (!mtp_matvec_rows(up_t, 0, hc_dim, rank, s->low, s->hc_gate,
                         s->rowbuf)) {
        return false;
    }
    for (uint32_t d = 0; d < E; d++) {
        float sum = 0.0f;
        for (uint32_t stream = 0; stream < HC; stream++) {
            const uint32_t i = stream * E + d;
            sum += s->xn[i] * qwen4exp_sigmoid_stable(s->hc_gate[i]);
        }
        mixed[d] = sum / (float)HC;
    }
    if (inject_out) {
        if (!inject_t ||
            !mtp_matvec_rows(inject_t, 0, HC, hc_dim, s->xn, inject_out,
                             s->rowbuf)) {
            return false;
        }
    }
    return true;
}

static bool mtp_hc_combine(const ds4_qwen4exp_mtp_config *c,
                           const float *inject, const float *block_out,
                           float *residual) {
    const uint32_t E = c->n_embd;
    const uint32_t HC = c->n_streams;
    for (uint32_t stream = 0; stream < HC; stream++) {
        const float scale =
            2.0f * qwen4exp_sigmoid_stable(inject[stream] / (float)HC);
        float *dst = residual + (uint64_t)stream * E;
        for (uint32_t d = 0; d < E; d++) dst[d] += block_out[d] * scale;
    }
    return true;
}

/* One predictor QSA step: own projections, own cache slot, raw-cell selector
 * contract (plan_mtp.md §3 item 4). */
static bool mtp_qsa_step(const ds4_qwen4exp_mtp_config *c,
                         const ds4_qwen4exp_mtp_tensor *t,
                         ds4_qwen4exp_mtp_state *s,
                         const float *input, uint32_t position,
                         float *block_out) {
    const uint32_t E = c->n_embd;
    const uint32_t H = c->n_head;
    const uint32_t Hkv = c->n_head_kv;
    const uint32_t D = c->head_dim;
    const uint32_t q_dim = H * D;
    const uint32_t kv_dim = Hkv * D;
    const uint32_t Hi = c->n_indexer_head;
    const uint32_t Di = c->indexer_head_dim;
    if (!mtp_matvec_rows(&t[DS4_QWEN4EXP_MTP_ATTN_Q], 0, 2u * q_dim, E,
                         input, s->qg, s->rowbuf) ||
        !mtp_matvec_rows(&t[DS4_QWEN4EXP_MTP_ATTN_K], 0, kv_dim, E, input,
                         s->k, s->rowbuf) ||
        !mtp_matvec_rows(&t[DS4_QWEN4EXP_MTP_ATTN_V], 0, kv_dim, E, input,
                         s->v, s->rowbuf)) {
        return false;
    }
    const float *q_norm = (const float *)t[DS4_QWEN4EXP_MTP_ATTN_Q_NORM].data;
    const float *k_norm = (const float *)t[DS4_QWEN4EXP_MTP_ATTN_K_NORM].data;
    for (uint32_t h = 0; h < H; h++) {
        const uint64_t src = (uint64_t)h * 2u * D;
        memcpy(s->q + (uint64_t)h * D, s->qg + src,
               (size_t)D * sizeof(float));
        memcpy(s->gate + (uint64_t)h * D, s->qg + src + D,
               (size_t)D * sizeof(float));
    }
    for (uint32_t h = 0; h < H; h++) {
        if (!mtp_rms_norm_weight(s->q + (uint64_t)h * D, q_norm, D, c->eps,
                                 s->q + (uint64_t)h * D)) {
            return false;
        }
    }
    mtp_rope(s->q, H, D, c->rotary_dim, c->rope_freq_base, position);
    for (uint32_t h = 0; h < Hkv; h++) {
        if (!mtp_rms_norm_weight(s->k + (uint64_t)h * D, k_norm, D, c->eps,
                                 s->k + (uint64_t)h * D)) {
            return false;
        }
    }
    mtp_rope(s->k, Hkv, D, c->rotary_dim, c->rope_freq_base, position);
    memcpy(s->k_cache + (uint64_t)position * kv_dim, s->k,
           (size_t)kv_dim * sizeof(float));
    memcpy(s->v_cache + (uint64_t)position * kv_dim, s->v,
           (size_t)kv_dim * sizeof(float));

    if (!mtp_matvec_rows(&t[DS4_QWEN4EXP_MTP_INDEXER_Q_PROJ], 0, Hi * Di, E,
                         input, s->index_q, s->rowbuf) ||
        !mtp_matvec_rows(&t[DS4_QWEN4EXP_MTP_INDEXER_K_PROJ], 0, Di, E,
                         input, s->index_k, s->rowbuf)) {
        return false;
    }
    memcpy(s->index_raw + (uint64_t)position * Di, s->index_k,
           (size_t)Di * sizeof(float));
    const float *iq_norm =
        (const float *)t[DS4_QWEN4EXP_MTP_INDEXER_Q_NORM].data;
    const float *ik_norm =
        (const float *)t[DS4_QWEN4EXP_MTP_INDEXER_K_NORM].data;
    for (uint32_t h = 0; h < Hi; h++) {
        if (!mtp_rms_norm_weight(s->index_q + (uint64_t)h * Di, iq_norm,
                                 Di, c->eps, s->index_q + (uint64_t)h * Di)) {
            return false;
        }
    }
    mtp_rope(s->index_q, Hi, Di, c->rotary_dim, c->rope_freq_base, position);

    const uint32_t n_kv = position + 1u;
    const uint32_t ratio = c->indexer_compress_ratio;
    const uint32_t n_blocks = (n_kv + ratio - 1u) / ratio;
    for (uint32_t b = 0; b < n_blocks; b++) {
        const uint32_t first = b * ratio;
        const uint32_t count = n_kv - first < ratio ? n_kv - first : ratio;
        memset(s->index_k, 0, (size_t)Di * sizeof(float));
        for (uint32_t j = 0; j < count; j++) {
            const float *raw =
                s->index_raw + (uint64_t)(first + j) * Di;
            for (uint32_t d = 0; d < Di; d++) s->index_k[d] += raw[d];
        }
        const float inv = 1.0f / (float)count;
        for (uint32_t d = 0; d < Di; d++) s->index_k[d] *= inv;
        if (!mtp_rms_norm_weight(s->index_k, ik_norm, Di, c->eps,
                                 s->index_k)) {
            return false;
        }
        mtp_rope(s->index_k, 1, Di, c->rotary_dim, c->rope_freq_base, first);
        for (uint32_t j = 0; j < count; j++) {
            const uint32_t cell = first + j;
            memcpy(s->index_keys + (uint64_t)cell * Di, s->index_k,
                   (size_t)Di * sizeof(float));
            s->cell_blocks[cell] = b;
        }
    }
    if (!ds4_qwen4exp_qsa_select_f32(
            s->index_q, s->index_keys, s->cell_blocks, NULL, 1u, Hi, n_kv,
            n_blocks, ratio, Di, c->indexer_top_k, s->selected)) {
        return false;
    }
    /* The selector emits exactly min(top_k + ratio - 1, n_kv) cells; the
     * state's width is only the scratch capacity and can be larger at low
     * depth, so never iterate past the actual result. */
    const uint64_t width64 = (uint64_t)c->indexer_top_k + ratio - 1u;
    const uint32_t n_selected = (uint32_t)(width64 < n_kv ? width64 : n_kv);

    const float scale = 1.0f / sqrtf((float)D);
    const uint32_t group = H / Hkv;
    for (uint32_t h = 0; h < H; h++) {
        const uint32_t kvh = h / group;
        const float *qh = s->q + (uint64_t)h * D;
        float max_score = -INFINITY;
        for (uint32_t slot = 0; slot < n_selected; slot++) {
            const uint32_t cell = s->selected[slot];
            const float *kh = s->k_cache + (uint64_t)cell * kv_dim +
                              (uint64_t)kvh * D;
            double dot = 0.0;
            for (uint32_t d = 0; d < D; d++) {
                dot += (double)qh[d] * (double)kh[d];
            }
            const float score = (float)dot * scale;
            s->scores[slot] = score;
            if (score > max_score) max_score = score;
        }
        double sum = 0.0;
        for (uint32_t slot = 0; slot < n_selected; slot++) {
            s->scores[slot] = expf(s->scores[slot] - max_score);
            sum += s->scores[slot];
        }
        if (!(sum > 0.0) || !isfinite(sum)) return false;
        for (uint32_t d = 0; d < D; d++) {
            double acc = 0.0;
            for (uint32_t slot = 0; slot < n_selected; slot++) {
                const uint32_t cell = s->selected[slot];
                const float *vh = s->v_cache + (uint64_t)cell * kv_dim +
                                  (uint64_t)kvh * D;
                acc += (double)s->scores[slot] * (double)vh[d];
            }
            s->attn_out[(uint64_t)h * D + d] = (float)(acc / sum);
        }
    }
    /* Local Qwen convention: the raw attention result is materialized
     * through F16 and only then multiplied by sigmoid(gate) (see the
     * executor's CPU QSA path and the Vulkan target graph). */
    for (uint32_t i = 0; i < q_dim; i++) {
        s->attn_out[i] =
            qwen4exp_f16_to_f32(qwen4exp_f32_to_f16(s->attn_out[i])) *
            qwen4exp_sigmoid_stable(s->gate[i]);
    }
    return mtp_matvec_rows(&t[DS4_QWEN4EXP_MTP_ATTN_OUTPUT], 0, E, q_dim,
                           s->attn_out, block_out, s->rowbuf);
}

/* Deterministic score-descending / expert-id-ascending top-k over raw router
 * logits, then softmax restricted to the selected logits (plan §3 item 5,
 * routed scale 1.0). */
static uint32_t mtp_route(const ds4_qwen4exp_mtp_config *c, const float *logits,
                          uint32_t *selected, float *weight) {
    const uint32_t K = c->n_expert_used;
    for (uint32_t i = 0; i < K; i++) {
        uint32_t best = c->n_expert;
        for (uint32_t e = 0; e < c->n_expert; e++) {
            bool used = false;
            for (uint32_t j = 0; j < i; j++) {
                if (selected[j] == e) {
                    used = true;
                    break;
                }
            }
            if (used) continue;
            if (best == c->n_expert || logits[e] > logits[best]) best = e;
        }
        if (best == c->n_expert) return 0;
        selected[i] = best;
    }
    float mx = -INFINITY;
    for (uint32_t i = 0; i < K; i++) {
        if (logits[selected[i]] > mx) mx = logits[selected[i]];
    }
    double sum = 0.0;
    for (uint32_t i = 0; i < K; i++) {
        weight[i] = expf(logits[selected[i]] - mx);
        sum += weight[i];
    }
    if (!(sum > 0.0) || !isfinite(sum)) return 0;
    for (uint32_t i = 0; i < K; i++) weight[i] = (float)(weight[i] / sum);
    return K;
}

static bool mtp_moe(const ds4_qwen4exp_mtp_config *c,
                    const ds4_qwen4exp_mtp_tensor *t,
                    ds4_qwen4exp_mtp_state *s, const float *input,
                    float *out) {
    const uint32_t E = c->n_embd;
    const uint32_t K = c->n_expert_used;
    const uint32_t F = c->n_expert_ff;
    const uint32_t Fs = c->n_expert_shared_ff;
    if (!mtp_matvec_rows(&t[DS4_QWEN4EXP_MTP_FFN_GATE_INP], 0, c->n_expert,
                         E, input, s->router, s->rowbuf) ||
        mtp_route(c, s->router, s->sel_index, s->sel_weight) != K) {
        return false;
    }
    memset(out, 0, (size_t)E * sizeof(float));
    for (uint32_t i = 0; i < K; i++) {
        const uint32_t e = s->sel_index[i];
        const float w = s->sel_weight[i];
        if (!mtp_matvec_rows(&t[DS4_QWEN4EXP_MTP_FFN_GATE_EXPS],
                             (uint64_t)e * F, F, E, input, s->exp_gate,
                             s->rowbuf) ||
            !mtp_matvec_rows(&t[DS4_QWEN4EXP_MTP_FFN_UP_EXPS],
                             (uint64_t)e * F, F, E, input, s->exp_up,
                             s->rowbuf)) {
            return false;
        }
        for (uint32_t f = 0; f < F; f++) {
            const float g = s->exp_gate[f];
            s->exp_gate[f] =
                (g / (1.0f + expf(-g))) * s->exp_up[f];
        }
        if (!mtp_matvec_rows(&t[DS4_QWEN4EXP_MTP_FFN_DOWN_EXPS],
                             (uint64_t)e * E, E, F, s->exp_gate,
                             s->exp_out, s->rowbuf)) {
            return false;
        }
        for (uint32_t d = 0; d < E; d++) out[d] += w * s->exp_out[d];
    }
    /* Shared expert: sigmoid(gate_inp_shexp * x) * down(silu(gate)*up). */
    if (!mtp_matvec_rows(&t[DS4_QWEN4EXP_MTP_FFN_GATE_SHEXP], 0, Fs, E,
                         input, s->exp_gate, s->rowbuf) ||
        !mtp_matvec_rows(&t[DS4_QWEN4EXP_MTP_FFN_UP_SHEXP], 0, Fs, E,
                         input, s->exp_up, s->rowbuf)) {
        return false;
    }
    for (uint32_t f = 0; f < Fs; f++) {
        const float g = s->exp_gate[f];
        s->exp_gate[f] = (g / (1.0f + expf(-g))) * s->exp_up[f];
    }
    if (!mtp_matvec_rows(&t[DS4_QWEN4EXP_MTP_FFN_DOWN_SHEXP], 0, E, Fs,
                         s->exp_gate, s->exp_out, s->rowbuf)) {
        return false;
    }
    const float *shared_router =
        (const float *)t[DS4_QWEN4EXP_MTP_FFN_GATE_INP_SHEXP].data;
    double sg_acc = 0.0;
    for (uint32_t d = 0; d < E; d++) {
        sg_acc += (double)shared_router[d] * (double)input[d];
    }
    const float sg = qwen4exp_sigmoid_stable((float)sg_acc);
    for (uint32_t d = 0; d < E; d++) out[d] += sg * s->exp_out[d];
    return true;
}

bool ds4_qwen4exp_mtp_row_f32(const void *data, uint64_t bytes,
                              uint32_t dtype, uint64_t row, uint32_t in_dim,
                              float *out) {
    const ds4_qwen4exp_mtp_tensor t = { data, bytes, dtype };
    return mtp_decode_row(&t, row, in_dim, out);
}

bool ds4_qwen4exp_mtp_matvec_rows_f32(const void *data, uint64_t bytes,
                                      uint32_t dtype, uint64_t row0,
                                      uint64_t n_rows, uint32_t in_dim,
                                      const float *x, float *out,
                                      float *rowbuf) {
    const ds4_qwen4exp_mtp_tensor t = { data, bytes, dtype };
    return mtp_matvec_rows(&t, row0, n_rows, in_dim, x, out, rowbuf);
}

bool ds4_qwen4exp_rms_norm_weight_f32(const float *x, const float *weight,
                                      uint32_t n, float eps, float *out) {
    return mtp_rms_norm_weight(x, weight, n, eps, out);
}

uint32_t ds4_qwen4exp_mtp_argmax(const float *logits, uint32_t n_vocab) {
    if (!logits || n_vocab == 0) return 0;
    uint32_t best = 0;
    for (uint32_t i = 1; i < n_vocab; i++) {
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}

bool ds4_qwen4exp_mtp_step_f32(
        const ds4_qwen4exp_mtp_config *config,
        const ds4_qwen4exp_mtp_tensor *tensors,
        ds4_qwen4exp_mtp_state *state,
        const float *R,
        uint32_t     next_token,
        uint32_t     position,
        float       *out_logits,
        float       *out_streams) {
    if (!mtp_config_valid(config) || !tensors || !state || !R) return false;
    if (position != state->position || position >= config->context_length) {
        return false;
    }
    if (next_token >= config->n_vocab) return false;
    if (state->cfg.n_embd != config->n_embd ||
        state->cfg.n_streams != config->n_streams ||
        state->cfg.hc_low_rank != config->hc_low_rank ||
        state->cfg.n_vocab != config->n_vocab ||
        state->cfg.n_head != config->n_head ||
        state->cfg.n_head_kv != config->n_head_kv ||
        state->cfg.head_dim != config->head_dim ||
        state->cfg.rotary_dim != config->rotary_dim ||
        state->cfg.n_indexer_head != config->n_indexer_head ||
        state->cfg.indexer_head_dim != config->indexer_head_dim ||
        state->cfg.indexer_top_k != config->indexer_top_k ||
        state->cfg.indexer_compress_ratio !=
            config->indexer_compress_ratio ||
        state->cfg.n_expert != config->n_expert ||
        state->cfg.n_expert_used != config->n_expert_used ||
        state->cfg.n_expert_ff != config->n_expert_ff ||
        state->cfg.n_expert_shared_ff != config->n_expert_shared_ff ||
        state->cfg.context_length != config->context_length ||
        state->cfg.eps != config->eps ||
        state->cfg.rope_freq_base != config->rope_freq_base) {
        return false;
    }
    if (!mtp_check_tensors(config, tensors)) return false;

    const uint32_t E = config->n_embd;
    const uint32_t HC = config->n_streams;
    const uint32_t hc_dim = HC * E;
    float *rprime = state->rprime;
    memcpy(rprime, R, (size_t)hc_dim * sizeof(float));

    /* 1-2. token embedding and the flattened hidden norm. */
    if (!mtp_decode_row(&tensors[DS4_QWEN4EXP_MTP_TOKEN_EMBD], next_token, E,
                        state->en) ||
        !mtp_rms_norm_weight(
            state->en,
            (const float *)tensors[DS4_QWEN4EXP_MTP_NEXTN_ENORM].data, E,
            config->eps, state->en) ||
        !mtp_rms_norm_weight(
            rprime,
            (const float *)tensors[DS4_QWEN4EXP_MTP_NEXTN_HNORM].data,
            hc_dim, config->eps, state->hn)) {
        return false;
    }

    /* 3. eh_proj = [W_e | W_h]: e_proj once, then per-stream W_h. */
    memset(state->cat, 0, (size_t)(2u * E) * sizeof(float));
    memcpy(state->cat, state->en, (size_t)E * sizeof(float));
    if (!mtp_matvec_rows(&tensors[DS4_QWEN4EXP_MTP_NEXTN_EH_PROJ], 0, E,
                         2u * E, state->cat, state->ep, state->rowbuf)) {
        return false;
    }
    for (uint32_t stream = 0; stream < HC; stream++) {
        memset(state->cat, 0, (size_t)E * sizeof(float));
        memcpy(state->cat + E, state->hn + (uint64_t)stream * E,
               (size_t)E * sizeof(float));
        float *dst = rprime + (uint64_t)stream * E;
        if (!mtp_matvec_rows(&tensors[DS4_QWEN4EXP_MTP_NEXTN_EH_PROJ], 0, E,
                             2u * E, state->cat, dst, state->rowbuf)) {
            return false;
        }
        for (uint32_t d = 0; d < E; d++) dst[d] += state->ep[d];
    }

    /* 4. HC attention mixer, predictor QSA, HC attention combine. */
    if (!mtp_hc_mix(config, &tensors[DS4_QWEN4EXP_MTP_HC_ATTN_NORM],
                    &tensors[DS4_QWEN4EXP_MTP_HC_ATTN_DOWN],
                    &tensors[DS4_QWEN4EXP_MTP_HC_ATTN_UP],
                    &tensors[DS4_QWEN4EXP_MTP_HC_ATTN_INJECT], rprime, state,
                    state->mixed, state->inject)) {
        return false;
    }
    if (!mtp_qsa_step(config, tensors, state, state->mixed, position,
                      state->block_out)) {
        return false;
    }
    mtp_hc_combine(config, state->inject, state->block_out, rprime);

    /* 5. HC FFN mixer, MoE, HC FFN combine. */
    if (!mtp_hc_mix(config, &tensors[DS4_QWEN4EXP_MTP_HC_FFN_NORM],
                    &tensors[DS4_QWEN4EXP_MTP_HC_FFN_DOWN],
                    &tensors[DS4_QWEN4EXP_MTP_HC_FFN_UP],
                    &tensors[DS4_QWEN4EXP_MTP_HC_FFN_INJECT], rprime, state,
                    state->mixed, state->inject)) {
        return false;
    }
    if (!mtp_moe(config, tensors, state, state->mixed, state->block_out)) {
        return false;
    }
    mtp_hc_combine(config, state->inject, state->block_out, rprime);

    /* 6. Head collapse (no inject) and the predictor's own Q8 output. */
    if (!mtp_hc_mix(config, &tensors[DS4_QWEN4EXP_MTP_NEXTN_HC_HEAD_NORM],
                    &tensors[DS4_QWEN4EXP_MTP_NEXTN_HC_HEAD_DOWN],
                    &tensors[DS4_QWEN4EXP_MTP_NEXTN_HC_HEAD_UP], NULL, rprime,
                    state, state->mixed, NULL) ||
        !mtp_matvec_rows(&tensors[DS4_QWEN4EXP_MTP_OUTPUT], 0,
                         config->n_vocab, E, state->mixed, state->logits,
                         state->rowbuf)) {
        return false;
    }
    if (out_logits) {
        memcpy(out_logits, state->logits,
               (size_t)config->n_vocab * sizeof(float));
    }
    if (out_streams) {
        memcpy(out_streams, rprime, (size_t)hc_dim * sizeof(float));
    }
    state->position = position + 1u;
    return true;
}
