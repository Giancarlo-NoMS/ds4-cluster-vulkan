#include "ds4_qwen4exp.h"

#include <assert.h>
#include <string.h>

int main(void) {
    const ds4_qwen4exp_profile *p = ds4_qwen4exp_default_profile();

    assert(strcmp(DS4_QWEN4EXP_CANONICAL_ARCH, "qwen4exp") == 0);
    assert(ds4_qwen4exp_architecture_matches("qwen4_exp", 9));
    assert(ds4_qwen4exp_architecture_matches("qwen4exp", 8));
    assert(ds4_qwen4exp_architecture_matches("qwen4_exp_text", 14));
    assert(!ds4_qwen4exp_architecture_matches("qwen4_exp_bad", 13));
    assert(!ds4_qwen4exp_architecture_matches("qwen4_exp", 8));
    assert(!ds4_qwen4exp_architecture_matches(NULL, 0));

    assert(p->n_layer == 48);
    assert(p->n_embd == 2560);
    assert(p->n_expert == 512);
    assert(p->n_expert_used == 10);
    assert(p->n_attention_head_kv == 2);
    assert(p->ssm_qk_head_count == 16);
    assert(p->ssm_value_head_count == 48);
    assert(p->ssm_state_size == 128);
    assert(p->ssm_time_step_rank == 48);
    assert(p->ssm_group_count == 16);
    assert(p->embedding_length_per_layer == 160);
    assert(p->indexer_top_k == 2048);
    assert(p->ple_layer == 1);

    ds4_qwen4exp_state_config state;
    assert(ds4_qwen4exp_default_state_config(4096, &state));
    assert(state.context_length == 4096);
    assert(state.n_gdn_layers == 36);
    assert(state.gdn_heads == 48);
    assert(state.gdn_key_dim == 128);
    assert(state.gdn_value_dim == 128);
    assert(state.gdn_conv_channels == 10240);
    assert(state.gdn_conv_history_tokens == 3);
    assert(state.n_qsa_layers == 12);
    assert(state.qsa_key_dim == 128);
    assert(state.qsa_cache_capacity == 4096);
    assert(state.ple_ngram_size == 3);
    assert(state.ple_heads_per_ngram == 8);
    assert(state.ple_conv_channels == 10240);
    assert(state.ple_conv_history_tokens == 9);
    assert(state.ple_eos_token_id == 248044);
    assert(!ds4_qwen4exp_default_state_config(0, &state));
    assert(!ds4_qwen4exp_default_state_config(4096, NULL));
    return 0;
}
