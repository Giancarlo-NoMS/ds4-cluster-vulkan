/* Dump a deterministic Qwen4Exp reference stream using llama.cpp's public C API.
 *
 * usage:
 *   qwen4exp_llama_reference_dump MODEL PROMPT OUT_PREFIX [N_PREDICT]
 *
 * The prompt is tokenized with add_bos=true and parse_special=true, matching
 * the raw DS4 CLI path.  Each step writes a vocabulary-sized float32 vector to
 * OUT_PREFIX.step-N.f32 and a compact summary to OUT_PREFIX.summary.
 */

#include "llama.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

static void usage(const char * argv0) {
    fprintf(stderr, "usage: %s MODEL PROMPT OUT_PREFIX [N_PREDICT]\n", argv0);
}

static bool write_logits(const std::string & path, const float * logits, int n_vocab) {
    FILE * fp = fopen(path.c_str(), "wb");
    if (!fp) return false;
    const size_t written = fwrite(logits, sizeof(float), (size_t)n_vocab, fp);
    const bool write_ok = written == (size_t)n_vocab;
    const bool close_ok = fclose(fp) == 0;
    return write_ok && close_ok;
}

static int argmax(const float * logits, int n_vocab) {
    int best = LLAMA_TOKEN_NULL;
    float best_value = -INFINITY;
    for (int i = 0; i < n_vocab; ++i) {
        if (logits[i] > best_value) {
            best = i;
            best_value = logits[i];
        }
    }
    return best;
}

static std::vector<int> top_ids(const float * logits, int n_vocab, int count) {
    std::vector<int> ids((size_t)n_vocab);
    for (int i = 0; i < n_vocab; ++i) ids[(size_t)i] = i;
    if (count < n_vocab) {
        std::partial_sort(ids.begin(), ids.begin() + count, ids.end(),
                          [logits](int a, int b) {
                              if (logits[a] != logits[b]) return logits[a] > logits[b];
                              return a < b;
                          });
        ids.resize((size_t)count);
    } else {
        std::sort(ids.begin(), ids.end(), [logits](int a, int b) {
            if (logits[a] != logits[b]) return logits[a] > logits[b];
            return a < b;
        });
    }
    return ids;
}

static std::string token_piece(const llama_vocab * vocab, llama_token token) {
    std::vector<char> buf(256);
    for (;;) {
        const int n = llama_token_to_piece(vocab, token, buf.data(), (int)buf.size(), 0, true);
        if (n >= 0) return std::string(buf.data(), (size_t)n);
        if (buf.size() > 1u << 20) return "<piece-error>";
        buf.resize(buf.size() * 2u);
    }
}

static bool wanted_layer1_tensor(const char * name) {
    static const char * const names[] = {
        "hc_norm-1", "hc_gate-1", "hc_mixed-1", "hc_inject-1",
        "hc_combine-1", "attn_output-1", "final_output-1",
        "linear_attn_out-1", "linear_attn_qkv_mixed-1", "z-1",
        "conv_output_raw-1", "conv_output_silu-1", "q_conv-1",
        "q_conv_predelta-1", "k_conv-1", "k_conv_predelta-1",
        "v_conv-1", "v_conv_predelta-1", "alpha-1", "a_softplus-1",
        "gate-1", "beta-1", "beta_sigmoid-1", "state_predelta-1",
        "ffn_out-1", "ffn_moe_out-1", "ffn_shexp-1",
        "ffn_shexp_gated-1", "shared_expert_gate-1",
        "shared_expert_gate_sigmoid-1", "ffn_moe_logits-1",
        "ffn_moe_topk-1", "ffn_moe_weights-1",
        "ffn_moe_weights_norm-1", "ffn_moe_gate-1", "ffn_moe_up-1",
        "ffn_moe_swiglu-1", "ffn_moe_down-1", "ffn_moe_weighted-1",
        "ple_embd-1", "ple_gate-1", "ple_gated_value-1", "ple_conv_out-1",
    };
    for (const char * wanted : names) {
        if (!strcmp(name, wanted)) return true;
    }
    return false;
}

static bool wanted_layer3_tensor(const char * name) {
    static const char * const names[] = {
        "indexer_k_raw-3", "indexer_k_pooled-3", "indexer_k-3",
        "indexer_q-3", "indexer_score-3", "indexer_score_tokens-3",
        "indexer_top_k-3", "Qcur_full-3", "Qcur_reshaped-3",
        "Qcur_normed-3", "Kcur-3", "Vcur-3", "Kcur_normed-3",
        "gate_reshaped-3", "Qcur-3", "Kcur-3", "Vcur-3",
        "attn_pregate-3", "gate_sigmoid-3", "attn_gated-3",
        "attn_output-3", "final_output-3", "linear_attn_out-3",
        "ffn_out-3", "l_last-3",
    };
    for (const char * wanted : names) {
        if (!strcmp(name, wanted)) return true;
    }
    return false;
}

/* The first reference capture focused on layers 1 and 3. Keep the same
 * callback useful for locating the first numerical divergence by accepting
 * the recurrent/HC stage names at every layer when requested by the dump. */
static bool wanted_all_layer_tensor(const char * name) {
    static const char * const prefixes[] = {
        "hc_norm-", "hc_gate-", "hc_mixed-", "hc_inject-",
        "linear_attn_qkv_mixed-", "conv_output_raw-", "conv_output_silu-",
        "q_conv-", "q_conv_predelta-", "k_conv-", "k_conv_predelta-",
        "v_conv-", "v_conv_predelta-", "alpha-", "a_softplus-",
        "gate-", "beta-", "beta_sigmoid-", "state_predelta-",
        "linear_attn_out-", "attn_output-", "final_output-", "z-",
        "ffn_moe_out-", "ffn_out-", "ffn_moe_logits-", "ffn_moe_topk-",
        "ffn_moe_weights-", "ffn_moe_weights_norm-", "ffn_moe_weights_scaled-",
    };
    for (const char * prefix : prefixes) {
        const size_t n = strlen(prefix);
        if (!strncmp(name, prefix, n)) return true;
    }
    return false;
}

struct tensor_dump_state {
    std::string prefix;
    std::unordered_map<std::string, int> counts;
};

static bool dump_tensor_cb(ggml_tensor * tensor, bool ask, void * user_data) {
    auto * state = static_cast<tensor_dump_state *>(user_data);
    const char * name = tensor->name;
    const bool wanted = !strncmp(name, "l_last-", 7) ||
                        wanted_all_layer_tensor(name) ||
                        wanted_layer1_tensor(name) ||
                        wanted_layer3_tensor(name) ||
                        !strcmp(name, "result_norm") ||
                        !strcmp(name, "result_output") ||
                        !strcmp(name, "ffn_out-0") ||
                        !strcmp(name, "ffn_moe_out-0") ||
                        !strcmp(name, "ffn_shexp-0") ||
                        !strcmp(name, "ffn_shexp_gated-0") ||
                        !strcmp(name, "shared_expert_gate-0") ||
                        !strcmp(name, "shared_expert_gate_sigmoid-0") ||
                        !strcmp(name, "ffn_moe_logits-0") ||
                        !strcmp(name, "ffn_moe_topk-0") ||
                        !strcmp(name, "ffn_moe_weights-0") ||
                        !strcmp(name, "ffn_moe_weights_norm-0") ||
                        !strcmp(name, "ffn_moe_weights_scaled-0") ||
                        !strcmp(name, "ffn_moe_gate_up-0") ||
                        !strcmp(name, "ffn_moe_gate-0") ||
                        !strcmp(name, "ffn_moe_up-0") ||
                        !strcmp(name, "ffn_moe_swiglu-0") ||
                        !strcmp(name, "ffn_moe_down-0") ||
                        !strcmp(name, "ffn_moe_weighted-0") ||
                        !strcmp(name, "attn_output-0") ||
                        !strcmp(name, "final_output-0") ||
                        !strcmp(name, "linear_attn_out-0") ||
                        !strcmp(name, "linear_attn_qkv_mixed-0") ||
                        !strcmp(name, "z-0") ||
                        !strcmp(name, "conv_output_raw-0") ||
                        !strcmp(name, "conv_output_silu-0") ||
                        !strcmp(name, "q_conv-0") ||
                        !strcmp(name, "q_conv_predelta-0") ||
                        !strcmp(name, "k_conv-0") ||
                        !strcmp(name, "k_conv_predelta-0") ||
                        !strcmp(name, "v_conv-0") ||
                        !strcmp(name, "v_conv_predelta-0") ||
                        !strcmp(name, "alpha-0") ||
                        !strcmp(name, "a_softplus-0") ||
                        !strcmp(name, "gate-0") ||
                        !strcmp(name, "beta-0") ||
                        !strcmp(name, "beta_sigmoid-0") ||
                        !strcmp(name, "state_predelta-0") ||
                        !strcmp(name, "hc_combine-0") ||
                        !strcmp(name, "hc_norm-0") ||
                        !strcmp(name, "hc_gate-0") ||
                        !strcmp(name, "hc_mixed-0") ||
                        !strcmp(name, "hc_inject-0") ||
                        !strcmp(name, "blk.0.ssm_out.weight");
    if (ask) return wanted;
    if (!wanted) return true;

    const size_t bytes = ggml_nbytes(tensor);
    std::vector<uint8_t> raw(bytes);
    ggml_backend_tensor_get(tensor, raw.data(), 0, bytes);
    const int occurrence = state->counts[name]++;
    const std::string path = state->prefix + "." + name + "." +
                             std::to_string(occurrence) + ".f32";
    if (tensor->type != GGML_TYPE_F32) {
        const std::string raw_path = state->prefix + "." + name + "." +
                                     std::to_string(occurrence) + ".raw";
        FILE * raw_fp = fopen(raw_path.c_str(), "wb");
        if (raw_fp) {
            fwrite(raw.data(), 1, raw.size(), raw_fp);
            fclose(raw_fp);
        }
        return true;
    }
    FILE * fp = fopen(path.c_str(), "wb");
    if (!fp) return true;
    for (int64_t i3 = 0; i3 < tensor->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < tensor->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < tensor->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < tensor->ne[0]; ++i0) {
                    const size_t off = (size_t)i0 * tensor->nb[0] +
                                       (size_t)i1 * tensor->nb[1] +
                                       (size_t)i2 * tensor->nb[2] +
                                       (size_t)i3 * tensor->nb[3];
                    fwrite(raw.data() + off, sizeof(float), 1, fp);
                }
            }
        }
    }
    fclose(fp);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 4 || argc > 5) {
        usage(argv[0]);
        return 2;
    }
    std::setlocale(LC_NUMERIC, "C");

    const std::string model_path = argv[1];
    const std::string prompt = argv[2];
    const std::string out_prefix = argv[3];
    const int n_predict = argc == 5 ? atoi(argv[4]) : 1;
    if (n_predict < 1 || n_predict > 1024) {
        fprintf(stderr, "invalid N_PREDICT: %d\n", n_predict);
        return 2;
    }

    ggml_backend_load_all();
    llama_backend_init();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), model_params);
    if (!model) {
        fprintf(stderr, "failed to load model\n");
        llama_backend_free();
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_prompt = -llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(),
                                          nullptr, 0, true, true);
    if (n_prompt <= 0) {
        fprintf(stderr, "failed to count prompt tokens\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    std::vector<llama_token> prompt_tokens((size_t)n_prompt);
    if (llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(), prompt_tokens.data(),
                       n_prompt, true, true) < 0) {
        fprintf(stderr, "failed to tokenize prompt\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    llama_context_params context_params = llama_context_default_params();
    context_params.n_ctx = 256;
    context_params.n_batch = n_prompt;
    context_params.n_ubatch = n_prompt;
    context_params.no_perf = true;
    tensor_dump_state dump_state{out_prefix, {}};
    context_params.cb_eval = dump_tensor_cb;
    context_params.cb_eval_user_data = &dump_state;
    llama_context * ctx = llama_init_from_model(model, context_params);
    if (!ctx) {
        fprintf(stderr, "failed to create context\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    FILE * summary = fopen((out_prefix + ".summary").c_str(), "w");
    if (!summary) {
        fprintf(stderr, "failed to open summary\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    fprintf(summary, "model=%s\nprompt=%s\nprompt_tokens=", model_path.c_str(), prompt.c_str());
    for (int i = 0; i < n_prompt; ++i) {
        fprintf(summary, "%s%d", i ? "," : "", prompt_tokens[(size_t)i]);
    }
    fputc('\n', summary);

    llama_batch batch = llama_batch_get_one(prompt_tokens.data(), n_prompt);
    llama_token next_token = LLAMA_TOKEN_NULL;
    int rc = 0;
    for (int step = 0; step < n_predict; ++step) {
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "llama_decode failed at step %d\n", step);
            rc = 1;
            break;
        }
        float * logits = llama_get_logits_ith(ctx, -1);
        if (!logits) {
            fprintf(stderr, "missing logits at step %d\n", step);
            rc = 1;
            break;
        }
        const std::string logits_path = out_prefix + ".step-" + std::to_string(step) + ".f32";
        if (!write_logits(logits_path, logits, n_vocab)) {
            fprintf(stderr, "failed to write %s\n", logits_path.c_str());
            rc = 1;
            break;
        }
        const int selected = argmax(logits, n_vocab);
        const std::vector<int> top = top_ids(logits, n_vocab, 10);
        fprintf(summary, "step=%d selected=%d piece=", step, selected);
        const std::string piece = token_piece(vocab, selected);
        for (unsigned char c : piece) {
            fprintf(summary, "%02x", (unsigned)c);
        }
        fprintf(summary, " logit=%.9g top10=", logits[selected]);
        for (size_t i = 0; i < top.size(); ++i) {
            fprintf(summary, "%s%d:%.9g", i ? "," : "", top[i], logits[top[i]]);
        }
        fputc('\n', summary);

        if (step + 1 < n_predict) {
            next_token = (llama_token)selected;
            batch = llama_batch_get_one(&next_token, 1);
        }
    }

    fclose(summary);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return rc;
}
