/* Diagnostic fixed-token M=1 decode harness for the local llama.cpp Vulkan
 * build.  It deliberately bypasses sampling and injects the same token on
 * every measured iteration as ds4-bench's DS4_BENCH_FIXED_TOKEN_ID mode. */
#include <llama.h>
#include <ggml.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static void usage(const char * argv0) {
    std::fprintf(stderr,
                 "usage: %s -m MODEL -p PROMPT -c CONTEXT -n TOKENS -t TOKEN_ID\n",
                 argv0);
}

static const char * need_arg(int & i, int argc, char ** argv, const char * opt) {
    if (i + 1 >= argc) {
        std::fprintf(stderr, "%s requires an argument\n", opt);
        std::exit(2);
    }
    return argv[++i];
}

static uint64_t now_ns() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char ** argv) {
    const char * model_path = nullptr;
    const char * prompt_path = nullptr;
    int context = 0;
    int n_gen = 0;
    int fixed_token = -1;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "-m")) model_path = need_arg(i, argc, argv, argv[i]);
        else if (!std::strcmp(argv[i], "-p")) prompt_path = need_arg(i, argc, argv, argv[i]);
        else if (!std::strcmp(argv[i], "-c")) context = std::atoi(need_arg(i, argc, argv, argv[i]));
        else if (!std::strcmp(argv[i], "-n")) n_gen = std::atoi(need_arg(i, argc, argv, argv[i]));
        else if (!std::strcmp(argv[i], "-t")) fixed_token = std::atoi(need_arg(i, argc, argv, argv[i]));
        else { usage(argv[0]); return 2; }
    }
    if (!model_path || !prompt_path || context <= 0 || n_gen < 2 || fixed_token < 0) {
        usage(argv[0]);
        return 2;
    }

    std::ifstream in(prompt_path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "failed to open prompt: %s\n", prompt_path);
        return 1;
    }
    std::string prompt((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) {
        std::fprintf(stderr, "failed to load model\n");
        llama_backend_free();
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    if (fixed_token >= n_vocab) {
        std::fprintf(stderr, "fixed token %d outside vocab %d\n", fixed_token, n_vocab);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    /* ds4 raw --prompt-file uses the BPE text path without an injected BOS;
     * use the corresponding llama.cpp add_special=false path. */
    const int n_prompt = -llama_tokenize(vocab, prompt.data(), prompt.size(), nullptr, 0, false, false);
    if (n_prompt < context) {
        std::fprintf(stderr, "prompt has %d tokens, need %d\n", n_prompt, context);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    std::vector<llama_token> prompt_tokens((size_t)n_prompt);
    if (llama_tokenize(vocab, prompt.data(), prompt.size(), prompt_tokens.data(), n_prompt, false, false) < 0) {
        std::fprintf(stderr, "prompt tokenization failed\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = context + n_gen + 1;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = 8;
    cp.n_threads_batch = 8;
    cp.no_perf = true;
    /* llama.cpp defaults to F16 K/V.  A diagnostic BF16 run is useful for
     * separating cache-format effects from the operator gap; it is enabled
     * only when explicitly requested and is never the default benchmark. */
    if (std::getenv("QWEN_LLAMA_KV_BF16")) {
        cp.type_k = GGML_TYPE_BF16;
        cp.type_v = GGML_TYPE_BF16;
        std::fprintf(stderr, "fixed-token diagnostic: llama.cpp BF16 K/V enabled\n");
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        std::fprintf(stderr, "failed to create context\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    for (int off = 0; off < context; ) {
        const int count = std::min(512, context - off);
        std::vector<llama_token> chunk(prompt_tokens.begin() + off,
                                       prompt_tokens.begin() + off + count);
        if (llama_decode(ctx, llama_batch_get_one(chunk.data(), count)) != 0) {
            std::fprintf(stderr, "prompt decode failed at %d\n", off);
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        off += count;
    }
    llama_synchronize(ctx);

    std::vector<double> ms;
    ms.reserve((size_t)n_gen);
    llama_token token = fixed_token;
    for (int i = 0; i < n_gen; ++i) {
        const uint64_t t0 = now_ns();
        if (llama_decode(ctx, llama_batch_get_one(&token, 1)) != 0) {
            std::fprintf(stderr, "fixed-token decode failed at %d\n", i);
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        llama_synchronize(ctx);
        const uint64_t t1 = now_ns();
        ms.push_back((double)(t1 - t0) / 1e6);
    }

    double sum = 0.0;
    for (size_t i = 1; i < ms.size(); ++i) sum += ms[i];
    const double steady_ms = sum / (double)(ms.size() - 1);
    std::printf("ctx=%d token=%d prompt_tokens=%d gen=%d steady=%zu steady_ms=%.6f tok_s=%.6f\n",
                context, fixed_token, n_prompt, n_gen, ms.size() - 1, steady_ms,
                1000.0 / steady_ms);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
