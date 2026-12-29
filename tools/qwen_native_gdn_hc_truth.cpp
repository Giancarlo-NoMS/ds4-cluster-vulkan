// Diagnostic-only native ggml/Vulkan M=1 truth harness for the Qwen4Exp
// GDN/HC islands.  Mirrors the structure of tools/qwen_native_mul_mat_id_truth.cpp:
// it builds one small ggml graph per contract, times ggml_backend_graph_compute
// with GGML_VK_PERF_LOGGER disabled, and reports p50/p95.
//
// It is intentionally NOT part of the ds4 production build.  The purpose is to
// replace the "unresolved native fused boundary" cells of
// HANDOFF-2026-09-10-qwen-post-qsa-differential-rerank.md with numbers taken
// from the current local llama.cpp (same GGUF quant contracts).
//
// Build (match the recorded native-truth build line):
//   /usr/bin/c++ -O3 -DNDEBUG -DGGML_USE_VULKAN \
//     -I/home/terminator/llama.cpp/ggml/include -I/home/terminator/llama.cpp/include \
//     -I/home/terminator/llama.cpp/ggml/src \
//     -o /tmp/qwen_native_gdn_hc_truth tools/qwen_native_gdn_hc_truth.cpp \
//     /home/terminator/llama.cpp/build/bin/libggml.so.0.22.0 \
//     /home/terminator/llama.cpp/build/bin/libggml-vulkan.so.0.22.0 \
//     /home/terminator/llama.cpp/build/bin/libggml-base.so.0.22.0 \
//     /home/terminator/llama.cpp/build/bin/libggml-cpu.so.0.22.0 \
//     -Wl,-rpath,/home/terminator/llama.cpp/build/bin -ldl -lm -lpthread

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <inttypes.h>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

struct Config {
    std::string op = "hc";       // noop | qkv | gate | ssm_out | hc | gdn | qsa | qsa_mask
    std::string type = "q5_k";   // q5_k | q6_k | q8_0 | f32
    std::string kv_type = "bf16"; // f16 | bf16 (QSA K/V cache dtype)
    int warmup = 10;
    int samples = 101;
    int n_kv = 2049;             // QSA KV depth (ctx2048 decode = 2049)
    bool bf16_state = false;     // optional GDN state dtype probe
};

static void usage(const char * argv0) {
    std::fprintf(stderr,
        "usage: %s [--op noop|qkv|gate|ssm_out|hc|gdn|gdn_full|qsa|qsa_mask]\n"
        "          [--type q5_k|q6_k|q8_0|f32] [--kv-type f16|bf16]\n"
        "          [--n-kv N] [--warmup N] [--samples N] [--bf16-state]\n", argv0);
}

static bool parse_args(int argc, char ** argv, Config & c) {
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        auto next_int = [&](int & dst) {
            if (i + 1 >= argc) return false;
            char * end = nullptr;
            long v = std::strtol(argv[++i], &end, 10);
            if (end == argv[i] || *end != '\0' || v < 1 || v > 1000000) return false;
            dst = (int) v;
            return true;
        };
        if (a == "--op") {
            if (i + 1 >= argc) return false;
            c.op = argv[++i];
            if (c.op != "noop" && c.op != "noop7" && c.op != "noop14" &&
                c.op != "qkv" && c.op != "gate" &&
                c.op != "ssm_out" && c.op != "hc" && c.op != "gdn" &&
                c.op != "gdn_full" && c.op != "qsa" && c.op != "qsa_mask")
                return false;
        } else if (a == "--type") {
            if (i + 1 >= argc) return false;
            c.type = argv[++i];
            if (c.type != "q5_k" && c.type != "q6_k" &&
                c.type != "q8_0" && c.type != "f32") return false;
        } else if (a == "--kv-type") {
            if (i + 1 >= argc) return false;
            c.kv_type = argv[++i];
            if (c.kv_type != "f16" && c.kv_type != "bf16") return false;
        } else if (a == "--n-kv") {
            if (!next_int(c.n_kv)) return false;
        } else if (a == "--warmup") {
            if (!next_int(c.warmup)) return false;
        } else if (a == "--samples") {
            if (!next_int(c.samples)) return false;
        } else if (a == "--bf16-state") {
            c.bf16_state = true;
        } else if (a == "--help" || a == "-h") {
            usage(argv[0]);
            return false;
        } else {
            usage(argv[0]);
            return false;
        }
    }
    return true;
}

static ggml_type type_from_name(const std::string & s) {
    if (s == "q5_k") return GGML_TYPE_Q5_K;
    if (s == "q6_k") return GGML_TYPE_Q6_K;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    return GGML_TYPE_F32;
}

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
    std::sort(v.begin(), v.end());
    const double pos = p * (double) (v.size() - 1);
    const size_t lo = (size_t) std::floor(pos);
    const size_t hi = (size_t) std::ceil(pos);
    const double f = pos - (double) lo;
    return v[lo] * (1.0 - f) + v[hi] * f;
}

// Deterministic finite values; the exact numbers do not matter for timing.
static void fill_float_row(std::vector<float> & row, int64_t k, float scale) {
    for (int64_t j = 0; j < k; ++j) {
        const uint32_t x = (uint32_t) (j * 2654435761ULL);
        row[(size_t) j] = scale * std::sin((float) (x & 0xffffu) * 0.00037f)
                        + 0.25f * scale * std::cos((float) ((x >> 8) & 0xffffu) * 0.00091f);
    }
}

static void set_quantized_weight(ggml_tensor * t, float scale = 1.0f) {
    const int64_t k = t->ne[0];
    const int64_t rows = t->ne[1] * t->ne[2] * t->ne[3];
    const size_t row_bytes = ggml_row_size(t->type, k);
    std::vector<uint8_t> packed((size_t) rows * row_bytes);
    std::vector<float> row((size_t) k);
    std::vector<float> imatrix((size_t) k, 1.0f);
    fill_float_row(row, k, scale);
    const size_t got = ggml_quantize_chunk(t->type, row.data(), packed.data(),
                                           0, 1, k, imatrix.data());
    if (got != row_bytes) {
        std::fprintf(stderr, "quantize size mismatch got=%zu want=%zu\n", got, row_bytes);
        std::exit(2);
    }
    for (int64_t r = 1; r < rows; ++r)
        std::memcpy(packed.data() + (size_t) r * row_bytes, packed.data(), row_bytes);
    ggml_backend_tensor_set(t, packed.data(), 0, packed.size());
}

static void set_f32_weight(ggml_tensor * t, float scale = 1.0f) {
    std::vector<float> v((size_t) ggml_nelements(t));
    fill_float_row(v, (int64_t) v.size(), scale);
    ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float));
}

static void set_f32_tensor(ggml_tensor * t, float scale = 1.0f) {
    std::vector<float> v((size_t) ggml_nelements(t));
    for (size_t i = 0; i < v.size(); ++i)
        v[i] = scale * (0.5f + 0.5f * std::sin((float) i * 0.013f));
    ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float));
}

static ggml_backend_dev_t find_vulkan_device() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char * name = ggml_backend_dev_name(dev);
        const char * reg_name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
        if (reg_name && std::strstr(reg_name, "Vulkan")) return dev;
        if (name && std::strstr(name, "Vulkan")) return dev;
    }
    return nullptr;
}

int main(int argc, char ** argv) {
    Config cfg;
    if (!parse_args(argc, argv, cfg)) return 1;

    const ggml_type wtype = type_from_name(cfg.type);
    std::fprintf(stderr, "native GDN/HC truth op=%s type=%s warmup=%d samples=%d\n",
                 cfg.op.c_str(), ggml_type_name(wtype), cfg.warmup, cfg.samples);
    std::fprintf(stderr, "timing=host ggml_backend_graph_compute; perf_logger=OFF\n");

    ggml_backend_load_all();
    ggml_backend_dev_t dev = find_vulkan_device();
    if (!dev) { std::fprintf(stderr, "no Vulkan device\n"); return 3; }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) { std::fprintf(stderr, "backend init failed\n"); return 3; }

    ggml_init_params params = {
        /* mem_size   */ ggml_tensor_overhead() * 256 + ggml_graph_overhead_custom(512, false),
        /* mem_buffer */ nullptr,
        /* no_alloc   */ true,
    };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) { std::fprintf(stderr, "ggml_init failed\n"); return 3; }

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 512, false);
    ggml_tensor * out_a = nullptr;
    ggml_tensor * out_b = nullptr;
    std::vector<ggml_tensor *> weights;

    if (cfg.op == "noop" || cfg.op == "noop7" || cfg.op == "noop14") {
        // Baseline for the host graph_compute boundary: a chain of 2560-wide
        // elementwise ops.  "noop"=1 op, "noop7"=7 ops, "noop14"=14 ops so
        // the boundary overhead can be matched to the graph op count.
        const int n_ops = cfg.op == "noop14" ? 14 : (cfg.op == "noop7" ? 7 : 1);
        ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2560);
        ggml_set_name(x, "noop_x");
        out_a = x;
        for (int i = 0; i < n_ops; ++i) {
            out_a = ggml_scale(ctx, out_a, 1.0f + 0.001f * (float) (i + 1));
        }
        ggml_set_name(out_a, "noop_out");
        weights.push_back(x);
    } else if (cfg.op == "qkv" || cfg.op == "gate" || cfg.op == "ssm_out") {
        // Real GDN projection contracts (GGUF convention [K,N]).
        int64_t k = 2560, n = 10240;
        if (cfg.op == "gate") n = 6144;
        if (cfg.op == "ssm_out") { k = 6144; n = 2560; }
        ggml_tensor * w = ggml_new_tensor_2d(ctx, wtype, k, n);
        ggml_set_name(w, "w");
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_set_name(b, "act");
        out_a = ggml_mul_mat(ctx, w, b);
        ggml_set_name(out_a, "out");
        weights.push_back(w);
        weights.push_back(b);
    } else if (cfg.op == "hc") {
        // Exact llama.cpp qwen4exp build_hc_mix M=1 graph:
        //   xn  = rms_norm(x) * w_norm
        //   lo  = silu(scale(mm(w_down, xn), 1/hc))
        //   gate= sigmoid(mm(w_up, lo))
        //   gated = xn * gate ; mixed = mean over 4 streams
        //   inject = mm(w_inject, xn)
        const int64_t hc = 4, n_embd = 2560, hc_dim = hc * n_embd, lr = 320;
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc_dim, 1);
        ggml_set_name(x, "hc_x");
        ggml_tensor * wnorm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hc_dim);
        ggml_set_name(wnorm, "hc_norm");
        ggml_tensor * wdown = ggml_new_tensor_2d(ctx, wtype, hc_dim, lr);
        ggml_set_name(wdown, "hc_down");
        ggml_tensor * wup = ggml_new_tensor_2d(ctx, wtype, lr, hc_dim);
        ggml_set_name(wup, "hc_up");
        ggml_tensor * winj = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc_dim, hc);
        ggml_set_name(winj, "hc_inject");

        ggml_tensor * xn = ggml_rms_norm(ctx, x, 1e-6f);
        xn = ggml_reshape_2d(ctx, xn, hc_dim, 1);
        xn = ggml_mul(ctx, xn, wnorm);
        ggml_tensor * lo = ggml_mul_mat(ctx, wdown, xn);
        lo = ggml_silu(ctx, ggml_scale(ctx, lo, 1.0f / (float) hc));
        ggml_tensor * gate = ggml_sigmoid(ctx, ggml_mul_mat(ctx, wup, lo));
        ggml_tensor * gated = ggml_mul(ctx, xn, gate);
        gated = ggml_reshape_3d(ctx, gated, n_embd, hc, 1);
        ggml_tensor * mixed = ggml_view_2d(ctx, gated, n_embd, 1,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx, gated, n_embd, 1,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx, mixed, s);
        }
        mixed = ggml_scale(ctx, mixed, 1.0f / (float) hc);
        ggml_set_name(mixed, "hc_mixed");
        ggml_tensor * inject = ggml_mul_mat(ctx, winj, xn);
        ggml_set_name(inject, "hc_inject");
        out_a = mixed;
        out_b = inject;
        weights.push_back(x);
        weights.push_back(wnorm);
        weights.push_back(wdown);
        weights.push_back(wup);
        weights.push_back(winj);
    } else if (cfg.op == "gdn_full") {
        // Full llama.cpp qwen4exp linear-attention recurrence island:
        //   l2_norm(q), l2_norm(k), fused GATED_DELTA_NET, gated RMS norm.
        // This is the exact set of graph nodes that surrounds the fused op
        // and corresponds to ds4's prepass + decode + RMS epilogue stage.
        const int64_t sk = 128, hk = 16, hv = 48, n = 1;
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sk, hk, n, 1);
        ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sk, hk, n, 1);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sk, hv, n, 1);
        ggml_tensor * g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, hv, n, 1);
        ggml_tensor * beta = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, hv, n, 1);
        ggml_tensor * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sk, sk, hv, 1);
        ggml_tensor * ssm_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, sk);
        ggml_tensor * z = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sk, hv, n, 1);
        ggml_set_name(q, "q"); ggml_set_name(k, "k"); ggml_set_name(v, "v");
        ggml_set_name(g, "g"); ggml_set_name(beta, "beta");
        ggml_set_name(state, "state"); ggml_set_name(ssm_norm, "ssm_norm");
        ggml_set_name(z, "z");
        ggml_tensor * qn = ggml_l2_norm(ctx, q, 1e-6f);
        ggml_tensor * kn = ggml_l2_norm(ctx, k, 1e-6f);
        ggml_tensor * gdn = ggml_gated_delta_net(ctx, qn, kn, v, g, beta, state, 1);
        ggml_set_name(gdn, "gdn_raw");
        ggml_tensor * attn = ggml_view_4d(ctx, gdn, sk, hv, n, 1,
                ggml_row_size(gdn->type, sk),
                ggml_row_size(gdn->type, sk * hv),
                ggml_row_size(gdn->type, sk * hv * n), 0);
        attn = ggml_cont(ctx, attn);
        ggml_tensor * normed = ggml_rms_norm(ctx, attn, 1e-6f);
        normed = ggml_mul(ctx, normed, ssm_norm);
        ggml_tensor * zgate = ggml_sigmoid(ctx, z);
        out_a = ggml_mul(ctx, normed, zgate);
        ggml_set_name(out_a, "gdn_gated");
        weights.push_back(q); weights.push_back(k); weights.push_back(v);
        weights.push_back(g); weights.push_back(beta); weights.push_back(state);
        weights.push_back(ssm_norm); weights.push_back(z);
    } else if (cfg.op == "gdn") {
        // Exact llama.cpp qwen4exp fused GATED_DELTA_NET M=1 call:
        //   q,k [128,16,1,1], v [128,48,1,1], g,beta [1,48,1,1],
        //   state [128,128,48,1], K=1.
        const int64_t sk = 128, hk = 16, hv = 48, n = 1;
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sk, hk, n, 1);
        ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sk, hk, n, 1);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sk, hv, n, 1);
        ggml_tensor * g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, hv, n, 1);
        ggml_tensor * beta = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, hv, n, 1);
        ggml_tensor * state = ggml_new_tensor_4d(ctx,
                cfg.bf16_state ? GGML_TYPE_BF16 : GGML_TYPE_F32,
                sk, sk, hv, 1);
        ggml_set_name(q, "q"); ggml_set_name(k, "k"); ggml_set_name(v, "v");
        ggml_set_name(g, "g"); ggml_set_name(beta, "beta");
        ggml_set_name(state, "state");
        out_a = ggml_gated_delta_net(ctx, q, k, v, g, beta, state, 1);
        ggml_set_name(out_a, "gdn_out");
        weights.push_back(q); weights.push_back(k); weights.push_back(v);
        weights.push_back(g); weights.push_back(beta); weights.push_back(state);
    } else if (cfg.op == "qsa" || cfg.op == "qsa_mask") {
        // Exact Qwen4Exp QSA full-attention consumer geometry at M=1:
        //   24 Q heads / 2 KV heads / head_dim 256, F32 Q, BF16 or F16 K/V,
        //   F32 accumulate, scale = 1/sqrt(256).
        // llama.cpp Vulkan ignores ggml_flash_attn_ext_set_n_kv_max, so the
        // real qwen4exp graph runs a dense FA over n_kv with the sparse mask;
        // at ctx2048 the selected list is already ~dense (2049 cells), which
        // makes this the same-work contract as ds4's compact consumer.
        const int64_t head_dim = 256, n_head = 24, n_head_kv = 2;
        const int64_t n_kv = cfg.n_kv;
        const ggml_type kv_type = cfg.kv_type == "f16" ? GGML_TYPE_F16
                                                        : GGML_TYPE_BF16;
        /* ggml_flash_attn_ext layout: q [D, n_tokens, n_head, n_seqs],
         * k/v [D, n_kv, n_head_kv, n_seqs], mask [n_kv, n_tokens, 1, n_seqs]. */
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, 1, n_head, 1);
        ggml_tensor * k = ggml_new_tensor_4d(ctx, kv_type, head_dim, n_kv, n_head_kv, 1);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, kv_type, head_dim, n_kv, n_head_kv, 1);
        ggml_tensor * mask = nullptr;
        ggml_set_name(q, "qsa_q");
        ggml_set_name(k, "qsa_k");
        ggml_set_name(v, "qsa_v");
        if (cfg.op == "qsa_mask") {
            /* ggml_flash_attn_ext asserts an F16 mask; llama's qwen4exp graph
             * also builds the kq mask as F16 when flash attention is on. */
            mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, 1, 1, 1);
            ggml_set_name(mask, "qsa_mask");
        }
        out_a = ggml_flash_attn_ext(ctx, q, k, v, mask,
                                    1.0f / std::sqrt((float) head_dim),
                                    0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(out_a, GGML_PREC_F32);
        ggml_flash_attn_ext_set_n_kv_max(out_a, (int32_t) n_kv);
        ggml_set_name(out_a, "qsa_out");
        weights.push_back(q); weights.push_back(k); weights.push_back(v);
        if (mask) weights.push_back(mask);
    }

    ggml_build_forward_expand(graph, out_a);
    if (out_b) ggml_build_forward_expand(graph, out_b);

    if (!ggml_backend_supports_op(backend, out_a)) {
        std::fprintf(stderr, "backend does not support op %s\n", cfg.op.c_str());
        ggml_free(ctx); ggml_backend_free(backend); return 4;
    }
    if (out_b && !ggml_backend_supports_op(backend, out_b)) {
        std::fprintf(stderr, "backend does not support second output of %s\n", cfg.op.c_str());
        ggml_free(ctx); ggml_backend_free(backend); return 4;
    }

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) { std::fprintf(stderr, "alloc failed\n"); ggml_free(ctx); ggml_backend_free(backend); return 5; }

    for (ggml_tensor * t : weights) {
        const char * tname = ggml_get_name(t);
        if (tname && !std::strcmp(tname, "qsa_mask")) {
            // all-visible mask: selected list ~= dense at ctx2048
            std::vector<ggml_fp16_t> z((size_t) ggml_nelements(t),
                                       ggml_fp32_to_fp16(0.0f));
            ggml_backend_tensor_set(t, z.data(), 0, z.size() * sizeof(ggml_fp16_t));
        } else if (t->type == GGML_TYPE_F16) {
            std::vector<float> f((size_t) ggml_nelements(t));
            fill_float_row(f, (int64_t) f.size(), 0.25f);
            std::vector<ggml_fp16_t> h(f.size());
            for (size_t i = 0; i < f.size(); ++i) h[i] = ggml_fp32_to_fp16(f[i]);
            ggml_backend_tensor_set(t, h.data(), 0, h.size() * sizeof(ggml_fp16_t));
        } else if (t->type == GGML_TYPE_BF16) {
            std::vector<float> f((size_t) ggml_nelements(t));
            fill_float_row(f, (int64_t) f.size(), 0.25f);
            std::vector<ggml_bf16_t> h(f.size());
            for (size_t i = 0; i < f.size(); ++i) h[i] = ggml_fp32_to_bf16(f[i]);
            ggml_backend_tensor_set(t, h.data(), 0, h.size() * sizeof(ggml_bf16_t));
        } else if (t->type == wtype && wtype != GGML_TYPE_F32) {
            set_quantized_weight(t);
        } else {
            set_f32_tensor(t);
        }
    }

    for (int i = 0; i < cfg.warmup; ++i) {
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "warmup failed\n");
            ggml_backend_buffer_free(buffer); ggml_free(ctx); ggml_backend_free(backend);
            return 6;
        }
    }

    std::vector<double> samples;
    samples.reserve((size_t) cfg.samples);
    ggml_vk_reset_diag_counters();
    for (int i = 0; i < cfg.samples; ++i) {
        const int64_t t0 = ggml_time_us();
        const ggml_status st = ggml_backend_graph_compute(backend, graph);
        const int64_t t1 = ggml_time_us();
        if (st != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "timed compute failed\n");
            ggml_backend_buffer_free(buffer); ggml_free(ctx); ggml_backend_free(backend);
            return 8;
        }
        samples.push_back((double) (t1 - t0) / 1000.0);
    }

    double mean = std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
    double sq = 0.0;
    for (double v : samples) sq += (v - mean) * (v - mean);
    std::printf("RESULT op=%s type=%s warmup=%d samples=%d\n",
                cfg.op.c_str(), ggml_type_name(wtype), cfg.warmup, cfg.samples);
    std::printf("RESULT_ms host_p50=%.6f host_p95=%.6f mean=%.6f sd=%.6f min=%.6f max=%.6f\n",
                percentile(samples, 0.50), percentile(samples, 0.95), mean,
                std::sqrt(sq / samples.size()),
                *std::min_element(samples.begin(), samples.end()),
                *std::max_element(samples.begin(), samples.end()));
    std::printf("RESULT_diag dispatches=%" PRIu64 " submits=%" PRIu64
                " cmd_buffers=%" PRIu64 " sync=%" PRIu64 "\n",
                ggml_vk_get_dispatch_count(), ggml_vk_get_submit_count(),
                ggml_vk_get_cmd_buffer_count(), ggml_vk_get_sync_count());
    std::fflush(stdout);

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return 0;
}
