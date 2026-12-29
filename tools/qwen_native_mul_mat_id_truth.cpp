// Diagnostic-only native ggml Vulkan MUL_MAT_ID truth harness.
//
// This intentionally builds one small graph containing only MUL_MAT_ID.  It
// is used to time the native Vulkan selector without GGML_VK_PERF_LOGGER and
// without the transformer graph.  It is not part of the ds4 production build.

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
    std::string op = "iq2";
    std::string weights_file;
    std::string activation_file;
    std::string ids_file;
    int warmup = 10;
    int samples = 101;
    int experts = 512;
    int selected = 10;
    int chain = 1;   // number of independent MUL_MAT_ID ops per graph
};

static void usage(const char * argv0) {
    std::fprintf(stderr,
        "usage: %s [--op iq2|iq4] [--warmup N] [--samples N] [--chain N] "
        "[--weights-file FILE] [--activation-file FILE] [--ids-file FILE]\n", argv0);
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
            if (c.op != "iq2" && c.op != "iq4") return false;
        } else if (a == "--warmup") {
            if (!next_int(c.warmup)) return false;
        } else if (a == "--samples") {
            if (!next_int(c.samples)) return false;
        } else if (a == "--chain") {
            if (!next_int(c.chain) || c.chain < 1 || c.chain > 256) return false;
        } else if (a == "--experts") {
            if (!next_int(c.experts)) return false;
        } else if (a == "--selected") {
            if (!next_int(c.selected)) return false;
        } else if (a == "--weights-file" || a == "--activation-file" ||
                   a == "--ids-file") {
            if (i + 1 >= argc) return false;
            const std::string v = argv[++i];
            if (a == "--weights-file") c.weights_file = v;
            else if (a == "--activation-file") c.activation_file = v;
            else c.ids_file = v;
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

static void quantize_weight(ggml_tensor * t) {
    const int64_t k = t->ne[0];
    const int64_t rows = t->ne[1] * t->ne[2] * t->ne[3];
    const size_t row_bytes = ggml_row_size(t->type, k);
    std::vector<uint8_t> packed((size_t) rows * row_bytes);
    std::vector<float> row((size_t) k);
    std::vector<float> imatrix((size_t) k, 1.0f);

    // Deterministic, non-degenerate row.  Quantize once and replicate the
    // packed row: this keeps fixture preparation short even for the 512 x
    // 640 expert matrix, while retaining a valid native quant contract.
    for (int64_t j = 0; j < k; ++j) {
        const uint32_t x = (uint32_t) (j * 2654435761ULL);
        row[(size_t) j] = 0.25f * std::sin((float) (x & 0xffffu) * 0.00037f)
                         + 0.05f * std::cos((float) ((x >> 8) & 0xffffu) * 0.00091f);
    }
    const size_t got = ggml_quantize_chunk(t->type, row.data(), packed.data(),
                                           0, 1, k, imatrix.data());
    if (got != row_bytes) {
        std::fprintf(stderr, "quantization size mismatch: got=%zu expected=%zu\n", got, row_bytes);
        std::exit(2);
    }
    for (int64_t r = 1; r < rows; ++r) {
        std::memcpy(packed.data() + (size_t) r * row_bytes, packed.data(), row_bytes);
    }
    ggml_backend_tensor_set(t, packed.data(), 0, packed.size());
}

static bool read_binary_file(const std::string & path, void * dst, size_t bytes) {
    std::FILE * fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    const size_t got = std::fread(dst, 1, bytes, fp);
    const int extra = std::fgetc(fp);
    std::fclose(fp);
    return got == bytes && extra == EOF;
}

static void set_inputs(ggml_tensor * b, ggml_tensor * ids, int selected, int experts,
                       const Config & cfg) {
    const int64_t n = ggml_nelements(b);
    std::vector<float> act((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        act[(size_t) i] = 0.125f * std::sin((float) i * 0.017f)
                        + 0.03125f * std::cos((float) i * 0.0031f);
    }
    if (!cfg.activation_file.empty() &&
        !read_binary_file(cfg.activation_file, act.data(),
                          act.size() * sizeof(float))) {
        std::fprintf(stderr, "failed to read activation file %s (%zu bytes)\n",
                     cfg.activation_file.c_str(), act.size() * sizeof(float));
        std::exit(2);
    }
    ggml_backend_tensor_set(b, act.data(), 0, act.size() * sizeof(float));

    std::vector<int32_t> id_data((size_t) ggml_nelements(ids), 0);
    for (int i = 0; i < selected; ++i) {
        // The production route has ten distinct entries in the usual case;
        // keep IDs in range and deterministic for a repeatable native graph.
        id_data[(size_t) i] = (i * 37 + 11) % experts;
    }
    if (!cfg.ids_file.empty() &&
        !read_binary_file(cfg.ids_file, id_data.data(),
                          (size_t) ggml_nelements(ids) * sizeof(int32_t))) {
        std::fprintf(stderr, "failed to read ids file %s\n", cfg.ids_file.c_str());
        std::exit(2);
    }
    ggml_backend_tensor_set(ids, id_data.data(), 0, id_data.size() * sizeof(int32_t));
}

static ggml_backend_dev_t find_vulkan_device() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char * name = ggml_backend_dev_name(dev);
        const char * desc = ggml_backend_dev_description(dev);
        const char * reg_name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
        std::fprintf(stderr, "device[%zu] name=%s reg=%s type=%d desc=%s\n", i,
                     name ? name : "?", reg_name ? reg_name : "?",
                     (int) ggml_backend_dev_type(dev), desc ? desc : "?");
        if (reg_name && std::strstr(reg_name, "Vulkan")) return dev;
        if (name && std::strstr(name, "Vulkan")) return dev;
    }
    return nullptr;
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

int main(int argc, char ** argv) {
    Config cfg;
    if (!parse_args(argc, argv, cfg)) return 1;

    const ggml_type weight_type = cfg.op == "iq2" ? GGML_TYPE_IQ2_XS : GGML_TYPE_IQ4_NL;
    const int64_t k = cfg.op == "iq2" ? 2560 : 640;
    const int64_t n = cfg.op == "iq2" ? 640 : 2560;

    std::fprintf(stderr, "native MUL_MAT_ID truth op=%s experts=%d selected=%d K=%" PRId64 " N=%" PRId64 "%s\n",
                 cfg.op.c_str(), cfg.experts, cfg.selected, k, n,
                 cfg.weights_file.empty() ? "" : " weights=external");
    std::fprintf(stderr, "timing=host ggml_backend_graph_compute; warmup=%d samples=%d; perf_logger=OFF\n",
                 cfg.warmup, cfg.samples);

    ggml_backend_load_all();
    ggml_backend_dev_t dev = find_vulkan_device();
    if (!dev) {
        std::fprintf(stderr, "no Vulkan backend device found\n");
        return 3;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) {
        std::fprintf(stderr, "failed to initialize Vulkan backend\n");
        return 3;
    }

    ggml_init_params params = {
        /* mem_size   */ ggml_tensor_overhead() * (32 + 2 * cfg.chain) +
                         ggml_graph_overhead_custom((size_t)(64 + 4 * cfg.chain), false),
        /* mem_buffer */ nullptr,
        /* no_alloc   */ true,
    };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        std::fprintf(stderr, "ggml_init failed\n");
        ggml_backend_free(backend);
        return 3;
    }

    ggml_tensor * as = ggml_new_tensor_3d(ctx, weight_type, k, n, cfg.experts);
    ggml_set_name(as, "expert_weights");
    ggml_tensor * ids_full = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, cfg.experts, 1);
    ggml_set_name(ids_full, "expert_ids_full");
    ggml_tensor * ids = ggml_view_2d(ctx, ids_full, cfg.selected, 1, ids_full->nb[1], 0);
    ggml_set_name(ids, "expert_ids");
    ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, cfg.selected, 1);
    ggml_set_name(b, "activation");
    // The chain mode builds N independent MUL_MAT_ID ops over the same
    // weights/activation/ids.  host(N) = boundary + N * body lets the linear
    // fit remove the graph-compute boundary without the perf logger.
    std::vector<ggml_tensor *> outs;
    outs.reserve((size_t) cfg.chain);
    for (int i = 0; i < cfg.chain; ++i) {
        ggml_tensor * o = ggml_mul_mat_id(ctx, as, b, ids);
        char nm[32];
        std::snprintf(nm, sizeof(nm), "out_%d", i);
        ggml_set_name(o, nm);
        outs.push_back(o);
    }
    ggml_tensor * out = outs.back();
    ggml_set_name(out, "out");

    if (!ggml_backend_supports_op(backend, out)) {
        std::fprintf(stderr, "Vulkan backend does not support MUL_MAT_ID for this contract\n");
        ggml_free(ctx);
        ggml_backend_free(backend);
        return 4;
    }

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, (size_t)(64 + 4 * cfg.chain), false);
    for (ggml_tensor * o : outs) ggml_build_forward_expand(graph, o);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) {
        std::fprintf(stderr, "failed to allocate Vulkan tensor buffer\n");
        ggml_free(ctx);
        ggml_backend_free(backend);
        return 5;
    }

    if (!cfg.weights_file.empty()) {
        std::vector<uint8_t> packed(ggml_nbytes(as));
        if (!read_binary_file(cfg.weights_file, packed.data(), packed.size())) {
            std::fprintf(stderr, "failed to read weights file %s (%zu bytes)\n",
                         cfg.weights_file.c_str(), packed.size());
            ggml_backend_buffer_free(buffer);
            ggml_free(ctx);
            ggml_backend_free(backend);
            return 5;
        }
        ggml_backend_tensor_set(as, packed.data(), 0, packed.size());
        std::fprintf(stderr, "loaded external weights bytes=%zu\n", packed.size());
    } else {
        quantize_weight(as);
    }
    set_inputs(b, ids, cfg.selected, cfg.experts, cfg);

    // Warmup includes first-use pipeline creation and descriptor allocation;
    // none of those iterations enter the reported samples.
    for (int i = 0; i < cfg.warmup; ++i) {
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "warmup graph compute failed at %d\n", i);
            ggml_backend_buffer_free(buffer);
            ggml_free(ctx);
            ggml_backend_free(backend);
            return 6;
        }
    }

    std::vector<float> output((size_t) ggml_nelements(out));
    ggml_backend_tensor_get(out, output.data(), 0, output.size() * sizeof(float));
    size_t nonfinite = 0;
    for (float x : output) if (!std::isfinite(x)) ++nonfinite;
    std::fprintf(stderr, "output_elements=%zu nonfinite=%zu first=%g\n",
                 output.size(), nonfinite, output.empty() ? 0.0f : output[0]);
    if (nonfinite != 0) {
        std::fprintf(stderr, "non-finite output after warmup\n");
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        ggml_backend_free(backend);
        return 7;
    }

    std::vector<double> samples;
    samples.reserve((size_t) cfg.samples);
    // The Vulkan backend exposes gated diagnostic counters in this local
    // build.  Reset immediately before the timed region so the reported
    // command counts describe only steady MUL_MAT_ID iterations (not warmup,
    // pipeline creation, or allocation).
    ggml_vk_reset_diag_counters();
    for (int i = 0; i < cfg.samples; ++i) {
        const int64_t t0 = ggml_time_us();
        const ggml_status status = ggml_backend_graph_compute(backend, graph);
        const int64_t t1 = ggml_time_us();
        if (status != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "timed graph compute failed at %d\n", i);
            ggml_backend_buffer_free(buffer);
            ggml_free(ctx);
            ggml_backend_free(backend);
            return 8;
        }
        samples.push_back((double) (t1 - t0) / 1000.0);
    }

    double mean = std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
    double sq = 0.0;
    for (double x : samples) sq += (x - mean) * (x - mean);
    const double sd = std::sqrt(sq / samples.size());
    std::printf("RESULT op=%s K=%" PRId64 " N=%" PRId64 " experts=%d selected=%d warmup=%d samples=%d\n",
                cfg.op.c_str(), k, n, cfg.experts, cfg.selected, cfg.warmup, cfg.samples);
    std::printf("RESULT_ms host_p50=%.6f host_p95=%.6f mean=%.6f sd=%.6f min=%.6f max=%.6f\n",
                percentile(samples, 0.50), percentile(samples, 0.95), mean, sd,
                *std::min_element(samples.begin(), samples.end()), *std::max_element(samples.begin(), samples.end()));
    std::printf("RESULT_data weights=%s activation=%s ids=%s\n",
                cfg.weights_file.empty() ? "synthetic" : "external",
                cfg.activation_file.empty() ? "synthetic" : "external",
                cfg.ids_file.empty() ? "synthetic" : "external");
    std::printf("RESULT_bytes weight=%zu activation=%zu output=%zu\n",
                ggml_nbytes(as), ggml_nbytes(b), ggml_nbytes(out));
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
