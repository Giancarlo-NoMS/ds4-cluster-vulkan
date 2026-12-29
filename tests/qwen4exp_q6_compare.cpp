#include "ggml-quants.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

extern "C" void ggml_vec_dot_q6_K_q8_K(int n, float * s, size_t bs,
                                         const void * vx, size_t bx,
                                         const void * vy, size_t by, int nrc);
extern "C" void ggml_vec_dot_q6_K_q8_K_generic(int n, float * s, size_t bs,
                                                 const void * vx, size_t bx,
                                                 const void * vy, size_t by, int nrc);
extern "C" void quantize_row_q8_K(const float * x, void * y, int64_t k);

int main() {
    const char * model = "/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00002-of-00003.gguf";
    std::ifstream mf(model, std::ios::binary);
    if (!mf) return 2;
    constexpr uint64_t offset = 30612158336ull + 31840ull;
    constexpr int n = 6144;
    constexpr int row_bytes = (n / QK_K) * sizeof(block_q6_K);
    std::vector<uint8_t> row(row_bytes);
    mf.seekg(offset);
    mf.read(reinterpret_cast<char *>(row.data()), row.size());
    std::ifstream vf("/tmp/qwen-ref-dump.final_output-0.f32", std::ios::binary);
    if (!vf) return 3;
    std::vector<float> v(n);
    vf.read(reinterpret_cast<char *>(v.data()), n * sizeof(float));
    std::vector<block_q8_K> q8(n / QK_K);
    quantize_row_q8_K(v.data(), q8.data(), n);
    std::printf("row0=%u row208=%u row209=%u sizes=%zu/%zu q8d=%g q8q0=%d q8q1=%d v0=%g\n",
                (unsigned)row[0], (unsigned)row[208], (unsigned)row[209],
                sizeof(block_q6_K), sizeof(block_q8_K),
                q8[0].d, (int)q8[0].qs[0], (int)q8[0].qs[1], v[0]);
    float out = 0.0f;
    ggml_vec_dot_q6_K_q8_K(n, &out, 0, row.data(), 0, q8.data(), 0, 1);
    float generic = 0.0f;
    ggml_vec_dot_q6_K_q8_K_generic(n, &generic, 0, row.data(), 0, q8.data(), 0, 1);
    std::printf("upstream_q6_q8 first=%0.9g generic=%0.9g\n", out, generic);
    return 0;
}
