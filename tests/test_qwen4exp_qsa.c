#include "ds4_qwen4exp.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>

int main(void) {
    enum { query_tokens = 2, query_heads = 2, kv = 5, blocks = 3,
           ratio = 2, dim = 2, top_k = 2, width = 3 };
    const float query[query_tokens * query_heads * dim] = {
         1,  0,  0,  1,
        -1,  0,  0,  1,
    };
    const float keys[kv * dim] = {
        1, 0,
        1, 0,
        0, 1,
        1, 1,
        1, 1,
    };
    const uint32_t cell_block[kv] = { 0, 0, 1, 2, 2 };
    const float bias[query_tokens * kv] = {
        0, 0, 0, 0, 0,
        0, 0.2f, -INFINITY, 0, 0,
    };
    uint32_t selected[query_tokens * width] = { 0 };

    assert(ds4_qwen4exp_qsa_select_f32(
        query, keys, cell_block, bias, query_tokens, query_heads, kv,
        blocks, ratio, dim, top_k, selected));
    /* q0 scores: block 2 = 2, blocks 0/1 = 1. */
    assert(selected[0] == 3 && selected[1] == 4 && selected[2] == 0);
    /* q1 scores: block 2 = 1, block 1 = 1 (cell 2 is masked), block 0 = 0;
     * the 0.2 bias makes cell 1 the third selected cell only after 3/4. */
    assert(selected[3] == 3 && selected[4] == 4 && selected[5] == 1);

    const uint32_t bad_block[kv] = { 0, 0, 1, 2, blocks };
    assert(!ds4_qwen4exp_qsa_select_f32(
        query, keys, bad_block, bias, query_tokens, query_heads, kv,
        blocks, ratio, dim, top_k, selected));
    float nan_bias[query_tokens * kv] = { 0 };
    nan_bias[0] = NAN;
    assert(!ds4_qwen4exp_qsa_select_f32(
        query, keys, cell_block, nan_bias, query_tokens, query_heads, kv,
        blocks, ratio, dim, top_k, selected));

    puts("qwen4exp qsa: ok");
    return 0;
}
