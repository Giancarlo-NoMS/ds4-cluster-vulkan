#include "ds4_qwen4exp.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>

static float sigmoid_ref(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static float silu_ref(float x) {
    return x * sigmoid_ref(x);
}

static void closef(float got, float want) {
    assert(fabsf(got - want) < 2.0e-6f);
}

int main(void) {
    enum { tokens = 2, hidden = 2, experts = 4, top_k = 2, expert_ff = 1,
           shared_ff = 1 };
    const float x[tokens * hidden] = {
        1.0f, 2.0f,
        -1.0f, 1.0f,
    };
    /* Token 0 deliberately ties experts 1 and 3.  The lower id must win
     * the tie before expert 3 is selected. Token 1 ties experts 1 and 2. */
    const float router[tokens * experts] = {
        0.0f, 4.0f, 1.0f, 4.0f,
        -1.0f, 0.5f, 0.5f, -2.0f,
    };
    const float gate[experts * expert_ff * hidden] = {
        1, 0, 1, 0, 1, 0, 1, 0,
    };
    const float up[experts * expert_ff * hidden] = {
        0.5f, 1, 0.5f, 1, 0.5f, 1, 0.5f, 1,
    };
    const float down[experts * hidden * expert_ff] = {
        1, -0.5f,
        2, -1,
        3, -1.5f,
        4, -2,
    };
    const float shared_router[hidden] = { 1, -1 };
    const float shared_gate[shared_ff * hidden] = { 1, 0 };
    const float shared_up[shared_ff * hidden] = { 1, 0 };
    const float shared_down[hidden * shared_ff] = { 0.25f, 0.75f };
    float out[tokens * hidden] = { 0 };

    assert(ds4_qwen4exp_moe_f32(
        x, router, tokens, hidden, experts, top_k, expert_ff,
        gate, up, down, 1.0f, shared_ff, shared_router,
        shared_gate, shared_up, shared_down, out));

    const float route_activation_0 = silu_ref(1.0f) * 2.5f;
    const float route0 = 0.5f * route_activation_0 * (2.0f + 4.0f);
    const float shared0 = sigmoid_ref(-1.0f) * silu_ref(1.0f) * 1.0f;
    closef(out[0], route0 + shared0 * 0.25f);
    closef(out[1], -0.5f * route0 + shared0 * 0.75f);

    const float route_activation_1 = silu_ref(-1.0f) * 0.5f;
    const float route1 = 0.5f * route_activation_1 * (2.0f + 3.0f);
    const float shared1 = sigmoid_ref(-2.0f) * silu_ref(-1.0f) * -1.0f;
    closef(out[2], route1 + shared1 * 0.25f);
    closef(out[3], -0.5f * route1 + shared1 * 0.75f);

    assert(!ds4_qwen4exp_moe_f32(
        x, router, tokens, hidden, experts, 0, expert_ff,
        gate, up, down, 1.0f, 0, NULL, NULL, NULL, NULL, out));
    assert(!ds4_qwen4exp_moe_f32(
        x, router, tokens, hidden, experts, top_k, expert_ff,
        gate, up, down, 1.0f, shared_ff, NULL,
        shared_gate, shared_up, shared_down, out));

    puts("qwen4exp moe: ok");
    return 0;
}
