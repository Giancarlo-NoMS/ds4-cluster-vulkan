#include "ds4_qwen4exp.h"

#include <assert.h>
#include <math.h>
#include <string.h>

static void close_enough(float got, float want) {
    assert(fabsf(got - want) <= 3.0e-5f * (1.0f + fabsf(want)));
}

int main(void) {
    enum { nt = 5, heads = 2, kd = 3, vd = 2,
           qk = heads * kd, vv = heads * vd, state_size = qk * vd };
    const float norm[] = { 1.0f, 0.8f };

    const float alpha_logits[] = { 0.0f, -1.0f, 2.0f, 0.5f };
    const float beta_logits[] = { 0.0f, -2.0f, 1.0f, 3.0f };
    /* The model tensor is the folded -exp(A_log) value consumed by
     * llama.cpp, despite the historical parameter name in this API. */
    const float a_log[] = { -1.0f, -0.5f };
    const float dt_bias[] = { 0.25f, -0.25f };
    float coeff_decay[4] = { 0 }, coeff_beta[4] = { 0 };
    assert(ds4_qwen4exp_gdn_transform_coefficients_f32(
            alpha_logits, beta_logits, 2, 2, a_log, dt_bias,
            coeff_decay, coeff_beta));
    for (uint32_t i = 0; i < 4; i++) {
        const uint32_t head = i % 2;
        const float expected_gate = a_log[head] *
            log1pf(expf(alpha_logits[i] + dt_bias[head]));
        close_enough(coeff_decay[i], expf(expected_gate));
        close_enough(coeff_beta[i], 1.0f / (1.0f + expf(-beta_logits[i])));
    }
    float bad_alpha[4] = { 0, 0, NAN, 0 };
    assert(!ds4_qwen4exp_gdn_transform_coefficients_f32(
            bad_alpha, beta_logits, 2, 2, a_log, dt_bias,
            coeff_decay, coeff_beta));

    /* One-token check from a zero state, including L2(Q/K), delta update,
     * value RMSNorm and the sigmoid output gate. */
    const float q0[] = { 3.0f, 0.0f };
    const float k0[] = { 2.0f, 0.0f };
    const float v0[] = { 2.0f, -1.0f };
    const float decay0[] = { 0.5f };
    const float beta0[] = { 1.0f };
    const float z0[] = { 0.0f, 0.0f };
    float state0[2 * 2] = { 0.0f };
    float out0[2] = { 0.0f, 0.0f };
    assert(ds4_qwen4exp_gdn_run_f32(
        q0, k0, v0, decay0, beta0, z0, 1, 1, 2, 2,
        1.0e-5f, norm, state0, out0));
    const float qn = 3.0f / sqrtf(9.0f + 1.0e-5f);
    const float kn = 2.0f / sqrtf(4.0f + 1.0e-5f);
    const float core0 = qn * kn * 2.0f;
    const float core1 = qn * kn * -1.0f;
    const float inv = 1.0f / sqrtf((core0 * core0 + core1 * core1) / 2.0f + 1.0e-5f);
    close_enough(state0[0], kn * 2.0f);
    close_enough(state0[1], kn * -1.0f);
    close_enough(out0[0], core0 * inv * 0.5f);
    close_enough(out0[1], core1 * inv * 0.5f * norm[1]);

    /* The recurrent update decays the state before computing the
     * prediction error.  This two-token scalar case distinguishes that
     * ordering from the tempting, but incorrect, pre-decay prediction. */
    const float q_order[] = { 1.0f, 1.0f };
    const float k_order[] = { 1.0f, 1.0f };
    const float v_order[] = { 2.0f, 0.0f };
    const float decay_order[] = { 0.5f, 0.5f };
    const float beta_order[] = { 1.0f, 1.0f };
    const float z_order[] = { 0.0f, 0.0f };
    const float norm_order[] = { 1.0f };
    float state_order[1] = { 0.0f };
    float out_order[2] = { 0.0f, 0.0f };
    assert(ds4_qwen4exp_gdn_run_f32(
        q_order, k_order, v_order, decay_order, beta_order, z_order,
        2, 1, 1, 1, 1.0e-5f, norm_order, state_order, out_order));
    assert(fabsf(out_order[1]) < 1.0e-3f);

    float q[nt * qk], k[nt * qk], v[nt * vv];
    float decay[nt * heads], beta[nt * heads], z[nt * vv];
    for (uint32_t t = 0; t < nt; t++) {
        for (uint32_t i = 0; i < qk; i++) {
            q[t * qk + i] = 0.13f * (float)(1 + t * qk + i);
            k[t * qk + i] = -0.09f * (float)(1 + 2 * t * qk + i);
        }
        for (uint32_t i = 0; i < vv; i++) {
            v[t * vv + i] = 0.07f * (float)(1 + t * vv + i);
            z[t * vv + i] = 0.03f * (float)(i + t) - 0.1f;
        }
        for (uint32_t h = 0; h < heads; h++) {
            decay[t * heads + h] = 0.65f + 0.03f * (float)h;
            beta[t * heads + h] = 0.55f + 0.04f * (float)t;
        }
    }
    float full_state[state_size] = { 0 };
    float chunk_state[state_size] = { 0 };
    float full[nt * vv] = { 0 };
    float chunked[nt * vv] = { 0 };
    assert(ds4_qwen4exp_gdn_run_f32(
        q, k, v, decay, beta, z, nt, heads, kd, vd,
        1.0e-5f, norm, full_state, full));
    assert(ds4_qwen4exp_gdn_run_f32(
        q, k, v, decay, beta, z, 2, heads, kd, vd,
        1.0e-5f, norm, chunk_state, chunked));
    assert(ds4_qwen4exp_gdn_run_f32(
        q + 2 * qk, k + 2 * qk, v + 2 * vv,
        decay + 2 * heads, beta + 2 * heads, z + 2 * vv,
        nt - 2, heads, kd, vd, 1.0e-5f, norm, chunk_state,
        chunked + 2 * vv));
    for (size_t i = 0; i < (size_t)nt * vv; i++) close_enough(chunked[i], full[i]);
    for (size_t i = 0; i < state_size; i++) close_enough(chunk_state[i], full_state[i]);

    /* Qwen's recurrent state has 16 Q/K heads and 48 value heads.  The
     * grouped oracle reuses each Q/K head for its value-head group while
     * keeping independent value state. */
    enum { gnt = 3, qk_heads = 1, value_heads = 2, gkd = 2, gvd = 2,
           gqk = qk_heads * gkd, gvv = value_heads * gvd,
           gstate_size = value_heads * gkd * gvd };
    float gq[gnt * gqk], gk[gnt * gqk], gv[gnt * gvv], gz[gnt * gvv];
    float gdecay[gnt * value_heads], gbeta[gnt * value_heads];
    for (uint32_t t = 0; t < gnt; t++) {
        for (uint32_t i = 0; i < gqk; i++) {
            gq[t * gqk + i] = 0.17f * (float)(1 + t * gqk + i);
            gk[t * gqk + i] = -0.11f * (float)(1 + t * gqk + i);
        }
        for (uint32_t i = 0; i < gvv; i++) {
            gv[t * gvv + i] = 0.07f * (float)(1 + t * gvv + i);
            gz[t * gvv + i] = -0.03f * (float)(1 + t + i);
        }
        for (uint32_t h = 0; h < value_heads; h++) {
            gdecay[t * value_heads + h] = 0.6f + 0.05f * (float)h;
            gbeta[t * value_heads + h] = 0.5f + 0.04f * (float)t;
        }
    }
    float gfull_state[gstate_size] = { 0 }, gchunk_state[gstate_size] = { 0 };
    float gfull[gnt * gvv] = { 0 }, gchunk[gnt * gvv] = { 0 };
    assert(ds4_qwen4exp_gdn_run_grouped_f32(
            gq, gk, gv, gdecay, gbeta, gz, gnt, qk_heads, value_heads,
            gkd, gvd, 1.0e-5f, norm, gfull_state, gfull));
    assert(ds4_qwen4exp_gdn_run_grouped_f32(
            gq, gk, gv, gdecay, gbeta, gz, 1, qk_heads, value_heads,
            gkd, gvd, 1.0e-5f, norm, gchunk_state, gchunk));
    assert(ds4_qwen4exp_gdn_run_grouped_f32(
            gq + gqk, gk + gqk, gv + gvv, gdecay + value_heads,
            gbeta + value_heads, gz + gvv, gnt - 1, qk_heads, value_heads,
            gkd, gvd, 1.0e-5f, norm, gchunk_state, gchunk + gvv));
    for (size_t i = 0; i < (size_t)gnt * gvv; i++) close_enough(gchunk[i], gfull[i]);
    for (size_t i = 0; i < gstate_size; i++) close_enough(gchunk_state[i], gfull_state[i]);
    assert(!ds4_qwen4exp_gdn_run_grouped_f32(
            gq, gk, gv, gdecay, gbeta, gz, gnt, 2, 3, gkd, gvd,
            1.0e-5f, norm, gfull_state, gfull));

    /* The projected QKV convolution has its own persistent raw window. */
    enum { conv_kernel = 3, conv_dilation = 2, conv_history = 4,
           conv_channels = 8 };
    float conv_qkv[gnt * conv_channels], conv_weights[conv_channels * conv_kernel];
    for (uint32_t t = 0; t < gnt; t++) {
        for (uint32_t c = 0; c < conv_channels; c++) {
            conv_qkv[t * conv_channels + c] =
                    0.04f * (float)(1 + t * conv_channels + c);
        }
    }
    for (uint32_t c = 0; c < conv_channels; c++) {
        for (uint32_t tap = 0; tap < conv_kernel; tap++) {
            conv_weights[c * conv_kernel + tap] =
                    0.1f * (float)(1 + c) + 0.03f * (float)tap;
        }
    }
    float conv_full_history[conv_history * conv_channels] = { 0 };
    float conv_chunk_history[conv_history * conv_channels] = { 0 };
    float conv_full[gnt * conv_channels] = { 0 };
    float conv_chunk[gnt * conv_channels] = { 0 };
    assert(ds4_qwen4exp_gdn_conv_f32(
            conv_qkv, gnt, qk_heads, value_heads, gkd, gvd, conv_weights,
            conv_kernel, conv_dilation, conv_history, conv_full_history,
            conv_full));
    assert(ds4_qwen4exp_gdn_conv_f32(
            conv_qkv, 1, qk_heads, value_heads, gkd, gvd, conv_weights,
            conv_kernel, conv_dilation, conv_history, conv_chunk_history,
            conv_chunk));
    assert(ds4_qwen4exp_gdn_conv_f32(
            conv_qkv + conv_channels, gnt - 1, qk_heads, value_heads,
            gkd, gvd, conv_weights, conv_kernel, conv_dilation, conv_history,
            conv_chunk_history, conv_chunk + conv_channels));
    for (size_t i = 0; i < (size_t)gnt * conv_channels; i++) {
        close_enough(conv_chunk[i], conv_full[i]);
    }
    for (size_t i = 0; i < (size_t)conv_history * conv_channels; i++) {
        close_enough(conv_chunk_history[i], conv_full_history[i]);
    }
    assert(!ds4_qwen4exp_gdn_conv_f32(
            conv_qkv, gnt, 2, 3, gkd, gvd, conv_weights, conv_kernel,
            conv_dilation, conv_history, conv_full_history, conv_full));

    /* Projection + convolution is the first composable CPU graph segment.
     * Verify that chunking preserves both projected outputs and the raw-QKV
     * history handed to the next recurrent call. */
    float qkv_projection[conv_channels * conv_channels] = { 0 };
    float gate_projection[gvv * conv_channels] = { 0 };
    for (uint32_t i = 0; i < conv_channels; i++) {
        qkv_projection[i * conv_channels + i] = 1.0f;
    }
    for (uint32_t row = 0; row < gvv; row++) {
        for (uint32_t col = 0; col < conv_channels; col++) {
            gate_projection[row * conv_channels + col] =
                    0.01f * (float)(1 + row + col);
        }
    }
    float proj_full_history[conv_history * conv_channels] = { 0 };
    float proj_chunk_history[conv_history * conv_channels] = { 0 };
    float pq_full[gnt * gqk] = { 0 }, pk_full[gnt * gqk] = { 0 };
    float pv_full[gnt * gvv] = { 0 }, pz_full[gnt * gvv] = { 0 };
    float pq_chunk[gnt * gqk] = { 0 }, pk_chunk[gnt * gqk] = { 0 };
    float pv_chunk[gnt * gvv] = { 0 }, pz_chunk[gnt * gvv] = { 0 };
    assert(ds4_qwen4exp_gdn_project_conv_f32(
            conv_qkv, gnt, conv_channels, qkv_projection, gate_projection,
            qk_heads, value_heads, gkd, gvd, conv_weights, conv_kernel,
            conv_dilation, conv_history, proj_full_history, pq_full, pk_full,
            pv_full, pz_full));
    assert(ds4_qwen4exp_gdn_project_conv_f32(
            conv_qkv, 1, conv_channels, qkv_projection, gate_projection,
            qk_heads, value_heads, gkd, gvd, conv_weights, conv_kernel,
            conv_dilation, conv_history, proj_chunk_history, pq_chunk,
            pk_chunk, pv_chunk, pz_chunk));
    assert(ds4_qwen4exp_gdn_project_conv_f32(
            conv_qkv + conv_channels, gnt - 1, conv_channels,
            qkv_projection, gate_projection, qk_heads, value_heads, gkd, gvd,
            conv_weights, conv_kernel, conv_dilation, conv_history,
            proj_chunk_history, pq_chunk + gqk, pk_chunk + gqk,
            pv_chunk + gvv, pz_chunk + gvv));
    for (size_t i = 0; i < (size_t)gnt * gqk; i++) {
        close_enough(pq_chunk[i], pq_full[i]);
        close_enough(pk_chunk[i], pk_full[i]);
    }
    for (size_t i = 0; i < (size_t)gnt * gvv; i++) {
        close_enough(pv_chunk[i], pv_full[i]);
        close_enough(pz_chunk[i], pz_full[i]);
    }
    for (size_t i = 0; i < (size_t)conv_history * conv_channels; i++) {
        close_enough(proj_chunk_history[i], proj_full_history[i]);
    }

    float alpha_projection[value_heads * conv_channels] = { 0 };
    float beta_projection[value_heads * conv_channels] = { 0 };
    for (uint32_t row = 0; row < value_heads; row++) {
        for (uint32_t col = 0; col < conv_channels; col++) {
            alpha_projection[row * conv_channels + col] =
                    0.005f * (float)(1 + row + col);
            beta_projection[row * conv_channels + col] =
                    -0.004f * (float)(1 + row + 2 * col);
        }
    }
    float prep_full_history[conv_history * conv_channels] = { 0 };
    float prep_chunk_history[conv_history * conv_channels] = { 0 };
    float prep_q_full[gnt * gqk] = { 0 }, prep_k_full[gnt * gqk] = { 0 };
    float prep_v_full[gnt * gvv] = { 0 }, prep_z_full[gnt * gvv] = { 0 };
    float prep_decay_full[gnt * value_heads] = { 0 };
    float prep_beta_full[gnt * value_heads] = { 0 };
    float prep_q_chunk[gnt * gqk] = { 0 }, prep_k_chunk[gnt * gqk] = { 0 };
    float prep_v_chunk[gnt * gvv] = { 0 }, prep_z_chunk[gnt * gvv] = { 0 };
    float prep_decay_chunk[gnt * value_heads] = { 0 };
    float prep_beta_chunk[gnt * value_heads] = { 0 };
    assert(ds4_qwen4exp_gdn_prepare_f32(
            conv_qkv, gnt, conv_channels, qkv_projection, gate_projection,
            alpha_projection, beta_projection, qk_heads, value_heads, gkd,
            gvd, a_log, dt_bias, conv_weights, conv_kernel, conv_dilation,
            conv_history, prep_full_history, prep_q_full, prep_k_full,
            prep_v_full, prep_z_full, prep_decay_full, prep_beta_full));
    assert(ds4_qwen4exp_gdn_prepare_f32(
            conv_qkv, 1, conv_channels, qkv_projection, gate_projection,
            alpha_projection, beta_projection, qk_heads, value_heads, gkd,
            gvd, a_log, dt_bias, conv_weights, conv_kernel, conv_dilation,
            conv_history, prep_chunk_history, prep_q_chunk, prep_k_chunk,
            prep_v_chunk, prep_z_chunk, prep_decay_chunk, prep_beta_chunk));
    assert(ds4_qwen4exp_gdn_prepare_f32(
            conv_qkv + conv_channels, gnt - 1, conv_channels,
            qkv_projection, gate_projection, alpha_projection, beta_projection,
            qk_heads, value_heads, gkd, gvd, a_log, dt_bias, conv_weights,
            conv_kernel, conv_dilation, conv_history, prep_chunk_history,
            prep_q_chunk + gqk, prep_k_chunk + gqk, prep_v_chunk + gvv,
            prep_z_chunk + gvv, prep_decay_chunk + value_heads,
            prep_beta_chunk + value_heads));
    for (size_t i = 0; i < (size_t)gnt * gqk; i++) {
        close_enough(prep_q_chunk[i], prep_q_full[i]);
        close_enough(prep_k_chunk[i], prep_k_full[i]);
    }
    for (size_t i = 0; i < (size_t)gnt * gvv; i++) {
        close_enough(prep_v_chunk[i], prep_v_full[i]);
        close_enough(prep_z_chunk[i], prep_z_full[i]);
    }
    for (size_t i = 0; i < (size_t)gnt * value_heads; i++) {
        close_enough(prep_decay_chunk[i], prep_decay_full[i]);
        close_enough(prep_beta_chunk[i], prep_beta_full[i]);
    }
    for (size_t i = 0; i < (size_t)conv_history * conv_channels; i++) {
        close_enough(prep_chunk_history[i], prep_full_history[i]);
    }

    /* Compose the prepared tensors with the recurrence itself: this is the
     * complete recurrent CPU segment used by the graph bring-up. */
    float segment_full_state[gstate_size] = { 0 };
    float segment_chunk_state[gstate_size] = { 0 };
    float segment_full[gnt * gvv] = { 0 }, segment_chunk[gnt * gvv] = { 0 };
    assert(ds4_qwen4exp_gdn_run_grouped_f32(
            prep_q_full, prep_k_full, prep_v_full, prep_decay_full,
            prep_beta_full, prep_z_full, gnt, qk_heads, value_heads, gkd,
            gvd, 1.0e-5f, norm, segment_full_state, segment_full));
    assert(ds4_qwen4exp_gdn_run_grouped_f32(
            prep_q_full, prep_k_full, prep_v_full, prep_decay_full,
            prep_beta_full, prep_z_full, 1, qk_heads, value_heads, gkd, gvd,
            1.0e-5f, norm, segment_chunk_state, segment_chunk));
    assert(ds4_qwen4exp_gdn_run_grouped_f32(
            prep_q_full + gqk, prep_k_full + gqk, prep_v_full + gvv,
            prep_decay_full + value_heads, prep_beta_full + value_heads,
            prep_z_full + gvv, gnt - 1, qk_heads, value_heads, gkd, gvd,
            1.0e-5f, norm, segment_chunk_state, segment_chunk + gvv));
    for (size_t i = 0; i < (size_t)gnt * gvv; i++) {
        close_enough(segment_chunk[i], segment_full[i]);
    }
    for (size_t i = 0; i < gstate_size; i++) {
        close_enough(segment_chunk_state[i], segment_full_state[i]);
    }

    assert(!ds4_qwen4exp_gdn_run_f32(
        q, k, v, decay, beta, NULL, nt, heads, kd, vd,
        1.0e-5f, norm, full_state, full));
    return 0;
}
