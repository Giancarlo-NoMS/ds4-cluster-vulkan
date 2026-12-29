#include "ds4_qwen4exp.h"

#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>

static float sigmoid_ref(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static void close_enough(float got, float want) {
    const float err = fabsf(got - want);
    if (err > 2.0e-6f * (1.0f + fabsf(want))) {
        fprintf(stderr, "mismatch got=%g want=%g err=%g\n", got, want, err);
    }
    assert(err <= 2.0e-6f * (1.0f + fabsf(want)));
}

int main(void) {
    enum { nt = 2, ns = 2, nh = 3, lr = 2, hc = ns * nh };

    const float residual[] = {
        1.0f, -2.0f, 0.5f,  0.25f, 3.0f, -1.5f,
        -0.75f, 2.5f, 1.25f,  2.0f, -0.5f, 0.75f,
    };
    const float norm[] = {
        1.0f, 0.9f, 1.1f,  0.8f, 1.2f, 0.7f,
    };
    /* GGML output-row layout: down [lr][hc], up [hc][lr], inject [ns][hc]. */
    const float down[] = {
        0.10f, -0.20f, 0.30f, -0.40f, 0.50f, -0.60f,
        -0.15f, 0.25f, -0.35f, 0.45f, -0.55f, 0.65f,
    };
    const float up[] = {
        0.20f, -0.30f,  0.40f, 0.10f, -0.50f, 0.60f,
        -0.20f, 0.30f, -0.40f, 0.50f, 0.15f, -0.25f,
    };
    const float inject[] = {
        0.05f, -0.10f, 0.15f, -0.20f, 0.25f, -0.30f,
        -0.12f, 0.18f, -0.24f, 0.30f, -0.36f, 0.42f,
    };
    float mixed[nt * nh] = { 0 };
    float inject_out[nt * ns] = { 0 };

    assert(ds4_qwen4exp_hc_mix_f32(
        residual, nt, ns, nh, norm, down, up, inject, lr, 1.0e-5f,
        mixed, inject_out));

    /* Independent scalar oracle for the small fixture. */
    for (uint32_t t = 0; t < nt; t++) {
        float xn[6];
        float lo[2];
        const float *x = residual + (size_t)t * hc;
        for (uint32_t s = 0; s < ns; s++) {
            double ss = 0.0;
            for (uint32_t d = 0; d < nh; d++) {
                const float v = x[s * nh + d];
                ss += (double)v * v;
            }
            const float inv = 1.0f / sqrtf((float)(ss / nh) + 1.0e-5f);
            for (uint32_t d = 0; d < nh; d++) {
                xn[s * nh + d] = x[s * nh + d] * inv * norm[s * nh + d];
            }
        }
        for (uint32_t k = 0; k < lr; k++) {
            float z = 0.0f;
            for (size_t i = 0; i < hc; i++) z += down[k * hc + i] * xn[i];
            z /= (float)ns;
            lo[k] = z / (1.0f + expf(-z));
        }
        for (uint32_t d = 0; d < nh; d++) {
            float want = 0.0f;
            for (uint32_t s = 0; s < ns; s++) {
                float z = 0.0f;
                for (uint32_t k = 0; k < lr; k++) {
                    z += up[(s * nh + d) * lr + k] * lo[k];
                }
                want += xn[s * nh + d] * sigmoid_ref(z);
            }
            close_enough(mixed[t * nh + d], want / (float)ns);
        }
        for (uint32_t s = 0; s < ns; s++) {
            float want = 0.0f;
            for (size_t i = 0; i < hc; i++) want += inject[s * hc + i] * xn[i];
            close_enough(inject_out[t * ns + s], want);
        }
    }

    const float block[] = { 0.5f, -1.0f, 2.0f, -0.25f, 0.75f, 1.5f };
    float combined[nt * hc] = { 0 };
    assert(ds4_qwen4exp_hc_combine_f32(
        residual, block, inject_out, nt, ns, nh, combined));
    for (uint32_t t = 0; t < nt; t++) {
        for (uint32_t s = 0; s < ns; s++) {
            const float scale = 2.0f * sigmoid_ref(inject_out[t * ns + s] / ns);
            for (uint32_t d = 0; d < nh; d++) {
                const size_t i = (size_t)t * hc + s * nh + d;
                close_enough(combined[i], residual[i] + block[t * nh + d] * scale);
            }
        }
    }

    float final_mix[nt * nh] = { 0 };
    assert(ds4_qwen4exp_hc_mix_f32(
        residual, nt, ns, nh, norm, down, up, NULL, lr, 1.0e-5f,
        final_mix, NULL));
    assert(!ds4_qwen4exp_hc_mix_f32(
        residual, nt, ns, nh, norm, down, up, inject, lr, 1.0e-5f,
        final_mix, NULL));
    assert(!ds4_qwen4exp_hc_combine_f32(
        residual, block, NULL, nt, ns, nh, combined));
    return 0;
}
