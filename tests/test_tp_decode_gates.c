/* tests/test_tp_decode_gates.c — decode-shape TP gate regression
 * (AUDIT-2026-08-17-fase6-decode-gate-combine-wait §7).
 *
 * The existing test_tp_arrival_slots validates the LAYER-MAJOR (prefill)
 * shape: one kick then end_commands per layer — there is a submit
 * between every gate, and ds4_vk_submit_cb attaches the group wait.
 *
 * The DECODE shape is structurally different: the token stays in ONE
 * command stream (split-flush is disabled under TP) and the 86 gates are
 * kicked back-to-back with NO submit in between. The batch that carries
 * the combine kernels of gate k is therefore submitted by the NEXT KICK
 * (k+1), which used to be signal-only. Two bugs lived in that shape:
 *
 *   2a — with no wait on the combining batch, the combine of gate k ran
 *        before the exchange wrote its slot → it read the stale
 *        pre-exchange sentinel (deterministic: the exchange sleeps first).
 *   2b — the accumulated group's value plan collided (kick j+2 signals
 *        base+j+1 == the planned exchange-j signal), so the host
 *        exchange signals were swallowed by the timeline no-op and any
 *        wait armed on them would have opened early.
 *
 * Everything between two kicks here uses ONLY ds4_gpu_add_tensor
 * (dispatch-only: it records into the open command buffer and NEVER
 * submits/flushes — ds4_gpu_tensor_fill_f32 would flush, which would
 * turn this into the layer-major shape and stop exercising the kick's
 * own wait). The submitted batches are exactly the decode's:
 *
 *   begin_commands
 *   for i in 0..N-1:
 *       out[i] = src + zero          (pre-gate work)  -> recorded
 *       big_gate_kick_ex(i, FFN, ...)                   <- SUBMITS the batch
 *       observed[i] = in[i] + zero    (combine)        -> recorded into the
 *                                                          NEXT batch
 *   end_commands                                        <- final submit
 *
 * and asserts:
 *  (a) every combine observes ITS OWN gate's post-exchange payload (the
 *      fix-2a tooth), never the pre-exchange sentinel and never a stale
 *      neighbour's payload — per-gate distinct values;
 *  (b) the final timeline value (host + device counter) equals the exact
 *      value the final submit signals: t0 + 3*N + 1 (the fix-6.1 value
 *      plan: S_i = t0+1+3i, X_i = S_i+2, S_end = X_{N-1}+1). Any plan
 *      drift or swallowed host signal (2b) moves it;
 *  (c) no unbounded-group / value-plan-collision stderr (defense §6.2) —
 *      greps in the harness, surfaced here via the return code.
 *
 * Run with DS4_TP_GATE_TRACE=1 to see the kick wait chain
 * (S1->X1->S2->X2..., §11 criterion 2): a pure chain of kicks with the
 * pattern signal=S, wait=X_{k-1} and NO submit between them.
 * Usage: tests/test_tp_decode_gates
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>

#include "ds4_gpu.h"
#include "ds4_gpu_mgpu.h"
#include "ds4_tp.h"
#include "vulkan/vk_setup.h"

#define DEFAULT_GATES  8
#define DEFAULT_EMBD   64
#define POST_BASE      2000.0f   /* per-gate payload = POST_BASE + i */
#define PRE_SENTINEL   1.0f      /* pre-exchange value the combine must NOT see */

static uint32_t cfg_gates = DEFAULT_GATES;
static uint32_t cfg_embd  = DEFAULT_EMBD;

static int ok_xchg(void *ud, uint32_t layer, uint32_t gate, uint64_t seq) {
    (void)ud; (void)layer; (void)gate; (void)seq;
    return 1;
}
static int ok_batch(void *ud, uint32_t layer, uint32_t rows, uint64_t seq) {
    (void)ud; (void)layer; (void)rows; (void)seq;
    return 1;
}

static uint64_t g_calls;
static uint64_t g_last_seq;
/* §7 exchange: sleep LONGER than the GPU needs for the batch, then write
 * a per-gate distinct payload into in[]. The combine side must observe
 * this value — with bug 2a (kick not waiting on the exchange) it runs
 * while the callback is still sleeping and reads the PRE_SENTINEL
 * instead, deterministically (the sleep happens before the write). */
static int ok_big(void *ud, uint32_t layer, uint64_t seq,
                  const void *out, void *in, uint64_t bytes) {
    (void)ud; (void)out;
    g_calls++;
    g_last_seq = seq;
    const char *slow = getenv("DS4_TEST_SLOW_EXCHANGE_MS");
    const long ms = (slow && slow[0]) ? atol(slow)
                 : 10; /* decode shape needs the delay; default 10 ms */
    if (ms > 0) usleep((useconds_t)ms * 1000);
    if (in && bytes >= sizeof(float)) {
        const uint64_t nf = bytes / sizeof(float);
        float *f = (float *)in;
        for (uint64_t i = 0; i < nf; i++) f[i] = POST_BASE + (float)layer;
    }
    return 1;
}

int main(void) {
    const char *ge = getenv("DS4_TEST_N_GATES");
    const char *ee = getenv("DS4_TEST_N_EMBD");
    if (ge) cfg_gates = (uint32_t)atoi(ge);
    if (ee) cfg_embd  = (uint32_t)atoi(ee);
    const uint32_t N = cfg_gates;
    const uint32_t N_EMBD = cfg_embd;
    if (N < 3) { /* fewer than 3 kicks would not exercise the chain */
        fprintf(stderr, "decode-gates: DS4_TEST_N_GATES must be >= 3\n");
        return 2;
    }

    setenv("DS4_VK_TP_SPIN_BOUND",   "12000000000", 0);
    setenv("DS4_VK_TP_ARRIVAL_TIMEOUT", "10", 0);

    if (!ds4_gpu_init()) {
        fprintf(stderr, "decode-gates: Vulkan init failed\n");
        return 1;
    }

    const uint64_t vec = (uint64_t)N_EMBD * sizeof(float);
    const uint64_t slab_bytes = ds4_tp_slab_bytes(N, N_EMBD);

    ds4_gpu_tensor *slab = ds4_gpu_tp_slab_alloc(slab_bytes);
    if (!slab) {
        fprintf(stderr, "decode-gates: slab alloc failed\n");
        return 1;
    }
    memset(slab->ptr, 0, slab_bytes);

    if (!ds4_gpu_tp_init(0, slab, 0, ok_xchg, NULL)) {
        fprintf(stderr, "decode-gates: tp init failed\n");
        return 1;
    }
    ds4_gpu_tp_set_batch_exchange(ok_batch);
    ds4_gpu_tp_set_big_exchange(ok_big);

    ds4_gpu_tensor *out[N], *in[N], *observed[N];
    ds4_gpu_tensor *zero = ds4_gpu_tensor_alloc(vec);
    ds4_gpu_tensor *src  = ds4_gpu_tensor_alloc(vec);
    if (!zero || !src) {
        fprintf(stderr, "decode-gates: src/zero alloc failed\n");
        return 1;
    }
    /* Pre-exchange sentinel, written BEFORE begin_commands (no active CB
     * yet, so no flush). With bug 2a the combine reads this (1.0f)
     * instead of the per-gate payload. */
    float *pre = malloc(vec);
    if (!pre) return 1;
    for (uint32_t j = 0; j < N_EMBD; j++) pre[j] = PRE_SENTINEL;
    float *sval = malloc(vec);
    if (!sval) return 1;
    for (uint32_t j = 0; j < N_EMBD; j++) sval[j] = 1.0f;
    if (!ds4_gpu_tensor_write(src, 0, sval, vec)) {
        fprintf(stderr, "decode-gates: src write failed\n");
        return 1;
    }
    free(sval);

    unsigned int n_ok = 0;
    for (uint32_t i = 0; i < N; i++) {
        out[i]      = ds4_gpu_tensor_alloc(vec);
        in[i]       = ds4_gpu_tensor_alloc(vec);
        observed[i] = ds4_gpu_tensor_alloc(vec);
        if (!out[i] || !in[i] || !observed[i]) {
            fprintf(stderr, "decode-gates: bounce alloc failed at gate %u\n", i);
            return 1;
        }
        if (!ds4_gpu_tensor_write(in[i], 0, pre, vec)) {
            fprintf(stderr, "decode-gates: sentinel write gate %u failed\n", i);
            return 1;
        }
        n_ok++;
    }
    free(pre);

    /* ---- the decode-shaped chain (fix-2a/2b regression) ---- */
    const uint64_t t0 = ds4_vk_timeline_value();
    fprintf(stderr,
            "decode-gates: N=%u embd=%u t0=%llu slow_exchange_ms="
            "%s\n",
            N, N_EMBD, (unsigned long long)t0,
            getenv("DS4_TEST_SLOW_EXCHANGE_MS")
                ? getenv("DS4_TEST_SLOW_EXCHANGE_MS") : "10(default)");
    int rc = 0;

    if (!ds4_gpu_begin_commands()) {
        fprintf(stderr, "decode-gates: begin failed\n");
        return 1;
    }
    for (uint32_t i = 0; i < N; i++) {
        /* pre-gate batch of gate i: materialize the local partial out[i].
         * Dispatch-only (no flush) — must ride the batch this kick submits. */
        if (!ds4_gpu_add_tensor(out[i], src, zero, N_EMBD)) {
            fprintf(stderr, "decode-gates: pre-gate add out[%u] failed\n", i);
            rc = 1; break;
        }
        /* kick = submit; the exchange is enqueued on the service thread */
        const uint64_t seq = ds4_gpu_tp_big_gate_kick_ex(
                i, DS4_TP_GATE_FFN, 1, out[i], in[i], vec);
        if (seq == 0) {
            fprintf(stderr, "decode-gates: kick gate %u failed\n", i);
            rc = 1; break;
        }
        if (!ds4_gpu_tp_big_gate_wait(seq)) {  /* no-op under stream-ordered */
            fprintf(stderr, "decode-gates: wait (no-op) gate %u failed\n", i);
            rc = 1; break;
        }
        /* combine of gate i — recorded into the batch the NEXT kick (or
         * the final end_commands) submits; must run ONLY after exchange i */
        if (!ds4_gpu_add_tensor(observed[i], in[i], zero, N_EMBD)) {
            fprintf(stderr, "decode-gates: combine gate %u failed\n", i);
            rc = 1; break;
        }
    }
    if (rc == 0 && !ds4_gpu_end_commands()) { /* final submit, host-waits */
        fprintf(stderr, "decode-gates: final end_commands failed\n");
        return 1;
    }

    /* ---- (a) every combine saw its own gate's post-exchange payload ---- */
    for (uint32_t i = 0; i < N; i++) {
        float obs0 = 0.0f;
        if (!ds4_gpu_tensor_read(observed[i], 0, &obs0, sizeof(obs0))) {
            fprintf(stderr, "decode-gates: observed[%u] read failed\n", i);
            rc = 1; break;
        }
        const float want = POST_BASE + (float)i;
        const int ok_read = (obs0 == want);
        fprintf(stderr,
                "decode-gates: gate %u combine_saw=%.1f want=%.1f %s\n",
                i, (double)obs0, (double)want,
                ok_read ? "OK" : "STALE (bug 2a: combine ran before its "
                                 "exchange)");
        if (!ok_read) rc = 1;
    }

    /* ---- (b) value plan: final signal == t0 + 3*N + 1 ---- */
    const uint64_t expect = t0 + 3ull * N + 1ull;
    const uint64_t host_tv = ds4_vk_timeline_value();
    uint64_t real_tv = 0;
    vkGetSemaphoreCounterValue(g_vk.device, g_vk.timeline, &real_tv);
    const int plan_ok = (host_tv == expect) && (real_tv == expect);
    fprintf(stderr,
            "decode-gates: timeline host=%llu device=%llu expect=%llu %s\n",
            (unsigned long long)host_tv, (unsigned long long)real_tv,
            (unsigned long long)expect,
            plan_ok ? "OK" : "VALUE-PLAN DRIFT (bug 2b: a host signal was "
                             "swallowed or the plan is off)");
    if (!plan_ok) rc = 1;

    /* ---- exchange evidence (calls must equal gates, seqs in 1..N) ---- */
    fprintf(stderr,
            "decode-gates: exchange_calls=%llu last_seq=%llu "
            "(want calls=%u, seq=%u) %s\n",
            (unsigned long long)g_calls, (unsigned long long)g_last_seq,
            N, N,
            (g_calls == N && g_last_seq == N) ? "OK" : "MISMATCH");
    if (g_calls != N || g_last_seq != N) rc = 1;

    for (uint32_t i = 0; i < n_ok; i++) {
        ds4_gpu_tensor_free(out[i]);
        ds4_gpu_tensor_free(in[i]);
        ds4_gpu_tensor_free(observed[i]);
    }
    ds4_gpu_tensor_free(zero);
    ds4_gpu_tensor_free(src);
    ds4_gpu_tp_shutdown();
    fprintf(stderr, "decode-gates: %s\n", rc ? "FAILED" : "ALL OK");
    return rc;
}
