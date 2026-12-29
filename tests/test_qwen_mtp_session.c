/*
 * Qwen MTP session gate: real target residuals -> predictor, plus the
 * Phase 3 transaction/K=1 serial oracle.
 *
 * Requires a real Qwen4Exp target and the supplied MTP support GGUF:
 *   DS4_QWEN_MODEL=<shard 00001> DS4_QWEN_MTP_FILE=<mtp.gguf> \
 *     make test-qwen-mtp-session
 *
 * What it proves (plan_mtp.md §3.1 + phase 2C/3 exit gates):
 *   1. target-only behavior is unchanged when the predictor is attached and
 *      priming runs (control session without predictor vs predictor session);
 *   2. the captured R is the post-FFN four-stream residual and priming lands
 *      at target_len-1 with the carry at target_len-1 across several prefill
 *      chunks (prefill_chunk=4, including one-token tails);
 *   3. a real-target draft step and a recursive K=1..4 chain match the
 *      existing validated CPU predictor oracle primed from the same residual
 *      tape, within the established numerical contract;
 *   4. a draft mutates no target state (the continuation after drafting
 *      matches the control session);
 *   5. draft execution emits zero target/EP gates;
 *   6. (phase 3) preallocated transaction banks, device-copy restore and the
 *      explicit CPU metadata shadow reproduce each retained prefix B_c
 *      bit-exactly, cancellation before/after verify returns to B_0, the K=1
 *      cycle implements greedy hit/miss/EOS/output-limit policy, the §5.1
 *      predictor repair re-arms the chain and matches the CPU oracle on the
 *      true target residuals, and no rejected token reaches the checkpoint;
 *   7. (phase 4) repeated spec cycles through the session wrapper (including
 *      the public `ds4_session_eval_speculative_argmax` branch), frontend
 *      retain/guard callback truncation with no hidden committed suffix,
 *      cancellation, reset/invalidate + matching-prefix re-prime, payload
 *      save/load with the appended predictor block (and legacy payloads
 *      without it), in-flight-transaction save refusal and MTP-off
 *      portability of predictor-bearing payloads;
 *   8. (phase 5) the K=2/3/4 recursive oracle: capacity/stop policy, every
 *      accepted-prefix length A=0..K matches the serial MTP-off control and
 *      the §5.1 repaired predictor matches the CPU oracle replayed from the
 *      transaction's true residual rows;
 *   9. (phase 6a) the single-node M-row VERIFY pass: one layer-major
 *      M=2..5 traversal with all-row R/head capture, per-row GDN state and
 *      conv + PLE prefix bank capture, deferred target commit, and the
 *      transaction/cycle integration (batch verify exact vs the serial
 *      oracle, `DS4_QWEN_MTP_SERIAL_VERIFY=1` forces the serial path).
 */
#include "ds4.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    TEST_CTX = 64,
    TEST_CHUNK = 4,
    HC_DIM = 2560 * 4,
};

static int fail(const char *stage, const char *err) {
    fprintf(stderr, "qwen mtp session: %s%s%s\n", stage,
            err && err[0] ? ": " : "", err && err[0] ? err : "");
    return 1;
}

static uint32_t argmax_ref(const float *logits, int vocab) {
    uint32_t best = 0;
    for (int i = 1; i < vocab; i++) {
        if (logits[i] > logits[(int)best]) best = (uint32_t)i;
    }
    return best;
}

static double max_abs_delta(const float *a, const float *b, int n) {
    double m = 0.0;
    for (int i = 0; i < n; i++) {
        const double d = fabs((double)a[i] - (double)b[i]);
        if (d > m) m = d;
    }
    return m;
}

/* Compact predictor head helpers: when the draft head is a shortlist, the
 * GPU logits buffer holds only the computed rows, so oracle comparisons must
 * map compact indices back to token ids. */
static double predictor_logits_delta(ds4_session *s, const float *gpu,
                                     const float *ref, uint32_t vocab) {
    const uint32_t *map = NULL;
    uint32_t n = 0;
    (void)ds4_test_session_mtp_head_map(s, &map, &n);
    if (!map || n == 0) return max_abs_delta(gpu, ref, (int)vocab);
    double m = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        const double d = fabs((double)gpu[i] - (double)ref[map[i]]);
        if (d > m) m = d;
    }
    return m;
}

static bool predictor_token_in_map(ds4_session *s, uint32_t id) {
    const uint32_t *map = NULL;
    uint32_t n = 0;
    (void)ds4_test_session_mtp_head_map(s, &map, &n);
    if (!map || n == 0) return true;
    for (uint32_t i = 0; i < n; i++)
        if (map[i] == id) return true;
    return false;
}

static int sync_or_fail(ds4_session *s, const ds4_tokens *tokens,
                        const char *stage) {
    char err[256] = {0};
    if (ds4_session_sync(s, tokens, err, sizeof(err)) != 0) {
        return fail(stage, err);
    }
    return 0;
}

static int copy_logits_or_fail(ds4_session *s, int vocab, float *out,
                               const char *stage) {
    if (ds4_session_copy_logits(s, out, vocab) != vocab) {
        fprintf(stderr, "qwen mtp session: %s: logits readback failed\n",
                stage);
        return 1;
    }
    return 0;
}

/* Audit-2026-09-17 step A.2: fixed teacher-forced trajectory diagnostic.
 * sem_t carries the target (predictor primes naturally, tape armed, never
 * drafts); sem_d is reset and host-primed from the tape at every position so
 * each draft starts from a reproducible predictor state.  Each draft is
 * compared with the target distribution after consuming b and with the
 * trajectory tokens at +/-2 offsets, so an off-by-one alignment shows up as
 * a diagonal rather than as an undifferentiated rejection. */
static int mtp_semantics_trajectory(ds4_engine *engine,
                                    const ds4_tokens *prefix, int vocab) {
    enum { TRAJ_STEPS = 24 };
    if ((uint32_t)prefix->len + TRAJ_STEPS >= TEST_CTX) return 1;
    ds4_session *sem_t = NULL, *sem_d = NULL;
    if (ds4_session_create(&sem_t, engine, TEST_CTX) != 0 ||
        ds4_session_create(&sem_d, engine, TEST_CTX) != 0) {
        ds4_session_free(sem_t);
        ds4_session_free(sem_d);
        return 1;
    }
    float *tape = malloc((size_t)TEST_CTX * HC_DIM * sizeof(float));
    float *tgt = malloc((size_t)vocab * sizeof(float));
    float *prd = malloc((size_t)vocab * sizeof(float));
    int traj[TEST_CTX];
    uint32_t d1_at[TRAJ_STEPS];
    char err[256] = {0};
    int rc = 0;
    for (int i = 0; i < TEST_CTX; i++) traj[i] = -1;
    if (!tape || !tgt || !prd) rc = 1;
    if (!rc && ds4_test_session_mtp_enable_tape(sem_t, TEST_CTX) != 0) {
        rc = 1;
    }
    if (!rc) {
        for (int i = 0; i < prefix->len; i++) traj[i] = prefix->v[i];
        rc = ds4_session_sync(sem_t, (ds4_tokens *)prefix, err,
                              sizeof(err)) != 0;
    }
    for (int step = 0; !rc && step < TRAJ_STEPS; step++) {
        const uint32_t n = (uint32_t)prefix->len + (uint32_t)step;
        uint32_t tlen = 0;
        if (ds4_session_copy_logits(sem_t, tgt, vocab) != vocab) {
            rc = 1;
            break;
        }
        const int b = (int)argmax_ref(tgt, vocab);
        if (ds4_test_session_mtp_read_tape(sem_t, tape, TEST_CTX, &tlen) !=
                0 ||
            tlen != n) {
            rc = 1;
            break;
        }
        if (ds4_test_session_mtp_reset(sem_d) != 0) {
            rc = 1;
            break;
        }
        if (ds4_test_session_mtp_prime_host(sem_d, tape, n, traj, err,
                                            sizeof(err)) != 0) {
            rc = 1;
            break;
        }
        uint32_t d1 = 0;
        if (ds4_test_session_mtp_draft(sem_d, (uint32_t)b, 1, &d1, NULL, NULL,
                                       NULL, err, sizeof(err)) != 0) {
            rc = 1;
            break;
        }
        if (ds4_test_session_mtp_read_logits(sem_d, prd, vocab) != 0) {
            rc = 1;
            break;
        }
        if (ds4_session_eval(sem_t, b, err, sizeof(err)) != 0 ||
            ds4_session_copy_logits(sem_t, tgt, vocab) != vocab) {
            rc = 1;
            break;
        }
        const uint32_t p0 = argmax_ref(tgt, vocab);
        uint32_t rd1 = 1, rp0 = 1;
        for (int i = 0; i < vocab; i++) {
            if ((uint32_t)i != d1 && tgt[i] > tgt[(int)d1]) rd1++;
            if ((uint32_t)i != p0 && prd[i] > prd[(int)p0]) rp0++;
        }
        printf("qwen mtp semantics: step=%d n=%u b=%d d1=%u P0=%u "
               "d1_eq_P0=%d d1_rank_in_target=%u P0_rank_in_pred=%u "
               "pred_at_P0=%.5g pred_at_d1=%.5g\n",
               step, n, b, d1, p0, (int)(d1 == p0), rd1, rp0,
               (double)prd[p0], (double)prd[d1]);
        traj[n] = b;
        traj[n + 1u] = (int)p0;
        d1_at[step] = d1;
    }
    if (!rc) {
        uint32_t hist[5] = {0, 0, 0, 0, 0};
        for (int step = 0; step < TRAJ_STEPS; step++) {
            const int idx = prefix->len + step + 1;
            for (int o = -2; o <= 2; o++) {
                const int j = idx + o;
                if (j >= 0 && j < TEST_CTX && traj[j] == (int)d1_at[step]) {
                    hist[o + 2]++;
                }
            }
        }
        printf("qwen mtp semantics: d1 alignment off=-2:%u -1:%u 0:%u "
               "+1:%u +2:%u (off 0 = correct next token)\n",
               hist[0], hist[1], hist[2], hist[3], hist[4]);
    }
    free(tape);
    free(tgt);
    free(prd);
    ds4_session_free(sem_t);
    ds4_session_free(sem_d);
    return rc;
}

/* 2026-09-17 state-handoff differential: live decode after a prefill vs a
 * fresh prefill of the same token sequence.  Hashes the persistent
 * GDN/conv/PLE state to localize what the first decode consumed
 * incorrectly (audit hypothesis "target/residual divergente"). */
static int mtp_state_diff(ds4_engine *engine, const ds4_tokens *prefix,
                          int vocab) {
    ds4_session *live = NULL, *fresh = NULL;
    float *live_logits = malloc((size_t)vocab * sizeof(*live_logits));
    float *fresh_logits = malloc((size_t)vocab * sizeof(*fresh_logits));
    ds4_tokens plus = {0};
    uint64_t g1 = 0, c1 = 0, p1 = 0, g2 = 0, c2 = 0, p2 = 0;
    uint64_t k1 = 0, v1 = 0, r1 = 0, b1 = 0, ph1 = 0, ql1 = 0;
    uint64_t k2 = 0, v2 = 0, r2 = 0, b2 = 0, ph2 = 0, ql2 = 0;
    enum { LAYER_TRACE_MAX = 64 };
    uint64_t lt1[LAYER_TRACE_MAX] = {0}, lt2[LAYER_TRACE_MAX] = {0};
    uint32_t lt_n = 0;
    uint32_t pos1 = 0, pos2 = 0;
    char err[256] = {0};
    int rc = 0;
    if (!live_logits || !fresh_logits ||
        ds4_session_create(&live, engine, TEST_CTX) != 0 ||
        ds4_session_create(&fresh, engine, TEST_CTX) != 0 ||
        ds4_session_sync(live, prefix, err, sizeof(err)) != 0 ||
        ds4_session_sync(fresh, prefix, err, sizeof(err)) != 0) {
        rc = 1;
    } else {
        /* 2026-09-18: entry-state control.  Both sessions prefilled the same
         * prefix through the batch path; if their persistent state already
         * differs here, the divergence predates the token under test. */
        uint64_t eg1 = 0, ec1 = 0, ep1 = 0, ek1 = 0, ev1 = 0, er1 = 0, eb1 = 0;
        uint64_t eg2 = 0, ec2 = 0, ep2 = 0, ek2 = 0, ev2 = 0, er2 = 0, eb2 = 0;
        uint32_t epos1 = 0, epos2 = 0;
        if (ds4_test_session_mtp_state_hash(live, &eg1, &ec1, &ep1,
                                            &epos1) != 0 ||
            ds4_test_session_mtp_state_hash(fresh, &eg2, &ec2, &ep2,
                                            &epos2) != 0 ||
            ds4_test_session_qsa_state_hash(live, &ek1, &ev1, &er1, &eb1,
                                            NULL, NULL, NULL) != 0 ||
            ds4_test_session_qsa_state_hash(fresh, &ek2, &ev2, &er2, &eb2,
                                            NULL, NULL, NULL) != 0) {
            printf("qwen mtp entry-state: hash readback failed\n");
        } else {
            printf("qwen mtp entry-state: prompt=%d gdn=%s conv=%s ple=%s "
                   "qsa_k=%s qsa_v=%s idx_raw=%s idx_blk=%s pos=%u/%u\n",
                   prefix->len,
                   eg1 == eg2 ? "match" : "DIFF",
                   ec1 == ec2 ? "match" : "DIFF",
                   ep1 == ep2 ? "match" : "DIFF",
                   ek1 == ek2 ? "match" : "DIFF",
                   ev1 == ev2 ? "match" : "DIFF",
                   er1 == er2 ? "match" : "DIFF",
                   eb1 == eb2 ? "match" : "DIFF", epos1, epos2);
        }
        const int b = ds4_session_argmax(live);
        ds4_tokens_copy(&plus, (ds4_tokens *)prefix);
        ds4_tokens_push(&plus, b);
        if (b < 0 ||
            ds4_session_sync(fresh, &plus, err, sizeof(err)) != 0 ||
            ds4_session_eval(live, b, err, sizeof(err)) != 0 ||
            ds4_session_copy_logits(live, live_logits, vocab) != vocab ||
            ds4_session_copy_logits(fresh, fresh_logits, vocab) != vocab ||
            ds4_test_session_mtp_state_hash(live, &g1, &c1, &p1,
                                            &pos1) != 0 ||
            ds4_test_session_mtp_state_hash(fresh, &g2, &c2, &p2,
                                            &pos2) != 0 ||
            ds4_test_session_qsa_state_hash(live, &k1, &v1, &r1, &b1, &ph1,
                                            &ql1, NULL) != 0 ||
            ds4_test_session_qsa_state_hash(fresh, &k2, &v2, &r2, &b2, &ph2,
                                            &ql2, NULL) != 0) {
            rc = 1;
        } else {
            uint32_t t1 = 0, t2 = 0;
            for (int i = 1; i < vocab; i++) {
                if (live_logits[i] > live_logits[t1]) t1 = (uint32_t)i;
                if (fresh_logits[i] > fresh_logits[t2]) t2 = (uint32_t)i;
            }
            double mx = 0.0;
            for (int i = 0; i < vocab; i++) {
                const double d = fabs((double)live_logits[i] -
                                      (double)fresh_logits[i]);
                if (d > mx) mx = d;
            }
            printf("qwen mtp state-diff: prompt=%d b=%d pos=%u/%u "
                   "gdn=%s conv=%s ple=%s qsa_k=%s qsa_v=%s idx_raw=%s "
                   "idx_blk=%s ple_host=%s qsa_len=%s top1=%u/%u "
                   "max_abs=%.6g\n",
                   prefix->len, b, pos1, pos2,
                   g1 == g2 ? "match" : "DIFF",
                   c1 == c2 ? "match" : "DIFF",
                   p1 == p2 ? "match" : "DIFF",
                   k1 == k2 ? "match" : "DIFF",
                   v1 == v2 ? "match" : "DIFF",
                   r1 == r2 ? "match" : "DIFF",
                   b1 == b2 ? "match" : "DIFF",
                   ph1 == ph2 ? "match" : "DIFF",
                   ql1 == ql2 ? "match" : "DIFF", t1, t2, mx);
            /* 2026-09-18 first-decode localization: per-layer HC residual
             * hashes captured by DS4_QWEN_LAYER_TRACE.  Both traces are
             * session-local, so live and fresh are compared directly. */
            for (uint32_t slot = 0; slot < LAYER_TRACE_MAX; slot++) {
                uint64_t h1 = 0, h2 = 0;
                if (ds4_test_session_layer_trace_hash(live, slot, &h1) != 0 ||
                    ds4_test_session_layer_trace_hash(fresh, slot, &h2) != 0)
                    break;
                lt1[slot] = h1;
                lt2[slot] = h2;
                lt_n = slot + 1u;
            }
            int first = -1;
            for (uint32_t slot = 0; slot < lt_n; slot++) {
                if (lt1[slot] != lt2[slot]) {
                    first = (int)slot;
                    break;
                }
            }
            printf("qwen mtp layer-diff: slots=%u first_diff=%d\n",
                   lt_n, first);
            if (getenv("DS4_QWEN_LAYER_TRACE_FULL") != NULL) {
                for (uint32_t slot = 0; slot < lt_n; slot++) {
                    printf("qwen mtp layer-hash: layer=%u live=%016llx "
                           "fresh=%016llx %s\n", slot,
                           (unsigned long long)lt1[slot],
                           (unsigned long long)lt2[slot],
                           lt1[slot] == lt2[slot] ? "match" : "DIFF");
                }
            }
            if (getenv("DS4_QWEN_LAYER_TRACE_DUMP") != NULL) {
                enum { DUMP_ELEMS = 10240 };
                static const uint32_t dump_slots[] = {
                    48u, 49u, 50u, 51u, 52u, 53u, 54u, 55u, 56u, 57u,
                    58u, 59u, 60u, 61u
                };
                float *da = malloc(DUMP_ELEMS * sizeof(float));
                float *db = malloc(DUMP_ELEMS * sizeof(float));
                if (da && db) {
                    for (size_t di = 0;
                         di < sizeof(dump_slots) / sizeof(dump_slots[0]);
                         di++) {
                        const uint32_t slot = dump_slots[di];
                        if (ds4_test_session_layer_trace_read(
                                live, slot, da, DUMP_ELEMS) != 0 ||
                            ds4_test_session_layer_trace_read(
                                fresh, slot, db, DUMP_ELEMS) != 0)
                            continue;
                        double mx = 0.0;
                        int mi = 0;
                        for (int i = 0; i < DUMP_ELEMS; i++) {
                            const double d = fabs((double)da[i] -
                                                  (double)db[i]);
                            if (d > mx) { mx = d; mi = i; }
                        }
                        printf("qwen mtp layer-dump: slot=%u max_abs=%.9g "
                               "at=%d live=%.9g fresh=%.9g first=%.6g,%.6g,"
                               "%.6g,%.6g/%.6g,%.6g,%.6g,%.6g\n",
                               slot, mx, mi, (double)da[mi],
                               (double)db[mi], (double)da[0], (double)da[1],
                               (double)da[2], (double)da[3], (double)db[0],
                               (double)db[1], (double)db[2], (double)db[3]);
                    }
                }
                free(da);
                free(db);
            }
        }
    }
    ds4_tokens_free(&plus);
    free(live_logits);
    free(fresh_logits);
    ds4_session_free(live);
    ds4_session_free(fresh);
    return rc;
}

/* -------------------------------------------------------------------------
 * Phase 3: Qwen target transaction + K=1 serial oracle.
 *
 * Every scenario rewinds both sessions to the same n-token prefix and
 * re-primes the predictor from the captured residual tape, so the reference
 * (MTP-off control) and the transaction (predictor session) are compared on
 * identical state.  State hashes cover the GDN recurrent state, the GDN/PLE
 * conv history and the committed position; continuation probes compare the
 * full target logits bit-for-bit where possible.
 * ------------------------------------------------------------------------- */

static int phase3_reset(ds4_session *control, ds4_session *tested,
                        const ds4_tokens *prefix, uint32_t n,
                        const float *tape, const char *stage) {
    ds4_session_rewind(control, (int)n);
    ds4_session_rewind(tested, (int)n);
    if (ds4_session_pos(control) != (int)n ||
        ds4_session_pos(tested) != (int)n) {
        return fail(stage, "rewind frontier mismatch");
    }
    /* Phase 4 rewind priming leaves the predictor at n-1; older/fallback
     * paths may leave it unprimed, in which case the host tape re-primes. */
    uint32_t primed = 0, carry_pos = 0;
    int carry_valid = 0;
    if (ds4_test_session_mtp_state(tested, &primed, &carry_pos, &carry_valid,
                                   NULL, NULL, NULL, NULL, NULL) != 0) {
        return fail(stage, "predictor state after rewind");
    }
    if (primed == 0 && !carry_valid) {
        char err[256] = {0};
        if (ds4_test_session_mtp_prime_host(tested, tape, n, prefix->v, err,
                                            sizeof(err)) != 0) {
            return fail(stage, err);
        }
    } else if (primed != n - 1u || carry_pos != n - 1u || !carry_valid) {
        return fail(stage, "rewind predictor frontier");
    }
    return 0;
}

static int phase3_hash(ds4_session *s, uint64_t h[3], uint32_t *pos,
                       const char *stage) {
    if (ds4_test_session_mtp_state_hash(s, &h[0], &h[1], &h[2], pos) != 0) {
        return fail(stage, "state hash readback");
    }
    return 0;
}

static int phase3_probe(ds4_session *s, uint32_t token, float *logits,
                        int vocab, uint64_t h[3], uint32_t *pos,
                        const char *stage) {
    char err[256] = {0};
    if (ds4_session_eval(s, (int)token, err, sizeof(err)) != 0) {
        return fail(stage, err);
    }
    if (ds4_session_copy_logits(s, logits, vocab) != vocab) {
        return fail(stage, "probe logits readback");
    }
    return phase3_hash(s, h, pos, stage);
}

static bool phase3_same_state(const uint64_t a[3], const uint64_t b[3],
                              uint32_t pa, uint32_t pb, uint32_t expect) {
    return pa == pb && pa == expect && a[0] == b[0] && a[1] == b[1] &&
           a[2] == b[2];
}

/* Prime the CPU oracle from the residual tape and apply an explicit step
 * list, reproducing a GPU predictor frontier exactly.  The last step's
 * logits are left in out_logits. */
typedef struct {
    const float *R;
    uint32_t token;
    uint32_t position;
} phase3_step;

static int phase3_oracle_run(const char *mtp, const float *tape,
                             const ds4_tokens *prefix, uint32_t n,
                             const phase3_step *steps, uint32_t n_steps,
                             float *out_logits, float *sink) {
    if (ds4_test_qwen_mtp_ref_open(NULL, mtp, TEST_CTX) != 0) {
        return fail("phase3 oracle open", NULL);
    }
    int rc = 0;
    for (uint32_t j = 0; !rc && j + 1u < n; j++) {
        if (ds4_test_qwen_mtp_ref_run(tape + (size_t)j * HC_DIM,
                                      prefix->v[j + 1u], j, out_logits,
                                      sink) != 0) {
            rc = fail("phase3 oracle prime", NULL);
        }
    }
    for (uint32_t i = 0; !rc && i < n_steps; i++) {
        if (ds4_test_qwen_mtp_ref_run(steps[i].R, steps[i].token,
                                      steps[i].position, out_logits,
                                      sink) != 0) {
            rc = fail("phase3 oracle step", NULL);
        }
    }
    ds4_test_qwen_mtp_ref_close();
    return rc;
}

static int run_phase3_tests(ds4_engine *engine, ds4_session *control,
                            ds4_session *tested, int vocab,
                            const ds4_tokens *prefix, uint32_t n,
                            const float *tape) {
    int rc = 0;
    const int eos = ds4_token_eos(engine);
    const uint32_t n_vocab = (uint32_t)vocab;
    float *ref = malloc((size_t)vocab * sizeof(float));
    float *got = malloc((size_t)vocab * sizeof(float));
    float *p0 = malloc((size_t)vocab * sizeof(float));
    float *p1 = malloc((size_t)vocab * sizeof(float));
    float *R0 = malloc((size_t)HC_DIM * sizeof(float));
    float *R1 = malloc((size_t)HC_DIM * sizeof(float));
    float *Rc1_0 = malloc((size_t)HC_DIM * sizeof(float));
    float *Rc1_1 = malloc((size_t)HC_DIM * sizeof(float));
    float *sink = malloc((size_t)HC_DIM * sizeof(float));
    if (!ref || !got || !p0 || !p1 || !R0 || !R1 || !Rc1_0 || !Rc1_1 ||
        !sink) {
        rc = fail("phase3 allocation", NULL);
        goto done;
    }
    if (eos < 0) {
        rc = fail("phase3 eos token missing", NULL);
        goto done;
    }
    char err[256] = {0};

    /* Retained-prefix policy matrix: EOG at b/d1 and output limit. */
    {
        const uint32_t v2[2] = {100u, 101u};
        if (ds4_test_mtp_block_retain(2u, v2, 2u, -1, -1) != 2u ||
            ds4_test_mtp_block_retain(2u, v2, 2u, -1, 1) != 1u ||
            ds4_test_mtp_block_retain(2u, v2, 2u, -1, 0) != 0u ||
            ds4_test_mtp_block_retain(1u, v2, 2u, -1, -1) != 1u ||
            ds4_test_mtp_block_retain(2u, v2, 2u, 100, -1) != 0u ||
            ds4_test_mtp_block_retain(2u, v2, 2u, 101, -1) != 1u ||
            ds4_test_mtp_block_retain(1u, v2, 2u, 101, -1) != 1u ||
            ds4_test_mtp_block_retain(2u, v2, 2u, -1, 5) != 2u ||
            ds4_test_mtp_block_retain(0u, v2, 2u, -1, -1) != 0u) {
            rc = fail("phase3 policy matrix", NULL);
            goto done;
        }
    }

    /* Baseline start state (B_0) and pending greedy token b. */
    uint64_t h0[3] = {0, 0, 0};
    uint32_t pos0 = 0;
    uint32_t b = 0;
    if (!rc) rc = phase3_reset(control, tested, prefix, n, tape,
                               "phase3 B0 reset");
    if (!rc) rc = phase3_hash(control, h0, &pos0, "phase3 B0 hash");
    if (!rc && ds4_session_copy_logits(control, ref, vocab) != vocab) {
        rc = fail("phase3 B0 logits", NULL);
    }
    if (!rc) b = argmax_ref(ref, vocab);
    if (!rc && (int)b == eos) {
        rc = fail("phase3 pending token is EOG", NULL);
        goto done;
    }
    printf("qwen mtp session: phase3 b=%u pos=%u eos=%d\n", b, pos0, eos);

    /* 1. Cancel before verify: start + abort restores B_0 and leaves the
     * predictor frontier untouched. */
    {
        uint32_t primed = 0, carry_pos = 0;
        int carry_valid = 0, failed = 0, repair = 0;
        if (!rc) rc = phase3_reset(control, tested, prefix, n, tape,
                                   "phase3 cancel-before reset");
        if (!rc && ds4_test_session_mtp_tx_start(tested) != 0) {
            rc = fail("phase3 cancel-before start", NULL);
        }
        if (!rc && ds4_test_session_mtp_state(
                       tested, &primed, &carry_pos, &carry_valid, NULL,
                       &failed, &repair, NULL, NULL) != 0) {
            rc = fail("phase3 cancel-before predictor state", NULL);
        }
        if (!rc && (primed != n - 1u || carry_pos != n - 1u ||
                    !carry_valid || repair || failed)) {
            rc = fail("phase3 cancel-before frontier", NULL);
        }
        if (!rc && ds4_test_session_mtp_tx_abort(tested) != 0) {
            rc = fail("phase3 cancel-before abort", NULL);
        }
        uint64_t ht[3];
        uint32_t post = 0;
        if (!rc) rc = phase3_hash(tested, ht, &post,
                                  "phase3 cancel-before hash");
        if (!rc && !phase3_same_state(h0, ht, pos0, post, n)) {
            rc = fail("phase3 cancel-before state", NULL);
        }
    }

    /* 2. Cancel after the two verify rows (post-draft): abort restores B_0
     * and repair(0) re-arms the predictor at n-1. */
    {
        uint32_t draft = 0, tx_rows = 0, primed = 0, carry_pos = 0;
        int carry_valid = 0, failed = 0, repair = 0;
        if (!rc) rc = phase3_reset(control, tested, prefix, n, tape,
                                   "phase3 cancel-after reset");
        if (!rc && ds4_test_session_mtp_draft(tested, b, 1, &draft, NULL,
                                              NULL, NULL, err,
                                              sizeof(err)) != 0) {
            rc = fail("phase3 cancel-after draft", err);
        }
        if (!rc && ds4_test_session_mtp_tx_start(tested) != 0) {
            rc = fail("phase3 cancel-after start", NULL);
        }
        if (!rc && ds4_test_session_mtp_tx_row(tested, b) != 0) {
            rc = fail("phase3 cancel-after row0", NULL);
        }
        if (!rc && ds4_test_session_mtp_tx_row(tested, draft) != 0) {
            rc = fail("phase3 cancel-after row1", NULL);
        }
        if (!rc && ds4_test_session_mtp_tx_state(tested, NULL, &tx_rows,
                                                 NULL, NULL, NULL, NULL,
                                                 NULL) != 0) {
            rc = fail("phase3 cancel-after tx state", NULL);
        }
        if (!rc && tx_rows != 2u) {
            rc = fail("phase3 cancel-after row count", NULL);
        }
        if (!rc && ds4_test_session_mtp_tx_abort(tested) != 0) {
            rc = fail("phase3 cancel-after abort", NULL);
        }
        const uint32_t rt[2] = {b, draft};
        if (!rc && ds4_test_session_mtp_repair(tested, n, 0, rt) != 0) {
            rc = fail("phase3 cancel-after repair0", NULL);
        }
        uint64_t ht[3];
        uint32_t post = 0;
        if (!rc) rc = phase3_hash(tested, ht, &post,
                                  "phase3 cancel-after hash");
        if (!rc && !phase3_same_state(h0, ht, pos0, post, n)) {
            rc = fail("phase3 cancel-after state", NULL);
        }
        if (!rc && ds4_test_session_mtp_state(
                       tested, &primed, &carry_pos, &carry_valid, NULL,
                       &failed, &repair, NULL, NULL) != 0) {
            rc = fail("phase3 cancel-after predictor state", NULL);
        }
        if (!rc && (primed != n - 1u || carry_pos != n - 1u ||
                    !carry_valid || repair || failed)) {
            rc = fail("phase3 cancel-after predictor frontier", NULL);
        }
    }

    /* 3. First rejection (c=1): lower-level bank select(1) must match the
     * serial target state after b, and the continuation must equal OFF. */
    {
        uint64_t h_b[3], ht[3], hc[3];
        uint32_t pos_b = 0, post = 0, pc = 0, pt = 0;
        if (!rc) rc = phase3_reset(control, tested, prefix, n, tape,
                                   "phase3 miss reset");
        if (!rc) rc = phase3_probe(control, b, p0, vocab, h_b, &pos_b,
                                   "phase3 miss ref b");
        const uint32_t d1_true = argmax_ref(p0, vocab);
        const uint32_t d1_wrong = (d1_true + 1u) % n_vocab;
        const uint32_t v[2] = {b, d1_wrong};
        if (!rc && ds4_test_session_mtp_tx_start(tested) != 0) {
            rc = fail("phase3 miss tx start", NULL);
        }
        if (!rc && ds4_test_session_mtp_tx_row(tested, b) != 0) {
            rc = fail("phase3 miss tx row0", NULL);
        }
        if (!rc && ds4_test_session_mtp_tx_row(tested, d1_wrong) != 0) {
            rc = fail("phase3 miss tx row1", NULL);
        }
        if (!rc && ds4_test_session_mtp_tx_select(tested, 1) != 0) {
            rc = fail("phase3 miss tx select1", NULL);
        }
        if (!rc && ds4_test_session_mtp_repair(tested, n, 1, v) != 0) {
            rc = fail("phase3 miss repair1", NULL);
        }
        if (!rc && ds4_test_session_mtp_tx_end(tested) != 0) {
            rc = fail("phase3 miss tx end", NULL);
        }
        if (!rc && ds4_test_session_mtp_commit(tested, v, 1) != 0) {
            rc = fail("phase3 miss commit", NULL);
        }
        if (!rc) rc = phase3_hash(tested, ht, &post,
                                  "phase3 miss hash");
        if (!rc && !phase3_same_state(h_b, ht, pos_b, post, n + 1u)) {
            rc = fail("phase3 miss B_1 state", NULL);
        }
        uint32_t primed = 0, carry_pos = 0;
        int carry_valid = 0, repair = 0;
        if (!rc && ds4_test_session_mtp_state(
                       tested, &primed, &carry_pos, &carry_valid, NULL,
                       NULL, &repair, NULL, NULL) != 0) {
            rc = fail("phase3 miss predictor state", NULL);
        }
        if (!rc && (primed != n || carry_pos != n || !carry_valid ||
                    repair)) {
            rc = fail("phase3 miss predictor frontier", NULL);
        }
        if (!rc) rc = phase3_probe(control, d1_true, ref, vocab, hc, &pc,
                                   "phase3 miss ref cont");
        if (!rc) rc = phase3_probe(tested, d1_true, got, vocab, ht, &pt,
                                   "phase3 miss test cont");
        if (!rc) {
            const double d = max_abs_delta(ref, got, vocab);
            if (d > 2.0e-4) rc = fail("phase3 miss continuation logits", NULL);
        }
        if (!rc && !phase3_same_state(hc, ht, pc, pt, n + 2u)) {
            rc = fail("phase3 miss continuation state", NULL);
        }
    }

    /* 4. Full hit (c=2) + a second cycle re-armed by the §5.1 repair, with
     * the repaired predictor compared against the CPU oracle. */
    {
        uint64_t h_b[3], h_bd1[3], ht[3];
        uint32_t pos_b = 0, pos_bd1 = 0, post = 0;
        if (!rc) rc = phase3_reset(control, tested, prefix, n, tape,
                                   "phase3 hit reset");
        if (!rc) rc = phase3_probe(control, b, p0, vocab, h_b, &pos_b,
                                   "phase3 hit ref b");
        const uint32_t d1_true = argmax_ref(p0, vocab);
        if (!rc) rc = phase3_probe(control, d1_true, p1, vocab, h_bd1,
                                   &pos_bd1, "phase3 hit ref d1");
        const uint32_t p_first = argmax_ref(p1, vocab);
        uint32_t c1 = 0, toks1[2] = {0, 0}, pend1 = 0;
        int pv1 = 0;
        if (!rc && ds4_test_session_mtp_k1_cycle(
                       tested, b, (int)d1_true, -1, -1, &c1, toks1,
                       &pend1, &pv1, err, sizeof(err)) != 0) {
            rc = fail("phase3 hit cycle1", err);
        }
        if (!rc) {
            float *vlog = malloc((size_t)vocab * sizeof(float));
            if (vlog &&
                ds4_test_session_mtp_read_verify_logits(tested, 0, vlog,
                                                        vocab) == 0) {
                printf("qwen mtp session: phase3 hit1 verify row0 vs P0 "
                       "max_abs=%.9g top=%u/%u\n",
                       max_abs_delta(vlog, p0, vocab),
                       argmax_ref(vlog, vocab), argmax_ref(p0, vocab));
            }
            if (vlog &&
                ds4_test_session_mtp_read_verify_logits(tested, 1, vlog,
                                                        vocab) == 0) {
                printf("qwen mtp session: phase3 hit1 verify row1 vs P1 "
                       "max_abs=%.9g top=%u/%u\n",
                       max_abs_delta(vlog, p1, vocab),
                       argmax_ref(vlog, vocab), argmax_ref(p1, vocab));
            }
            free(vlog);
        }
        if (!rc && (c1 != 2u || toks1[0] != b || toks1[1] != d1_true ||
                    pend1 != p_first || !pv1)) {
            printf("qwen mtp session: phase3 hit1 detail c=%u toks=%u/%u "
                   "b=%u d1=%u pend=%u ref=%u pv=%d\n", c1, toks1[0],
                   toks1[1], b, d1_true, pend1, p_first, pv1);
            rc = fail("phase3 hit cycle1 result", NULL);
        }
        if (!rc) rc = phase3_hash(tested, ht, &post, "phase3 hit hash");
        if (!rc && !phase3_same_state(h_bd1, ht, pos_bd1, post, n + 2u)) {
            rc = fail("phase3 hit B_2 state", NULL);
        }
        /* Preserve cycle1's true residuals before cycle2 overwrites the
         * transaction banks; the CPU oracle needs them to reproduce the
         * repaired frontier cycle2 starts from. */
        if (!rc &&
            (ds4_test_session_mtp_read_tx_residual(tested, 0, Rc1_0,
                                                   HC_DIM) != 0 ||
             ds4_test_session_mtp_read_tx_residual(tested, 1, Rc1_1,
                                                   HC_DIM) != 0)) {
            rc = fail("phase3 cycle1 residuals", NULL);
        }

        /* Second cycle uses the natural draft from the repaired predictor. */
        uint32_t c2 = 0, toks2[2] = {0, 0}, pend2 = 0;
        int pv2 = 0;
        if (!rc && ds4_test_session_mtp_k1_cycle(
                       tested, pend1, -1, -1, -1, &c2, toks2, &pend2,
                       &pv2, err, sizeof(err)) != 0) {
            rc = fail("phase3 hit cycle2 re-arm", err);
        }
        uint64_t h_p[3], h_pd[3];
        uint32_t pos_p = 0, pos_pd = 0;
        if (!rc) rc = phase3_probe(control, pend1, p1, vocab, h_p, &pos_p,
                                   "phase3 hit ref pend1");
        const uint32_t d1_next = argmax_ref(p1, vocab);
        if (!rc && toks2[0] != pend1) {
            rc = fail("phase3 hit cycle2 first token", NULL);
        }
        if (!rc && (toks2[1] == d1_next ? (c2 != 2u) : (c2 != 1u))) {
            rc = fail("phase3 hit cycle2 acceptance", NULL);
        }
        if (!rc && c2 == 2u) {
            if (!rc) rc = phase3_probe(control, d1_next, p1, vocab, h_pd,
                                       &pos_pd,
                                       "phase3 hit ref pend1 d1");
            if (!rc) rc = phase3_hash(tested, ht, &post,
                                      "phase3 hit2 hash");
            if (!rc && !phase3_same_state(h_pd, ht, pos_pd, post, n + 4u)) {
                rc = fail("phase3 hit cycle2 B_2 state", NULL);
            }
        } else if (!rc) {
            if (!rc) rc = phase3_hash(tested, ht, &post,
                                      "phase3 hit2 hash");
            if (!rc && !phase3_same_state(h_p, ht, pos_p, post, n + 3u)) {
                rc = fail("phase3 hit cycle2 B_1 state", NULL);
            }
        }

        /* §5.1 repair exactness: the CPU oracle primed with the same tape
         * and the transaction's true residual rows must produce the same
         * next proposal as the repaired GPU predictor. */
        if (!rc &&
            (ds4_test_session_mtp_read_tx_residual(tested, 0, R0,
                                                   HC_DIM) != 0 ||
             ds4_test_session_mtp_read_tx_residual(tested, 1, R1,
                                                   HC_DIM) != 0)) {
            rc = fail("phase3 tx residuals", NULL);
        }
        uint32_t d1_gpu = 0;
        if (!rc && ds4_test_session_mtp_draft(tested, pend2, 1, &d1_gpu,
                                              NULL, NULL, NULL, err,
                                              sizeof(err)) != 0) {
            rc = fail("phase3 oracle draft", err);
        }
        if (!rc && ds4_test_session_mtp_read_logits(tested, got, vocab) != 0) {
            rc = fail("phase3 oracle logits", NULL);
        }
        /* Reproduce the GPU frontier: draft row of cycle1, its catch-up,
         * draft row of cycle2 and the cycle2 repair/final step. */
        phase3_step steps[5];
        uint32_t n_steps = 0;
        steps[n_steps++] = (phase3_step){tape + (size_t)(n - 1u) * HC_DIM,
                                         b, n - 1u};
        steps[n_steps++] = (phase3_step){Rc1_0, d1_true, n};
        steps[n_steps++] = (phase3_step){Rc1_1, pend1, n + 1u};
        if (c2 == 2u) {
            steps[n_steps++] = (phase3_step){R0, toks2[1], n + 2u};
            steps[n_steps++] = (phase3_step){R1, pend2, n + 3u};
        } else {
            steps[n_steps++] = (phase3_step){R0, pend2, n + 2u};
        }
        if (!rc) {
            rc = phase3_oracle_run(getenv("DS4_QWEN_MTP_FILE"), tape,
                                   prefix, n, steps, n_steps, ref, sink);
        }
        if (!rc) {
            const uint32_t d1_cpu = argmax_ref(ref, vocab);
            const double d = predictor_logits_delta(tested, got, ref, vocab);
            printf("qwen mtp session: phase3 repair oracle c2=%u "
                   "d1=%u/%u max_abs=%.9g\n", c2, d1_gpu, d1_cpu, d);
            if ((predictor_token_in_map(tested, d1_cpu) &&
                 d1_gpu != d1_cpu) || d > 0.01) {
                rc = fail("phase3 repair diverges from oracle", NULL);
            }
        }

        /* Forced full hit on the second cycle: guarantees the two-row
         * repair loop and the oracle repair2 branch independent of the
         * natural draft's quality. */
        {
            uint64_t hh[3];
            uint32_t hp = 0;
            if (!rc) rc = phase3_reset(control, tested, prefix, n, tape,
                                       "phase3 hit2 reset");
            if (!rc) rc = phase3_probe(control, b, p0, vocab, hh, &hp,
                                       "phase3 hit2 ref b");
            const uint32_t d1_a = argmax_ref(p0, vocab);
            if (!rc) rc = phase3_probe(control, d1_a, p1, vocab, hh, &hp,
                                       "phase3 hit2 ref d1");
            const uint32_t pend_a = argmax_ref(p1, vocab);
            uint32_t cc1 = 0, tt1[2] = {0, 0}, pp1 = 0;
            int vv1 = 0;
            if (!rc && ds4_test_session_mtp_k1_cycle(
                           tested, b, (int)d1_a, -1, -1, &cc1, tt1, &pp1,
                           &vv1, err, sizeof(err)) != 0) {
                rc = fail("phase3 hit2 cycle1", err);
            }
            if (!rc && (cc1 != 2u || tt1[1] != d1_a || pp1 != pend_a)) {
                rc = fail("phase3 hit2 cycle1 result", NULL);
            }
            if (!rc &&
                (ds4_test_session_mtp_read_tx_residual(tested, 0, Rc1_0,
                                                       HC_DIM) != 0 ||
                 ds4_test_session_mtp_read_tx_residual(tested, 1, Rc1_1,
                                                       HC_DIM) != 0)) {
                rc = fail("phase3 hit2 cycle1 residuals", NULL);
            }
            /* The next pending target token and its verified successor. */
            if (!rc) rc = phase3_probe(control, pend_a, p1, vocab, hh, &hp,
                                       "phase3 hit2 ref pend");
            const uint32_t d1_b = argmax_ref(p1, vocab);
            uint32_t cc2 = 0, tt2[2] = {0, 0}, pp2 = 0;
            int vv2 = 0;
            if (!rc && ds4_test_session_mtp_k1_cycle(
                           tested, pend_a, (int)d1_b, -1, -1, &cc2, tt2,
                           &pp2, &vv2, err, sizeof(err)) != 0) {
                rc = fail("phase3 hit2 cycle2", err);
            }
            if (!rc && (cc2 != 2u || tt2[1] != d1_b)) {
                rc = fail("phase3 hit2 cycle2 result", NULL);
            }
            if (!rc &&
                (ds4_test_session_mtp_read_tx_residual(tested, 0, R0,
                                                       HC_DIM) != 0 ||
                 ds4_test_session_mtp_read_tx_residual(tested, 1, R1,
                                                       HC_DIM) != 0)) {
                rc = fail("phase3 hit2 cycle2 residuals", NULL);
            }
            uint32_t d1_gpu2 = 0;
            if (!rc && ds4_test_session_mtp_draft(tested, pp2, 1, &d1_gpu2,
                                                  NULL, NULL, NULL, err,
                                                  sizeof(err)) != 0) {
                rc = fail("phase3 hit2 draft", err);
            }
            if (!rc &&
                ds4_test_session_mtp_read_logits(tested, got, vocab) != 0) {
                rc = fail("phase3 hit2 logits", NULL);
            }
            if (!rc) {
                const phase3_step s2[5] = {
                    {tape + (size_t)(n - 1u) * HC_DIM, b, n - 1u},
                    {Rc1_0, d1_a, n},
                    {Rc1_1, pend_a, n + 1u},
                    {R0, d1_b, n + 2u},
                    {R1, pp2, n + 3u},
                };
                rc = phase3_oracle_run(getenv("DS4_QWEN_MTP_FILE"), tape,
                                       prefix, n, s2, 5u, ref, sink);
            }
            if (!rc) {
                const uint32_t d1_cpu2 = argmax_ref(ref, vocab);
                const double d = predictor_logits_delta(tested, got, ref,
                                                        vocab);
                printf("qwen mtp session: phase3 repair2 oracle "
                       "d1=%u/%u max_abs=%.9g\n", d1_gpu2, d1_cpu2, d);
                if ((predictor_token_in_map(tested, d1_cpu2) &&
                     d1_gpu2 != d1_cpu2) || d > 0.01) {
                    rc = fail("phase3 repair2 diverges from oracle", NULL);
                }
            }
        }
    }

    /* 5. EOG as d1: the row is a boundary, never consumed or published. */
    {
        uint64_t h_b[3], ht[3];
        uint32_t pos_b = 0, post = 0;
        if (!rc) rc = phase3_reset(control, tested, prefix, n, tape,
                                   "phase3 eos-d1 reset");
        if (!rc) rc = phase3_probe(control, b, p0, vocab, h_b, &pos_b,
                                   "phase3 eos-d1 ref b");
        uint32_t c = 0, toks[2] = {0, 0}, pend = 0;
        int pv = 0;
        if (!rc && ds4_test_session_mtp_k1_cycle(
                       tested, b, eos, eos, -1, &c, toks, &pend, &pv, err,
                       sizeof(err)) != 0) {
            rc = fail("phase3 eos-d1 cycle", err);
        }
        if (!rc && c != 1u) rc = fail("phase3 eos-d1 retain", NULL);
        if (!rc && ds4_session_pos(tested) != (int)(n + 1u)) {
            rc = fail("phase3 eos-d1 position", NULL);
        }
        if (!rc) rc = phase3_hash(tested, ht, &post, "phase3 eos-d1 hash");
        if (!rc && !phase3_same_state(h_b, ht, pos_b, post, n + 1u)) {
            rc = fail("phase3 eos-d1 state", NULL);
        }
    }

    /* 6. EOG as b: idle boundary, no draft, no state change. */
    {
        uint64_t h0b[3], ht[3];
        uint32_t pos_b = 0, post = 0;
        if (!rc) rc = phase3_reset(control, tested, prefix, n, tape,
                                   "phase3 eos-b reset");
        if (!rc) rc = phase3_hash(control, h0b, &pos_b,
                                  "phase3 eos-b ref");
        uint32_t c = 0, pend = 0;
        int pv = 0;
        if (!rc && ds4_test_session_mtp_k1_cycle(
                       tested, (uint32_t)eos, -1, eos, -1, &c, NULL, &pend,
                       &pv, err, sizeof(err)) != 0) {
            rc = fail("phase3 eos-b cycle", err);
        }
        if (!rc && (c != 0u || pend != (uint32_t)eos || !pv)) {
            rc = fail("phase3 eos-b retain", NULL);
        }
        if (!rc && ds4_session_pos(tested) != (int)n) {
            rc = fail("phase3 eos-b position", NULL);
        }
        if (!rc) rc = phase3_hash(tested, ht, &post, "phase3 eos-b hash");
        if (!rc && !phase3_same_state(h0b, ht, pos_b, post, n)) {
            rc = fail("phase3 eos-b state", NULL);
        }
        uint32_t primed = 0, carry_pos = 0;
        int carry_valid = 0, repair = 0;
        if (!rc && ds4_test_session_mtp_state(
                       tested, &primed, &carry_pos, &carry_valid, NULL,
                       NULL, &repair, NULL, NULL) != 0) {
            rc = fail("phase3 eos-b predictor state", NULL);
        }
        if (!rc && (primed != n - 1u || carry_pos != n - 1u ||
                    !carry_valid || repair)) {
            rc = fail("phase3 eos-b predictor frontier", NULL);
        }
    }

    /* 7. Output limit truncates a full hit to the retained block. */
    {
        uint64_t h_b[3], ht[3];
        uint32_t pos_b = 0, post = 0;
        if (!rc) rc = phase3_reset(control, tested, prefix, n, tape,
                                   "phase3 limit reset");
        if (!rc) rc = phase3_probe(control, b, p0, vocab, h_b, &pos_b,
                                   "phase3 limit ref b");
        const uint32_t d1_true = argmax_ref(p0, vocab);
        uint32_t c = 0, toks[2] = {0, 0}, pend = 0;
        int pv = 0;
        if (!rc && ds4_test_session_mtp_k1_cycle(
                       tested, b, (int)d1_true, -1, 1, &c, toks, &pend,
                       &pv, err, sizeof(err)) != 0) {
            rc = fail("phase3 limit cycle", err);
        }
        if (!rc && (c != 1u || toks[0] != b || pend != d1_true)) {
            rc = fail("phase3 limit retain", NULL);
        }
        if (!rc) rc = phase3_hash(tested, ht, &post, "phase3 limit hash");
        if (!rc && !phase3_same_state(h_b, ht, pos_b, post, n + 1u)) {
            rc = fail("phase3 limit state", NULL);
        }
    }

done:
    free(ref);
    free(got);
    free(p0);
    free(p1);
    free(R0);
    free(R1);
    free(Rc1_0);
    free(Rc1_1);
    free(sink);
    return rc;
}

/* -------------------------------------------------------------------------
 * Phase 4: repeated spec cycles, frontend retain/guard callbacks, lifecycle
 * (reset/invalidate/continuation/re-prime), payload save/load with and
 * without the predictor block, and in-flight-transaction save refusal.
 * ------------------------------------------------------------------------- */

typedef struct {
    uint32_t stop_at;  /* retain exactly this many candidates */
    uint32_t observed; /* candidate count last seen by the callback */
} phase4_retain;

static int phase4_retain_cb(void *ud, const uint32_t *tokens, uint32_t n) {
    phase4_retain *r = (phase4_retain *)ud;
    (void)tokens;
    r->observed = n;
    if (r->stop_at > n) return (int)n;
    return (int)r->stop_at;
}

typedef struct {
    uint32_t token; /* stop at this candidate token */
    int consume;    /* 1: include the token; 0: exclude it */
} phase4_guard_cb;

static int phase4_guard(void *ud, const uint32_t *tokens, uint32_t n) {
    phase4_guard_cb *g = (phase4_guard_cb *)ud;
    for (uint32_t j = 0; j < n; j++) {
        if (tokens[j] == g->token) {
            return g->consume ? (int)(j + 1u) : (int)j;
        }
    }
    return (int)n;
}

static int phase4_new_session(ds4_engine *engine, ds4_session **out) {
    if (!out) return 1;
    *out = NULL;
    return ds4_session_create(out, engine, TEST_CTX) == 0 && *out ? 0 : 1;
}

typedef struct {
    int cancelled;
} phase4_cancel_flag;

static bool phase4_cancel_cb(void *ud) {
    return ((phase4_cancel_flag *)ud)->cancelled != 0;
}

static int run_phase4_tests(ds4_engine *engine, ds4_session *control,
                            ds4_session *tested, int vocab,
                            const ds4_tokens *prefix, uint32_t n,
                            const float *tape) {
    int rc = 0;
    const int eos = ds4_token_eos(engine);
    float *ref = malloc((size_t)vocab * sizeof(float));
    float *got = malloc((size_t)vocab * sizeof(float));
    float *p0 = malloc((size_t)vocab * sizeof(float));
    if (!ref || !got || !p0) {
        rc = fail("phase4 allocation", NULL);
        goto done;
    }
    char err[256] = {0};

    /* A. Three consecutive K=1 spec cycles through the session wrapper,
     * including one output-limited cycle.  The MTP-off control mirrors every
     * retained block serially; frontiers must match bit-exactly. */
    {
        uint32_t pos = n;
        uint32_t b = 0;
        if (!rc) rc = phase3_reset(control, tested, prefix, n, tape,
                                   "phase4 cycles reset");
        if (!rc && ds4_session_copy_logits(control, ref, vocab) != vocab) {
            rc = fail("phase4 cycle ref logits", NULL);
        }
        if (!rc) b = argmax_ref(ref, vocab);
        for (int cyc = 0; !rc && cyc < 3; cyc++) {
            const int max_out = (cyc == 1) ? 1 : 8;
            uint32_t c = 0, toks[5] = {0, 0, 0, 0, 0}, pend = 0;
            if (ds4_test_session_mtp_spec_cycle(tested, b, max_out, eos,
                                                NULL, NULL, &c, toks,
                                                &pend, err,
                                                sizeof(err)) != 0) {
                rc = fail("phase4 spec cycle", err);
                break;
            }
            if (c > 5u || (max_out == 1 && c > 1u)) {
                rc = fail("phase4 cycle retained count", NULL);
                break;
            }
            uint64_t hc[3] = {0, 0, 0}, ht[3];
            uint32_t pc = pos, pt = 0;
            for (uint32_t j = 0; !rc && j < c; j++) {
                rc = phase3_probe(control, toks[j], ref, vocab, hc, &pc,
                                  "phase4 control mirror");
            }
            if (!rc && c == 0) {
                rc = phase3_hash(control, hc, &pc, "phase4 control hash");
            }
            pos += c;
            if (!rc) rc = phase3_hash(tested, ht, &pt,
                                      "phase4 tested hash");
            if (!rc && c == 1u) {
                float *vlog = malloc((size_t)vocab * sizeof(float));
                if (vlog && ds4_test_session_mtp_read_verify_logits(
                                tested, 0, vlog, vocab) == 0) {
                    printf("qwen mtp session: phase4 cyc=%d b=%u tok=%u "
                           "row0 vs ref max_abs=%.9g top=%u/%u\n",
                           cyc, b, toks[0],
                           max_abs_delta(vlog, ref, vocab),
                           argmax_ref(vlog, vocab), argmax_ref(ref, vocab));
                }
                free(vlog);
            }
            if (!rc && !phase3_same_state(hc, ht, pc, pt, pos)) {
                rc = fail("phase4 cycle frontier mismatch", NULL);
            }
            if (!rc && ds4_session_pos(tested) != (int)pos) {
                rc = fail("phase4 cycle checkpoint mismatch", NULL);
            }
            if (!rc) {
                b = argmax_ref(ref, vocab);
                if (pend != b) {
                    rc = fail("phase4 pending head mismatch", NULL);
                }
            }
        }
        if (!rc) {
            printf("qwen mtp session: phase4 cycles ok pos=%u\n", pos);
        }
        /* Public session wrapper (the CLI path when MTP is enabled): must
         * consume first_token exactly once and mirror the same frontier. */
        if (!rc) {
            uint32_t b2 = 0;
            if (ds4_session_copy_logits(control, ref, vocab) != vocab) {
                rc = fail("phase4 public wrapper logits", NULL);
            } else {
                b2 = argmax_ref(ref, vocab);
            }
            if (!rc) {
                int accepted[5] = {0, 0, 0, 0, 0};
                char werr[256] = {0};
                const int cpub = ds4_session_eval_speculative_argmax(
                    tested, (int)b2, 8, eos, accepted, 5, werr,
                    sizeof(werr));
                if (cpub < 0) {
                    rc = fail("phase4 public wrapper", werr);
                } else if (cpub > 5 ||
                           (cpub >= 1 && accepted[0] != (int)b2)) {
                    rc = fail("phase4 public wrapper block", NULL);
                } else {
                    uint64_t hc[3] = {0, 0, 0}, ht[3];
                    uint32_t pc = pos, pt = 0;
                    for (int j = 0; !rc && j < cpub; j++) {
                        rc = phase3_probe(control, (uint32_t)accepted[j],
                                          ref, vocab, hc, &pc,
                                          "phase4 public mirror");
                    }
                    if (!rc && cpub == 0) {
                        rc = phase3_hash(control, hc, &pc,
                                         "phase4 public hash");
                    }
                    pos += (uint32_t)cpub;
                    if (!rc) rc = phase3_hash(tested, ht, &pt,
                                              "phase4 public tested hash");
                    if (!rc && !phase3_same_state(hc, ht, pc, pt, pos)) {
                        rc = fail("phase4 public wrapper frontier", NULL);
                    }
                }
            }
        }
    }

    /* B. Retain/guard callback truncation through a forced full hit: the
     * transaction must keep exactly the callback's prefix and discard the
     * later accepted rows (no hidden committed suffix). */
    {
        uint32_t b = 0, d1_true = 0;
        uint64_t hb[3], ht[3];
        uint32_t pb = 0, pt = 0;
        if (!rc) rc = phase3_reset(control, tested, prefix, n, tape,
                                   "phase4 guard reset");
        if (!rc && ds4_session_copy_logits(control, ref, vocab) != vocab) {
            rc = fail("phase4 guard logits", NULL);
        }
        if (!rc) b = argmax_ref(ref, vocab);
        if (!rc) rc = phase3_probe(control, b, p0, vocab, hb, &pb,
                                   "phase4 guard ref b");
        if (!rc) d1_true = argmax_ref(p0, vocab);

        /* retain exactly b (a full hit truncated by the policy) */
        uint32_t c = 0, toks[2] = {0, 0};
        phase4_retain r1 = { .stop_at = 1, .observed = 0 };
        if (!rc && ds4_test_session_mtp_k1_cycle_retain(
                       tested, b, (int)d1_true, eos, 2, phase4_retain_cb,
                       &r1, &c, toks, NULL, NULL, err, sizeof(err)) != 0) {
            rc = fail("phase4 retain1 cycle", err);
        }
        if (!rc && (c != 1u || r1.observed < 1u)) {
            rc = fail("phase4 retain1 result", NULL);
        }
        if (!rc) rc = phase3_hash(tested, ht, &pt, "phase4 retain1 hash");
        if (!rc && !phase3_same_state(hb, ht, pb, pt, n + 1u)) {
            rc = fail("phase4 retain1 hidden suffix", NULL);
        }

        /* retain zero (guard fires before the block) */
        if (!rc) rc = phase3_reset(control, tested, prefix, n, tape,
                                   "phase4 retain0 reset");
        if (!rc) rc = phase3_hash(control, hb, &pb, "phase4 retain0 ref");
        phase4_retain r0 = { .stop_at = 0, .observed = 0 };
        if (!rc && ds4_test_session_mtp_k1_cycle_retain(
                       tested, b, (int)d1_true, eos, 2, phase4_retain_cb,
                       &r0, &c, toks, NULL, NULL, err, sizeof(err)) != 0) {
            rc = fail("phase4 retain0 cycle", err);
        }
        if (!rc && c != 0u) rc = fail("phase4 retain0 result", NULL);
        if (!rc) rc = phase3_hash(tested, ht, &pt, "phase4 retain0 hash");
        if (!rc && !phase3_same_state(hb, ht, pb, pt, n)) {
            rc = fail("phase4 retain0 frontier", NULL);
        }

        /* guard consuming d1 (includes both rows) */
        uint64_t hd1[3], ht2[3];
        uint32_t pd1 = 0, pt2 = 0;
        uint32_t d1_2 = 0;
        if (!rc) rc = phase3_reset(control, tested, prefix, n, tape,
                                   "phase4 guard d1 reset");
        if (!rc) rc = phase3_probe(control, b, p0, vocab, hd1, &pd1,
                                   "phase4 guard d1 ref b");
        if (!rc) d1_2 = argmax_ref(p0, vocab);
        if (!rc) rc = phase3_probe(control, d1_2, p0, vocab, hd1, &pd1,
                                   "phase4 guard d1 ref d1");
        phase4_guard_cb g = { .token = d1_2, .consume = 1 };
        if (!rc && ds4_test_session_mtp_k1_cycle_retain(
                       tested, b, (int)d1_2, eos, 2, phase4_guard, &g,
                       &c, toks, NULL, NULL, err, sizeof(err)) != 0) {
            rc = fail("phase4 guard d1 cycle", err);
        }
        if (!rc && c != 2u) rc = fail("phase4 guard d1 result", NULL);
        if (!rc) rc = phase3_hash(tested, ht2, &pt2,
                                  "phase4 guard d1 hash");
        if (!rc && !phase3_same_state(hd1, ht2, pd1, pt2, n + 2u)) {
            rc = fail("phase4 guard d1 frontier", NULL);
        }

        /* Cancellation before the draft: nothing is drafted, consumed or
         * published and the frontier is untouched. */
        if (!rc) rc = phase3_reset(control, tested, prefix, n, tape,
                                   "phase4 cancel reset");
        if (!rc) rc = phase3_hash(control, hb, &pb, "phase4 cancel ref");
        phase4_cancel_flag cancel = { .cancelled = 1 };
        ds4_session_set_cancel(tested, phase4_cancel_cb, &cancel);
        if (!rc) {
            uint32_t cc = 0, ctoks[2] = {0, 0};
            char cerr[256] = {0};
            if (ds4_test_session_mtp_spec_cycle(tested, b, 2, eos, NULL,
                                                NULL, &cc, ctoks, NULL,
                                                cerr, sizeof(cerr)) == 0) {
                rc = fail("phase4 cancel accepted cycle", NULL);
            }
        }
        ds4_session_set_cancel(tested, NULL, NULL);
        if (!rc) rc = phase3_hash(tested, ht, &pt, "phase4 cancel hash");
        if (!rc && !phase3_same_state(hb, ht, pb, pt, n)) {
            rc = fail("phase4 cancel frontier", NULL);
        }
        if (!rc) printf("qwen mtp session: phase4 guard/cancel ok\n");
        (void)toks;
    }

    /* C. Lifecycle: explicit reset then matching-prefix sync must rebuild
     * and re-prime; invalidate follows the same policy. */
    {
        uint32_t primed = 0, carry_pos = 0;
        int carry_valid = 0;
        if (!rc) rc = phase3_reset(control, tested, prefix, n, tape,
                                   "phase4 lifecycle reset");
        if (!rc && ds4_test_session_mtp_reset(tested) != 0) {
            rc = fail("phase4 predictor reset", NULL);
        }
        if (!rc && ds4_test_session_mtp_state(
                       tested, &primed, &carry_pos, &carry_valid, NULL,
                       NULL, NULL, NULL, NULL) != 0) {
            rc = fail("phase4 unprimed state", NULL);
        }
        if (!rc && (primed != 0u || carry_valid)) {
            rc = fail("phase4 predictor not unprimed", NULL);
        }
        if (!rc) rc = sync_or_fail(tested, prefix, "phase4 re-prime sync");
        if (!rc && ds4_test_session_mtp_state(
                       tested, &primed, &carry_pos, &carry_valid, NULL,
                       NULL, NULL, NULL, NULL) != 0) {
            rc = fail("phase4 reprimed state", NULL);
        }
        if (!rc && (primed != n - 1u || carry_pos != n - 1u ||
                    !carry_valid)) {
            rc = fail("phase4 re-prime frontier", NULL);
        }
        if (!rc) ds4_session_invalidate(tested);
        if (!rc) rc = sync_or_fail(tested, prefix, "phase4 invalidate sync");
        if (!rc && ds4_test_session_mtp_state(
                       tested, &primed, &carry_pos, &carry_valid, NULL,
                       NULL, NULL, NULL, NULL) != 0) {
            rc = fail("phase4 invalidate state", NULL);
        }
        if (!rc && (primed != n - 1u || carry_pos != n - 1u ||
                    !carry_valid)) {
            rc = fail("phase4 invalidate frontier", NULL);
        }
        /* Matching-prefix continuation primes the new rows too. */
        ds4_tokens extended = {0};
        if (!rc) {
            ds4_tokenize_text(engine,
                              "Hello world, this is a short multi-token "
                              "Qwen attention validation prompt used for "
                              "MTP teacher forcing across several prefill "
                              "chunks. Continue.",
                              &extended);
            if (extended.len <= (int)n) rc = fail("phase4 extend prompt", NULL);
        }
        if (!rc) rc = sync_or_fail(tested, &extended, "phase4 continuation");
        if (!rc && ds4_test_session_mtp_state(
                       tested, &primed, &carry_pos, &carry_valid, NULL,
                       NULL, NULL, NULL, NULL) != 0) {
            rc = fail("phase4 continuation state", NULL);
        }
        if (!rc && (primed != (uint32_t)extended.len - 1u ||
                    carry_pos != (uint32_t)extended.len - 1u ||
                    !carry_valid)) {
            rc = fail("phase4 continuation frontier", NULL);
        }
        ds4_tokens_free(&extended);
        if (!rc) printf("qwen mtp session: phase4 lifecycle ok\n");
    }

    /* D. Payload with the predictor block: in-flight save refusal, snapshot
     * roundtrip, restored predictor drafts without a rebuild. */
    {
        ds4_session_snapshot snap = {0};
        ds4_session *loaded = NULL;
        if (!rc) rc = phase3_reset(control, tested, prefix, n, tape,
                                   "phase4 payload reset");
        /* In-flight transaction save must be refused. */
        if (!rc && ds4_test_session_mtp_tx_start(tested) != 0) {
            rc = fail("phase4 tx save start", NULL);
        }
        if (!rc) {
            char save_err[256] = {0};
            ds4_session_snapshot in_flight = {0};
            if (ds4_session_save_snapshot(tested, &in_flight, save_err,
                                          sizeof(save_err)) == 0) {
                ds4_session_snapshot_free(&in_flight);
                rc = fail("phase4 in-flight save accepted", NULL);
            }
        }
        if (!rc && ds4_test_session_mtp_tx_abort(tested) != 0) {
            rc = fail("phase4 tx save abort", NULL);
        }
        if (!rc && ds4_test_session_mtp_payload_bytes(tested) <= 0) {
            rc = fail("phase4 payload block missing", NULL);
        } else if (!rc) {
            printf("qwen mtp session: phase4 payload block bytes=%d\n",
                   ds4_test_session_mtp_payload_bytes(tested));
        }
        if (!rc && ds4_session_save_snapshot(tested, &snap, err,
                                             sizeof(err)) != 0) {
            rc = fail("phase4 save snapshot", err);
        }
        if (!rc && phase4_new_session(engine, &loaded) != 0) {
            rc = fail("phase4 loaded create", NULL);
        }
        if (!rc && ds4_session_load_snapshot(loaded, &snap, err,
                                             sizeof(err)) != 0) {
            rc = fail("phase4 load snapshot", err);
        }
        uint32_t primed = 0, carry_pos = 0;
        int carry_valid = 0;
        if (!rc && ds4_test_session_mtp_state(
                       loaded, &primed, &carry_pos, &carry_valid, NULL,
                       NULL, NULL, NULL, NULL) != 0) {
            rc = fail("phase4 loaded predictor state", NULL);
        }
        if (!rc && (primed != n - 1u || carry_pos != n - 1u ||
                    !carry_valid)) {
            rc = fail("phase4 loaded predictor frontier", NULL);
        }
        /* Continuation probe from the restored frontier. */
        uint64_t ht[3], hl[3];
        uint32_t pt = 0, pl = 0;
        if (!rc && ds4_session_pos(loaded) != ds4_session_pos(tested)) {
            rc = fail("phase4 loaded checkpoint position", NULL);
        }
        if (!rc && ds4_session_copy_logits(tested, ref, vocab) != vocab) {
            rc = fail("phase4 tested logits", NULL);
        }
        const uint32_t b = rc ? 0u : argmax_ref(ref, vocab);
        if (!rc) rc = phase3_probe(tested, b, ref, vocab, ht, &pt,
                                   "phase4 tested probe");
        if (!rc) rc = phase3_probe(loaded, b, got, vocab, hl, &pl,
                                   "phase4 loaded probe");
        if (!rc) {
            const double d = max_abs_delta(ref, got, vocab);
            printf("qwen mtp session: phase4 payload continuation "
                   "max_abs=%.9g\n", d);
            if (d > 2.0e-4) {
                rc = fail("phase4 loaded continuation logits", NULL);
            }
        }
        if (!rc && !phase3_same_state(ht, hl, pt, pl, pt)) {
            rc = fail("phase4 loaded continuation state", NULL);
        }
        if (!rc) printf("qwen mtp session: phase4 payload load ok\n");
        ds4_session_snapshot_free(&snap);
        if (loaded) ds4_session_free(loaded);
    }

    /* E. Old payload without the predictor block: load stays coherent, the
     * predictor is unprimed, a matching-prefix sync rebuilds/re-primes, and
     * a block-bearing payload is skipped by an MTP-off session. */
    {
        ds4_session_snapshot snap = {0};
        ds4_session *loaded = NULL;
        ds4_session *mtp_off = NULL;
        if (!rc) rc = phase3_reset(control, tested, prefix, n, tape,
                                   "phase4 legacy reset");
        if (!rc && ds4_session_save_snapshot(tested, &snap, err,
                                             sizeof(err)) != 0) {
            rc = fail("phase4 legacy save", err);
        }
        const int block_bytes = ds4_test_session_mtp_payload_bytes(tested);
        if (!rc && block_bytes <= 0) {
            rc = fail("phase4 legacy block size", NULL);
        }
        ds4_session_snapshot legacy = snap;
        if (!rc) {
            if ((uint64_t)block_bytes >= legacy.len) {
                rc = fail("phase4 legacy truncation", NULL);
            } else {
                legacy.len -= (uint64_t)block_bytes;
            }
        }
        if (!rc && phase4_new_session(engine, &loaded) != 0) {
            rc = fail("phase4 legacy loaded create", NULL);
        }
        if (!rc && ds4_session_load_snapshot(loaded, &legacy, err,
                                             sizeof(err)) != 0) {
            rc = fail("phase4 legacy load", err);
        }
        uint32_t primed = 0, carry_pos = 0;
        int carry_valid = 0;
        if (!rc && ds4_test_session_mtp_state(
                       loaded, &primed, &carry_pos, &carry_valid, NULL,
                       NULL, NULL, NULL, NULL) != 0) {
            rc = fail("phase4 legacy predictor state", NULL);
        }
        if (!rc && (primed != 0u || carry_valid)) {
            rc = fail("phase4 legacy predictor primed", NULL);
        }
        {
            uint32_t c = 0, toks[5] = {0, 0, 0, 0, 0};
            if (!rc && ds4_test_session_mtp_spec_cycle(
                           loaded, 0, 2, eos, NULL, NULL, &c, toks, NULL,
                           err, sizeof(err)) == 0) {
                rc = fail("phase4 unprimed cycle accepted", NULL);
            }
        }
        if (!rc) rc = sync_or_fail(loaded, prefix,
                                   "phase4 legacy rebuild");
        if (!rc && ds4_test_session_mtp_state(
                       loaded, &primed, &carry_pos, &carry_valid, NULL,
                       NULL, NULL, NULL, NULL) != 0) {
            rc = fail("phase4 legacy reprimed state", NULL);
        }
        if (!rc && (primed != n - 1u || carry_pos != n - 1u ||
                    !carry_valid)) {
            rc = fail("phase4 legacy rebuild frontier", NULL);
        }
        /* Portability: an MTP-off session consumes and discards the block. */
        if (!rc && phase4_new_session(engine, &mtp_off) != 0) {
            rc = fail("phase4 mtp-off create", NULL);
        }
        if (!rc && ds4_test_session_mtp_detach(mtp_off) != 0) {
            rc = fail("phase4 mtp-off detach", NULL);
        }
        if (!rc && ds4_session_load_snapshot(mtp_off, &snap, err,
                                             sizeof(err)) != 0) {
            rc = fail("phase4 mtp-off load", err);
        }
        if (!rc && ds4_session_pos(mtp_off) != (int)n) {
            rc = fail("phase4 mtp-off position", NULL);
        }
        if (!rc) rc = sync_or_fail(mtp_off, prefix,
                                   "phase4 mtp-off continuation");
        if (!rc) printf("qwen mtp session: phase4 legacy payload ok\n");
        ds4_session_snapshot_free(&snap);
        if (loaded) ds4_session_free(loaded);
        if (mtp_off) ds4_session_free(mtp_off);
    }

done:
    free(ref);
    free(got);
    free(p0);
    return rc;
}

/* -------------------------------------------------------------------------
 * Phase 5: recursive (K=2/3/4) serial oracle.
 *
 * For every K and every accepted-prefix length A=0..K: force a candidate
 * block with exactly A accepted proposals, verify the retained prefix and
 * pending head against the serial MTP-off control, and compare the §5.1
 * repaired predictor (next proposal) with the CPU oracle replayed from the
 * transaction's true target residual rows.  Capacity and stop/guard policy
 * are unit-tested first.
 * ------------------------------------------------------------------------- */
static int run_phase5_tests(ds4_engine *engine, ds4_session *control,
                            ds4_session *tested, int vocab,
                            const ds4_tokens *prefix, uint32_t n,
                            const float *tape, uint32_t batch_flags,
                            const char *label) {
    int rc = 0;
    const int eos = ds4_token_eos(engine);
    if (batch_flags != 0u)
        ds4_test_session_mtp_verify_policy(tested, batch_flags);
    float *ref = malloc((size_t)vocab * sizeof(float));
    float *got = malloc((size_t)vocab * sizeof(float));
    float *Rrows = malloc(5 * (size_t)HC_DIM * sizeof(float));
    float *sink = malloc((size_t)HC_DIM * sizeof(float));
    if (!ref || !got || !Rrows || !sink) {
        rc = fail("phase5 allocation", NULL);
        goto done;
    }
    char err[256] = {0};

    /* Capacity policy and multi-row stop/limit policy matrices. */
    {
        const uint32_t v5[5] = {10u, 11u, 12u, 13u, 14u};
        if (ds4_test_mtp_cycle_k_cap(4, 26, 64, -1) != 4u ||
            ds4_test_mtp_cycle_k_cap(4, 26, 64, 1) != 1u ||
            ds4_test_mtp_cycle_k_cap(4, 26, 64, 2) != 1u ||
            ds4_test_mtp_cycle_k_cap(4, 26, 64, 3) != 2u ||
            ds4_test_mtp_cycle_k_cap(4, 26, 64, 8) != 4u ||
            ds4_test_mtp_cycle_k_cap(4, 60, 64, -1) != 3u ||
            ds4_test_mtp_cycle_k_cap(4, 63, 64, -1) != 0u ||
            ds4_test_mtp_cycle_k_cap(1, 26, 64, -1) != 1u ||
            ds4_test_mtp_block_retain(5u, v5, 5u, -1, -1) != 5u ||
            ds4_test_mtp_block_retain(5u, v5, 5u, 12, -1) != 2u ||
            ds4_test_mtp_block_retain(5u, v5, 5u, -1, 3) != 3u ||
            ds4_test_mtp_block_retain(3u, v5, 5u, -1, -1) != 3u ||
            ds4_test_mtp_block_retain(5u, v5, 5u, 11, 4) != 1u) {
            rc = fail("phase5 capacity/policy matrix", NULL);
            goto done;
        }
    }

    for (uint32_t K = 2; !rc && K <= 4u; K++) {
        for (uint32_t A = 0; !rc && A <= K; A++) {
            if (phase3_reset(control, tested, prefix, n, tape,
                             "phase5 reset")) {
                rc = 1;
                break;
            }
            if (ds4_session_copy_logits(control, ref, vocab) != vocab) {
                rc = fail("phase5 b logits", NULL);
                break;
            }
            const uint32_t b = argmax_ref(ref, vocab);
            uint32_t v[5] = {b, 0, 0, 0, 0};
            uint64_t hc[3] = {0, 0, 0}, ht[3];
            uint32_t pc = n, pt = 0;
            if (phase3_probe(control, b, ref, vocab, hc, &pc,
                             "phase5 ref b")) {
                rc = 1;
                break;
            }
            uint32_t last = argmax_ref(ref, vocab);
            for (uint32_t i = 1; i <= K && !rc; i++) {
                if (i <= A) {
                    v[i] = last;
                    if (phase3_probe(control, v[i], ref, vocab, hc, &pc,
                                     "phase5 ref accept")) {
                        rc = 1;
                        break;
                    }
                    last = argmax_ref(ref, vocab);
                } else {
                    v[i] = (last + 1u) % (uint32_t)vocab;
                }
            }
            if (rc) break;
            uint32_t c = 0, toks[5] = {0, 0, 0, 0, 0}, pend = 0;
            int pv = 0;
            if (ds4_test_session_mtp_k_cycle(
                    tested, b, K, v + 1, eos, 8, NULL, NULL, &c, toks,
                    &pend, &pv, err, sizeof(err)) != 0) {
                rc = fail("phase5 k cycle", err);
                break;
            }
            const uint32_t expected_c = 1u + A;
            if (c != expected_c) {
                rc = fail("phase5 retained count", NULL);
                break;
            }
            for (uint32_t j = 0; j < c; j++) {
                if (toks[j] != v[j]) {
                    rc = fail("phase5 retained token", NULL);
                    break;
                }
            }
            if (rc) break;
            if (pc != n + c) {
                rc = fail("phase5 control position", NULL);
                break;
            }
            if (!pv || pend != last) {
                rc = fail("phase5 pending token", NULL);
                break;
            }
            if (ds4_session_pos(tested) != (int)(n + c)) {
                rc = fail("phase5 checkpoint position", NULL);
                break;
            }
            if (phase3_hash(tested, ht, &pt, "phase5 tested hash")) {
                rc = 1;
                break;
            }
            if (!phase3_same_state(hc, ht, pc, pt, n + c)) {
                rc = fail("phase5 frontier mismatch", NULL);
                break;
            }
            /* Read all M true residual rows before the next cycle can
             * overwrite the transaction banks. */
            for (uint32_t r = 0; r <= K; r++) {
                if (ds4_test_session_mtp_read_tx_residual(
                        tested, r, Rrows + (size_t)r * HC_DIM,
                        HC_DIM) != 0) {
                    rc = fail("phase5 tx residual", NULL);
                    break;
                }
            }
            if (rc) break;
            uint32_t d1_gpu = 0;
            if (ds4_test_session_mtp_draft(tested, pend, 1, &d1_gpu,
                                           NULL, NULL, NULL, err,
                                           sizeof(err)) != 0) {
                rc = fail("phase5 oracle draft", err);
                break;
            }
            if (ds4_test_session_mtp_read_logits(tested, got, vocab) != 0) {
                rc = fail("phase5 oracle logits", NULL);
                break;
            }
            if (ds4_test_qwen_mtp_ref_open(
                    NULL, getenv("DS4_QWEN_MTP_FILE"), TEST_CTX) != 0) {
                rc = fail("phase5 oracle open", NULL);
                break;
            }
            for (uint32_t j = 0; !rc && j + 1u < n; j++) {
                if (ds4_test_qwen_mtp_ref_run(
                        tape + (size_t)j * HC_DIM, prefix->v[j + 1u], j,
                        ref, sink) != 0) {
                    rc = fail("phase5 oracle prime", NULL);
                }
            }
            if (!rc && ds4_test_qwen_mtp_ref_run(
                           tape + (size_t)(n - 1u) * HC_DIM, b, n - 1u,
                           ref, sink) != 0) {
                rc = fail("phase5 oracle draft row", NULL);
            }
            for (uint32_t r = 0; !rc && r + 1u < c; r++) {
                if (ds4_test_qwen_mtp_ref_run(
                        Rrows + (size_t)r * HC_DIM, v[r + 1u], n + r, ref,
                        sink) != 0) {
                    rc = fail("phase5 oracle repair", NULL);
                }
            }
            if (!rc && ds4_test_qwen_mtp_ref_run(
                           Rrows + (size_t)(c - 1u) * HC_DIM, pend,
                           n + c - 1u, ref, sink) != 0) {
                rc = fail("phase5 oracle final", NULL);
            }
            ds4_test_qwen_mtp_ref_close();
            if (!rc) {
                const uint32_t d1_cpu = argmax_ref(ref, vocab);
                const double d = predictor_logits_delta(tested, got, ref,
                                                        vocab);
                printf("qwen mtp session: %s K=%u A=%u c=%u "
                       "oracle=%u/%u max_abs=%.9g\n", label, K, A, c,
                       d1_gpu, d1_cpu, d);
                if ((predictor_token_in_map(tested, d1_cpu) &&
                     d1_gpu != d1_cpu) || d > 0.02) {
                    rc = fail("phase5 repair diverges from oracle", NULL);
                }
            }
        }
    }

    if (!rc) printf("qwen mtp session: %s K sweep ok\n", label);

done:
    if (batch_flags != 0u)
        ds4_test_session_mtp_verify_policy(tested, UINT32_MAX);
    free(ref);
    free(got);
    free(Rrows);
    free(sink);
    return rc;
}

/* -------------------------------------------------------------------------
 * Phase 6b: per-primitive differential qualification and M=2..5 timing.
 *
 * The exact phase-6a per-row verify is the reference.  Each candidate run
 * switches exactly one batched primitive on (plus a band all-per-row control
 * that must be bit-identical to 6a) and compares all-row R, per-row logits,
 * argmax and every B_c bank hash.  The MoE route identity is compared through
 * the test-only selected-ID trace.  Finally M=2..5 verifies are timed for the
 * per-row and all-batched tiers and the full K sweep is repeated on the
 * qualified tier.
 * ------------------------------------------------------------------------- */
static double rms_delta(const float *a, const float *b, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; i++) {
        const double d = (double)a[i] - (double)b[i];
        s += d * d;
    }
    return n ? sqrt(s / (double)n) : 0.0;
}

static int phase6b_capture(ds4_session *s, const uint32_t *v, uint32_t m,
                           float *R, float *logits, uint32_t vocab,
                           uint32_t *argmax, uint64_t bank[5][3],
                           const char *stage) {
    if (ds4_test_session_mtp_tx_start(s) != 0)
        return fail(stage, "tx start");
    if (ds4_test_session_mtp_tx_verify(s, v, m) != 0)
        return fail(stage, "tx verify");
    for (uint32_t r = 0; r < m; r++) {
        if (ds4_test_session_mtp_read_verify_R(
                s, r, R + (size_t)r * HC_DIM, HC_DIM) != 0)
            return fail(stage, "R read");
        if (ds4_test_session_mtp_read_verify_logits(
                s, r, logits + (size_t)r * vocab, vocab) != 0)
            return fail(stage, "logits read");
        uint32_t idx = UINT32_MAX;
        float val = 0.0f;
        int valid = 0;
        if (ds4_test_session_mtp_read_verify_argmax(s, r, &idx, &val,
                                                    &valid) != 0)
            return fail(stage, "argmax read");
        argmax[r] = valid ? idx : UINT32_MAX;
    }
    for (uint32_t c = 1; c < m; c++) {
        if (ds4_test_session_mtp_tx_bank_hash(
                s, c, &bank[c][0], &bank[c][1], &bank[c][2]) != 0)
            return fail(stage, "bank hash");
    }
    return 0;
}

/* M=2 differential: compare one batched capture against the m2 reference
 * (all-row R, full logits, top1 and lowest-ID argmax) and print the
 * standard phase6b line.  Returns nonzero when anything differs. */
static int phase6b_m2_differential(const float *ref_R,
                                   const float *ref_logits,
                                   const uint32_t *ref_am,
                                   const float *bat_R,
                                   const float *bat_logits,
                                   const uint32_t *bat_am,
                                   uint32_t vocab, const char *name) {
    double r_max = 0.0, l_max = 0.0;
    uint32_t top = 0, am = 0;
    for (uint32_t r = 0; r < 2u; r++) {
        const double dr = max_abs_delta(ref_R + (size_t)r * HC_DIM,
                                        bat_R + (size_t)r * HC_DIM,
                                        HC_DIM);
        const double dl = max_abs_delta(ref_logits + (size_t)r * vocab,
                                        bat_logits + (size_t)r * vocab,
                                        vocab);
        if (dr > r_max) r_max = dr;
        if (dl > l_max) l_max = dl;
        if (argmax_ref(ref_logits + (size_t)r * vocab, vocab) !=
            argmax_ref(bat_logits + (size_t)r * vocab, vocab))
            top++;
        if (ref_am[r] != bat_am[r]) am++;
    }
    const int pass = r_max == 0.0 && l_max == 0.0 && top == 0 && am == 0;
    printf("qwen mtp session: phase6b m2 %s R_max=%.9g logits_max=%.9g "
           "top_mismatch=%u argmax_mismatch=%u pass=%d\n",
           name, r_max, l_max, top, am, pass);
    return pass ? 0 : 1;
}

static int run_phase6b_tests(ds4_engine *engine, ds4_session *control,
                             ds4_session *tested, int vocab,
                             const ds4_tokens *prefix, uint32_t n,
                             const float *tape, uint32_t *out_qualified) {
    enum { M6B = 5 };
    int rc = 0;
    uint32_t qualified = 0;
    const uint32_t M = M6B;
    float *ref_logits = malloc((size_t)M * vocab * sizeof(float));
    float *bat_logits = malloc((size_t)M * vocab * sizeof(float));
    float *ref_R = malloc((size_t)M * HC_DIM * sizeof(float));
    float *bat_R = malloc((size_t)M * HC_DIM * sizeof(float));
    float *chain = malloc((size_t)vocab * sizeof(float));
    uint32_t ref_am[M6B] = {0}, bat_am[M6B] = {0};
    uint64_t ref_bank[M6B][3] = {{0}};
    uint64_t bat_bank[M6B][3] = {{0}};
    if (!ref_logits || !bat_logits || !ref_R || !bat_R || !chain) {
        rc = fail("phase6b allocation", NULL);
        goto done;
    }

    /* Primitive-level HC differential (synthetic input, layer 0). */
    {
        const uint32_t hc_dim = HC_DIM;
        const uint32_t embd = 2560u;
        float *rows = malloc((size_t)M * hc_dim * sizeof(float));
        float *mb = malloc((size_t)M * embd * sizeof(float));
        float *ib = malloc((size_t)M * 4 * sizeof(float));
        float *mr = malloc((size_t)M * embd * sizeof(float));
        float *ir = malloc((size_t)M * 4 * sizeof(float));
        if (!rows || !mb || !ib || !mr || !ir) {
            rc = fail("phase6b hcprim allocation", NULL);
        } else {
            for (uint32_t t = 0; t < M; t++) {
                for (uint32_t i = 0; i < hc_dim; i++) {
                    rows[(size_t)t * hc_dim + i] =
                        sinf((float)(i % 97) * 0.1f + (float)t) * 0.5f +
                        (float)((i + t) % 13) * 0.01f;
                }
            }
            const char *names[3] = {"attn", "ffn", "output"};
            for (uint32_t which = 0; which < 3 && !rc; which++) {
                const int hrc = ds4_test_session_mtp_qualify_hc_mix(
                    tested, 0u, which, rows, M, mb, ib, mr, ir);
                if (hrc != 0) {
                    printf("qwen mtp session: phase6b hcprim=%s rc=%d\n",
                           names[which], hrc);
                    rc = fail("phase6b hc primitive hook", names[which]);
                    break;
                }
                double dmax = 0.0, dimax = 0.0;
                for (uint32_t t = 0; t < M; t++) {
                    const double d = max_abs_delta(
                        mb + (size_t)t * embd, mr + (size_t)t * embd, embd);
                    if (d > dmax) dmax = d;
                    if (which != 2u) {
                        const double di = max_abs_delta(
                            ib + (size_t)t * 4, ir + (size_t)t * 4, 4);
                        if (di > dimax) dimax = di;
                    }
                }
                printf("qwen mtp session: phase6b hcprim=%s mixed_max=%.9g "
                       "inject_max=%.9g\n", names[which], dmax, dimax);
            }
        }
        free(rows);
        free(mb);
        free(ib);
        free(mr);
        free(ir);
    }
    if (rc) goto done;

    /* Candidate block: the greedy target chain (a fully accepted block). */
    uint32_t v[M6B] = {0};
    if (!rc)
        rc = phase3_reset(control, tested, prefix, n, tape,
                          "phase6b candidate reset");
    if (!rc && ds4_session_copy_logits(control, chain, vocab) != vocab)
        rc = fail("phase6b candidate logits", NULL);
    if (!rc) v[0] = argmax_ref(chain, vocab);
    for (uint32_t i = 1; !rc && i < M; i++) {
        uint64_t h[3] = {0};
        uint32_t p = 0;
        rc = phase3_probe(control, v[i - 1], chain, vocab, h, &p,
                          "phase6b candidate probe");
        if (!rc) v[i] = argmax_ref(chain, vocab);
    }
    if (rc) goto done;
    printf("qwen mtp session: phase6b candidates=[%u,%u,%u,%u,%u]\n",
           v[0], v[1], v[2], v[3], v[4]);

    /* Exact phase-6a per-row reference. */
    if (!rc)
        rc = phase3_reset(control, tested, prefix, n, tape,
                          "phase6b ref reset");
    if (!rc)
        rc = phase6b_capture(tested, v, M, ref_R, ref_logits, vocab,
                             ref_am, ref_bank, "phase6b ref");
    if (!rc && ds4_test_session_mtp_tx_abort(tested) != 0)
        rc = fail("phase6b ref abort", NULL);
    if (rc) goto done;

    const struct {
        uint32_t flags;
        const char *name;
    } prims[] = {
        {0u, "band-allperrow"},
        {1u, "hc"},
        {2u, "moe"},
        {4u, "ple"},
        {8u, "conv"},
        {15u, "all"},
        {29u, "head-exact"}, /* hc+ple+conv+head: the batched-head tier */
        {45u, "share-exact"}, /* hc+ple+conv+share: routed M1 + shared */
    };
    for (size_t pi = 0; !rc && pi < sizeof(prims) / sizeof(prims[0]); pi++) {
        if (phase3_reset(control, tested, prefix, n, tape,
                         "phase6b prim reset")) {
            rc = 1;
            break;
        }
        if (ds4_test_session_mtp_verify_policy(tested,
                                               prims[pi].flags) != 0) {
            rc = fail("phase6b policy", NULL);
            break;
        }
        rc = phase6b_capture(tested, v, M, bat_R, bat_logits, vocab,
                             bat_am, bat_bank, prims[pi].name);
        ds4_test_session_mtp_verify_policy(tested, UINT32_MAX);
        if (!rc && ds4_test_session_mtp_tx_abort(tested) != 0)
            rc = fail("phase6b prim abort", NULL);
        if (rc) break;
        double r_max = 0.0, r_rms = 0.0, l_max = 0.0, l_rms = 0.0;
        uint32_t top_mismatch = 0, bank_mismatch = 0, am_mismatch = 0;
        for (uint32_t r = 0; r < M; r++) {
            const float *rr = ref_R + (size_t)r * HC_DIM;
            const float *br = bat_R + (size_t)r * HC_DIM;
            const float *rl = ref_logits + (size_t)r * vocab;
            const float *bl = bat_logits + (size_t)r * vocab;
            const double dr = max_abs_delta(rr, br, HC_DIM);
            const double dl = max_abs_delta(rl, bl, vocab);
            if (dr > r_max) r_max = dr;
            if (dl > l_max) l_max = dl;
            const double rms_r = rms_delta(rr, br, HC_DIM);
            const double rms_l = rms_delta(rl, bl, vocab);
            if (rms_r > r_rms) r_rms = rms_r;
            if (rms_l > l_rms) l_rms = rms_l;
            if (argmax_ref(rl, vocab) != argmax_ref(bl, vocab))
                top_mismatch++;
            if (ref_am[r] != bat_am[r]) am_mismatch++;
        }
        for (uint32_t c = 1; c < M; c++) {
            if (ref_bank[c][0] != bat_bank[c][0] ||
                ref_bank[c][1] != bat_bank[c][1] ||
                ref_bank[c][2] != bat_bank[c][2])
                bank_mismatch++;
        }
        const int pass = !top_mismatch && !am_mismatch && !bank_mismatch &&
                         r_max <= 2.0e-3 && l_max <= 2.0e-3;
        printf("qwen mtp session: phase6b prim=%s R_max=%.9g R_rms=%.9g "
               "logits_max=%.9g logits_rms=%.9g top_mismatch=%u "
               "argmax_mismatch=%u bank_mismatch=%u pass=%d\n",
               prims[pi].name, r_max, r_rms, l_max, l_rms, top_mismatch,
               am_mismatch, bank_mismatch, pass);
        if (prims[pi].flags == 0u && !pass) {
            rc = fail("phase6b band all-per-row must be exact", NULL);
        }
        if (pass && prims[pi].flags != 0u && prims[pi].flags != 15u)
            qualified |= prims[pi].flags;
    }
    if (rc) goto done;

    /* M=2 batched-head differential: the dedicated Q4_K TM=2 tile only
     * activates at n_tok == 2, so qualify the real verifier inputs at M=2
     * too.  The batched-head tier must reproduce the two M=1 head calls
     * bit-exactly (R, full logits, top1 and lowest-ID argmax). */
    if (!rc) {
        rc = phase3_reset(control, tested, prefix, n, tape,
                          "phase6b m2 ref reset");
        if (!rc)
            rc = phase6b_capture(tested, v, 2, ref_R, ref_logits, vocab,
                                 ref_am, ref_bank, "phase6b m2 ref");
        if (!rc && ds4_test_session_mtp_tx_abort(tested) != 0)
            rc = fail("phase6b m2 ref abort", NULL);
        if (!rc &&
            phase3_reset(control, tested, prefix, n, tape,
                         "phase6b m2 head reset")) {
            rc = 1;
        }
        if (!rc && ds4_test_session_mtp_verify_policy(tested, 29u) != 0)
            rc = fail("phase6b m2 head policy", NULL);
        if (!rc)
            rc = phase6b_capture(tested, v, 2, bat_R, bat_logits, vocab,
                                 bat_am, bat_bank, "phase6b m2 head");
        ds4_test_session_mtp_verify_policy(tested, UINT32_MAX);
        if (!rc && ds4_test_session_mtp_tx_abort(tested) != 0)
            rc = fail("phase6b m2 head abort", NULL);
        if (!rc &&
            phase6b_m2_differential(ref_R, ref_logits, ref_am, bat_R,
                                    bat_logits, bat_am, vocab,
                                    "head-exact"))
            rc = fail("phase6b m2 head-exact must be bit-exact", NULL);
    }

    /* M=2 HC differential: the dedicated Q8_0 TM=2 down/up tiles only
     * activate at n_tok == 2.  The head block above already captured the
     * M=2 default-policy reference (ref_* still holds it); run the
     * hc-only policy so a Q8_0 tile defect cannot hide behind the head
     * tile.  Requires the same bit-exactness contract. */
    if (!rc) {
        if (phase3_reset(control, tested, prefix, n, tape,
                         "phase6b m2 hc reset")) {
            rc = 1;
        }
        if (!rc && ds4_test_session_mtp_verify_policy(tested, 1u) != 0)
            rc = fail("phase6b m2 hc policy", NULL);
        if (!rc)
            rc = phase6b_capture(tested, v, 2, bat_R, bat_logits, vocab,
                                 bat_am, bat_bank, "phase6b m2 hc");
        ds4_test_session_mtp_verify_policy(tested, UINT32_MAX);
        if (!rc && ds4_test_session_mtp_tx_abort(tested) != 0)
            rc = fail("phase6b m2 hc abort", NULL);
        if (!rc &&
            phase6b_m2_differential(ref_R, ref_logits, ref_am, bat_R,
                                    bat_logits, bat_am, vocab, "hc"))
            rc = fail("phase6b m2 hc must be bit-exact", NULL);
    }

    /* M=2 P1.1 differential: routed stays per-row M=1 while the shared
     * expert runs once for the band with the M=1 activation contract.
     * Reuses the m2 reference captured above; policy hc+ple+conv+share. */
    if (!rc) {
        if (phase3_reset(control, tested, prefix, n, tape,
                         "phase6b m2 share reset")) {
            rc = 1;
        }
        if (!rc && ds4_test_session_mtp_verify_policy(tested, 45u) != 0)
            rc = fail("phase6b m2 share policy", NULL);
        if (!rc)
            rc = phase6b_capture(tested, v, 2, bat_R, bat_logits, vocab,
                                 bat_am, bat_bank, "phase6b m2 share");
        ds4_test_session_mtp_verify_policy(tested, UINT32_MAX);
        if (!rc && ds4_test_session_mtp_tx_abort(tested) != 0)
            rc = fail("phase6b m2 share abort", NULL);
        if (!rc &&
            phase6b_m2_differential(ref_R, ref_logits, ref_am, bat_R,
                                    bat_logits, bat_am, vocab, "share"))
            rc = fail("phase6b m2 share must be bit-exact", NULL);
    }

    /* M=2 GDN frontend differential: the dedicated Q5_K TM=2 tile only
     * activates at n_tok == 2; isolate the conv policy so a GDN projection
     * defect cannot hide behind the hc/share primitives. */
    if (!rc) {
        if (phase3_reset(control, tested, prefix, n, tape,
                         "phase6b m2 conv reset")) {
            rc = 1;
        }
        if (!rc && ds4_test_session_mtp_verify_policy(tested, 8u) != 0)
            rc = fail("phase6b m2 conv policy", NULL);
        if (!rc)
            rc = phase6b_capture(tested, v, 2, bat_R, bat_logits, vocab,
                                 bat_am, bat_bank, "phase6b m2 conv");
        ds4_test_session_mtp_verify_policy(tested, UINT32_MAX);
        if (!rc && ds4_test_session_mtp_tx_abort(tested) != 0)
            rc = fail("phase6b m2 conv abort", NULL);
        if (!rc &&
            phase6b_m2_differential(ref_R, ref_logits, ref_am, bat_R,
                                    bat_logits, bat_am, vocab, "conv"))
            rc = fail("phase6b m2 conv must be bit-exact", NULL);
    }

    if (rc) goto done;
    printf("qwen mtp session: phase6b qualified=0x%x\n", qualified);

    /* MoE route identity: band all-per-row vs MoE-batched. */
    {
        uint64_t h1 = 0, h2 = 0, r1 = 0, r2 = 0;
        if (phase3_reset(control, tested, prefix, n, tape,
                         "phase6b route reset")) {
            rc = 1;
            goto done;
        }
        ds4_test_session_mtp_verify_policy(tested, 0u);
        ds4_test_session_mtp_route_trace(tested, 1);
        rc = phase6b_capture(tested, v, M, bat_R, bat_logits, vocab,
                             bat_am, bat_bank, "phase6b route row");
        ds4_test_session_mtp_route_trace_read(tested, &h1, &r1);
        if (!rc && ds4_test_session_mtp_tx_abort(tested) != 0)
            rc = fail("phase6b route abort1", NULL);
        if (!rc) {
            if (phase3_reset(control, tested, prefix, n, tape,
                             "phase6b route reset2")) {
                rc = 1;
                goto done;
            }
            ds4_test_session_mtp_verify_policy(tested, 2u);
            ds4_test_session_mtp_route_trace(tested, 1);
            rc = phase6b_capture(tested, v, M, bat_R, bat_logits, vocab,
                                 bat_am, bat_bank, "phase6b route batch");
            ds4_test_session_mtp_route_trace_read(tested, &h2, &r2);
            ds4_test_session_mtp_verify_policy(tested, UINT32_MAX);
            ds4_test_session_mtp_route_trace(tested, 0);
            if (!rc && ds4_test_session_mtp_tx_abort(tested) != 0)
                rc = fail("phase6b route abort2", NULL);
        }
        printf("qwen mtp session: phase6b routes rows=%llu/%llu "
               "hash=%016llx/%016llx%s\n",
               (unsigned long long)r1, (unsigned long long)r2,
               (unsigned long long)h1, (unsigned long long)h2,
               h1 == h2 ? " match" : " differ");
        if (!rc && r1 != r2)
            rc = fail("phase6b MoE route row count", NULL);
    }
    if (rc) goto done;

    /* M=2..5 verify cost: exact per-row vs all-batched band tier. */
    for (uint32_t m = 2; !rc && m <= 5; m++) {
        double ms_row = 0.0, ms_band = 0.0;
        uint64_t snap_row = 0, snap_band = 0;
        uint32_t rows = 0;
        if (phase3_reset(control, tested, prefix, n, tape,
                         "phase6b timing reset row")) {
            rc = 1;
            break;
        }
        rc = phase6b_capture(tested, v, m, ref_R, ref_logits, vocab,
                             ref_am, ref_bank, "phase6b timing row");
        ds4_test_session_mtp_verify_stats(tested, &ms_row, &snap_row, &rows);
        if (!rc && ds4_test_session_mtp_tx_abort(tested) != 0)
            rc = fail("phase6b timing abort row", NULL);
        if (rc) break;
        if (phase3_reset(control, tested, prefix, n, tape,
                         "phase6b timing reset band")) {
            rc = 1;
            break;
        }
        ds4_test_session_mtp_verify_policy(tested, qualified);
        rc = phase6b_capture(tested, v, m, bat_R, bat_logits, vocab,
                             bat_am, bat_bank, "phase6b timing band");
        ds4_test_session_mtp_verify_stats(tested, &ms_band, &snap_band,
                                          &rows);
        /* R1: per-M bit-exactness differential of the qualified band tier
         * against the all-per-row capture above.  The TM=2 pair + M=1 tail
         * composition must not change any row, logit, argmax or bank. */
        if (!rc) {
            double dr_max = 0.0, dl_max = 0.0;
            uint32_t top_mismatch = 0, am_mismatch = 0, bank_mismatch = 0;
            for (uint32_t r = 0; r < m; r++) {
                const double dr = max_abs_delta(
                    ref_R + (size_t)r * HC_DIM,
                    bat_R + (size_t)r * HC_DIM, HC_DIM);
                const double dl = max_abs_delta(
                    ref_logits + (size_t)r * vocab,
                    bat_logits + (size_t)r * vocab, vocab);
                if (dr > dr_max) dr_max = dr;
                if (dl > dl_max) dl_max = dl;
                if (argmax_ref(ref_logits + (size_t)r * vocab, vocab) !=
                    argmax_ref(bat_logits + (size_t)r * vocab, vocab))
                    top_mismatch++;
                if (ref_am[r] != bat_am[r]) am_mismatch++;
            }
            for (uint32_t c = 1; c < m; c++) {
                if (ref_bank[c][0] != bat_bank[c][0] ||
                    ref_bank[c][1] != bat_bank[c][1] ||
                    ref_bank[c][2] != bat_bank[c][2])
                    bank_mismatch++;
            }
            const int pass = dr_max == 0.0 && dl_max == 0.0 &&
                             top_mismatch == 0 && am_mismatch == 0 &&
                             bank_mismatch == 0;
            printf("qwen mtp session: phase6b M=%u differential "
                   "R_max=%.9g logits_max=%.9g top_mismatch=%u "
                   "argmax_mismatch=%u bank_mismatch=%u pass=%d\n",
                   m, dr_max, dl_max, top_mismatch, am_mismatch,
                   bank_mismatch, pass);
            if (!pass)
                rc = fail("phase6b M differential must be bit-exact", NULL);
        }
        ds4_test_session_mtp_verify_policy(tested, UINT32_MAX);
        if (!rc && ds4_test_session_mtp_tx_abort(tested) != 0)
            rc = fail("phase6b timing abort band", NULL);
        if (rc) break;
        /* Serial oracle: M full one-token target evals (tx_row). */
        if (phase3_reset(control, tested, prefix, n, tape,
                         "phase6b timing reset serial")) {
            rc = 1;
            break;
        }
        struct timespec ts0 = {0}, ts1 = {0};
        clock_gettime(CLOCK_MONOTONIC, &ts0);
        if (ds4_test_session_mtp_tx_start(tested) != 0) {
            rc = fail("phase6b timing serial start", NULL);
            break;
        }
        for (uint32_t r = 0; r < m && !rc; r++) {
            if (ds4_test_session_mtp_tx_row(tested, v[r]) != 0)
                rc = fail("phase6b timing serial row", NULL);
        }
        clock_gettime(CLOCK_MONOTONIC, &ts1);
        const double ms_serial =
            ((double)(ts1.tv_sec - ts0.tv_sec) * 1.0e3) +
            ((double)(ts1.tv_nsec - ts0.tv_nsec) / 1.0e6);
        if (!rc && ds4_test_session_mtp_tx_abort(tested) != 0)
            rc = fail("phase6b timing serial abort", NULL);
        if (rc) break;
        printf("qwen mtp session: phase6b M=%u verify row_ms=%.3f "
               "band_ms=%.3f serial_ms=%.3f ratio=%.2fx snapshot_row=%llu "
               "snapshot_band=%llu rows=%u\n",
               m, ms_row, ms_band, ms_serial,
               ms_band > 0.0 ? ms_row / ms_band : 0.0,
               (unsigned long long)snap_row,
               (unsigned long long)snap_band, rows);
    }

    if (!rc) {
        printf("qwen mtp session: phase6b qualification ok\n");
    }

done:
    ds4_test_session_mtp_verify_policy(tested, UINT32_MAX);
    ds4_test_session_mtp_route_trace(tested, 0);
    if (out_qualified) *out_qualified = qualified;
    free(ref_logits);
    free(bat_logits);
    free(ref_R);
    free(bat_R);
    free(chain);
    return rc;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s MODEL.gguf (env DS4_QWEN_MTP_FILE)\n",
                argv[0]);
        return 2;
    }
    const char *mtp = getenv("DS4_QWEN_MTP_FILE");
    if (!mtp || !mtp[0]) {
        fprintf(stderr, "qwen mtp session: set DS4_QWEN_MTP_FILE\n");
        return 2;
    }

    ds4_engine_options opt = {0};
    opt.model_path = argv[1];
    opt.mtp_path = mtp;
    opt.qwen_mtp_internal = true;
    /* Phase 5 needs the full M=5 bank set so K=2/3/4 transactions can be
     * exercised through the same session.  The engine/CLI public path stays
     * fail-closed regardless of this test-only option. */
    opt.qwen_mtp_k = 4;
    opt.backend = DS4_BACKEND_VULKAN;
    opt.context_size = TEST_CTX;
    opt.n_threads = 1;
    opt.prefill_chunk = TEST_CHUNK;
    opt.warm_weights = false;
    opt.quality = false;

    ds4_engine *engine = NULL;
    if (ds4_engine_open(&engine, &opt) != 0 || !engine) {
        return fail("engine open", NULL);
    }
    /* Worker ownership: the leader-only guard must not open or bind the
     * support model, so a worker allocates no predictor. */
    {
        int loaded = 0, ready = 0;
        if (ds4_test_qwen_mtp_worker_guard(mtp, &loaded, &ready) != 0 ||
            loaded || ready) {
            ds4_engine_close(engine);
            return fail("worker predictor ownership guard", NULL);
        }
    }
    const int vocab = ds4_engine_vocab_size(engine);
    if (vocab <= 0) {
        ds4_engine_close(engine);
        return fail("invalid vocabulary size", NULL);
    }

    ds4_tokens prefix = {0};
    ds4_tokens extended = {0};
    ds4_tokenize_text(
        engine,
        "Hello world, this is a short multi-token Qwen attention validation "
        "prompt used for MTP teacher forcing across several prefill chunks.",
        &prefix);
    ds4_tokenize_text(
        engine,
        "Hello world, this is a short multi-token Qwen attention validation "
        "prompt used for MTP teacher forcing across several prefill chunks. "
        "Continue.",
        &extended);
    if (prefix.len < 8 || extended.len <= prefix.len ||
        prefix.len >= TEST_CTX || extended.len >= TEST_CTX) {
        ds4_tokens_free(&prefix);
        ds4_tokens_free(&extended);
        ds4_engine_close(engine);
        return fail("unexpected prompt token lengths", NULL);
    }
    const uint32_t n = (uint32_t)prefix.len;
    printf("qwen mtp session: prompt=%d extended=%d prefill_chunk=%d\n",
           prefix.len, extended.len, TEST_CHUNK);

    ds4_session *control = NULL;
    ds4_session *tested = NULL;
    if (ds4_session_create(&control, engine, TEST_CTX) != 0 ||
        ds4_session_create(&tested, engine, TEST_CTX) != 0) {
        ds4_session_free(control);
        ds4_session_free(tested);
        ds4_tokens_free(&prefix);
        ds4_tokens_free(&extended);
        ds4_engine_close(engine);
        return fail("session create", NULL);
    }
    /* Control runs the target without a predictor. */
    if (ds4_test_session_mtp_detach(control) != 0) {
        return fail("control detach", NULL);
    }

    float *control_logits = malloc((size_t)vocab * sizeof(float));
    float *tested_logits = malloc((size_t)vocab * sizeof(float));
    float *ext_control = malloc((size_t)vocab * sizeof(float));
    float *ext_tested = malloc((size_t)vocab * sizeof(float));
    float *oracle_logits = malloc((size_t)vocab * sizeof(float));
    float *picked_logits = malloc((size_t)vocab * sizeof(float));
    float *tape = malloc((size_t)TEST_CTX * HC_DIM * sizeof(float));
    float *carry = malloc((size_t)HC_DIM * sizeof(float));
    if (!control_logits || !tested_logits || !ext_control || !ext_tested ||
        !oracle_logits || !picked_logits || !tape || !carry) {
        return fail("allocation", NULL);
    }

    int rc = 0;
    uint32_t primed = 0, carry_pos = 0, tape_len = 0;
    int carry_valid = 0, failed = 0, needs_repair = 0;
    double prime_ms = 0.0;
    uint64_t prime_steps = 0;

    /* Predictor starts empty and the tape is armed before any target work. */
    if (ds4_test_session_mtp_state(tested, &primed, &carry_pos, &carry_valid,
                                   &tape_len, &failed, &needs_repair,
                                   &prime_ms, &prime_steps) != 0 ||
        primed != 0 || carry_valid) {
        rc = fail("fresh predictor state", NULL);
    }
    if (!rc && ds4_test_session_mtp_enable_tape(tested, TEST_CTX) != 0) {
        rc = fail("tape arm", NULL);
    }

    /* 2026-09-17 state-handoff diagnostic (runs before the long phases so a
     * phase failure cannot hide it; DIFF_ONLY exits right after). */
    if (!rc && getenv("DS4_QWEN_STATE_DIFF") != NULL) {
        const int diff_rc = mtp_state_diff(engine, &prefix, vocab);
        if (getenv("DS4_QWEN_STATE_DIFF_ONLY") != NULL) {
            free(control_logits);
            free(tested_logits);
            free(ext_control);
            free(ext_tested);
            free(oracle_logits);
            free(picked_logits);
            free(tape);
            free(carry);
            ds4_session_free(control);
            ds4_session_free(tested);
            ds4_tokens_free(&prefix);
            ds4_tokens_free(&extended);
            ds4_engine_close(engine);
            return diff_rc;
        }
        if (diff_rc != 0) rc = diff_rc;
    }

    /* 1. Target-only invariance: both sessions run the same prompt, only the
     * predictor session primes a predictor during prefill. */
    if (!rc) rc = sync_or_fail(control, &prefix, "control sync");
    if (!rc) {
        rc = copy_logits_or_fail(control, vocab, control_logits,
                                 "control logits");
    }
    if (!rc) rc = sync_or_fail(tested, &prefix, "predictor sync");
    if (!rc) {
        rc = copy_logits_or_fail(tested, vocab, tested_logits,
                                 "predictor logits");
    }
    if (!rc) {
        const double d = max_abs_delta(tested_logits, control_logits, vocab);
        printf("qwen mtp session: target-only invariance max_abs=%.9g\n", d);
        if (d > 2.0e-4) rc = fail("target behavior changed", NULL);
    }

    /* 2. Priming frontier: committed through n-1, carry at n-1, tape intact. */
    if (!rc &&
        ds4_test_session_mtp_state(tested, &primed, &carry_pos, &carry_valid,
                                   &tape_len, &failed, &needs_repair,
                                   &prime_ms, &prime_steps) != 0) {
        rc = fail("predictor state read", NULL);
    }
    if (!rc) {
        printf("qwen mtp session: primed=%u carry=%u,%d tape=%u failed=%d "
               "repair=%d prime_ms=%.2f steps=%llu\n",
               primed, carry_pos, carry_valid, tape_len, failed, needs_repair,
               prime_ms, (unsigned long long)prime_steps);
        if (primed != n - 1u || carry_pos != n - 1u || !carry_valid ||
            tape_len != n || failed || needs_repair) {
            rc = fail("priming frontier/alignment", NULL);
        }
    }
    if (!rc && ds4_test_session_mtp_read_tape(tested, tape, TEST_CTX,
                                              &tape_len) != 0) {
        rc = fail("tape read", NULL);
    }
    if (!rc && (tape_len != n ||
                ds4_test_session_mtp_read_carry(tested, carry) != 0)) {
        rc = fail("carry read", NULL);
    }

    /* 3. Real-target first draft step. */
    const uint32_t b = argmax_ref(tested_logits, vocab);
    uint32_t d1_real = 0;
    if (!rc) {
        uint64_t gates_before = 0, gates_after = 0;
        double draft_ms = 0.0;
        char err[256] = {0};
        if (ds4_test_session_mtp_draft(tested, b, 1, &d1_real, &gates_before,
                                       &gates_after, &draft_ms, err,
                                       sizeof(err)) != 0) {
            rc = fail("real draft", err);
        } else if (gates_before != gates_after) {
            rc = fail("draft emitted EP gates", NULL);
        } else {
            printf("qwen mtp session: real d1=%u (b=%u) draft_ms=%.2f "
                   "gates=%llu\n", d1_real, b, draft_ms,
                   (unsigned long long)gates_after);
        }
    }
    if (!rc &&
        ds4_test_session_mtp_state(tested, &primed, &carry_pos, &carry_valid,
                                   &tape_len, &failed, &needs_repair,
                                   &prime_ms, &prime_steps) != 0) {
        rc = fail("post-draft state", NULL);
    }
    if (!rc) {
        if (primed != n || carry_valid || !needs_repair || failed) {
            rc = fail("post-draft frontier", NULL);
        }
        if (ds4_test_session_mtp_read_logits(tested, picked_logits, vocab) !=
            0) {
            rc = fail("post-draft logits", NULL);
        }
    }

    /* Audit-2026-09-17 step A.2 diagnostic: on identical primed state, where
     * does the real predictor draft sit relative to the target's own
     * next-token distribution after consuming b?  Ranks use strict
     * greater-than (lowest id wins ties), matching the greedy contract. */
    if (!rc && getenv("DS4_QWEN_MTP_SEMANTICS") != NULL) {
        ds4_session *sem = NULL;
        char sem_err[256] = {0};
        if (ds4_session_create(&sem, engine, TEST_CTX) != 0) {
            rc = fail("semantics: session create", NULL);
        } else if (ds4_test_session_mtp_detach(sem) != 0) {
            rc = fail("semantics: detach", NULL);
        } else if (ds4_session_sync(sem, &prefix, sem_err,
                                    sizeof(sem_err)) != 0) {
            rc = fail("semantics: sync", sem_err);
        } else if (ds4_session_eval(sem, (int)b, sem_err,
                                    sizeof(sem_err)) != 0) {
            rc = fail("semantics: eval b", sem_err);
        } else if (copy_logits_or_fail(sem, vocab, ext_control,
                                       "semantics target-after-b") != 0) {
            rc = 1;
        } else {
            const uint32_t p0 = argmax_ref(ext_control, vocab);
            const uint32_t pred_top1 = argmax_ref(picked_logits, vocab);
            uint32_t d1_rank = 1, p0_rank = 1;
            for (int i = 0; i < vocab; i++) {
                if ((uint32_t)i != d1_real &&
                    ext_control[i] > ext_control[(int)d1_real]) {
                    d1_rank++;
                }
                if ((uint32_t)i != p0 &&
                    picked_logits[i] > picked_logits[(int)p0]) {
                    p0_rank++;
                }
            }
            float tgt_m2 = -INFINITY, prd_m2 = -INFINITY;
            for (int i = 0; i < vocab; i++) {
                if ((uint32_t)i != p0 && ext_control[i] > tgt_m2) {
                    tgt_m2 = ext_control[i];
                }
                if ((uint32_t)i != pred_top1 && picked_logits[i] > prd_m2) {
                    prd_m2 = picked_logits[i];
                }
            }
            printf("qwen mtp semantics: n=%u b=%u d1=%u P0=%u d1_eq_P0=%d "
                   "d1_rank_in_target=%u P0_rank_in_pred=%u "
                   "pred_top1=%u pred_margin=%.6g pred_at_P0=%.6g "
                   "pred_at_d1=%.6g tgt_margin=%.6g\n",
                   n, b, d1_real, p0, (int)(d1_real == p0), d1_rank,
                   p0_rank, pred_top1,
                   (double)(picked_logits[pred_top1] - prd_m2),
                   (double)picked_logits[p0], (double)picked_logits[d1_real],
                   (double)(ext_control[p0] - tgt_m2));
            uint32_t top_ids[5] = {0, 0, 0, 0, 0};
            for (int t = 0; t < 5; t++) {
                uint32_t best = UINT32_MAX;
                float bestv = -INFINITY;
                for (int i = 0; i < vocab; i++) {
                    bool used = false;
                    for (int q = 0; q < t; q++) {
                        if (top_ids[q] == (uint32_t)i) {
                            used = true;
                            break;
                        }
                    }
                    if (!used && picked_logits[i] > bestv) {
                        bestv = picked_logits[i];
                        best = (uint32_t)i;
                    }
                }
                top_ids[t] = best;
            }
            printf("qwen mtp semantics: pred_top5= %u:%.5g %u:%.5g %u:%.5g "
                   "%u:%.5g %u:%.5g\n",
                   top_ids[0], (double)picked_logits[top_ids[0]],
                   top_ids[1], (double)picked_logits[top_ids[1]],
                   top_ids[2], (double)picked_logits[top_ids[2]],
                   top_ids[3], (double)picked_logits[top_ids[3]],
                   top_ids[4], (double)picked_logits[top_ids[4]]);
        }
        ds4_session_free(sem);
    }

    /* 4. A draft must not mutate target state: continue the target on both
     * sessions (the predictor is left attached, in needs_repair) and compare.
     * The priming call must no-op instead of breaking the target. */
    if (!rc) rc = sync_or_fail(control, &extended, "control continuation");
    if (!rc) {
        rc = copy_logits_or_fail(control, vocab, ext_control,
                                 "control continuation logits");
    }
    if (!rc) rc = sync_or_fail(tested, &extended, "predictor continuation");
    if (!rc) {
        rc = copy_logits_or_fail(tested, vocab, ext_tested,
                                 "predictor continuation logits");
    }
    if (!rc) {
        const double d = max_abs_delta(ext_tested, ext_control, vocab);
        printf("qwen mtp session: post-draft continuation max_abs=%.9g\n", d);
        if (d > 2.0e-4) rc = fail("draft mutated target state", NULL);
    }

    /* 5. Re-prime from the captured tape and compare against the real-target
     * first draft step: the persisted predictor state must be reproducible. */
    uint32_t d1_tape = 0;
    if (!rc && ds4_test_session_mtp_reset(tested) != 0) {
        rc = fail("predictor reset", NULL);
    }
    if (!rc) {
        char err[256] = {0};
        if (ds4_test_session_mtp_prime_host(tested, tape, n, prefix.v, err,
                                            sizeof(err)) != 0) {
            rc = fail("tape priming", err);
        }
    }
    if (!rc && ds4_test_session_mtp_state(tested, &primed, &carry_pos,
                                          &carry_valid, &tape_len, &failed,
                                          &needs_repair, &prime_ms,
                                          &prime_steps) != 0) {
        rc = fail("tape-primed state", NULL);
    }
    if (!rc &&
        (primed != n - 1u || carry_pos != n - 1u || !carry_valid ||
         needs_repair || failed)) {
        rc = fail("tape priming frontier", NULL);
    }
    if (!rc) {
        uint64_t gb = 0, ga = 0;
        double dms = 0.0;
        char err[256] = {0};
        if (ds4_test_session_mtp_draft(tested, b, 1, &d1_tape, &gb, &ga, &dms,
                                       err, sizeof(err)) != 0) {
            rc = fail("tape draft", err);
        }
    }
    if (!rc && ds4_test_session_mtp_state(tested, &primed, &carry_pos,
                                          &carry_valid, &tape_len, &failed,
                                          &needs_repair, &prime_ms,
                                          &prime_steps) != 0) {
        rc = fail("post-tape-draft state", NULL);
    }
    if (!rc && (primed != n || carry_valid || !needs_repair)) {
        rc = fail("post-tape-draft frontier", NULL);
    }
    float *tape_logits = malloc((size_t)vocab * sizeof(float));
    if (!rc && (!tape_logits ||
                ds4_test_session_mtp_read_logits(tested, tape_logits, vocab) !=
                    0)) {
        rc = fail("tape logits", NULL);
    }
    if (!rc) {
        const double d = max_abs_delta(picked_logits, tape_logits, vocab);
        printf("qwen mtp session: real-primed vs tape-primed d1=%u/%u "
               "logits_max_abs=%.9g\n", d1_real, d1_tape, d);
        if (d1_real != d1_tape || d > 1.0e-3) {
            rc = fail("primed state not reproducible", NULL);
        }
    }

    /* 6. CPU oracle primed from the same tape: first step + recursive K=4. */
    if (!rc && ds4_test_qwen_mtp_ref_open(NULL, mtp, TEST_CTX) != 0) {
        rc = fail("CPU oracle open", NULL);
    }
    if (!rc) {
        float *sink = malloc((size_t)HC_DIM * sizeof(float));
        for (uint32_t j = 0; !rc && j + 1u < n; j++) {
            if (ds4_test_qwen_mtp_ref_run(tape + (size_t)j * HC_DIM,
                                          prefix.v[j + 1], j, oracle_logits,
                                          sink) != 0) {
                rc = fail("CPU oracle priming", NULL);
            }
        }
        if (!rc && ds4_test_qwen_mtp_ref_run(carry, b, n - 1u, oracle_logits,
                                             sink) != 0) {
            rc = fail("CPU oracle d1", NULL);
        }
        free(sink);
    }
    if (!rc) {
        const uint32_t *head_map = NULL;
        uint32_t head_n = 0;
        (void)ds4_test_session_mtp_head_map(tested, &head_map, &head_n);
        double d = 0.0;
        uint32_t top_tape;
        bool top_in_map = true;
        if (head_map && head_n != 0) {
            /* Compact predictor head: compare only the rows the GPU
             * computed, mapping compact indices back to token ids. */
            for (uint32_t i = 0; i < head_n; i++) {
                const double dd = fabs((double)tape_logits[i] -
                                       (double)oracle_logits[head_map[i]]);
                if (dd > d) d = dd;
            }
            top_tape = head_map[argmax_ref(tape_logits, head_n)];
        } else {
            d = max_abs_delta(tape_logits, oracle_logits, vocab);
            top_tape = argmax_ref(tape_logits, vocab);
        }
        const uint32_t top_oracle = argmax_ref(oracle_logits, vocab);
        if (head_map && head_n != 0) {
            top_in_map = false;
            for (uint32_t i = 0; i < head_n; i++)
                if (head_map[i] == top_oracle) { top_in_map = true; break; }
        }
        printf("qwen mtp session: GPU vs CPU oracle d1 max_abs=%.9g "
               "top1=%u/%u\n", d, top_tape, top_oracle);
        if ((top_in_map && top_tape != top_oracle) || d > 0.01) {
            rc = fail("real-state draft diverges from oracle", NULL);
        }
    }

    /* Recursive K=4 from the tape-primed predictor and the same oracle. */
    uint32_t chain_gpu[4] = {0}, chain_cpu[4] = {0};
    if (!rc && ds4_test_session_mtp_reset(tested) != 0) {
        rc = fail("chain reset", NULL);
    }
    if (!rc) {
        char err[256] = {0};
        if (ds4_test_session_mtp_prime_host(tested, tape, n, prefix.v, err,
                                            sizeof(err)) != 0) {
            rc = fail("chain priming", err);
        }
    }
    if (!rc) {
        uint64_t gb = 0, ga = 0;
        double dms = 0.0;
        char err[256] = {0};
        if (ds4_test_session_mtp_draft(tested, b, 4, chain_gpu, &gb, &ga, &dms,
                                       err, sizeof(err)) != 0) {
            rc = fail("chain draft", err);
        } else if (gb != ga) {
            rc = fail("chain emitted EP gates", NULL);
        }
    }
    if (!rc) {
        ds4_test_qwen_mtp_ref_close();
        if (ds4_test_qwen_mtp_ref_open(NULL, mtp, TEST_CTX) != 0) {
            rc = fail("chain CPU oracle open", NULL);
        } else {
            float *sink = malloc((size_t)HC_DIM * sizeof(float));
            for (uint32_t j = 0; !rc && j + 1u < n; j++) {
                if (ds4_test_qwen_mtp_ref_run(tape + (size_t)j * HC_DIM,
                                              prefix.v[j + 1], j,
                                              oracle_logits, sink) != 0) {
                    rc = fail("chain CPU priming", NULL);
                }
            }
            free(sink);
        }
    }
    if (!rc) {
        float *streams = malloc((size_t)HC_DIM * sizeof(float));
        float *R_in = malloc((size_t)HC_DIM * sizeof(float));
        if (!streams || !R_in) {
            rc = fail("chain oracle buffers", NULL);
        }
        if (!rc) memcpy(R_in, carry, (size_t)HC_DIM * sizeof(float));
        uint32_t token = b;
        for (uint32_t i = 0; !rc && i < 4u; i++) {
            if (ds4_test_qwen_mtp_ref_run(R_in, token, n - 1u + i,
                                          oracle_logits, streams) != 0) {
                rc = fail("chain CPU step", NULL);
            } else {
                chain_cpu[i] = argmax_ref(oracle_logits, vocab);
                token = chain_cpu[i];
                memcpy(R_in, streams, (size_t)HC_DIM * sizeof(float));
            }
        }
        free(streams);
        free(R_in);
    }
    if (!rc && ds4_test_session_mtp_read_logits(tested, tape_logits, vocab) !=
                   0) {
        rc = fail("chain GPU logits", NULL);
    }
    if (!rc) {
        const uint32_t *head_map = NULL;
        uint32_t head_n = 0;
        (void)ds4_test_session_mtp_head_map(tested, &head_map, &head_n);
        double d = 0.0;
        bool chain_match = true;
        if (head_map && head_n != 0) {
            /* Compact predictor head: compare the computed rows and accept a
             * differing proposal only when the oracle id is outside the
             * shortlist (the target verifies every proposal). */
            for (uint32_t i = 0; i < head_n; i++) {
                const double dd = fabs((double)tape_logits[i] -
                                       (double)oracle_logits[head_map[i]]);
                if (dd > d) d = dd;
            }
            for (uint32_t i = 0; i < 4u; i++) {
                bool in_map = false;
                for (uint32_t j = 0; j < head_n; j++)
                    if (head_map[j] == chain_cpu[i]) { in_map = true; break; }
                if (in_map && chain_gpu[i] != chain_cpu[i])
                    chain_match = false;
            }
        } else {
            d = max_abs_delta(tape_logits, oracle_logits, vocab);
            chain_match = memcmp(chain_gpu, chain_cpu,
                                 sizeof(chain_gpu)) == 0;
        }
        printf("qwen mtp session: chain GPU=[%u,%u,%u,%u] "
               "CPU=[%u,%u,%u,%u] last_logits_max_abs=%.9g\n",
               chain_gpu[0], chain_gpu[1], chain_gpu[2], chain_gpu[3],
               chain_cpu[0], chain_cpu[1], chain_cpu[2], chain_cpu[3], d);
        if (!chain_match || d > 0.02) {
            rc = fail("recursive chain diverges from oracle", NULL);
        }
    }

    /* 7. Phase 3: transaction banks + K=1 serial oracle. */
    if (!rc) {
        rc = run_phase3_tests(engine, control, tested, vocab, &prefix, n,
                              tape);
    }

    /* 8. Phase 4: repeated cycles, guard callbacks, lifecycle and payload. */
    if (!rc) {
        rc = run_phase4_tests(engine, control, tested, vocab, &prefix, n,
                              tape);
    }

    /* 9. Phase 5: K=2/3/4 recursive serial oracle. */
    if (!rc) {
        rc = run_phase5_tests(engine, control, tested, vocab, &prefix, n,
                              tape, 0u, "phase5");
    }

    /* 10. Phase 6b: per-primitive differential + qualified tier sweep. */
    uint32_t mtp_batch_flags = 0;
    if (!rc) {
        rc = run_phase6b_tests(engine, control, tested, vocab, &prefix, n,
                               tape, &mtp_batch_flags);
    }
    if (!rc && mtp_batch_flags != 0u) {
        rc = run_phase5_tests(engine, control, tested, vocab, &prefix, n,
                              tape, mtp_batch_flags, "phase6b-all");
    } else if (!rc) {
        printf("qwen mtp session: phase6b no qualified primitive; "
               "sweep stays on the exact per-row tier\n");
    }

    if (!rc && getenv("DS4_QWEN_MTP_SEMANTICS") != NULL) {
        rc = mtp_semantics_trajectory(engine, &prefix, vocab);
    }

    if (!rc) {
        printf("qwen mtp session: ok (prime_ms=%.2f steps=%llu)\n", prime_ms,
               (unsigned long long)prime_steps);
    }

    ds4_test_qwen_mtp_ref_close();
    ds4_test_session_mtp_detach(tested);
    free(control_logits);
    free(tested_logits);
    free(ext_control);
    free(ext_tested);
    free(oracle_logits);
    free(picked_logits);
    free(tape);
    free(carry);
    free(tape_logits);
    ds4_session_free(control);
    ds4_session_free(tested);
    ds4_tokens_free(&prefix);
    ds4_tokens_free(&extended);
    ds4_engine_close(engine);
    return rc;
}
