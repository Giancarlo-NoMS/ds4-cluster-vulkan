/* Qwen4Exp Vulkan session-lifecycle gate.
 *
 * The test deliberately reuses one session through checkpoint load, explicit
 * invalidation, and rewind.  Each path must invalidate the persistent QSA
 * device caches; the final logits are compared with a fresh control session.
 * It is run only with the opt-in Qwen Vulkan bridge enabled by the handoff
 * command, and is never part of the default CPU test suite.
 */

#include "ds4.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    TEST_CTX = 64,
};

static int fail(const char *stage, const char *err) {
    fprintf(stderr, "qwen Vulkan session: %s%s%s\n", stage,
            err && err[0] ? ": " : "", err && err[0] ? err : "");
    return 1;
}

static int sync_or_fail(ds4_session *s, const ds4_tokens *tokens,
                        const char *stage) {
    char err[256] = {0};
    const int rc = ds4_session_sync(s, tokens, err, sizeof(err));
    if (rc != 0) return fail(stage, err);
    return 0;
}

static int copy_logits_or_fail(ds4_session *s, int vocab, float *out,
                               const char *stage) {
    const int n = ds4_session_copy_logits(s, out, vocab);
    if (n != vocab) {
        fprintf(stderr,
                "qwen Vulkan session: %s: copied %d/%d logits\n",
                stage, n, vocab);
        return 1;
    }
    return 0;
}

static int compare_logits(const float *actual, const float *expected,
                          int vocab, const char *stage) {
    double max_abs = 0.0;
    int max_id = 0;
    for (int i = 0; i < vocab; i++) {
        if (!isfinite(actual[i]) || !isfinite(expected[i])) {
            fprintf(stderr,
                    "qwen Vulkan session: %s: nonfinite logits at %d\n",
                    stage, i);
            return 1;
        }
        const double delta = fabs((double)actual[i] - expected[i]);
        if (delta > max_abs) {
            max_abs = delta;
            max_id = i;
        }
    }
    const double limit = 2.0e-4 * (1.0 + fabs((double)expected[max_id]));
    printf("qwen Vulkan session: %s max_abs=%.9g limit=%.9g id=%d\n",
           stage, max_abs, limit, max_id);
    return max_abs <= limit ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s MODEL.gguf\n", argv[0]);
        return 2;
    }
    /* Audit 2026-09-02: flags legadas EXECUTOR/QSA/SELECT são no-ops com warning; "
     * produção ativa automaticamente. O teste valida o default sem env. */
    const char *qsa = getenv("DS4_QWEN_VULKAN_QSA");
    const char *select = getenv("DS4_QWEN_VULKAN_QSA_SELECT");
    const char *executor = getenv("DS4_QWEN_VULKAN_EXECUTOR");
    if ((qsa && qsa[0]) || (select && select[0]) || (executor && executor[0])) {
        fprintf(stderr,
                "qwen Vulkan session: note: DS4_QWEN_VULKAN_EXECUTOR/QSA/QSA_SELECT are legacy (audit 2026-09-02) — "
                "executor is automatic; ignoring env values (qsa=%s select=%s executor=%s)\n",
                qsa ? qsa : "(unset)", select ? select : "(unset)",
                executor ? executor : "(unset)");
    }

    ds4_engine_options opt = {0};
    opt.model_path = argv[1];
    opt.backend = DS4_BACKEND_VULKAN;
    opt.context_size = TEST_CTX;
    opt.n_threads = 1;
    opt.prefill_chunk = TEST_CTX;
    opt.warm_weights = false;
    opt.quality = false;

    ds4_engine *engine = NULL;
    if (ds4_engine_open(&engine, &opt) != 0 || !engine) {
        return fail("engine open", NULL);
    }
    const int vocab = ds4_engine_vocab_size(engine);
    if (vocab <= 0) {
        ds4_engine_close(engine);
        return fail("invalid vocabulary size", NULL);
    }

    ds4_tokens prefix = {0};
    ds4_tokens extended = {0};
    ds4_tokenize_text(engine,
                      "Hello world, this is a short multi-token Qwen attention validation prompt.",
                      &prefix);
    ds4_tokenize_text(engine,
                      "Hello world, this is a short multi-token Qwen attention validation prompt. Continue.",
                      &extended);
    if (prefix.len <= 1 || extended.len <= prefix.len ||
        extended.len >= TEST_CTX) {
        ds4_tokens_free(&prefix);
        ds4_tokens_free(&extended);
        ds4_engine_close(engine);
        return fail("unexpected prompt token lengths", NULL);
    }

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

    float *control_logits = malloc((size_t)vocab * sizeof(*control_logits));
    float *tested_logits = malloc((size_t)vocab * sizeof(*tested_logits));
    if (!control_logits || !tested_logits) {
        free(control_logits);
        free(tested_logits);
        ds4_session_free(control);
        ds4_session_free(tested);
        ds4_tokens_free(&prefix);
        ds4_tokens_free(&extended);
        ds4_engine_close(engine);
        return fail("logit allocation", NULL);
    }

    int rc = sync_or_fail(control, &extended, "control sync");
    if (!rc) rc = copy_logits_or_fail(control, vocab, control_logits,
                                      "control logits");

    FILE *payload = NULL;
    uint64_t payload_bytes = 0;
    if (!rc) rc = sync_or_fail(tested, &prefix, "prefix sync");
    if (!rc) {
        payload_bytes = ds4_session_payload_bytes(tested);
        payload = tmpfile();
        if (payload_bytes == 0 || !payload) {
            rc = fail("checkpoint staging", NULL);
        }
    }
    if (!rc) {
        char err[256] = {0};
        rc = ds4_session_save_payload(tested, payload, err, sizeof(err));
        if (rc != 0) rc = fail("checkpoint save", err);
    }

    /* Leave stale rows in the device cache before restoring the shorter
     * checkpoint.  The following extension must repopulate the whole prefix. */
    if (!rc) rc = sync_or_fail(tested, &extended, "pre-load extension");
    if (!rc) rc = copy_logits_or_fail(tested, vocab, tested_logits,
                                      "pre-load logits");
    if (!rc) rc = compare_logits(tested_logits, control_logits, vocab,
                                  "pre-load");
    if (!rc && fseek(payload, 0, SEEK_SET) != 0) rc = fail("checkpoint seek", NULL);
    if (!rc) {
        char err[256] = {0};
        rc = ds4_session_load_payload(tested, payload, payload_bytes,
                                      err, sizeof(err));
        if (rc != 0) rc = fail("checkpoint load", err);
    }
    if (!rc) rc = sync_or_fail(tested, &extended, "post-load extension");
    if (!rc) rc = copy_logits_or_fail(tested, vocab, tested_logits,
                                      "post-load logits");
    if (!rc) rc = compare_logits(tested_logits, control_logits, vocab,
                                  "post-load");

    if (!rc) {
        ds4_session_invalidate(tested);
        rc = sync_or_fail(tested, &extended, "post-invalidate sync");
    }
    if (!rc) rc = copy_logits_or_fail(tested, vocab, tested_logits,
                                      "post-invalidate logits");
    if (!rc) rc = compare_logits(tested_logits, control_logits, vocab,
                                  "post-invalidate");

    if (!rc) {
        ds4_session_rewind(tested, prefix.len);
        rc = sync_or_fail(tested, &extended, "post-rewind sync");
    }
    if (!rc) rc = copy_logits_or_fail(tested, vocab, tested_logits,
                                      "post-rewind logits");
    if (!rc) rc = compare_logits(tested_logits, control_logits, vocab,
                                  "post-rewind");

    if (payload) fclose(payload);
    free(control_logits);
    free(tested_logits);
    ds4_session_free(control);
    ds4_session_free(tested);
    ds4_tokens_free(&prefix);
    ds4_tokens_free(&extended);
    ds4_engine_close(engine);
    return rc;
}
