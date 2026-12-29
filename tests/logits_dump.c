/* logits_dump.c — per-step logits + argmax + hash dumper for the TP-EP
 * pair-vs-solo drift validation (Phase 6.5). Runs on the LEADER (or solo);
 * the worker runs the normal CLI. Links against the tree objects.
 *
 * usage: logits_dump <model> <n_tokens> <out.txt> <none|leader> [pct] [dumpdir]
 *   dumpdir — optional; writes step-<i>.f32 raw logits (vocab floats) for
 *   exact max/mean/percentile diff analysis vs the solo baseline.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include "ds4.h"
#include "ds4_tp.h"

static void top5_of(const float *logits, int vocab, int ids[5], float vals[5]) {
    for (int k = 0; k < 5; k++) { ids[k] = -1; vals[k] = -1e30f; }
    for (int j = 0; j < vocab; j++) {
        for (int k = 0; k < 5; k++) {
            if (logits[j] > vals[k]) {
                for (int k2 = 4; k2 > k; k2--) {
                    ids[k2] = ids[k2 - 1]; vals[k2] = vals[k2 - 1];
                }
                ids[k] = j; vals[k] = logits[j];
                break;
            }
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <model> <n> <out.txt> <none|leader> [pct]\n", argv[0]);
        return 2;
    }
    ds4_engine_options opt = {0};
    opt.model_path = argv[1];
#ifdef DS4_VULKAN_BUILD
    opt.backend = DS4_BACKEND_VULKAN;
#else
    opt.backend = DS4_BACKEND_CUDA;
#endif
    opt.context_size = 512;
    opt.n_threads = 4;
    opt.prefill_chunk = 512;
    char err[256];
    /* transport override for diagnostics: DS4_TP_TRANSPORT_HARNESS=tcp
     * forces a pure-TCP session (no RDMA, no RDMA->TCP fallback) on the
     * leader/worker harness roles; anything else keeps RDMA.  Use with the
     * worker CLI running --transport tcp. */
    const int harness_tcp = getenv("DS4_TP_TRANSPORT_HARNESS") &&
                            strcmp(getenv("DS4_TP_TRANSPORT_HARNESS"), "tcp") == 0;
    const int harness_transport =
        harness_tcp ? DS4_TP_TRANSPORT_TCP : DS4_TP_TRANSPORT_RDMA;
    if (strcmp(argv[4], "leader") == 0) {
        opt.tp.role = DS4_TP_LEADER;
        opt.tp.requested = true;
        opt.tp.listen_host = "0.0.0.0";
        opt.tp.listen_port = 50052;
        opt.tp.transport = harness_transport;
        opt.tp.rdma_device = "rocep1s0f0";
        opt.tp.rdma_gid_index = 4;
        opt.tp.rdma_gid_index_set = true;
        opt.tp.expert_percent = argc > 5 ? atoi(argv[5]) : 60;
        opt.tp.ctx_size = 512;
    } else if (strcmp(argv[4], "worker") == 0) {
        opt.tp.role = DS4_TP_WORKER;
        opt.tp.requested = true;
        opt.tp.leader_host = "10.10.10.1";
        opt.tp.leader_port = 50052;
        opt.tp.transport = harness_transport;
        opt.tp.rdma_device = "rocep1s0f0";
        opt.tp.rdma_gid_index = 4;
        opt.tp.rdma_gid_index_set = true;
        opt.tp.expert_percent = argc > 5 ? atoi(argv[5]) : 60;
        opt.tp.ctx_size = 512;
    }
    ds4_engine *e = NULL;
    if (ds4_engine_open(&e, &opt) != 0) {
        fprintf(stderr, "engine open failed\n");
        return 1;
    }
    if (strcmp(argv[4], "leader") == 0) {
        /* MUST bind BEFORE ds4_session_create: the session's tp
         * register needs e->tp.active (the CLI binds first too); a late
         * bind leaves tp_session_id = 0 and the worker rejects the sync
         * frame ("unknown session 0 for frame 1"). */
        /* TP transport + hello + gate-service bind (the CLI's
         * ds4_tp_create + ds4_engine_tp_bind; without them the world
         * never becomes 2 and the sharded arena is read with full-model
         * offsets). */
        ds4_tp_identity tp_id = {
            .gguf_bytes = ds4_engine_model_bytes(e),
            .model_id = (uint32_t)ds4_engine_model_id(e),
            .n_layer = (uint32_t)ds4_engine_layer_count(e),
            .n_embd = (uint32_t)ds4_engine_embd_dim(e),
            .n_vocab = (uint32_t)ds4_engine_vocab_size(e),
            .quant_bits = (uint32_t)ds4_engine_routed_quant_bits(e),
            .ctx_size = 512,
            .expert_percent = (uint32_t)opt.tp.expert_percent,
            .backend = (uint32_t)opt.backend + 1u,
            .model_family = ds4_engine_is_qwen4exp(e)
                ? DS4_TP_MODEL_FAMILY_QWEN4_EXP
                : (ds4_engine_is_glm_dsa(e)
                    ? DS4_TP_MODEL_FAMILY_GLM
                    : DS4_TP_MODEL_FAMILY_DEEPSEEK),
            .partition_abi = ds4_engine_is_qwen4exp(e)
                ? DS4_TP_PARTITION_ABI_QWEN_CONTIGUOUS_V1 : 0u,
            .model_identity_hash = ds4_engine_model_identity_hash(e),
            .world_size = 2u,
            .max_verify_rows = DS4_TP_BATCH_MAX_ROWS,
            .tp_contract = ds4_engine_is_qwen4exp(e)
                ? DS4_TP_CONTRACT_QWEN_TP_EP_V1 : 0u,
            .vocab_split = ds4_engine_is_qwen4exp(e) ? 0u : 1u,
            /* A13: mesmo cap de continuação do worker real. */
            .continuation_cap = ds4_prefill_continuation_cap_get(),
        };
        ds4_tp_identity_qwen_verify_defaults(&tp_id);
        ds4_engine_tp_gate_schedule(e, &tp_id.gate_slot_start,
                                    &tp_id.gate_slot_step,
                                    &tp_id.gates_per_token);
        ds4_tp *tp_leader = NULL;
        if (!ds4_tp_create(&tp_leader, &opt.tp, &tp_id, err, sizeof(err)) ||
            !ds4_engine_tp_bind(e, tp_leader, err, sizeof(err))) {
            fprintf(stderr, "tp bind failed: %s\n", err[0] ? err : "?");
            return 1;
        }
    }
    ds4_session *s = NULL;
    if (ds4_session_create(&s, e, opt.context_size) != 0) {
        fprintf(stderr, "session create failed\n");
        return 1;
    }
    ds4_tokens prompt = {0};
    ds4_tokenize_text(e, "Hello there", &prompt);
    if (ds4_session_sync(s, &prompt, err, sizeof(err)) != 0) {
        fprintf(stderr, "sync failed: %s\n", err);
        return 1;
    }
    FILE *fp = fopen(argv[3], "w");
    if (!fp) {
        fprintf(stderr, "cannot open %s\n", argv[3]);
        return 1;
    }
    const int vocab = ds4_engine_vocab_size(e);
    const int n = atoi(argv[2]);
    const char *dumpdir = argc > 6 ? argv[6] : NULL;
    if (dumpdir) { char cmd[512]; snprintf(cmd, sizeof(cmd), "mkdir -p %s", dumpdir); (void)system(cmd); }
    float *logits = malloc((size_t)vocab * sizeof(float));
    for (int i = 0; i < n; i++) {
        const int tok = ds4_session_argmax(s);
        if (tok < 0 || ds4_session_copy_logits(s, logits, vocab) != vocab) {
            fprintf(stderr, "step %d logits failed\n", i);
            return 1;
        }
        if (dumpdir) {
            char path[512]; snprintf(path, sizeof(path), "%s/step-%d.f32", dumpdir, i);
            FILE *df = fopen(path, "wb");
            if (df) { fwrite(logits, sizeof(float), (size_t)vocab, df); fclose(df); }
            else fprintf(stderr, "cannot write %s\n", path);
        }
        uint64_t h = 1469598103934665603ull;
        for (int j = 0; j < vocab; j++) {
            uint32_t u;
            memcpy(&u, &logits[j], 4);
            h ^= u;
            h *= 1099511628211ull;
        }
        int ids[5];
        float vals[5];
        top5_of(logits, vocab, ids, vals);
        fprintf(fp, "step %d tok %d argmax_logit %.9g hash %016llx top5",
                i, tok, logits[tok], (unsigned long long)h);
        for (int k = 0; k < 5; k++) fprintf(fp, " %d:%.9g", ids[k], vals[k]);
        fputc('\n', fp);
        fflush(fp);
        if (i + 1 < n) {
            if (ds4_session_eval(s, tok, err, sizeof(err)) != 0) {
                fprintf(stderr, "eval failed: %s\n", err);
                return 1;
            }
        }
    }
    fclose(fp);
    free(logits);
    ds4_session_free(s);
    ds4_engine_close(e);
    return 0;
}
