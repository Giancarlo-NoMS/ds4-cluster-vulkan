/* CPU island for the integral-TP head partitions (AUDIT-2026-09-14 §7.3/§7.4).
 * Pure logic, no GPU, no model files, no transport.  DeepSeek-independent.
 * Fails loudly on any mapping breach so P3/P4 kernels can build on it. */
#include <stdio.h>

#include "ds4_qwen4exp.h"

static int failures;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        printf("FAIL %s:%d: ", __FILE__, __LINE__); \
        printf(__VA_ARGS__); \
        printf("\n"); \
        failures++; \
    } \
} while (0)

static int popcnt64(uint64_t v) {
    int n = 0;
    while (v) { n += (int)(v & 1u); v >>= 1; }
    return n;
}

int main(void) {
    const ds4_qwen4exp_profile *p = ds4_qwen4exp_default_profile();
    /* Freeze the audited dims: the masks below are profile-specific. */
    CHECK(p->ssm_value_head_count == 48u, "value heads %u != 48", p->ssm_value_head_count);
    CHECK(p->ssm_qk_head_count == 16u, "qk heads %u != 16", p->ssm_qk_head_count);
    CHECK(p->ssm_state_size == 128u, "state %u != 128", p->ssm_state_size);
    CHECK(p->n_attention_head == 24u, "q heads %u != 24", p->n_attention_head);
    CHECK(p->n_attention_head_kv == 2u, "kv heads %u != 2", p->n_attention_head_kv);
    CHECK(p->attention_head_dim == 256u, "head_dim %u != 256", p->attention_head_dim);

    /* --- GDN contiguous first delivery --- */
    ds4_qwen_gdn_head_part g0, g1;
    CHECK(ds4_qwen_gdn_head_partition_contiguous(0, 2, 48, 16, &g0), "gdn contig r0");
    CHECK(ds4_qwen_gdn_head_partition_contiguous(1, 2, 48, 16, &g1), "gdn contig r1");
    CHECK(g0.value_begin == 0 && g0.value_end == 24, "r0 values [%u,%u)", g0.value_begin, g0.value_end);
    CHECK(g1.value_begin == 24 && g1.value_end == 48, "r1 values [%u,%u)", g1.value_begin, g1.value_end);
    CHECK(g0.qk_replicated && g1.qk_replicated, "qk must replicate in first delivery");
    CHECK(g0.qk_begin == 0 && g0.qk_end == 16, "r0 qk [%u,%u)", g0.qk_begin, g0.qk_end);
    CHECK(g1.qk_begin == 0 && g1.qk_end == 16, "r1 qk [%u,%u)", g1.qk_begin, g1.qk_end);
    /* Coverage: union is exactly the 48 heads, no overlap. */
    CHECK(g0.value_end == g1.value_begin, "halves must meet");
    /* Q8_K pairing: each half holds whole 256-v blocks (2 heads of 128). */
    CHECK(((g0.value_end - g0.value_begin) & 1u) == 0, "r0 half must be head-pair aligned");
    CHECK(((g1.value_end - g1.value_begin) & 1u) == 0, "r1 half must be head-pair aligned");
    CHECK((g0.value_end - g0.value_begin) * 128u % 256u == 0, "r0 values %% 256");
    /* Rejections: odd halves, bad world/rank. */
    {
        ds4_qwen_gdn_head_part tmp;
        CHECK(!ds4_qwen_gdn_head_partition_contiguous(0, 2, 46, 16, &tmp), "46 heads (23/half) must fail Q8_K pairing");
        CHECK(!ds4_qwen_gdn_head_partition_contiguous(2, 2, 48, 16, &tmp), "rank 2 must fail");
        CHECK(!ds4_qwen_gdn_head_partition_contiguous(0, 1, 48, 16, &tmp), "world 1 must fail");
        CHECK(!ds4_qwen_gdn_head_partition_contiguous(0, 2, 0, 16, &tmp), "0 heads must fail");
    }

    /* --- GDN grouped second delivery: the audit's modulo-16 map --- */
    uint64_t m0 = 0, m1 = 0;
    CHECK(ds4_qwen_gdn_value_mask_grouped(0, 2, 48, 16, &m0), "grouped r0");
    CHECK(ds4_qwen_gdn_value_mask_grouped(1, 2, 48, 16, &m1), "grouped r1");
    CHECK(popcnt64(m0) == 24, "r0 owns 24 heads, got %d", popcnt64(m0));
    CHECK(popcnt64(m1) == 24, "r1 owns 24 heads, got %d", popcnt64(m1));
    CHECK((m0 & m1) == 0u, "masks must not overlap");
    CHECK((m0 | m1) == UINT64_C(0xFFFFFFFFFFFF), "union must cover 48 heads (got %012llx)",
          (unsigned long long)(m0 | m1));
    /* Exact audited sets: r0 = {0..7,16..23,32..39}. */
    for (uint32_t v = 0; v < 48; v++) {
        int want_r0 = (v % 16u) < 8u;
        int got_r0 = (m0 >> v) & 1u;
        CHECK(got_r0 == want_r0, "head %u: r0=%d want %d", v, got_r0, want_r0);
    }
    /* Every owned value's Q/K (v % 16) lies in the rank's Q/K half. */
    for (uint32_t v = 0; v < 48; v++) {
        uint32_t q = v % 16u;
        if ((m0 >> v) & 1u) CHECK(q < 8u, "r0 head %u needs qk %u", v, q);
        if ((m1 >> v) & 1u) CHECK(q >= 8u, "r1 head %u needs qk %u", v, q);
    }
    /* Q8_K pairing preserved per rank: heads come in (even,odd) pairs sharing
     * a 256-v block — each rank's mask must contain both or neither. */
    for (uint32_t v = 0; v < 48; v += 2) {
        int a0 = (m0 >> v) & 1u, b0 = (m0 >> (v + 1)) & 1u;
        CHECK(a0 == b0, "r0 pair (%u,%u) split", v, v + 1);
    }

    /* --- QSA GQA partition --- */
    ds4_qwen_qsa_head_part q0, q1;
    CHECK(ds4_qwen_qsa_head_partition(0, 2, 24, 2, &q0), "qsa r0");
    CHECK(ds4_qwen_qsa_head_partition(1, 2, 24, 2, &q1), "qsa r1");
    CHECK(q0.q_begin == 0 && q0.q_end == 12 && q0.kv_head == 0, "r0 q[%u,%u) kv%u",
          q0.q_begin, q0.q_end, q0.kv_head);
    CHECK(q1.q_begin == 12 && q1.q_end == 24 && q1.kv_head == 1, "r1 q[%u,%u) kv%u",
          q1.q_begin, q1.q_end, q1.kv_head);
    CHECK(q0.q_end == q1.q_begin, "q halves must meet");
    /* Local 3072 values = 12 Q8_K blocks; half of the Q5_K attn_output K. */
    CHECK((q0.q_end - q0.q_begin) * 256u == 3072u, "r0 q values");
    CHECK((q1.q_end - q1.q_begin) * 256u == 3072u, "r1 q values");
    CHECK(3072u % 256u == 0 && (3072u / 256u) == 12u, "12 Q8_K blocks per rank");
    {
        ds4_qwen_qsa_head_part tmp;
        CHECK(!ds4_qwen_qsa_head_partition(2, 2, 24, 2, &tmp), "rank 2 must fail");
        CHECK(!ds4_qwen_qsa_head_partition(0, 1, 24, 2, &tmp), "world 1 must fail");
        CHECK(!ds4_qwen_qsa_head_partition(0, 2, 24, 1, &tmp), "kv!=world must fail");
    }

    if (failures == 0) printf("RESULT=PASS\n");
    else printf("RESULT=FAIL failures=%d\n", failures);
    return failures != 0;
}
