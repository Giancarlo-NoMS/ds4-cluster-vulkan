// Shared declarations for the quarantined native-GGUF IQ4_NL Wave32 probes.
// This is intentionally separate from the production IQ4_NL shader.

layout(buffer_reference, std430) readonly buffer RefIQ4NL { uint raw[]; };
layout(buffer_reference, std430) readonly buffer RefF32X { float v[]; };
layout(buffer_reference, std430) readonly buffer RefU32 { uint v[]; };
layout(buffer_reference, std430) readonly buffer RefU64 { uint64_t v[]; };
layout(buffer_reference, std430) readonly buffer RefU16 { uint16_t v[]; };
layout(buffer_reference, std430) buffer RefF32Out { float data[]; };

layout(push_constant, std430) uniform PC {
    RefIQ4NL w;
    RefF32X x;
    RefU32 selected;
    RefF32Out dst;
    uint64_t expert_stride_blocks;
    uint in_dim;
    uint out_dim;
    uint n_slots;
    uint n_tokens;
    uint n_total_experts;
    RefU64 expert_bases;
    uint use_expert_bases;
    uint pad;
} pc;

const int kvalues_iq4nl[16] = int[16](
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113);

float f16_bits(uint16_t bits) {
    return unpackFloat2x16(uint(bits)).x;
}

/* The GGUF IQ4_NL block is exactly 18 bytes: f16 d at +0 and 16 packed
 * nibbles at +2.  Every access below is naturally aligned: d/qpair are u16,
 * and the 18-byte block stride is even.  A Wave32 maps eight lanes to one
 * block; each lane reads one u16 q-pair (four nibbles), so the whole payload
 * is covered by eight aligned 16-bit loads. */
uint64_t iq4_block_addr(uint expert, uint row, uint block,
                        uint blocks_per_row) {
    const uint64_t logical_block =
        uint64_t(expert) * pc.expert_stride_blocks +
        uint64_t(row) * uint64_t(blocks_per_row) + uint64_t(block);
    if (pc.use_expert_bases != 0u) {
        return pc.expert_bases.v[expert] +
               (uint64_t(row) * uint64_t(blocks_per_row) +
                uint64_t(block)) * 18u;
    }
    return uint64_t(pc.w) + logical_block * 18u;
}

void iq4_accum_block(uint64_t block_addr, uint x_base, inout float acc) {
    const uint lane = gl_SubgroupInvocationID;
    const uint pair = lane & 7u;
    const uint16_t d_bits = RefU16(block_addr).v[0];
    /* +2 is the first qs byte; pair*2 is always an aligned u16 offset. */
    const uint16_t qpair = RefU16(block_addr + 2u + uint64_t(pair) * 2u).v[0];
    const uint qp = uint(qpair);
    const uint q0 = qp & 15u;
    const uint q1 = (qp >> 4u) & 15u;
    const uint q2 = (qp >> 8u) & 15u;
    const uint q3 = (qp >> 12u) & 15u;
    const float d = f16_bits(d_bits);
    acc += d * float(kvalues_iq4nl[q0]) * pc.x.v[x_base + 0u];
    acc += d * float(kvalues_iq4nl[q1]) * pc.x.v[x_base + 1u];
    acc += d * float(kvalues_iq4nl[q2]) * pc.x.v[x_base + 2u];
    acc += d * float(kvalues_iq4nl[q3]) * pc.x.v[x_base + 3u];
}
