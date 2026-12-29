/* ds4_vulkan.c — Vulkan Compute backend for DS4 (implementation of ds4_gpu.h).
 *
 * The Vulkan backend is a peer of ds4_metal.m: it implements the exact GPU
 * contract, with the Metal backend as the logical blueprint (zero-copy,
 * mmap-resident weights, device-resident activations). All heavy memory is
 * host-allocated and imported through VK_EXT_external_memory_host
 * (vulkan/vk_mem.c), so the same pages are CPU-, GPU- and (future) NIC-
 * visible: UMA zero-copy now, RDMA expert parallelism later.
 *
 * RDNA3/780M optimizations applied throughout:
 *   - Wave32 forced via VK_EXT_subgroup_size_control (vk_pipeline.c)
 *   - subgroup reductions instead of shared memory
 *   - FP16 where the Metal kernels use half
 *   - 128-bit loads where the data layout allows
 *   - VK_KHR_buffer_device_address: kernels take pointers in push constants,
 *     mirroring the Metal `device const T*` argument style
 *
 * State: functions not yet ported are provided by vulkan/ds4_vk_stubs.c
 * (generated from the headers), which fail loudly and return 0.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <math.h>
#include <pthread.h>
#include <unistd.h>
#include <sched.h>
#include <sys/syscall.h>
#include <sys/resource.h>
#include <time.h>
#include <sys/mman.h>
#include <emmintrin.h>  /* _mm_clflush: TP arrival L1-bypass (run 9) */

#include "ds4_gpu.h"
#include "ds4_gpu_mgpu.h"
#include "vulkan/vk_setup.h"
#include "vulkan/vk_mem.h"
#include "vulkan/vk_pipeline.h"
#include "vulkan/qwen_t4_geometry.h"

/* OT-0.2: tag every pipeline with its shader name for the register dump
 * (the macro stringifies the spv array name; variables stringify to their
 * own name, which is still a useful tag). */
#define ds4_vk_pipeline_get(spv, len, spec) \
    ds4_vk_pipeline_get_named((spv), (len), (spec), #spv)
#include "vulkan/shaders/spv/vk_matvec_q8_0.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_f32_rows2.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_tm2.spv.h"
#include "vulkan/shaders/spv/vk_mtp_moe_reduce.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q5_k.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q5_k_tiled.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q5_k_tiled_r4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q5_k_q8_k.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q5_k_q8_k_dp4_rows4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q5_k_q8_k_dp4_rows4_bcast.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q5_k_q8_k_dp4_rows4_packed_act.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q5_k_q8_k_tm2.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q5_k_q8_k_dp4_rows4_toktile.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q5_k_q8_k_dp4_rows8_packed_act_q5w.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q4_k_q8_k.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q4_k_q8_k_dp4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q4_k_q8_k_dp4_rows4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q4_k_q8_k_dp4_rows4_packed_act.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q4_k_q8_k_tiled.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q4_k_q8_k_tm2.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q6_k_q8_k.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4_packed_act.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4_toktile.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4_q6w_direct.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4_q6w_direct2.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q6_k_q8_k_tm2.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq3_xxs_q8_k.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_pair_rows4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq3_xxs_q8_k_pair_rows4.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_union_list.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows4_f32.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows4_reg.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows4_hyb.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq3_xxs_q8_k_selected.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq3_xxs_q8_k_selected_rows4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_pingpong.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_b.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe3.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_packed.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_ksplit_rows4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_reg.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_hyb.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_f32_selected_rows4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_f32_selected_native_rows4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_f32_selected.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_f32_selected_kslice_wave32.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_kslice_wave32.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_kslice_rows4_packed.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_f32_selected_native_rows4_q8.spv.h"
#include "vulkan/shaders/spv/vk_qwen_q4_k_q8_k_argmax.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_fused_gate_up_iq2_xs.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_fused_gate_up_iq3_xxs.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_down_reduce_iq4_nl.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_gather_rowlist.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_tile_build_q8.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_pair_q8_0_f32_t4.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_pair_q8_0_f32_t4_hoist.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_pair_q8_0_f32_t4_lazy_u8.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_down_q8_0_f32_t4.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_down_q8_0_f32_t4_hoist.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_down_q8_0_f32_t4_lazy_u8.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_pair_q8_0_f32_t8_lazy_u8.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_down_q8_0_f32_t8_lazy_u8.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_q8_weighted_sum.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_grouped_iq2_xs.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_grouped_iq2_xs_decode_reuse.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_grouped_iq4_nl.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_grouped_iq4_nl_r16.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_grouped_iq4_nl_staged.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_grouped_iq4_nl_rows16.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_grouped_iq2_xs_rows16.spv.h"
#include "vulkan/shaders/spv/vk_qwen_int8_wmma_iq4_transient_rowlist.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_pair_iq2_xs_rowlist.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_pair_iq3_xxs_rowlist.spv.h"
#include "vulkan/shaders/spv/vk_qwen_moe_down_iq4_nl_rowlist.spv.h"
#include "vulkan/shaders/spv/vk_shared_gate_up_q5_k_swiglu.spv.h"
#include "vulkan/shaders/spv/vk_shared_gate_up_q5_k_swiglu_split_weights.spv.h"
#include "vulkan/shaders/spv/vk_shared_gate_up_q5_k_swiglu_batch.spv.h"
#include "vulkan/shaders/spv/vk_shared_gate_up_q6_k_swiglu.spv.h"
#include "vulkan/shaders/spv/vk_shared_gate_up_q6_k_swiglu_q6w.spv.h"
#include "vulkan/shaders/spv/vk_shared_gate_up_q6_k_swiglu_q6w_lds.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q4_k.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q6_k.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q6_k_rows4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q6_k_f32_tm2.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q6_k_tiled.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q6_k_tiled_r4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq2_xs.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq3_xxs.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_tiled.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_toktile.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_kslice_toktile.spv.h"
#include "vulkan/shaders/spv/vk_q8_0_to_f16.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_coopmat.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_coopmat_tile.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_coopmat_tile64.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_coopmat_tile64_groups.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_coopmat_tile64_k64.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_dual.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_dual_tiled.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_groups.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_groups_tiled.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_kslice.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q5_k_kslice.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q5_k_q8_k_kslice.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q5_k_q8_k_kslice_rows4_packed_act_q5w.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q6_k_q8_k_kslice.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q6_k_q8_k_kslice_rows4_q6w_direct2.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q6_k_q8_k_kslice_dp4_rows4_toktile.spv.h"
#include "vulkan/shaders/spv/vk_checksum_f32.spv.h"
#include "vulkan/shaders/spv/vk_matvec_q8_0_kslice_tiled.spv.h"
#include "vulkan/shaders/spv/vk_matvec_f16.spv.h"
#include "vulkan/shaders/spv/vk_matvec_f16_tiled.spv.h"
#include "vulkan/shaders/spv/vk_matvec_f16_tiled_rr.spv.h"
#include "vulkan/shaders/spv/vk_matvec_f16_smalln.spv.h"
#include "vulkan/shaders/spv/vk_dspark_markov_argmax.spv.h"
#include "vulkan/shaders/spv/vk_matvec_f16_wide.spv.h"
#include "vulkan/shaders/spv/vk_matvec_f16x16.spv.h"
#include "vulkan/shaders/spv/vk_matvec_f16x16_toktile.spv.h"
#include "vulkan/shaders/spv/vk_matvec_bf16.spv.h"
#include "vulkan/shaders/spv/vk_matvec_bf16_tiled.spv.h"
#include "vulkan/shaders/spv/vk_qwen_iq4_nl_dequant_bf16.spv.h"
#include "vulkan/shaders/spv/vk_matvec_f32.spv.h"
#include "vulkan/shaders/spv/vk_matvec_f32_hc_inject.spv.h"
#include "vulkan/shaders/spv/vk_matvec_f32_rows4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_f32_toktile.spv.h"
#include "vulkan/shaders/spv/vk_argmax.spv.h"
#include "vulkan/shaders/spv/vk_flash_attn_split.spv.h"
#include "vulkan/shaders/spv/vk_flash_attn_split_mh.spv.h"
#include "vulkan/shaders/spv/vk_flash_attn_reduce.spv.h"
#include "vulkan/shaders/spv/vk_kv_stage_f16.spv.h"
#include "vulkan/shaders/spv/vk_kv_fp8_quantize.spv.h"
#include "vulkan/shaders/spv/vk_kv_fp8_store.spv.h"
#include "vulkan/shaders/spv/vk_qkv_rms_norm.spv.h"
#include "vulkan/shaders/spv/vk_qkv_norm_rope_store.spv.h"
#include "vulkan/shaders/spv/vk_indexer_score_one.spv.h"
#include "vulkan/shaders/spv/vk_indexer_score_rows.spv.h"
#include "vulkan/shaders/spv/vk_gather_rows_f32.spv.h"
#include "vulkan/shaders/spv/vk_indexer_scores_batch.spv.h"
#include "vulkan/shaders/spv/vk_topk_block.spv.h"
#include "vulkan/shaders/spv/vk_topk_merge.spv.h"
#include "vulkan/shaders/spv/vk_comp_store_one.spv.h"
#include "vulkan/shaders/spv/vk_comp_pool.spv.h"
#include "vulkan/shaders/spv/vk_comp_pool_wide.spv.h"
#include "vulkan/shaders/spv/vk_comp_shift.spv.h"
#include "vulkan/shaders/spv/vk_hc_weighted_sum.spv.h"
#include "vulkan/shaders/spv/vk_hc_split_sinkhorn.spv.h"
#include "vulkan/shaders/spv/vk_hc_split_weighted_sum.spv.h"
#include "vulkan/shaders/spv/vk_hc_split_weighted_sum_norm.spv.h"
#include "vulkan/shaders/spv/vk_hc_expand.spv.h"
#include "vulkan/shaders/spv/vk_hc_output_weights.spv.h"
#include "vulkan/shaders/spv/vk_hc_rms_norm_mix_f16.spv.h"
#include "vulkan/shaders/spv/vk_router_softplus_sqrt.spv.h"
#include "vulkan/shaders/spv/vk_router_finalize.spv.h"
#include "vulkan/shaders/spv/vk_router_weights.spv.h"
#include "vulkan/shaders/spv/vk_router_bias_add.spv.h"
#include "vulkan/shaders/spv/vk_moe_pair_swiglu.spv.h"
#include "vulkan/shaders/spv/vk_moe_pair_swiglu_q4k.spv.h"
#include "vulkan/shaders/spv/vk_moe_pair_swiglu_q4k_q8k_t4.spv.h"
#include "vulkan/shaders/spv/vk_moe_pair_swiglu_q4k_q8k_m1.spv.h"
#include "vulkan/shaders/spv/vk_moe_down_tile_q4k_q8k.spv.h"
#include "vulkan/shaders/spv/vk_moe_sum6_q4k.spv.h"
#include "vulkan/shaders/spv/vk_moe_sum6_q4k_q8k_m1.spv.h"
#include "vulkan/shaders/spv/vk_moe_pair_swiglu_ot3.spv.h"
#include "vulkan/shaders/spv/vk_moe_pair_swiglu_ot3_rowlist.spv.h"
#include "vulkan/shaders/spv/vk_moe_pair_swiglu_ot3_tile.spv.h"
#include "vulkan/shaders/spv/vk_moe_pair_swiglu_ot3_tile_q8k_t4.spv.h"
#include "vulkan/shaders/spv/vk_moe_pair_swiglu_ot3_tile_q8k_t8.spv.h"
#include "vulkan/shaders/spv/vk_moe_tile_build.spv.h"
#include "vulkan/shaders/spv/vk_moe_gather_rowlist.spv.h"
#include "vulkan/shaders/spv/vk_moe_pair_swiglu_ls.spv.h"
#include "vulkan/shaders/spv/vk_moe_sum6_ls.spv.h"
#include "vulkan/shaders/spv/vk_moe_pair_swiglu_ab.spv.h"
#include "vulkan/shaders/spv/vk_moe_sum6.spv.h"
#include "vulkan/shaders/spv/vk_moe_sum6_q8k.spv.h"
#include "vulkan/shaders/spv/vk_moe_down_tile_q8k.spv.h"
#include "vulkan/shaders/spv/vk_moe_sum6_ab.spv.h"
#include "vulkan/shaders/spv/vk_moe_sum6_rowlist.spv.h"
#include "vulkan/shaders/spv/vk_topk_mask.spv.h"
#include "vulkan/shaders/spv/vk_repeat_hc.spv.h"
#include "vulkan/shaders/spv/vk_directional_steering.spv.h"
#include "vulkan/shaders/spv/vk_shared_gate_up_swiglu.spv.h"
#include "vulkan/shaders/spv/vk_sort_i32_rows_asc.spv.h"
#include "vulkan/shaders/spv/vk_indexer_qat.spv.h"
#include "vulkan/shaders/spv/vk_attn_prefill.spv.h"
#include "vulkan/shaders/spv/vk_attn_prefill_tiled.spv.h"
#include "vulkan/shaders/spv/vk_attn_prefill_cm.spv.h"
#include "vulkan/shaders/spv/vk_attn_prefill_skip.spv.h"
#include "vulkan/shaders/spv/vk_qwen_attention_indexed.spv.h"
#include "vulkan/shaders/spv/vk_qwen_attention_indexed_f16.spv.h"
#include "vulkan/shaders/spv/vk_qwen_attention_indexed_mixed.spv.h"
#include "vulkan/shaders/spv/vk_qwen_attention_indexed_gqa2.spv.h"
#include "vulkan/shaders/spv/vk_qwen_attention_indexed_pipe2.spv.h"
#include "vulkan/shaders/spv/vk_qwen_attention_indexed_online.spv.h"
#include "vulkan/shaders/spv/vk_qwen_attention_indexed_online_compact.spv.h"
#include "vulkan/shaders/spv/vk_qwen_attention_indexed_tiled_compact.spv.h"
#include "vulkan/shaders/spv/vk_qwen_attention_indexed_tiled_compact_splitk.spv.h"
#include "vulkan/shaders/spv/vk_qwen_attention_indexed_tiled_compact_splitk_reduce.spv.h"
#include "vulkan/shaders/spv/vk_qwen_attention_indexed_tiled_raw_splitk.spv.h"
#include "vulkan/shaders/spv/vk_qwen_attention_selected_kv_gather.spv.h"
#include "vulkan/shaders/spv/vk_qwen_attention_indexed_online_gqa2.spv.h"
#include "vulkan/shaders/spv/vk_qwen_attention_indexed_online_batch.spv.h"
#include "vulkan/shaders/spv/vk_qwen_attention_wmma_dense.spv.h"
#include "vulkan/shaders/spv/vk_qwen_attention_indexed_online_batch_h4.spv.h"
#include "vulkan/shaders/spv/vk_qwen_attention_indexed_hybrid.spv.h"
#include "vulkan/shaders/spv/vk_qwen_qsa_select.spv.h"
#include "vulkan/shaders/spv/vk_qwen_qsa_select_f16.spv.h"
#include "vulkan/shaders/spv/vk_qwen_qsa_select_batch.spv.h"
#include "vulkan/shaders/spv/vk_qwen_rope_multi.spv.h"
#include "vulkan/shaders/spv/vk_qwen_ple_gather_iq4_nl.spv.h"
#include "vulkan/shaders/spv/vk_comp_set_rows.spv.h"
#include "vulkan/shaders/spv/vk_comp_prefill_pool.spv.h"
#include "vulkan/shaders/spv/vk_get_rows_q8_0.spv.h"
#include "vulkan/shaders/spv/vk_get_rows_f16.spv.h"
#include "vulkan/shaders/spv/vk_get_rows_q5_k.spv.h"
#include "vulkan/shaders/spv/vk_store_raw_kv.spv.h"
#include "vulkan/shaders/spv/vk_pack_slot_rows.spv.h"
#include "vulkan/shaders/spv/vk_tp_spin.spv.h"
#include "vulkan/shaders/spv/vk_tp_arrival.spv.h"
#include "vulkan/shaders/spv/vk_rms_norm.spv.h"
#include "vulkan/shaders/spv/vk_rms_norm_wide.spv.h"
#include "vulkan/shaders/spv/vk_rms_norm_f16.spv.h"
#include "vulkan/shaders/spv/vk_add.spv.h"
#include "vulkan/shaders/spv/vk_add3.spv.h"
#include "vulkan/shaders/spv/vk_add_rms_norm_weight.spv.h"
#include "vulkan/shaders/spv/vk_swiglu.spv.h"
#include "vulkan/shaders/spv/vk_qwen_hc_silu_scale.spv.h"
#include "vulkan/shaders/spv/vk_qwen_hc_reduce.spv.h"
#include "vulkan/shaders/spv/vk_qwen_hc_reduce_rows.spv.h"
#include "vulkan/shaders/spv/vk_qwen_hc_combine.spv.h"
#include "vulkan/shaders/spv/vk_qwen_hc_combine_rows.spv.h"
#include "vulkan/shaders/spv/vk_qwen_split_q_gate.spv.h"
#include "vulkan/shaders/spv/vk_qwen_sigmoid_mul.spv.h"
#include "vulkan/shaders/spv/vk_qwen_sigmoid_scale.spv.h"
#include "vulkan/shaders/spv/vk_qwen_sigmoid_scale_rows.spv.h"
#include "vulkan/shaders/spv/vk_qwen_ple_gate_mix.spv.h"
#include "vulkan/shaders/spv/vk_qwen_ple_gate_mix_rows.spv.h"
#include "vulkan/shaders/spv/vk_qwen_f16_round.spv.h"
#include "vulkan/shaders/spv/vk_qwen_f32_to_f16.spv.h"
#include "vulkan/shaders/spv/vk_qwen_wmma_coopmat.spv.h"
#include "vulkan/shaders/spv/vk_qwen_q8_0_dequant_f16.spv.h"
#include "vulkan/shaders/spv/vk_get_row_q5_k.spv.h"
#include "vulkan/shaders/spv/vk_qwen_q8_reconstruct.spv.h"
#include "vulkan/shaders/spv/vk_qwen_q8_k_quantize.spv.h"
#include "vulkan/shaders/spv/vk_q8_k_quantize_exact.spv.h"
#include "vulkan/shaders/spv/vk_qwen_q8_0_quantize.spv.h"
#include "vulkan/shaders/spv/vk_qwen_int8_wmma_fused_q8.spv.h"
#include "vulkan/shaders/spv/vk_qwen_int8_wmma_fused_q8_compat.spv.h"
#include "vulkan/shaders/spv/vk_qwen_int8_wmma_fused_q6_k_q8_k.spv.h"
#include "vulkan/shaders/spv/vk_qwen_int8_wmma_fused_q5_k_q8_k.spv.h"
#include "vulkan/shaders/spv/vk_qwen_int8_wmma_fused_q5_k_q8_k_v2.spv.h"
#include "vulkan/shaders/spv/vk_qwen_router_select.spv.h"
#include "vulkan/shaders/spv/vk_qwen_router_select_parallel.spv.h"
#include "vulkan/shaders/spv/vk_gdn_recurrence_decode.spv.h"
#include "vulkan/shaders/spv/vk_gdn_recurrence_snap.spv.h"
#include "vulkan/shaders/spv/vk_gdn_recurrence_prefill.spv.h"
#include "vulkan/shaders/spv/vk_gdn_recurrence_prefill_col4.spv.h"
#include "vulkan/shaders/spv/vk_gdn_recurrence_rms.spv.h"
#include "vulkan/shaders/spv/vk_gdn_norm_prepass.spv.h"
#include "vulkan/shaders/spv/vk_gdn_conv_decode.spv.h"
#include "vulkan/shaders/spv/vk_gdn_conv_decode_wide.spv.h"
#include "vulkan/shaders/spv/vk_gdn_coefficients.spv.h"
#include "vulkan/shaders/spv/vk_rope_tail.spv.h"

/* The engine stores the persistent attention-compressed KV cache in F16 on
 * Apple Metal and F32 everywhere else (ds4.c: DS4_GPU_ATTN_COMP_CACHE_F16).
 * The Vulkan backend is Linux-only, but keep the mirror explicit: every
 * comp-cache consumer must use this, not a hardcoded width. */
#if defined(__APPLE__)
#define DS4_VK_COMP_CACHE_F16 1
#else
#define DS4_VK_COMP_CACHE_F16 0
#endif

static int g_initialized;

/* Multi-GPU plumbing globals (ds4_gpu_mgpu.h): the Vulkan backend is
 * single-device, but ds4.c references these symbols on non-Apple builds. */
ds4_gpu_ctx g_gpu[DS4_MAX_GPUS];
int         g_n_gpus = 1;
int         g_gpu_peer_ok[DS4_MAX_GPUS][DS4_MAX_GPUS];
static bool g_quality;
static bool g_glm_model;
static bool g_ssd_streaming;
static bool g_glm_streaming_prefill_full_layer;
static bool g_q8_cache_suppressed;
static int g_decode_fast_attention;
static int g_decode_score_vec4;
static int g_model_fd = -1;

/* Qwen-only INT8-WMMA weight cache.  Entries hold a persistent signed-int8
 * [K][N] transposed view plus the original FP16 block scales; the GGUF
 * Q8_0 artifact is never changed and no FP16 weight copy is made. */
typedef struct ds4_qwen_int8_wmma_q8_cache_entry {
    const void *model_map;
    uint64_t weight_offset;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t blocks;
    uint32_t np;
    void *b_host;
    void *b_scale_host;
    uint64_t b_bytes;
    uint64_t b_scale_bytes;
    double pack_ms;
    struct ds4_qwen_int8_wmma_q8_cache_entry *next;
} ds4_qwen_int8_wmma_q8_cache_entry;

static ds4_qwen_int8_wmma_q8_cache_entry *g_qwen_int8_wmma_q8_cache;
static uint64_t g_qwen_int8_wmma_q8_cache_bytes;
static uint32_t g_qwen_int8_wmma_q8_cache_entries;
static void ds4_vk_qwen_int8_wmma_q8_cache_cleanup(void);

/* Qwen-only Q6_K INT8-WMMA weight cache.  Q6_K's 16-value signed scales are
 * preserved as int8 and applied to each exact K=16 INT32 WMMA partial.  The
 * original 210-byte GGUF blocks remain authoritative; this is a persistent
 * integer tile view, never a FP16 materialization. */
typedef struct ds4_qwen_int8_wmma_q6_cache_entry {
    const void *model_map;
    uint64_t weight_offset;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t blocks;
    uint32_t np;
    void *b_host;
    void *scale_host;
    void *d_host;
    uint64_t b_bytes;
    uint64_t scale_bytes;
    uint64_t d_bytes;
    double pack_ms;
    struct ds4_qwen_int8_wmma_q6_cache_entry *next;
} ds4_qwen_int8_wmma_q6_cache_entry;

static ds4_qwen_int8_wmma_q6_cache_entry *g_qwen_int8_wmma_q6_cache;
static uint64_t g_qwen_int8_wmma_q6_cache_bytes;
static uint32_t g_qwen_int8_wmma_q6_cache_entries;
static void ds4_vk_qwen_int8_wmma_q6_cache_cleanup(void);

typedef struct ds4_qwen_int8_wmma_q5_cache_entry {
    const void *model_map;
    uint64_t weight_offset;
    uint32_t in_dim, out_dim, blocks, np;
    void *b_host, *scale_host, *min_host, *d_host, *dmin_host;
    uint64_t b_bytes, meta_bytes, d_bytes;
    double pack_ms;
    struct ds4_qwen_int8_wmma_q5_cache_entry *next;
} ds4_qwen_int8_wmma_q5_cache_entry;

static ds4_qwen_int8_wmma_q5_cache_entry *g_qwen_int8_wmma_q5_cache;
static uint64_t g_qwen_int8_wmma_q5_cache_bytes;
static uint32_t g_qwen_int8_wmma_q5_cache_entries;
static void ds4_vk_qwen_int8_wmma_q5_cache_cleanup(void);

/* Qwen K-family packed dot path.  It is enabled automatically only when the
 * device advertises accelerated 4x8-bit integer dot products; setting this
 * to 0 is a diagnostic escape hatch for exact scalar-vs-packed A/B runs. */
static bool qwen_vk_dp4_enabled(void) {
    const char *v = getenv("DS4_QWEN_VULKAN_DP4");
    if (v && (!strcmp(v, "0") || !strcasecmp(v, "false") ||
              !strcasecmp(v, "off")))
        return false;
    return g_vk.has_integer_dot4;
}

static bool qwen_vk_rows4_enabled(const char *env_name) {
    const char *v = getenv(env_name);
    if (v && (!strcmp(v, "0") || !strcasecmp(v, "false") ||
              !strcasecmp(v, "off")))
        return false;
    return g_vk.has_subgroup_clustered;
}

/* F1c experiment (post-freeze resume): llama mul_mat_vec-style F32 vec4 path
 * for the IQ2 rows4 kernel (vk_matvec_iq2_xs_q8_k_selected_rows4_f32.comp).
 * Default OFF; the IQ2 production default remains the int-exact staging kernel
 * (vk_matvec_iq2_xs_q8_k_selected_rows4.comp). Promotion only after the A/B
 * gates of plan_qwen.md §142.21. */
static bool qwen_vk_iq2_f32_enabled(void) {
    const char *v = getenv("DS4_QWEN_EXPERIMENTAL_IQ2_MULMATVEC_F32");
    return v && (!strcmp(v, "1") || !strcasecmp(v, "true") ||
                 !strcasecmp(v, "on"));
}

/* IQ2 Q8_K packed-activation LDS path.  Promoted after focused, final-ACO,
 * parity, and full-model gates passed; an explicit zero/false/off keeps the
 * original staging kernel available for fallback and debugging. */
static bool qwen_vk_iq2_packed_act_enabled(void) {
    const char *v = getenv("DS4_QWEN_EXPERIMENTAL_IQ2_PACKED_ACTIVATION_LDS");
    if (v && (!strcmp(v, "0") || !strcasecmp(v, "false") ||
              !strcasecmp(v, "off"))) return false;
    return true;
}

/* v2 experimental N=1 matvec family (2026-09-03, llama.cpp mul_mat_vec
 * pattern): register-only and hybrid (activation staged in LDS, ping-pong,
 * 1 barrier/block) variants for IQ2_XS/IQ4_NL selected rows4.  Default OFF;
 * IQ2 keeps the promoted int-exact staging kernel; IQ4's promoted path is
 * PACKED.  Selection is per
 * quant type and per variant:
 *   DS4_QWEN_EXPERIMENTAL_IQ2_MATVEC_REG=1
 *   DS4_QWEN_EXPERIMENTAL_IQ2_MATVEC_HYB=1
 *   DS4_QWEN_EXPERIMENTAL_IQ4_MATVEC_REG=1
 *   DS4_QWEN_EXPERIMENTAL_IQ4_MATVEC_HYB=1
 * Both variants set at once is an error (ambiguous A/B): the quant-type
 * default path is kept and a warning is printed.  Any promotion of another v2
 * variant requires
 * microbench IQ2/IQ4 N=1 and E2E decode win with parity 15480/0 and identical
 * greedy stream. */
static bool qwen_vk_matvec_v2_enabled(const char *env_name) {
    const char *v = getenv(env_name);
    return v && (!strcmp(v, "1") || !strcasecmp(v, "true") ||
                 !strcasecmp(v, "on"));
}

/* Q5 packed activation LDS is promoted after the focused and full-model
 * gates.  Keep an explicit false value as the baseline/debug escape hatch;
 * an unset value selects the production packed path. */
static bool qwen_vk_q5_packed_act_enabled(void) {
    const char *v = getenv("DS4_QWEN_EXPERIMENTAL_Q5_PACKED_ACTIVATION_LDS");
    if (v && (!strcmp(v, "0") || !strcasecmp(v, "false") ||
              !strcasecmp(v, "off")))
        return false;
    return true;
}

/* The Q5 packed-weight-word path is the promoted production continuation of
 * the packed-activation rows4 path.  Keep an explicit opt-out so the former
 * packed-activation implementation remains available for fallback/debug. */
static bool qwen_vk_q5_packed_weight_words_enabled(void) {
    const char *v = getenv("DS4_QWEN_EXPERIMENTAL_Q5_PACKED_WEIGHT_WORDS");
    if (v && (!strcmp(v, "0") || !strcasecmp(v, "false") ||
              !strcasecmp(v, "off"))) {
        return false;
    }
    return true;
}

/* Q6 packed activation LDS is promoted after the focused, final-ACO, parity,
 * and full-model gates.  Keep an explicit false value as the baseline/debug
 * escape hatch; an unset value selects the production packed path. */
static bool qwen_vk_q6_packed_act_enabled(void) {
    const char *v = getenv("DS4_QWEN_EXPERIMENTAL_Q6_PACKED_ACTIVATION_LDS");
    if (v && (!strcmp(v, "0") || !strcasecmp(v, "false") ||
              !strcasecmp(v, "off")))
        return false;
    return true;
}

/* Q6 packed weight words are promoted after the focused, final-ACO, parity,
 * safety, and full-model timing gates.  Keep an explicit opt-out so the
 * promoted packed-activation implementation remains available as a
 * fallback/debug path.  The variant changes only the native 210-byte Q6
 * ql/qh view. */
static bool qwen_vk_q6_packed_weight_words_enabled(void) {
    const char *v = getenv("DS4_QWEN_EXPERIMENTAL_Q6_PACKED_WEIGHT_WORDS");
    if (v && (!strcmp(v, "0") || !strcasecmp(v, "false") ||
              !strcasecmp(v, "off"))) {
        return false;
    }
    return true;
}

/* Item D promotion: direct Q8_K activation reads (no LDS staging or
 * barriers) with the q6 adjustment folded into the Q8_K bsum; bit-identical
 * to the packed-activation q6w kernel.  Enabled by default since 2026-09-10;
 * DS4_QWEN_Q6_DIRECT_ACT=0 restores it. */
static bool qwen_vk_q6_direct_act_enabled(void) {
    const char *v = getenv("DS4_QWEN_Q6_DIRECT_ACT");
    if (v && (strcmp(v, "0") == 0 || !strcasecmp(v, "false") ||
              !strcasecmp(v, "off")))
        return false;
    return true;
}

/* Q4_K Q8_K packed activation LDS is promoted after the focused, parity, and
 * full-model gates.  An explicit false value keeps the original rows4
 * staging kernel available as a fallback/debug path. */
static bool qwen_vk_q4_packed_act_enabled(void) {
    const char *v = getenv("DS4_QWEN_EXPERIMENTAL_Q4_PACKED_ACTIVATION_LDS");
    if (v && (!strcmp(v, "0") || !strcasecmp(v, "false") ||
              !strcasecmp(v, "off")))
        return false;
    return true;
}

static int qwen_vk_matvec_v2_pick(const char *quant_env) {
    char reg_env[96], hyb_env[96];
    snprintf(reg_env, sizeof(reg_env),
             "DS4_QWEN_EXPERIMENTAL_%s_MATVEC_REG", quant_env);
    snprintf(hyb_env, sizeof(hyb_env),
             "DS4_QWEN_EXPERIMENTAL_%s_MATVEC_HYB", quant_env);
    const bool reg = qwen_vk_matvec_v2_enabled(reg_env);
    const bool hyb = qwen_vk_matvec_v2_enabled(hyb_env);
    if (reg && hyb) {
        fprintf(stderr,
                "ds4: Qwen %s v2 matvec A/B ambiguous (%s AND %s set) — "
                "using default path\n",
                quant_env, reg_env, hyb_env);
        return 0;
    }
    return reg ? 1 : (hyb ? 2 : 0);
}

/* IQ4 rows4 pipeline experiments (2026-09-03): schedule-only PIPE2 paths,
 * the PIPE2-B transaction-width probe, the PIPE3 deeper-prefetch probe, and
 * the packed-IQ4-LDS representation probe.
 * Each path has its own selector so it cannot be confused with the older
 * register-only/hybrid v2 probes.  PACKED is now the production default; the
 * explicit CTRL selector and all other probes remain opt-in, and ambiguous
 * experiment flags fall back to PACKED. */
static bool qwen_vk_iq4_ctrl_enabled(void) {
    return qwen_vk_matvec_v2_enabled(
        "DS4_QWEN_EXPERIMENTAL_IQ4_CTRL");
}

static bool qwen_vk_iq4_pipe2_simple_enabled(void) {
    return qwen_vk_matvec_v2_enabled(
        "DS4_QWEN_EXPERIMENTAL_IQ4_PIPE2_SIMPLE");
}

static bool qwen_vk_iq4_pipe2_pingpong_enabled(void) {
    return qwen_vk_matvec_v2_enabled(
        "DS4_QWEN_EXPERIMENTAL_IQ4_PIPE2_PINGPONG");
}

static bool qwen_vk_iq4_pipe2_b_enabled(void) {
    return qwen_vk_matvec_v2_enabled(
        "DS4_QWEN_EXPERIMENTAL_IQ4_PIPE2_B");
}

static bool qwen_vk_iq4_pipe3_prefetch2_enabled(void) {
    return qwen_vk_matvec_v2_enabled(
        "DS4_QWEN_EXPERIMENTAL_IQ4_PIPE3_PREFETCH2");
}

static bool qwen_vk_iq4_packed_lds_enabled(void) {
    return qwen_vk_matvec_v2_enabled(
        "DS4_QWEN_EXPERIMENTAL_IQ4_PACKED_LDS");
}

/* P2.5b: rows4 PACKED-LDS geometry for the TP-expert pack down.  Promoted
 * after the kslice island and the pair gate; DS4_QWEN_IQ4_KSLICE_ROWS4=0
 * restores the scalar Wave32 kslice for A/B. */
static bool qwen_vk_iq4_kslice_rows4_enabled(void) {
    const char *v = getenv("DS4_QWEN_IQ4_KSLICE_ROWS4");
    if (v && (!strcmp(v, "0") || !strcasecmp(v, "false") ||
              !strcasecmp(v, "off")))
        return false;
    return true;
}

/* Final single-node IQ4 architecture probe: all Wave32 lanes contribute to
 * all four rows through K partitioning and four per-lane accumulators.  It is
 * deliberately separate from the promoted PACKED/PINGPONG representation. */
static bool qwen_vk_iq4_ksplit_enabled(void) {
    return qwen_vk_matvec_v2_enabled(
        "DS4_QWEN_EXPERIMENTAL_IQ4_KSPLIT");
}

/* The first router implementation is a correctness bridge with a lane-0
 * top-k scan.  The Wave32 reduction is now the default on a Wave32 pipeline;
 * setting this variable to 0 is a diagnostic escape for scalar A/B runs. */
static bool qwen_vk_router_parallel_enabled(void) {
    const char *v = getenv("DS4_QWEN_VULKAN_ROUTER_PARALLEL");
    if (v && (!strcmp(v, "0") || !strcasecmp(v, "false") ||
              !strcasecmp(v, "off")))
        return false;
    return g_vk.pipeline_subgroup_size == DS4_VK_WAVE32;
}

/* Same-precision router batch path.  The exact-shape, N=128 and N=512
 * authority gates passed, so it is the normal path.  An explicit false
 * value retains the original one-row-per-workgroup implementation for
 * rollback/debug comparisons. */
static bool qwen_vk_router_f32_batch_enabled(void) {
    const char *v = getenv("DS4_QWEN_EXPERIMENTAL_ROUTER_F32_BATCH");
    return !v || !v[0] ||
           (strcmp(v, "0") != 0 && strcasecmp(v, "false") != 0 &&
            strcasecmp(v, "off") != 0);
}

static bool qwen_vk_dot_rows4_enabled(const char *env_name) {
    return qwen_vk_rows4_enabled(env_name) && g_vk.has_integer_dot4;
}

/* Audit 2026-09-02: unified boolean parser (same as ds4.c) */
static bool ds4_vk_parse_bool(const char *v, bool *out) {
    if (!v || !v[0]) return false;
    if (!strcasecmp(v, "1") || !strcasecmp(v, "true") ||
        !strcasecmp(v, "on") || !strcasecmp(v, "yes") ||
        !strcasecmp(v, "y")) { if (out) *out = true; return true; }
    if (!strcasecmp(v, "0") || !strcasecmp(v, "false") ||
        !strcasecmp(v, "off") || !strcasecmp(v, "no") ||
        !strcasecmp(v, "n")) { if (out) *out = false; return true; }
    return false;
}

/* Quarantined flags: only experimental namespace has effect; legacy warns and is ignored. */
static bool ds4_vk_experimental_enabled(const char *legacy,
                                        const char *experimental) {
    const char *exp = getenv(experimental);
    if (exp) {
        bool parsed = false;
        if (ds4_vk_parse_bool(exp, &parsed)) return parsed;
        if (!strcasecmp(exp, "1")) return true;
        fprintf(stderr, "ds4: warning: %s='%s' invalid boolean; using false\n",
                experimental, exp);
        return false;
    }
    const char *leg = getenv(legacy);
    if (!leg && !strcmp(legacy, "DS4_QWEN_VULKAN_MOE_ROWLISTS"))
        leg = getenv("DS4_VK_MOE_ROWLISTS");
    if (leg) {
        fprintf(stderr,
                "ds4: warning: %s is quarantined (audit 2026-09-02); "
                "use %s=1 for A/B harness only — ignoring\n",
                legacy, experimental);
    }
    return false;
}

static ds4_gpu_tensor *g_argmax_scratch;  /* persistent scratch (see argmax) */
static ds4_gpu_tensor *g_flash_scratch;   /* flash-attn partials scratch */
static ds4_gpu_tensor *g_flash_kv_f16_scratch; /* flash-attn raw-KV f16 staging */
static uint64_t g_flash_kv_f16_bytes;
static ds4_gpu_tensor *g_topk_scratch;    /* indexer/router top-k scratch */
static uint64_t g_topk_scratch_bytes;
/* Campanha 5b: linhas comprimidas selecionadas compactadas para o decode. */
static ds4_gpu_tensor *g_attn_idx_rows;
static uint64_t g_attn_idx_rows_bytes;
static ds4_gpu_tensor *g_router_scratch;  /* router bias-add scratch */
static uint64_t g_router_scratch_bytes;
static ds4_gpu_tensor *g_attn_mask_scratch; /* indexed-attention comp mask */
static ds4_gpu_tensor *g_embed_token_scratch; /* single-token embed id */
static uint64_t g_attn_mask_scratch_bytes;
static ds4_gpu_tensor *g_rms_fold_scratch;  /* f16 norm output (rms-fold matmul) */
static uint64_t g_rms_fold_scratch_bytes;
/* P2 (AUDIT-2026-08-18 §5.1): MoE ROWLISTS v2 pre-pass scratch (expert-
 * major gather). counts/offsets are tiny (<=256+1 u32); entries >= n_pairs
 * u32x4. Allocated lazily, grown on demand, freed in ds4_gpu_cleanup. */
static ds4_gpu_tensor *g_moe_rl_counts;  /* u32 [n_owned] */
static uint64_t g_moe_rl_counts_bytes;
static ds4_gpu_tensor *g_moe_rl_offsets; /* u32 [n_owned + 1] */
static uint64_t g_moe_rl_offsets_bytes;
static ds4_gpu_tensor *g_moe_rl_entries; /* u32 [n_entries][4] */
static uint64_t g_moe_rl_entries_bytes;
/* P2 fase 2 (§6.3 v2a): sum6 rowlist scratch. down_slots holds the
 * per-entry Q2_K down partials (n_pairs * out_dim * 4, up to ~400 MB at
 * the prefill cap); entry_of is the per-(token,slot) lookup used by the
 * deterministic combine. Allocated lazily, grown on demand, freed in
 * ds4_gpu_cleanup. */
static ds4_gpu_tensor *g_moe_rl_down_slots;
static uint64_t g_moe_rl_down_slots_bytes;
static ds4_gpu_tensor *g_moe_rl_entry_of; /* u32 [n_tokens*n_expert] */
static uint64_t g_moe_rl_entry_of_bytes;
/* Campaign 2a tile scratch: expert-major tile descriptors built from the
 * rowlist offsets (vk_moe_tile_build.comp). tile_expert/tile_entry0 are
 * u32[n_tiles] with n_tiles <= n_pairs/tile_m + n_owned. Allocated
 * lazily, grown on demand, freed in ds4_gpu_cleanup. */
static ds4_gpu_tensor *g_moe_tile_expert;
static ds4_gpu_tensor *g_moe_tile_entry0;
static ds4_gpu_tensor *g_moe_tile_count;
static uint64_t g_moe_tile_expert_bytes;
/* TILE_M=8 descriptors do par (NR0=4): decode IQ2 amortizado em 8 tokens.
 * O down tile continua usando os descritores TILE_M=4. */
static ds4_gpu_tensor *g_moe_tile8_expert;
static ds4_gpu_tensor *g_moe_tile8_entry0;
static ds4_gpu_tensor *g_moe_tile8_count;
static uint64_t g_moe_tile8_bytes;
/* Campaign 5 (2026-09-21): DeepSeek Q8_K expert path scratch
 * (DS4_VK_MOE_Q8K=1). xq holds the per-token Q8_K blocks of the pair
 * input ((in_dim/256)*292 B per token); midq the per-(token,slot) Q8_K
 * blocks of the down input ((mid_dim/256)*292 B per row). Allocated
 * lazily, grown on demand, freed in ds4_gpu_cleanup. */
static ds4_gpu_tensor *g_moe_q8k_xq;
static uint64_t g_moe_q8k_xq_bytes;
static ds4_gpu_tensor *g_moe_q8k_midq;
static uint64_t g_moe_q8k_midq_bytes;
/* Rank 2 (AUDIT §8): per-entry Q2_K down partials [n_pairs][out_dim] for
 * the expert-major down tile; the deterministic combine sums them in slot
 * order (vk_moe_sum6_rowlist mode 1). */
static ds4_gpu_tensor *g_moe_q8k_down_slots;
static uint64_t g_moe_q8k_down_slots_bytes;
/* OT-6.1 (2026-09-23): atenção prefill coopmat (WMMA f16 16x16x16) —
 * scratch f16 linearizado do raw/comp (o WMMA não converte no load) e
 * contadores reais de dispatch por consumidor (dense/tiled/coopmat/skip).
 * Declarados aqui porque o cleanup os reseta; a semântica/seletor vivem
 * em ds4_vk_attn_prefill_common. */
static ds4_gpu_tensor *g_attn_cm_raw16 = NULL;
static ds4_gpu_tensor *g_attn_cm_comp16 = NULL;
static uint64_t g_attn_cm_raw16_bytes = 0;
static uint64_t g_attn_cm_comp16_bytes = 0;
static int g_attn_cm_printed = 0;
static uint64_t g_attn_prefill_disp[4]; /* 0=dense, 1=tiled, 2=cm, 3=skip */
/* A11/A01: dispatch count of the Q8_K expert pair (the path the TP A/B
 * must prove it actually ran). */
static uint64_t g_moe_q8k_dispatch_count;
/* AUDIT-2026-10-06 D01/C12: real dispatch counter of the Q4_K routed pair
 * (the final DeepSeek target).  The effective-config line is emitted once,
 * but the gate reads this counter. */
static uint64_t g_moe_q4k_dispatch_count;
/* AUDIT-2026-10-07 §8 campanha 1: real dispatch counter of the M=1 Q4_K x
 * Q8_K packed/DP4 decode path, so the parity gate can verify the M1 path
 * was actually exercised instead of the F32 fallback. */
static uint64_t g_moe_q4k_m1_dispatch_count;
/* A04: dispatch count of the dense Q8_0 coopmat kernel (prefix of a tail
 * split or a whole multiple-of-16 batch). */
static uint64_t g_q8cm_dispatch_count;
/* Rank 13: scratch do caminho cooperative-matrix f16 do dense Q8_0
 * (pesos dequantizados e ativações convertidas), compartilhado entre o
 * matvec comum e o output_a agrupado. */
static ds4_gpu_tensor *g_q8cm_wf16;
static uint64_t g_q8cm_wf16_bytes;
static ds4_gpu_tensor *g_q8cm_xf16;
static uint64_t g_q8cm_xf16_bytes;
static ds4_gpu_tensor *g_q8cm_awf16;
static uint64_t g_q8cm_awf16_bytes;
static ds4_gpu_tensor *g_q8cm_hf16;
static uint64_t g_q8cm_hf16_bytes;
/* Buffers DEDICADOS do output_a agrupado: crescer um scratch
 * compartilhado no meio do stream libera um BO ainda referenciado por
 * dispatches pendentes (GPUVM fault/ring reset, 2026-09-22).  Estes são
 * alocados 1x antes de qualquer dispatch que os leia. */
typedef struct {
    uint64_t src, dst;
    uint32_t n_blocks, pad;
} ds4_vk_q8_to_f16_args; /* 24 B — vk_q8_0_to_f16 */
typedef struct {
    uint64_t a, b, c;
    uint32_t in_dim, out_dim, n_tok, x_stride, dst_stride;
    uint32_t pad0, pad1, pad2;
} ds4_vk_q8cm_args; /* 56 B — vk_matvec_q8_0_coopmat */
/* Qwen4Exp ROWLISTS phase 1: unlike the generic DS4F list this uses unsigned
 * selected ids and a 512-entry scan. Scratch is shared by the ordered layer
 * dispatches and grown lazily with the prefill token count. */
static ds4_gpu_tensor *g_qwen_moe_rl_counts;
static ds4_gpu_tensor *g_qwen_moe_rl_offsets;
static ds4_gpu_tensor *g_qwen_moe_rl_entries;
static uint64_t g_qwen_moe_rl_entries_bytes;
static uint32_t g_qwen_moe_rl_expert_cap;
static ds4_gpu_tensor *g_qwen_moe_rl_entry_of;
static uint64_t g_qwen_moe_rl_entry_of_bytes;
static ds4_gpu_tensor *g_qwen_moe_rl_down_slots;
static uint64_t g_qwen_moe_rl_down_slots_bytes;
/* Qwen selected Q8_0 x F32 expert-major T4 tiles (AUDIT-2026-10-07 §8 #2):
 * tile descriptors derived from the rowlist offsets, ntiles <= n_pairs. */
static ds4_gpu_tensor *g_qwen_moe_t4_tile_expert;
static ds4_gpu_tensor *g_qwen_moe_t4_tile_entry0;
static ds4_gpu_tensor *g_qwen_moe_t4_tile_count;
static uint64_t g_qwen_moe_t4_tile_cap;
/* Cached CPU route plan for the final Q8_0 bridge. The plan is derived from
 * the already host-remapped selected IDs, uploaded as one exact rowlist and
 * exact T4/T8 tile list, and reused across layers/chunks. */
typedef struct {
    uint32_t *counts, *cursor, *offsets;
    uint32_t *entries, *entry_of;
    uint32_t *tile_expert, *tile_entry0;
    uint32_t expert_cap;
    uint64_t pair_cap;
} ds4_vk_qwen_q8_route_workspace;
static ds4_vk_qwen_q8_route_workspace g_qwen_q8_route_workspace;
/* Diagnostic-only IQ4 WMMA integration comparator.  When explicitly enabled,
 * the first hybrid batch keeps a second grouped producer result so the
 * entry-major down_slots contract can be compared before reduction. */
static ds4_gpu_tensor *g_qwen_iq4_wmma_debug_down_slots;
static uint64_t g_qwen_iq4_wmma_debug_down_slots_bytes;

/* P0 telemetry: explicit path selection results (audit segunda onda §6). */
static ds4_vk_path_stats g_path_stats[32];
static uint32_t g_path_nstats;
static bool g_path_table_printed;
static uint64_t g_path_last_print_token;

const char *ds4_vk_path_result_str(ds4_vk_path_result r) {
    switch (r) {
        case DS4_VK_PATH_SELECTED: return "SELECTED";
        case DS4_VK_PATH_UNSUPPORTED_TYPE: return "UNSUPPORTED_TYPE";
        case DS4_VK_PATH_BAD_SHAPE: return "BAD_SHAPE";
        case DS4_VK_PATH_BAD_SPAN: return "BAD_SPAN";
        case DS4_VK_PATH_NO_CAPABILITY: return "NO_CAPABILITY";
        case DS4_VK_PATH_PIPELINE_MISSING: return "PIPELINE_MISSING";
        case DS4_VK_PATH_DISPATCH_FAILED: return "DISPATCH_FAILED";
        case DS4_VK_PATH_FALLBACK: return "FALLBACK";
        default: return "UNKNOWN";
    }
}
void ds4_vk_path_stats_reset(void) {
    memset(g_path_stats, 0, sizeof(g_path_stats));
    g_path_nstats = 0;
    g_path_table_printed = false;
    g_path_last_print_token = 0;
}
void ds4_vk_path_stats_record(const char *family, ds4_vk_path_result r) {
    if (!family) family = "unknown";
    ds4_vk_path_stats *s = NULL;
    for (uint32_t i = 0; i < g_path_nstats; i++) if (strcmp(g_path_stats[i].family, family)==0) { s = &g_path_stats[i]; break; }
    if (!s && g_path_nstats < 32) { s = &g_path_stats[g_path_nstats++]; s->family = family; }
    if (!s) return;
    s->attempted++;
    if (r == DS4_VK_PATH_SELECTED) s->selected++;
    else s->fallback++;
    if ((int)r >=0 && (int)r < DS4_VK_PATH_COUNT) s->cause[r]++;
}
void ds4_vk_path_print_table(void) {
    if (g_path_table_printed) return;
    if (g_path_nstats==0) return;
    fprintf(stderr, "ds4: Qwen Vulkan path selection table (after first token, per family):\n");
    fprintf(stderr, "%-28s %8s %8s %8s  causes\n", "family", "attempted", "selected", "fallback");
    for (uint32_t i=0;i<g_path_nstats;i++) {
        ds4_vk_path_stats *s=&g_path_stats[i];
        fprintf(stderr, "%-28s %8llu %8llu %8llu  S:%llu U:%llu BSh:%llu BSp:%llu NC:%llu PM:%llu DF:%llu FB:%llu\n",
            s->family,
            (unsigned long long)s->attempted, (unsigned long long)s->selected, (unsigned long long)s->fallback,
            (unsigned long long)s->cause[DS4_VK_PATH_SELECTED],
            (unsigned long long)s->cause[DS4_VK_PATH_UNSUPPORTED_TYPE],
            (unsigned long long)s->cause[DS4_VK_PATH_BAD_SHAPE],
            (unsigned long long)s->cause[DS4_VK_PATH_BAD_SPAN],
            (unsigned long long)s->cause[DS4_VK_PATH_NO_CAPABILITY],
            (unsigned long long)s->cause[DS4_VK_PATH_PIPELINE_MISSING],
            (unsigned long long)s->cause[DS4_VK_PATH_DISPATCH_FAILED],
            (unsigned long long)s->cause[DS4_VK_PATH_FALLBACK]);
    }
    g_path_table_printed = true;
}
/* P4 (AUDIT-2026-08-18 §6.4): Sparse-Attention early-exit state.
 * g_attn_skip_stat = u32[2] {blocks_faced, blocks_skipped} accumulated
 * across every skip-mode dispatch; printed at cleanup (rate is uniform
 * across layers, so total/43 is the per-layer rate). Allocated lazily
 * when DS4_VK_ATTN_SKIP_TAU is set, freed in ds4_gpu_cleanup. */
static ds4_gpu_tensor *g_attn_skip_stat;
static float g_attn_skip_tau = -1.0f;  /* last tau seen by a skip dispatch */

/* DSpark support model is not TP-sharded (single copy on leader). The
 * base MoE path does TP rebasing (owned range), but DSpark's MoE must
 * run with the full 256 experts. Remember the support map to bypass TP. */
static const void *g_support_map = NULL;
static uint64_t g_support_size = 0;

int ds4_gpu_register_support_map(const void *map, uint64_t size, uint64_t bias) {
    (void)bias;
    g_support_map = map;
    g_support_size = size;
    return 1;
}

/* H2/H3: scratch tensors freed while the GPU may still use them (prefill
 * flushes per layer without waiting) would destroy driver memory under
 * in-flight work. The grow path allocates the NEW scratch first, then
 * RETIRES the old one: the free happens only at a confirmed timeline
 * point (end_commands / cleanup). The persistent scratches sum to a few
 * MB, so retiring is cheap. */
/* P1 FIX (2026-09-07): retired scratch must NEVER be freed while a command
 * buffer referencing it is still open. The old fixed 64-slot list fell back
 * to wait+free on overflow; with ~2000 top-k regrows per 2048-row batch the
 * overflow fired constantly, freeing scratch whose BDAs were already
 * recorded into the open CB (deterministic GPUVM write fault, silent: the
 * timeline signal still fires so the wait succeeds). The list is now
 * unbounded (realloc) and retire never frees or waits; frees happen only
 * at confirmed wait points via ds4_vk_retired_drain(). */
static ds4_gpu_tensor **g_retired = NULL;
static int g_n_retired = 0;
static int g_retired_cap = 0;

static void ds4_vk_retire_tensor(ds4_gpu_tensor *t) {
    if (!t) return;
    if (g_n_retired >= g_retired_cap) {
        int ncap = g_retired_cap ? g_retired_cap * 2 : 64;
        ds4_gpu_tensor **nl =
            realloc(g_retired, (size_t)ncap * sizeof(*nl));
        if (!nl) {
            /* Host OOM: leak (never free under a possibly-open CB) and
             * shout. GPU safety outranks a few KB of host memory. */
            fprintf(stderr,
                    "ds4: retired-list realloc failed; leaking %llu bytes "
                    "of scratch (GPU-safe)\n",
                    (unsigned long long)ds4_gpu_tensor_bytes(t));
            return;
        }
        g_retired = nl;
        g_retired_cap = ncap;
    }
    g_retired[g_n_retired++] = t;
}

static void ds4_vk_retired_drain(void) {
    for (int i = 0; i < g_n_retired; i++)
        ds4_gpu_tensor_free(g_retired[i]);
    g_n_retired = 0;
}

/* ------------------------------------------------------------------ */
/* init / cleanup                                                      */
/* ------------------------------------------------------------------ */

static double ds4_vk_tp_now_ms(void); /* fwd: warm-up timing */

/* First-use pipeline compilation is EXPENSIVE on this box (pair runs
 * 22-24: the first compressed-KV layer took 28-59 s to compile+execute
 * its batch — every run, growing with DVFS — blowing the arrival
 * timeout). Pre-create every pipeline at init so the compile happens
 * during the model load, NOT inside a gate's arrival window. The
 * persisted pipeline cache makes warm runs fast; the first run pays it
 * at load time. */
static const struct { const unsigned char *spv; size_t len; const char *name; } g_warm_spv[] = {
    { vk_add_spv, vk_add_spv_len, "vk_add_spv" },
    { vk_add3_spv, vk_add3_spv_len, "vk_add3_spv" },
    { vk_add_rms_norm_weight_spv, vk_add_rms_norm_weight_spv_len, "vk_add_rms_norm_weight_spv" },
    { vk_argmax_spv, vk_argmax_spv_len, "vk_argmax_spv" },
    { vk_attn_prefill_spv, vk_attn_prefill_spv_len, "vk_attn_prefill_spv" },
    { vk_attn_prefill_tiled_spv, vk_attn_prefill_tiled_spv_len, "vk_attn_prefill_tiled_spv" },
    { vk_attn_prefill_cm_spv, vk_attn_prefill_cm_spv_len, "vk_attn_prefill_cm_spv" },
    { vk_attn_prefill_skip_spv, vk_attn_prefill_skip_spv_len, "vk_attn_prefill_skip_spv" },
    { vk_qwen_attention_indexed_spv, vk_qwen_attention_indexed_spv_len, "vk_qwen_attention_indexed_spv" },
    { vk_qwen_attention_indexed_f16_spv, vk_qwen_attention_indexed_f16_spv_len, "vk_qwen_attention_indexed_f16_spv" },
    { vk_qwen_attention_indexed_mixed_spv, vk_qwen_attention_indexed_mixed_spv_len, "vk_qwen_attention_indexed_mixed_spv" },
    { vk_qwen_attention_indexed_gqa2_spv, vk_qwen_attention_indexed_gqa2_spv_len, "vk_qwen_attention_indexed_gqa2_spv" },
    { vk_qwen_attention_indexed_pipe2_spv, vk_qwen_attention_indexed_pipe2_spv_len, "vk_qwen_attention_indexed_pipe2_spv" },
    { vk_qwen_attention_indexed_online_spv, vk_qwen_attention_indexed_online_spv_len, "vk_qwen_attention_indexed_online_spv" },
    { vk_qwen_attention_indexed_online_compact_spv, vk_qwen_attention_indexed_online_compact_spv_len, "vk_qwen_attention_indexed_online_compact_spv" },
    { vk_qwen_attention_indexed_tiled_compact_spv, vk_qwen_attention_indexed_tiled_compact_spv_len, "vk_qwen_attention_indexed_tiled_compact_spv" },
    { vk_qwen_attention_indexed_tiled_compact_splitk_spv, vk_qwen_attention_indexed_tiled_compact_splitk_spv_len, "vk_qwen_attention_indexed_tiled_compact_splitk_spv" },
    { vk_qwen_attention_indexed_tiled_compact_splitk_reduce_spv, vk_qwen_attention_indexed_tiled_compact_splitk_reduce_spv_len, "vk_qwen_attention_indexed_tiled_compact_splitk_reduce_spv" },
    { vk_qwen_attention_indexed_tiled_raw_splitk_spv, vk_qwen_attention_indexed_tiled_raw_splitk_spv_len, "vk_qwen_attention_indexed_tiled_raw_splitk_spv" },
    { vk_qwen_attention_selected_kv_gather_spv, vk_qwen_attention_selected_kv_gather_spv_len, "vk_qwen_attention_selected_kv_gather_spv" },
    { vk_qwen_attention_indexed_online_gqa2_spv, vk_qwen_attention_indexed_online_gqa2_spv_len, "vk_qwen_attention_indexed_online_gqa2_spv" },
    { vk_qwen_attention_indexed_online_batch_spv, vk_qwen_attention_indexed_online_batch_spv_len, "vk_qwen_attention_indexed_online_batch_spv" },
    { vk_qwen_attention_indexed_hybrid_spv, vk_qwen_attention_indexed_hybrid_spv_len, "vk_qwen_attention_indexed_hybrid_spv" },
    { vk_qwen_qsa_select_spv, vk_qwen_qsa_select_spv_len, "vk_qwen_qsa_select_spv" },
    { vk_qwen_qsa_select_f16_spv, vk_qwen_qsa_select_f16_spv_len, "vk_qwen_qsa_select_f16_spv" },
    { vk_qwen_qsa_select_batch_spv, vk_qwen_qsa_select_batch_spv_len, "vk_qwen_qsa_select_batch_spv" },
    { vk_qwen_rope_multi_spv, vk_qwen_rope_multi_spv_len, "vk_qwen_rope_multi_spv" },
    { vk_qwen_ple_gather_iq4_nl_spv, vk_qwen_ple_gather_iq4_nl_spv_len, "vk_qwen_ple_gather_iq4_nl_spv" },
    { vk_comp_pool_spv, vk_comp_pool_spv_len, "vk_comp_pool_spv" },
    { vk_comp_pool_wide_spv, vk_comp_pool_wide_spv_len, "vk_comp_pool_wide_spv" },
    { vk_comp_prefill_pool_spv, vk_comp_prefill_pool_spv_len, "vk_comp_prefill_pool_spv" },
    { vk_comp_set_rows_spv, vk_comp_set_rows_spv_len, "vk_comp_set_rows_spv" },
    { vk_comp_shift_spv, vk_comp_shift_spv_len, "vk_comp_shift_spv" },
    { vk_comp_store_one_spv, vk_comp_store_one_spv_len, "vk_comp_store_one_spv" },
    { vk_directional_steering_spv, vk_directional_steering_spv_len, "vk_directional_steering_spv" },
    { vk_flash_attn_reduce_spv, vk_flash_attn_reduce_spv_len, "vk_flash_attn_reduce_spv" },
    { vk_flash_attn_split_spv, vk_flash_attn_split_spv_len, "vk_flash_attn_split_spv" },
    { vk_get_rows_f16_spv, vk_get_rows_f16_spv_len, "vk_get_rows_f16_spv" },
    { vk_get_rows_q8_0_spv, vk_get_rows_q8_0_spv_len, "vk_get_rows_q8_0_spv" },
    { vk_hc_expand_spv, vk_hc_expand_spv_len, "vk_hc_expand_spv" },
    { vk_hc_output_weights_spv, vk_hc_output_weights_spv_len, "vk_hc_output_weights_spv" },
    { vk_hc_rms_norm_mix_f16_spv, vk_hc_rms_norm_mix_f16_spv_len, "vk_hc_rms_norm_mix_f16_spv" },
    { vk_hc_split_sinkhorn_spv, vk_hc_split_sinkhorn_spv_len, "vk_hc_split_sinkhorn_spv" },
    { vk_hc_split_weighted_sum_spv, vk_hc_split_weighted_sum_spv_len, "vk_hc_split_weighted_sum_spv" },
    { vk_hc_split_weighted_sum_norm_spv, vk_hc_split_weighted_sum_norm_spv_len, "vk_hc_split_weighted_sum_norm_spv" },
    { vk_hc_weighted_sum_spv, vk_hc_weighted_sum_spv_len, "vk_hc_weighted_sum_spv" },
    { vk_indexer_qat_spv, vk_indexer_qat_spv_len, "vk_indexer_qat_spv" },
    { vk_indexer_score_one_spv, vk_indexer_score_one_spv_len, "vk_indexer_score_one_spv" },
    { vk_indexer_scores_batch_spv, vk_indexer_scores_batch_spv_len, "vk_indexer_scores_batch_spv" },
    { vk_kv_fp8_quantize_spv, vk_kv_fp8_quantize_spv_len, "vk_kv_fp8_quantize_spv" },
    { vk_kv_fp8_store_spv, vk_kv_fp8_store_spv_len, "vk_kv_fp8_store_spv" },
    { vk_kv_stage_f16_spv, vk_kv_stage_f16_spv_len, "vk_kv_stage_f16_spv" },
    { vk_matvec_f16_spv, vk_matvec_f16_spv_len, "vk_matvec_f16_spv" },
    { vk_matvec_f16_tiled_spv, vk_matvec_f16_tiled_spv_len, "vk_matvec_f16_tiled_spv" },
    { vk_matvec_f16x16_spv, vk_matvec_f16x16_spv_len, "vk_matvec_f16x16_spv" },
    { vk_matvec_bf16_spv, vk_matvec_bf16_spv_len, "vk_matvec_bf16_spv" },
    { vk_matvec_bf16_tiled_spv, vk_matvec_bf16_tiled_spv_len, "vk_matvec_bf16_tiled_spv" },
    { vk_qwen_iq4_nl_dequant_bf16_spv, vk_qwen_iq4_nl_dequant_bf16_spv_len, "vk_qwen_iq4_nl_dequant_bf16_spv" },
    { vk_matvec_f32_spv, vk_matvec_f32_spv_len, "vk_matvec_f32_spv" },
    { vk_matvec_f32_hc_inject_spv, vk_matvec_f32_hc_inject_spv_len, "vk_matvec_f32_hc_inject_spv" },
    { vk_matvec_f32_rows4_spv, vk_matvec_f32_rows4_spv_len, "vk_matvec_f32_rows4_spv" },
    { vk_matvec_q8_0_spv, vk_matvec_q8_0_spv_len, "vk_matvec_q8_0_spv" },
    { vk_matvec_q8_0_f32_rows2_spv, vk_matvec_q8_0_f32_rows2_spv_len, "vk_matvec_q8_0_f32_rows2_spv" },
    { vk_matvec_q8_0_tm2_spv, vk_matvec_q8_0_tm2_spv_len, "vk_matvec_q8_0_tm2_spv" },
    { vk_mtp_moe_reduce_spv, vk_mtp_moe_reduce_spv_len, "vk_mtp_moe_reduce_spv" },
    { vk_matvec_q5_k_spv, vk_matvec_q5_k_spv_len, "vk_matvec_q5_k_spv" },
    { vk_matvec_q5_k_tiled_spv, vk_matvec_q5_k_tiled_spv_len, "vk_matvec_q5_k_tiled_spv" },
    { vk_matvec_q5_k_tiled_r4_spv, vk_matvec_q5_k_tiled_r4_spv_len, "vk_matvec_q5_k_tiled_r4_spv" },
    { vk_matvec_q5_k_q8_k_spv, vk_matvec_q5_k_q8_k_spv_len, "vk_matvec_q5_k_q8_k_spv" },
    { vk_matvec_q5_k_q8_k_dp4_rows4_spv, vk_matvec_q5_k_q8_k_dp4_rows4_spv_len, "vk_matvec_q5_k_q8_k_dp4_rows4_spv" },
    { vk_matvec_q5_k_q8_k_dp4_rows4_bcast_spv, vk_matvec_q5_k_q8_k_dp4_rows4_bcast_spv_len, "vk_matvec_q5_k_q8_k_dp4_rows4_bcast_spv" },
    { vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_spv, vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_spv_len, "vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_spv" },
    { vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv, vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv_len, "vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv" },
    { vk_matvec_q5_k_q8_k_tm2_spv, vk_matvec_q5_k_q8_k_tm2_spv_len, "vk_matvec_q5_k_q8_k_tm2_spv" },
    { vk_matvec_q5_k_q8_k_dp4_rows8_packed_act_q5w_spv, vk_matvec_q5_k_q8_k_dp4_rows8_packed_act_q5w_spv_len, "vk_matvec_q5_k_q8_k_dp4_rows8_packed_act_q5w_spv" },
    { vk_matvec_q4_k_q8_k_spv, vk_matvec_q4_k_q8_k_spv_len, "vk_matvec_q4_k_q8_k_spv" },
    { vk_matvec_q4_k_q8_k_dp4_rows4_packed_act_spv, vk_matvec_q4_k_q8_k_dp4_rows4_packed_act_spv_len, "vk_matvec_q4_k_q8_k_dp4_rows4_packed_act_spv" },
    { vk_matvec_q4_k_q8_k_tiled_spv, vk_matvec_q4_k_q8_k_tiled_spv_len, "vk_matvec_q4_k_q8_k_tiled_spv" },
    { vk_matvec_q4_k_q8_k_tm2_spv, vk_matvec_q4_k_q8_k_tm2_spv_len, "vk_matvec_q4_k_q8_k_tm2_spv" },
    { vk_qwen_q4_k_q8_k_argmax_spv, vk_qwen_q4_k_q8_k_argmax_spv_len, "vk_qwen_q4_k_q8_k_argmax_spv" },
    { vk_matvec_q6_k_q8_k_spv, vk_matvec_q6_k_q8_k_spv_len, "vk_matvec_q6_k_q8_k_spv" },
    { vk_matvec_q6_k_q8_k_dp4_rows4_spv, vk_matvec_q6_k_q8_k_dp4_rows4_spv_len, "vk_matvec_q6_k_q8_k_dp4_rows4_spv" },
    { vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_spv, vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_spv_len, "vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_spv" },
    { vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w_spv, vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w_spv_len, "vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w_spv" },
    { vk_matvec_q6_k_q8_k_dp4_rows4_q6w_direct_spv, vk_matvec_q6_k_q8_k_dp4_rows4_q6w_direct_spv_len, "vk_matvec_q6_k_q8_k_dp4_rows4_q6w_direct_spv" },
    { vk_matvec_q6_k_q8_k_dp4_rows4_q6w_direct2_spv, vk_matvec_q6_k_q8_k_dp4_rows4_q6w_direct2_spv_len, "vk_matvec_q6_k_q8_k_dp4_rows4_q6w_direct2_spv" },
    { vk_matvec_q6_k_q8_k_tm2_spv, vk_matvec_q6_k_q8_k_tm2_spv_len, "vk_matvec_q6_k_q8_k_tm2_spv" },
    { vk_matvec_iq2_xs_q8_k_spv, vk_matvec_iq2_xs_q8_k_spv_len, "vk_matvec_iq2_xs_q8_k_spv" },
    { vk_matvec_iq4_nl_q8_0_spv, vk_matvec_iq4_nl_q8_0_spv_len, "vk_matvec_iq4_nl_q8_0_spv" },
    { vk_matvec_iq2_xs_q8_k_selected_spv, vk_matvec_iq2_xs_q8_k_selected_spv_len, "vk_matvec_iq2_xs_q8_k_selected_spv" },
    { vk_matvec_iq2_xs_q8_k_selected_rows4_f32_spv, vk_matvec_iq2_xs_q8_k_selected_rows4_f32_spv_len, "vk_matvec_iq2_xs_q8_k_selected_rows4_f32_spv" },
    { vk_matvec_iq2_xs_q8_k_selected_rows4_reg_spv, vk_matvec_iq2_xs_q8_k_selected_rows4_reg_spv_len, "vk_matvec_iq2_xs_q8_k_selected_rows4_reg_spv" },
    { vk_matvec_iq2_xs_q8_k_selected_rows4_hyb_spv, vk_matvec_iq2_xs_q8_k_selected_rows4_hyb_spv_len, "vk_matvec_iq2_xs_q8_k_selected_rows4_hyb_spv" },
    { vk_matvec_iq3_xxs_q8_k_selected_spv, vk_matvec_iq3_xxs_q8_k_selected_spv_len, "vk_matvec_iq3_xxs_q8_k_selected_spv" },
    { vk_matvec_iq4_nl_q8_0_selected_spv, vk_matvec_iq4_nl_q8_0_selected_spv_len, "vk_matvec_iq4_nl_q8_0_selected_spv" },
    { vk_matvec_iq4_nl_q8_0_selected_rows4_spv, vk_matvec_iq4_nl_q8_0_selected_rows4_spv_len, "vk_matvec_iq4_nl_q8_0_selected_rows4_spv" },
    { vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_spv, vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_spv_len, "vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_spv" },
    { vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_pingpong_spv, vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_pingpong_spv_len, "vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_pingpong_spv" },
    { vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_b_spv, vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_b_spv_len, "vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_b_spv" },
    { vk_matvec_iq4_nl_q8_0_selected_rows4_pipe3_spv, vk_matvec_iq4_nl_q8_0_selected_rows4_pipe3_spv_len, "vk_matvec_iq4_nl_q8_0_selected_rows4_pipe3_spv" },
    { vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv, vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv_len, "vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv" },
    { vk_matvec_iq4_nl_q8_0_selected_ksplit_rows4_spv, vk_matvec_iq4_nl_q8_0_selected_ksplit_rows4_spv_len, "vk_matvec_iq4_nl_q8_0_selected_ksplit_rows4_spv" },
    { vk_matvec_iq4_nl_q8_0_selected_rows4_reg_spv, vk_matvec_iq4_nl_q8_0_selected_rows4_reg_spv_len, "vk_matvec_iq4_nl_q8_0_selected_rows4_reg_spv" },
    { vk_matvec_iq4_nl_q8_0_selected_rows4_hyb_spv, vk_matvec_iq4_nl_q8_0_selected_rows4_hyb_spv_len, "vk_matvec_iq4_nl_q8_0_selected_rows4_hyb_spv" },
    { vk_matvec_iq4_nl_f32_selected_rows4_spv, vk_matvec_iq4_nl_f32_selected_rows4_spv_len, "vk_matvec_iq4_nl_f32_selected_rows4_spv" },
    { vk_matvec_iq4_nl_f32_selected_native_rows4_spv, vk_matvec_iq4_nl_f32_selected_native_rows4_spv_len, "vk_matvec_iq4_nl_f32_selected_native_rows4_spv" },
    { vk_matvec_iq4_nl_f32_selected_kslice_wave32_spv, vk_matvec_iq4_nl_f32_selected_kslice_wave32_spv_len, "vk_matvec_iq4_nl_f32_selected_kslice_wave32_spv" },
    { vk_matvec_iq4_nl_q8_0_selected_kslice_wave32_spv, vk_matvec_iq4_nl_q8_0_selected_kslice_wave32_spv_len, "vk_matvec_iq4_nl_q8_0_selected_kslice_wave32_spv" },
    { vk_matvec_iq4_nl_q8_0_selected_kslice_rows4_packed_spv, vk_matvec_iq4_nl_q8_0_selected_kslice_rows4_packed_spv_len, "vk_matvec_iq4_nl_q8_0_selected_kslice_rows4_packed_spv" },
    { vk_matvec_iq4_nl_f32_selected_native_rows4_q8_spv, vk_matvec_iq4_nl_f32_selected_native_rows4_q8_spv_len, "vk_matvec_iq4_nl_f32_selected_native_rows4_q8_spv" },
    { vk_qwen_moe_gather_rowlist_spv, vk_qwen_moe_gather_rowlist_spv_len, "vk_qwen_moe_gather_rowlist_spv" },
    { vk_qwen_moe_grouped_iq2_xs_spv, vk_qwen_moe_grouped_iq2_xs_spv_len, "vk_qwen_moe_grouped_iq2_xs_spv" },
    { vk_qwen_moe_grouped_iq4_nl_spv, vk_qwen_moe_grouped_iq4_nl_spv_len, "vk_qwen_moe_grouped_iq4_nl_spv" },
    { vk_qwen_moe_pair_iq2_xs_rowlist_spv, vk_qwen_moe_pair_iq2_xs_rowlist_spv_len, "vk_qwen_moe_pair_iq2_xs_rowlist_spv" },
    { vk_qwen_moe_pair_iq3_xxs_rowlist_spv, vk_qwen_moe_pair_iq3_xxs_rowlist_spv_len, "vk_qwen_moe_pair_iq3_xxs_rowlist_spv" },
    { vk_qwen_moe_down_iq4_nl_rowlist_spv, vk_qwen_moe_down_iq4_nl_rowlist_spv_len, "vk_qwen_moe_down_iq4_nl_rowlist_spv" },
    { vk_shared_gate_up_q5_k_swiglu_spv, vk_shared_gate_up_q5_k_swiglu_spv_len, "vk_shared_gate_up_q5_k_swiglu_spv" },
    { vk_shared_gate_up_q5_k_swiglu_split_weights_spv, vk_shared_gate_up_q5_k_swiglu_split_weights_spv_len, "vk_shared_gate_up_q5_k_swiglu_split_weights_spv" },
    { vk_shared_gate_up_q5_k_swiglu_batch_spv, vk_shared_gate_up_q5_k_swiglu_batch_spv_len, "vk_shared_gate_up_q5_k_swiglu_batch_spv" },
    { vk_shared_gate_up_q6_k_swiglu_spv, vk_shared_gate_up_q6_k_swiglu_spv_len, "vk_shared_gate_up_q6_k_swiglu_spv" },
    { vk_shared_gate_up_q6_k_swiglu_q6w_spv, vk_shared_gate_up_q6_k_swiglu_q6w_spv_len, "vk_shared_gate_up_q6_k_swiglu_q6w_spv" },
    { vk_shared_gate_up_q6_k_swiglu_q6w_lds_spv, vk_shared_gate_up_q6_k_swiglu_q6w_lds_spv_len, "vk_shared_gate_up_q6_k_swiglu_q6w_lds_spv" },
    { vk_matvec_q4_k_spv, vk_matvec_q4_k_spv_len, "vk_matvec_q4_k_spv" },
    { vk_matvec_q6_k_spv, vk_matvec_q6_k_spv_len, "vk_matvec_q6_k_spv" },
    { vk_matvec_q6_k_rows4_spv, vk_matvec_q6_k_rows4_spv_len, "vk_matvec_q6_k_rows4_spv" },
    { vk_matvec_q6_k_f32_tm2_spv, vk_matvec_q6_k_f32_tm2_spv_len, "vk_matvec_q6_k_f32_tm2_spv" },
    { vk_matvec_q6_k_tiled_spv, vk_matvec_q6_k_tiled_spv_len, "vk_matvec_q6_k_tiled_spv" },
    { vk_matvec_q6_k_tiled_r4_spv, vk_matvec_q6_k_tiled_r4_spv_len, "vk_matvec_q6_k_tiled_r4_spv" },
    { vk_matvec_iq4_nl_spv, vk_matvec_iq4_nl_spv_len, "vk_matvec_iq4_nl_spv" },
    { vk_matvec_iq2_xs_spv, vk_matvec_iq2_xs_spv_len, "vk_matvec_iq2_xs_spv" },
    { vk_matvec_iq3_xxs_spv, vk_matvec_iq3_xxs_spv_len, "vk_matvec_iq3_xxs_spv" },
    { vk_matvec_q8_0_groups_spv, vk_matvec_q8_0_groups_spv_len, "vk_matvec_q8_0_groups_spv" },
    { vk_matvec_q8_0_kslice_spv, vk_matvec_q8_0_kslice_spv_len, "vk_matvec_q8_0_kslice_spv" },
    { vk_matvec_q8_0_kslice_tiled_spv, vk_matvec_q8_0_kslice_tiled_spv_len, "vk_matvec_q8_0_kslice_tiled_spv" },
    { vk_matvec_q8_0_groups_tiled_spv, vk_matvec_q8_0_groups_tiled_spv_len, "vk_matvec_q8_0_groups_tiled_spv" },
    { vk_matvec_q8_0_tiled_spv, vk_matvec_q8_0_tiled_spv_len, "vk_matvec_q8_0_tiled_spv" },
    { vk_moe_pair_swiglu_spv, vk_moe_pair_swiglu_spv_len, "vk_moe_pair_swiglu_spv" },
    { vk_moe_pair_swiglu_ab_spv, vk_moe_pair_swiglu_ab_spv_len, "vk_moe_pair_swiglu_ab_spv" },
    { vk_moe_pair_swiglu_ls_spv, vk_moe_pair_swiglu_ls_spv_len, "vk_moe_pair_swiglu_ls_spv" },
    { vk_moe_pair_swiglu_ot3_spv, vk_moe_pair_swiglu_ot3_spv_len, "vk_moe_pair_swiglu_ot3_spv" },
    { vk_moe_sum6_spv, vk_moe_sum6_spv_len, "vk_moe_sum6_spv" },
    { vk_moe_sum6_ab_spv, vk_moe_sum6_ab_spv_len, "vk_moe_sum6_ab_spv" },
    { vk_moe_sum6_ls_spv, vk_moe_sum6_ls_spv_len, "vk_moe_sum6_ls_spv" },
    { vk_moe_sum6_rowlist_spv, vk_moe_sum6_rowlist_spv_len, "vk_moe_sum6_rowlist_spv" },
    { vk_qkv_norm_rope_store_spv, vk_qkv_norm_rope_store_spv_len, "vk_qkv_norm_rope_store_spv" },
    { vk_qkv_rms_norm_spv, vk_qkv_rms_norm_spv_len, "vk_qkv_rms_norm_spv" },
    { vk_repeat_hc_spv, vk_repeat_hc_spv_len, "vk_repeat_hc_spv" },
    { vk_rms_norm_spv, vk_rms_norm_spv_len, "vk_rms_norm_spv" },
    { vk_rms_norm_wide_spv, vk_rms_norm_wide_spv_len, "vk_rms_norm_wide_spv" },
    { vk_rms_norm_f16_spv, vk_rms_norm_f16_spv_len, "vk_rms_norm_f16_spv" },
    { vk_rope_tail_spv, vk_rope_tail_spv_len, "vk_rope_tail_spv" },
    { vk_router_bias_add_spv, vk_router_bias_add_spv_len, "vk_router_bias_add_spv" },
    { vk_router_finalize_spv, vk_router_finalize_spv_len, "vk_router_finalize_spv" },
    { vk_router_softplus_sqrt_spv, vk_router_softplus_sqrt_spv_len, "vk_router_softplus_sqrt_spv" },
    { vk_router_weights_spv, vk_router_weights_spv_len, "vk_router_weights_spv" },
    { vk_shared_gate_up_swiglu_spv, vk_shared_gate_up_swiglu_spv_len, "vk_shared_gate_up_swiglu_spv" },
    { vk_qwen_hc_silu_scale_spv, vk_qwen_hc_silu_scale_spv_len, "vk_qwen_hc_silu_scale_spv" },
    { vk_qwen_hc_reduce_spv, vk_qwen_hc_reduce_spv_len, "vk_qwen_hc_reduce_spv" },
    { vk_qwen_hc_combine_spv, vk_qwen_hc_combine_spv_len, "vk_qwen_hc_combine_spv" },
    { vk_qwen_split_q_gate_spv, vk_qwen_split_q_gate_spv_len, "vk_qwen_split_q_gate_spv" },
    { vk_qwen_sigmoid_mul_spv, vk_qwen_sigmoid_mul_spv_len, "vk_qwen_sigmoid_mul_spv" },
    { vk_qwen_sigmoid_scale_spv, vk_qwen_sigmoid_scale_spv_len, "vk_qwen_sigmoid_scale_spv" },
    { vk_qwen_ple_gate_mix_spv, vk_qwen_ple_gate_mix_spv_len, "vk_qwen_ple_gate_mix_spv" },
    { vk_qwen_f16_round_spv, vk_qwen_f16_round_spv_len, "vk_qwen_f16_round_spv" },
    { vk_qwen_f32_to_f16_spv, vk_qwen_f32_to_f16_spv_len, "vk_qwen_f32_to_f16_spv" },
    { vk_get_row_q5_k_spv, vk_get_row_q5_k_spv_len, "vk_get_row_q5_k_spv" },
    { vk_qwen_q8_reconstruct_spv, vk_qwen_q8_reconstruct_spv_len, "vk_qwen_q8_reconstruct_spv" },
    { vk_qwen_q8_k_quantize_spv, vk_qwen_q8_k_quantize_spv_len, "vk_qwen_q8_k_quantize_spv" },
    { vk_qwen_q8_0_quantize_spv, vk_qwen_q8_0_quantize_spv_len, "vk_qwen_q8_0_quantize_spv" },
    { vk_qwen_int8_wmma_fused_q6_k_q8_k_spv, vk_qwen_int8_wmma_fused_q6_k_q8_k_spv_len, "vk_qwen_int8_wmma_fused_q6_k_q8_k_spv" },
    { vk_qwen_int8_wmma_fused_q5_k_q8_k_spv, vk_qwen_int8_wmma_fused_q5_k_q8_k_spv_len, "vk_qwen_int8_wmma_fused_q5_k_q8_k_spv" },
    { vk_qwen_router_select_spv, vk_qwen_router_select_spv_len, "vk_qwen_router_select_spv" },
    { vk_qwen_router_select_parallel_spv, vk_qwen_router_select_parallel_spv_len, "vk_qwen_router_select_parallel_spv" },
    { vk_gdn_recurrence_decode_spv, vk_gdn_recurrence_decode_spv_len, "vk_gdn_recurrence_decode_spv" },
    { vk_gdn_recurrence_prefill_spv, vk_gdn_recurrence_prefill_spv_len, "vk_gdn_recurrence_prefill_spv" },
    { vk_gdn_recurrence_prefill_col4_spv, vk_gdn_recurrence_prefill_col4_spv_len, "vk_gdn_recurrence_prefill_col4_spv" },
    { vk_gdn_recurrence_rms_spv, vk_gdn_recurrence_rms_spv_len, "vk_gdn_recurrence_rms_spv" },
    { vk_gdn_norm_prepass_spv, vk_gdn_norm_prepass_spv_len, "vk_gdn_norm_prepass_spv" },
    { vk_gdn_conv_decode_spv, vk_gdn_conv_decode_spv_len, "vk_gdn_conv_decode_spv" },
    { vk_gdn_conv_decode_wide_spv, vk_gdn_conv_decode_wide_spv_len, "vk_gdn_conv_decode_wide_spv" },
    { vk_gdn_coefficients_spv, vk_gdn_coefficients_spv_len, "vk_gdn_coefficients_spv" },
    { vk_sort_i32_rows_asc_spv, vk_sort_i32_rows_asc_spv_len, "vk_sort_i32_rows_asc_spv" },
    { vk_store_raw_kv_spv, vk_store_raw_kv_spv_len, "vk_store_raw_kv_spv" },
    { vk_swiglu_spv, vk_swiglu_spv_len, "vk_swiglu_spv" },
    { vk_topk_block_spv, vk_topk_block_spv_len, "vk_topk_block_spv" },
    { vk_topk_mask_spv, vk_topk_mask_spv_len, "vk_topk_mask_spv" },
    { vk_topk_merge_spv, vk_topk_merge_spv_len, "vk_topk_merge_spv" },
    { vk_tp_arrival_spv, vk_tp_arrival_spv_len, "vk_tp_arrival_spv" },
    { vk_tp_spin_spv, vk_tp_spin_spv_len, "vk_tp_spin_spv" },
    { vk_pack_slot_rows_spv, vk_pack_slot_rows_spv_len, "vk_pack_slot_rows_spv" },
    { vk_matvec_q8_0_dual_spv, vk_matvec_q8_0_dual_spv_len, "vk_matvec_q8_0_dual_spv" },
    { vk_matvec_q8_0_dual_tiled_spv, vk_matvec_q8_0_dual_tiled_spv_len,
      "vk_matvec_q8_0_dual_tiled_spv" }
};
#define DS4_VK_WARM_SPV_COUNT (sizeof(g_warm_spv) / sizeof(g_warm_spv[0]))

int ds4_gpu_init(void) {
    if (g_initialized) return 1;
    if (!ds4_vk_init()) return 0;
    g_initialized = 1;
    if (getenv("DS4_VK_NO_PIPELINE_WARMUP") == NULL) {
        const double t0 = ds4_vk_tp_now_ms();
        for (uint32_t i = 0; i < DS4_VK_WARM_SPV_COUNT; i++) {
            if (!ds4_vk_pipeline_get_named(g_warm_spv[i].spv,
                                      g_warm_spv[i].len, NULL,
                                      g_warm_spv[i].name)) {
                fprintf(stderr,
                        "ds4: pipeline warm-up FAILED for shader %u\n", i);
            }
        }
        fprintf(stderr,
                "ds4: pipeline warm-up: %u pipelines in %.1f s\n",
                (unsigned)DS4_VK_WARM_SPV_COUNT,
                (ds4_vk_tp_now_ms() - t0) / 1000.0);
    }
    return 1;
}

int ds4_gpu_init_multi(const ds4_gpu_config *cfg) {
    if (cfg && cfg->n_gpus > 1) {
        fprintf(stderr, "ds4: Vulkan backend supports a single device "
                        "(multi-GPU placement requested)\n");
        return 0;
    }
    return ds4_gpu_init();
}

/* A11: defined with the attention selector below; cleanup reports and
 * resets the per-consumer dispatch counters. */
static void ds4_vk_attn_prefill_disp_report(void);

static void ds4_vk_tp_audit_csv_drain(int force);

void ds4_gpu_cleanup(void) {
    if (!g_initialized) return;
    /* Retire decode-graph captures/replays first: waits for the whole
     * timeline before freeing their command buffers, then everything
     * below can free memory without racing the GPU. */
    ds4_gpu_decode_graphs_invalidate();
    /* P1 FIX: drain any remaining retired scratch, then release the
     * (unbounded) retired list itself. */
    ds4_vk_retired_drain();
    free(g_retired);
    g_retired = NULL;
    g_retired_cap = 0;
    if (g_argmax_scratch) { ds4_gpu_tensor_free(g_argmax_scratch); g_argmax_scratch = NULL; }
    if (g_flash_scratch) { ds4_gpu_tensor_free(g_flash_scratch); g_flash_scratch = NULL; }
    if (g_flash_kv_f16_scratch) { ds4_gpu_tensor_free(g_flash_kv_f16_scratch); g_flash_kv_f16_scratch = NULL; g_flash_kv_f16_bytes = 0; }
    if (g_topk_scratch) { ds4_gpu_tensor_free(g_topk_scratch); g_topk_scratch = NULL; g_topk_scratch_bytes = 0; }
    if (g_router_scratch) { ds4_gpu_tensor_free(g_router_scratch); g_router_scratch = NULL; g_router_scratch_bytes = 0; }
    if (g_embed_token_scratch) { ds4_gpu_tensor_free(g_embed_token_scratch); g_embed_token_scratch = NULL; }
    if (g_attn_mask_scratch) { ds4_gpu_tensor_free(g_attn_mask_scratch); g_attn_mask_scratch = NULL; g_attn_mask_scratch_bytes = 0; }
    if (g_rms_fold_scratch) { ds4_gpu_tensor_free(g_rms_fold_scratch); g_rms_fold_scratch = NULL; g_rms_fold_scratch_bytes = 0; }
    if (g_moe_rl_counts) { ds4_gpu_tensor_free(g_moe_rl_counts); g_moe_rl_counts = NULL; g_moe_rl_counts_bytes = 0; }
    if (g_moe_rl_offsets) { ds4_gpu_tensor_free(g_moe_rl_offsets); g_moe_rl_offsets = NULL; g_moe_rl_offsets_bytes = 0; }
    if (g_moe_rl_entries) { ds4_gpu_tensor_free(g_moe_rl_entries); g_moe_rl_entries = NULL; g_moe_rl_entries_bytes = 0; }
    if (g_moe_rl_down_slots) { ds4_gpu_tensor_free(g_moe_rl_down_slots); g_moe_rl_down_slots = NULL; g_moe_rl_down_slots_bytes = 0; }
    if (g_moe_rl_entry_of) { ds4_gpu_tensor_free(g_moe_rl_entry_of); g_moe_rl_entry_of = NULL; g_moe_rl_entry_of_bytes = 0; }
    if (g_moe_tile_expert) { ds4_gpu_tensor_free(g_moe_tile_expert); g_moe_tile_expert = NULL; }
    if (g_moe_tile_entry0) { ds4_gpu_tensor_free(g_moe_tile_entry0); g_moe_tile_entry0 = NULL; }
    if (g_moe_tile_count) { ds4_gpu_tensor_free(g_moe_tile_count); g_moe_tile_count = NULL; g_moe_tile_expert_bytes = 0; }
    if (g_moe_tile8_expert) { ds4_gpu_tensor_free(g_moe_tile8_expert); g_moe_tile8_expert = NULL; }
    if (g_moe_tile8_entry0) { ds4_gpu_tensor_free(g_moe_tile8_entry0); g_moe_tile8_entry0 = NULL; }
    if (g_moe_tile8_count) { ds4_gpu_tensor_free(g_moe_tile8_count); g_moe_tile8_count = NULL; g_moe_tile8_bytes = 0; }
    if (g_moe_q8k_xq) { ds4_gpu_tensor_free(g_moe_q8k_xq); g_moe_q8k_xq = NULL; g_moe_q8k_xq_bytes = 0; }
    if (g_moe_q8k_midq) { ds4_gpu_tensor_free(g_moe_q8k_midq); g_moe_q8k_midq = NULL; g_moe_q8k_midq_bytes = 0; }
    if (g_moe_q8k_down_slots) { ds4_gpu_tensor_free(g_moe_q8k_down_slots); g_moe_q8k_down_slots = NULL; g_moe_q8k_down_slots_bytes = 0; }
    if (g_q8cm_wf16) { ds4_gpu_tensor_free(g_q8cm_wf16); g_q8cm_wf16 = NULL; g_q8cm_wf16_bytes = 0; }
    if (g_q8cm_xf16) { ds4_gpu_tensor_free(g_q8cm_xf16); g_q8cm_xf16 = NULL; g_q8cm_xf16_bytes = 0; }
    if (g_q8cm_awf16) { ds4_gpu_tensor_free(g_q8cm_awf16); g_q8cm_awf16 = NULL; g_q8cm_awf16_bytes = 0; }
    if (g_q8cm_hf16) { ds4_gpu_tensor_free(g_q8cm_hf16); g_q8cm_hf16 = NULL; g_q8cm_hf16_bytes = 0; }
    if (g_qwen_moe_rl_counts) { ds4_gpu_tensor_free(g_qwen_moe_rl_counts); g_qwen_moe_rl_counts = NULL; }
    if (g_qwen_moe_rl_offsets) { ds4_gpu_tensor_free(g_qwen_moe_rl_offsets); g_qwen_moe_rl_offsets = NULL; }
    if (g_qwen_moe_rl_entries) { ds4_gpu_tensor_free(g_qwen_moe_rl_entries); g_qwen_moe_rl_entries = NULL; g_qwen_moe_rl_entries_bytes = 0; }
    if (g_qwen_moe_rl_entry_of) { ds4_gpu_tensor_free(g_qwen_moe_rl_entry_of); g_qwen_moe_rl_entry_of = NULL; g_qwen_moe_rl_entry_of_bytes = 0; }
    if (g_qwen_moe_rl_down_slots) { ds4_gpu_tensor_free(g_qwen_moe_rl_down_slots); g_qwen_moe_rl_down_slots = NULL; g_qwen_moe_rl_down_slots_bytes = 0; }
    if (g_qwen_moe_t4_tile_expert) { ds4_gpu_tensor_free(g_qwen_moe_t4_tile_expert); g_qwen_moe_t4_tile_expert = NULL; }
    if (g_qwen_moe_t4_tile_entry0) { ds4_gpu_tensor_free(g_qwen_moe_t4_tile_entry0); g_qwen_moe_t4_tile_entry0 = NULL; }
    if (g_qwen_moe_t4_tile_count) { ds4_gpu_tensor_free(g_qwen_moe_t4_tile_count); g_qwen_moe_t4_tile_count = NULL; }
    g_qwen_moe_t4_tile_cap = 0;
    free(g_qwen_q8_route_workspace.counts);
    free(g_qwen_q8_route_workspace.cursor);
    free(g_qwen_q8_route_workspace.offsets);
    free(g_qwen_q8_route_workspace.entries);
    free(g_qwen_q8_route_workspace.entry_of);
    free(g_qwen_q8_route_workspace.tile_expert);
    free(g_qwen_q8_route_workspace.tile_entry0);
    memset(&g_qwen_q8_route_workspace, 0,
           sizeof(g_qwen_q8_route_workspace));
    if (g_qwen_iq4_wmma_debug_down_slots) { ds4_gpu_tensor_free(g_qwen_iq4_wmma_debug_down_slots); g_qwen_iq4_wmma_debug_down_slots = NULL; g_qwen_iq4_wmma_debug_down_slots_bytes = 0; }
    g_qwen_moe_rl_expert_cap = 0;
    /* P4: report the accumulated sparse-attention skip rate (only when the
     * skip kernel ran). Reads the coherent scratch after the timeline
     * drain above. */
    if (g_attn_skip_stat) {
        if (g_attn_skip_tau > 0.0f) {
            uint32_t st[2] = { 0, 0 };
            ds4_gpu_tensor_read(g_attn_skip_stat, 0, st, sizeof(st));
            fprintf(stderr,
                    "ds4: attn sparse-exit (tau=%g): blocks=%u skipped=%u "
                    "skip_rate=%.1f%%\n",
                    g_attn_skip_tau, st[0], st[1],
                    st[0] ? 100.0 * (double)st[1] / (double)st[0] : 0.0);
        }
        ds4_gpu_tensor_free(g_attn_skip_stat);
        g_attn_skip_stat = NULL;
    }
    ds4_vk_qwen_int8_wmma_q8_cache_cleanup();
    ds4_vk_qwen_int8_wmma_q6_cache_cleanup();
    ds4_vk_qwen_int8_wmma_q5_cache_cleanup();
    /* A08: the CM attention scratch is process-static; without this reset
     * an init -> use -> cleanup -> init cycle would hand stale pointers /
     * capacities to the selector (the span registry is gone, so the
     * address may resolve to another allocation).  Retire + drain before
     * the spans are released. */
    if (g_attn_cm_raw16) { ds4_vk_retire_tensor(g_attn_cm_raw16); g_attn_cm_raw16 = NULL; }
    if (g_attn_cm_comp16) { ds4_vk_retire_tensor(g_attn_cm_comp16); g_attn_cm_comp16 = NULL; }
    g_attn_cm_raw16_bytes = 0;
    g_attn_cm_comp16_bytes = 0;
    g_attn_cm_printed = 0;
    ds4_vk_attn_prefill_disp_report();
    ds4_gpu_attn_prefill_dispatch_counts_reset();
    /* Campanha 3: fecha o CSV de gates (drain forçado: o device e o query
     * pool ainda estao vivos).  Inerte sem DS4_QWEN_GATE_AUDIT_CSV. */
    ds4_vk_tp_audit_csv_drain(1);
    ds4_vk_retired_drain();
    ds4_vk_spans_release();
    ds4_vk_shutdown();
    g_initialized = 0;
}

int ds4_gpu_set_current_device(int logical_tier) {
    (void)logical_tier;
    return 0; /* single device */
}
int ds4_gpu_set_current_device_fenced(int logical_tier) {
    (void)logical_tier;
    return 0;
}

/* ------------------------------------------------------------------ */
/* settings                                                            */
/* ------------------------------------------------------------------ */

void ds4_gpu_set_quality(bool quality) { g_quality = quality; }
void ds4_gpu_set_glm_model(bool enabled) { g_glm_model = enabled; }
void ds4_gpu_set_ssd_streaming(bool enabled) { g_ssd_streaming = enabled; }
void ds4_gpu_set_glm_streaming_prefill_full_layer(bool enabled) {
    g_glm_streaming_prefill_full_layer = enabled;
}
void ds4_gpu_set_decode_pipeline_fast_lookup(int enabled) {
    g_decode_fast_attention = enabled;
}
int ds4_gpu_set_decode_fast_attention(int enabled) {
    g_decode_fast_attention = enabled;
    return 0;
}
int ds4_gpu_set_decode_score_vec4(int enabled) {
    g_decode_score_vec4 = enabled;
    return 0;
}
int ds4_gpu_q8_cache_suppressed(void) { return g_q8_cache_suppressed; }
void ds4_gpu_set_q8_cache_suppressed(int suppressed) { g_q8_cache_suppressed = suppressed; }
void ds4_gpu_release_q8_f16_cache(void) {}
void ds4_gpu_enable_q8_dequant_gemm(void) {}
int ds4_gpu_should_use_managed_kv_cache(uint64_t kv_cache_bytes,
                                        uint64_t context_bytes) {
    (void)kv_cache_bytes; (void)context_bytes;
    return 0; /* UMA: host memory is the GPU memory; no separate managed pool */
}
uint64_t ds4_gpu_recommended_working_set_size(void) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return g_vk.device_local_bytes + g_vk.host_visible_bytes;
}
void ds4_gpu_set_glm_mtp_verify_mode(bool enabled) { (void)enabled; }
void ds4_gpu_model_residency_skip(int skip) { (void)skip; }

/* ------------------------------------------------------------------ */
/* Tensor-parallel per-layer gates (Phase 6; port of ds4_metal.m's TP  */
/* machinery, mapped to Vulkan primitives).                            */
/*                                                                    */
/* Arrival (GPU -> service thread):                                   */
/*   - flag mode (default): the gate encoder records vkCmdFillBuffer  */
/*     of the seq into the slab's GPU flag word (HOST_COHERENT), and  */
/*     the service thread spin-reads it — ~1-3 us wake vs 10-20 for   */
/*     event polling (Metal A/B 2026-07-06). The in-CB barrier orders */
/*     the flag store after the partial-output kernels.               */
/*   - event mode (DS4_TP_EVENT_GATES=1 or session-batch mode):       */
/*     vkCmdSignalSemaphore on a dedicated arrival timeline; the      */
/*     service thread host-waits (vkWaitSemaphores).                  */
/* Release (service thread -> GPU): the exchange callback runs on the */
/*   service thread, then vkSignalSemaphore on a release timeline;    */
/*   the gate encoder records vkCmdWaitSemaphores before the combine. */
/* Big gates (prefill): arrival ALWAYS through the batch arrival      */
/*   timeline (a flag write carries no payload-visibility guarantee   */
/*   once the GPU keeps running past the kick — Metal comment,        */
/*   measured stale rows); release through the batch release          */
/*   timeline. Row and batch gates have SEPARATE seq spaces and       */
/*   release timelines so a small batch release can never satisfy a   */
/*   wait armed against a larger row seq.                             */
/* ------------------------------------------------------------------ */

typedef struct ds4_vk_tp_audit {
    uint32_t layer;
    uint32_t gate;
    uint32_t rows;
    uint64_t seq;
    uint64_t bytes;
    double t[DS4_TP_AUDIT_PHASE_COUNT];
    uint64_t vk_queue_submit_calls;
    uint64_t vk_end_cb_calls;
    uint64_t vk_begin_cb_calls;
    uint64_t vk_get_counter_calls;
    uint64_t vk_wait_semaphore_calls;
    uint64_t vk_signal_semaphore_calls;
    double producer_end_ms;
    double producer_submit_ms;
    double producer_wait_ms;
    double merge_end_ms;
    double merge_submit_ms;
    double merge_wait_ms;
    double arrival_counter_ms;
    double arrival_wait_semaphore_ms;
    double release_counter_ms;
    uint32_t gpu_ts_id;
    double gpu_producer_ms;
    double gpu_merge_ms;
    double gpu_exposed_ms;
    /* E4d deferred finalize: in the async-merge path the engine returns
     * from the exchange before the service thread finishes the transport,
     * so printing at ds4_gpu_tp_audit_finish would lose T4..T11 (the old
     * synchronous assumption).  The record is parked until the service
     * thread marks transport_done, then flushed by the next gate. */
    int transport_done;
    int engine_done;
    int gpu_ts_valid;
    int active;
} ds4_vk_tp_audit;

static double ds4_vk_tp_now_ms(void);

typedef struct {
    uint32_t layer;
    uint32_t gate;
    uint32_t rows;         /* 0 = row gate; >0 = verify-block batch gate */
    uint64_t seq;
    uint64_t arrival_tl;   /* stream-ordered: the pre-gate batch's timeline
                              signal (the GPU reached the gate) */
    uint64_t signal_tl;    /* the value the service thread signals after
                              the exchange (the combine batch waits on it) */
    const void *big_out;   /* prefill big gates: bounce tensors */
    void *big_in;
    uint64_t big_bytes;
    uint64_t route_digest;
    uint64_t proposal_id;
    ds4_vk_tp_audit *audit;
} ds4_vk_tp_request;

enum { DS4_VK_TP_QUEUE = 1024 };

/* Per-layer gate ids (mirror of ds4_tp.h): the prefill ATTENTION big
 * gate (gate 0) and the FFN big gate (gate 1) of the same layer. With
 * stream-ordered gates each kick ends its own batch, so the gates can
 * never alias. */
#define DS4_TP_GATE_ATTN 0u
#define DS4_TP_GATE_FFN 1u

/* Expert-ownership split parameters for the routed kernels. World 1 means
 * TP is not bound; world 2 assigns each rank one contiguous expert range
 * (configurable via ds4_gpu_tp_set_expert_split, Phase 6.2). */
static int32_t g_tp_split_rank;
static int32_t g_tp_split_world = 1;
static int32_t g_tp_expert_percent;   /* leader's % of expert ids; 0 = 50/50 */
static int32_t g_tp_session_batch_mode;

static uint64_t g_tp_seq;
static uint64_t g_tp_batch_seq;
/* Metadata is written by the encoder immediately before a gate kick and is
 * copied into the queued request.  The service thread publishes the copied
 * values while invoking the transport callback, so an asynchronously queued
 * later layer cannot overwrite the identity of an earlier gate. */
static uint64_t g_tp_pending_route_digest;
static uint64_t g_tp_pending_proposal_id;
static uint64_t g_tp_request_route_digest;
static uint64_t g_tp_request_proposal_id;

static ds4_gpu_tp_exchange_fn g_tp_exchange_fn;
static ds4_gpu_tp_batch_exchange_fn g_tp_batch_exchange_fn;
static ds4_gpu_tp_big_exchange_fn g_tp_big_exchange_fn;
static void *g_tp_exchange_ud;
static pthread_t g_tp_thread;
static int g_tp_thread_running;
static int g_tp_shutdown;
static int g_tp_failed_flag;
static pthread_mutex_t g_tp_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_tp_cond = PTHREAD_COND_INITIALIZER;
static ds4_vk_tp_request g_tp_queue[DS4_VK_TP_QUEUE];
static uint32_t g_tp_queue_head;
static uint32_t g_tp_queue_count;

static uint64_t g_tp_stat_gates;
static double g_tp_stat_gpu_wait_ms;
static double g_tp_stat_exchange_ms;

/* One Qwen gate is strictly serialized on the engine thread: the producer
 * kick, the merge submit and the next layer cannot overlap.  The transport
 * service thread writes the middle phases through this same record.  A
 * mutex makes the diagnostic data race-free without adding any work when
 * DS4_QWEN_GATE_AUDIT is unset. */
static pthread_mutex_t g_tp_audit_mutex = PTHREAD_MUTEX_INITIALIZER;
static ds4_vk_tp_audit *g_tp_audit_current;
static ds4_vk_tp_audit *g_tp_audit_pending;
/* Phase 1b: the service thread binds the dequeued record here while the
 * transport is running, so the fast-ring marks (stamped from ds4_tp.c via
 * the weak callback) always land on THIS gate even if the engine thread has
 * already opened the audit record of a later gate. */
static _Thread_local ds4_vk_tp_audit *g_tp_audit_tls;
/* Records whose engine side finished before the service side; flushed by a
 * later gate (or at teardown).  Small fixed ring: allocation happens at
 * most once per gate. */
/* Campanha 3: o engine grava o token inteiro (~86 gates) muito antes do
 * service thread, que e limitado pelo GPU/transporte; o parque precisa
 * segurar um token inteiro + folga, senao os ultimos gates do token sao
 * descartados (medido: 22 gates/token perdidos com 64). */
#define DS4_VK_TP_AUDIT_PARK 256
static ds4_vk_tp_audit *g_tp_audit_parked[DS4_VK_TP_AUDIT_PARK];
static unsigned g_tp_audit_parked_n;
/* The routed-expert producer is recorded before big_gate creates the host
 * audit record. Keep its GPU query id in this short-lived handoff so the
 * producer timestamps cover the actual expert dispatches, not just the final
 * command-buffer tail. */
static uint32_t g_tp_audit_prepared_gpu_id;

static int ds4_vk_tp_audit_env(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("DS4_QWEN_GATE_AUDIT");
        const char *g = getenv("DS4_QWEN_GATE_GPU_TS");
        v = (e && e[0] && strcmp(e, "0") != 0) ||
            (g && g[0] && strcmp(g, "0") != 0);
    }
    return v;
}

int ds4_gpu_tp_audit_enabled(void) { return ds4_vk_tp_audit_env(); }

static double ds4_vk_tp_audit_now_ms(void) {
    return ds4_vk_tp_now_ms();
}

static void ds4_vk_tp_audit_flush_ready(void);

static void ds4_vk_tp_audit_set(ds4_vk_tp_audit *a,
                                ds4_tp_audit_phase phase) {
    if (!a || phase >= DS4_TP_AUDIT_PHASE_COUNT) return;
    pthread_mutex_lock(&g_tp_audit_mutex);
    if (a->t[phase] == 0.0) a->t[phase] = ds4_vk_tp_audit_now_ms();
    pthread_mutex_unlock(&g_tp_audit_mutex);
}

/* R2 cumulative summary.  Filled by ds4_vk_tp_audit_print_and_free when a
 * gate record is complete; read by the MTP verify transaction.  Guarded by
 * g_tp_audit_mutex, which is already held in the audit path. */
static ds4_tp_audit_summary g_tp_audit_summary;
/* Engine-internal sub-spans not published through phase_ms: T0->T1 is the
 * producer recording + vkEndCommandBuffer, T2->T3 the kick submit. */
static double g_tp_audit_summary_engine_rec_ms;
static double g_tp_audit_summary_submit_ms;
/* GPU timestamp queries are recorded but only resolvable after the GPU has
 * executed the merge command buffer.  audit_finish runs on the engine
 * thread before that, so ids are parked here and drained by summary_flush
 * (after the verify band's readbacks, when the GPU is idle). */
#define DS4_VK_TP_GPU_PENDING 16384u
static uint32_t g_tp_gpu_pending[DS4_VK_TP_GPU_PENDING];
static unsigned g_tp_gpu_pending_n;

static void ds4_vk_tp_gpu_pending_drain(void) {
    unsigned w = 0;
    for (unsigned i = 0; i < g_tp_gpu_pending_n; i++) {
        const uint32_t id = g_tp_gpu_pending[i];
        double producer = 0.0, merge = 0.0, exposed = 0.0;
        if (ds4_vk_gate_ts_read_ex(id, &producer, &merge, &exposed)) {
            g_tp_audit_summary.gpu_ts_valid++;
            g_tp_audit_summary.gpu_producer_ms += producer;
            g_tp_audit_summary.gpu_merge_ms += merge;
            g_tp_audit_summary.gpu_exposed_ms += exposed;
        } else {
            g_tp_gpu_pending[w++] = id;
        }
    }
    g_tp_gpu_pending_n = w;
}

static void ds4_vk_tp_audit_summary_add(const ds4_vk_tp_audit *a) {
    if (!a) return;
    const double *t = a->t;
#define QWEN_AUDIT_IVL(lo_, hi_) \
    ((t[lo_] > 0.0 && t[hi_] > 0.0 && t[hi_] >= t[lo_]) \
         ? t[hi_] - t[lo_] : 0.0)
    g_tp_audit_summary.gates++;
    g_tp_audit_summary_engine_rec_ms +=
        QWEN_AUDIT_IVL(DS4_TP_AUDIT_T0_ENTER, DS4_TP_AUDIT_T1_PRODUCER_END);
    g_tp_audit_summary_submit_ms +=
        QWEN_AUDIT_IVL(DS4_TP_AUDIT_T2_PRODUCER_SUBMIT_BEGIN,
                       DS4_TP_AUDIT_T3_PRODUCER_SUBMIT_RETURN);
    g_tp_audit_summary.engine_rec_ms = g_tp_audit_summary_engine_rec_ms;
    g_tp_audit_summary.submit_ms = g_tp_audit_summary_submit_ms;
    g_tp_audit_summary.queue_ms +=
        QWEN_AUDIT_IVL(DS4_TP_AUDIT_T3_PRODUCER_SUBMIT_RETURN,
                       DS4_TP_AUDIT_T4_PRODUCER_WAIT_BEGIN);
    g_tp_audit_summary.arrival_ms +=
        QWEN_AUDIT_IVL(DS4_TP_AUDIT_T4_PRODUCER_WAIT_BEGIN,
                       DS4_TP_AUDIT_T5_PRODUCER_COMPLETE);
    g_tp_audit_summary.transport_ms +=
        QWEN_AUDIT_IVL(DS4_TP_AUDIT_T7_TRANSPORT_PREPARE,
                       DS4_TP_AUDIT_T11_REMOTE_READY);
    const double staging_fast =
        QWEN_AUDIT_IVL(DS4_TP_AUDIT_T7A_FAST_ENTRY,
                       DS4_TP_AUDIT_T7C_STAGE_READY);
    g_tp_audit_summary.staging_ms +=
        staging_fast > 0.0 ? staging_fast
                           : QWEN_AUDIT_IVL(
                                 DS4_TP_AUDIT_T7_TRANSPORT_PREPARE,
                                 DS4_TP_AUDIT_T8_TRANSPORT_POST);
    g_tp_audit_summary.post_ms +=
        QWEN_AUDIT_IVL(DS4_TP_AUDIT_T8_TRANSPORT_POST,
                       DS4_TP_AUDIT_T9_TRANSPORT_LOCAL_COMPLETE);
    const double peer_fast =
        QWEN_AUDIT_IVL(DS4_TP_AUDIT_T9B_SEND_CQ,
                       DS4_TP_AUDIT_T10_PEER_COMPLETE);
    g_tp_audit_summary.peer_ms +=
        peer_fast > 0.0 ? peer_fast
                        : QWEN_AUDIT_IVL(
                              DS4_TP_AUDIT_T9_TRANSPORT_LOCAL_COMPLETE,
                              DS4_TP_AUDIT_T10_PEER_COMPLETE);
    g_tp_audit_summary.copy_ms +=
        QWEN_AUDIT_IVL(DS4_TP_AUDIT_T10_PEER_COMPLETE,
                       DS4_TP_AUDIT_T10B_COPY_OUT_DONE);
    g_tp_audit_summary.release_ms +=
        QWEN_AUDIT_IVL(DS4_TP_AUDIT_T11_REMOTE_READY,
                       DS4_TP_AUDIT_T11A_RELEASE_SIGNAL);
    for (uint32_t p = 0; p + 1u < DS4_TP_AUDIT_PHASE_COUNT; p++)
        g_tp_audit_summary.phase_ms[p] +=
            QWEN_AUDIT_IVL(p, p + 1u);
#undef QWEN_AUDIT_IVL
}

void ds4_gpu_tp_audit_summary_reset(void) {
    pthread_mutex_lock(&g_tp_audit_mutex);
    memset(&g_tp_audit_summary, 0, sizeof(g_tp_audit_summary));
    g_tp_audit_summary_engine_rec_ms = 0.0;
    g_tp_audit_summary_submit_ms = 0.0;
    g_tp_gpu_pending_n = 0;
    pthread_mutex_unlock(&g_tp_audit_mutex);
}

void ds4_gpu_tp_audit_summary_get(ds4_tp_audit_summary *out) {
    if (!out) return;
    pthread_mutex_lock(&g_tp_audit_mutex);
    ds4_vk_tp_gpu_pending_drain();
    *out = g_tp_audit_summary;
    pthread_mutex_unlock(&g_tp_audit_mutex);
}

void ds4_gpu_tp_audit_summary_flush(void) {
    if (!ds4_vk_tp_audit_env()) return;
    ds4_vk_tp_audit_flush_ready();
    pthread_mutex_lock(&g_tp_audit_mutex);
    ds4_vk_tp_gpu_pending_drain();
    pthread_mutex_unlock(&g_tp_audit_mutex);
}

void ds4_gpu_tp_audit_begin(uint32_t layer, uint32_t gate,
                            uint32_t rows, uint64_t bytes) {
    if (!ds4_vk_tp_audit_env()) return;
    ds4_vk_tp_audit_flush_ready();
    ds4_vk_tp_audit *a = calloc(1, sizeof(*a));
    if (!a) return;
    a->layer = layer;
    a->gate = gate;
    a->rows = rows;
    a->bytes = bytes;
    a->active = 1;
    pthread_mutex_lock(&g_tp_audit_mutex);
    a->gpu_ts_id = g_tp_audit_prepared_gpu_id;
    g_tp_audit_prepared_gpu_id = 0;
    pthread_mutex_unlock(&g_tp_audit_mutex);
    if (!a->gpu_ts_id && getenv("DS4_QWEN_GATE_GPU_TS"))
        a->gpu_ts_id = ds4_vk_gate_ts_begin();
    pthread_mutex_lock(&g_tp_audit_mutex);
    g_tp_audit_current = a;
    g_tp_audit_pending = a;
    pthread_mutex_unlock(&g_tp_audit_mutex);
    ds4_vk_tp_audit_set(a, DS4_TP_AUDIT_T0_ENTER);
}

void ds4_gpu_tp_audit_gpu_prepare(void) {
    if (!ds4_vk_tp_audit_env() || !getenv("DS4_QWEN_GATE_GPU_TS")) return;
    pthread_mutex_lock(&g_tp_audit_mutex);
    /* R2: in the M-row verify band every row calls prepare for the same
     * gate; keep the first slot so PRODUCER_BEGIN brackets the whole
     * per-band routed producer instead of only the last row. */
    if (g_tp_audit_prepared_gpu_id) {
        pthread_mutex_unlock(&g_tp_audit_mutex);
        return;
    }
    const uint32_t id = ds4_vk_gate_ts_begin();
    if (!id) {
        pthread_mutex_unlock(&g_tp_audit_mutex);
        return;
    }
    g_tp_audit_prepared_gpu_id = id;
    pthread_mutex_unlock(&g_tp_audit_mutex);
}

void ds4_gpu_tp_audit_gpu_mark_prepared(uint32_t point) {
    if (!ds4_vk_tp_audit_env()) return;
    pthread_mutex_lock(&g_tp_audit_mutex);
    const uint32_t id = g_tp_audit_prepared_gpu_id;
    pthread_mutex_unlock(&g_tp_audit_mutex);
    if (id) ds4_vk_gate_ts_mark(id, ds4_vk_target_cb(), point);
}

void ds4_gpu_tp_audit_mark(ds4_tp_audit_phase phase) {
    if (!ds4_vk_tp_audit_env()) return;
    pthread_mutex_lock(&g_tp_audit_mutex);
    ds4_vk_tp_audit *a = g_tp_audit_tls ? g_tp_audit_tls : g_tp_audit_current;
    if (a && phase < DS4_TP_AUDIT_PHASE_COUNT && a->t[phase] == 0.0)
        a->t[phase] = ds4_vk_tp_audit_now_ms();
    pthread_mutex_unlock(&g_tp_audit_mutex);
}

void ds4_gpu_tp_audit_mark_at(ds4_tp_audit_phase phase, double ms) {
    if (!ds4_vk_tp_audit_env() || ms <= 0.0) return;
    pthread_mutex_lock(&g_tp_audit_mutex);
    ds4_vk_tp_audit *a = g_tp_audit_tls ? g_tp_audit_tls : g_tp_audit_current;
    if (a && phase < DS4_TP_AUDIT_PHASE_COUNT && a->t[phase] == 0.0)
        a->t[phase] = ms;
    pthread_mutex_unlock(&g_tp_audit_mutex);
}

static void ds4_vk_tp_audit_op(ds4_vk_tp_audit *a, const char *op,
                               double elapsed_ms) {
    (void)op;
    if (!a) return;
    pthread_mutex_lock(&g_tp_audit_mutex);
    if (strcmp(op, "queue_submit") == 0) a->vk_queue_submit_calls++;
    else if (strcmp(op, "end_cb") == 0) a->vk_end_cb_calls++;
    else if (strcmp(op, "begin_cb") == 0) a->vk_begin_cb_calls++;
    else if (strcmp(op, "get_counter") == 0) {
        a->vk_get_counter_calls++;
        a->arrival_counter_ms += elapsed_ms;
    } else if (strcmp(op, "wait_semaphore") == 0) {
        a->vk_wait_semaphore_calls++;
        a->arrival_wait_semaphore_ms += elapsed_ms;
    } else if (strcmp(op, "signal_semaphore") == 0) {
        a->vk_signal_semaphore_calls++;
        a->release_counter_ms += elapsed_ms;
    } else if (strcmp(op, "merge_wait") == 0) {
        a->merge_wait_ms += elapsed_ms;
    }
    pthread_mutex_unlock(&g_tp_audit_mutex);
}

void ds4_gpu_tp_audit_vk_op(const char *op, double elapsed_ms) {
    if (!ds4_vk_tp_audit_env() || !op) return;
    pthread_mutex_lock(&g_tp_audit_mutex);
    ds4_vk_tp_audit *a = g_tp_audit_current;
    pthread_mutex_unlock(&g_tp_audit_mutex);
    ds4_vk_tp_audit_op(a, op, elapsed_ms);
}

void ds4_gpu_tp_audit_gpu_mark(uint32_t point) {
    if (!ds4_vk_tp_audit_env()) return;
    pthread_mutex_lock(&g_tp_audit_mutex);
    ds4_vk_tp_audit *a = g_tp_audit_current;
    const uint32_t id = a ? a->gpu_ts_id : 0;
    pthread_mutex_unlock(&g_tp_audit_mutex);
    if (id) ds4_vk_gate_ts_mark(id, ds4_vk_target_cb(), point);
}

static void ds4_vk_tp_audit_print_and_free(ds4_vk_tp_audit *a, int ok);
static void ds4_vk_tp_audit_csv_drain(int force);

/* Print and free every parked record whose transport side is complete.
 * Called from the engine thread at audit_begin (and once at teardown). */
static void ds4_vk_tp_audit_flush_ready(void) {
    ds4_vk_tp_audit_csv_drain(0);
    pthread_mutex_lock(&g_tp_audit_mutex);
    for (unsigned i = 0; i < g_tp_audit_parked_n; ) {
        ds4_vk_tp_audit *a = g_tp_audit_parked[i];
        if (a && a->transport_done && a->engine_done) {
            for (unsigned j = i; j + 1u < g_tp_audit_parked_n; j++)
                g_tp_audit_parked[j] = g_tp_audit_parked[j + 1u];
            g_tp_audit_parked_n--;
            g_tp_audit_parked[g_tp_audit_parked_n] = NULL;
            pthread_mutex_unlock(&g_tp_audit_mutex);
            ds4_vk_tp_audit_print_and_free(a, 1);
            pthread_mutex_lock(&g_tp_audit_mutex);
            i = 0;
            continue;
        }
        i++;
    }
    pthread_mutex_unlock(&g_tp_audit_mutex);
}

/* Service-thread completion: the transport marks are final.  The record is
 * printed here only if the engine side already finished; otherwise the next
 * flush_ready picks it up. */
static void ds4_vk_tp_audit_service_done(ds4_vk_tp_audit *a) {
    if (!a) return;
    pthread_mutex_lock(&g_tp_audit_mutex);
    a->transport_done = 1;
    pthread_mutex_unlock(&g_tp_audit_mutex);
}

/* Campanha 3: modo de baixa perturbacao.  O print por gate (dezenas de
 * doubles) roda no thread do engine entre gates; DS4_QWEN_GATE_AUDIT_QUIET=1
 * mantem a acumulacao (summary + CSV) e suprime o fprintf grande.
 * DS4_QWEN_GATE_AUDIT_CSV=<path> grava uma linha compacta por gate para
 * analise p50/p95 por fase, separando ATTN/FFN. */
static int ds4_vk_tp_audit_quiet(void) {
    static int cached = -1;
    if (cached < 0) cached = getenv("DS4_QWEN_GATE_AUDIT_QUIET") ? 1 : 0;
    return cached;
}

static FILE *ds4_vk_tp_audit_csv(void) {
    static FILE *fp;
    static int tried;
    if (!tried) {
        tried = 1;
        const char *path = getenv("DS4_QWEN_GATE_AUDIT_CSV");
        if (path && path[0]) {
            fp = fopen(path, "w");
            if (fp) {
                static char buf[1 << 16];
                setvbuf(fp, buf, _IOFBF, sizeof(buf));
                fprintf(fp, "rank,layer,gate,rows,seq,ok,gpu_valid,"
                            "gpu_producer_ms,gpu_merge_ms,gpu_exposed_ms,"
                            "arrival_counter_ms,wait_sem_ms,merge_wait_ms,"
                            "release_counter_ms");
                for (int i = 0; i < DS4_TP_AUDIT_PHASE_COUNT; i++)
                    fprintf(fp, ",T%d", i);
                fprintf(fp, "\n");
            } else {
                fprintf(stderr, "ds4: gate audit CSV open failed: %s\n",
                        path);
            }
        }
    }
    return fp;
}

static void ds4_vk_tp_audit_csv_write(const ds4_vk_tp_audit *a, int ok) {
    FILE *fp = ds4_vk_tp_audit_csv();
    if (!fp) return;
    fprintf(fp, "%d,%u,%u,%u,%llu,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f",
            g_tp_split_rank, a->layer, a->gate, a->rows,
            (unsigned long long)a->seq, ok, a->gpu_ts_valid,
            a->gpu_producer_ms, a->gpu_merge_ms, a->gpu_exposed_ms,
            a->arrival_counter_ms, a->arrival_wait_semaphore_ms,
            a->merge_wait_ms, a->release_counter_ms);
    for (int i = 0; i < DS4_TP_AUDIT_PHASE_COUNT; i++)
        fprintf(fp, ",%.4f", a->t[i]);
    fprintf(fp, "\n");
}

/* Campanha 3: os timestamps de GPU de um gate so ficam legiveis depois que
 * o batch do consumidor executa; com CSV configurado o recorde completo e
 * parqueado e o CSV e escrito no drain (a cada audit_begin e no cleanup).
 * O print do Qwen nao muda. */
#define DS4_VK_TP_AUDIT_CSV_PARK 4096
static struct { ds4_vk_tp_audit *a; int ok; } g_tp_audit_csv_park[DS4_VK_TP_AUDIT_CSV_PARK];
static unsigned g_tp_audit_csv_park_n;

static void ds4_vk_tp_audit_csv_drain(int force) {
    if (!ds4_vk_tp_audit_csv()) return;
    pthread_mutex_lock(&g_tp_audit_mutex);
    for (unsigned i = 0; i < g_tp_audit_csv_park_n; ) {
        ds4_vk_tp_audit *a = g_tp_audit_csv_park[i].a;
        const int ok = g_tp_audit_csv_park[i].ok;
        if (a && a->gpu_ts_id && !force) {
            double prod = 0.0, merge = 0.0, exposed = 0.0;
            if (!ds4_vk_gate_ts_read_ex(a->gpu_ts_id, &prod, &merge,
                                        &exposed)) {
                i++;   /* batch do consumidor ainda nao executou */
                continue;
            }
            a->gpu_ts_valid = 1;
            a->gpu_producer_ms = prod;
            a->gpu_merge_ms = merge;
            a->gpu_exposed_ms = exposed;
        } else if (a && a->gpu_ts_id && force) {
            double prod = 0.0, merge = 0.0, exposed = 0.0;
            if (ds4_vk_gate_ts_read_ex(a->gpu_ts_id, &prod, &merge,
                                       &exposed)) {
                a->gpu_ts_valid = 1;
                a->gpu_producer_ms = prod;
                a->gpu_merge_ms = merge;
                a->gpu_exposed_ms = exposed;
            }
        }
        for (unsigned j = i; j + 1u < g_tp_audit_csv_park_n; j++)
            g_tp_audit_csv_park[j] = g_tp_audit_csv_park[j + 1u];
        g_tp_audit_csv_park_n--;
        g_tp_audit_csv_park[g_tp_audit_csv_park_n].a = NULL;
        if (a) ds4_vk_tp_audit_csv_write(a, ok);
        free(a);
    }
    pthread_mutex_unlock(&g_tp_audit_mutex);
}

static void ds4_vk_tp_audit_print_and_free(ds4_vk_tp_audit *a, int ok) {
    if (!a) return;
    pthread_mutex_lock(&g_tp_audit_mutex);
    const double *t = a->t;
    ds4_vk_tp_audit_summary_add(a);
    if (ds4_vk_tp_audit_quiet()) {
        int parked = 0;
        if (ds4_vk_tp_audit_csv()) {
            /* CSV por gate: adia a escrita ate os timestamps de GPU ficarem
             * legiveis (drain no proximo audit_begin / cleanup). */
            if (g_tp_audit_csv_park_n < DS4_VK_TP_AUDIT_CSV_PARK) {
                g_tp_audit_csv_park[g_tp_audit_csv_park_n].a = a;
                g_tp_audit_csv_park[g_tp_audit_csv_park_n].ok = ok;
                g_tp_audit_csv_park_n++;
                parked = 1;
            } else {
                ds4_vk_tp_audit_csv_write(a, ok);
            }
        }
        if (g_tp_audit_current == a) g_tp_audit_current = NULL;
        if (g_tp_audit_pending == a) g_tp_audit_pending = NULL;
        pthread_mutex_unlock(&g_tp_audit_mutex);
        if (!parked) free(a);
        return;
    }
    fprintf(stderr,
            "ds4: qwen-gate-audit rank=%d layer=%u gate=%u rows=%u seq=%llu "
            "bytes=%llu ok=%d "
            "T0=%.3f T1=%.3f T2=%.3f T3=%.3f T4=%.3f T5=%.3f "
            "T6=%.3f T7=%.3f T8=%.3f T9=%.3f T10=%.3f T11=%.3f "
            "T12=%.3f T13=%.3f T14=%.3f T15=%.3f T16=%.3f T17=%.3f "
            "T18=%.3f T19=%.3f T20=%.3f "
            "T9B=%.3f T10B=%.3f T11A=%.3f "
            "T7A=%.3f T7B=%.3f T7C=%.3f T10C=%.3f "
            "vk_submit=%llu vk_end=%llu vk_begin=%llu vk_counter=%llu "
            "vk_wait=%llu vk_signal=%llu arrival_counter_ms=%.3f "
            "wait_sem_ms=%.3f merge_wait_ms=%.3f release_signal_ms=%.3f "
            "gpu_ts=%d gpu_producer_ms=%.4f gpu_merge_ms=%.4f "
            "gpu_exposed_ms=%.4f\n",
            g_tp_split_rank, a->layer, a->gate, a->rows,
            (unsigned long long)a->seq, (unsigned long long)a->bytes, ok,
            t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9],
            t[10], t[11], t[12], t[13], t[14], t[15], t[16], t[17],
            t[18], t[19], t[20], t[21], t[22], t[23], t[24], t[25], t[26],
            t[27],
            (unsigned long long)a->vk_queue_submit_calls,
            (unsigned long long)a->vk_end_cb_calls,
            (unsigned long long)a->vk_begin_cb_calls,
            (unsigned long long)a->vk_get_counter_calls,
            (unsigned long long)a->vk_wait_semaphore_calls,
            (unsigned long long)a->vk_signal_semaphore_calls,
            a->arrival_counter_ms, a->arrival_wait_semaphore_ms,
            a->merge_wait_ms, a->release_counter_ms, a->gpu_ts_valid,
            a->gpu_producer_ms, a->gpu_merge_ms, a->gpu_exposed_ms);
    if (g_tp_audit_current == a) g_tp_audit_current = NULL;
    if (g_tp_audit_pending == a) g_tp_audit_pending = NULL;
    int parked = 0;
    if (ds4_vk_tp_audit_csv()) {
        if (g_tp_audit_csv_park_n < DS4_VK_TP_AUDIT_CSV_PARK) {
            g_tp_audit_csv_park[g_tp_audit_csv_park_n].a = a;
            g_tp_audit_csv_park[g_tp_audit_csv_park_n].ok = ok;
            g_tp_audit_csv_park_n++;
            parked = 1;
        } else {
            ds4_vk_tp_audit_csv_write(a, ok);
        }
    }
    pthread_mutex_unlock(&g_tp_audit_mutex);
    if (!parked) free(a);
}

void ds4_gpu_tp_audit_finish(int ok) {
    if (!ds4_vk_tp_audit_env()) return;
    pthread_mutex_lock(&g_tp_audit_mutex);
    ds4_vk_tp_audit *a = g_tp_audit_current;
    pthread_mutex_unlock(&g_tp_audit_mutex);
    if (!a) return;
    ds4_vk_tp_audit_set(a, DS4_TP_AUDIT_T20_EXIT);
    pthread_mutex_lock(&g_tp_audit_mutex);
    if (a->gpu_ts_id && g_tp_gpu_pending_n < DS4_VK_TP_GPU_PENDING)
        g_tp_gpu_pending[g_tp_gpu_pending_n++] = a->gpu_ts_id;
    if (g_tp_audit_current == a) g_tp_audit_current = NULL;
    if (g_tp_audit_pending == a) g_tp_audit_pending = NULL;
    a->engine_done = 1;
    const int ready = a->transport_done;
    if (!ready && g_tp_audit_parked_n < DS4_VK_TP_AUDIT_PARK)
        g_tp_audit_parked[g_tp_audit_parked_n++] = a;
    pthread_mutex_unlock(&g_tp_audit_mutex);
    if (ready) ds4_vk_tp_audit_print_and_free(a, ok);
    else ds4_vk_tp_audit_flush_ready();
}

void ds4_gpu_tp_audit_arm_merge_begin(void) {
    if (!ds4_vk_tp_audit_env()) return;
    pthread_mutex_lock(&g_tp_audit_mutex);
    ds4_vk_tp_audit *a = g_tp_audit_current;
    const uint32_t id = a ? a->gpu_ts_id : 0;
    pthread_mutex_unlock(&g_tp_audit_mutex);
    if (id) ds4_vk_gate_ts_arm_merge_begin(id);
}

static double ds4_vk_tp_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}
/* B9 (AUDIT-2026-08-15-fase6): the engine's trace clock is now_sec() in
 * ds4.c, which uses the SAME CLOCK_MONOTONIC — no skew is possible
 * between the two trace streams. The run-15 "6 ms inversions" (release
 * line printed after the engine's end_done) were NOT clock drift: the
 * GPU spin exited on the arrival value aliased into its release word
 * (runs 14-15 shared-word layout) and the exchange finished 6 ms later.
 * Per-gate slots (B5) remove that aliasing; both trace families stay on
 * CLOCK_MONOTONIC seconds. */

/* GPU-side release wait: a spin wave on the release word (the Vulkan 1.4
 * core removed in-CB timeline semaphore commands; see vk_tp_spin.comp).
 * The bound is a PROBE count: each plain-load probe is ~3 ns (measured in
 * the run-10 fix and the pair runs), so 12e9 probes ≈ 36-42 s < 60 s
 * watchdog with margin; covers the arrival timeout (30 s) + the exchange
 * deadline (35 s) + margin. (18.3e9 probes measured ~57-64 s wall on the
 * pair — the probes run at ~3.5 ns under load — and the full-bound spin
 * then straddled the 60 s watchdog, device-losting the next submit,
 * run 20.) NOT a shader-clock cycle
 * count: clockARB() on this RADV is non-monotonic (test_vk_clock: a
 * wrapped 2^64-545301 delta over 25 s), so a cycle bound fired at random
 * times — pair run 18: spins exited 5 s before their releases (the
 * batches "completed" early and the engine raced ahead) and the local
 * test exited a 55 s bound in 0.2 ms. The run-10 "probes are ~3 ns"
 * lesson stands: the old 6.9M-probe bound expired in ~20 ms because the
 * count was too small, not because probe counting is wrong. */
/* ---- stream-ordered TP gates (AUDIT-2026-08-15 pair runs 19-21) ----
 * The gate synchronization is carried ENTIRELY by the timeline semaphore
 * (the same one the engine uses for end_commands — the driver handles
 * every CPU<->GPU ordering; there are NO flags, NO spin waves, NO cache-
 * line coherence games — three different CPU<->GPU flag-visibility
 * failure modes in three pair runs killed the old design):
 *
 *   kick    : submits the pre-gate batch WITHOUT waiting. The batch's
 *             timeline signal IS the arrival marker (the GPU reached the
 *             gate; the partials are complete and CPU-visible). The
 *             request carries {arrival_tl, signal_tl} (the value plan in
 *             vk_setup.c: ds4_vk_gate_kick / ds4_vk_gate_planned_signal).
 *   service : vkWaitSemaphores(arrival_tl, 30 s timeout) — driver-
 *             mediated, no polling; then the wire exchange; then
 *             vkSignalSemaphore(signal_tl) — the combine side unblocks.
 *   wait    : no-op. The NEXT submit (the batch with the combine kernels)
 *             waits on the group's last signal_tl (pWaitSemaphoreValues
 *             attached in ds4_vk_submit_cb) and signals above it; the
 *             queue order covers every later batch.
 *   failure : the service thread still signals signal_tl (a never-
 *             signaled wait value would block the GPU queue into the
 *             amdgpu watchdog); the engine's ds4_gpu_tp_failed() check
 *             drops the combine batch before it runs on stale partials.
 */

static int ds4_vk_tp_world_is_two(void) {
    return g_tp_split_world == 2;
}

/* Etapa 4.2 (AUDIT-2026-09-23): dense Q8 coopmat no par TP.  O gate de
 * 2026-09-22 existia por um ring reset atribuído ao addressing do shard;
 * a qualificação de 2026-09-23 mostrou que o crash era o free imediato do
 * scratch (já corrigido com retire) e que o caminho roda no par sem
 * faults.  Medições: F1024 65/35 66,17/66,19 -> 73,32/73,00 t/s (+10,8%),
 * chunk 512 54,44 -> 63,02 (+15,8%, com output_a CM); frontier argmax
 * idêntico/top8 8/8 (rms 0,40) e trajetória 12/16 com 1ª divergência em
 * margem 0,04 (near-tie da classe f16 já aceita).  PROMOVIDO default ON;
 * kill switch DS4_VK_Q8_COOPMAT_TP=0 (o global DS4_VK_Q8_COOPMAT=0 também
 * desliga). */
static int ds4_vk_q8_coopmat_tp_ok(void) {
    if (!ds4_vk_tp_world_is_two()) return 1;
    const char *env = getenv("DS4_VK_Q8_COOPMAT_TP");
    return !(env && env[0] == '0' && env[1] == '\0');
}

/* Owned contiguous routed-expert range for this rank. Rank 0 owns the
 * lower expert_percent% of expert ids (default 50/50); rank 1 owns the
 * remainder. Both ranks must configure the same percent (validated in the
 * tp hello). Kernels index experts from the owned blob base, so the host
 * also rebases offsets by first_expert * expert_bytes. */
static void ds4_vk_tp_expert_range(uint32_t n_total_expert,
                                   uint32_t *first_expert,
                                   uint32_t *n_expert) {
    *first_expert = 0;
    *n_expert = n_total_expert;
    if (g_tp_split_world != 2) return;
    uint32_t low_experts = n_total_expert / 2u;
    if (g_tp_expert_percent > 0 && g_tp_expert_percent < 100) {
        low_experts = (uint32_t)(((uint64_t)n_total_expert *
                                  (uint32_t)g_tp_expert_percent) / 100u);
        if (low_experts == 0) low_experts = 1u;
        if (low_experts >= n_total_expert) low_experts = n_total_expert - 1u;
    }
    if (g_tp_split_rank == 1) {
        *first_expert = low_experts;
        *n_expert = n_total_expert - low_experts;
    } else {
        *n_expert = low_experts;
    }
}

void ds4_gpu_tp_get_expert_range(uint32_t n_total_experts,
                                 uint32_t *first_expert,
                                 uint32_t *n_expert) {
    if (!first_expert || !n_expert || n_total_experts == 0) return;
    ds4_vk_tp_expert_range(n_total_experts, first_expert, n_expert);
}

int ds4_gpu_tp_is_active(void) {
    return g_tp_thread_running != 0;
}

int ds4_gpu_tp_rank(void) {
    return g_tp_thread_running != 0 ? (int)g_tp_split_rank : 0;
}

void ds4_gpu_tp_set_gate_metadata(uint64_t route_digest,
                                  uint64_t proposal_id) {
    g_tp_pending_route_digest = route_digest;
    g_tp_pending_proposal_id = proposal_id;
}

uint64_t ds4_gpu_tp_gate_route_digest(void) {
    return g_tp_request_route_digest;
}

uint64_t ds4_gpu_tp_gate_proposal_id(void) {
    return g_tp_request_proposal_id;
}

void ds4_gpu_tp_set_expert_split(int leader_percent) {
    g_tp_expert_percent = (leader_percent > 0 && leader_percent < 100)
                              ? leader_percent
                              : 0;
}

void ds4_gpu_tp_set_session_batch_mode(int enabled) {
    g_tp_session_batch_mode = enabled ? 1 : 0;
}

void ds4_gpu_tp_suspend_expert_sharding(int suspend) {
    if (!g_tp_thread_running) return;
    g_tp_split_world = suspend ? 1 : 2;
}

void ds4_gpu_tp_set_attn_head_split(int enabled) { (void)enabled; }

void ds4_gpu_tp_keepalive_pause(int paused) { (void)paused; }

void ds4_gpu_tp_set_batch_exchange(ds4_gpu_tp_batch_exchange_fn fn) {
    g_tp_batch_exchange_fn = fn;
}

void ds4_gpu_tp_set_big_exchange(ds4_gpu_tp_big_exchange_fn fn) {
    g_tp_big_exchange_fn = fn;
}

int ds4_gpu_tp_failed(void) {
    return g_tp_failed_flag;
}

/* AUDIT-2026-08-17 (F4): the service thread consulted DS4_TP_GATE_TRACE
 * TWICE and DS4_TP_GATE_PROFILE once PER GATE — getenv is a linear
 * environ scan (µs each). Cached once per process, like the transport's
 * own caches. */
static int ds4_vk_tp_gate_trace(void) {
    static int v = -1;
    if (v < 0) v = getenv("DS4_TP_GATE_TRACE") != NULL;
    return v;
}
static int ds4_vk_tp_gate_profile(void) {
    static int v = -1;
    if (v < 0) v = getenv("DS4_TP_GATE_PROFILE") != NULL;
    return v;
}

static int ds4_vk_tp_audit_no_network(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("DS4_TP_AUDIT_NO_NETWORK");
        v = e && e[0] && strcmp(e, "0") != 0;
        if (v)
            fprintf(stderr,
                    "ds4: INVALID correctness diagnostic: "
                    "DS4_TP_AUDIT_NO_NETWORK=1 keeps the real Qwen gate "
                    "boundary but removes transport and peer wait\n");
    }
    return v;
}

static void *ds4_vk_tp_service_thread(void *arg) {
    (void)arg;
    const int service_trace = getenv("DS4_TP_SERVICE_TRACE") != NULL;
    struct timespec service_cpu_start = {0};
    struct rusage service_ru_start = {0};
    if (service_trace) {
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &service_cpu_start);
        getrusage(RUSAGE_THREAD, &service_ru_start);
    }
    /* Optional diagnostic isolation for the Qwen TP service thread.  The
     * default path is byte-for-byte unchanged (no environment variable, no
     * affinity call), and DeepSeek never selects this experiment.  A
     * process-level taskset can keep the model/control threads on a separate
     * mask while this thread is moved to the requested physical CPU. */
    const char *cpu_env = getenv("DS4_TP_SERVICE_CPU");
    if (cpu_env && cpu_env[0]) {
        char *end = NULL;
        const long cpu = strtol(cpu_env, &end, 10);
        if (end != cpu_env && *end == '\0' && cpu >= 0 && cpu < CPU_SETSIZE) {
            cpu_set_t mask;
            CPU_ZERO(&mask);
            CPU_SET((int)cpu, &mask);
            const int rc = pthread_setaffinity_np(pthread_self(),
                                                   sizeof(mask), &mask);
            fprintf(stderr,
                    "ds4: TP service affinity diagnostic tid=%ld cpu=%ld "
                    "rc=%d current_cpu=%d\n",
                    (long)syscall(SYS_gettid), cpu, rc, sched_getcpu());
        } else {
            fprintf(stderr, "ds4: invalid DS4_TP_SERVICE_CPU=%s\n", cpu_env);
        }
    }
    if (service_trace) {
        fprintf(stderr,
                "ds4: TP service trace tid=%ld cpu=%d\n",
                (long)syscall(SYS_gettid), sched_getcpu());
    }
    const bool profile = ds4_vk_tp_gate_profile() != 0;
    /* Arrival deadline: how long the GPU may take to reach the gate (the
     * batch-A timeline signal). Driver-mediated wait; must cover the
     * first-use PIPELINE COMPILATION of a layer's new kernels (pair run
     * 22: the first compressed-KV layer took ~28 s to compile+execute its
     * batch A, blowing the 30 s default; the second run is warm) and stay
     * below the amdgpu watchdog (60 s), so a wedged GPU aborts the run
     * cleanly instead of device-losting the next submit. 60 s: the
     * stall is the FIRST-TOUCH of the node's newly reached model pages
     * (run 25: the leader's layer-10 took 55.8 s while the GPU kernels
     * themselves ran in 24 ms; run 26 crossed layer 10 — the pages were
     * resident). A wedge abort at 60 s equals the watchdog (the CS gets
     * cancelled either way); the exchange deadline (58 s) stays below. */
    double arr_timeout = 60.0;
    const char *arr_env = getenv("DS4_VK_TP_ARRIVAL_TIMEOUT");
    if (arr_env) arr_timeout = (double)atoi(arr_env);
    while (1) {
        pthread_mutex_lock(&g_tp_mutex);
        while (g_tp_queue_count == 0 && !g_tp_shutdown)
            pthread_cond_wait(&g_tp_cond, &g_tp_mutex);
        if (g_tp_shutdown && g_tp_queue_count == 0) {
            pthread_mutex_unlock(&g_tp_mutex);
            break;
        }
        ds4_vk_tp_request req = g_tp_queue[g_tp_queue_head];
        g_tp_queue_head = (g_tp_queue_head + 1) % DS4_VK_TP_QUEUE;
        g_tp_queue_count--;
        pthread_mutex_unlock(&g_tp_mutex);

        const double t0 = ds4_vk_tp_now_ms();
        if (req.audit) ds4_vk_tp_audit_set(req.audit, DS4_TP_AUDIT_T4_PRODUCER_WAIT_BEGIN);
        /* Stream-ordered arrival: wait for the pre-gate batch's timeline
         * signal. Driver-mediated — no polling, no clflush, no coherence
         * games (pair runs 19-21). */
        int arrived = 0;
        if (req.arrival_tl != 0)
            arrived = ds4_vk_timeline_host_wait_timeout(
                req.arrival_tl, (uint64_t)(arr_timeout * 1e9));
        if (!arrived && !g_tp_shutdown) {
            if (!g_tp_failed_flag)
                fprintf(stderr,
                        "ds4: TP gate arrival timeout (layer %u gate %u "
                        "seq %llu tl %llu) — local GPU never reached the "
                        "gate\n",
                        req.layer, req.gate, (unsigned long long)req.seq,
                        (unsigned long long)req.arrival_tl);
            g_tp_failed_flag = 1;
        }
        const double t1 = ds4_vk_tp_now_ms();
        if (req.audit) ds4_vk_tp_audit_set(req.audit, DS4_TP_AUDIT_T5_PRODUCER_COMPLETE);
        if (ds4_vk_tp_gate_trace())
            fprintf(stderr,
                    "ds4: tp gate trace t=%.3f rank=%d layer=%u gate=%u "
                    "rows=%u seq=%llu big=%llu arrival_wait=%.1fms\n",
                    ds4_vk_tp_now_ms() / 1000.0, g_tp_split_rank, req.layer,
                    req.gate,
                    req.rows, (unsigned long long)req.seq,
                    (unsigned long long)req.big_bytes, t1 - t0);
        int ok = 0;
        if (arrived && !g_tp_shutdown && !g_tp_failed_flag) {
            if (req.audit) ds4_vk_tp_audit_set(req.audit, DS4_TP_AUDIT_T6_SOURCE_VISIBLE);
            if (req.audit) ds4_vk_tp_audit_set(req.audit, DS4_TP_AUDIT_T7_TRANSPORT_PREPARE);
            if (ds4_vk_tp_audit_no_network()) {
                /* Preserve the actual producer submit, service-thread
                 * arrival, release signal and merge submit.  Only the
                 * network callback and peer wait are removed. */
                if (req.audit) {
                    ds4_vk_tp_audit_set(req.audit, DS4_TP_AUDIT_T8_TRANSPORT_POST);
                    ds4_vk_tp_audit_set(req.audit, DS4_TP_AUDIT_T9_TRANSPORT_LOCAL_COMPLETE);
                    ds4_vk_tp_audit_set(req.audit, DS4_TP_AUDIT_T10_PEER_COMPLETE);
                }
                ok = 1;
            } else {
                g_tp_request_route_digest = req.route_digest;
                g_tp_request_proposal_id = req.proposal_id;
                g_tp_audit_tls = req.audit;
                if (req.big_bytes > 0) {
                    if (g_tp_big_exchange_fn)
                        ok = g_tp_big_exchange_fn(g_tp_exchange_ud, req.layer,
                                                  req.seq, req.big_out,
                                                  req.big_in, req.big_bytes);
                } else if (req.rows > 0) {
                    if (g_tp_batch_exchange_fn)
                        ok = g_tp_batch_exchange_fn(g_tp_exchange_ud, req.layer,
                                                    req.rows, req.seq);
                } else if (g_tp_exchange_fn) {
                    ok = g_tp_exchange_fn(g_tp_exchange_ud, req.layer, req.gate,
                                          req.seq);
                }
                g_tp_audit_tls = NULL;
                g_tp_request_route_digest = 0;
                g_tp_request_proposal_id = 0;
            }
            if (req.audit) ds4_vk_tp_audit_set(req.audit, DS4_TP_AUDIT_T11_REMOTE_READY);
        }
        if (!ok && !g_tp_shutdown) {
            if (!g_tp_failed_flag)
                fprintf(stderr,
                        "ds4: TP gate exchange failed (layer %u gate %u seq "
                        "%llu)\n",
                        req.layer, req.gate, (unsigned long long)req.seq);
            g_tp_failed_flag = 1;
        }
        /* Signal the combine side ALWAYS (success or failure): the next
         * submit waits on this value — a never-signaled wait would block
         * the GPU queue into the amdgpu watchdog. On failure the engine's
         * ds4_gpu_tp_failed() check drops the combine batch before it can
         * run on stale partials (AUDIT 3.1). */
        if (req.signal_tl != 0 && !g_tp_shutdown) {
            /* AUDIT-2026-09-21 S4: a failed host signal leaves the consumer
             * waiting on the timeline until the device-lost watchdog.  Fail
             * the run instead of hanging silently. */
            if (!ds4_vk_timeline_signal_host(req.signal_tl)) {
                if (!g_tp_failed_flag)
                    fprintf(stderr,
                            "ds4: TP gate host signal %llu failed — the "
                            "consumer wait would never release\n",
                            (unsigned long long)req.signal_tl);
                g_tp_failed_flag = 1;
            }
        }
        /* T11A closes the release leg (T11 -> signal).  service_done must
         * stay AFTER this mark: it publishes the record for printing, and
         * the TLS marks above must never race a free. */
        if (req.audit)
            ds4_vk_tp_audit_set(req.audit, DS4_TP_AUDIT_T11A_RELEASE_SIGNAL);
        if (req.audit) ds4_vk_tp_audit_service_done(req.audit);
        if (ds4_vk_tp_gate_trace())
            fprintf(stderr,
                    "ds4: tp gate trace t=%.3f rank=%d layer=%u seq=%llu "
                    "exchange=%.1fms ok=%d failed_flag=%d signal_tl=%llu\n",
                    ds4_vk_tp_now_ms() / 1000.0, g_tp_split_rank, req.layer,
                    (unsigned long long)req.seq, ds4_vk_tp_now_ms() - t1,
                    ok, g_tp_failed_flag,
                    (unsigned long long)req.signal_tl);
        if (profile) {
            g_tp_stat_gpu_wait_ms += t1 - t0;
            g_tp_stat_exchange_ms += ds4_vk_tp_now_ms() - t1;
            if (++g_tp_stat_gates % 860 == 0) {
                fprintf(stderr,
                        "ds4: TP gates %llu: avg gpu-wait %.1f us, avg "
                        "exchange %.1f us\n",
                        (unsigned long long)g_tp_stat_gates,
                        g_tp_stat_gpu_wait_ms / (double)g_tp_stat_gates * 1000.0,
                        g_tp_stat_exchange_ms / (double)g_tp_stat_gates * 1000.0);
            }
        }
    }
    if (service_trace) {
        struct timespec cpu_end;
        struct rusage ru_end;
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu_end);
        getrusage(RUSAGE_THREAD, &ru_end);
        const double cpu_ms =
            (double)(cpu_end.tv_sec - service_cpu_start.tv_sec) * 1e3 +
            (double)(cpu_end.tv_nsec - service_cpu_start.tv_nsec) / 1e6;
        const long nv = ru_end.ru_nvcsw - service_ru_start.ru_nvcsw;
        const long ni = ru_end.ru_nivcsw - service_ru_start.ru_nivcsw;
        fprintf(stderr,
                "ds4: TP service trace summary cpu_ms=%.3f "
                "voluntary_cs=%ld involuntary_cs=%ld\n",
                cpu_ms, nv, ni);
    }
    return NULL;
}

/* TP gate transport slab: host anon memory, userptr-imported into Vulkan
 * (ds4_vk_span_import) so the SAME physical pages are GPU- and NIC-visible
 * (ibv_reg_mr accepts anon pages but rejects driver-allocated TTM spans
 * with EFAULT — Phase 6.0 probe). The slab is small (~2.8 MB), so the
 * userptr per-submit page walk (~10 ns/page) costs ~7 us per submit,
 * negligible; the 80 GiB arena stays TTM and is never NIC-registered
 * (activation-exchange protocol, plan §2.5 amendment). */
ds4_gpu_tensor *ds4_gpu_tp_slab_alloc(uint64_t bytes) {
    if (!g_initialized && !ds4_gpu_init()) return NULL;
    if (bytes == 0) return NULL;
    const uint64_t page2m = 0x200000u; /* 2 MiB exchange-buffer alignment */
    const uint64_t rounded =
        (bytes + page2m - 1u) & ~(uint64_t)(page2m - 1u);
    uint8_t *raw = mmap(NULL, rounded + page2m, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return NULL;
    uint8_t *base = (uint8_t *)(((uintptr_t)raw + page2m - 1u) &
                                ~(uintptr_t)(page2m - 1u));
    /* Trim the overallocation to exactly [base, base+rounded). */
    if (base != raw) munmap(raw, (size_t)(base - raw));
    const uint8_t *map_end = raw + rounded + page2m;
    if (base + rounded < map_end)
        munmap((void *)(base + rounded), (size_t)(map_end - (base + rounded)));
    /* userptr import requires 4 KiB anon pages (THP-backed ranges fail) */
    madvise(base, rounded, MADV_NOHUGEPAGE);
    if (!ds4_vk_span_import(base, rounded, false)) {
        munmap(base, rounded);
        return NULL;
    }
    ds4_gpu_tensor *t = calloc(1, sizeof(*t));
    if (!t) {
        ds4_vk_span_release(base);
        munmap(base, rounded);
        return NULL;
    }
    t->ptr = base;
    t->bytes = rounded;
    t->owner = 1; /* tensor_free releases the span AND munmaps */
    t->device_id = 0;
    return t;
}

int ds4_gpu_tp_init(uint32_t rank,
                    ds4_gpu_tensor *slab, uint64_t gpu_flags_off,
                    ds4_gpu_tp_exchange_fn fn, void *ud) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (g_tp_thread_running || rank > 1) return 0;
    if (!slab || !slab->ptr) return 0;
    (void)gpu_flags_off; /* stream-ordered: no flag words to locate */
    g_tp_split_rank = (int32_t)rank;
    g_tp_split_world = 2;
    /* B8: DS4_VK_DUMP_SPANS=1 normally dumps at model registration, when
     * the slab does not exist yet. Re-dump at TP init for the logs. */
    if (getenv("DS4_VK_DUMP_SPANS"))
        ds4_gpu_print_memory_report("tp-init");
    g_tp_exchange_fn = fn;
    g_tp_exchange_ud = ud;
    g_tp_seq = 0;
    g_tp_batch_seq = 0;
    g_tp_pending_route_digest = 0;
    g_tp_pending_proposal_id = 0;
    g_tp_request_route_digest = 0;
    g_tp_request_proposal_id = 0;
    g_tp_shutdown = 0;
    g_tp_failed_flag = 0;
    g_tp_queue_head = 0;
    g_tp_queue_count = 0;
    ds4_vk_gate_reset();
    if (pthread_create(&g_tp_thread, NULL, ds4_vk_tp_service_thread, NULL) !=
        0) {
        fprintf(stderr, "ds4: failed to start TP gate service thread\n");
        return 0;
    }
    g_tp_thread_running = 1;
    /* The gate service is model-agnostic and is initialized before the model
     * profile is bound.  Do not print a fabricated 256-expert range here:
     * Qwen owns 512 experts (and DeepSeek/GLM have different counts).  The
     * authoritative model-aware split is emitted by ds4_engine_tp_bind(). */
    fprintf(stderr,
            "ds4: TP gate service rank %u (stream-ordered timeline gates)\n",
            rank);
    return 1;
}

void ds4_gpu_tp_shutdown(void) {
    if (!g_tp_thread_running) return;
    pthread_mutex_lock(&g_tp_mutex);
    g_tp_shutdown = 1;
    pthread_cond_broadcast(&g_tp_cond);
    pthread_mutex_unlock(&g_tp_mutex);
    pthread_join(g_tp_thread, NULL);
    g_tp_thread_running = 0;
    g_tp_exchange_fn = NULL;
    g_tp_batch_exchange_fn = NULL;
    g_tp_big_exchange_fn = NULL;
    g_tp_exchange_ud = NULL;
    g_tp_pending_route_digest = 0;
    g_tp_pending_proposal_id = 0;
    g_tp_request_route_digest = 0;
    g_tp_request_proposal_id = 0;
    ds4_vk_gate_reset();
    g_tp_split_rank = 0;
    g_tp_split_world = 1;
    g_tp_session_batch_mode = 0;
}

/* Queue one gate request and wake the service thread. */
static int ds4_vk_tp_enqueue(const ds4_vk_tp_request *req) {
    pthread_mutex_lock(&g_tp_mutex);
    if (g_tp_queue_count >= DS4_VK_TP_QUEUE) {
        pthread_mutex_unlock(&g_tp_mutex);
        fprintf(stderr, "ds4: TP gate queue overflow\n");
        return 0;
    }
    uint32_t tail = (g_tp_queue_head + g_tp_queue_count) % DS4_VK_TP_QUEUE;
    g_tp_queue[tail] = *req;
    g_tp_queue_count++;
    pthread_cond_signal(&g_tp_cond);
    pthread_mutex_unlock(&g_tp_mutex);
    return 1;
}

/* Stream-ordered gate kick: end the pre-gate batch (submit without
 * waiting; the batch's timeline signal is the arrival marker) and enqueue
 * the exchange request with its planned signal value. */
static int ds4_vk_tp_gate_enqueue(uint32_t layer, uint32_t gate,
                                  uint32_t rows, uint64_t seq,
                                  const void *big_out, void *big_in,
                                  uint64_t big_bytes) {
    if (g_tp_failed_flag) return 0; /* AUDIT 3.1: abort on transport failure */
    const uint64_t arrival = ds4_vk_gate_kick();
    if (arrival == 0) {
        g_tp_pending_route_digest = 0;
        g_tp_pending_proposal_id = 0;
        fprintf(stderr,
                "ds4: TP gate kick submit failed (layer %u gate %u) — no "
                "open batch with work\n",
                layer, gate);
        return 0;
    }
    ds4_vk_tp_request req = {
        .layer = layer, .gate = gate, .rows = rows, .seq = seq,
        .arrival_tl = arrival, .signal_tl = ds4_vk_gate_planned_signal(),
        .big_out = big_out, .big_in = big_in, .big_bytes = big_bytes,
        .route_digest = g_tp_pending_route_digest,
        .proposal_id = g_tp_pending_proposal_id,
    };
    pthread_mutex_lock(&g_tp_audit_mutex);
    req.audit = g_tp_audit_pending;
    if (req.audit) {
        req.audit->layer = layer;
        req.audit->gate = gate;
        req.audit->rows = rows;
        req.audit->seq = seq;
    }
    pthread_mutex_unlock(&g_tp_audit_mutex);
    g_tp_pending_route_digest = 0;
    g_tp_pending_proposal_id = 0;
    return ds4_vk_tp_enqueue(&req);
}

int ds4_gpu_tp_gate_encode(uint32_t layer, uint32_t gate) {
    if (!g_tp_thread_running) {
        fprintf(stderr, "ds4: TP gate encode without the gate service (layer "
                        "%u)\n",
                layer);
        return 0;
    }
    /* AUDIT 3.1: a previous gate's exchange failure must abort this encode
     * (the engine drops the command batch) — recording more kernels that
     * would run on stale partials is how the cascade reached the shard
     * gaps in runs 1-7. */
    if (g_tp_failed_flag) return 0;
    const uint64_t seq = ++g_tp_seq;
    return ds4_vk_tp_gate_enqueue(layer, gate, 0, seq, NULL, NULL, 0);
}

int ds4_gpu_tp_batch_gate_encode(uint32_t layer, uint32_t rows) {
    if (!g_tp_thread_running || rows == 0) return 0;
    if (g_tp_failed_flag) return 0; /* AUDIT 3.1: abort on transport failure */
    const uint64_t seq = ++g_tp_batch_seq;
    return ds4_vk_tp_gate_enqueue(layer, DS4_TP_GATE_FFN, rows, seq,
                                  NULL, NULL, 0);
}

/* Split prefill big-gate kick with an explicit gate id (B5): the ATTENTION
 * gate (ds4.c tp_row_split_attn, n_tokens >= DS4_TP_PREFILL_SPLIT_MIN) and
 * the FFN gate of the same layer used to share a flag slot — with
 * stream-ordered gates each kick ends its own batch, so the gates can
 * never alias (each has its own timeline signal). */
static uint64_t ds4_vk_tp_big_gate_kick_gate(uint32_t layer, uint32_t gate,
                                             uint32_t rows,
                                             const ds4_gpu_tensor *out_t,
                                             ds4_gpu_tensor *in_t,
                                             uint64_t bytes) {
    if (!g_tp_thread_running || rows == 0 || bytes == 0) return 0;
    if (g_tp_failed_flag) return 0; /* AUDIT 3.1: abort on transport failure */
    const void *out_ptr = ds4_gpu_tensor_contents((ds4_gpu_tensor *)out_t);
    void *in_ptr = ds4_gpu_tensor_contents(in_t);
    if (!out_ptr || !in_ptr) {
        fprintf(stderr, "ds4: TP big gate needs CPU-visible bounce buffers\n");
        return 0;
    }
    const uint64_t seq = ++g_tp_batch_seq;
    if (!ds4_vk_tp_gate_enqueue(layer, gate, rows, seq, out_ptr, in_ptr,
                                bytes))
        return 0;
    return seq;
}

uint64_t ds4_gpu_tp_big_gate_kick(uint32_t layer, uint32_t rows,
                                  const ds4_gpu_tensor *out_t,
                                  ds4_gpu_tensor *in_t, uint64_t bytes) {
    return ds4_vk_tp_big_gate_kick_gate(layer, DS4_TP_GATE_FFN, rows, out_t,
                                        in_t, bytes);
}

uint64_t ds4_gpu_tp_big_gate_kick_ex(uint32_t layer, uint32_t gate,
                                     uint32_t rows,
                                     const ds4_gpu_tensor *out_t,
                                     ds4_gpu_tensor *in_t, uint64_t bytes) {
    return ds4_vk_tp_big_gate_kick_gate(layer, gate, rows, out_t, in_t,
                                        bytes);
}

int ds4_gpu_tp_big_gate_wait(uint64_t seq) {
    /* Stream-ordered: no GPU-side wait to record. The combine batch's
     * submit carries the timeline wait (ds4_vk_submit_cb attaches the
     * group's last signal value); the queue order covers every later
     * batch. */
    (void)seq;
    return 1;
}

int ds4_gpu_tp_big_gate_encode(uint32_t layer, uint32_t rows,
                               const ds4_gpu_tensor *out_t,
                               ds4_gpu_tensor *in_t, uint64_t bytes) {
    const uint64_t seq =
        ds4_gpu_tp_big_gate_kick(layer, rows, out_t, in_t, bytes);
    if (seq == 0) return 0;
    return ds4_gpu_tp_big_gate_wait(seq);
}

int ds4_gpu_tp_big_gate_encode_ex(uint32_t layer, uint32_t gate,
                                  uint32_t rows,
                                  const ds4_gpu_tensor *out_t,
                                  ds4_gpu_tensor *in_t, uint64_t bytes) {
    const uint64_t seq =
        ds4_gpu_tp_big_gate_kick_ex(layer, gate, rows, out_t, in_t, bytes);
    if (seq == 0) return 0;
    return ds4_gpu_tp_big_gate_wait(seq);
}
/* ------------------------------------------------------------------ */
/* tensors                                                             */
/* ------------------------------------------------------------------ */

/* The tensor struct is the mgpu.h layout {ptr, bytes, owner, device_id}.
 * Every tensor is backed by driver-allocated HOST_VISIBLE memory
 * (vk_mem.c span_alloc): the device address is derived from the span
 * registry, and the host pointer is the vkMapMemory mapping (coherent). */

ds4_gpu_tensor *ds4_gpu_tensor_alloc(uint64_t bytes) {
    if (!g_initialized && !ds4_gpu_init()) return NULL;
    if (bytes == 0) return NULL;
    void *ptr = NULL;
    if (!ds4_vk_span_alloc(&ptr, bytes, false)) return NULL;
    ds4_gpu_tensor *t = calloc(1, sizeof(*t));
    if (!t) { ds4_vk_span_release(ptr); return NULL; }
    t->ptr = ptr;
    t->bytes = bytes;
    t->owner = 1;
    t->device_id = 0;
    return t;
}

ds4_gpu_tensor *ds4_gpu_tensor_alloc_managed(uint64_t bytes) {
    /* UMA: managed == host-imported; same allocation. */
    return ds4_gpu_tensor_alloc(bytes);
}

int ds4_gpu_tensor_alloc_on(ds4_gpu_tensor *t, int device_id, uint64_t bytes) {
    if (!t || device_id != 0) return 0;
    ds4_gpu_tensor *nt = ds4_gpu_tensor_alloc(bytes);
    if (!nt) return 0;
    *t = *nt;
    free(nt);
    return 1;
}

ds4_gpu_tensor *ds4_gpu_tensor_alloc_ptr_on(int tier, uint64_t bytes) {
    if (tier != 0) return NULL;
    return ds4_gpu_tensor_alloc(bytes);
}

ds4_gpu_tensor *ds4_gpu_tensor_alloc_managed_on(int tier, uint64_t bytes) {
    if (tier != 0) return NULL;
    return ds4_gpu_tensor_alloc_managed(bytes);
}

void ds4_gpu_tensor_free_in_place(ds4_gpu_tensor *t) {
    if (!t || !t->ptr) return;
    if (t->owner) {
        /* Owned tensor: release the span BEFORE any host cleanup. Driver-
         * allocated spans (the norm here) are unmapped+freed by
         * ds4_vk_span_release; imported spans leave the host allocation
         * for the caller to free. */
        const int is_driver = ds4_vk_span_is_driver(t->ptr);
        ds4_vk_span_release(t->ptr);
        if (!is_driver)
            ds4_vk_host_free(t->ptr, t->bytes);
    }
    /* Views (owner == 0) share the base tensor's span: nothing to release. */
    t->ptr = NULL;
    t->bytes = 0;
}

void ds4_gpu_tensor_free(ds4_gpu_tensor *tensor) {
    if (!tensor) return;
    ds4_gpu_tensor_free_in_place(tensor);
    free(tensor);
}

void ds4_gpu_tensor_retire(ds4_gpu_tensor *tensor) {
    if (!tensor) return;
    ds4_vk_retire_tensor(tensor);
}

ds4_gpu_tensor *ds4_gpu_tensor_view(const ds4_gpu_tensor *base,
                                    uint64_t offset, uint64_t bytes) {
    if (!base || offset > base->bytes || bytes > base->bytes - offset)
        return NULL;
    ds4_gpu_tensor *t = calloc(1, sizeof(*t));
    if (!t) return NULL;
    t->ptr = (char *)base->ptr + offset;
    t->bytes = bytes;
    t->owner = 0;
    t->device_id = base->device_id;
    return t;
}

uint64_t ds4_gpu_tensor_bytes(const ds4_gpu_tensor *tensor) {
    return tensor ? tensor->bytes : 0;
}

void *ds4_gpu_tensor_contents(ds4_gpu_tensor *tensor) {
    return tensor ? tensor->ptr : NULL;
}

int ds4_gpu_tensor_device(const ds4_gpu_tensor *t) {
    return t ? t->device_id : -1;
}

/* Campanha A (2026-09-22): por default o fill é gravado no CB corrente em
 * vez de submeter o CB e abrir outro (menos fronteiras de submissão no
 * prefill; a ordem é a mesma: o fill é registrado depois do trabalho já
 * gravado e ds4_vk_barrier_shader_cb dá a visibilidade).  O caminho de
 * capture (DSpark) mantém o submit legado.  Kill switch:
 * DS4_VK_FILL_IN_CB=0. */
static int ds4_vk_fill_in_cb_enabled(void) {
    /* TP-EP: o fill no CB corrente derruba o worker no F4096 (page fault
     * determinístico em 0x800a99cc2000; bisseção 2026-09-23: default
     * fill-no-CB travou 5/6 runs, fill-off passou 2/2 — com atenção
     * tiled desligada, par T8 desligado e experts FP32 também trava, mas
     * o fill-off sozinho completa).  No par volta o submit legado antes
     * de cada fill; o custo single-node do fill-no-CB era +0,2-0,3%.
     * Kill switch continua valendo para o single-node. */
    if (ds4_vk_tp_world_is_two()) return 0;
    const char *env = getenv("DS4_VK_FILL_IN_CB");
    return !(env && env[0] == '0' && env[1] == '\0');
}

int ds4_gpu_tensor_fill_f32(ds4_gpu_tensor *tensor, float value, uint64_t count) {
    if (!tensor || !tensor->ptr || count == 0) return 0;
    const uint64_t bytes = count * sizeof(float);
    if (bytes > tensor->bytes) return 0;

    if ((g_vk.capture_cb || !ds4_vk_fill_in_cb_enabled()) &&
        g_vk.cb_active && g_vk.cb_has_work) {
        /* Keep ordering: pending GPU work reads/writes first. */
        if (!ds4_vk_submit_cb(false)) return 0;
    }
    VkCommandBuffer cb = ds4_vk_target_cb();
    if (!cb) {
        if (g_vk.capture_cb) return 0;   /* capture target must stay valid */
        if (!ds4_vk_begin_cb()) return 0;
        cb = g_vk.cb;
    }

    const ds4_vk_span *s = ds4_vk_span_find(tensor->ptr);
    if (!s) return 0;

    /* vkCmdFillBuffer writes the 4-byte pattern directly (device-side
     * memset; no shader, no staging). TRANSFER_DST is enabled on all
     * imported buffers. */
    ds4_vk_barrier_shader_cb(cb); /* order vs any earlier dispatches */
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits)); /* bit pattern, not numeric cast */
    vkCmdFillBuffer(cb, s->buf,
                    (VkDeviceSize)((const char *)tensor->ptr - (const char *)s->host),
                    bytes, bits);
    if (!g_vk.capture_cb) g_vk.cb_has_work = true;
    return 1;
}

int ds4_gpu_tensor_write(ds4_gpu_tensor *tensor, uint64_t offset,
                         const void *data, uint64_t bytes) {
    if (!tensor || !tensor->ptr || !data) return 0;
    if (offset > tensor->bytes || bytes > tensor->bytes - offset) return 0;
    if (g_vk.cb_active && g_vk.cb_has_work) {
        /* AUDIT-2026-08-20 F-03: host write must be ordered after the
         * queued GPU work. submit(false) only enqueues, the GPU is still
         * running. Wait before the memcpy to avoid stale/racy hidden
         * capture (DSpark) and to keep the fork's preview/0713 both safe. */
        if (!ds4_vk_submit_cb(true)) return 0;
    }
    memcpy((char *)tensor->ptr + offset, data, bytes);
    ds4_vk_note_host_write();
    return 1;
}

int ds4_gpu_tensor_read(const ds4_gpu_tensor *tensor, uint64_t offset,
                        void *data, uint64_t bytes) {
    if (!tensor || !tensor->ptr || !data) return 0;
    if (offset > tensor->bytes || bytes > tensor->bytes - offset) return 0;
    if (g_vk.cb_active && g_vk.cb_has_work) {
        /* Synchronous read: retire pending GPU work first. */
        if (!ds4_vk_submit_cb(true)) return 0;
    }
    memcpy(data, (const char *)tensor->ptr + offset, bytes);
    return 1;
}

int ds4_gpu_tensor_copy(ds4_gpu_tensor *dst, uint64_t dst_offset,
                        const ds4_gpu_tensor *src, uint64_t src_offset,
                        uint64_t bytes) {
    if (!dst || !src || !dst->ptr || !src->ptr) return 0;
    if (dst_offset > dst->bytes || bytes > dst->bytes - dst_offset) return 0;
    if (src_offset > src->bytes || bytes > src->bytes - src_offset) return 0;
    if (g_vk.cb_active && g_vk.cb_has_work) {
        /* F-03: same ordering as write – wait before host memmove. */
        if (!ds4_vk_submit_cb(true)) return 0;
    }
    memmove((char *)dst->ptr + dst_offset, (char *)src->ptr + src_offset, bytes);
    ds4_vk_note_host_write();
    return 1;
}

int ds4_gpu_tensor_copy_device(ds4_gpu_tensor *dst, uint64_t dst_offset,
                               const ds4_gpu_tensor *src, uint64_t src_offset,
                               uint64_t bytes) {
    if (!dst || !src || !dst->ptr || !src->ptr || bytes == 0) return 0;
    if (dst_offset > dst->bytes || bytes > dst->bytes - dst_offset ||
        src_offset > src->bytes || bytes > src->bytes - src_offset)
        return 0;
    const ds4_vk_span *ds = ds4_vk_span_find(dst->ptr);
    const ds4_vk_span *ss = ds4_vk_span_find(src->ptr);
    if (!ds || !ss) return 0;
    VkCommandBuffer cb = ds4_vk_target_cb();
    if (!cb) {
        if (g_vk.capture_cb) return 0;
        if (!ds4_vk_begin_cb()) return 0;
        cb = g_vk.cb;
    }
    ds4_vk_barrier_shader_cb(cb);
    VkBufferCopy region = {
        .srcOffset = (VkDeviceSize)((const char *)src->ptr -
                                    (const char *)ss->host) + src_offset,
        .dstOffset = (VkDeviceSize)((const char *)dst->ptr -
                                    (const char *)ds->host) + dst_offset,
        .size = bytes,
    };
    vkCmdCopyBuffer(cb, ss->buf, ds->buf, 1, &region);
    if (!g_vk.capture_cb) g_vk.cb_has_work = true;
    return 1;
}

int ds4_gpu_tensor_copy_rows_strided(ds4_gpu_tensor *dst,
                                     uint64_t dst_offset,
                                     uint64_t dst_row_stride,
                                     const ds4_gpu_tensor *src,
                                     uint64_t src_row_stride,
                                     uint64_t row_bytes,
                                     uint64_t n_rows) {
    if (!dst || !src || !dst->ptr || !src->ptr || row_bytes == 0u ||
        n_rows == 0u || n_rows > 256u ||
        src_row_stride < row_bytes || dst_row_stride < row_bytes)
        return 0;
    if ((uint64_t)(n_rows - 1u) > UINT64_MAX / src_row_stride ||
        (uint64_t)(n_rows - 1u) > UINT64_MAX / dst_row_stride)
        return 0;
    const uint64_t src_last =
        (uint64_t)(n_rows - 1u) * src_row_stride + row_bytes;
    const uint64_t dst_last = dst_offset +
        (uint64_t)(n_rows - 1u) * dst_row_stride + row_bytes;
    if (src_last > src->bytes || dst_offset > dst->bytes ||
        dst_last < dst_offset || dst_last > dst->bytes)
        return 0;
    const ds4_vk_span *ds = ds4_vk_span_find(dst->ptr);
    const ds4_vk_span *ss = ds4_vk_span_find(src->ptr);
    if (!ds || !ss) return 0;
    VkCommandBuffer cb = ds4_vk_target_cb();
    if (!cb) {
        if (g_vk.capture_cb) return 0;
        if (!ds4_vk_begin_cb()) return 0;
        cb = g_vk.cb;
    }
    ds4_vk_barrier_shader_cb(cb);
    VkBufferCopy regions[256];
    const VkDeviceSize src_base =
        (VkDeviceSize)((const char *)src->ptr - (const char *)ss->host);
    const VkDeviceSize dst_base =
        (VkDeviceSize)((const char *)dst->ptr - (const char *)ds->host);
    for (uint64_t r = 0; r < n_rows; r++) {
        regions[r].srcOffset = src_base + r * src_row_stride;
        regions[r].dstOffset = dst_base + dst_offset + r * dst_row_stride;
        regions[r].size = row_bytes;
    }
    vkCmdCopyBuffer(cb, ss->buf, ds->buf, (uint32_t)n_rows, regions);
    if (!g_vk.capture_cb) g_vk.cb_has_work = true;
    return 1;
}

int ds4_gpu_tensor_copy_f32_to_f16(ds4_gpu_tensor *dst, uint64_t dst_offset,
                                   const ds4_gpu_tensor *src,
                                   uint64_t src_offset, uint64_t count) {
    if (!dst || !src || !dst->ptr || !src->ptr) return 0;
    if (dst_offset > dst->bytes || count * 2 > dst->bytes - dst_offset) return 0;
    if (src_offset > src->bytes || count * 4 > src->bytes - src_offset) return 0;
    if (g_vk.cb_active && g_vk.cb_has_work) {
        if (!ds4_vk_submit_cb(true)) return 0;
    }
    const float *s = (const float *)((char *)src->ptr + src_offset);
    uint16_t *d = (uint16_t *)((char *)dst->ptr + dst_offset);
    for (uint64_t i = 0; i < count; i++) {
        float f = s[i];
        uint32_t bits = 0;
        memcpy(&bits, &f, 4);
        uint32_t sign = (bits >> 16) & 0x8000u;
        uint32_t exp = (bits >> 23) & 0xffu;
        uint32_t man = bits & 0x7fffffu;
        uint16_t h;
        if (exp == 0xffu) { /* inf/nan */
            h = (uint16_t)(sign | 0x7c00u | (man ? 0x200u : 0));
        } else {
            int32_t e = (int32_t)exp - 127 + 15;
            if (e >= 31) h = (uint16_t)(sign | 0x7c00u);
            else if (e <= 0) h = (uint16_t)sign;
            else h = (uint16_t)(sign | ((uint32_t)e << 10) | (man >> 13));
        }
        d[i] = h;
    }
    ds4_vk_note_host_write();
    return 1;
}

/* Same-device cross-device copies are plain memcpy on UMA. */
int ds4_gpu_tensor_copy_async(ds4_gpu_tensor *dst, const ds4_gpu_tensor *src,
                              uint64_t bytes) {
    return ds4_gpu_tensor_copy(dst, 0, src, 0, bytes);
}
int ds4_gpu_tensor_copy_xdev(ds4_gpu_tensor *dst, const ds4_gpu_tensor *src,
                             uint64_t bytes) {
    return ds4_gpu_tensor_copy(dst, 0, src, 0, bytes);
}
int ds4_gpu_tensor_copy_xdev_default(ds4_gpu_tensor *dst,
                                     const ds4_gpu_tensor *src,
                                     uint64_t bytes) {
    return ds4_gpu_tensor_copy(dst, 0, src, 0, bytes);
}
int ds4_gpu_tensor_copy_xdev3_default_dst(
        ds4_gpu_tensor *dst0, const ds4_gpu_tensor *src0, uint64_t bytes0,
        ds4_gpu_tensor *dst1, const ds4_gpu_tensor *src1, uint64_t bytes1,
        ds4_gpu_tensor *dst2, const ds4_gpu_tensor *src2, uint64_t bytes2) {
    return ds4_gpu_tensor_copy(dst0, 0, src0, 0, bytes0) &&
           ds4_gpu_tensor_copy(dst1, 0, src1, 0, bytes1) &&
           ds4_gpu_tensor_copy(dst2, 0, src2, 0, bytes2);
}
int ds4_gpu_tensor_copy_xdev3(
        ds4_gpu_tensor *dst0, const ds4_gpu_tensor *src0, uint64_t bytes0,
        ds4_gpu_tensor *dst1, const ds4_gpu_tensor *src1, uint64_t bytes1,
        ds4_gpu_tensor *dst2, const ds4_gpu_tensor *src2, uint64_t bytes2) {
    return ds4_gpu_tensor_copy_xdev3_default_dst(
        dst0, src0, bytes0, dst1, src1, bytes1, dst2, src2, bytes2);
}
int ds4_gpu_tensor_copy_xdev_ordered(ds4_gpu_tensor *dst,
                                     const ds4_gpu_tensor *src,
                                     uint64_t bytes) {
    return ds4_gpu_tensor_copy(dst, 0, src, 0, bytes);
}
int ds4_gpu_tensor_wait_xdev(const ds4_gpu_tensor *src, int dst_tier) {
    (void)src; (void)dst_tier;
    return 1;
}
int ds4_gpu_tensor_wait_xdev_default(const ds4_gpu_tensor *src, int dst_tier) {
    (void)src; (void)dst_tier;
    return 1;
}

/* ------------------------------------------------------------------ */
/* decode-island graph cache (capture/replay command buffers)          */
/* ------------------------------------------------------------------ */

/* Port of the CUDA decode-graph state machine (ds4_cuda.cu) to Vulkan
 * command buffers.  The engine (ds4.c) encodes each layer's decode as one
 * or two "islands" between ds4_gpu_decode_graph_begin/end calls; the
 * captured island is a pure dispatch sequence (no readbacks, no host
 * waits — the engine's capture-eligibility checks exclude those paths),
 * so it can be recorded ONCE into a reusable VkCommandBuffer and
 * re-submitted for every token with a matching key.  BDA push constants
 * stay valid because every tensor lives in never-freed imported spans
 * (plan.md §1.5) — the same reason Metal replay works.
 *
 * State machine (mirrors CUDA):
 *   0 empty  -> begin: warm pass (state 1), return -1 (island eager)
 *   1 warm   -> begin: start capture, return 0 (engine encodes island)
 *   2 ready  -> begin: replay (submit cached cb), return 1
 *   3 dead   -> begin: return -1 (stay eager forever)
 *
 * Ordering: at every island boundary the frame cb is submitted first, so
 * the GPU stream is [pre-island work] -> [island work] -> [post-island
 * work], exactly what the eager encode would have produced.  Same-queue
 * submissions are FIFO-serialized by the driver; every submit advances
 * the timeline semaphore, so host waits pair up unchanged.  The cached
 * island cb is recorded with SIMULTANEOUS_USE (never re-recorded) and is
 * NOT retired through the pending list: it lives until invalidate, which
 * waits for the whole timeline before freeing. */

#define DS4_VK_DECODE_GRAPH_LAYERS   64u
#define DS4_VK_DECODE_GRAPH_ISLANDS   2u
#define DS4_VK_DECODE_GRAPH_VARIANTS  4u

typedef struct ds4_vk_decode_graph_entry {
    ds4_decode_graph_key key;
    VkCommandBuffer cb;          /* captured island; NULL when not ready */
    int  state;                  /* 0 empty, 1 warm, 2 ready, 3 dead */
    uint64_t hits;
} ds4_vk_decode_graph_entry;

static ds4_vk_decode_graph_entry
    g_decode_graphs[DS4_VK_DECODE_GRAPH_LAYERS]
                   [DS4_VK_DECODE_GRAPH_ISLANDS]
                   [DS4_VK_DECODE_GRAPH_VARIANTS];
static int g_decode_graph_capturing = 0;
static uint64_t g_decode_graph_replays = 0;
static uint64_t g_decode_graph_captures = 0;

int ds4_gpu_decode_graphs_supported(void) {
    /* Default OFF (2026-08-14, measured on the real 43-layer graph):
     * replay costs ~1.2% vs eager on the 760M (gen 8.20/8.78 with DG on
     * vs 8.29/8.89 eager, -n 16/-n 8). The eager encode's CPU cost is
     * fully hidden by the GPU-bound token (~114 ms), and each replayed
     * island adds a queue submit (172/token) that serializes the GPU
     * stream into bubbles. DS4_VK_DECODE_GRAPHS=1 re-enables; the
     * machinery stays harness-tested (plan.md §7.11). */
    static int printed = 0;
    const char *s = getenv("DS4_VK_DECODE_GRAPHS");
    const int on = s && *s &&
        s[0] != '0' &&
        strcmp(s, "off") != 0 && strcmp(s, "OFF") != 0 &&
        strcmp(s, "no") != 0 && strcmp(s, "NO") != 0 &&
        strcmp(s, "false") != 0 && strcmp(s, "FALSE") != 0;
    if (on && !printed) {
        printed = 1;
        fprintf(stderr, "ds4: decode graph capture enabled "
                        "(DS4_VK_DECODE_GRAPHS=1)\n");
    }
    return on && g_initialized;
}

static void ds4_vk_decode_graph_entry_kill(ds4_vk_decode_graph_entry *e) {
    /* Safe only when the cb is not pending: abort/end-failure paths free
     * before any submit; invalidate waits for the timeline first. */
    if (e->cb) {
        vkFreeCommandBuffers(g_vk.device, g_vk.cmd_pool, 1, &e->cb);
        e->cb = NULL;
    }
    e->state = 3;
}

static ds4_vk_decode_graph_entry *ds4_vk_decode_graph_find(
        const ds4_decode_graph_key *key) {
    if (!key || key->il >= DS4_VK_DECODE_GRAPH_LAYERS ||
        key->island >= DS4_VK_DECODE_GRAPH_ISLANDS) return NULL;
    ds4_vk_decode_graph_entry *slot = NULL;
    for (uint32_t v = 0; v < DS4_VK_DECODE_GRAPH_VARIANTS; v++) {
        ds4_vk_decode_graph_entry *e =
            &g_decode_graphs[key->il][key->island][v];
        if (e->state != 0 && memcmp(&e->key, key, sizeof(*key)) == 0)
            return e;
        if (e->state == 0 && !slot) slot = e;
    }
    if (slot) {
        memcpy(&slot->key, key, sizeof(*key));
        slot->state = 0;   /* caller advances the state machine */
        return slot;
    }
    return NULL;           /* all variants busy with other keys: stay eager */
}

void ds4_gpu_decode_graphs_invalidate(void) {
    /* Drop any in-flight capture (nothing of it was submitted; the entry
     * owns the buffer and the loop below frees it). */
    if (g_decode_graph_capturing) {
        g_decode_graph_capturing = 0;
        (void)ds4_vk_capture_end();
    }
    /* Replayed islands may still be pending: wait for everything before
     * freeing their command buffers (freeing a pending CB is UB). */
    if (g_vk.device) ds4_vk_timeline_host_wait(g_vk.timeline_value);
    for (uint32_t il = 0; il < DS4_VK_DECODE_GRAPH_LAYERS; il++) {
        for (uint32_t is = 0; is < DS4_VK_DECODE_GRAPH_ISLANDS; is++) {
            for (uint32_t v = 0; v < DS4_VK_DECODE_GRAPH_VARIANTS; v++) {
                ds4_vk_decode_graph_entry *e =
                    &g_decode_graphs[il][is][v];
                if (e->cb) {
                    vkFreeCommandBuffers(g_vk.device, g_vk.cmd_pool,
                                         1, &e->cb);
                    e->cb = NULL;
                }
                e->state = 0;
                e->hits = 0;
                memset(&e->key, 0, sizeof(e->key));
            }
        }
    }
}

int ds4_gpu_decode_graph_begin(const ds4_decode_graph_key *key) {
    if (!key || !ds4_gpu_decode_graphs_supported()) return -1;
    if (g_decode_graph_capturing) return -1;   /* no nesting */
    ds4_vk_decode_graph_entry *e = ds4_vk_decode_graph_find(key);
    if (!e || e->state == 3) return -1;

    /* Close the pre-island segment so the GPU stream stays ordered:
     * [pre-island frame work] -> [island work] -> [post-island frame
     * work].  An empty open frame cb stays open and becomes the
     * post-island recording target. */
    if (g_vk.cb_active && g_vk.cb_has_work) {
        if (!ds4_vk_submit_cb(false)) return -1;
    }

    if (e->state == 0) {
        /* Warm pass: run eagerly once so lazily-created resources
         * (pipelines) reach steady state before capture. */
        e->state = 1;
        return -1;
    }
    if (e->state == 2) {
        if (!ds4_vk_submit_cb_ref(e->cb, false)) {
            ds4_vk_decode_graph_entry_kill(e);
            return -1;   /* caller encodes eagerly; nothing was consumed */
        }
        e->hits++;
        g_decode_graph_replays++;
        if (getenv("DS4_VK_DEBUG_DG"))
            fprintf(stderr, "ds4: DG replay key=%p il=%u island=%u hits=%llu\n",
                    (void *)key, key->il, key->island,
                    (unsigned long long)e->hits);
        return 1;
    }
    /* state == 1: capture this encode. */
    VkCommandBufferAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = g_vk.cmd_pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer ccb = NULL;
    if (vkAllocateCommandBuffers(g_vk.device, &ai, &ccb) != VK_SUCCESS) {
        fprintf(stderr, "ds4: decode graph capture alloc failed\n");
        ds4_vk_decode_graph_entry_kill(e);
        return -1;
    }
    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    /* Replayable: submitted once per matching token, possibly while a
     * previous replay is still pending.  Never re-recorded. */
    bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
    if (vkBeginCommandBuffer(ccb, &bi) != VK_SUCCESS) {
        fprintf(stderr, "ds4: decode graph capture begin failed\n");
        vkFreeCommandBuffers(g_vk.device, g_vk.cmd_pool, 1, &ccb);
        ds4_vk_decode_graph_entry_kill(e);
        return -1;
    }
    e->cb = ccb;
    g_decode_graph_capturing = 1;
    if (!ds4_vk_capture_begin(ccb)) {
        /* cannot happen: capture target is free */
        g_decode_graph_capturing = 0;
        vkFreeCommandBuffers(g_vk.device, g_vk.cmd_pool, 1, &ccb);
        e->cb = NULL;
        ds4_vk_decode_graph_entry_kill(e);
        return -1;
    }
    return 0;
}

int ds4_gpu_decode_graph_end(const ds4_decode_graph_key *key) {
    if (!key || !g_decode_graph_capturing) return -1;
    ds4_vk_decode_graph_entry *e = ds4_vk_decode_graph_find(key);
    g_decode_graph_capturing = 0;
    VkCommandBuffer ccb = ds4_vk_capture_end();
    if (!e) {  /* cannot happen: begin() found it */
        if (ccb) vkFreeCommandBuffers(g_vk.device, g_vk.cmd_pool, 1, &ccb);
        return -1;
    }
    if (!ccb) { ds4_vk_decode_graph_entry_kill(e); return -1; }
    if (vkEndCommandBuffer(ccb) != VK_SUCCESS) {
        fprintf(stderr, "ds4: decode graph capture end failed\n");
        e->cb = NULL;
        vkFreeCommandBuffers(g_vk.device, g_vk.cmd_pool, 1, &ccb);
        ds4_vk_decode_graph_entry_kill(e);
        return -1;
    }
    /* Launch now so this token's island actually runs. */
    if (!ds4_vk_submit_cb_ref(ccb, false)) {
        e->cb = NULL;
        vkFreeCommandBuffers(g_vk.device, g_vk.cmd_pool, 1, &ccb);
        ds4_vk_decode_graph_entry_kill(e);
        return -1;
    }
    e->cb = ccb;
    e->state = 2;
    g_decode_graph_captures++;
    if (getenv("DS4_VK_DEBUG_DG"))
        fprintf(stderr, "ds4: DG capture key=%p il=%u island=%u\n",
                (void *)key, key->il, key->island);
    return 0;
}

void ds4_gpu_decode_graph_abort(const ds4_decode_graph_key *key) {
    if (key && g_decode_graph_capturing) {
        ds4_vk_decode_graph_entry *e = ds4_vk_decode_graph_find(key);
        if (e) {
            /* Nothing was submitted; the entry owns the capture cb. */
            g_decode_graph_capturing = 0;
            (void)ds4_vk_capture_end();
            ds4_vk_decode_graph_entry_kill(e);
            return;
        }
    }
    /* Defensive path: no matching in-flight capture.  Retire any warm
     * entry for the key so the engine's retry runs eagerly. */
    if (g_decode_graph_capturing) {
        g_decode_graph_capturing = 0;
        (void)ds4_vk_capture_end();
    }
    if (key) {
        ds4_vk_decode_graph_entry *e = ds4_vk_decode_graph_find(key);
        if (e && e->state == 1) ds4_vk_decode_graph_entry_kill(e);
    }
}

/* ------------------------------------------------------------------ */
/* command batching + events                                           */
/* ------------------------------------------------------------------ */

int ds4_gpu_begin_commands(void) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    /* During an island capture the recording target is the capture cb;
     * the frame cb is submitted at the island boundary and stays closed. */
    if (g_vk.capture_cb) return 1;
    if (!g_vk.cb_active && !ds4_vk_begin_cb()) return 0;
    ds4_vk_stats_reset();
    return 1;
}

int ds4_gpu_flush_encoder(void) {
    /* Vulkan records directly into the command buffer; nothing to close. */
    return 1;
}

int ds4_gpu_flush_commands(void) {
    if (!g_initialized) return 0;
    /* Never submit the capture cb here: the island must execute as a
     * unit at ds4_gpu_decode_graph_end, in stream order. */
    if (g_vk.capture_cb) return 1;
    if (g_vk.cb_active && g_vk.cb_has_work) {
        if (!ds4_vk_submit_cb(false)) return 0;
    }
    return 1;
}

int ds4_gpu_commands_active(void) {
    return g_vk.cb_active;
}

void ds4_gpu_dispatch_next_nobarrier(void) {
    ds4_vk_request_next_dispatch_nobarrier();
}

int ds4_gpu_end_commands(void) {
    if (!g_initialized) return 0;
    if (g_vk.capture_cb) return 1;  /* island work ends at decode_graph_end */
    if (g_vk.cb_active && g_vk.cb_has_work) {
        if (!ds4_vk_submit_cb(true)) return 0;
    }
    /* The submit above waited for the whole timeline: retired scratch
     * tensors are safe to free now (H2/H3). */
    ds4_vk_retired_drain();
    ds4_vk_stats_print("end_commands");
    return 1;
}

int ds4_gpu_synchronize(void) {
    if (!g_initialized) return 0;
    if (g_vk.capture_cb) {
        /* Mid-capture sync: wait only on what has been submitted; the
         * capture cb's work is not yet in the stream (never wait on it). */
        int r = ds4_vk_timeline_host_wait(g_vk.timeline_value);
        /* P1 FIX: retired scratch is safe to free after a confirmed wait. */
        if (r) ds4_vk_retired_drain();
        return r;
    }
    if (g_vk.cb_active && g_vk.cb_has_work) {
        if (!ds4_vk_submit_cb(true)) return 0;
    }
    int r = ds4_vk_timeline_host_wait(g_vk.timeline_value);
    if (r) ds4_vk_retired_drain();
    return r;
}

int ds4_gpu_signal_selected_readback_ready(uint64_t *event_value) {
    if (!event_value) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (g_vk.capture_cb) {
        /* Cannot signal mid-island: a value signaled by the capture cb
         * would be re-signaled on replay (timeline VUID violation), and
         * waiting before end() would deadlock.  The capture-eligible
         * engine paths never call this; failing makes the encode abort
         * and retry eagerly, which is safe. */
        fprintf(stderr, "ds4: selected-readback signal inside decode graph "
                        "capture - capture aborted\n");
        return 0;
    }
    if (g_vk.cb_active && g_vk.cb_has_work) {
        if (!ds4_vk_submit_cb(false)) return 0;
        *event_value = g_vk.timeline_value;
    } else {
        *event_value = g_vk.timeline_value + 1;
        if (!ds4_vk_timeline_signal_host(*event_value)) return 0;
    }
    return 1;
}

int ds4_gpu_commit_and_wait_selected_readback(uint64_t event_value,
                                              const char *label) {
    (void)label;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (g_vk.capture_cb) {
        /* See signal_selected_readback_ready: never wait on work that is
         * still in the capture cb.  Fail -> encode aborts -> eager. */
        fprintf(stderr, "ds4: selected-readback commit inside decode graph "
                        "capture - capture aborted\n");
        return 0;
    }
    if (event_value == 0) return 0;
    if (g_vk.cb_active && g_vk.cb_has_work) {
        if (!ds4_vk_submit_cb(true)) return 0;
    }
    return ds4_vk_timeline_host_wait(event_value);
}

int ds4_gpu_wait_selected_readback_ready(uint64_t event_value,
                                         const char *label) {
    (void)label;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (g_vk.capture_cb) return 0;  /* see commit_and_wait */
    if (event_value == 0) return 0;
    return ds4_vk_timeline_host_wait(event_value);
}

/* ------------------------------------------------------------------ */
/* model map (zero-copy host import)                                   */
/* ------------------------------------------------------------------ */

int ds4_gpu_set_model_fd(int fd) {
    g_model_fd = fd;
    ds4_vk_model_arena_set_fd(fd);
    return 1;
}

int ds4_gpu_set_model_fd_for_map(int fd, const void *model_map) {
    (void)model_map;
    return ds4_gpu_set_model_fd(fd);
}

int ds4_gpu_set_model_map(const void *model_map, uint64_t model_size) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!model_map || model_size == 0) return 0;
    /* RADV/amdgpu userptr cannot pin the engine's file-backed mmap (see
     * vk_mem.c model arena); copy into an anonymous arena and import that. */
    return ds4_vk_model_arena_ensure(model_map, model_size);
}

uint64_t ds4_gpu_model_address(const void *model_map, uint64_t model_size,
                               uint64_t offset) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!model_map || offset >= model_size) return 0;
    return ds4_vk_addr_of((const char *)model_map + offset);
}

int ds4_gpu_set_model_map_range(const void *model_map, uint64_t model_size,
                                uint64_t map_offset, uint64_t map_size,
                                uint64_t max_tensor_bytes) {
    (void)max_tensor_bytes;
    if (!model_map || model_size == 0) return 0;
    if (map_offset > model_size || map_size > model_size - map_offset)
        return 0;
    /* The window is a CUDA-caching concept; the arena copy imports the whole
     * model (overlapping re-imports of the same arena dedup in span_import). */
    return ds4_vk_model_arena_ensure(model_map, model_size);
}

int ds4_gpu_set_model_map_spans(const void *model_map, uint64_t model_size,
                                const uint64_t *offsets, const uint64_t *sizes,
                                uint32_t count, uint64_t max_tensor_bytes) {
    (void)max_tensor_bytes;
    if (!model_map || !offsets || !sizes || count == 0) return 0;
    for (uint32_t i = 0; i < count; i++) {
        if (offsets[i] > model_size || sizes[i] > model_size - offsets[i])
            return 0;
    }
    /* The span list carries the tensor boundaries: the arena chunks are
     * aligned to them so no tensor straddles two chunks (a kernel
     * addressing a tensor through one span's device address would
     * otherwise read past the span end into unmapped memory). */
    const int rc = ds4_vk_model_arena_ensure_spans(model_map, model_size,
                                                   offsets, sizes, count);
    if (rc && getenv("DS4_VK_DUMP_SPANS"))
        ds4_gpu_print_memory_report("spans");
    return rc;
}

int ds4_gpu_qwen_pack_arena_import(const void *pack_map, uint64_t pack_size,
                                   const uint64_t *offsets,
                                   const uint64_t *sizes, uint32_t count) {
    if (!pack_map || pack_size == 0u || !offsets || !sizes || count == 0u)
        return 0;
    for (uint32_t i = 0; i < count; i++) {
        if (offsets[i] > pack_size || sizes[i] > pack_size - offsets[i])
            return 0;
    }
    return ds4_vk_model_arena_ensure_spans(pack_map, pack_size, offsets,
                                           sizes, count);
}

int ds4_gpu_register_model_map_no_copy(const void *model_map,
                                       uint64_t model_size) {
    /* "No copy" in CUDA/Metal terms; on RADV/Linux the file-backed mmap is
     * copied to an anonymous arena once (userptr cannot pin file mappings).
     * The copy happens exactly once per model file. */
    return ds4_gpu_set_model_map(model_map, model_size);
}

int ds4_gpu_build_derived_artifacts(const void *model_map, uint64_t model_size,
                                    const char *model_path) {
    (void)model_map; (void)model_size; (void)model_path;
    return 1;
}

int ds4_gpu_model_range_replaced(const void *model_map, uint64_t offset,
                                 uint64_t bytes) {
    /* Metal/CUDA contract: "did the backend replace this range with a
     * derived artifact?" We never replace ranges, so the query answers 0.
     *
     * The engine calls this once per tensor (~1000+) as a cache-prep
     * QUERY right after registration; the arena copy is already complete
     * and the GGUF mmap is PROT_READ (pread-imported region), so any
     * propagation memcpy here would re-read the whole 80 GiB from disk
     * (the "CUDA preparing model tensor mappings" 27-246 s stall) and
     * repopulate the page cache over the mlocked arena. Pread-imported
     * regions therefore skip the copy entirely.
     *
     * Only memcpy-imported regions (parity harness, foreign-fd models)
     * have a host-writable source: propagate the written range
     * file->arena there, then mark the next dispatch for a
     * HOST_WRITE -> SHADER_READ barrier. */
    if (model_map && bytes &&
        ds4_vk_model_region_writable_source(model_map)) {
        const void *arena_ptr =
            ds4_vk_model_translate((const char *)model_map + offset);
        if (arena_ptr != (const char *)model_map + offset) {
            memcpy((void *)arena_ptr, (const char *)model_map + offset, bytes);
            ds4_vk_note_host_write();
        }
    }
    return 0;
}

int ds4_gpu_cache_model_range(const void *model_map, uint64_t model_size,
                              uint64_t offset, uint64_t bytes,
                              const char *label) {
    (void)model_map; (void)model_size; (void)offset; (void)bytes; (void)label;
    return 1; /* memory is already GPU-visible (UMA zero-copy) */
}

int ds4_gpu_cache_q8_f16_range(const void *model_map, uint64_t model_size,
                               uint64_t offset, uint64_t bytes,
                               uint64_t in_dim, uint64_t out_dim,
                               const char *label) {
    (void)model_map; (void)model_size; (void)offset; (void)bytes;
    (void)in_dim; (void)out_dim; (void)label;
    return 1;
}

uint64_t ds4_gpu_tier_free_vram(int logical_tier) {
    (void)logical_tier;
    return ds4_gpu_recommended_working_set_size();
}

int ds4_gpu_lookup_cache(uint64_t source_offset, uint64_t bytes,
                         int *out_device_id, void **out_device_ptr) {
    (void)source_offset; (void)bytes;
    if (out_device_id) *out_device_id = 0;
    if (out_device_ptr) *out_device_ptr = NULL;
    return 0;
}

int ds4_gpu_lookup_cache_strict(uint64_t source_offset, uint64_t bytes,
                                int expected_device, void **out_device_ptr) {
    (void)source_offset; (void)bytes; (void)expected_device;
    if (out_device_ptr) *out_device_ptr = NULL;
    return 0;
}

int ds4_gpu_lookup_cache_device(uint64_t source_offset, uint64_t bytes) {
    (void)source_offset; (void)bytes;
    return 0;
}

/* --gpu-vram auto probe: single-device Vulkan fills the one slot with the
 * available UMA working set. Defined in ds4_cuda.cu on CUDA builds. */
int ds4_gpu_args_probe_auto(const int *device_filter, int filter_len,
                                 ds4_gpu_config *out,
                                 size_t safety_margin_bytes,
                                 char *errbuf, size_t errbuflen) {
    (void)device_filter; (void)filter_len; (void)errbuf; (void)errbuflen;
    if (!out) return 1;
    memset(out, 0, sizeof(*out));
    out->n_gpus = 1;
    out->device_indices[0] = 0;
    out->vram_bytes[0] = (size_t)ds4_gpu_recommended_working_set_size();
    out->safety_margin_bytes = safety_margin_bytes;
    return 0;
}

int ds4_gpu_pro_q4_expert_table_auto_available(void) { return 0; }

static VkPipeline ds4_vk_pipeline_spec(const unsigned char *spv, size_t len,
                                       uint32_t value, const char *name);

/* ------------------------------------------------------------------ */
/* Q8_0 matvec family (decode projections)                             */
/* ------------------------------------------------------------------ */

typedef struct {
    uint64_t w;        /* Q8_0 weight rows (device address) */
    uint64_t w_raw;    /* raw address of w (window path)    */
    uint64_t x;        /* f32 activations, n_tok x ne00    */
    uint64_t dst;      /* f32 output, n_tok x ne01         */
    uint32_t ne00;     /* in_dim (multiple of 32)          */
    uint32_t ne01;     /* out_dim                          */
    uint32_t n_tok;    /* rows in x / out                  */
    uint32_t pad;
    uint32_t x_tok_stride;   /* 0 = ne00 (toktile only)     */
    uint32_t dst_tok_stride; /* 0 = ne01 (toktile only)     */
} ds4_vk_matvec_q8_0_args;

/* Token-tiled Q8_0 GEMM with hoisted weight decoding (RR rows x TR tokens
 * per wave).  Same per-lane Q8_0 block mapping, same 8-term sumq order and
 * same subgroupAdd(32) tree as the production tiled kernel, which it
 * extends from 2x32 to shape-selected tiles. */
static VkPipeline qwen_q8_0_toktile_pipeline(uint32_t tr, uint32_t rr) {
    uint32_t data[2] = { tr, rr };
    VkSpecializationMapEntry me[2] = {
        { .constantID = 0, .offset = 0, .size = sizeof(uint32_t) },
        { .constantID = 1, .offset = sizeof(uint32_t),
          .size = sizeof(uint32_t) },
    };
    VkSpecializationInfo spec = { .mapEntryCount = 2, .pMapEntries = me,
                                  .dataSize = sizeof(data), .pData = data };
    return ds4_vk_pipeline_get_named(
        vk_matvec_q8_0_toktile_spv, vk_matvec_q8_0_toktile_spv_len, &spec,
        "qwen_q8_0_toktile");
}

/* K-window twin of the token-tiled GEMM (audit #3 etapa 4, pendencia 1):
 * same RR x TR register tile and arithmetic as qwen_q8_0_toktile_pipeline,
 * with the weight block window (nb_full/k_off_blocks) of the kslice. */
static VkPipeline q8_0_kslice_toktile_pipeline(uint32_t tr, uint32_t rr) {
    uint32_t data[2] = { tr, rr };
    VkSpecializationMapEntry me[2] = {
        { .constantID = 0, .offset = 0, .size = sizeof(uint32_t) },
        { .constantID = 1, .offset = sizeof(uint32_t),
          .size = sizeof(uint32_t) },
    };
    VkSpecializationInfo spec = { .mapEntryCount = 2, .pMapEntries = me,
                                  .dataSize = sizeof(data), .pData = data };
    return ds4_vk_pipeline_get_named(
        vk_matvec_q8_0_kslice_toktile_spv,
        vk_matvec_q8_0_kslice_toktile_spv_len, &spec,
        "q8_0_kslice_toktile");
}

static bool g_q8_coopmat_enabled; /* set pelo engine (família DeepSeek) */

void ds4_gpu_set_q8_coopmat(bool enable) {
    g_q8_coopmat_enabled = enable;
}

/* Campanha decode M=1 (2026-09-28): geometria larga (256 lanes/row) do
 * RMSNorm.  O kernel narrow (1 wave de 32 lanes/row) tem uma cadeia de
 * n/32 somas dependentes por lane e fica latency-bound no decode M=1:
 * n=4096 mede 573 us/linha em cadeia contra 46 us da wide (M18).  A wide
 * também ganha nas shapes de prefill (rows>=1024) e é neutra em n=16384.
 * Vale só para o DeepSeek V4 (o engine liga pelo family); as famílias com
 * gates byte-exatos continuam no narrow, exceto o caminho HC 2560 do Qwen
 * que já usava a wide por validação própria.  Kill switch
 * `DS4_VK_RMS_WIDE=0` volta ao narrow em todos os shapes DeepSeek. */
static bool g_wide_rms_norm_enabled;

void ds4_gpu_set_wide_rms_norm(bool enable) {
    g_wide_rms_norm_enabled = enable;
}

static bool ds4_vk_rms_norm_wide_requested(void) {
    const char *env = getenv("DS4_VK_RMS_WIDE");
    if (env && env[0] &&
        (!strcmp(env, "0") || !strcasecmp(env, "false") ||
         !strcasecmp(env, "off") || !strcasecmp(env, "no")))
        return false;
    return true;
}

/* Campanha decode M=1 (2026-09-28): matvec f16 (HC/router/output head) com
 * 256 lanes/row.  Mesmo mecanismo do RMSNorm wide: a narrow itera
 * in_dim/128 vezes por lane com acumulador serial; M19 mede 33,1 vs 12,3 us
 * na shape HC 16384->24 e 29,7 vs 5,1 us em 16384->4.  Vale só com n_tok=1
 * (decode) e no DeepSeek V4 (o engine liga pelo family).  Kill switch
 * `DS4_VK_F16_WIDE=0`. */
static bool g_wide_f16_mv_enabled;

void ds4_gpu_set_wide_f16_mv(bool enable) {
    g_wide_f16_mv_enabled = enable;
}

static bool ds4_vk_f16_wide_requested(void) {
    const char *env = getenv("DS4_VK_F16_WIDE");
    if (env && env[0] &&
        (!strcmp(env, "0") || !strcasecmp(env, "false") ||
         !strcasecmp(env, "off") || !strcasecmp(env, "no")))
        return false;
    return true;
}

static int matvec_q8_0_common_ex(ds4_gpu_tensor *out, const void *model_map,
                                 uint64_t model_size, uint64_t weight_offset,
                                 uint64_t in_dim, uint64_t out_dim,
                                 const ds4_gpu_tensor *x, uint64_t n_tok,
                                 bool tm2_allowed, int nobarrier) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map) return 0;
    if ((in_dim & 31u) != 0 || in_dim > UINT32_MAX ||
        out_dim > UINT32_MAX || n_tok > UINT32_MAX || n_tok == 0)
        return 0;
    const uint64_t blocks = in_dim / 32u;
    const uint64_t row_bytes = blocks * 34u;
    const uint64_t weight_bytes = out_dim * row_bytes;
    if (weight_offset > model_size || weight_bytes > model_size - weight_offset)
        return 0;
    if (ds4_gpu_tensor_bytes(x) < n_tok * in_dim * sizeof(float))
        return 0;
    if (ds4_gpu_tensor_bytes(out) < n_tok * out_dim * sizeof(float))
        return 0;

    const VkDeviceAddress w = ds4_vk_addr_of((const char *)model_map + weight_offset);
    const VkDeviceAddress xa = ds4_vk_addr_of(x->ptr);
    const VkDeviceAddress oa = ds4_vk_addr_of(out->ptr);
    if (!w || !xa || !oa) return 0;

    /* Phase-5 A/B: DS4_VK_Q8_LOAD_MODE=1 selects the uvec4 row-window
     * qs variant (shader spec constant LOAD_MODE). Needs 16 B-aligned
     * rows: ne00 % 256 == 0 (34 B blocks: 34*nb % 16 == 0 iff nb % 8 ==
     * 0) and a 16 B-aligned weight address; otherwise it degrades to
     * scalar. Read per call so the parity harness can A/B in-process. */
    static bool g_q8_mode_printed;
    const char *q8_env = getenv("DS4_VK_Q8_LOAD_MODE");
    int q8_mode = q8_env ? atoi(q8_env) : 0;
    if (q8_mode != 0 && q8_mode != 1) q8_mode = 0;
    if (q8_mode == 1 &&
        ((in_dim % 256u) != 0 || (w & 15u) != 0)) {
        fprintf(stderr, "ds4: Q8_0 window mode degraded to scalar "
                        "(ne00=%llu)\n", (unsigned long long)in_dim);
        q8_mode = 0;
    }
    if (!g_q8_mode_printed) {
        fprintf(stderr, "ds4: Q8_0 matvec LOAD_MODE=%d (0=scalar i8, "
                        "1=uvec4 windows)\n", q8_mode);
        g_q8_mode_printed = true;
    }
    VkPipeline pipeline = ds4_vk_pipeline_spec(vk_matvec_q8_0_spv,
                                               vk_matvec_q8_0_spv_len,
                                               (uint32_t)q8_mode,
                                               "matvec_q8_0");
    if (!pipeline) return 0;

    ds4_vk_matvec_q8_0_args args = {
        .w = w, .w_raw = w, .x = xa, .dst = oa,
        .ne00 = (uint32_t)in_dim, .ne01 = (uint32_t)out_dim,
        .n_tok = (uint32_t)n_tok };

    /* Dedicated two-token tile for the exact verify-band HC down/up
     * projections.  Only the explicit HC entry sets tm2_allowed; the
     * kernel is inert without DS4_QWEN_HC_TM2 and is used only under the
     * scalar LOAD_MODE=0 contract it mirrors (mode 1 falls back). */
    VkPipeline tm2_pipeline = NULL;
    const char *tm2_env = getenv("DS4_QWEN_HC_TM2");
    const bool tm2_enabled = tm2_env && tm2_env[0] &&
        strcmp(tm2_env, "0") != 0 && strcasecmp(tm2_env, "false") != 0 &&
        strcasecmp(tm2_env, "off") != 0;
    if (tm2_allowed && tm2_enabled && q8_mode == 0 && n_tok == 2u) {
        tm2_pipeline = ds4_vk_pipeline_get(vk_matvec_q8_0_tm2_spv,
                                           vk_matvec_q8_0_tm2_spv_len,
                                           NULL);
        static bool reported_tm2;
        if (tm2_pipeline && !reported_tm2) {
            fprintf(stderr,
                    "ds4: Qwen Q8_0 TM=2 HC path active (two tokens, one "
                    "weight load; M=1 per-row arithmetic)\n");
            reported_tm2 = true;
        }
    }
    if (tm2_pipeline && n_tok == 2u) {
        if (nobarrier)
            return ds4_vk_dispatch_nobarrier(tm2_pipeline, &args,
                                             sizeof(args),
                                             (uint32_t)out_dim, 1u, 1);
        return ds4_vk_dispatch(tm2_pipeline, &args, sizeof(args),
                               (uint32_t)out_dim, 1u, 1);
    }

    /* Rank 13 (AUDIT §3): caminho cooperative-matrix f16, opt-in para o
     * A/B (`DS4_VK_Q8_COOPMAT=1`).  Pesos Q8_0 -> f16 num scratch por
     * chamada e x f32 -> f16, depois o GEMM coopmat 16x64 (a linha de peso
     * A é carregada 1x por 64 tokens; M15 mediu 3,2-3,3x no q_a/q_b).  Só
     * layouts contíguos nesta primeira integração — o output_a (com
     * strides de grupo) fica no toktile.  A precisão muda (f16), então a
     * promoção exige o gate de logits/trajetória. */
    const char *cm_env = getenv("DS4_VK_Q8_COOPMAT");
    bool coopmat_on = g_q8_coopmat_enabled;
    if (cm_env && cm_env[0] == '1') coopmat_on = true;
    if (cm_env && cm_env[0] == '0' && cm_env[1] == '\0') coopmat_on = false;
    /* A04: tails of 1..15 tokens.  The coopmat store is a full 16-token
     * fragment, so a non-multiple-of-16 M cannot run whole through CM.
     * The prefix (M & ~15) goes through CM and the remaining rows fall
     * through to the token-tiled/baseline kernel with an offset address
     * (rows are independent).  PROMOVIDO em 2026-09-23 após: parity 63/0
     * (fronteira bit-exata), E2E 1016 tok 44,21 -> 52,40 t/s (+18,5%),
     * frontier argmax idêntico/top8 8/8 (rms 0,44) e trajetória 12/16
     * (divergência num token de margem 0,23).  Kill switch: =0. */
    const char *cm_tail_env = getenv("DS4_VK_Q8_COOPMAT_TAIL");
    const bool cm_tail_ok =
        !(cm_tail_env && cm_tail_env[0] == '0' && cm_tail_env[1] == '\0');
    /* Diagnóstico único do override TP (Etapa 4.2): mostra por que o CM não
     * entrou no par quando DS4_VK_Q8_COOPMAT_TP=1 foi pedido. */
    {
        static int tp_diag;
        const char *tp_dbg = getenv("DS4_VK_Q8_COOPMAT_TP");
        if (!tp_diag && ds4_vk_tp_world_is_two() && tp_dbg &&
            tp_dbg[0] == '1') {
            tp_diag = 1;
            fprintf(stderr, "ds4: q8cm-tp diag coopmat_on=%d has_coopmat=%d "
                            "tp_ok=%d n_tok=%llu in_dim=%llu out_dim=%llu "
                            "x_stride=%u dst_stride=%u tail_ok=%d\n",
                    coopmat_on, g_vk.has_coopmat,
                    ds4_vk_q8_coopmat_tp_ok(), (unsigned long long)n_tok,
                    (unsigned long long)in_dim, (unsigned long long)out_dim,
                    args.x_tok_stride, args.dst_tok_stride, cm_tail_ok);
        }
    }
    if (coopmat_on && g_vk.has_coopmat &&
        /* TP-EP: o par ficou gateado em 2026-09-22 depois de um ring reset
         * atribuído ao addressing do shard; o audit de 2026-09-23 mostrou
         * que o crash daquela data era o free imediato do scratch (já
         * corrigido com retire) e pediu um override experimental.  Default
         * continua fora até a qualificação do par; DS4_VK_Q8_COOPMAT_TP=1
         * força, =0 mantém o toktile. */
        (!ds4_vk_tp_world_is_two() || ds4_vk_q8_coopmat_tp_ok()) &&
        n_tok >= 64u && (cm_tail_ok || (n_tok & 15u) == 0) &&
        (in_dim & 31u) == 0 &&
        (out_dim & 15u) == 0 && args.x_tok_stride == 0u &&
        args.dst_tok_stride == 0u) {
        const uint32_t n_cm = (uint32_t)(n_tok & ~15ull);
        /* AUDIT-2026-10-11 D4: o tile C16x64 (4 acumuladores, 64 tokens
         * por WG) amortiza o dequant do peso em 64 tokens e é bit-exato vs
         * o caminho convertido nos shapes/M qualificados. Default = tile64;
         * DS4_VK_Q8_CM_TILE=0 restaura conversão+CM, =16 força a ilha C16x16
         * de diagnóstico. O seletor por shape descrito em notas anteriores
         * foi substituído após a integração C16x64 positiva. */
        const char *cm_tile_env = getenv("DS4_VK_Q8_CM_TILE");
        const int cm_tile_mode = cm_tile_env ? atoi(cm_tile_env) : 1;
        const bool cm_tile = cm_tile_mode != 0;
        const bool cm_tile16 = cm_tile_mode == 16;
        if (!cm_tile) {
            const uint64_t wf16_bytes = (uint64_t)out_dim * in_dim * 2u;
            if (!g_q8cm_wf16 || g_q8cm_wf16_bytes < wf16_bytes) {
                if (g_q8cm_wf16) ds4_vk_retire_tensor(g_q8cm_wf16);
                g_q8cm_wf16 = ds4_gpu_tensor_alloc(wf16_bytes);
                g_q8cm_wf16_bytes = wf16_bytes;
                if (!g_q8cm_wf16) return 0;
            }
            ds4_vk_q8_to_f16_args dq = {
                .src = w, .dst = ds4_vk_addr_of(g_q8cm_wf16->ptr),
                .n_blocks = (uint32_t)((uint64_t)out_dim * (in_dim / 32u)) };
            if (!dq.src || !dq.dst) return 0;
            VkPipeline dqp = ds4_vk_pipeline_get(vk_q8_0_to_f16_spv,
                                                 vk_q8_0_to_f16_spv_len, NULL);
            if (!dqp) return 0;
            if (!ds4_vk_dispatch(dqp, &dq, sizeof(dq),
                                 (dq.n_blocks + 255u) / 256u, 1, 1))
                return 0;
        }
        const uint64_t xf16_bytes = (uint64_t)n_cm * in_dim * 2u;
        if (!g_q8cm_xf16 || g_q8cm_xf16_bytes < xf16_bytes) {
            if (g_q8cm_xf16) ds4_vk_retire_tensor(g_q8cm_xf16);
            g_q8cm_xf16 = ds4_gpu_tensor_alloc(xf16_bytes);
            g_q8cm_xf16_bytes = xf16_bytes;
            if (!g_q8cm_xf16) return 0;
        }
        if (!ds4_gpu_qwen_f32_to_packed_rows_tensor(g_q8cm_xf16, x,
                                                    (uint32_t)in_dim,
                                                    n_cm, 1u))
            return 0;
        ds4_vk_q8cm_args cm = {
                         .a = cm_tile ? w
                                      : ds4_vk_addr_of(g_q8cm_wf16->ptr),
                         .b = ds4_vk_addr_of(g_q8cm_xf16->ptr),
                         .c = oa,
                         .in_dim = (uint32_t)in_dim,
                         .out_dim = (uint32_t)out_dim,
                         .n_tok = n_cm };
        if (!cm.a || !cm.b || !cm.c) return 0;
        VkPipeline cmp = cm_tile
            ? (cm_tile16
                   ? ds4_vk_pipeline_get(vk_matvec_q8_0_coopmat_tile_spv,
                                         vk_matvec_q8_0_coopmat_tile_spv_len,
                                         NULL)
                   : ds4_vk_pipeline_get(vk_matvec_q8_0_coopmat_tile64_spv,
                                         vk_matvec_q8_0_coopmat_tile64_spv_len,
                                         NULL))
            : ds4_vk_pipeline_get(vk_matvec_q8_0_coopmat_spv,
                                  vk_matvec_q8_0_coopmat_spv_len, NULL);
        if (!cmp) return 0;
        if (!ds4_vk_dispatch(cmp, &cm, sizeof(cm),
                             ((uint32_t)out_dim + 15u) / 16u,
                             cm_tile ? (cm_tile16 ? (n_cm + 15u) / 16u
                                                  : (n_cm + 63u) / 64u)
                                     : (n_cm + 63u) / 64u, 1))
            return 0;
        g_q8cm_dispatch_count++;
        if (n_cm == n_tok) return 1;
        /* tail: rows [n_cm, n_tok) through the regular kernels */
        args.x = xa + (uint64_t)n_cm * in_dim * sizeof(float);
        args.dst = oa + (uint64_t)n_cm * out_dim * sizeof(float);
        args.n_tok = (uint32_t)(n_tok - n_cm);
        n_tok -= n_cm;
    }

    /* Token-tiled Q8_0 GEMM with hoisted weight decoding: prefill production
     * default (bit-exact vs the 2x32 tiled kernel by construction).  Island
     * and in-graph: HC down [10240->320] 94,1 -> 63,6 ms/chunk (1,48x),
     * HC up [320->10240] 116,9 -> 95,6 ms (1,22x) and shared down
     * [640->2560] 21,5 -> 16,2 ms (1,33x) at M=128.  Both contraction and
     * expansion shapes keep the same per-lane Q8_0 mapping and reduction
     * tree; the rollback variable restores the 2x32 tiled kernel. */
    static int g_q8_toktile_printed;
    const char *q8tt_env = getenv("DS4_QWEN_EXPERIMENTAL_Q8_TOKTILE");
    const bool q8tt_off = q8tt_env && q8tt_env[0] &&
        (strcmp(q8tt_env, "0") == 0 ||
         strcasecmp(q8tt_env, "false") == 0 ||
         strcasecmp(q8tt_env, "off") == 0);
    /* AUDIT-2026-09-29 A05: the DSpark verify band (2..8 rows) used to fall
     * to the baseline (out_dim, n_tok) grid, re-decoding every weight row
     * once per speculative token.  The token-tiled kernel keeps the same
     * per-lane mapping and reduction tree; with TR=8 a B=5 verify reads
     * each weight row once instead of five times.  Kill switch
     * DS4_VK_Q8_TOKTILE_SMALLN=0. */
    const char *q8sn_env = getenv("DS4_VK_Q8_TOKTILE_SMALLN");
    const bool q8_toktile_small = !q8tt_off && out_dim >= 2u &&
        n_tok >= 2u && n_tok < 32u &&
        !(q8sn_env && q8sn_env[0] == '0' && q8sn_env[1] == '\0');
    const bool q8_toktile = !q8tt_off && n_tok >= 32u && out_dim >= 2u;
    if (q8_toktile || q8_toktile_small) {
        /* Island-selected geometry (bit-exact for every (rr,tr)):
         * contraction-heavy shapes (in_dim >= out_dim: HC down) run 5x12
         * (1.43-1.46x); expansion shapes (HC up, shared down) run 3x16
         * (up 1.22-1.23x, shared 1.33-1.35x) at M=128..512. */
        /* Campaign 3 geometry sweep at M=1024 (real DeepSeek shapes):
         * contraction shapes prefer 3x16 (q_a/out_b/shared), except
         * small-out_dim ones (kv 512, HC down 320) where 5x12 still
         * wins; expansion keeps 3x16. Every geometry is bit-exact. */
        const bool contraction = in_dim >= out_dim;
        const bool small_out = out_dim < 1024u;
        uint32_t rr = (contraction && small_out) ? 5u : 3u;
        /* Small-n: use TR exactly equal to the batch so no lane in the
         * register tile is wasted (the verify band is 2..8). */
        uint32_t tr = q8_toktile_small ? (n_tok <= 8u ? (uint32_t)n_tok : 8u) :
                      ((contraction && small_out) ? 12u : 16u);
        const char *rr_env = getenv("DS4_QWEN_Q8_TOKTILE_RR");
        const char *tr_env = getenv("DS4_QWEN_Q8_TOKTILE_TR");
        if (rr_env && rr_env[0]) {
            const long v = strtol(rr_env, NULL, 10);
            if (v >= 1 && v <= 64) rr = (uint32_t)v;
        }
        if (tr_env && tr_env[0]) {
            const long v = strtol(tr_env, NULL, 10);
            if (v >= 1 && v <= 64) tr = (uint32_t)v;
        }
        VkPipeline tt = qwen_q8_0_toktile_pipeline(tr, rr);
        if (tt) {
            if (!g_q8_toktile_printed) {
                fprintf(stderr,
                        "ds4: Q8_0 token-tiled GEMM active "
                        "(rr=%u tr=%u%s; set "
                        "DS4_QWEN_EXPERIMENTAL_Q8_TOKTILE=0 to roll back)\n",
                        rr, tr, q8_toktile_small ? " small-n" : "");
                g_q8_toktile_printed = 1;
            }
            const uint32_t gx = ((uint32_t)out_dim + rr - 1u) / rr;
            const uint32_t gy = ((uint32_t)n_tok + tr - 1u) / tr;
            if (nobarrier)
                return ds4_vk_dispatch_nobarrier(tt, &args, sizeof(args),
                                                 gx, gy, 1);
            return ds4_vk_dispatch(tt, &args, sizeof(args), gx, gy, 1);
        }
    }

    /* OT-5.3: the token-tiled GEMM variant is the DEFAULT for n_tok >= 32
     * (vk_matvec_q8_0_tiled.comp: one wave per (2 rows, 32-token tile),
     * weights loaded once and reused for 32 tokens -> weight DRAM
     * traffic /32, x shared by 2 rows; bit-exact same per-lane
     * accumulation order). Measured: prefill +27.8% (1024-token chunk)
     * / +32% (1729-token ubatch), tokens identical, parity 1752/1752.
     * DS4_VK_Q8_TILED=0 forces the baseline (row, token) kernel; the
     * env also gates the A/B for the 780M. Needs n_tok >= 32 and
     * out_dim >= 2; smaller batches keep the baseline. */
    static int g_q8_tiled_printed;
    const char *q8t_env = getenv("DS4_VK_Q8_TILED");
    const bool q8_tiled = n_tok >= 32u && out_dim >= 2u &&
                          !(q8t_env && q8t_env[0] == '0');
    if (q8_tiled && !g_q8_tiled_printed) {
        fprintf(stderr, "ds4: Q8_0 matvec tiled kernel (n_tok=%llu)\n",
                (unsigned long long)n_tok);
        g_q8_tiled_printed = 1;
    }
    if (q8_tiled) {
        VkPipeline tp = ds4_vk_pipeline_get(vk_matvec_q8_0_tiled_spv,
                                            vk_matvec_q8_0_tiled_spv_len,
                                            NULL);
        if (!tp) return 0;
        const uint32_t tiles = ((uint32_t)n_tok + 31u) / 32u;
        const uint32_t row_groups = ((uint32_t)out_dim + 1u) / 2u;
        if (nobarrier)
            return ds4_vk_dispatch_nobarrier(tp, &args, sizeof(args),
                                             row_groups, tiles, 1);
        return ds4_vk_dispatch(tp, &args, sizeof(args),
                               row_groups, tiles, 1);
    }
    if (nobarrier)
        return ds4_vk_dispatch_nobarrier(pipeline, &args, sizeof(args),
                                         (uint32_t)out_dim, (uint32_t)n_tok, 1);
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (uint32_t)out_dim, (uint32_t)n_tok, 1);
}

static int matvec_q8_0_common(ds4_gpu_tensor *out, const void *model_map,
                              uint64_t model_size, uint64_t weight_offset,
                              uint64_t in_dim, uint64_t out_dim,
                              const ds4_gpu_tensor *x, uint64_t n_tok) {
    return matvec_q8_0_common_ex(out, model_map, model_size, weight_offset,
                                 in_dim, out_dim, x, n_tok, false, 0);
}

int ds4_gpu_matmul_q8_0_tensor(ds4_gpu_tensor *out, const void *model_map,
                               uint64_t model_size, uint64_t weight_offset,
                               uint64_t in_dim, uint64_t out_dim,
                               const ds4_gpu_tensor *x, uint64_t n_tok) {
    return matvec_q8_0_common(out, model_map, model_size, weight_offset,
                              in_dim, out_dim, x, n_tok);
}

/* Q8_0 matvec over a device-resident weight tensor (compact shortlist rows).
 * The weights are raw canonical Q8_0 blocks in a ds4_gpu_tensor instead of the
 * model map; the kernel, dispatch geometry and accumulation order are the
 * production n_tok == 1 baseline, so per-row results are identical. */
int ds4_gpu_matmul_q8_0_device_tensor(ds4_gpu_tensor *out,
                                      const ds4_gpu_tensor *w_dev,
                                      uint64_t in_dim, uint64_t out_dim,
                                      const ds4_gpu_tensor *x,
                                      uint64_t n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !w_dev || !x || in_dim == 0 || out_dim == 0 || n_tok == 0 ||
        (in_dim & 31u) != 0 || in_dim > UINT32_MAX ||
        out_dim > UINT32_MAX || n_tok > UINT32_MAX)
        return 0;
    const uint64_t blocks = in_dim / 32u;
    const uint64_t row_bytes = blocks * 34u;
    if (out_dim > UINT64_MAX / row_bytes ||
        ds4_gpu_tensor_bytes(w_dev) < out_dim * row_bytes ||
        ds4_gpu_tensor_bytes(x) < n_tok * in_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < n_tok * out_dim * sizeof(float))
        return 0;
    VkPipeline pipeline = ds4_vk_pipeline_spec(vk_matvec_q8_0_spv,
                                               vk_matvec_q8_0_spv_len,
                                               0u, "matvec_q8_0");
    if (!pipeline) return 0;
    ds4_vk_matvec_q8_0_args args = {
        .w = ds4_vk_addr_of(w_dev->ptr),
        .w_raw = ds4_vk_addr_of(w_dev->ptr),
        .x = ds4_vk_addr_of(x->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .ne00 = (uint32_t)in_dim, .ne01 = (uint32_t)out_dim,
        .n_tok = (uint32_t)n_tok };
    if (!args.w || !args.x || !args.dst) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (uint32_t)out_dim, (uint32_t)n_tok, 1);
}

/* MTP predictor MoE reduction (weights x expert outputs + shared expert).
 * See vulkan/shaders/vk_mtp_moe_reduce.comp; per-element order matches the
 * host accumulation it replaces.  R5: the routed weights and the raw shared
 * logit are device tensors; the shader applies the shared sigmoid, so the
 * host neither reads the scalar back nor uploads a precomputed gate. */
int ds4_gpu_mtp_moe_reduce_tensor(ds4_gpu_tensor *out,
                                  const ds4_gpu_tensor *exp,
                                  const ds4_gpu_tensor *w,
                                  const ds4_gpu_tensor *sg,
                                  const ds4_gpu_tensor *shared,
                                  uint32_t k, uint32_t e) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !exp || !w || !sg || !shared || k == 0 || e == 0) return 0;
    if (ds4_gpu_tensor_bytes(exp) < (uint64_t)k * e * sizeof(float) ||
        ds4_gpu_tensor_bytes(w) < (uint64_t)k * sizeof(float) ||
        ds4_gpu_tensor_bytes(sg) < sizeof(float) ||
        ds4_gpu_tensor_bytes(shared) < (uint64_t)e * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < (uint64_t)e * sizeof(float))
        return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(vk_mtp_moe_reduce_spv,
                                              vk_mtp_moe_reduce_spv_len,
                                              NULL);
    if (!pipeline) return 0;
    struct {
        uint64_t exp, w, sg, shared, out;
        uint32_t k, e, pad0, pad1;
    } args = {
        .exp = ds4_vk_addr_of(exp->ptr),
        .w = ds4_vk_addr_of(w->ptr),
        .sg = ds4_vk_addr_of(sg->ptr),
        .shared = ds4_vk_addr_of(shared->ptr),
        .out = ds4_vk_addr_of(out->ptr),
        .k = k, .e = e, .pad0 = 0u, .pad1 = 0u };
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (e + 255u) / 256u, 1, 1);
}

/* Explicit HC entry: the only caller allowed to select the dedicated TM=2
 * Q8_0 kernel (HC down/up at n_tok == 2).  Behaves exactly like
 * ds4_gpu_matmul_q8_0_tensor when DS4_QWEN_HC_TM2 is unset or the shape
 * cannot use the tile. */
int ds4_gpu_matmul_q8_0_tm2_tensor(ds4_gpu_tensor *out,
                                   const void *model_map,
                                   uint64_t model_size,
                                   uint64_t weight_offset,
                                   uint64_t in_dim, uint64_t out_dim,
                                   const ds4_gpu_tensor *x,
                                   uint64_t n_tok) {
    return matvec_q8_0_common_ex(out, model_map, model_size, weight_offset,
                                 in_dim, out_dim, x, n_tok, true, 0);
}

/* R1 (AUDIT-2026-09-19 §9): resolved small-M composition for the
 * row-independent Q8_0 projections (HC down/up, output HC).  The dedicated
 * TM=2 tile loads the weight matrix once for two tokens and is bit-exact
 * with the M=1 per-row kernel; for n_tok in 3..5 this entry splits the band
 * into complete pairs plus one M=1 tail so the weights are read
 * ceil(n_tok/2) times instead of n_tok.  Outside that window, or without
 * DS4_QWEN_HC_TM2, or under Q8 window LOAD_MODE=1 (where the TM=2 selector
 * degrades), it is a single generic batched dispatch. */
int ds4_gpu_matmul_q8_0_small_m_tensor(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
        const ds4_gpu_tensor *x, uint64_t n_tok) {
    if (!out || !x || !model_map || n_tok == 0u || n_tok > 5u ||
        in_dim == 0u || out_dim == 0u ||
        in_dim > UINT64_MAX / sizeof(float) ||
        out_dim > UINT64_MAX / sizeof(float))
        return ds4_gpu_matmul_q8_0_tensor(
            out, model_map, model_size, weight_offset, in_dim, out_dim, x,
            n_tok);
    const char *sm_env = getenv("DS4_QWEN_MTP_SMALL_M");
    const bool small_m_enabled = !sm_env || !sm_env[0] ||
        (strcmp(sm_env, "0") != 0 && strcasecmp(sm_env, "false") != 0 &&
         strcasecmp(sm_env, "off") != 0);
    if (!small_m_enabled) {
        /* Pre-R1 dispatch: the native TM=2 tile at two tokens, the generic
         * batched kernel otherwise. */
        return n_tok == 2u
            ? ds4_gpu_matmul_q8_0_tm2_tensor(
                  out, model_map, model_size, weight_offset, in_dim,
                  out_dim, x, n_tok)
            : ds4_gpu_matmul_q8_0_tensor(
                  out, model_map, model_size, weight_offset, in_dim,
                  out_dim, x, n_tok);
    }
    const char *tm2_env = getenv("DS4_QWEN_HC_TM2");
    const bool tm2_enabled = tm2_env && tm2_env[0] &&
        strcmp(tm2_env, "0") != 0 && strcasecmp(tm2_env, "false") != 0 &&
        strcasecmp(tm2_env, "off") != 0;
    const char *lm = getenv("DS4_VK_Q8_LOAD_MODE");
    const int q8_mode = lm ? atoi(lm) : 0;
    if (!tm2_enabled || q8_mode != 0)
        return ds4_gpu_matmul_q8_0_tensor(
            out, model_map, model_size, weight_offset, in_dim, out_dim, x,
            n_tok);
    const uint64_t in_row = in_dim * sizeof(float);
    const uint64_t out_row = out_dim * sizeof(float);
    uint64_t t = 0;
    while (n_tok - t >= 2u) {
        ds4_gpu_tensor *xa = ds4_gpu_tensor_view(
            (ds4_gpu_tensor *)x, t * in_row, 2u * in_row);
        ds4_gpu_tensor *oa = ds4_gpu_tensor_view(
            out, t * out_row, 2u * out_row);
        const int rc = xa && oa &&
            ds4_gpu_matmul_q8_0_tm2_tensor(oa, model_map, model_size,
                                           weight_offset, in_dim, out_dim,
                                           xa, 2u);
        ds4_gpu_tensor_free(xa);
        ds4_gpu_tensor_free(oa);
        if (!rc) return 0;
        t += 2u;
    }
    if (t < n_tok) {
        ds4_gpu_tensor *xa = ds4_gpu_tensor_view(
            (ds4_gpu_tensor *)x, t * in_row, in_row);
        ds4_gpu_tensor *oa = ds4_gpu_tensor_view(
            out, t * out_row, out_row);
        const int rc = xa && oa &&
            ds4_gpu_matmul_q8_0_tensor(oa, model_map, model_size,
                                       weight_offset, in_dim, out_dim, xa,
                                       1u);
        ds4_gpu_tensor_free(xa);
        ds4_gpu_tensor_free(oa);
        if (!rc) return 0;
    }
    return 1;
}

/* HC-specific rows2 probe.  This intentionally bypasses the generic Q8_0
 * selector (including its prefill-tiled branch): the only experiment here is
 * changing the decode row geometry from one output row/WG to two.  The
 * shader keeps the production scalar Q8_0 weight path and the 48-byte ABI. */
int ds4_gpu_matmul_q8_0_rows2_tensor(ds4_gpu_tensor *out,
                                    const void *model_map,
                                    uint64_t model_size,
                                    uint64_t weight_offset,
                                    uint64_t in_dim, uint64_t out_dim,
                                    const ds4_gpu_tensor *x,
                                    uint64_t n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map || out_dim == 0 ||
        (in_dim & 31u) != 0 || in_dim > UINT32_MAX ||
        out_dim > UINT32_MAX || n_tok > UINT32_MAX || n_tok == 0)
        return 0;
    const uint64_t blocks = in_dim / 32u;
    const uint64_t row_bytes = blocks * 34u;
    const uint64_t weight_bytes = out_dim * row_bytes;
    if (weight_offset > model_size ||
        weight_bytes > model_size - weight_offset ||
        ds4_gpu_tensor_bytes(x) < n_tok * in_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < n_tok * out_dim * sizeof(float))
        return 0;

    const VkDeviceAddress w = ds4_vk_addr_of(
        (const char *)model_map + weight_offset);
    const VkDeviceAddress xa = ds4_vk_addr_of(x->ptr);
    const VkDeviceAddress oa = ds4_vk_addr_of(out->ptr);
    if (!w || !xa || !oa) return 0;

    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_matvec_q8_0_f32_rows2_spv,
        vk_matvec_q8_0_f32_rows2_spv_len, NULL);
    if (!pipeline) return 0;
    ds4_vk_matvec_q8_0_args args = {
        .w = w, .w_raw = w, .x = xa, .dst = oa,
        .ne00 = (uint32_t)in_dim, .ne01 = (uint32_t)out_dim,
        .n_tok = (uint32_t)n_tok };
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           ((uint32_t)out_dim + 1u) / 2u,
                           (uint32_t)n_tok, 1);
}

int ds4_gpu_matmul_q8_0_rows_scalar_tensor(ds4_gpu_tensor *out,
                                           const void *model_map,
                                           uint64_t model_size,
                                           uint64_t weight_offset,
                                           uint64_t in_dim, uint64_t out_dim,
                                           const ds4_gpu_tensor *x,
                                           uint64_t n_tok) {
    return matvec_q8_0_common(out, model_map, model_size, weight_offset,
                              in_dim, out_dim, x, n_tok);
}

int ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(ds4_gpu_tensor *out,
                                                 const void *model_map,
                                                 uint64_t model_size,
                                                 uint64_t weight_offset,
                                                 uint64_t in_dim,
                                                 uint64_t out_dim,
                                                 const ds4_gpu_tensor *x,
                                                 uint32_t n_rows) {
    return matvec_q8_0_common(out, model_map, model_size, weight_offset,
                              in_dim, out_dim, x, n_rows);
}

/* ---- Q + indexer-Q dual projection (plan_prefill.md) ----------------
 *
 * attn_q_b and indexer.attn_q_b consume the SAME qr_norm activation; the
 * engine otherwise issues two full Q8_0 matvec dispatches (two x streams
 * + an extra launch/barrier per layer). One stacked dispatch produces
 * both outputs; per-row math is bit-exact vs matvec_q8_0_common_ex
 * (scalar qs path only -- the window LOAD_MODE is not ported here).
 * Kill switch: DS4_VK_DISABLE_Q_IQ_DUAL=1 forces the portable pair. */
typedef struct {
    uint64_t w0;
    uint64_t x;
    uint64_t dst0;
    uint64_t w1;
    uint64_t dst1;
    uint32_t ne00;
    uint32_t ne01_0;
    uint32_t ne01_1;
    uint32_t n_tok;
} ds4_vk_matvec_q8_0_dual_args;

int ds4_gpu_matmul_q8_0_dual_tensor(ds4_gpu_tensor *out0,
                                    ds4_gpu_tensor *out1,
                                    const void *model_map,
                                    uint64_t model_size,
                                    uint64_t weight0_offset,
                                    uint64_t weight1_offset,
                                    uint64_t in_dim,
                                    uint64_t out0_dim,
                                    uint64_t out1_dim,
                                    const ds4_gpu_tensor *x,
                                    uint64_t n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    static int g_dual_disabled = -1;
    if (g_dual_disabled < 0) g_dual_disabled = getenv("DS4_VK_DISABLE_Q_IQ_DUAL") != NULL;
    if (g_dual_disabled) return 0;
    if (!out0 || !out1 || !x || !model_map) return 0;
    if ((in_dim & 31u) != 0 || in_dim > UINT32_MAX || out0_dim > UINT32_MAX || out1_dim > UINT32_MAX || n_tok > UINT32_MAX || n_tok == 0 || out0_dim == 0 || out1_dim == 0) return 0;
    const uint64_t blocks = in_dim / 32u;
    const uint64_t row_bytes = blocks * 34u;
    const uint64_t w0_bytes = out0_dim * row_bytes;
    const uint64_t w1_bytes = out1_dim * row_bytes;
    if (weight0_offset > model_size || w0_bytes > model_size - weight0_offset) return 0;
    if (weight1_offset > model_size || w1_bytes > model_size - weight1_offset) return 0;
    if (ds4_gpu_tensor_bytes(x) < n_tok * in_dim * sizeof(float)) return 0;
    if (ds4_gpu_tensor_bytes(out0) < n_tok * out0_dim * sizeof(float)) return 0;
    if (ds4_gpu_tensor_bytes(out1) < n_tok * out1_dim * sizeof(float)) return 0;
    const VkDeviceAddress w0a = ds4_vk_addr_of((const char *)model_map + weight0_offset);
    const VkDeviceAddress w1a = ds4_vk_addr_of((const char *)model_map + weight1_offset);
    const VkDeviceAddress xa = ds4_vk_addr_of(x->ptr);
    const VkDeviceAddress o0a = ds4_vk_addr_of(out0->ptr);
    const VkDeviceAddress o1a = ds4_vk_addr_of(out1->ptr);
    if (!w0a || !w1a || !xa || !o0a || !o1a) return 0;
    ds4_vk_matvec_q8_0_dual_args args = { .w0 = w0a, .x = xa, .dst0 = o0a, .w1 = w1a, .dst1 = o1a, .ne00 = (uint32_t)in_dim, .ne01_0 = (uint32_t)out0_dim, .ne01_1 = (uint32_t)out1_dim, .n_tok = (uint32_t)n_tok };
    const char *q8t_env = getenv("DS4_VK_Q8_TILED");
    const bool tiled = n_tok >= 32u && !(q8t_env && q8t_env[0] == '0');
    static bool g_dual_printed;
    if (!g_dual_printed) { fprintf(stderr, "ds4: Q+IQ dual matvec (%s kernel, in=%llu out0=%llu out1=%llu n_tok=%llu)\n", tiled ? "tiled" : "baseline", (unsigned long long)in_dim, (unsigned long long)out0_dim, (unsigned long long)out1_dim, (unsigned long long)n_tok); g_dual_printed = true; }
    if (tiled) {
        VkPipeline tp = ds4_vk_pipeline_get(vk_matvec_q8_0_dual_tiled_spv, vk_matvec_q8_0_dual_tiled_spv_len, NULL);
        if (!tp) return 0;
        const uint32_t total = (uint32_t)(out0_dim + out1_dim);
        const uint32_t tiles = ((uint32_t)n_tok + 31u) / 32u;
        const uint32_t row_groups = (total + 1u) / 2u;
        return ds4_vk_dispatch(tp, &args, sizeof(args), row_groups, tiles, 1);
    }
    VkPipeline p = ds4_vk_pipeline_get(vk_matvec_q8_0_dual_spv, vk_matvec_q8_0_dual_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args), (uint32_t)(out0_dim + out1_dim), (uint32_t)n_tok, 1);
}

/* Qwen4Exp Q5_K matvec.  Q5_K is the first Qwen quantization family ported
 * to Vulkan: it is common in the HC/GDN/full-attention projections and its
 * 176-byte blocks are aligned to the real GGUF layout.  Keep the wrapper
 * strict about QK_K and row bounds so a future graph cannot accidentally
 * dispatch this shader for a different quantization. */
typedef struct {
    uint64_t w, x, dst;
    uint32_t in_dim, out_dim, n_tok, pad;
} ds4_vk_matvec_q5_k_args;

static bool ds4_vk_k_tiled_enabled(uint64_t out_dim, uint64_t n_tok) {
    const char *env = getenv("DS4_VK_K_TILED");
    /* Keep every small Qwen batch on the same baseline kernel.  In
     * particular, a 4-token control chunk must not use tiled while the
     * 3-token replay tail uses baseline: their tiny reduction-order delta
     * is amplified by later recurrent layers. */
    return out_dim >= 2u && n_tok >= 32u &&
           !(env && env[0] == '0');
}

static int ds4_vk_matvec_k_tiled_dispatch(
        VkPipeline pipeline, const ds4_vk_matvec_q5_k_args *args,
        uint64_t out_dim, uint64_t n_tok) {
    if (!pipeline || !args) return 0;
    return ds4_vk_dispatch(pipeline, args, sizeof(*args),
                           ((uint32_t)out_dim + 1u) / 2u,
                           ((uint32_t)n_tok + 31u) / 32u, 1);
}

/* The four-row token-tiled F32 kernels halve the redundant L2 activation
 * traffic of the two-row tiled kernels (each activation element serves four
 * output rows) while keeping the same per-lane K assignment and accumulation
 * order, so the output is bit-identical.  DS4_QWEN_TILED_R4=0 restores the
 * two-row geometry for A/B or driver diagnostics. */
static bool ds4_vk_tiled_r4_enabled(uint64_t out_dim, uint64_t n_tok) {
    const char *env = getenv("DS4_QWEN_TILED_R4");
    if (env && env[0] && (!strcmp(env, "0") ||
        !strcasecmp(env, "false") || !strcasecmp(env, "off")))
        return false;
    return out_dim >= 4u && n_tok >= 32u;
}

static int ds4_vk_matvec_k_tiled_r4_dispatch(
        VkPipeline pipeline, const ds4_vk_matvec_q5_k_args *args,
        uint64_t out_dim, uint64_t n_tok) {
    if (!pipeline || !args) return 0;
    return ds4_vk_dispatch(pipeline, args, sizeof(*args),
                           ((uint32_t)out_dim + 3u) / 4u,
                           ((uint32_t)n_tok + 15u) / 16u, 1);
}

int ds4_gpu_matmul_q5_k_tensor(ds4_gpu_tensor *out,
                               const void *model_map,
                               uint64_t model_size,
                               uint64_t weight_offset,
                               uint64_t in_dim,
                               uint64_t out_dim,
                               const ds4_gpu_tensor *x,
                               uint64_t n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map || in_dim == 0 || out_dim == 0 ||
        n_tok == 0 || (in_dim & 255u) != 0 || in_dim > UINT32_MAX ||
        out_dim > UINT32_MAX || n_tok > UINT32_MAX) return 0;

    const uint64_t blocks_per_row = in_dim / 256u;
    if (blocks_per_row > UINT64_MAX / 176u) return 0;
    const uint64_t row_bytes = blocks_per_row * 176u;
    if (out_dim > UINT64_MAX / row_bytes) return 0;
    const uint64_t weight_bytes = out_dim * row_bytes;
    if (weight_offset > model_size ||
        weight_bytes > model_size - weight_offset ||
        n_tok > UINT64_MAX / in_dim ||
        n_tok * in_dim > UINT64_MAX / sizeof(float) ||
        n_tok * in_dim * sizeof(float) > ds4_gpu_tensor_bytes(x) ||
        n_tok > UINT64_MAX / out_dim ||
        n_tok * out_dim > UINT64_MAX / sizeof(float) ||
        n_tok * out_dim * sizeof(float) > ds4_gpu_tensor_bytes(out)) return 0;

    ds4_vk_matvec_q5_k_args args = {
        .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .x = ds4_vk_addr_of(x->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .in_dim = (uint32_t)in_dim,
        .out_dim = (uint32_t)out_dim,
        .n_tok = (uint32_t)n_tok,
        .pad = 0,
    };
    if (!args.w || !args.x || !args.dst) return 0;
    if (ds4_vk_k_tiled_enabled(out_dim, n_tok)) {
        const bool tiled_r4 = ds4_vk_tiled_r4_enabled(out_dim, n_tok);
        VkPipeline tiled = ds4_vk_pipeline_get(
            tiled_r4 ? vk_matvec_q5_k_tiled_r4_spv
                     : vk_matvec_q5_k_tiled_spv,
            tiled_r4 ? vk_matvec_q5_k_tiled_r4_spv_len
                     : vk_matvec_q5_k_tiled_spv_len,
            NULL);
        const int tiled_rc = tiled_r4
            ? ds4_vk_matvec_k_tiled_r4_dispatch(tiled, &args, out_dim, n_tok)
            : ds4_vk_matvec_k_tiled_dispatch(tiled, &args, out_dim, n_tok);
        if (tiled_rc) return tiled_rc;
    }
    VkPipeline pipeline = ds4_vk_pipeline_get(vk_matvec_q5_k_spv,
                                               vk_matvec_q5_k_spv_len,
                                               NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (uint32_t)out_dim, (uint32_t)n_tok, 1);
}

/* Q4_K and Q6_K share the same conservative wave32/F32-activation geometry
 * as Q5_K.  Keep the bounds and tensor-size contract in one helper; the
 * shader-specific block size is the only layout difference at dispatch. */
static int matvec_k_f32_common(ds4_gpu_tensor *out,
                               const void *model_map,
                               uint64_t model_size,
                               uint64_t weight_offset,
                               uint64_t in_dim,
                               uint64_t out_dim,
                               const ds4_gpu_tensor *x,
                               uint64_t n_tok,
                               uint64_t block_bytes,
                               VkPipeline pipeline,
                               VkPipeline tiled_pipeline,
                               bool tiled_r4,
                               uint32_t rows_per_workgroup,
                               VkPipeline tm2_pipeline) {
    if (!pipeline || !out || !x || !model_map || in_dim == 0 || out_dim == 0 ||
        n_tok == 0 || (in_dim & 255u) != 0 || in_dim > UINT32_MAX ||
        out_dim > UINT32_MAX || n_tok > UINT32_MAX) return 0;

    const uint64_t blocks_per_row = in_dim / 256u;
    if (blocks_per_row > UINT64_MAX / block_bytes) return 0;
    const uint64_t row_bytes = blocks_per_row * block_bytes;
    if (out_dim > UINT64_MAX / row_bytes) return 0;
    const uint64_t weight_bytes = out_dim * row_bytes;
    if (weight_offset > model_size ||
        weight_bytes > model_size - weight_offset ||
        n_tok > UINT64_MAX / in_dim ||
        n_tok * in_dim > UINT64_MAX / sizeof(float) ||
        n_tok * in_dim * sizeof(float) > ds4_gpu_tensor_bytes(x) ||
        n_tok > UINT64_MAX / out_dim ||
        n_tok * out_dim > UINT64_MAX / sizeof(float) ||
        n_tok * out_dim * sizeof(float) > ds4_gpu_tensor_bytes(out)) return 0;

    ds4_vk_matvec_q5_k_args args = {
        .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .x = ds4_vk_addr_of(x->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .in_dim = (uint32_t)in_dim,
        .out_dim = (uint32_t)out_dim,
        .n_tok = (uint32_t)n_tok,
        .pad = 0,
    };
    if (!args.w || !args.x || !args.dst) return 0;
    if (tm2_pipeline && n_tok == 2u) {
        return ds4_vk_dispatch(tm2_pipeline, &args, sizeof(args),
                               ((uint32_t)out_dim + 3u) / 4u, 1u, 1);
    }
    if (tiled_pipeline && ds4_vk_k_tiled_enabled(out_dim, n_tok)) {
        const int tiled_rc = tiled_r4
            ? ds4_vk_matvec_k_tiled_r4_dispatch(tiled_pipeline, &args,
                                                out_dim, n_tok)
            : ds4_vk_matvec_k_tiled_dispatch(tiled_pipeline, &args, out_dim,
                                             n_tok);
        if (tiled_rc) return tiled_rc;
    }
    if (rows_per_workgroup == 0u) rows_per_workgroup = 1u;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           ((uint32_t)out_dim + rows_per_workgroup - 1u) /
                               rows_per_workgroup,
                           (uint32_t)n_tok, 1);
}

/* Qwen4Exp Q4_K F32-activation matvec. */
int ds4_gpu_matmul_q4_k_tensor(ds4_gpu_tensor *out,
                               const void *model_map,
                               uint64_t model_size,
                               uint64_t weight_offset,
                               uint64_t in_dim,
                               uint64_t out_dim,
                               const ds4_gpu_tensor *x,
                               uint64_t n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(vk_matvec_q4_k_spv,
                                               vk_matvec_q4_k_spv_len,
                                               NULL);
    return matvec_k_f32_common(out, model_map, model_size, weight_offset,
                               in_dim, out_dim, x, n_tok, 144u, pipeline,
                               NULL, false, 1u, NULL);
}

/* Qwen4Exp Q6_K F32-activation matvec. */
static int q6_k_f32_impl(ds4_gpu_tensor *out,
                               const void *model_map,
                               uint64_t model_size,
                               uint64_t weight_offset,
                               uint64_t in_dim,
                               uint64_t out_dim,
                               const ds4_gpu_tensor *x,
                               uint64_t n_tok, bool tm2_allowed) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(vk_matvec_q6_k_spv,
                                               vk_matvec_q6_k_spv_len,
                                               NULL);
    uint32_t rows_per_workgroup = 1u;
    if (qwen_vk_rows4_enabled("DS4_QWEN_VULKAN_Q6_F32_ROWS4")) {
        VkPipeline rows4 = ds4_vk_pipeline_get(
            vk_matvec_q6_k_rows4_spv, vk_matvec_q6_k_rows4_spv_len, NULL);
        if (rows4) {
            pipeline = rows4;
            rows_per_workgroup = 4u;
            static bool reported_q6_f32_rows4;
            if (!reported_q6_f32_rows4) {
                fprintf(stderr,
                        "ds4: Qwen Q6_K x F32 shared-activation rows4 path active\n");
                reported_q6_f32_rows4 = true;
            }
        }
    }
    const bool tiled_r4 = ds4_vk_tiled_r4_enabled(out_dim, n_tok);
    VkPipeline tiled_pipeline = ds4_vk_pipeline_get(
        tiled_r4 ? vk_matvec_q6_k_tiled_r4_spv
                 : vk_matvec_q6_k_tiled_spv,
        tiled_r4 ? vk_matvec_q6_k_tiled_r4_spv_len
                 : vk_matvec_q6_k_tiled_spv_len,
        NULL);
    /* Dedicated two-token tile for the exact verify band (QSA attn_k/v and
     * the single GDN Q6 gate layer).  It copies the rows4 F32 arithmetic,
     * so it is valid only while that contract is active; the explicit GDN
     * entry sets tm2_allowed and DS4_QWEN_Q6_F32_TM2 gates it. */
    VkPipeline tm2_pipeline = NULL;
    if (tm2_allowed && rows_per_workgroup == 4u && n_tok == 2u) {
        const char *tm2_env = getenv("DS4_QWEN_Q6_F32_TM2");
        const bool tm2_enabled = tm2_env && tm2_env[0] &&
            strcmp(tm2_env, "0") != 0 &&
            strcasecmp(tm2_env, "false") != 0 &&
            strcasecmp(tm2_env, "off") != 0;
        if (tm2_enabled) {
            tm2_pipeline = ds4_vk_pipeline_get(vk_matvec_q6_k_f32_tm2_spv,
                                               vk_matvec_q6_k_f32_tm2_spv_len,
                                               NULL);
            static bool reported_q6_f32_tm2;
            if (tm2_pipeline && !reported_q6_f32_tm2) {
                fprintf(stderr,
                        "ds4: Qwen Q6_K x F32 TM=2 path active (two "
                        "tokens, one weight load; M=1 per-row arithmetic)\n");
                reported_q6_f32_tm2 = true;
            }
        }
    }
    return matvec_k_f32_common(out, model_map, model_size, weight_offset,
                               in_dim, out_dim, x, n_tok, 210u, pipeline,
                               tiled_pipeline, tiled_r4,
                               rows_per_workgroup, tm2_pipeline);
}

int ds4_gpu_matmul_q6_k_tensor(ds4_gpu_tensor *out,
                               const void *model_map,
                               uint64_t model_size,
                               uint64_t weight_offset,
                               uint64_t in_dim,
                               uint64_t out_dim,
                               const ds4_gpu_tensor *x,
                               uint64_t n_tok) {
    return q6_k_f32_impl(out, model_map, model_size, weight_offset,
                         in_dim, out_dim, x, n_tok, false);
}

/* Explicit verify-band entry: only callers that pass tm2_allowed may select
 * the dedicated two-token Q6_K x F32 tile.  Behaves exactly like
 * ds4_gpu_matmul_q6_k_tensor when DS4_QWEN_Q6_F32_TM2 is unset or the rows4
 * contract is not active. */
int ds4_gpu_matmul_q6_k_f32_tm2_tensor(ds4_gpu_tensor *out,
                                       const void *model_map,
                                       uint64_t model_size,
                                       uint64_t weight_offset,
                                       uint64_t in_dim,
                                       uint64_t out_dim,
                                       const ds4_gpu_tensor *x,
                                       uint64_t n_tok) {
    return q6_k_f32_impl(out, model_map, model_size, weight_offset,
                         in_dim, out_dim, x, n_tok, true);
}

int ds4_gpu_matmul_q6_k_notiled_tensor(ds4_gpu_tensor *out,
                                       const void *model_map,
                                       uint64_t model_size,
                                       uint64_t weight_offset,
                                       uint64_t in_dim,
                                       uint64_t out_dim,
                                       const ds4_gpu_tensor *x,
                                       uint64_t n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(vk_matvec_q6_k_spv,
                                               vk_matvec_q6_k_spv_len,
                                               NULL);
    uint32_t rows_per_workgroup = 1u;
    if (qwen_vk_rows4_enabled("DS4_QWEN_VULKAN_Q6_F32_ROWS4")) {
        VkPipeline rows4 = ds4_vk_pipeline_get(
            vk_matvec_q6_k_rows4_spv, vk_matvec_q6_k_rows4_spv_len, NULL);
        if (rows4) {
            pipeline = rows4;
            rows_per_workgroup = 4u;
        }
    }
    return matvec_k_f32_common(out, model_map, model_size, weight_offset,
                               in_dim, out_dim, x, n_tok, 210u, pipeline,
                               NULL, false, rows_per_workgroup, NULL);
}

/* Experimental token-tiled Q5_K x Q8_K GEMM pipeline (AUDIT-2026-09-12 P0).
 * The shader keeps the exact production arithmetic and only changes the work
 * decomposition: one workgroup decodes each weight block once for TM tokens.
 * TM is a specialization constant. */
static VkPipeline qwen_q5_k_toktile_pipeline(uint32_t tm) {
    uint32_t data = tm;
    VkSpecializationMapEntry me = { .constantID = 0, .offset = 0,
                                    .size = sizeof(data) };
    VkSpecializationInfo spec = { .mapEntryCount = 1, .pMapEntries = &me,
                                  .dataSize = sizeof(data), .pData = &data };
    return ds4_vk_pipeline_get_named(
        vk_matvec_q5_k_q8_k_dp4_rows4_toktile_spv,
        vk_matvec_q5_k_q8_k_dp4_rows4_toktile_spv_len, &spec,
        "qwen_q5_k_q8_k_toktile");
}

/* Qwen4Exp Q5_K × Q8_K matvec. The activation buffer uses the canonical
 * 292-byte block_q8_K layout (f32 d, 256 int8 qs, 16 int16 bsums). The
 * shader does not need bsums for its scalar dot, but retaining the complete
 * GGUF/llama.cpp layout keeps the host quantizer and device view identical. */
static int q5_k_q8_k_impl(ds4_gpu_tensor *out,
                                    const void *model_map,
                                    uint64_t model_size,
                                    uint64_t weight_offset,
                                    uint64_t in_dim,
                                    uint64_t out_dim,
                                    const ds4_gpu_tensor *x,
                                    uint64_t n_tok, bool tm2_allowed) {
    if (!out || !x || !model_map || in_dim == 0 || out_dim == 0 ||
        n_tok == 0 || (in_dim & 255u) != 0 || in_dim > UINT32_MAX ||
        out_dim > UINT32_MAX || n_tok > UINT32_MAX) return 0;

    const uint64_t blocks_per_row = in_dim / 256u;
    if (blocks_per_row > UINT64_MAX / 176u) return 0;
    const uint64_t row_bytes = blocks_per_row * 176u;
    if (out_dim > UINT64_MAX / row_bytes) return 0;
    const uint64_t weight_bytes = out_dim * row_bytes;
    if (weight_offset > model_size ||
        weight_bytes > model_size - weight_offset ||
        blocks_per_row > UINT64_MAX / 292u ||
        n_tok > UINT64_MAX / (blocks_per_row * 292u) ||
        n_tok * blocks_per_row * 292u > ds4_gpu_tensor_bytes(x) ||
        n_tok > UINT64_MAX / out_dim ||
        n_tok * out_dim > UINT64_MAX / sizeof(float) ||
        n_tok * out_dim * sizeof(float) > ds4_gpu_tensor_bytes(out)) return 0;

    ds4_vk_matvec_q5_k_args args = {
        .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .x = ds4_vk_addr_of(x->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .in_dim = (uint32_t)in_dim,
        .out_dim = (uint32_t)out_dim,
        .n_tok = (uint32_t)n_tok,
        .pad = 0,
    };
    if (!args.w || !args.x || !args.dst) return 0;
    /* Wave32 rows4 is the preferred Q5_K x Q8_K path on GFX11.  It stages
     * each 256-value Q8_K block once in LDS and feeds four output rows, which
     * removes the dominant redundant activation/weight traffic even for the
     * one-token QSA/GDN projections.  The packed activation LDS representation
     * is now the production default; set the packed-activation variable to 0
     * for the original rows4 baseline/debug fallback.  Capability checks
     * retain the scalar fallback on devices without clustered subgroups or
     * integer-dot4. */
    bool rows4 = qwen_vk_dot_rows4_enabled("DS4_QWEN_VULKAN_Q5_ROWS4");
    bool bcast = rows4 && qwen_vk_matvec_v2_enabled(
        "DS4_QWEN_EXPERIMENTAL_Q5_ACTIVATION_BCAST");
    bool packed_act = rows4 && !bcast &&
                      qwen_vk_q5_packed_act_enabled();
    bool packed_weight_words = packed_act &&
                                qwen_vk_q5_packed_weight_words_enabled();
    const char *rows8_env = getenv("DS4_QWEN_EXPERIMENTAL_QSA_ATTN_Q_ROWS8");
    bool rows8 = rows4 && packed_weight_words && in_dim == 2560u &&
                 out_dim == 12288u && n_tok >= 16u && n_tok <= 128u &&
                 (n_tok & 15u) == 0u && rows8_env &&
                 /* Hard-stop candidate: available only to the dedicated
                  * exact-shape microbench, never to a model execution. */
                 getenv("DS4_QWEN_QSA_ATTN_Q_ROWS8_BENCH_ONLY") &&
                 strcmp(rows8_env, "0") != 0 &&
                 strcasecmp(rows8_env, "false") != 0 &&
                 strcasecmp(rows8_env, "off") != 0;
    VkPipeline pipeline = rows8
        ? ds4_vk_pipeline_get(
              vk_matvec_q5_k_q8_k_dp4_rows8_packed_act_q5w_spv,
              vk_matvec_q5_k_q8_k_dp4_rows8_packed_act_q5w_spv_len, NULL)
        : packed_weight_words
        ? ds4_vk_pipeline_get(vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv,
                               vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv_len, NULL)
        : packed_act
        ? ds4_vk_pipeline_get(vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_spv,
                               vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_spv_len, NULL)
        : bcast
        ? ds4_vk_pipeline_get(vk_matvec_q5_k_q8_k_dp4_rows4_bcast_spv,
                               vk_matvec_q5_k_q8_k_dp4_rows4_bcast_spv_len, NULL)
        : (rows4
            ? ds4_vk_pipeline_get(vk_matvec_q5_k_q8_k_dp4_rows4_spv,
                                   vk_matvec_q5_k_q8_k_dp4_rows4_spv_len, NULL)
            : ds4_vk_pipeline_get(vk_matvec_q5_k_q8_k_spv,
                                   vk_matvec_q5_k_q8_k_spv_len, NULL));
    if (!pipeline && rows8) {
        rows8 = false;
        pipeline = ds4_vk_pipeline_get(
            vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv,
            vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w_spv_len, NULL);
    }
    if (!pipeline && packed_weight_words) {
        packed_weight_words = false;
        pipeline = ds4_vk_pipeline_get(
            vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_spv,
            vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_spv_len, NULL);
    }
    if (!pipeline && packed_act) {
        packed_act = false;
        pipeline = ds4_vk_pipeline_get(vk_matvec_q5_k_q8_k_dp4_rows4_spv,
                                       vk_matvec_q5_k_q8_k_dp4_rows4_spv_len, NULL);
    }
    if (!pipeline && bcast) {
        bcast = false;
        pipeline = ds4_vk_pipeline_get(vk_matvec_q5_k_q8_k_dp4_rows4_spv,
                                       vk_matvec_q5_k_q8_k_dp4_rows4_spv_len, NULL);
    }
    if (!pipeline && rows4) {
        rows4 = false;
        pipeline = ds4_vk_pipeline_get(vk_matvec_q5_k_q8_k_spv,
                                       vk_matvec_q5_k_q8_k_spv_len, NULL);
    }
    if (!pipeline) return 0;
    static bool reported_q5_dp4;
    static bool reported_q5_bcast;
    static bool reported_q5_packed_act;
    static bool reported_q5_packed_weight_words;
    static bool reported_q5_rows8;
    if (rows8 && !reported_q5_rows8) {
        fprintf(stderr,
                "ds4: Qwen QSA attn_q Q5_K x Q8_K rows8 packed-activation "
                "path active (experimental M=128 specialization)\n");
        reported_q5_rows8 = true;
    } else if (packed_weight_words && !reported_q5_packed_weight_words) {
        fprintf(stderr,
                "ds4: Qwen Q5_K x Q8_K rows4 packed-activation + packed-weight-word "
                "path active (production default; set "
                "DS4_QWEN_EXPERIMENTAL_Q5_PACKED_WEIGHT_WORDS=0 for packed-act "
                "fallback)\n");
        reported_q5_packed_weight_words = true;
    } else if (packed_act && !reported_q5_packed_act) {
        fprintf(stderr,
                "ds4: Qwen Q5_K x Q8_K rows4 packed-activation LDS path active "
                "(production default; set DS4_QWEN_EXPERIMENTAL_Q5_PACKED_ACTIVATION_LDS=0 "
                "for baseline fallback)\n");
        reported_q5_packed_act = true;
    } else if (bcast && !reported_q5_bcast) {
        fprintf(stderr,
                "ds4: Qwen Q5_K x Q8_K rows4 activation-broadcast path active "
                "(experimental — LDS activation round-trip removed)\n");
        reported_q5_bcast = true;
    } else if (rows4 && !reported_q5_dp4) {
        fprintf(stderr,
                "ds4: Qwen Q5_K x Q8_K packed integer-dot rows4 path active\n");
        reported_q5_dp4 = true;
    }
    /* Dedicated two-token tile for the exact verify-band GDN frontend.  It
     * copies the packed-weight-word per-row arithmetic, so it is valid only
     * while that contract is active; the explicit GDN entry sets tm2_allowed
     * and DS4_QWEN_Q5_TM2 gates it. */
    if (tm2_allowed && packed_weight_words && !rows8 && n_tok == 2u) {
        const char *tm2_env = getenv("DS4_QWEN_Q5_TM2");
        const bool tm2_enabled = tm2_env && tm2_env[0] &&
            strcmp(tm2_env, "0") != 0 &&
            strcasecmp(tm2_env, "false") != 0 &&
            strcasecmp(tm2_env, "off") != 0;
        if (tm2_enabled) {
            VkPipeline tm2 = ds4_vk_pipeline_get(
                vk_matvec_q5_k_q8_k_tm2_spv,
                vk_matvec_q5_k_q8_k_tm2_spv_len, NULL);
            if (tm2) {
                static bool reported_q5_tm2;
                if (!reported_q5_tm2) {
                    fprintf(stderr,
                            "ds4: Qwen Q5_K x Q8_K TM=2 GDN path active "
                            "(two tokens, one weight load; M=1 per-row "
                            "arithmetic)\n");
                    reported_q5_tm2 = true;
                }
                return ds4_vk_dispatch(tm2, &args, sizeof(args),
                                       ((uint32_t)out_dim + 3u) / 4u,
                                       1u, 1);
            }
        }
    }
    /* Token-tiled GEMM: prefill-only, exact-arithmetic replacement for the
     * per-token weight decode.  Kept opt-in until the full-model gate. */
    if (packed_weight_words && !rows8 && n_tok >= 16u) {
        const char *tt_env = getenv("DS4_QWEN_EXPERIMENTAL_Q5_TOKTILE");
        const bool tt = !tt_env || !tt_env[0] ||
                        (strcmp(tt_env, "0") != 0 &&
                         strcasecmp(tt_env, "false") != 0 &&
                         strcasecmp(tt_env, "off") != 0);
        if (tt) {
            const uint32_t tm = n_tok >= 64u ? 32u : 16u;
            VkPipeline toktile = qwen_q5_k_toktile_pipeline(tm);
            if (toktile) {
                static bool reported_q5_toktile;
                if (!reported_q5_toktile) {
                    fprintf(stderr,
                            "ds4: Qwen Q5_K x Q8_K token-tiled GEMM production "
                            "path active (tile=%u tokens, shared weight decode; "
                            "set DS4_QWEN_EXPERIMENTAL_Q5_TOKTILE=0 to roll "
                            "back)\n", tm);
                    reported_q5_toktile = true;
                }
                return ds4_vk_dispatch(toktile, &args, sizeof(args),
                                       ((uint32_t)out_dim + 3u) / 4u,
                                       ((uint32_t)n_tok + tm - 1u) / tm, 1);
            }
        }
    }
    const uint32_t x_groups = rows8 ? ((uint32_t)out_dim + 7u) / 8u :
                              rows4 ? ((uint32_t)out_dim + 3u) / 4u :
                                      (uint32_t)out_dim;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           x_groups, (uint32_t)n_tok, 1);
}

int ds4_gpu_matmul_q5_k_q8_k_tensor(ds4_gpu_tensor *out,
                                    const void *model_map,
                                    uint64_t model_size,
                                    uint64_t weight_offset,
                                    uint64_t in_dim,
                                    uint64_t out_dim,
                                    const ds4_gpu_tensor *x,
                                    uint64_t n_tok) {
    return q5_k_q8_k_impl(out, model_map, model_size, weight_offset,
                          in_dim, out_dim, x, n_tok, false);
}

/* Explicit GDN entry: the only caller allowed to select the dedicated TM=2
 * Q5_K x Q8_K kernel (GDN frontend at n_tok == 2).  Behaves exactly like
 * ds4_gpu_matmul_q5_k_q8_k_tensor when DS4_QWEN_Q5_TM2 is unset or the
 * packed-weight-word contract is not active. */
int ds4_gpu_matmul_q5_k_q8_k_tm2_tensor(ds4_gpu_tensor *out,
                                        const void *model_map,
                                        uint64_t model_size,
                                        uint64_t weight_offset,
                                        uint64_t in_dim,
                                        uint64_t out_dim,
                                        const ds4_gpu_tensor *x,
                                        uint64_t n_tok) {
    return q5_k_q8_k_impl(out, model_map, model_size, weight_offset,
                          in_dim, out_dim, x, n_tok, true);
}

/* Q4_K and Q6_K use the same Q8_K activation ABI as Q5_K.  Keep this
 * wrapper separate from the F32-input helper above so the executor cannot
 * accidentally regress to the wrong activation contract for either format. */
/* Experimental token-tiled Q6_K x Q8_K GEMM pipeline (AUDIT-2026-09-12 P0,
 * GDN ssm_out).  Exact production arithmetic, one weight decode per TM
 * tokens. */
static VkPipeline qwen_q6_k_toktile_pipeline(uint32_t tm) {
    uint32_t data = tm;
    VkSpecializationMapEntry me = { .constantID = 0, .offset = 0,
                                    .size = sizeof(data) };
    VkSpecializationInfo spec = { .mapEntryCount = 1, .pMapEntries = &me,
                                  .dataSize = sizeof(data), .pData = &data };
    return ds4_vk_pipeline_get_named(
        vk_matvec_q6_k_q8_k_dp4_rows4_toktile_spv,
        vk_matvec_q6_k_q8_k_dp4_rows4_toktile_spv_len, &spec,
        "qwen_q6_k_q8_k_toktile");
}

/* E4c.1: shared dispatch for the K-family matvecs.  `w_addr`/`w_bytes`
 * describe the weight region, which may be the GGUF model map (production)
 * or a compact local device tensor (experimental half-K operator). */
static int matvec_k_q8_common_addr(ds4_gpu_tensor *out,
                                   uint64_t w_addr,
                                   uint64_t w_bytes,
                                   uint64_t in_dim,
                                   uint64_t out_dim,
                                   const ds4_gpu_tensor *x,
                                   uint64_t n_tok,
                                   uint64_t weight_block_bytes,
                                   VkPipeline pipeline,
                                   VkPipeline tiled_pipeline,
                                   uint32_t rows_per_workgroup,
                                   VkPipeline tm2_pipeline) {
    if (!pipeline || !out || !x || !w_addr || in_dim == 0 || out_dim == 0 ||
        n_tok == 0 || (in_dim & 255u) != 0 || in_dim > UINT32_MAX ||
        out_dim > UINT32_MAX || n_tok > UINT32_MAX)
        return 0;
    const uint64_t blocks_per_row = in_dim / 256u;
    if (blocks_per_row > UINT64_MAX / weight_block_bytes ||
        blocks_per_row > UINT64_MAX / 292u)
        return 0;
    const uint64_t weight_row_bytes = blocks_per_row * weight_block_bytes;
    const uint64_t x_row_bytes = blocks_per_row * 292u;
    if (out_dim > UINT64_MAX / weight_row_bytes ||
        out_dim * weight_row_bytes > w_bytes ||
        n_tok > UINT64_MAX / x_row_bytes ||
        n_tok * x_row_bytes > ds4_gpu_tensor_bytes(x) ||
        n_tok > UINT64_MAX / out_dim ||
        n_tok * out_dim > UINT64_MAX / sizeof(float) ||
        n_tok * out_dim * sizeof(float) > ds4_gpu_tensor_bytes(out))
        return 0;
    ds4_vk_matvec_q5_k_args args = {
        .w = w_addr,
        .x = ds4_vk_addr_of(x->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .in_dim = (uint32_t)in_dim,
        .out_dim = (uint32_t)out_dim,
        .n_tok = (uint32_t)n_tok,
        .pad = 0,
    };
    if (!args.w || !args.x || !args.dst)
        return 0;
    /* Token-tiled Q6_K x Q8_K GEMM: prefill-only, exact arithmetic.  Kept
     * opt-in until the full-model gate. */
    if (weight_block_bytes == 210u && n_tok >= 16u) {
        const char *tt_env = getenv("DS4_QWEN_EXPERIMENTAL_Q6_TOKTILE");
        const bool tt = !tt_env || !tt_env[0] ||
                        (strcmp(tt_env, "0") != 0 &&
                         strcasecmp(tt_env, "false") != 0 &&
                         strcasecmp(tt_env, "off") != 0);
        if (tt) {
            const uint32_t tm = n_tok >= 64u ? 32u : 16u;
            VkPipeline toktile = qwen_q6_k_toktile_pipeline(tm);
            if (toktile) {
                static bool reported_q6_toktile;
                if (!reported_q6_toktile) {
                    fprintf(stderr,
                            "ds4: Qwen Q6_K x Q8_K token-tiled GEMM production "
                            "path active (tile=%u tokens, shared weight decode; "
                            "set DS4_QWEN_EXPERIMENTAL_Q6_TOKTILE=0 to roll "
                            "back)\n", tm);
                    reported_q6_toktile = true;
                }
                return ds4_vk_dispatch(toktile, &args, sizeof(args),
                                       ((uint32_t)out_dim + 3u) / 4u,
                                       ((uint32_t)n_tok + tm - 1u) / tm, 1);
            }
        }
    }
    /* Dedicated two-token Q4_K head tile: four rows per workgroup with the
     * M=1 rows4 lane mapping, two token columns reusing one weight load. */
    if (tm2_pipeline && n_tok == 2u) {
        return ds4_vk_dispatch(tm2_pipeline, &args, sizeof(args),
                               ((uint32_t)out_dim + 3u) / 4u, 1u, 1);
    }
    if (tiled_pipeline) {
        return ds4_vk_dispatch(tiled_pipeline, &args, sizeof(args),
                               ((uint32_t)out_dim + 1u) / 2u,
                               ((uint32_t)n_tok + 3u) / 4u, 1);
    }
    if (rows_per_workgroup == 0) rows_per_workgroup = 1;
    const uint32_t x_groups = ((uint32_t)out_dim + rows_per_workgroup - 1u) /
                              rows_per_workgroup;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           x_groups, (uint32_t)n_tok, 1);
}

static int matvec_k_q8_common(ds4_gpu_tensor *out,
                              const void *model_map,
                              uint64_t model_size,
                              uint64_t weight_offset,
                              uint64_t in_dim,
                              uint64_t out_dim,
                              const ds4_gpu_tensor *x,
                              uint64_t n_tok,
                              uint64_t weight_block_bytes,
                              VkPipeline pipeline,
                              VkPipeline tiled_pipeline,
                              uint32_t rows_per_workgroup,
                              VkPipeline tm2_pipeline) {
    if (!model_map || weight_offset > model_size) return 0;
    const uint64_t blocks_per_row = in_dim / 256u;
    if (in_dim == 0 || (in_dim & 255u) != 0 ||
        blocks_per_row > UINT64_MAX / weight_block_bytes) return 0;
    const uint64_t weight_row_bytes = blocks_per_row * weight_block_bytes;
    if (out_dim > UINT64_MAX / weight_row_bytes) return 0;
    const uint64_t weight_bytes = out_dim * weight_row_bytes;
    if (weight_bytes > model_size - weight_offset) return 0;
    return matvec_k_q8_common_addr(out,
        ds4_vk_addr_of((const char *)model_map + weight_offset),
        weight_bytes, in_dim, out_dim, x, n_tok, weight_block_bytes,
        pipeline, tiled_pipeline, rows_per_workgroup, tm2_pipeline);
}

static int q4_k_q8_k_impl(ds4_gpu_tensor *out,
                          const void *model_map,
                          uint64_t model_size,
                          uint64_t weight_offset,
                          uint64_t in_dim,
                          uint64_t out_dim,
                          const ds4_gpu_tensor *x,
                          uint64_t n_tok,
                          bool tm2_allowed) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    VkPipeline pipeline = NULL;
    uint32_t rows_per_workgroup = 1u;
    bool packed_act = false;
    if (qwen_vk_dp4_enabled()) {
        if (qwen_vk_q4_packed_act_enabled()) {
            pipeline = ds4_vk_pipeline_get(
                vk_matvec_q4_k_q8_k_dp4_rows4_packed_act_spv,
                vk_matvec_q4_k_q8_k_dp4_rows4_packed_act_spv_len, NULL);
            packed_act = pipeline != NULL;
        }
        if (!pipeline)
            pipeline = ds4_vk_pipeline_get(
                vk_matvec_q4_k_q8_k_dp4_rows4_spv,
                vk_matvec_q4_k_q8_k_dp4_rows4_spv_len, NULL);
        if (pipeline) {
            rows_per_workgroup = 4u;
            static bool reported_dp4;
            static bool reported_packed_act;
            if (packed_act && !reported_packed_act) {
                fprintf(stderr,
                        "ds4: Qwen Q4_K x Q8_K rows4 packed-activation LDS path active "
                        "(production default; set DS4_QWEN_EXPERIMENTAL_Q4_PACKED_ACTIVATION_LDS=0 "
                        "for baseline fallback)\n");
                reported_packed_act = true;
            } else if (!reported_dp4) {
                fprintf(stderr,
                        "ds4: Qwen Q4_K x Q8_K packed integer-dot rows4 path active\n");
                reported_dp4 = true;
            }
        }
    }
    if (!pipeline) {
        if (qwen_vk_dp4_enabled()) {
            pipeline = ds4_vk_pipeline_get(
                vk_matvec_q4_k_q8_k_dp4_spv,
                vk_matvec_q4_k_q8_k_dp4_spv_len, NULL);
            if (pipeline) {
                static bool reported_dp4_scalar_rows;
                if (!reported_dp4_scalar_rows) {
                    fprintf(stderr,
                            "ds4: Qwen Q4_K x Q8_K packed integer-dot path active\n");
                    reported_dp4_scalar_rows = true;
                }
            }
        }
    }
    if (!pipeline) {
        pipeline = ds4_vk_pipeline_get(
            vk_matvec_q4_k_q8_k_spv, vk_matvec_q4_k_q8_k_spv_len, NULL);
    }
    VkPipeline tiled_pipeline = NULL;
    /* Audit 2026-09-02: OUTPUT_TILED quarentenado (no-op em decode N=1, "
     * regredido 35->107/236 ms em N=8). Só DS4_QWEN_EXPERIMENTAL_OUTPUT_TILED "
     * tem efeito. */
    const bool tiled_enabled = ds4_vk_experimental_enabled(
        "DS4_QWEN_VULKAN_OUTPUT_TILED",
        "DS4_QWEN_EXPERIMENTAL_OUTPUT_TILED");
    if (tiled_enabled && n_tok >= 8u && out_dim >= 1024u) {
        tiled_pipeline = ds4_vk_pipeline_get(
            vk_matvec_q4_k_q8_k_tiled_spv,
            vk_matvec_q4_k_q8_k_tiled_spv_len, NULL);
        static bool reported_tiled;
        if (tiled_pipeline && !reported_tiled) {
            fprintf(stderr,
                    "ds4: Qwen Q4_K x Q8_K token-tiled output path active\n");
            reported_tiled = true;
        }
    }
    /* Dedicated TM=2 small-M proof kernel for the exact target head.  It is
     * only eligible when the M=1 rows4 packed-activation pipeline is the
     * active contract (the TM=2 kernel copies that arithmetic per row), only
     * for n_tok == 2, and only when the caller explicitly asked for the head
     * entry point; M=1 and n_tok >= 8 keep their kernels everywhere. */
    VkPipeline tm2_pipeline = NULL;
    const char *tm2_env = getenv("DS4_QWEN_Q4_TM2");
    const bool tm2_enabled = tm2_env && tm2_env[0] &&
        strcmp(tm2_env, "0") != 0 && strcasecmp(tm2_env, "false") != 0 &&
        strcasecmp(tm2_env, "off") != 0;
    if (tm2_allowed && tm2_enabled && packed_act && n_tok == 2u &&
        out_dim >= 1024u) {
        tm2_pipeline = ds4_vk_pipeline_get(
            vk_matvec_q4_k_q8_k_tm2_spv,
            vk_matvec_q4_k_q8_k_tm2_spv_len, NULL);
        static bool reported_tm2;
        if (tm2_pipeline && !reported_tm2) {
            fprintf(stderr,
                    "ds4: Qwen Q4_K x Q8_K TM=2 head path active "
                    "(two tokens, one weight load; M=1 rows4 arithmetic)\n");
            reported_tm2 = true;
        }
    }
    return matvec_k_q8_common(out, model_map, model_size, weight_offset,
                              in_dim, out_dim, x, n_tok, 144u, pipeline,
                              tiled_pipeline, rows_per_workgroup,
                              tm2_pipeline);
}

int ds4_gpu_matmul_q4_k_q8_k_tensor(ds4_gpu_tensor *out,
                                    const void *model_map,
                                    uint64_t model_size,
                                    uint64_t weight_offset,
                                    uint64_t in_dim,
                                    uint64_t out_dim,
                                    const ds4_gpu_tensor *x,
                                    uint64_t n_tok) {
    return q4_k_q8_k_impl(out, model_map, model_size, weight_offset,
                          in_dim, out_dim, x, n_tok, false);
}

/* Explicit head entry: the only caller allowed to select the dedicated TM=2
 * kernel (the exact target output projection at n_tok == 2). */
int ds4_gpu_matmul_q4_k_q8_k_tm2_tensor(ds4_gpu_tensor *out,
                                        const void *model_map,
                                        uint64_t model_size,
                                        uint64_t weight_offset,
                                        uint64_t in_dim,
                                        uint64_t out_dim,
                                        const ds4_gpu_tensor *x,
                                        uint64_t n_tok) {
    return q4_k_q8_k_impl(out, model_map, model_size, weight_offset,
                          in_dim, out_dim, x, n_tok, true);
}

static int q6_k_q8_k_impl(ds4_gpu_tensor *out,
                                    const void *model_map,
                                    uint64_t model_size,
                                    uint64_t weight_offset,
                                    uint64_t in_dim,
                                    uint64_t out_dim,
                                    const ds4_gpu_tensor *x,
                                    uint64_t n_tok, bool tm2_allowed) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    bool rows4 = qwen_vk_dot_rows4_enabled("DS4_QWEN_VULKAN_Q6_ROWS4");
    bool packed_act = rows4 && qwen_vk_q6_packed_act_enabled();
    bool packed_weight_words = packed_act &&
                                qwen_vk_q6_packed_weight_words_enabled();
    bool direct_act = packed_weight_words && qwen_vk_q6_direct_act_enabled();
    VkPipeline pipeline = direct_act
        ? ds4_vk_pipeline_get(
              vk_matvec_q6_k_q8_k_dp4_rows4_q6w_direct2_spv,
              vk_matvec_q6_k_q8_k_dp4_rows4_q6w_direct2_spv_len, NULL)
        : packed_weight_words
        ? ds4_vk_pipeline_get(
              vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w_spv,
              vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w_spv_len, NULL)
        : packed_act
        ? ds4_vk_pipeline_get(vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_spv,
                               vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_spv_len, NULL)
        : (rows4
            ? ds4_vk_pipeline_get(vk_matvec_q6_k_q8_k_dp4_rows4_spv,
                                   vk_matvec_q6_k_q8_k_dp4_rows4_spv_len, NULL)
            : ds4_vk_pipeline_get(vk_matvec_q6_k_q8_k_spv,
                                   vk_matvec_q6_k_q8_k_spv_len, NULL));
    if (!pipeline && direct_act) {
        direct_act = false;
        pipeline = ds4_vk_pipeline_get(
            vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w_spv,
            vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w_spv_len, NULL);
    }
    if (!pipeline && packed_weight_words) {
        packed_weight_words = false;
        pipeline = ds4_vk_pipeline_get(
            vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_spv,
            vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_spv_len, NULL);
    }
    if (!pipeline && packed_act) {
        packed_act = false;
        pipeline = ds4_vk_pipeline_get(
            vk_matvec_q6_k_q8_k_dp4_rows4_spv,
            vk_matvec_q6_k_q8_k_dp4_rows4_spv_len, NULL);
    }
    if (!pipeline && rows4) {
        rows4 = false;
        pipeline = ds4_vk_pipeline_get(
            vk_matvec_q6_k_q8_k_spv, vk_matvec_q6_k_q8_k_spv_len, NULL);
    }
    static bool reported_q6_dp4;
    static bool reported_q6_packed_act;
    static bool reported_q6_packed_weight_words;
    static bool reported_q6_direct_act;
    if (direct_act && !reported_q6_direct_act) {
        fprintf(stderr,
                "ds4: Qwen Q6_K x Q8_K rows4 direct-activation bsum path "
                "active (set DS4_QWEN_Q6_DIRECT_ACT=0 to roll back)\n");
        reported_q6_direct_act = true;
    } else if (packed_weight_words && !reported_q6_packed_weight_words) {
        fprintf(stderr,
                "ds4: Qwen Q6_K x Q8_K rows4 packed-activation + packed-weight-word "
                "path active (production default; set "
                "DS4_QWEN_EXPERIMENTAL_Q6_PACKED_WEIGHT_WORDS=0 for packed-act "
                "baseline)\n");
        reported_q6_packed_weight_words = true;
    } else if (packed_act && !reported_q6_packed_act) {
        fprintf(stderr,
                "ds4: Qwen Q6_K x Q8_K rows4 packed-activation LDS path active "
                "(production default; set DS4_QWEN_EXPERIMENTAL_Q6_PACKED_ACTIVATION_LDS=0 "
                "for baseline fallback)\n");
        reported_q6_packed_act = true;
    } else if (rows4 && !reported_q6_dp4) {
        fprintf(stderr,
                "ds4: Qwen Q6_K x Q8_K packed integer-dot rows4 path active\n");
        reported_q6_dp4 = true;
    }
    /* Dedicated two-token tile for the exact verify-band GDN ssm_out.  It
     * copies the direct-activation bsum per-row arithmetic, so it is valid
     * only while that contract is active; the explicit GDN entry sets
     * tm2_allowed and DS4_QWEN_Q6_TM2 gates it. */
    VkPipeline tm2_pipeline = NULL;
    if (tm2_allowed && direct_act && n_tok == 2u) {
        const char *tm2_env = getenv("DS4_QWEN_Q6_TM2");
        const bool tm2_enabled = tm2_env && tm2_env[0] &&
            strcmp(tm2_env, "0") != 0 &&
            strcasecmp(tm2_env, "false") != 0 &&
            strcasecmp(tm2_env, "off") != 0;
        if (tm2_enabled) {
            tm2_pipeline = ds4_vk_pipeline_get(
                vk_matvec_q6_k_q8_k_tm2_spv,
                vk_matvec_q6_k_q8_k_tm2_spv_len, NULL);
            static bool reported_q6_tm2;
            if (tm2_pipeline && !reported_q6_tm2) {
                fprintf(stderr,
                        "ds4: Qwen Q6_K x Q8_K TM=2 ssm_out path active "
                        "(two tokens, one weight load; M=1 per-row "
                        "arithmetic)\n");
                reported_q6_tm2 = true;
            }
        }
    }
    return matvec_k_q8_common(out, model_map, model_size, weight_offset,
                              in_dim, out_dim, x, n_tok, 210u, pipeline,
                              NULL, rows4 ? 4u : 1u, tm2_pipeline);
}

int ds4_gpu_matmul_q6_k_q8_k_tensor(ds4_gpu_tensor *out,
                                    const void *model_map,
                                    uint64_t model_size,
                                    uint64_t weight_offset,
                                    uint64_t in_dim,
                                    uint64_t out_dim,
                                    const ds4_gpu_tensor *x,
                                    uint64_t n_tok) {
    return q6_k_q8_k_impl(out, model_map, model_size, weight_offset,
                          in_dim, out_dim, x, n_tok, false);
}

/* Explicit GDN ssm_out entry: the only caller allowed to select the dedicated
 * TM=2 Q6_K x Q8_K kernel (ssm_out at n_tok == 2).  Behaves exactly like
 * ds4_gpu_matmul_q6_k_q8_k_tensor when DS4_QWEN_Q6_TM2 is unset or the
 * direct-activation contract is not active. */
int ds4_gpu_matmul_q6_k_q8_k_tm2_tensor(ds4_gpu_tensor *out,
                                        const void *model_map,
                                        uint64_t model_size,
                                        uint64_t weight_offset,
                                        uint64_t in_dim,
                                        uint64_t out_dim,
                                        const ds4_gpu_tensor *x,
                                        uint64_t n_tok) {
    return q6_k_q8_k_impl(out, model_map, model_size, weight_offset,
                          in_dim, out_dim, x, n_tok, true);
}

/* E4c.1 experimental entry: identical production Q6_K x Q8_K rows4 dispatch
 * but the weight rows come from a compact device tensor instead of the GGUF
 * map.  The compact tensor must hold out_dim rows of (in_dim/256) Q6_K
 * blocks at the canonical 210-byte stride and 256-row alignment, i.e. an
 * exact byte copy of the original block range -- no repack, no requant.
 * Opt-in only; the engine never selects it outside the truth island. */
int ds4_gpu_matmul_q6_k_q8_k_compact_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *w_compact,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint64_t              n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!w_compact) return 0;
    bool rows4 = qwen_vk_dot_rows4_enabled("DS4_QWEN_VULKAN_Q6_ROWS4");
    bool packed_act = rows4 && qwen_vk_q6_packed_act_enabled();
    bool packed_weight_words = packed_act &&
                                qwen_vk_q6_packed_weight_words_enabled();
    bool direct_act = packed_weight_words && qwen_vk_q6_direct_act_enabled();
    VkPipeline pipeline = direct_act
        ? ds4_vk_pipeline_get(
              vk_matvec_q6_k_q8_k_dp4_rows4_q6w_direct2_spv,
              vk_matvec_q6_k_q8_k_dp4_rows4_q6w_direct2_spv_len, NULL)
        : packed_weight_words
        ? ds4_vk_pipeline_get(
              vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w_spv,
              vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w_spv_len, NULL)
        : packed_act
        ? ds4_vk_pipeline_get(vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_spv,
                               vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_spv_len, NULL)
        : (rows4
            ? ds4_vk_pipeline_get(vk_matvec_q6_k_q8_k_dp4_rows4_spv,
                                   vk_matvec_q6_k_q8_k_dp4_rows4_spv_len, NULL)
            : ds4_vk_pipeline_get(vk_matvec_q6_k_q8_k_spv,
                                   vk_matvec_q6_k_q8_k_spv_len, NULL));
    if (!pipeline && direct_act)
        pipeline = ds4_vk_pipeline_get(
            vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w_spv,
            vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w_spv_len, NULL);
    if (!pipeline && packed_weight_words)
        pipeline = ds4_vk_pipeline_get(
            vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_spv,
            vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_spv_len, NULL);
    if (!pipeline && packed_act)
        pipeline = ds4_vk_pipeline_get(
            vk_matvec_q6_k_q8_k_dp4_rows4_spv,
            vk_matvec_q6_k_q8_k_dp4_rows4_spv_len, NULL);
    if (!pipeline && rows4)
        pipeline = ds4_vk_pipeline_get(
            vk_matvec_q6_k_q8_k_spv, vk_matvec_q6_k_q8_k_spv_len, NULL);
    if (!pipeline) return 0;
    return matvec_k_q8_common_addr(
        out, ds4_vk_addr_of(w_compact->ptr), ds4_gpu_tensor_bytes(w_compact),
        in_dim, out_dim, x, n_tok, 210u, pipeline, NULL,
        rows4 ? 4u : 1u, NULL);
}

typedef struct {
    uint64_t x, dst;
    uint32_t in_dim, n_tok;
} ds4_vk_qwen_q8_k_quantize_args; /* 24 B */

int ds4_gpu_qwen_quantize_q8_k_tensor(ds4_gpu_tensor *out,
                                      const ds4_gpu_tensor *x,
                                      uint64_t in_dim,
                                      uint64_t n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || in_dim == 0 || n_tok == 0 ||
        (in_dim & 255u) != 0 || in_dim > UINT32_MAX || n_tok > UINT32_MAX)
        return 0;
    const uint64_t blocks = in_dim / 256u;
    if (blocks > UINT64_MAX / 292u ||
        n_tok > UINT64_MAX / in_dim ||
        n_tok * in_dim > UINT64_MAX / sizeof(float) ||
        n_tok * in_dim * sizeof(float) > ds4_gpu_tensor_bytes(x) ||
        n_tok > UINT64_MAX / (blocks * 292u) ||
        n_tok * blocks * 292u > ds4_gpu_tensor_bytes(out)) return 0;

    ds4_vk_qwen_q8_k_quantize_args args = {
        .x = ds4_vk_addr_of(x->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .in_dim = (uint32_t)in_dim,
        .n_tok = (uint32_t)n_tok,
    };
    if (!args.x || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_qwen_q8_k_quantize_spv, vk_qwen_q8_k_quantize_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (uint32_t)blocks, (uint32_t)n_tok, 1);
}

typedef struct {
    uint64_t w, x, dst;
    uint32_t in_dim, out_dim, n_tok, pad;
} ds4_vk_matvec_iq2_xs_q8_k_args; /* 32 B */

int ds4_gpu_matmul_iq2_xs_q8_k_tensor(ds4_gpu_tensor *out,
                                      const void *model_map,
                                      uint64_t model_size,
                                      uint64_t weight_offset,
                                      uint64_t in_dim,
                                      uint64_t out_dim,
                                      const ds4_gpu_tensor *x,
                                      uint64_t n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map || in_dim == 0 || out_dim == 0 ||
        n_tok == 0 || (in_dim & 255u) != 0 || in_dim > UINT32_MAX ||
        out_dim > UINT32_MAX || n_tok > UINT32_MAX) return 0;

    const uint64_t blocks = in_dim / 256u;
    if (blocks > UINT64_MAX / 74u) return 0;
    const uint64_t row_bytes = blocks * 74u;
    if (out_dim > UINT64_MAX / row_bytes) return 0;
    const uint64_t weight_bytes = out_dim * row_bytes;
    if (weight_offset > model_size ||
        weight_bytes > model_size - weight_offset ||
        blocks > UINT64_MAX / 292u ||
        n_tok > UINT64_MAX / (blocks * 292u) ||
        n_tok * blocks * 292u > ds4_gpu_tensor_bytes(x) ||
        n_tok > UINT64_MAX / out_dim ||
        n_tok * out_dim > UINT64_MAX / sizeof(float) ||
        n_tok * out_dim * sizeof(float) > ds4_gpu_tensor_bytes(out)) return 0;

    ds4_vk_matvec_iq2_xs_q8_k_args args = {
        .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .x = ds4_vk_addr_of(x->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .in_dim = (uint32_t)in_dim,
        .out_dim = (uint32_t)out_dim,
        .n_tok = (uint32_t)n_tok,
    };
    if (!args.w || !args.x || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_matvec_iq2_xs_q8_k_spv, vk_matvec_iq2_xs_q8_k_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (uint32_t)out_dim, (uint32_t)n_tok, 1);
}

typedef struct {
    uint64_t w, x, dst;
    uint32_t in_dim, out_dim, n_tok, pad;
} ds4_vk_matvec_iq3_xxs_q8_k_args; /* 32 B */

int ds4_gpu_matmul_iq3_xxs_q8_k_tensor(ds4_gpu_tensor *out,
                                       const void *model_map,
                                       uint64_t model_size,
                                       uint64_t weight_offset,
                                       uint64_t in_dim,
                                       uint64_t out_dim,
                                       const ds4_gpu_tensor *x,
                                       uint64_t n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map || in_dim == 0 || out_dim == 0 ||
        n_tok == 0 || (in_dim & 255u) != 0 || in_dim > UINT32_MAX ||
        out_dim > UINT32_MAX || n_tok > UINT32_MAX) return 0;

    const uint64_t blocks = in_dim / 256u;
    if (blocks > UINT64_MAX / 98u) return 0;
    const uint64_t row_bytes = blocks * 98u;
    if (out_dim > UINT64_MAX / row_bytes) return 0;
    const uint64_t weight_bytes = out_dim * row_bytes;
    if (weight_offset > model_size ||
        weight_bytes > model_size - weight_offset ||
        blocks > UINT64_MAX / 292u ||
        n_tok > UINT64_MAX / (blocks * 292u) ||
        n_tok * blocks * 292u > ds4_gpu_tensor_bytes(x) ||
        n_tok > UINT64_MAX / out_dim ||
        n_tok * out_dim > UINT64_MAX / sizeof(float) ||
        n_tok * out_dim * sizeof(float) > ds4_gpu_tensor_bytes(out)) return 0;

    ds4_vk_matvec_iq3_xxs_q8_k_args args = {
        .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .x = ds4_vk_addr_of(x->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .in_dim = (uint32_t)in_dim,
        .out_dim = (uint32_t)out_dim,
        .n_tok = (uint32_t)n_tok,
        .pad = 0,
    };
    if (!args.w || !args.x || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_matvec_iq3_xxs_q8_k_spv, vk_matvec_iq3_xxs_q8_k_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (uint32_t)out_dim, (uint32_t)n_tok, 1);
}

typedef struct {
    uint64_t x, dst;
    uint32_t in_dim, n_tok;
} ds4_vk_qwen_q8_0_quantize_args; /* 24 B */

int ds4_gpu_qwen_quantize_q8_0_tensor(ds4_gpu_tensor *out,
                                      const ds4_gpu_tensor *x,
                                      uint64_t in_dim,
                                      uint64_t n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || in_dim == 0 || n_tok == 0 ||
        (in_dim & 31u) != 0 || in_dim > UINT32_MAX || n_tok > UINT32_MAX)
        return 0;
    const uint64_t blocks = in_dim / 32u;
    if (blocks > UINT64_MAX / 34u ||
        n_tok > UINT64_MAX / in_dim ||
        n_tok * in_dim > UINT64_MAX / sizeof(float) ||
        n_tok * in_dim * sizeof(float) > ds4_gpu_tensor_bytes(x) ||
        n_tok > UINT64_MAX / (blocks * 34u) ||
        n_tok * blocks * 34u > ds4_gpu_tensor_bytes(out)) return 0;

    ds4_vk_qwen_q8_0_quantize_args args = {
        .x = ds4_vk_addr_of(x->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .in_dim = (uint32_t)in_dim,
        .n_tok = (uint32_t)n_tok,
    };
    if (!args.x || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_qwen_q8_0_quantize_spv, vk_qwen_q8_0_quantize_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (uint32_t)blocks, (uint32_t)n_tok, 1);
}

typedef struct {
    uint64_t w, x, dst;
    uint32_t in_dim, out_dim, n_tok, pad;
} ds4_vk_matvec_iq4_nl_q8_0_args; /* 32 B */

int ds4_gpu_matmul_iq4_nl_q8_0_tensor(ds4_gpu_tensor *out,
                                      const void *model_map,
                                      uint64_t model_size,
                                      uint64_t weight_offset,
                                      uint64_t in_dim,
                                      uint64_t out_dim,
                                      const ds4_gpu_tensor *x,
                                      uint64_t n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map || in_dim == 0 || out_dim == 0 ||
        n_tok == 0 || (in_dim & 31u) != 0 || in_dim > UINT32_MAX ||
        out_dim > UINT32_MAX || n_tok > UINT32_MAX) return 0;

    const uint64_t blocks = in_dim / 32u;
    if (blocks > UINT64_MAX / 18u) return 0;
    const uint64_t row_bytes = blocks * 18u;
    if (out_dim > UINT64_MAX / row_bytes) return 0;
    const uint64_t weight_bytes = out_dim * row_bytes;
    if (weight_offset > model_size ||
        weight_bytes > model_size - weight_offset ||
        blocks > UINT64_MAX / 34u ||
        n_tok > UINT64_MAX / (blocks * 34u) ||
        n_tok * blocks * 34u > ds4_gpu_tensor_bytes(x) ||
        n_tok > UINT64_MAX / out_dim ||
        n_tok * out_dim > UINT64_MAX / sizeof(float) ||
        n_tok * out_dim * sizeof(float) > ds4_gpu_tensor_bytes(out)) return 0;

    ds4_vk_matvec_iq4_nl_q8_0_args args = {
        .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .x = ds4_vk_addr_of(x->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .in_dim = (uint32_t)in_dim,
        .out_dim = (uint32_t)out_dim,
        .n_tok = (uint32_t)n_tok,
    };
    if (!args.w || !args.x || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_matvec_iq4_nl_q8_0_spv, vk_matvec_iq4_nl_q8_0_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (uint32_t)out_dim, (uint32_t)n_tok, 1);
}

typedef struct {
    uint64_t logits, selected, weights;
    uint32_t n_experts, n_expert_used, n_tokens, pad;
    uint32_t expert_base, expert_count;
} ds4_vk_qwen_router_select_args; /* 48 B */

int ds4_gpu_qwen_router_select_owned_tensor(ds4_gpu_tensor *selected,
                                            ds4_gpu_tensor *weights,
                                            const ds4_gpu_tensor *logits,
                                            uint32_t n_experts,
                                            uint32_t n_expert_used,
                                            uint32_t n_tokens,
                                            uint32_t expert_base,
                                            uint32_t expert_count) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!selected || !weights || !logits || n_experts == 0 ||
        n_experts > 512u || n_expert_used == 0 ||
        n_expert_used > 16u || n_expert_used > n_experts || n_tokens == 0 ||
        (expert_count != 0u &&
         (expert_base >= n_experts || expert_count > n_experts - expert_base)))
        return 0;
    const uint64_t n_logits = (uint64_t)n_experts * n_tokens;
    const uint64_t n_selected = (uint64_t)n_expert_used * n_tokens;
    if (n_logits > UINT64_MAX / sizeof(float) ||
        n_selected > UINT64_MAX / sizeof(uint32_t) ||
        ds4_gpu_tensor_bytes(logits) < n_logits * sizeof(float) ||
        ds4_gpu_tensor_bytes(selected) < n_selected * sizeof(uint32_t) ||
        ds4_gpu_tensor_bytes(weights) < n_selected * sizeof(float)) return 0;

    ds4_vk_qwen_router_select_args args = {
        .logits = ds4_vk_addr_of(logits->ptr),
        .selected = ds4_vk_addr_of(selected->ptr),
        .weights = ds4_vk_addr_of(weights->ptr),
        .n_experts = n_experts,
        .n_expert_used = n_expert_used,
        .n_tokens = n_tokens,
        .pad = 0,
        .expert_base = expert_base,
        .expert_count = expert_count,
    };
    if (!args.logits || !args.selected || !args.weights) return 0;
    bool parallel = qwen_vk_router_parallel_enabled();
    VkPipeline pipeline = parallel
        ? ds4_vk_pipeline_get(vk_qwen_router_select_parallel_spv,
                              vk_qwen_router_select_parallel_spv_len, NULL)
        : ds4_vk_pipeline_get(vk_qwen_router_select_spv,
                              vk_qwen_router_select_spv_len, NULL);
    if (!pipeline && parallel) {
        parallel = false;
        pipeline = ds4_vk_pipeline_get(vk_qwen_router_select_spv,
                                        vk_qwen_router_select_spv_len, NULL);
    }
    if (!pipeline) return 0;
    static bool reported_parallel;
    if (parallel && !reported_parallel) {
        fprintf(stderr, "ds4: Qwen router parallel subgroup reduction active\n");
        reported_parallel = true;
    }
    return ds4_vk_dispatch(pipeline, &args, sizeof(args), n_tokens, 1, 1);
}

int ds4_gpu_qwen_router_select_tensor(ds4_gpu_tensor *selected,
                                       ds4_gpu_tensor *weights,
                                       const ds4_gpu_tensor *logits,
                                       uint32_t n_experts,
                                       uint32_t n_expert_used,
                                       uint32_t n_tokens) {
    return ds4_gpu_qwen_router_select_owned_tensor(
        selected, weights, logits, n_experts, n_expert_used, n_tokens,
        0u, 0u);
}

int ds4_gpu_qwen_moe_router_batch_tensor(
        ds4_gpu_tensor *logits, ds4_gpu_tensor *selected,
        ds4_gpu_tensor *weights, const void *model_map,
        uint64_t model_size, uint64_t weight_offset, uint32_t in_dim,
        uint32_t n_experts, uint32_t n_expert_used,
        const ds4_gpu_tensor *input, uint32_t n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ds4_gpu_commands_active() || !logits || !selected || !weights ||
        !model_map || !input || in_dim == 0 || (in_dim & 3u) != 0 ||
        n_experts == 0 || n_experts > 512u || n_expert_used == 0 ||
        n_expert_used > 16u || n_expert_used > n_experts || n_tokens == 0)
        return 0;
    const uint64_t in_dim64 = in_dim;
    const uint64_t experts64 = n_experts;
    const uint64_t tokens64 = n_tokens;
    if (in_dim64 > UINT64_MAX / experts64 ||
        in_dim64 * experts64 > UINT64_MAX / sizeof(float) ||
        weight_offset > model_size ||
        in_dim64 * experts64 * sizeof(float) > model_size - weight_offset ||
        tokens64 > UINT64_MAX / in_dim64 ||
        tokens64 * in_dim64 > UINT64_MAX / sizeof(float) ||
        tokens64 * in_dim64 * sizeof(float) > ds4_gpu_tensor_bytes(input) ||
        tokens64 > UINT64_MAX / experts64 ||
        tokens64 * experts64 > UINT64_MAX / sizeof(float) ||
        tokens64 * experts64 * sizeof(float) > ds4_gpu_tensor_bytes(logits) ||
        tokens64 > UINT64_MAX / n_expert_used ||
        tokens64 * n_expert_used > UINT64_MAX / sizeof(uint32_t) ||
        tokens64 * n_expert_used * sizeof(uint32_t) >
            ds4_gpu_tensor_bytes(selected) ||
        tokens64 * n_expert_used > UINT64_MAX / sizeof(float) ||
        tokens64 * n_expert_used * sizeof(float) >
            ds4_gpu_tensor_bytes(weights)) return 0;
    if (!ds4_gpu_matmul_f32_tensor(
            logits, model_map, model_size, weight_offset,
            in_dim, n_experts, input, n_tokens)) return 0;
    return ds4_gpu_qwen_router_select_tensor(
        selected, weights, logits, n_experts, n_expert_used, n_tokens);
}

typedef struct {
    uint64_t w, x, selected, dst;
    uint64_t expert_stride_blocks;
    uint32_t in_dim, out_dim, n_slots, n_tokens, n_total_experts;
    uint64_t expert_bases;
    uint32_t use_expert_bases, pad;
} ds4_vk_iq2_xs_q8_k_selected_args; /* 80 B */

int ds4_gpu_matmul_iq2_xs_q8_k_selected_bases_tensor(
        ds4_gpu_tensor *out,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint64_t expert_stride,
        uint32_t n_total_experts,
        uint32_t n_expert_used,
        uint32_t in_dim,
        uint32_t out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *expert_bases,
        const ds4_gpu_tensor *x,
        uint32_t n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !model_map || !selected || !x || n_total_experts == 0 ||
        n_expert_used == 0 || n_expert_used > 16u || n_tokens == 0 ||
        in_dim == 0 || out_dim == 0 || (in_dim & 255u) != 0 ||
        expert_stride == 0 || (expert_stride % 74u) != 0) return 0;
    const uint64_t blocks = in_dim / 256u;
    if (blocks > UINT64_MAX / 74u ||
        (uint64_t)out_dim > UINT64_MAX / (blocks * 74u)) return 0;
    const uint64_t row_bytes = blocks * 74u;
    const uint64_t expert_bytes = (uint64_t)out_dim * row_bytes;
    const uint64_t slot_tokens = (uint64_t)n_tokens * n_expert_used;
    if (expert_stride < expert_bytes ||
        n_total_experts > UINT64_MAX / expert_stride ||
        weight_offset > model_size)
        return 0;
    const uint64_t last_offset =
        (uint64_t)(n_total_experts - 1u) * expert_stride;
    if (last_offset > model_size - weight_offset ||
        expert_bytes > model_size - weight_offset - last_offset ||
        slot_tokens > UINT64_MAX / (uint64_t)out_dim ||
        slot_tokens * out_dim > UINT64_MAX / sizeof(float) ||
        slot_tokens * out_dim * sizeof(float) > ds4_gpu_tensor_bytes(out) ||
        (uint64_t)n_tokens * n_expert_used * sizeof(uint32_t) >
            ds4_gpu_tensor_bytes(selected) ||
        (uint64_t)n_tokens * blocks > UINT64_MAX / 292u ||
        (uint64_t)n_tokens * blocks * 292u > ds4_gpu_tensor_bytes(x) ||
        slot_tokens > UINT32_MAX ||
        (expert_bases &&
         ds4_gpu_tensor_bytes(expert_bases) <
             (uint64_t)n_total_experts * sizeof(uint64_t))) return 0;

    ds4_vk_iq2_xs_q8_k_selected_args args = {
        .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .x = ds4_vk_addr_of(x->ptr),
        .selected = ds4_vk_addr_of(selected->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .expert_stride_blocks = expert_stride / 74u,
        .in_dim = in_dim,
        .out_dim = out_dim,
        .n_slots = n_expert_used,
        .n_tokens = n_tokens,
        .n_total_experts = n_total_experts,
        .expert_bases = expert_bases ? ds4_vk_addr_of(expert_bases->ptr) : 0,
        .use_expert_bases = expert_bases != NULL,
        .pad = 0,
    };
    if (!args.w || !args.x || !args.selected || !args.dst ||
        (args.use_expert_bases && !args.expert_bases)) return 0;
    bool rows4 = qwen_vk_rows4_enabled("DS4_QWEN_VULKAN_IQ2_ROWS4");
    bool f32vec = rows4 && qwen_vk_iq2_f32_enabled();
    int v2 = rows4 ? qwen_vk_matvec_v2_pick("IQ2") : 0;
    bool packed_act = rows4 && !f32vec && v2 == 0 &&
                      qwen_vk_iq2_packed_act_enabled();
    VkPipeline pipeline = packed_act
        ? ds4_vk_pipeline_get(
              vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act_spv,
              vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act_spv_len, NULL)
        : v2 == 1
        ? ds4_vk_pipeline_get(
              vk_matvec_iq2_xs_q8_k_selected_rows4_reg_spv,
              vk_matvec_iq2_xs_q8_k_selected_rows4_reg_spv_len, NULL)
        : v2 == 2
        ? ds4_vk_pipeline_get(
              vk_matvec_iq2_xs_q8_k_selected_rows4_hyb_spv,
              vk_matvec_iq2_xs_q8_k_selected_rows4_hyb_spv_len, NULL)
        : f32vec
        ? ds4_vk_pipeline_get(
              vk_matvec_iq2_xs_q8_k_selected_rows4_f32_spv,
              vk_matvec_iq2_xs_q8_k_selected_rows4_f32_spv_len, NULL)
        : rows4
        ? ds4_vk_pipeline_get(
              vk_matvec_iq2_xs_q8_k_selected_rows4_spv,
              vk_matvec_iq2_xs_q8_k_selected_rows4_spv_len, NULL)
        : ds4_vk_pipeline_get(
            vk_matvec_iq2_xs_q8_k_selected_spv,
            vk_matvec_iq2_xs_q8_k_selected_spv_len, NULL);
    if (!pipeline && packed_act) {
        packed_act = false;
        pipeline = ds4_vk_pipeline_get(
            vk_matvec_iq2_xs_q8_k_selected_rows4_spv,
            vk_matvec_iq2_xs_q8_k_selected_rows4_spv_len, NULL);
    }
    if (!pipeline && (v2 != 0 || f32vec || rows4)) {
        v2 = 0;
        rows4 = false;
        f32vec = false;
        pipeline = ds4_vk_pipeline_get(
            vk_matvec_iq2_xs_q8_k_selected_spv,
            vk_matvec_iq2_xs_q8_k_selected_spv_len, NULL);
    }
    if (!pipeline) return 0;
    static bool reported_rows4;
    static bool reported_iq2_f32;
    static bool reported_iq2_v2[2];
    static bool reported_iq2_packed_act;
    if (packed_act && !reported_iq2_packed_act) {
        fprintf(stderr,
                "ds4: Qwen IQ2_XS selected rows4 packed-activation LDS path active "
                "(production default; set DS4_QWEN_EXPERIMENTAL_IQ2_PACKED_ACTIVATION_LDS=0 "
                "for baseline fallback)\n");
        reported_iq2_packed_act = true;
    } else if (v2 != 0 && !reported_iq2_v2[v2 - 1]) {
        fprintf(stderr,
                "ds4: Qwen IQ2_XS selected rows4 v2 %s path active "
                "(experimental — control is the staging kernel)\n",
                v2 == 1 ? "REGISTER-ONLY" : "HYBRID");
        reported_iq2_v2[v2 - 1] = true;
    } else if (f32vec && !reported_iq2_f32) {
        fprintf(stderr,
                "ds4: Qwen IQ2_XS selected rows4 F32 mul_mat_vec path active (experimental F1c)\n");
        reported_iq2_f32 = true;
    } else if (rows4 && !f32vec && !reported_rows4 && v2 == 0) {
        fprintf(stderr,
                "ds4: Qwen IQ2_XS selected rows4 Wave32 path active\n");
        reported_rows4 = true;
    }
    const uint32_t x_groups = rows4 ? (out_dim + 3u) / 4u : out_dim;
    ds4_vk_qwen_path_set(rows4 ? 2 : 12);
    int r = ds4_vk_dispatch(pipeline, &args, sizeof(args), x_groups,
                           (uint32_t)slot_tokens, 1);
    ds4_vk_qwen_path_set(0);
    return r;
}

int ds4_gpu_matmul_iq2_xs_q8_k_selected_tensor(
        ds4_gpu_tensor *out,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint64_t expert_stride,
        uint32_t n_total_experts,
        uint32_t n_expert_used,
        uint32_t in_dim,
        uint32_t out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *x,
        uint32_t n_tokens) {
    return ds4_gpu_matmul_iq2_xs_q8_k_selected_bases_tensor(
        out, model_map, model_size, weight_offset, expert_stride,
        n_total_experts, n_expert_used, in_dim, out_dim, selected, NULL, x,
        n_tokens);
}

/* P4.3b: build the routed MoE union rowlist on device.  `selected` is the
 * exact M=1 top-k table [n_tokens][n_slots]; `m1` receives the same table
 * with 0xFFFFFFFF at every entry consumed by an m_e=2 pair; `pairs` receives
 * up to cap_pairs {expert,row0,slot0,row1,slot1} entries and `n_pairs` the
 * atomic count.  One workgroup; the sentinel and counter writes happen in
 * the same dispatch that reads the selection. */
int ds4_gpu_qwen_moe_union_list_tensor(
        const ds4_gpu_tensor *selected,
        ds4_gpu_tensor       *m1,
        ds4_gpu_tensor       *pairs,
        ds4_gpu_tensor       *n_pairs,
        uint32_t              n_tokens,
        uint32_t              n_slots,
        uint32_t              n_experts,
        uint32_t              cap_pairs) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!selected || !m1 || !pairs || !n_pairs || n_tokens == 0 ||
        n_slots == 0 || n_slots > 16u || n_experts == 0 || cap_pairs == 0 ||
        (uint64_t)n_tokens * n_slots > UINT64_MAX / sizeof(uint32_t) ||
        (uint64_t)n_tokens * n_slots * sizeof(uint32_t) >
            ds4_gpu_tensor_bytes(selected) ||
        (uint64_t)n_tokens * n_slots * sizeof(uint32_t) >
            ds4_gpu_tensor_bytes(m1) ||
        (uint64_t)cap_pairs * 5u * sizeof(uint32_t) >
            ds4_gpu_tensor_bytes(pairs) ||
        ds4_gpu_tensor_bytes(n_pairs) < sizeof(uint32_t)) return 0;
    typedef struct {
        uint64_t selected, m1, pairs, n_pairs;
        uint32_t n_tokens, n_slots, n_experts, cap_pairs;
    } ds4_vk_qwen_moe_union_args; /* 48 B */
    ds4_vk_qwen_moe_union_args args = {
        .selected = ds4_vk_addr_of(selected->ptr),
        .m1 = ds4_vk_addr_of(m1->ptr),
        .pairs = ds4_vk_addr_of(pairs->ptr),
        .n_pairs = ds4_vk_addr_of(n_pairs->ptr),
        .n_tokens = n_tokens, .n_slots = n_slots,
        .n_experts = n_experts, .cap_pairs = cap_pairs };
    if (!args.selected || !args.m1 || !args.pairs || !args.n_pairs)
        return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_qwen_moe_union_list_spv, vk_qwen_moe_union_list_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args), 1, 1, 1);
}

/* P4.3b: m_e=2 pair consumer for the IQ2_XS gate/up matrices.  Verbatim
 * per-row arithmetic of the selected rows4 kernel; one weight block load is
 * shared by the two rows named in each compact pair entry. */
int ds4_gpu_matmul_iq2_xs_q8_k_pair_bases_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                expert_stride,
        uint32_t                n_total_experts,
        uint32_t                n_tokens,
        uint32_t                n_slots,
        uint32_t                in_dim,
        uint32_t                out_dim,
        uint32_t                cap_pairs,
        const ds4_gpu_tensor *pairs,
        const ds4_gpu_tensor *n_pairs,
        const ds4_gpu_tensor *expert_bases,
        const ds4_gpu_tensor *x) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !model_map || !pairs || !n_pairs || !expert_bases || !x ||
        n_total_experts == 0 || n_total_experts > 4096u || n_tokens == 0 ||
        n_tokens > 16u || n_slots == 0 || n_slots > 16u || in_dim == 0 ||
        (in_dim & 255u) != 0 || out_dim == 0 || cap_pairs == 0 ||
        cap_pairs > 64u || expert_stride == 0 || (expert_stride % 74u) != 0 ||
        weight_offset > model_size) return 0;
    const uint64_t blocks = in_dim / 256u;
    const uint64_t row_bytes = blocks * 74u;
    const uint64_t expert_bytes = (uint64_t)out_dim * row_bytes;
    if (expert_stride < expert_bytes ||
        (uint64_t)cap_pairs * 5u * sizeof(uint32_t) >
            ds4_gpu_tensor_bytes(pairs) ||
        ds4_gpu_tensor_bytes(n_pairs) < sizeof(uint32_t) ||
        ds4_gpu_tensor_bytes(expert_bases) <
            (uint64_t)n_total_experts * sizeof(uint64_t) ||
        (uint64_t)n_tokens * blocks * 292u > ds4_gpu_tensor_bytes(x) ||
        (uint64_t)n_tokens * n_slots * out_dim * sizeof(float) >
            ds4_gpu_tensor_bytes(out)) return 0;
    typedef struct {
        uint64_t w, x, pairs, n_pairs, dst, expert_stride_blocks;
        uint32_t in_dim, out_dim, n_slots, n_total_experts;
        uint64_t expert_bases;
        uint32_t use_expert_bases, pad;
    } ds4_vk_iq2_xs_q8_k_pair_args; /* 80 B */
    ds4_vk_iq2_xs_q8_k_pair_args args = {
        .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .x = ds4_vk_addr_of(x->ptr),
        .pairs = ds4_vk_addr_of(pairs->ptr),
        .n_pairs = ds4_vk_addr_of(n_pairs->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .expert_stride_blocks = expert_stride / 74u,
        .in_dim = in_dim, .out_dim = out_dim, .n_slots = n_slots,
        .n_total_experts = n_total_experts,
        .expert_bases = ds4_vk_addr_of(expert_bases->ptr),
        .use_expert_bases = 1u, .pad = 0 };
    if (!args.w || !args.x || !args.pairs || !args.n_pairs || !args.dst ||
        !args.expert_bases) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_matvec_iq2_xs_q8_k_pair_rows4_spv,
        vk_matvec_iq2_xs_q8_k_pair_rows4_spv_len, NULL);
    if (!pipeline) return 0;
    ds4_vk_qwen_path_set(2);
    int r = ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (out_dim + 3u) / 4u, cap_pairs, 1);
    ds4_vk_qwen_path_set(0);
    return r;
}

/* P4.3b: m_e=2 pair consumer for the IQ3_XXS gate/up matrices. */
int ds4_gpu_matmul_iq3_xxs_q8_k_pair_bases_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                expert_stride,
        uint32_t                n_total_experts,
        uint32_t                n_tokens,
        uint32_t                n_slots,
        uint32_t                in_dim,
        uint32_t                out_dim,
        uint32_t                cap_pairs,
        const ds4_gpu_tensor *pairs,
        const ds4_gpu_tensor *n_pairs,
        const ds4_gpu_tensor *expert_bases,
        const ds4_gpu_tensor *x) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !model_map || !pairs || !n_pairs || !expert_bases || !x ||
        n_total_experts == 0 || n_total_experts > 4096u || n_tokens == 0 ||
        n_tokens > 16u || n_slots == 0 || n_slots > 16u || in_dim == 0 ||
        (in_dim & 255u) != 0 || out_dim == 0 || cap_pairs == 0 ||
        cap_pairs > 64u || expert_stride == 0 || (expert_stride % 98u) != 0 ||
        weight_offset > model_size) return 0;
    const uint64_t blocks = in_dim / 256u;
    const uint64_t row_bytes = blocks * 98u;
    const uint64_t expert_bytes = (uint64_t)out_dim * row_bytes;
    if (expert_stride < expert_bytes ||
        (uint64_t)cap_pairs * 5u * sizeof(uint32_t) >
            ds4_gpu_tensor_bytes(pairs) ||
        ds4_gpu_tensor_bytes(n_pairs) < sizeof(uint32_t) ||
        ds4_gpu_tensor_bytes(expert_bases) <
            (uint64_t)n_total_experts * sizeof(uint64_t) ||
        (uint64_t)n_tokens * blocks * 292u > ds4_gpu_tensor_bytes(x) ||
        (uint64_t)n_tokens * n_slots * out_dim * sizeof(float) >
            ds4_gpu_tensor_bytes(out)) return 0;
    typedef struct {
        uint64_t w, x, pairs, n_pairs, dst, expert_stride_blocks;
        uint32_t in_dim, out_dim, n_slots, n_total_experts;
        uint64_t expert_bases;
        uint32_t use_expert_bases, pad;
    } ds4_vk_iq3_xxs_q8_k_pair_args; /* 80 B */
    ds4_vk_iq3_xxs_q8_k_pair_args args = {
        .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .x = ds4_vk_addr_of(x->ptr),
        .pairs = ds4_vk_addr_of(pairs->ptr),
        .n_pairs = ds4_vk_addr_of(n_pairs->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .expert_stride_blocks = expert_stride / 98u,
        .in_dim = in_dim, .out_dim = out_dim, .n_slots = n_slots,
        .n_total_experts = n_total_experts,
        .expert_bases = ds4_vk_addr_of(expert_bases->ptr),
        .use_expert_bases = 1u, .pad = 0 };
    if (!args.w || !args.x || !args.pairs || !args.n_pairs || !args.dst ||
        !args.expert_bases) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_matvec_iq3_xxs_q8_k_pair_rows4_spv,
        vk_matvec_iq3_xxs_q8_k_pair_rows4_spv_len, NULL);
    if (!pipeline) return 0;
    ds4_vk_qwen_path_set(2);
    int r = ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (out_dim + 3u) / 4u, cap_pairs, 1);
    ds4_vk_qwen_path_set(0);
    return r;
}

typedef struct {
    uint64_t w, x, selected, dst;
    uint64_t expert_stride_blocks;
    uint32_t in_dim, out_dim, n_slots, n_tokens, n_total_experts;
    uint64_t expert_bases;
    uint32_t use_expert_bases, pad;
} ds4_vk_iq3_xxs_q8_k_selected_args; /* 80 B */

int ds4_gpu_matmul_iq3_xxs_q8_k_selected_bases_tensor(
        ds4_gpu_tensor *out,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint64_t expert_stride,
        uint32_t n_total_experts,
        uint32_t n_expert_used,
        uint32_t in_dim,
        uint32_t out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *expert_bases,
        const ds4_gpu_tensor *x,
        uint32_t n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !model_map || !selected || !x || n_total_experts == 0 ||
        n_expert_used == 0 || n_expert_used > 16u || n_tokens == 0 ||
        in_dim == 0 || out_dim == 0 || (in_dim & 255u) != 0 ||
        expert_stride == 0 || (expert_stride % 98u) != 0) return 0;
    const uint64_t blocks = in_dim / 256u;
    if (blocks > UINT64_MAX / 98u ||
        (uint64_t)out_dim > UINT64_MAX / (blocks * 98u)) return 0;
    const uint64_t row_bytes = blocks * 98u;
    const uint64_t expert_bytes = (uint64_t)out_dim * row_bytes;
    const uint64_t slot_tokens = (uint64_t)n_tokens * n_expert_used;
    if (expert_stride < expert_bytes ||
        n_total_experts > UINT64_MAX / expert_stride ||
        weight_offset > model_size)
        return 0;
    const uint64_t last_offset =
        (uint64_t)(n_total_experts - 1u) * expert_stride;
    if (last_offset > model_size - weight_offset ||
        expert_bytes > model_size - weight_offset - last_offset ||
        slot_tokens > UINT64_MAX / (uint64_t)out_dim ||
        slot_tokens * out_dim > UINT64_MAX / sizeof(float) ||
        slot_tokens * out_dim * sizeof(float) > ds4_gpu_tensor_bytes(out) ||
        (uint64_t)n_tokens * n_expert_used * sizeof(uint32_t) >
            ds4_gpu_tensor_bytes(selected) ||
        (uint64_t)n_tokens * blocks > UINT64_MAX / 292u ||
        (uint64_t)n_tokens * blocks * 292u > ds4_gpu_tensor_bytes(x) ||
        slot_tokens > UINT32_MAX ||
        (expert_bases && ds4_gpu_tensor_bytes(expert_bases) <
            (uint64_t)n_total_experts * sizeof(uint64_t))) return 0;

    ds4_vk_iq3_xxs_q8_k_selected_args args = {
        .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .x = ds4_vk_addr_of(x->ptr),
        .selected = ds4_vk_addr_of(selected->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .expert_stride_blocks = expert_stride / 98u,
        .in_dim = in_dim,
        .out_dim = out_dim,
        .n_slots = n_expert_used,
        .n_tokens = n_tokens,
        .n_total_experts = n_total_experts,
        .expert_bases = expert_bases ? ds4_vk_addr_of(expert_bases->ptr) : 0,
        .use_expert_bases = expert_bases != NULL,
        .pad = 0,
    };
    if (!args.w || !args.x || !args.selected || !args.dst ||
        (args.use_expert_bases && !args.expert_bases)) return 0;
    bool rows4 = qwen_vk_dot_rows4_enabled("DS4_QWEN_VULKAN_IQ3_ROWS4");
    VkPipeline pipeline = rows4
        ? ds4_vk_pipeline_get(
              vk_matvec_iq3_xxs_q8_k_selected_rows4_spv,
              vk_matvec_iq3_xxs_q8_k_selected_rows4_spv_len, NULL)
        : ds4_vk_pipeline_get(
              vk_matvec_iq3_xxs_q8_k_selected_spv,
              vk_matvec_iq3_xxs_q8_k_selected_spv_len, NULL);
    if (!pipeline && rows4) {
        rows4 = false;
        pipeline = ds4_vk_pipeline_get(
            vk_matvec_iq3_xxs_q8_k_selected_spv,
            vk_matvec_iq3_xxs_q8_k_selected_spv_len, NULL);
    }
    if (!pipeline) return 0;
    static bool reported_iq3_rows4;
    if (rows4 && !reported_iq3_rows4) {
        fprintf(stderr,
                "ds4: Qwen IQ3_XXS selected rows4 Wave32 path active\n");
        reported_iq3_rows4 = true;
    }
    const uint32_t x_groups = rows4 ? (out_dim + 3u) / 4u : out_dim;
    ds4_vk_qwen_path_set(rows4 ? 2 : 12);
    int r = ds4_vk_dispatch(pipeline, &args, sizeof(args), x_groups,
                           (uint32_t)slot_tokens, 1);
    ds4_vk_qwen_path_set(0);
    return r;
}

int ds4_gpu_matmul_iq3_xxs_q8_k_selected_tensor(
        ds4_gpu_tensor *out,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint64_t expert_stride,
        uint32_t n_total_experts,
        uint32_t n_expert_used,
        uint32_t in_dim,
        uint32_t out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *x,
        uint32_t n_tokens) {
    return ds4_gpu_matmul_iq3_xxs_q8_k_selected_bases_tensor(
        out, model_map, model_size, weight_offset, expert_stride,
        n_total_experts, n_expert_used, in_dim, out_dim, selected, NULL, x,
        n_tokens);
}

typedef struct {
    uint64_t w, x, selected, dst;
    uint64_t expert_stride_blocks;
    uint32_t in_dim, out_dim, n_slots, n_tokens, n_total_experts;
    uint64_t expert_bases;
    uint32_t use_expert_bases, pad;
} ds4_vk_iq4_nl_q8_0_selected_args; /* 80 B */

/* EXPERIMENTAL (2026-09-11) F32 IQ4_NL down for decode N=1.  Same layout as
 * the Q8_0 wrapper, but x is a direct F32 activation buffer (no Q8_0
 * quantization) and the native rows4 pipeline runs one Wave64 wave per four
 * output rows with the GGUF-correct nibble decode (the older 64x4 shader used
 * an interleaved-nibble convention that is wrong for GGUF and was never
 * promoted).  Selected via DS4_QWEN_IQ4_NATIVE=1 in the decode path; the
 * promoted Q8_0/int-dot path is untouched. */
static int ds4_vk_dispatch_f32_selected(
        ds4_vk_iq4_nl_q8_0_selected_args args,
        uint32_t gx, uint32_t gy);
int ds4_gpu_matmul_iq4_nl_f32_selected_bases_tensor(
        ds4_gpu_tensor *out,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint64_t expert_stride,
        uint32_t n_total_experts,
        uint32_t n_expert_used,
        uint32_t in_dim,
        uint32_t out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *expert_bases,
        const ds4_gpu_tensor *x_f32,
        uint32_t n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !model_map || !selected || !x_f32 || n_total_experts == 0 ||
        n_expert_used == 0 || n_expert_used > 16u || n_tokens == 0 ||
        in_dim == 0 || out_dim == 0 || (in_dim & 31u) != 0 ||
        expert_stride == 0 || (expert_stride % 18u) != 0) return 0;
    const uint64_t blocks = in_dim / 32u;
    if (blocks > UINT64_MAX / 18u ||
        (uint64_t)out_dim > UINT64_MAX / (blocks * 18u)) return 0;
    const uint64_t row_bytes = blocks * 18u;
    const uint64_t expert_bytes = (uint64_t)out_dim * row_bytes;
    const uint64_t slot_tokens = (uint64_t)n_tokens * n_expert_used;
    if (expert_stride < expert_bytes ||
        n_total_experts > UINT64_MAX / expert_stride ||
        weight_offset > model_size)
        return 0;
    const uint64_t last_offset =
        (uint64_t)(n_total_experts - 1u) * expert_stride;
    if (last_offset > model_size - weight_offset ||
        expert_bytes > model_size - weight_offset - last_offset ||
        slot_tokens > UINT64_MAX / (uint64_t)out_dim ||
        slot_tokens * out_dim > UINT64_MAX / sizeof(float) ||
        slot_tokens * out_dim * sizeof(float) > ds4_gpu_tensor_bytes(out) ||
        (uint64_t)n_tokens * n_expert_used * sizeof(uint32_t) >
            ds4_gpu_tensor_bytes(selected) ||
        slot_tokens > UINT64_MAX / in_dim ||
        slot_tokens * in_dim * sizeof(float) > ds4_gpu_tensor_bytes(x_f32) ||
        slot_tokens > UINT32_MAX ||
        (expert_bases &&
         ds4_gpu_tensor_bytes(expert_bases) <
             (uint64_t)n_total_experts * sizeof(uint64_t))) return 0;

    ds4_vk_iq4_nl_q8_0_selected_args args = {
        .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .x = ds4_vk_addr_of(x_f32->ptr),
        .selected = ds4_vk_addr_of(selected->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .expert_stride_blocks = expert_stride / 18u,
        .in_dim = in_dim,
        .out_dim = out_dim,
        .n_slots = n_expert_used,
        .n_tokens = n_tokens,
        .n_total_experts = n_total_experts,
        .expert_bases = expert_bases ? ds4_vk_addr_of(expert_bases->ptr) : 0,
        .use_expert_bases = expert_bases != NULL,
        .pad = 0,
    };
    if (!args.w || !args.x || !args.selected || !args.dst ||
        (args.use_expert_bases && !args.expert_bases)) return 0;
    static bool reported_iq4_f32;
    if (!reported_iq4_f32) {
        fprintf(stderr,
                "ds4: Qwen IQ4_NL selected F32 64-lane native-subgroup path "
                "active (experimental — control is the Q8_0/int-dot staging "
                "kernel)\n");
        reported_iq4_f32 = true;
    }
    const uint32_t x_groups = (out_dim + 3u) / 4u;
    const uint32_t gy_dispatch = (uint32_t)slot_tokens;
    /* Compiler-defeat (2026-09-03): at -O3 -ffast-math, computing gx from
     * (out_dim+3)/4 in the same function as the struct-of-addresses args was
     * miscompiled (gx came from the dst BDA field).  Route the dispatch
     * through a noinline helper with the arguments frozen. */
    int rv = ds4_vk_dispatch_f32_selected(args, x_groups, gy_dispatch);
    return rv;
}

/* noinline helper: the compiler cannot alias args fields into grid args */
__attribute__((noinline)) static int ds4_vk_dispatch_f32_selected(
        ds4_vk_iq4_nl_q8_0_selected_args args,
        uint32_t gx, uint32_t gy) {
    VkPipeline pipeline = ds4_vk_pipeline_get_native_subgroup(
        vk_matvec_iq4_nl_f32_selected_native_rows4_spv,
        vk_matvec_iq4_nl_f32_selected_native_rows4_spv_len, NULL,
        "iq4_f32_native_rows4");
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args), gx, gy, 1);
}

/* Q8_0 selected-expert F32 matvec (AUDIT-2026-10-06 Q02).  Same ABI and
 * ownership contract as the IQ4_NL F32 selected wrapper above: per-slot
 * selected ids, per-expert BDA table (EP sentinel = id out of range, never
 * read) or contiguous stride mode, direct F32 activation.  Used by the
 * final Qwen target for gate/up and down of the routed experts; the numeric
 * contract is the CPU oracle qwen_row_dot(DS4_TENSOR_Q8_0, x_f32). */
int ds4_gpu_matmul_q8_0_f32_selected_bases_tensor(
        ds4_gpu_tensor *out,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint64_t expert_stride,
        uint32_t n_total_experts,
        uint32_t n_expert_used,
        uint32_t in_dim,
        uint32_t out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *expert_bases,
        const ds4_gpu_tensor *x_f32,
        uint32_t n_tokens,
        bool x_per_slot) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !model_map || !selected || !x_f32 || n_total_experts == 0 ||
        n_expert_used == 0 || n_expert_used > 16u || n_tokens == 0 ||
        in_dim == 0 || out_dim == 0 || (in_dim & 31u) != 0 ||
        expert_stride == 0 || (expert_stride % 34u) != 0) return 0;
    const uint64_t blocks = in_dim / 32u;
    if (blocks > UINT64_MAX / 34u ||
        (uint64_t)out_dim > UINT64_MAX / (blocks * 34u)) return 0;
    const uint64_t row_bytes = blocks * 34u;
    const uint64_t expert_bytes = (uint64_t)out_dim * row_bytes;
    const uint64_t slot_tokens = (uint64_t)n_tokens * n_expert_used;
    if (expert_stride < expert_bytes ||
        n_total_experts > UINT64_MAX / expert_stride ||
        weight_offset > model_size)
        return 0;
    const uint64_t last_offset =
        (uint64_t)(n_total_experts - 1u) * expert_stride;
    if (last_offset > model_size - weight_offset ||
        expert_bytes > model_size - weight_offset - last_offset ||
        slot_tokens > UINT64_MAX / (uint64_t)out_dim ||
        slot_tokens * out_dim > UINT64_MAX / sizeof(float) ||
        slot_tokens * out_dim * sizeof(float) > ds4_gpu_tensor_bytes(out) ||
        slot_tokens * sizeof(uint32_t) > ds4_gpu_tensor_bytes(selected) ||
        slot_tokens > UINT64_MAX / in_dim ||
        (uint64_t)(x_per_slot ? slot_tokens : n_tokens) * in_dim *
            sizeof(float) > ds4_gpu_tensor_bytes(x_f32) ||
        slot_tokens > UINT32_MAX ||
        (expert_bases &&
         ds4_gpu_tensor_bytes(expert_bases) <
             (uint64_t)n_total_experts * sizeof(uint64_t))) return 0;

    ds4_vk_iq4_nl_q8_0_selected_args args = {
        .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .x = ds4_vk_addr_of(x_f32->ptr),
        .selected = ds4_vk_addr_of(selected->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .expert_stride_blocks = expert_stride / 34u,
        .in_dim = in_dim,
        .out_dim = out_dim,
        .n_slots = n_expert_used,
        .n_tokens = n_tokens,
        .n_total_experts = n_total_experts,
        .expert_bases = expert_bases ? ds4_vk_addr_of(expert_bases->ptr) : 0,
        .use_expert_bases = expert_bases != NULL,
        .pad = x_per_slot ? 1u : 0u,
    };
    if (!args.w || !args.x || !args.selected || !args.dst ||
        (args.use_expert_bases && !args.expert_bases)) return 0;
    static bool reported_q8_0_f32_selected;
    if (!reported_q8_0_f32_selected) {
        fprintf(stderr,
                "ds4: Qwen Q8_0 selected F32 expert matvec active "
                "(final Qwen target contract)\n");
        reported_q8_0_f32_selected = true;
    }
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_matvec_q8_0_f32_selected_spv,
        vk_matvec_q8_0_f32_selected_spv_len, NULL);
    if (!pipeline) return 0;
    const uint32_t gx = (out_dim + 3u) / 4u;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args), gx,
                           (uint32_t)slot_tokens, 1);
}

/* Qwen selected Q8_0 x F32 batch bridge: cached host route plan + exact T4/T8
 * tiles, fused gate/up pair + SwiGLU + down + Qwen-safe weighted merge.
 * The 8700G measurements qualify T8 for final dimensions at M64/M65/M128;
 * T4 lazy remains selected for M>=64 outside those measured forms, and the
 * hoisted variants remain for smaller batches. R2 is default ON; setting it
 * to zero is a diagnostic rollback to the legacy T4 geometry.
 *
 * Same numeric contract as ds4_gpu_matmul_q8_0_f32_selected_bases_tensor
 * (Q8_0 dequantized x direct F32 activation, per-(token,slot) layouts);
 * the T4 tile only changes how many rowlist entries share one weight-block
 * load. Sentinel IDs (>= n_owned) are omitted by the host plan, so remote
 * experts never dereference a weight row. Zero-weight remote slots are
 * skipped before partial loads in the Qwen-specific merge. Returns 0 so
 * the caller can fall back to the selected chain. */
static int ds4_vk_qwen_q8_route_workspace_host_ensure(uint32_t n_owned,
                                                       uint64_t n_pairs) {
    ds4_vk_qwen_q8_route_workspace *w = &g_qwen_q8_route_workspace;
    uint32_t *new_counts = NULL, *new_cursor = NULL, *new_offsets = NULL;
    uint32_t *new_entries = NULL, *new_entry_of = NULL;
    uint32_t *new_tile_expert = NULL, *new_tile_entry0 = NULL;
    const uint32_t expert_cap = n_owned > w->expert_cap
        ? n_owned : w->expert_cap;
    const uint64_t pair_cap = n_pairs > w->pair_cap
        ? n_pairs : w->pair_cap;

    if (n_owned > w->expert_cap) {
        new_counts = calloc(expert_cap, sizeof(uint32_t));
        new_cursor = calloc(expert_cap, sizeof(uint32_t));
        new_offsets = calloc((size_t)expert_cap + 1u, sizeof(uint32_t));
        if (!new_counts || !new_cursor || !new_offsets) goto fail;
    }
    if (n_pairs > w->pair_cap) {
        if (pair_cap > SIZE_MAX / (4u * sizeof(uint32_t))) goto fail;
        new_entries = malloc((size_t)pair_cap * 4u * sizeof(uint32_t));
        new_entry_of = malloc((size_t)pair_cap * sizeof(uint32_t));
        new_tile_expert = malloc((size_t)pair_cap * sizeof(uint32_t));
        new_tile_entry0 = malloc((size_t)pair_cap * sizeof(uint32_t));
        if (!new_entries || !new_entry_of || !new_tile_expert ||
            !new_tile_entry0) goto fail;
    }

    if (new_counts) {
        free(w->counts);
        free(w->cursor);
        free(w->offsets);
        w->counts = new_counts;
        w->cursor = new_cursor;
        w->offsets = new_offsets;
        w->expert_cap = expert_cap;
        new_counts = new_cursor = new_offsets = NULL;
    }
    if (new_entries) {
        free(w->entries);
        free(w->entry_of);
        free(w->tile_expert);
        free(w->tile_entry0);
        w->entries = new_entries;
        w->entry_of = new_entry_of;
        w->tile_expert = new_tile_expert;
        w->tile_entry0 = new_tile_entry0;
        w->pair_cap = pair_cap;
        new_entries = new_entry_of = new_tile_expert =
            new_tile_entry0 = NULL;
    }
    return w->counts && w->cursor && w->offsets && w->entries &&
           w->entry_of && w->tile_expert && w->tile_entry0;

fail:
    free(new_counts);
    free(new_cursor);
    free(new_offsets);
    free(new_entries);
    free(new_entry_of);
    free(new_tile_expert);
    free(new_tile_entry0);
    return 0;
}

/* Grow all Q8 GPU scratch transactionally. In particular, the 4-byte count
 * remains one owned allocation across shape growth; retiring/replacing it
 * used to leak one Vulkan allocation per new maximum batch. */
static int ds4_vk_qwen_q8_route_workspace_gpu_ensure(uint32_t n_owned,
                                                      uint64_t n_pairs) {
    ds4_gpu_tensor *new_counts = NULL, *new_offsets = NULL;
    ds4_gpu_tensor *new_entries = NULL, *new_entry_of = NULL;
    ds4_gpu_tensor *new_tile_expert = NULL, *new_tile_entry0 = NULL;
    ds4_gpu_tensor *new_tile_count = NULL;
    const uint64_t expert_bytes = ((uint64_t)n_owned + 1u) * 4u;
    const uint64_t entries_bytes = n_pairs * 16u;
    const uint64_t entry_of_bytes = n_pairs * 4u;
    const bool grow_experts = !g_qwen_moe_rl_counts ||
        !g_qwen_moe_rl_offsets || g_qwen_moe_rl_expert_cap < n_owned;
    const bool grow_entries = !g_qwen_moe_rl_entries ||
        g_qwen_moe_rl_entries_bytes < entries_bytes;
    const bool grow_entry_of = !g_qwen_moe_rl_entry_of ||
        g_qwen_moe_rl_entry_of_bytes < entry_of_bytes;
    const bool grow_tiles = !g_qwen_moe_t4_tile_expert ||
        !g_qwen_moe_t4_tile_entry0 || g_qwen_moe_t4_tile_cap < n_pairs;

    if (grow_experts) {
        new_counts = ds4_gpu_tensor_alloc(expert_bytes);
        new_offsets = ds4_gpu_tensor_alloc(expert_bytes);
        if (!new_counts || !new_offsets) goto fail;
    }
    if (grow_entries) {
        new_entries = ds4_gpu_tensor_alloc(entries_bytes);
        if (!new_entries) goto fail;
    }
    if (grow_entry_of) {
        new_entry_of = ds4_gpu_tensor_alloc(entry_of_bytes);
        if (!new_entry_of) goto fail;
    }
    if (grow_tiles) {
        new_tile_expert = ds4_gpu_tensor_alloc(n_pairs * 4u);
        new_tile_entry0 = ds4_gpu_tensor_alloc(n_pairs * 4u);
        if (!new_tile_expert || !new_tile_entry0) goto fail;
    }
    if (!g_qwen_moe_t4_tile_count) {
        new_tile_count = ds4_gpu_tensor_alloc(4u);
        if (!new_tile_count) goto fail;
    }

    if (new_counts) {
        if (g_qwen_moe_rl_counts)
            ds4_vk_retire_tensor(g_qwen_moe_rl_counts);
        if (g_qwen_moe_rl_offsets)
            ds4_vk_retire_tensor(g_qwen_moe_rl_offsets);
        g_qwen_moe_rl_counts = new_counts;
        g_qwen_moe_rl_offsets = new_offsets;
        g_qwen_moe_rl_expert_cap = n_owned;
        new_counts = new_offsets = NULL;
    }
    if (new_entries) {
        if (g_qwen_moe_rl_entries)
            ds4_vk_retire_tensor(g_qwen_moe_rl_entries);
        g_qwen_moe_rl_entries = new_entries;
        g_qwen_moe_rl_entries_bytes = entries_bytes;
        new_entries = NULL;
    }
    if (new_entry_of) {
        if (g_qwen_moe_rl_entry_of)
            ds4_vk_retire_tensor(g_qwen_moe_rl_entry_of);
        g_qwen_moe_rl_entry_of = new_entry_of;
        g_qwen_moe_rl_entry_of_bytes = entry_of_bytes;
        new_entry_of = NULL;
    }
    if (new_tile_expert) {
        if (g_qwen_moe_t4_tile_expert)
            ds4_vk_retire_tensor(g_qwen_moe_t4_tile_expert);
        if (g_qwen_moe_t4_tile_entry0)
            ds4_vk_retire_tensor(g_qwen_moe_t4_tile_entry0);
        g_qwen_moe_t4_tile_expert = new_tile_expert;
        g_qwen_moe_t4_tile_entry0 = new_tile_entry0;
        g_qwen_moe_t4_tile_cap = n_pairs;
        new_tile_expert = new_tile_entry0 = NULL;
    }
    if (new_tile_count) {
        g_qwen_moe_t4_tile_count = new_tile_count;
        new_tile_count = NULL;
    }
    return 1;

fail:
    ds4_gpu_tensor_free(new_counts);
    ds4_gpu_tensor_free(new_offsets);
    ds4_gpu_tensor_free(new_entries);
    ds4_gpu_tensor_free(new_entry_of);
    ds4_gpu_tensor_free(new_tile_expert);
    ds4_gpu_tensor_free(new_tile_entry0);
    ds4_gpu_tensor_free(new_tile_count);
    return 0;
}

/* Build the exact expert-major plan from the host-remapped selected IDs.
 * This preserves top-k, weights, sentinel and slot order while replacing
 * count/scan, scatter and tile-build dispatches with cached CPU packing. */
static int ds4_vk_qwen_q8_route_plan_upload(
        const ds4_gpu_tensor *selected, uint32_t n_tokens, uint32_t n_slots,
        uint32_t n_owned, uint32_t tile_m, uint32_t *out_tile_count) {
    if (!selected || !selected->ptr || !out_tile_count || n_tokens == 0u ||
        n_slots == 0u || n_owned == 0u || n_owned > 512u ||
        (tile_m != 4u && tile_m != 8u))
        return 0;
    const uint64_t n_pairs = (uint64_t)n_tokens * n_slots;
    if (n_pairs == 0u || n_pairs > UINT32_MAX ||
        n_pairs > SIZE_MAX / (4u * sizeof(uint32_t)) ||
        n_pairs * sizeof(uint32_t) > ds4_gpu_tensor_bytes(selected) ||
        !ds4_vk_qwen_q8_route_workspace_host_ensure(n_owned, n_pairs) ||
        !ds4_vk_qwen_q8_route_workspace_gpu_ensure(n_owned, n_pairs))
        return 0;

    ds4_vk_qwen_q8_route_workspace *w = &g_qwen_q8_route_workspace;
    const uint32_t *selected_ids = (const uint32_t *)selected->ptr;
    memset(w->counts, 0, (size_t)n_owned * sizeof(uint32_t));
    memset(w->entry_of, 0xff, (size_t)n_pairs * sizeof(uint32_t));
    for (uint64_t i = 0; i < n_pairs; i++) {
        const uint32_t expert = selected_ids[i];
        if (expert < n_owned) {
            if (w->counts[expert] == UINT32_MAX) return 0;
            w->counts[expert]++;
        }
    }
    w->offsets[0] = 0u;
    for (uint32_t e = 0; e < n_owned; e++) {
        if (w->counts[e] > UINT32_MAX - w->offsets[e]) return 0;
        w->offsets[e + 1u] = w->offsets[e] + w->counts[e];
        w->cursor[e] = 0u;
    }
    for (uint64_t i = 0; i < n_pairs; i++) {
        const uint32_t expert = selected_ids[i];
        if (expert >= n_owned) continue;
        const uint32_t entry = w->offsets[expert] + w->cursor[expert]++;
        const uint64_t base = (uint64_t)entry * 4u;
        w->entries[base + 0u] = (uint32_t)(i / n_slots);
        w->entries[base + 1u] = (uint32_t)(i % n_slots);
        w->entries[base + 2u] = expert;
        w->entries[base + 3u] = 0u;
        w->entry_of[i] = entry;
    }
    uint32_t tile_count = 0u;
    for (uint32_t e = 0; e < n_owned; e++) {
        const uint32_t count = w->offsets[e + 1u] - w->offsets[e];
        const uint32_t n_tiles = (count + tile_m - 1u) / tile_m;
        for (uint32_t k = 0; k < n_tiles; k++) {
            if (tile_count >= n_pairs) return 0;
            w->tile_expert[tile_count] = e;
            w->tile_entry0[tile_count] = w->offsets[e] + tile_m * k;
            tile_count++;
        }
    }

    const uint32_t n_entries = w->offsets[n_owned];
    if (!ds4_gpu_tensor_write(g_qwen_moe_rl_counts, 0, w->counts,
                              (uint64_t)n_owned * sizeof(uint32_t)) ||
        !ds4_gpu_tensor_write(g_qwen_moe_rl_offsets, 0, w->offsets,
                              ((uint64_t)n_owned + 1u) * sizeof(uint32_t)) ||
        (n_entries && !ds4_gpu_tensor_write(
            g_qwen_moe_rl_entries, 0, w->entries,
            (uint64_t)n_entries * 4u * sizeof(uint32_t))) ||
        !ds4_gpu_tensor_write(g_qwen_moe_rl_entry_of, 0, w->entry_of,
                              n_pairs * sizeof(uint32_t)) ||
        (tile_count &&
         (!ds4_gpu_tensor_write(g_qwen_moe_t4_tile_expert, 0,
                                w->tile_expert,
                                (uint64_t)tile_count * sizeof(uint32_t)) ||
          !ds4_gpu_tensor_write(g_qwen_moe_t4_tile_entry0, 0,
                                w->tile_entry0,
                                (uint64_t)tile_count * sizeof(uint32_t)))) ||
        !ds4_gpu_tensor_write(g_qwen_moe_t4_tile_count, 0, &tile_count,
                              sizeof(tile_count)))
        return 0;
    *out_tile_count = tile_count;
    return 1;
}

static int ds4_vk_qwen_q8_weighted_sum(ds4_gpu_tensor *out,
                                        const ds4_gpu_tensor *partials,
                                        const ds4_gpu_tensor *weights,
                                        const ds4_gpu_tensor *selected,
                                        uint32_t n_owned,
                                        uint32_t n_tokens,
                                        uint32_t n_embd,
                                        uint32_t n_slots) {
    if (!out || !partials || !weights || !selected || n_owned == 0u ||
        n_owned > 512u ||
        n_tokens == 0u || n_embd == 0u ||
        n_slots == 0u || n_slots > 16u ||
        n_tokens > UINT32_MAX / n_embd ||
        n_slots > UINT32_MAX / n_embd ||
        (uint64_t)n_tokens * n_slots > UINT32_MAX)
        return 0;
    const uint64_t n_elem = (uint64_t)n_tokens * n_embd;
    const uint64_t partial_elems = n_elem * n_slots;
    if (partial_elems > UINT32_MAX ||
        partial_elems > UINT64_MAX / sizeof(float) ||
        n_elem > UINT64_MAX / sizeof(float) ||
        (uint64_t)n_tokens * n_slots > UINT64_MAX / sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < n_elem * sizeof(float) ||
        ds4_gpu_tensor_bytes(partials) < partial_elems * sizeof(float) ||
        ds4_gpu_tensor_bytes(weights) <
            (uint64_t)n_tokens * n_slots * sizeof(float) ||
        ds4_gpu_tensor_bytes(selected) <
            (uint64_t)n_tokens * n_slots * sizeof(uint32_t))
        return 0;
    typedef struct {
        uint64_t x, w, selected, dst;
        uint32_t n_embd, n_hc, n_tokens, w_token_stride, n_owned;
    } args_t; /* 56 B, including 4 B tail padding */
    args_t args = {
        .x = ds4_vk_addr_of(partials->ptr),
        .w = ds4_vk_addr_of(weights->ptr),
        .selected = ds4_vk_addr_of(selected->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .n_embd = n_embd, .n_hc = n_slots, .n_tokens = n_tokens,
        .w_token_stride = n_slots, .n_owned = n_owned,
    };
    if (!args.x || !args.w || !args.selected || !args.dst) return 0;
    VkPipeline p = ds4_vk_pipeline_get(
        vk_qwen_moe_q8_weighted_sum_spv,
        vk_qwen_moe_q8_weighted_sum_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args),
                           (uint32_t)((n_elem + 255u) / 256u), 1, 1);
}

int ds4_gpu_qwen_moe_q8_weighted_sum_tensor(
        ds4_gpu_tensor *out,
        const ds4_gpu_tensor *partials,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *selected,
        uint32_t n_owned,
        uint32_t n_tokens,
        uint32_t n_embd,
        uint32_t n_slots) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return ds4_vk_qwen_q8_weighted_sum(out, partials, weights, selected,
                                      n_owned, n_tokens, n_embd, n_slots);
}

int ds4_gpu_qwen_moe_q8_0_t4_batch_tensor(
        ds4_gpu_tensor *out,
        ds4_gpu_tensor *gate,
        ds4_gpu_tensor *up,
        ds4_gpu_tensor *mid,
        ds4_gpu_tensor *partials,
        const void *model_map,
        uint64_t model_size,
        uint64_t gate_offset, uint64_t gate_stride,
        uint64_t up_offset, uint64_t up_stride,
        uint64_t down_offset, uint64_t down_stride,
        uint32_t n_owned, uint32_t n_slots,
        uint32_t n_embd, uint32_t n_ff,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *gate_bases,
        const ds4_gpu_tensor *up_bases,
        const ds4_gpu_tensor *down_bases,
        const ds4_gpu_tensor *x_f32,
        uint32_t n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !gate || !up || !mid || !partials || !model_map ||
        !selected || !weights || !gate_bases || !up_bases || !down_bases ||
        !x_f32 || n_owned == 0u || n_owned > 512u || n_slots == 0u ||
        n_slots > 16u || n_tokens == 0u || n_embd == 0u || n_ff == 0u ||
        (n_embd % 32u) != 0u || (n_ff % 32u) != 0u ||
        gate_stride == 0u || up_stride == 0u || down_stride == 0u)
        return 0;
    const uint64_t n_pairs = (uint64_t)n_tokens * n_slots;
    if (n_pairs == 0u || n_pairs > UINT32_MAX) return 0;
    const char *t4_r2_env = getenv("DS4_QWEN_MOE_Q8_T4_R2");
    const bool t4_r2 =
        !(t4_r2_env && t4_r2_env[0] == '0' && t4_r2_env[1] == '\0');
    const bool qwen_t4_final_shape =
        n_embd == 2560u && n_ff == 640u && n_slots == 10u;
    const char *t4_lazy_env = getenv("DS4_QWEN_MOE_Q8_T4_LAZY");
    const bool t4_lazy_enabled =
        !(t4_lazy_env && t4_lazy_env[0] == '0' && t4_lazy_env[1] == '\0');
    const bool qwen_t4_lazy_pair = t4_lazy_enabled && t4_r2 &&
                                   qwen_t4_final_shape && n_tokens >= 64u;
    const bool qwen_t4_lazy_down = qwen_t4_lazy_pair;
    const char *route_plan_env = getenv("DS4_QWEN_MOE_Q8_ROUTE_PLAN");
    const bool route_plan_enabled = !route_plan_env ||
                                   strcmp(route_plan_env, "0") != 0;
    static const uint32_t qwen_t4_hdata[2] = { 8u, 2u };
    static const VkSpecializationMapEntry qwen_t4_hme[2] = {
        { .constantID = 0, .offset = 0u, .size = sizeof(uint32_t) },
        { .constantID = 1, .offset = sizeof(uint32_t),
          .size = sizeof(uint32_t) },
    };
    static const VkSpecializationInfo qwen_t4_hspec = {
        .mapEntryCount = 2u, .pMapEntries = qwen_t4_hme,
        .dataSize = sizeof(qwen_t4_hdata), .pData = qwen_t4_hdata };
    const char *t8_env = getenv("DS4_QWEN_MOE_Q8_T8");
    const bool t8_enabled =
        !(t8_env && t8_env[0] == '0' && t8_env[1] == '\0');
    const bool qwen_t8_shape = qwen_t4_final_shape &&
        (n_tokens == 64u || n_tokens == 65u || n_tokens == 128u);
    VkPipeline p8 = (qwen_t8_shape && t8_enabled && route_plan_enabled &&
                     qwen_t4_lazy_pair)
        ? ds4_vk_pipeline_get(
            vk_qwen_moe_pair_q8_0_f32_t8_lazy_u8_spv,
            vk_qwen_moe_pair_q8_0_f32_t8_lazy_u8_spv_len,
            &qwen_t4_hspec) : VK_NULL_HANDLE;
    VkPipeline d8 = (qwen_t8_shape && t8_enabled && route_plan_enabled &&
                     qwen_t4_lazy_down)
        ? ds4_vk_pipeline_get(
            vk_qwen_moe_down_q8_0_f32_t8_lazy_u8_spv,
            vk_qwen_moe_down_q8_0_f32_t8_lazy_u8_spv_len,
            &qwen_t4_hspec) : VK_NULL_HANDLE;
    const bool qwen_t8_active = p8 != VK_NULL_HANDLE &&
                                d8 != VK_NULL_HANDLE;
    const uint64_t slot_ff_bytes = n_pairs * n_ff * sizeof(float);
    const uint64_t slot_emb_bytes = n_pairs * n_embd * sizeof(float);
    const uint64_t tok_emb_bytes = (uint64_t)n_tokens * n_embd * sizeof(float);
    if (slot_ff_bytes > ds4_gpu_tensor_bytes(gate) ||
        slot_ff_bytes > ds4_gpu_tensor_bytes(up) ||
        slot_ff_bytes > ds4_gpu_tensor_bytes(mid) ||
        slot_emb_bytes > ds4_gpu_tensor_bytes(partials) ||
        tok_emb_bytes > ds4_gpu_tensor_bytes(out) ||
        tok_emb_bytes > ds4_gpu_tensor_bytes(x_f32) ||
        n_pairs * sizeof(uint32_t) > ds4_gpu_tensor_bytes(selected) ||
        n_pairs * sizeof(float) > ds4_gpu_tensor_bytes(weights) ||
        (uint64_t)n_owned * sizeof(uint64_t) >
            ds4_gpu_tensor_bytes(gate_bases) ||
        (uint64_t)n_owned * sizeof(uint64_t) >
            ds4_gpu_tensor_bytes(up_bases) ||
        (uint64_t)n_owned * sizeof(uint64_t) >
            ds4_gpu_tensor_bytes(down_bases))
        return 0;
    if ((uint64_t)n_owned * gate_stride > model_size ||
        (uint64_t)n_owned * up_stride > model_size ||
        (uint64_t)n_owned * down_stride > model_size ||
        gate_offset > model_size || up_offset > model_size ||
        down_offset > model_size)
        return 0;

    if (!ds4_vk_qwen_q8_route_workspace_gpu_ensure(n_owned, n_pairs) ||
        !ds4_vk_qwen_q8_route_workspace_host_ensure(n_owned, n_pairs))
        return 0;

    typedef struct {
        uint64_t selected, counts, offsets, entries, entry_of;
        uint32_t n_tokens, n_slots, n_owned, mode;
    } qwen_t4_gather_args_t;
    qwen_t4_gather_args_t ga = {
        .selected = ds4_vk_addr_of(selected->ptr),
        .counts = ds4_vk_addr_of(g_qwen_moe_rl_counts->ptr),
        .offsets = ds4_vk_addr_of(g_qwen_moe_rl_offsets->ptr),
        .entries = ds4_vk_addr_of(g_qwen_moe_rl_entries->ptr),
        .entry_of = ds4_vk_addr_of(g_qwen_moe_rl_entry_of->ptr),
        .n_tokens = n_tokens, .n_slots = n_slots,
        .n_owned = n_owned, .mode = 0u };
    if (!ga.selected || !ga.counts || !ga.offsets || !ga.entries ||
        !ga.entry_of) return 0;
    typedef struct {
        uint64_t offsets, tile_expert, tile_entry0, tile_count;
        uint32_t n_owned;
    } qwen_t4_tile_args_t;
    qwen_t4_tile_args_t ta = {
        .offsets = ga.offsets,
        .tile_expert = ds4_vk_addr_of(g_qwen_moe_t4_tile_expert->ptr),
        .tile_entry0 = ds4_vk_addr_of(g_qwen_moe_t4_tile_entry0->ptr),
        .tile_count = ds4_vk_addr_of(g_qwen_moe_t4_tile_count->ptr),
        .n_owned = n_owned };
    if (!ta.offsets || !ta.tile_expert || !ta.tile_entry0 ||
        !ta.tile_count) return 0;

    /* The host bridge already owns these remapped IDs. Build expert-major
     * entries and T4/T8 descriptors there, then upload the exact live span;
     * no router re-read, extra submit, or device readback is added. */
    uint32_t exact_tile_count = 0u;
    /* CPU packing won on the same final shapes/rank fixtures used to qualify
     * T8. Outside these measured forms, retain the existing GPU metadata
     * path; an M83 wrapper sample showed a wall regression for CPU planning. */
    const bool host_route_plan = route_plan_enabled && qwen_t8_shape &&
                                 t4_r2 && t4_lazy_enabled;
    uint32_t tile_m = qwen_t8_active ? 8u : 4u;
    if (host_route_plan) {
        if (!ds4_vk_qwen_q8_route_plan_upload(
                selected, n_tokens, n_slots, n_owned, tile_m,
                &exact_tile_count))
            return 0;
    } else {
        if (qwen_t8_active) return 0;
        /* Diagnostic rollback to the original GPU gather and T4 tile build. */
        VkPipeline gp = ds4_vk_pipeline_get(
            vk_qwen_moe_gather_rowlist_spv,
            vk_qwen_moe_gather_rowlist_spv_len, NULL);
        if (!gp || !ds4_vk_dispatch(gp, &ga, sizeof(ga), 1, 1, 1))
            return 0;
        ga.mode = 1u;
        if (!ds4_vk_dispatch(gp, &ga, sizeof(ga), 1, 1, 1)) return 0;
        VkPipeline tp = ds4_vk_pipeline_get(
            vk_qwen_moe_tile_build_q8_spv,
            vk_qwen_moe_tile_build_q8_spv_len, NULL);
        if (!tp || !ds4_vk_dispatch(tp, &ta, sizeof(ta), 1, 1, 1))
            return 0;
    }
    const char *t4_bound_env = getenv("DS4_QWEN_MOE_Q8_T4_GRID_BOUND");
    const bool t4_bound = !t4_bound_env ||
        strcmp(t4_bound_env, "0") != 0;
    const uint32_t t4_grid_y = host_route_plan
        ? (exact_tile_count ? exact_tile_count : 1u)
        : (t4_bound ? ds4_qwen_t4_grid_y_bound((uint32_t)n_pairs, n_owned)
                    : (uint32_t)n_pairs);
    if (t4_grid_y == 0u) return 0;

    /* Pair/down share the exact route plan; shape selects T8 only where the
     * 8700G measurements covered both ranks and all three route percentiles. */
    typedef struct {
        uint64_t gate_bases, up_bases, x, dst_gate, dst_up;
        uint64_t entries, offsets, tile_expert, tile_entry0, tile_count;
        uint32_t in_dim, out_dim, n_slots, n_tokens;
    } qwen_t4_pair_args_t; /* 96 B — MUST match the shader PC */
    /* T4/T8 pair and down shaders share this 96-byte argument block. */
    qwen_t4_pair_args_t pa = {
        .gate_bases = ds4_vk_addr_of(gate_bases->ptr),
        .up_bases = ds4_vk_addr_of(up_bases->ptr),
        .x = ds4_vk_addr_of(x_f32->ptr),
        .dst_gate = ds4_vk_addr_of(gate->ptr),
        .dst_up = ds4_vk_addr_of(up->ptr),
        .entries = ga.entries, .offsets = ga.offsets,
        .tile_expert = ta.tile_expert, .tile_entry0 = ta.tile_entry0,
        .tile_count = ta.tile_count,
        .in_dim = n_embd, .out_dim = n_ff,
        .n_slots = n_slots, .n_tokens = n_tokens };
    if (!pa.gate_bases || !pa.up_bases || !pa.x || !pa.dst_gate ||
        !pa.dst_up) return 0;
    bool pair_lazy_active = false;
    VkPipeline pp = qwen_t8_active ? p8 : qwen_t4_lazy_pair ?
        ds4_vk_pipeline_get(vk_qwen_moe_pair_q8_0_f32_t4_lazy_u8_spv,
                            vk_qwen_moe_pair_q8_0_f32_t4_lazy_u8_spv_len,
                            &qwen_t4_hspec) : VK_NULL_HANDLE;
    pair_lazy_active = pp != VK_NULL_HANDLE;
    if (!pp) pp = t4_r2 ?
        ds4_vk_pipeline_get(vk_qwen_moe_pair_q8_0_f32_t4_hoist_spv,
                            vk_qwen_moe_pair_q8_0_f32_t4_hoist_spv_len,
                            &qwen_t4_hspec) :
        ds4_vk_pipeline_get(vk_qwen_moe_pair_q8_0_f32_t4_spv,
                            vk_qwen_moe_pair_q8_0_f32_t4_spv_len, NULL);
    if (!pp) return 0;
    if (!ds4_vk_dispatch(pp, &pa, sizeof(pa),
                         t4_r2 ? (n_ff + 7u) / 8u : (n_ff + 3u) / 4u,
                         t4_grid_y, 1)) return 0;
    {
        static bool reported_lazy, reported_hoist, reported_legacy;
        bool *reported = pair_lazy_active ? &reported_lazy :
                         (t4_r2 ? &reported_hoist : &reported_legacy);
        if (!*reported) {
            fprintf(stderr,
                    "ds4: Qwen T%u pair dispatched %s (M=%u slots=%u)\n",
                    qwen_t8_active ? 8u : 4u,
                    qwen_t8_active ? "lazy-u8" : pair_lazy_active ? "lazy-u8" :
                    (t4_r2 ? "hoisted" : "legacy"), n_tokens, n_slots);
            *reported = true;
        }
    }

    /* 4. SwiGLU (existing op; slot order preserved) */
    if (!ds4_gpu_swiglu_tensor(mid, gate, up,
                               (uint32_t)(n_pairs * n_ff), 0.0f, 1.0f))
        return 0;

    /* 5. down over the same T4 tiles (grid.x = ceil(n_embd / 128)) */
    typedef struct {
        uint64_t down_bases, mid, dst;
        uint64_t entries, offsets, tile_expert, tile_entry0, tile_count;
        uint32_t in_dim, out_dim, n_slots, n_tokens;
    } qwen_t4_down_args_t; /* 80 B — MUST match the shader PC */
    qwen_t4_down_args_t da = {
        .down_bases = ds4_vk_addr_of(down_bases->ptr),
        .mid = ds4_vk_addr_of(mid->ptr),
        .dst = ds4_vk_addr_of(partials->ptr),
        .entries = ga.entries, .offsets = ga.offsets,
        .tile_expert = ta.tile_expert, .tile_entry0 = ta.tile_entry0,
        .tile_count = ta.tile_count,
        .in_dim = n_ff, .out_dim = n_embd,
        .n_slots = n_slots, .n_tokens = n_tokens };
    if (!da.down_bases || !da.mid || !da.dst) return 0;
    bool down_lazy_active = false;
    VkPipeline dp = qwen_t8_active ? d8 : qwen_t4_lazy_down ?
        ds4_vk_pipeline_get(vk_qwen_moe_down_q8_0_f32_t4_lazy_u8_spv,
                            vk_qwen_moe_down_q8_0_f32_t4_lazy_u8_spv_len,
                            &qwen_t4_hspec) : VK_NULL_HANDLE;
    down_lazy_active = dp != VK_NULL_HANDLE;
    if (!dp) dp = t4_r2 ?
        ds4_vk_pipeline_get(vk_qwen_moe_down_q8_0_f32_t4_hoist_spv,
                            vk_qwen_moe_down_q8_0_f32_t4_hoist_spv_len,
                            &qwen_t4_hspec) :
        ds4_vk_pipeline_get(vk_qwen_moe_down_q8_0_f32_t4_spv,
                            vk_qwen_moe_down_q8_0_f32_t4_spv_len, NULL);
    if (!dp) return 0;
    if (!ds4_vk_dispatch(dp, &da, sizeof(da),
                         t4_r2 ? (n_embd + 7u) / 8u : (n_embd + 3u) / 4u,
                         t4_grid_y, 1)) return 0;
    {
        static bool reported_lazy, reported_hoist, reported_legacy;
        bool *reported = down_lazy_active ? &reported_lazy :
                         (t4_r2 ? &reported_hoist : &reported_legacy);
        if (!*reported) {
            fprintf(stderr,
                    "ds4: Qwen T%u down dispatched %s (M=%u slots=%u)\n",
                    qwen_t8_active ? 8u : 4u,
                    qwen_t8_active ? "lazy-u8" : down_lazy_active ? "lazy-u8" :
                    (t4_r2 ? "hoisted" : "legacy"), n_tokens, n_slots);
            *reported = true;
        }
    }

    /* 6. Qwen-only merge skips zero-weight remote slots before loading the
     * partial, so stale NaN/Inf values cannot poison the local result. */
    if (!ds4_vk_qwen_q8_weighted_sum(out, partials, weights, selected,
                                     n_owned, n_tokens, n_embd, n_slots))
        return 0;
    {
        static bool reported_q8_t4;
        if (!reported_q8_t4) {
            fprintf(stderr,
                    "ds4: Qwen MoE Q8_0 T%u grouped batch active "
                    "(route=%s, n_tok=%u, owned=%u, hoist=%s, "
                    "grid=%s, grid_y=%u, pairs=%u)\n",
                    qwen_t8_active ? 8u : 4u,
                    host_route_plan ? "host-exact" : "gpu",
                    n_tokens, n_owned, t4_r2 ? "r2" : "off",
                    host_route_plan ? "exact" :
                        (t4_bound ? "bound" : "full"), t4_grid_y,
                    (uint32_t)n_pairs);
            reported_q8_t4 = true;
        }
    }
    return 1;
}

/* TP-expert down K-window (AUDIT-2026-09-14 P2.5, selected M=1 first).
 * Wave32 single-row/single-chain kernel: one 32-lane wave per output row
 * over k_cnt_blocks owned complete 32-value IQ4_NL blocks with byte
 * strides.  Weights are WINDOW-LOCAL by contract (the window's blocks
 * densely: pack-compact blobs in production); only the activation index
 * carries k_off (full F32 row, identical on both ranks).  Wave32
 * DELIBERATELY, not Wave64 rows4: the backend invariant is 32-lane
 * subgroups (requiredSubgroupSize=32 honored), while required-64 was
 * observed compiling Wave32 on this RADV for this shader class (NIR
 * api_subgroup_size: 32, zero exec_hi), silently halving Wave64 lane
 * layouts — including the experimental native F32 rows4 kernel.  Not
 * consulted by any production path yet — island vehicle for the P2
 * EP-vs-TP decision.  DeepSeek never calls this (Qwen MoE IQ4_NL only). */
typedef struct {
    uint64_t w, x, selected, dst;
    uint64_t expert_stride_bytes;
    uint64_t row_stride_bytes;
    uint32_t in_dim, out_dim, n_slots, n_tokens;
    uint32_t n_total_experts, k_off_blocks, k_cnt_blocks, local_pad0;
} ds4_vk_iq4_kslice_args; /* 80 B, mirrors the shader PC exactly */
static int ds4_vk_dispatch_iq4_kslice_selected(
        ds4_vk_iq4_kslice_args args, uint32_t gx, uint32_t gy);
int ds4_gpu_matmul_iq4_nl_f32_selected_kslice_tensor(
        ds4_gpu_tensor *out,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint64_t expert_stride_bytes,
        uint32_t n_total_experts,
        uint32_t n_expert_used,
        uint32_t full_in_dim,
        uint32_t k_off_blocks,
        uint32_t k_cnt_blocks,
        uint32_t row_stride_bytes,
        uint32_t out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *x_f32,
        uint32_t n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !model_map || !selected || !x_f32 || n_total_experts == 0 ||
        n_expert_used == 0 || n_expert_used > 16u || n_tokens == 0 ||
        full_in_dim == 0 || (full_in_dim & 31u) != 0 || out_dim == 0 ||
        k_cnt_blocks == 0 || row_stride_bytes == 0 ||
        expert_stride_bytes == 0)
        return 0;
    const uint64_t full_blocks = full_in_dim / 32u;
    const uint64_t window_bytes = (uint64_t)k_cnt_blocks * 18u;
    if ((uint64_t)k_off_blocks + k_cnt_blocks > full_blocks ||
        (uint64_t)row_stride_bytes < window_bytes ||
        full_blocks > UINT32_MAX || out_dim > UINT32_MAX ||
        n_tokens > UINT32_MAX)
        return 0;
    uint64_t expert_bytes = 0;
    if (row_stride_bytes > UINT64_MAX / (uint64_t)out_dim ||
        ((expert_bytes = (uint64_t)out_dim * row_stride_bytes) == 0))
        return 0;
    if (expert_stride_bytes < expert_bytes ||
        n_total_experts > UINT64_MAX / expert_stride_bytes ||
        weight_offset > model_size)
        return 0;
    const uint64_t last_offset =
        (uint64_t)(n_total_experts - 1u) * expert_stride_bytes;
    const uint64_t slot_tokens = (uint64_t)n_tokens * n_expert_used;
    if (last_offset > model_size - weight_offset ||
        expert_bytes > model_size - weight_offset - last_offset ||
        slot_tokens > UINT64_MAX / (uint64_t)out_dim ||
        slot_tokens * out_dim > UINT64_MAX / sizeof(float) ||
        slot_tokens * out_dim * sizeof(float) > ds4_gpu_tensor_bytes(out) ||
        (uint64_t)n_tokens * n_expert_used * sizeof(uint32_t) >
            ds4_gpu_tensor_bytes(selected) ||
        slot_tokens > UINT64_MAX / full_in_dim ||
        slot_tokens * full_in_dim * sizeof(float) >
            ds4_gpu_tensor_bytes(x_f32) ||
        slot_tokens > UINT32_MAX)
        return 0;
    ds4_vk_iq4_kslice_args args = {
        .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .x = ds4_vk_addr_of(x_f32->ptr),
        .selected = ds4_vk_addr_of(selected->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .expert_stride_bytes = expert_stride_bytes,
        .row_stride_bytes = row_stride_bytes,
        .in_dim = full_in_dim,
        .out_dim = out_dim,
        .n_slots = n_expert_used,
        .n_tokens = n_tokens,
        .n_total_experts = n_total_experts,
        .k_off_blocks = k_off_blocks,
        .k_cnt_blocks = k_cnt_blocks,
        /* Nonzero push-constant tail (same safety rationale as the Q6
         * kslice pad). */
        .local_pad0 = (uint32_t)full_blocks,
    };
    if (!args.w || !args.x || !args.selected || !args.dst) return 0;
    static bool reported_iq4_kslice;
    if (!reported_iq4_kslice) {
        fprintf(stderr,
                "ds4: Qwen IQ4_NL selected F32 kslice Wave32 path active "
                "(TP-expert K-window island vehicle; no production path uses it)\n");
        reported_iq4_kslice = true;
    }
    /* One workgroup (one Wave32 wave) per output row. */
    const uint32_t x_groups = out_dim;
    const uint32_t gy_dispatch = (uint32_t)slot_tokens;
    /* Same -O3 aliasing hazard as the native wrapper: freeze grid args in
     * a noinline dispatch. */
    return ds4_vk_dispatch_iq4_kslice_selected(args, x_groups, gy_dispatch);
}

/* noinline helper: the compiler cannot alias args fields into grid args */
__attribute__((noinline)) static int ds4_vk_dispatch_iq4_kslice_selected(
        ds4_vk_iq4_kslice_args args, uint32_t gx, uint32_t gy) {
    /* R12: this 32-lane-per-row kernel requests subgroup size 32; the
     * old path went through the Wave64-requesting native getter. */
    VkPipeline pipeline = ds4_vk_pipeline_get_wave32(
        vk_matvec_iq4_nl_f32_selected_kslice_wave32_spv,
        vk_matvec_iq4_nl_f32_selected_kslice_wave32_spv_len, NULL,
        "iq4_f32_kslice_wave32");
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args), gx, gy, 1);
}

/* ---- Q8_0 strided kslice (P01): TP-expert down over rank-pack rows ----
 *
 * Same per-row geometry as the F32 kslice, but consuming the LOCAL Q8_0
 * mid (34 B per 32-value block, [flat][k_cnt] compact) and the packed
 * row stride (192 B).  Weight window is dense and starts at block 0 of
 * the row (packs store the owned half densely); there is no k_off.
 * Arithmetic is bit-identical to vk_matvec_iq4_nl_q8_0_selected. */
typedef struct {
    uint64_t w, x, selected, dst;
    uint64_t expert_stride_bytes;
    uint64_t row_stride_bytes;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t n_slots;
    uint32_t n_tokens;
    uint32_t n_total_experts;
    uint32_t k_cnt_blocks;
    uint32_t local_pad0;
} ds4_vk_iq4_kslice_q8_args; /* 80 B, mirrors the shader PC */

static int ds4_vk_dispatch_iq4_kslice_q8(
        ds4_vk_iq4_kslice_q8_args args, uint32_t gx, uint32_t gy,
        bool rows4);

int ds4_gpu_matmul_iq4_nl_q8_0_selected_kslice_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                expert_stride_bytes,
        uint32_t                n_total_experts,
        uint32_t                n_expert_used,
        uint32_t                in_dim,
        uint32_t                k_cnt_blocks,
        uint32_t                row_stride_bytes,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *x_q8_0,
        uint32_t              n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !model_map || !selected || !x_q8_0 || n_total_experts == 0 ||
        n_expert_used == 0 || n_expert_used > 16u || n_tokens == 0 ||
        in_dim == 0 || (in_dim & 31u) != 0 || out_dim == 0 ||
        k_cnt_blocks == 0 || in_dim / 32u < k_cnt_blocks ||
        row_stride_bytes < k_cnt_blocks * 18u ||
        expert_stride_bytes < (uint64_t)out_dim * row_stride_bytes)
        return 0;
    const uint64_t blocks = in_dim / 32u;
    const uint64_t act_row = (uint64_t)blocks * 34u;
    const uint64_t expert_bytes = (uint64_t)out_dim * row_stride_bytes;
    const uint64_t slot_tokens = (uint64_t)n_tokens * n_expert_used;
    if (expert_stride_bytes < expert_bytes ||
        n_total_experts > UINT64_MAX / expert_stride_bytes ||
        weight_offset > model_size)
        return 0;
    const uint64_t last_offset =
        (uint64_t)(n_total_experts - 1u) * expert_stride_bytes;
    if (last_offset > model_size - weight_offset ||
        expert_bytes > model_size - weight_offset - last_offset ||
        slot_tokens > UINT64_MAX / (uint64_t)out_dim ||
        slot_tokens * out_dim > UINT64_MAX / sizeof(float) ||
        slot_tokens * out_dim * sizeof(float) > ds4_gpu_tensor_bytes(out) ||
        (uint64_t)n_tokens * n_expert_used * sizeof(uint32_t) >
            ds4_gpu_tensor_bytes(selected) ||
        slot_tokens > UINT64_MAX / act_row ||
        slot_tokens * act_row > ds4_gpu_tensor_bytes(x_q8_0) ||
        slot_tokens > UINT32_MAX)
        return 0;
    ds4_vk_iq4_kslice_q8_args args = {
        .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .x = ds4_vk_addr_of(x_q8_0->ptr),
        .selected = ds4_vk_addr_of(selected->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .expert_stride_bytes = expert_stride_bytes,
        .row_stride_bytes = row_stride_bytes,
        .in_dim = in_dim,
        .out_dim = out_dim,
        .n_slots = n_expert_used,
        .n_tokens = n_tokens,
        .n_total_experts = n_total_experts,
        .k_cnt_blocks = k_cnt_blocks,
        .local_pad0 = 0u,
    };
    if (!args.w || !args.x || !args.selected || !args.dst) return 0;
    const bool rows4 = qwen_vk_iq4_kslice_rows4_enabled();
    static bool reported_iq4_kslice_q8;
    if (!reported_iq4_kslice_q8) {
        fprintf(stderr,
                "ds4: Qwen IQ4_NL selected Q8_0 kslice %s path active "
                "(TP-expert pack down; 192-B row stride, local mid)\n",
                rows4 ? "rows4" : "Wave32");
        reported_iq4_kslice_q8 = true;
    }
    /* rows4 packs four output rows per workgroup (one 8-lane cluster each). */
    const uint32_t x_groups = rows4 ? (out_dim + 3u) / 4u : out_dim;
    const uint32_t gy_dispatch = (uint32_t)slot_tokens;
    return ds4_vk_dispatch_iq4_kslice_q8(args, x_groups, gy_dispatch, rows4);
}

__attribute__((noinline)) static int ds4_vk_dispatch_iq4_kslice_q8(
        ds4_vk_iq4_kslice_q8_args args, uint32_t gx, uint32_t gy,
        bool rows4) {
    VkPipeline pipeline = rows4
        ? ds4_vk_pipeline_get_wave32(
              vk_matvec_iq4_nl_q8_0_selected_kslice_rows4_packed_spv,
              vk_matvec_iq4_nl_q8_0_selected_kslice_rows4_packed_spv_len,
              NULL, "iq4_q8_kslice_rows4")
        : ds4_vk_pipeline_get_wave32(
              vk_matvec_iq4_nl_q8_0_selected_kslice_wave32_spv,
              vk_matvec_iq4_nl_q8_0_selected_kslice_wave32_spv_len, NULL,
              "iq4_q8_kslice_wave32");
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args), gx, gy, 1);
}

int ds4_gpu_matmul_iq4_nl_q8_0_selected_bases_tensor(
        ds4_gpu_tensor *out,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint64_t expert_stride,
        uint32_t n_total_experts,
        uint32_t n_expert_used,
        uint32_t in_dim,
        uint32_t out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *expert_bases,
        const ds4_gpu_tensor *x,
        uint32_t n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !model_map || !selected || !x || n_total_experts == 0 ||
        n_expert_used == 0 || n_expert_used > 16u || n_tokens == 0 ||
        in_dim == 0 || out_dim == 0 || (in_dim & 31u) != 0 ||
        expert_stride == 0 || (expert_stride % 18u) != 0) return 0;
    const uint64_t blocks = in_dim / 32u;
    if (blocks > UINT64_MAX / 18u ||
        (uint64_t)out_dim > UINT64_MAX / (blocks * 18u)) return 0;
    const uint64_t row_bytes = blocks * 18u;
    const uint64_t expert_bytes = (uint64_t)out_dim * row_bytes;
    const uint64_t slot_tokens = (uint64_t)n_tokens * n_expert_used;
    if (expert_stride < expert_bytes ||
        n_total_experts > UINT64_MAX / expert_stride ||
        weight_offset > model_size)
        return 0;
    const uint64_t last_offset =
        (uint64_t)(n_total_experts - 1u) * expert_stride;
    if (last_offset > model_size - weight_offset ||
        expert_bytes > model_size - weight_offset - last_offset ||
        slot_tokens > UINT64_MAX / (uint64_t)out_dim ||
        slot_tokens * out_dim > UINT64_MAX / sizeof(float) ||
        slot_tokens * out_dim * sizeof(float) > ds4_gpu_tensor_bytes(out) ||
        (uint64_t)n_tokens * n_expert_used * sizeof(uint32_t) >
            ds4_gpu_tensor_bytes(selected) ||
        (uint64_t)n_tokens * n_expert_used * blocks > UINT64_MAX / 34u ||
        (uint64_t)n_tokens * n_expert_used * blocks * 34u >
            ds4_gpu_tensor_bytes(x) || slot_tokens > UINT32_MAX ||
        (expert_bases &&
         ds4_gpu_tensor_bytes(expert_bases) <
             (uint64_t)n_total_experts * sizeof(uint64_t))) return 0;

    ds4_vk_iq4_nl_q8_0_selected_args args = {
        .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .x = ds4_vk_addr_of(x->ptr),
        .selected = ds4_vk_addr_of(selected->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .expert_stride_blocks = expert_stride / 18u,
        .in_dim = in_dim,
        .out_dim = out_dim,
        .n_slots = n_expert_used,
        .n_tokens = n_tokens,
        .n_total_experts = n_total_experts,
        .expert_bases = expert_bases ? ds4_vk_addr_of(expert_bases->ptr) : 0,
        .use_expert_bases = expert_bases != NULL,
        .pad = 0,
    };
    if (!args.w || !args.x || !args.selected || !args.dst ||
        (args.use_expert_bases && !args.expert_bases)) return 0;
    bool rows4 = qwen_vk_dot_rows4_enabled("DS4_QWEN_VULKAN_IQ4_ROWS4");
    int pipe2 = 0;
    int pipe2_requested = 0;
    const bool ksplit_requested = rows4 && qwen_vk_iq4_ksplit_enabled();
    static bool warned_iq4_variant_ambiguous;
    static bool warned_iq4_v2_ambiguous;
    if (ksplit_requested) {
        pipe2 = 6;
        pipe2_requested++;
    }
    if (rows4 && qwen_vk_iq4_ctrl_enabled())
        pipe2_requested++;
    if (rows4 && qwen_vk_iq4_pipe2_simple_enabled()) {
        pipe2 = 1;
        pipe2_requested++;
    }
    if (rows4 && qwen_vk_iq4_pipe2_pingpong_enabled()) {
        if (pipe2 == 0) pipe2 = 2;
        pipe2_requested++;
    }
    if (rows4 && qwen_vk_iq4_pipe2_b_enabled()) {
        if (pipe2 == 0) pipe2 = 3;
        pipe2_requested++;
    }
    if (rows4 && qwen_vk_iq4_pipe3_prefetch2_enabled()) {
        if (pipe2 == 0) pipe2 = 4;
        pipe2_requested++;
    }
    /* PACKED is the default fallback.  Do not count its implicit default as
     * a second request when the explicit architecture probe is selected. */
    if (rows4 && !ksplit_requested && qwen_vk_iq4_packed_lds_enabled()) {
        if (pipe2 == 0) pipe2 = 5;
        pipe2_requested++;
    }
    int v2 = rows4 ? qwen_vk_matvec_v2_pick("IQ4") : 0;
    if (pipe2_requested > 1) {
        if (!warned_iq4_variant_ambiguous) {
            fprintf(stderr,
                    "ds4: Qwen IQ4 variants cannot be combined "
                    "(CTRL/SIMPLE/PINGPONG/B/PREFETCH2/PACKED_LDS/KSPLIT) — "
                    "using PACKED default\n");
            warned_iq4_variant_ambiguous = true;
        }
        pipe2 = rows4 ? 5 : 0;
    }
    if (pipe2_requested != 0 && v2 != 0) {
        if (!warned_iq4_v2_ambiguous) {
            fprintf(stderr,
                    "ds4: Qwen IQ4 experiment cannot be combined with the "
                    "older IQ4 v2 probe — using PACKED default\n");
            warned_iq4_v2_ambiguous = true;
        }
        pipe2 = rows4 ? 5 : 0;
        v2 = 0;
    }
    if (rows4 && pipe2_requested == 0 && v2 == 0)
        pipe2 = 5;
    VkPipeline pipeline = pipe2 == 5
        ? ds4_vk_pipeline_get(
              vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv,
              vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv_len, NULL)
        : pipe2 == 6
        ? ds4_vk_pipeline_get(
              vk_matvec_iq4_nl_q8_0_selected_ksplit_rows4_spv,
              vk_matvec_iq4_nl_q8_0_selected_ksplit_rows4_spv_len, NULL)
        : pipe2 == 4
        ? ds4_vk_pipeline_get(
              vk_matvec_iq4_nl_q8_0_selected_rows4_pipe3_spv,
              vk_matvec_iq4_nl_q8_0_selected_rows4_pipe3_spv_len, NULL)
        : pipe2 == 3
        ? ds4_vk_pipeline_get(
              vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_b_spv,
              vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_b_spv_len, NULL)
        : pipe2 == 2
        ? ds4_vk_pipeline_get(
              vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_pingpong_spv,
              vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_pingpong_spv_len, NULL)
        : pipe2 == 1
        ? ds4_vk_pipeline_get(
              vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_spv,
              vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_spv_len, NULL)
        : v2 == 1
        ? ds4_vk_pipeline_get(
              vk_matvec_iq4_nl_q8_0_selected_rows4_reg_spv,
              vk_matvec_iq4_nl_q8_0_selected_rows4_reg_spv_len, NULL)
        : v2 == 2
        ? ds4_vk_pipeline_get(
              vk_matvec_iq4_nl_q8_0_selected_rows4_hyb_spv,
              vk_matvec_iq4_nl_q8_0_selected_rows4_hyb_spv_len, NULL)
        : rows4
        ? ds4_vk_pipeline_get(
              vk_matvec_iq4_nl_q8_0_selected_rows4_spv,
              vk_matvec_iq4_nl_q8_0_selected_rows4_spv_len, NULL)
        : ds4_vk_pipeline_get(
              vk_matvec_iq4_nl_q8_0_selected_spv,
              vk_matvec_iq4_nl_q8_0_selected_spv_len, NULL);
    if (!pipeline && (pipe2 != 0 || v2 != 0 || rows4)) {
        pipe2 = 0;
        v2 = 0;
        rows4 = false;
        pipeline = ds4_vk_pipeline_get(
            vk_matvec_iq4_nl_q8_0_selected_spv,
            vk_matvec_iq4_nl_q8_0_selected_spv_len, NULL);
    }
    if (!pipeline) return 0;
    static bool reported_iq4_rows4;
    static bool reported_iq4_pipe2[6];
    static bool reported_iq4_v2[2];
    if (pipe2 == 1 && !reported_iq4_pipe2[0]) {
        fprintf(stderr,
                "ds4: Qwen IQ4_NL selected rows4 PIPE2-A SIMPLE path "
                "active (experimental — PACKED is the default)\n");
        reported_iq4_pipe2[0] = true;
    } else if (pipe2 == 2 && !reported_iq4_pipe2[1]) {
        fprintf(stderr,
                "ds4: Qwen IQ4_NL selected rows4 PIPE2 PINGPONG path "
                "active (experimental — PACKED is the default)\n");
        reported_iq4_pipe2[1] = true;
    } else if (pipe2 == 3 && !reported_iq4_pipe2[2]) {
        fprintf(stderr,
                "ds4: Qwen IQ4_NL selected rows4 PIPE2-B WIDE path "
                "active (experimental — PACKED is the default)\n");
        reported_iq4_pipe2[2] = true;
    } else if (pipe2 == 4 && !reported_iq4_pipe2[3]) {
        fprintf(stderr,
                "ds4: Qwen IQ4_NL selected rows4 PIPE3 PREFETCH2 path "
                "active (experimental — PACKED is the default)\n");
        reported_iq4_pipe2[3] = true;
    } else if (pipe2 == 6 && !reported_iq4_pipe2[5]) {
        fprintf(stderr,
                "ds4: Qwen IQ4_NL selected Wave32 K-split rows4 path "
                "active (experimental — PACKED remains the default)\n");
        reported_iq4_pipe2[5] = true;
    } else if (pipe2 == 5 && !reported_iq4_pipe2[4]) {
        fprintf(stderr,
                "ds4: Qwen IQ4_NL selected rows4 PACKED IQ4 LDS path "
                "active (production default)\n");
        reported_iq4_pipe2[4] = true;
    } else if (v2 != 0 && !reported_iq4_v2[v2 - 1]) {
        fprintf(stderr,
                "ds4: Qwen IQ4_NL selected rows4 v2 %s path active "
                "(experimental — PACKED is the default)\n",
                v2 == 1 ? "REGISTER-ONLY" : "HYBRID");
        reported_iq4_v2[v2 - 1] = true;
    } else if (rows4 && pipe2 == 0 && v2 == 0 && !reported_iq4_rows4) {
        fprintf(stderr,
                "ds4: Qwen IQ4_NL selected rows4 CTRL staging path active "
                "(experimental — PACKED is the default)\n");
        reported_iq4_rows4 = true;
    }
    const uint32_t x_groups = rows4 ? (out_dim + 3u) / 4u : out_dim;
    ds4_vk_qwen_path_set(rows4 ? 2 : 12);
    int r = ds4_vk_dispatch(pipeline, &args, sizeof(args), x_groups,
                           (uint32_t)slot_tokens, 1);
    ds4_vk_qwen_path_set(0);
    return r;
}

int ds4_gpu_matmul_iq4_nl_q8_0_selected_tensor(
        ds4_gpu_tensor *out,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint64_t expert_stride,
        uint32_t n_total_experts,
        uint32_t n_expert_used,
        uint32_t in_dim,
        uint32_t out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *x,
        uint32_t n_tokens) {
    return ds4_gpu_matmul_iq4_nl_q8_0_selected_bases_tensor(
        out, model_map, model_size, weight_offset, expert_stride,
        n_total_experts, n_expert_used, in_dim, out_dim, selected, NULL, x,
        n_tokens);
}

typedef struct {
    uint64_t gate, up, x, selected, dst;
    uint64_t gate_stride_blocks, up_stride_blocks;
    uint32_t in_dim, out_dim, n_slots, n_tokens, n_total_experts;
    uint64_t gate_bases, up_bases;
    uint32_t use_expert_bases, pad;
} ds4_vk_qwen_moe_fused_gate_up_args; /* 104 B */

int ds4_gpu_qwen_moe_fused_gate_up_tensor(
        ds4_gpu_tensor *mid, const void *model_map, uint64_t model_size,
        uint64_t gate_offset, uint64_t gate_expert_stride,
        uint64_t up_offset, uint64_t up_expert_stride, uint32_t gate_type,
        uint32_t n_total_experts, uint32_t n_expert_used, uint32_t in_dim,
        uint32_t expert_mid_dim, const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *gate_bases, const ds4_gpu_tensor *up_bases,
        const ds4_gpu_tensor *input_q8_k, uint32_t n_tokens,
        ds4_vk_path_result *cause_out) {
    if (cause_out) *cause_out = DS4_VK_PATH_SELECTED;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ds4_gpu_commands_active() || !mid || !model_map || !selected ||
        !input_q8_k || (gate_bases == NULL) != (up_bases == NULL)) {
        if (cause_out) *cause_out = DS4_VK_PATH_BAD_SHAPE;
        return 0;
    }
    if (gate_type != 17u && gate_type != 18u) {
        if (cause_out) *cause_out = DS4_VK_PATH_UNSUPPORTED_TYPE;
        return 0;
    }
    if (g_vk.pipeline_subgroup_size != DS4_VK_WAVE32) {
        if (cause_out) *cause_out = DS4_VK_PATH_NO_CAPABILITY;
        return 0;
    }
    if (n_total_experts == 0u || n_total_experts > 512u ||
        n_expert_used == 0u || n_expert_used > 16u ||
        n_expert_used > n_total_experts || n_tokens == 0u ||
        in_dim == 0u || (in_dim & 255u) != 0u || expert_mid_dim == 0u ||
        (expert_mid_dim & 3u) != 0u) {
        if (cause_out) *cause_out = DS4_VK_PATH_BAD_SHAPE;
        return 0;
    }

    const uint64_t block_bytes = gate_type == 18u ? 98u : 74u;
    const uint64_t blocks_per_row = in_dim / 256u;
    if (blocks_per_row > UINT64_MAX / block_bytes ||
        blocks_per_row * block_bytes > UINT32_MAX) {
        if (cause_out) *cause_out = DS4_VK_PATH_BAD_SHAPE;
        return 0;
    }
    const uint64_t row_bytes = blocks_per_row * block_bytes;
    if (expert_mid_dim > UINT64_MAX / row_bytes) {
        if (cause_out) *cause_out = DS4_VK_PATH_BAD_SHAPE;
        return 0;
    }
    const uint64_t expert_bytes = (uint64_t)expert_mid_dim * row_bytes;
    if (gate_expert_stride < expert_bytes || up_expert_stride < expert_bytes ||
        gate_expert_stride % block_bytes != 0u ||
        up_expert_stride % block_bytes != 0u || gate_offset > model_size ||
        up_offset > model_size ||
        (uint64_t)(n_total_experts - 1u) > UINT64_MAX / gate_expert_stride ||
        (uint64_t)(n_total_experts - 1u) > UINT64_MAX / up_expert_stride) {
        if (cause_out) *cause_out = DS4_VK_PATH_BAD_SPAN;
        return 0;
    }
    const uint64_t gate_last =
        (uint64_t)(n_total_experts - 1u) * gate_expert_stride;
    const uint64_t up_last =
        (uint64_t)(n_total_experts - 1u) * up_expert_stride;
    if (gate_last > model_size - gate_offset ||
        expert_bytes > model_size - gate_offset - gate_last ||
        up_last > model_size - up_offset ||
        expert_bytes > model_size - up_offset - up_last) {
        if (cause_out) *cause_out = DS4_VK_PATH_BAD_SPAN;
        return 0;
    }

    const uint64_t slot_tokens = (uint64_t)n_tokens * n_expert_used;
    const uint64_t input_blocks = (uint64_t)n_tokens * blocks_per_row;
    if (slot_tokens > UINT32_MAX || input_blocks > UINT64_MAX / 292u ||
        input_blocks * 292u > ds4_gpu_tensor_bytes(input_q8_k) ||
        slot_tokens > UINT64_MAX / expert_mid_dim ||
        slot_tokens * expert_mid_dim > UINT64_MAX / sizeof(float) ||
        slot_tokens * expert_mid_dim * sizeof(float) >
            ds4_gpu_tensor_bytes(mid) ||
        (gate_bases &&
         ds4_gpu_tensor_bytes(gate_bases) <
             (uint64_t)n_total_experts * sizeof(uint64_t)) ||
        (up_bases && ds4_gpu_tensor_bytes(up_bases) <
             (uint64_t)n_total_experts * sizeof(uint64_t))) {
        if (cause_out) *cause_out = DS4_VK_PATH_BAD_SHAPE;
        return 0;
    }

    ds4_vk_qwen_moe_fused_gate_up_args args = {
        .gate = ds4_vk_addr_of((const char *)model_map + gate_offset),
        .up = ds4_vk_addr_of((const char *)model_map + up_offset),
        .x = ds4_vk_addr_of(input_q8_k->ptr),
        .selected = ds4_vk_addr_of(selected->ptr),
        .dst = ds4_vk_addr_of(mid->ptr),
        .gate_stride_blocks = gate_expert_stride / block_bytes,
        .up_stride_blocks = up_expert_stride / block_bytes,
        .in_dim = in_dim, .out_dim = expert_mid_dim,
        .n_slots = n_expert_used, .n_tokens = n_tokens,
        .n_total_experts = n_total_experts,
        .gate_bases = gate_bases ? ds4_vk_addr_of(gate_bases->ptr) : 0u,
        .up_bases = up_bases ? ds4_vk_addr_of(up_bases->ptr) : 0u,
        .use_expert_bases = gate_bases != NULL, .pad = 0u,
    };
    if (!args.gate || !args.up || !args.x || !args.selected || !args.dst ||
        (args.use_expert_bases && (!args.gate_bases || !args.up_bases))) {
        if (cause_out) *cause_out = DS4_VK_PATH_BAD_SHAPE;
        return 0;
    }
    VkPipeline pipeline = gate_type == 18u
        ? ds4_vk_pipeline_get(vk_qwen_moe_fused_gate_up_iq3_xxs_spv,
                              vk_qwen_moe_fused_gate_up_iq3_xxs_spv_len, NULL)
        : ds4_vk_pipeline_get(vk_qwen_moe_fused_gate_up_iq2_xs_spv,
                              vk_qwen_moe_fused_gate_up_iq2_xs_spv_len, NULL);
    if (!pipeline) {
        if (cause_out) *cause_out = DS4_VK_PATH_PIPELINE_MISSING;
        return 0;
    }
    static bool reported_fused_gate_up;
    if (!reported_fused_gate_up) {
        fprintf(stderr,
                "ds4: Qwen MoE fused gate+up+SwiGLU Wave32 tile active\n");
        reported_fused_gate_up = true;
    }
    ds4_vk_qwen_path_set(1);
    int r = ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (expert_mid_dim + 3u) / 4u,
                           (uint32_t)slot_tokens, 1u);
    ds4_vk_qwen_path_set(0);
    if (!r && cause_out) *cause_out = DS4_VK_PATH_DISPATCH_FAILED;
    return r;
}

typedef struct {
    uint64_t w, x, selected, weights, dst;
    uint64_t expert_stride_blocks;
    uint32_t down_row_bytes, in_dim, out_dim, n_slots, n_tokens,
             n_total_experts;
    uint64_t down_bases;
    uint32_t use_expert_bases, pad;
} ds4_vk_qwen_moe_down_reduce_args; /* 96 B */

int ds4_gpu_qwen_moe_down_reduce_tensor(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t down_offset, uint64_t down_expert_stride,
        uint32_t n_total_experts, uint32_t n_expert_used,
        uint32_t expert_mid_dim, uint32_t out_dim,
        const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *down_bases, const ds4_gpu_tensor *mid_q8,
        uint32_t n_tokens, ds4_vk_path_result *cause_out) {
    if (cause_out) *cause_out = DS4_VK_PATH_SELECTED;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ds4_gpu_commands_active() || !out || !model_map || !selected ||
        !weights || !mid_q8) {
        if (cause_out) *cause_out = DS4_VK_PATH_BAD_SHAPE;
        return 0;
    }
    if (g_vk.pipeline_subgroup_size != DS4_VK_WAVE32) {
        if (cause_out) *cause_out = DS4_VK_PATH_NO_CAPABILITY;
        return 0;
    }
    if (n_total_experts == 0u || n_total_experts > 512u ||
        n_expert_used == 0u || n_expert_used > 16u ||
        n_expert_used > n_total_experts || n_tokens == 0u ||
        expert_mid_dim == 0u || (expert_mid_dim & 31u) != 0u ||
        out_dim == 0u || (out_dim & 3u) != 0u) {
        if (cause_out) *cause_out = DS4_VK_PATH_BAD_SHAPE;
        return 0;
    }

    const uint64_t blocks_per_row = expert_mid_dim / 32u;
    if (blocks_per_row > UINT64_MAX / 18u ||
        blocks_per_row * 18u > UINT32_MAX ||
        out_dim > UINT64_MAX / (blocks_per_row * 18u)) {
        if (cause_out) *cause_out = DS4_VK_PATH_BAD_SHAPE;
        return 0;
    }
    const uint64_t row_bytes = blocks_per_row * 18u;
    const uint64_t expert_bytes = (uint64_t)out_dim * row_bytes;
    if (down_expert_stride < expert_bytes ||
        down_expert_stride % 18u != 0u || down_offset > model_size ||
        (uint64_t)(n_total_experts - 1u) > UINT64_MAX / down_expert_stride) {
        if (cause_out) *cause_out = DS4_VK_PATH_BAD_SPAN;
        return 0;
    }
    const uint64_t last =
        (uint64_t)(n_total_experts - 1u) * down_expert_stride;
    if (last > model_size - down_offset ||
        expert_bytes > model_size - down_offset - last) {
        if (cause_out) *cause_out = DS4_VK_PATH_BAD_SPAN;
        return 0;
    }

    const uint64_t slot_tokens = (uint64_t)n_tokens * n_expert_used;
    const uint64_t q8_blocks = slot_tokens * blocks_per_row;
    if (slot_tokens > UINT64_MAX / sizeof(uint32_t) ||
        slot_tokens * sizeof(uint32_t) > ds4_gpu_tensor_bytes(selected) ||
        slot_tokens > UINT64_MAX / sizeof(float) ||
        slot_tokens * sizeof(float) > ds4_gpu_tensor_bytes(weights) ||
        q8_blocks > UINT64_MAX / 34u ||
        q8_blocks * 34u > ds4_gpu_tensor_bytes(mid_q8) ||
        (uint64_t)n_tokens * out_dim > UINT64_MAX / sizeof(float) ||
        (uint64_t)n_tokens * out_dim * sizeof(float) >
            ds4_gpu_tensor_bytes(out) ||
        (down_bases && ds4_gpu_tensor_bytes(down_bases) <
            (uint64_t)n_total_experts * sizeof(uint64_t))) {
        if (cause_out) *cause_out = DS4_VK_PATH_BAD_SHAPE;
        return 0;
    }

    ds4_vk_qwen_moe_down_reduce_args args = {
        .w = ds4_vk_addr_of((const char *)model_map + down_offset),
        .x = ds4_vk_addr_of(mid_q8->ptr),
        .selected = ds4_vk_addr_of(selected->ptr),
        .weights = ds4_vk_addr_of(weights->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .expert_stride_blocks = down_expert_stride / 18u,
        .down_row_bytes = (uint32_t)row_bytes,
        .in_dim = expert_mid_dim, .out_dim = out_dim,
        .n_slots = n_expert_used, .n_tokens = n_tokens,
        .n_total_experts = n_total_experts,
        .down_bases = down_bases ? ds4_vk_addr_of(down_bases->ptr) : 0u,
        .use_expert_bases = down_bases != NULL, .pad = 0u,
    };
    if (!args.w || !args.x || !args.selected || !args.weights || !args.dst ||
        (args.use_expert_bases && !args.down_bases)) {
        if (cause_out) *cause_out = DS4_VK_PATH_BAD_SHAPE;
        return 0;
    }
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_qwen_moe_down_reduce_iq4_nl_spv,
        vk_qwen_moe_down_reduce_iq4_nl_spv_len, NULL);
    if (!pipeline) {
        if (cause_out) *cause_out = DS4_VK_PATH_PIPELINE_MISSING;
        return 0;
    }
    static bool reported_down_reduce;
    if (!reported_down_reduce) {
        fprintf(stderr,
                "ds4: Qwen MoE IQ4_NL weighted down-reduce Wave32 tile active\n");
        reported_down_reduce = true;
    }
    ds4_vk_qwen_path_set(3);
    int r = ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (out_dim + 3u) / 4u, n_tokens, 1u);
    ds4_vk_qwen_path_set(0);
    if (!r && cause_out) *cause_out = DS4_VK_PATH_DISPATCH_FAILED;
    return r;
}

static int ds4_vk_qwen_moe_rowlists_requested(void) {
    /* F2 v2 (block-major grouped consumer, plan §142.24) is the DEFAULT after
     * the ENSO N=75 A/B: batch_moe 1686 vs 2119 ms (-20%), prefill 17.55 vs
     * 15.99 t/s, decode MoE 30.9 vs 31.9 ms, parity 15480/0, streams
     * bit-identical (same post-submit signature).  Escape for A/B: set
     * DS4_QWEN_EXPERIMENTAL_MOE_ROWLISTS=0 or DS4_QWEN_VULKAN_MOE_ROWLISTS=0
     * to revert to the selected_rows4 route.  (Audit 2026-09-02 historical:
     * the legacy pair consumers regressed 97->312 ms; they remain only as
     * IQ3/oversize fallbacks.) */
    const char *v = getenv("DS4_QWEN_EXPERIMENTAL_MOE_ROWLISTS");
    if (!v) v = getenv("DS4_QWEN_VULKAN_MOE_ROWLISTS");
    if (v && (!strcmp(v, "0") || !strcasecmp(v, "false") ||
              !strcasecmp(v, "off")))
        return 0;
    return 1;
}

/* IQ3_XXS selected-rows4 is the validated production gate/up path.  Keep the
 * historical experimental name as a compatibility alias, but make the new
 * short name the documented escape hatch for the diagnostic pair-rowlist
 * implementation.  This gate is deliberately narrow: it is consulted only
 * for the IQ3_XXS contract below and does not alter IQ2/IQ4 dispatches. */
static bool ds4_vk_qwen_moe_iq3_rows4_enabled(void) {
    const char *v = getenv("DS4_QWEN_MOE_IQ3_ROWS4");
    if (!v) v = getenv("DS4_QWEN_EXPERIMENTAL_MOE_IQ3_ROWS4");
    if (!v) return true;
    return strcmp(v, "0") != 0 && strcasecmp(v, "false") != 0 &&
           strcasecmp(v, "off") != 0;
}

/* Decode-once/reuse-many IQ2_XS is the validated prefill default for the
 * exact K=2560,N=640 contract.  The old grouped kernel remains available as
 * a rollback/debug path, and the high-bit rowlist marker lets the two shaders
 * split small and large experts without changing their 80/88-byte contracts.
 * Decode reuse is still disabled for decode/M=1 and unsupported shapes.
 *
 * AUDIT-2026-09-13: the default threshold is 4, not 16.  The 2026-09-08
 * island measured max_abs=0 for the reuse kernel at every M_e and >=1.31x
 * from M_e=2, 1.68x at M_e=4 and 1.97x at M_e=8, while M_e=1 is a slight
 * loss.  The fresh chunk128 histogram puts only 34.9% of routed rows in
 * m_e>=16 (49.5% in m_e 4-15), so threshold 16 left most of the IQ2 stage on
 * the slower grouped path.  Same-session interleaved A/B at ctx2048:
 * gate/up 773.5 -> 557.9 ms (th16 -> th4), total GPU 2564 -> 2258 ms,
 * authority 49.65 -> 53.72 t/s.  Greedy 32-token stream unchanged. */
static uint32_t ds4_vk_qwen_moe_iq2_decode_reuse_threshold(void) {
    const char *v = getenv("DS4_QWEN_MOE_IQ2_DECODE_REUSE");
    if (v && (!strcmp(v, "0") || !strcasecmp(v, "false") ||
        !strcasecmp(v, "off"))) return 0u;
    const char *t = getenv("DS4_QWEN_MOE_IQ2_DECODE_REUSE_THRESHOLD");
    if (!t || !*t) return 4u;
    char *end = NULL;
    const unsigned long n = strtoul(t, &end, 10);
    if (end == t || *end != '\0' || n < 4ul || n > 64ul) return 4u;
    return (uint32_t)n;
}

/* IQ4_NL transient decode -> INT8-WMMA is the validated prefill default for
 * the exact K=640,N=2560 down contract.  The old grouped dot4 producer stays
 * available as a rollback/debug path via an explicit zero value.  Valid
 * values select the large-expert branch and leave grouped dot4 for the
 * complementary small experts. */
static uint32_t ds4_vk_qwen_moe_iq4_transient_wmma_threshold(void) {
    const char *v = getenv("DS4_QWEN_MOE_IQ4_TRANSIENT_WMMA");
    if (!v) v = getenv("DS4_QWEN_EXPERIMENTAL_MOE_IQ4_TRANSIENT_WMMA");
    if (v && (!*v || !strcmp(v, "0") || !strcasecmp(v, "false") ||
        !strcasecmp(v, "off"))) return 0u;
    const char *t = getenv("DS4_QWEN_MOE_IQ4_TRANSIENT_WMMA_THRESHOLD");
    /* AUDIT-2026-09-13 round 3: default threshold 8, not 16.  The chunk128
     * histogram puts 26.4% of routed rows in m_e 8-15, which threshold 16
     * left on the grouped rows16 path.  Exact-shape island: transient INT8
     * WMMA is 1.09x at m_e=8, 2.07x at 16, 3.0x at 32 (max_abs=0 at every
     * m_e).  Real-graph interleaved A/B at ctx2048: batch_moe_down
     * 674.4 -> 617.6 ms, total GPU 2226 -> 2171 ms, authority 54.7 ->
     * 55.9-56.0 t/s (+2.3%).  In-graph down_slots compare at threshold 8:
     * bytes=13107200 neq=0 max_abs=0 rms=0; greedy stream unchanged. */
    if (!t || !*t) return 8u;
    char *end = NULL;
    const unsigned long n = strtoul(t, &end, 10);
    if (end == t || *end != '\0' || n < 8ul || n > 64ul) return 8u;
    return (uint32_t)n;
}

/* Qwen4Exp phase 1: expert-major gate/up. The list scratch is global to the
 * Vulkan backend, as is the older DS4F ROWLIST scratch. Calls are serialized
 * in the active command stream, so the same buffers can be reused for every
 * layer without a readback or a per-layer allocation. */
static bool qwen_moe_iq2_r16_requested(void) {
    const char *env = getenv("DS4_QWEN_MOE_IQ2_R16");
    return env && env[0] && strcmp(env, "0") != 0 &&
           strcasecmp(env, "false") != 0 &&
           strcasecmp(env, "off") != 0;
}

static int ds4_vk_qwen_moe_gate_up_rowlist(
        ds4_gpu_tensor *gate, ds4_gpu_tensor *up,
        uint32_t gate_type, uint32_t n_total_experts,
        uint32_t n_expert_used, uint32_t in_dim, uint32_t expert_mid_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *gate_bases, const ds4_gpu_tensor *up_bases,
        const ds4_gpu_tensor *input_q8_k, uint32_t n_tokens) {
    const bool use_iq3_rows4 =
        gate_type == 18u && ds4_vk_qwen_moe_iq3_rows4_enabled();
    if (!ds4_vk_qwen_moe_rowlists_requested() || !gate || !up ||
        !selected || !gate_bases || !up_bases || !input_q8_k ||
        (gate_type != 17u && gate_type != 18u) || n_total_experts == 0u ||
        n_total_experts > 512u || n_expert_used == 0u ||
        n_expert_used > 16u || n_expert_used > n_total_experts ||
        n_tokens == 0u || (in_dim & 255u) != 0u ||
        (expert_mid_dim & 31u) != 0u ||
        ds4_gpu_tensor_bytes(gate_bases) <
            (uint64_t)n_total_experts * sizeof(uint64_t) ||
        ds4_gpu_tensor_bytes(up_bases) <
            (uint64_t)n_total_experts * sizeof(uint64_t)) return 0;

    const uint64_t n_pairs = (uint64_t)n_tokens * n_expert_used;
    if (n_pairs == 0u || n_pairs > UINT32_MAX ||
        n_pairs > UINT64_MAX / 16u) return 0;
    const uint64_t need_entries = n_pairs * 16u;
    if (!g_qwen_moe_rl_counts || !g_qwen_moe_rl_offsets ||
        g_qwen_moe_rl_expert_cap < n_total_experts) {
        if (g_qwen_moe_rl_counts) ds4_vk_retire_tensor(g_qwen_moe_rl_counts);
        if (g_qwen_moe_rl_offsets) ds4_vk_retire_tensor(g_qwen_moe_rl_offsets);
        g_qwen_moe_rl_counts = ds4_gpu_tensor_alloc(
            ((uint64_t)n_total_experts + 1u) * sizeof(uint32_t));
        g_qwen_moe_rl_offsets = ds4_gpu_tensor_alloc(
            ((uint64_t)n_total_experts + 1u) * sizeof(uint32_t));
        g_qwen_moe_rl_expert_cap =
            g_qwen_moe_rl_counts && g_qwen_moe_rl_offsets ? n_total_experts : 0u;
        if (!g_qwen_moe_rl_expert_cap) return 0;
    }
    if (!g_qwen_moe_rl_entries || g_qwen_moe_rl_entries_bytes < need_entries) {
        if (g_qwen_moe_rl_entries) ds4_vk_retire_tensor(g_qwen_moe_rl_entries);
        g_qwen_moe_rl_entries = ds4_gpu_tensor_alloc(need_entries);
        g_qwen_moe_rl_entries_bytes = g_qwen_moe_rl_entries ? need_entries : 0u;
        if (!g_qwen_moe_rl_entries) return 0;
    }
    const uint64_t need_entry_of = n_pairs * sizeof(uint32_t);
    if (!g_qwen_moe_rl_entry_of ||
        g_qwen_moe_rl_entry_of_bytes < need_entry_of) {
        if (g_qwen_moe_rl_entry_of)
            ds4_vk_retire_tensor(g_qwen_moe_rl_entry_of);
        g_qwen_moe_rl_entry_of = ds4_gpu_tensor_alloc(need_entry_of);
        g_qwen_moe_rl_entry_of_bytes =
            g_qwen_moe_rl_entry_of ? need_entry_of : 0u;
        if (!g_qwen_moe_rl_entry_of) return 0;
    }

    typedef struct {
        uint64_t selected, counts, offsets, entries, entry_of;
        uint32_t n_tokens, n_slots, n_owned, mode;
    } qwen_moe_rl_gather_args_t; /* 56 B */
    qwen_moe_rl_gather_args_t ga = {
        .selected = ds4_vk_addr_of(selected->ptr),
        .counts = ds4_vk_addr_of(g_qwen_moe_rl_counts->ptr),
        .offsets = ds4_vk_addr_of(g_qwen_moe_rl_offsets->ptr),
        .entries = ds4_vk_addr_of(g_qwen_moe_rl_entries->ptr),
        .entry_of = ds4_vk_addr_of(g_qwen_moe_rl_entry_of->ptr),
        .n_tokens = n_tokens, .n_slots = n_expert_used,
        .n_owned = n_total_experts, .mode = 0u };
    if (!ga.selected || !ga.counts || !ga.offsets || !ga.entries ||
        !ga.entry_of) return 0;
    VkPipeline gp = ds4_vk_pipeline_get(vk_qwen_moe_gather_rowlist_spv,
                                         vk_qwen_moe_gather_rowlist_spv_len,
                                         NULL);
    if (!gp) return 0;
    ds4_vk_qwen_gpu_stage_mark("batch_moe_rowlist", 1);
    if (!ds4_vk_dispatch(gp, &ga, sizeof(ga), 1, 1, 1)) {
        ds4_vk_qwen_gpu_stage_mark("batch_moe_rowlist", 0);
        return 0;
    }
    ga.mode = 1u;
    if (!ds4_vk_dispatch(gp, &ga, sizeof(ga), 1, 1, 1)) {
        ds4_vk_qwen_gpu_stage_mark("batch_moe_rowlist", 0);
        return 0;
    }
    ds4_vk_qwen_gpu_stage_mark("batch_moe_rowlist", 0);

    /* Keep the expert-major scratch valid for the IQ4 down consumer, but
     * send only IQ3 gate/up through the existing selected-rows4 kernels. */
    if (use_iq3_rows4) {
        static bool reported_iq3_rows4_moe;
        if (!reported_iq3_rows4_moe) {
            fprintf(stderr,
                    "ds4: Qwen MoE IQ3_XXS gate/up rows4 path active "
                    "(production default; set DS4_QWEN_MOE_IQ3_ROWS4=0 "
                    "for pair-rowlist fallback; IQ4 down remains grouped)\n");
            reported_iq3_rows4_moe = true;
        }
        return 2;
    }

    const uint64_t blocks_per_row = in_dim / 256u;
    const uint64_t block_bytes = gate_type == 18u ? 98u : 74u;
    if (blocks_per_row > UINT64_MAX / block_bytes ||
        blocks_per_row * block_bytes > UINT32_MAX) return 0;
    typedef struct {
        uint64_t gate_bases, up_bases, x, dst_gate, dst_up, entries, offsets;
        uint32_t gate_row_bytes, up_row_bytes, in_dim, out_dim,
                 n_slots, n_tokens, n_total_experts, n_owned;
    } qwen_moe_rl_pair_args_t; /* 88 B */
    qwen_moe_rl_pair_args_t pa = {
        .gate_bases = ds4_vk_addr_of(gate_bases->ptr),
        .up_bases = ds4_vk_addr_of(up_bases->ptr),
        .x = ds4_vk_addr_of(input_q8_k->ptr),
        .dst_gate = ds4_vk_addr_of(gate->ptr),
        .dst_up = ds4_vk_addr_of(up->ptr),
        .entries = ds4_vk_addr_of(g_qwen_moe_rl_entries->ptr),
        .offsets = ds4_vk_addr_of(g_qwen_moe_rl_offsets->ptr),
        .gate_row_bytes = (uint32_t)(blocks_per_row * block_bytes),
        .up_row_bytes = (uint32_t)(blocks_per_row * block_bytes),
        .in_dim = in_dim, .out_dim = expert_mid_dim,
        .n_slots = n_expert_used, .n_tokens = n_tokens,
        .n_total_experts = n_total_experts, .n_owned = n_total_experts };
    if (!pa.gate_bases || !pa.up_bases || !pa.x || !pa.dst_gate ||
        !pa.dst_up || !pa.entries || !pa.offsets) return 0;
    VkPipeline pp;
    if (gate_type == 18u)
        pp = ds4_vk_pipeline_get(vk_qwen_moe_pair_iq3_xxs_rowlist_spv,
                                 vk_qwen_moe_pair_iq3_xxs_rowlist_spv_len,
                                 NULL);
    else {
        /* F2 grouped consumer (plan §142.20): one workgroup owns 4 rows of
         * ONE expert, weights staged once, entry loop reusing them.  The
         * legacy pair consumer stays as fallback (and for IQ3).  MAXB=16
         * in the shader limits in_dim to 4096. */
        VkPipeline gpp = ds4_vk_pipeline_get(
            vk_qwen_moe_grouped_iq2_xs_spv,
            vk_qwen_moe_grouped_iq2_xs_spv_len, NULL);
        if (gpp && in_dim <= 4096u) {
            typedef struct {
                uint64_t gate_bases, up_bases, x, dst_gate, dst_up,
                         entries, offsets;
                uint32_t in_dim, out_dim, n_slots, n_tokens,
                         n_total_experts, n_owned;
            } qwen_moe_rl_grouped_gate_args_t; /* 80 B */
            qwen_moe_rl_grouped_gate_args_t g2 = {
                .gate_bases = pa.gate_bases,
                .up_bases = pa.up_bases,
                .x = pa.x,
                .dst_gate = pa.dst_gate,
                .dst_up = pa.dst_up,
                .entries = pa.entries,
                .offsets = pa.offsets,
                .in_dim = in_dim,
                .out_dim = expert_mid_dim,
                .n_slots = n_expert_used,
                .n_tokens = n_tokens,
                .n_total_experts = n_total_experts,
                .n_owned = n_total_experts };
            const uint32_t reuse_threshold =
                gate_type == 17u && in_dim == 2560u &&
                expert_mid_dim == 640u && n_tokens >= 16u
                    ? ds4_vk_qwen_moe_iq2_decode_reuse_threshold() : 0u;
            VkPipeline gsel = gpp;
            uint32_t gdiv = 4u;
            if (qwen_moe_iq2_r16_requested() &&
                (expert_mid_dim & 15u) == 0u) {
                VkPipeline r16p = ds4_vk_pipeline_get_named(
                    vk_qwen_moe_grouped_iq2_xs_rows16_spv,
                    vk_qwen_moe_grouped_iq2_xs_rows16_spv_len, NULL,
                    "qwen_moe_grouped_iq2_xs_rows16");
                if (r16p) {
                    static bool reported_iq2_r16;
                    if (!reported_iq2_r16) {
                        fprintf(stderr,
                                "ds4: Qwen MoE IQ2_XS rows16 grouped path "
                                "active (set DS4_QWEN_MOE_IQ2_R16=0 to roll "
                                "back)\n");
                        reported_iq2_r16 = true;
                    }
                    gsel = r16p;
                    gdiv = 16u;
                }
            }
            if (reuse_threshold != 0u) {
                const uint32_t filter = 0x80000000u | reuse_threshold;
                VkPipeline rp = ds4_vk_pipeline_get(
                    vk_qwen_moe_grouped_iq2_xs_decode_reuse_spv,
                    vk_qwen_moe_grouped_iq2_xs_decode_reuse_spv_len, NULL);
                typedef struct {
                    uint64_t gate_bases, up_bases, x, dst_gate, dst_up,
                             entries, offsets;
                    uint32_t in_dim, out_dim, n_slots, n_tokens,
                             n_total_experts, n_owned, tile_m;
                } qwen_moe_rl_decode_reuse_args_t; /* 88 B */
                qwen_moe_rl_decode_reuse_args_t ra = {
                    .gate_bases = pa.gate_bases,
                    .up_bases = pa.up_bases,
                    .x = pa.x,
                    .dst_gate = pa.dst_gate,
                    .dst_up = pa.dst_up,
                    .entries = pa.entries,
                    .offsets = pa.offsets,
                    .in_dim = in_dim,
                    .out_dim = expert_mid_dim,
                    .n_slots = n_expert_used,
                    .n_tokens = n_tokens,
                    .n_total_experts = n_total_experts,
                    .n_owned = filter,
                    .tile_m = 32u };
                if (rp && ds4_vk_dispatch(
                        rp, &ra, sizeof(ra),
                        (expert_mid_dim + 3u) / 4u,
                        n_total_experts, 1u)) {
                    /* The production shader recognizes the same marker and
                     * now handles only the complementary small experts. */
                    g2.n_owned = filter;
                    if (ds4_vk_dispatch(
                            gsel, &g2, sizeof(g2),
                            ((uint32_t)expert_mid_dim + gdiv - 1u) / gdiv,
                            n_total_experts, 1u)) {
                        static bool reported_iq2_decode_reuse;
                        if (!reported_iq2_decode_reuse) {
                            fprintf(stderr,
                                    "ds4: Qwen MoE IQ2_XS decode-reuse "
                                    "hybrid active threshold=%u tile=32 "
                                    "(production prefill default; set "
                                    "DS4_QWEN_MOE_IQ2_DECODE_REUSE=0 for "
                                    "grouped fallback)\n", reuse_threshold);
                            reported_iq2_decode_reuse = true;
                        }
                        return 1;
                    }
                    return 0;
                }
                /* Missing/failed candidate pipeline: leave production as the
                 * complete fallback instead of dropping the large experts. */
                g2.n_owned = n_total_experts;
            }
            if (ds4_vk_dispatch(gsel, &g2, sizeof(g2),
                                ((uint32_t)expert_mid_dim + gdiv - 1u) /
                                    gdiv,
                                n_total_experts, 1))
                return 1;
        }
        pp = ds4_vk_pipeline_get(vk_qwen_moe_pair_iq2_xs_rowlist_spv,
                                 vk_qwen_moe_pair_iq2_xs_rowlist_spv_len,
                                 NULL);
    }
    if (!pp) return 0;
    return ds4_vk_dispatch(pp, &pa, sizeof(pa), expert_mid_dim,
                           (uint32_t)n_pairs, 1);
}

static bool qwen_moe_iq4_r16_requested(void) {
    const char *env = getenv("DS4_QWEN_MOE_IQ4_ROWS16");
    return env && env[0] && strcmp(env, "0") != 0 &&
           strcasecmp(env, "false") != 0 &&
           strcasecmp(env, "off") != 0;
}

static bool qwen_moe_iq4_staged_requested(void) {
    const char *env = getenv("DS4_QWEN_MOE_IQ4_STAGED");
    return env && env[0] && strcmp(env, "0") != 0 &&
           strcasecmp(env, "false") != 0 &&
           strcasecmp(env, "off") != 0;
}

static bool qwen_moe_iq4_r16b_requested(void) {
    const char *env = getenv("DS4_QWEN_MOE_IQ4_R16B");
    return !env || !env[0] ||
           (strcmp(env, "0") != 0 &&
            strcasecmp(env, "false") != 0 &&
            strcasecmp(env, "off") != 0);
}

/* 16 rows per workgroup with per-block staging: 4x fewer workgroups and 4x
 * fewer activation loads, tiny LDS (no full-K decode). */
static VkPipeline qwen_moe_iq4_small_pipeline(VkPipeline fallback,
                                              uint32_t out_dim,
                                              uint32_t *gx_div) {
    *gx_div = 4u;
    if (qwen_moe_iq4_r16b_requested() && (out_dim & 15u) == 0u) {
        VkPipeline bp = ds4_vk_pipeline_get_named(
            vk_qwen_moe_grouped_iq4_nl_rows16_spv,
            vk_qwen_moe_grouped_iq4_nl_rows16_spv_len, NULL,
            "qwen_moe_grouped_iq4_nl_rows16");
        if (bp) {
            static bool reported_iq4_r16b;
            if (!reported_iq4_r16b) {
                fprintf(stderr,
                        "ds4: Qwen MoE IQ4_NL rows16 grouped production "
                        "path active (set DS4_QWEN_MOE_IQ4_R16B=0 to roll "
                        "back)\n");
                reported_iq4_r16b = true;
            }
            *gx_div = 16u;
            return bp;
        }
    }
    if (qwen_moe_iq4_staged_requested()) {
        VkPipeline sp = ds4_vk_pipeline_get_named(
            vk_qwen_moe_grouped_iq4_nl_staged_spv,
            vk_qwen_moe_grouped_iq4_nl_staged_spv_len, NULL,
            "qwen_moe_grouped_iq4_nl_staged");
        if (sp) return sp;
    }
    if (!qwen_moe_iq4_r16_requested() || (out_dim & 15u) != 0u)
        return fallback;
    VkPipeline r16 = ds4_vk_pipeline_get(
        vk_qwen_moe_grouped_iq4_nl_r16_spv,
        vk_qwen_moe_grouped_iq4_nl_r16_spv_len, NULL);
    if (!r16) return fallback;
    *gx_div = 16u;
    return r16;
}

static int ds4_vk_qwen_moe_down_rowlist(
        ds4_gpu_tensor *out, ds4_gpu_tensor *partials,
        uint32_t n_total_experts, uint32_t n_expert_used,
        uint32_t expert_mid_dim, uint32_t out_dim,
        const ds4_gpu_tensor *weights, const ds4_gpu_tensor *down_bases,
        const ds4_gpu_tensor *mid_q8, uint32_t n_tokens) {
    if (!out || !partials || !weights || !down_bases || !mid_q8 ||
        !g_qwen_moe_rl_entries || !g_qwen_moe_rl_offsets ||
        !g_qwen_moe_rl_entry_of || n_total_experts == 0u ||
        n_total_experts > 512u || n_expert_used == 0u ||
        n_expert_used > 16u || n_tokens == 0u ||
        ds4_gpu_tensor_bytes(down_bases) <
            (uint64_t)n_total_experts * sizeof(uint64_t)) return 0;
    const uint64_t n_pairs = (uint64_t)n_tokens * n_expert_used;
    if (n_pairs == 0u || n_pairs > UINT32_MAX ||
        n_pairs > UINT64_MAX / ((uint64_t)out_dim * sizeof(float))) return 0;
    const uint64_t need_down = n_pairs * (uint64_t)out_dim * sizeof(float);
    if (!g_qwen_moe_rl_down_slots ||
        g_qwen_moe_rl_down_slots_bytes < need_down) {
        if (g_qwen_moe_rl_down_slots)
            ds4_vk_retire_tensor(g_qwen_moe_rl_down_slots);
        g_qwen_moe_rl_down_slots = ds4_gpu_tensor_alloc(need_down);
        g_qwen_moe_rl_down_slots_bytes =
            g_qwen_moe_rl_down_slots ? need_down : 0u;
        if (!g_qwen_moe_rl_down_slots) return 0;
    }
    const uint64_t blocks_per_row = expert_mid_dim / 32u;
    if (blocks_per_row > UINT64_MAX / 18u ||
        blocks_per_row * 18u > UINT32_MAX) return 0;
    typedef struct {
        uint64_t down_bases, mid_q8, entries, offsets, entry_of,
                 down_slots, partials, weights, dst;
        uint32_t down_row_bytes, in_dim, out_dim, n_slots,
                 n_tokens, n_total_experts, n_owned, mode;
    } qwen_moe_rl_down_args_t; /* 104 B */
    qwen_moe_rl_down_args_t da = {
        .down_bases = ds4_vk_addr_of(down_bases->ptr),
        .mid_q8 = ds4_vk_addr_of(mid_q8->ptr),
        .entries = ds4_vk_addr_of(g_qwen_moe_rl_entries->ptr),
        .offsets = ds4_vk_addr_of(g_qwen_moe_rl_offsets->ptr),
        .entry_of = ds4_vk_addr_of(g_qwen_moe_rl_entry_of->ptr),
        .down_slots = ds4_vk_addr_of(g_qwen_moe_rl_down_slots->ptr),
        .partials = ds4_vk_addr_of(partials->ptr),
        .weights = ds4_vk_addr_of(weights->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .down_row_bytes = (uint32_t)(blocks_per_row * 18u),
        .in_dim = expert_mid_dim, .out_dim = out_dim,
        .n_slots = n_expert_used, .n_tokens = n_tokens,
        .n_total_experts = n_total_experts, .n_owned = n_total_experts,
        .mode = 0u };
    if (!da.down_bases || !da.mid_q8 || !da.entries || !da.offsets ||
        !da.entry_of || !da.down_slots || !da.partials || !da.weights ||
        !da.dst) return 0;
    VkPipeline dp = ds4_vk_pipeline_get(
        vk_qwen_moe_down_iq4_nl_rowlist_spv,
        vk_qwen_moe_down_iq4_nl_rowlist_spv_len, NULL);
    if (!dp) return 0;
    /* F2 grouped down producer (plan §142.20): 4 rows x 1 expert WG, weights
     * staged once, entry loop; int-exact math bit-identical to the selected
     * rows4 IQ4 kernel.  MAXB=32 in the shader limits expert_mid_dim to
     * 1024.  Legacy pair producer remains as fallback. */
    VkPipeline dpg = ds4_vk_pipeline_get(
        vk_qwen_moe_grouped_iq4_nl_spv,
        vk_qwen_moe_grouped_iq4_nl_spv_len, NULL);
    if (dpg && expert_mid_dim <= 1024u) {
        typedef struct {
            uint64_t down_bases, mid_q8, entries, offsets, down_slots,
                     partials;
            uint32_t in_dim, out_dim, n_slots, n_tokens,
                     n_total_experts, n_owned;
        } qwen_moe_rl_grouped_down_args_t; /* 72 B */
        qwen_moe_rl_grouped_down_args_t d2 = {
            .down_bases = da.down_bases,
            .mid_q8 = da.mid_q8,
            .entries = da.entries,
            .offsets = da.offsets,
            .down_slots = da.down_slots,
            .partials = da.partials,
            .in_dim = expert_mid_dim,
            .out_dim = out_dim,
            .n_slots = n_expert_used,
            .n_tokens = n_tokens,
            .n_total_experts = n_total_experts,
            .n_owned = n_total_experts };

        const uint32_t wmma_threshold =
            expert_mid_dim == 640u && out_dim == 2560u && n_tokens >= 16u
                ? ds4_vk_qwen_moe_iq4_transient_wmma_threshold() : 0u;
        VkPipeline dw = NULL;
        if (wmma_threshold != 0u) {
            dw = ds4_vk_pipeline_get(
                vk_qwen_int8_wmma_iq4_transient_rowlist_spv,
                vk_qwen_int8_wmma_iq4_transient_rowlist_spv_len, NULL);
        }
        if (dw) {
            /* The two high bits of n_owned are a private dispatch filter;
             * the ordinary path passes the plain expert count.  The WMMA
             * producer covers M_e>=threshold, while the unchanged grouped
             * producer covers M_e<threshold in the complementary dispatch. */
            /* Each selected expert can occur at most once per token (the
             * top-k selector emits unique expert ids), so M_e <= n_tokens.
             * Using n_pairs here launches up to n_expert_used times too many
             * empty WMMA workgroups for the fixed physical batch. */
            const uint32_t tile_m = (n_tokens + 15u) / 16u;
            int wmma_ok = 0, small_ok = 0;
            ds4_vk_qwen_gpu_stage_mark("batch_moe_down_matmul", 1);
            d2.n_owned = 0x80000000u | wmma_threshold;
            wmma_ok = ds4_vk_dispatch(
                dw, &d2, sizeof(d2), (out_dim + 15u) / 16u,
                n_total_experts, tile_m);
            d2.n_owned = 0x40000000u | wmma_threshold;
            {
                uint32_t small_gx = 4u;
                VkPipeline small_pipe = qwen_moe_iq4_small_pipeline(
                    dpg, (uint32_t)out_dim, &small_gx);
                small_ok = ds4_vk_dispatch(
                    small_pipe, &d2, sizeof(d2),
                    ((uint32_t)out_dim + small_gx - 1u) / small_gx,
                    n_total_experts, 1u);
            }
            ds4_vk_qwen_gpu_stage_mark("batch_moe_down_matmul", 0);
            if (wmma_ok && small_ok &&
                getenv("DS4_QWEN_IQ4_TRANSIENT_WMMA_COMPARE")) {
                static bool compared_iq4_transient_wmma;
                if (!compared_iq4_transient_wmma) {
                    if (!g_qwen_iq4_wmma_debug_down_slots ||
                        g_qwen_iq4_wmma_debug_down_slots_bytes < need_down) {
                        if (g_qwen_iq4_wmma_debug_down_slots)
                            ds4_vk_retire_tensor(
                                g_qwen_iq4_wmma_debug_down_slots);
                        g_qwen_iq4_wmma_debug_down_slots =
                            ds4_gpu_tensor_alloc(need_down);
                        g_qwen_iq4_wmma_debug_down_slots_bytes =
                            g_qwen_iq4_wmma_debug_down_slots ? need_down : 0u;
                    }
                    if (g_qwen_iq4_wmma_debug_down_slots) {
                        /* Re-run only the production grouped producer into a
                         * diagnostic buffer.  This is intentionally outside
                         * the normal path and is enabled by an explicit
                         * environment variable. */
                        d2.down_slots = ds4_vk_addr_of(
                            g_qwen_iq4_wmma_debug_down_slots->ptr);
                        d2.n_owned = n_total_experts;
                        const int dbg_ok = ds4_vk_dispatch(
                            dpg, &d2, sizeof(d2), (out_dim + 3u) / 4u,
                            n_total_experts, 1u);
                        if (dbg_ok) {
                            float *cand = malloc((size_t)need_down);
                            float *prod = malloc((size_t)need_down);
                            if (cand && prod &&
                                ds4_gpu_tensor_read(
                                    g_qwen_moe_rl_down_slots, 0, cand,
                                    need_down) &&
                                ds4_gpu_tensor_read(
                                    g_qwen_iq4_wmma_debug_down_slots, 0,
                                    prod, need_down)) {
                                double max_abs = 0.0, sum_sq = 0.0;
                                uint64_t first = UINT64_MAX, neq = 0u;
                                for (uint64_t i = 0u;
                                     i < need_down / sizeof(float); i++) {
                                    const double diff =
                                        (double)cand[i] - (double)prod[i];
                                    const double ad = fabs(diff);
                                    if (ad > max_abs) max_abs = ad;
                                    sum_sq += diff * diff;
                                    if (ad != 0.0) {
                                        neq++;
                                        if (first == UINT64_MAX) first = i;
                                    }
                                }
                                fprintf(stderr,
                                        "ds4: IQ4 transient WMMA down_slots "
                                        "compare bytes=%llu neq=%llu "
                                        "max_abs=%.9g rms=%.9g first=%llu\n",
                                        (unsigned long long)need_down,
                                        (unsigned long long)neq, max_abs,
                                        sqrt(sum_sq /
                                             (double)(need_down /
                                                      sizeof(float))),
                                        (unsigned long long)first);
                                if (first != UINT64_MAX) {
                                    const uint64_t entry = first / out_dim;
                                    const uint32_t col =
                                        (uint32_t)(first % out_dim);
                                    const uint32_t *ep = ds4_gpu_tensor_contents(
                                        g_qwen_moe_rl_entries);
                                    fprintf(stderr,
                                            "ds4: IQ4 transient WMMA first "
                                            "entry=%llu col=%u token=%u "
                                            "slot=%u expert=%u cand=%g "
                                            "prod=%g\n",
                                            (unsigned long long)entry, col,
                                            ep ? ep[entry * 4u + 0u] : 0u,
                                            ep ? ep[entry * 4u + 1u] : 0u,
                                            ep ? ep[entry * 4u + 2u] : 0u,
                                            cand[first], prod[first]);
                                }
                            } else {
                                fprintf(stderr,
                                        "ds4: IQ4 transient WMMA down_slots "
                                        "compare readback failed\n");
                            }
                            free(cand);
                            free(prod);
                        } else {
                            fprintf(stderr,
                                    "ds4: IQ4 transient WMMA grouped "
                                    "compare dispatch failed\n");
                        }
                    }
                    compared_iq4_transient_wmma = true;
                }
                /* Restore the candidate pointer for the normal reduction. */
                d2.down_slots = da.down_slots;
            }
            if (wmma_ok && small_ok) {
                static bool reported_iq4_transient_wmma;
                if (!reported_iq4_transient_wmma) {
                    fprintf(stderr,
                            "ds4: Qwen MoE IQ4_NL transient INT8-WMMA "
                            "production default threshold=%u (large "
                            "experts; small experts remain grouped dot4; "
                            "set DS4_QWEN_MOE_IQ4_TRANSIENT_WMMA=0 for "
                            "grouped rollback)\n",
                            wmma_threshold);
                    reported_iq4_transient_wmma = true;
                }
                da.mode = 1u;
                ds4_vk_qwen_gpu_stage_mark("batch_moe_down_reduce", 1);
                const int reduced = ds4_vk_dispatch(
                    dp, &da, sizeof(da), (out_dim + 31u) / 32u,
                    n_tokens, 1u);
                ds4_vk_qwen_gpu_stage_mark("batch_moe_down_reduce", 0);
                return reduced;
            }
            /* A dispatch failure is not evidence for a partial result.  The
             * caller will take its existing CPU/legacy fallback rather than
             * consuming mixed down_slots. */
            return 0;
        }

        d2.n_owned = n_total_experts;
        ds4_vk_qwen_gpu_stage_mark("batch_moe_down_matmul", 1);
        uint32_t grouped_gx = 4u;
        VkPipeline grouped_pipe = qwen_moe_iq4_small_pipeline(
            dpg, (uint32_t)out_dim, &grouped_gx);
        const int grouped_down_ok = ds4_vk_dispatch(
            grouped_pipe, &d2, sizeof(d2),
            ((uint32_t)out_dim + grouped_gx - 1u) / grouped_gx,
            n_total_experts, 1);
        ds4_vk_qwen_gpu_stage_mark("batch_moe_down_matmul", 0);
        if (grouped_down_ok) {
            da.mode = 1u;
            ds4_vk_qwen_gpu_stage_mark("batch_moe_down_reduce", 1);
            const int grouped_reduce_ok = ds4_vk_dispatch(
                dp, &da, sizeof(da), (out_dim + 31u) / 32u, n_tokens, 1);
            ds4_vk_qwen_gpu_stage_mark("batch_moe_down_reduce", 0);
            return grouped_reduce_ok;
        }
    }
    ds4_vk_qwen_gpu_stage_mark("batch_moe_down_matmul", 1);
    if (!ds4_vk_dispatch(dp, &da, sizeof(da), out_dim,
                         (uint32_t)n_pairs, 1)) {
        ds4_vk_qwen_gpu_stage_mark("batch_moe_down_matmul", 0);
        return 0;
    }
    ds4_vk_qwen_gpu_stage_mark("batch_moe_down_matmul", 0);
    da.mode = 1u;
    ds4_vk_qwen_gpu_stage_mark("batch_moe_down_reduce", 1);
    const int reduce_ok = ds4_vk_dispatch(
        dp, &da, sizeof(da), (out_dim + 31u) / 32u, n_tokens, 1);
    ds4_vk_qwen_gpu_stage_mark("batch_moe_down_reduce", 0);
    return reduce_ok;
}

/* Qwen4Exp selected-expert batch chain. Every stage is recorded into the
 * caller's active command buffer; the helper deliberately has no readback
 * side effect. The token-major layouts are:
 *   input_q8_k [token][Q8_K block]
 *   selected/weights [token][slot]
 *   gate/up/mid [token][slot][expert_mid_dim]
 *   mid_q8 [token][slot][Q8_0 block]
 *   partials [token][slot][out_dim]
 *   out [token][out_dim]
 */
int ds4_gpu_qwen_moe_selected_batch_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *mid_q8,
        ds4_gpu_tensor       *partials,
        const void            *model_map,
        uint64_t               model_size,
        uint64_t               gate_offset,
        uint64_t               gate_expert_stride,
        uint64_t               up_offset,
        uint64_t               up_expert_stride,
        uint64_t               down_offset,
        uint64_t               down_expert_stride,
        uint32_t               gate_type,
        uint32_t               down_type,
        uint32_t               n_total_experts,
        uint32_t               n_expert_used,
        uint32_t               in_dim,
        uint32_t               expert_mid_dim,
        uint32_t               out_dim,
        const ds4_gpu_tensor  *selected,
        const ds4_gpu_tensor  *weights,
        const ds4_gpu_tensor  *gate_bases,
        const ds4_gpu_tensor  *up_bases,
        const ds4_gpu_tensor  *down_bases,
        const ds4_gpu_tensor  *input_q8_k,
        uint32_t               n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ds4_gpu_commands_active() || !out || !gate || !up || !mid ||
        !mid_q8 || !partials || !model_map || !selected || !weights ||
        !input_q8_k || n_total_experts == 0 || n_expert_used == 0 ||
        n_expert_used > 16u || n_expert_used > n_total_experts ||
        n_tokens == 0 || in_dim == 0 || expert_mid_dim == 0 || out_dim == 0 ||
        (in_dim & 255u) != 0 || (expert_mid_dim & 31u) != 0 ||
        (gate_bases == NULL) != (up_bases == NULL) ||
        (gate_bases == NULL) != (down_bases == NULL)) return 0;
    /* Keep these values local: ds4_gpu.h is also consumed without the
     * GGUF tensor enum from ds4.c. */
    if (gate_type != 17u && gate_type != 18u) return 0; /* IQ2_XS/IQ3_XXS */
    if (down_type != 20u) return 0;                    /* IQ4_NL */

    const uint64_t n_tokens64 = n_tokens;
    const uint64_t n_slots64 = n_expert_used;
    if (n_tokens64 > UINT64_MAX / n_slots64) return 0;
    const uint64_t slot_tokens = n_tokens64 * n_slots64;
    if (slot_tokens > UINT32_MAX) return 0;
    const uint64_t in_blocks = in_dim / 256u;
    if (n_tokens64 > UINT64_MAX / (uint64_t)in_dim) return 0;
    const uint64_t input_elems = n_tokens64 * in_dim;
    if (input_elems > UINT64_MAX / sizeof(float)) return 0;
    if (n_tokens64 > UINT64_MAX / in_blocks) return 0;
    const uint64_t input_blocks = n_tokens64 * in_blocks;
    if (input_blocks > UINT64_MAX / 292u ||
        input_blocks * 292u > ds4_gpu_tensor_bytes(input_q8_k)) return 0;
    if (slot_tokens > UINT64_MAX / (uint64_t)expert_mid_dim ||
        slot_tokens * expert_mid_dim > UINT64_MAX / sizeof(float) ||
        slot_tokens * expert_mid_dim * sizeof(float) >
            ds4_gpu_tensor_bytes(gate) ||
        slot_tokens * expert_mid_dim * sizeof(float) >
            ds4_gpu_tensor_bytes(up) ||
        slot_tokens * expert_mid_dim * sizeof(float) >
            ds4_gpu_tensor_bytes(mid) ||
        slot_tokens > UINT64_MAX / (expert_mid_dim / 32u) ||
        slot_tokens * (expert_mid_dim / 32u) > UINT64_MAX / 34u ||
        slot_tokens * (expert_mid_dim / 32u) * 34u >
            ds4_gpu_tensor_bytes(mid_q8) ||
        slot_tokens > UINT64_MAX / (uint64_t)out_dim ||
        slot_tokens * out_dim > UINT64_MAX / sizeof(float) ||
        slot_tokens * out_dim * sizeof(float) >
            ds4_gpu_tensor_bytes(partials) ||
        n_tokens64 * out_dim > UINT64_MAX / sizeof(float) ||
        n_tokens64 * out_dim * sizeof(float) > ds4_gpu_tensor_bytes(out) ||
        slot_tokens > UINT64_MAX / sizeof(uint32_t) ||
        slot_tokens * sizeof(uint32_t) > ds4_gpu_tensor_bytes(selected) ||
        slot_tokens > UINT64_MAX / sizeof(float) ||
        slot_tokens * sizeof(float) > ds4_gpu_tensor_bytes(weights)) return 0;

    const bool gate_iq3 = gate_type == 18u; /* IQ3_XXS */
    const char *gate_up_quant_stage = gate_iq3
        ? "batch_moe_gate_up_iq3_xxs"
        : "batch_moe_gate_up_iq2_xs";
    ds4_vk_qwen_gpu_stage_mark("batch_moe_gate_up", 1);
    ds4_vk_qwen_gpu_stage_mark(gate_up_quant_stage, 1);
    const int rowlist_mode = ds4_vk_qwen_moe_gate_up_rowlist(
        gate, up, gate_type, n_total_experts, n_expert_used, in_dim,
        expert_mid_dim, selected, gate_bases, up_bases, input_q8_k,
        n_tokens);
    /* P1.1/P1.1-v2 A/B (2026-09-02): the fused gate+up+SwiGLU tile loses on
     * gfx1103 in EVERY measured shape — decode: v1 21.19 ms / v2 (no-LDS,
     * barrier-free, direct reads) 20.76 ms vs separated rows4 15.85 ms;
     * batch (75 tok): 3182 ms vs 2650 ms separated, same token stream.
     * Defeated experiment per plan §142.8: default is the separated route;
     * the fused tile stays compiled behind the experimental escape for A/B
     * until removed. */
    const char *fused_gate_env = getenv("DS4_QWEN_EXPERIMENTAL_MOE_FUSED_GATE_UP");
    if (!fused_gate_env) fused_gate_env = getenv("DS4_QWEN_VULKAN_MOE_FUSED_GATE_UP");
    const bool use_fused_gate_up =
        fused_gate_env && (strcmp(fused_gate_env, "0") != 0 &&
                           strcasecmp(fused_gate_env, "false") != 0 &&
                           strcasecmp(fused_gate_env, "off") != 0);
    const bool gate_up_from_rowlist = rowlist_mode == 1;
    int ok = gate_up_from_rowlist;
    if (!gate_up_from_rowlist && use_fused_gate_up) {
        ok = ds4_gpu_qwen_moe_fused_gate_up_tensor(
            mid, model_map, model_size, gate_offset, gate_expert_stride,
            up_offset, up_expert_stride, gate_type, n_total_experts,
            n_expert_used, in_dim, expert_mid_dim, selected, gate_bases,
            up_bases, input_q8_k, n_tokens, NULL);
    } else if (!gate_up_from_rowlist) {
        if (gate_iq3) {
            ok = ds4_gpu_matmul_iq3_xxs_q8_k_selected_bases_tensor(
                gate, model_map, model_size, gate_offset, gate_expert_stride,
                n_total_experts, n_expert_used, in_dim, expert_mid_dim,
                selected, gate_bases, input_q8_k, n_tokens);
        } else {
            ok = ds4_gpu_matmul_iq2_xs_q8_k_selected_bases_tensor(
                gate, model_map, model_size, gate_offset, gate_expert_stride,
                n_total_experts, n_expert_used, in_dim, expert_mid_dim,
                selected, gate_bases, input_q8_k, n_tokens);
        }
        if (!ok) {
            ds4_vk_qwen_gpu_stage_mark(gate_up_quant_stage, 0);
            ds4_vk_qwen_gpu_stage_mark("batch_moe_gate_up", 0);
            return 0;
        }
        if (gate_iq3) {
            ok = ds4_gpu_matmul_iq3_xxs_q8_k_selected_bases_tensor(
                up, model_map, model_size, up_offset, up_expert_stride,
                n_total_experts, n_expert_used, in_dim, expert_mid_dim,
                selected, up_bases, input_q8_k, n_tokens);
        } else {
            ok = ds4_gpu_matmul_iq2_xs_q8_k_selected_bases_tensor(
                up, model_map, model_size, up_offset, up_expert_stride,
                n_total_experts, n_expert_used, in_dim, expert_mid_dim,
                selected, up_bases, input_q8_k, n_tokens);
        }
    }
    ds4_vk_qwen_gpu_stage_mark(gate_up_quant_stage, 0);
    ds4_vk_qwen_gpu_stage_mark("batch_moe_gate_up", 0);
    if (!ok || slot_tokens * expert_mid_dim > UINT32_MAX) return 0;

    int swiglu_ok = 1;
    if (!gate_up_from_rowlist && use_fused_gate_up) {
        /* The fused shader already writes the SwiGLU result. */
        swiglu_ok = 1;
    } else {
        ds4_vk_qwen_gpu_stage_mark("batch_moe_swiglu", 1);
        swiglu_ok = ds4_gpu_swiglu_tensor(
            mid, gate, up, (uint32_t)(slot_tokens * expert_mid_dim),
            0.0f, 1.0f) != 0;
        ds4_vk_qwen_gpu_stage_mark("batch_moe_swiglu", 0);
    }
    if (!swiglu_ok) return 0;

    ds4_vk_qwen_gpu_stage_mark("batch_moe_mid_quant", 1);
    const int mid_quant_ok = ds4_gpu_qwen_quantize_q8_0_tensor(
        mid_q8, mid, expert_mid_dim, (uint32_t)slot_tokens) != 0;
    ds4_vk_qwen_gpu_stage_mark("batch_moe_mid_quant", 0);
    if (!mid_quant_ok) return 0;

    ds4_vk_qwen_gpu_stage_mark("batch_moe_down", 1);
    /* IQ3_ROWS4 is intentionally gate/up-only.  Keep the production grouped
     * IQ4 down path enabled so the selected IQ3 specialization does not alter
     * the unrelated down/reduction family. */
    const int rowlist_down_ok = rowlist_mode != 0 &&
        ds4_vk_qwen_moe_down_rowlist(
        out, partials, n_total_experts, n_expert_used, expert_mid_dim,
        out_dim, weights, down_bases, mid_q8, n_tokens);
    ds4_vk_qwen_gpu_stage_mark("batch_moe_down", 0);
    if (rowlist_down_ok) return 1;
    const char *fused_down_env = getenv("DS4_QWEN_EXPERIMENTAL_MOE_FUSED_DOWN");
    if (!fused_down_env) fused_down_env = getenv("DS4_QWEN_VULKAN_MOE_FUSED_DOWN");
    const bool use_fused_down =
        fused_down_env && (strcmp(fused_down_env, "0") != 0 &&
                           strcasecmp(fused_down_env, "false") != 0 &&
                           strcasecmp(fused_down_env, "off") != 0);
    if (use_fused_down) {
        ds4_vk_qwen_gpu_stage_mark("batch_moe_down", 1);
        const int fused_down_ok = ds4_gpu_qwen_moe_down_reduce_tensor(
            out, model_map, model_size, down_offset, down_expert_stride,
            n_total_experts, n_expert_used, expert_mid_dim, out_dim,
            selected, weights, down_bases, mid_q8, n_tokens, NULL) != 0;
        ds4_vk_qwen_gpu_stage_mark("batch_moe_down", 0);
        if (fused_down_ok) return 1;
    }
    ds4_vk_qwen_gpu_stage_mark("batch_moe_down", 1);
    const int down_ok = ds4_gpu_matmul_iq4_nl_q8_0_selected_bases_tensor(
        partials, model_map, model_size, down_offset,
        down_expert_stride, n_total_experts, n_expert_used,
        expert_mid_dim, out_dim, selected, down_bases, mid_q8,
        n_tokens) != 0;
    ds4_vk_qwen_gpu_stage_mark("batch_moe_down", 0);
    if (!down_ok) return 0;
    ds4_vk_qwen_gpu_stage_mark("batch_moe_reduce", 1);
    const int reduce_ok = ds4_gpu_hc_weighted_sum_tensor(
        out, partials, weights, out_dim, n_expert_used) != 0;
    ds4_vk_qwen_gpu_stage_mark("batch_moe_reduce", 0);
    if (!reduce_ok) return 0;
    return 1;
}

/* Complete Qwen4Exp routed-MoE batch chain.  Each helper records work in the
 * caller's active command buffer; there is deliberately no host-visible
 * synchronization between the router, quantizer and selected-expert stages. */
int ds4_gpu_qwen_moe_batch_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *logits,
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *mid_q8,
        ds4_gpu_tensor       *partials,
        ds4_gpu_tensor       *input_q8_k,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              router_offset,
        uint64_t              gate_offset,
        uint64_t              gate_expert_stride,
        uint64_t              up_offset,
        uint64_t              up_expert_stride,
        uint64_t              down_offset,
        uint64_t              down_expert_stride,
        uint32_t              gate_type,
        uint32_t              down_type,
        uint32_t              n_total_experts,
        uint32_t              n_expert_used,
        uint32_t              expert_base,
        uint32_t              expert_count,
        uint32_t              in_dim,
        uint32_t              expert_mid_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *gate_bases,
        const ds4_gpu_tensor *up_bases,
        const ds4_gpu_tensor *down_bases,
        const ds4_gpu_tensor *input,
        uint32_t              n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ds4_gpu_commands_active() || !out || !logits || !selected ||
        !weights || !gate || !up || !mid || !mid_q8 || !partials ||
        !input_q8_k || !model_map || !input || n_total_experts == 0 ||
        n_total_experts > 512u || n_expert_used == 0 ||
        n_expert_used > 16u || n_expert_used > n_total_experts ||
        (expert_count != 0u &&
         (expert_base >= n_total_experts ||
          expert_count > n_total_experts - expert_base)) ||
        n_tokens == 0 || in_dim == 0 || (in_dim & 3u) != 0 ||
        (gate_bases == NULL) != (up_bases == NULL) ||
        (gate_bases == NULL) != (down_bases == NULL)) return 0;

    const uint64_t in_dim64 = in_dim;
    const uint64_t experts64 = n_total_experts;
    if (in_dim64 > UINT64_MAX / experts64 ||
        in_dim64 * experts64 > UINT64_MAX / sizeof(float) ||
        router_offset > model_size ||
        in_dim64 * experts64 * sizeof(float) >
            model_size - router_offset) return 0;

    /* Third WMMA campaign: keep only coarse, aggregated GPU ranges here.
     * These markers deliberately bracket several dispatches and never
     * timestamp individual kernels. */
    ds4_vk_qwen_gpu_stage_mark("batch_moe_router", 1);
    /* Keep the outer router range for continuity, but split the two real
     * command islands so target ranking is based on GPU time rather than the
     * combined marker.  These are aggregate ranges (one projection and one
     * selector dispatch per layer), not per-dispatch instrumentation. */
    const bool router_f32_batch =
        qwen_vk_router_f32_batch_enabled() &&
        n_total_experts == 512u && in_dim == 2560u && n_tokens >= 4u;
    static bool reported_router_f32_batch;
    if (router_f32_batch && !reported_router_f32_batch) {
        fprintf(stderr,
                "ds4: Qwen router F32 rows4 batch path active "
                "(production default, M_TILE=4; set "
                "DS4_QWEN_EXPERIMENTAL_ROUTER_F32_BATCH=0 for "
                "rollback/debug fallback)\n");
        reported_router_f32_batch = true;
    }
    ds4_vk_qwen_gpu_stage_mark("batch_moe_router_projection", 1);
    const int router_projection_ok = router_f32_batch
        ? ds4_gpu_matmul_f32_rows4_tensor(
            logits, model_map, model_size, router_offset,
            in_dim, n_total_experts, input, n_tokens) != 0
        : ds4_gpu_matmul_f32_tensor(
            logits, model_map, model_size, router_offset,
            in_dim, n_total_experts, input, n_tokens) != 0;
    ds4_vk_qwen_gpu_stage_mark("batch_moe_router_projection", 0);
    ds4_vk_qwen_gpu_stage_mark("batch_moe_router_select", 1);
    const int router_select_ok = router_projection_ok &&
        ds4_gpu_qwen_router_select_owned_tensor(
            selected, weights, logits, n_total_experts,
            n_expert_used, n_tokens, expert_base, expert_count) != 0;
    ds4_vk_qwen_gpu_stage_mark("batch_moe_router_select", 0);
    const int router_ok = router_select_ok;
    ds4_vk_qwen_gpu_stage_mark("batch_moe_router", 0);
    if (!router_ok) return 0;
    /* Router selection and input quantization consume the same immutable
     * token-major input but write disjoint buffers.  The selected ids/weights
     * are not consumed until the following gate/up dispatch, whose normal
     * barrier remains in place. Keep a local A/B escape for this edge. */
    const char *router_q8_nb =
        getenv("DS4_QWEN_VULKAN_MOE_ROUTER_Q8_NOBARRIER");
    if (!router_q8_nb || (strcmp(router_q8_nb, "1") == 0 ||
                          strcasecmp(router_q8_nb, "true") == 0 ||
                          strcasecmp(router_q8_nb, "on") == 0))
        ds4_gpu_dispatch_next_nobarrier();
    ds4_vk_qwen_gpu_stage_mark("batch_moe_input_quant", 1);
    const int quant_ok = ds4_gpu_qwen_quantize_q8_k_tensor(
        input_q8_k, input, in_dim, n_tokens) != 0;
    ds4_vk_qwen_gpu_stage_mark("batch_moe_input_quant", 0);
    if (!quant_ok) return 0;
    const uint32_t chain_experts =
        expert_count != 0u ? expert_count : n_total_experts;
    return ds4_gpu_qwen_moe_selected_batch_tensor(
        out, gate, up, mid, mid_q8, partials, model_map, model_size,
        gate_offset, gate_expert_stride, up_offset, up_expert_stride,
        down_offset, down_expert_stride, gate_type, down_type,
        chain_experts, n_expert_used, in_dim, expert_mid_dim, out_dim,
        selected, weights, gate_bases, up_bases, down_bases,
        input_q8_k, n_tokens);
}

/* PLE selected-row staging/dequant. The CPU hash stage supplies one
 * absolute address per selected IQ4_NL row. This is intentionally an
 * address-table contract instead of a linear model pointer: the multipart
 * Vulkan arena may split the PLE table across imported buffers. */
typedef struct {
    uint64_t row_bases, dst;
    uint32_t row_dim, n_rows;
} ds4_vk_qwen_ple_gather_iq4_nl_args; /* 24 B */

int ds4_gpu_qwen_ple_gather_iq4_nl_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *row_bases,
        uint32_t              n_rows,
        uint32_t              row_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ds4_gpu_commands_active() || !out || !row_bases || n_rows == 0 || row_dim == 0 ||
        (row_dim & 31u) != 0) return 0;
    if (n_rows > UINT64_MAX / row_dim ||
        n_rows * (uint64_t)row_dim > UINT32_MAX ||
        n_rows * (uint64_t)row_dim > UINT64_MAX / sizeof(float) ||
        ds4_gpu_tensor_bytes(row_bases) < (uint64_t)n_rows * sizeof(uint64_t) ||
        ds4_gpu_tensor_bytes(out) <
            n_rows * (uint64_t)row_dim * sizeof(float)) return 0;

    ds4_vk_qwen_ple_gather_iq4_nl_args args = {
        .row_bases = ds4_vk_addr_of(row_bases->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .row_dim = row_dim,
        .n_rows = n_rows,
    };
    if (!args.row_bases || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_qwen_ple_gather_iq4_nl_spv,
        vk_qwen_ple_gather_iq4_nl_spv_len, NULL);
    if (!pipeline) return 0;
    const uint64_t total = (uint64_t)n_rows * row_dim;
    const uint32_t groups = (uint32_t)((total + 255u) / 256u);
    if (groups == 0) return 1;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args), groups, 1, 1);
}

/* Qwen4Exp IQ4_NL matvec. IQ4_NL uses 32 values in an 18-byte block
 * (f16 d + 16 packed nibbles), unlike the K-family 256-value blocks. */
typedef struct {
    uint64_t w, x, dst;
    uint32_t in_dim, out_dim, n_tok, pad;
} ds4_vk_matvec_iq4_nl_args;

int ds4_gpu_matmul_iq4_nl_tensor(ds4_gpu_tensor *out,
                                 const void *model_map,
                                 uint64_t model_size,
                                 uint64_t weight_offset,
                                 uint64_t in_dim,
                                 uint64_t out_dim,
                                 const ds4_gpu_tensor *x,
                                 uint64_t n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map || in_dim == 0 || out_dim == 0 ||
        n_tok == 0 || (in_dim & 31u) != 0 || in_dim > UINT32_MAX ||
        out_dim > UINT32_MAX || n_tok > UINT32_MAX) return 0;

    const uint64_t blocks_per_row = in_dim / 32u;
    if (blocks_per_row > UINT64_MAX / 18u) return 0;
    const uint64_t row_bytes = blocks_per_row * 18u;
    if (out_dim > UINT64_MAX / row_bytes) return 0;
    const uint64_t weight_bytes = out_dim * row_bytes;
    if (weight_offset > model_size ||
        weight_bytes > model_size - weight_offset ||
        n_tok > UINT64_MAX / in_dim ||
        n_tok * in_dim > UINT64_MAX / sizeof(float) ||
        n_tok * in_dim * sizeof(float) > ds4_gpu_tensor_bytes(x) ||
        n_tok > UINT64_MAX / out_dim ||
        n_tok * out_dim > UINT64_MAX / sizeof(float) ||
        n_tok * out_dim * sizeof(float) > ds4_gpu_tensor_bytes(out)) return 0;

    ds4_vk_matvec_iq4_nl_args args = {
        .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .x = ds4_vk_addr_of(x->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .in_dim = (uint32_t)in_dim,
        .out_dim = (uint32_t)out_dim,
        .n_tok = (uint32_t)n_tok,
        .pad = 0,
    };
    if (!args.w || !args.x || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(vk_matvec_iq4_nl_spv,
                                               vk_matvec_iq4_nl_spv_len,
                                               NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (uint32_t)out_dim, (uint32_t)n_tok, 1);
}

/* Qwen4Exp IQ2_XS matvec. IQ2_XS uses 256 values in a 74-byte block and is
 * the quantization used by the routed gate/up expert rows in the real Q2
 * model. */
typedef struct {
    uint64_t w, x, dst;
    uint32_t in_dim, out_dim, n_tok, pad;
} ds4_vk_matvec_iq2_xs_args;

int ds4_gpu_matmul_iq2_xs_tensor(ds4_gpu_tensor *out,
                                 const void *model_map,
                                 uint64_t model_size,
                                 uint64_t weight_offset,
                                 uint64_t in_dim,
                                 uint64_t out_dim,
                                 const ds4_gpu_tensor *x,
                                 uint64_t n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map || in_dim == 0 || out_dim == 0 ||
        n_tok == 0 || (in_dim & 255u) != 0 || in_dim > UINT32_MAX ||
        out_dim > UINT32_MAX || n_tok > UINT32_MAX) return 0;

    const uint64_t blocks_per_row = in_dim / 256u;
    if (blocks_per_row > UINT64_MAX / 74u) return 0;
    const uint64_t row_bytes = blocks_per_row * 74u;
    if (out_dim > UINT64_MAX / row_bytes) return 0;
    const uint64_t weight_bytes = out_dim * row_bytes;
    if (weight_offset > model_size ||
        weight_bytes > model_size - weight_offset ||
        n_tok > UINT64_MAX / in_dim ||
        n_tok * in_dim > UINT64_MAX / sizeof(float) ||
        n_tok * in_dim * sizeof(float) > ds4_gpu_tensor_bytes(x) ||
        n_tok > UINT64_MAX / out_dim ||
        n_tok * out_dim > UINT64_MAX / sizeof(float) ||
        n_tok * out_dim * sizeof(float) > ds4_gpu_tensor_bytes(out)) return 0;

    ds4_vk_matvec_iq2_xs_args args = {
        .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .x = ds4_vk_addr_of(x->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .in_dim = (uint32_t)in_dim,
        .out_dim = (uint32_t)out_dim,
        .n_tok = (uint32_t)n_tok,
        .pad = 0,
    };
    if (!args.w || !args.x || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(vk_matvec_iq2_xs_spv,
                                               vk_matvec_iq2_xs_spv_len,
                                               NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (uint32_t)out_dim, (uint32_t)n_tok, 1);
}

/* Qwen4Exp IQ3_XXS matvec. IQ3_XXS uses 256 values in a 98-byte block and
 * is present in a small number of routed gate/up tensors in the Q2 model. */
typedef struct {
    uint64_t w, x, dst;
    uint32_t in_dim, out_dim, n_tok, pad;
} ds4_vk_matvec_iq3_xxs_args;

int ds4_gpu_matmul_iq3_xxs_tensor(ds4_gpu_tensor *out,
                                  const void *model_map,
                                  uint64_t model_size,
                                  uint64_t weight_offset,
                                  uint64_t in_dim,
                                  uint64_t out_dim,
                                  const ds4_gpu_tensor *x,
                                  uint64_t n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map || in_dim == 0 || out_dim == 0 ||
        n_tok == 0 || (in_dim & 255u) != 0 || in_dim > UINT32_MAX ||
        out_dim > UINT32_MAX || n_tok > UINT32_MAX) return 0;

    const uint64_t blocks_per_row = in_dim / 256u;
    if (blocks_per_row > UINT64_MAX / 98u) return 0;
    const uint64_t row_bytes = blocks_per_row * 98u;
    if (out_dim > UINT64_MAX / row_bytes) return 0;
    const uint64_t weight_bytes = out_dim * row_bytes;
    if (weight_offset > model_size ||
        weight_bytes > model_size - weight_offset ||
        n_tok > UINT64_MAX / in_dim ||
        n_tok * in_dim > UINT64_MAX / sizeof(float) ||
        n_tok * in_dim * sizeof(float) > ds4_gpu_tensor_bytes(x) ||
        n_tok > UINT64_MAX / out_dim ||
        n_tok * out_dim > UINT64_MAX / sizeof(float) ||
        n_tok * out_dim * sizeof(float) > ds4_gpu_tensor_bytes(out)) return 0;

    ds4_vk_matvec_iq3_xxs_args args = {
        .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .x = ds4_vk_addr_of(x->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .in_dim = (uint32_t)in_dim,
        .out_dim = (uint32_t)out_dim,
        .n_tok = (uint32_t)n_tok,
        .pad = 0,
    };
    if (!args.w || !args.x || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(vk_matvec_iq3_xxs_spv,
                                               vk_matvec_iq3_xxs_spv_len,
                                               NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (uint32_t)out_dim, (uint32_t)n_tok, 1);
}

/* Dense-quant matmul dispatch. The engine routes EVERY dense projection
 * through this entry point when tensor_type_is_dense_quant() matches --
 * and that helper includes Q8_0 (ds4.c), so the DS4F chat-v2 model's
 * attention/shared/output projections (all Q8_0) land here, not in
 * matmul_q8_0_tensor. Qwen4Exp uses Q4_K/Q5_K/Q6_K and the IQ families;
 * Q4_0 remains a GLM-family dense quant and is refused on this path. */
int ds4_gpu_matmul_quant_tensor(ds4_gpu_tensor *out,
                                const void *model_map,
                                uint64_t model_size,
                                uint64_t weight_offset,
                                uint32_t weight_type,
                                uint64_t in_dim,
                                uint64_t out_dim,
                                const ds4_gpu_tensor *x,
                                uint64_t n_tok) {
    switch (weight_type) {
    case 13: /* DS4_TENSOR_Q5_K (Qwen4Exp) */
        return ds4_gpu_matmul_q5_k_tensor(out, model_map, model_size,
                                          weight_offset, in_dim, out_dim,
                                          x, n_tok);
    case 12: /* DS4_TENSOR_Q4_K (Qwen4Exp) */
        return ds4_gpu_matmul_q4_k_tensor(out, model_map, model_size,
                                          weight_offset, in_dim, out_dim,
                                          x, n_tok);
    case 14: /* DS4_TENSOR_Q6_K (Qwen4Exp) */
        return ds4_gpu_matmul_q6_k_tensor(out, model_map, model_size,
                                          weight_offset, in_dim, out_dim,
                                          x, n_tok);
    case 20: /* DS4_TENSOR_IQ4_NL (Qwen4Exp) */
        return ds4_gpu_matmul_iq4_nl_tensor(out, model_map, model_size,
                                            weight_offset, in_dim, out_dim,
                                            x, n_tok);
    case 17: /* DS4_TENSOR_IQ2_XS (Qwen4Exp) */
        return ds4_gpu_matmul_iq2_xs_tensor(out, model_map, model_size,
                                            weight_offset, in_dim, out_dim,
                                            x, n_tok);
    case 18: /* DS4_TENSOR_IQ3_XXS (Qwen4Exp) */
        return ds4_gpu_matmul_iq3_xxs_tensor(out, model_map, model_size,
                                             weight_offset, in_dim, out_dim,
                                             x, n_tok);
    case 8:  /* DS4_TENSOR_Q8_0 */
        return matvec_q8_0_common(out, model_map, model_size, weight_offset,
                                  in_dim, out_dim, x, n_tok);
    case 2:  /* DS4_TENSOR_Q4_0 (GLM-family) */
        fprintf(stderr,
                "ds4: matmul_quant: dense quant type %u is GLM-family only, "
                "not supported on the Vulkan DS4F path\n", weight_type);
        return 0;
    default:
        fprintf(stderr,
                "ds4: matmul_quant: unsupported dense weight type %u\n",
                weight_type);
        return 0;
    }
}

/* ------------------------------------------------------------------ */
/* row kernels: rms_norm, add, add3, add_rms_norm_weight, swiglu, rope   */
/* ------------------------------------------------------------------ */

typedef struct {
    uint64_t x, w, dst;
    uint32_t n, rows;
    float eps;
    uint32_t has_w;
    uint32_t weight_per_row;
    uint32_t weight_row_count;
} ds4_vk_rms_norm_args; /* 48 B */

/* Item B promotion: wide 256-lane geometry for the 2560-wide
 * learned-weight RMSNorm rows and for the HC inject F32 matvec.  Both keep
 * the same push-constant ABI and dispatch grid as the narrow pipelines; only
 * the reduction tree differs by a last-ULP rounding, validated by the
 * HC/PLE parity tests and the fixed-token A/B.  Enabled by default since
 * 2026-09-10; `DS4_QWEN_HC_WIDE_NORM=0` / `DS4_QWEN_HC_WIDE_INJECT=0`
 * restore the narrow pipelines. */
static bool ds4_vk_qwen_hc_wide_env_enabled(const char *name) {
    const char *env = getenv(name);
    if (env && env[0] &&
        (!strcmp(env, "0") || !strcasecmp(env, "false") ||
         !strcasecmp(env, "off") || !strcasecmp(env, "no")))
        return false;
    return true;
}

static int rms_norm_common(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
                           const void *model_map, uint64_t model_size,
                           uint64_t weight_offset, uint32_t n, uint32_t rows,
                           float eps, bool has_w, bool weight_per_row,
                           uint32_t weight_row_count) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || n == 0 || rows == 0) return 0;
    if (ds4_gpu_tensor_bytes(x) < (uint64_t)rows * n * sizeof(float)) return 0;
    if (ds4_gpu_tensor_bytes(out) < (uint64_t)rows * n * sizeof(float)) return 0;
    if (weight_per_row && (weight_row_count == 0 ||
                           weight_row_count > rows ||
                           rows % weight_row_count != 0)) return 0;
    const uint64_t weight_n = weight_per_row ?
        (uint64_t)n * weight_row_count : n;
    if (has_w && (!model_map || weight_offset > model_size ||
                  weight_n > UINT64_MAX / sizeof(float) ||
                  weight_n * sizeof(float) > model_size - weight_offset)) return 0;

    const VkDeviceAddress xa = ds4_vk_addr_of(x->ptr);
    const VkDeviceAddress oa = ds4_vk_addr_of(out->ptr);
    const VkDeviceAddress wa =
        has_w ? ds4_vk_addr_of((const char *)model_map + weight_offset) : 0;
    if (!xa || !oa || (has_w && !wa)) return 0;

    const bool qwen_hc_wide =
        has_w && weight_per_row && n == 2560u &&
        ds4_vk_qwen_hc_wide_env_enabled("DS4_QWEN_HC_WIDE_NORM");
    /* DeepSeek V4: a forma do decode M=1 (rows=1) e do prefill pagam a
     * redução larga por menos iterações seriais por lane.  M18: n>=256 a
     * wide ganha em todos os shapes medidos; n<=128 o custo das duas
     * barreiras passa a dominar e o narrow fica. */
    const bool wide = qwen_hc_wide ||
        (g_wide_rms_norm_enabled && n >= 256u &&
         ds4_vk_rms_norm_wide_requested());
    if (qwen_hc_wide) {
        static bool reported;
        if (!reported) {
            fprintf(stderr,
                    "ds4: HC wide RMSNorm production path active "
                    "(256-lane rows; set DS4_QWEN_HC_WIDE_NORM=0 to roll "
                    "back)\n");
            reported = true;
        }
    }
    VkPipeline pipeline = wide
        ? ds4_vk_pipeline_get(vk_rms_norm_wide_spv,
                              vk_rms_norm_wide_spv_len, NULL)
        : ds4_vk_pipeline_get(vk_rms_norm_spv,
                              vk_rms_norm_spv_len, NULL);
    if (!pipeline) return 0;
    ds4_vk_rms_norm_args args = {
        .x = xa, .w = wa, .dst = oa,
        .n = n, .rows = rows, .eps = eps, .has_w = has_w ? 1u : 0u,
        .weight_per_row = weight_per_row ? 1u : 0u,
        .weight_row_count = weight_per_row ? weight_row_count : 0u };
    return ds4_vk_dispatch(pipeline, &args, sizeof(args), rows, 1, 1);
}

int ds4_gpu_rms_norm_plain_tensor(ds4_gpu_tensor *out,
                                  const ds4_gpu_tensor *x,
                                  uint32_t n, float eps) {
    return rms_norm_common(out, x, NULL, 0, 0, n, 1, eps, false, false, 0);
}

int ds4_gpu_rms_norm_plain_rows_tensor(ds4_gpu_tensor *out,
                                       const ds4_gpu_tensor *x,
                                       uint32_t n, uint32_t rows,
                                       float eps) {
    return rms_norm_common(out, x, NULL, 0, 0, n, rows, eps, false, false, 0);
}

int ds4_gpu_rms_norm_weight_tensor(ds4_gpu_tensor *out,
                                   const ds4_gpu_tensor *x,
                                   const void *model_map,
                                   uint64_t model_size,
                                   uint64_t weight_offset,
                                   uint32_t n, float eps) {
    return rms_norm_common(out, x, model_map, model_size, weight_offset,
                           n, 1, eps, true, false, 0);
}

int ds4_gpu_rms_norm_weight_rows_tensor(ds4_gpu_tensor *out,
                                        const ds4_gpu_tensor *x,
                                        const void *model_map,
                                        uint64_t model_size,
                                        uint64_t weight_offset,
                                        uint32_t n, uint32_t rows,
                                        float eps) {
    return rms_norm_common(out, x, model_map, model_size, weight_offset,
                           n, rows, eps, true, false, 0);
}

int ds4_gpu_rms_norm_weight_full_rows_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint32_t n, uint32_t rows, float eps) {
    return rms_norm_common(out, x, model_map, model_size, weight_offset,
                           n, rows, eps, true, true, rows);
}

int ds4_gpu_rms_norm_weight_group_rows_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint32_t n, uint32_t rows, uint32_t group_rows, float eps) {
    return rms_norm_common(out, x, model_map, model_size, weight_offset,
                           n, rows, eps, true, true, group_rows);
}

int ds4_gpu_add_rms_norm_weight_tensor(ds4_gpu_tensor *norm_out,
                                       ds4_gpu_tensor *sum_out,
                                       const ds4_gpu_tensor *a,
                                       const ds4_gpu_tensor *b,
                                       const void *model_map,
                                       uint64_t model_size,
                                       uint64_t weight_offset,
                                       uint32_t n, float eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!norm_out || !sum_out || !a || !b || n == 0) return 0;
    if (ds4_gpu_tensor_bytes(a) < n * sizeof(float) ||
        ds4_gpu_tensor_bytes(b) < n * sizeof(float) ||
        ds4_gpu_tensor_bytes(sum_out) < n * sizeof(float) ||
        ds4_gpu_tensor_bytes(norm_out) < n * sizeof(float))
        return 0;
    if (!model_map || weight_offset > model_size ||
        n * sizeof(float) > model_size - weight_offset) return 0;

    typedef struct {
        uint64_t a, b, w, sum_out, norm_out;
        uint32_t n, rows;
        float eps;
        uint32_t pad;
    } args_t;
    /* 5*8 + 4*4 + 4 + 4 = 64 B <= DS4_VK_MAX_PUSH */
    args_t args = {
        .a = ds4_vk_addr_of(a->ptr),
        .b = ds4_vk_addr_of(b->ptr),
        .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .sum_out = ds4_vk_addr_of(sum_out->ptr),
        .norm_out = ds4_vk_addr_of(norm_out->ptr),
        .n = n, .rows = 1, .eps = eps };
    if (!args.a || !args.b || !args.w || !args.sum_out || !args.norm_out)
        return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(vk_add_rms_norm_weight_spv,
                                              vk_add_rms_norm_weight_spv_len,
                                              NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args), 1, 1, 1);
}

typedef struct {
    uint64_t a, b, dst;
    uint32_t n, pad;
} ds4_vk_add_args; /* 32 B */

int ds4_gpu_add_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *a,
                       const ds4_gpu_tensor *b, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !a || !b || n == 0) return 0;
    if (ds4_gpu_tensor_bytes(a) < n * 4 || ds4_gpu_tensor_bytes(b) < n * 4 ||
        ds4_gpu_tensor_bytes(out) < n * 4) return 0;
    ds4_vk_add_args args = {
        .a = ds4_vk_addr_of(a->ptr), .b = ds4_vk_addr_of(b->ptr),
        .dst = ds4_vk_addr_of(out->ptr), .n = n };
    if (!args.a || !args.b || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(vk_add_spv, vk_add_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (n + 255) / 256, 1, 1);
}

typedef struct {
    uint64_t a, b, c, dst;
    uint32_t n, pad[3];
} ds4_vk_add3_args; /* 48 B: four 64-bit pointers + n + three std430 pad words */

int ds4_gpu_add3_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *a,
                        const ds4_gpu_tensor *b, const ds4_gpu_tensor *c,
                        uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !a || !b || !c || n == 0) return 0;
    ds4_vk_add3_args args = {
        .a = ds4_vk_addr_of(a->ptr), .b = ds4_vk_addr_of(b->ptr),
        .c = ds4_vk_addr_of(c->ptr), .dst = ds4_vk_addr_of(out->ptr),
        .n = n };
    if (!args.a || !args.b || !args.c || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(vk_add3_spv, vk_add3_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args), (n + 255) / 256, 1, 1);
}

typedef struct {
    uint64_t gate, up, dst;
    uint32_t n;
    float alpha, limit;
    uint32_t pad;
} ds4_vk_swiglu_args; /* 40 B */

int ds4_gpu_swiglu_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *gate,
                          const ds4_gpu_tensor *up, uint32_t n,
                          float clamp, float weight) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !gate || !up || n == 0) return 0;
    ds4_vk_swiglu_args args = {
        .gate = ds4_vk_addr_of(gate->ptr), .up = ds4_vk_addr_of(up->ptr),
        .dst = ds4_vk_addr_of(out->ptr), .n = n,
        .alpha = weight, .limit = clamp, .pad = 1u };
    if (!args.gate || !args.up || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(vk_swiglu_spv, vk_swiglu_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args), (n + 255) / 256, 1, 1);
}

typedef struct {
    uint64_t x, dst;
    uint32_t n;
    float scale;
} ds4_vk_qwen_hc_silu_scale_args; /* 24 B */

int ds4_gpu_qwen_hc_silu_scale_tensor(ds4_gpu_tensor *out,
                                       const ds4_gpu_tensor *x,
                                       uint32_t n, float scale) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || n == 0 ||
        ds4_gpu_tensor_bytes(x) < (uint64_t)n * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < (uint64_t)n * sizeof(float)) return 0;
    ds4_vk_qwen_hc_silu_scale_args args = {
        .x = ds4_vk_addr_of(x->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .n = n,
        .scale = scale,
    };
    if (!args.x || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(vk_qwen_hc_silu_scale_spv,
                                               vk_qwen_hc_silu_scale_spv_len,
                                               NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (n + 255u) / 256u, 1, 1);
}

typedef struct {
    uint64_t x, dst;
    uint32_t n, pad;
} ds4_vk_qwen_q8_reconstruct_args; /* 24 B */

int ds4_gpu_qwen_q8_reconstruct_tensor(ds4_gpu_tensor *out,
                                       const ds4_gpu_tensor *x,
                                       uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || n == 0 ||
        ds4_gpu_tensor_bytes(x) < (uint64_t)n * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < (uint64_t)n * sizeof(float)) return 0;
    ds4_vk_qwen_q8_reconstruct_args args = {
        .x = ds4_vk_addr_of(x->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .n = n,
        .pad = 0,
    };
    if (!args.x || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_qwen_q8_reconstruct_spv, vk_qwen_q8_reconstruct_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (n + 31u) / 32u, 1, 1);
}

typedef struct {
    uint64_t norm, up, dst;
    uint32_t n_embd, n_hc;
} ds4_vk_qwen_hc_reduce_args; /* 32 B */

int ds4_gpu_qwen_hc_reduce_tensor(ds4_gpu_tensor *out,
                                   const ds4_gpu_tensor *norm,
                                   const ds4_gpu_tensor *up,
                                   uint32_t n_embd, uint32_t n_hc) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !norm || !up || n_embd == 0 || n_hc == 0) return 0;
    const uint64_t hc_values = (uint64_t)n_embd * n_hc;
    if (hc_values > UINT64_MAX / sizeof(float) ||
        ds4_gpu_tensor_bytes(norm) < hc_values * sizeof(float) ||
        ds4_gpu_tensor_bytes(up) < hc_values * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < (uint64_t)n_embd * sizeof(float)) return 0;
    ds4_vk_qwen_hc_reduce_args args = {
        .norm = ds4_vk_addr_of(norm->ptr),
        .up = ds4_vk_addr_of(up->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .n_embd = n_embd,
        .n_hc = n_hc,
    };
    if (!args.norm || !args.up || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(vk_qwen_hc_reduce_spv,
                                               vk_qwen_hc_reduce_spv_len,
                                               NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (n_embd + 255u) / 256u, 1, 1);
}

typedef struct {
    uint64_t norm, up, dst;
    uint32_t n_embd, n_hc, n_tokens, pad;
} ds4_vk_qwen_hc_reduce_rows_args; /* 40 B */

int ds4_gpu_qwen_hc_reduce_rows_tensor(ds4_gpu_tensor *out,
                                        const ds4_gpu_tensor *norm,
                                        const ds4_gpu_tensor *up,
                                        uint32_t n_embd, uint32_t n_hc,
                                        uint32_t n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ds4_gpu_commands_active() || !out || !norm || !up || n_embd == 0 ||
        n_hc == 0 || n_tokens == 0) return 0;
    const uint64_t hc = (uint64_t)n_embd * n_hc;
    const uint64_t rows = (uint64_t)n_tokens * hc;
    if (rows > UINT64_MAX / sizeof(float) ||
        ds4_gpu_tensor_bytes(norm) < rows * sizeof(float) ||
        ds4_gpu_tensor_bytes(up) < rows * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < (uint64_t)n_tokens * n_embd * sizeof(float))
        return 0;
    ds4_vk_qwen_hc_reduce_rows_args args = {
        .norm = ds4_vk_addr_of(norm->ptr),
        .up = ds4_vk_addr_of(up->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .n_embd = n_embd,
        .n_hc = n_hc,
        .n_tokens = n_tokens,
    };
    if (!args.norm || !args.up || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_qwen_hc_reduce_rows_spv, vk_qwen_hc_reduce_rows_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (n_embd + 255u) / 256u, n_tokens, 1);
}

typedef struct {
    uint64_t residual, block, inject, dst;
    uint32_t n_embd, n_hc;
} ds4_vk_qwen_hc_combine_args; /* 40 B */

int ds4_gpu_qwen_hc_combine_tensor(ds4_gpu_tensor *out,
                                    const ds4_gpu_tensor *residual,
                                    const ds4_gpu_tensor *block,
                                    const ds4_gpu_tensor *inject,
                                    uint32_t n_embd, uint32_t n_hc) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !residual || !block || !inject ||
        n_embd == 0 || n_hc == 0) return 0;
    const uint64_t hc_values = (uint64_t)n_embd * n_hc;
    if (hc_values > UINT64_MAX / sizeof(float) ||
        ds4_gpu_tensor_bytes(residual) < hc_values * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < hc_values * sizeof(float) ||
        ds4_gpu_tensor_bytes(block) < (uint64_t)n_embd * sizeof(float) ||
        ds4_gpu_tensor_bytes(inject) < (uint64_t)n_hc * sizeof(float)) return 0;
    ds4_vk_qwen_hc_combine_args args = {
        .residual = ds4_vk_addr_of(residual->ptr),
        .block = ds4_vk_addr_of(block->ptr),
        .inject = ds4_vk_addr_of(inject->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .n_embd = n_embd,
        .n_hc = n_hc,
    };
    if (!args.residual || !args.block || !args.inject || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_qwen_hc_combine_spv, vk_qwen_hc_combine_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (uint32_t)((hc_values + 255u) / 256u), 1, 1);
}

typedef struct {
    uint64_t residual, block, inject, dst;
    uint32_t n_embd, n_hc, n_tokens, pad;
} ds4_vk_qwen_hc_combine_rows_args; /* 48 B */

int ds4_gpu_qwen_hc_combine_rows_tensor(ds4_gpu_tensor *out,
                                         const ds4_gpu_tensor *residual,
                                         const ds4_gpu_tensor *block,
                                         const ds4_gpu_tensor *inject,
                                         uint32_t n_embd, uint32_t n_hc,
                                         uint32_t n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ds4_gpu_commands_active() || !out || !residual || !block ||
        !inject || n_embd == 0 || n_hc == 0 || n_tokens == 0) return 0;
    const uint64_t hc = (uint64_t)n_embd * n_hc;
    const uint64_t total = (uint64_t)n_tokens * hc;
    if (total > UINT64_MAX / sizeof(float) ||
        ds4_gpu_tensor_bytes(residual) < total * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < total * sizeof(float) ||
        ds4_gpu_tensor_bytes(block) <
            (uint64_t)n_tokens * n_embd * sizeof(float) ||
        ds4_gpu_tensor_bytes(inject) <
            (uint64_t)n_tokens * n_hc * sizeof(float)) return 0;
    ds4_vk_qwen_hc_combine_rows_args args = {
        .residual = ds4_vk_addr_of(residual->ptr),
        .block = ds4_vk_addr_of(block->ptr),
        .inject = ds4_vk_addr_of(inject->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .n_embd = n_embd,
        .n_hc = n_hc,
        .n_tokens = n_tokens,
    };
    if (!args.residual || !args.block || !args.inject || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_qwen_hc_combine_rows_spv, vk_qwen_hc_combine_rows_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (uint32_t)((hc + 255u) / 256u), n_tokens, 1);
}

typedef struct {
    uint64_t src, q, gate;
    uint32_t n_head, head_dim, n_tok, pad;
} ds4_vk_qwen_split_q_gate_args; /* 40 B */

int ds4_gpu_qwen_split_q_gate_tensor(
        ds4_gpu_tensor *q, ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *interleaved,
        uint32_t n_head, uint32_t head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!q || !gate || !interleaved || n_head == 0 || head_dim == 0 ||
        (uint64_t)n_head * head_dim > UINT64_MAX / sizeof(float)) return 0;
    const uint64_t elements = (uint64_t)n_head * head_dim;
    if (ds4_gpu_tensor_bytes(interleaved) < 2u * elements * sizeof(float) ||
        ds4_gpu_tensor_bytes(q) < elements * sizeof(float) ||
        ds4_gpu_tensor_bytes(gate) < elements * sizeof(float)) return 0;
    ds4_vk_qwen_split_q_gate_args args = {
        .src = ds4_vk_addr_of(interleaved->ptr),
        .q = ds4_vk_addr_of(q->ptr),
        .gate = ds4_vk_addr_of(gate->ptr),
        .n_head = n_head,
        .head_dim = head_dim,
        .n_tok = 1u,
        .pad = 0u,
    };
    if (!args.src || !args.q || !args.gate) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_qwen_split_q_gate_spv, vk_qwen_split_q_gate_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (uint32_t)((elements + 255u) / 256u), 1, 1);
}

int ds4_gpu_qwen_split_q_gate_rows_tensor(
        ds4_gpu_tensor *q, ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *interleaved, uint32_t n_tokens,
        uint32_t n_head, uint32_t head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!q || !gate || !interleaved || n_tokens == 0 || n_head == 0 ||
        head_dim == 0 || (uint64_t)n_head * head_dim > UINT32_MAX ||
        n_tokens > UINT32_MAX / (n_head * head_dim)) return 0;
    const uint64_t elements = (uint64_t)n_head * head_dim;
    const uint64_t rows = (uint64_t)n_tokens * elements;
    if (ds4_gpu_tensor_bytes(interleaved) < 2u * rows * sizeof(float) ||
        ds4_gpu_tensor_bytes(q) < rows * sizeof(float) ||
        ds4_gpu_tensor_bytes(gate) < rows * sizeof(float)) return 0;
    ds4_vk_qwen_split_q_gate_args args = {
        .src = ds4_vk_addr_of(interleaved->ptr),
        .q = ds4_vk_addr_of(q->ptr),
        .gate = ds4_vk_addr_of(gate->ptr),
        .n_head = n_head,
        .head_dim = head_dim,
        .n_tok = n_tokens,
        .pad = 0u,
    };
    if (!args.src || !args.q || !args.gate) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_qwen_split_q_gate_spv, vk_qwen_split_q_gate_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (uint32_t)((elements + 255u) / 256u),
                           n_tokens, 1);
}

typedef struct {
    uint64_t value, gate, dst;
    uint32_t n, n_tok;
} ds4_vk_qwen_sigmoid_mul_args; /* 32 B */

int ds4_gpu_qwen_sigmoid_mul_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *value,
        const ds4_gpu_tensor *gate, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !value || !gate || n == 0 ||
        ds4_gpu_tensor_bytes(out) < (uint64_t)n * sizeof(float) ||
        ds4_gpu_tensor_bytes(value) < (uint64_t)n * sizeof(float) ||
        ds4_gpu_tensor_bytes(gate) < (uint64_t)n * sizeof(float)) return 0;
    ds4_vk_qwen_sigmoid_mul_args args = {
        .value = ds4_vk_addr_of(value->ptr),
        .gate = ds4_vk_addr_of(gate->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .n = n,
        .n_tok = 1u,
    };
    if (!args.value || !args.gate || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_qwen_sigmoid_mul_spv, vk_qwen_sigmoid_mul_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (n + 255u) / 256u, 1, 1);
}

int ds4_gpu_qwen_sigmoid_mul_rows_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *value,
        const ds4_gpu_tensor *gate, uint32_t n, uint32_t n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !value || !gate || n == 0 || n_tokens == 0 ||
        (uint64_t)n * n_tokens > UINT64_MAX / sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < (uint64_t)n * n_tokens * sizeof(float) ||
        ds4_gpu_tensor_bytes(value) < (uint64_t)n * n_tokens * sizeof(float) ||
        ds4_gpu_tensor_bytes(gate) < (uint64_t)n * n_tokens * sizeof(float))
        return 0;
    ds4_vk_qwen_sigmoid_mul_args args = {
        .value = ds4_vk_addr_of(value->ptr),
        .gate = ds4_vk_addr_of(gate->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .n = n,
        .n_tok = n_tokens,
    };
    if (!args.value || !args.gate || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_qwen_sigmoid_mul_spv, vk_qwen_sigmoid_mul_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (n + 255u) / 256u, n_tokens, 1);
}

typedef struct {
    uint64_t value, scalar, dst;
    uint32_t n, pad;
} ds4_vk_qwen_sigmoid_scale_args; /* 32 B */

int ds4_gpu_qwen_sigmoid_scale_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *value,
        const ds4_gpu_tensor *scalar, uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !value || !scalar || n == 0 ||
        ds4_gpu_tensor_bytes(out) < (uint64_t)n * sizeof(float) ||
        ds4_gpu_tensor_bytes(value) < (uint64_t)n * sizeof(float) ||
        ds4_gpu_tensor_bytes(scalar) < sizeof(float)) return 0;
    ds4_vk_qwen_sigmoid_scale_args args = {
        .value = ds4_vk_addr_of(value->ptr),
        .scalar = ds4_vk_addr_of(scalar->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .n = n,
    };
    if (!args.value || !args.scalar || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_qwen_sigmoid_scale_spv, vk_qwen_sigmoid_scale_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (n + 255u) / 256u, 1, 1);
}

typedef struct {
    uint64_t value, scalar, dst;
    uint32_t n, n_tokens, pad0, pad1;
} ds4_vk_qwen_sigmoid_scale_rows_args; /* 40 B */

int ds4_gpu_qwen_sigmoid_scale_rows_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *value,
        const ds4_gpu_tensor *scalar, uint32_t n, uint32_t n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ds4_gpu_commands_active() || !out || !value || !scalar || n == 0 ||
        n_tokens == 0) return 0;
    const uint64_t values = (uint64_t)n * n_tokens;
    if (values > UINT64_MAX / sizeof(float) ||
        ds4_gpu_tensor_bytes(value) < values * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < values * sizeof(float) ||
        ds4_gpu_tensor_bytes(scalar) < (uint64_t)n_tokens * sizeof(float))
        return 0;
    ds4_vk_qwen_sigmoid_scale_rows_args args = {
        .value = ds4_vk_addr_of(value->ptr),
        .scalar = ds4_vk_addr_of(scalar->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .n = n,
        .n_tokens = n_tokens,
    };
    if (!args.value || !args.scalar || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_qwen_sigmoid_scale_rows_spv,
        vk_qwen_sigmoid_scale_rows_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (n + 255u) / 256u, n_tokens, 1);
}

typedef struct {
    uint64_t key, query, value, gated, inject;
    uint32_t n_embd, n_hc;
} ds4_vk_qwen_ple_gate_mix_args; /* 48 B */

int ds4_gpu_qwen_ple_gate_mix_tensor(
        ds4_gpu_tensor *gated, ds4_gpu_tensor *inject,
        const ds4_gpu_tensor *key, const ds4_gpu_tensor *query,
        const ds4_gpu_tensor *value, uint32_t n_embd, uint32_t n_hc) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!gated || !inject || !key || !query || !value ||
        n_embd == 0 || n_hc == 0 ||
        (uint64_t)n_embd * n_hc > UINT64_MAX / sizeof(float)) return 0;
    const uint64_t hc_values = (uint64_t)n_embd * n_hc;
    if (ds4_gpu_tensor_bytes(key) < hc_values * sizeof(float) ||
        ds4_gpu_tensor_bytes(query) < hc_values * sizeof(float) ||
        ds4_gpu_tensor_bytes(value) < (uint64_t)n_embd * sizeof(float) ||
        ds4_gpu_tensor_bytes(gated) < hc_values * sizeof(float) ||
        ds4_gpu_tensor_bytes(inject) < (uint64_t)n_hc * sizeof(float)) return 0;
    ds4_vk_qwen_ple_gate_mix_args args = {
        .key = ds4_vk_addr_of(key->ptr),
        .query = ds4_vk_addr_of(query->ptr),
        .value = ds4_vk_addr_of(value->ptr),
        .gated = ds4_vk_addr_of(gated->ptr),
        .inject = ds4_vk_addr_of(inject->ptr),
        .n_embd = n_embd,
        .n_hc = n_hc,
    };
    if (!args.key || !args.query || !args.value || !args.gated ||
        !args.inject) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_qwen_ple_gate_mix_spv, vk_qwen_ple_gate_mix_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args), n_hc, 1, 1);
}

typedef struct {
    uint64_t key, query, value, gated, inject;
    uint32_t n_embd, n_hc, n_tokens, pad;
} ds4_vk_qwen_ple_gate_mix_rows_args; /* 56 B */

int ds4_gpu_qwen_ple_gate_mix_rows_tensor(
        ds4_gpu_tensor *gated, ds4_gpu_tensor *inject,
        const ds4_gpu_tensor *key, const ds4_gpu_tensor *query,
        const ds4_gpu_tensor *value, uint32_t n_embd, uint32_t n_hc,
        uint32_t n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ds4_gpu_commands_active() || !gated || !inject || !key || !query ||
        !value || n_embd == 0 || n_hc == 0 || n_tokens == 0) return 0;
    const uint64_t hc = (uint64_t)n_embd * n_hc;
    const uint64_t total = (uint64_t)n_tokens * hc;
    if (total > UINT64_MAX / sizeof(float) ||
        ds4_gpu_tensor_bytes(key) < total * sizeof(float) ||
        ds4_gpu_tensor_bytes(query) < total * sizeof(float) ||
        ds4_gpu_tensor_bytes(gated) < total * sizeof(float) ||
        ds4_gpu_tensor_bytes(value) <
            (uint64_t)n_tokens * n_embd * sizeof(float) ||
        ds4_gpu_tensor_bytes(inject) <
            (uint64_t)n_tokens * n_hc * sizeof(float)) return 0;
    ds4_vk_qwen_ple_gate_mix_rows_args args = {
        .key = ds4_vk_addr_of(key->ptr),
        .query = ds4_vk_addr_of(query->ptr),
        .value = ds4_vk_addr_of(value->ptr),
        .gated = ds4_vk_addr_of(gated->ptr),
        .inject = ds4_vk_addr_of(inject->ptr),
        .n_embd = n_embd,
        .n_hc = n_hc,
        .n_tokens = n_tokens,
    };
    if (!args.key || !args.query || !args.value || !args.gated ||
        !args.inject) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_qwen_ple_gate_mix_rows_spv,
        vk_qwen_ple_gate_mix_rows_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args), n_hc, n_tokens, 1);
}

typedef struct {
    uint64_t src, dst;
    uint32_t n;
} ds4_vk_qwen_f16_round_args; /* 24 B */

int ds4_gpu_qwen_f16_round_tensor(ds4_gpu_tensor *dst,
                                  const ds4_gpu_tensor *src,
                                  uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!dst || !src || n == 0 ||
        ds4_gpu_tensor_bytes(src) < (uint64_t)n * sizeof(float) ||
        ds4_gpu_tensor_bytes(dst) < (uint64_t)n * sizeof(float)) return 0;
    ds4_vk_qwen_f16_round_args args = {
        .src = ds4_vk_addr_of(src->ptr),
        .dst = ds4_vk_addr_of(dst->ptr),
        .n = n,
    };
    if (!args.src || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_qwen_f16_round_spv, vk_qwen_f16_round_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (n + 255u) / 256u, 1, 1);
}

typedef struct {
    uint64_t src, dst;
    uint32_t n, packed_type, n_rows, n_rows_pad;
    uint32_t gather, raw_cap, raw_start, pad2;
} ds4_vk_qwen_f32_to_packed_args; /* 48 B */

int ds4_gpu_qwen_f32_to_packed_tensor(ds4_gpu_tensor *dst,
                                      const ds4_gpu_tensor *src,
                                      uint32_t n,
                                      uint32_t packed_type) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!dst || !src || n == 0 || (n & 1u) != 0u ||
        (packed_type != 1u && packed_type != 2u) ||
        ds4_gpu_tensor_bytes(src) < (uint64_t)n * sizeof(float) ||
        ds4_gpu_tensor_bytes(dst) < (uint64_t)(n / 2u) * sizeof(uint32_t))
        return 0;
    ds4_vk_qwen_f32_to_packed_args args = {
        .src = ds4_vk_addr_of(src->ptr),
        .dst = ds4_vk_addr_of(dst->ptr),
        .n = n,
        .packed_type = packed_type,
        .n_rows = 1u,
        .n_rows_pad = 0u,
    };
    if (!args.src || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_qwen_f32_to_f16_spv, vk_qwen_f32_to_f16_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (n / 2u + 255u) / 256u, 1, 1);
}

int ds4_gpu_qwen_f32_to_packed_rows_tensor(
        ds4_gpu_tensor *dst, const ds4_gpu_tensor *src,
        uint32_t n, uint32_t n_tokens, uint32_t packed_type) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!dst || !src || n == 0 || n_tokens == 0 || (n & 1u) != 0u ||
        (packed_type != 1u && packed_type != 2u) ||
        (uint64_t)n * n_tokens > UINT64_MAX / sizeof(float) ||
        ds4_gpu_tensor_bytes(src) < (uint64_t)n * n_tokens * sizeof(float) ||
        ds4_gpu_tensor_bytes(dst) < (uint64_t)(n / 2u) * n_tokens * sizeof(uint32_t))
        return 0;
    ds4_vk_qwen_f32_to_packed_args args = {
        .src = ds4_vk_addr_of(src->ptr),
        .dst = ds4_vk_addr_of(dst->ptr),
        .n = n,
        .packed_type = packed_type,
        .n_rows = n_tokens,
        .n_rows_pad = 0u,
    };
    if (!args.src || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_qwen_f32_to_f16_spv, vk_qwen_f32_to_f16_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (n / 2u + 255u) / 256u, n_tokens, 1);
}

/* A05: rows [n_rows, n_rows_pad) of `dst` are zero-filled by the same
 * dispatch.  The coopmat attention loads whole 16-row key blocks, so the
 * padded tail has to be defined: masking the score to zero does not make
 * a NaN/Inf V row safe to multiply.  n_rows_pad == n_rows is the plain
 * conversion. */
int ds4_gpu_qwen_f32_to_packed_rows_pad_tensor(
        ds4_gpu_tensor *dst, const ds4_gpu_tensor *src,
        uint32_t n, uint32_t n_rows, uint32_t n_rows_pad,
        uint32_t packed_type) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n_rows_pad < n_rows) return 0;
    if (!dst || !src || n == 0 || n_rows == 0 || n_rows_pad == 0 ||
        (n & 1u) != 0u || (packed_type != 1u && packed_type != 2u) ||
        (uint64_t)n * n_rows > UINT64_MAX / sizeof(float) ||
        ds4_gpu_tensor_bytes(src) < (uint64_t)n * n_rows * sizeof(float) ||
        ds4_gpu_tensor_bytes(dst) < (uint64_t)(n / 2u) * n_rows_pad *
                                        sizeof(uint32_t))
        return 0;
    ds4_vk_qwen_f32_to_packed_args args = {
        .src = ds4_vk_addr_of(src->ptr),
        .dst = ds4_vk_addr_of(dst->ptr),
        .n = n,
        .packed_type = packed_type,
        .n_rows = n_rows,
        .n_rows_pad = n_rows_pad,
    };
    if (!args.src || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_qwen_f32_to_f16_spv, vk_qwen_f32_to_f16_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (n / 2u + 255u) / 256u, n_rows_pad, 1);
}

/* A03: same padded conversion, but source row r is taken from the raw
 * ring slot (raw_start + r) % raw_cap.  The coopmat kernel reads the raw
 * key axis linearly; the production raw cache wraps. */
int ds4_gpu_qwen_f32_to_packed_rows_pad_gather_tensor(
        ds4_gpu_tensor *dst, const ds4_gpu_tensor *src,
        uint32_t n, uint32_t n_rows, uint32_t n_rows_pad,
        uint32_t raw_cap, uint32_t raw_start, uint32_t packed_type) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n_rows_pad < n_rows || raw_cap == 0 || raw_cap < n_rows ||
        raw_start >= raw_cap) return 0;
    if (!dst || !src || n == 0 || n_rows == 0 ||
        (n & 1u) != 0u || (packed_type != 1u && packed_type != 2u) ||
        (uint64_t)n * raw_cap > UINT64_MAX / sizeof(float) ||
        ds4_gpu_tensor_bytes(src) < (uint64_t)n * raw_cap * sizeof(float) ||
        ds4_gpu_tensor_bytes(dst) < (uint64_t)(n / 2u) * n_rows_pad *
                                        sizeof(uint32_t))
        return 0;
    ds4_vk_qwen_f32_to_packed_args args = {
        .src = ds4_vk_addr_of(src->ptr),
        .dst = ds4_vk_addr_of(dst->ptr),
        .n = n,
        .packed_type = packed_type,
        .n_rows = n_rows,
        .n_rows_pad = n_rows_pad,
        .gather = 1u,
        .raw_cap = raw_cap,
        .raw_start = raw_start,
    };
    if (!args.src || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_qwen_f32_to_f16_spv, vk_qwen_f32_to_f16_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (n / 2u + 255u) / 256u, n_rows_pad, 1);
}

int ds4_gpu_qwen_f32_to_f16_tensor(ds4_gpu_tensor *dst,
                                   const ds4_gpu_tensor *src,
                                   uint32_t n) {
    return ds4_gpu_qwen_f32_to_packed_tensor(dst, src, n, 1u);
}

/* ------------------------------------------------------------------ */
/* Qwen prefill-only cooperative-matrix experiment                    */
/* ------------------------------------------------------------------ */

typedef struct {
    uint64_t w;
    uint64_t dst;
    uint32_t n_values;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t pad;
} ds4_vk_qwen_q8_0_dequant_f16_args; /* 32 B */

int ds4_gpu_qwen_q8_0_dequant_f16_tensor(
        ds4_gpu_tensor *out_f16, const void *model_map,
        uint64_t model_size, uint64_t weight_offset,
        uint32_t in_dim, uint32_t out_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out_f16 || !model_map || in_dim == 0u || out_dim == 0u ||
        (in_dim & 31u) != 0u || in_dim > UINT32_MAX ||
        out_dim > UINT32_MAX)
        return 0;
    const uint64_t blocks_per_row = (uint64_t)in_dim / 32u;
    if (blocks_per_row > UINT64_MAX / 34u ||
        (uint64_t)out_dim > UINT64_MAX / (blocks_per_row * 34u))
        return 0;
    const uint64_t weight_bytes =
        (uint64_t)out_dim * blocks_per_row * 34u;
    const uint64_t values = (uint64_t)in_dim * out_dim;
    if (weight_offset > model_size ||
        weight_bytes > model_size - weight_offset ||
        values > UINT64_MAX / sizeof(uint16_t) ||
        ds4_gpu_tensor_bytes(out_f16) < values * sizeof(uint16_t))
        return 0;
    const VkDeviceAddress wa = ds4_vk_addr_of(
        (const char *)model_map + weight_offset);
    const VkDeviceAddress da = ds4_vk_addr_of(out_f16->ptr);
    if (!wa || !da || values > UINT32_MAX)
        return 0;
    ds4_vk_qwen_q8_0_dequant_f16_args args = {
        .w = wa, .dst = da, .n_values = (uint32_t)values,
        .in_dim = in_dim, .out_dim = out_dim,
    };
    VkPipeline pipeline = ds4_vk_pipeline_get_named(
        vk_qwen_q8_0_dequant_f16_spv,
        vk_qwen_q8_0_dequant_f16_spv_len, NULL,
        "qwen_wmma_q8_0_dequant_f16");
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           ((uint32_t)values + 31u) / 32u, 1u, 1u);
}

typedef struct {
    uint64_t a;
    uint64_t b;
    uint64_t c;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t mp;
    uint32_t np;
    uint32_t kp;
} ds4_vk_qwen_wmma_f16_args; /* 48 B */

int ds4_gpu_qwen_wmma_f16_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *weight_f16,
        const ds4_gpu_tensor *input_f16, uint32_t in_dim,
        uint32_t out_dim, uint32_t n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    /* This is intentionally a prefill tile API.  In particular, it never
     * pads a one-token decode/matvec into a fake 16-row WMMA operation. */
    if (!out || !weight_f16 || !input_f16 || in_dim == 0u ||
        out_dim == 0u || n_tok == 0u || (in_dim & 15u) != 0u ||
        (out_dim & 15u) != 0u || (n_tok & 15u) != 0u)
        return 0;
    const uint64_t weight_values = (uint64_t)in_dim * out_dim;
    const uint64_t input_values = (uint64_t)in_dim * n_tok;
    const uint64_t output_values = (uint64_t)out_dim * n_tok;
    if (weight_values > UINT64_MAX / sizeof(uint16_t) ||
        input_values > UINT64_MAX / sizeof(uint16_t) ||
        output_values > UINT64_MAX / sizeof(float) ||
        ds4_gpu_tensor_bytes(weight_f16) < weight_values * sizeof(uint16_t) ||
        ds4_gpu_tensor_bytes(input_f16) < input_values * sizeof(uint16_t) ||
        ds4_gpu_tensor_bytes(out) < output_values * sizeof(float))
        return 0;
    ds4_vk_qwen_wmma_f16_args args = {
        .a = ds4_vk_addr_of(input_f16->ptr),
        .b = ds4_vk_addr_of(weight_f16->ptr),
        .c = ds4_vk_addr_of(out->ptr),
        .m = n_tok, .n = out_dim, .k = in_dim,
        .mp = n_tok, .np = out_dim, .kp = in_dim,
    };
    if (!args.a || !args.b || !args.c) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get_named(
        vk_qwen_wmma_coopmat_spv, vk_qwen_wmma_coopmat_spv_len,
        NULL, "qwen_wmma_coopmat");
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           out_dim / 16u, n_tok / 16u, 1u);
}

typedef struct {
    uint64_t a;
    uint64_t b;
    uint64_t b_scale;
    uint64_t dst;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t mp;
    uint32_t np;
    uint32_t kp;
    uint32_t blocks;
} ds4_vk_qwen_int8_wmma_q8_args; /* 64 B including ABI tail padding */

static void ds4_vk_qwen_int8_wmma_q8_cache_cleanup(void) {
    ds4_qwen_int8_wmma_q8_cache_entry *entry =
        g_qwen_int8_wmma_q8_cache;
    while (entry) {
        ds4_qwen_int8_wmma_q8_cache_entry *next = entry->next;
        /* The spans are released together by ds4_vk_spans_release() after
         * this metadata is discarded.  Do not release them here while a
         * caller may still be draining the Vulkan timeline. */
        free(entry);
        entry = next;
    }
    g_qwen_int8_wmma_q8_cache = NULL;
    g_qwen_int8_wmma_q8_cache_bytes = 0;
    g_qwen_int8_wmma_q8_cache_entries = 0;
}

static ds4_qwen_int8_wmma_q8_cache_entry *
ds4_vk_qwen_int8_wmma_q8_cache_get(
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint32_t in_dim, uint32_t out_dim) {
    const uint32_t blocks = in_dim / 32u;
    const uint32_t np = (out_dim + 15u) & ~15u;
    for (ds4_qwen_int8_wmma_q8_cache_entry *entry =
             g_qwen_int8_wmma_q8_cache; entry; entry = entry->next) {
        if (entry->model_map == model_map &&
            entry->weight_offset == weight_offset &&
            entry->in_dim == in_dim && entry->out_dim == out_dim)
            return entry;
    }

    if (blocks == 0u || np < out_dim ||
        (uint64_t)blocks * 34u > UINT64_MAX / out_dim)
        return NULL;
    const uint64_t weight_bytes = (uint64_t)out_dim * blocks * 34u;
    if (weight_offset > model_size || weight_bytes > model_size - weight_offset)
        return NULL;
    const uint64_t b_bytes = (uint64_t)in_dim * np;
    const uint64_t b_scale_bytes =
        (uint64_t)out_dim * blocks * sizeof(uint16_t);
    if (b_bytes == 0u || b_scale_bytes == 0u)
        return NULL;

    ds4_qwen_int8_wmma_q8_cache_entry *entry = calloc(1, sizeof(*entry));
    if (!entry) return NULL;
    const double t0 = ds4_vk_tp_now_ms();
    if (!ds4_vk_span_alloc(&entry->b_host, b_bytes, false) ||
        !ds4_vk_span_alloc(&entry->b_scale_host, b_scale_bytes, false)) {
        if (entry->b_host) ds4_vk_span_release(entry->b_host);
        if (entry->b_scale_host) ds4_vk_span_release(entry->b_scale_host);
        free(entry);
        return NULL;
    }
    memset(entry->b_host, 0, (size_t)b_bytes);
    const uint8_t *src = (const uint8_t *)model_map + weight_offset;
    int8_t *b = (int8_t *)entry->b_host;
    uint16_t *scales = (uint16_t *)entry->b_scale_host;
    for (uint32_t row = 0; row < out_dim; row++) {
        for (uint32_t block = 0; block < blocks; block++) {
            const uint8_t *qb = src +
                ((uint64_t)row * blocks + block) * 34u;
            uint16_t d;
            memcpy(&d, qb, sizeof(d));
            scales[(uint64_t)row * blocks + block] = d;
            for (uint32_t lane = 0; lane < 32u; lane++)
                b[((uint64_t)(block * 32u + lane) * np) + row] =
                    (int8_t)qb[2u + lane];
        }
    }
    ds4_vk_note_host_write();
    entry->model_map = model_map;
    entry->weight_offset = weight_offset;
    entry->in_dim = in_dim;
    entry->out_dim = out_dim;
    entry->blocks = blocks;
    entry->np = np;
    entry->b_bytes = b_bytes;
    entry->b_scale_bytes = b_scale_bytes;
    entry->pack_ms = ds4_vk_tp_now_ms() - t0;
    entry->next = g_qwen_int8_wmma_q8_cache;
    g_qwen_int8_wmma_q8_cache = entry;
    g_qwen_int8_wmma_q8_cache_entries++;
    g_qwen_int8_wmma_q8_cache_bytes += b_bytes + b_scale_bytes;
    fprintf(stderr,
            "ds4: Qwen INT8-WMMA Q8_0 weight repack: K=%u N=%u "
            "bytes=%llu (%.2f MiB) pack_ms=%.3f cache_entries=%u "
            "cache_total=%.2f MiB\n",
            in_dim, out_dim, (unsigned long long)(b_bytes + b_scale_bytes),
            (double)(b_bytes + b_scale_bytes) / (1024.0 * 1024.0),
            entry->pack_ms, g_qwen_int8_wmma_q8_cache_entries,
            (double)g_qwen_int8_wmma_q8_cache_bytes /
                (1024.0 * 1024.0));
    return entry;
}

/* Qwen prefill-only Q8_0-native cooperative matrix multiply.  The activation
 * remains canonical Q8_0 blocks; the shader stages only 16x16 byte tiles in
 * LDS, uses two INT8 K=16 WMMA products per 32-value block, and applies the
 * block scales in FP32.  Decode callers are rejected by the M alignment gate. */
static int ds4_gpu_qwen_int8_wmma_q8_0_tensor_ex(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint32_t in_dim, uint32_t out_dim,
        const ds4_gpu_tensor *activation_q8, uint32_t n_tok,
        bool compat) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !activation_q8 || !model_map || in_dim == 0u ||
        out_dim == 0u || n_tok == 0u || (in_dim & 31u) != 0u ||
        (out_dim & 15u) != 0u || (n_tok & 15u) != 0u ||
        in_dim > UINT32_MAX || out_dim > UINT32_MAX)
        return 0;
    const uint32_t blocks = in_dim / 32u;
    const uint64_t activation_bytes = (uint64_t)n_tok * blocks * 34u;
    const uint64_t output_bytes = (uint64_t)n_tok * out_dim * sizeof(float);
    if (blocks == 0u || activation_bytes / (blocks * 34u) != n_tok ||
        output_bytes / sizeof(float) != (uint64_t)n_tok * out_dim ||
        activation_bytes > ds4_gpu_tensor_bytes(activation_q8) ||
        output_bytes > ds4_gpu_tensor_bytes(out))
        return 0;
    ds4_qwen_int8_wmma_q8_cache_entry *entry =
        ds4_vk_qwen_int8_wmma_q8_cache_get(
            model_map, model_size, weight_offset, in_dim, out_dim);
    if (!entry) return 0;
    ds4_vk_qwen_int8_wmma_q8_args args = {
        .a = ds4_vk_addr_of(activation_q8->ptr),
        .b = ds4_vk_addr_of(entry->b_host),
        .b_scale = ds4_vk_addr_of(entry->b_scale_host),
        .dst = ds4_vk_addr_of(out->ptr),
        .m = n_tok, .n = out_dim, .k = in_dim,
        .mp = n_tok, .np = entry->np, .kp = in_dim,
        .blocks = blocks,
    };
    if (!args.a || !args.b || !args.b_scale || !args.dst) return 0;
    VkPipeline pipeline = compat
        ? ds4_vk_pipeline_get_named(
              vk_qwen_int8_wmma_fused_q8_compat_spv,
              vk_qwen_int8_wmma_fused_q8_compat_spv_len, NULL,
              "qwen_int8_wmma_fused_q8_compat")
        : ds4_vk_pipeline_get_named(
              vk_qwen_int8_wmma_fused_q8_spv,
              vk_qwen_int8_wmma_fused_q8_spv_len, NULL,
              "qwen_int8_wmma_fused_q8");
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           out_dim / 16u, n_tok / 16u, 1u);
}

int ds4_gpu_qwen_int8_wmma_q8_0_tensor(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint32_t in_dim, uint32_t out_dim,
        const ds4_gpu_tensor *activation_q8, uint32_t n_tok) {
    return ds4_gpu_qwen_int8_wmma_q8_0_tensor_ex(
        out, model_map, model_size, weight_offset, in_dim, out_dim,
        activation_q8, n_tok, false);
}

int ds4_gpu_qwen_int8_wmma_q8_0_compat_tensor(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint32_t in_dim, uint32_t out_dim,
        const ds4_gpu_tensor *activation_q8, uint32_t n_tok) {
    return ds4_gpu_qwen_int8_wmma_q8_0_tensor_ex(
        out, model_map, model_size, weight_offset, in_dim, out_dim,
        activation_q8, n_tok, true);
}

typedef struct {
    uint64_t x;
    uint64_t b;
    uint64_t scale;
    uint64_t d;
    uint64_t dst;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t np;
    uint32_t blocks;
} ds4_vk_qwen_int8_wmma_q6_args; /* 64 B including ABI tail padding */

static void ds4_vk_qwen_int8_wmma_q6_cache_cleanup(void) {
    ds4_qwen_int8_wmma_q6_cache_entry *entry =
        g_qwen_int8_wmma_q6_cache;
    while (entry) {
        ds4_qwen_int8_wmma_q6_cache_entry *next = entry->next;
        /* Spans are drained after this metadata, just like the Q8 cache. */
        free(entry);
        entry = next;
    }
    g_qwen_int8_wmma_q6_cache = NULL;
    g_qwen_int8_wmma_q6_cache_bytes = 0;
    g_qwen_int8_wmma_q6_cache_entries = 0;
}

static ds4_qwen_int8_wmma_q6_cache_entry *
ds4_vk_qwen_int8_wmma_q6_cache_get(
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint32_t in_dim, uint32_t out_dim) {
    if (in_dim == 0u || out_dim == 0u || (in_dim & 255u) != 0u ||
        out_dim > UINT32_MAX - 15u)
        return NULL;
    const uint32_t blocks = in_dim / 256u;
    const uint32_t np = (out_dim + 15u) & ~15u;
    for (ds4_qwen_int8_wmma_q6_cache_entry *entry =
             g_qwen_int8_wmma_q6_cache; entry; entry = entry->next) {
        if (entry->model_map == model_map &&
            entry->weight_offset == weight_offset &&
            entry->in_dim == in_dim && entry->out_dim == out_dim)
            return entry;
    }

    if (blocks == 0u || np < out_dim ||
        (uint64_t)out_dim > UINT64_MAX / ((uint64_t)blocks * 210u))
        return NULL;
    const uint64_t weight_bytes = (uint64_t)out_dim * blocks * 210u;
    if (weight_offset > model_size ||
        weight_bytes > model_size - weight_offset)
        return NULL;
    if ((uint64_t)in_dim > UINT64_MAX / np)
        return NULL;
    const uint64_t b_bytes = (uint64_t)in_dim * np;
    if ((uint64_t)out_dim > UINT64_MAX / ((uint64_t)blocks * 16u))
        return NULL;
    const uint64_t scale_bytes = (uint64_t)out_dim * blocks * 16u;
    const uint64_t d_bytes = (uint64_t)out_dim * blocks * sizeof(uint16_t);
    if (b_bytes == 0u || scale_bytes == 0u || d_bytes == 0u)
        return NULL;

    ds4_qwen_int8_wmma_q6_cache_entry *entry = calloc(1, sizeof(*entry));
    if (!entry) return NULL;
    const double t0 = ds4_vk_tp_now_ms();
    if (!ds4_vk_span_alloc(&entry->b_host, b_bytes, false) ||
        !ds4_vk_span_alloc(&entry->scale_host, scale_bytes, false) ||
        !ds4_vk_span_alloc(&entry->d_host, d_bytes, false)) {
        if (entry->b_host) ds4_vk_span_release(entry->b_host);
        if (entry->scale_host) ds4_vk_span_release(entry->scale_host);
        if (entry->d_host) ds4_vk_span_release(entry->d_host);
        free(entry);
        return NULL;
    }

    memset(entry->b_host, 0, (size_t)b_bytes);
    memset(entry->scale_host, 0, (size_t)scale_bytes);
    memset(entry->d_host, 0, (size_t)d_bytes);
    const uint8_t *src = (const uint8_t *)model_map + weight_offset;
    int8_t *b = (int8_t *)entry->b_host;
    int8_t *scales = (int8_t *)entry->scale_host;
    uint16_t *d = (uint16_t *)entry->d_host;
    for (uint32_t row = 0; row < out_dim; row++) {
        for (uint32_t block = 0; block < blocks; block++) {
            const uint8_t *qb = src +
                ((uint64_t)row * blocks + block) * 210u;
            memcpy(&d[(uint64_t)row * blocks + block], qb + 208u,
                   sizeof(uint16_t));
            memcpy(&scales[((uint64_t)row * blocks + block) * 16u],
                   qb + 192u, 16u);
            for (uint32_t index = 0; index < 256u; index++) {
                const uint32_t half = index / 128u;
                const uint32_t within = index & 127u;
                const uint32_t quarter = within / 32u;
                const uint32_t pos = within & 31u;
                const uint32_t ql_base = half * 64u +
                                         (quarter & 1u) * 32u;
                const uint32_t low = quarter < 2u
                    ? (qb[ql_base + pos] & 15u)
                    : (qb[ql_base + pos] >> 4u);
                const uint32_t high =
                    (qb[128u + half * 32u + pos] >> (quarter * 2u)) & 3u;
                const int8_t q = (int8_t)((low | (high << 4u)) - 32u);
                b[((uint64_t)(block * 256u + index) * np) + row] = q;
            }
        }
    }
    ds4_vk_note_host_write();
    entry->model_map = model_map;
    entry->weight_offset = weight_offset;
    entry->in_dim = in_dim;
    entry->out_dim = out_dim;
    entry->blocks = blocks;
    entry->np = np;
    entry->b_bytes = b_bytes;
    entry->scale_bytes = scale_bytes;
    entry->d_bytes = d_bytes;
    entry->pack_ms = ds4_vk_tp_now_ms() - t0;
    entry->next = g_qwen_int8_wmma_q6_cache;
    g_qwen_int8_wmma_q6_cache = entry;
    g_qwen_int8_wmma_q6_cache_entries++;
    g_qwen_int8_wmma_q6_cache_bytes += b_bytes + scale_bytes + d_bytes;
    fprintf(stderr,
            "ds4: Qwen INT8-WMMA Q6_K weight repack: K=%u N=%u "
            "bytes=%llu (%.2f MiB; source=%.2f MiB) pack_ms=%.3f "
            "cache_entries=%u cache_total=%.2f MiB\n",
            in_dim, out_dim,
            (unsigned long long)(b_bytes + scale_bytes + d_bytes),
            (double)(b_bytes + scale_bytes + d_bytes) / (1024.0 * 1024.0),
            (double)weight_bytes / (1024.0 * 1024.0), entry->pack_ms,
            g_qwen_int8_wmma_q6_cache_entries,
            (double)g_qwen_int8_wmma_q6_cache_bytes / (1024.0 * 1024.0));
    return entry;
}

/* Prepare one persistent Q6_K integer tile without recording a dispatch.
 * Qwen engine_open uses this hook to keep the format adapter and its host
 * upload outside the first timed prefill. */
int ds4_gpu_qwen_int8_wmma_q6_k_q8_k_prepare(
        const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint32_t in_dim, uint32_t out_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return ds4_vk_qwen_int8_wmma_q6_cache_get(
               model_map, model_size, weight_offset, in_dim, out_dim) != NULL;
}

/* Qwen prefill-only Q6_K-native cooperative matrix multiply.  The Q6 byte
 * artifact is decoded once into an integer [K][N] tile and its original
 * per-16-value scales remain separate.  Decode/single-token calls are
 * rejected by the M alignment gate and therefore retain the production path. */
int ds4_gpu_qwen_int8_wmma_q6_k_q8_k_tensor(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint32_t in_dim, uint32_t out_dim,
        const ds4_gpu_tensor *activation_q8_k, uint32_t n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !activation_q8_k || !model_map || in_dim == 0u ||
        out_dim == 0u || n_tok == 0u || (in_dim & 255u) != 0u ||
        (out_dim & 15u) != 0u || (n_tok & 15u) != 0u ||
        in_dim > UINT32_MAX || out_dim > UINT32_MAX)
        return 0;
    const uint32_t blocks = in_dim / 256u;
    const uint64_t x_bytes = (uint64_t)n_tok * blocks * 292u;
    const uint64_t output_bytes = (uint64_t)n_tok * out_dim * sizeof(float);
    if (blocks == 0u || x_bytes / (blocks * 292u) != n_tok ||
        output_bytes / sizeof(float) != (uint64_t)n_tok * out_dim ||
        x_bytes > ds4_gpu_tensor_bytes(activation_q8_k) ||
        output_bytes > ds4_gpu_tensor_bytes(out))
        return 0;
    ds4_qwen_int8_wmma_q6_cache_entry *entry =
        ds4_vk_qwen_int8_wmma_q6_cache_get(
            model_map, model_size, weight_offset, in_dim, out_dim);
    if (!entry) return 0;
    ds4_vk_qwen_int8_wmma_q6_args args = {
        .x = ds4_vk_addr_of(activation_q8_k->ptr),
        .b = ds4_vk_addr_of(entry->b_host),
        .scale = ds4_vk_addr_of(entry->scale_host),
        .d = ds4_vk_addr_of(entry->d_host),
        .dst = ds4_vk_addr_of(out->ptr),
        .m = n_tok,
        .n = out_dim,
        .k = in_dim,
        .np = entry->np,
        .blocks = blocks,
    };
    if (!args.x || !args.b || !args.scale || !args.d || !args.dst)
        return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get_named(
        vk_qwen_int8_wmma_fused_q6_k_q8_k_spv,
        vk_qwen_int8_wmma_fused_q6_k_q8_k_spv_len, NULL,
        "qwen_int8_wmma_fused_q6_k_q8_k");
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           out_dim / 16u, n_tok / 16u, 1u);
}

typedef struct {
    uint64_t x, b, scale, minv, d, dmin, dst;
    uint32_t m, n, k, np, blocks;
} ds4_vk_qwen_int8_wmma_q5_args;

static void ds4_vk_qwen_int8_wmma_q5_cache_cleanup(void) {
    ds4_qwen_int8_wmma_q5_cache_entry *entry = g_qwen_int8_wmma_q5_cache;
    while (entry) {
        ds4_qwen_int8_wmma_q5_cache_entry *next = entry->next;
        free(entry);
        entry = next;
    }
    g_qwen_int8_wmma_q5_cache = NULL;
    g_qwen_int8_wmma_q5_cache_bytes = 0;
    g_qwen_int8_wmma_q5_cache_entries = 0;
}

static void ds4_vk_q5_scale_min(const uint8_t *s, uint32_t group,
                                uint8_t *scale, uint8_t *minv) {
    if (group < 4u) {
        *scale = s[group] & 63u;
        *minv = s[group + 4u] & 63u;
    } else {
        *scale = (s[group + 4u] & 15u) | ((s[group - 4u] >> 6u) << 4u);
        *minv = (s[group + 4u] >> 4u) | ((s[group] >> 6u) << 4u);
    }
}

static ds4_qwen_int8_wmma_q5_cache_entry *
ds4_vk_qwen_int8_wmma_q5_cache_get(const void *model_map,
        uint64_t model_size, uint64_t weight_offset,
        uint32_t in_dim, uint32_t out_dim) {
    if (!model_map || !in_dim || !out_dim || (in_dim & 255u) ||
        (out_dim & 15u)) return NULL;
    const uint32_t blocks = in_dim / 256u;
    const uint32_t np = out_dim;
    for (ds4_qwen_int8_wmma_q5_cache_entry *e = g_qwen_int8_wmma_q5_cache;
         e; e = e->next)
        if (e->model_map == model_map && e->weight_offset == weight_offset &&
            e->in_dim == in_dim && e->out_dim == out_dim) return e;
    const uint64_t source_bytes = (uint64_t)out_dim * blocks * 176u;
    const uint64_t b_bytes = (uint64_t)in_dim * np;
    const uint64_t meta_bytes = (uint64_t)out_dim * blocks * 8u;
    const uint64_t d_bytes = (uint64_t)out_dim * blocks * 2u;
    if (weight_offset > model_size || source_bytes > model_size - weight_offset)
        return NULL;
    ds4_qwen_int8_wmma_q5_cache_entry *e = calloc(1, sizeof(*e));
    if (!e) return NULL;
    const double t0 = ds4_vk_tp_now_ms();
    if (!ds4_vk_span_alloc(&e->b_host, b_bytes, false) ||
        !ds4_vk_span_alloc(&e->scale_host, meta_bytes, false) ||
        !ds4_vk_span_alloc(&e->min_host, meta_bytes, false) ||
        !ds4_vk_span_alloc(&e->d_host, d_bytes, false) ||
        !ds4_vk_span_alloc(&e->dmin_host, d_bytes, false)) {
        if (e->b_host) ds4_vk_span_release(e->b_host);
        if (e->scale_host) ds4_vk_span_release(e->scale_host);
        if (e->min_host) ds4_vk_span_release(e->min_host);
        if (e->d_host) ds4_vk_span_release(e->d_host);
        if (e->dmin_host) ds4_vk_span_release(e->dmin_host);
        free(e); return NULL;
    }
    memset(e->b_host, 0, (size_t)b_bytes);
    const uint8_t *src = (const uint8_t *)model_map + weight_offset;
    uint8_t *b = e->b_host, *sc = e->scale_host, *mn = e->min_host;
    uint16_t *d = e->d_host, *dm = e->dmin_host;
    for (uint32_t row = 0; row < out_dim; row++) {
        for (uint32_t block = 0; block < blocks; block++) {
            const uint8_t *qb = src + ((uint64_t)row * blocks + block) * 176u;
            memcpy(&d[(uint64_t)row * blocks + block], qb, 2u);
            memcpy(&dm[(uint64_t)row * blocks + block], qb + 2u, 2u);
            for (uint32_t group = 0; group < 8u; group++) {
                const uint64_t mi = ((uint64_t)row * blocks + block) * 8u + group;
                ds4_vk_q5_scale_min(qb + 4u, group, &sc[mi], &mn[mi]);
                const uint32_t ql_base = (group >> 1u) * 32u;
                const uint32_t shift = (group & 1u) * 4u;
                for (uint32_t j = 0; j < 32u; j++) {
                    const uint8_t q = ((qb[48u + ql_base + j] >> shift) & 15u) |
                                      (((qb[16u + j] >> group) & 1u) << 4u);
                    const uint32_t k = block * 256u + group * 32u + j;
                    b[(uint64_t)k * np + row] = q;
                }
            }
        }
    }
    ds4_vk_note_host_write();
    e->model_map = model_map; e->weight_offset = weight_offset;
    e->in_dim = in_dim; e->out_dim = out_dim; e->blocks = blocks; e->np = np;
    e->b_bytes = b_bytes; e->meta_bytes = meta_bytes; e->d_bytes = d_bytes;
    e->pack_ms = ds4_vk_tp_now_ms() - t0;
    e->next = g_qwen_int8_wmma_q5_cache; g_qwen_int8_wmma_q5_cache = e;
    g_qwen_int8_wmma_q5_cache_entries++;
    g_qwen_int8_wmma_q5_cache_bytes += b_bytes + 2u * meta_bytes + 2u * d_bytes;
    fprintf(stderr, "ds4: Qwen INT8-WMMA Q5_K weight repack: K=%u N=%u "
            "bytes=%llu (%.2f MiB; source=%.2f MiB) pack_ms=%.3f "
            "cache_entries=%u cache_total=%.2f MiB\n", in_dim, out_dim,
            (unsigned long long)(b_bytes + 2u * meta_bytes + 2u * d_bytes),
            (double)(b_bytes + 2u * meta_bytes + 2u * d_bytes)/(1024.0*1024.0),
            (double)source_bytes/(1024.0*1024.0), e->pack_ms,
            g_qwen_int8_wmma_q5_cache_entries,
            (double)g_qwen_int8_wmma_q5_cache_bytes/(1024.0*1024.0));
    return e;
}

int ds4_gpu_qwen_int8_wmma_q5_k_q8_k_prepare(const void *model_map,
        uint64_t model_size, uint64_t weight_offset,
        uint32_t in_dim, uint32_t out_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return ds4_vk_qwen_int8_wmma_q5_cache_get(model_map, model_size,
               weight_offset, in_dim, out_dim) != NULL;
}

int ds4_gpu_qwen_int8_wmma_q5_k_q8_k_tensor(ds4_gpu_tensor *out,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint32_t in_dim, uint32_t out_dim,
        const ds4_gpu_tensor *activation_q8_k, uint32_t n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !activation_q8_k || !model_map || !in_dim || !out_dim ||
        !n_tok || (in_dim & 255u) || (out_dim & 15u) || (n_tok & 15u)) return 0;
    const uint32_t blocks = in_dim / 256u;
    if ((uint64_t)n_tok * blocks * 292u > ds4_gpu_tensor_bytes(activation_q8_k) ||
        (uint64_t)n_tok * out_dim * 4u > ds4_gpu_tensor_bytes(out)) return 0;
    ds4_qwen_int8_wmma_q5_cache_entry *e =
        ds4_vk_qwen_int8_wmma_q5_cache_get(model_map, model_size,
            weight_offset, in_dim, out_dim);
    if (!e) return 0;
    ds4_vk_qwen_int8_wmma_q5_args args = {
        .x=ds4_vk_addr_of(activation_q8_k->ptr), .b=ds4_vk_addr_of(e->b_host),
        .scale=ds4_vk_addr_of(e->scale_host), .minv=ds4_vk_addr_of(e->min_host),
        .d=ds4_vk_addr_of(e->d_host), .dmin=ds4_vk_addr_of(e->dmin_host),
        .dst=ds4_vk_addr_of(out->ptr), .m=n_tok, .n=out_dim, .k=in_dim,
        .np=e->np, .blocks=blocks };
    if (!args.x || !args.b || !args.scale || !args.minv || !args.d ||
        !args.dmin || !args.dst) return 0;
    VkPipeline p = ds4_vk_pipeline_get_named(
        vk_qwen_int8_wmma_fused_q5_k_q8_k_spv,
        vk_qwen_int8_wmma_fused_q5_k_q8_k_spv_len, NULL,
        "qwen_int8_wmma_fused_q5_k_q8_k");
    /* Barrier-reduced Q5 WMMA variant (AUDIT-2026-09-12 P0 follow-up).
     * Same arithmetic; the group results stay in the coopmat accumulator
     * instead of round-tripping through shared memory per K=16 partial. */
    const char *v2_env = getenv("DS4_QWEN_WMMA_Q5_V2");
    const bool v2 = v2_env && v2_env[0] && strcmp(v2_env, "0") != 0 &&
                    strcasecmp(v2_env, "false") != 0 &&
                    strcasecmp(v2_env, "off") != 0;
    if (v2) {
        VkPipeline p2 = ds4_vk_pipeline_get_named(
            vk_qwen_int8_wmma_fused_q5_k_q8_k_v2_spv,
            vk_qwen_int8_wmma_fused_q5_k_q8_k_v2_spv_len, NULL,
            "qwen_int8_wmma_fused_q5_k_q8_k_v2");
        if (p2) {
            static bool reported_q5_wmma_v2;
            if (!reported_q5_wmma_v2) {
                fprintf(stderr,
                        "ds4: Qwen Q5_K x Q8_K INT8-WMMA v2 (barrier-reduced) "
                        "selected\n");
                reported_q5_wmma_v2 = true;
            }
            p = p2;
        }
    }
    return p && ds4_vk_dispatch(p, &args, sizeof(args),
                                out_dim/16u, n_tok/16u, 1u);
}

typedef struct {
    uint64_t q, k, v, decay, beta, state, core, qk_dot;
    uint32_t qk_heads, value_heads, key_dim, value_dim, n_tokens;
    float eps;
    uint32_t head_base, head_stride, qk_head_base;
} ds4_vk_qwen_gdn_shard_args; /* 100 B + 4 B padding */

/* P2 direct-prefix extension: optional state_out plus B_1..B_{M-1} snapshot
 * pointers for the dedicated vk_gdn_recurrence_snap pipeline. */
typedef struct {
    uint64_t state_out;
    uint64_t snaps[4];
    uint32_t n_snaps;
    uint32_t pad;
} ds4_vk_qwen_gdn_snap_tail; /* appended after the shard args */

typedef struct {
    uint64_t q, k, v, decay, beta, state, core, qk_dot;
    uint32_t qk_heads, value_heads, key_dim, value_dim, n_tokens;
    float eps;
    uint64_t state_out;
    uint64_t snaps[4];
} ds4_vk_qwen_gdn_snap_args; /* 128 B (DS4_VK_MAX_PUSH) */

typedef struct {
    uint64_t z, norm, core, dst;
    uint32_t qk_heads, value_heads, key_dim, value_dim, n_tokens;
    float eps;
    uint32_t head_base, head_stride;
} ds4_vk_qwen_gdn_rms_args; /* 64 B */

typedef struct {
    uint64_t q, k, qk_dot;
    uint32_t qk_heads, key_dim, n_tokens;
    float eps;
} ds4_vk_qwen_gdn_prepass_args; /* 40 B */

/* Fase 3 (audit llama.cpp 2026-09-02): column-shard recurrence. The state
 * tensor is TRANSPOSED (column-major per head: [head][col][row]); the
 * bridge/tests transpose at the CPU edges. Three dispatches per call:
 * norm prepass (in-place q/k normalize + qk_dot), the column shard kernel
 * (state 1R+1W total, registers across the token loop), and the RMS/gate
 * epilogue. */
static ds4_gpu_tensor *g_gdn_core_scratch;
static ds4_gpu_tensor *g_gdn_qkdot_scratch;

static bool gdn_fase3_common(
        ds4_gpu_tensor *out, ds4_gpu_tensor *state,
        const ds4_gpu_tensor *q, const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v, const ds4_gpu_tensor *decay,
        const ds4_gpu_tensor *beta, const ds4_gpu_tensor *z,
        const void *model_map, uint64_t model_size, uint64_t norm_offset,
        uint32_t n_tokens, uint32_t qk_heads, uint32_t value_heads,
        uint32_t key_dim, uint32_t value_dim, float eps,
        bool col4_path, const ds4_vk_qwen_gdn_snap_args *snap,
        uint32_t head_base, uint32_t head_stride, uint32_t qk_head_base) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !state || !q || !k || !v || !decay || !beta || !z ||
        !model_map || n_tokens == 0 || n_tokens > 4096u || qk_heads == 0 ||
        value_heads == 0 || qk_heads > 256u || value_heads > 256u ||
        (value_heads % qk_heads != 0 && head_stride == 0u &&
         head_base == 0u && qk_head_base == 0u) ||
        key_dim == 0 || value_dim == 0 ||
        key_dim != value_dim || key_dim > 128u || value_dim > 128u ||
        !isfinite(eps) || eps < 0.0f)
        return 0;

    /* TP dense split: the buffers stay full-width, so the core scratch and
     * the row strides follow head_stride (0 = compact window). */
    const uint32_t row_heads = head_stride != 0u ? head_stride : value_heads;
    const uint64_t q_elements = (uint64_t)qk_heads * key_dim;
    const uint64_t value_elements = (uint64_t)value_heads * value_dim;
    if (value_elements > UINT64_MAX / key_dim) return 0;
    const uint64_t state_elements = value_elements * key_dim;
    if ((uint64_t)n_tokens > UINT64_MAX / q_elements ||
        (uint64_t)n_tokens > UINT64_MAX / value_elements ||
        (uint64_t)n_tokens > UINT64_MAX / row_heads ||
        (uint64_t)value_dim * sizeof(float) > model_size - norm_offset ||
        norm_offset > model_size ||
        (uint64_t)n_tokens * q_elements > UINT64_MAX / sizeof(float) ||
        (uint64_t)n_tokens * value_elements > UINT64_MAX / sizeof(float) ||
        (uint64_t)n_tokens * row_heads > UINT64_MAX / sizeof(float) ||
        state_elements > UINT64_MAX / sizeof(float) ||
        ds4_gpu_tensor_bytes(q) <
            (uint64_t)n_tokens * q_elements * sizeof(float) ||
        ds4_gpu_tensor_bytes(k) <
            (uint64_t)n_tokens * q_elements * sizeof(float) ||
        ds4_gpu_tensor_bytes(v) <
            (uint64_t)n_tokens * value_elements * sizeof(float) ||
        ds4_gpu_tensor_bytes(z) <
            (uint64_t)n_tokens * value_elements * sizeof(float) ||
        ds4_gpu_tensor_bytes(decay) <
            (uint64_t)n_tokens * value_heads * sizeof(float) ||
        ds4_gpu_tensor_bytes(beta) <
            (uint64_t)n_tokens * value_heads * sizeof(float) ||
        ds4_gpu_tensor_bytes(state) < state_elements * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) <
            (uint64_t)n_tokens * value_elements * sizeof(float))
        return 0;

    const uint64_t core_bytes =
        (uint64_t)n_tokens * row_heads * value_dim * sizeof(float);
    ds4_gpu_tensor *core_scratch = g_gdn_core_scratch;
    if (!core_scratch || ds4_gpu_tensor_bytes(core_scratch) < core_bytes) {
        ds4_vk_retire_tensor(g_gdn_core_scratch);
        core_scratch = g_gdn_core_scratch = ds4_gpu_tensor_alloc(core_bytes);
    }
    ds4_gpu_tensor *qk_dot_scratch = g_gdn_qkdot_scratch;
    const uint64_t qkdot_bytes =
        (uint64_t)n_tokens * qk_heads * sizeof(float);
    if (!qk_dot_scratch ||
        ds4_gpu_tensor_bytes(qk_dot_scratch) < qkdot_bytes) {
        ds4_vk_retire_tensor(g_gdn_qkdot_scratch);
        qk_dot_scratch = g_gdn_qkdot_scratch =
            ds4_gpu_tensor_alloc(qkdot_bytes);
    }
    if (!core_scratch || !qk_dot_scratch) return 0;

    /* 1. norm prepass: q/k normalized in place, qk_dot published. */
    ds4_vk_qwen_gdn_prepass_args pa = {
        .q = ds4_vk_addr_of(q->ptr),
        .k = ds4_vk_addr_of(k->ptr),
        .qk_dot = ds4_vk_addr_of(qk_dot_scratch->ptr),
        .qk_heads = qk_heads,
        .key_dim = key_dim,
        .n_tokens = n_tokens,
        .eps = eps,
    };
    if (!pa.q || !pa.k || !pa.qk_dot) return 0;
    VkPipeline prepass = ds4_vk_pipeline_get(
        vk_gdn_norm_prepass_spv, vk_gdn_norm_prepass_spv_len, NULL);
    if (!prepass) return 0;
    int r = ds4_vk_dispatch(prepass, &pa, sizeof(pa),
                            (uint32_t)n_tokens * qk_heads, 1, 1);

    /* 2. column shard recurrence. */
    if (r && snap) {
        if (!snap->state_out) return 0;
        ds4_vk_qwen_gdn_snap_args sa = {
            .q = ds4_vk_addr_of(q->ptr),
            .k = ds4_vk_addr_of(k->ptr),
            .v = ds4_vk_addr_of(v->ptr),
            .decay = ds4_vk_addr_of(decay->ptr),
            .beta = ds4_vk_addr_of(beta->ptr),
            .state = ds4_vk_addr_of(state->ptr),
            .core = ds4_vk_addr_of(core_scratch->ptr),
            .qk_dot = ds4_vk_addr_of(qk_dot_scratch->ptr),
            .qk_heads = qk_heads,
            .value_heads = value_heads,
            .key_dim = key_dim,
            .value_dim = value_dim,
            .n_tokens = n_tokens,
            .eps = eps,
            .state_out = snap->state_out,
        };
        bool snap_args_ok = sa.q && sa.k && sa.v && sa.decay && sa.beta &&
                            sa.state && sa.core && sa.qk_dot && sa.state_out;
        for (uint32_t i = 0; snap_args_ok && i < 4u; i++) {
            sa.snaps[i] = snap->snaps[i];
            /* Unused entries (i >= n_tokens-1) may repeat a valid address;
             * the shader only consumes token < n_tokens-1. */
            if (!sa.snaps[i]) sa.snaps[i] = sa.state_out;
        }
        if (!snap_args_ok) {
            if (getenv("DS4_QWEN_MTP_STATE_BANKS_TRACE"))
                fprintf(stderr,
                        "ds4: snap args rejected q=%d x=%d core=%d "
                        "state_out=%d\n",
                        sa.q != 0, sa.k != 0, sa.core != 0,
                        sa.state_out != 0);
            return 0;
        }
        VkPipeline shard = ds4_vk_pipeline_get(
            vk_gdn_recurrence_snap_spv, vk_gdn_recurrence_snap_spv_len, NULL);
        if (!shard) {
            if (getenv("DS4_QWEN_MTP_STATE_BANKS_TRACE"))
                fprintf(stderr, "ds4: snap pipeline missing\n");
            return 0;
        }
        ds4_vk_qwen_path_set(5u);
        r = ds4_vk_dispatch(shard, &sa, sizeof(sa),
                            value_heads * value_dim, 1, 1);
        ds4_vk_qwen_path_set(0);
        if (!r && getenv("DS4_QWEN_MTP_STATE_BANKS_TRACE"))
            fprintf(stderr, "ds4: snap dispatch rc=0\n");
    } else if (r) {
        ds4_vk_qwen_gdn_shard_args sa = {
            .q = ds4_vk_addr_of(q->ptr),
            .k = ds4_vk_addr_of(k->ptr),
            .v = ds4_vk_addr_of(v->ptr),
            .decay = ds4_vk_addr_of(decay->ptr),
            .beta = ds4_vk_addr_of(beta->ptr),
            .state = ds4_vk_addr_of(state->ptr),
            .core = ds4_vk_addr_of(core_scratch->ptr),
            .qk_dot = ds4_vk_addr_of(qk_dot_scratch->ptr),
            .qk_heads = qk_heads,
            .value_heads = value_heads,
            .key_dim = key_dim,
            .value_dim = value_dim,
            .n_tokens = n_tokens,
            .eps = eps,
            .head_base = head_base,
            .head_stride = head_stride,
            .qk_head_base = qk_head_base,
        };
        if (!sa.q || !sa.k || !sa.v || !sa.decay || !sa.beta ||
            !sa.state || !sa.core || !sa.qk_dot) return 0;
        VkPipeline shard = n_tokens > 1u && col4_path
            ? ds4_vk_pipeline_get(vk_gdn_recurrence_prefill_col4_spv,
                                  vk_gdn_recurrence_prefill_col4_spv_len, NULL)
            : (n_tokens > 1u
                ? ds4_vk_pipeline_get(vk_gdn_recurrence_prefill_spv,
                                      vk_gdn_recurrence_prefill_spv_len, NULL)
                : ds4_vk_pipeline_get(vk_gdn_recurrence_decode_spv,
                                      vk_gdn_recurrence_decode_spv_len, NULL));
        if (!shard) return 0;
        ds4_vk_qwen_path_set(n_tokens > 1u ? 6u : 5u);
        r = ds4_vk_dispatch(shard, &sa, sizeof(sa),
                            n_tokens > 1u && col4_path
                                ? value_heads * (value_dim / 4u)
                                : value_heads * value_dim,
                            1, 1);
        ds4_vk_qwen_path_set(0);
    }

    /* 3. RMS/gate epilogue. */
    if (r) {
        ds4_vk_qwen_gdn_rms_args ra = {
            .z = ds4_vk_addr_of(z->ptr),
            .norm = ds4_vk_addr_of((const char *)model_map + norm_offset),
            .core = ds4_vk_addr_of(core_scratch->ptr),
            .dst = ds4_vk_addr_of(out->ptr),
            .qk_heads = qk_heads,
            .value_heads = value_heads,
            .key_dim = key_dim,
            .value_dim = value_dim,
            .n_tokens = n_tokens,
            .eps = eps,
            .head_base = head_base,
            .head_stride = head_stride,
        };
        if (!ra.z || !ra.norm || !ra.core || !ra.dst) return 0;
        VkPipeline rms = ds4_vk_pipeline_get(
            vk_gdn_recurrence_rms_spv, vk_gdn_recurrence_rms_spv_len, NULL);
        if (!rms) return 0;
        r = ds4_vk_dispatch(rms, &ra, sizeof(ra),
                            (uint32_t)n_tokens * value_heads, 1, 1);
    }
    return r;
}

int ds4_gpu_qwen_gdn_decode_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *state,
        const ds4_gpu_tensor *q, const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v, const ds4_gpu_tensor *decay,
        const ds4_gpu_tensor *beta, const ds4_gpu_tensor *z,
        const void *model_map, uint64_t model_size, uint64_t norm_offset,
        uint32_t qk_heads, uint32_t value_heads,
        uint32_t key_dim, uint32_t value_dim, float eps,
        uint32_t head_base, uint32_t head_stride, uint32_t qk_head_base) {
    return gdn_fase3_common(out, state, q, k, v, decay, beta, z,
                            model_map, model_size, norm_offset, 1u,
                            qk_heads, value_heads, key_dim, value_dim,
                            eps, false, NULL, head_base, head_stride,
                            qk_head_base);
}

int ds4_gpu_qwen_gdn_prefill_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *state,
        const ds4_gpu_tensor *q, const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v, const ds4_gpu_tensor *decay,
        const ds4_gpu_tensor *beta, const ds4_gpu_tensor *z,
        const void *model_map, uint64_t model_size, uint64_t norm_offset,
        uint32_t n_tokens, uint32_t qk_heads, uint32_t value_heads,
        uint32_t key_dim, uint32_t value_dim, float eps,
        uint32_t head_base, uint32_t head_stride, uint32_t qk_head_base) {
    return gdn_fase3_common(out, state, q, k, v, decay, beta, z,
                            model_map, model_size, norm_offset, n_tokens,
                            qk_heads, value_heads, key_dim, value_dim,
                            eps, false, NULL, head_base, head_stride,
                            qk_head_base);
}

int ds4_gpu_qwen_gdn_prefill_col4_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *state,
        const ds4_gpu_tensor *q, const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v, const ds4_gpu_tensor *decay,
        const ds4_gpu_tensor *beta, const ds4_gpu_tensor *z,
        const void *model_map, uint64_t model_size, uint64_t norm_offset,
        uint32_t n_tokens, uint32_t qk_heads, uint32_t value_heads,
        uint32_t key_dim, uint32_t value_dim, float eps,
        uint32_t head_base, uint32_t head_stride, uint32_t qk_head_base) {
    if (n_tokens <= 1u || (n_tokens & 3u) != 0u ||
        value_dim == 0u || (value_dim & 3u) != 0u)
        return 0;
    return gdn_fase3_common(out, state, q, k, v, decay, beta, z,
                            model_map, model_size, norm_offset, n_tokens,
                            qk_heads, value_heads, key_dim, value_dim,
                            eps, true, NULL, head_base, head_stride,
                            qk_head_base);
}

/* P2 direct-prefix recurrence: reads B_0 from `state_in`, writes the final
 * B_M to `state_out` and each intermediate prefix B_1..B_{M-1} to the
 * matching `snaps` entry (written from registers by the shard kernel).  The
 * per-token arithmetic is the shared decode routine. */
int ds4_gpu_qwen_gdn_recurrence_snap_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *state_in,
        ds4_gpu_tensor *state_out, ds4_gpu_tensor *const *snaps,
        uint32_t n_snaps, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k, const ds4_gpu_tensor *v,
        const ds4_gpu_tensor *decay, const ds4_gpu_tensor *beta,
        const ds4_gpu_tensor *z, const void *model_map,
        uint64_t model_size, uint64_t norm_offset, uint32_t n_tokens,
        uint32_t qk_heads, uint32_t value_heads, uint32_t key_dim,
        uint32_t value_dim, float eps) {
    if (!state_in || !state_out || !snaps || n_snaps > 4u ||
        n_snaps + 1u != n_tokens) {
        if (getenv("DS4_QWEN_MTP_STATE_BANKS_TRACE"))
            fprintf(stderr,
                    "ds4: snap entry rejected state_in=%p state_out=%p "
                    "snaps=%p n_snaps=%u ntok=%u\n",
                    (const void *)state_in, (void *)state_out,
                    (const void *)snaps, n_snaps, n_tokens);
        return 0;
    }
    ds4_vk_qwen_gdn_snap_args snap = {0};
    snap.state_out = ds4_vk_addr_of(state_out->ptr);
    if (!snap.state_out) return 0;
    for (uint32_t i = 0; i < 4u; i++)
        snap.snaps[i] = snap.state_out;
    for (uint32_t i = 0; i < n_snaps; i++) {
        if (!snaps[i]) return 0;
        snap.snaps[i] = ds4_vk_addr_of(snaps[i]->ptr);
        if (!snap.snaps[i]) return 0;
    }
    return gdn_fase3_common(out, (ds4_gpu_tensor *)state_in, q, k, v,
                            decay, beta, z, model_map, model_size,
                            norm_offset, n_tokens, qk_heads, value_heads,
                            key_dim, value_dim, eps, false, &snap,
                            0u, 0u, 0u) != 0;
}

typedef struct {
    uint64_t qkv, conv1d, history, out;
    uint32_t channels, n_tokens, conv_kernel, dilation, history_tokens;
    uint32_t qk_channels;
    uint32_t plane_tokens;
    uint32_t channel_offset;
    uint32_t channel_count;
} ds4_vk_qwen_gdn_conv_args; /* 68 B */

/* Item C promotion: wide GDN conv workgroup geometry (one lane per channel
 * inside a 128-lane workgroup instead of one single-lane workgroup per
 * channel).  Enabled by default since the 2026-09-10 island/in-graph/parity/
 * fixed-token gates passed (output and committed history are bit-identical
 * to the per-channel geometry); DS4_QWEN_GDN_CONV_WIDE=0 restores it. */
static bool ds4_vk_qwen_gdn_conv_wide_requested(void) {
    const char *env = getenv("DS4_QWEN_GDN_CONV_WIDE");
    if (env && env[0] &&
        (!strcmp(env, "0") || !strcasecmp(env, "false") ||
         !strcasecmp(env, "off") || !strcasecmp(env, "no")))
        return false;
    static bool reported;
    if (!reported) {
        fprintf(stderr,
                "ds4: GDN conv wide production path active (one lane per "
                "channel in 128-lane workgroups; set "
                "DS4_QWEN_GDN_CONV_WIDE=0 to roll back)\n");
        reported = true;
    }
    return true;
}

static int ds4_gpu_qwen_gdn_conv_tensor_common(
        ds4_gpu_tensor *out, ds4_gpu_tensor *history,
        const ds4_gpu_tensor *qkv, const void *model_map,
        uint64_t model_size, uint64_t conv_offset,
        uint32_t n_tokens, uint32_t channels, uint32_t conv_kernel,
        uint32_t dilation, uint32_t history_tokens, uint32_t qk_channels,
        uint32_t plane_tokens, uint32_t channel_offset,
        uint32_t channel_count) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !history || !qkv || !model_map || n_tokens == 0 ||
        channels == 0 || conv_kernel == 0 || conv_kernel > 32u ||
        dilation == 0 || dilation > 32u || history_tokens == 0 ||
        history_tokens != (conv_kernel - 1u) * dilation ||
        channel_count > channels ||
        channel_offset > channels - (channel_count != 0u
                                         ? channel_count : channels) ||
        (qk_channels != 0 &&
         (qk_channels > channels / 2u ||
          channels - 2u * qk_channels == 0 || plane_tokens < n_tokens)))
        return 0;
    const uint64_t conv_elements = (uint64_t)channels * conv_kernel;
    const uint64_t qkv_elements = (uint64_t)n_tokens * channels;
    const uint64_t out_elements = qk_channels != 0
        ? (uint64_t)plane_tokens * channels : qkv_elements;
    const uint64_t history_elements = (uint64_t)history_tokens * channels;
    if (conv_elements > UINT64_MAX / sizeof(float) ||
        qkv_elements > UINT64_MAX / sizeof(float) ||
        out_elements > UINT64_MAX / sizeof(float) ||
        history_elements > UINT64_MAX / sizeof(float) ||
        conv_offset > model_size ||
        conv_elements * sizeof(float) > model_size - conv_offset ||
        ds4_gpu_tensor_bytes(qkv) < qkv_elements * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < out_elements * sizeof(float) ||
        ds4_gpu_tensor_bytes(history) < history_elements * sizeof(float))
        return 0;

    ds4_vk_qwen_gdn_conv_args args = {
        .qkv = ds4_vk_addr_of(qkv->ptr),
        .conv1d = ds4_vk_addr_of((const char *)model_map + conv_offset),
        .history = ds4_vk_addr_of(history->ptr),
        .out = ds4_vk_addr_of(out->ptr),
        .channels = channels,
        .n_tokens = n_tokens,
        .conv_kernel = conv_kernel,
        .dilation = dilation,
        .history_tokens = history_tokens,
        .qk_channels = qk_channels,
        .plane_tokens = plane_tokens,
        .channel_offset = channel_offset,
        .channel_count = channel_count,
    };
    if (!args.qkv || !args.conv1d || !args.history || !args.out) return 0;
    const bool wide = ds4_vk_qwen_gdn_conv_wide_requested();
    VkPipeline pipeline = wide
        ? ds4_vk_pipeline_get(vk_gdn_conv_decode_wide_spv,
                              vk_gdn_conv_decode_wide_spv_len, NULL)
        : ds4_vk_pipeline_get(vk_gdn_conv_decode_spv,
                              vk_gdn_conv_decode_spv_len, NULL);
    if (!pipeline) return 0;
    const uint32_t window = channel_count != 0u ? channel_count : channels;
    const uint32_t groups = wide ? (window + 127u) / 128u : window;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args), groups, 1, 1);
}

int ds4_gpu_qwen_gdn_conv_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *history,
        const ds4_gpu_tensor *qkv, const void *model_map,
        uint64_t model_size, uint64_t conv_offset,
        uint32_t n_tokens, uint32_t channels, uint32_t conv_kernel,
        uint32_t dilation, uint32_t history_tokens) {
    return ds4_gpu_qwen_gdn_conv_tensor_common(
        out, history, qkv, model_map, model_size, conv_offset, n_tokens,
        channels, conv_kernel, dilation, history_tokens, 0, n_tokens, 0, 0);
}

/* TP dense split: convolve only the contiguous channel window
 * [channel_offset, channel_offset + channel_count) of the full row.  The
 * Q/K channels stay replicated on both ranks and the V channels are the
 * rank's half, so each rank commits only the history it consumes. */
int ds4_gpu_qwen_gdn_conv_window_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *history,
        const ds4_gpu_tensor *qkv, const void *model_map,
        uint64_t model_size, uint64_t conv_offset,
        uint32_t n_tokens, uint32_t channels, uint32_t channel_offset,
        uint32_t channel_count, uint32_t conv_kernel,
        uint32_t dilation, uint32_t history_tokens) {
    return ds4_gpu_qwen_gdn_conv_tensor_common(
        out, history, qkv, model_map, model_size, conv_offset, n_tokens,
        channels, conv_kernel, dilation, history_tokens, 0, n_tokens,
        channel_offset, channel_count);
}

int ds4_gpu_qwen_gdn_conv_planar_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *history,
        const ds4_gpu_tensor *qkv, const void *model_map,
        uint64_t model_size, uint64_t conv_offset,
        uint32_t n_tokens, uint32_t channels, uint32_t qk_channels,
        uint32_t plane_tokens, uint32_t conv_kernel, uint32_t dilation,
        uint32_t history_tokens) {
    return ds4_gpu_qwen_gdn_conv_tensor_common(
        out, history, qkv, model_map, model_size, conv_offset, n_tokens,
        channels, conv_kernel, dilation, history_tokens, qk_channels,
        plane_tokens, 0, 0);
}

int ds4_gpu_qwen_gdn_conv_planar_window_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *history,
        const ds4_gpu_tensor *qkv, const void *model_map,
        uint64_t model_size, uint64_t conv_offset,
        uint32_t n_tokens, uint32_t channels, uint32_t qk_channels,
        uint32_t plane_tokens, uint32_t channel_offset,
        uint32_t channel_count, uint32_t conv_kernel, uint32_t dilation,
        uint32_t history_tokens) {
    return ds4_gpu_qwen_gdn_conv_tensor_common(
        out, history, qkv, model_map, model_size, conv_offset, n_tokens,
        channels, conv_kernel, dilation, history_tokens, qk_channels,
        plane_tokens, channel_offset, channel_count);
}

typedef struct {
    uint64_t alpha, beta_logits, a_log, dt_bias, decay, beta;
    uint32_t n_tokens, n_heads;
} ds4_vk_qwen_gdn_coefficients_args; /* 56 B */

int ds4_gpu_qwen_gdn_coefficients_tensor(
        ds4_gpu_tensor *decay, ds4_gpu_tensor *beta,
        const ds4_gpu_tensor *alpha, const ds4_gpu_tensor *beta_logits,
        const void *model_map, uint64_t model_size,
        uint64_t a_log_offset, uint64_t dt_bias_offset,
        uint32_t n_tokens, uint32_t n_heads) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!decay || !beta || !alpha || !beta_logits || !model_map ||
        n_tokens == 0 || n_heads == 0 || n_heads > 256u)
        return 0;
    const uint64_t elements = (uint64_t)n_tokens * n_heads;
    const uint64_t bytes = elements * sizeof(float);
    const uint64_t head_bytes = (uint64_t)n_heads * sizeof(float);
    if (elements > UINT64_MAX / sizeof(float) ||
        a_log_offset > model_size || dt_bias_offset > model_size ||
        head_bytes > model_size - a_log_offset ||
        head_bytes > model_size - dt_bias_offset ||
        ds4_gpu_tensor_bytes(alpha) < bytes ||
        ds4_gpu_tensor_bytes(beta_logits) < bytes ||
        ds4_gpu_tensor_bytes(decay) < bytes ||
        ds4_gpu_tensor_bytes(beta) < bytes)
        return 0;

    ds4_vk_qwen_gdn_coefficients_args args = {
        .alpha = ds4_vk_addr_of(alpha->ptr),
        .beta_logits = ds4_vk_addr_of(beta_logits->ptr),
        .a_log = ds4_vk_addr_of((const char *)model_map + a_log_offset),
        .dt_bias = ds4_vk_addr_of((const char *)model_map + dt_bias_offset),
        .decay = ds4_vk_addr_of(decay->ptr),
        .beta = ds4_vk_addr_of(beta->ptr),
        .n_tokens = n_tokens,
        .n_heads = n_heads,
    };
    if (!args.alpha || !args.beta_logits || !args.a_log || !args.dt_bias ||
        !args.decay || !args.beta)
        return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_gdn_coefficients_spv, vk_gdn_coefficients_spv_len, NULL);
    if (!pipeline) return 0;
    const uint32_t groups = (n_tokens * n_heads + 63u) / 64u;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args), groups, 1, 1);
}

typedef struct {
    uint64_t x;
    uint32_t n_dims, n_ctx_orig, pos, head_dim;
    float freq_base, freq_scale, ext_factor, attn_factor;
    float beta_fast, beta_slow;
    uint32_t inverse, n_head, pos_stride, pad;
} ds4_vk_rope_tail_args;

static int ds4_vk_rope_tail_impl(ds4_gpu_tensor *x, uint32_t n_tok,
                                 uint32_t n_head, uint32_t head_dim,
                                 uint32_t n_rot, uint32_t pos0,
                                 uint32_t pos_stride,
                                 uint32_t n_ctx_orig, bool inverse,
                                 float freq_base, float freq_scale,
                                 float ext_factor, float attn_factor,
                                 float beta_fast, float beta_slow,
                                 int nobarrier) {
    if (!x || n_tok == 0 || n_head == 0 || head_dim == 0 || n_rot > head_dim)
        return 0;
    ds4_vk_rope_tail_args args = {
        .x = ds4_vk_addr_of(x->ptr),
        .n_dims = n_rot, .n_ctx_orig = n_ctx_orig, .pos = pos0,
        .head_dim = head_dim,
        .freq_base = freq_base, .freq_scale = freq_scale,
        .ext_factor = ext_factor, .attn_factor = attn_factor,
        .beta_fast = beta_fast, .beta_slow = beta_slow,
        .inverse = inverse ? 1u : 0u, .n_head = n_head,
        .pos_stride = pos_stride ? pos_stride : 1u };
    if (!args.x) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(vk_rope_tail_spv,
                                              vk_rope_tail_spv_len, NULL);
    if (!pipeline) return 0;
    if (nobarrier)
        return ds4_vk_dispatch_nobarrier(pipeline, &args, sizeof(args),
                                         n_tok * n_head, 1, 1);
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           n_tok * n_head, 1, 1);
}

int ds4_gpu_rope_tail_tensor(ds4_gpu_tensor *x, uint32_t n_tok,
                             uint32_t n_head, uint32_t head_dim,
                             uint32_t n_rot, uint32_t pos0,
                             uint32_t n_ctx_orig, bool inverse,
                             float freq_base, float freq_scale,
                             float ext_factor, float attn_factor,
                             float beta_fast, float beta_slow) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return ds4_vk_rope_tail_impl(x, n_tok, n_head, head_dim, n_rot, pos0, 1,
                                 n_ctx_orig, inverse, freq_base, freq_scale,
                                 ext_factor, attn_factor, beta_fast,
                                 beta_slow, 0);
}

typedef struct {
    uint64_t x;
    uint32_t n_dims, pos, head_dim, n_head;
    float freq_base;
} ds4_vk_qwen_rope_multi_args; /* 32 B */

int ds4_gpu_qwen_rope_multi_tensor(ds4_gpu_tensor *x, uint32_t n_tok,
                                   uint32_t n_head, uint32_t head_dim,
                                   uint32_t n_rot, uint32_t pos0,
                                   float freq_base) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!x || n_tok == 0 || n_head == 0 || head_dim == 0 || n_rot == 0 ||
        (n_rot & 1u) != 0u || n_rot > head_dim || freq_base <= 0.0f ||
        (uint64_t)n_tok * n_head > UINT32_MAX ||
        ds4_gpu_tensor_bytes(x) <
            (uint64_t)n_tok * n_head * head_dim * sizeof(float))
        return 0;
    ds4_vk_qwen_rope_multi_args args = {
        .x = ds4_vk_addr_of(x->ptr),
        .n_dims = n_rot,
        .pos = pos0,
        .head_dim = head_dim,
        .n_head = n_head,
        .freq_base = freq_base,
    };
    if (!args.x) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_qwen_rope_multi_spv, vk_qwen_rope_multi_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args), n_tok * n_head,
                           1, 1);
}

/* ------------------------------------------------------------------ */
/* f16 matvec (decode projections, HC paths)                           */
/* ------------------------------------------------------------------ */

typedef struct {
    uint64_t w64, w16, x, dst;
    uint32_t in_dim, out_dim, n_tok, pad;
} ds4_vk_matvec_f16_args; /* 48 B */

int ds4_gpu_matmul_f16_tensor(ds4_gpu_tensor *out, const void *model_map,
                              uint64_t model_size, uint64_t weight_offset,
                              uint64_t in_dim, uint64_t out_dim,
                              const ds4_gpu_tensor *x, uint64_t n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map) return 0;
    if (in_dim > UINT32_MAX || out_dim > UINT32_MAX ||
        n_tok > UINT32_MAX || n_tok == 0 || (in_dim & 3u) != 0)
        return 0;
    const uint64_t row_bytes = in_dim * sizeof(uint16_t);
    const uint64_t weight_bytes = row_bytes * out_dim;
    if (weight_offset > model_size ||
        weight_bytes > model_size - weight_offset) return 0;
    if (ds4_gpu_tensor_bytes(x) < n_tok * in_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < n_tok * out_dim * sizeof(float)) return 0;

    const VkDeviceAddress wa =
        ds4_vk_addr_of((const char *)model_map + weight_offset);
    ds4_vk_matvec_f16_args args = {
        .w64 = wa, .w16 = wa,
        .x = ds4_vk_addr_of(x->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .in_dim = (uint32_t)in_dim, .out_dim = (uint32_t)out_dim,
        .n_tok = (uint32_t)n_tok };
    if (!args.w64 || !args.x || !args.dst) return 0;
    /* AUDIT-2026-09-28 (campanha decode M=1): a wide de 256 lanes reduz a
     * cadeia serial por lane de in_dim/128 para in_dim/1024; so vale com
     * n_tok=1 (decode) e no DeepSeek V4 (o engine liga pelo family; outras
     * familias tem gates byte-exatos).  Kill switch DS4_VK_F16_WIDE=0. */
    if (n_tok == 1 && g_wide_f16_mv_enabled && ds4_vk_f16_wide_requested()) {
        VkPipeline wide = ds4_vk_pipeline_get(vk_matvec_f16_wide_spv,
                                              vk_matvec_f16_wide_spv_len,
                                              NULL);
        if (wide) {
            return ds4_vk_dispatch(wide, &args, sizeof(args),
                                   (uint32_t)out_dim, 1, 1);
        }
    }
    /* AUDIT-2026-09-29 A05: the DSpark verify band (2..8 rows) used to fall
     * to the baseline (out_dim, n_tok) grid, streaming every f16 weight row
     * once per speculative token.  vk_matvec_f16_smalln is the 2-row x
     * 8-token counterpart of the tiled kernel (same per-element 128-wide
     * accumulation and subgroupAdd tree, 16 accumulators instead of 64); it
     * reuses the decoded row across the tile.  Kill switch
     * DS4_VK_F16_SMALLN=0. */
    const char *sn = getenv("DS4_VK_F16_SMALLN");
    const bool f16_smalln = n_tok >= 2u && n_tok <= 8u && out_dim >= 2u &&
        !(sn && sn[0] == '0' && sn[1] == '\0');
    if (f16_smalln) {
        VkPipeline smalln = ds4_vk_pipeline_get(vk_matvec_f16_smalln_spv,
                                                vk_matvec_f16_smalln_spv_len,
                                                NULL);
        if (smalln) {
            return ds4_vk_dispatch(smalln, &args, sizeof(args),
                                   (uint32_t)((out_dim + 1u) / 2u),
                                   (uint32_t)((n_tok + 7u) / 8u), 1);
        }
    }
    /* AUDIT-2026-08-18 (P1, fix I3): multi-token f16 matvec -> tiled
     * variant (weights reused across the tile, bit-exact by construction
     * vs vk_matvec_f16.comp). Active when n_tok >= 32 && out_dim >= 2 (the
     * I3 problem regime); DS4_VK_F16_TILED=0 forces the baseline for A/B.
     * Decode (n_tok=1) stays baseline.
     *
     * AUDIT-2026-10-10 §5 D1: the tiled geometry is now shape-aware.  The
     * original 2x32 tile leaves weight bandwidth on the table for the
     * DeepSeek prefill shapes; the island sweep (M31 F16T, bit-exact vs
     * 2x32 at every geometry) shows 3x16 wins for contractions
     * (compressor gate/kv 4096->512/1024, router 4096->256: 1.4-1.7x) and
     * 3x32 for expansions (indexer q_b 1024->8192: 1.13x).
     * DS4_VK_F16_TILED_RT=0 restores the 2x32 reference. */
    bool f16_tiled = n_tok >= 32 && out_dim >= 2;
    const char *tf = getenv("DS4_VK_F16_TILED");
    if (tf && tf[0] == '0') f16_tiled = false;
    if (f16_tiled) {
        const char *rt = getenv("DS4_VK_F16_TILED_RT");
        const bool shape_rt =
            !(rt && rt[0] == '0' && rt[1] == '\0');
        VkPipeline tiled;
        uint32_t tr = 32u, rr = 2u;
        if (shape_rt) {
            tr = out_dim > in_dim ? 32u : 16u;
            rr = 3u;
            static const VkSpecializationMapEntry f16t_me[2] = {
                { .constantID = 0, .offset = 0u, .size = sizeof(uint32_t) },
                { .constantID = 1, .offset = sizeof(uint32_t),
                  .size = sizeof(uint32_t) },
            };
            const uint32_t f16t_data[2] = { tr, rr };
            const VkSpecializationInfo f16t_spec = {
                .mapEntryCount = 2u, .pMapEntries = f16t_me,
                .dataSize = sizeof(f16t_data), .pData = f16t_data };
            tiled = ds4_vk_pipeline_get(vk_matvec_f16_tiled_rr_spv,
                                        vk_matvec_f16_tiled_rr_spv_len,
                                        &f16t_spec);
        } else {
            tiled = ds4_vk_pipeline_get(vk_matvec_f16_tiled_spv,
                                        vk_matvec_f16_tiled_spv_len,
                                        NULL);
        }
        if (tiled) {
            return ds4_vk_dispatch(tiled, &args, sizeof(args),
                                   (uint32_t)((out_dim + rr - 1u) / rr),
                                   (uint32_t)((n_tok + tr - 1u) / tr), 1);
        }
    }
    VkPipeline pipeline = ds4_vk_pipeline_get(vk_matvec_f16_spv,
                                              vk_matvec_f16_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (uint32_t)out_dim, (uint32_t)n_tok, 1);
}

/* ------------------------------------------------------------------ */
/* bf16 matvec (Qwen dense BF16 projections)                           */
/* ------------------------------------------------------------------ */

/* AUDIT-2026-09-13 phase 1: BF16 token-tiled GEMM.
 * vk_matvec_bf16.comp is one wave per (row, token), so every BF16 weight
 * row is re-read from DRAM once per token; the indexer q_proj
 * [2560->512] at M=128 measured 2.9 ms/layer.  The tiled variant reuses
 * each weight row across a token tile (TR) and each activation vec4
 * across a row tile (RR).  Same per-(row, token) accumulation order as
 * production, so it is bit-exact by construction; knobs default to the
 * proven F16-tiled geometry (2 rows x 32 tokens). */
typedef struct {
    uint64_t w64, w16, x, dst;
    uint32_t in_dim, out_dim, n_tok, pad;
} ds4_vk_matvec_bf16_args; /* 48 B */

static int qwen_bf16_tiled_knobs(uint32_t *tr_out, uint32_t *rr_out) {
    const char *off = getenv("DS4_QWEN_BF16_TILED");
    if (off && off[0] && (!strcmp(off, "0") || !strcasecmp(off, "false") ||
        !strcasecmp(off, "off")))
        return 0;
    uint32_t tr = 8u, rr = 4u;
    const char *te = getenv("DS4_QWEN_BF16_TILED_TR");
    if (te && te[0]) {
        const long v = strtol(te, NULL, 10);
        if (v >= 4 && v <= 64) tr = (uint32_t)v;
    }
    const char *re = getenv("DS4_QWEN_BF16_TILED_RR");
    if (re && re[0]) {
        const long v = strtol(re, NULL, 10);
        if (v >= 1 && v <= 4) rr = (uint32_t)v;
    }
    if ((uint64_t)tr * rr > 128u) { tr = 8u; rr = 4u; }
    *tr_out = tr;
    *rr_out = rr;
    return 1;
}

static VkPipeline qwen_bf16_tiled_pipeline(uint32_t tr, uint32_t rr) {
    uint32_t data[2] = { tr, rr };
    VkSpecializationMapEntry me[2] = {
        { .constantID = 0, .offset = 0, .size = sizeof(uint32_t) },
        { .constantID = 1, .offset = sizeof(uint32_t),
          .size = sizeof(uint32_t) },
    };
    VkSpecializationInfo spec = {
        .mapEntryCount = 2u, .pMapEntries = me,
        .dataSize = sizeof(data), .pData = data };
    return ds4_vk_pipeline_get_named(
        vk_matvec_bf16_tiled_spv, vk_matvec_bf16_tiled_spv_len,
        &spec, "qwen_bf16_tiled");
}

int ds4_gpu_matmul_bf16_tensor(ds4_gpu_tensor *out, const void *model_map,
                               uint64_t model_size, uint64_t weight_offset,
                               uint64_t in_dim, uint64_t out_dim,
                               const ds4_gpu_tensor *x, uint64_t n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map) return 0;
    if (in_dim > UINT32_MAX || out_dim > UINT32_MAX ||
        n_tok > UINT32_MAX || n_tok == 0 || in_dim == 0 || out_dim == 0 ||
        (in_dim & 3u) != 0)
        return 0;
    if (in_dim > UINT64_MAX / sizeof(uint16_t) ||
        out_dim > UINT64_MAX / (in_dim * sizeof(uint16_t))) return 0;
    const uint64_t row_bytes = in_dim * sizeof(uint16_t);
    const uint64_t weight_bytes = row_bytes * out_dim;
    if (weight_offset > model_size ||
        weight_bytes > model_size - weight_offset) return 0;
    if (n_tok > UINT64_MAX / in_dim ||
        n_tok * in_dim > UINT64_MAX / sizeof(float) ||
        n_tok * out_dim > UINT64_MAX / sizeof(float) ||
        ds4_gpu_tensor_bytes(x) < n_tok * in_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < n_tok * out_dim * sizeof(float)) return 0;

    const VkDeviceAddress wa =
        ds4_vk_addr_of((const char *)model_map + weight_offset);
    ds4_vk_matvec_bf16_args args = {
        .w64 = wa, .w16 = wa,
        .x = ds4_vk_addr_of(x->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .in_dim = (uint32_t)in_dim, .out_dim = (uint32_t)out_dim,
        .n_tok = (uint32_t)n_tok };
    if (!args.w64 || !args.x || !args.dst) return 0;
    uint32_t btr = 0u, brr = 0u;
    if (n_tok >= 8u && out_dim >= 2u && qwen_bf16_tiled_knobs(&btr, &brr)) {
        VkPipeline tiled = qwen_bf16_tiled_pipeline(btr, brr);
        if (tiled) {
            static bool reported_bf16_tiled;
            if (!reported_bf16_tiled) {
                fprintf(stderr,
                        "ds4: Qwen BF16 token-tiled GEMM active "
                        "(RR=%u TR=%u; set DS4_QWEN_BF16_TILED=0 to roll "
                        "back)\n", brr, btr);
                reported_bf16_tiled = true;
            }
            return ds4_vk_dispatch(
                tiled, &args, sizeof(args),
                (uint32_t)((out_dim + brr - 1u) / brr),
                (uint32_t)((n_tok + btr - 1u) / btr), 1);
        }
    }
    VkPipeline pipeline = ds4_vk_pipeline_get(vk_matvec_bf16_spv,
                                              vk_matvec_bf16_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (uint32_t)out_dim, (uint32_t)n_tok, 1);
}

/* AUDIT-2026-09-13 phase 3A: IQ4_NL -> BF16 shadow conversion.  One
 * invocation per 32-weight IQ4_NL block; block order is preserved so the
 * shadow is row-major [out_dim][in_dim] BF16. */
int ds4_gpu_qwen_iq4_nl_dequant_bf16_tensor(
        ds4_gpu_tensor *dst, const void *model_map,
        uint64_t model_size, uint64_t weight_offset,
        uint64_t in_dim, uint64_t out_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!dst || !model_map || (in_dim & 31u) != 0u || in_dim == 0u ||
        out_dim == 0u)
        return 0;
    const uint64_t n_blocks = (in_dim / 32u) * out_dim;
    const uint64_t weight_bytes = n_blocks * 18u;
    const uint64_t dst_bytes = (uint64_t)in_dim * out_dim * 2u;
    if (weight_offset > model_size ||
        weight_bytes > model_size - weight_offset ||
        ds4_gpu_tensor_bytes(dst) < dst_bytes)
        return 0;
    if (n_blocks > UINT32_MAX) return 0;
    typedef struct {
        uint64_t w, dst;
        uint32_t n_blocks, pad;
    } ds4_vk_iq4_dequant_bf16_args; /* 24 B */
    ds4_vk_iq4_dequant_bf16_args args = {
        .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .dst = ds4_vk_addr_of(dst->ptr),
        .n_blocks = (uint32_t)n_blocks };
    if (!args.w || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_qwen_iq4_nl_dequant_bf16_spv,
        vk_qwen_iq4_nl_dequant_bf16_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (uint32_t)((n_blocks + 63u) / 64u), 1, 1);
}

/* ------------------------------------------------------------------ */
/* f16 matmul with folded RMS norm (DS4F prefill HC projection)        */
/* ------------------------------------------------------------------ */

/* Mirrors the CUDA ds4_gpu_matmul_f16_rms_fold_tensor: rms_norm_plain
 * with f16 output, then an f16 x f16 -> f32 matmul (fp32 accum). The
 * engine falls back to rms_norm_plain_rows + matmul_f16 when this
 * returns 0 (single token, odd in_dim, env overrides, OOB args). */

typedef struct {
    uint64_t x, dst;
    uint32_t n, rows;
    float eps;
} ds4_vk_rms_norm_f16_args; /* 32 B */

typedef struct {
    uint64_t w64, w16, x64, x16, dst;
    uint32_t in_dim, out_dim, n_tok, pad;
} ds4_vk_matvec_f16x16_args; /* 56 B */

/* Campanha C (2026-09-22): geometria token-tiled do fold HC.  Mesma
 * aritmética por (row, tok) do kernel 1x1 (mesmo mapeamento de lane, mesma
 * ordem de iteração de 128 K, mesmo dot + subgroupAdd(32)); só o tile de
 * registradores muda.  Kill switch DS4_VK_F16_FOLD_TOKTILE=0. */
static bool ds4_vk_f16_fold_toktile_enabled(void) {
    static int cache = -1;
    if (cache < 0) {
        const char *env = getenv("DS4_VK_F16_FOLD_TOKTILE");
        cache = !(env && env[0] == '0' && env[1] == '\0');
    }
    return cache != 0;
}

static VkPipeline f16x16_toktile_pipeline(uint32_t tr, uint32_t rr) {
    uint32_t data[2] = { tr, rr };
    VkSpecializationMapEntry me[2] = {
        { .constantID = 0, .offset = 0, .size = sizeof(uint32_t) },
        { .constantID = 1, .offset = sizeof(uint32_t),
          .size = sizeof(uint32_t) },
    };
    VkSpecializationInfo spec = { .mapEntryCount = 2, .pMapEntries = me,
                                  .dataSize = sizeof(data), .pData = data };
    return ds4_vk_pipeline_get_named(
        vk_matvec_f16x16_toktile_spv, vk_matvec_f16x16_toktile_spv_len,
        &spec, "vk_matvec_f16x16_toktile");
}

int ds4_gpu_matmul_f16_rms_fold_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok,
        float                   norm_eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map || n_tok <= 1u ||
        (in_dim & 2047u) != 0u || in_dim > UINT32_MAX ||
        n_tok > UINT32_MAX || out_dim > UINT32_MAX ||
        weight_offset > model_size || out_dim > UINT64_MAX / in_dim)
        return 0;
    const uint64_t weight_bytes = out_dim * in_dim * sizeof(uint16_t);
    if (weight_bytes > model_size - weight_offset ||
        ds4_gpu_tensor_bytes(x) < n_tok * in_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < n_tok * out_dim * sizeof(float))
        return 0;

    /* Scratch: f16 normalized activations (n_tok x in_dim halfs). */
    const uint64_t need = n_tok * in_dim * sizeof(uint16_t);
    if (g_rms_fold_scratch && g_rms_fold_scratch_bytes < need) {
        ds4_vk_retire_tensor(g_rms_fold_scratch);
        g_rms_fold_scratch = NULL;
        g_rms_fold_scratch_bytes = 0;
    }
    if (!g_rms_fold_scratch) {
        g_rms_fold_scratch = ds4_gpu_tensor_alloc(need);
        g_rms_fold_scratch_bytes = need;
        if (!g_rms_fold_scratch) return 0;
    }

    const VkDeviceAddress wa =
        ds4_vk_addr_of((const char *)model_map + weight_offset);
    const VkDeviceAddress xa = ds4_vk_addr_of(x->ptr);
    const VkDeviceAddress sa = ds4_vk_addr_of(g_rms_fold_scratch->ptr);
    const VkDeviceAddress oa = ds4_vk_addr_of(out->ptr);
    if (!wa || !xa || !sa || !oa) return 0;

    /* Stage 1: rms_norm_plain -> f16 scratch (one wave per row). */
    ds4_vk_rms_norm_f16_args nargs = {
        .x = xa, .dst = sa,
        .n = (uint32_t)in_dim, .rows = (uint32_t)n_tok,
        .eps = norm_eps };
    VkPipeline np = ds4_vk_pipeline_get(vk_rms_norm_f16_spv,
                                        vk_rms_norm_f16_spv_len, NULL);
    if (!np) return 0;
    if (!ds4_vk_dispatch(np, &nargs, sizeof(nargs),
                         (uint32_t)n_tok, 1, 1))
        return 0;

    /* Stage 2: f16 x f16 -> f32 matvec (one wave per (row, tok)). */
    ds4_vk_matvec_f16x16_args margs = {
        .w64 = wa, .w16 = wa,
        .x64 = sa, .x16 = sa,
        .dst = oa,
        .in_dim = (uint32_t)in_dim, .out_dim = (uint32_t)out_dim,
        .n_tok = (uint32_t)n_tok };
    VkPipeline mp = ds4_vk_pipeline_get(vk_matvec_f16x16_spv,
                                        vk_matvec_f16x16_spv_len, NULL);
    if (!mp) return 0;
    /* Campanha C: tile 4x8 para o fold HC (n_tok grande); o kernel 1x1
     * segue como fallback e para lotes pequenos. */
    if (ds4_vk_f16_fold_toktile_enabled() && n_tok >= 8u && out_dim >= 4u) {
        VkPipeline tp = f16x16_toktile_pipeline(8u, 4u);
        if (tp) {
            return ds4_vk_dispatch(tp, &margs, sizeof(margs),
                                   (uint32_t)((out_dim + 3u) / 4u),
                                   (uint32_t)((n_tok + 7u) / 8u), 1);
        }
    }
    return ds4_vk_dispatch(mp, &margs, sizeof(margs),
                           (uint32_t)out_dim, (uint32_t)n_tok, 1);
}

/* ------------------------------------------------------------------ */
/* f32 matvec                                                          */
/* ------------------------------------------------------------------ */

typedef struct {
    uint64_t w, x, dst;
    uint32_t in_dim, out_dim, n_tok, pad;
} ds4_vk_matvec_f32_args; /* 40 B */

int ds4_gpu_matmul_f32_tensor(ds4_gpu_tensor *out, const void *model_map,
                              uint64_t model_size, uint64_t weight_offset,
                              uint64_t in_dim, uint64_t out_dim,
                              const ds4_gpu_tensor *x, uint64_t n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map) return 0;
    if (in_dim > UINT32_MAX || out_dim > UINT32_MAX ||
        n_tok > UINT32_MAX || n_tok == 0 || (in_dim & 3u) != 0)
        return 0;
    const uint64_t row_bytes = in_dim * sizeof(float);
    const uint64_t weight_bytes = row_bytes * out_dim;
    if (weight_offset > model_size ||
        weight_bytes > model_size - weight_offset) return 0;
    if (ds4_gpu_tensor_bytes(x) < n_tok * in_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < n_tok * out_dim * sizeof(float)) return 0;

    ds4_vk_matvec_f32_args args = {
        .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .x = ds4_vk_addr_of(x->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .in_dim = (uint32_t)in_dim, .out_dim = (uint32_t)out_dim,
        .n_tok = (uint32_t)n_tok };
    if (!args.w || !args.x || !args.dst) return 0;
    const bool wide = in_dim == 10240u && out_dim == 4u && n_tok == 1u &&
        ds4_vk_qwen_hc_wide_env_enabled("DS4_QWEN_HC_WIDE_INJECT");
    if (wide) {
        static bool reported;
        if (!reported) {
            fprintf(stderr,
                    "ds4: HC wide inject production path active (256-lane "
                    "rows; set DS4_QWEN_HC_WIDE_INJECT=0 to roll back)\n");
            reported = true;
        }
    }
    VkPipeline pipeline = wide
        ? ds4_vk_pipeline_get(vk_matvec_f32_hc_inject_spv,
                              vk_matvec_f32_hc_inject_spv_len, NULL)
        : ds4_vk_pipeline_get(vk_matvec_f32_spv,
                              vk_matvec_f32_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (uint32_t)out_dim, (uint32_t)n_tok, 1);
}

/* Token-tiled F32 GEMM for the Qwen router (backlog #1 of the 2026-09-12
 * prefill campaign).  It keeps the exact per-lane dot order and the
 * subgroupAdd(32) reduction tree of the rows4 production path, but one
 * workgroup covers 4*R rows x TM tokens so every weight vec4 load is
 * amortized over TM tokens and every activation vec4 over R rows; the
 * activation tile is optionally staged in LDS.  All three are
 * specialization constants. */
static VkPipeline qwen_f32_toktile_pipeline(uint32_t tm, uint32_t r,
                                            uint32_t lds_x) {
    uint32_t data[3] = { tm, r, lds_x };
    VkSpecializationMapEntry me[3] = {
        { .constantID = 0, .offset = 0, .size = sizeof(uint32_t) },
        { .constantID = 1, .offset = sizeof(uint32_t),
          .size = sizeof(uint32_t) },
        { .constantID = 2, .offset = 2u * sizeof(uint32_t),
          .size = sizeof(uint32_t) },
    };
    VkSpecializationInfo spec = { .mapEntryCount = 3, .pMapEntries = me,
                                  .dataSize = sizeof(data), .pData = data };
    return ds4_vk_pipeline_get_named(
        vk_matvec_f32_toktile_spv, vk_matvec_f32_toktile_spv_len, &spec,
        "qwen_f32_toktile");
}

int ds4_gpu_matmul_f32_rows4_tensor(ds4_gpu_tensor *out, const void *model_map,
                                    uint64_t model_size, uint64_t weight_offset,
                                    uint64_t in_dim, uint64_t out_dim,
                                    const ds4_gpu_tensor *x, uint64_t n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map || in_dim == 0 || out_dim == 0 ||
        in_dim > UINT32_MAX ||
        out_dim > UINT32_MAX || n_tok > UINT32_MAX || n_tok == 0 ||
        (in_dim & 3u) != 0) return 0;
    if (out_dim > UINT64_MAX / in_dim) return 0;
    if (in_dim > UINT64_MAX / out_dim ||
        n_tok > UINT64_MAX / in_dim ||
        n_tok > UINT64_MAX / out_dim) return 0;
    const uint64_t weight_elems = out_dim * in_dim;
    const uint64_t input_elems = n_tok * in_dim;
    const uint64_t output_elems = n_tok * out_dim;
    if (weight_elems > UINT64_MAX / sizeof(float) ||
        input_elems > UINT64_MAX / sizeof(float) ||
        output_elems > UINT64_MAX / sizeof(float)) return 0;
    const uint64_t weight_bytes = weight_elems * sizeof(float);
    const uint64_t input_bytes = input_elems * sizeof(float);
    const uint64_t output_bytes = output_elems * sizeof(float);
    if (weight_offset > model_size || weight_bytes > model_size - weight_offset ||
        input_bytes > ds4_gpu_tensor_bytes(x) ||
        output_bytes > ds4_gpu_tensor_bytes(out)) return 0;

    ds4_vk_matvec_f32_args args = {
        .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .x = ds4_vk_addr_of(x->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .in_dim = (uint32_t)in_dim, .out_dim = (uint32_t)out_dim,
        .n_tok = (uint32_t)n_tok };
    if (!args.w || !args.x || !args.dst) return 0;
    /* Token-tiled F32 GEMM: prefill production default for the router batch
     * (in_dim=2560, out_dim=512, n_tok>=16).  Exact-arithmetic replacement
     * for the rows4 per-token-tile weight re-read; the rollback variable
     * restores the rows4 baseline. */
    if (n_tok >= 16u) {
        const char *tt_env =
            getenv("DS4_QWEN_EXPERIMENTAL_ROUTER_F32_TOKTILE");
        const bool tt = !tt_env || !tt_env[0] ||
                        (strcmp(tt_env, "0") != 0 &&
                         strcasecmp(tt_env, "false") != 0 &&
                         strcasecmp(tt_env, "off") != 0);
        if (tt) {
            /* Island-validated geometry for the router shape: R=4 rows per
             * subgroup, TM=8 tokens (16 from 256 tokens up) and the LDS
             * activation tile.  All three keep the rows4 FP32 arithmetic. */
            uint32_t tm = n_tok >= 256u ? 16u : 8u;
            uint32_t r = 4u;
            uint32_t lds_x = 1u;
            const char *tm_env = getenv("DS4_QWEN_ROUTER_F32_TM");
            const char *r_env = getenv("DS4_QWEN_ROUTER_F32_R");
            const char *lds_env = getenv("DS4_QWEN_ROUTER_F32_LDS");
            if (tm_env && tm_env[0]) {
                const long v = strtol(tm_env, NULL, 10);
                if (v >= 1 && v <= 128) tm = (uint32_t)v;
            }
            if (r_env && r_env[0]) {
                const long v = strtol(r_env, NULL, 10);
                if (v >= 1 && v <= 16) r = (uint32_t)v;
            }
            if (lds_env && lds_env[0])
                lds_x = (strcmp(lds_env, "0") == 0 ||
                         !strcasecmp(lds_env, "false") ||
                         !strcasecmp(lds_env, "off")) ? 0u : 1u;
            VkPipeline toktile = qwen_f32_toktile_pipeline(tm, r, lds_x);
            if (toktile) {
                static bool reported_f32_toktile;
                if (!reported_f32_toktile) {
                    fprintf(stderr,
                            "ds4: Qwen router F32 token-tiled GEMM production "
                            "path active (tile=%u tokens, rows=%u, lds=%u, "
                            "shared weight/activation reuse; set "
                            "DS4_QWEN_EXPERIMENTAL_ROUTER_F32_TOKTILE=0 to "
                            "roll back)\n", tm, r, lds_x);
                    reported_f32_toktile = true;
                }
                return ds4_vk_dispatch(toktile, &args, sizeof(args),
                                       ((uint32_t)out_dim + 4u * r - 1u) /
                                           (4u * r),
                                       ((uint32_t)n_tok + tm - 1u) / tm, 1);
            }
        }
    }
    VkPipeline pipeline = ds4_vk_pipeline_get(vk_matvec_f32_rows4_spv,
                                               vk_matvec_f32_rows4_spv_len,
                                               NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (uint32_t)out_dim,
                           ((uint32_t)n_tok + 3u) / 4u, 1);
}

/* ------------------------------------------------------------------ */
/* argmax (top-1; the sampling path)                                   */
/* ------------------------------------------------------------------ */

typedef struct {
    uint64_t scores, scratch, out_idx;
    uint32_t n_comp, stage, n_chunks, pad;
} ds4_vk_argmax_args; /* 40 B */

/* Persistent scratch (reused across calls; serialized by CB order). */
static uint64_t g_argmax_scratch_bytes;

int ds4_gpu_argmax_tensor(ds4_gpu_tensor *out_idx,
                          const ds4_gpu_tensor *logits,
                          uint32_t n_vocab) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out_idx || !logits || n_vocab == 0) return 0;
    if (ds4_gpu_tensor_bytes(out_idx) < sizeof(int32_t) ||
        ds4_gpu_tensor_bytes(logits) < (uint64_t)n_vocab * sizeof(float))
        return 0;

    const uint32_t n_chunks = (n_vocab + 1023u) / 1024u;
    const uint64_t need = (uint64_t)n_chunks * 8u;
    if (!g_argmax_scratch || g_argmax_scratch_bytes < need) {
        if (g_argmax_scratch) ds4_vk_retire_tensor(g_argmax_scratch);
        g_argmax_scratch = ds4_gpu_tensor_alloc(need);
        g_argmax_scratch_bytes = need;
        if (!g_argmax_scratch) return 0;
    }

    const VkDeviceAddress sa = ds4_vk_addr_of(logits->ptr);
    const VkDeviceAddress oa = ds4_vk_addr_of(out_idx->ptr);
    if (!sa || !oa) return 0;

    VkPipeline pipeline = ds4_vk_pipeline_get(vk_argmax_spv,
                                              vk_argmax_spv_len, NULL);
    if (!pipeline) return 0;

    ds4_vk_argmax_args args = {
        .scores = sa,
        .scratch = ds4_vk_addr_of(g_argmax_scratch->ptr),
        .out_idx = oa,
        .n_comp = n_vocab, .stage = 0, .n_chunks = n_chunks };
    int ok = ds4_vk_dispatch(pipeline, &args, sizeof(args), n_chunks, 1, 1);
    if (ok) {
        args.stage = 1;
        ok = ds4_vk_dispatch(pipeline, &args, sizeof(args), 1, 1, 1);
    }
    return ok;
}

/* Qwen4Exp output-head fast path. Stage 0 computes 32 Q4_K rows per
 * Wave32, reduces them in-wave and leaves one (score,index) pair per tile in
 * the persistent
 * argmax scratch. Stage 1 reduces those pairs. This shares the scratch
 * allocation with the generic F32 argmax and is serialized by command order. */
typedef struct {
    uint64_t w, x, scratch, out_idx;
    uint32_t in_dim, out_dim, stage, n_tiles;
} ds4_vk_qwen_q4_k_q8_k_argmax_args; /* 48 B */

int ds4_gpu_qwen_q4_k_q8_k_argmax_tensor(
        ds4_gpu_tensor *out_idx, const void *model_map,
        uint64_t model_size, uint64_t weight_offset, uint32_t in_dim,
        uint32_t n_vocab, const ds4_gpu_tensor *input_q8_k) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ds4_gpu_commands_active() || !out_idx || !model_map ||
        !input_q8_k || n_vocab == 0u || in_dim == 0u ||
        (in_dim & 255u) != 0u ||
        g_vk.pipeline_subgroup_size != DS4_VK_WAVE32 ||
        !g_vk.has_integer_dot4 || !g_vk.has_subgroup_clustered ||
        ds4_gpu_tensor_bytes(out_idx) < sizeof(int32_t)) return 0;

    const uint64_t blocks_per_row = in_dim / 256u;
    if (blocks_per_row > UINT64_MAX / 144u) return 0;
    const uint64_t row_bytes = blocks_per_row * 144u;
    if ((uint64_t)n_vocab > UINT64_MAX / row_bytes) return 0;
    const uint64_t weight_bytes = (uint64_t)n_vocab * row_bytes;
    if (weight_offset > model_size ||
        weight_bytes > model_size - weight_offset ||
        blocks_per_row > UINT64_MAX / 292u ||
        blocks_per_row * 292u > ds4_gpu_tensor_bytes(input_q8_k)) return 0;

    const uint64_t n_tiles64 = ((uint64_t)n_vocab + 31u) / 32u;
    if (n_tiles64 == 0u || n_tiles64 > UINT32_MAX ||
        n_tiles64 > UINT64_MAX / (sizeof(uint32_t) * 2u)) return 0;
    const uint64_t need = n_tiles64 * sizeof(uint32_t) * 2u;
    if (!g_argmax_scratch || g_argmax_scratch_bytes < need) {
        if (g_argmax_scratch) ds4_vk_retire_tensor(g_argmax_scratch);
        g_argmax_scratch = ds4_gpu_tensor_alloc(need);
        g_argmax_scratch_bytes = need;
        if (!g_argmax_scratch) return 0;
    }

    ds4_vk_qwen_q4_k_q8_k_argmax_args args = {
        .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .x = ds4_vk_addr_of(input_q8_k->ptr),
        .scratch = ds4_vk_addr_of(g_argmax_scratch->ptr),
        .out_idx = ds4_vk_addr_of(out_idx->ptr),
        .in_dim = in_dim, .out_dim = n_vocab,
        .stage = 0u, .n_tiles = (uint32_t)n_tiles64,
    };
    if (!args.w || !args.x || !args.scratch || !args.out_idx) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_qwen_q4_k_q8_k_argmax_spv,
        vk_qwen_q4_k_q8_k_argmax_spv_len, NULL);
    if (!pipeline) return 0;
    static bool reported_qwen_q4_argmax;
    if (!reported_qwen_q4_argmax) {
        fprintf(stderr,
                "ds4: Qwen Q4_K x Q8_K fused greedy argmax active\n");
        reported_qwen_q4_argmax = true;
    }
    int ok = ds4_vk_dispatch(pipeline, &args, sizeof(args),
                             (uint32_t)n_tiles64, 1u, 1u);
    if (ok) {
        args.stage = 1u;
        ok = ds4_vk_dispatch(pipeline, &args, sizeof(args), 1u, 1u, 1u);
    }
    return ok;
}

/* TEMP DEBUG: expose the flash scratch for the parity harness. */
ds4_gpu_tensor *ds4_vk_debug_flash_scratch(void) { return g_flash_scratch; }

/* ------------------------------------------------------------------ */
/* FlashAttention decode heads (split-K + reduce)                      */
/* ------------------------------------------------------------------ */

/* Persistent scratch: partials for n_head heads x 32 splits. */
static uint64_t g_flash_scratch_bytes;

/* f16 staging buffer for the raw KV ring: n_raw rows x head_dim halfs.
 * Grows with the retire policy (never freed under in-flight work). */
static int ds4_vk_ensure_flash_kv_f16_scratch(uint64_t bytes) {
    if (g_flash_kv_f16_scratch && g_flash_kv_f16_bytes >= bytes) return 1;
    ds4_gpu_tensor *nt = ds4_gpu_tensor_alloc(bytes);
    if (!nt) return 0;
    if (g_flash_kv_f16_scratch) ds4_vk_retire_tensor(g_flash_kv_f16_scratch);
    g_flash_kv_f16_scratch = nt;
    g_flash_kv_f16_bytes = bytes;
    return 1;
}

static int ds4_vk_ensure_flash_scratch(uint32_t n_head) {
    const uint64_t need = (uint64_t)n_head * (512u * 32u + 64u) * 4u;
    if (g_flash_scratch && g_flash_scratch_bytes >= need) return 1;
    if (g_flash_scratch) ds4_vk_retire_tensor(g_flash_scratch);
    g_flash_scratch = ds4_gpu_tensor_alloc(need);
    g_flash_scratch_bytes = need;
    return g_flash_scratch != NULL;
}

typedef struct {
    uint64_t q, raw, comp, comp16, cmask, sinks, scratch, dst;
    uint32_t n_raw, raw_cap, raw_start, n_comp, flags;
    uint32_t n_head, head_dim;
    float scale;
    uint32_t n_keys, pad;
} ds4_vk_flash_attn_split_args; /* 92 B */

typedef struct {
    uint64_t scratch, dst;
    uint32_t n_head, n_splits, pad[2];
} ds4_vk_flash_attn_reduce_args; /* 32 B */

/* Campanha 4 (2026-09-28): split multi-head (MH heads por WG, K/V
 * compartilhado entre as heads).  O split de produção é limitado por banda
 * de L2 porque cada uma das 64 heads relê as mesmas linhas de K/V; com
 * MH=2 o tráfego cai ~2x e o microbench M24 mede 186,9 us contra 227,2 us
 * (17,7%) na shape real (n_keys=384), com diferença numérica de 1 ULP.
 * Default OFF (MH=1 = kernel de produção); kill switch
 * `DS4_VK_ATTN_DECODE_MH=<2|4|8>` liga. */
static VkPipeline flash_attn_split_mh_pipeline(uint32_t mh) {
    VkSpecializationMapEntry me = { .constantID = 0u, .offset = 0u,
                                    .size = sizeof(uint32_t) };
    VkSpecializationInfo spec = { .mapEntryCount = 1u, .pMapEntries = &me,
                                  .dataSize = sizeof(uint32_t),
                                  .pData = &mh };
    return ds4_vk_pipeline_get_named(vk_flash_attn_split_mh_spv,
                                     vk_flash_attn_split_mh_spv_len, &spec,
                                     "flash_attn_split_mh");
}

int ds4_gpu_attention_decode_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        uint32_t                n_comp,
        const ds4_gpu_tensor *comp_mask,
        uint32_t                use_mask,
        uint32_t                n_head,
        uint32_t                head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !model_map || !q || !raw_kv ||
        n_raw == 0 || n_head == 0 || head_dim != 512 ||
        raw_cap < n_raw || raw_start >= raw_cap ||
        n_raw > UINT32_MAX - n_comp || n_raw + n_comp > 8192u ||
        (n_comp != 0 && !comp_kv) || (use_mask != 0 && !comp_mask))
        return 0;

    const uint64_t q_bytes = (uint64_t)n_head * head_dim * sizeof(float);
    const uint64_t raw_bytes = (uint64_t)raw_cap * head_dim * sizeof(float);
    const uint64_t comp_bytes = (uint64_t)n_comp * head_dim *
                                (comp_kv_f16 ? sizeof(uint16_t)
                                             : sizeof(float));
    const uint64_t sink_bytes = (uint64_t)n_head * sizeof(float);
    const uint64_t mask_bytes = (uint64_t)n_comp * sizeof(float);
    /* The split kernel loops over every 32-row block (ic0 = iwg, += 32),
     * which is exactly the Metal NSG=1 geometry for any n_keys; NSG>1
     * in Metal is only more parallelism (more waves), never a different
     * result, so the Vulkan 32-wave form covers the full contract range
     * (n_raw + n_comp <= 8192, checked above). */
    if (sinks_offset > model_size || sink_bytes > model_size - sinks_offset ||
        ds4_gpu_tensor_bytes(q) < q_bytes ||
        ds4_gpu_tensor_bytes(raw_kv) < raw_bytes ||
        (n_comp && ds4_gpu_tensor_bytes(comp_kv) < comp_bytes) ||
        (use_mask && ds4_gpu_tensor_bytes(comp_mask) < mask_bytes) ||
        ds4_gpu_tensor_bytes(heads) < q_bytes)
        return 0;
    if (!ds4_vk_ensure_flash_scratch(n_head)) return 0;

    const VkDeviceAddress qa = ds4_vk_addr_of(q->ptr);
    const VkDeviceAddress ra = ds4_vk_addr_of(raw_kv->ptr);
    /* Stage the raw ring into a contiguous f16 buffer (Metal parity:
     * the split reads halfs natively -- halves the K/V traffic and
     * drops the in-kernel f16r ALU). The ring values are already
     * f16-exact, so the conversion is exact; the staging kernel keeps
     * the RNE path for the parity harness's arbitrary f32 data. */
    const uint64_t stage_bytes = (uint64_t)n_raw * head_dim * 2;
    if (!ds4_vk_ensure_flash_kv_f16_scratch(stage_bytes)) return 0;
    const VkDeviceAddress s16a = ds4_vk_addr_of(g_flash_kv_f16_scratch->ptr);
    if (!s16a) return 0;
    const VkDeviceAddress ca = n_comp ? ds4_vk_addr_of(comp_kv->ptr) : 0;
    const VkDeviceAddress c16a = (n_comp && comp_kv_f16)
                                     ? ds4_vk_addr_of(comp_kv->ptr) : 0;
    const VkDeviceAddress ma = use_mask ? ds4_vk_addr_of(comp_mask->ptr) : 0;
    const VkDeviceAddress sa = ds4_vk_addr_of((const char *)model_map +
                                              sinks_offset);
    const VkDeviceAddress ha = ds4_vk_addr_of(heads->ptr);
    const VkDeviceAddress ta = ds4_vk_addr_of(g_flash_scratch->ptr);
    if (!qa || !ra || !ha || !ta || (n_comp && !ca) || (use_mask && !ma) || !sa)
        return 0;

    VkPipeline split = ds4_vk_pipeline_get(vk_flash_attn_split_spv,
                                           vk_flash_attn_split_spv_len, NULL);
    VkPipeline reduce = ds4_vk_pipeline_get(vk_flash_attn_reduce_spv,
                                            vk_flash_attn_reduce_spv_len, NULL);
    VkPipeline stage = ds4_vk_pipeline_get(vk_kv_stage_f16_spv,
                                           vk_kv_stage_f16_spv_len, NULL);
    if (!split || !reduce || !stage) return 0;

    typedef struct {
        uint64_t raw, dst;
        uint32_t n_raw, raw_cap, raw_start, head_dim, pad;
    } stage_args_t; /* 32 B */
    stage_args_t sargs = { .raw = ra, .dst = s16a, .n_raw = n_raw,
                           .raw_cap = raw_cap, .raw_start = raw_start,
                           .head_dim = head_dim };
    if (!ds4_vk_dispatch(stage, &sargs, sizeof(sargs), n_raw, 1, 1))
        return 0;

    ds4_vk_flash_attn_split_args args = {
        .q = qa, .raw = s16a, .comp = ca, .comp16 = c16a, .cmask = ma,
        .sinks = sa, .scratch = ta, .dst = ha,
        .n_raw = n_raw, .raw_cap = raw_cap, .raw_start = raw_start,
        .n_comp = n_comp,
        .flags = (comp_kv_f16 ? 1u : 0u) | (use_mask ? 2u : 0u),
        .n_head = n_head, .head_dim = head_dim,
        .scale = 1.0f / sqrtf((float)head_dim),
        .n_keys = n_raw + n_comp };
    if (getenv("DS4_VK_TRACE_ATTN")) {
        fprintf(stderr, "ds4: attn q=%llx raw=%llx comp=%llx cmask=%llx sinks=%llx scratch=%llx dst=%llx\n"
                        "    n_raw=%u raw_cap=%u raw_start=%u n_comp=%u flags=%u n_head=%u scale=%f n_keys=%u\n",
                (unsigned long long)qa, (unsigned long long)ra,
                (unsigned long long)ca, (unsigned long long)ma,
                (unsigned long long)sa, (unsigned long long)ta,
                (unsigned long long)ha,
                n_raw, raw_cap, raw_start, n_comp,
                (comp_kv_f16 ? 1u : 0u) | (use_mask ? 2u : 0u),
                n_head, args.scale, args.n_keys);
    }
    /* Grid sizing: one wave per (head, 32-row block) -- the split loop
     * covers any n_keys (ic0 = iwg; ic0 += 32), so the grid must be
     * ceil(n_keys/32), NOT the fixed 32 the Metal NSG=1 template used
     * (the Metal dispatch covers up to 1024 keys; beyond that it raises
     * NSG). The fixed (n_head, 32) grid left 1984 of 2048 waves idle
     * for the small n_keys of the decode path (12-128): measured 322 us
     * vs 104 us with (n_head, ceil(n_keys/32)) -- ~2/3 of the stage was
     * idle-wave launch overhead. The reduce gets n_splits so empty
     * partial slots never corrupt the merge. */
    /* MH heads por workgroup (campanha 4, PROMOVIDO): reusa os mesmos push
     * constants e o mesmo contrato numérico; só o grid.x muda.  M24:
     * n_keys=384 216,9 -> 178,0 us (-18%), n_keys=1024 387,3 -> 269,0 us
     * (-30,5%).  E2E par: F1024 +0,6% (ruído), F4096 c1024 +2,8%; a
     * trajetória de 16 tokens é byte-idêntica ao caminho antigo e a parity
     * passa com o mesmo oráculo.  Kill switch `DS4_VK_ATTN_DECODE_MH=0`
     * (ou =1) volta ao kernel de produção; 4/8 ficam para experimentos. */
    uint32_t mh = 2u;
    {
        const char *mh_env = getenv("DS4_VK_ATTN_DECODE_MH");
        if (mh_env && mh_env[0]) {
            const long v = strtol(mh_env, NULL, 10);
            if (v == 0 || v == 1) mh = 1u;
            else if ((v == 2 || v == 4 || v == 8) &&
                     n_head % (uint32_t)v == 0u)
                mh = (uint32_t)v;
        }
    }
    if (n_head % mh != 0u) mh = 1u;
    if (mh > 1u) {
        VkPipeline split_mh = flash_attn_split_mh_pipeline(mh);
        if (!split_mh) return 0;
        split = split_mh;
    }
    uint32_t n_splits = (args.n_keys + 31u) / 32u;
    /* Campanha 4 (2026-09-28): o split-K é contraproducente nas shapes de
     * decode M=1 — M24 mede split+reduce 215,7 us com 12 splits contra
     * 92,5 us com 1 (n_keys=384), e 467 us com 32 contra 89 us
     * (n_keys=1024); o tempo com 1 split é praticamente constante.  O
     * limite `DS4_VK_ATTN_DECODE_SPLITS` permite o A/B (default = grid de
     * produção, ceil(n_keys/32)); o resultado muda em últimos bits porque
     * a ordem do softmax online muda (validar logits/trajetória). */
    {
        const char *sp_env = getenv("DS4_VK_ATTN_DECODE_SPLITS");
        if (sp_env && sp_env[0]) {
            const long v = strtol(sp_env, NULL, 10);
            if (v >= 1 && v <= 32) {
                if ((uint32_t)v < n_splits) n_splits = (uint32_t)v;
            }
        }
    }
    if (!ds4_vk_dispatch(split, &args, sizeof(args), n_head / mh, n_splits, 1))
        return 0;

    ds4_vk_flash_attn_reduce_args rargs = { .scratch = ta, .dst = ha,
                                            .n_head = n_head,
                                            .n_splits = n_splits };
    return ds4_vk_dispatch(reduce, &rargs, sizeof(rargs), n_head, 1, 1);
}

int ds4_gpu_attention_decode_heads_rope_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        uint32_t                n_comp,
        const ds4_gpu_tensor *comp_mask,
        uint32_t                use_mask,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                n_rot,
        uint32_t                pos0,
        uint32_t                n_ctx_orig,
        float                   freq_base,
        float                   freq_scale,
        float                   ext_factor,
        float                   attn_factor,
        float                   beta_fast,
        float                   beta_slow,
        int                    *fused_inv_rope) {
    (void)n_rot; (void)pos0; (void)n_ctx_orig; (void)freq_base;
    (void)freq_scale; (void)ext_factor; (void)attn_factor;
    (void)beta_fast; (void)beta_slow;
    if (fused_inv_rope) *fused_inv_rope = 0;
    return ds4_gpu_attention_decode_heads_tensor(
            heads, model_map, model_size, sinks_offset, q, raw_kv,
            n_raw, raw_cap, raw_start, comp_kv, comp_kv_f16, n_comp,
            comp_mask, use_mask, n_head, head_dim);
}

/* ------------------------------------------------------------------ */
/* FP8 KV: E4M3FN round-trip quantize + fused raw-cache store          */
/* ------------------------------------------------------------------ */

int ds4_gpu_dsv4_fp8_kv_quantize_tensor(
        ds4_gpu_tensor *x,
        uint32_t          n_tok,
        uint32_t          head_dim,
        uint32_t          n_rot) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!x || n_tok == 0 || head_dim == 0 || n_rot > head_dim) return 0;
    if (n_rot == head_dim) return 1; /* nothing to quantize */
    if (ds4_gpu_tensor_bytes(x) < (uint64_t)n_tok * head_dim * 4) return 0;

    const VkDeviceAddress xa = ds4_vk_addr_of(x->ptr);
    if (!xa) return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_kv_fp8_quantize_spv,
                                       vk_kv_fp8_quantize_spv_len, NULL);
    if (!p) return 0;

    typedef struct {
        uint64_t x;
        uint32_t head_dim, n_tok, n_rot, pad;
    } args_t; /* 28 B */
    args_t args = { .x = xa, .head_dim = head_dim, .n_tok = n_tok,
                    .n_rot = n_rot };
    return ds4_vk_dispatch(p, &args, sizeof(args), n_tok, 1, 1);
}

int ds4_gpu_kv_fp8_store_raw_tensor(
        ds4_gpu_tensor *kv,
        ds4_gpu_tensor *raw_cache,
        uint32_t          raw_cap,
        uint32_t          row,
        uint32_t          head_dim,
        uint32_t          n_rot) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!kv || !raw_cache || raw_cap == 0 || row >= raw_cap ||
        head_dim == 0 || n_rot > head_dim) return 0;
    if (ds4_gpu_tensor_bytes(kv) < (uint64_t)head_dim * 4 ||
        ds4_gpu_tensor_bytes(raw_cache) < (uint64_t)raw_cap * head_dim * 4)
        return 0;

    const VkDeviceAddress ka = ds4_vk_addr_of(kv->ptr);
    const VkDeviceAddress ra = ds4_vk_addr_of(raw_cache->ptr);
    if (!ka || !ra) return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_kv_fp8_store_spv,
                                       vk_kv_fp8_store_spv_len, NULL);
    if (!p) return 0;

    typedef struct {
        uint64_t kv, raw;
        uint32_t head_dim, n_rot, raw_row, pad;
    } args_t; /* 32 B */
    args_t args = { .kv = ka, .raw = ra, .head_dim = head_dim,
                    .n_rot = n_rot, .raw_row = row };
    return ds4_vk_dispatch(p, &args, sizeof(args), 1, 1, 1);
}

/* ------------------------------------------------------------------ */
/* Fused Q/KV RMS norm (+ KV RoPE tail + FP8/raw store, decode)        */
/* ------------------------------------------------------------------ */

int ds4_gpu_dsv4_qkv_rms_norm_rows_tensor(
        ds4_gpu_tensor       *q_out,
        const ds4_gpu_tensor *q,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                q_weight_offset,
        uint32_t                q_n,
        ds4_gpu_tensor       *kv_out,
        const ds4_gpu_tensor *kv,
        uint64_t                kv_weight_offset,
        uint32_t                kv_n,
        uint32_t                rows,
        float                   eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!q_out || !q || !kv_out || !kv || q_n == 0 || kv_n == 0 || rows == 0 ||
        (q_n & 3u) != 0 || (kv_n & 3u) != 0) return 0;

    const uint64_t q_row = (uint64_t)q_n * 4;
    const uint64_t kv_row = (uint64_t)kv_n * 4;
    if (ds4_gpu_tensor_bytes(q) < q_row * rows ||
        ds4_gpu_tensor_bytes(q_out) < q_row * rows ||
        ds4_gpu_tensor_bytes(kv) < kv_row * rows ||
        ds4_gpu_tensor_bytes(kv_out) < kv_row * rows)
        return 0;
    if (q_weight_offset > model_size || q_row > model_size - q_weight_offset ||
        kv_weight_offset > model_size || kv_row > model_size - kv_weight_offset)
        return 0;

    const VkDeviceAddress qa = ds4_vk_addr_of(q->ptr);
    const VkDeviceAddress qwa = ds4_vk_addr_of((const char *)model_map + q_weight_offset);
    const VkDeviceAddress qda = ds4_vk_addr_of(q_out->ptr);
    const VkDeviceAddress ka = ds4_vk_addr_of(kv->ptr);
    const VkDeviceAddress kwa = ds4_vk_addr_of((const char *)model_map + kv_weight_offset);
    const VkDeviceAddress kda = ds4_vk_addr_of(kv_out->ptr);
    if (!qa || !qwa || !qda || !ka || !kwa || !kda) return 0;

    VkPipeline p = ds4_vk_pipeline_get(vk_qkv_rms_norm_spv,
                                       vk_qkv_rms_norm_spv_len, NULL);
    if (!p) return 0;

    typedef struct {
        uint64_t q_src, q_w, q_dst, kv_src, kv_w, kv_dst;
        uint32_t q_n, kv_n, rows;
        float eps;
        uint32_t pad;
    } args_t; /* 76 B */
    args_t args = { .q_src = qa, .q_w = qwa, .q_dst = qda,
                    .kv_src = ka, .kv_w = kwa, .kv_dst = kda,
                    .q_n = q_n, .kv_n = kv_n, .rows = rows, .eps = eps };
    return ds4_vk_dispatch(p, &args, sizeof(args), rows, 2, 1);
}

int ds4_gpu_dsv4_qkv_rms_norm_kv_rope_fp8_store_tensor(
        ds4_gpu_tensor       *q_out,
        const ds4_gpu_tensor *q,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              q_weight_offset,
        uint32_t              q_n,
        ds4_gpu_tensor       *kv_out,
        const ds4_gpu_tensor *kv,
        uint64_t              kv_weight_offset,
        uint32_t              kv_n,
        ds4_gpu_tensor       *raw_cache,
        uint64_t              raw_cap,
        uint32_t              raw_row,
        uint32_t              n_rot,
        uint32_t              pos0,
        uint32_t              n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow,
        float                 eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!q_out || !q || !kv_out || !kv || !raw_cache ||
        q_n == 0 || kv_n == 0 || (q_n & 3u) != 0 || (kv_n & 3u) != 0 ||
        n_rot > kv_n || (n_rot & 1u) != 0 || raw_row >= raw_cap ||
        raw_cap == 0) return 0;

    const uint64_t q_row = (uint64_t)q_n * 4;
    const uint64_t kv_row = (uint64_t)kv_n * 4;
    if (ds4_gpu_tensor_bytes(q) < q_row ||
        ds4_gpu_tensor_bytes(q_out) < q_row ||
        ds4_gpu_tensor_bytes(kv) < kv_row ||
        ds4_gpu_tensor_bytes(kv_out) < kv_row ||
        ds4_gpu_tensor_bytes(raw_cache) < raw_cap * kv_row)
        return 0;
    if (q_weight_offset > model_size || q_row > model_size - q_weight_offset ||
        kv_weight_offset > model_size || kv_row > model_size - kv_weight_offset)
        return 0;

    const VkDeviceAddress qa = ds4_vk_addr_of(q->ptr);
    const VkDeviceAddress qwa = ds4_vk_addr_of((const char *)model_map + q_weight_offset);
    const VkDeviceAddress qda = ds4_vk_addr_of(q_out->ptr);
    const VkDeviceAddress ka = ds4_vk_addr_of(kv->ptr);
    const VkDeviceAddress kwa = ds4_vk_addr_of((const char *)model_map + kv_weight_offset);
    const VkDeviceAddress kda = ds4_vk_addr_of(kv_out->ptr);
    const VkDeviceAddress ra = ds4_vk_addr_of(raw_cache->ptr);
    if (!qa || !qwa || !qda || !ka || !kwa || !kda || !ra) return 0;

    VkPipeline p = ds4_vk_pipeline_get(vk_qkv_norm_rope_store_spv,
                                       vk_qkv_norm_rope_store_spv_len, NULL);
    if (!p) return 0;

    typedef struct {
        uint64_t q_src, q_w, q_dst, kv_src, kv_w, kv_dst, raw;
        uint32_t q_n, kv_n;
        float eps;
        uint32_t n_dims, n_ctx_orig, pos0;
        float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
        uint32_t raw_row, pad;
    } args_t; /* 116 B */
    args_t args = { .q_src = qa, .q_w = qwa, .q_dst = qda,
                    .kv_src = ka, .kv_w = kwa, .kv_dst = kda, .raw = ra,
                    .q_n = q_n, .kv_n = kv_n, .eps = eps,
                    .n_dims = n_rot, .n_ctx_orig = n_ctx_orig, .pos0 = pos0,
                    .freq_base = freq_base, .freq_scale = freq_scale,
                    .ext_factor = ext_factor, .attn_factor = attn_factor,
                    .beta_fast = beta_fast, .beta_slow = beta_slow,
                    .raw_row = raw_row };
    return ds4_vk_dispatch(p, &args, sizeof(args), 1, 2, 1);
}

/* ------------------------------------------------------------------ */
/* indexer scores (sparse-compressed attention)                        */
/* ------------------------------------------------------------------ */

/* Shared push-constant block for both indexer score kernels (80 B). */
typedef struct {
    uint64_t q, w, comp, scores;
    uint32_t n_comp, n_tokens, n_head, head_dim;
    uint32_t pos0, ratio;
    uint32_t q_token_stride, q_head_stride;
    uint32_t w_token_stride, comp_row_stride, score_token_stride;
    float scale;
} ds4_vk_indexer_scores_args;

/* Decode: one token, one workgroup (128 thr) per compressed row. Direct
 * mirror of kernel_dsv4_indexer_score_one_direct (fp32, no masking):
 *   score[row] = sum_h relu(dot(q[h], comp[row])) * w[h] * scale
 * Requires head_dim == 128 and n_head % 4 == 0 (DS4F: 64x128). */
/* Campanha 5 (2026-09-28): score_one multi-linha.  O kernel de produção
 * usa 1 WG de 128 threads por linha comprimida e relê o q inteiro (32 KB)
 * em cada uma — a M26 mede 921 us para n_comp=16384 (~560 GB/s de L2).
 * Com R linhas por WG o q é carregado 1x por head e reusado em R dots
 * (M27: -50% em n_comp=16384, -42% em 4096, -21% em 1024; R=8 é o ótimo).
 * Mesma expressão por head e mesma ordem de acumulação; diferença medida
 * de 1 ULP (8,9e-08).  Default OFF (0); kill switch
 * `DS4_VK_INDEXER_ROWS=0` e valores 2..16 para experimento. */
static VkPipeline indexer_score_rows_pipeline(uint32_t rows) {
    VkSpecializationMapEntry me = { .constantID = 0u, .offset = 0u,
                                    .size = sizeof(uint32_t) };
    VkSpecializationInfo spec = { .mapEntryCount = 1u, .pMapEntries = &me,
                                  .dataSize = sizeof(uint32_t),
                                  .pData = &rows };
    return ds4_vk_pipeline_get_named(vk_indexer_score_rows_spv,
                                     vk_indexer_score_rows_spv_len, &spec,
                                     "indexer_score_rows");
}

int ds4_gpu_indexer_score_one_tensor(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *index_comp,
        uint32_t                n_comp,
        uint32_t                n_head,
        uint32_t                head_dim,
        float                   scale) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!scores || !q || !weights || !index_comp ||
        n_comp == 0 || n_head == 0 || head_dim == 0) return 0;
    if (head_dim != 128 || (n_head & 3u) != 0) {
        fprintf(stderr, "ds4: indexer_score_one requires head_dim 128, "
                        "n_head %% 4 == 0 (got %u x %u)\n", n_head, head_dim);
        return 0;
    }
    if (ds4_gpu_tensor_bytes(q) < (uint64_t)n_head * head_dim * 4 ||
        ds4_gpu_tensor_bytes(weights) < (uint64_t)n_head * 4 ||
        ds4_gpu_tensor_bytes(index_comp) < (uint64_t)n_comp * head_dim * 4 ||
        ds4_gpu_tensor_bytes(scores) < (uint64_t)n_comp * 4)
        return 0;

    ds4_vk_indexer_scores_args args = {
        .q = ds4_vk_addr_of(q->ptr),
        .w = ds4_vk_addr_of(weights->ptr),
        .comp = ds4_vk_addr_of(index_comp->ptr),
        .scores = ds4_vk_addr_of(scores->ptr),
        .n_comp = n_comp,
        .n_tokens = 1,
        .n_head = n_head,
        .head_dim = head_dim,
        .pos0 = 0,
        .ratio = 4,
        .q_token_stride = (uint64_t)n_head * head_dim * 4,
        .q_head_stride = (uint64_t)head_dim * 4,
        .w_token_stride = (uint64_t)n_head * 4,
        .comp_row_stride = (uint64_t)head_dim * 4,
        .score_token_stride = (uint64_t)n_comp * 4,
        .scale = scale,
    };
    if (!args.q || !args.w || !args.comp || !args.scores) return 0;

    /* Campanha 5 (PROMOVIDO): R adaptativo — 4 linhas/WG até n_comp 4096
     * (M27: -21% em 1024, -31% em 2048) e 8 acima (-42% em 4096, -48% em
     * 8192, -50% em 16384).  E2E: F1024 idêntico (indexer inativo), F8192
     * dumps byte-idênticos, F32K 8,56 -> 8,82 t/s (+3,0%); in-situ o
     * score_one cai 440 -> 228 us/chamada (-48%).  Kill switch
     * `DS4_VK_INDEXER_ROWS=0` (produção); 2..16 força um valor. */
    uint32_t rows = n_comp >= 4096u ? 8u : 4u;
    {
        const char *rr = getenv("DS4_VK_INDEXER_ROWS");
        if (rr && rr[0]) {
            const long v = strtol(rr, NULL, 10);
            if (v == 0 || v == 1) rows = 0u;
            else if (v >= 2 && v <= 16) rows = (uint32_t)v;
        }
    }
    if (rows >= 2u) {
        VkPipeline pr = indexer_score_rows_pipeline(rows);
        if (pr) {
            return ds4_vk_dispatch(pr, &args, sizeof(args),
                                   (n_comp + rows - 1u) / rows, 1, 1);
        }
    }
    VkPipeline p = ds4_vk_pipeline_get(vk_indexer_score_one_spv,
                                       vk_indexer_score_one_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args), n_comp, 1, 1);
}

/* Batch (prefill / multi-token): tiled 8-token x 32-comp workgroups, mirror
 * of kernel_dsv4_indexer_scores_tiled (f16 staging by default; f32 staging
 * in quality mode via the QUALITY specialization constant):
 *   score[t][c] = sum_h relu(dot(Q[t,h], K[c])) * W[t][h] * scale
 * comps >= (pos0+t+1)/ratio are -INF. head_dim must be 128. */
static int ds4_vk_indexer_scores_batch_impl(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *index_comp,
        uint32_t                n_comp,
        uint32_t                n_tokens,
        uint32_t                pos0,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                ratio,
        float                   scale) {
    if (!scores || !q || !weights || !index_comp ||
        n_comp == 0 || n_tokens == 0 || n_head == 0 || head_dim == 0 ||
        ratio == 0) return 0;
    if (head_dim != 128) {
        fprintf(stderr, "ds4: indexer_scores_batch requires head_dim 128 "
                        "(got %u)\n", head_dim);
        return 0;
    }
    if (ds4_gpu_tensor_bytes(q) < (uint64_t)n_tokens * n_head * head_dim * 4 ||
        ds4_gpu_tensor_bytes(weights) < (uint64_t)n_tokens * n_head * 4 ||
        ds4_gpu_tensor_bytes(index_comp) < (uint64_t)n_comp * head_dim * 4 ||
        ds4_gpu_tensor_bytes(scores) < (uint64_t)n_comp * n_tokens * 4)
        return 0;

    ds4_vk_indexer_scores_args args = {
        .q = ds4_vk_addr_of(q->ptr),
        .w = ds4_vk_addr_of(weights->ptr),
        .comp = ds4_vk_addr_of(index_comp->ptr),
        .scores = ds4_vk_addr_of(scores->ptr),
        .n_comp = n_comp,
        .n_tokens = n_tokens,
        .n_head = n_head,
        .head_dim = head_dim,
        .pos0 = pos0,
        .ratio = ratio,
        .q_token_stride = (uint64_t)n_head * head_dim * 4,
        .q_head_stride = (uint64_t)head_dim * 4,
        .w_token_stride = (uint64_t)n_head * 4,
        .comp_row_stride = (uint64_t)head_dim * 4,
        .score_token_stride = (uint64_t)n_comp * 4,
        .scale = scale,
    };
    if (!args.q || !args.w || !args.comp || !args.scores) return 0;

    /* QUALITY spec constant: 0 = f16 staging (Metal default), 1 = f32. */
    const uint32_t quality = g_quality ? 1u : 0u;
    VkSpecializationMapEntry me = { .constantID = 0, .offset = 0,
                                    .size = sizeof(quality) };
    VkSpecializationInfo spec = { .mapEntryCount = 1, .pMapEntries = &me,
                                  .dataSize = sizeof(quality),
                                  .pData = &quality };
    VkPipeline p = ds4_vk_pipeline_get(vk_indexer_scores_batch_spv,
                                       vk_indexer_scores_batch_spv_len, &spec);
    if (!p) return 0;
    const uint32_t gx = (n_comp + 31u) / 32u;
    const uint32_t gy = (n_tokens + 7u) / 8u;
    return ds4_vk_dispatch(p, &args, sizeof(args), gx, gy, 1);
}

int ds4_gpu_indexer_scores_prefill_tensor(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *index_comp,
        uint32_t                n_comp,
        uint32_t                n_tokens,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                ratio,
        float                   scale) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return ds4_vk_indexer_scores_batch_impl(scores, q, weights, index_comp,
                                            n_comp, n_tokens, 0, n_head,
                                            head_dim, ratio, scale);
}

int ds4_gpu_indexer_scores_decode_batch_tensor(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *index_comp,
        uint32_t                n_comp,
        uint32_t                n_tokens,
        uint32_t                pos0,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                ratio,
        float                   scale) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return ds4_vk_indexer_scores_batch_impl(scores, q, weights, index_comp,
                                            n_comp, n_tokens, pos0, n_head,
                                            head_dim, ratio, scale);
}

/* ------------------------------------------------------------------ */
/* indexer top-k (bitonic block sort + binary-search merge passes)     */
/* ------------------------------------------------------------------ */

static VkPipeline ds4_vk_pipeline_spec(const unsigned char *spv, size_t len,
                                       uint32_t value, const char *name) {
    /* One specialization constant at ID 0 (workgroup size / NTH / MT). */
    VkSpecializationMapEntry me = { .constantID = 0, .offset = 0,
                                    .size = sizeof(value) };
    VkSpecializationInfo spec = { .mapEntryCount = 1, .pMapEntries = &me,
                                  .dataSize = sizeof(value),
                                  .pData = &value };
    /* Direct _named call (bypasses the tag macro: the name is explicit). */
    return ds4_vk_pipeline_get_named(spv, len, &spec, name);
}

int ds4_gpu_indexer_topk_tensor(
        ds4_gpu_tensor       *selected,
        const ds4_gpu_tensor *scores,
        uint32_t                n_comp,
        uint32_t                n_tokens,
        uint32_t                top_k) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!selected || !scores || n_comp == 0 || n_tokens == 0 ||
        top_k == 0 || top_k > n_comp) return 0;
    if (ds4_gpu_tensor_bytes(scores) < (uint64_t)n_comp * n_tokens * 4 ||
        ds4_gpu_tensor_bytes(selected) < (uint64_t)top_k * n_tokens * 4)
        return 0;

    /* Geometry mirrors the Metal host code: largest power of two nth with
     * 2*nth <= max_threads (256 here; the result is identical for any nth
     * because the network sorts a total order). */
    uint32_t nth = 1;
    while (nth < n_comp && (uint64_t)2u * nth <= 256u) nth *= 2u;
    const uint32_t npr = (n_comp + nth - 1u) / nth;
    const uint32_t block_top_k = top_k < nth ? top_k : nth;
    uint32_t work_width = top_k;
    if (npr > 1) {
        const uint32_t last_block = n_comp - (npr - 1u) * nth;
        work_width = (npr - 1u) * block_top_k +
                     (last_block < block_top_k ? last_block : block_top_k);
    }
    const int one_pass = npr <= 1;
    const uint64_t scratch_bytes = (uint64_t)work_width * n_tokens * 4 *
                                   (one_pass ? 1u : 2u);
    if (!g_topk_scratch || g_topk_scratch_bytes < scratch_bytes) {
        if (g_topk_scratch) { ds4_vk_retire_tensor(g_topk_scratch); }
        g_topk_scratch = ds4_gpu_tensor_alloc(scratch_bytes);
        if (!g_topk_scratch) return 0;
        g_topk_scratch_bytes = scratch_bytes;
    }

    const VkDeviceAddress scores_a = ds4_vk_addr_of(scores->ptr);
    const VkDeviceAddress sel_a = ds4_vk_addr_of(selected->ptr);
    const VkDeviceAddress scratch_a = ds4_vk_addr_of(g_topk_scratch->ptr);
    if (!scores_a || !sel_a || !scratch_a) return 0;

    typedef struct {
        uint64_t src0, dst;
        uint32_t ne00, ne01, nb01, ne0, top_k;
    } block_args_t; /* 40 B */
    block_args_t ba = { .src0 = scores_a,
                        .dst = one_pass ? sel_a : scratch_a,
                        .ne00 = n_comp, .ne01 = n_tokens,
                        .nb01 = (uint64_t)n_comp * 4,
                        .ne0 = work_width, .top_k = block_top_k };
    VkPipeline p = ds4_vk_pipeline_spec(vk_topk_block_spv,
                                        vk_topk_block_spv_len, nth,
                                        "topk_block");
    if (!p) return 0;
    if (!ds4_vk_dispatch(p, &ba, sizeof(ba), npr * n_tokens, 1, 1)) return 0;

    typedef struct {
        uint64_t src0, tmp, dst;
        uint32_t ne00, ne01, nb01, ne0, top_k, len;
    } merge_args_t; /* 56 B */
    uint32_t len = block_top_k;
    uint64_t cur_off = 0, next_off = (uint64_t)work_width * n_tokens * 4;
    while (len < work_width) {
        const uint32_t nm = (work_width + 2u * len - 1u) / (2u * len);
        const int final_merge = nm == 1;
        uint32_t merge_threads = len < 512u ? len : 512u;
        if (merge_threads == 0) merge_threads = 1;

        merge_args_t ma = { .src0 = scores_a,
                            .tmp = scratch_a + cur_off,
                            .dst = final_merge ? sel_a : scratch_a + next_off,
                            .ne00 = n_comp, .ne01 = n_tokens,
                            .nb01 = (uint64_t)n_comp * 4,
                            .ne0 = work_width,
                            .top_k = final_merge ? top_k : work_width,
                            .len = len };
        VkPipeline mp = ds4_vk_pipeline_spec(vk_topk_merge_spv,
                                             vk_topk_merge_spv_len,
                                             merge_threads, "topk_merge");
        if (!mp) return 0;
        if (!ds4_vk_dispatch(mp, &ma, sizeof(ma), nm * n_tokens, 1, 1))
            return 0;
        const uint64_t t = cur_off; cur_off = next_off; next_off = t;
        len *= 2u;
    }
    return 1;
}

int ds4_gpu_qwen_qsa_select_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *query,
        const ds4_gpu_tensor *raw_keys,
        uint32_t                n_kv,
        uint32_t                n_head,
        uint32_t                key_dim,
        uint32_t                compress_ratio,
        uint32_t                top_k) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!selected || !scores || !query || !raw_keys || n_kv == 0 ||
        top_k == 0 || top_k > n_kv || n_head != 4u || key_dim != 128u ||
        compress_ratio != 4u)
        return 0;
    if (ds4_gpu_tensor_bytes(query) < (uint64_t)n_head * key_dim * 4u ||
        ds4_gpu_tensor_bytes(raw_keys) < (uint64_t)n_kv * key_dim * 4u ||
        ds4_gpu_tensor_bytes(scores) < (uint64_t)n_kv * 4u ||
        ds4_gpu_tensor_bytes(selected) < (uint64_t)top_k * 4u)
        return 0;

    typedef struct {
        uint64_t q, keys, scores;
        uint32_t n_kv, n_head, key_dim, ratio;
        uint64_t norm;
        uint32_t normalize_keys, position_base, rotary_dim;
        float freq_base;
    } args_t; /* 64 B */
    args_t args = {
        .q = ds4_vk_addr_of(query->ptr),
        .keys = ds4_vk_addr_of(raw_keys->ptr),
        .scores = ds4_vk_addr_of(scores->ptr),
        .n_kv = n_kv,
        .n_head = n_head,
        .key_dim = key_dim,
        .ratio = compress_ratio,
        .norm = 0,
        .normalize_keys = 0,
        .position_base = 0,
        .rotary_dim = 0,
        .freq_base = 0.0f,
    };
    if (!args.q || !args.keys || !args.scores) return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_qwen_qsa_select_spv,
                                       vk_qwen_qsa_select_spv_len, NULL);
    if (!p) return 0;
    const uint32_t n_blocks = (n_kv + compress_ratio - 1u) /
                              compress_ratio;
    if (!ds4_vk_dispatch(p, &args, sizeof(args), n_blocks, 1, 1)) return 0;
    return ds4_gpu_indexer_topk_tensor(selected, scores, n_kv, 1, top_k);
}

int ds4_gpu_qwen_qsa_select_model_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *query,
        const ds4_gpu_tensor *raw_keys,
        uint32_t                n_kv,
        uint32_t                n_head,
        uint32_t                key_dim,
        uint32_t                compress_ratio,
        uint32_t                top_k,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                norm_offset,
        uint32_t                rotary_dim,
        float                   freq_base) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!selected || !scores || !query || !raw_keys || !model_map ||
        n_kv == 0 || top_k == 0 || top_k > n_kv || n_head != 4u ||
        key_dim != 128u || compress_ratio != 4u || rotary_dim != 64u ||
        freq_base <= 0.0f || norm_offset > model_size ||
        (uint64_t)key_dim * sizeof(float) > model_size - norm_offset)
        return 0;
    if (ds4_gpu_tensor_bytes(query) < (uint64_t)n_head * key_dim * 4u ||
        ds4_gpu_tensor_bytes(raw_keys) < (uint64_t)n_kv * key_dim * 4u ||
        ds4_gpu_tensor_bytes(scores) < (uint64_t)n_kv * 4u ||
        ds4_gpu_tensor_bytes(selected) < (uint64_t)top_k * 4u)
        return 0;

    typedef struct {
        uint64_t q, keys, scores;
        uint32_t n_kv, n_head, key_dim, ratio;
        uint64_t norm;
        uint32_t normalize_keys, position_base, rotary_dim;
        float freq_base;
    } args_t; /* 64 B */
    args_t args = {
        .q = ds4_vk_addr_of(query->ptr),
        .keys = ds4_vk_addr_of(raw_keys->ptr),
        .scores = ds4_vk_addr_of(scores->ptr),
        .n_kv = n_kv,
        .n_head = n_head,
        .key_dim = key_dim,
        .ratio = compress_ratio,
        .norm = ds4_vk_addr_of((const char *)model_map + norm_offset),
        .normalize_keys = 1u,
        .position_base = 0u,
        .rotary_dim = rotary_dim,
        .freq_base = freq_base,
    };
    if (!args.q || !args.keys || !args.scores || !args.norm) return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_qwen_qsa_select_spv,
                                       vk_qwen_qsa_select_spv_len, NULL);
    if (!p) return 0;
    const uint32_t n_blocks = (n_kv + compress_ratio - 1u) /
                              compress_ratio;
    if (!ds4_vk_dispatch(p, &args, sizeof(args), n_blocks, 1, 1)) return 0;
    return ds4_gpu_indexer_topk_tensor(selected, scores, n_kv, 1, top_k);
}

int ds4_gpu_qwen_qsa_select_model_batch_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *counts,
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *query,
        const ds4_gpu_tensor *raw_keys,
        uint32_t              n_tokens,
        uint32_t              position,
        uint32_t              n_ctx,
        uint32_t              selected_cap,
        uint32_t              n_head,
        uint32_t              key_dim,
        uint32_t              compress_ratio,
        const void            *model_map,
        uint64_t              model_size,
        uint64_t              norm_offset,
        uint32_t              rotary_dim,
        float                 freq_base,
        uint32_t             *selected_stride) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!selected || !counts || !scores || !query || !raw_keys ||
        !model_map || !selected_stride || n_tokens == 0u || n_ctx == 0u ||
        position > n_ctx || n_tokens > n_ctx - position ||
        selected_cap == 0u || n_head != 4u || key_dim != 128u ||
        compress_ratio != 4u || rotary_dim != 64u || freq_base <= 0.0f ||
        norm_offset > model_size ||
        (uint64_t)key_dim * sizeof(float) > model_size - norm_offset)
        return 0;

    const uint32_t top_k = n_ctx < selected_cap ? n_ctx : selected_cap;
    const uint64_t q_stride = (uint64_t)n_head * key_dim;
    const uint64_t score_stride = n_ctx;
    if ((uint64_t)n_tokens * q_stride * sizeof(float) >
            ds4_gpu_tensor_bytes(query) ||
        (uint64_t)n_ctx * key_dim * sizeof(float) >
            ds4_gpu_tensor_bytes(raw_keys) ||
        (uint64_t)n_tokens * score_stride * sizeof(float) >
            ds4_gpu_tensor_bytes(scores) ||
        (uint64_t)n_tokens * sizeof(uint32_t) >
            ds4_gpu_tensor_bytes(counts) ||
        (uint64_t)n_tokens * top_k * sizeof(uint32_t) >
            ds4_gpu_tensor_bytes(selected))
        return 0;

    typedef struct {
        uint64_t q, keys, scores, norm, counts;
        uint32_t n_tokens, n_ctx, position, n_head, key_dim, ratio;
        uint32_t selected_cap, q_token_stride, score_token_stride, rotary_dim;
        float freq_base;
    } args_t;
    args_t args = {
        .q = ds4_vk_addr_of(query->ptr),
        .keys = ds4_vk_addr_of(raw_keys->ptr),
        .scores = ds4_vk_addr_of(scores->ptr),
        .norm = ds4_vk_addr_of((const char *)model_map + norm_offset),
        .counts = ds4_vk_addr_of(counts->ptr),
        .n_tokens = n_tokens,
        .n_ctx = n_ctx,
        .position = position,
        .n_head = n_head,
        .key_dim = key_dim,
        .ratio = compress_ratio,
        .selected_cap = selected_cap,
        .q_token_stride = (uint32_t)q_stride,
        .score_token_stride = (uint32_t)score_stride,
        .rotary_dim = rotary_dim,
        .freq_base = freq_base,
    };
    if (!args.q || !args.keys || !args.scores || !args.norm || !args.counts)
        return 0;
    VkPipeline p = ds4_vk_pipeline_get(
        vk_qwen_qsa_select_batch_spv, vk_qwen_qsa_select_batch_spv_len, NULL);
    if (!p) return 0;
    const uint32_t n_blocks = (n_ctx + compress_ratio - 1u) /
                              compress_ratio;
    if (!ds4_vk_dispatch(p, &args, sizeof(args), n_blocks, n_tokens, 1))
        return 0;
    if (!ds4_gpu_indexer_topk_tensor(
            selected, scores, n_ctx, n_tokens, top_k))
        return 0;
    *selected_stride = top_k;
    return 1;
}

int ds4_gpu_qwen_qsa_select_packed_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *query,
        const ds4_gpu_tensor *packed_keys,
        uint32_t              n_kv,
        uint32_t              n_head,
        uint32_t              key_dim,
        uint32_t              compress_ratio,
        uint32_t              top_k,
        uint32_t              packed_type) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!selected || !scores || !query || !packed_keys || n_kv == 0 ||
        top_k == 0 || top_k > n_kv || n_head != 4u || key_dim != 128u ||
        compress_ratio != 4u || (packed_type != 1u && packed_type != 2u))
        return 0;
    const uint64_t key_elems = (uint64_t)n_kv * key_dim;
    if (ds4_gpu_tensor_bytes(query) < (uint64_t)n_head * key_dim * 4u ||
        ds4_gpu_tensor_bytes(packed_keys) < key_elems * 2u ||
        ds4_gpu_tensor_bytes(scores) < (uint64_t)n_kv * 4u ||
        ds4_gpu_tensor_bytes(selected) < (uint64_t)top_k * 4u)
        return 0;

    typedef struct {
        uint64_t q, keys, scores;
        uint32_t n_kv, n_head, key_dim, ratio;
        uint32_t packed_type;
    } args_t; /* 44 B */
    args_t args = {
        .q = ds4_vk_addr_of(query->ptr),
        .keys = ds4_vk_addr_of(packed_keys->ptr),
        .scores = ds4_vk_addr_of(scores->ptr),
        .n_kv = n_kv,
        .n_head = n_head,
        .key_dim = key_dim,
        .ratio = compress_ratio,
        .packed_type = packed_type,
    };
    if (!args.q || !args.keys || !args.scores) return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_qwen_qsa_select_f16_spv,
                                       vk_qwen_qsa_select_f16_spv_len, NULL);
    if (!p) return 0;
    const uint32_t n_blocks = (n_kv + compress_ratio - 1u) /
                              compress_ratio;
    if (!ds4_vk_dispatch(p, &args, sizeof(args), n_blocks, 1, 1)) return 0;
    return ds4_gpu_indexer_topk_tensor(selected, scores, n_kv, 1, top_k);
}

int ds4_gpu_qwen_qsa_select_f16_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *query,
        const ds4_gpu_tensor *packed_keys,
        uint32_t              n_kv,
        uint32_t              n_head,
        uint32_t              key_dim,
        uint32_t              compress_ratio,
        uint32_t              top_k) {
    return ds4_gpu_qwen_qsa_select_packed_tensor(
        selected, scores, query, packed_keys, n_kv, n_head, key_dim,
        compress_ratio, top_k, 1u);
}

int ds4_gpu_qwen_attention_indexed_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_k,
        const ds4_gpu_tensor *raw_v,
        const ds4_gpu_tensor *selected,
        uint32_t                n_kv,
        uint32_t                n_selected,
        uint32_t                n_head,
        uint32_t                n_head_kv,
        uint32_t                head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!dst || !q || !raw_k || !raw_v || !selected || n_kv == 0 ||
        n_selected == 0 || n_selected > n_kv || n_head == 0 ||
        n_head_kv == 0 || n_head % n_head_kv != 0 || head_dim != 256u)
        return 0;
    const uint64_t q_bytes = (uint64_t)n_head * head_dim * 4u;
    const uint64_t kv_bytes = (uint64_t)n_kv * n_head_kv * head_dim * 4u;
    const uint64_t selected_bytes = (uint64_t)n_selected * 4u;
    if (ds4_gpu_tensor_bytes(q) < q_bytes ||
        ds4_gpu_tensor_bytes(raw_k) < kv_bytes ||
        ds4_gpu_tensor_bytes(raw_v) < kv_bytes ||
        ds4_gpu_tensor_bytes(selected) < selected_bytes ||
        ds4_gpu_tensor_bytes(dst) < q_bytes)
        return 0;

    typedef struct {
        uint64_t q, key, value, selected, dst;
        uint32_t n_head, n_head_kv, head_dim, n_selected;
        float scale;
    } args_t; /* 60 B */
    args_t args = {
        .q = ds4_vk_addr_of(q->ptr),
        .key = ds4_vk_addr_of(raw_k->ptr),
        .value = ds4_vk_addr_of(raw_v->ptr),
        .selected = ds4_vk_addr_of(selected->ptr),
        .dst = ds4_vk_addr_of(dst->ptr),
        .n_head = n_head,
        .n_head_kv = n_head_kv,
        .head_dim = head_dim,
        .n_selected = n_selected,
        .scale = 1.0f / sqrtf((float)head_dim),
    };
    if (!args.q || !args.key || !args.value || !args.selected || !args.dst)
        return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_qwen_attention_indexed_spv,
                                       vk_qwen_attention_indexed_spv_len,
                                       NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args), n_head, 1, 1);
}

int ds4_gpu_qwen_attention_indexed_f16_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_k,
        const ds4_gpu_tensor *raw_v,
        const ds4_gpu_tensor *selected,
        uint32_t              n_kv,
        uint32_t              n_selected,
        uint32_t              n_head,
        uint32_t              n_head_kv,
        uint32_t              head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!dst || !q || !raw_k || !raw_v || !selected || n_kv == 0 ||
        n_selected == 0 || n_selected > n_kv || n_head == 0 ||
        n_head_kv == 0 || n_head % n_head_kv != 0 || head_dim != 256u)
        return 0;
    const uint64_t q_bytes = (uint64_t)n_head * head_dim * 4u;
    const uint64_t kv_elems = (uint64_t)n_kv * n_head_kv * head_dim;
    const uint64_t packed_kv_bytes = kv_elems * 2u;
    const uint64_t selected_bytes = (uint64_t)n_selected * 4u;
    if (ds4_gpu_tensor_bytes(q) < q_bytes ||
        ds4_gpu_tensor_bytes(raw_k) < packed_kv_bytes ||
        ds4_gpu_tensor_bytes(raw_v) < packed_kv_bytes ||
        ds4_gpu_tensor_bytes(selected) < selected_bytes ||
        ds4_gpu_tensor_bytes(dst) < q_bytes)
        return 0;

    typedef struct {
        uint64_t q, key, value, selected, dst;
        uint32_t n_head, n_head_kv, head_dim, n_selected;
        float scale;
    } args_t; /* 60 B */
    args_t args = {
        .q = ds4_vk_addr_of(q->ptr),
        .key = ds4_vk_addr_of(raw_k->ptr),
        .value = ds4_vk_addr_of(raw_v->ptr),
        .selected = ds4_vk_addr_of(selected->ptr),
        .dst = ds4_vk_addr_of(dst->ptr),
        .n_head = n_head,
        .n_head_kv = n_head_kv,
        .head_dim = head_dim,
        .n_selected = n_selected,
        .scale = 1.0f / sqrtf((float)head_dim),
    };
    if (!args.q || !args.key || !args.value || !args.selected || !args.dst)
        return 0;
    VkPipeline p = ds4_vk_pipeline_get(
        vk_qwen_attention_indexed_f16_spv,
        vk_qwen_attention_indexed_f16_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args), n_head, 1, 1);
}

int ds4_gpu_qwen_attention_indexed_packed_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_k,
        const ds4_gpu_tensor *raw_v,
        const ds4_gpu_tensor *selected,
        uint32_t              n_kv,
        uint32_t              n_selected,
        uint32_t              n_head,
        uint32_t              n_head_kv,
        uint32_t              head_dim,
        uint32_t              key_type,
        uint32_t              value_type) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!dst || !q || !raw_k || !raw_v || !selected || n_kv == 0 ||
        n_selected == 0 || n_selected > n_kv || n_head == 0 ||
        n_head_kv == 0 || n_head % n_head_kv != 0 || head_dim != 256u ||
        key_type > 2u || value_type > 2u)
        return 0;
    const uint64_t q_bytes = (uint64_t)n_head * head_dim * 4u;
    const uint64_t kv_elems = (uint64_t)n_kv * n_head_kv * head_dim;
    const uint64_t key_bytes = kv_elems * (key_type ? 2u : 4u);
    const uint64_t value_bytes = kv_elems * (value_type ? 2u : 4u);
    const uint64_t selected_bytes = (uint64_t)n_selected * 4u;
    if (ds4_gpu_tensor_bytes(q) < q_bytes ||
        ds4_gpu_tensor_bytes(raw_k) < key_bytes ||
        ds4_gpu_tensor_bytes(raw_v) < value_bytes ||
        ds4_gpu_tensor_bytes(selected) < selected_bytes ||
        ds4_gpu_tensor_bytes(dst) < q_bytes)
        return 0;

    typedef struct {
        uint64_t q, key_f32, key_f16, value_f32, value_f16, selected, dst;
        uint32_t n_head, n_head_kv, head_dim, n_selected;
        uint32_t key_type, value_type;
        float scale;
    } args_t; /* 84 B */
    args_t args = {
        .q = ds4_vk_addr_of(q->ptr),
        .key_f32 = ds4_vk_addr_of(raw_k->ptr),
        .key_f16 = ds4_vk_addr_of(raw_k->ptr),
        .value_f32 = ds4_vk_addr_of(raw_v->ptr),
        .value_f16 = ds4_vk_addr_of(raw_v->ptr),
        .selected = ds4_vk_addr_of(selected->ptr),
        .dst = ds4_vk_addr_of(dst->ptr),
        .n_head = n_head,
        .n_head_kv = n_head_kv,
        .head_dim = head_dim,
        .n_selected = n_selected,
        .key_type = key_type,
        .value_type = value_type,
        .scale = 1.0f / sqrtf((float)head_dim),
    };
    if (!args.q || !args.key_f32 || !args.value_f32 || !args.selected ||
        !args.dst)
        return 0;
    VkPipeline p = ds4_vk_pipeline_get(
        vk_qwen_attention_indexed_mixed_spv,
        vk_qwen_attention_indexed_mixed_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args), n_head, 1, 1);
}

int ds4_gpu_qwen_attention_indexed_pipe2_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_k,
        const ds4_gpu_tensor *raw_v,
        const ds4_gpu_tensor *selected,
        uint32_t              n_kv,
        uint32_t              n_selected,
        uint32_t              n_head,
        uint32_t              n_head_kv,
        uint32_t              head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    /* The scheduling probe is intentionally restricted to the production
     * BF16 QSA shape.  It retains one query head per Wave32 workgroup and
     * primes only one future selected slot. */
    if (!dst || !q || !raw_k || !raw_v || !selected || n_kv == 0 ||
        n_selected == 0 || n_selected > n_kv || n_selected > 2051u ||
        n_head == 0 || n_head_kv == 0 || n_head % n_head_kv != 0 ||
        head_dim != 256u)
        return 0;
    const uint64_t q_bytes = (uint64_t)n_head * head_dim * 4u;
    const uint64_t kv_elems = (uint64_t)n_kv * n_head_kv * head_dim;
    const uint64_t packed_kv_bytes = kv_elems * 2u;
    const uint64_t selected_bytes = (uint64_t)n_selected * 4u;
    if (ds4_gpu_tensor_bytes(q) < q_bytes ||
        ds4_gpu_tensor_bytes(raw_k) < packed_kv_bytes ||
        ds4_gpu_tensor_bytes(raw_v) < packed_kv_bytes ||
        ds4_gpu_tensor_bytes(selected) < selected_bytes ||
        ds4_gpu_tensor_bytes(dst) < q_bytes)
        return 0;

    typedef struct {
        uint64_t q, key_f32, key_f16, value_f32, value_f16, selected, dst;
        uint32_t n_head, n_head_kv, head_dim, n_selected;
        uint32_t key_type, value_type;
        float scale;
    } args_t;
    args_t args = {
        .q = ds4_vk_addr_of(q->ptr),
        .key_f32 = ds4_vk_addr_of(raw_k->ptr),
        .key_f16 = ds4_vk_addr_of(raw_k->ptr),
        .value_f32 = ds4_vk_addr_of(raw_v->ptr),
        .value_f16 = ds4_vk_addr_of(raw_v->ptr),
        .selected = ds4_vk_addr_of(selected->ptr),
        .dst = ds4_vk_addr_of(dst->ptr),
        .n_head = n_head,
        .n_head_kv = n_head_kv,
        .head_dim = head_dim,
        .n_selected = n_selected,
        .key_type = 2u,
        .value_type = 2u,
        .scale = 1.0f / sqrtf((float)head_dim),
    };
    if (!args.q || !args.key_f32 || !args.value_f32 || !args.selected ||
        !args.dst)
        return 0;
    VkPipeline p = ds4_vk_pipeline_get(
        vk_qwen_attention_indexed_pipe2_spv,
        vk_qwen_attention_indexed_pipe2_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args), n_head, 1, 1);
}

int ds4_gpu_qwen_attention_indexed_online_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_k,
        const ds4_gpu_tensor *raw_v,
        const ds4_gpu_tensor *selected,
        uint32_t              n_kv,
        uint32_t              n_selected,
        uint32_t              n_head,
        uint32_t              n_head_kv,
        uint32_t              head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    /* The streaming probe is restricted to the production BF16 QSA shape.
     * It retains one query head per Wave32 workgroup and removes only the
     * selected-score cache; no query-head grouping or cache-format change is
     * hidden in this wrapper. */
    if (!dst || !q || !raw_k || !raw_v || !selected || n_kv == 0 ||
        n_selected == 0 || n_selected > n_kv || n_selected > 2051u ||
        n_head != 24u || n_head_kv != 2u || head_dim != 256u)
        return 0;
    const uint64_t q_bytes = (uint64_t)n_head * head_dim * 4u;
    const uint64_t kv_elems = (uint64_t)n_kv * n_head_kv * head_dim;
    const uint64_t packed_kv_bytes = kv_elems * 2u;
    const uint64_t selected_bytes = (uint64_t)n_selected * 4u;
    if (ds4_gpu_tensor_bytes(q) < q_bytes ||
        ds4_gpu_tensor_bytes(raw_k) < packed_kv_bytes ||
        ds4_gpu_tensor_bytes(raw_v) < packed_kv_bytes ||
        ds4_gpu_tensor_bytes(selected) < selected_bytes ||
        ds4_gpu_tensor_bytes(dst) < q_bytes)
        return 0;

    typedef struct {
        uint64_t q, key_f32, key_f16, value_f32, value_f16, selected, dst;
        uint32_t n_head, n_head_kv, head_dim, n_selected;
        uint32_t key_type, value_type;
        float scale;
    } args_t;
    args_t args = {
        .q = ds4_vk_addr_of(q->ptr),
        .key_f32 = ds4_vk_addr_of(raw_k->ptr),
        .key_f16 = ds4_vk_addr_of(raw_k->ptr),
        .value_f32 = ds4_vk_addr_of(raw_v->ptr),
        .value_f16 = ds4_vk_addr_of(raw_v->ptr),
        .selected = ds4_vk_addr_of(selected->ptr),
        .dst = ds4_vk_addr_of(dst->ptr),
        .n_head = n_head,
        .n_head_kv = n_head_kv,
        .head_dim = head_dim,
        .n_selected = n_selected,
        .key_type = 2u,
        .value_type = 2u,
        .scale = 1.0f / sqrtf((float)head_dim),
    };
    if (!args.q || !args.key_f32 || !args.value_f32 || !args.selected ||
        !args.dst)
        return 0;
    VkPipeline p = ds4_vk_pipeline_get(
        vk_qwen_attention_indexed_online_spv,
        vk_qwen_attention_indexed_online_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args), n_head, 1, 1);
}

/* Compact-K/V online consumer.  The compact tensors contain exact BF16 rows
 * in selected-list order: [slot][kv_head][head_dim].  The separate gather
 * dispatch keeps ownership and timing explicit in the decode graph. */
int ds4_gpu_qwen_attention_indexed_online_compact_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *compact_k,
        const ds4_gpu_tensor *compact_v,
        uint32_t              n_selected,
        uint32_t              n_head,
        uint32_t              n_head_kv,
        uint32_t              head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!dst || !q || !compact_k || !compact_v || n_selected == 0u ||
        n_selected > 2051u || n_head != 24u || n_head_kv != 2u ||
        head_dim != 256u)
        return 0;
    const uint64_t q_bytes = (uint64_t)n_head * head_dim * sizeof(float);
    const uint64_t compact_bytes =
        (uint64_t)n_selected * n_head_kv * head_dim * sizeof(uint16_t);
    if (ds4_gpu_tensor_bytes(q) < q_bytes ||
        ds4_gpu_tensor_bytes(dst) < q_bytes ||
        ds4_gpu_tensor_bytes(compact_k) < compact_bytes ||
        ds4_gpu_tensor_bytes(compact_v) < compact_bytes)
        return 0;

    typedef struct {
        uint64_t q, compact_key, compact_value, dst;
        uint32_t n_head, n_head_kv, head_dim, n_selected;
        float scale;
    } args_t; /* 52 B; std430 scalar tail is naturally 4-byte aligned */
    args_t args = {
        .q = ds4_vk_addr_of(q->ptr),
        .compact_key = ds4_vk_addr_of(compact_k->ptr),
        .compact_value = ds4_vk_addr_of(compact_v->ptr),
        .dst = ds4_vk_addr_of(dst->ptr),
        .n_head = n_head,
        .n_head_kv = n_head_kv,
        .head_dim = head_dim,
        .n_selected = n_selected,
        .scale = 1.0f / sqrtf((float)head_dim),
    };
    if (!args.q || !args.compact_key || !args.compact_value || !args.dst)
        return 0;
    VkPipeline p = ds4_vk_pipeline_get(
        vk_qwen_attention_indexed_online_compact_spv,
        vk_qwen_attention_indexed_online_compact_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args), n_head, 1, 1);
}

/* M=1 compact-K/V tiled consumer.  One workgroup owns one KV head, stages
 * each selected K/V tile once in LDS, and services the twelve query heads
 * mapped to that KV head with independent Wave32 online-softmax state. */
int ds4_gpu_qwen_attention_indexed_tiled_compact_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *compact_k,
        const ds4_gpu_tensor *compact_v,
        uint32_t              n_selected,
        uint32_t              n_head,
        uint32_t              n_head_kv,
        uint32_t              head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!dst || !q || !compact_k || !compact_v || n_selected == 0u ||
        n_selected > 2051u || n_head != 24u || n_head_kv != 2u ||
        head_dim != 256u)
        return 0;
    const uint64_t q_bytes = (uint64_t)n_head * head_dim * sizeof(float);
    const uint64_t compact_bytes =
        (uint64_t)n_selected * n_head_kv * head_dim * sizeof(uint16_t);
    if (ds4_gpu_tensor_bytes(q) < q_bytes ||
        ds4_gpu_tensor_bytes(dst) < q_bytes ||
        ds4_gpu_tensor_bytes(compact_k) < compact_bytes ||
        ds4_gpu_tensor_bytes(compact_v) < compact_bytes)
        return 0;
    typedef struct {
        uint64_t q, compact_key, compact_value, dst;
        uint32_t n_head, n_head_kv, head_dim, n_selected;
        float scale;
    } args_t;
    args_t args = {
        .q = ds4_vk_addr_of(q->ptr),
        .compact_key = ds4_vk_addr_of(compact_k->ptr),
        .compact_value = ds4_vk_addr_of(compact_v->ptr),
        .dst = ds4_vk_addr_of(dst->ptr),
        .n_head = n_head,
        .n_head_kv = n_head_kv,
        .head_dim = head_dim,
        .n_selected = n_selected,
        .scale = 1.0f / sqrtf((float)head_dim),
    };
    if (!args.q || !args.compact_key || !args.compact_value || !args.dst)
        return 0;
    VkPipeline p = ds4_vk_pipeline_get(
        vk_qwen_attention_indexed_tiled_compact_spv,
        vk_qwen_attention_indexed_tiled_compact_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args), n_head_kv, 1, 1);
}

/* Split-K M=1 compact-K/V tiled consumer, stage 1 (partials).  The selected
 * slot range is split across `n_splits` workgroups per KV head; each
 * workgroup emits an unnormalized (m, l, O) partial consumed by the reduce
 * dispatch.  This exists to shorten the serial 2049-slot critical path of
 * the production tiled consumer (one workgroup per KV head). */
int ds4_gpu_qwen_attention_indexed_tiled_compact_splitk_tensor(
        ds4_gpu_tensor       *partial_o,
        ds4_gpu_tensor       *partial_ml,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *compact_k,
        const ds4_gpu_tensor *compact_v,
        uint32_t              n_selected,
        uint32_t              n_head,
        uint32_t              n_head_kv,
        uint32_t              head_dim,
        uint32_t              n_splits) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!partial_o || !partial_ml || !q || !compact_k || !compact_v ||
        n_selected == 0u || n_selected > 2051u || n_head != 24u ||
        n_head_kv != 2u || head_dim != 256u ||
        n_splits < 2u || n_splits > 16u)
        return 0;
    const uint64_t q_bytes = (uint64_t)n_head * head_dim * sizeof(float);
    const uint64_t compact_bytes =
        (uint64_t)n_selected * n_head_kv * head_dim * sizeof(uint16_t);
    const uint64_t partial_o_bytes =
        (uint64_t)n_head * n_splits * head_dim * sizeof(float);
    const uint64_t partial_ml_bytes =
        (uint64_t)n_head * n_splits * 2u * sizeof(float);
    if (ds4_gpu_tensor_bytes(q) < q_bytes ||
        ds4_gpu_tensor_bytes(compact_k) < compact_bytes ||
        ds4_gpu_tensor_bytes(compact_v) < compact_bytes ||
        ds4_gpu_tensor_bytes(partial_o) < partial_o_bytes ||
        ds4_gpu_tensor_bytes(partial_ml) < partial_ml_bytes)
        return 0;
    const uint32_t split_chunk =
        (n_selected + n_splits - 1u) / n_splits;

    typedef struct {
        uint64_t q, compact_key, compact_value, partial_o, partial_ml;
        uint32_t n_head, n_head_kv, head_dim, n_selected;
        uint32_t n_splits, split_chunk;
        float scale;
    } args_t;
    args_t args = {
        .q = ds4_vk_addr_of(q->ptr),
        .compact_key = ds4_vk_addr_of(compact_k->ptr),
        .compact_value = ds4_vk_addr_of(compact_v->ptr),
        .partial_o = ds4_vk_addr_of(partial_o->ptr),
        .partial_ml = ds4_vk_addr_of(partial_ml->ptr),
        .n_head = n_head,
        .n_head_kv = n_head_kv,
        .head_dim = head_dim,
        .n_selected = n_selected,
        .n_splits = n_splits,
        .split_chunk = split_chunk,
        .scale = 1.0f / sqrtf((float)head_dim),
    };
    if (!args.q || !args.compact_key || !args.compact_value ||
        !args.partial_o || !args.partial_ml)
        return 0;
    VkPipeline p = ds4_vk_pipeline_get(
        vk_qwen_attention_indexed_tiled_compact_splitk_spv,
        vk_qwen_attention_indexed_tiled_compact_splitk_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args),
                           n_head_kv * n_splits, 1, 1);
}

/* Split-K M=1 raw-K/V consumer, stage 1 (partials).  Same contract as
 * ds4_gpu_qwen_attention_indexed_tiled_compact_splitk_tensor(), but each
 * selected slot row is read from the raw packed-BF16 cache through
 * selected[]; the caller skips the compact gather dispatch.  The gather
 * only copies BF16 bits, so the stages produce bit-identical partials and
 * the existing numerical policy carries over unchanged. */
int ds4_gpu_qwen_attention_indexed_tiled_raw_splitk_tensor(
        ds4_gpu_tensor       *partial_o,
        ds4_gpu_tensor       *partial_ml,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_k,
        const ds4_gpu_tensor *raw_v,
        const ds4_gpu_tensor *selected,
        uint32_t              n_selected,
        uint32_t              n_head,
        uint32_t              n_head_kv,
        uint32_t              head_dim,
        uint32_t              n_splits,
        uint32_t              kv_head_base,
        uint32_t              kv_heads_total) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!partial_o || !partial_ml || !q || !raw_k || !raw_v || !selected ||
        n_selected == 0u || n_selected > 2051u || n_head == 0u ||
        n_head_kv == 0u || n_head % n_head_kv != 0u || head_dim != 256u ||
        n_splits < 2u || n_splits > 16u || kv_heads_total == 0u ||
        kv_head_base + n_head_kv > kv_heads_total)
        return 0;
    const uint64_t q_bytes = (uint64_t)n_head * head_dim * sizeof(float);
    const uint64_t partial_o_bytes =
        (uint64_t)n_head * n_splits * head_dim * sizeof(float);
    const uint64_t partial_ml_bytes =
        (uint64_t)n_head * n_splits * 2u * sizeof(float);
    const uint64_t selected_bytes = (uint64_t)n_selected * sizeof(uint32_t);
    if (ds4_gpu_tensor_bytes(q) < q_bytes ||
        ds4_gpu_tensor_bytes(selected) < selected_bytes ||
        ds4_gpu_tensor_bytes(partial_o) < partial_o_bytes ||
        ds4_gpu_tensor_bytes(partial_ml) < partial_ml_bytes)
        return 0;
    const uint32_t split_chunk =
        (n_selected + n_splits - 1u) / n_splits;

    typedef struct {
        uint64_t q, raw_key, raw_value, selected, partial_o, partial_ml;
        uint32_t n_head, n_head_kv, kv_head_base, kv_heads_total;
        uint32_t head_dim, n_selected;
        uint32_t n_splits, split_chunk;
        float scale;
    } args_t;
    args_t args = {
        .q = ds4_vk_addr_of(q->ptr),
        .raw_key = ds4_vk_addr_of(raw_k->ptr),
        .raw_value = ds4_vk_addr_of(raw_v->ptr),
        .selected = ds4_vk_addr_of(selected->ptr),
        .partial_o = ds4_vk_addr_of(partial_o->ptr),
        .partial_ml = ds4_vk_addr_of(partial_ml->ptr),
        .n_head = n_head,
        .n_head_kv = n_head_kv,
        .kv_head_base = kv_head_base,
        .kv_heads_total = kv_heads_total,
        .head_dim = head_dim,
        .n_selected = n_selected,
        .n_splits = n_splits,
        .split_chunk = split_chunk,
        .scale = 1.0f / sqrtf((float)head_dim),
    };
    if (!args.q || !args.raw_key || !args.raw_value || !args.selected ||
        !args.partial_o || !args.partial_ml)
        return 0;
    VkPipeline p = ds4_vk_pipeline_get(
        vk_qwen_attention_indexed_tiled_raw_splitk_spv,
        vk_qwen_attention_indexed_tiled_raw_splitk_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args),
                           n_head_kv * n_splits, 1, 1);
}

/* Split-K stage 2: merge the (m, l, O) partials into the attention output.
 * One workgroup per query head, one invocation per head dimension. */
int ds4_gpu_qwen_attention_indexed_tiled_compact_splitk_reduce_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *partial_o,
        const ds4_gpu_tensor *partial_ml,
        uint32_t              n_head,
        uint32_t              n_splits,
        uint32_t              head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!dst || !partial_o || !partial_ml || n_head == 0u ||
        n_head > 1024u || n_splits < 2u || n_splits > 16u ||
        head_dim != 256u)
        return 0;
    const uint64_t q_bytes = (uint64_t)n_head * head_dim * sizeof(float);
    const uint64_t partial_o_bytes =
        (uint64_t)n_head * n_splits * head_dim * sizeof(float);
    const uint64_t partial_ml_bytes =
        (uint64_t)n_head * n_splits * 2u * sizeof(float);
    if (ds4_gpu_tensor_bytes(dst) < q_bytes ||
        ds4_gpu_tensor_bytes(partial_o) < partial_o_bytes ||
        ds4_gpu_tensor_bytes(partial_ml) < partial_ml_bytes)
        return 0;
    typedef struct {
        uint64_t partial_o, partial_ml, dst;
        uint32_t n_head, n_splits, head_dim, pad;
    } args_t;
    args_t args = {
        .partial_o = ds4_vk_addr_of(partial_o->ptr),
        .partial_ml = ds4_vk_addr_of(partial_ml->ptr),
        .dst = ds4_vk_addr_of(dst->ptr),
        .n_head = n_head,
        .n_splits = n_splits,
        .head_dim = head_dim,
        .pad = 0u,
    };
    if (!args.partial_o || !args.partial_ml || !args.dst) return 0;
    VkPipeline p = ds4_vk_pipeline_get(
        vk_qwen_attention_indexed_tiled_compact_splitk_reduce_spv,
        vk_qwen_attention_indexed_tiled_compact_splitk_reduce_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args), n_head, 1, 1);
}

/* Exact packed-BF16 selected-K/V gather.  The output layout is
 * [selected_slot][KV head][head dimension], with the original BF16 bits
 * copied as packed u32 words.  The compact-online dispatch consumes this
 * scratch in the validated long-context M=1 hybrid. */
int ds4_gpu_qwen_attention_selected_kv_gather_tensor(
        ds4_gpu_tensor       *compact_k,
        ds4_gpu_tensor       *compact_v,
        const ds4_gpu_tensor *raw_k,
        const ds4_gpu_tensor *raw_v,
        const ds4_gpu_tensor *selected,
        uint32_t              n_selected,
        uint32_t              n_head_kv,
        uint32_t              head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!compact_k || !compact_v || !raw_k || !raw_v || !selected ||
        n_selected == 0u || n_selected > 2051u || n_head_kv != 2u ||
        head_dim != 256u)
        return 0;
    const uint64_t compact_bytes =
        (uint64_t)n_selected * n_head_kv * head_dim * sizeof(uint16_t);
    const uint64_t selected_bytes = (uint64_t)n_selected * sizeof(uint32_t);
    if (ds4_gpu_tensor_bytes(compact_k) < compact_bytes ||
        ds4_gpu_tensor_bytes(compact_v) < compact_bytes ||
        ds4_gpu_tensor_bytes(selected) < selected_bytes)
        return 0;
    typedef struct {
        uint64_t raw_key, raw_value, selected, compact_key, compact_value;
        uint32_t n_selected, n_head_kv, head_dim;
    } args_t;
    args_t args = {
        .raw_key = ds4_vk_addr_of(raw_k->ptr),
        .raw_value = ds4_vk_addr_of(raw_v->ptr),
        .selected = ds4_vk_addr_of(selected->ptr),
        .compact_key = ds4_vk_addr_of(compact_k->ptr),
        .compact_value = ds4_vk_addr_of(compact_v->ptr),
        .n_selected = n_selected,
        .n_head_kv = n_head_kv,
        .head_dim = head_dim,
    };
    if (!args.raw_key || !args.raw_value || !args.selected ||
        !args.compact_key || !args.compact_value)
        return 0;
    VkPipeline p = ds4_vk_pipeline_get(
        vk_qwen_attention_selected_kv_gather_spv,
        vk_qwen_attention_selected_kv_gather_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args), n_selected * n_head_kv,
                            1, 1);
}

int ds4_gpu_qwen_attention_indexed_online_batch_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_k,
        const ds4_gpu_tensor *raw_v,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *counts,
        uint32_t              n_tokens,
        uint32_t              position,
        uint32_t              selected_stride,
        uint32_t              n_head,
        uint32_t              n_head_kv,
        uint32_t              head_dim,
        uint32_t              q_head_offset,
        uint32_t              kv_group) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    /* Replicated path: n_head 24 / n_head_kv 2.  TP dense head window
     * (audit #3 etapa 3): n_head is the local count (12), n_head_kv stays 2
     * (the full KV cache is replicated), q_head_offset is the global index
     * of local head 0 and kv_group the global GQA group size. */
    if (!dst || !q || !raw_k || !raw_v || !selected || !counts ||
        n_tokens == 0u || n_head == 0u || n_head > 24u ||
        n_head_kv != 2u || (n_head % n_head_kv) != 0u ||
        head_dim != 256u || selected_stride == 0u || selected_stride > 2051u ||
        q_head_offset + n_head > 24u ||
        (kv_group != 0u && (24u % kv_group) != 0u))
        return 0;
    const uint64_t q_row = (uint64_t)n_head * head_dim;
    const uint64_t kv_row = (uint64_t)n_head_kv * head_dim;
    const uint64_t q_bytes = (uint64_t)n_tokens * q_row * sizeof(float);
    const uint64_t kv_bytes =
        ((uint64_t)position + n_tokens) * kv_row * sizeof(uint16_t);
    const uint64_t selected_bytes =
        (uint64_t)n_tokens * selected_stride * sizeof(uint32_t);
    if (ds4_gpu_tensor_bytes(q) < q_bytes ||
        ds4_gpu_tensor_bytes(dst) < q_bytes ||
        ds4_gpu_tensor_bytes(raw_k) < kv_bytes ||
        ds4_gpu_tensor_bytes(raw_v) < kv_bytes ||
        ds4_gpu_tensor_bytes(selected) < selected_bytes ||
        ds4_gpu_tensor_bytes(counts) < (uint64_t)n_tokens * sizeof(uint32_t))
        return 0;

    typedef struct {
        uint64_t q, key_f32, key_f16, value_f32, value_f16;
        uint64_t selected, counts, dst;
        uint32_t n_tokens, n_head, n_head_kv, head_dim, position;
        uint32_t selected_stride, q_token_stride, dst_token_stride;
        uint32_t key_type, value_type;
        float scale;
        uint32_t q_head_offset, kv_group;
    } args_t;
    args_t args = {
        .q = ds4_vk_addr_of(q->ptr),
        .key_f32 = ds4_vk_addr_of(raw_k->ptr),
        .key_f16 = ds4_vk_addr_of(raw_k->ptr),
        .value_f32 = ds4_vk_addr_of(raw_v->ptr),
        .value_f16 = ds4_vk_addr_of(raw_v->ptr),
        .selected = ds4_vk_addr_of(selected->ptr),
        .counts = ds4_vk_addr_of(counts->ptr),
        .dst = ds4_vk_addr_of(dst->ptr),
        .n_tokens = n_tokens,
        .n_head = n_head,
        .n_head_kv = n_head_kv,
        .head_dim = head_dim,
        .position = position,
        .selected_stride = selected_stride,
        .q_token_stride = (uint32_t)q_row,
        .dst_token_stride = (uint32_t)q_row,
        .key_type = 2u,
        .value_type = 2u,
        .scale = 1.0f / sqrtf((float)head_dim),
        .q_head_offset = q_head_offset,
        .kv_group = kv_group,
    };
    if (!args.q || !args.key_f16 || !args.value_f16 || !args.selected ||
        !args.counts || !args.dst)
        return 0;
    /* WMMA dense-causal path (AUDIT-2026-09-12, opt-in): valid only while the
     * QSA selection covers the full causal prefix (position + n_tokens <=
     * top_k + compress_ratio - 1).  Batched attention then uses cooperative
     * matrices instead of the per-key online dot. */
    {
        const char *wenv = getenv("DS4_QWEN_QSA_WMMA_ATTN");
        const bool wmma = wenv && wenv[0] && strcmp(wenv, "0") != 0 &&
                          strcasecmp(wenv, "false") != 0 &&
                          strcasecmp(wenv, "off") != 0;
        if (wmma && q_head_offset == 0u && kv_group == 0u &&
            (uint64_t)position + n_tokens <= 2051u) {
            typedef struct {
                uint64_t q, key_bf16, value_bf16, dst;
                uint32_t n_tokens, n_head, n_head_kv, head_dim, position;
                uint32_t q_token_stride, dst_token_stride;
                float scale;
            } wmma_args_t; /* 64 B */
            wmma_args_t wa = {
                .q = args.q,
                .key_bf16 = args.key_f16,
                .value_bf16 = args.value_f16,
                .dst = args.dst,
                .n_tokens = n_tokens,
                .n_head = n_head,
                .n_head_kv = n_head_kv,
                .head_dim = head_dim,
                .position = position,
                .q_token_stride = (uint32_t)q_row,
                .dst_token_stride = (uint32_t)q_row,
                .scale = 1.0f / sqrtf((float)head_dim),
            };
            VkPipeline wp = ds4_vk_pipeline_get_named(
                vk_qwen_attention_wmma_dense_spv,
                vk_qwen_attention_wmma_dense_spv_len, NULL,
                "qwen_attention_wmma_dense");
            if (wp) {
                static bool reported_qsa_wmma;
                if (!reported_qsa_wmma) {
                    fprintf(stderr,
                            "ds4: Qwen QSA dense-causal WMMA attention active "
                            "(set DS4_QWEN_QSA_WMMA_ATTN=0 to roll back)\n");
                    reported_qsa_wmma = true;
                }
                return ds4_vk_dispatch(wp, &wa, sizeof(wa),
                                       n_head, (n_tokens + 15u) / 16u, 1u);
            }
        }
    }
    VkPipeline p = ds4_vk_pipeline_get(
        vk_qwen_attention_indexed_online_batch_spv,
        vk_qwen_attention_indexed_online_batch_spv_len, NULL);
    /* GQA-sharing variant (opt-in): four query heads per workgroup reuse the
     * same K/V loads; identical per-head arithmetic. */
    {
        const char *henv = getenv("DS4_QWEN_QSA_ATTN_H4");
        const bool h4 = !henv || !henv[0] ||
                        (strcmp(henv, "0") != 0 &&
                         strcasecmp(henv, "false") != 0 &&
                         strcasecmp(henv, "off") != 0);
        uint32_t hg = 4u;
        if (h4) {
            const char *hgenv = getenv("DS4_QWEN_QSA_ATTN_HG");
            if (hgenv && hgenv[0]) {
                const long v = strtol(hgenv, NULL, 10);
                if (v == 1 || v == 2 || v == 3 || v == 4 || v == 6 ||
                    v == 12)
                    hg = (uint32_t)v;
            }
        }
        if (h4 && (n_head % hg) == 0u &&
            ((n_head / n_head_kv) % hg) == 0u) {
            uint32_t hg_data = hg;
            VkSpecializationMapEntry hg_me = { .constantID = 0, .offset = 0,
                                               .size = sizeof(hg_data) };
            VkSpecializationInfo hg_spec = { .mapEntryCount = 1,
                                             .pMapEntries = &hg_me,
                                             .dataSize = sizeof(hg_data),
                                             .pData = &hg_data };
            VkPipeline hp = ds4_vk_pipeline_get_named(
                vk_qwen_attention_indexed_online_batch_h4_spv,
                vk_qwen_attention_indexed_online_batch_h4_spv_len,
                &hg_spec, "qwen_attention_indexed_online_batch_h4");
            if (hp) {
                static bool reported_qsa_h4;
                if (!reported_qsa_h4) {
                    fprintf(stderr,
                            "ds4: Qwen QSA online attention %u-head GQA "
                            "sharing production path active (set "
                            "DS4_QWEN_QSA_ATTN_H4=0 to roll back)\n", hg);
                    reported_qsa_h4 = true;
                }
                return ds4_vk_dispatch(hp, &args, sizeof(args),
                                       n_head / hg, n_tokens, 1);
            }
        }
    }
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args), n_head, n_tokens, 1);
}

int ds4_gpu_qwen_attention_indexed_online_gqa2_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_k,
        const ds4_gpu_tensor *raw_v,
        const ds4_gpu_tensor *selected,
        uint32_t              n_kv,
        uint32_t              n_selected,
        uint32_t              n_head,
        uint32_t              n_head_kv,
        uint32_t              head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    /* Online GQA2 is deliberately restricted to the exact production Qwen
     * geometry.  Adjacent query heads are paired within a KV group, and the
     * shader keeps two independent online-softmax/output states while
     * sharing each selected index, K row, and V row. */
    if (!dst || !q || !raw_k || !raw_v || !selected || n_kv == 0u ||
        n_selected == 0u || n_selected > n_kv || n_selected > 2051u ||
        n_head != 24u || n_head_kv != 2u || n_head % n_head_kv != 0u ||
        ((n_head / n_head_kv) & 1u) != 0u || head_dim != 256u)
        return 0;
    const uint64_t q_bytes = (uint64_t)n_head * head_dim * 4u;
    const uint64_t kv_elems = (uint64_t)n_kv * n_head_kv * head_dim;
    const uint64_t packed_kv_bytes = kv_elems * 2u;
    const uint64_t selected_bytes = (uint64_t)n_selected * 4u;
    if (ds4_gpu_tensor_bytes(q) < q_bytes ||
        ds4_gpu_tensor_bytes(raw_k) < packed_kv_bytes ||
        ds4_gpu_tensor_bytes(raw_v) < packed_kv_bytes ||
        ds4_gpu_tensor_bytes(selected) < selected_bytes ||
        ds4_gpu_tensor_bytes(dst) < q_bytes)
        return 0;

    typedef struct {
        uint64_t q, key_f32, key_f16, value_f32, value_f16, selected, dst;
        uint32_t n_head, n_head_kv, head_dim, n_selected;
        uint32_t key_type, value_type;
        float scale;
    } args_t;
    args_t args = {
        .q = ds4_vk_addr_of(q->ptr),
        .key_f32 = ds4_vk_addr_of(raw_k->ptr),
        .key_f16 = ds4_vk_addr_of(raw_k->ptr),
        .value_f32 = ds4_vk_addr_of(raw_v->ptr),
        .value_f16 = ds4_vk_addr_of(raw_v->ptr),
        .selected = ds4_vk_addr_of(selected->ptr),
        .dst = ds4_vk_addr_of(dst->ptr),
        .n_head = n_head,
        .n_head_kv = n_head_kv,
        .head_dim = head_dim,
        .n_selected = n_selected,
        .key_type = 2u,
        .value_type = 2u,
        .scale = 1.0f / sqrtf((float)head_dim),
    };
    if (!args.q || !args.key_f32 || !args.value_f32 || !args.selected ||
        !args.dst)
        return 0;
    VkPipeline p = ds4_vk_pipeline_get(
        vk_qwen_attention_indexed_online_gqa2_spv,
        vk_qwen_attention_indexed_online_gqa2_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args), n_head / 2u, 1, 1);
}

/* R6 (AUDIT-2026-09-19 §9): exact GQA reuse for the predictor consumer.
 * The same gqa2 shader, but over the predictor's F32 K/V caches
 * (key_type/value_type = 0).  The per-head arithmetic order is identical to
 * vk_qwen_attention_indexed.comp, so the draft stays bit-exact. */
static int qwen_attention_indexed_gqa2_impl(
        ds4_gpu_tensor *dst, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_k, const ds4_gpu_tensor *raw_v,
        const ds4_gpu_tensor *selected, uint32_t n_kv,
        uint32_t n_selected, uint32_t n_head, uint32_t n_head_kv,
        uint32_t head_dim, uint32_t key_type, uint32_t value_type) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    /* The experiment is deliberately limited to the production Qwen GQA
     * geometry.  The shader pairs adjacent query heads, so the repetition
     * count must itself contain an even number of query heads. */
    if (!dst || !q || !raw_k || !raw_v || !selected || n_kv == 0 ||
        n_selected == 0 || n_selected > n_kv || n_selected > 2051u ||
        n_head != 24u || n_head_kv != 2u || n_head % n_head_kv != 0u ||
        ((n_head / n_head_kv) & 1u) != 0u || head_dim != 256u)
        return 0;
    const uint64_t q_bytes = (uint64_t)n_head * head_dim * 4u;
    const uint64_t kv_elems = (uint64_t)n_kv * n_head_kv * head_dim;
    const uint64_t packed_kv_bytes = kv_elems * 2u;
    const uint64_t selected_bytes = (uint64_t)n_selected * 4u;
    if (ds4_gpu_tensor_bytes(q) < q_bytes ||
        ds4_gpu_tensor_bytes(raw_k) < packed_kv_bytes ||
        ds4_gpu_tensor_bytes(raw_v) < packed_kv_bytes ||
        ds4_gpu_tensor_bytes(selected) < selected_bytes ||
        ds4_gpu_tensor_bytes(dst) < q_bytes)
        return 0;

    typedef struct {
        uint64_t q, key_f32, key_f16, value_f32, value_f16, selected, dst;
        uint32_t n_head, n_head_kv, head_dim, n_selected;
        uint32_t key_type, value_type;
        float scale;
    } args_t;
    /* GLSL consumes 84 bytes through `scale` at offset 80; C rounds the
     * naturally 8-byte-aligned struct size to 88, as the existing packed
     * attention wrapper does. */
    args_t args = {
        .q = ds4_vk_addr_of(q->ptr),
        .key_f32 = ds4_vk_addr_of(raw_k->ptr),
        .key_f16 = ds4_vk_addr_of(raw_k->ptr),
        .value_f32 = ds4_vk_addr_of(raw_v->ptr),
        .value_f16 = ds4_vk_addr_of(raw_v->ptr),
        .selected = ds4_vk_addr_of(selected->ptr),
        .dst = ds4_vk_addr_of(dst->ptr),
        .n_head = n_head,
        .n_head_kv = n_head_kv,
        .head_dim = head_dim,
        .n_selected = n_selected,
        .key_type = key_type,
        .value_type = value_type,
        .scale = 1.0f / sqrtf((float)head_dim),
    };
    if (!args.q || !args.key_f32 || !args.value_f32 || !args.selected ||
        !args.dst)
        return 0;
    VkPipeline p = ds4_vk_pipeline_get(
        vk_qwen_attention_indexed_gqa2_spv,
        vk_qwen_attention_indexed_gqa2_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args), n_head / 2u, 1, 1);
}

int ds4_gpu_qwen_attention_indexed_gqa2_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_k,
        const ds4_gpu_tensor *raw_v,
        const ds4_gpu_tensor *selected,
        uint32_t              n_kv,
        uint32_t              n_selected,
        uint32_t              n_head,
        uint32_t              n_head_kv,
        uint32_t              head_dim) {
    return qwen_attention_indexed_gqa2_impl(
        dst, q, raw_k, raw_v, selected, n_kv, n_selected, n_head, n_head_kv,
        head_dim, 2u, 2u);
}

int ds4_gpu_qwen_attention_indexed_gqa2_f32_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_k,
        const ds4_gpu_tensor *raw_v,
        const ds4_gpu_tensor *selected,
        uint32_t              n_kv,
        uint32_t              n_selected,
        uint32_t              n_head,
        uint32_t              n_head_kv,
        uint32_t              head_dim) {
    return qwen_attention_indexed_gqa2_impl(
        dst, q, raw_k, raw_v, selected, n_kv, n_selected, n_head, n_head_kv,
        head_dim, 0u, 0u);
}

int ds4_gpu_qwen_attention_indexed_mixed_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_k,
        const ds4_gpu_tensor *raw_v,
        const ds4_gpu_tensor *selected,
        uint32_t              n_kv,
        uint32_t              n_selected,
        uint32_t              n_head,
        uint32_t              n_head_kv,
        uint32_t              head_dim,
        bool                  key_is_f16,
        bool                  value_is_f16) {
    return ds4_gpu_qwen_attention_indexed_packed_tensor(
        dst, q, raw_k, raw_v, selected, n_kv, n_selected, n_head,
        n_head_kv, head_dim, key_is_f16 ? 1u : 0u,
        value_is_f16 ? 1u : 0u);
}

int ds4_gpu_qwen_attention_indexed_hybrid_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *cold_k,
        const ds4_gpu_tensor *cold_v,
        const ds4_gpu_tensor *hot_k,
        const ds4_gpu_tensor *hot_v,
        const ds4_gpu_tensor *selected,
        uint32_t              n_kv,
        uint32_t              n_selected,
        uint32_t              n_head,
        uint32_t              n_head_kv,
        uint32_t              head_dim,
        uint32_t              hot_start,
        uint32_t              hot_window) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!dst || !q || !cold_k || !cold_v || !hot_k || !hot_v || !selected ||
        n_kv == 0 || n_selected == 0 || n_selected > n_kv || n_head == 0 ||
        n_head_kv == 0 || n_head % n_head_kv != 0 || head_dim != 256u ||
        hot_window == 0 || hot_start > n_kv)
        return 0;
    const uint64_t q_bytes = (uint64_t)n_head * head_dim * 4u;
    /* The cold view is a compact prefix of cells [0, hot_start), not a
     * full n_kv snapshot.  At the beginning of a context hot_start is zero;
     * requiring n_kv rows here incorrectly rejects the first transition to
     * position one when hot_window == context size. */
    const uint64_t cold_bytes = (uint64_t)hot_start * n_head_kv * head_dim * 2u;
    const uint64_t hot_elems = (uint64_t)hot_window * n_head_kv * head_dim;
    const uint64_t hot_bytes = hot_elems * 4u;
    const uint64_t selected_bytes = (uint64_t)n_selected * 4u;
    if (ds4_gpu_tensor_bytes(q) < q_bytes ||
        ds4_gpu_tensor_bytes(cold_k) < cold_bytes ||
        ds4_gpu_tensor_bytes(cold_v) < cold_bytes ||
        ds4_gpu_tensor_bytes(hot_k) < hot_bytes ||
        ds4_gpu_tensor_bytes(hot_v) < hot_bytes ||
        ds4_gpu_tensor_bytes(selected) < selected_bytes ||
        ds4_gpu_tensor_bytes(dst) < q_bytes)
        return 0;

    typedef struct {
        uint64_t q, cold_key, cold_value, hot_key, hot_value, selected, dst;
        uint32_t n_head, n_head_kv, head_dim, n_selected;
        uint32_t hot_start, hot_window;
        float scale;
    } args_t; /* 84 B */
    args_t args = {
        .q = ds4_vk_addr_of(q->ptr),
        .cold_key = ds4_vk_addr_of(cold_k->ptr),
        .cold_value = ds4_vk_addr_of(cold_v->ptr),
        .hot_key = ds4_vk_addr_of(hot_k->ptr),
        .hot_value = ds4_vk_addr_of(hot_v->ptr),
        .selected = ds4_vk_addr_of(selected->ptr),
        .dst = ds4_vk_addr_of(dst->ptr),
        .n_head = n_head,
        .n_head_kv = n_head_kv,
        .head_dim = head_dim,
        .n_selected = n_selected,
        .hot_start = hot_start,
        .hot_window = hot_window,
        .scale = 1.0f / sqrtf((float)head_dim),
    };
    if (!args.q || !args.cold_key || !args.cold_value || !args.hot_key ||
        !args.hot_value || !args.selected || !args.dst)
        return 0;
    VkPipeline p = ds4_vk_pipeline_get(
        vk_qwen_attention_indexed_hybrid_spv,
        vk_qwen_attention_indexed_hybrid_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args), n_head, 1, 1);
}

/* ------------------------------------------------------------------ */
/* compressor (KV compression into the recurrent ratio-4 state)        */
/* ------------------------------------------------------------------ */

/* The engine may ask for the fused comp-row finalize (norm+rope+fp8
 * commit). The Vulkan backend does not fuse it: return 0 so the engine
 * keeps the standalone norm/rope/quantize/store path (all implemented).
 * Also satisfies the ds4.c extern (link safety in -O0 builds). */
int ds4_gpu_kv_rope_fp8_fuse_available(void) { return 0; }

/* The decode-side fused path is Apple-only. ds4.c keeps these symbols in its
 * shared graph code, so provide explicit Vulkan no-ops and make the selector
 * stay on the standalone Vulkan norm/rope/store sequence. */
int ds4_gpu_decode_attn_rope_fuse_available(void) { return 0; }
int ds4_gpu_decode_attn_rope_fuse_used(void) { return 0; }
void ds4_gpu_set_decode_attn_rope_fuse(
        uint32_t head_dim, uint32_t n_rot, uint32_t pos0, uint32_t n_ctx_orig,
        bool inverse, float freq_base, float freq_scale, float ext_factor,
        float attn_factor, float beta_fast, float beta_slow) {
    (void)head_dim; (void)n_rot; (void)pos0; (void)n_ctx_orig;
    (void)inverse; (void)freq_base; (void)freq_scale; (void)ext_factor;
    (void)attn_factor; (void)beta_fast; (void)beta_slow;
}
int ds4_gpu_kv_rope_fp8_store_raw_tensor(
        ds4_gpu_tensor *kv, ds4_gpu_tensor *raw_cache, uint32_t raw_cap,
        uint32_t row, uint32_t head_dim, uint32_t n_rot, uint32_t pos0,
        uint32_t n_ctx_orig, bool inverse, float freq_base, float freq_scale,
        float ext_factor, float attn_factor, float beta_fast, float beta_slow) {
    (void)kv; (void)raw_cache; (void)raw_cap; (void)row; (void)head_dim;
    (void)n_rot; (void)pos0; (void)n_ctx_orig; (void)inverse;
    (void)freq_base; (void)freq_scale; (void)ext_factor;
    (void)attn_factor; (void)beta_fast; (void)beta_slow;
    return 0;
}

static int ds4_gpu_compressor_store_one_impl(
        const ds4_gpu_tensor *kv,
        const ds4_gpu_tensor *sc,
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint32_t                width,
        uint32_t                ratio,
        uint32_t                pos);

int ds4_gpu_compressor_store_batch_tensor(
        const ds4_gpu_tensor *kv,
        const ds4_gpu_tensor *sc,
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint32_t                head_dim,
        uint32_t                ratio,
        uint32_t                pos0,
        uint32_t                n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!kv || !sc || !state_kv || !state_score || !model_map ||
        head_dim == 0 || ratio == 0 || n_tokens == 0 ||
        (ape_type != 0u && ape_type != 1u)) return 0;
    const uint32_t coff = ratio == 4u ? 2u : 1u;
    const uint32_t width = coff * head_dim;
    const uint32_t state_rows = coff * ratio;
    const uint64_t elem_ape = ape_type == 1u ? 2u : 4u;
    const uint64_t row_bytes = (uint64_t)width * 4;
    const uint64_t state_bytes = (uint64_t)state_rows * row_bytes;
    const uint64_t ape_bytes = (uint64_t)width * ratio * elem_ape;
    if (ape_offset > model_size || ape_bytes > model_size - ape_offset ||
        ds4_gpu_tensor_bytes(kv) < row_bytes * n_tokens ||
        ds4_gpu_tensor_bytes(sc) < row_bytes * n_tokens ||
        ds4_gpu_tensor_bytes(state_kv) < state_bytes ||
        ds4_gpu_tensor_bytes(state_score) < state_bytes)
        return 0;

    /* v1: one store dispatch per token (correct; the batched kernel is a
     * Phase-4 prefill optimization). */
    for (uint32_t t = 0; t < n_tokens; t++) {
        ds4_gpu_tensor *kv_view = ds4_gpu_tensor_view(
            kv, (uint64_t)t * row_bytes, row_bytes);
        ds4_gpu_tensor *sc_view = ds4_gpu_tensor_view(
            sc, (uint64_t)t * row_bytes, row_bytes);
        if (!kv_view || !sc_view) return 0;
        const int ok = ds4_gpu_compressor_store_one_impl(
            kv_view, sc_view, state_kv, state_score, model_map, model_size,
            ape_offset, ape_type, width, ratio, pos0 + t);
        ds4_gpu_tensor_free(kv_view);
        ds4_gpu_tensor_free(sc_view);
        if (!ok) return 0;
    }
    return 1;
}

static int ds4_gpu_compressor_store_one_impl(
        const ds4_gpu_tensor *kv,
        const ds4_gpu_tensor *sc,
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint32_t                width,
        uint32_t                ratio,
        uint32_t                pos) {
    if (!kv || !sc || !state_kv || !state_score || !model_map ||
        width == 0 || ratio == 0 || (ape_type != 0u && ape_type != 1u))
        return 0;
    const uint32_t state_rows = ratio == 4u ? 2u * ratio : ratio;
    const uint64_t elem_ape = ape_type == 1u ? 2u : 4u;
    const uint64_t row_bytes = (uint64_t)width * 4;
    const uint64_t state_bytes = (uint64_t)state_rows * row_bytes;
    const uint64_t ape_bytes = (uint64_t)width * ratio * elem_ape;
    if (ape_offset > model_size || ape_bytes > model_size - ape_offset ||
        ds4_gpu_tensor_bytes(kv) < row_bytes ||
        ds4_gpu_tensor_bytes(sc) < row_bytes ||
        ds4_gpu_tensor_bytes(state_kv) < state_bytes ||
        ds4_gpu_tensor_bytes(state_score) < state_bytes)
        return 0;

    typedef struct {
        uint64_t kv, sc, ape, ape32, st_kv, st_sc;
        uint32_t width, ratio, pos, ape_type;
    } args_t; /* 64 B */
    args_t args = { .kv = ds4_vk_addr_of(kv->ptr),
                    .sc = ds4_vk_addr_of(sc->ptr),
                    .ape = ds4_vk_addr_of((const char *)model_map + ape_offset),
                    .ape32 = ds4_vk_addr_of((const char *)model_map + ape_offset),
                    .st_kv = ds4_vk_addr_of(state_kv->ptr),
                    .st_sc = ds4_vk_addr_of(state_score->ptr),
                    .width = width, .ratio = ratio, .pos = pos,
                    .ape_type = ape_type };
    if (!args.kv || !args.sc || !args.ape || !args.st_kv || !args.st_sc)
        return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_comp_store_one_spv,
                                       vk_comp_store_one_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args), (width + 255u) / 256u, 1, 1);
}

/* ------------------------------------------------------------------ */
/* compressor prefill (Phase 4 Group B)                                */
/* ------------------------------------------------------------------ */

static int ds4_vk_comp_set_rows(
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        const ds4_gpu_tensor *kv,
        const ds4_gpu_tensor *sc,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint32_t                width,
        uint32_t                ratio,
        uint32_t                pos0,
        uint32_t                src0,
        uint32_t                dst0,
        uint32_t                rows) {
    if (!state_kv || !state_score || !kv || !sc || !model_map ||
        width == 0 || ratio == 0 || rows == 0) return 0;
    const uint64_t elem_ape = ape_type == 1u ? 2u : 4u;
    const uint64_t ape_bytes = (uint64_t)width * ratio * elem_ape;
    if (ape_offset > model_size || ape_bytes > model_size - ape_offset)
        return 0;
    if (ds4_gpu_tensor_bytes(state_kv) < (uint64_t)rows * width * 4 ||
        ds4_gpu_tensor_bytes(state_score) < (uint64_t)rows * width * 4)
        return 0;
    typedef struct {
        uint64_t kv, sc, st_kv, st_sc, ape32, ape16;
        uint32_t width, ratio, pos0, src0, dst0, rows, ape_type, pad;
    } args_t; /* 80 B */
    args_t args = {
        .kv = ds4_vk_addr_of(kv->ptr),
        .sc = ds4_vk_addr_of(sc->ptr),
        .st_kv = ds4_vk_addr_of(state_kv->ptr),
        .st_sc = ds4_vk_addr_of(state_score->ptr),
        .ape32 = ds4_vk_addr_of((const char *)model_map + ape_offset),
        .ape16 = ds4_vk_addr_of((const char *)model_map + ape_offset),
        .width = width, .ratio = ratio, .pos0 = pos0,
        .src0 = src0, .dst0 = dst0, .rows = rows, .ape_type = ape_type };
    if (!args.kv || !args.sc || !args.st_kv || !args.st_sc || !args.ape32)
        return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_comp_set_rows_spv,
                                       vk_comp_set_rows_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args),
                           (uint32_t)(((uint64_t)rows * width + 255u) / 256u),
                           1, 1);
}

static int ds4_vk_comp_prefill_pool(
        ds4_gpu_tensor       *comp_cache,
        const ds4_gpu_tensor *kv,
        const ds4_gpu_tensor *sc,
        const ds4_gpu_tensor *state_kv,
        const ds4_gpu_tensor *state_score,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint32_t                head_dim,
        uint32_t                ratio,
        uint32_t                pos0,
        uint32_t                n_comp,
        uint32_t                replay) {
    if (!comp_cache || !kv || !sc || !state_kv || !state_score || !model_map ||
        head_dim == 0 || ratio == 0 || n_comp == 0) return 0;
    const uint32_t coff = ratio == 4u ? 2u : 1u;
    const uint32_t width = coff * head_dim;
    const uint64_t elem_ape = ape_type == 1u ? 2u : 4u;
    const uint64_t ape_bytes = (uint64_t)width * ratio * elem_ape;
    if (ape_offset > model_size || ape_bytes > model_size - ape_offset ||
        ds4_gpu_tensor_bytes(comp_cache) < (uint64_t)n_comp * head_dim * 4)
        return 0;
    typedef struct {
        uint64_t comp, kv, sc, st_kv, st_sc, ape32, ape16;
        uint32_t head_dim, ratio, pos0, n_comp, replay, ape_type, pad0, pad1;
    } args_t; /* 88 B */
    args_t args = {
        .comp = ds4_vk_addr_of(comp_cache->ptr),
        .kv = ds4_vk_addr_of(kv->ptr),
        .sc = ds4_vk_addr_of(sc->ptr),
        .st_kv = ds4_vk_addr_of(state_kv->ptr),
        .st_sc = ds4_vk_addr_of(state_score->ptr),
        .ape32 = ds4_vk_addr_of((const char *)model_map + ape_offset),
        .ape16 = ds4_vk_addr_of((const char *)model_map + ape_offset),
        .head_dim = head_dim, .ratio = ratio, .pos0 = pos0,
        .n_comp = n_comp, .replay = replay, .ape_type = ape_type };
    if (!args.comp || !args.kv || !args.sc || !args.st_kv || !args.st_sc ||
        !args.ape32) return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_comp_prefill_pool_spv,
                                       vk_comp_prefill_pool_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args),
                           (head_dim + 255u) / 256u, n_comp, 1);
}

/* Campanha A (2026-09-22): RoPE batizada por compressor (pos_stride=ratio,
 * uma dispatch para n_comp linhas).  Kill switch / A-B:
 * DS4_VK_COMP_ROPE_BATCH=0 restaura o loop de um dispatch por linha. */
static int ds4_vk_comp_rope_batch_enabled(void) {
    const char *env = getenv("DS4_VK_COMP_ROPE_BATCH");
    return !(env && env[0] == '0' && env[1] == '\0');
}

/* norm + per-row rope (pos = pos0 + c*ratio) + optional FP8 quantize */
static int ds4_vk_comp_prefill_finish(
        ds4_gpu_tensor       *comp_cache,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                norm_offset,
        uint32_t                head_dim,
        uint32_t                n_comp,
        uint32_t                n_rot,
        uint32_t                pos0,
        uint32_t                ratio,
        uint32_t                n_ctx_orig,
        bool                    quantize_fp8,
        float                   freq_base,
        float                   freq_scale,
        float                   ext_factor,
        float                   attn_factor,
        float                   beta_fast,
        float                   beta_slow,
        float                   rms_eps) {
    if (!ds4_gpu_rms_norm_weight_rows_tensor(comp_cache, comp_cache,
                                             model_map, model_size,
                                             norm_offset, head_dim, n_comp,
                                             rms_eps)) return 0;
    if (n_rot != 0) {
        /* Campanha A (2026-09-22): uma dispatch para o compressor inteiro.
         * O shader já indexa a linha pelo workgroup (n_head=1), então
         * pos_stride=ratio dá theta_base = pos0 + c*ratio — idêntico ao
         * loop de views por linha (mesma aritmética por lane, sem
         * dependência entre linhas), mas com 1 dispatch em vez de n_comp
         * (11062 -> ~60/chunk no F1024). */
        if (ds4_vk_comp_rope_batch_enabled()) {
            if (!ds4_vk_rope_tail_impl(comp_cache, n_comp, 1, head_dim,
                                       n_rot, pos0, ratio, n_ctx_orig, false,
                                       freq_base, freq_scale, ext_factor,
                                       attn_factor, beta_fast, beta_slow, 0))
                return 0;
        } else {
            const uint64_t row_bytes = (uint64_t)head_dim * 4;
            for (uint32_t c = 0; c < n_comp; c++) {
                ds4_gpu_tensor *view = ds4_gpu_tensor_view(
                        comp_cache, (uint64_t)c * row_bytes, row_bytes);
                if (!view) return 0;
                const int ok = ds4_gpu_rope_tail_tensor(
                        view, 1, 1, head_dim, n_rot, pos0 + c * ratio,
                        n_ctx_orig, false, freq_base, freq_scale,
                        ext_factor, attn_factor, beta_fast, beta_slow);
                ds4_gpu_tensor_free(view);
                if (!ok) return 0;
            }
        }
    }
    if (quantize_fp8 &&
        !ds4_gpu_dsv4_fp8_kv_quantize_tensor(comp_cache, n_comp,
                                             head_dim, n_rot)) return 0;
    return 1;
}

int ds4_gpu_compressor_prefill_tensor(
        ds4_gpu_tensor       *comp_cache,
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        const ds4_gpu_tensor *kv,
        const ds4_gpu_tensor *sc,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint64_t                norm_offset,
        uint32_t                norm_type,
        uint32_t                head_dim,
        uint32_t                ratio,
        uint32_t                pos0,
        uint32_t                n_tokens,
        uint32_t                n_rot,
        uint32_t                n_ctx_orig,
        bool                    quantize_fp8,
        float                   freq_base,
        float                   freq_scale,
        float                   ext_factor,
        float                   attn_factor,
        float                   beta_fast,
        float                   beta_slow,
        float                   rms_eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!comp_cache || !state_kv || !state_score || !kv || !sc || !model_map ||
        head_dim == 0 || ratio == 0 || n_tokens == 0 ||
        n_rot > head_dim || (n_rot & 1u) != 0 ||
        (ape_type != 0u && ape_type != 1u) || norm_type != 0u) return 0;
    const uint32_t coff = ratio == 4u ? 2u : 1u;
    const uint32_t width = coff * head_dim;
    const uint32_t state_rows = coff * ratio;
    const uint32_t n_comp = n_tokens / ratio;
    const uint32_t cutoff = n_comp * ratio;
    const uint32_t rem = n_tokens - cutoff;
    const uint64_t state_n = (uint64_t)state_rows * width;
    if (ds4_gpu_tensor_bytes(kv) < (uint64_t)n_tokens * width * 4 ||
        ds4_gpu_tensor_bytes(sc) < (uint64_t)n_tokens * width * 4 ||
        ds4_gpu_tensor_bytes(state_kv) < state_n * 4 ||
        ds4_gpu_tensor_bytes(state_score) < state_n * 4 ||
        (n_comp && ds4_gpu_tensor_bytes(comp_cache) <
                    (uint64_t)n_comp * head_dim * 4)) return 0;

    /* fresh state: kv zeroed, scores -inf */
    if (!ds4_gpu_tensor_fill_f32(state_kv, 0.0f, (uint32_t)state_n) ||
        !ds4_gpu_tensor_fill_f32(state_score, -INFINITY,
                                 (uint32_t)state_n)) return 0;
    if (ratio == 4u) {
        if (cutoff >= ratio) {
            if (!ds4_vk_comp_set_rows(state_kv, state_score, kv, sc,
                                      model_map, model_size, ape_offset,
                                      ape_type, width, ratio, pos0,
                                      cutoff - ratio, 0, ratio)) return 0;
        }
        if (rem != 0) {
            if (!ds4_vk_comp_set_rows(state_kv, state_score, kv, sc,
                                      model_map, model_size, ape_offset,
                                      ape_type, width, ratio, pos0,
                                      cutoff, ratio, rem)) return 0;
        }
    } else if (rem != 0) {
        if (!ds4_vk_comp_set_rows(state_kv, state_score, kv, sc,
                                  model_map, model_size, ape_offset,
                                  ape_type, width, ratio, pos0,
                                  cutoff, 0, rem)) return 0;
    }
    if (n_comp == 0) return 1;
    if (!ds4_vk_comp_prefill_pool(comp_cache, kv, sc, state_kv, state_score,
                                  model_map, model_size, ape_offset,
                                  ape_type, head_dim, ratio, pos0, n_comp, 0))
        return 0;
    return ds4_vk_comp_prefill_finish(
            comp_cache, model_map, model_size, norm_offset, head_dim,
            n_comp, n_rot, pos0, ratio, n_ctx_orig, quantize_fp8,
            freq_base, freq_scale, ext_factor, attn_factor, beta_fast,
            beta_slow, rms_eps);
}

int ds4_gpu_compressor_prefill_ratio4_replay_tensor(
        ds4_gpu_tensor       *comp_cache,
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        const ds4_gpu_tensor *kv,
        const ds4_gpu_tensor *sc,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint64_t                norm_offset,
        uint32_t                norm_type,
        uint32_t                head_dim,
        uint32_t                pos0,
        uint32_t                n_tokens,
        uint32_t                n_rot,
        uint32_t                n_ctx_orig,
        bool                    quantize_fp8,
        float                   freq_base,
        float                   freq_scale,
        float                   ext_factor,
        float                   attn_factor,
        float                   beta_fast,
        float                   beta_slow,
        float                   rms_eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!comp_cache || !state_kv || !state_score || !kv || !sc || !model_map ||
        head_dim == 0 || n_tokens == 0 || (n_tokens & 3u) != 0 ||
        (pos0 & 3u) != 0 || n_rot > head_dim || (n_rot & 1u) != 0 ||
        (ape_type != 0u && ape_type != 1u) || norm_type != 0u) return 0;
    const uint32_t ratio = 4u;
    const uint32_t width = 2u * head_dim;
    const uint32_t state_rows = 8u;
    const uint32_t n_comp = n_tokens / ratio;
    const uint64_t state_n = (uint64_t)state_rows * width;
    if (ds4_gpu_tensor_bytes(kv) < (uint64_t)n_tokens * width * 4 ||
        ds4_gpu_tensor_bytes(sc) < (uint64_t)n_tokens * width * 4 ||
        ds4_gpu_tensor_bytes(state_kv) < state_n * 4 ||
        ds4_gpu_tensor_bytes(state_score) < state_n * 4 ||
        ds4_gpu_tensor_bytes(comp_cache) < (uint64_t)n_comp * head_dim * 4)
        return 0;

    /* replay: comp row 0 pools the previous chunk tail from the state */
    if (!ds4_vk_comp_prefill_pool(comp_cache, kv, sc, state_kv, state_score,
                                  model_map, model_size, ape_offset,
                                  ape_type, head_dim, ratio, pos0, n_comp, 1))
        return 0;
    if (!ds4_vk_comp_prefill_finish(
            comp_cache, model_map, model_size, norm_offset, head_dim,
            n_comp, n_rot, pos0, ratio, n_ctx_orig, quantize_fp8,
            freq_base, freq_scale, ext_factor, attn_factor, beta_fast,
            beta_slow, rms_eps)) return 0;

    /* state for the next chunk: last 4 rows of this chunk */
    if (!ds4_gpu_tensor_fill_f32(state_kv, 0.0f, (uint32_t)state_n) ||
        !ds4_gpu_tensor_fill_f32(state_score, -INFINITY,
                                 (uint32_t)state_n)) return 0;
    return ds4_vk_comp_set_rows(state_kv, state_score, kv, sc,
                                model_map, model_size, ape_offset, ape_type,
                                width, ratio, pos0, n_tokens - ratio, 0,
                                ratio);
}

int ds4_gpu_compressor_prefill_state_ratio4_tensor(
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        const ds4_gpu_tensor *kv_tail,
        const ds4_gpu_tensor *sc_tail,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint32_t                head_dim,
        uint32_t                pos0) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!state_kv || !state_score || !kv_tail || !sc_tail || !model_map ||
        head_dim == 0 || (ape_type != 0u && ape_type != 1u)) return 0;
    const uint32_t ratio = 4u;
    const uint32_t width = 2u * head_dim;
    const uint32_t state_rows = 8u;
    const uint64_t state_n = (uint64_t)state_rows * width;
    if (ds4_gpu_tensor_bytes(kv_tail) < (uint64_t)ratio * width * 4 ||
        ds4_gpu_tensor_bytes(sc_tail) < (uint64_t)ratio * width * 4 ||
        ds4_gpu_tensor_bytes(state_kv) < state_n * 4 ||
        ds4_gpu_tensor_bytes(state_score) < state_n * 4) return 0;
    if (!ds4_gpu_tensor_fill_f32(state_kv, 0.0f, (uint32_t)state_n) ||
        !ds4_gpu_tensor_fill_f32(state_score, -INFINITY,
                                 (uint32_t)state_n)) return 0;
    return ds4_vk_comp_set_rows(state_kv, state_score, kv_tail, sc_tail,
                                model_map, model_size, ape_offset, ape_type,
                                width, ratio, pos0, 0, 0, ratio);
}

/* The Vulkan prefill computes masks in-kernel, so there is no host-side
 * zero-prefix mask cache to release (Metal-only optimization). */
void ds4_gpu_release_zero_prefix_prefill_mask_cache(void) {}

int ds4_gpu_compressor_update_tensor(
        const ds4_gpu_tensor *kv_cur,
        const ds4_gpu_tensor *sc_cur,
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        ds4_gpu_tensor       *comp_cache,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint64_t                norm_offset,
        uint32_t                norm_type,
        uint32_t                head_dim,
        uint32_t                ratio,
        uint32_t                pos,
        uint32_t                comp_row,
        uint32_t                n_rot,
        uint32_t                n_ctx_orig,
        float                   freq_base,
        float                   freq_scale,
        float                   ext_factor,
        float                   attn_factor,
        float                   beta_fast,
        float                   beta_slow,
        float                   rms_eps,
        bool                    state_already_stored,
        bool                    decode_one_token,
        bool                    defer_finalize) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!kv_cur || !sc_cur || !state_kv || !state_score || !comp_cache ||
        !model_map || head_dim == 0 || ratio == 0 ||
        n_rot > head_dim || (n_rot & 1u) != 0 ||
        (ape_type != 0u && ape_type != 1u) || norm_type != 0u)
        return 0;

    const uint32_t coff = ratio == 4u ? 2u : 1u;
    const uint32_t width = coff * head_dim;
    const uint32_t state_rows = coff * ratio;
    const uint32_t emit = ((pos + 1u) % ratio) == 0u ? 1u : 0u;
    const uint64_t elem_ape = ape_type == 1u ? 2u : 4u;
    const uint64_t kv_bytes = (uint64_t)width * 4;
    const uint64_t state_bytes = (uint64_t)state_rows * width * 4;
    const uint64_t comp_bytes = (uint64_t)(comp_row + emit) * head_dim * 4;
    const uint64_t ape_bytes = (uint64_t)width * ratio * elem_ape;
    const uint64_t norm_bytes = (uint64_t)head_dim * 4;
    if (ape_offset > model_size || ape_bytes > model_size - ape_offset ||
        norm_offset > model_size || norm_bytes > model_size - norm_offset ||
        ds4_gpu_tensor_bytes(kv_cur) < kv_bytes ||
        ds4_gpu_tensor_bytes(sc_cur) < kv_bytes ||
        ds4_gpu_tensor_bytes(state_kv) < state_bytes ||
        ds4_gpu_tensor_bytes(state_score) < state_bytes ||
        (emit && ds4_gpu_tensor_bytes(comp_cache) < comp_bytes))
        return 0;

    if (!state_already_stored) {
        if (!ds4_gpu_compressor_store_one_impl(kv_cur, sc_cur, state_kv,
                                               state_score, model_map,
                                               model_size, ape_offset,
                                               ape_type, width, ratio, pos))
            return 0;
    }
    if (!emit) return 1;

    ds4_gpu_tensor *comp_row_view = ds4_gpu_tensor_view(
        comp_cache, (uint64_t)comp_row * head_dim * 4, (uint64_t)head_dim * 4);
    if (!comp_row_view) return 0;

    typedef struct {
        uint64_t st_kv, st_sc, out;
        uint32_t head_dim, n_rows, width, pad;
    } pool_args_t; /* 44 B */
    pool_args_t pa = { .st_kv = ds4_vk_addr_of(state_kv->ptr),
                       .st_sc = ds4_vk_addr_of(state_score->ptr),
                       .out = ds4_vk_addr_of(comp_row_view->ptr),
                       .head_dim = head_dim, .n_rows = state_rows,
                       .width = width };
    int ok = pa.st_kv && pa.st_sc && pa.out;
    if (ok) {
        /* n_rows <= 8: the exact 8-row softmax mirror (vk_comp_pool).
         * Wider ratios (ratio-128 layers): generic state-row softmax
         * (vk_comp_pool_wide), same math as Metal's
         * kernel_dsv4_softmax_pool (two passes, max subtraction). */
        VkPipeline p = ds4_vk_pipeline_get(
            state_rows > 8u ? vk_comp_pool_wide_spv : vk_comp_pool_spv,
            state_rows > 8u ? vk_comp_pool_wide_spv_len
                            : vk_comp_pool_spv_len,
            NULL);
        ok = p && ds4_vk_dispatch(p, &pa, sizeof(pa),
                                  state_rows > 8u
                                      ? (head_dim + 255u) / 256u
                                      : head_dim,
                                  1, 1);
    }
    (void)decode_one_token;

    if (ok && !defer_finalize) {
        ok = ds4_gpu_rms_norm_weight_rows_tensor(
                 comp_row_view, comp_row_view, model_map, model_size,
                 norm_offset, head_dim, 1, rms_eps) != 0;
    }
    if (ok && !defer_finalize) {
        const uint32_t comp_pos = pos + 1u - ratio;
        ok = ds4_gpu_rope_tail_tensor(comp_row_view, 1, 1, head_dim, n_rot,
                                      comp_pos, n_ctx_orig, false, freq_base,
                                      freq_scale, ext_factor, attn_factor,
                                      beta_fast, beta_slow) != 0;
    }
    if (ok && ratio == 4u && !defer_finalize) {
        typedef struct {
            uint64_t st_kv, st_sc;
            uint32_t width, pad0, pad1, pad2;
        } shift_args_t; /* 32 B */
        shift_args_t sa = { .st_kv = ds4_vk_addr_of(state_kv->ptr),
                            .st_sc = ds4_vk_addr_of(state_score->ptr),
                            .width = width };
        ok = sa.st_kv && sa.st_sc;
        if (ok) {
            VkPipeline p = ds4_vk_pipeline_get(vk_comp_shift_spv,
                                               vk_comp_shift_spv_len, NULL);
            ok = p && ds4_vk_dispatch(p, &sa, sizeof(sa),
                                      4u * width / 256u + 1u, 1, 1);
        }
    }
    ds4_gpu_tensor_free(comp_row_view);
    return ok ? 1 : 0;
}

/* ------------------------------------------------------------------ */
/* mHC: manifold hyper-connection mixers (decode path)                 */
/* ------------------------------------------------------------------ */

int ds4_gpu_hc_split_sinkhorn_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *mix,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                scale_offset,
        uint64_t                base_offset,
        uint32_t                n_hc,
        uint32_t                sinkhorn_iters,
        float                   eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !mix || !model_map || n_hc == 0 || n_hc > 16) return 0;
    const uint64_t mix_hc = 2ull * n_hc + (uint64_t)n_hc * n_hc;
    const uint64_t mix_bytes = mix_hc * 4;
    const uint64_t scale_bytes = 12;
    if (ds4_gpu_tensor_bytes(mix) < mix_bytes ||
        ds4_gpu_tensor_bytes(out) < mix_bytes ||
        scale_offset > model_size || scale_bytes > model_size - scale_offset ||
        base_offset > model_size || mix_bytes > model_size - base_offset)
        return 0;
    const uint64_t n_rows = ds4_gpu_tensor_bytes(mix) / mix_bytes;
    if (n_rows == 0 || n_rows > UINT32_MAX) return 0;

    typedef struct {
        uint64_t mix, scale, base, dst;
        uint32_t n_rows, n_hc, sinkhorn_iters, mix_hc;
        float eps;
    } args_t; /* 52 B */
    args_t args = { .mix = ds4_vk_addr_of(mix->ptr),
                    .scale = ds4_vk_addr_of((const char *)model_map + scale_offset),
                    .base = ds4_vk_addr_of((const char *)model_map + base_offset),
                    .dst = ds4_vk_addr_of(out->ptr),
                    .n_rows = (uint32_t)n_rows, .n_hc = n_hc,
                    .sinkhorn_iters = sinkhorn_iters, .mix_hc = (uint32_t)mix_hc,
                    .eps = eps };
    if (!args.mix || !args.scale || !args.base || !args.dst) return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_hc_split_sinkhorn_spv,
                                       vk_hc_split_sinkhorn_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args),
                           (uint32_t)((n_rows + 255u) / 256u), 1, 1);
}

static int ds4_vk_hc_weighted_sum_impl(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *weights,
        uint64_t                weight_offset,
        uint64_t                weight_row_stride,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    if (!out || !residual_hc || !weights || n_embd == 0 || n_hc == 0 ||
        weight_row_stride < (uint64_t)n_hc * 4) return 0;
    const uint64_t out_row = (uint64_t)n_embd * 4;
    const uint64_t out_bytes = ds4_gpu_tensor_bytes(out);
    if (out_bytes < out_row || out_bytes % out_row != 0) return 0;
    const uint64_t n_tokens = out_bytes / out_row;
    if (n_tokens == 0 || n_tokens > UINT32_MAX) return 0;
    if (ds4_gpu_tensor_bytes(residual_hc) <
            n_tokens * (uint64_t)n_hc * n_embd * 4 ||
        ds4_gpu_tensor_bytes(weights) <
            weight_offset + (n_tokens - 1) * weight_row_stride +
            (uint64_t)n_hc * 4)
        return 0;

    typedef struct {
        uint64_t x, w, dst;
        uint32_t n_embd, n_hc, n_tokens, w_token_stride;
    } args_t; /* 40 B */
    args_t args = { .x = ds4_vk_addr_of(residual_hc->ptr),
                    .w = ds4_vk_addr_of((const char *)weights->ptr + weight_offset),
                    .dst = ds4_vk_addr_of(out->ptr),
                    .n_embd = n_embd, .n_hc = n_hc,
                    .n_tokens = (uint32_t)n_tokens,
                    .w_token_stride = (uint32_t)(weight_row_stride / 4) };
    if (!args.x || !args.w || !args.dst) return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_hc_weighted_sum_spv,
                                       vk_hc_weighted_sum_spv_len, NULL);
    if (!p) return 0;
    const uint64_t n_elem = (uint64_t)n_embd * n_tokens;
    return ds4_vk_dispatch(p, &args, sizeof(args),
                           (uint32_t)((n_elem + 255u) / 256u), 1, 1);
}

int ds4_gpu_hc_weighted_sum_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *weights,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return ds4_vk_hc_weighted_sum_impl(out, residual_hc, weights, 0,
                                       (uint64_t)n_hc * 4, n_embd, n_hc);
}

int ds4_gpu_hc_weighted_sum_split_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint64_t mix_hc = 2ull * n_hc + (uint64_t)n_hc * n_hc;
    return ds4_vk_hc_weighted_sum_impl(out, residual_hc, split, 0,
                                       mix_hc * 4, n_embd, n_hc);
}

/* The HC=4 fused split+sum block (shared sinkhorn math with
 * vk_hc_split_sinkhorn; pre weights published via shared memory). */
static int ds4_vk_hc_split_weighted_sum_common(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *split,
        ds4_gpu_tensor       *norm_out,
        const ds4_gpu_tensor *mix,
        const ds4_gpu_tensor *residual_hc,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                scale_offset,
        uint64_t                base_offset,
        uint64_t                norm_weight_offset,
        uint32_t                n_embd,
        uint32_t                n_hc,
        uint32_t                sinkhorn_iters,
        float                   eps,
        float                   norm_eps) {
    if (!out || !split || !mix || !residual_hc || !model_map ||
        n_embd == 0 || n_hc == 0 || n_hc != 4 ||
        /* the norm variant keeps the collapsed row in shared memory:
         * vec4 row_shmem[1024] -> n_embd <= 4096 (B5). */
        (norm_out && n_embd > 4096)) {
        if (n_hc != 4)
            fprintf(stderr, "ds4: fused HC split/sum is specialized for HC=4\n");
        return 0;
    }
    const uint64_t mix_hc = 2ull * n_hc + (uint64_t)n_hc * n_hc;
    const uint64_t mix_bytes = mix_hc * 4;
    const uint64_t out_row = (uint64_t)n_embd * 4;
    const uint64_t residual_row = (uint64_t)n_hc * n_embd * 4;
    const uint64_t scale_bytes = 12;
    const uint64_t out_bytes = ds4_gpu_tensor_bytes(out);
    if (out_bytes < out_row || out_bytes % out_row != 0) return 0;
    const uint64_t n_rows = out_bytes / out_row;
    if (n_rows == 0 || n_rows > UINT32_MAX ||
        ds4_gpu_tensor_bytes(mix) < n_rows * mix_bytes ||
        ds4_gpu_tensor_bytes(split) < n_rows * mix_bytes ||
        ds4_gpu_tensor_bytes(residual_hc) < n_rows * residual_row ||
        scale_offset > model_size || scale_bytes > model_size - scale_offset ||
        base_offset > model_size || mix_bytes > model_size - base_offset)
        return 0;

    typedef struct {
        uint64_t mix, scale, base, x, split, dst, norm_w, norm_dst;
        uint32_t n_rows, n_embd, mix_hc, sinkhorn_iters;
        float eps, norm_eps;
    } args_t; /* 72 B */
    args_t args = { .mix = ds4_vk_addr_of(mix->ptr),
                    .scale = ds4_vk_addr_of((const char *)model_map + scale_offset),
                    .base = ds4_vk_addr_of((const char *)model_map + base_offset),
                    .x = ds4_vk_addr_of(residual_hc->ptr),
                    .split = ds4_vk_addr_of(split->ptr),
                    .dst = ds4_vk_addr_of(out->ptr),
                    .norm_w = norm_out ?
                        ds4_vk_addr_of((const char *)model_map + norm_weight_offset) : 0,
                    .norm_dst = norm_out ? ds4_vk_addr_of(norm_out->ptr) : 0,
                    .n_rows = (uint32_t)n_rows, .n_embd = n_embd,
                    .mix_hc = (uint32_t)mix_hc,
                    .sinkhorn_iters = sinkhorn_iters,
                    .eps = eps, .norm_eps = norm_eps };
    if (!args.mix || !args.scale || !args.base || !args.x ||
        !args.split || !args.dst) return 0;
    if (norm_out && (!args.norm_w || !args.norm_dst)) return 0;
    if (norm_out && norm_weight_offset > model_size ||
        (norm_out && (uint64_t)n_embd * 4 > model_size - norm_weight_offset))
        return 0;

    VkPipeline p = norm_out
        ? ds4_vk_pipeline_get(vk_hc_split_weighted_sum_norm_spv,
                              vk_hc_split_weighted_sum_norm_spv_len, NULL)
        : ds4_vk_pipeline_get(vk_hc_split_weighted_sum_spv,
                              vk_hc_split_weighted_sum_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args), (uint32_t)n_rows, 1, 1);
}

int ds4_gpu_hc_split_weighted_sum_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *split,
        const ds4_gpu_tensor *mix,
        const ds4_gpu_tensor *residual_hc,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                scale_offset,
        uint64_t                base_offset,
        uint32_t                n_embd,
        uint32_t                n_hc,
        uint32_t                sinkhorn_iters,
        float                   eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return ds4_vk_hc_split_weighted_sum_common(
        out, split, NULL, mix, residual_hc, model_map, model_size,
        scale_offset, base_offset, 0, n_embd, n_hc, sinkhorn_iters, eps, 0.0f);
}

int ds4_gpu_hc_split_weighted_sum_norm_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *norm_out,
        ds4_gpu_tensor       *split,
        const ds4_gpu_tensor *mix,
        const ds4_gpu_tensor *residual_hc,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                scale_offset,
        uint64_t                base_offset,
        uint64_t                norm_weight_offset,
        uint32_t                n_embd,
        uint32_t                n_hc,
        uint32_t                sinkhorn_iters,
        float                   eps,
        float                   norm_eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return ds4_vk_hc_split_weighted_sum_common(
        out, split, norm_out, mix, residual_hc, model_map, model_size,
        scale_offset, base_offset, norm_weight_offset, n_embd, n_hc,
        sinkhorn_iters, eps, norm_eps);
}

static int ds4_vk_hc_expand_impl(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *post,
        const ds4_gpu_tensor *comb,
        uint32_t                n_embd,
        uint32_t                n_hc,
        int                     has_add) {
    if (!out_hc || !block_out || !residual_hc || !post || !comb ||
        (has_add && !block_add) || n_embd == 0 || n_hc == 0) return 0;
    const uint64_t hc_row = (uint64_t)n_hc * n_embd * 4;
    const uint64_t out_bytes = ds4_gpu_tensor_bytes(out_hc);
    if (out_bytes < hc_row || out_bytes % hc_row != 0) return 0;
    const uint64_t n_tokens = out_bytes / hc_row;
    if (n_tokens == 0 || n_tokens > UINT32_MAX) return 0;
    const uint64_t mix_hc = 2ull * n_hc + (uint64_t)n_hc * n_hc;
    if (ds4_gpu_tensor_bytes(block_out) < n_tokens * (uint64_t)n_embd * 4 ||
        (has_add && ds4_gpu_tensor_bytes(block_add) < n_tokens * (uint64_t)n_embd * 4) ||
        ds4_gpu_tensor_bytes(residual_hc) < n_tokens * hc_row ||
        ds4_gpu_tensor_bytes(post) < n_tokens * (uint64_t)n_hc * 4 ||
        ds4_gpu_tensor_bytes(comb) < n_tokens * (uint64_t)n_hc * n_hc * 4)
        return 0;

    typedef struct {
        uint64_t block, add, residual, post, comb, dst;
        uint32_t n_embd, n_hc, n_tokens, mix_hc, has_add;
    } args_t; /* 60 B */
    args_t args = { .block = ds4_vk_addr_of(block_out->ptr),
                    .add = has_add ? ds4_vk_addr_of(block_add->ptr) : 0,
                    .residual = ds4_vk_addr_of(residual_hc->ptr),
                    .post = ds4_vk_addr_of(post->ptr),
                    .comb = ds4_vk_addr_of(comb->ptr),
                    .dst = ds4_vk_addr_of(out_hc->ptr),
                    .n_embd = n_embd, .n_hc = n_hc,
                    .n_tokens = (uint32_t)n_tokens,
                    .mix_hc = (uint32_t)mix_hc, .has_add = has_add ? 1u : 0u };
    if (!args.block || !args.residual || !args.post || !args.comb ||
        !args.dst || (has_add && !args.add)) return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_hc_expand_spv,
                                       vk_hc_expand_spv_len, NULL);
    if (!p) return 0;
    const uint64_t n_elem = (uint64_t)n_embd * (n_hc == 4u ? 1u : n_hc) * n_tokens;
    return ds4_vk_dispatch(p, &args, sizeof(args),
                           (uint32_t)((n_elem + 255u) / 256u), 1, 1);
}

int ds4_gpu_hc_expand_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *post,
        const ds4_gpu_tensor *comb,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return ds4_vk_hc_expand_impl(out_hc, block_out, NULL, residual_hc,
                                 post, comb, n_embd, n_hc, 0);
}

int ds4_gpu_hc_expand_add_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *post,
        const ds4_gpu_tensor *comb,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return ds4_vk_hc_expand_impl(out_hc, block_out, block_add, residual_hc,
                                 post, comb, n_embd, n_hc, 1);
}

int ds4_gpu_hc_expand_split_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    /* post = split + n_hc, comb = split + 2*n_hc (Metal buffer offsets). */
    const uint64_t sb = ds4_gpu_tensor_bytes(split);
    ds4_gpu_tensor *post = ds4_gpu_tensor_view(split, (uint64_t)n_hc * 4,
                                               sb - (uint64_t)n_hc * 4);
    ds4_gpu_tensor *comb = ds4_gpu_tensor_view(split, 2ull * n_hc * 4,
                                               sb - 2ull * n_hc * 4);
    if (!post || !comb) return 0;
    const int ok = ds4_vk_hc_expand_impl(out_hc, block_out, NULL, residual_hc,
                                         post, comb, n_embd, n_hc, 0);
    ds4_gpu_tensor_free(post);
    ds4_gpu_tensor_free(comb);
    return ok;
}

int ds4_gpu_hc_expand_add_split_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint64_t sb = ds4_gpu_tensor_bytes(split);
    ds4_gpu_tensor *post = ds4_gpu_tensor_view(split, (uint64_t)n_hc * 4,
                                               sb - (uint64_t)n_hc * 4);
    ds4_gpu_tensor *comb = ds4_gpu_tensor_view(split, 2ull * n_hc * 4,
                                               sb - 2ull * n_hc * 4);
    if (!post || !comb) return 0;
    const int ok = ds4_vk_hc_expand_impl(out_hc, block_out, block_add,
                                         residual_hc, post, comb, n_embd,
                                         n_hc, 1);
    ds4_gpu_tensor_free(post);
    ds4_gpu_tensor_free(comb);
    return ok;
}

int ds4_gpu_output_hc_weights_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *pre,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                scale_offset,
        uint64_t                base_offset,
        uint32_t                n_hc,
        float                   eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !pre || !model_map || n_hc == 0 || (n_hc % 4u) != 0) return 0;
    const uint64_t row_bytes = (uint64_t)n_hc * 4;
    const uint64_t out_bytes = ds4_gpu_tensor_bytes(out);
    if (out_bytes < row_bytes || out_bytes % row_bytes != 0) return 0;
    const uint64_t n_tokens = out_bytes / row_bytes;
    if (n_tokens == 0 || n_tokens > UINT32_MAX ||
        ds4_gpu_tensor_bytes(pre) < out_bytes ||
        scale_offset > model_size || 4 > model_size - scale_offset ||
        base_offset > model_size || row_bytes > model_size - base_offset)
        return 0;

    typedef struct {
        uint64_t pre, hc_scale, hc_base, dst;
        float post_scale, eps;
        uint32_t n_hc, n_tokens;
    } args_t; /* 48 B */
    args_t args = { .pre = ds4_vk_addr_of(pre->ptr),
                    .hc_scale = ds4_vk_addr_of((const char *)model_map + scale_offset),
                    .hc_base = ds4_vk_addr_of((const char *)model_map + base_offset),
                    .dst = ds4_vk_addr_of(out->ptr),
                    .post_scale = 1.0f, .eps = eps,
                    .n_hc = n_hc, .n_tokens = (uint32_t)n_tokens };
    if (!args.pre || !args.hc_scale || !args.hc_base || !args.dst) return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_hc_output_weights_spv,
                                       vk_hc_output_weights_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args),
                           (uint32_t)((n_hc / 4u) * n_tokens), 1, 1);
}

int ds4_gpu_hc_rms_norm_mix_f16_available(void) { return 1; }

int ds4_gpu_hc_rms_norm_mix_f16_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              n,
        uint32_t              out_dim,
        float                 eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map || n != 16384u || out_dim != 24u) return 0;
    const uint64_t row_bytes = (uint64_t)n * 2;
    const uint64_t weight_bytes = row_bytes * out_dim;
    if (weight_offset > model_size || weight_bytes > model_size - weight_offset ||
        ds4_gpu_tensor_bytes(x) < (uint64_t)n * 4 ||
        ds4_gpu_tensor_bytes(out) < (uint64_t)out_dim * 4)
        return 0;

    typedef struct {
        uint64_t x, w, dst;
        uint32_t n, out_dim;
        float eps;
        uint32_t pad;
    } args_t; /* 40 B */
    args_t args = { .x = ds4_vk_addr_of(x->ptr),
                    .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
                    .dst = ds4_vk_addr_of(out->ptr),
                    .n = n, .out_dim = out_dim, .eps = eps };
    if (!args.x || !args.w || !args.dst) return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_hc_rms_norm_mix_f16_spv,
                                       vk_hc_rms_norm_mix_f16_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args), (out_dim + 1u) / 2u, 1, 1);
}

/* ------------------------------------------------------------------ */
/* MoE router selection (softplus+sqrt, top-k, weights)                */
/* ------------------------------------------------------------------ */

/* Shared implementation for the one-token and batch router selects.
 * Mirrors ds4_gpu_encode_router_select: softplus+sqrt transform, optional
 * bias add (scratch), top-k via the argsort machinery (or the 256-thread
 * bitonic finalize for the one-token fast path), then the normalized
 * expert weights (clamp 6.103515625e-5, scale). */
static int ds4_vk_router_select_impl(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                bias_offset,
        uint64_t                hash_offset,
        uint32_t                hash_rows,
        uint32_t                token,
        uint32_t                n_expert,
        uint32_t                n_expert_used,
        float                   expert_weight_scale,
        bool                    has_bias,
        bool                    hash_mode,
        const ds4_gpu_tensor *logits,
        const ds4_gpu_tensor *tokens,
        uint32_t                n_tokens) {
    if (!selected || !weights || !probs || !logits || !model_map ||
        n_expert == 0 || n_expert_used == 0 || n_tokens == 0) return 0;
    if (hash_mode && token >= hash_rows) return 0;
    if (hash_mode && n_tokens > 1u &&
        (!tokens || ds4_gpu_tensor_bytes(tokens) < (uint64_t)n_tokens * 4))
        return 0;
    if (ds4_gpu_tensor_bytes(logits) < (uint64_t)n_expert * n_tokens * 4 ||
        ds4_gpu_tensor_bytes(selected) < (uint64_t)n_expert_used * n_tokens * 4 ||
        ds4_gpu_tensor_bytes(weights) < (uint64_t)n_expert_used * n_tokens * 4 ||
        ds4_gpu_tensor_bytes(probs) < (uint64_t)n_expert * n_tokens * 4)
        return 0;
    if ((n_expert & 3u) != 0) {
        fprintf(stderr, "ds4: router select requires n_expert %% 4 == 0\n");
        return 0;
    }

    /* stage 1: probs = sqrt(softplus(logits)) */
    typedef struct {
        uint64_t src, dst;
        uint32_t n, pad0, pad1, pad2;
    } sp_args_t; /* 32 B */
    sp_args_t sa = { .src = ds4_vk_addr_of(logits->ptr),
                     .dst = ds4_vk_addr_of(probs->ptr),
                     .n = n_expert * n_tokens };
    if (!sa.src || !sa.dst) return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_router_softplus_sqrt_spv,
                                       vk_router_softplus_sqrt_spv_len, NULL);
    if (!p) return 0;
    if (!ds4_vk_dispatch(p, &sa, sizeof(sa), sa.n / 4u / 256u + 1u, 1, 1))
        return 0;

    const bool use_finalize = !hash_mode && n_tokens == 1u &&
                              n_expert == 256u && n_expert_used == 6u;
    /* hash mode: one workgroup per token (n_tokens == 1 keeps the decode
     * fast path, grid (1,1,1), pc.token, use_token_buffer=0). */
    const bool use_hash_finalize = hash_mode && n_expert <= 256u;
    if (use_finalize || use_hash_finalize) {
        /* one-token fast path: 256-thread bitonic top-k (or hash copy) */
        typedef struct {
            uint64_t probs, bias, hash, tokens, selected;
            uint32_t n_expert, n_expert_used, has_bias, hash_mode;
            uint32_t use_token_buffer, token, hash_rows, pad;
        } fin_args_t; /* 72 B */
        fin_args_t fa = { .probs = ds4_vk_addr_of(probs->ptr),
                          .bias = has_bias && !hash_mode
                              ? ds4_vk_addr_of((const char *)model_map + bias_offset) : 0,
                          .hash = hash_mode
                              ? ds4_vk_addr_of((const char *)model_map + hash_offset) : 0,
                          .tokens = (hash_mode && n_tokens > 1u)
                              ? ds4_vk_addr_of(tokens->ptr) : 0,
                          .selected = ds4_vk_addr_of(selected->ptr),
                          .n_expert = n_expert, .n_expert_used = n_expert_used,
                          .has_bias = has_bias && !hash_mode ? 1u : 0u,
                          .hash_mode = hash_mode ? 1u : 0u,
                          .use_token_buffer = (hash_mode && n_tokens > 1u) ? 1u : 0u,
                          .token = token,
                          .hash_rows = hash_rows };
        if (hash_mode && !fa.hash) return 0;
        if (hash_mode && n_tokens > 1u && !fa.tokens) return 0;
        if (has_bias && !hash_mode && !fa.bias) return 0;
        if (!fa.probs || !fa.selected) return 0;
        VkPipeline fp = ds4_vk_pipeline_get(vk_router_finalize_spv,
                                            vk_router_finalize_spv_len, NULL);
        if (!fp) return 0;
        if (!ds4_vk_dispatch(fp, &fa, sizeof(fa),
                             hash_mode ? (uint32_t)n_tokens : 1u, 1, 1))
            return 0;
    } else {
        /* general path: bias add (scratch) then argsort top-k */
        ds4_gpu_tensor *score_tensor = (ds4_gpu_tensor *)probs;
        if (has_bias && !hash_mode) {
            const uint64_t need = (uint64_t)n_expert * n_tokens * 4;
            if (bias_offset > model_size ||
                (uint64_t)n_expert * 4 > model_size - bias_offset)
                return 0;
            if (!g_router_scratch || g_router_scratch_bytes < need) {
                if (g_router_scratch) ds4_vk_retire_tensor(g_router_scratch);
                g_router_scratch = ds4_gpu_tensor_alloc(need);
                if (!g_router_scratch) return 0;
                g_router_scratch_bytes = need;
            }
            typedef struct {
                uint64_t src, bias, dst;
                uint32_t n, n_tokens, pad0, pad1;
            } ba_args_t; /* 40 B */
            ba_args_t ba = { .src = ds4_vk_addr_of(probs->ptr),
                             .bias = ds4_vk_addr_of((const char *)model_map + bias_offset),
                             .dst = ds4_vk_addr_of(g_router_scratch->ptr),
                             .n = n_expert, .n_tokens = n_tokens };
            if (!ba.src || !ba.bias || !ba.dst) return 0;
            VkPipeline bp = ds4_vk_pipeline_get(vk_router_bias_add_spv,
                                                vk_router_bias_add_spv_len, NULL);
            if (!bp) return 0;
            if (!ds4_vk_dispatch(bp, &ba, sizeof(ba),
                                 (n_expert * n_tokens + 255u) / 256u, 1, 1))
                return 0;
            score_tensor = g_router_scratch;
        }
        if (hash_mode) {
            fprintf(stderr, "ds4: router hash mode requires n_tokens == 1\n");
            return 0;
        }
        if (!ds4_gpu_indexer_topk_tensor(selected, score_tensor, n_expert,
                                         n_tokens, n_expert_used))
            return 0;
    }

    /* stage 3: weights = gather(probs[selected]) normalized + scaled */
    typedef struct {
        uint64_t probs, selected, weights;
        uint32_t n_expert, n_expert_used, n_tokens;
        float scale;
    } w_args_t; /* 40 B */
    w_args_t wa = { .probs = ds4_vk_addr_of(probs->ptr),
                    .selected = ds4_vk_addr_of(selected->ptr),
                    .weights = ds4_vk_addr_of(weights->ptr),
                    .n_expert = n_expert, .n_expert_used = n_expert_used,
                    .n_tokens = n_tokens, .scale = expert_weight_scale };
    if (!wa.probs || !wa.selected || !wa.weights) return 0;
    VkPipeline wp = ds4_vk_pipeline_get(vk_router_weights_spv,
                                        vk_router_weights_spv_len, NULL);
    if (!wp) return 0;
    return ds4_vk_dispatch(wp, &wa, sizeof(wa), n_tokens, 1, 1);
}

int ds4_gpu_router_select_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                bias_offset,
        uint64_t                hash_offset,
        uint32_t                hash_rows,
        uint32_t                token,
        uint32_t                n_expert,
        uint32_t                n_expert_used,
        float                   expert_weight_scale,
        uint32_t                n_expert_groups,
        uint32_t                n_group_used,
        bool                    has_bias,
        bool                    hash_mode,
        const ds4_gpu_tensor *logits) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n_expert_groups > 1u || n_group_used > 0u) {
        fprintf(stderr, "ds4: router group gating is not part of this path\n");
        return 0;
    }
    return ds4_vk_router_select_impl(selected, weights, probs, model_map,
                                     model_size, bias_offset, hash_offset,
                                     hash_rows, token, n_expert, n_expert_used,
                                     expert_weight_scale, has_bias, hash_mode,
                                     logits, NULL, 1);
}

int ds4_gpu_router_select_batch_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                bias_offset,
        uint64_t                hash_offset,
        uint32_t                hash_rows,
        uint32_t                n_expert_groups,
        uint32_t                n_group_used,
        bool                    has_bias,
        bool                    hash_mode,
        const ds4_gpu_tensor *logits,
        const ds4_gpu_tensor *tokens,
        uint32_t                n_expert,
        uint32_t                n_expert_used,
        float                   expert_weight_scale,
        uint32_t                n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n_expert_groups > 1u || n_group_used > 0u) {
        fprintf(stderr, "ds4: router group gating is not part of this path\n");
        return 0;
    }
    if (hash_mode && (!tokens || ds4_gpu_tensor_bytes(tokens) <
                                        (uint64_t)n_tokens * 4)) {
        return 0;
    }
    return ds4_vk_router_select_impl(selected, weights, probs, model_map,
                                     model_size, bias_offset, hash_offset,
                                     hash_rows, 0, n_expert, n_expert_used,
                                     expert_weight_scale, has_bias, hash_mode,
                                     logits, tokens, n_tokens);
}

/* ------------------------------------------------------------------ */
/* routed MoE (IQ2_XXS gate/up pair + SwiGLU, Q2_K down sum6)         */
/* ------------------------------------------------------------------ */

/* Shared routed-MoE implementation for one and batch tokens. Mirrors the
 * Metal _id_ path (kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32 +
 * kernel_mul_mv_id_q2_K_sum6_f32): the kernels resolve expert addresses
 * IN-KERNEL from the GPU-side `selected` ids (base + id*expert_bytes,
 * nb02), so there is no host readback, no per-expert address table and
 * no submit+wait per layer -- the 43 round trips per token of the old
 * address-table path are gone, and the router finalize's RAW on
 * selected/weights is covered by the coarse dispatch barrier. This also
 * makes the MoE legal inside a decode-graph island (stable BDA + per-
 * token selected values re-read at replay). v1 supports IQ2_XXS gate/up
 * + Q2_K down (the DS4F decode quant set); other types stay stubbed. */

/* Campanha B (2026-09-22): store de diagnóstico gate/up do par roteado.
 * O consumidor fundido sum6 lê só o `mid`; o motor desliga os stores quando
 * nenhum dump os pede.  Default ligado: parity/microbench seguem lendo
 * gate/up.  O flag viaja no campo `ne00_tok` do push constant do kernel
 * t4 (não usado por ele) para não crescer o bloco de 128 B. */
static bool g_moe_pair_store_gate_up = true;

void ds4_gpu_moe_set_pair_gate_up_store(bool enable) {
    g_moe_pair_store_gate_up = enable;
}

uint64_t ds4_gpu_moe_q4k_m1_count(void) {
    return g_moe_q4k_m1_dispatch_count;
}

/* O sum6 do Vulkan lê os pesos down direto do mapa; o scratch `experts`
 * só é endereçado nos caminhos TP-EP (troca de slots entre ranks), que
 * reusam o buffer como staging.  Single-node não aloca. */
bool ds4_gpu_routed_moe_down_scratch_needed(void) {
    return ds4_vk_tp_world_is_two() != 0;
}

/* Q4_K x Q8_K grouped prefill path (AUDIT-2026-10-06 §9/D02).  Expert-major
 * tiles built from the same rowlist gather used by the IQ2/Q2 path; the pair
 * and down kernels decode each Q4_K weight row once per TILE_M=4 entries and
 * use integer dotPacked4x8 against the Q8_K activation (the CPU canonical
 * ds4_vec_dot_q4_K_q8_K contract).  A deterministic slot-order combine
 * (vk_moe_sum6_rowlist mode 1) sums the per-entry down partials.  Returns 0
 * when the path is unavailable so the caller can fall back to the simple
 * F32 kernels. */
static int ds4_vk_routed_moe_q4k_q8k(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                down_offset,
        uint64_t                gate_expert_bytes,
        uint64_t                gate_row_bytes,
        uint64_t                down_expert_bytes,
        uint64_t                down_row_bytes,
        uint32_t                expert_in_dim,
        uint32_t                expert_mid_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t                n_total_expert,
        uint32_t                n_expert,
        float                   clamp,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *add_in,
        uint32_t                n_tokens,
        uint32_t                tp_first,
        uint32_t                tp_owned) {
    if (n_tokens < 2u || n_expert == 0u ||
        (expert_in_dim % 256u) != 0 || (expert_mid_dim % 256u) != 0)
        return 0;
    const uint32_t n_bind_expert = tp_owned ? tp_owned : n_total_expert;
    const uint64_t n_pairs = (uint64_t)n_tokens * n_expert;
    if (n_pairs == 0u || n_pairs > UINT32_MAX) return 0;

    /* rowlist gather scratch (shared with the IQ2 path; grow on demand) */
    const uint64_t need_entries = n_pairs * 16u;
    if (!g_moe_rl_entries || g_moe_rl_entries_bytes < need_entries) {
        if (g_moe_rl_entries) ds4_vk_retire_tensor(g_moe_rl_entries);
        g_moe_rl_entries = ds4_gpu_tensor_alloc(need_entries);
        g_moe_rl_entries_bytes = need_entries;
        if (!g_moe_rl_entries) return 0;
    }
    const uint64_t need_aux = (uint64_t)(n_bind_expert + 1u) * 4u;
    if (!g_moe_rl_counts || g_moe_rl_counts_bytes < need_aux) {
        if (g_moe_rl_counts) ds4_vk_retire_tensor(g_moe_rl_counts);
        g_moe_rl_counts = ds4_gpu_tensor_alloc(need_aux);
        g_moe_rl_counts_bytes = need_aux;
        if (!g_moe_rl_counts) return 0;
    }
    if (!g_moe_rl_offsets || g_moe_rl_offsets_bytes < need_aux) {
        if (g_moe_rl_offsets) ds4_vk_retire_tensor(g_moe_rl_offsets);
        g_moe_rl_offsets = ds4_gpu_tensor_alloc(need_aux);
        g_moe_rl_offsets_bytes = need_aux;
        if (!g_moe_rl_offsets) return 0;
    }
    if (!g_moe_rl_entry_of || g_moe_rl_entry_of_bytes < n_pairs * 4u) {
        if (g_moe_rl_entry_of) ds4_vk_retire_tensor(g_moe_rl_entry_of);
        g_moe_rl_entry_of = ds4_gpu_tensor_alloc(n_pairs * 4u);
        g_moe_rl_entry_of_bytes = n_pairs * 4u;
        if (!g_moe_rl_entry_of) return 0;
    }
    const uint64_t need_tiles =
        (n_pairs / 4u + n_bind_expert + 1u) * 4u;
    if (!g_moe_tile_expert || g_moe_tile_expert_bytes < need_tiles) {
        if (g_moe_tile_expert) ds4_vk_retire_tensor(g_moe_tile_expert);
        if (g_moe_tile_entry0) ds4_vk_retire_tensor(g_moe_tile_entry0);
        g_moe_tile_expert = ds4_gpu_tensor_alloc(need_tiles);
        g_moe_tile_entry0 = ds4_gpu_tensor_alloc(need_tiles);
        g_moe_tile_expert_bytes = need_tiles;
        if (!g_moe_tile_expert || !g_moe_tile_entry0) return 0;
    }
    if (!g_moe_tile_count) {
        g_moe_tile_count = ds4_gpu_tensor_alloc(4u);
        if (!g_moe_tile_count) return 0;
    }

    if (!ds4_gpu_tensor_fill_f32(g_moe_rl_counts, 0.0f, n_bind_expert + 1u))
        return 0;

    typedef struct {
        uint64_t selected, weights, counts, offsets, entries, entry_of;
        uint32_t n_tokens, n_expert, n_owned;
        int32_t tp_base, tp_count;
        uint32_t mode;
    } gather_rl_args_t; /* 72 B */
    gather_rl_args_t ga = {
        .selected = ds4_vk_addr_of(selected->ptr),
        .weights = ds4_vk_addr_of(weights->ptr),
        .counts = ds4_vk_addr_of(g_moe_rl_counts->ptr),
        .offsets = ds4_vk_addr_of(g_moe_rl_offsets->ptr),
        .entries = ds4_vk_addr_of(g_moe_rl_entries->ptr),
        .entry_of = ds4_vk_addr_of(g_moe_rl_entry_of->ptr),
        .n_tokens = n_tokens, .n_expert = n_expert,
        .n_owned = n_bind_expert,
        .tp_base = (int32_t)tp_first, .tp_count = (int32_t)tp_owned,
        .mode = 0 };
    VkPipeline gp = ds4_vk_pipeline_get(vk_moe_gather_rowlist_spv,
                                        vk_moe_gather_rowlist_spv_len,
                                        NULL);
    if (!gp) return 0;
    if (!ds4_vk_dispatch(gp, &ga, sizeof(ga), 1, 1, 1)) return 0;
    ga.mode = 1;
    if (!ds4_vk_dispatch(gp, &ga, sizeof(ga), 1, 1, 1)) return 0;

    typedef struct {
        uint64_t offsets, tile_expert, tile_entry0, tile_count;
        uint32_t n_owned, tile_m;
    } tile_build_args_t; /* 32 B */
    tile_build_args_t tba = {
        .offsets = ds4_vk_addr_of(g_moe_rl_offsets->ptr),
        .tile_expert = ds4_vk_addr_of(g_moe_tile_expert->ptr),
        .tile_entry0 = ds4_vk_addr_of(g_moe_tile_entry0->ptr),
        .tile_count = ds4_vk_addr_of(g_moe_tile_count->ptr),
        .n_owned = n_bind_expert, .tile_m = 4u };
    VkPipeline tbp = ds4_vk_pipeline_get(vk_moe_tile_build_spv,
                                         vk_moe_tile_build_spv_len, NULL);
    if (!tbp) return 0;
    if (!ds4_vk_dispatch(tbp, &tba, sizeof(tba), 1, 1, 1)) return 0;


    /* Q8_K x and mid (exact quantizer) */
    const uint32_t nb_in = expert_in_dim / 256u;
    const uint32_t nb_mid = expert_mid_dim / 256u;
    const uint64_t need_xq = (uint64_t)n_tokens * nb_in * 292u;
    const uint64_t need_midq = (uint64_t)n_tokens * n_expert * nb_mid * 292u;
    if (!g_moe_q8k_xq || g_moe_q8k_xq_bytes < need_xq) {
        if (g_moe_q8k_xq) ds4_vk_retire_tensor(g_moe_q8k_xq);
        g_moe_q8k_xq = ds4_gpu_tensor_alloc(need_xq);
        g_moe_q8k_xq_bytes = need_xq;
        if (!g_moe_q8k_xq) return 0;
    }
    if (!g_moe_q8k_midq || g_moe_q8k_midq_bytes < need_midq) {
        if (g_moe_q8k_midq) ds4_vk_retire_tensor(g_moe_q8k_midq);
        g_moe_q8k_midq = ds4_gpu_tensor_alloc(need_midq);
        g_moe_q8k_midq_bytes = need_midq;
        if (!g_moe_q8k_midq) return 0;
    }
    typedef struct {
        uint64_t x, dst;
        uint32_t in_dim, n_tok;
    } q8k_quant_args_t; /* 24 B — vk_q8_k_quantize_exact */
    VkPipeline qp = ds4_vk_pipeline_get(vk_q8_k_quantize_exact_spv,
                                        vk_q8_k_quantize_exact_spv_len,
                                        NULL);
    if (!qp) return 0;
    q8k_quant_args_t qa = {
        .x = ds4_vk_addr_of(x->ptr),
        .dst = ds4_vk_addr_of(g_moe_q8k_xq->ptr),
        .in_dim = expert_in_dim, .n_tok = n_tokens };
    if (!qa.x || !qa.dst) return 0;
    if (!ds4_vk_dispatch(qp, &qa, sizeof(qa), nb_in, n_tokens, 1)) return 0;


    /* pair tile (Q4_K x Q8_K, TILE_M=4, NR0=8 x NSG=2) */
    typedef struct {
        uint64_t gate_base, up_base, x, x_raw, dst_gate, dst_up, dst_mid,
                 entries, offsets, tile_expert, tile_entry0, tile_count;
        uint32_t ne00, ne0, ne00_tok, nb01, nb02;
        float clamp;
        uint32_t n_expert, n_owned;
    } pair_tile_args_t; /* 128 B — MUST match the tile shaders */
    pair_tile_args_t pta = {
        .gate_base = ds4_vk_addr_of((const char *)model_map + gate_offset),
        .up_base = ds4_vk_addr_of((const char *)model_map + up_offset),
        .x = qa.dst, .x_raw = qa.dst,
        .dst_gate = ds4_vk_addr_of(gate->ptr),
        .dst_up = ds4_vk_addr_of(up->ptr),
        .dst_mid = ds4_vk_addr_of(mid->ptr),
        .entries = ds4_vk_addr_of(g_moe_rl_entries->ptr),
        .offsets = ds4_vk_addr_of(g_moe_rl_offsets->ptr),
        .tile_expert = ds4_vk_addr_of(g_moe_tile_expert->ptr),
        .tile_entry0 = ds4_vk_addr_of(g_moe_tile_entry0->ptr),
        .tile_count = ds4_vk_addr_of(g_moe_tile_count->ptr),
        .ne00 = expert_in_dim, .ne0 = expert_mid_dim,
        .ne00_tok = getenv("DS4_VK_MOE_Q4K_DEBUG") ? 0u :
                     (g_moe_pair_store_gate_up ? 1u : 0u),
        .nb01 = (uint32_t)gate_row_bytes,
        .nb02 = (uint32_t)gate_expert_bytes,
        .clamp = clamp, .n_expert = n_expert, .n_owned = n_bind_expert };
    if (!pta.gate_base || !pta.up_base || !pta.x || !pta.dst_gate ||
        !pta.dst_up || !pta.dst_mid || !pta.entries || !pta.offsets ||
        !pta.tile_expert || !pta.tile_entry0 || !pta.tile_count)
        return 0;
    VkPipeline pp = ds4_vk_pipeline_get(
        vk_moe_pair_swiglu_q4k_q8k_t4_spv,
        vk_moe_pair_swiglu_q4k_q8k_t4_spv_len, NULL);
    if (!pp) return 0;
    if (!ds4_vk_dispatch(pp, &pta, sizeof(pta),
                         (expert_mid_dim + 15u) / 16u,
                         (uint32_t)(n_pairs / 4u + n_bind_expert), 1))
        return 0;

    /* mid -> Q8_K (one row per (token,slot)) */
    qa.x = ds4_vk_addr_of(mid->ptr);
    qa.dst = ds4_vk_addr_of(g_moe_q8k_midq->ptr);
    qa.in_dim = expert_mid_dim;
    qa.n_tok = n_tokens * n_expert;
    if (!qa.x || !qa.dst) return 0;
    if (!ds4_vk_dispatch(qp, &qa, sizeof(qa), nb_mid,
                         n_tokens * n_expert, 1))
        return 0;

    /* down tile (Q4_K x Q8_K) into per-entry partials */
    const uint64_t need_slots = n_pairs * out_dim * 4u;
    if (!g_moe_q8k_down_slots || g_moe_q8k_down_slots_bytes < need_slots) {
        if (g_moe_q8k_down_slots) ds4_vk_retire_tensor(g_moe_q8k_down_slots);
        g_moe_q8k_down_slots = ds4_gpu_tensor_alloc(need_slots);
        g_moe_q8k_down_slots_bytes = need_slots;
        if (!g_moe_q8k_down_slots) return 0;
    }
    typedef struct {
        uint64_t down_base, midq;
        uint64_t dst_slots, entries, offsets, tile_expert, tile_entry0,
                 tile_count;
        uint32_t ne00, ne0, nb01, nb02;
        uint32_t mid_row_bytes, mid_token_bytes, n_tokens, n_expert;
    } down_tile_args_t; /* 96 B — MUST match the shader */
    down_tile_args_t dta = {
        .down_base = ds4_vk_addr_of((const char *)model_map + down_offset),
        .midq = qa.dst,
        .dst_slots = ds4_vk_addr_of(g_moe_q8k_down_slots->ptr),
        .entries = ds4_vk_addr_of(g_moe_rl_entries->ptr),
        .offsets = ds4_vk_addr_of(g_moe_rl_offsets->ptr),
        .tile_expert = ds4_vk_addr_of(g_moe_tile_expert->ptr),
        .tile_entry0 = ds4_vk_addr_of(g_moe_tile_entry0->ptr),
        .tile_count = ds4_vk_addr_of(g_moe_tile_count->ptr),
        .ne00 = expert_mid_dim, .ne0 = out_dim,
        .nb01 = (uint32_t)down_row_bytes,
        .nb02 = (uint32_t)down_expert_bytes,
        .mid_row_bytes = nb_mid * 292u,
        .mid_token_bytes = n_expert * nb_mid * 292u,
        .n_tokens = n_tokens, .n_expert = n_expert };
    if (!dta.down_base || !dta.midq || !dta.dst_slots || !dta.entries ||
        !dta.offsets || !dta.tile_expert || !dta.tile_entry0 ||
        !dta.tile_count)
        return 0;
    VkPipeline dp = ds4_vk_pipeline_get(vk_moe_down_tile_q4k_q8k_spv,
                                        vk_moe_down_tile_q4k_q8k_spv_len,
                                        NULL);
    if (!dp) return 0;
    if (!ds4_vk_dispatch(dp, &dta, sizeof(dta), (out_dim + 15u) / 16u,
                         (uint32_t)(n_pairs / 4u + n_bind_expert), 1))
        return 0;

    /* deterministic slot-order combine (same consumer as the IQ2 path) */
    typedef struct {
        uint64_t down_base, mid, mid_raw, down_slots, dst, entries,
                 offsets, entry_of, addend;
        uint32_t ne00, ne0, nb01, nb02, mid_row_bytes,
                 mid_token_bytes, n_tokens, n_expert, n_owned, mode;
    } sum_rl_args_t; /* 108 B — vk_moe_sum6_rowlist */
    sum_rl_args_t sra = {
        .down_base = dta.down_base,
        .mid = qa.dst, .mid_raw = qa.dst,
        .down_slots = dta.dst_slots,
        .dst = ds4_vk_addr_of(out->ptr),
        .entries = dta.entries,
        .offsets = dta.offsets,
        .entry_of = ds4_vk_addr_of(g_moe_rl_entry_of->ptr),
        .addend = add_in ? ds4_vk_addr_of(add_in->ptr) : 0,
        .ne00 = expert_mid_dim, .ne0 = out_dim,
        .nb01 = (uint32_t)down_row_bytes,
        .nb02 = (uint32_t)down_expert_bytes,
        .mid_row_bytes = nb_mid * 292u,
        .mid_token_bytes = n_expert * nb_mid * 292u,
        .n_tokens = n_tokens, .n_expert = n_expert,
        .n_owned = n_bind_expert, .mode = 1 };
    if (!sra.down_base || !sra.mid || !sra.dst || !sra.entries ||
        !sra.offsets || !sra.entry_of)
        return 0;
    VkPipeline srp = ds4_vk_pipeline_get(vk_moe_sum6_rowlist_spv,
                                         vk_moe_sum6_rowlist_spv_len, NULL);
    if (!srp) return 0;
    if (!ds4_vk_dispatch(srp, &sra, sizeof(sra), (out_dim + 63u) / 64u,
                         n_tokens, 1))
        return 0;
    {
        static bool reported;
        if (!reported) {
            fprintf(stderr, "ds4: MoE Q4_K grouped Q8_K path active "
                            "(pair+down tiles, n_tok=%u, owned=%u/%u)\n",
                    n_tokens, n_bind_expert, n_total_expert);
            reported = true;
        }
    }
    return 1;
}

/* Q4_K x Q8_K decode M=1 (AUDIT-2026-10-07 §8 campanha 1): the canonical
 * Q8_K activation contract of the CPU decode path (ds4_quantize_row_q8_K +
 * ds4_vec_dot_q4_K_q8_K) with packed DP4 weight words, no token tiles.
 * The old correct-but-crude M1 pair/sum6 used Q4_K x F32 and re-decoded the
 * block metadata eight times per 256-block; this path quantizes x once,
 * decodes each Q4_K row once per 128-bit word and reduces the eight groups
 * of a block with one clustered add before the float d/dmin scaling.
 * selected/BDA ownership and the slot-order down accumulation are identical
 * to the CPU canonical.  Small scratch: xq (ne00/256 blocks) and midq
 * (n_expert * ne00/256 blocks), 292 B per block.  Returns 0 when the path
 * is unavailable so the caller can fall back to the F32 kernels. */
static int ds4_vk_routed_moe_q4k_q8k_m1(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                down_offset,
        uint64_t                gate_expert_bytes,
        uint64_t                gate_row_bytes,
        uint64_t                down_expert_bytes,
        uint64_t                down_row_bytes,
        uint32_t                expert_in_dim,
        uint32_t                expert_mid_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t                n_total_expert,
        uint32_t                n_expert,
        float                   clamp,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *add_in,
        uint32_t                tp_first,
        uint32_t                tp_owned) {
    if ((expert_in_dim % 256u) != 0 || (expert_mid_dim % 256u) != 0)
        return 0;
    const uint32_t n_bind_expert = tp_owned ? tp_owned : n_total_expert;
    const uint32_t nb_in = expert_in_dim / 256u;
    const uint32_t nb_mid = expert_mid_dim / 256u;

    const uint64_t need_xq = (uint64_t)nb_in * 292u;
    const uint64_t need_midq = (uint64_t)n_expert * nb_mid * 292u;
    if (!g_moe_q8k_xq || g_moe_q8k_xq_bytes < need_xq) {
        if (g_moe_q8k_xq) ds4_vk_retire_tensor(g_moe_q8k_xq);
        g_moe_q8k_xq = ds4_gpu_tensor_alloc(need_xq);
        g_moe_q8k_xq_bytes = need_xq;
        if (!g_moe_q8k_xq) return 0;
    }
    if (!g_moe_q8k_midq || g_moe_q8k_midq_bytes < need_midq) {
        if (g_moe_q8k_midq) ds4_vk_retire_tensor(g_moe_q8k_midq);
        g_moe_q8k_midq = ds4_gpu_tensor_alloc(need_midq);
        g_moe_q8k_midq_bytes = need_midq;
        if (!g_moe_q8k_midq) return 0;
    }

    typedef struct {
        uint64_t x, dst;
        uint32_t in_dim, n_tok;
    } q8k_quant_args_t; /* 24 B — vk_q8_k_quantize_exact */
    VkPipeline qp = ds4_vk_pipeline_get(vk_q8_k_quantize_exact_spv,
                                        vk_q8_k_quantize_exact_spv_len,
                                        NULL);
    if (!qp) return 0;

    /* x -> Q8_K (one token, contiguous) */
    q8k_quant_args_t qa = {
        .x = ds4_vk_addr_of(x->ptr),
        .dst = ds4_vk_addr_of(g_moe_q8k_xq->ptr),
        .in_dim = expert_in_dim, .n_tok = 1u };
    if (!qa.x || !qa.dst) return 0;
    if (!ds4_vk_dispatch(qp, &qa, sizeof(qa), nb_in, 1, 1)) return 0;

    /* pair: Q8_K x, NR0=8 rows per wave, 2 waves per 64-thread workgroup */
    typedef struct {
        uint64_t gate_base, up_base, xq;
        uint64_t dst_gate, dst_up, dst_mid;
        uint64_t weights, selected;
        uint32_t ne00, ne0, ne00_tok, nb01, nb02, ne02;
        float clamp;
        uint32_t n_expert;
        int32_t tp_base, tp_count;
    } pair_q4k_m1_args_t; /* 104 B — MUST match vk_moe_pair_swiglu_q4k_q8k_m1 */
    pair_q4k_m1_args_t pa = {
        .gate_base = ds4_vk_addr_of((const char *)model_map + gate_offset),
        .up_base = ds4_vk_addr_of((const char *)model_map + up_offset),
        .xq = qa.dst,
        .dst_gate = ds4_vk_addr_of(gate->ptr),
        .dst_up = ds4_vk_addr_of(up->ptr),
        .dst_mid = ds4_vk_addr_of(mid->ptr),
        .weights = ds4_vk_addr_of(weights->ptr),
        .selected = ds4_vk_addr_of(selected->ptr),
        .ne00 = expert_in_dim, .ne0 = expert_mid_dim,
        .ne00_tok = 0u,
        .nb01 = (uint32_t)gate_row_bytes,
        .nb02 = (uint32_t)gate_expert_bytes,
        .ne02 = n_total_expert,
        .clamp = clamp, .n_expert = n_expert,
        .tp_base = (int32_t)tp_first, .tp_count = (int32_t)tp_owned };
    if (!pa.gate_base || !pa.up_base || !pa.xq || !pa.dst_gate ||
        !pa.dst_up || !pa.dst_mid || !pa.weights || !pa.selected)
        return 0;
    VkPipeline pp = ds4_vk_pipeline_get(
        vk_moe_pair_swiglu_q4k_q8k_m1_spv,
        vk_moe_pair_swiglu_q4k_q8k_m1_spv_len, NULL);
    if (!pp) return 0;
    if (!ds4_vk_dispatch(pp, &pa, sizeof(pa),
                         (expert_mid_dim + 15u) / 16u, 1u, n_expert))
        return 0;

    /* mid -> Q8_K (one row per (token,slot); layout [n_expert][nb_mid]) */
    qa.x = ds4_vk_addr_of(mid->ptr);
    qa.dst = ds4_vk_addr_of(g_moe_q8k_midq->ptr);
    qa.in_dim = expert_mid_dim;
    qa.n_tok = n_expert;
    if (!qa.x || !qa.dst) return 0;
    if (!ds4_vk_dispatch(qp, &qa, sizeof(qa), nb_mid, n_expert, 1))
        return 0;

    /* down: accumulate the <=6 slot dots in slot order (CPU contract) */
    typedef struct {
        uint64_t down_base, midq, dst, selected;
        uint32_t ne00, ne0, nb01, nb02, ne02;
        uint32_t mid_row_bytes, mid_token_bytes;
        uint32_t n_tokens, n_expert;
        int32_t tp_base, tp_count;
        uint32_t pad;
        uint64_t addend;
    } sum_q4k_m1_args_t; /* 88 B — MUST match vk_moe_sum6_q4k_q8k_m1 */
    sum_q4k_m1_args_t sa = {
        .down_base = ds4_vk_addr_of((const char *)model_map + down_offset),
        .midq = qa.dst,
        .dst = ds4_vk_addr_of(out->ptr),
        .selected = ds4_vk_addr_of(selected->ptr),
        .ne00 = expert_mid_dim, .ne0 = out_dim,
        .nb01 = (uint32_t)down_row_bytes,
        .nb02 = (uint32_t)down_expert_bytes,
        .ne02 = n_total_expert,
        .mid_row_bytes = nb_mid * 292u,
        .mid_token_bytes = n_expert * nb_mid * 292u,
        .n_tokens = 1u, .n_expert = n_expert,
        .tp_base = (int32_t)tp_first, .tp_count = (int32_t)tp_owned,
        .pad = 0u,
        .addend = add_in ? ds4_vk_addr_of(add_in->ptr) : 0ul };
    if (!sa.down_base || !sa.midq || !sa.dst || !sa.selected) return 0;
    VkPipeline sp = ds4_vk_pipeline_get(vk_moe_sum6_q4k_q8k_m1_spv,
                                        vk_moe_sum6_q4k_q8k_m1_spv_len,
                                        NULL);
    if (!sp) return 0;
    if (!ds4_vk_dispatch(sp, &sa, sizeof(sa),
                         (out_dim + 15u) / 16u, 1u, 1u))
        return 0;
    {
        static bool reported;
        if (!reported) {
            fprintf(stderr, "ds4: MoE Q4_K M=1 Q8_K packed path active "
                            "(pair+down, owned=%u/%u, expert=%u)\n",
                    n_bind_expert, n_total_expert, n_expert);
            reported = true;
        }
    }
    g_moe_q4k_m1_dispatch_count++;
    return 1;
}

static int ds4_vk_routed_moe_impl(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *experts,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                down_offset,
        uint32_t                gate_type,
        uint32_t                down_type,
        uint64_t                gate_expert_bytes,
        uint64_t                gate_row_bytes,
        uint64_t                down_expert_bytes,
        uint64_t                down_row_bytes,
        uint32_t                expert_in_dim,
        uint32_t                expert_mid_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t                n_total_expert,
        uint32_t                n_expert,
        float                   clamp,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *add_in,
        uint32_t                n_tokens) {
    if (!out || !gate || !up || !mid || !x || !model_map || !selected ||
        !weights || n_total_expert == 0 || n_expert == 0 || n_expert > 6 ||
        gate_expert_bytes == 0 || down_expert_bytes == 0 ||
        gate_row_bytes == 0 || down_row_bytes == 0 ||
        (expert_in_dim % 256u) != 0 || (expert_mid_dim % 256u) != 0)
        return 0;
    /* Q4_K/Q4_K (AUDIT-2026-10-06 D01): the final DeepSeek target ships
     * routed Q4_K gate/up/down.  The dedicated pair+sum6 shaders use F32
     * activations (development contract; the CPU canonical is Q4_K x Q8_K)
     * and carry the TP-EP ownership fields, so the same rebase/ownership
     * logic below applies.  IQ2_XXS/Q2_K keeps the optimised path. */
    const bool q4k_moe = gate_type == 12u /* Q4_K */ &&
                         down_type == 12u /* Q4_K */;
    if (!q4k_moe && (gate_type != 16 /* IQ2_XXS */ ||
                     down_type != 10 /* Q2_K */)) {
        fprintf(stderr, "ds4: routed MoE supports IQ2_XXS gate + Q2_K down "
                        "or Q4_K gate/up/down (got %u/%u)\n",
                gate_type, down_type);
        return 0;
    }
    const uint64_t x_bytes = (uint64_t)expert_in_dim * n_tokens * 4;
    const uint64_t mid_bytes = (uint64_t)n_expert * expert_mid_dim *
                               n_tokens * 4;
    const uint64_t out_bytes = (uint64_t)out_dim * n_tokens * 4;
    if (ds4_gpu_tensor_bytes(x) < x_bytes ||
        ds4_gpu_tensor_bytes(gate) < mid_bytes ||
        ds4_gpu_tensor_bytes(up) < mid_bytes ||
        ds4_gpu_tensor_bytes(mid) < mid_bytes ||
        ds4_gpu_tensor_bytes(out) < out_bytes ||
        /* selected/weights are per-(token,slot): [n_tokens][n_expert] */
        ds4_gpu_tensor_bytes(selected) < (uint64_t)n_expert * n_tokens * 4 ||
        ds4_gpu_tensor_bytes(weights) < (uint64_t)n_expert * n_tokens * 4)
        return 0;
    /* `experts`/down scratch: o Vulkan não o endereça (o sum6 fundido lê os
     * pesos do mapa); a validação de tamanho existia só por simetria com o
     * Metal/CUDA e forçava o motor a alocar ~B*n_expert*out_dim*4 bytes
     * mortos por chunk.  Ver ds4_gpu_routed_moe_down_scratch_needed(). */
    if ((uint64_t)n_total_expert > UINT64_MAX / gate_expert_bytes ||
        (uint64_t)n_total_expert > UINT64_MAX / down_expert_bytes)
        return 0;
    /* TP-EP (Phase 6): only the owned contiguous expert range is resident
     * in the arena; bind the base pointers to the first OWNED expert and
     * tell the shaders the owned range (they rebase ids and skip the
     * peer's experts). The engine passes the full blob offsets; the arena
     * is registered from the sharded spans, so the owned range is what
     * model_map + offset must cover. */
    uint32_t tp_first = 0, tp_owned = 0;
    /* DSpark support model is never sharded – it lives fully on the
     * leader. Bypass TP rebasing when the MoE is for the support map
     * (otherwise the leader would drop 90 experts and propose garbage
     * like "加哥/Didžiulis/اليد" that the verifier then accepts). */
    const bool is_support_moe = (g_support_map && model_map == g_support_map);
    if (is_support_moe) {
        static int printed_support_bypass;
        if (!printed_support_bypass) { fprintf(stderr, "ds4: DSpark MoE bypass TP (support map %p)\n", model_map); printed_support_bypass=1; }
    }
    if (ds4_vk_tp_world_is_two() && !is_support_moe) {
        ds4_vk_tp_expert_range(n_total_expert, &tp_first, &tp_owned);
        if (tp_owned == 0 || tp_owned >= n_total_expert) return 0;
        gate_offset += (uint64_t)tp_first * gate_expert_bytes;
        up_offset += (uint64_t)tp_first * gate_expert_bytes;
        down_offset += (uint64_t)tp_first * down_expert_bytes;
    }
    const uint32_t n_bind_expert = tp_owned ? tp_owned : n_total_expert;
    const uint64_t gate_tensor_bytes =
        (uint64_t)n_bind_expert * gate_expert_bytes;
    const uint64_t down_tensor_bytes =
        (uint64_t)n_bind_expert * down_expert_bytes;
    if (gate_offset > model_size ||
        gate_tensor_bytes > model_size - gate_offset ||
        up_offset > model_size ||
        gate_tensor_bytes > model_size - up_offset ||
        down_offset > model_size ||
        down_tensor_bytes > model_size - down_offset)
        return 0;

    if (q4k_moe) {
        /* Q4_K pair (gate/up + SwiGLU + route weight) then down sum6.
         * Straightforward correct kernels (one (token,slot) per workgroup
         * in the pair, one output row per workgroup in the sum6): the
         * first support implementation for the final target, not the
         * prefill-optimised one (AUDIT-2026-10-06 §9). */
        if ((expert_in_dim % 256u) != 0 || (expert_mid_dim % 256u) != 0)
            return 0;
        g_moe_q4k_dispatch_count++;
        if (g_moe_q4k_dispatch_count == 1) {
            fprintf(stderr,
                    "ds4: MoE Q4_K experts (pair+sum6 F32; owned=%u/%u, "
                    "n_tok=%u)\n",
                    tp_owned ? tp_owned : n_total_expert, n_total_expert,
                    n_tokens);
        }
        /* AUDIT-2026-10-06 §9/D02: grouped Q4_K x Q8_K prefill path with
         * expert-major weight reuse.  Default ON since the 2026-10-06 E2E
         * qualification: parity vs the CPU oracle 43/0 (NT=2..16), pair
         * smoke + 1016-token prompt OK/deterministic on the 50/50 cluster
         * and the 256-token bench ~15x the simple F32 pair (0.28 vs 4.28
         * ms/token/layer).  Kill switch DS4_VK_MOE_Q4K_GROUPED=0 restores
         * the simple F32 pair/sum6. */
        {
            const char *grp = getenv("DS4_VK_MOE_Q4K_GROUPED");
            const bool grouped = !(grp && grp[0] == '0' && grp[1] == '\0') &&
                                 n_tokens >= 2u;
            if (grouped &&
                ds4_vk_routed_moe_q4k_q8k(
                        out, gate, up, mid, model_map,
                        gate_offset, up_offset, down_offset,
                        gate_expert_bytes, gate_row_bytes,
                        down_expert_bytes, down_row_bytes,
                        expert_in_dim, expert_mid_dim, out_dim,
                        selected, weights, n_total_expert, n_expert,
                        clamp, x, add_in, n_tokens, tp_first, tp_owned)) {
                return 1;
            }
            if (grouped) {
                static bool warned_grouped_fallback;
                if (!warned_grouped_fallback) {
                    fprintf(stderr,
                            "ds4: MoE Q4_K grouped path unavailable; "
                            "using simple F32 kernels (n_tok=%u)\n",
                            n_tokens);
                    warned_grouped_fallback = true;
                }
            }
        }
        /* AUDIT-2026-10-07 §8 campanha 1: decode M=1 with the canonical
         * Q4_K x Q8_K packed/DP4 path.  PROMOTED to default on 2026-10-08
         * after the E2E ABBA on the 50/50 pair (generation 1.51 -> 6.29 t/s,
         * 4.17x, prefill neutral; parity 62/0 L+W; trajectory ONxOFF 16/16
         * tokens, top8 8/8, drift 0.254-0.349).  Kill switch
         * DS4_VK_MOE_Q4K_M1_Q8K=0 restores the simple F32 pair/sum6. */
        if (n_tokens == 1u) {
            const char *m1q = getenv("DS4_VK_MOE_Q4K_M1_Q8K");
            const bool m1q8k =
                !(m1q && m1q[0] == '0' && m1q[1] == '\0');
            if (m1q8k &&
                ds4_vk_routed_moe_q4k_q8k_m1(
                        out, gate, up, mid, model_map,
                        gate_offset, up_offset, down_offset,
                        gate_expert_bytes, gate_row_bytes,
                        down_expert_bytes, down_row_bytes,
                        expert_in_dim, expert_mid_dim, out_dim,
                        selected, weights, n_total_expert, n_expert,
                        clamp, x, add_in, tp_first, tp_owned)) {
                return 1;
            }
        }
        typedef struct {
            uint64_t gate_base, up_base;
            uint64_t x;
            uint64_t dst_gate, dst_up, dst_mid;
            uint64_t weights, selected;
            uint32_t ne00, ne0, ne00_tok, nb01, nb02, ne02;
            float clamp;
            uint32_t n_expert;
            int tp_base;
            int tp_count;
        } pair_q4k_args_t; /* 104 B — MUST match vk_moe_pair_swiglu_q4k */
        pair_q4k_args_t qa = {
            .gate_base = ds4_vk_addr_of((const char *)model_map +
                                        gate_offset),
            .up_base = ds4_vk_addr_of((const char *)model_map + up_offset),
            .x = ds4_vk_addr_of(x->ptr),
            .dst_gate = ds4_vk_addr_of(gate->ptr),
            .dst_up = ds4_vk_addr_of(up->ptr),
            .dst_mid = ds4_vk_addr_of(mid->ptr),
            .weights = ds4_vk_addr_of(weights->ptr),
            .selected = ds4_vk_addr_of(selected->ptr),
            .ne00 = expert_in_dim, .ne0 = expert_mid_dim,
            .ne00_tok = expert_in_dim * 4,
            .nb01 = (uint32_t)gate_row_bytes,
            .nb02 = (uint32_t)gate_expert_bytes,
            .ne02 = n_total_expert,
            .clamp = clamp, .n_expert = n_expert,
            .tp_base = (int)tp_first, .tp_count = (int)tp_owned };
        if (!qa.gate_base || !qa.up_base || !qa.x || !qa.dst_gate ||
            !qa.dst_up || !qa.dst_mid || !qa.weights || !qa.selected)
            return 0;
        VkPipeline qp = ds4_vk_pipeline_get(vk_moe_pair_swiglu_q4k_spv,
                                            vk_moe_pair_swiglu_q4k_spv_len,
                                            NULL);
        if (!qp) return 0;
        /* NR0=4 rows x NSG=2 subgroups per 64-thread workgroup. */
        if (!ds4_vk_dispatch(qp, &qa, sizeof(qa),
                             (expert_mid_dim + 7u) / 8u, n_tokens, n_expert))
            return 0;

        typedef struct {
            uint64_t down_base, mid, dst;
            uint64_t selected;
            uint32_t ne00, ne0, nb01, nb02, ne02;
            uint32_t mid_row_bytes, mid_token_bytes;
            uint32_t n_tokens, n_expert;
            int tp_base;
            int tp_count;
            uint32_t pad;
            uint64_t addend;
        } sum_q4k_args_t; /* 88 B — MUST match vk_moe_sum6_q4k */
        sum_q4k_args_t sq = {
            .down_base = ds4_vk_addr_of((const char *)model_map +
                                        down_offset),
            .mid = ds4_vk_addr_of(mid->ptr),
            .dst = ds4_vk_addr_of(out->ptr),
            .selected = ds4_vk_addr_of(selected->ptr),
            .ne00 = expert_mid_dim, .ne0 = out_dim,
            .nb01 = (uint32_t)down_row_bytes,
            .nb02 = (uint32_t)down_expert_bytes,
            .ne02 = n_total_expert,
            .mid_row_bytes = expert_mid_dim * 4u,
            .mid_token_bytes = n_expert * expert_mid_dim * 4u,
            .n_tokens = n_tokens, .n_expert = n_expert,
            .tp_base = (int)tp_first, .tp_count = (int)tp_owned,
            .addend = add_in ? ds4_vk_addr_of(add_in->ptr) : 0 };
        if (!sq.down_base || !sq.mid || !sq.dst || !sq.selected) return 0;
        VkPipeline sp = ds4_vk_pipeline_get(vk_moe_sum6_q4k_spv,
                                            vk_moe_sum6_q4k_spv_len,
                                            NULL);
        if (!sp) return 0;
        /* NR0=8: one wave32 per row, 8 rows per workgroup. */
        if (!ds4_vk_dispatch(sp, &sq, sizeof(sq), (out_dim + 7u) / 8u,
                             n_tokens, 1))
            return 0;
        return 1;
    }

    /* In-kernel expert addressing: the kernels read the per-(token,slot)
     * ids from `selected` and compute base + id*nb02 themselves. The
     * bounds check lives in the shaders too (invalid ids skip the slot),
     * so a bad id can never dereference an unmapped expert address. */
    const uint32_t nr0 = 4u, nsg = 2u;
    const uint32_t row_groups = (expert_mid_dim + nr0 * nsg - 1u) /
                                (nr0 * nsg);

    /* Phase-5 A/B: DS4_VK_MOE_LOAD_MODE selects the MoE shader FILES
     * (0/unset = scalar baseline; 1/2/3 = the AB variant with uvec4
     * row-window weight loads + vec4 x/mid loads). Separate files
     * instead of a specialization constant: RADV miscompiled the
     * spec-constant variant of these kernels for some inputs (parity
     * failed only for certain x vectors; the no-spec pipelines were
     * always correct). The AB window paths need 16 B-aligned row bases:
     * ne00 % 2048 for IQ2_XXS 66 B blocks, ne00 % 1024 for Q2_K 84 B
     * blocks, 16 B-multiple row/expert strides and 16 B-aligned buffer
     * addresses -- when any guard fails the call degrades to the scalar
     * file. Read per call (no caching) so the parity harness can A/B
     * in-process; the cost is one getenv per layer.
     */
    static bool g_moe_mode_printed;
    /* Default = 4 (OT-3 bfe halves + unroll): bit-exact vs scalar, -16.3%
     * pair / -13.4% total on the real-geometry microbench, +10.6% gen on
     * the real model (8.78 vs 7.79-7.94 t/s, seed 42), VGPRs 96->80 and
     * 12 waves/SIMD (from 10). Modes 0-3 remain selectable for re-A/B on
     * the 780M (plan_ot.md OT-6). */
    const char *moe_env = getenv("DS4_VK_MOE_LOAD_MODE");
    int load_mode = moe_env ? atoi(moe_env) : 4;
    if (load_mode != 0 && load_mode != 1 && load_mode != 2 && load_mode != 3 &&
        load_mode != 4)
        load_mode = 4;
    bool use_ab = load_mode != 0 && load_mode != 4;
    if (use_ab) {
        const bool ab_pair_ok = expert_in_dim % 2048u == 0 &&
                                (gate_row_bytes % 16u) == 0 &&
                                (gate_expert_bytes % 16u) == 0 &&
                                (ds4_vk_addr_of(x->ptr) & 15u) == 0;
        const bool ab_sum6_ok = expert_mid_dim % 1024u == 0 &&
                                (down_row_bytes % 16u) == 0 &&
                                (down_expert_bytes % 16u) == 0 &&
                                (ds4_vk_addr_of(mid->ptr) & 15u) == 0;
        if (!ab_pair_ok || !ab_sum6_ok) {
            fprintf(stderr, "ds4: MoE A/B mode %d degraded to scalar "
                            "(align guards: pair=%d sum6=%d)\n",
                    load_mode, ab_pair_ok, ab_sum6_ok);
            use_ab = false;
        }
    }
    if (!g_moe_mode_printed) {
        fprintf(stderr, "ds4: MoE shaders %s (DS4_VK_MOE_LOAD_MODE=%d)\n",
                use_ab ? "AB (uvec4+vec4)"
                       : (load_mode == 4 ? "OT-3 (bfe halves+unroll)" : "scalar"),
                load_mode);
        g_moe_mode_printed = true;
    }

    /* stage 1: gate/up IQ2_XXS pair matvec + SwiGLU into mid */
    typedef struct {
        uint64_t gate_base, up_base, x, x_raw, dst_gate, dst_up, dst_mid,
                 weights, selected;
        uint32_t ne00, ne0, ne00_tok, nb01, nb02, ne02;
        float clamp;
        uint32_t n_expert;
        int tp_base;    /* TP-EP: first owned expert id (0 when world<2) */
        int tp_count;   /* TP-EP: owned expert count (0 = no split) */
    } pair_args_t; /* 112 B — MUST match the shaders' push-constant block
                    * (clamp@96, n_expert@100, tp_base@104, tp_count@108):
                    * a `pad` here shifted tp_base/tp_count by 4 B and the
                    * TP-EP ownership skip never saw tp_count>0 — the
                    * pair kernels read the peer's experts past the owned
                    * slice end and GPUVM-faulted at layer 4 (pair runs
                    * 2026-08-16, AUDIT-2026-08-16-fase6-layer4-stall). */
    pair_args_t pa = { .gate_base = ds4_vk_addr_of((const char *)model_map +
                                                   gate_offset),
                       .up_base = ds4_vk_addr_of((const char *)model_map +
                                                 up_offset),
                       .x = ds4_vk_addr_of(x->ptr),
                       .x_raw = ds4_vk_addr_of(x->ptr),
                       .dst_gate = ds4_vk_addr_of(gate->ptr),
                       .dst_up = ds4_vk_addr_of(up->ptr),
                       .dst_mid = ds4_vk_addr_of(mid->ptr),
                       .weights = ds4_vk_addr_of(weights->ptr),
                       .selected = ds4_vk_addr_of(selected->ptr),
                       .ne00 = expert_in_dim, .ne0 = expert_mid_dim,
                       .ne00_tok = expert_in_dim * 4,
                       .nb01 = (uint32_t)gate_row_bytes,
                       .nb02 = (uint32_t)gate_expert_bytes,
                       .ne02 = n_total_expert,
                       .clamp = clamp, .n_expert = n_expert,
                       .tp_base = (int)tp_first, .tp_count = (int)tp_owned };
    if (!pa.gate_base || !pa.up_base || !pa.x || !pa.dst_gate ||
        !pa.dst_up || !pa.dst_mid || !pa.weights || !pa.selected) return 0;

    /* OT-5.2 A/B: DS4_VK_MOE_LS=1 selects the LDS-staged variants
     * (token x staged in LDS, lane = value mapping; the prefill pair
     * re-read the token x 3072x = 50 GB/layer). Guards: ne00 <= 4096
     * (16 KB LDS), ne0 % 256 == 0, n_expert <= 8 (8 waves). The lane
     * mapping change is NOT bit-exact (MoE 2e-3 tolerance gate).
     * MEASURED LOSS on the 760M (2026-08-14): the 8-workgroup-per-token
     * grid + 16-32 KB LDS collapses occupancy (latency-bound at
     * ~7-8 GB/s vs 96 scalar); prefill 3.24 vs 11.19 t/s. Kept behind
     * the env for the 780M A/B; scalar stays the default. */
    static int g_moe_ls_printed;
    const char *moe_ls_env = getenv("DS4_VK_MOE_LS");
    const bool moe_ls = moe_ls_env != NULL &&
                        expert_in_dim <= 4096u && expert_in_dim % 32u == 0 &&
                        expert_mid_dim % 256u == 0 && n_expert <= 8u;
    const bool moe_ls_pair = moe_ls;
    if (moe_ls && !g_moe_ls_printed) {
        fprintf(stderr, "ds4: MoE LDS kernels (pair+sum6, n_tok=%llu)\n",
                (unsigned long long)n_tokens);
        g_moe_ls_printed = 1;
    }

    /* ---- P2 ROWLISTS v2 (AUDIT-2026-08-18 §5.1/§6.1): expert-major
     * gather for the MoE prefill. Active for multi-token batches
     * (decode n_tok=1 has nothing to dedup) when DS4_VK_MOE_ROWLISTS=1.
     * The gather emits the owned (token,slot) pairs grouped by expert
     * (counts/offsets/entries, TP-EP filter applied there) and the
     * rowlist pair consumes them -> expert rows read ~1x from DRAM (L2
     * reuse across the ~tokens/expert hits) instead of 1x per
     * (token,slot): gate/up traffic 9.1 -> ~1.1 GB/layer. No dead
     * workgroups (I6), no per-WG selected/weights load. BIT-EXACT vs the
     * ot3/scalar pair (same body, same output offsets). The LDS lane-
     * mapping variant is not bit-exact so rowlist overrides it. Sum6
     * stage unchanged (phase 1). ---- */
    bool use_rowlist = false;
    if (!moe_ls_pair && n_tokens >= 2u && n_bind_expert <= 256u) {
        const char *rl = getenv("DS4_VK_MOE_ROWLISTS");
        if (rl && rl[0] == '1') use_rowlist = true;
    }
    /* Campaign 2a: expert-major token tile (TILE_M=2, NR0=8) pair.
     * Reuses the rowlist gather for the grouped entries, then decodes each
     * weight once per tile. The dense sum6 stays in place, so the whole
     * MoE remains bit-exact. Default ON for the resident batch path;
     * DS4_VK_MOE_TILE=0 restores the dense pair and DS4_VK_MOE_ROWLISTS=1
     * keeps the legacy rowlist mode (its non-bit-exact sum6 partial). */
    bool use_tile = false;
    if (!moe_ls_pair && n_tokens >= 2u && n_bind_expert <= 256u) {
        const char *tl = getenv("DS4_VK_MOE_TILE");
        if (tl && tl[0] == '0') use_tile = false;
        else if (tl && tl[0] == '1') use_tile = true;
        else use_tile = !use_rowlist;
    }
    /* Campaign 5: Q8_K activations + integer dot experts with TILE_M=4.
     * Default single-node since 2026-09-21 (prefill: +13.4% @F1024,
     * +10.6% @F4096, +10.0% @F8192); DS4_VK_MOE_Q8K=0 restores the FP32
     * pair. The TP-EP path is not qualified for Q8_K yet, so a sharded
     * run (n_bind_expert < n_total_expert) keeps the FP32 pair unless
     * DS4_VK_MOE_Q8K=1 explicitly forces the qualification path.
     * Numeric contract = the CPU Q8_K path (ds4_quantize_row_q8_K +
     * ds4_vec_dot_iq2_xxs_q8_K/Q2_K_q8_K), not the FP32 pair. Forces the
     * gathered tile path; the rowlist legacy and the LDS variants are
     * ignored. */
    bool use_q8k = false;
    if (!moe_ls_pair && n_tokens >= 2u && n_bind_expert <= 256u) {
        const char *q8k = getenv("DS4_VK_MOE_Q8K");
        if (q8k && q8k[0] == '0') use_q8k = false;
        else if (q8k && q8k[0] == '1') use_q8k = true;
        else use_q8k = (n_bind_expert == n_total_expert);
    }
    if (use_q8k) {
        use_tile = true;
        use_rowlist = false;
    }
    { static int g_rl_printed;
      if ((use_rowlist || use_tile) && !g_rl_printed) {
          fprintf(stderr, "ds4: MoE ROWLISTS v2%s (n_tok=%llu n_expert=%u "
                          "owned=%u entries_max=%llu)\n",
                  use_tile ? "+TILE" : "",
                  (unsigned long long)n_tokens, n_expert, n_bind_expert,
                  (unsigned long long)n_tokens * n_expert);
          g_rl_printed = 1;
      } }
    if (use_rowlist || use_tile) {
        const uint64_t n_pairs = (uint64_t)n_tokens * n_expert;
        const uint64_t need_entries = n_pairs * 16u;
        if (!g_moe_rl_entries || g_moe_rl_entries_bytes < need_entries) {
            if (g_moe_rl_entries) ds4_vk_retire_tensor(g_moe_rl_entries);
            g_moe_rl_entries = ds4_gpu_tensor_alloc(need_entries);
            g_moe_rl_entries_bytes = need_entries;
            if (!g_moe_rl_entries) return 0;
        }
        /* counts/offsets/entry_of are sized by the CURRENT ownership and
         * pair count: later layers/chunks (or a different model shard) can
         * be larger, so grow them like entries instead of allocating once
         * (AUDIT-deepseek-v4-prefill-vulkan §9 capacity note). */
        const uint64_t need_aux = (uint64_t)(n_bind_expert + 1u) * 4u;
        if (!g_moe_rl_counts || g_moe_rl_counts_bytes < need_aux) {
            if (g_moe_rl_counts) ds4_vk_retire_tensor(g_moe_rl_counts);
            g_moe_rl_counts = ds4_gpu_tensor_alloc(need_aux);
            g_moe_rl_counts_bytes = need_aux;
            if (!g_moe_rl_counts) return 0;
        }
        if (!g_moe_rl_offsets || g_moe_rl_offsets_bytes < need_aux) {
            if (g_moe_rl_offsets) ds4_vk_retire_tensor(g_moe_rl_offsets);
            g_moe_rl_offsets = ds4_gpu_tensor_alloc(need_aux);
            g_moe_rl_offsets_bytes = need_aux;
            if (!g_moe_rl_offsets) return 0;
        }
        if (!g_moe_rl_entry_of || g_moe_rl_entry_of_bytes < n_pairs * 4u) {
            if (g_moe_rl_entry_of) ds4_vk_retire_tensor(g_moe_rl_entry_of);
            g_moe_rl_entry_of = ds4_gpu_tensor_alloc(n_pairs * 4u);
            g_moe_rl_entry_of_bytes = n_pairs * 4u;
            if (!g_moe_rl_entry_of) return 0;
        }
        /* sum6 v2a scratch: per-entry down partials; sized by the
         * n_pairs upper bound (grow on demand like entries). The tile
         * path keeps the dense sum6 (bit-exact), so it does not need
         * this ~n_pairs*out_dim scratch. */
        if (use_rowlist && !use_tile) {
            const uint64_t need_down = n_pairs * (uint64_t)out_dim * 4u;
            if (!g_moe_rl_down_slots || g_moe_rl_down_slots_bytes < need_down) {
                if (g_moe_rl_down_slots)
                    ds4_vk_retire_tensor(g_moe_rl_down_slots);
                g_moe_rl_down_slots = ds4_gpu_tensor_alloc(need_down);
                g_moe_rl_down_slots_bytes = need_down;
                if (!g_moe_rl_down_slots) return 0;
            }
        }
        /* zero counts (device-side vkCmdFillBuffer; the host-dirty
         * barrier of the next dispatch covers visibility; offsets are
         * fully overwritten by the scan). */
        if (!ds4_gpu_tensor_fill_f32(g_moe_rl_counts, 0.0f,
                                     n_bind_expert + 1u))
            return 0;

        typedef struct {
            uint64_t selected, weights, counts, offsets, entries, entry_of;
            uint32_t n_tokens, n_expert, n_owned;
            int32_t tp_base, tp_count;
            uint32_t mode;
        } gather_rl_args_t; /* 72 B */
        gather_rl_args_t ga = {
            .selected = ds4_vk_addr_of(selected->ptr),
            .weights = ds4_vk_addr_of(weights->ptr),
            .counts = ds4_vk_addr_of(g_moe_rl_counts->ptr),
            .offsets = ds4_vk_addr_of(g_moe_rl_offsets->ptr),
            .entries = ds4_vk_addr_of(g_moe_rl_entries->ptr),
            .entry_of = ds4_vk_addr_of(g_moe_rl_entry_of->ptr),
            .n_tokens = n_tokens, .n_expert = n_expert,
            .n_owned = n_bind_expert,
            .tp_base = (int32_t)tp_first, .tp_count = (int32_t)tp_owned,
            .mode = 0 };
        VkPipeline gp = ds4_vk_pipeline_get(vk_moe_gather_rowlist_spv,
                                            vk_moe_gather_rowlist_spv_len,
                                            NULL);
        if (!gp) return 0;
        /* count+scan, then scatter (full dispatch barriers order them) */
        if (!ds4_vk_dispatch(gp, &ga, sizeof(ga), 1, 1, 1)) return 0;
        ga.mode = 1;
        if (!ds4_vk_dispatch(gp, &ga, sizeof(ga), 1, 1, 1)) return 0;

        typedef struct {
            uint64_t gate_base, up_base, x, x_raw, dst_gate, dst_up,
                     dst_mid, entries, offsets;
            uint32_t ne00, ne0, ne00_tok, nb01, nb02;
            float clamp;
            uint32_t n_expert, n_owned;
        } pair_rl_args_t; /* 104 B */
        pair_rl_args_t prla = {
            .gate_base = pa.gate_base, .up_base = pa.up_base,
            .x = pa.x, .x_raw = pa.x_raw,
            .dst_gate = pa.dst_gate, .dst_up = pa.dst_up,
            .dst_mid = pa.dst_mid,
            .entries = ds4_vk_addr_of(g_moe_rl_entries->ptr),
            .offsets = ds4_vk_addr_of(g_moe_rl_offsets->ptr),
            .ne00 = pa.ne00, .ne0 = pa.ne0, .ne00_tok = pa.ne00_tok,
            .nb01 = pa.nb01, .nb02 = pa.nb02, .clamp = pa.clamp,
            .n_expert = n_expert, .n_owned = n_bind_expert };
        if (use_tile) {
            /* Build the tile descriptors from the gathered expert-major
             * offsets, then run the token-tiled pair (TILE_M=2, NR0=8).
             * The consumer masks partial tiles, so every entry is
             * covered. */
            const uint64_t need_tiles =
                (n_pairs / 2u + n_bind_expert + 1u) * 4u;
            if (!g_moe_tile_expert ||
                g_moe_tile_expert_bytes < need_tiles) {
                if (g_moe_tile_expert) ds4_vk_retire_tensor(g_moe_tile_expert);
                if (g_moe_tile_entry0) ds4_vk_retire_tensor(g_moe_tile_entry0);
                g_moe_tile_expert = ds4_gpu_tensor_alloc(need_tiles);
                g_moe_tile_entry0 = ds4_gpu_tensor_alloc(need_tiles);
                g_moe_tile_expert_bytes = need_tiles;
                if (!g_moe_tile_expert || !g_moe_tile_entry0) return 0;
            }
            if (!g_moe_tile_count) {
                g_moe_tile_count = ds4_gpu_tensor_alloc(4u);
                if (!g_moe_tile_count) return 0;
            }
            typedef struct {
                uint64_t offsets, tile_expert, tile_entry0, tile_count;
                uint32_t n_owned, tile_m;
            } tile_build_args_t; /* 32 B */
            tile_build_args_t tba = {
                .offsets = ds4_vk_addr_of(g_moe_rl_offsets->ptr),
                .tile_expert = ds4_vk_addr_of(g_moe_tile_expert->ptr),
                .tile_entry0 = ds4_vk_addr_of(g_moe_tile_entry0->ptr),
                .tile_count = ds4_vk_addr_of(g_moe_tile_count->ptr),
                .n_owned = n_bind_expert, .tile_m = use_q8k ? 4u : 2u };
            VkPipeline tbp = ds4_vk_pipeline_get(vk_moe_tile_build_spv,
                                                 vk_moe_tile_build_spv_len,
                                                 NULL);
            if (!tbp) return 0;
            if (!ds4_vk_dispatch(tbp, &tba, sizeof(tba), 1, 1, 1)) return 0;

            typedef struct {
                uint64_t gate_base, up_base, x, x_raw, dst_gate, dst_up,
                         dst_mid, entries, offsets, tile_expert,
                         tile_entry0, tile_count;
                uint32_t ne00, ne0, ne00_tok, nb01, nb02;
                float clamp;
                uint32_t n_expert, n_owned;
            } pair_tile_args_t; /* 128 B — MUST match the tile shader */
            pair_tile_args_t pta = {
                .gate_base = pa.gate_base, .up_base = pa.up_base,
                .x = pa.x, .x_raw = pa.x_raw,
                .dst_gate = pa.dst_gate, .dst_up = pa.dst_up,
                .dst_mid = pa.dst_mid,
                .entries = ds4_vk_addr_of(g_moe_rl_entries->ptr),
                .offsets = ds4_vk_addr_of(g_moe_rl_offsets->ptr),
                .tile_expert = ds4_vk_addr_of(g_moe_tile_expert->ptr),
                .tile_entry0 = ds4_vk_addr_of(g_moe_tile_entry0->ptr),
                .tile_count = ds4_vk_addr_of(g_moe_tile_count->ptr),
                .ne00 = pa.ne00, .ne0 = pa.ne0, .ne00_tok = pa.ne00_tok,
                .nb01 = pa.nb01, .nb02 = pa.nb02, .clamp = pa.clamp,
                .n_expert = n_expert, .n_owned = n_bind_expert };
            if (use_q8k) {
                /* Q8_K experts: quantize x (exact contract), run the
                 * TILE_M=4 IQ2_XXS pair with integer dot, quantize the
                 * produced mid per (token,slot), then the Q8_K Q2_K sum6
                 * down with the addend. The rowlist gather above already
                 * applied the TP-EP filter, so the pair only touches the
                 * owned experts; the sum6 re-applies tp_base/tp_count and
                 * skips the peer's slots. */
                const uint32_t nb_in = expert_in_dim / 256u;
                const uint32_t nb_mid = expert_mid_dim / 256u;
                const uint64_t need_xq =
                    (uint64_t)n_tokens * nb_in * 292u;
                const uint64_t need_midq =
                    (uint64_t)n_tokens * n_expert * nb_mid * 292u;
                if (!g_moe_q8k_xq || g_moe_q8k_xq_bytes < need_xq) {
                    if (g_moe_q8k_xq) ds4_vk_retire_tensor(g_moe_q8k_xq);
                    g_moe_q8k_xq = ds4_gpu_tensor_alloc(need_xq);
                    g_moe_q8k_xq_bytes = need_xq;
                    if (!g_moe_q8k_xq) return 0;
                }
                if (!g_moe_q8k_midq || g_moe_q8k_midq_bytes < need_midq) {
                    if (g_moe_q8k_midq) ds4_vk_retire_tensor(g_moe_q8k_midq);
                    g_moe_q8k_midq = ds4_gpu_tensor_alloc(need_midq);
                    g_moe_q8k_midq_bytes = need_midq;
                    if (!g_moe_q8k_midq) return 0;
                }
                typedef struct {
                    uint64_t x, dst;
                    uint32_t in_dim, n_tok;
                } q8k_quant_args_t; /* 24 B — vk_q8_k_quantize_exact */
                VkPipeline qp = ds4_vk_pipeline_get(
                        vk_q8_k_quantize_exact_spv,
                        vk_q8_k_quantize_exact_spv_len, NULL);
                if (!qp) return 0;
                q8k_quant_args_t qa = {
                    .x = ds4_vk_addr_of(x->ptr),
                    .dst = ds4_vk_addr_of(g_moe_q8k_xq->ptr),
                    .in_dim = expert_in_dim, .n_tok = n_tokens };
                if (!qa.x || !qa.dst) return 0;
                if (!ds4_vk_dispatch(qp, &qa, sizeof(qa), nb_in, n_tokens, 1))
                    return 0;

                pair_tile_args_t pta_q = pta;
                pta_q.x = qa.dst;
                pta_q.x_raw = qa.dst;
                /* Campo `ne00_tok` dos kernels t4/t8: 1 = grava gate/up de
                 * diagnóstico, 0 = só o mid (consumidor sum6). */
                pta_q.ne00_tok = g_moe_pair_store_gate_up ? 1u : 0u;
                /* TILE_M=8 (NR0=4): decodifica o IQ2 uma vez por 8 tokens
                 * (bit-exato vs T=4; M14 140,7 -> 124,4 ms).  Kill switch
                 * DS4_VK_MOE_PAIR_T8=0 volta o T=4.  O down tile continua
                 * com os descritores TILE_M=4. */
                const char *t8_env = getenv("DS4_VK_MOE_PAIR_T8");
                const bool pair_t8 =
                    !(t8_env && t8_env[0] == '0' && t8_env[1] == '\0');
                VkPipeline tpq = NULL;
                uint32_t pair_grid_x = 0, pair_grid_y = 0;
                if (pair_t8) {
                    const uint64_t need_tiles8 =
                        (n_pairs / 8u + n_bind_expert + 1u) * 4u;
                    if (!g_moe_tile8_expert ||
                        g_moe_tile8_bytes < need_tiles8) {
                        if (g_moe_tile8_expert)
                            ds4_vk_retire_tensor(g_moe_tile8_expert);
                        if (g_moe_tile8_entry0)
                            ds4_vk_retire_tensor(g_moe_tile8_entry0);
                        g_moe_tile8_expert = ds4_gpu_tensor_alloc(need_tiles8);
                        g_moe_tile8_entry0 = ds4_gpu_tensor_alloc(need_tiles8);
                        g_moe_tile8_bytes = need_tiles8;
                        if (!g_moe_tile8_expert || !g_moe_tile8_entry0)
                            return 0;
                    }
                    if (!g_moe_tile8_count) {
                        g_moe_tile8_count = ds4_gpu_tensor_alloc(4u);
                        if (!g_moe_tile8_count) return 0;
                    }
                    tile_build_args_t tb8 = {
                        .offsets = tba.offsets,
                        .tile_expert = ds4_vk_addr_of(g_moe_tile8_expert->ptr),
                        .tile_entry0 = ds4_vk_addr_of(g_moe_tile8_entry0->ptr),
                        .tile_count = ds4_vk_addr_of(g_moe_tile8_count->ptr),
                        .n_owned = n_bind_expert, .tile_m = 8u };
                    if (!ds4_vk_dispatch(tbp, &tb8, sizeof(tb8), 1, 1, 1))
                        return 0;
                    pta_q.tile_expert = tb8.tile_expert;
                    pta_q.tile_entry0 = tb8.tile_entry0;
                    pta_q.tile_count = tb8.tile_count;
                    tpq = ds4_vk_pipeline_get(
                            vk_moe_pair_swiglu_ot3_tile_q8k_t8_spv,
                            vk_moe_pair_swiglu_ot3_tile_q8k_t8_spv_len, NULL);
                    pair_grid_x = (expert_mid_dim + 7u) / 8u;
                    pair_grid_y = (uint32_t)(n_pairs / 8u + n_bind_expert);
                } else {
                    tpq = ds4_vk_pipeline_get(
                            vk_moe_pair_swiglu_ot3_tile_q8k_t4_spv,
                            vk_moe_pair_swiglu_ot3_tile_q8k_t4_spv_len, NULL);
                    pair_grid_x = (expert_mid_dim + 15u) / 16u;
                    pair_grid_y = (uint32_t)(n_pairs / 4u + n_bind_expert);
                }
                if (!tpq) return 0;
                g_moe_q8k_dispatch_count++;
                if (!ds4_vk_dispatch(tpq, &pta_q, sizeof(pta_q),
                                     pair_grid_x, pair_grid_y, 1))
                    return 0;

                qa.x = ds4_vk_addr_of(mid->ptr);
                qa.dst = ds4_vk_addr_of(g_moe_q8k_midq->ptr);
                qa.in_dim = expert_mid_dim;
                qa.n_tok = n_tokens * n_expert;
                if (!qa.x || !qa.dst) return 0;
                if (!ds4_vk_dispatch(qp, &qa, sizeof(qa), nb_mid,
                                     n_tokens * n_expert, 1))
                    return 0;
                typedef struct {
                    uint64_t down_base, mid, mid_raw, dst, selected;
                    uint32_t ne00, ne0, nb01, nb02, ne02, mid_row_bytes,
                             mid_token_bytes, n_tokens, n_expert;
                    int tp_base, tp_count;
                    uint64_t addend;
                } sum_q8k_args_t; /* 96 B — vk_moe_sum6_q8k */
                sum_q8k_args_t sq = {
                    .down_base = ds4_vk_addr_of((const char *)model_map +
                                                down_offset),
                    .mid = ds4_vk_addr_of(g_moe_q8k_midq->ptr),
                    .mid_raw = ds4_vk_addr_of(g_moe_q8k_midq->ptr),
                    .dst = ds4_vk_addr_of(out->ptr),
                    .selected = ds4_vk_addr_of(selected->ptr),
                    .ne00 = expert_mid_dim, .ne0 = out_dim,
                    .nb01 = (uint32_t)down_row_bytes,
                    .nb02 = (uint32_t)down_expert_bytes,
                    .ne02 = n_total_expert,
                    .mid_row_bytes = nb_mid * 292u,
                    .mid_token_bytes = n_expert * nb_mid * 292u,
                    .n_tokens = n_tokens, .n_expert = n_expert,
                    .tp_base = (int)tp_first, .tp_count = (int)tp_owned,
                    .addend = add_in ? ds4_vk_addr_of(add_in->ptr) : 0 };
                if (!sq.down_base || !sq.mid || !sq.dst || !sq.selected)
                    return 0;
                /* Rank 2 (AUDIT §8/§9): down agrupado por tile de expert.
                 * Os descritores do par já agrupam TILE_M=4 entradas do
                 * mesmo expert, então este kernel decodifica cada linha de
                 * peso Q2_K uma vez por tile e grava um parcial por
                 * entrada; o combine determinístico reusa o consumidor
                 * rowlist (soma em ordem de slot + addend).  Kill switch
                 * DS4_VK_MOE_Q8K_DOWN_TILE=0 volta o sum6 denso. */
                const char *dt_env = getenv("DS4_VK_MOE_Q8K_DOWN_TILE");
                const bool down_tile =
                    !(dt_env && dt_env[0] == '0' && dt_env[1] == '\0') &&
                    g_moe_rl_entries && g_moe_rl_offsets &&
                    g_moe_rl_entry_of && g_moe_tile_expert &&
                    g_moe_tile_entry0 && g_moe_tile_count;
                /* A13: the effective-config line is emitted here, after
                 * the pair T8/T4 and down tile/dense kill switches are
                 * resolved, so it names the kernels that actually run. */
                { static int g_q8k_printed;
                  if (!g_q8k_printed) {
                      fprintf(stderr, "ds4: MoE Q8_K experts (par TILE_M=%u, "
                                      "down %s, integer dot, exact "
                                      "quantizer; n_tok=%llu)\n",
                              pair_t8 ? 8u : 4u,
                              down_tile ? "TILE_M=4 agrupado" : "denso",
                              (unsigned long long)n_tokens);
                      g_q8k_printed = 1;
                  } }
                if (down_tile) {
                    const uint64_t need_slots =
                        (uint64_t)n_pairs * out_dim * 4u;
                    if (!g_moe_q8k_down_slots ||
                        g_moe_q8k_down_slots_bytes < need_slots) {
                        if (g_moe_q8k_down_slots)
                            ds4_vk_retire_tensor(g_moe_q8k_down_slots);
                        g_moe_q8k_down_slots = ds4_gpu_tensor_alloc(need_slots);
                        g_moe_q8k_down_slots_bytes = need_slots;
                        if (!g_moe_q8k_down_slots) return 0;
                    }
                    typedef struct {
                        uint64_t down_base, midq;
                        uint64_t dst_slots, entries, offsets, tile_expert,
                                 tile_entry0, tile_count;
                        uint32_t ne00, ne0, nb01, nb02;
                        uint32_t mid_row_bytes, mid_token_bytes, n_tokens,
                                 n_expert;
                    } down_tile_args_t; /* 96 B — MUST match the shader */
                    down_tile_args_t dta = {
                        .down_base = sq.down_base,
                        .midq = sq.mid,
                        .dst_slots = ds4_vk_addr_of(g_moe_q8k_down_slots->ptr),
                        .entries = ds4_vk_addr_of(g_moe_rl_entries->ptr),
                        .offsets = ds4_vk_addr_of(g_moe_rl_offsets->ptr),
                        .tile_expert = ds4_vk_addr_of(g_moe_tile_expert->ptr),
                        .tile_entry0 = ds4_vk_addr_of(g_moe_tile_entry0->ptr),
                        .tile_count = ds4_vk_addr_of(g_moe_tile_count->ptr),
                        .ne00 = expert_mid_dim, .ne0 = out_dim,
                        .nb01 = (uint32_t)down_row_bytes,
                        .nb02 = (uint32_t)down_expert_bytes,
                        .mid_row_bytes = nb_mid * 292u,
                        .mid_token_bytes = n_expert * nb_mid * 292u,
                        .n_tokens = n_tokens, .n_expert = n_expert };
                    if (!dta.dst_slots || !dta.entries || !dta.offsets ||
                        !dta.tile_expert || !dta.tile_entry0 ||
                        !dta.tile_count)
                        return 0;
                    VkPipeline dtp = ds4_vk_pipeline_get(
                            vk_moe_down_tile_q8k_spv,
                            vk_moe_down_tile_q8k_spv_len, NULL);
                    if (!dtp) return 0;
                    const uint32_t down_rg_tile = (out_dim + 15u) / 16u;
                    if (!ds4_vk_dispatch(dtp, &dta, sizeof(dta), down_rg_tile,
                                         (uint32_t)(n_pairs / 4u +
                                                    n_bind_expert),
                                         1))
                        return 0;
                    /* Combine determinístico: uma lane por row, soma os
                     * <=6 parciais em ordem de slot via entry_of. */
                    typedef struct {
                        uint64_t down_base, mid, mid_raw, down_slots, dst,
                                 entries, offsets, entry_of, addend;
                        uint32_t ne00, ne0, nb01, nb02, mid_row_bytes,
                                 mid_token_bytes, n_tokens, n_expert, n_owned,
                                 mode;
                    } sum_rl_tile_args_t; /* layout de vk_moe_sum6_rowlist */
                    sum_rl_tile_args_t srd = {
                        .down_base = sq.down_base,
                        .mid = sq.mid, .mid_raw = sq.mid,
                        .down_slots = ds4_vk_addr_of(g_moe_q8k_down_slots->ptr),
                        .dst = sq.dst,
                        .entries = ds4_vk_addr_of(g_moe_rl_entries->ptr),
                        .offsets = ds4_vk_addr_of(g_moe_rl_offsets->ptr),
                        .entry_of = ds4_vk_addr_of(g_moe_rl_entry_of->ptr),
                        .addend = sq.addend,
                        .ne00 = expert_mid_dim, .ne0 = out_dim,
                        .nb01 = (uint32_t)down_row_bytes,
                        .nb02 = (uint32_t)down_expert_bytes,
                        .mid_row_bytes = nb_mid * 292u,
                        .mid_token_bytes = n_expert * nb_mid * 292u,
                        .n_tokens = n_tokens, .n_expert = n_expert,
                        .n_owned = n_bind_expert, .mode = 1 };
                    VkPipeline srp2 = ds4_vk_pipeline_get(
                            vk_moe_sum6_rowlist_spv,
                            vk_moe_sum6_rowlist_spv_len, NULL);
                    if (!srp2) return 0;
                    if (!ds4_vk_dispatch(srp2, &srd, sizeof(srd),
                                         (out_dim + 63u) / 64u, n_tokens, 1))
                        return 0;
                    return 1;
                }
                VkPipeline spq = ds4_vk_pipeline_get(vk_moe_sum6_q8k_spv,
                                                     vk_moe_sum6_q8k_spv_len,
                                                     NULL);
                if (!spq) return 0;
                /* Q8_K down denso (fallback): NR0=8 x NSG=2 = 16 rows/WG. */
                const uint32_t down_rg_q8k = (out_dim + 15u) / 16u;
                if (!ds4_vk_dispatch(spq, &sq, sizeof(sq), down_rg_q8k,
                                     n_tokens, 1))
                    return 0;
                return 1;
            }
            VkPipeline tp = ds4_vk_pipeline_get(
                                vk_moe_pair_swiglu_ot3_tile_spv,
                                vk_moe_pair_swiglu_ot3_tile_spv_len, NULL);
            if (!tp) return 0;
            if (!ds4_vk_dispatch(tp, &pta, sizeof(pta),
                                 (expert_mid_dim + 15u) / 16u,
                                 (uint32_t)(n_pairs / 2u + n_bind_expert),
                                 1))
                return 0;
        } else {
        VkPipeline rp = ds4_vk_pipeline_get(
                            vk_moe_pair_swiglu_ot3_rowlist_spv,
                            vk_moe_pair_swiglu_ot3_rowlist_spv_len, NULL);
        if (!rp) return 0;
        if (!ds4_vk_dispatch(rp, &prla, sizeof(prla),
                             (expert_mid_dim + 31u) / 32u, /* NR0=16,
                             32 rows/WG (x re-read 256->64/token) */
                             (uint32_t)(n_tokens * n_expert), 1))
            return 0;
        }
    } else {
    VkPipeline pp = moe_ls_pair ? ds4_vk_pipeline_get(
                                     vk_moe_pair_swiglu_ls_spv,
                                     vk_moe_pair_swiglu_ls_spv_len,
                                     NULL)
                           : ds4_vk_pipeline_get(
                                 use_ab ? vk_moe_pair_swiglu_ab_spv
                                        : (load_mode == 4
                                               ? vk_moe_pair_swiglu_ot3_spv
                                               : vk_moe_pair_swiglu_spv),
                                 use_ab ? vk_moe_pair_swiglu_ab_spv_len
                                        : (load_mode == 4
                                               ? vk_moe_pair_swiglu_ot3_spv_len
                                               : vk_moe_pair_swiglu_spv_len),
                                 NULL);
    if (!pp) return 0;
    if (moe_ls_pair) {
        if (!ds4_vk_dispatch(pp, &pa, sizeof(pa),
                             expert_mid_dim / 256u, n_tokens, 1))
            return 0;
    } else if (!ds4_vk_dispatch(pp, &pa, sizeof(pa), row_groups, n_tokens,
                                n_expert)) {
        return 0;
    }
    }

    /* stage 2: Q2_K down sum6 -> out */
    const uint32_t down_row_groups = (out_dim + nr0 * nsg - 1u) /
                                     (nr0 * nsg);
    if (use_rowlist && !use_tile && g_moe_rl_down_slots &&
        g_moe_rl_entry_of && g_moe_rl_entries && g_moe_rl_offsets) {
        /* ROWLISTS v2a (AUDIT-2026-08-18 §6.3, fase 2): per-entry Q2_K
         * partials + deterministic per-token combine. The down rows are
         * read expert-major (~1x DRAM, L2 reuse across the entries of an
         * expert) instead of 1x per (token,slot): 5.8 -> ~0.6 GB/layer.
         * Phase-2 gate tolerance 2e-3 (lane-reduce/slot-add order),
         * not bit-exact. mode 0 = partial (grid.y upper-bound n_pairs,
         * early-out via offsets[n_owned]); mode 1 = combine (grid.y
         * n_tokens, one lane per output row, slot-order sum via
         * entry_of, addend applied). */
        const uint64_t np = (uint64_t)n_tokens * n_expert;
        typedef struct {
            uint64_t down_base, mid, mid_raw, down_slots, dst, entries,
                     offsets, entry_of, addend;
            uint32_t ne00, ne0, nb01, nb02, mid_row_bytes,
                     mid_token_bytes, n_tokens, n_expert, n_owned, mode;
        } sum_rl_args_t; /* 108 B — MUST match vk_moe_sum6_rowlist.comp */
        sum_rl_args_t sra = {
            .down_base = ds4_vk_addr_of((const char *)model_map +
                                        down_offset),
            .mid = ds4_vk_addr_of(mid->ptr),
            .mid_raw = ds4_vk_addr_of(mid->ptr),
            .down_slots = ds4_vk_addr_of(g_moe_rl_down_slots->ptr),
            .dst = ds4_vk_addr_of(out->ptr),
            .entries = ds4_vk_addr_of(g_moe_rl_entries->ptr),
            .offsets = ds4_vk_addr_of(g_moe_rl_offsets->ptr),
            .entry_of = ds4_vk_addr_of(g_moe_rl_entry_of->ptr),
            .addend = add_in ? ds4_vk_addr_of(add_in->ptr) : 0,
            .ne00 = expert_mid_dim, .ne0 = out_dim,
            .nb01 = (uint32_t)down_row_bytes,
            .nb02 = (uint32_t)down_expert_bytes,
            .mid_row_bytes = expert_mid_dim * 4,
            .mid_token_bytes =
                (uint64_t)n_expert * expert_mid_dim * 4,
            .n_tokens = n_tokens, .n_expert = n_expert,
            .n_owned = n_bind_expert, .mode = 0 };
        if (!sra.down_base || !sra.mid || !sra.dst || !sra.entries ||
            !sra.offsets || !sra.entry_of)
            return 0;
        VkPipeline srp = ds4_vk_pipeline_get(vk_moe_sum6_rowlist_spv,
                                             vk_moe_sum6_rowlist_spv_len,
                                             NULL);
        if (!srp) return 0;
        if (!ds4_vk_dispatch(srp, &sra, sizeof(sra),
                             (out_dim + 31u) / 32u, /* NR0=16, 32
                             rows/WG (mid re-read 512->128/entry) */
                             (uint32_t)np, 1))
            return 0;
        sra.mode = 1;
        if (!ds4_vk_dispatch(srp, &sra, sizeof(sra),
                             (out_dim + 63u) / 64u, n_tokens, 1))
            return 0;
        return 1;
    }
    typedef struct {
        uint64_t down_base, mid, mid_raw, dst, selected;
        uint32_t ne00, ne0, nb01, nb02, ne02, mid_row_bytes,
                 mid_token_bytes, n_tokens, n_expert;
        int tp_base;    /* TP-EP: first owned expert id (0 when world<2) */
        int tp_count;   /* TP-EP: owned expert count (0 = no split) */
        uint64_t addend; /* shared-expert contribution added to the sum6
                          * output (Metal tp_addend; 0 = none) */
    } sum_args_t; /* 92 B — MUST match the shaders' push-constant block */
    sum_args_t sa = { .down_base = ds4_vk_addr_of((const char *)model_map +
                                                  down_offset),
                      .mid = ds4_vk_addr_of(mid->ptr),
                      .mid_raw = ds4_vk_addr_of(mid->ptr),
                      .dst = ds4_vk_addr_of(out->ptr),
                      .selected = ds4_vk_addr_of(selected->ptr),
                      .ne00 = expert_mid_dim, .ne0 = out_dim,
                      .nb01 = (uint32_t)down_row_bytes,
                      .nb02 = (uint32_t)down_expert_bytes,
                      .ne02 = n_total_expert,
                      .mid_row_bytes = expert_mid_dim * 4,
                      .mid_token_bytes = (uint64_t)n_expert * expert_mid_dim * 4,
                      .n_tokens = n_tokens, .n_expert = n_expert,
                      .tp_base = (int)tp_first, .tp_count = (int)tp_owned,
                      .addend = add_in ? ds4_vk_addr_of(add_in->ptr) : 0 };
    if (!sa.down_base || !sa.mid || !sa.dst || !sa.selected) return 0;
    VkPipeline sp = moe_ls ? ds4_vk_pipeline_get(
                                 vk_moe_sum6_ls_spv,
                                 vk_moe_sum6_ls_spv_len,
                                 NULL)
                           : ds4_vk_pipeline_get(
                                 use_ab ? vk_moe_sum6_ab_spv
                                        : vk_moe_sum6_spv,
                                 use_ab ? vk_moe_sum6_ab_spv_len
                                        : vk_moe_sum6_spv_len,
                                 NULL);
    if (!sp) return 0;
    if (moe_ls) {
        /* sum6 LS guards: ne00 == 2048 (4 slots x 2048 = 32 KB LDS),
         * out_dim % 256 == 0, n_expert <= 6 (slots 4-5 read the mid
         * directly). On guard failure DEGRADE to the scalar kernel
         * (never fail). */
        if (expert_mid_dim == 2048u && out_dim % 256u == 0u &&
            n_expert <= 6u)
            return ds4_vk_dispatch(sp, &sa, sizeof(sa), out_dim / 256u,
                                   n_tokens, 1);
        sp = ds4_vk_pipeline_get(use_ab ? vk_moe_sum6_ab_spv
                                        : vk_moe_sum6_spv,
                                 use_ab ? vk_moe_sum6_ab_spv_len
                                        : vk_moe_sum6_spv_len,
                                 NULL);
        if (!sp) return 0;
    }
    return ds4_vk_dispatch(sp, &sa, sizeof(sa), down_row_groups,
                           n_tokens, 1);
}

int ds4_gpu_routed_moe_one_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *experts,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                down_offset,
        uint32_t                gate_type,
        uint32_t                down_type,
        uint64_t                gate_expert_bytes,
        uint64_t                gate_row_bytes,
        uint64_t                down_expert_bytes,
        uint64_t                down_row_bytes,
        uint32_t                expert_in_dim,
        uint32_t                expert_mid_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t                n_total_expert,
        uint32_t                n_expert,
        float                   clamp,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *add_in,
        uint32_t                layer_index,
        bool                    force_resident) {
    (void)layer_index; (void)force_resident;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return ds4_vk_routed_moe_impl(out, gate, up, mid, experts, model_map,
                                  model_size, gate_offset, up_offset,
                                  down_offset, gate_type, down_type,
                                  gate_expert_bytes, gate_row_bytes,
                                  down_expert_bytes, down_row_bytes,
                                  expert_in_dim, expert_mid_dim, out_dim,
                                  selected, weights, n_total_expert, n_expert,
                                  clamp, x, add_in, 1);
}

int ds4_gpu_routed_moe_batch_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *experts,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                down_offset,
        uint32_t                gate_type,
        uint32_t                down_type,
        uint64_t                gate_expert_bytes,
        uint64_t                gate_row_bytes,
        uint64_t                down_expert_bytes,
        uint64_t                down_row_bytes,
        uint32_t                expert_in_dim,
        uint32_t                expert_mid_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t                n_total_expert,
        uint32_t                n_expert,
        float                   clamp,
        const ds4_gpu_tensor *x,
        uint32_t                layer_index,
        uint32_t                n_tokens,
        bool                   *mid_is_f16,
        bool                    force_resident) {
    (void)layer_index; (void)force_resident;
    if (mid_is_f16) *mid_is_f16 = false;  /* Vulkan mid is always f32 */
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n_tokens == 0) return 0;
    return ds4_vk_routed_moe_impl(out, gate, up, mid, experts, model_map,
                                  model_size, gate_offset, up_offset,
                                  down_offset, gate_type, down_type,
                                  gate_expert_bytes, gate_row_bytes,
                                  down_expert_bytes, down_row_bytes,
                                  expert_in_dim, expert_mid_dim, out_dim,
                                  selected, weights, n_total_expert, n_expert,
                                  clamp, x, NULL, n_tokens);
}

/* ------------------------------------------------------------------ */
/* decode utilities (topk mask, HC repeat, steering)                   */
/* ------------------------------------------------------------------ */

int ds4_gpu_dsv4_topk_mask_tensor(
        ds4_gpu_tensor       *mask,
        const ds4_gpu_tensor *topk,
        uint32_t                n_comp,
        uint32_t                n_tokens,
        uint32_t                top_k) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!mask || !topk || n_comp == 0 || n_tokens == 0 || top_k == 0) return 0;
    if (ds4_gpu_tensor_bytes(topk) < (uint64_t)top_k * n_tokens * 4 ||
        ds4_gpu_tensor_bytes(mask) < (uint64_t)n_comp * n_tokens * 4)
        return 0;

    typedef struct {
        uint64_t topk, mask;
        uint32_t n_comp, n_tokens, top_k, phase;
    } args_t; /* 32 B */
    args_t args = { .topk = ds4_vk_addr_of(topk->ptr),
                    .mask = ds4_vk_addr_of(mask->ptr),
                    .n_comp = n_comp, .n_tokens = n_tokens,
                    .top_k = top_k, .phase = 0 };
    if (!args.topk || !args.mask) return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_topk_mask_spv,
                                       vk_topk_mask_spv_len, NULL);
    if (!p) return 0;
    const uint64_t n = (uint64_t)n_comp * n_tokens;
    if (!ds4_vk_dispatch(p, &args, sizeof(args),
                         (uint32_t)((n + 255u) / 256u), 1, 1))
        return 0;
    args.phase = 1;
    const uint64_t nk = (uint64_t)top_k * n_tokens;
    return ds4_vk_dispatch(p, &args, sizeof(args),
                           (uint32_t)((nk + 255u) / 256u), 1, 1);
}

int ds4_gpu_repeat_hc_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *row,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !row || n_embd == 0 || n_hc == 0) return 0;
    if (ds4_gpu_tensor_bytes(row) < (uint64_t)n_embd * 4 ||
        ds4_gpu_tensor_bytes(out) < (uint64_t)n_embd * n_hc * 4)
        return 0;
    typedef struct {
        uint64_t rows, out;
        uint32_t n_embd, n_hc, n_tokens, pad;
    } args_t; /* 32 B */
    args_t args = { .rows = ds4_vk_addr_of(row->ptr),
                    .out = ds4_vk_addr_of(out->ptr),
                    .n_embd = n_embd, .n_hc = n_hc, .n_tokens = 1 };
    if (!args.rows || !args.out) return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_repeat_hc_spv,
                                       vk_repeat_hc_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args),
                           (n_embd + 255u) / 256u, 1, 1);
}

int ds4_gpu_repeat_hc_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *rows,
        uint32_t                n_tokens,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !rows || n_tokens == 0 || n_embd == 0 || n_hc == 0) return 0;
    if (ds4_gpu_tensor_bytes(rows) < (uint64_t)n_embd * n_tokens * 4 ||
        ds4_gpu_tensor_bytes(out) <
            (uint64_t)n_embd * n_hc * n_tokens * 4)
        return 0;
    typedef struct {
        uint64_t rows, out;
        uint32_t n_embd, n_hc, n_tokens, pad;
    } args_t; /* 32 B */
    args_t args = { .rows = ds4_vk_addr_of(rows->ptr),
                    .out = ds4_vk_addr_of(out->ptr),
                    .n_embd = n_embd, .n_hc = n_hc, .n_tokens = n_tokens };
    if (!args.rows || !args.out) return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_repeat_hc_spv,
                                       vk_repeat_hc_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args),
                           (uint32_t)(((uint64_t)n_embd * n_tokens + 255u) /
                                      256u),
                           1, 1);
}

int ds4_gpu_directional_steering_project_tensor(
        ds4_gpu_tensor       *x,
        const ds4_gpu_tensor *directions,
        uint32_t                layer,
        uint32_t                width,
        uint32_t                rows,
        float                   scale) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!x || !directions || width == 0 || rows == 0 || scale == 0.0f)
        return 0;
    if (ds4_gpu_tensor_bytes(x) < (uint64_t)width * rows * 4 ||
        ds4_gpu_tensor_bytes(directions) < (uint64_t)(layer + 1) * width * 4)
        return 0;

    typedef struct {
        uint64_t x, dir;
        uint32_t width, rows, layer;
        float scale;
    } args_t; /* 32 B */
    args_t args = { .x = ds4_vk_addr_of(x->ptr),
                    .dir = ds4_vk_addr_of(directions->ptr),
                    .width = width, .rows = rows, .layer = layer,
                    .scale = scale };
    if (!args.x || !args.dir) return 0;
    /* largest power of two <= min(256, width) */
    uint32_t nth = 256;
    while (nth > width && nth > 1u) nth >>= 1u;
    VkSpecializationMapEntry me = { .constantID = 0, .offset = 0,
                                    .size = sizeof(nth) };
    VkSpecializationInfo spec = { .mapEntryCount = 1, .pMapEntries = &me,
                                  .dataSize = sizeof(nth), .pData = &nth };
    VkPipeline p = ds4_vk_pipeline_get(vk_directional_steering_spv,
                                       vk_directional_steering_spv_len, &spec);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args), rows, 1, 1);
}

/* ------------------------------------------------------------------ */
/* shared expert (Q8_0 gate/up SwiGLU + down + HC expand)              */
/* ------------------------------------------------------------------ */

static int ds4_vk_shared_gate_up_swiglu_impl(
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        float                   clamp,
        uint64_t                n_tok,
        int                     store_gate_up) {
    if (!mid || !x || !model_map || in_dim == 0 || out_dim == 0 ||
        n_tok == 0 || (in_dim & 31u) != 0 ||
        (store_gate_up && (!gate || !up))) return 0;
    const uint64_t row_bytes = (in_dim / 32u) * 34u;
    const uint64_t weight_bytes = row_bytes * out_dim;
    if (gate_offset > model_size || weight_bytes > model_size - gate_offset ||
        up_offset > model_size || weight_bytes > model_size - up_offset ||
        ds4_gpu_tensor_bytes(x) < in_dim * n_tok * 4 ||
        ds4_gpu_tensor_bytes(mid) < out_dim * n_tok * 4 ||
        (store_gate_up &&
         (ds4_gpu_tensor_bytes(gate) < out_dim * n_tok * 4 ||
          ds4_gpu_tensor_bytes(up) < out_dim * n_tok * 4)))
        return 0;
    if (in_dim > UINT32_MAX || out_dim > UINT32_MAX || n_tok > UINT32_MAX)
        return 0;

    typedef struct {
        uint64_t wg, wu, x, dst_gate, dst_up, dst_mid;
        uint32_t ne00, ne01, n_tok;
        float clamp;
        uint32_t store_gate_up, pad;
    } args_t; /* 72 B */
    args_t args = { .wg = ds4_vk_addr_of((const char *)model_map + gate_offset),
                    .wu = ds4_vk_addr_of((const char *)model_map + up_offset),
                    .x = ds4_vk_addr_of(x->ptr),
                    .dst_gate = store_gate_up ? ds4_vk_addr_of(gate->ptr) : 0,
                    .dst_up = store_gate_up ? ds4_vk_addr_of(up->ptr) : 0,
                    .dst_mid = ds4_vk_addr_of(mid->ptr),
                    .ne00 = (uint32_t)in_dim, .ne01 = (uint32_t)out_dim,
                    .n_tok = (uint32_t)n_tok, .clamp = clamp,
                    .store_gate_up = store_gate_up ? 1u : 0u };
    if (!args.wg || !args.wu || !args.x || !args.dst_mid) return 0;
    if (store_gate_up && (!args.dst_gate || !args.dst_up)) return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_shared_gate_up_swiglu_spv,
                                       vk_shared_gate_up_swiglu_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args),
                           (uint32_t)out_dim, (uint32_t)n_tok, 1);
}

int ds4_gpu_shared_gate_up_swiglu_q8_0_tensor(
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        float                   clamp) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return ds4_vk_shared_gate_up_swiglu_impl(gate, up, mid, model_map,
                                             model_size, gate_offset,
                                             up_offset, in_dim, out_dim, x,
                                             clamp, 1, 1);
}

int ds4_gpu_shared_gate_up_swiglu_q8_0_rows_tensor(
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok,
        float                   clamp) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return ds4_vk_shared_gate_up_swiglu_impl(gate, up, mid, model_map,
                                             model_size, gate_offset,
                                             up_offset, in_dim, out_dim, x,
                                             clamp, n_tok, 1);
}

int ds4_gpu_shared_gate_up_swiglu_q8_0_rows_scalar_tensor(
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok,
        float                   clamp) {
    /* v1: same kernel (the scalar variant is a Phase-5 tuning choice). */
    return ds4_gpu_shared_gate_up_swiglu_q8_0_rows_tensor(
        gate, up, mid, model_map, model_size, gate_offset, up_offset,
        in_dim, out_dim, x, n_tok, clamp);
}

typedef struct {
    uint64_t wg, wu, x, dst_gate, dst_up, dst_mid;
    uint32_t in_dim, out_dim, n_tok;
    float clamp;
    uint32_t store_gate_up, pad;
} ds4_vk_shared_gate_up_qk_args; /* 72 B */

static bool ds4_vk_shared_q5_split_weights_enabled(void) {
    const char *v = getenv("DS4_QWEN_SHARED_Q5_SPLIT_WEIGHTS");
    /* Promoted after the real-shape A/B, final ACO, full-model, and parity
     * gates.  An explicit false value keeps the original fused shader as a
     * fallback/debug path. */
    if (v && (!strcmp(v, "0") || !strcasecmp(v, "false") ||
              !strcasecmp(v, "off")))
        return false;
    return true;
}

/* The fused shared gate/up shader also has compatibility outputs for the
 * separate gate and up tensors.  The batch executor consumes only the fused
 * SwiGLU result (`mid`); keeping those two stores is useful for an explicit
 * diagnostic/reference run but otherwise creates write traffic with no
 * consumer.  The store-elided switch remains diagnostic only: the measured
 * whole-model effect was below the promotion threshold. */
static bool ds4_vk_shared_gate_up_store_enabled(void) {
    const char *v = getenv("DS4_QWEN_SHARED_GATE_UP_STORE");
    if (v && (!strcmp(v, "0") || !strcasecmp(v, "false") ||
              !strcasecmp(v, "off")))
        return false;
    return true;
}

/* Item E measurement gate: shared-expert Q6_K gate/up packed-weight-word
 * fused geometry.  Off while the campaign is in measurement; after
 * promotion =0 is the rollback. */
static bool ds4_vk_shared_q6w_enabled(void) {
    const char *v = getenv("DS4_QWEN_SHARED_Q6W_GATE_UP");
    if (!v || !v[0]) return false;
    return strcmp(v, "0") != 0 && strcasecmp(v, "false") != 0 &&
           strcasecmp(v, "off") != 0;
}

static int ds4_vk_shared_gate_up_qk_swiglu_impl(
        ds4_gpu_tensor *gate, ds4_gpu_tensor *up, ds4_gpu_tensor *mid,
        const void *model_map, uint64_t model_size,
        uint64_t gate_offset, uint64_t up_offset,
        uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x,
        uint64_t n_tok, float clamp, bool q5) {
    if (!gate || !up || !mid || !x || !model_map || in_dim == 0 ||
        out_dim == 0 || n_tok == 0 || (in_dim & 255u) != 0 ||
        in_dim > UINT32_MAX || out_dim > UINT32_MAX || n_tok > UINT32_MAX)
        return 0;

    const uint64_t block_bytes = q5 ? 176u : 210u;
    const uint64_t blocks_per_row = in_dim / 256u;
    if (blocks_per_row > UINT64_MAX / block_bytes) return 0;
    const uint64_t row_bytes = blocks_per_row * block_bytes;
    if (out_dim > UINT64_MAX / row_bytes) return 0;
    const uint64_t weight_bytes = out_dim * row_bytes;
    if (gate_offset > model_size || weight_bytes > model_size - gate_offset ||
        up_offset > model_size || weight_bytes > model_size - up_offset ||
        n_tok > UINT64_MAX / in_dim ||
        n_tok * in_dim > UINT64_MAX / sizeof(float) ||
        n_tok * in_dim * sizeof(float) > ds4_gpu_tensor_bytes(x) ||
        n_tok > UINT64_MAX / out_dim ||
        n_tok * out_dim > UINT64_MAX / sizeof(float) ||
        n_tok * out_dim * sizeof(float) > ds4_gpu_tensor_bytes(gate) ||
        n_tok * out_dim * sizeof(float) > ds4_gpu_tensor_bytes(up) ||
        n_tok * out_dim * sizeof(float) > ds4_gpu_tensor_bytes(mid))
        return 0;

    ds4_vk_shared_gate_up_qk_args args = {
        .wg = ds4_vk_addr_of((const char *)model_map + gate_offset),
        .wu = ds4_vk_addr_of((const char *)model_map + up_offset),
        .x = ds4_vk_addr_of(x->ptr),
        .dst_gate = ds4_vk_addr_of(gate->ptr),
        .dst_up = ds4_vk_addr_of(up->ptr),
        .dst_mid = ds4_vk_addr_of(mid->ptr),
        .in_dim = (uint32_t)in_dim,
        .out_dim = (uint32_t)out_dim,
        .n_tok = (uint32_t)n_tok,
        .clamp = clamp,
        .store_gate_up = ds4_vk_shared_gate_up_store_enabled() ? 1u : 0u,
        .pad = 0u,
    };
    if (!args.wg || !args.wu || !args.x || !args.dst_gate ||
        !args.dst_up || !args.dst_mid)
        return 0;

    const bool q6w = !q5 && ds4_vk_shared_q6w_enabled();
    if (q6w) {
        static bool reported_shared_q6w;
        if (!reported_shared_q6w) {
            fprintf(stderr,
                    "ds4: Qwen shared Q6_K gate/up packed-word fused path "
                    "active (set DS4_QWEN_SHARED_Q6W_GATE_UP=0 to roll "
                    "back)\n");
            reported_shared_q6w = true;
        }
    }
    VkPipeline pipeline = q5 && ds4_vk_shared_q5_split_weights_enabled() ?
        ds4_vk_pipeline_get(vk_shared_gate_up_q5_k_swiglu_split_weights_spv,
                             vk_shared_gate_up_q5_k_swiglu_split_weights_spv_len, NULL) :
        q5 ? ds4_vk_pipeline_get(vk_shared_gate_up_q5_k_swiglu_spv,
                                  vk_shared_gate_up_q5_k_swiglu_spv_len, NULL) :
        (q6w
             ? ds4_vk_pipeline_get(vk_shared_gate_up_q6_k_swiglu_q6w_lds_spv,
                                    vk_shared_gate_up_q6_k_swiglu_q6w_lds_spv_len, NULL)
             : ds4_vk_pipeline_get(vk_shared_gate_up_q6_k_swiglu_spv,
                                    vk_shared_gate_up_q6_k_swiglu_spv_len, NULL));
    if (!pipeline) return 0;
    const uint32_t groups_x = q6w
        ? ((uint32_t)out_dim + 3u) / 4u : (uint32_t)out_dim;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           groups_x, (uint32_t)n_tok, 1);
}

int ds4_gpu_shared_gate_up_q5_k_swiglu_rows_tensor(
        ds4_gpu_tensor *gate, ds4_gpu_tensor *up, ds4_gpu_tensor *mid,
        const void *model_map, uint64_t model_size,
        uint64_t gate_offset, uint64_t up_offset,
        uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x,
        uint64_t n_tok, float clamp) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return ds4_vk_shared_gate_up_qk_swiglu_impl(
        gate, up, mid, model_map, model_size, gate_offset, up_offset,
        in_dim, out_dim, x, n_tok, clamp, true);
}

int ds4_gpu_shared_gate_up_q5_k_swiglu_batch_reuse_rows_tensor(
        ds4_gpu_tensor *gate, ds4_gpu_tensor *up, ds4_gpu_tensor *mid,
        const void *model_map, uint64_t model_size,
        uint64_t gate_offset, uint64_t up_offset,
        uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x,
        uint64_t n_tok, float clamp) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!gate || !up || !mid || !x || !model_map || n_tok < 4u ||
        (n_tok & 3u) != 0u || in_dim == 0u || out_dim == 0u ||
        (in_dim & 255u) != 0u || in_dim > UINT32_MAX ||
        out_dim > UINT32_MAX || n_tok > UINT32_MAX)
        return 0;
    const uint64_t blocks_per_row = in_dim / 256u;
    if (blocks_per_row > UINT64_MAX / 176u ||
        out_dim > UINT64_MAX / (blocks_per_row * 176u)) return 0;
    const uint64_t row_bytes = blocks_per_row * 176u;
    const uint64_t weight_bytes = out_dim * row_bytes;
    if (gate_offset > model_size || weight_bytes > model_size - gate_offset ||
        up_offset > model_size || weight_bytes > model_size - up_offset ||
        n_tok > UINT64_MAX / in_dim ||
        n_tok * in_dim > UINT64_MAX / sizeof(float) ||
        n_tok * in_dim * sizeof(float) > ds4_gpu_tensor_bytes(x) ||
        n_tok > UINT64_MAX / out_dim ||
        n_tok * out_dim > UINT64_MAX / sizeof(float) ||
        n_tok * out_dim * sizeof(float) > ds4_gpu_tensor_bytes(gate) ||
        n_tok * out_dim * sizeof(float) > ds4_gpu_tensor_bytes(up) ||
        n_tok * out_dim * sizeof(float) > ds4_gpu_tensor_bytes(mid))
        return 0;
    ds4_vk_shared_gate_up_qk_args args = {
        .wg = ds4_vk_addr_of((const char *)model_map + gate_offset),
        .wu = ds4_vk_addr_of((const char *)model_map + up_offset),
        .x = ds4_vk_addr_of(x->ptr),
        .dst_gate = ds4_vk_addr_of(gate->ptr),
        .dst_up = ds4_vk_addr_of(up->ptr),
        .dst_mid = ds4_vk_addr_of(mid->ptr),
        .in_dim = (uint32_t)in_dim,
        .out_dim = (uint32_t)out_dim,
        .n_tok = (uint32_t)n_tok,
        .clamp = clamp,
        .store_gate_up = ds4_vk_shared_gate_up_store_enabled() ? 1u : 0u,
        .pad = 0u,
    };
    if (!args.wg || !args.wu || !args.x || !args.dst_gate ||
        !args.dst_up || !args.dst_mid)
        return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_shared_gate_up_q5_k_swiglu_batch_spv,
        vk_shared_gate_up_q5_k_swiglu_batch_spv_len, NULL);
    if (!pipeline) return 0;
    static bool reported;
    if (!reported) {
        fprintf(stderr,
                "ds4: Qwen shared Q5 batch decode-reuse path active "
                "M_TILE=4 (production prefill default; set "
                "DS4_QWEN_SHARED_Q5_BATCH_REUSE=0 for grouped rollback)\n");
        reported = true;
    }
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (uint32_t)out_dim, (uint32_t)(n_tok / 4u), 1u);
}

int ds4_gpu_shared_gate_up_q6_k_swiglu_rows_tensor(
        ds4_gpu_tensor *gate, ds4_gpu_tensor *up, ds4_gpu_tensor *mid,
        const void *model_map, uint64_t model_size,
        uint64_t gate_offset, uint64_t up_offset,
        uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x,
        uint64_t n_tok, float clamp) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return ds4_vk_shared_gate_up_qk_swiglu_impl(
        gate, up, mid, model_map, model_size, gate_offset, up_offset,
        in_dim, out_dim, x, n_tok, clamp, false);
}

int ds4_gpu_shared_gate_up_swiglu_q8_0_model_view_tensor(
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        float                   clamp) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return ds4_vk_shared_gate_up_swiglu_impl(gate, up, mid, model_map,
                                             model_size, gate_offset,
                                             up_offset, in_dim, out_dim, x,
                                             clamp, 1, 1);
}

int ds4_gpu_shared_mid_swiglu_q8_0_tensor(
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        float                   clamp) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return ds4_vk_shared_gate_up_swiglu_impl(NULL, NULL, mid, model_map,
                                             model_size, gate_offset,
                                             up_offset, in_dim, out_dim, x,
                                             clamp, 1, 0);
}

int ds4_gpu_shared_mid_swiglu_q8_0_decode_exact_tensor(
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        float                   clamp,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *prequant,
        uint32_t                expert_split,
        bool                    home_rank) {
    (void)selected; (void)prequant; (void)expert_split; (void)home_rank;
    return ds4_gpu_shared_mid_swiglu_q8_0_tensor(
        mid, model_map, model_size, gate_offset, up_offset, in_dim, out_dim,
        x, clamp);
}

int ds4_gpu_router_shared_gate_up_q8_0_tensor(
        ds4_gpu_tensor       *router_logits,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                router_weight_offset,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                in_dim,
        uint64_t                router_out_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        float                   clamp,
        bool                    router_only) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    /* The Metal fusion is a launch win; two dispatches are value-equivalent
     * (the router matvec reuses the F16 kernel, the shared matvec the Q8_0
     * kernel above). */
    if (!router_only &&
        !ds4_gpu_matmul_f16_tensor(router_logits, model_map, model_size,
                                   router_weight_offset, in_dim,
                                   router_out_dim, x, 1))
        return 0;
    if (router_only) return 1;
    return ds4_vk_shared_gate_up_swiglu_impl(gate, up, mid, model_map,
                                             model_size, gate_offset,
                                             up_offset, in_dim, out_dim, x,
                                             clamp, 1, 1);
}

/* shared down: Q8_0 matvec + routed add + HC=4 expand (Metal fuses them). */
static int ds4_vk_shared_down_hc_expand_impl(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *shared_out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *shared_mid,
        const ds4_gpu_tensor *routed_out,
        const ds4_gpu_tensor *routed_add,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    if (!out_hc || !shared_out || !model_map || !shared_mid || !routed_out ||
        !residual_hc || !split || n_embd == 0 || n_hc == 0 || n_hc != 4 ||
        out_dim != n_embd || (in_dim & 31u) != 0) return 0;
    if (!ds4_gpu_matmul_q8_0_tensor(shared_out, model_map, model_size,
                                    weight_offset, in_dim, out_dim,
                                    shared_mid, 1))
        return 0;
    if (!ds4_gpu_add_tensor(shared_out, shared_out, routed_out,
                            (uint32_t)out_dim))
        return 0;
    if (routed_add &&
        !ds4_gpu_add_tensor(shared_out, shared_out, routed_add,
                            (uint32_t)out_dim))
        return 0;
    /* expand with post/comb from the split views */
    const uint64_t sb = ds4_gpu_tensor_bytes(split);
    ds4_gpu_tensor *post = ds4_gpu_tensor_view(split, (uint64_t)n_hc * 4,
                                               sb - (uint64_t)n_hc * 4);
    ds4_gpu_tensor *comb = ds4_gpu_tensor_view(split, 2ull * n_hc * 4,
                                               sb - 2ull * n_hc * 4);
    if (!post || !comb) return 0;
    const int ok = ds4_gpu_hc_expand_tensor(out_hc, shared_out, residual_hc,
                                            post, comb, n_embd, n_hc);
    ds4_gpu_tensor_free(post);
    ds4_gpu_tensor_free(comb);
    return ok;
}

int ds4_gpu_shared_down_hc_expand_q8_0_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *shared_out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *shared_mid,
        const ds4_gpu_tensor *routed_out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return ds4_vk_shared_down_hc_expand_impl(
        out_hc, shared_out, model_map, model_size, weight_offset, in_dim,
        out_dim, shared_mid, routed_out, NULL, residual_hc, split, n_embd,
        n_hc);
}

int ds4_gpu_shared_down_hc_expand_add_q8_0_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *shared_out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *shared_mid,
        const ds4_gpu_tensor *routed_out,
        const ds4_gpu_tensor *routed_add,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return ds4_vk_shared_down_hc_expand_impl(
        out_hc, shared_out, model_map, model_size, weight_offset, in_dim,
        out_dim, shared_mid, routed_out, routed_add, residual_hc, split,
        n_embd, n_hc);
}

/* ------------------------------------------------------------------ */
/* remaining decode-critical kernels (head, QAT, indexed attention,    */
/* attention output, f16 pair, qkv norm+rope)                          */
/* ------------------------------------------------------------------ */

int ds4_gpu_head_rms_norm_tensor(
        ds4_gpu_tensor *x,
        uint32_t          n_tok,
        uint32_t          n_head,
        uint32_t          head_dim,
        float             eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!x || n_tok == 0 || n_head == 0 || head_dim == 0 ||
        (head_dim & 3u) != 0) return 0;
    if (ds4_gpu_tensor_bytes(x) < (uint64_t)n_tok * n_head * head_dim * 4)
        return 0;
    return ds4_gpu_rms_norm_plain_rows_tensor(x, x, head_dim,
                                              n_tok * n_head, eps);
}

int ds4_gpu_head_rms_norm_rope_tail_tensor(
        ds4_gpu_tensor *x,
        uint32_t          n_tok,
        uint32_t          n_head,
        uint32_t          head_dim,
        uint32_t          n_rot,
        uint32_t          pos0,
        uint32_t          n_ctx_orig,
        bool              inverse,
        float             freq_base,
        float             freq_scale,
        float             ext_factor,
        float             attn_factor,
        float             beta_fast,
        float             beta_slow,
        float             eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!x || n_tok == 0 || n_head == 0 || head_dim == 0 ||
        n_rot > head_dim) return 0;
    if (ds4_gpu_tensor_bytes(x) < (uint64_t)n_tok * n_head * head_dim * 4)
        return 0;
    if (!ds4_gpu_rms_norm_plain_rows_tensor(x, x, head_dim,
                                            n_tok * n_head, eps))
        return 0;
    return ds4_gpu_rope_tail_tensor(x, n_tok, n_head, head_dim, n_rot, pos0,
                                    n_ctx_orig, inverse, freq_base, freq_scale,
                                    ext_factor, attn_factor, beta_fast,
                                    beta_slow);
}

int ds4_gpu_dsv4_indexer_qat_tensor(
        ds4_gpu_tensor *x,
        uint32_t          n_rows,
        uint32_t          head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!x || n_rows == 0 || head_dim != 128u) return 0;
    if (ds4_gpu_tensor_bytes(x) < (uint64_t)n_rows * head_dim * 4) return 0;
    typedef struct {
        uint64_t x;
        uint32_t n_rows, head_dim, pad0, pad1;
    } args_t; /* 24 B */
    args_t args = { .x = ds4_vk_addr_of(x->ptr), .n_rows = n_rows,
                    .head_dim = head_dim };
    if (!args.x) return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_indexer_qat_spv,
                                       vk_indexer_qat_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args), n_rows, 1, 1);
}

int ds4_gpu_dsv4_qkv_rms_norm_rows_kv_rope_tensor(
        ds4_gpu_tensor       *q_out,
        const ds4_gpu_tensor *q,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                q_weight_offset,
        uint32_t                q_n,
        ds4_gpu_tensor       *kv_out,
        const ds4_gpu_tensor *kv,
        uint64_t                kv_weight_offset,
        uint32_t                kv_n,
        uint32_t                rows,
        uint32_t                kv_n_head,
        uint32_t                kv_head_dim,
        uint32_t                n_rot,
        uint32_t                pos0,
        uint32_t                n_ctx_orig,
        bool                    inverse,
        float                   freq_base,
        float                   freq_scale,
        float                   ext_factor,
        float                   attn_factor,
        float                   beta_fast,
        float                   beta_slow,
        float                   eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    /* v1: single KV head (DS4F); multi-head KV is a GLM shape. */
    if (kv_n_head != 1u) {
        fprintf(stderr, "ds4: qkv norm+rope v1 requires kv_n_head == 1\n");
        return 0;
    }
    if (kv_n != kv_head_dim) return 0;
    if (!ds4_gpu_dsv4_qkv_rms_norm_rows_tensor(
            q_out, q, model_map, model_size, q_weight_offset, q_n,
            kv_out, kv, kv_weight_offset, kv_n, rows, eps))
        return 0;
    return ds4_gpu_rope_tail_tensor(kv_out, rows, kv_n_head, kv_head_dim,
                                    n_rot, pos0, n_ctx_orig, inverse,
                                    freq_base, freq_scale, ext_factor,
                                    attn_factor, beta_fast, beta_slow);
}

int ds4_gpu_matmul_f16_pair_tensor(
        ds4_gpu_tensor       *out_a,
        ds4_gpu_tensor       *out_b,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                a_offset,
        uint64_t                b_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out_a || !out_b || !x || !model_map || in_dim == 0 ||
        out_dim == 0 || n_tok == 0 || (in_dim & 3u) != 0) return 0;
    if (!ds4_gpu_matmul_f16_tensor(out_a, model_map, model_size, a_offset,
                                   in_dim, out_dim, x, n_tok))
        return 0;
    return ds4_gpu_matmul_f16_tensor(out_b, model_map, model_size, b_offset,
                                     in_dim, out_dim, x, n_tok);
}

enum {
    DS4_Q8_OUTA_TRACE_TILE64_LOOP = 0,
    DS4_Q8_OUTA_TRACE_GROUPZ = 1,
    DS4_Q8_OUTA_TRACE_KT64 = 2,
    DS4_Q8_OUTA_TRACE_CONVERTED = 3,
    DS4_Q8_OUTA_TRACE_PATHS = 4,
};

typedef struct {
    uint32_t n_tokens;
    uint64_t calls[DS4_Q8_OUTA_TRACE_PATHS];
} ds4_q8_outa_trace_row;

static ds4_q8_outa_trace_row g_q8_outa_trace_rows[64];
static uint32_t g_q8_outa_trace_rows_used;

static void ds4_q8_outa_trace_record(uint32_t n_tokens, uint32_t path) {
    const char *trace = getenv("DS4_VK_Q8_OUTA_TRACE_SHAPES");
    if (!trace || strcmp(trace, "1") != 0 ||
        path >= DS4_Q8_OUTA_TRACE_PATHS)
        return;
    uint32_t i = 0;
    for (; i < g_q8_outa_trace_rows_used; i++)
        if (g_q8_outa_trace_rows[i].n_tokens == n_tokens) break;
    if (i == g_q8_outa_trace_rows_used) {
        if (i >= (uint32_t)(sizeof(g_q8_outa_trace_rows) /
                            sizeof(g_q8_outa_trace_rows[0])))
            return;
        g_q8_outa_trace_rows[i].n_tokens = n_tokens;
        g_q8_outa_trace_rows_used++;
    }
    g_q8_outa_trace_rows[i].calls[path]++;
}

__attribute__((destructor)) static void ds4_q8_outa_trace_report(void) {
    static const char *const names[DS4_Q8_OUTA_TRACE_PATHS] = {
        "tile64_loop", "groupz", "kt64", "converted" };
    const char *trace = getenv("DS4_VK_Q8_OUTA_TRACE_SHAPES");
    if (!trace || strcmp(trace, "1") != 0) return;
    for (uint32_t i = 0; i < g_q8_outa_trace_rows_used; i++) {
        fprintf(stderr, "ds4: Q8 output_a shape trace M=%u",
                g_q8_outa_trace_rows[i].n_tokens);
        for (uint32_t p = 0; p < DS4_Q8_OUTA_TRACE_PATHS; p++)
            if (g_q8_outa_trace_rows[i].calls[p] != 0)
                fprintf(stderr, " %s=%llu", names[p],
                        (unsigned long long)g_q8_outa_trace_rows[i].calls[p]);
        fputc('\n', stderr);
    }
}

int ds4_gpu_attention_output_q8_batch_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *low,
        ds4_gpu_tensor       *group_tmp,
        ds4_gpu_tensor       *low_tmp,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                out_b_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups,
        uint64_t                out_dim,
        const ds4_gpu_tensor *heads,
        uint32_t                n_tokens) {
    (void)group_tmp; (void)low_tmp;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !low || !heads || !model_map || group_dim == 0 ||
        rank == 0 || n_groups == 0 || out_dim == 0 || n_tokens == 0 ||
        (group_dim % 32u) != 0 || (rank % 32u) != 0) return 0;
    const uint64_t low_dim = (uint64_t)n_groups * rank;
    const uint64_t row_a = (group_dim / 32u) * 34u;
    const uint64_t row_b = (low_dim / 32u) * 34u;
    if (out_a_offset > model_size ||
        low_dim * row_a > model_size - out_a_offset ||
        out_b_offset > model_size ||
        out_dim * row_b > model_size - out_b_offset ||
        ds4_gpu_tensor_bytes(heads) <
            (uint64_t)n_tokens * n_groups * group_dim * 4 ||
        ds4_gpu_tensor_bytes(low) < n_tokens * low_dim * 4 ||
        ds4_gpu_tensor_bytes(out) < n_tokens * out_dim * 4)
        return 0;
    /* heads -> low: out_a is GROUP-BLOCKED (group g owns rows
     * [g*rank, (g+1)*rank), each row with in_dim=group_dim), and heads are
     * [n_tokens][n_groups][group_dim]. */
    typedef struct {
        uint64_t w, x, dst;
        uint32_t ne00, ne01, n_tok, n_groups, w_group_blocks,
                 x_group_floats, dst_group_floats;
    } args_t; /* 52 B */
    args_t args = { .w = ds4_vk_addr_of((const char *)model_map +
                                        out_a_offset),
                    .x = ds4_vk_addr_of(heads->ptr),
                    .dst = ds4_vk_addr_of(low->ptr),
                    .ne00 = (uint32_t)group_dim,
                    .ne01 = (uint32_t)rank,
                    .n_tok = n_tokens, .n_groups = n_groups,
                    .w_group_blocks = (uint32_t)(rank * (group_dim / 32u)),
                    .x_group_floats = (uint32_t)group_dim,
                    .dst_group_floats = (uint32_t)rank };
    if (!args.w || !args.x || !args.dst) return 0;
    /* Grouped Q8 output_a cooperative-matrix path. The direct tile64 shader
     * dequantizes Q8 weights once per 64-token tile, avoiding the temporary
     * weight conversion and the extra conversion dispatch. Set
     * DS4_VK_Q8_OUTA_TILE64=0 to restore the previous Q8->F16 + CM route. */
    {
        const char *cm_env = getenv("DS4_VK_Q8_COOPMAT");
        const char *tile64_env = getenv("DS4_VK_Q8_OUTA_TILE64");
        const char *groupz_env = getenv("DS4_VK_Q8_OUTA_GROUPZ");
        const char *kt64_env = getenv("DS4_VK_Q8_OUTA_KT64");
        bool coopmat_on = g_q8_coopmat_enabled;
        const bool outa_tile64 =
            !(tile64_env && tile64_env[0] == '0' && tile64_env[1] == '\0');
        bool outa_kt64 = outa_tile64 &&
            !(kt64_env && kt64_env[0] == '0' && kt64_env[1] == '\0') &&
            n_groups == 8u && group_dim == 4096u && rank == 1024u &&
            (n_tokens == 192u || n_tokens == 384u || n_tokens == 448u);
        bool outa_groupz = outa_tile64 &&
            !(groupz_env && groupz_env[0] == '0' && groupz_env[1] == '\0') &&
            n_groups == 8u && group_dim == 4096u && rank == 1024u &&
            (n_tokens == 64u || n_tokens == 96u || n_tokens == 144u ||
             n_tokens == 192u || n_tokens == 240u ||
             (n_tokens >= 256u && n_tokens <= 512u));
        if (cm_env && cm_env[0] == '1') coopmat_on = true;
        if (cm_env && cm_env[0] == '0' && cm_env[1] == '\0') coopmat_on = false;
        if (coopmat_on && g_vk.has_coopmat &&
            (!ds4_vk_tp_world_is_two() || ds4_vk_q8_coopmat_tp_ok()) &&
            n_tokens >= 64u && (n_tokens & 15u) == 0 &&
            (group_dim & 31u) == 0 && (rank & 15u) == 0) {
            const uint64_t xf16_bytes = (uint64_t)n_tokens * n_groups *
                                        group_dim * 2u;
            if (!g_q8cm_hf16 || g_q8cm_hf16_bytes < xf16_bytes) {
                if (g_q8cm_hf16) ds4_vk_retire_tensor(g_q8cm_hf16);
                g_q8cm_hf16 = ds4_gpu_tensor_alloc(xf16_bytes);
                g_q8cm_hf16_bytes = xf16_bytes;
                if (!g_q8cm_hf16) return 0;
            }
            VkPipeline dqp = VK_NULL_HANDLE;
            VkPipeline cmp = VK_NULL_HANDLE;
            if (outa_tile64) {
                if (outa_kt64) {
                    cmp = ds4_vk_pipeline_get(
                        vk_matvec_q8_0_coopmat_tile64_k64_spv,
                        vk_matvec_q8_0_coopmat_tile64_k64_spv_len, NULL);
                    if (!cmp) outa_kt64 = false;
                    else outa_groupz = false;
                }
                if (!cmp && outa_groupz) {
                    cmp = ds4_vk_pipeline_get(
                        vk_matvec_q8_0_coopmat_tile64_groups_spv,
                        vk_matvec_q8_0_coopmat_tile64_groups_spv_len, NULL);
                    if (!cmp) outa_groupz = false;
                }
                if (!cmp)
                    cmp = ds4_vk_pipeline_get(
                        vk_matvec_q8_0_coopmat_tile64_spv,
                        vk_matvec_q8_0_coopmat_tile64_spv_len, NULL);
            } else {
                const uint64_t wf16_bytes =
                    (uint64_t)rank * group_dim * 2u;
                if (!g_q8cm_awf16 || g_q8cm_awf16_bytes < wf16_bytes) {
                    if (g_q8cm_awf16)
                        ds4_vk_retire_tensor(g_q8cm_awf16);
                    g_q8cm_awf16 = ds4_gpu_tensor_alloc(wf16_bytes);
                    g_q8cm_awf16_bytes = wf16_bytes;
                    if (!g_q8cm_awf16) return 0;
                }
                dqp = ds4_vk_pipeline_get(vk_q8_0_to_f16_spv,
                                          vk_q8_0_to_f16_spv_len, NULL);
                cmp = ds4_vk_pipeline_get(vk_matvec_q8_0_coopmat_spv,
                                          vk_matvec_q8_0_coopmat_spv_len,
                                          NULL);
            }
            if (!cmp || (!outa_tile64 && !dqp)) return 0;
            if (!ds4_gpu_qwen_f32_to_packed_rows_tensor(
                    g_q8cm_hf16, heads,
                    (uint32_t)((uint64_t)n_groups * group_dim),
                    n_tokens, 1u))
                return 0;
            static bool reported_tile64_loop, reported_groupz;
            static bool reported_kt64, reported_converted;
            if (outa_groupz) {
                /* One CM dispatch owns all groups in grid.z. The packed
                 * heads and low tensors stay token-major, so the shader
                 * applies the group offset inside each token stride. */
                ds4_vk_q8cm_args cm = {
                    .a = ds4_vk_addr_of((const char *)model_map +
                                        out_a_offset),
                    .b = ds4_vk_addr_of(g_q8cm_hf16->ptr),
                    .c = ds4_vk_addr_of(low->ptr),
                    .in_dim = (uint32_t)group_dim,
                    .out_dim = (uint32_t)rank,
                    .n_tok = n_tokens,
                    .x_stride = (uint32_t)((uint64_t)n_groups * group_dim),
                    .dst_stride = (uint32_t)low_dim };
                if (!cm.a || !cm.b || !cm.c ||
                    !ds4_vk_dispatch(cmp, &cm, sizeof(cm),
                                     ((uint32_t)rank + 15u) / 16u,
                                     (n_tokens + 63u) / 64u, n_groups))
                    return 0;
                if (!reported_groupz) {
                    fprintf(stderr,
                            "ds4: Q8 output_a coopmat direct tile64 groups=grid.z "
                            "(groups=%u group_dim=%llu rank=%llu tokens=%u)\n",
                            n_groups, (unsigned long long)group_dim,
                            (unsigned long long)rank, n_tokens);
                    reported_groupz = true;
                }
                ds4_q8_outa_trace_record(n_tokens,
                                         DS4_Q8_OUTA_TRACE_GROUPZ);
                return ds4_gpu_matmul_q8_0_tensor(out, model_map, model_size,
                                                  out_b_offset, low_dim,
                                                  out_dim, low, n_tokens);
            }
            for (uint32_t g = 0; g < n_groups; g++) {
                const uint64_t w_group = ds4_vk_addr_of(
                    (const char *)model_map + out_a_offset +
                    (uint64_t)g * rank * row_a);
                if (!w_group) return 0;
                if (!outa_tile64) {
                    ds4_vk_q8_to_f16_args dq = {
                        .src = w_group,
                        .dst = ds4_vk_addr_of(g_q8cm_awf16->ptr),
                        .n_blocks = (uint32_t)((uint64_t)rank *
                                               (group_dim / 32u)) };
                    if (!dq.dst ||
                        !ds4_vk_dispatch(dqp, &dq, sizeof(dq),
                                          (dq.n_blocks + 255u) / 256u, 1, 1))
                        return 0;
                }
                ds4_vk_q8cm_args cm = {
                    .a = outa_tile64 ? w_group
                                     : ds4_vk_addr_of(g_q8cm_awf16->ptr),
                    .b = ds4_vk_addr_of(g_q8cm_hf16->ptr) +
                         (uint64_t)g * group_dim * 2u,
                    .c = ds4_vk_addr_of(low->ptr) +
                         (uint64_t)g * rank * 4u,
                    .in_dim = (uint32_t)group_dim,
                    .out_dim = (uint32_t)rank,
                    .n_tok = n_tokens,
                    .x_stride = (uint32_t)((uint64_t)n_groups * group_dim),
                    .dst_stride = (uint32_t)low_dim };
                if (!cm.a || !cm.b || !cm.c) return 0;
                if (!ds4_vk_dispatch(cmp, &cm, sizeof(cm),
                                     ((uint32_t)rank + 15u) / 16u,
                                     (n_tokens + 63u) / 64u, 1))
                    return 0;
            }
            if (outa_kt64) {
                if (!reported_kt64) {
                    fprintf(stderr,
                            "ds4: Q8 output_a coopmat direct tile64 KT64 "
                            "(groups=%u group_dim=%llu rank=%llu tokens=%u)\n",
                            n_groups, (unsigned long long)group_dim,
                            (unsigned long long)rank, n_tokens);
                    reported_kt64 = true;
                }
                ds4_q8_outa_trace_record(n_tokens, DS4_Q8_OUTA_TRACE_KT64);
            } else if (outa_tile64) {
                if (!reported_tile64_loop) {
                    fprintf(stderr,
                            "ds4: Q8 output_a coopmat direct tile64 loop "
                            "(groups=%u group_dim=%llu rank=%llu tokens=%u)\n",
                            n_groups, (unsigned long long)group_dim,
                            (unsigned long long)rank, n_tokens);
                    reported_tile64_loop = true;
                }
                ds4_q8_outa_trace_record(n_tokens,
                                         DS4_Q8_OUTA_TRACE_TILE64_LOOP);
            } else {
                if (!reported_converted) {
                    fprintf(stderr,
                            "ds4: Q8 output_a coopmat converted rollback "
                            "(groups=%u group_dim=%llu rank=%llu tokens=%u)\n",
                            n_groups, (unsigned long long)group_dim,
                            (unsigned long long)rank, n_tokens);
                    reported_converted = true;
                }
                ds4_q8_outa_trace_record(n_tokens,
                                         DS4_Q8_OUTA_TRACE_CONVERTED);
            }
            return ds4_gpu_matmul_q8_0_tensor(out, model_map, model_size,
                                              out_b_offset, low_dim, out_dim,
                                              low, n_tokens);
        }
    }

    /* OT-5.3: token-tiled groups variant (same bit-exact math, weight
     * DRAM traffic /32, x shared by 2 rows) is the default for
     * n_tokens >= 32; DS4_VK_Q8_GROUPS_TILED=0 forces the baseline.
     * The out_b matvec below is the token-tiled matvec (n_tokens>=32). */
    static int g_q8gt_printed;
    const char *q8gt_env = getenv("DS4_VK_Q8_GROUPS_TILED");
    const bool groups_off = q8gt_env && q8gt_env[0] == '0';
    const bool groups_tiled = n_tokens >= 32u && rank >= 2u && !groups_off;
    /* AUDIT-2026-09-29 A05: the verify band (2..8 rows) also takes the
     * token-tiled groups path, with TR equal to the batch, so each output_a
     * weight row is decoded once per verify instead of once per row. */
    const bool groups_small = n_tokens >= 2u && n_tokens < 32u && rank >= 2u &&
                              !groups_off;
    if ((groups_tiled || groups_small) && !g_q8gt_printed) {
        fprintf(stderr, "ds4: Q8_0 groups matvec tiled (n_tok=%u)\n",
                n_tokens);
        g_q8gt_printed = 1;
    }
    /* Campaign 3: for prefill batches the 8 group products run as 8
     * token-tiled Q8_0 GEMM dispatches (3 rows x 16 tokens) instead of
     * the fused 2x32 groups kernel: same per-lane mapping and reduction
     * (bit-identical), measured ~1.6x faster on the real [4096->1024]x8
     * shape. The strided heads/low layouts are handled by the toktile's
     * x/dst token strides. Decode (n_tokens == 1) keeps the fused kernel,
     * and DS4_VK_Q8_GROUPS_TILED=0 restores it for diagnosis. */
    if (groups_tiled || groups_small) {
        static int g_outa_tt_printed;
        const uint32_t tr = groups_small ?
            (n_tokens <= 8u ? n_tokens : 8u) : 16u;
        VkPipeline tt = qwen_q8_0_toktile_pipeline(tr, 3u);
        if (!tt) return 0;
        if (!g_outa_tt_printed) {
            fprintf(stderr, "ds4: Q8_0 output_a toktile 3x%u (%u groups, "
                            "n_tok=%u)\n", tr, n_groups, n_tokens);
            g_outa_tt_printed = 1;
        }
        const uint64_t xg_bytes = (uint64_t)group_dim * 4u;
        const uint64_t dg_bytes = (uint64_t)rank * 4u;
        for (uint32_t g = 0; g < n_groups; g++) {
            ds4_vk_matvec_q8_0_args ta = {
                .w = ds4_vk_addr_of((const char *)model_map + out_a_offset +
                                    (uint64_t)g * rank * row_a),
                .x = ds4_vk_addr_of(heads->ptr) + (uint64_t)g * xg_bytes,
                .dst = ds4_vk_addr_of(low->ptr) + (uint64_t)g * dg_bytes,
                .ne00 = (uint32_t)group_dim, .ne01 = (uint32_t)rank,
                .n_tok = n_tokens,
                .x_tok_stride = (uint32_t)((uint64_t)n_groups * group_dim),
                .dst_tok_stride = (uint32_t)low_dim };
            ta.w_raw = ta.w;
            if (!ta.w || !ta.x || !ta.dst) return 0;
            if (!ds4_vk_dispatch(tt, &ta, sizeof(ta),
                                 (uint32_t)((rank + 2u) / 3u),
                                 (n_tokens + tr - 1u) / tr, 1))
                return 0;
        }
    } else {
        VkPipeline p = ds4_vk_pipeline_get(vk_matvec_q8_0_groups_spv,
                                           vk_matvec_q8_0_groups_spv_len,
                                           NULL);
        if (!p) return 0;
        if (!ds4_vk_dispatch(p, &args, sizeof(args),
                             (uint32_t)rank, n_tokens, n_groups))
            return 0;
    }
    return ds4_gpu_matmul_q8_0_tensor(out, model_map, model_size,
                                      out_b_offset, low_dim, out_dim, low,
                                      n_tokens);
}

/* OT-6.1 (2026-09-23): atenção prefill coopmat (WMMA f16 16x16x16) como
 * protótipo opt-in (DS4_VK_ATTN_PREFILL_CM=1).  Mesma semântica do tiled/
 * denso (causal + janela, visibilidade/cmask/topk, sink) mas o WMMA exige
 * K/V em f16: o raw (sempre f32) e o comprimido (f32 no Vulkan,
 * DS4_GPU_ATTN_COMP_CACHE_F16=0) são convertidos uma vez por chamada em
 * scratch próprio (RNE, mesmo arredondamento do f16r da produção), com a
 * cauda padded zerada (A05) e o raw de um ring linearizado no gather
 * (A03).  Medido no microbench M17 (shape real 2048q x 64h x 128raw+512c):
 * 94,8 ms vs 780,0 ms do tiled = 8,23x; o gate de promoção é o dump de
 * logits/argmax/trajetória + E2E.  Gateado fora do TP (mesma cautela do
 * coopmat Q8, que travou o par em 2026-09-22). */

/* A11/A01: real per-consumer dispatch counters.  The parity test and the
 * TP harness use these to prove which kernel ran instead of inferring it
 * from an env or a device-capability print. */
void ds4_gpu_attn_prefill_dispatch_counts(uint64_t out[4]) {
    if (!out) return;
    for (int i = 0; i < 4; i++) out[i] = g_attn_prefill_disp[i];
}

void ds4_gpu_attn_prefill_dispatch_counts_reset(void) {
    for (int i = 0; i < 4; i++) g_attn_prefill_disp[i] = 0;
}

uint64_t ds4_gpu_q8_cm_dispatch_count(void) {
    return g_q8cm_dispatch_count;
}

void ds4_gpu_q8_cm_dispatch_count_reset(void) {
    g_q8cm_dispatch_count = 0;
}

static void ds4_vk_attn_prefill_disp_report(void) {
    const char *env = getenv("DS4_VK_ATTN_PREFILL_COUNTS");
    if (!env || env[0] != '1') return;
    fprintf(stderr, "ds4: dispatch counters attn_dense=%llu attn_tiled=%llu "
                    "attn_coopmat=%llu attn_skip=%llu moe_q8k=%llu "
                    "moe_q4k=%llu q8_cm=%llu\n",
            (unsigned long long)g_attn_prefill_disp[0],
            (unsigned long long)g_attn_prefill_disp[1],
            (unsigned long long)g_attn_prefill_disp[2],
            (unsigned long long)g_attn_prefill_disp[3],
            (unsigned long long)g_moe_q8k_dispatch_count,
            (unsigned long long)g_moe_q4k_dispatch_count,
            (unsigned long long)g_q8cm_dispatch_count);
}

/* TP-EP: PROMOVIDO em 2026-09-23 (sessão de correções do audit).  O
 * "ganho zero" anterior era artefato do harness (braços CM/CM sem Q8_K).
 * Com braços explícitos: F1024 Q8K tiled 54,25 -> coopmat 66,17 t/s
 * (+22,0%, ABBA) e F4096 c2048 36,50 -> 37,70 (+3,3%; +41,9% com o gather
 * de ring A03, ainda opt-in).  Qualificação: frontier argmax idêntico,
 * top8 7/8 (rms 0,59), trajetória greedy 16/16 (drift máx do token
 * selecionado 0,896), zero ring resets em 6 runs do par.  Kill switch:
 * DS4_VK_ATTN_PREFILL_CM_TP=0. */
static int ds4_vk_attn_prefill_cm_tp_ok(void) {
    if (!ds4_vk_tp_world_is_two()) return 1;
    const char *env = getenv("DS4_VK_ATTN_PREFILL_CM_TP");
    return !(env && env[0] == '0' && env[1] == '\0');
}

static int ds4_vk_attn_prefill_cm_on(void) {
    /* Promovido em 2026-09-23 (single-node): F1024 44,85 -> 59,84 t/s
     * (+33,4%) e F4096 c2048 36,26 -> 42,01 t/s (+15,9%); argmax estável,
     * top8 7/8 e 8/8, trajetória greedy 16/16, drift médio 0,43-0,55
     * (mesma classe do Q8K-vs-FP32 aceito).  Kill switch: =0. */
    const char *env = getenv("DS4_VK_ATTN_PREFILL_CM");
    return !(env && env[0] == '0' && env[1] == '\0');
}

static int ds4_vk_attn_prefill_common(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        const ds4_gpu_tensor *comp_mask,
        uint32_t                use_comp_mask,
        const ds4_gpu_tensor *topk,
        uint32_t                top_k,
        uint32_t                n_q,
        uint32_t                pos0,
        uint32_t                first_kpos,
        uint32_t                n_kv,
        uint32_t                n_comp,
        uint32_t                window,
        uint32_t                ratio,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        uint32_t                n_head,
        uint32_t                head_dim,
        bool                    ring);

int ds4_gpu_attention_indexed_mixed_batch_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        const ds4_gpu_tensor *topk,
        uint32_t                n_tokens,
        uint32_t                pos0,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        uint32_t                n_comp,
        uint32_t                top_k,
        uint32_t                window,
        uint32_t                ratio,
        uint32_t                n_head,
        uint32_t                head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !q || !raw_kv || !comp_kv || !topk || n_tokens == 0 ||
        n_comp == 0 || top_k == 0 || n_head == 0 || head_dim == 0)
        return 0;
    if (ds4_gpu_tensor_bytes(topk) < (uint64_t)top_k * n_tokens * 4)
        return 0;

    /* 1) sort the selected ids ascending (cache order), in place */
    typedef struct {
        uint64_t src, dst;
        uint32_t top_k, n_rows, pad0, pad1;
    } sort_args_t; /* 32 B */
    sort_args_t sa = { .src = ds4_vk_addr_of(topk->ptr),
                       .dst = ds4_vk_addr_of(topk->ptr),
                       .top_k = top_k, .n_rows = n_tokens };
    if (!sa.src || !sa.dst) return 0;
    VkPipeline sp = ds4_vk_pipeline_get(vk_sort_i32_rows_asc_spv,
                                        vk_sort_i32_rows_asc_spv_len, NULL);
    if (!sp) return 0;
    if (!ds4_vk_dispatch(sp, &sa, sizeof(sa), n_tokens, 1, 1)) return 0;

    /* 2) Campaign 4: consume the sorted ids directly — no dense [n_q][C]
     * mask, no loop over C. The sorted ascending ids visit the selected
     * rows in the same order as the mask path, so the softmax state is
     * bit-identical. DS4_VK_ATTN_TOPK_MASK=1 restores the old dense-mask
     * path for A/B. */
    const char *mask_env = getenv("DS4_VK_ATTN_TOPK_MASK");
    if (mask_env && mask_env[0] == '1') {
        if (!g_attn_mask_scratch || g_attn_mask_scratch_bytes <
                (uint64_t)n_comp * n_tokens * 4) {
            if (g_attn_mask_scratch) ds4_vk_retire_tensor(g_attn_mask_scratch);
            g_attn_mask_scratch = ds4_gpu_tensor_alloc((uint64_t)n_comp *
                                                       n_tokens * 4);
            if (!g_attn_mask_scratch) return 0;
            g_attn_mask_scratch_bytes = (uint64_t)n_comp * n_tokens * 4;
        }
        if (!ds4_gpu_dsv4_topk_mask_tensor(g_attn_mask_scratch, topk,
                                           n_comp, n_tokens, top_k))
            return 0;
        if (n_raw > pos0 + n_tokens) return 0;
        return ds4_vk_attn_prefill_common(
                heads, model_map, model_size, sinks_offset, q, raw_kv,
                comp_kv, comp_kv_f16, g_attn_mask_scratch, 1, NULL, 0,
                n_tokens, pos0, pos0 + n_tokens - n_raw, n_raw, n_comp,
                window, ratio, raw_cap, raw_start, n_head, head_dim, true);
    }

    /* Campanha 5b (2026-09-28): no decode (n_tokens == 1) o kernel de
     * prefill com n_q=1 mede 1,59 ms/chamada (64 WGs, laço serial sobre as
     * chaves).  Com o gather das linhas selecionadas para um scratch
     * contíguo, o mesmo conjunto de chaves roda no caminho rápido de decode
     * (flash_attn_split_mh + reduce), com os ids já em ordem ascendente.
     * Kill switch DS4_VK_ATTN_IDX_M1=0. */
    {
        /* PROMOVIDO 2026-09-29 (campanha 5b-3): o A/B F8192 mostra que o
         * caminho rápido é BIT-REPRODUZÍVEL run-a-run (2/2 dumps idênticos)
         * no MESMO par em que a produção varia por flake (OFF×OFF máx 1,32).
         * A diferença OFF×ON (1,03–1,55) é exatamente a dispersão OFF×OFF, e
         * a origem causal no 1º decode é 4,3e-06 na 1ª camada indexada
         * (pura ordem de redução; gather bit-exato).  Trajetória 16/16 em
         * todas as comparações (F8192 ×4, F32K, corpus F4211) e F32K
         * −27,9 ms/token de atenção.  Kill switch `DS4_VK_ATTN_IDX_M1=0`. */
        const char *m1_env = getenv("DS4_VK_ATTN_IDX_M1");
        const bool idx_m1 =
            !(m1_env && m1_env[0] == '0' && m1_env[1] == '\0');
        /* O gather lê linhas f32 (Linux/Vulkan) e o flash lê exatamente
         * `top_k` linhas, sem pular ids invalidos como o kernel denso
         * (`id < 0 || id >= n_comp`).  Os dois contratos são garantidos
         * pelo caller: comp cache f32 e top_k <= n_comp (n_selected =
         * min(TOP_K, n_index_comp)); sem eles, fica no caminho de
         * produção. */
        if (n_tokens == 1u && idx_m1 && comp_kv_f16 == 0u &&
            head_dim == 512u && top_k != 0 && top_k <= n_comp) {
            const uint64_t need = (uint64_t)top_k * head_dim * 4u;
            if (!g_attn_idx_rows || g_attn_idx_rows_bytes < need) {
                if (g_attn_idx_rows) ds4_vk_retire_tensor(g_attn_idx_rows);
                g_attn_idx_rows = ds4_gpu_tensor_alloc(need);
                g_attn_idx_rows_bytes = need;
                if (!g_attn_idx_rows) return 0;
            }
            typedef struct {
                uint64_t src, ids, dst;
                uint32_t n_rows, row_len, src_row_stride, pad;
            } gather_args_t; /* 32 B */
            gather_args_t ga = {
                .src = ds4_vk_addr_of(comp_kv->ptr),
                .ids = ds4_vk_addr_of(topk->ptr),
                .dst = ds4_vk_addr_of(g_attn_idx_rows->ptr),
                .n_rows = top_k, .row_len = head_dim,
                .src_row_stride = head_dim };
            if (!ga.src || !ga.ids || !ga.dst) return 0;
            VkPipeline gp = ds4_vk_pipeline_get(vk_gather_rows_f32_spv,
                                                vk_gather_rows_f32_spv_len,
                                                NULL);
            if (!gp) return 0;
            if (!ds4_vk_dispatch(gp, &ga, sizeof(ga), top_k, 1, 1)) return 0;
            /* Campanha 5b-1 (2026-09-29): o kernel denso de produção faz o
             * softmax online numa passada serial; o split-K paralelo muda a
             * ordem da soma e a diferença por camada é amplificada pela rede.
             * MEDIDO: com 1 split a diferença na 1a camada indexada cai de
             * 4,3e-06 para 8,3e-07, MAS o flash vai de 180 us para 944 us por
             * chamada (43 x 944 us = 40,6 ms/token, pior que o denso) — o
             * split é o que dá paralelismo às shapes de decode.  Default =
             * grade de produção; `DS4_VK_ATTN_IDX_M1_SPLITS=N` força N splits
             * para experimento numérico. */
            const char *idx_splits = getenv("DS4_VK_ATTN_IDX_M1_SPLITS");
            const char *global_splits = getenv("DS4_VK_ATTN_DECODE_SPLITS");
            char saved_splits[16];
            saved_splits[0] = '\0';
            if (global_splits && global_splits[0])
                snprintf(saved_splits, sizeof(saved_splits), "%s",
                         global_splits);
            const bool override_splits =
                idx_splits && idx_splits[0] && idx_splits[0] != '0';
            if (override_splits)
                setenv("DS4_VK_ATTN_DECODE_SPLITS", idx_splits, 1);
            const int ar = ds4_gpu_attention_decode_heads_tensor(
                    heads, model_map, model_size, sinks_offset, q, raw_kv,
                    n_raw, raw_cap, raw_start, g_attn_idx_rows, 0u, top_k,
                    NULL, 0u, n_head, head_dim);
            if (override_splits) {
                if (saved_splits[0]) setenv("DS4_VK_ATTN_DECODE_SPLITS",
                                            saved_splits, 1);
                else unsetenv("DS4_VK_ATTN_DECODE_SPLITS");
            }
            return ar;
        }
    }

    /* 3) batched attention over raw (causal+window) + the selected comp
     * rows. AUDIT-2026-08-19: the previous implementation delegated to
     * the single-query decode kernel, which computes ONLY row 0 for
     * n_tokens > 1 and leaves rows 1..n-1 unwritten (stale scratch) -
     * the source of the "second prompt returns empty / a copy of the
     * first response" bug (resumed prefill past 2048 ctx, fresh prefill
     * past 2048 tok, TP row-split indexed calls). The batch kernel is
     * the same prefill_common path the non-indexed mixed batch uses
     * (validated ring/hybrid semantics, CPU-oracle 4e-06). */
    if (n_raw > pos0 + n_tokens) return 0; /* first_kpos underflow guard */
    return ds4_vk_attn_prefill_common(
            heads, model_map, model_size, sinks_offset, q, raw_kv,
            comp_kv, comp_kv_f16, NULL, 0, topk, top_k,
            n_tokens, pos0, pos0 + n_tokens - n_raw, n_raw, n_comp,
            window, ratio, raw_cap, raw_start, n_head, head_dim, true);
}

int ds4_gpu_sort_i32_rows_asc_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *src,
        uint32_t              row_width,
        uint32_t              n_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!dst || !src || row_width == 0 || row_width > 512 || n_rows == 0)
        return 0;
    if (ds4_gpu_tensor_bytes(src) < (uint64_t)row_width * n_rows * 4 ||
        ds4_gpu_tensor_bytes(dst) < (uint64_t)row_width * n_rows * 4)
        return 0;
    typedef struct {
        uint64_t src, dst;
        uint32_t top_k, n_rows, pad0, pad1;
    } args_t; /* 32 B */
    args_t args = { .src = ds4_vk_addr_of(src->ptr),
                    .dst = ds4_vk_addr_of(dst->ptr),
                    .top_k = row_width, .n_rows = n_rows };
    if (!args.src || !args.dst) return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_sort_i32_rows_asc_spv,
                                       vk_sort_i32_rows_asc_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args), n_rows, 1, 1);
}

/* ------------------------------------------------------------------ */
/* decode-row batch (server/session paths): each row is one session's  */
/* token, with its own KV cache pointers (per-session tensors) and     */
/* position. v1 correctness-first: reuse the single-row kernels via    */
/* per-row views; a fused row-table variant is a Phase-5 tuning item.  */
/* ------------------------------------------------------------------ */

int ds4_gpu_matmul_q8_0_pair_decode_rows_exact_tensor(
        ds4_gpu_tensor       *out0,
        ds4_gpu_tensor       *out1,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight0_offset,
        uint64_t                weight1_offset,
        uint64_t                in_dim,
        uint64_t                out0_dim,
        uint64_t                out1_dim,
        const ds4_gpu_tensor *x,
        uint32_t                n_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out0 || !out1 || !x || !model_map || in_dim == 0 || n_rows == 0)
        return 0;
    const uint64_t blocks = (in_dim + 31u) / 32u;
    if (weight0_offset > model_size || weight1_offset > model_size ||
        out0_dim > UINT64_MAX / (blocks * 34u) ||
        out1_dim > UINT64_MAX / (blocks * 34u)) return 0;
    const uint64_t w0b = out0_dim * blocks * 34u;
    const uint64_t w1b = out1_dim * blocks * 34u;
    if (w0b > model_size - weight0_offset ||
        w1b > model_size - weight1_offset) return 0;
    if (ds4_gpu_tensor_bytes(x) < (uint64_t)n_rows * in_dim * 4 ||
        ds4_gpu_tensor_bytes(out0) < (uint64_t)n_rows * out0_dim * 4 ||
        ds4_gpu_tensor_bytes(out1) < (uint64_t)n_rows * out1_dim * 4)
        return 0;
    /* The pair shares one activation row; two exact Q8_0 matvecs with
     * identical geometry (CUDA prequantizes once — a Phase-5 merge). The
     * outputs are disjoint tensors and both only read x/weights, so the
     * second dispatch needs no barrier (P2); guarded on out0 != out1. */
    if (!matvec_q8_0_common_ex(out0, model_map, model_size, weight0_offset,
                               in_dim, out0_dim, x, n_rows, false, 0))
        return 0;
    return matvec_q8_0_common_ex(out1, model_map, model_size, weight1_offset,
                                 in_dim, out1_dim, x, n_rows, false,
                                 out0 != out1 ? 1 : 0);
}

int ds4_gpu_matmul_f16_router_rows_exact_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        const ds4_gpu_tensor *x,
        uint32_t                n_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    /* DS4F router projection shape (fixed by the contract). */
    const uint64_t in_dim = 4096u, out_dim = 256u;
    if (!out || !x || !model_map || n_rows == 0 || weight_offset > model_size)
        return 0;
    const uint64_t weight_bytes = in_dim * out_dim * sizeof(uint16_t);
    if (weight_bytes > model_size - weight_offset ||
        ds4_gpu_tensor_bytes(x) < (uint64_t)n_rows * in_dim * 4 ||
        ds4_gpu_tensor_bytes(out) < (uint64_t)n_rows * out_dim * 4)
        return 0;
    /* The F16 matvec kernel is already multi-row (grid y = n_tok); the
     * CUDA path converts x to f16 for a batched cuBLAS call — same math,
     * one dispatch here. */
    return ds4_gpu_matmul_f16_tensor(out, model_map, model_size,
                                     weight_offset, in_dim, out_dim,
                                     x, n_rows);
}

int ds4_gpu_rope_tail_decode_rows_tensor(
        ds4_gpu_tensor                       *x,
        const ds4_gpu_attention_decode_row   *rows,
        uint32_t                              n_rows,
        uint32_t                              n_head,
        uint32_t                              head_dim,
        uint32_t                              n_rot,
        uint32_t                              n_ctx_orig,
        bool                                  inverse,
        float                                 freq_base,
        float                                 freq_scale,
        float                                 ext_factor,
        float                                 attn_factor,
        float                                 beta_fast,
        float                                 beta_slow) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!x || !rows || n_rows == 0 ||
        n_rows > DS4_GPU_ATTENTION_DECODE_BATCH_MAX || n_head == 0 ||
        n_rot == 0 || n_rot > head_dim || (n_rot & 1u) != 0) return 0;
    const uint64_t row_bytes = (uint64_t)n_head * head_dim * 4;
    if (ds4_gpu_tensor_bytes(x) < (uint64_t)n_rows * row_bytes) return 0;
    /* Each row rotates its own disjoint slice of x in place: rows after
     * the first need no barrier between them (P2: no RAW/WAW across
     * rows). */
    for (uint32_t i = 0; i < n_rows; i++) {
        ds4_gpu_tensor *view =
            ds4_gpu_tensor_view(x, (uint64_t)i * row_bytes, row_bytes);
        if (!view) return 0;
        const int ok = ds4_vk_rope_tail_impl(
                view, 1, n_head, head_dim, n_rot, rows[i].pos, 1,
                n_ctx_orig, inverse, freq_base, freq_scale, ext_factor,
                attn_factor, beta_fast, beta_slow, i > 0 ? 1 : 0);
        ds4_gpu_tensor_free(view);
        if (!ok) return 0;
    }
    return 1;
}

int ds4_gpu_kv_fp8_store_raw_decode_rows_tensor(
        ds4_gpu_tensor        *kv,
        ds4_gpu_tensor *const *raw_caches,
        const uint32_t        *raw_caps,
        const uint32_t        *raw_rows,
        uint32_t               n_rows,
        uint32_t               head_dim,
        uint32_t               n_rot) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!kv || !raw_caches || !raw_caps || !raw_rows || n_rows == 0 ||
        n_rows > DS4_GPU_ATTENTION_DECODE_BATCH_MAX || n_rot > head_dim)
        return 0;
    if (ds4_gpu_tensor_bytes(kv) < (uint64_t)n_rows * head_dim * 4)
        return 0;
    const uint64_t row_bytes = (uint64_t)head_dim * 4;
    for (uint32_t i = 0; i < n_rows; i++) {
        ds4_gpu_tensor *raw = raw_caches[i];
        if (!raw || raw_caps[i] == 0 || raw_rows[i] >= raw_caps[i] ||
            ds4_gpu_tensor_bytes(raw) <
                (uint64_t)raw_caps[i] * head_dim * 4) return 0;
    }
    for (uint32_t i = 0; i < n_rows; i++) {
        ds4_gpu_tensor *view =
            ds4_gpu_tensor_view(kv, (uint64_t)i * row_bytes, row_bytes);
        if (!view) return 0;
        const int ok = ds4_gpu_kv_fp8_store_raw_tensor(
                view, raw_caches[i], raw_caps[i], raw_rows[i],
                head_dim, n_rot);
        ds4_gpu_tensor_free(view);
        if (!ok) return 0;
    }
    return 1;
}

int ds4_gpu_attention_decode_rows_rope_tensor(
        ds4_gpu_tensor                       *heads,
        const void                           *model_map,
        uint64_t                              model_size,
        uint64_t                              sinks_offset,
        const ds4_gpu_tensor                 *q,
        const ds4_gpu_attention_decode_row   *rows,
        uint32_t                              n_rows,
        uint32_t                              n_head,
        uint32_t                              head_dim,
        uint32_t                              n_rot,
        uint32_t                              n_ctx_orig,
        float                                 freq_base,
        float                                 freq_scale,
        float                                 ext_factor,
        float                                 attn_factor,
        float                                 beta_fast,
        float                                 beta_slow) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !q || !rows || !model_map || n_rows == 0 ||
        n_rows > DS4_GPU_ATTENTION_DECODE_BATCH_MAX || n_head == 0 ||
        head_dim != 512 || n_rot == 0 || n_rot > head_dim ||
        (n_rot & 1u) != 0 || sinks_offset > model_size ||
        (uint64_t)n_head * 4 > model_size - sinks_offset) return 0;
    const uint64_t q_dim = (uint64_t)n_head * head_dim;
    const uint64_t row_bytes = q_dim * 4;
    if (ds4_gpu_tensor_bytes(q) < (uint64_t)n_rows * row_bytes ||
        ds4_gpu_tensor_bytes(heads) < (uint64_t)n_rows * row_bytes)
        return 0;

    for (uint32_t i = 0; i < n_rows; i++) {
        const ds4_gpu_attention_decode_row r = rows[i];
        if (r.raw_kv == 0 || r.n_raw == 0 || r.raw_cap < r.n_raw ||
            r.raw_start >= r.raw_cap ||
            (r.n_comp != 0 && r.comp_kv == 0)) return 0;
        ds4_gpu_tensor raw_kv_t = { .ptr = (void *)(uintptr_t)r.raw_kv,
                                    .bytes = (uint64_t)r.raw_cap * head_dim * 4 };
        ds4_gpu_tensor *q_view =
            ds4_gpu_tensor_view(q, (uint64_t)i * row_bytes, row_bytes);
        ds4_gpu_tensor *heads_view =
            ds4_gpu_tensor_view(heads, (uint64_t)i * row_bytes, row_bytes);
        if (!q_view || !heads_view) return 0;
        int ok;
        /* comp cache width: DS4_VK_COMP_CACHE_F16 (0 on Linux) -- the old
         * hardcoded f16/2B per elem read the first half of each f32 row as
         * halfs (wrong attention, no OOB) on the server batch path. */
        const uint32_t comp_elem = DS4_VK_COMP_CACHE_F16 ? 2u : 4u;
        if (r.indexed) {
            if (r.comp_kv == 0 || r.topk == 0 || r.n_comp == 0 ||
                r.top_k == 0 || r.top_k > 512 || r.ratio == 0) return 0;
            ds4_gpu_tensor comp_kv_t = {
                .ptr = (void *)(uintptr_t)r.comp_kv,
                .bytes = (uint64_t)r.n_comp * head_dim * comp_elem };
            ds4_gpu_tensor topk_t = {
                .ptr = (void *)(uintptr_t)r.topk,
                .bytes = (uint64_t)r.top_k * 4 };
            ok = ds4_gpu_attention_indexed_mixed_batch_heads_tensor(
                    heads_view, model_map, model_size, sinks_offset,
                    q_view, &raw_kv_t, &comp_kv_t, DS4_VK_COMP_CACHE_F16,
                    &topk_t, 1,
                    r.pos, r.n_raw, r.raw_cap, r.raw_start, r.n_comp,
                    r.top_k, r.window, r.ratio, n_head, head_dim);
        } else {
            ds4_gpu_tensor *comp_kv = NULL;
            ds4_gpu_tensor comp_kv_t;
            if (r.n_comp != 0) {
                comp_kv_t.ptr = (void *)(uintptr_t)r.comp_kv;
                comp_kv_t.bytes = (uint64_t)r.n_comp * head_dim * comp_elem;
                comp_kv = &comp_kv_t;
            }
            ok = ds4_gpu_attention_decode_heads_tensor(
                    heads_view, model_map, model_size, sinks_offset,
                    q_view, &raw_kv_t, r.n_raw, r.raw_cap, r.raw_start,
                    comp_kv, DS4_VK_COMP_CACHE_F16, r.n_comp, NULL, 0,
                    n_head, head_dim);
        }
        ds4_gpu_tensor_free(q_view);
        ds4_gpu_tensor_free(heads_view);
        if (!ok) return 0;
    }

    /* inverse RoPE tail on the attention output, per row position (the
     * CUDA row-table kernel fuses this; v1 loops the standalone kernel) */
    for (uint32_t i = 0; i < n_rows; i++) {
        ds4_gpu_tensor *view =
            ds4_gpu_tensor_view(heads, (uint64_t)i * row_bytes, row_bytes);
        if (!view) return 0;
        const int ok = ds4_gpu_rope_tail_tensor(
                view, 1, n_head, head_dim, n_rot, rows[i].pos,
                n_ctx_orig, true, freq_base, freq_scale, ext_factor,
                attn_factor, beta_fast, beta_slow);
        ds4_gpu_tensor_free(view);
        if (!ok) return 0;
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* batched prefill/ubatch FlashAttention (Phase 4 Group A)             */
/* ------------------------------------------------------------------ */

/* One wave32 per (query, head); semantics mirror the Metal non-vector
 * kernel_flash_attn_ext (f16-rounded Q/K/V, f32 online softmax, virtual
 * sink score after all keys).  raw rows are either contiguous batch rows
 * (prefill) or a physical ring (ubatch decode). */
typedef struct {
    uint64_t q, raw, comp, comp32, cmask, sinks, dst;
    uint32_t n_q, pos0, first_kpos, n_kv, n_comp, window, ratio, flags;
    uint32_t n_head, head_dim, raw_cap, raw_start;
    float scale;
    /* P4 (AUDIT-2026-08-18 §6.4): Sparse-Attention early-exit state.
     * APPENDED AT THE END (not inserted mid-struct!): the baseline and
     * tiled kernels declare their own 108-B push-constant block and read
     * the first 108 B — inserting skip_stat before n_q shifted every
     * field and made the baseline read n_q = a device address (garbage
     * grid -> all-zero output + page fault at 0x0 + late device lost).
     * The skip kernel declares the SAME 108-B prefix + these two. */
    uint64_t skip_stat; /* 0 = no counter (baseline/tiled never touch it) */
    float skip_tau;     /* skip blocks with bmax < M - skip_tau (0 = none) */
} ds4_vk_attn_prefill_args; /* 128 B (108-B prefix preserved) */

static int ds4_vk_attn_prefill_common(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        const ds4_gpu_tensor *comp_mask,
        uint32_t                use_comp_mask,
        const ds4_gpu_tensor *topk,
        uint32_t                top_k,
        uint32_t                n_q,
        uint32_t                pos0,
        uint32_t                first_kpos,
        uint32_t                n_kv,
        uint32_t                n_comp,
        uint32_t                window,
        uint32_t                ratio,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        uint32_t                n_head,
        uint32_t                head_dim,
        bool                    ring) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !q || !raw_kv || !model_map || n_q == 0 || n_kv == 0 ||
        n_head == 0 || head_dim != 512) return 0;
    if (ring && (raw_cap < n_kv || raw_start >= raw_cap)) return 0;
    if (n_comp != 0 && !comp_kv) return 0;
    if (use_comp_mask && (!comp_mask || n_comp == 0)) return 0;
    /* Campaign 4: direct selected-id mode carries the sorted topk pointer
     * in `cmask` and top_k in `ratio`; mutually exclusive with the mask. */
    if (top_k != 0 && (!topk || n_comp == 0 || use_comp_mask)) return 0;
    const uint64_t q_dim = (uint64_t)n_head * head_dim;
    const uint64_t raw_bytes = (uint64_t)(ring ? raw_cap : n_kv) *
                               head_dim * 4;
    const uint64_t comp_bytes = (uint64_t)n_comp * head_dim *
                                (comp_kv_f16 ? 2u : 4u);
    const uint64_t sink_bytes = (uint64_t)n_head * 4;
    if (sinks_offset > model_size ||
        sink_bytes > model_size - sinks_offset ||
        ds4_gpu_tensor_bytes(q) < (uint64_t)n_q * q_dim * 4 ||
        ds4_gpu_tensor_bytes(raw_kv) < raw_bytes ||
        ds4_gpu_tensor_bytes(heads) < (uint64_t)n_q * q_dim * 4 ||
        (n_comp && ds4_gpu_tensor_bytes(comp_kv) < comp_bytes) ||
        (use_comp_mask &&
         ds4_gpu_tensor_bytes(comp_mask) < (uint64_t)n_q * n_comp * 4) ||
        (top_k && ds4_gpu_tensor_bytes(topk) < (uint64_t)n_q * top_k * 4))
        return 0;
    /* Etapa 3 (AUDIT-2026-09-23 §7): one line per attention call with the
     * full shape and the kernel that actually ran (the counters are read
     * around the dispatch below).  Off by default; the TP profile pairs it
     * with DS4_TP_PROFILE/DS4_VK_TS to attribute the per-rank critical path. */
    const char *shape_env = getenv("DS4_VK_ATTN_SHAPE_LOG");
    const bool shape_log = shape_env && shape_env[0] == '1';

    ds4_vk_attn_prefill_args args = {
        .q = ds4_vk_addr_of(q->ptr),
        .raw = ds4_vk_addr_of(raw_kv->ptr),
        .comp = n_comp ? ds4_vk_addr_of(comp_kv->ptr) : 0,
        .comp32 = n_comp ? ds4_vk_addr_of(comp_kv->ptr) : 0,
        .cmask = use_comp_mask ? ds4_vk_addr_of(comp_mask->ptr)
                               : (top_k ? ds4_vk_addr_of(topk->ptr) : 0),
        .sinks = ds4_vk_addr_of((const char *)model_map + sinks_offset),
        .dst = ds4_vk_addr_of(heads->ptr),
        .skip_stat = 0,
        .n_q = n_q, .pos0 = pos0, .first_kpos = first_kpos,
        .n_kv = n_kv, .n_comp = n_comp, .window = window,
        .ratio = top_k ? top_k : ratio,
        .flags = (ring ? 1u : 0u) | (n_comp ? 2u : 0u) |
                 (use_comp_mask ? 4u : 0u) | (comp_kv_f16 ? 8u : 0u) |
                 (top_k ? 16u : 0u),
        .n_head = n_head, .head_dim = head_dim,
        .raw_cap = ring ? raw_cap : n_kv,
        .raw_start = ring ? raw_start : 0u,
        .scale = 1.0f / sqrtf((float)head_dim),
        .skip_tau = 0.0f };
    if (!args.q || !args.raw || !args.sinks || !args.dst ||
        (n_comp && !args.comp) ||
        ((use_comp_mask || top_k) && !args.cmask)) return 0;
    /* P4 (AUDIT §6.4): Sparse-Attention early exit. DS4_VK_ATTN_SKIP_TAU
     * selects the block-structured skip kernel (tau>0 skips whole 32-key
     * blocks with bmax < M-tau; tau=0 = bit-exact parity mode). The base
     * kernel stays the default when the env is absent -> zero regression.
     * read per-call (getenv is cheap) so the harness can toggle it, and
     * only at head_dim == 512 (the validated geometry). */
    const char *attn_skip_env = getenv("DS4_VK_ATTN_SKIP_TAU");
    const bool skip_on = attn_skip_env != NULL && head_dim == 512u;
    const float skip_tau = skip_on ? (float)atof(attn_skip_env) : 0.0f;
    if (skip_on) g_attn_skip_tau = skip_tau; /* for the cleanup report */
    if (skip_on) {
        if (!g_attn_skip_stat) {
            g_attn_skip_stat = ds4_gpu_tensor_alloc(2u * 4u);
            if (!g_attn_skip_stat) return 0;
        }
        args.skip_stat = ds4_vk_addr_of(g_attn_skip_stat->ptr);
        args.skip_tau = skip_tau;
    }
    /* OT-5.1 A/B: DS4_VK_ATTN_PREFILL_TILED=1 selects the tiled kernel
     * (16 queries x 1 head per workgroup, 8 wave32; bit-exact same math,
     * K/V loaded once per warp per key + L2 reuse across the tile).
     * Requires head_dim == 512 and n_q >= 16 (a whole tile); smaller
     * batches keep the baseline kernel. The parity harness re-runs the
     * same cases with the env set. */
    /* Campanha G (AUDIT rank 8): o kernel tiled com a poda exata portada
     * é bit-exato vs o denso e +2,7% no F1024 (36,22 vs 35,26 t/s).
     * Campanha J (long-context): com seleção indexada (topk) ativa o
     * trecho comprimido domina e o tiled não compartilha K/V ali — medido
     * ~10% mais lento por chamada que o denso (675 vs 610 us @chunk2048,
     * ctx4096), então o AUTO usa o denso quando top_k != 0.  Os envs
     * explícitos continuam forçando (=1) ou matando (=0). */
    static int g_attn_tiled_printed, g_attn_skip_printed;
    const char *tiled_env = getenv("DS4_VK_ATTN_PREFILL_TILED");
    const bool tiled_ok = n_q >= 16u && head_dim == 512u && !skip_on;
    bool tiled;
    if (tiled_env && tiled_env[0] == '1') tiled = tiled_ok;
    else if (tiled_env && tiled_env[0] == '0' && tiled_env[1] == '\0')
        tiled = false;
    else tiled = tiled_ok && top_k == 0u;
    if (skip_on && !g_attn_skip_printed) {
        fprintf(stderr, "ds4: attn prefill SKIP kernel (tau=%g, n_q=%u)\n",
                g_attn_skip_tau, n_q);
        g_attn_skip_printed = 1;
    }
    /* OT-6.1: caminho coopmat (promovido single-node em 2026-09-23; kill
     * switch DS4_VK_ATTN_PREFILL_CM=0, promovido no TP também).  Falha de
     * scratch/pipeline cai no caminho normal em vez de derrubar a
     * chamada.  A03 promovido em 2026-09-23: o raw de um ring é
     * linearizado no gather de conversão.  Corpus de 4 prompts (F4096
     * c1024): frontier top8 7-8/8, trajetória divergindo só em near-ties
     * (margens 0,18-0,26), drift pré-divergência 0,52-1,40; E2E no par
     * F4096 c2048 37,70 -> 53,49 t/s (+41,9%) e zero ring resets.  Kill
     * switch: DS4_VK_ATTN_PREFILL_CM_RING=0.  A elegibilidade é decidida
     * antes do print para que a mensagem de indisponibilidade só apareça
     * quando o kernel era de fato esperado. */
    const char *cm_ring_env = getenv("DS4_VK_ATTN_PREFILL_CM_RING");
    const bool cm_ring_ok =
        !ring || !(cm_ring_env && cm_ring_env[0] == '0' &&
                   cm_ring_env[1] == '\0');
    const bool cm_wanted = !skip_on && ds4_vk_attn_prefill_cm_on() &&
                           g_vk.has_coopmat && cm_ring_ok &&
                           ds4_vk_attn_prefill_cm_tp_ok() && n_q >= 16u &&
                           head_dim == 512u;
    const char *cm_prune_env = getenv("DS4_VK_ATTN_PREFILL_CM_PRUNE");
    const bool cm_prune =
        !(cm_prune_env && cm_prune_env[0] == '0' && cm_prune_env[1] == '\0');
    if (cm_wanted) {
        const uint32_t raw_rows = (n_kv + 15u) & ~15u;
        /* AUDIT-2026-10-10 §5 D2: the CM workgroup walks compressed
         * blocks only up to the union of the per-query visibility bounds
         * (ceil((pos0+n_q)/ratio / 16), capped by n_comp).  Without
         * top-k/cmask the F32->F16 prefix conversion only needs that
         * span, padded to 16; the push-constant n_comp keeps the ORIGINAL
         * value (the mask/id ABI indexes by it and the kernel bound is
         * the shader-side union).  pos0 < first_kpos means some query row
         * still has the unbounded sentinel, so the full prefix is kept. */
        const uint32_t comp_vis =
            (use_comp_mask || top_k != 0u || ratio == 0u ||
             pos0 < first_kpos || ((pos0 + n_q) / ratio) >= n_comp ||
             !cm_prune)
                ? n_comp : ((pos0 + n_q) / ratio);
        const uint32_t comp_rows = comp_vis ? ((comp_vis + 15u) & ~15u) : 0u;
        const uint64_t r16_bytes = (uint64_t)raw_rows * head_dim * 2u;
        const uint64_t c16_bytes = (uint64_t)comp_rows * head_dim * 2u;
        if (!g_attn_cm_raw16 || g_attn_cm_raw16_bytes < r16_bytes) {
            if (g_attn_cm_raw16) ds4_vk_retire_tensor(g_attn_cm_raw16);
            g_attn_cm_raw16 = ds4_gpu_tensor_alloc(r16_bytes);
            g_attn_cm_raw16_bytes = g_attn_cm_raw16 ? r16_bytes : 0;
        }
        if (n_comp && (!g_attn_cm_comp16 || g_attn_cm_comp16_bytes < c16_bytes)) {
            if (g_attn_cm_comp16) ds4_vk_retire_tensor(g_attn_cm_comp16);
            g_attn_cm_comp16 = ds4_gpu_tensor_alloc(c16_bytes);
            g_attn_cm_comp16_bytes = g_attn_cm_comp16 ? c16_bytes : 0;
        }
        VkPipeline pcm = ds4_vk_pipeline_get(vk_attn_prefill_cm_spv,
                                             vk_attn_prefill_cm_spv_len,
                                             NULL);
        const int comp_f16_ok =
            comp_kv_f16 ? (n_comp % 16u) == 0u
                        : (n_comp == 0u || g_attn_cm_comp16 != NULL);
        if (g_attn_cm_raw16 && pcm && comp_f16_ok &&
            ds4_gpu_qwen_f32_to_packed_rows_pad_gather_tensor(
                g_attn_cm_raw16, raw_kv, head_dim, n_kv, raw_rows,
                args.raw_cap, args.raw_start, 1u) &&
            (comp_kv_f16 ||
             !n_comp ||
             ds4_gpu_qwen_f32_to_packed_rows_pad_tensor(
                 g_attn_cm_comp16, comp_kv, head_dim, comp_vis, comp_rows,
                 1u))) {
            ds4_vk_attn_prefill_args cargs = args;
            /* o protótipo lê comp (f16) + comp32 (raw f16) */
            cargs.comp = n_comp == 0u
                             ? ds4_vk_addr_of(g_attn_cm_raw16->ptr)
                             : (comp_kv_f16
                                    ? args.comp
                                    : ds4_vk_addr_of(g_attn_cm_comp16->ptr));
            cargs.comp32 = ds4_vk_addr_of(g_attn_cm_raw16->ptr);
            cargs.flags |= 8u;
            if (!cm_prune) cargs.flags |= 32u;
            if (!cargs.comp || !cargs.comp32) return 0;
            if (!g_attn_cm_printed) {
                fprintf(stderr, "ds4: attn prefill COOPMAT kernel (n_q=%u, "
                                "n_kv=%u, n_comp=%u, topk=%u, ring=%d)\n",
                        n_q, n_kv, n_comp, top_k, ring ? 1 : 0);
                g_attn_cm_printed = 1;
            }
            g_attn_prefill_disp[2]++;
            if (shape_log)
                fprintf(stderr, "ds4: attn shape kernel=coopmat n_q=%u "
                                "pos0=%u first_kpos=%u n_kv=%u n_comp=%u "
                                "topk=%u ring=%d window=%u ratio=%u\n",
                        n_q, pos0, first_kpos, n_kv, n_comp, top_k,
                        ring ? 1 : 0, window, ratio);
            return ds4_vk_dispatch(pcm, &cargs, sizeof(cargs),
                                   (n_q + 15u) / 16u, n_head, 1);
        }
        static int cm_unavail_printed;
        if (!cm_unavail_printed) {
            fprintf(stderr, "ds4: attn prefill coopmat indisponível "
                            "(raw16=%d pcm=%d comp=%d); usando o caminho "
                            "normal\n",
                    g_attn_cm_raw16 != NULL, pcm != NULL, comp_f16_ok);
            cm_unavail_printed = 1;
        }
    }
    VkPipeline p = ds4_vk_pipeline_get(
                       skip_on ? vk_attn_prefill_skip_spv
                               : (tiled ? vk_attn_prefill_tiled_spv
                                        : vk_attn_prefill_spv),
                       skip_on ? vk_attn_prefill_skip_spv_len
                               : (tiled ? vk_attn_prefill_tiled_spv_len
                                        : vk_attn_prefill_spv_len),
                       NULL);
    if (!p) return 0;
    /* O print do kernel real vem depois da escolha CM: um run coopmat não
     * imprime "tiled kernel". */
    if (tiled && !g_attn_tiled_printed) {
        fprintf(stderr, "ds4: attn prefill tiled kernel (n_q=%u)\n", n_q);
        g_attn_tiled_printed = 1;
    }
    g_attn_prefill_disp[skip_on ? 3 : (tiled ? 1 : 0)]++;
    if (shape_log)
        fprintf(stderr, "ds4: attn shape kernel=%s n_q=%u pos0=%u "
                        "first_kpos=%u n_kv=%u n_comp=%u topk=%u ring=%d "
                        "window=%u ratio=%u\n",
                skip_on ? "skip" : (tiled ? "tiled" : "dense"),
                n_q, pos0, first_kpos, n_kv, n_comp, top_k, ring ? 1 : 0,
                window, ratio);
    if (tiled)
        return ds4_vk_dispatch(p, &args, sizeof(args),
                               (n_q + 15u) / 16u, n_head, 1);
    return ds4_vk_dispatch(p, &args, sizeof(args), n_q, n_head, 1);
}

int ds4_gpu_attn_skip_stat_get(uint32_t out[2]) {
    if (!g_attn_skip_stat || !out) return 0;
    ds4_gpu_tensor_read(g_attn_skip_stat, 0, out, 2u * 4u);
    return 1;
}

void ds4_gpu_attn_skip_stat_reset(void) {
    if (!g_attn_skip_stat) return;
    ds4_gpu_tensor_fill_f32(g_attn_skip_stat, 0.0f, 2u);
}

int ds4_gpu_attention_prefill_raw_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                n_tokens,
        uint32_t                window,
        uint32_t                n_head,
        uint32_t                head_dim) {
    return ds4_vk_attn_prefill_common(
            heads, model_map, model_size, sinks_offset, q, raw_kv,
            NULL, 0, NULL, 0, NULL, 0, n_tokens, 0, 0, n_tokens, 0, window, 0,
            0, 0, n_head, head_dim, false);
}

int ds4_gpu_attention_prefill_raw_heads_range_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                q_row0,
        uint32_t                n_q,
        uint32_t                n_kv,
        uint32_t                window,
        uint32_t                n_head,
        uint32_t                head_dim) {
    /* queries are rows [q_row0, q_row0+n_q); raw keys are all n_kv rows
     * at logical positions 0..n_kv-1 (mask: k <= q_row0+q). */
    return ds4_vk_attn_prefill_common(
            heads, model_map, model_size, sinks_offset, q, raw_kv,
            NULL, 0, NULL, 0, NULL, 0, n_q, q_row0, 0, n_kv, 0, window, 0,
            0, 0, n_head, head_dim, false);
}

int ds4_gpu_attention_prefill_static_mixed_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        uint32_t                n_tokens,
        uint32_t                n_comp,
        uint32_t                window,
        uint32_t                ratio,
        uint32_t                n_head,
        uint32_t                head_dim) {
    return ds4_vk_attn_prefill_common(
            heads, model_map, model_size, sinks_offset, q, raw_kv,
            comp_kv, comp_kv_f16, NULL, 0, NULL, 0, n_tokens, 0, 0, n_tokens,
            n_comp, window, ratio, 0, 0, n_head, head_dim, false);
}

int ds4_gpu_attention_prefill_static_mixed_heads_range_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        uint32_t                q_row0,
        uint32_t                n_q,
        uint32_t                n_tokens,
        uint32_t                n_comp,
        uint32_t                window,
        uint32_t                ratio,
        uint32_t                n_head,
        uint32_t                head_dim) {
    return ds4_vk_attn_prefill_common(
            heads, model_map, model_size, sinks_offset, q, raw_kv,
            comp_kv, comp_kv_f16, NULL, 0, NULL, 0, n_q, q_row0, 0, n_tokens,
            n_comp, window, ratio, 0, 0, n_head, head_dim, false);
}

int ds4_gpu_attention_decode_raw_batch_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                n_tokens,
        uint32_t                pos0,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        uint32_t                window,
        uint32_t                n_head,
        uint32_t                head_dim) {
    /* ubatch decode: keys are the last n_raw ring slots; the ring was
     * copied in logical order when it wraps, so key k sits at
     * (raw_start+k) % raw_cap and represents position
     * first_kpos = pos0 + n_tokens - n_raw. */
    if (n_raw > pos0 + n_tokens) return 0;   /* first_kpos underflow guard */
    return ds4_vk_attn_prefill_common(
            heads, model_map, model_size, sinks_offset, q, raw_kv,
            NULL, 0, NULL, 0, NULL, 0, n_tokens, pos0, pos0 + n_tokens - n_raw,
            n_raw, 0, window, 0, raw_cap, raw_start,
            n_head, head_dim, true);
}

int ds4_gpu_attention_decode_mixed_batch_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        const ds4_gpu_tensor *comp_mask,
        uint32_t                use_comp_mask,
        uint32_t                n_tokens,
        uint32_t                pos0,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        uint32_t                n_comp,
        uint32_t                window,
        uint32_t                ratio,
        uint32_t                n_head,
        uint32_t                head_dim) {
    if (n_raw > pos0 + n_tokens) return 0;   /* first_kpos underflow guard */
    return ds4_vk_attn_prefill_common(
            heads, model_map, model_size, sinks_offset, q, raw_kv,
            comp_kv, comp_kv_f16, comp_mask, use_comp_mask, NULL, 0,
            n_tokens, pos0, pos0 + n_tokens - n_raw, n_raw, n_comp,
            window, ratio, raw_cap, raw_start, n_head, head_dim, true);
}

int ds4_gpu_attention_prefill_masked_mixed_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        const ds4_gpu_tensor *comp_mask,
        uint32_t                n_tokens,
        uint32_t                n_comp,
        uint32_t                window,
        uint32_t                ratio,
        uint32_t                n_head,
        uint32_t                head_dim) {
    /* explicit per-(token, comp-row) mask (f32, consumed f16-rounded),
     * same shape as the decode single-row comp mask. */
    return ds4_vk_attn_prefill_common(
            heads, model_map, model_size, sinks_offset, q, raw_kv,
            comp_kv, comp_kv_f16, comp_mask, 1, NULL, 0, n_tokens, 0, 0,
            n_tokens, n_comp, window, ratio, 0, 0, n_head, head_dim,
            false);
}

/* ------------------------------------------------------------------ */
/* device queries + fused matvec/expand variants                       */

int ds4_gpu_add_xdev_tensor(ds4_gpu_tensor       *out,
                             const ds4_gpu_tensor *local,
                             const ds4_gpu_tensor *remote,
                             ds4_gpu_tensor       *remote_tmp,
                             uint32_t              n) {
    (void)remote_tmp;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return ds4_gpu_add_tensor(out, local, remote, n);
}
/* ------------------------------------------------------------------ */

int ds4_gpu_matmul_q8_0_pair_tensor(
        ds4_gpu_tensor       *out0,
        ds4_gpu_tensor       *out1,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight0_offset,
        uint64_t                weight1_offset,
        uint64_t                in_dim,
        uint64_t                out0_dim,
        uint64_t                out1_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out0 || !out1 || !x || !model_map || in_dim == 0 ||
        out0_dim == 0 || out1_dim == 0 || n_tok == 0) return 0;
    if (!ds4_gpu_matmul_q8_0_tensor(out0, model_map, model_size,
                                    weight0_offset, in_dim, out0_dim, x,
                                    n_tok))
        return 0;
    return ds4_gpu_matmul_q8_0_tensor(out1, model_map, model_size,
                                      weight1_offset, in_dim, out1_dim, x,
                                      n_tok);
}

int ds4_gpu_attention_output_low_q8_tensor(
        ds4_gpu_tensor       *low,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups,
        const ds4_gpu_tensor *heads) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!low || !heads || !model_map || group_dim == 0 || rank == 0 ||
        n_groups == 0 || (group_dim % 32u) != 0 || (rank % 32u) != 0)
        return 0;
    /* out_a uses the GROUP-BLOCKED layout: group g owns rows
     * [g*rank, (g+1)*rank), each row with in_dim = group_dim. The engine's
     * non-fused fallback loops per group with a row slice, and Metal's
     * kernel_dsv4_attn_out_low_q8_0_f32 dispatches one q8_0 matvec per
     * group. The fused kernel below replaces those 8 dispatches (and their
     * 8 full memory barriers) with ONE dispatch: grid (rank, n_tokens,
     * n_groups), one wave32 per (row, token, group), same lane mapping and
     * reduction order as vk_matvec_q8_0.comp so results are bit-identical. */
    const uint64_t row_a_bytes = (group_dim / 32u) * 34u;
    const uint64_t group_bytes = rank * row_a_bytes;
    const uint64_t out_a_bytes = (uint64_t)n_groups * group_bytes;
    if (out_a_offset > model_size || out_a_bytes > model_size - out_a_offset)
        return 0;
    if (ds4_gpu_tensor_bytes(heads) <
            (uint64_t)n_groups * group_dim * 4 ||
        ds4_gpu_tensor_bytes(low) < (uint64_t)n_groups * rank * 4)
        return 0;
    typedef struct {
        uint64_t w, x, dst;
        uint32_t ne00, ne01, n_tok, n_groups, w_group_blocks,
                 x_group_floats, dst_group_floats;
    } args_t; /* 52 B */
    args_t args = { .w = ds4_vk_addr_of((const char *)model_map +
                                        out_a_offset),
                    .x = ds4_vk_addr_of(heads->ptr),
                    .dst = ds4_vk_addr_of(low->ptr),
                    .ne00 = (uint32_t)group_dim,
                    .ne01 = (uint32_t)rank,
                    .n_tok = 1u, .n_groups = n_groups,
                    .w_group_blocks = (uint32_t)(rank * (group_dim / 32u)),
                    .x_group_floats = (uint32_t)group_dim,
                    .dst_group_floats = (uint32_t)rank };
    if (!args.w || !args.x || !args.dst) return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_matvec_q8_0_groups_spv,
                                       vk_matvec_q8_0_groups_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args),
                           (uint32_t)rank, 1u, n_groups);
}

/* ---- TP-EP (Phase 6.4): attention-output k-slice + expand ---- */

typedef struct {
    uint32_t n_tok, rr, tr, family;
    uint64_t k_off, x_stride;
} ds4_q8_kslice_log_key;

static void ds4_q8_kslice_report_dispatch(uint32_t family, uint32_t n_tok,
                                          uint64_t k_off,
                                          uint64_t x_stride, uint32_t rr,
                                          uint32_t tr) {
    static ds4_q8_kslice_log_key seen[64];
    static uint32_t seen_count;
    for (uint32_t i = 0; i < seen_count; i++) {
        const ds4_q8_kslice_log_key *k = &seen[i];
        if (k->family == family && k->n_tok == n_tok && k->k_off == k_off &&
            k->x_stride == x_stride && k->rr == rr && k->tr == tr)
            return;
    }
    if (seen_count < (uint32_t)(sizeof(seen) / sizeof(seen[0]))) {
        seen[seen_count++] = (ds4_q8_kslice_log_key) {
            .n_tok = n_tok, .rr = rr, .tr = tr, .family = family,
            .k_off = k_off, .x_stride = x_stride };
    }
    const char *name = family == 0u ? "token-tiled" :
                       family == 1u ? "2x32-tiled" : "scalar";
    fprintf(stderr,
            "ds4: Q8_0 kslice dispatched %s M=%u k_off=%llu "
            "x_stride=%llu rr=%u tr=%u\n",
            name, n_tok, (unsigned long long)k_off,
            (unsigned long long)x_stride, rr, tr);
}

/* Shared Q8_0 k-window matmul host plumbing (contraction split): out =
 * W[:, k_off:k_off+k_cnt] @ x-window, i.e. each output row reads only the
 * owned k window of the weight row; the two ranks' partials SUM to the full
 * projection (the TP-EP gate combine). x may be either a packed per-token
 * window (x_stride = k_cnt, x_elem_off baked into the base) or a batch of
 * full rows where the window starts at x_elem_off of every row
 * (x_stride = full_in_dim). */
static int ds4_vk_matmul_q8_0_kslice_common(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                full_in_dim,
        uint64_t                k_off,
        uint64_t                k_cnt,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                x_elem_off,
        uint64_t                x_stride,
        uint64_t                n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map ||
        (full_in_dim & 31u) != 0 || (k_off & 31u) != 0 ||
        (k_cnt & 31u) != 0 || k_cnt == 0 || k_off > full_in_dim ||
        k_cnt > full_in_dim - k_off || full_in_dim > UINT32_MAX ||
        out_dim > UINT32_MAX || n_tok == 0 || n_tok > UINT32_MAX ||
        x_stride < k_cnt || x_stride > UINT32_MAX)
        return 0;
    const uint64_t blocks = full_in_dim / 32u;
    if (blocks > UINT64_MAX / 34u) return 0;
    const uint64_t row_bytes = blocks * 34u;
    if (out_dim > UINT64_MAX / row_bytes) return 0;
    const uint64_t weight_bytes = out_dim * row_bytes;
    if (weight_offset > model_size ||
        weight_bytes > model_size - weight_offset)
        return 0;
    if (x_elem_off > UINT64_MAX - k_cnt ||
        n_tok - 1u > (UINT64_MAX - x_elem_off - k_cnt) / x_stride)
        return 0;
    const uint64_t x_elems = (uint64_t)x_stride * (n_tok - 1u) +
                             x_elem_off + k_cnt;
    if (x_elems > UINT64_MAX / sizeof(float) ||
        ds4_gpu_tensor_bytes(x) < x_elems * sizeof(float))
        return 0;
    if (out_dim > UINT64_MAX / n_tok ||
        out_dim * n_tok > UINT64_MAX / sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < out_dim * n_tok * sizeof(float))
        return 0;
    typedef struct {
        uint64_t w, x, dst;
        uint32_t ne00, ne01, n_tok, nb_full, k_off_blocks, x_stride;
    } args_t; /* 48 B */
    args_t args = { .w = ds4_vk_addr_of((const char *)model_map +
                                        weight_offset),
                    .x = ds4_vk_addr_of((const char *)x->ptr +
                                        x_elem_off * sizeof(float)),
                    .dst = ds4_vk_addr_of(out->ptr),
                    .ne00 = (uint32_t)k_cnt,
                    .ne01 = (uint32_t)out_dim,
                    .n_tok = (uint32_t)n_tok,
                    .nb_full = (uint32_t)blocks,
                    .k_off_blocks = (uint32_t)(k_off / 32u),
                    .x_stride = (uint32_t)x_stride };
    if (!args.w || !args.x || !args.dst) return 0;
    /* P3: tiled kslice (OT-5.3-style, mirrors vk_matvec_q8_0_tiled.comp)
     * is the DEFAULT for n_tok >= 32 && out_dim >= 2, matching the full
     * matmul's tiled routing (the KSPLIT shared expert must use the fast
     * kernel; the scalar kslice was 3x ~17 ms/layer). The tiled PC adds
     * w_raw and spans 56 B. Bit-exact vs the full tiled matvec on the same
     * window (same row/token decomposition). */
    /* The QSA 6144->2560 half-window has measured 4x12 wins at its
     * M17/M33/M65/M83 compact tails. M17 otherwise falls back to scalar;
     * kernel, so admit only this exact compact geometry to the tiled path;
     * full-stride inputs and every unmeasured shape keep their current path. */
    const bool qsa_kslice_tail_4x12 =
        full_in_dim == 6144u && k_cnt == 3072u && out_dim == 2560u &&
        x_stride == k_cnt && x_elem_off == 0u &&
        (n_tok == 17u || n_tok == 33u || n_tok == 65u || n_tok == 83u);
    const char *kt_env =
        getenv("DS4_QWEN_EXPERIMENTAL_Q8_KSLICE_TOKTILE");
    const bool kt_off = kt_env && kt_env[0] &&
        (strcmp(kt_env, "0") == 0 ||
         strcasecmp(kt_env, "false") == 0 ||
         strcasecmp(kt_env, "off") == 0);
    if ((n_tok >= 32u || (qsa_kslice_tail_4x12 && !kt_off)) &&
        out_dim >= 2u &&
        (k_cnt % 32u) == 0u) {
        typedef struct {
            uint64_t w, w_raw, x, dst;
            uint32_t ne00, ne01, n_tok, nb_full, k_off_blocks, x_stride;
        } t_args_t; /* 56 B */
        t_args_t ta = { .w = args.w, .w_raw = args.w, .x = args.x,
                        .dst = args.dst, .ne00 = args.ne00,
                        .ne01 = args.ne01, .n_tok = args.n_tok,
                        .nb_full = args.nb_full,
                        .k_off_blocks = args.k_off_blocks,
                        .x_stride = args.x_stride };
        /* Audit #3 etapa 4 pendencia 1 (2026-10-10): token-tiled k-window
         * GEMM (RR rows x TR tokens per wave, weights decoded once and
         * reused by the whole token tile).  Bit-exact vs the 2x32
         * kslice-tiled below (same lane mapping, 8-term sumq order,
         * increasing-block order and subgroupAdd(32) tree); rollback
         * DS4_QWEN_EXPERIMENTAL_Q8_KSLICE_TOKTILE=0. */
        {
            if (!kt_off) {
                /* Contraction shape (k_cnt >= out_dim): rr=3/tr=16 for the
                 * QSA output [3072->2560]; small-out keeps the 5-row tile
                 * like the full toktile. */
                uint32_t rr = qsa_kslice_tail_4x12 ? 4u :
                              (out_dim < 1024u ? 5u : 3u);
                uint32_t tr = qsa_kslice_tail_4x12 ? 12u :
                    (uint32_t)(n_tok < 8u ? n_tok :
                               (n_tok < 16u ? 8u : 16u));
                const char *rr_env =
                    getenv("DS4_QWEN_Q8_KSLICE_TOKTILE_RR");
                const char *tr_env =
                    getenv("DS4_QWEN_Q8_KSLICE_TOKTILE_TR");
                if (rr_env && rr_env[0]) {
                    const long v = strtol(rr_env, NULL, 10);
                    if (v >= 1 && v <= 64) rr = (uint32_t)v;
                }
                if (tr_env && tr_env[0]) {
                    const long v = strtol(tr_env, NULL, 10);
                    if (v >= 1 && v <= 64) tr = (uint32_t)v;
                }
                VkPipeline ktp = q8_0_kslice_toktile_pipeline(tr, rr);
                if (ktp) {
                    const uint32_t gx =
                        ((uint32_t)out_dim + rr - 1u) / rr;
                    const uint32_t gy =
                        ((uint32_t)n_tok + tr - 1u) / tr;
                    if (!ds4_vk_dispatch(ktp, &ta, sizeof(ta), gx, gy, 1))
                        return 0;
                    ds4_q8_kslice_report_dispatch(0u, (uint32_t)n_tok,
                                                  k_off, x_stride, rr, tr);
                    return 1;
                }
            }
        }
        VkPipeline tp = ds4_vk_pipeline_get(vk_matvec_q8_0_kslice_tiled_spv,
                                            vk_matvec_q8_0_kslice_tiled_spv_len,
                                            NULL);
        if (!tp) return 0;
        if (!ds4_vk_dispatch(tp, &ta, sizeof(ta),
                             (uint32_t)((out_dim + 1u) / 2u),
                             (uint32_t)((n_tok + 31u) / 32u), 1))
            return 0;
        ds4_q8_kslice_report_dispatch(1u, (uint32_t)n_tok, k_off, x_stride,
                                      2u, 32u);
        return 1;
    }
    VkPipeline p = ds4_vk_pipeline_get(vk_matvec_q8_0_kslice_spv,
                                       vk_matvec_q8_0_kslice_spv_len, NULL);
    if (!p) return 0;
    if (!ds4_vk_dispatch(p, &args, sizeof(args),
                         (uint32_t)out_dim, (uint32_t)n_tok, 1))
        return 0;
    ds4_q8_kslice_report_dispatch(2u, (uint32_t)n_tok, k_off, x_stride, 1u,
                                  1u);
    return 1;
}

int ds4_gpu_matmul_q8_0_kslice_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                full_in_dim,
        uint64_t                k_off,
        uint64_t                k_cnt,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                x_elem_off) {
    /* decode path: single token, packed window (x_stride = k_cnt) */
    return ds4_vk_matmul_q8_0_kslice_common(out, model_map, model_size,
                                            weight_offset, full_in_dim,
                                            k_off, k_cnt, out_dim, x,
                                            x_elem_off, k_cnt, 1u);
}

/* P3 (AUDIT-2026-08-18 I2): batch k-window matmul for the prefill dense
 * TP out-split. out[n_tok][out_dim] rows are FULL width; each rank computes
 * its k-window partial of the contraction and the gate combine sums the
 * ranks. x is the full [n_tok][full_in_dim] row tensor; the window starts
 * at k_off of EVERY row (x_stride = full_in_dim). */
int ds4_gpu_matmul_q8_0_kslice_batch_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                full_in_dim,
        uint64_t                k_off,
        uint64_t                k_cnt,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tokens) {
    return ds4_vk_matmul_q8_0_kslice_common(out, model_map, model_size,
                                            weight_offset, full_in_dim,
                                            k_off, k_cnt, out_dim, x,
                                            k_off, full_in_dim, n_tokens);
}

int ds4_gpu_matmul_q8_0_kslice_compact_batch_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                full_in_dim,
        uint64_t                k_off,
        uint64_t                k_cnt,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tokens) {
    return ds4_vk_matmul_q8_0_kslice_common(out, model_map, model_size,
                                            weight_offset, full_in_dim,
                                            k_off, k_cnt, out_dim, x,
                                            0u, k_cnt, n_tokens);
}

int ds4_gpu_matmul_q5_k_kslice_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                full_in_dim,
        uint64_t                k_off,
        uint64_t                k_cnt,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                x_elem_off) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map || (full_in_dim & 255u) != 0u ||
        (k_off & 255u) != 0u || (k_cnt & 255u) != 0u || k_cnt == 0u ||
        k_off + k_cnt > full_in_dim || full_in_dim > UINT32_MAX ||
        out_dim > UINT32_MAX)
        return 0;
    const uint64_t blocks = full_in_dim / 256u;
    const uint64_t row_bytes = blocks * 176u;
    if (out_dim > UINT64_MAX / row_bytes ||
        weight_offset > model_size ||
        out_dim * row_bytes > model_size - weight_offset)
        return 0;
    if (x_elem_off > UINT64_MAX / sizeof(float) ||
        k_cnt > UINT64_MAX / sizeof(float) - x_elem_off ||
        ds4_gpu_tensor_bytes(x) <
            (x_elem_off + k_cnt) * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < out_dim * sizeof(float))
        return 0;
    typedef struct {
        uint64_t w, x, dst;
        uint32_t ne00, ne01, n_tok, nb_full, k_off_blocks, x_stride;
    } args_t;
    args_t args = {
        .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .x = ds4_vk_addr_of((const char *)x->ptr +
                            x_elem_off * sizeof(float)),
        .dst = ds4_vk_addr_of(out->ptr),
        .ne00 = (uint32_t)k_cnt,
        .ne01 = (uint32_t)out_dim,
        .n_tok = 1u,
        .nb_full = (uint32_t)blocks,
        .k_off_blocks = (uint32_t)(k_off / 256u),
        .x_stride = (uint32_t)k_cnt,
    };
    if (!args.w || !args.x || !args.dst) return 0;
    VkPipeline p = ds4_vk_pipeline_get_named(
        vk_matvec_q5_k_kslice_spv, vk_matvec_q5_k_kslice_spv_len,
        NULL, "q5_k_kslice");
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args), (uint32_t)out_dim, 1u,
                           1u);
}

int ds4_gpu_matmul_q5_k_q8_k_kslice_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                full_in_dim,
        uint64_t                k_off,
        uint64_t                k_cnt,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x_q8_k) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x_q8_k || !model_map || (full_in_dim & 255u) != 0u ||
        (k_off & 255u) != 0u || (k_cnt & 255u) != 0u || k_cnt == 0u ||
        k_off + k_cnt > full_in_dim || full_in_dim > UINT32_MAX ||
        out_dim > UINT32_MAX)
        return 0;
    const uint64_t blocks = full_in_dim / 256u;
    const uint64_t row_bytes = blocks * 176u;
    if (out_dim > UINT64_MAX / row_bytes ||
        weight_offset > model_size ||
        out_dim * row_bytes > model_size - weight_offset)
        return 0;
    if (blocks > UINT64_MAX / 292u ||
        blocks * 292u > ds4_gpu_tensor_bytes(x_q8_k) ||
        ds4_gpu_tensor_bytes(out) < out_dim * sizeof(float))
        return 0;
    typedef struct {
        uint64_t w, x, dst;
        uint32_t ne00, ne01, n_tok, nb_full, k_off_blocks, x_stride;
    } args_t;
    args_t args = {
        .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .x = ds4_vk_addr_of(x_q8_k->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .ne00 = (uint32_t)k_cnt,
        .ne01 = (uint32_t)out_dim,
        .n_tok = 1u,
        .nb_full = (uint32_t)blocks,
        .k_off_blocks = (uint32_t)(k_off / 256u),
        /* Unused by the shader; kept non-zero so the push-constant safety
         * check does not mistake the trailing word for a null buffer
         * reference (run-16 fault class). */
        .x_stride = (uint32_t)blocks,
    };
    if (!args.w || !args.x || !args.dst) return 0;
    /* AUDIT-2026-09-13 A1/A3: mirror the promoted production selection: the
     * rows4 packed-weight-word kernel is the default Q5_K x Q8_K operator;
     * fall back to the scalar kslice only when that family is disabled or
     * unavailable.  out_dim rows are processed four at a time by the rows4
     * variant, so the x dispatch differs. */
    const bool rows4 = qwen_vk_dot_rows4_enabled("DS4_QWEN_VULKAN_Q5_ROWS4");
    const bool bcast = rows4 && qwen_vk_matvec_v2_enabled(
        "DS4_QWEN_EXPERIMENTAL_Q5_ACTIVATION_BCAST");
    const bool packed_act = rows4 && !bcast &&
                            qwen_vk_q5_packed_act_enabled();
    const bool packed_weight_words =
        packed_act && qwen_vk_q5_packed_weight_words_enabled();
    VkPipeline p = NULL;
    if (packed_weight_words) {
        p = ds4_vk_pipeline_get_named(
            vk_matvec_q5_k_q8_k_kslice_rows4_packed_act_q5w_spv,
            vk_matvec_q5_k_q8_k_kslice_rows4_packed_act_q5w_spv_len, NULL,
            "q5_k_q8_k_kslice_rows4_packed_act_q5w");
        if (p) {
            static bool reported_kslice_q5w;
            if (!reported_kslice_q5w) {
                fprintf(stderr,
                        "ds4: Qwen Q5_K x Q8_K kslice rows4 "
                        "packed-activation + packed-weight-word path active "
                        "(TP dense split; set "
                        "DS4_QWEN_EXPERIMENTAL_Q5_PACKED_WEIGHT_WORDS=0 for "
                        "the scalar kslice fallback)\n");
                reported_kslice_q5w = true;
            }
        }
    }
    if (!p)
        p = ds4_vk_pipeline_get_named(
            vk_matvec_q5_k_q8_k_kslice_spv, vk_matvec_q5_k_q8_k_kslice_spv_len,
            NULL, "q5_k_q8_k_kslice");
    if (!p) return 0;
    const uint32_t x_groups = packed_weight_words
        ? ((uint32_t)out_dim + 3u) / 4u
        : (uint32_t)out_dim;
    return ds4_vk_dispatch(p, &args, sizeof(args), x_groups, 1u, 1u);
}

int ds4_gpu_matmul_q6_k_q8_k_kslice_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                full_in_dim,
        uint64_t                k_off,
        uint64_t                k_cnt,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x_q8_k,
        uint64_t                n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x_q8_k || !model_map || (full_in_dim & 255u) != 0u ||
        (k_off & 255u) != 0u || (k_cnt & 255u) != 0u || k_cnt == 0u ||
        k_off + k_cnt > full_in_dim || full_in_dim > UINT32_MAX ||
        out_dim > UINT32_MAX || n_tokens == 0u || n_tokens > UINT32_MAX)
        return 0;
    const uint64_t blocks = full_in_dim / 256u;
    const uint64_t row_bytes = blocks * 210u;
    if (out_dim > UINT64_MAX / row_bytes ||
        weight_offset > model_size ||
        out_dim * row_bytes > model_size - weight_offset)
        return 0;
    if (blocks > UINT64_MAX / 292u ||
        n_tokens > UINT64_MAX / (blocks * 292u) ||
        n_tokens * blocks * 292u > ds4_gpu_tensor_bytes(x_q8_k) ||
        n_tokens > UINT64_MAX / out_dim ||
        n_tokens * out_dim * sizeof(float) > ds4_gpu_tensor_bytes(out))
        return 0;
    typedef struct {
        uint64_t w, x, dst;
        uint32_t ne00, ne01, n_tok, nb_full, k_off_blocks, pad;
    } args_t;
    args_t args = {
        .w = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .x = ds4_vk_addr_of(x_q8_k->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .ne00 = (uint32_t)k_cnt,
        .ne01 = (uint32_t)out_dim,
        .n_tok = (uint32_t)n_tokens,
        .nb_full = (uint32_t)blocks,
        .k_off_blocks = (uint32_t)(k_off / 256u),
        /* Unused by the shader; kept non-zero so the push-constant safety
         * check does not mistake the trailing word for a null buffer
         * reference (run-16 fault class). */
        .pad = (uint32_t)blocks,
    };
    if (!args.w || !args.x || !args.dst) return 0;
    /* Mirror the production selection in matvec_k_q8_common: prefill
     * chunks (n_tok >= 16) run the token-tiled GEMM, which decodes each
     * weight block once per TM-token tile.  The full-window kslice variant
     * is bit-identical to the full token-tiled operator. */
    const char *tt_env = getenv("DS4_QWEN_EXPERIMENTAL_Q6_TOKTILE");
    const bool tt = !tt_env || !tt_env[0] ||
                    (strcmp(tt_env, "0") != 0 &&
                     strcasecmp(tt_env, "false") != 0 &&
                     strcasecmp(tt_env, "off") != 0);
    uint32_t tt_tm = 0;
    VkPipeline toktile = NULL;
    if (tt && n_tokens >= 16u) {
        tt_tm = n_tokens >= 64u ? 32u : 16u;
        uint32_t data = tt_tm;
        VkSpecializationMapEntry me = { .constantID = 0, .offset = 0,
                                        .size = sizeof(data) };
        VkSpecializationInfo spec = { .mapEntryCount = 1,
                                      .pMapEntries = &me,
                                      .dataSize = sizeof(data),
                                      .pData = &data };
        toktile = ds4_vk_pipeline_get_named(
            vk_matvec_q6_k_q8_k_kslice_dp4_rows4_toktile_spv,
            vk_matvec_q6_k_q8_k_kslice_dp4_rows4_toktile_spv_len, &spec,
            "q6_k_q8_k_kslice_toktile");
    }
    if (toktile) {
        static bool reported_kslice_toktile;
        if (!reported_kslice_toktile) {
            fprintf(stderr,
                    "ds4: Qwen Q6_K x Q8_K kslice token-tiled GEMM active "
                    "(tile=%u tokens, shared weight decode; TP dense split)\n",
                    tt_tm);
            reported_kslice_toktile = true;
        }
        return ds4_vk_dispatch(toktile, &args, sizeof(args),
                               ((uint32_t)out_dim + 3u) / 4u,
                               ((uint32_t)n_tokens + tt_tm - 1u) / tt_tm,
                               1u);
    }
    /* Otherwise mirror the promoted rows4 q6w direct-activation bsum
     * kernel; fall back to the scalar kslice when that family is disabled
     * or unavailable. */
    const bool rows4 = qwen_vk_dot_rows4_enabled("DS4_QWEN_VULKAN_Q6_ROWS4");
    const bool direct_act = rows4 && qwen_vk_q6_packed_act_enabled() &&
                            qwen_vk_q6_packed_weight_words_enabled() &&
                            qwen_vk_q6_direct_act_enabled();
    VkPipeline p = NULL;
    bool use_rows4 = false;
    if (direct_act) {
        p = ds4_vk_pipeline_get_named(
            vk_matvec_q6_k_q8_k_kslice_rows4_q6w_direct2_spv,
            vk_matvec_q6_k_q8_k_kslice_rows4_q6w_direct2_spv_len, NULL,
            "q6_k_q8_k_kslice_rows4_q6w_direct2");
        if (p) {
            use_rows4 = true;
            static bool reported_kslice_q6w;
            if (!reported_kslice_q6w) {
                fprintf(stderr,
                        "ds4: Qwen Q6_K x Q8_K kslice rows4 direct-activation "
                        "bsum path active (TP dense split; set "
                        "DS4_QWEN_Q6_DIRECT_ACT=0 for the scalar kslice "
                        "fallback)\n");
                reported_kslice_q6w = true;
            }
        }
    }
    if (!p)
        p = ds4_vk_pipeline_get_named(
            vk_matvec_q6_k_q8_k_kslice_spv,
            vk_matvec_q6_k_q8_k_kslice_spv_len, NULL, "q6_k_q8_k_kslice");
    if (!p) return 0;
    const uint32_t x_groups = use_rows4
        ? ((uint32_t)out_dim + 3u) / 4u
        : (uint32_t)out_dim;
    return ds4_vk_dispatch(p, &args, sizeof(args), x_groups,
                           (uint32_t)n_tokens, 1u);
}

/* AUDIT-2026-09-13 Etapa 2: in-stream F32 checksum.  `out` must hold at
 * least slot+1 records of {u64 fnv, f32 sum, f32 sumsq} (16 bytes each).
 * The dispatch is ordered in the command stream, so no host readback is
 * needed per gate; the diagnostic reads the record buffer once at teardown. */
int ds4_gpu_checksum_f32_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
                                uint32_t n, uint32_t slot, uint32_t seed) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || n == 0u) return 0;
    if (ds4_gpu_tensor_bytes(x) < (uint64_t)n * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < ((uint64_t)slot + 1u) * 16u)
        return 0;
    typedef struct {
        uint64_t x, out;
        uint32_t n, slot, seed, pad;
    } args_t;
    args_t args = {
        .x = ds4_vk_addr_of(x->ptr),
        .out = ds4_vk_addr_of(out->ptr),
        .n = n,
        .slot = slot,
        .seed = seed,
        .pad = slot + 1u,
    };
    if (!args.x || !args.out) return 0;
    VkPipeline p = ds4_vk_pipeline_get_named(
        vk_checksum_f32_spv, vk_checksum_f32_spv_len, NULL, "checksum_f32");
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args), 1u, 1u, 1u);
}

int ds4_gpu_matmul_quant_kslice_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                weight_type,
        uint64_t                full_in_dim,
        uint64_t                k_off,
        uint64_t                k_cnt,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                x_elem_off) {
    if (weight_type == 8 /* DS4_TENSOR_Q8_0 */)
        return ds4_gpu_matmul_q8_0_kslice_tensor(out, model_map, model_size,
                                                 weight_offset, full_in_dim,
                                                 k_off, k_cnt, out_dim, x,
                                                 x_elem_off);
    fprintf(stderr,
            "ds4: quant kslice matmul: unsupported weight type %u "
            "(DS4F is Q8_0; GLM quants refuse)\n", weight_type);
    return 0;
}

int ds4_gpu_attention_output_q8_tp_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *low,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                out_b_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups_total,
        uint32_t                group0,
        uint32_t                group_cnt,
        uint64_t                out_dim,
        const ds4_gpu_tensor *heads) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !low || !heads || !model_map ||
        group_dim == 0 || rank == 0 || group_cnt == 0 ||
        group0 + group_cnt > n_groups_total ||
        (group_dim % 32u) != 0 || (rank % 32u) != 0 || out_dim == 0)
        return 0;
    /* Stage 1: low = heads (this rank's groups, compact at base) times
     * out_a rows [group0, group0+group_cnt) — same dispatch as the
     * single-node low path with the weight base shifted by group0's
     * group block and n_groups = group_cnt (the owned half lands
     * compactly at low[0 .. group_cnt*rank)). */
    const uint64_t row_a_bytes = (group_dim / 32u) * 34u;
    const uint64_t a_group_bytes = rank * row_a_bytes;
    const uint64_t out_a_bytes = (uint64_t)n_groups_total * a_group_bytes;
    if (out_a_offset > model_size ||
        out_a_bytes > model_size - out_a_offset)
        return 0;
    if (ds4_gpu_tensor_bytes(heads) <
            (uint64_t)group_cnt * group_dim * 4 ||
        ds4_gpu_tensor_bytes(low) < (uint64_t)group_cnt * rank * 4 ||
        ds4_gpu_tensor_bytes(out) < out_dim * 4)
        return 0;
    typedef struct {
        uint64_t w, x, dst;
        uint32_t ne00, ne01, n_tok, n_groups, w_group_blocks,
                 x_group_floats, dst_group_floats;
    } args_t; /* 52 B */
    args_t args = { .w = ds4_vk_addr_of((const char *)model_map +
                                        out_a_offset +
                                        (uint64_t)group0 * a_group_bytes),
                    .x = ds4_vk_addr_of(heads->ptr),
                    .dst = ds4_vk_addr_of(low->ptr),
                    .ne00 = (uint32_t)group_dim,
                    .ne01 = (uint32_t)rank,
                    .n_tok = 1u, .n_groups = group_cnt,
                    .w_group_blocks = (uint32_t)(rank * (group_dim / 32u)),
                    .x_group_floats = (uint32_t)group_dim,
                    .dst_group_floats = (uint32_t)rank };
    if (!args.w || !args.x || !args.dst) return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_matvec_q8_0_groups_spv,
                                       vk_matvec_q8_0_groups_spv_len, NULL);
    if (!p) return 0;
    if (!ds4_vk_dispatch(p, &args, sizeof(args),
                         (uint32_t)rank, 1u, group_cnt))
        return 0;
    /* Stage 2: out = low times out_b's k-window [group0*rank, +group_cnt*rank)
     * — this rank's partial attention block output (the ATTN-gate slot). */
    return ds4_gpu_matmul_q8_0_kslice_tensor(out, model_map, model_size,
                                             out_b_offset,
                                             (uint64_t)n_groups_total * rank,
                                             (uint64_t)group0 * rank,
                                             (uint64_t)group_cnt * rank,
                                             out_dim, low, 0);
}

int ds4_gpu_matmul_q8_0_kslice_hc_expand_add_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *block_out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        uint64_t              in_start,
        uint64_t              in_count,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t              n_embd,
        uint32_t              n_hc) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out_hc || !block_out || !model_map || !x || !residual_hc || !split ||
        in_dim == 0 || out_dim == 0 || n_hc == 0 || out_dim != n_embd)
        return 0;
    /* This rank's k-window partial of the expand projection... */
    if (!ds4_gpu_matmul_q8_0_kslice_tensor(block_out, model_map, model_size,
                                           weight_offset, in_dim, in_start,
                                           in_count, out_dim, x, 0))
        return 0;
    /* ...summed with the peer's partial (the full block output). */
    if (block_add &&
        !ds4_gpu_add_tensor(block_out, block_out, block_add,
                            (uint32_t)out_dim))
        return 0;
    const uint64_t sb = ds4_gpu_tensor_bytes(split);
    ds4_gpu_tensor *post = ds4_gpu_tensor_view(split, (uint64_t)n_hc * 4,
                                               sb - (uint64_t)n_hc * 4);
    ds4_gpu_tensor *comb = ds4_gpu_tensor_view(split, 2ull * n_hc * 4,
                                               sb - 2ull * n_hc * 4);
    if (!post || !comb) return 0;
    const int ok = ds4_gpu_hc_expand_tensor(out_hc, block_out, residual_hc,
                                            post, comb, n_embd, n_hc);
    ds4_gpu_tensor_free(post);
    ds4_gpu_tensor_free(comb);
    return ok;
}

int ds4_gpu_matmul_q8_0_hc_expand_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *block_out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out_hc || !block_out || !model_map || !x || !residual_hc || !split ||
        in_dim == 0 || out_dim == 0 || n_hc == 0 || out_dim != n_embd)
        return 0;
    if (!ds4_gpu_matmul_q8_0_tensor(block_out, model_map, model_size,
                                    weight_offset, in_dim, out_dim, x, 1))
        return 0;
    const uint64_t sb = ds4_gpu_tensor_bytes(split);
    ds4_gpu_tensor *post = ds4_gpu_tensor_view(split, (uint64_t)n_hc * 4,
                                               sb - (uint64_t)n_hc * 4);
    ds4_gpu_tensor *comb = ds4_gpu_tensor_view(split, 2ull * n_hc * 4,
                                               sb - 2ull * n_hc * 4);
    if (!post || !comb) return 0;
    const int ok = ds4_gpu_hc_expand_tensor(out_hc, block_out, residual_hc,
                                            post, comb, n_embd, n_hc);
    ds4_gpu_tensor_free(post);
    ds4_gpu_tensor_free(comb);
    return ok;
}

/* ------------------------------------------------------------------ */
/* embeddings + raw KV ring store                                      */
/* ------------------------------------------------------------------ */

static int ds4_vk_get_rows_q8_0_impl(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *tokens,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n_vocab,
        uint32_t                n_tokens,
        uint32_t                n_embd) {
    if (!out || !tokens || !model_map || n_vocab == 0 || n_tokens == 0 ||
        n_embd == 0 || (n_embd & 31u) != 0) return 0;
    const uint32_t row_bytes = (n_embd / 32u) * 34u;
    if (weight_offset > model_size ||
        (uint64_t)n_vocab * row_bytes > model_size - weight_offset ||
        ds4_gpu_tensor_bytes(tokens) < (uint64_t)n_tokens * 4 ||
        ds4_gpu_tensor_bytes(out) < (uint64_t)n_tokens * n_embd * 4)
        return 0;
    typedef struct {
        uint64_t src0, src1, dst;
        uint32_t n_vocab, n_tokens, n_embd, src_row_bytes;
    } args_t; /* 44 B */
    args_t args = { .src0 = ds4_vk_addr_of((const char *)model_map + weight_offset),
                    .src1 = ds4_vk_addr_of(tokens->ptr),
                    .dst = ds4_vk_addr_of(out->ptr),
                    .n_vocab = n_vocab, .n_tokens = n_tokens,
                    .n_embd = n_embd, .src_row_bytes = row_bytes };
    if (!args.src0 || !args.src1 || !args.dst) return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_get_rows_q8_0_spv,
                                       vk_get_rows_q8_0_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args), n_embd / 32u, n_tokens, 1);
}

int ds4_gpu_embed_token_q8_0_tensor(
        ds4_gpu_tensor *out,
        const void       *model_map,
        uint64_t          model_size,
        uint64_t          weight_offset,
        uint32_t          n_vocab,
        uint32_t          token,
        uint32_t          n_embd) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    /* the token id must live in an imported span (kernels read it through
     * a device address): keep a persistent 4-byte tensor for it */
    if (!g_embed_token_scratch) {
        g_embed_token_scratch = ds4_gpu_tensor_alloc(4);
        if (!g_embed_token_scratch) return 0;
    }
    const int32_t tok = (int32_t)token;
    if (!ds4_gpu_tensor_write(g_embed_token_scratch, 0, &tok, 4)) return 0;
    return ds4_vk_get_rows_q8_0_impl(out, g_embed_token_scratch,
                                     model_map, model_size,
                                     weight_offset, n_vocab, 1, n_embd);
}

/* Qwen4Exp token embeddings in the real UD-Q2_K_XL model are Q5_K. The
 * generic quantized embedding entry point is shared with CUDA/Metal, so keep
 * the Vulkan implementation strict and pass the selected row directly to a
 * dedicated dequant kernel. */
typedef struct {
    uint64_t src, dst;
    uint32_t n_embd, token_blocks;
} ds4_vk_get_row_q5_k_args; /* 24 B */

int ds4_gpu_embed_token_quant_tensor(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint32_t weight_type, uint32_t n_vocab,
        uint32_t token, uint32_t n_embd) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    /* AUDIT-2026-10-06 Q04: the final Qwen target ships the token table as
     * Q8_0; the Q5_K row kernel is not the only supported layout. */
    if (weight_type == 8u /* Q8_0 */) {
        return ds4_gpu_embed_token_q8_0_tensor(out, model_map, model_size,
                                               weight_offset, n_vocab, token,
                                               n_embd);
    }
    if (!out || !model_map || weight_type != 13u || n_vocab == 0 ||
        token >= n_vocab || n_embd == 0 || (n_embd & 255u) != 0 ||
        n_embd > UINT32_MAX) return 0;
    const uint64_t row_bytes = ((uint64_t)n_embd / 256u) * 176u;
    const uint64_t rel = (uint64_t)token * row_bytes;
    const uint64_t table_bytes = (uint64_t)n_vocab * row_bytes;
    if (rel > table_bytes || row_bytes > table_bytes - rel ||
        weight_offset > model_size || table_bytes > model_size - weight_offset ||
        ds4_gpu_tensor_bytes(out) < (uint64_t)n_embd * sizeof(float)) return 0;
    ds4_vk_get_row_q5_k_args args = {
        .src = ds4_vk_addr_of((const char *)model_map + weight_offset + rel),
        .dst = ds4_vk_addr_of(out->ptr),
        .n_embd = n_embd,
        .token_blocks = n_embd / 256u,
    };
    if (!args.src || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_get_row_q5_k_spv, vk_get_row_q5_k_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           (n_embd + 255u) / 256u, 1, 1);
}

int ds4_gpu_embed_tokens_q8_0_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *tokens,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n_vocab,
        uint32_t                n_tokens,
        uint32_t                n_embd) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return ds4_vk_get_rows_q8_0_impl(out, tokens, model_map, model_size,
                                     weight_offset, n_vocab, n_tokens, n_embd);
}

static int ds4_vk_get_rows_q5_k_impl(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *tokens,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              n_vocab,
        uint32_t              n_tokens,
        uint32_t              n_embd) {
    if (!out || !tokens || !model_map || n_vocab == 0 || n_tokens == 0 ||
        n_embd == 0 || (n_embd & 255u) != 0) return 0;
    const uint64_t row_bytes = ((uint64_t)n_embd / 256u) * 176u;
    if (weight_offset > model_size ||
        (uint64_t)n_vocab > UINT64_MAX / row_bytes ||
        (uint64_t)n_vocab * row_bytes > model_size - weight_offset ||
        ds4_gpu_tensor_bytes(tokens) < (uint64_t)n_tokens * sizeof(int32_t) ||
        (uint64_t)n_tokens > UINT64_MAX / n_embd ||
        (uint64_t)n_tokens * n_embd > UINT64_MAX / sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < (uint64_t)n_tokens * n_embd * sizeof(float))
        return 0;
    typedef struct {
        uint64_t src, tokens, dst;
        uint32_t n_vocab, n_tokens, n_embd, token_blocks;
    } args_t; /* 40 B */
    args_t args = {
        .src = ds4_vk_addr_of((const char *)model_map + weight_offset),
        .tokens = ds4_vk_addr_of(tokens->ptr),
        .dst = ds4_vk_addr_of(out->ptr),
        .n_vocab = n_vocab,
        .n_tokens = n_tokens,
        .n_embd = n_embd,
        .token_blocks = n_embd / 256u,
    };
    if (!args.src || !args.tokens || !args.dst) return 0;
    VkPipeline pipeline = ds4_vk_pipeline_get(
        vk_get_rows_q5_k_spv, vk_get_rows_q5_k_spv_len, NULL);
    if (!pipeline) return 0;
    return ds4_vk_dispatch(pipeline, &args, sizeof(args),
                           n_embd / 256u, n_tokens, 1);
}

int ds4_gpu_embed_tokens_quant_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *tokens,
        const void            *model_map,
        uint64_t               model_size,
        uint64_t               weight_offset,
        uint32_t               weight_type,
        uint32_t               n_vocab,
        uint32_t               n_tokens,
        uint32_t               n_embd) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    /* Qwen4Exp's token table is Q5_K in the UD-Q2 target and Q8_0 in the
     * final Q8_0 target; other quantized layouts must not silently
     * reinterpret their rows (AUDIT-2026-10-06 Q04). */
    if (weight_type == 8u /* Q8_0 */) {
        return ds4_gpu_embed_tokens_q8_0_tensor(out, tokens, model_map,
                                                model_size, weight_offset,
                                                n_vocab, n_tokens, n_embd);
    }
    if (weight_type != 13u) return 0;
    return ds4_vk_get_rows_q5_k_impl(out, tokens, model_map, model_size,
                                     weight_offset, n_vocab, n_tokens, n_embd);
}

/* F16 embedding row gather. The DS4F token_embd is F16 in every variant
 * (Metal's embed_token_hc_tensor reads it as f16 unconditionally); the
 * q8_0 get_rows path is only for the direct embed_token_q8_0 entry. */
static int ds4_vk_get_rows_f16_impl(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *tokens,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n_vocab,
        uint32_t                n_tokens,
        uint32_t                n_embd) {
    if (!out || !tokens || !model_map || n_vocab == 0 || n_tokens == 0 ||
        n_embd == 0) return 0;
    const uint64_t row_bytes = (uint64_t)n_embd * 2;
    if (weight_offset > model_size ||
        (uint64_t)n_vocab * row_bytes > model_size - weight_offset ||
        ds4_gpu_tensor_bytes(tokens) < (uint64_t)n_tokens * 4 ||
        ds4_gpu_tensor_bytes(out) < (uint64_t)n_tokens * n_embd * 4)
        return 0;
    typedef struct {
        uint64_t src0, src1, dst;
        uint32_t n_vocab, n_tokens, n_embd, pad;
    } args_t; /* 40 B */
    args_t args = { .src0 = ds4_vk_addr_of((const char *)model_map + weight_offset),
                    .src1 = ds4_vk_addr_of(tokens->ptr),
                    .dst = ds4_vk_addr_of(out->ptr),
                    .n_vocab = n_vocab, .n_tokens = n_tokens,
                    .n_embd = n_embd };
    if (!args.src0 || !args.src1 || !args.dst) return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_get_rows_f16_spv,
                                       vk_get_rows_f16_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args),
                           (n_embd + 31u) / 32u, n_tokens, 1);
}

int ds4_gpu_embed_token_hc_tensor(
        ds4_gpu_tensor *out_hc,
        const void       *model_map,
        uint64_t          model_size,
        uint64_t          weight_offset,
        uint32_t          n_vocab,
        uint32_t          token,
        uint32_t          n_embd,
        uint32_t          n_hc) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out_hc || n_hc == 0 ||
        ds4_gpu_tensor_bytes(out_hc) < (uint64_t)n_embd * n_hc * 4)
        return 0;
    ds4_gpu_tensor *row = ds4_gpu_tensor_view(out_hc, 0, (uint64_t)n_embd * 4);
    if (!row) return 0;
    if (!g_embed_token_scratch) {
        g_embed_token_scratch = ds4_gpu_tensor_alloc(4);
        if (!g_embed_token_scratch) { ds4_gpu_tensor_free(row); return 0; }
    }
    const int32_t tok = (int32_t)token;
    if (!ds4_gpu_tensor_write(g_embed_token_scratch, 0, &tok, 4)) {
        ds4_gpu_tensor_free(row);
        return 0;
    }
    const int ok = ds4_vk_get_rows_f16_impl(row, g_embed_token_scratch,
                                            model_map, model_size,
                                            weight_offset, n_vocab, 1,
                                            n_embd) &&
                   ds4_gpu_repeat_hc_tensor(out_hc, row, n_embd, n_hc);
    ds4_gpu_tensor_free(row);
    return ok;
}

int ds4_gpu_embed_tokens_hc_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *tokens,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n_vocab,
        uint32_t                n_tokens,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out_hc || n_hc == 0 ||
        ds4_gpu_tensor_bytes(out_hc) <
            (uint64_t)n_embd * n_hc * n_tokens * 4)
        return 0;
    /* AUDIT-2026-08-23: rows was a view into out_hc's prefix (aliasing).
     * The two dispatches are in the same command buffer with only a
     * pipeline barrier between them. On RADV the barrier did not reliably
     * make the aliased writes visible for large batches, manifesting as
     * prefix-dependent non-determinism that amplifies to YouYou. Use a
     * separate scratch allocation to eliminate the alias. */
    ds4_gpu_tensor *rows = ds4_gpu_tensor_alloc((uint64_t)n_embd * n_tokens * 4);
    if (!rows) return 0;
    const int ok = ds4_vk_get_rows_f16_impl(rows, tokens, model_map,
                                            model_size, weight_offset,
                                            n_vocab, n_tokens, n_embd) &&
                   ds4_gpu_repeat_hc_rows_tensor(out_hc, rows, n_tokens,
                                                 n_embd, n_hc);
    /* AUDIT-2026-08-23 fix follow-up: the dispatch is recorded into the
     * current command buffer (or capture CB) and executes asynchronously.
     * Freeing the buffer here would be a use-after-free; retire it until
     * the timeline wait in end_commands/synchronize. Only DSpark triggers
     * this path inside a begin/end block with small n_tokens, so the
     * bug manifested exclusively with --dspark. */
    if (g_vk.cb_active || g_vk.capture_cb)
        ds4_vk_retire_tensor(rows);
    else
        ds4_gpu_tensor_free(rows);
    return ok;
}

/* AUDIT-2026-09-29 A07: fused DSpark Markov bias + argmax on the GPU.
 *
 * The CPU fallback copied the full ~0.5 MiB logits row and scanned ~35 MiB
 * of W2 per draft token.  vk_dspark_markov_argmax computes
 *   argmax_i(logits[i] + W2[i] . dequant(W1[prev]))
 * with stage 0 over n_groups WGs and a one-WG reduction, writing the
 * encoded {~index, validity} pair; the caller reads 8 bytes.  W1/W2 are
 * Q8_0 and rank is a multiple of 32 (the shader maps 8 blocks per wave,
 * so rank <= 256).  The integer Q8xQ8 product can differ from the CPU
 * path's rounding; this is an acceptance/proposal path only, never the
 * committed state. */
typedef struct {
    uint64_t logits;
    uint64_t w1_row;
    uint64_t w2;
    uint64_t scratch;
    uint64_t out_key;
    uint32_t vocab;
    uint32_t rank_blocks;
    uint32_t stage;
    uint32_t n_groups;
} ds4_vk_dspark_markov_args; /* 56 B */

static ds4_gpu_tensor *g_dspark_markov_scratch;
static uint64_t g_dspark_markov_scratch_bytes;

int ds4_gpu_dspark_markov_argmax_tensor(
        ds4_gpu_tensor       *out_idx,
        const ds4_gpu_tensor *logits_row,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                w1_offset,
        uint64_t                w2_offset,
        uint32_t                prev_token,
        uint32_t                vocab,
        uint32_t                rank) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out_idx || !logits_row || !model_map || vocab == 0 || rank == 0 ||
        (rank & 31u) != 0 || rank > 256u || prev_token >= vocab)
        return 0;
    if (ds4_gpu_tensor_bytes(logits_row) < (uint64_t)vocab * 4u ||
        ds4_gpu_tensor_bytes(out_idx) < 8u)
        return 0;
    const uint64_t rank_blocks = rank / 32u;
    const uint64_t row_bytes = rank_blocks * 34u;
    if (w1_offset > model_size ||
        (uint64_t)prev_token > (model_size - w1_offset) / row_bytes)
        return 0;
    const uint64_t w1_row_off =
        w1_offset + (uint64_t)prev_token * row_bytes;
    if (row_bytes > model_size - w1_row_off) return 0;
    const uint64_t w2_bytes = (uint64_t)vocab * row_bytes;
    if (w2_offset > model_size || w2_bytes > model_size - w2_offset)
        return 0;

    const uint32_t n_groups = 256u;
    const uint64_t scratch_bytes = (uint64_t)n_groups * 8u;
    if (!g_dspark_markov_scratch ||
        g_dspark_markov_scratch_bytes < scratch_bytes) {
        if (g_dspark_markov_scratch)
            ds4_vk_retire_tensor(g_dspark_markov_scratch);
        g_dspark_markov_scratch = ds4_gpu_tensor_alloc(scratch_bytes);
        g_dspark_markov_scratch_bytes = scratch_bytes;
        if (!g_dspark_markov_scratch) return 0;
    }
    VkPipeline p = ds4_vk_pipeline_get(vk_dspark_markov_argmax_spv,
                                       vk_dspark_markov_argmax_spv_len,
                                       NULL);
    if (!p) return 0;
    ds4_vk_dspark_markov_args a = {
        .logits = ds4_vk_addr_of(logits_row->ptr),
        .w1_row = ds4_vk_addr_of((const char *)model_map + w1_row_off),
        .w2 = ds4_vk_addr_of((const char *)model_map + w2_offset),
        .scratch = ds4_vk_addr_of(g_dspark_markov_scratch->ptr),
        .out_key = ds4_vk_addr_of(out_idx->ptr),
        .vocab = vocab,
        .rank_blocks = (uint32_t)rank_blocks,
        .stage = 0,
        .n_groups = n_groups,
    };
    if (!a.logits || !a.w1_row || !a.w2 || !a.scratch || !a.out_key)
        return 0;
    if (!ds4_vk_dispatch(p, &a, sizeof(a), n_groups, 1, 1)) return 0;
    a.stage = 1;
    return ds4_vk_dispatch(p, &a, sizeof(a), 1, 1, 1);
}

int ds4_gpu_pack_slot_rows_f32_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *slots,
        uint32_t                n_rows,
        uint32_t                width,
        uint32_t                n_slots,
        uint32_t                slot_cap) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !slots || n_rows == 0 || width == 0 || n_slots == 0 || slot_cap == 0) return 0;
    if (n_rows > slot_cap) return 0;
    const uint64_t out_need = (uint64_t)n_rows * n_slots * width * 4u;
    const uint64_t slots_need = (uint64_t)n_slots * slot_cap * width * 4u;
    if (ds4_gpu_tensor_bytes(out) < out_need || ds4_gpu_tensor_bytes(slots) < slots_need) return 0;
    /* width is n_embd (4096) for DSpark; any overflow beyond 2^32 already
     * covered by the byte checks above. */
    typedef struct { uint64_t slots, dst; uint32_t width, n_rows, n_slots, slot_cap; } args_t; /* 32 B */
    args_t args = { .slots = ds4_vk_addr_of(slots->ptr), .dst = ds4_vk_addr_of(out->ptr),
                    .width = width, .n_rows = n_rows, .n_slots = n_slots, .slot_cap = slot_cap };
    if (!args.slots || !args.dst) return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_pack_slot_rows_spv, vk_pack_slot_rows_spv_len, NULL);
    if (!p) return 0;
    const uint64_t total = (uint64_t)width * n_rows * n_slots;
    const uint32_t groups = (uint32_t)((total + 255u) / 256u);
    if (groups == 0) return 1;
    return ds4_vk_dispatch(p, &args, sizeof(args), groups, 1, 1);
}

/* DSpark non-causal attention: q attends to ALL raw KV rows (no causal
 * mask). Implemented via the existing attn_prefill_common by anchoring
 * qpos = n_raw-1 so that every kpos <= qpos. Mirrors the CPU reference
 * used in the 2026-08-19 parity (test_attn_noncausal). */
static int ds4_vk_attn_prefill_common(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        const ds4_gpu_tensor *comp_mask,
        uint32_t                use_comp_mask,
        const ds4_gpu_tensor *topk,
        uint32_t                top_k,
        uint32_t                n_q,
        uint32_t                pos0,
        uint32_t                first_kpos,
        uint32_t                n_kv,
        uint32_t                n_comp,
        uint32_t                window,
        uint32_t                ratio,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        uint32_t                n_head,
        uint32_t                head_dim,
        bool                    ring);
int ds4_gpu_attention_noncausal_raw_batch_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                n_tokens,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        uint32_t                n_head,
        uint32_t                head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !q || !raw_kv || !model_map || n_tokens == 0 || n_raw == 0 || n_head == 0 || head_dim == 0) return 0;
    if (head_dim != 512) return 0; /* validated geometry only */
    if (raw_cap == 0) raw_cap = n_raw;
    /* All keys visible: qpos = n_raw-1 .. n_raw-1+n_tokens-1, first_kpos=0. */
    const uint32_t pos0 = n_raw - 1u;
    return ds4_vk_attn_prefill_common(heads, model_map, model_size, sinks_offset,
                                      q, raw_kv, NULL, 0, NULL, 0, NULL, 0,
                                      n_tokens, pos0, 0, n_raw, 0, 0, 0,
                                      raw_cap, raw_start, n_head, head_dim, true);
}

int ds4_gpu_store_raw_kv_tensor(
        ds4_gpu_tensor       *raw_cache,
        const ds4_gpu_tensor *kv,
        uint32_t                raw_cap,
        uint32_t                row,
        uint32_t                head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!raw_cache || !kv || raw_cap == 0 || row >= raw_cap || head_dim == 0)
        return 0;
    if (ds4_gpu_tensor_bytes(kv) < (uint64_t)head_dim * 4 ||
        ds4_gpu_tensor_bytes(raw_cache) < (uint64_t)raw_cap * head_dim * 4)
        return 0;
    typedef struct {
        uint64_t kv, raw_cache;
        uint32_t raw_cap, pos0, n_tokens, head_dim;
    } args_t; /* 40 B */
    args_t args = { .kv = ds4_vk_addr_of(kv->ptr),
                    .raw_cache = ds4_vk_addr_of(raw_cache->ptr),
                    .raw_cap = raw_cap, .pos0 = row, .n_tokens = 1,
                    .head_dim = head_dim };
    if (!args.kv || !args.raw_cache) return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_store_raw_kv_spv,
                                       vk_store_raw_kv_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args),
                           (head_dim + 255u) / 256u, 1, 1);
}

int ds4_gpu_store_raw_kv_batch_tensor(
        ds4_gpu_tensor       *raw_cache,
        const ds4_gpu_tensor *kv,
        uint32_t                raw_cap,
        uint32_t                pos0,
        uint32_t                n_tokens,
        uint32_t                head_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!raw_cache || !kv || raw_cap == 0 || n_tokens == 0 || head_dim == 0)
        return 0;
    if (ds4_gpu_tensor_bytes(kv) < (uint64_t)n_tokens * head_dim * 4 ||
        ds4_gpu_tensor_bytes(raw_cache) < (uint64_t)raw_cap * head_dim * 4)
        return 0;
    typedef struct {
        uint64_t kv, raw_cache;
        uint32_t raw_cap, pos0, n_tokens, head_dim;
    } args_t; /* 40 B */
    args_t args = { .kv = ds4_vk_addr_of(kv->ptr),
                    .raw_cache = ds4_vk_addr_of(raw_cache->ptr),
                    .raw_cap = raw_cap, .pos0 = pos0, .n_tokens = n_tokens,
                    .head_dim = head_dim };
    if (!args.kv || !args.raw_cache) return 0;
    VkPipeline p = ds4_vk_pipeline_get(vk_store_raw_kv_spv,
                                       vk_store_raw_kv_spv_len, NULL);
    if (!p) return 0;
    return ds4_vk_dispatch(p, &args, sizeof(args),
                           (uint32_t)(((uint64_t)n_tokens * head_dim + 255u) /
                                      256u),
                           1, 1);
}

/* ------------------------------------------------------------------ */
/* memory report                                                       */
/* ------------------------------------------------------------------ */

void ds4_gpu_print_memory_report(const char *label) {
    if (!g_initialized) return;
    fprintf(stderr,
            "ds4: Vulkan memory report %s: imported %llu bytes across %u spans "
            "(device %s)\n",
            label ? label : "",
            (unsigned long long)ds4_vk_spans_total_bytes(),
            ds4_vk_spans_count(), g_vk.device_name);
    for (uint32_t i = 0; i < ds4_vk_spans_count(); i++) {
        const ds4_vk_span *s = ds4_vk_span_at(i);
        if (!s) continue;
        fprintf(stderr,
                "ds4:   span %u: host %p +0x%llx (0x%llx bytes) "
                "gpu 0x%llx%s\n",
                i, s->host, (unsigned long long)((uint64_t)s->host & 0xfff),
                (unsigned long long)s->bytes,
                (unsigned long long)s->addr, s->is_model ? " model" : "");
    }
}
