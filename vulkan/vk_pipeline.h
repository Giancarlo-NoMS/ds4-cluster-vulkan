#ifndef DS4_VK_PIPELINE_H
#define DS4_VK_PIPELINE_H

/* vulkan/vk_pipeline.h — minimal compute-pipeline and dispatch plumbing.
 *
 * All kernels use a single shared pipeline layout: push constants only, no
 * descriptors. Weight/activation pointers travel as VkDeviceAddress values
 * (VK_KHR_buffer_device_address) inside the push-constant struct, mirroring
 * the Metal backend's `device const T*` kernel arguments 1:1. This is what
 * makes recorded command buffers replayable (decode graphs): the addresses
 * baked at record time stay valid because tensors live in never-freed
 * imported spans.
 */

#include <stddef.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Shared layout: push-constant range [0, DS4_VK_MAX_PUSH) only. */
#define DS4_VK_MAX_PUSH 128u
VkPipelineLayout ds4_vk_pipeline_layout(void);

/* Get (or lazily create) a compute pipeline from embedded SPIR-V with the
 * given specialization info (may be NULL). */
VkPipeline ds4_vk_pipeline_get(const unsigned char *spv, size_t spv_len,
                               const VkSpecializationInfo *spec);

/* Same, with a shader name tag recorded for the OT-0.2 register dump.
 * ds4_vulkan.c #defines ds4_vk_pipeline_get to this with #spv as the tag. */
VkPipeline ds4_vk_pipeline_get_named(const unsigned char *spv, size_t spv_len,
                                     const VkSpecializationInfo *spec,
                                     const char *name);

/* Explicit-subgroup-size pipeline (R12): 32 for the Wave32 kslice family,
 * 64 for the IQ4 F32 native 64-lane rows4 operator.  The cache key
 * includes the requested size. */
VkPipeline ds4_vk_pipeline_get_subgroup(
        const unsigned char *spv, size_t spv_len,
        const VkSpecializationInfo *spec, const char *name,
        uint32_t req_size);

/* 64-lane IQ4 F32 native rows4 operator (AUDIT 2026-09-03): pipeline with
 * requiredSubgroupSize=64 (RADV picks the native subgroup size on
 * PHOENIX).  For shaders built with a 64-lane local size / full-subgroup
 * reduction. */
VkPipeline ds4_vk_pipeline_get_native_subgroup(
        const unsigned char *spv, size_t spv_len,
        const VkSpecializationInfo *spec, const char *name);

/* Wave32 kslice family (P2.5): requiredSubgroupSize=32.  The F32/Q8_0
 * kslice shaders are 32-lane-per-row kernels; they must NEVER be requested
 * through the 64-lane getter (R12). */
VkPipeline ds4_vk_pipeline_get_wave32(
        const unsigned char *spv, size_t spv_len,
        const VkSpecializationInfo *spec, const char *name);

/* OT-0.2: print VGPR/SGPR/spill statistics for every cached pipeline
 * (VK_KHR_pipeline_executable_properties; RADV exposes the stats). */
void ds4_vk_pipeline_dump_regs(void);

/* OT-0.1: probe the ACTUAL subgroup size of pipelines created through the
 * normal path (which applies requiredSubgroupSize=32). Dispatches a tiny
 * shader writing gl_SubgroupSize, waits, reads it back. Returns 0 on
 * failure. Result is cached in g_vk.pipeline_subgroup_size. */
uint32_t ds4_vk_pipeline_probe_subgroup(void);

/* Append a dispatch to the active command buffer.
 *   - begins the command buffer if needed (lazy, like Metal's encoder)
 *   - emits a HOST_WRITE -> SHADER_READ memory barrier when host writes
 *     happened since the last barrier (coherent imported memory)
 *   - pushes `push` bytes, binds the pipeline, dispatches
 * Returns nonzero on success. */
int ds4_vk_dispatch(VkPipeline pipeline,
                    const void *push, uint32_t push_bytes,
                    uint32_t gx, uint32_t gy, uint32_t gz);

/* Dispatch without the full shader->shader barrier: only for consecutive
 * dispatches with NO data dependency (disjoint writes, read-only shared
 * inputs). The host-write barrier is still emitted when the host dirtied
 * imported memory. Callers must guarantee disjointness. */
int ds4_vk_dispatch_nobarrier(VkPipeline pipeline,
                              const void *push, uint32_t push_bytes,
                              uint32_t gx, uint32_t gy, uint32_t gz);

/* Request that the next ordinary dispatch omit the shader->shader barrier.
 * The request is consumed by exactly one dispatch and is intended for a
 * caller that has proved disjoint writes/read-only shared inputs. */
void ds4_vk_request_next_dispatch_nobarrier(void);

/* Explicit full shader->shader memory barrier inside the active cb
 * (capture cb when a decode-graph island capture is in flight). */
void ds4_vk_barrier_shader(void);

/* Same barrier into an explicit target cb (used by fill/copy helpers that
 * may record into the decode-graph capture cb). */
void ds4_vk_barrier_shader_cb(VkCommandBuffer cb);

/* DS4_VK_COUNT_DISPATCHES=1: per-command-buffer dispatch/barrier stats. */
void ds4_vk_stats_reset(void);
void ds4_vk_stats_print(const char *tag);
uint64_t ds4_vk_stats_get_dispatches(void);
uint64_t ds4_vk_stats_get_barriers(void);

/* Qwen stage-tagged profiling (DS4_QWEN_PROFILE=1): push/pop a stage
 * name that is captured alongside every dispatch's GPU timestamp.
 * The string pointer must remain valid until the pop (static literals
 * from ds4.c satisfy this). */
void ds4_vk_qwen_stage_push(const char *stage);
void ds4_vk_qwen_stage_pop(void);
const char *ds4_vk_qwen_stage_current(void);
void ds4_vk_qwen_path_set(uint32_t path_id);
uint32_t ds4_vk_qwen_path_current(void);

/* Low-perturbation Qwen GPU stage markers (DS4_QWEN_GPU_PROFILE=1).
 * Unlike DS4_VK_TS these emit only begin/end markers for the coarse
 * batch_* stages, never one pair per dispatch.  Results are read after the
 * Qwen batch has completed and printed as aggregated GPU elapsed time. */
void ds4_vk_qwen_gpu_stage_mark(const char *stage, int begin);
/* P0.4: tag the next coarse report with the row shape that produced it. */
void ds4_vk_qwen_gpu_stage_set_shape(uint32_t n_tokens);
void ds4_vk_qwen_gpu_stage_report(void);
void ds4_vk_qwen_gpu_stage_cleanup(void);

/* ---- OT-0.3: per-dispatch GPU timestamps (DS4_VK_TS=1) ----
 *
 * Records vkCmdWriteTimestamp2 around every dispatch (skip captures: a
 * replayed cb would re-write the same pool slots) into a double-buffered
 * query pool, reads the pairs back when each command buffer is retired
 * (safe: the drain runs after the timeline wait), and accumulates a
 * per-pipeline histogram printed by ds4_vk_stats_print. The generation
 * check in ds4_vk_ts_accumulate skips pairs whose host record was
 * overwritten by a later stats period (prefill flushes overlap periods). */
void ds4_vk_ts_cb_take(VkCommandBuffer cb, uint32_t *first, uint32_t *n,
                       uint32_t *gen);
void ds4_vk_ts_accumulate(uint32_t first, uint32_t n, uint32_t gen);
void ds4_vk_ts_cleanup(void);

/* Minimal Qwen TP gate GPU timestamps. Unlike DS4_VK_TS, this records only
 * four markers for an explicitly audited gate (producer begin/end and merge
 * begin/end). It is inert unless DS4_QWEN_GATE_GPU_TS=1. */
enum ds4_vk_gate_gpu_point {
    DS4_VK_GATE_GPU_PRODUCER_BEGIN = 0,
    DS4_VK_GATE_GPU_PRODUCER_END = 1,
    DS4_VK_GATE_GPU_MERGE_BEGIN = 2,
    DS4_VK_GATE_GPU_MERGE_END = 3,
    DS4_VK_GATE_GPU_POINT_COUNT = 4,
};
uint32_t ds4_vk_gate_ts_begin(void);
void ds4_vk_gate_ts_mark(uint32_t id, VkCommandBuffer cb, uint32_t point);
/* R2 (AUDIT-2026-09-19 §9): exposed_ms is the GPU-timeline gap between the
 * end of the local producer and the start of the merge, i.e. the part of
 * the EP exchange that the local GPU failed to hide. */
int ds4_vk_gate_ts_read_ex(uint32_t id, double *producer_ms, double *merge_ms,
                           double *exposed_ms);
int ds4_vk_gate_ts_read(uint32_t id, double *producer_ms, double *merge_ms);
void ds4_vk_gate_ts_cleanup(void);

/* Campanha 3 (2026-09-28, decode M=1 DeepSeek): no caminho TP do decode o
 * merge de um gate NAO tem dispatch proprio — ele divide o command buffer
 * com o produtor do gate seguinte.  Para medir o idle real de GPU entre
 * batches, o engine arma o MERGE_BEGIN do gate corrente e o primeiro
 * command buffer do consumidor grava o timestamp (o inicio do batch
 * seguinte).  Inerte sem DS4_QWEN_GATE_GPU_TS; o caminho Qwen continua
 * marcando os quatro pontos explicitamente. */
void ds4_vk_gate_ts_arm_merge_begin(uint32_t id);
void ds4_vk_gate_ts_mark_merge_begin_if_armed(VkCommandBuffer cb);

/* P0 submit-gap telemetry (audit segunda onda §6 item 6 / Strix issue 2):
 * wall-clock gap between consecutive vkQueueSubmit calls on the host,
 * printed by ds4_vk_stats_print when DS4_VK_TS is set. A large mean/max
 * gap with a low GPU busy indicates CPU-side scheduling stalls between
 * command buffers. */
void ds4_vk_submit_gap_record(double now_ms);
void ds4_vk_submit_gap_reset(void);
void ds4_vk_submit_gap_print(void);

#ifdef __cplusplus
}
#endif

#endif /* DS4_VK_PIPELINE_H */
