#ifndef DS4_GPU_H
#define DS4_GPU_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * GPU Tensor and Command Lifetime.
 * =========================================================================
 *
 * Opaque device tensor used by the DS4-specific GPU executor.
 *
 * The public GPU API is tensor-resident: activations, KV state, and scratch
 * buffers stay device-owned across the whole prefill/decode command sequence.
 */
#ifndef DS4_GPU_TENSOR_DEFINED
#define DS4_GPU_TENSOR_DEFINED
typedef struct ds4_gpu_tensor ds4_gpu_tensor;
#endif

#ifndef DS4_GPU_ATTENTION_DECODE_ROW_DEFINED
#define DS4_GPU_ATTENTION_DECODE_ROW_DEFINED
#define DS4_GPU_ATTENTION_DECODE_BATCH_MAX 32u
typedef struct {
    uint64_t raw_kv;
    uint64_t comp_kv;
    uint64_t topk;
    uint32_t pos;
    uint32_t n_raw;
    uint32_t raw_cap;
    uint32_t raw_start;
    uint32_t n_comp;
    uint32_t top_k;
    uint32_t window;
    uint32_t ratio;
    uint32_t indexed;
} ds4_gpu_attention_decode_row;
#endif

/* P0 telemetry: explicit path selection result (replaces bool). */
typedef enum {
    DS4_VK_PATH_SELECTED = 0,
    DS4_VK_PATH_UNSUPPORTED_TYPE,
    DS4_VK_PATH_BAD_SHAPE,
    DS4_VK_PATH_BAD_SPAN,
    DS4_VK_PATH_NO_CAPABILITY,
    DS4_VK_PATH_PIPELINE_MISSING,
    DS4_VK_PATH_DISPATCH_FAILED,
    DS4_VK_PATH_FALLBACK, /* wrapper decided to use legacy */
    DS4_VK_PATH_COUNT
} ds4_vk_path_result;

const char *ds4_vk_path_result_str(ds4_vk_path_result r);

/* Per-family counters: attempted / selected / fallback + per-cause. */
typedef struct {
    const char *family; /* e.g. "moe_gate_fused" */
    uint64_t attempted;
    uint64_t selected;
    uint64_t fallback;
    uint64_t cause[DS4_VK_PATH_COUNT];
} ds4_vk_path_stats;

void ds4_vk_path_stats_reset(void);
void ds4_vk_path_stats_record(const char *family, ds4_vk_path_result r);
void ds4_vk_path_print_table(void); /* prints once after first token */

int ds4_gpu_init(void);
void ds4_gpu_cleanup(void);

ds4_gpu_tensor *ds4_gpu_tensor_alloc(uint64_t bytes);
ds4_gpu_tensor *ds4_gpu_tensor_alloc_managed(uint64_t bytes);
ds4_gpu_tensor *ds4_gpu_tensor_view(const ds4_gpu_tensor *base, uint64_t offset, uint64_t bytes);
void ds4_gpu_tensor_free(ds4_gpu_tensor *tensor);
uint64_t ds4_gpu_tensor_bytes(const ds4_gpu_tensor *tensor);
void *ds4_gpu_tensor_contents(ds4_gpu_tensor *tensor);
int ds4_gpu_tensor_fill_f32(ds4_gpu_tensor *tensor, float value, uint64_t count);
int ds4_gpu_tensor_write(ds4_gpu_tensor *tensor, uint64_t offset, const void *data, uint64_t bytes);
int ds4_gpu_tensor_read(const ds4_gpu_tensor *tensor, uint64_t offset, void *data, uint64_t bytes);
int ds4_gpu_tensor_copy(ds4_gpu_tensor *dst, uint64_t dst_offset,
                          const ds4_gpu_tensor *src, uint64_t src_offset,
                          uint64_t bytes);
/* Record a device-side buffer copy in the active command buffer.  Unlike
 * ds4_gpu_tensor_copy(), this does not synchronize through the host and is
 * therefore safe between dependent dispatches in a resident graph. */
int ds4_gpu_tensor_copy_device(ds4_gpu_tensor *dst, uint64_t dst_offset,
                               const ds4_gpu_tensor *src, uint64_t src_offset,
                               uint64_t bytes);
/* Row copy with independent source/destination row strides: copies
 * n_rows * row_bytes from src row i (stride src_row_stride) to dst row i
 * starting at dst_offset (stride dst_row_stride).  Used by the batched GDN
 * front-end split to place a compact rank window into the full-width row. */
int ds4_gpu_tensor_copy_rows_strided(ds4_gpu_tensor *dst,
                                     uint64_t dst_offset,
                                     uint64_t dst_row_stride,
                                     const ds4_gpu_tensor *src,
                                     uint64_t src_row_stride,
                                     uint64_t row_bytes,
                                     uint64_t n_rows);
int ds4_gpu_tensor_copy_f32_to_f16(ds4_gpu_tensor *dst, uint64_t dst_offset,
                                   const ds4_gpu_tensor *src, uint64_t src_offset,
                                   uint64_t count);
int ds4_gpu_moe_handoff_pack_tensor(
        ds4_gpu_tensor       *packed,
        const ds4_gpu_tensor *ffn_norm,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t              n_embd,
        uint32_t              n_expert);
int ds4_gpu_pack_slot_rows_f32_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *slots,
        uint32_t                n_rows,
        uint32_t                width,
        uint32_t                n_slots,
        uint32_t                slot_cap);

/* PLE selected-row staging/dequant. `row_bases` is a device tensor of
 * absolute Vulkan addresses, one per requested IQ4_NL row; this indirection
 * is required for multipart model arenas whose imported buffers are not
 * linearly adjacent. The output is contiguous F32 [n_rows][row_dim]. The
 * caller owns both tensors and must have an active command buffer. */
int ds4_gpu_qwen_ple_gather_iq4_nl_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *row_bases,
        uint32_t              n_rows,
        uint32_t              row_dim);

int ds4_gpu_begin_commands(void);
int ds4_gpu_flush_encoder(void);
int ds4_gpu_flush_commands(void);
int ds4_gpu_commands_active(void);
/* Vulkan D3 diagnostic: consume this request on the next ordinary dispatch.
 * The caller must have proved disjoint writes/read-only shared inputs. */
void ds4_gpu_dispatch_next_nobarrier(void);
#ifdef __APPLE__
int ds4_gpu_parallel_ffn_finish(void);
void ds4_gpu_parallel_ffn_abort(void);
int ds4_gpu_parallel_ffn_start(
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *shared_out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint64_t              down_offset,
        uint32_t              model_dim,
        uint32_t              shared_dim,
        const ds4_gpu_tensor *x,
        float                 clamp);
#endif
int ds4_gpu_signal_selected_readback_ready(uint64_t *event_value);
int ds4_gpu_commit_and_wait_selected_readback(uint64_t event_value, const char *label);
int ds4_gpu_wait_selected_readback_ready(uint64_t event_value, const char *label);
#ifdef DS4_ROCM_BUILD
int ds4_gpu_tensor_read_after_selected_event(const ds4_gpu_tensor *tensor,
                                             uint64_t offset,
                                             void *data,
                                             uint64_t bytes,
                                             uint64_t event_value,
                                             const char *label);
#endif
int ds4_gpu_end_commands(void);
int ds4_gpu_synchronize(void);

int ds4_gpu_set_model_map(const void *model_map, uint64_t model_size);
/* Return the device address corresponding to one byte offset in a registered
 * model map.  The address may come from a different imported span than the
 * preceding offset, so callers must not assume model-file pointers are
 * linearly addressable on Vulkan. */
uint64_t ds4_gpu_model_address(const void *model_map, uint64_t model_size,
                               uint64_t offset);
int ds4_gpu_set_model_fd(int fd);
int ds4_gpu_set_model_fd_for_map(int fd, const void *model_map);
int ds4_gpu_build_derived_artifacts(const void *model_map, uint64_t model_size,
                                    const char *model_path);
int ds4_gpu_model_range_replaced(const void *model_map, uint64_t offset,
                                 uint64_t bytes);
int ds4_gpu_set_model_map_range(const void *model_map, uint64_t model_size, uint64_t map_offset, uint64_t map_size, uint64_t max_tensor_bytes);
int ds4_gpu_set_model_map_spans(const void *model_map, uint64_t model_size, const uint64_t *offsets, const uint64_t *sizes, uint32_t count, uint64_t max_tensor_bytes);
/* P04: register a rank-pack with the Vulkan address table by copying its
 * blobs into the driver-allocated model arena (the same mechanism the
 * GGUF arena uses: RADV cannot pin file-backed mappings, so a direct
 * host import of the pack mmap is impossible).  offsets/sizes are the
 * pack-file ranges; the copy is keyed by (pack_map, pack_size).  The
 * arena lives until Vulkan shutdown; the pack mmap itself stays owned by
 * the loader. */
int ds4_gpu_qwen_pack_arena_import(const void *pack_map, uint64_t pack_size,
                                   const uint64_t *offsets,
                                   const uint64_t *sizes, uint32_t count);
/* P04: register an arbitrary host range (e.g. a rank-pack mmap blob) with
 * the Vulkan address table so BDA-based kernels can read it.  The range
 * must stay alive until the matching release.  Returns 1 on success. */
int ds4_gpu_qwen_pack_span_import(void *host, uint64_t bytes);
void ds4_gpu_qwen_pack_span_release(void *host);
int ds4_gpu_cache_model_range(const void *model_map, uint64_t model_size, uint64_t offset, uint64_t bytes, const char *label);
int ds4_gpu_cache_q8_f16_range(const void *model_map, uint64_t model_size, uint64_t offset, uint64_t bytes, uint64_t in_dim, uint64_t out_dim, const char *label);
int ds4_gpu_q8_cache_suppressed(void);
void ds4_gpu_set_q8_cache_suppressed(int suppressed);
#ifdef DS4_ROCM_BUILD
void ds4_gpu_release_q8_f16_cache(void);
#endif

/* Model-file ranges assigned to CUDA devices by the multi-GPU placement
 * planner. Metal keeps these declarations for the shared engine interface. */
#ifndef DS4_MAX_GPUS
#define DS4_MAX_GPUS 16
#endif
typedef struct {
    uint64_t source_offset;
    uint64_t bytes;
    int target_device;
} ds4_tensor_range;

int ds4_gpu_device_cache_tensors(int device_id,
                                 const ds4_tensor_range *ranges,
                                 int n_ranges);
int ds4_gpu_register_support_map(const void *map, uint64_t size, uint64_t bias);
int ds4_gpu_device_cache_support_tensors(int device_id,
                                         int entry_device_id,
                                         const ds4_tensor_range *ranges,
                                         int n_ranges,
                                         int from_main_map);
uint64_t ds4_gpu_tier_free_vram(int logical_tier);
int ds4_gpu_lookup_cache(uint64_t source_offset, uint64_t bytes,
                         int *out_device_id, void **out_device_ptr);
int ds4_gpu_lookup_cache_device(uint64_t source_offset, uint64_t bytes);

int ds4_gpu_pro_q4_expert_table_auto_available(void);
int ds4_gpu_preload_q4_expert_tables(const void *model_map, uint64_t model_size,
                                     uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset,
                                     uint64_t gate_expert_bytes, uint64_t down_expert_bytes,
                                     uint32_t n_total_expert);
int ds4_gpu_should_use_managed_kv_cache(uint64_t kv_cache_bytes, uint64_t context_bytes);
void ds4_gpu_set_quality(bool quality);
void ds4_gpu_set_glm_model(bool enabled);
void ds4_gpu_set_ssd_streaming(bool enabled);
void ds4_gpu_set_glm_streaming_prefill_full_layer(bool enabled);
#ifdef __APPLE__
int ds4_gpu_device_is_pre_m5_apple_silicon(void);
int ds4_gpu_device_is_m5_apple_silicon(void);
int ds4_gpu_set_decode_pipeline_fast_lookup(int enabled);
/* Strict test oracle for the fixed decode mul_mv pipeline lookup cache. */
int ds4_gpu_test_decode_pipeline_fast_lookup(void);
/* Strict test oracle for the extended decode mul_mv_ext (nsg + nxpsg) cache. */
int ds4_gpu_test_decode_pipeline_fast_lookup_ext(void);
/* Strict test oracle for the generated resident-prefill MXFP4 half LUT. */
int ds4_gpu_test_mxfp4_down_half_lut(uint16_t *legacy_bits,
                                     uint16_t *lut_bits);
enum {
    DS4_GPU_TEST_MXFP4_PAIR_TAIL_CULL = 1u << 0,
    DS4_GPU_TEST_MXFP4_PAIR_COMPACT_TILE = 1u << 1,
    DS4_GPU_TEST_MXFP4_MAP_SCATTER = 1u << 2,
    DS4_GPU_TEST_MXFP4_DOWN_TAIL_CULL = 1u << 3,
    DS4_GPU_TEST_MXFP4_DOWN_HALF_LUT = 1u << 4,
    DS4_GPU_TEST_OUTPUT_HC_WEIGHTS4 = 1u << 5,
    DS4_GPU_TEST_HC_RMS_SCALE_PROJ = 1u << 6,
};
void ds4_gpu_test_set_flags(uint32_t flags);
void ds4_gpu_release_zero_prefix_prefill_mask_cache(void);
#else
static inline int ds4_gpu_device_is_pre_m5_apple_silicon(void) { return 0; }
static inline int ds4_gpu_device_is_m5_apple_silicon(void) { return 0; }
#endif
void ds4_gpu_set_streaming_expert_cache_budget(uint32_t experts);
void ds4_gpu_set_streaming_expert_cache_expert_bytes(uint64_t bytes);
uint64_t ds4_gpu_recommended_working_set_size(void);
uint32_t ds4_gpu_stream_expert_cache_configured_count(void);
uint32_t ds4_gpu_stream_expert_cache_current_count(void);
typedef struct ds4_gpu_stream_expert_table {
    const void *model_map;
    uint64_t    model_size;
    uint32_t    layer;
    uint32_t    n_total_expert;
    uint64_t    gate_offset;
    uint64_t    up_offset;
    uint64_t    down_offset;
    uint64_t    gate_expert_bytes;
    uint64_t    down_expert_bytes;
} ds4_gpu_stream_expert_table;
/* Reset only the prompt-local eviction heuristic.  The resident SSD expert
 * cache itself is intentionally kept warm across sessions. */
void ds4_gpu_stream_expert_cache_reset_route_hotness(void);
void ds4_gpu_stream_expert_cache_release_resident(void);
uint32_t ds4_gpu_stream_expert_cache_budget_for_expert_size(
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes);
int ds4_gpu_stream_expert_cache_seed_selected(
        const ds4_gpu_stream_expert_table *table,
        const int32_t                     *selected_ids,
        uint32_t                           n_selected);
int ds4_gpu_stream_expert_cache_begin_selected_load(
        const ds4_gpu_stream_expert_table *table,
        const int32_t                     *selected_ids,
        uint32_t                           n_selected);
int ds4_gpu_glm_stream_expert_cache_begin_selected_load_tensor(
        const ds4_gpu_stream_expert_table *table,
        const ds4_gpu_tensor              *selected,
        uint32_t                           n_selected);
#ifdef __APPLE__
/* The async selected-load worker registers itself so Metal cache paths never
 * wait on command buffers from that thread (they fail the load instead and
 * the caller retries synchronously). */
void ds4_gpu_stream_expert_cache_note_service_thread(void);
#endif
#if defined(DS4_ROCM_BUILD) || (!defined(DS4_NO_GPU) && !defined(__APPLE__))
int ds4_gpu_stream_expert_cache_prepare_selected_batch(
        const ds4_gpu_stream_expert_table *table,
        const int32_t                     *selected_ids,
        uint32_t                           n_tokens,
        uint32_t                           n_selected);
#endif
#ifdef DS4_ROCM_BUILD
int ds4_gpu_stream_expert_cache_load_layer(
        const ds4_gpu_stream_expert_table *table);
int ds4_gpu_stream_expert_cache_seed_from_layer_selected(
        const ds4_gpu_stream_expert_table *table,
        const ds4_gpu_tensor             *selected,
        uint32_t                          n_tokens,
        uint32_t                          n_seed_tokens,
        uint32_t                          n_selected);
int ds4_gpu_stream_expert_cache_finish_pending_batch(void);
int ds4_gpu_stream_expert_cache_release_layer_cache(void);
#endif
int ds4_gpu_stream_expert_cache_seed_experts(
        const ds4_gpu_stream_expert_table *table,
        const int32_t                     *expert_ids,
        const uint32_t                    *expert_priorities,
        uint32_t                           n_experts);
#ifdef __APPLE__
/* Seed from mapped weights with blits appended to the active command buffer. */
int ds4_gpu_stream_expert_cache_seed_experts_gpu_copy(
        const ds4_gpu_stream_expert_table *table,
        const int32_t                     *expert_ids,
        const uint32_t                    *expert_priorities,
        uint32_t                           n_experts);
#endif
void ds4_gpu_print_memory_report(const char *label);

/* Tensor-parallel per-layer gates (Metal only).  The encoder calls
 * ds4_gpu_tp_gate_encode() right after the kernels that produce a partial
 * block output in the TP slab: it closes the current encoder, makes the GPU
 * signal a shared event, queues the exchange on a service thread, and makes
 * the GPU wait for the CPU-signaled release before the combine kernel runs.
 * Sequence values are assigned internally and increase monotonically; both
 * ranks encode the identical gate sequence so values pair up by
 * construction.  The exchange callback runs on the service thread and must
 * return nonzero on success. */
typedef int (*ds4_gpu_tp_exchange_fn)(void *ud, uint32_t layer, uint32_t gate, uint64_t seq);
/* Allocate the TP gate transport slab. Backends whose tensor_alloc memory
 * is not NIC-registerable (Vulkan: driver-allocated TTM pages are rejected
 * by ibv_reg_mr with EFAULT — Phase 6.0 probe) allocate host anon memory
 * imported via the userptr path so the GPU and the NIC share the same
 * physical pages. Metal keeps its shared-buffer path. */
ds4_gpu_tensor *ds4_gpu_tp_slab_alloc(uint64_t bytes);
/* Configurable expert split for the two-way TP: rank 0 (leader) owns the
 * lower leader_percent% of expert ids, rank 1 the remainder. 0 = backend
 * default (50/50). Both ranks must configure the same value (validated in
 * the tp hello). Call before ds4_gpu_tp_init. */
void ds4_gpu_tp_set_expert_split(int leader_percent);
/* Query the rank-local contiguous expert range selected by the active
 * two-way TP-EP service.  Expert ids returned by the router remain global;
 * Qwen's BDA tables rebase only the local kernel view. */
void ds4_gpu_tp_get_expert_range(uint32_t n_total_experts,
                                 uint32_t *first_expert,
                                 uint32_t *n_expert);
/* True after ds4_gpu_tp_init() and before shutdown.  Qwen uses this to keep
 * router decisions host-visible when a rank must remap global expert ids. */
int ds4_gpu_tp_is_active(void);
/* Active rank of the two-way TP split (0 when TP is not bound). */
int ds4_gpu_tp_rank(void);
/* Metadata captured with the next queued gate.  The service thread exposes
 * the metadata of the request currently being exchanged to the transport
 * callback; this keeps route/session identity tied to the request even when
 * more than one gate is queued. */
void ds4_gpu_tp_set_gate_metadata(uint64_t route_digest,
                                  uint64_t proposal_id);
uint64_t ds4_gpu_tp_gate_route_digest(void);
uint64_t ds4_gpu_tp_gate_proposal_id(void);
/* Bind one rank of the two-way split. slab is the transport slab tensor and
 * gpu_flags_off is the offset of its GPU-written gate-ready flag words. */
int ds4_gpu_tp_init(uint32_t rank,
                    ds4_gpu_tensor *slab, uint64_t gpu_flags_off,
                    ds4_gpu_tp_exchange_fn fn, void *ud);
void ds4_gpu_tp_shutdown(void);
/* Multi-session TP reuses slab slots across several encoded graph tapes.
 * Shared-event arrival is required in that mode to make each partial vector
 * CPU-visible before the transport thread reads it. */
void ds4_gpu_tp_set_session_batch_mode(int enabled);
/* The coordinator-only DSpark support model does not participate in TP.
 * Suspend ownership only while encoding it; base-model verification remains
 * split across both ranks. */
void ds4_gpu_tp_suspend_expert_sharding(int suspend);
int ds4_gpu_tp_gate_encode(uint32_t layer, uint32_t gate);
/* Verify-block batch gates: one exchange per layer moving `rows` partial
 * rows at once (speculative verify).  The callback runs on the gate service
 * thread with the same ud as the row-gate exchange fn. */
typedef int (*ds4_gpu_tp_batch_exchange_fn)(void *ud, uint32_t layer,
                                            uint32_t rows, uint64_t seq);
void ds4_gpu_tp_set_batch_exchange(ds4_gpu_tp_batch_exchange_fn fn);
int ds4_gpu_tp_batch_gate_encode(uint32_t layer, uint32_t rows);
/* Prefill batch gates: the service thread exchanges `bytes` between two
 * CPU-visible bounce tensors directly (payloads far beyond slab slots). */
typedef int (*ds4_gpu_tp_big_exchange_fn)(void *ud, uint32_t layer,
                                          uint64_t seq, const void *out,
                                          void *in, uint64_t bytes);
void ds4_gpu_tp_set_big_exchange(ds4_gpu_tp_big_exchange_fn fn);
int ds4_gpu_tp_big_gate_encode(uint32_t layer, uint32_t rows,
                               const ds4_gpu_tensor *out_t,
                               ds4_gpu_tensor *in_t,
                               uint64_t bytes);
/* Split big gate: kick publishes the GPU arrival marker (batch shared
 * event, whose completion semantics make the bounce payload visible to
 * the exchange thread) and queues the exchange, returning the gate seq
 * (0 on failure); wait encodes the release.  Multiple kicks may be in
 * flight; waiting on the last seq covers all earlier kicks (monotonic
 * release event, in-order service thread). */
uint64_t ds4_gpu_tp_big_gate_kick(uint32_t layer, uint32_t rows,
                                  const ds4_gpu_tensor *out_t,
                                  ds4_gpu_tensor *in_t,
                                  uint64_t bytes);
/* Big gate with an explicit gate id (B5): the prefill ATTENTION gate
 * (tp_row_split_attn) and the FFN gate of the same layer must publish
 * arrivals to distinct slab slots (layer*2+gate) or a spin-bound exit
 * lets one gate's arrival clobber the other's. The gate-less variants
 * above are wrappers with gate = DS4_TP_GATE_FFN. */
uint64_t ds4_gpu_tp_big_gate_kick_ex(uint32_t layer, uint32_t gate,
                                     uint32_t rows,
                                     const ds4_gpu_tensor *out_t,
                                     ds4_gpu_tensor *in_t,
                                     uint64_t bytes);
int ds4_gpu_tp_big_gate_encode_ex(uint32_t layer, uint32_t gate,
                                  uint32_t rows,
                                  const ds4_gpu_tensor *out_t,
                                  ds4_gpu_tensor *in_t,
                                  uint64_t bytes);
int ds4_gpu_tp_big_gate_wait(uint64_t seq);

/* Minimal second-pass TP-EP gate-boundary audit.  This is deliberately an
 * opt-in diagnostic surface: DS4_QWEN_GATE_AUDIT=1 allocates one record for
 * the active Qwen exchange and prints the T0..T20 boundary plus Vulkan/RDMA
 * call counters when the merge submit has completed.  It is inert unless
 * the environment variable is present and has no production semantic
 * effect.  The transport file uses the same marks from its service thread;
 * the names are kept here so the two sides cannot drift. */
typedef enum ds4_tp_audit_phase {
    DS4_TP_AUDIT_T0_ENTER = 0,
    DS4_TP_AUDIT_T1_PRODUCER_END,
    DS4_TP_AUDIT_T2_PRODUCER_SUBMIT_BEGIN,
    DS4_TP_AUDIT_T3_PRODUCER_SUBMIT_RETURN,
    DS4_TP_AUDIT_T4_PRODUCER_WAIT_BEGIN,
    DS4_TP_AUDIT_T5_PRODUCER_COMPLETE,
    DS4_TP_AUDIT_T6_SOURCE_VISIBLE,
    DS4_TP_AUDIT_T7_TRANSPORT_PREPARE,
    DS4_TP_AUDIT_T8_TRANSPORT_POST,
    DS4_TP_AUDIT_T9_TRANSPORT_LOCAL_COMPLETE,
    DS4_TP_AUDIT_T10_PEER_COMPLETE,
    DS4_TP_AUDIT_T11_REMOTE_READY,
    DS4_TP_AUDIT_T12_MERGE_BEGIN,
    DS4_TP_AUDIT_T13_MERGE_RECORDED,
    DS4_TP_AUDIT_T14_MERGE_SUBMIT_BEGIN,
    DS4_TP_AUDIT_T15_MERGE_SUBMIT_RETURN,
    DS4_TP_AUDIT_T16_MERGE_WAIT_BEGIN,
    DS4_TP_AUDIT_T17_MERGE_COMPLETE,
    DS4_TP_AUDIT_T18_NEXT_CMD_READY,
    DS4_TP_AUDIT_T19_NEXT_WORK_SUBMITTED,
    DS4_TP_AUDIT_T20_EXIT,
    /* Phase 1b (E4d, 2026-09-17): sub-phases of the Qwen fast-ring gate.
     * T8/T9/T10 keep their historical meaning (post begin / post return /
     * peer recv complete); the entries below split the verbs+CQ+copy-out
     * block that T5->T11 hid.  Explicit values keep the transport file
     * (which stays GPU-free and repeats these numbers) in sync. */
    DS4_TP_AUDIT_T9B_SEND_CQ = 21,
    DS4_TP_AUDIT_T10B_COPY_OUT_DONE = 22,
    DS4_TP_AUDIT_T11A_RELEASE_SIGNAL = 23,
    /* Phase 1b pass 2: split the T7->T8 staging block (the largest measured
     * sub-phase) into fast-entry / recv-ring-ready / tx-stage-ready. */
    DS4_TP_AUDIT_T7A_FAST_ENTRY = 24,
    DS4_TP_AUDIT_T7B_RING_READY = 25,
    DS4_TP_AUDIT_T7C_STAGE_READY = 26,
    /* The transport-audit fprintf itself runs between copy-out and the
     * release signal, i.e. inside the exposed T5->T11 window.  This mark
     * closes the print so the production transport can be separated from
     * the diagnostic print. */
    DS4_TP_AUDIT_T10C_IO_PRINT_DONE = 27,
    DS4_TP_AUDIT_PHASE_COUNT
} ds4_tp_audit_phase;
void ds4_gpu_tp_audit_begin(uint32_t layer, uint32_t gate,
                            uint32_t rows, uint64_t bytes);
void ds4_gpu_tp_audit_mark(ds4_tp_audit_phase phase);
/* Exact-timestamp variant: the fast-ring poll loop observes the send and
 * receive completions inside one poll batch, so the mark is stamped with
 * the poll timestamp instead of the (later) loop-exit time.  Same
 * TLS/current-record selection as ds4_gpu_tp_audit_mark. */
void ds4_gpu_tp_audit_mark_at(ds4_tp_audit_phase phase, double ms);
void ds4_gpu_tp_audit_finish(int ok);
/* Campanha 3 (decode M=1 DeepSeek): arma o MERGE_BEGIN do record corrente
 * para o primeiro command buffer do consumidor (o merge divide o CB com o
 * produtor do gate seguinte).  Inerte sem DS4_QWEN_GATE_GPU_TS. */
void ds4_gpu_tp_audit_arm_merge_begin(void);
int ds4_gpu_tp_audit_enabled(void);
/* Minimal GPU marker hook used by the Qwen-only gate-boundary audit.  The
 * point values are defined by vulkan/vk_pipeline.h; non-Vulkan backends keep
 * this as a no-op through their weak/stub surface. */
void ds4_gpu_tp_audit_gpu_prepare(void);
void ds4_gpu_tp_audit_gpu_mark_prepared(uint32_t point);
void ds4_gpu_tp_audit_gpu_mark(uint32_t point);
/* Internal Vulkan setup hook used only to attribute API-call time to the
 * active record.  Backends that do not expose Vulkan provide a no-op stub. */
void ds4_gpu_tp_audit_vk_op(const char *op, double elapsed_ms);
/* R2 (AUDIT-2026-09-19 §9): cumulative partition of the audited EP gates.
 * The counters accumulate when the gate audit is enabled
 * (DS4_QWEN_GATE_AUDIT=1 or DS4_QWEN_GATE_GPU_TS=1) and are read by the
 * MTP verify transaction to publish where the exchange time goes:
 *   local  = gpu_producer_ms + gpu_merge_ms   (local GPU work)
 *   hidden = gpu_exposed_ms                  (GPU idle waiting for release)
 *   host   = phase_ms[] deltas               (service-thread transport,
 *                                             arrival wait, peer wait)
 * The summary is cumulative; reset before a measured window. */
typedef struct ds4_tp_audit_summary {
    uint64_t gates;
    uint64_t gpu_ts_valid;
    double phase_ms[DS4_TP_AUDIT_PHASE_COUNT];
    double engine_rec_ms;   /* T0->T1 producer record + vkEndCommandBuffer */
    double submit_ms;       /* T2->T3 kick submit */
    double queue_ms;        /* T3->T4 engine queued ahead of the service */
    double arrival_ms;      /* T4->T5 service waits for the local producer */
    double transport_ms;    /* T7->T11 whole service exchange */
    double staging_ms;      /* T7A->T7C fast-ring copy, else T7->T8 */
    double post_ms;         /* T8->T9 RDMA/TCP post */
    double peer_ms;         /* T9B->T10 fast peer recv, else T9->T10 */
    double copy_ms;         /* T10->T10B peer payload copy-out */
    double release_ms;      /* T11->T11A release signal */
    double gpu_producer_ms; /* PRODUCER_END - PRODUCER_BEGIN */
    double gpu_merge_ms;    /* MERGE_END - MERGE_BEGIN */
    double gpu_exposed_ms;  /* MERGE_BEGIN - PRODUCER_END (GPU idle) */
} ds4_tp_audit_summary;
void ds4_gpu_tp_audit_summary_reset(void);
void ds4_gpu_tp_audit_summary_get(ds4_tp_audit_summary *out);
void ds4_gpu_tp_audit_summary_flush(void);
/* Pause/resume the DVFS keep-alive around work that keeps the GPU busy.
 * No-op when TP is not bound. */
void ds4_gpu_tp_keepalive_pause(int paused);
/* Split attention heads across the two TP ranks in the GLM batch-prefill
 * attention kernels (qk-low, attention-lora, value-project). The caller
 * zeroes the unowned head range of the heads buffer and combines the
 * attn-output partials over the TP big-gate exchange. */
void ds4_gpu_tp_set_attn_head_split(int enabled);
/* Skip the whole-file model residency set (TP sharding: only the
 * owned ranges are warmed; the rest must never be paged in). Call before
 * the model is mapped. */
void ds4_gpu_model_residency_skip(int skip);
/* Nonzero after any gate exchange failed; the eval must abort. */
int ds4_gpu_tp_failed(void);

/* Tensor-parallel sliced projections (Metal decode path only).
 *
 * ds4_gpu_matmul_q8_0_kslice_tensor computes a k-range partial matvec:
 * out[out_dim] = W[:, k_off : k_off + k_cnt] @ x[x_elem_off : +k_cnt] where
 * W rows span full_in_dim quantized Q8_0 elements.  k offsets/counts must be
 * multiples of 32 (Q8_0 block).  Partial results from both ranks sum to the
 * full projection.
 *
 * ds4_gpu_attention_output_q8_tp_tensor is the group-sliced attention output
 * pair: low projection for groups [group0, group0+group_cnt) plus the
 * matching k-slice of the expand projection, producing this rank's partial
 * attention block output (n_tokens == 1 only). */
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
        uint64_t                x_elem_off);
/* Q5_K k-window single-token matvec (TP dense split: QSA attn_output).
 * out[out_dim] = W[:, k_off:k_off+k_cnt] @ x[k_off:k_off+k_cnt], with x a
 * single F32 row of full_in_dim elements.  k offsets/counts are multiples
 * of 256 (one Q5_K super-block); the two ranks' partials sum to the full
 * projection. */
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
        uint64_t                x_elem_off);
/* Q5_K x Q8_K k-window single-token matvec (production operator for the TP
 * dense split; AUDIT-2026-09-13 A1).  x is the FULL Q8_K activation row of
 * full_in_dim elements (canonical 292-byte block_q8_K layout), quantized
 * identically on both ranks; the window reads whole 256-value super-blocks
 * [k_off, k_off+k_cnt) of both the weight row and the activation row.  The
 * two ranks' partials SUM to the full Q5_K x Q8_K projection (fp
 * re-association only).  k_off/k_cnt must be multiples of 256. */
int ds4_gpu_matmul_q5_k_q8_k_kslice_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                full_in_dim,
        uint64_t                k_off,
        uint64_t                k_cnt,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x_q8_k);
/* Q6_K x Q8_K k-window batched matvec (production operator for the TP dense
 * split of the GDN ssm_out projection).  x_q8_k holds n_tokens full Q8_K
 * activation rows of full_in_dim elements (canonical 292-byte block_q8_K
 * layout), quantized identically on both ranks; the window reads whole
 * 256-value super-blocks [k_off, k_off+k_cnt) of both the weight rows and
 * the activation rows.  The two ranks' partials SUM to the full projection
 * (fp re-association only).  k_off/k_cnt must be multiples of 256. */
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
        uint64_t                n_tokens);
/* AUDIT-2026-09-13 Etapa 2: deterministic in-stream F32 checksum.  Writes a
 * 16-byte record {u64 fnv, f32 sum, f32 sumsq} at `slot`; the dispatch is
 * ordered in the command stream (no host readback per gate). */
int ds4_gpu_checksum_f32_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        uint32_t                n,
        uint32_t                slot,
        uint32_t                seed);
/* P3 (AUDIT-2026-08-18 I2): batch k-window matmul for prefill dense TP
 * out-split. Computes out[n_tok][out_dim] with the contraction split:
 * out = W[:, k_off:k_off+k_cnt] @ x[:, k_off:k_off+k_cnt] (x is the full
 * [n_tok][full_in_dim] row tensor; the window starts at k_off of every
 * row). The two ranks' partials SUM to the full projection at the gate
 * combine. k offsets/counts are multiples of 32. */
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
        uint64_t                n_tokens);
/* Compact-activation kslice batch: each input row carries only the owned
 * contiguous K window (x_stride = k_cnt, x_elem_off = 0) while the weight
 * rows keep the full_in_dim stride: out = W[:, k_off:k_off+k_cnt] @
 * x_compact.  Used by the TP shared-expert split, where gate/up produce
 * exactly the owned intermediate columns. */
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
        uint64_t                n_tokens);
/* CUDA multi-row variant. Each input row contains only the owned contiguous
 * K slice, while each output row spans the full projection width. */
int ds4_gpu_matmul_q8_0_kslice_rows_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              full_in_dim,
        uint64_t              out_dim,
        uint64_t              k_off,
        uint64_t              k_cnt,
        const ds4_gpu_tensor *x,
        uint64_t              n_rows);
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
        uint64_t                x_elem_off);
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
        const ds4_gpu_tensor *heads);

/* =========================================================================
 * Embeddings and Indexer Helpers.
 * =========================================================================
 *
 * These kernels seed HC state from token embeddings and implement the ratio-4
 * compressed-attention indexer that chooses visible compressed rows.
 */

int ds4_gpu_embed_token_hc_tensor(
        ds4_gpu_tensor *out_hc,
        const void       *model_map,
        uint64_t          model_size,
        uint64_t          weight_offset,
        uint32_t          n_vocab,
        uint32_t          token,
        uint32_t          n_embd,
        uint32_t          n_hc);

int ds4_gpu_embed_tokens_hc_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *tokens,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n_vocab,
        uint32_t                n_tokens,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_embed_token_q8_0_tensor(
        ds4_gpu_tensor *out,
        const void       *model_map,
        uint64_t          model_size,
        uint64_t          weight_offset,
        uint32_t          n_vocab,
        uint32_t          token,
        uint32_t          n_embd);

int ds4_gpu_embed_tokens_q8_0_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *tokens,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n_vocab,
        uint32_t                n_tokens,
        uint32_t                n_embd);

int ds4_gpu_embed_token_quant_tensor(
        ds4_gpu_tensor *out,
        const void       *model_map,
        uint64_t          model_size,
        uint64_t          weight_offset,
        uint32_t          weight_type,
        uint32_t          n_vocab,
        uint32_t          token,
        uint32_t          n_embd);

int ds4_gpu_embed_tokens_quant_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *tokens,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                weight_type,
        uint32_t                n_vocab,
        uint32_t                n_tokens,
        uint32_t                n_embd);

/* Qwen4Exp token-major HC/PLE elementwise stages. */
int ds4_gpu_qwen_hc_reduce_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *norm,
        const ds4_gpu_tensor *up,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              n_tokens);

int ds4_gpu_qwen_hc_combine_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *residual,
        const ds4_gpu_tensor *block,
        const ds4_gpu_tensor *inject,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              n_tokens);

int ds4_gpu_qwen_sigmoid_scale_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *value,
        const ds4_gpu_tensor *scalar,
        uint32_t              n,
        uint32_t              n_tokens);

int ds4_gpu_qwen_ple_gate_mix_rows_tensor(
        ds4_gpu_tensor       *gated,
        ds4_gpu_tensor       *inject,
        const ds4_gpu_tensor *key,
        const ds4_gpu_tensor *query,
        const ds4_gpu_tensor *value,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              n_tokens);

int ds4_gpu_indexer_score_one_tensor(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *index_comp,
        uint32_t                n_comp,
        uint32_t                n_head,
        uint32_t                head_dim,
        float                   scale);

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
        float                   scale);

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
        float                   scale);

int ds4_gpu_dspark_markov_argmax_tensor(ds4_gpu_tensor *out_idx,
                                        const ds4_gpu_tensor *logits_row,
                                        const void *model_map,
                                        uint64_t model_size,
                                        uint64_t w1_offset,
                                        uint64_t w2_offset,
                                        uint32_t prev_token,
                                        uint32_t vocab,
                                        uint32_t rank);
int ds4_gpu_indexer_topk_tensor(
        ds4_gpu_tensor       *selected,
        const ds4_gpu_tensor *scores,
        uint32_t                n_comp,
        uint32_t                n_tokens,
        uint32_t                top_k);

/* Qwen4Exp full-attention bridge.  selected contains raw KV-cache cell ids
 * in the CPU QSA score order; raw_k/raw_v are each
 * [n_kv][n_head_kv][head_dim] F32 and q/dst are [n_head][head_dim] F32. The
 * current shader targets the real Qwen geometry head_dim=256 and
 * n_head=24, n_head_kv=2. */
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
        uint32_t                head_dim);

/* Same Qwen4Exp indexed attention primitive, with packed IEEE-F16 K/V
 * rows. q and dst remain F32; packed K/V store two halves per uint32. */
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
        uint32_t              head_dim);

/* Same primitive with independent K/V storage precision.  Each cache tensor
 * is either F32 or packed IEEE-F16 according to its corresponding flag; the
 * query, output, score arithmetic and accumulation remain F32. */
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
        bool                  value_is_f16);

/* Same indexed-attention primitive with independent cache storage types:
 * 0 = F32, 1 = packed IEEE-F16, 2 = packed BF16. */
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
        uint32_t              value_type);

/* Quarantined QSA scheduling probe: one Wave32 query-head workgroup primes
 * exactly one future selected BF16 K/V row before consuming the current row.
 * The score cache, query-head mapping and all attention math remain the
 * production one-head path. */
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
        uint32_t              head_dim);

/* Quarantined exact online-softmax experiment: one Wave32 workgroup handles
 * one query head and consumes each selected BF16 K/V row in one streaming
 * traversal, without the O(n_selected) score cache. */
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
        uint32_t              head_dim);

/* Benchmark-only compact-K/V ceiling.  `compact_k` and `compact_v` are
 * exact packed BF16 rows laid out as [selected_slot][KV_head][head_dim].
 * The producer/gather is intentionally outside this timed consumer. */
int ds4_gpu_qwen_attention_indexed_online_compact_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *compact_k,
        const ds4_gpu_tensor *compact_v,
        uint32_t              n_selected,
        uint32_t              n_head,
        uint32_t              n_head_kv,
        uint32_t              head_dim);

/* M=1 tiled compact-K/V consumer.  A workgroup owns one KV head, stages
 * selected rows in LDS, and keeps one independent online state per mapped
 * query head.  The runtime keeps the previous compact/direct selector behind
 * DS4_QWEN_QSA_TILED_COMPACT=0. */
int ds4_gpu_qwen_attention_indexed_tiled_compact_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *compact_k,
        const ds4_gpu_tensor *compact_v,
        uint32_t              n_selected,
        uint32_t              n_head,
        uint32_t              n_head_kv,
        uint32_t              head_dim);

/* Split-K M=1 compact consumer (stage 1 partials + stage 2 reduce).  The
 * selected-slot range is split across `n_splits` workgroups per KV head to
 * shorten the serial slot loop; `partial_o` is
 * [head][split][head_dim] and `partial_ml` is [head][split][2] (m, l). */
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
        uint32_t              n_splits);

int ds4_gpu_qwen_attention_indexed_tiled_compact_splitk_reduce_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *partial_o,
        const ds4_gpu_tensor *partial_ml,
        uint32_t              n_head,
        uint32_t              n_splits,
        uint32_t              head_dim);

/* Split-K M=1 raw-K/V consumer (stage 1 partials).  Same contract as the
 * compact variant, but the selected rows are read from the raw packed-BF16
 * cache through selected[] instead of the pre-gathered compact scratch, so
 * the caller can skip the gather dispatch. */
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
        uint32_t              kv_heads_total);

/* Benchmark-only exact packed-BF16 selected K/V gather.  Output layout is
 * [selected_slot][KV head][head_dim]; no normal M=1 path selects it. */
int ds4_gpu_qwen_attention_selected_kv_gather_tensor(
        ds4_gpu_tensor       *compact_k,
        ds4_gpu_tensor       *compact_v,
        const ds4_gpu_tensor *raw_k,
        const ds4_gpu_tensor *raw_v,
        const ds4_gpu_tensor *selected,
        uint32_t              n_selected,
        uint32_t              n_head_kv,
        uint32_t              head_dim);

/* Token-major form of the proven online-softmax shader.  Each workgroup
 * owns one independent (token, query-head) state and reads that token's
 * selected row/count; only addressing and dispatch geometry differ from the
 * one-token production primitive. */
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
        uint32_t              kv_group);

/* Quarantined online GQA2 experiment: one Wave32 workgroup computes two
 * adjacent query heads sharing one KV head.  Both query heads retain
 * independent online-softmax state and output accumulators; selected-index,
 * K, and V rows are loaded once per pair.  No O(n_selected) score storage is
 * used.  Cache tensors must be packed BF16 (key_type=value_type=2); q/dst
 * stay F32. */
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
        uint32_t              head_dim);

/* Quarantined GQA2 experiment: one Wave32 workgroup computes two adjacent
 * query heads sharing one KV head.  Both cache tensors must be packed BF16
 * (key_type=value_type=2); q/dst stay F32.  This preserves two independent
 * score/softmax/output streams while reusing each selected K/V load. */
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
        uint32_t              head_dim);

/* R6: the same exact GQA2 consumer over F32 K/V caches (key_type=0), for
 * the predictor draft whose cache contract stays F32.  The per-head
 * arithmetic order matches vk_qwen_attention_indexed.comp, so the draft is
 * bit-exact with the bridge. */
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
        uint32_t              head_dim);

/* Hybrid primitive: cold K/V are packed F16 for all cells and the current
 * hot window is kept in F32.  hot_start is the first hot logical cell and
 * hot-window rows are addressed by absolute-cell modulo hot_window. */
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
        uint32_t              hot_window);

/* Batched QSA projection helpers.  Rows are token-major and contiguous; the
 * arithmetic is the same as the existing one-row primitives. */
int ds4_gpu_qwen_split_q_gate_rows_tensor(
        ds4_gpu_tensor       *q,
        ds4_gpu_tensor       *gate,
        const ds4_gpu_tensor *interleaved,
        uint32_t              n_tokens,
        uint32_t              n_head,
        uint32_t              head_dim);

int ds4_gpu_qwen_sigmoid_mul_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *value,
        const ds4_gpu_tensor *gate,
        uint32_t              n,
        uint32_t              n_tokens);

/* Qwen4Exp raw-cell QSA selection. query is [4][128], raw_keys is
 * [n_kv][128] after the model-specific CPU projection/norm/RoPE stages;
 * scores is [n_kv] scratch and selected is [top_k] raw cell ids. The
 * compression block mean is computed on the device and the existing stable
 * Vulkan top-k pipeline performs the score-descending/cell-id tie break. */
int ds4_gpu_qwen_qsa_select_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *query,
        const ds4_gpu_tensor *raw_keys,
        uint32_t                n_kv,
        uint32_t                n_head,
        uint32_t                key_dim,
        uint32_t                compress_ratio,
        uint32_t                top_k);

/* Same Qwen4Exp raw-cell selector, with packed IEEE-F16 normalized keys. */
int ds4_gpu_qwen_qsa_select_f16_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *query,
        const ds4_gpu_tensor *packed_keys,
        uint32_t              n_kv,
        uint32_t              n_head,
        uint32_t              key_dim,
        uint32_t              compress_ratio,
        uint32_t              top_k);

/* Model-faithful Qwen4Exp selector. raw_keys is the unnormalized index-key
 * cache; the device pools each compression block, applies indexer_k_norm and
 * Qwen text MRoPE at the block's first cell, then scores the block. */
int ds4_gpu_qwen_qsa_select_model_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *query,
        const ds4_gpu_tensor *raw_keys,
        uint32_t              n_kv,
        uint32_t              n_head,
        uint32_t              key_dim,
        uint32_t              compress_ratio,
        uint32_t              top_k,
        const void            *model_map,
        uint64_t              model_size,
        uint64_t              norm_offset,
        uint32_t              rotary_dim,
        float                 freq_base);

/* Batched model-faithful Qwen4Exp selector.  q is token-major
 * [n_tokens][4][128], raw_keys is the absolute raw-cell cache, scores is
 * token-major [n_tokens][n_ctx], selected is token-major with the returned
 * fixed top-k stride, and counts has one exact causal selected count per
 * token.  Future cells are written as -INF before the existing deterministic
 * top-k pipeline runs. */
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
        uint32_t             *selected_stride);

/* Same Qwen4Exp selector with packed IEEE-F16 (type 1) or BF16 (type 2)
 * normalized keys. */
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
        uint32_t              packed_type);

/* Record device-side conversion from an even F32 vector to packed IEEE-F16. */
int ds4_gpu_qwen_f32_to_f16_tensor(ds4_gpu_tensor       *dst,
                                   const ds4_gpu_tensor *src,
                                   uint32_t              n);

/* Pack an even F32 vector as IEEE-F16 (type 1) or BF16 (type 2). */
int ds4_gpu_qwen_f32_to_packed_tensor(ds4_gpu_tensor       *dst,
                                      const ds4_gpu_tensor *src,
                                      uint32_t              n,
                                      uint32_t              packed_type);

int ds4_gpu_qwen_f32_to_packed_rows_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *src,
        uint32_t              n,
        uint32_t              n_tokens,
        uint32_t              packed_type);

/* A05: same conversion with the tail rows [n_rows, n_rows_pad)
 * zero-filled in the same dispatch (coopmat key padding contract). */
int ds4_gpu_qwen_f32_to_packed_rows_pad_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *src,
        uint32_t              n,
        uint32_t              n_rows,
        uint32_t              n_rows_pad,
        uint32_t              packed_type);

/* A03: padded conversion of a ring raw cache; source row r comes from
 * slot (raw_start + r) % raw_cap. */
int ds4_gpu_qwen_f32_to_packed_rows_pad_gather_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *src,
        uint32_t              n,
        uint32_t              n_rows,
        uint32_t              n_rows_pad,
        uint32_t              raw_cap,
        uint32_t              raw_start,
        uint32_t              packed_type);

int ds4_gpu_indexer_top1_value_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *values,
        const ds4_gpu_tensor *scores,
        uint32_t              n_comp,
        uint32_t              n_tokens,
        uint32_t              index_offset);

int ds4_gpu_matmul_q8_0_top1_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *values,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              index_offset);

int ds4_gpu_set_decode_fast_attention(int enabled);
int ds4_gpu_set_decode_score_vec4(int enabled);

/* GPU argmax over n_vocab F32 logits. Writes the winning index as int32 at
 * out_idx[0]. Tie-break: lower index wins (matches host sample_argmax). */
int ds4_gpu_argmax_tensor(
        ds4_gpu_tensor       *out_idx,
        const ds4_gpu_tensor *logits,
        uint32_t                n_vocab);

/* Qwen4Exp greedy output-head fast path. Computes Q4_K x Q8_K and argmax in
 * one device chain without materializing the F32 vocabulary logits. The
 * caller must provide one Q8_K input row and an active command buffer. */
int ds4_gpu_qwen_q4_k_q8_k_argmax_tensor(
        ds4_gpu_tensor       *out_idx,
        const void            *model_map,
        uint64_t               model_size,
        uint64_t               weight_offset,
        uint32_t               in_dim,
        uint32_t               n_vocab,
        const ds4_gpu_tensor  *input_q8_k);

int ds4_gpu_dsv4_topk_mask_tensor(
        ds4_gpu_tensor       *mask,
        const ds4_gpu_tensor *topk,
        uint32_t                n_comp,
        uint32_t                n_tokens,
        uint32_t                top_k);

/* =========================================================================
 * Dense Projections, Norms, RoPE, and KV Rounding.
 * =========================================================================
 *
 * The graph uses these primitives for Q/KV projections, HC/output projections,
 * attention output projections, and DS4's tail-only RoPE.
 */

int ds4_gpu_matmul_q8_0_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

/* Q8_0 matvec over a device-resident weight tensor (compact shortlist head).
 * Same kernel/geometry/accumulation order as the production n_tok == 1
 * baseline; the weights are canonical Q8_0 blocks living in `w_dev`. */
int ds4_gpu_matmul_q8_0_device_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *w_dev,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

/* MTP predictor MoE reduction:
 * out[d] = sum_i w[i]*exp[i][d] + sigmoid(sg[0])*shared[d].
 * `w` holds the k routed weights and `sg` the raw shared logit; the shared
 * sigmoid is applied inside the shader (R5, no scalar readback). */
int ds4_gpu_mtp_moe_reduce_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *exp,
        const ds4_gpu_tensor *w,
        const ds4_gpu_tensor *sg,
        const ds4_gpu_tensor *shared,
        uint32_t                k,
        uint32_t                e);

/* Qwen prefill-only WMMA experiment.  The operands are native FP16,
 * row-major and the output is F32: [n_tok x in_dim] * [in_dim x out_dim].
 * The current implementation deliberately requires all three dimensions to
 * be 16-aligned; decode and non-aligned callers stay on their existing path. */
int ds4_gpu_qwen_wmma_f16_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *weight_f16,
        const ds4_gpu_tensor *input_f16,
        uint32_t               in_dim,
        uint32_t               out_dim,
        uint32_t               n_tok);

/* Explicit Q8_0 -> native FP16 materialization for the WMMA experiment.
 * GGUF source rows are [out_dim][in_dim]; the result is transposed to
 * row-major [in_dim][out_dim] for cooperative-matrix B. Packed Q8_0 bits are
 * never reinterpreted as a cooperative-matrix integer operand. */
int ds4_gpu_qwen_q8_0_dequant_f16_tensor(
        ds4_gpu_tensor       *out_f16,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                in_dim,
        uint32_t                out_dim);

/* HC-only decode probe: one Wave32 workgroup computes two output rows and
 * reuses each F32 activation load.  The Vulkan selector keeps this separate
 * from the generic Q8_0 path; callers must opt in deliberately. */
int ds4_gpu_matmul_q8_0_rows2_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

/* Explicit HC entry: only this caller may select the dedicated two-token
 * Q8_0 tile (HC down/up at n_tok == 2).  Inert without DS4_QWEN_HC_TM2. */
int ds4_gpu_matmul_q8_0_tm2_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

/* R1 small-M composition: TM=2 pairs + M=1 tail for n_tok 3..5, single
 * TM=2 at 2, generic batched otherwise.  Bit-exact with the per-row M=1
 * kernel on the same weights. */
int ds4_gpu_matmul_q8_0_small_m_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

int ds4_gpu_matmul_q8_0_decode_mpp_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

int ds4_gpu_matmul_q8_0_decode_mpp_model_view_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

int ds4_gpu_matmul_q8_0_rows_scalar_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

int ds4_gpu_matmul_quant_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                weight_type,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

/* Qwen4Exp Q5_K decode matvec. The Vulkan implementation is a wave32
 * kernel for RDNA3/780M and requires QK_K-aligned input rows. */
int ds4_gpu_matmul_q5_k_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

/* Qwen4Exp Q4_K decode matvec with F32 activations. The Vulkan implementation
 * is a wave32 kernel for RDNA3/780M and requires QK_K-aligned input rows. */
int ds4_gpu_matmul_q4_k_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t              n_tok);

/* Qwen4Exp Q6_K decode matvec with F32 activations. The Vulkan implementation
 * is a wave32 kernel for RDNA3/780M and requires QK_K-aligned input rows. */
int ds4_gpu_matmul_q6_k_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t              n_tok);

/* Qwen4Exp Q6_K F32 matvec with the production non-tiled reduction.  The
 * QSA batched path uses this variant so M>1 keeps the scalar Q6 arithmetic
 * contract; the ordinary entry point remains free to select the faster
 * tiled kernel for other model stages. */
int ds4_gpu_matmul_q6_k_notiled_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t              n_tok);

/* Qwen4Exp IQ4_NL decode matvec. The Vulkan implementation is a wave32
 * kernel for RDNA3/780M and uses the canonical 18-byte GGUF block layout. */
int ds4_gpu_matmul_iq4_nl_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint64_t              n_tok);

/* Qwen4Exp Q5_K × Q8_K activation-quantized matvec.  This is an opt-in
 * bridge primitive; the caller owns the packed Q8_K activation tensor. */
int ds4_gpu_matmul_q5_k_q8_k_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

/* Explicit GDN entry: only this caller may select the dedicated two-token
 * Q5_K x Q8_K tile (GDN frontend at n_tok == 2).  Inert without
 * DS4_QWEN_Q5_TM2. */
int ds4_gpu_matmul_q5_k_q8_k_tm2_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

/* Quantize F32 Qwen expert activations into the canonical Q8_K layout on the
 * device. The caller owns a tensor with n_tok * (in_dim / 256) 292-byte
 * blocks; input rows must be 256-value aligned. */
int ds4_gpu_qwen_quantize_q8_k_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        uint64_t                in_dim,
        uint64_t                n_tok);

/* Qwen4Exp IQ2_XS gate/up matvec with device-produced Q8_K activations. */
int ds4_gpu_matmul_iq2_xs_q8_k_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

/* Qwen4Exp IQ3_XXS gate/up matvec with device-produced Q8_K activations. */
int ds4_gpu_matmul_iq3_xxs_q8_k_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

/* Quantize F32 Qwen down-projection activations into canonical Q8_0 blocks
 * on the device. The input rows must be 32-value aligned and the output has
 * n_tok * (in_dim / 32) 34-byte blocks. */
int ds4_gpu_qwen_quantize_q8_0_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        uint64_t                in_dim,
        uint64_t                n_tok);

/* Experimental Qwen prefill-only Q8_0-native INT8 cooperative matrix path.
 * The activation stays in canonical Q8_0 blocks; the Vulkan backend caches a
 * signed-int8 transposed weight view plus FP16 block scales. M<16/decode is
 * intentionally rejected. */
int ds4_gpu_qwen_int8_wmma_q8_0_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                in_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *activation_q8,
        uint32_t                n_tok);

/* Diagnostic-only HC numerical control: same cached Q8_0 integer-WMMA
 * operands, but the K=16 partials and FP32 scale operations are kept
 * separate. It is never selected by the production path. */
int ds4_gpu_qwen_int8_wmma_q8_0_compat_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                in_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *activation_q8,
        uint32_t                n_tok);

/* Experimental Qwen prefill-only Q6_K x Q8_K integer cooperative-matrix
 * path. Q6's per-16-value int8 scales remain separate and are applied to
 * exact INT32 WMMA partials; decode stays on the production path. */
int ds4_gpu_qwen_int8_wmma_q6_k_q8_k_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                in_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *activation_q8_k,
        uint32_t                n_tok);

/* Prewarm the persistent Q6_K -> INT8 [K][N] tile used by the experimental
 * prefill path. This performs no GPU dispatch and is intended for model
 * initialization, so repack/upload is outside timed inference. */
int ds4_gpu_qwen_int8_wmma_q6_k_q8_k_prepare(
        const void           *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                in_dim,
        uint32_t                out_dim);

int ds4_gpu_qwen_int8_wmma_q5_k_q8_k_prepare(
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint32_t in_dim, uint32_t out_dim);
int ds4_gpu_qwen_int8_wmma_q5_k_q8_k_tensor(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint32_t in_dim, uint32_t out_dim,
        const ds4_gpu_tensor *activation_q8_k, uint32_t n_tok);

/* Qwen4Exp IQ4_NL down-expert matvec with device-produced Q8_0 activations. */
int ds4_gpu_matmul_iq4_nl_q8_0_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

/* Qwen4Exp device-resident router selection. Unlike the legacy DS4 router,
 * this consumes direct Qwen F32 logits, selects deterministic score-descending
 * top-k (expert-id ascending on ties), and writes normalized softmax weights.
 * selected is [n_tokens][n_expert_used] u32 and weights has the same shape. */
int ds4_gpu_qwen_router_select_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        const ds4_gpu_tensor *logits,
        uint32_t              n_experts,
        uint32_t              n_expert_used,
        uint32_t              n_tokens);

/* TP-EP ownership variant: with expert_count != 0 the selector writes local
 * ids (global - expert_base) and uses `expert_count` as the sentinel for
 * remote experts, whose routing weight is zeroed.  expert_count == 0 keeps
 * the global single-node contract. */
int ds4_gpu_qwen_router_select_owned_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        const ds4_gpu_tensor *logits,
        uint32_t              n_experts,
        uint32_t              n_expert_used,
        uint32_t              n_tokens,
        uint32_t              expert_base,
        uint32_t              expert_count);

/* Qwen4Exp batch router contract. With an active command buffer, compute the
 * F32 router projection for input [n_tokens][in_dim] into logits
 * [n_tokens][n_experts], then select deterministic top-k and normalized
 * weights into token-major [n_tokens][n_expert_used] tensors. No host
 * readback occurs between projection and selection. */
int ds4_gpu_qwen_moe_router_batch_tensor(
        ds4_gpu_tensor       *logits,
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        const void            *model_map,
        uint64_t               model_size,
        uint64_t               weight_offset,
        uint32_t               in_dim,
        uint32_t               n_experts,
        uint32_t               n_expert_used,
        const ds4_gpu_tensor  *input,
        uint32_t               n_tokens);

/* Qwen4Exp selected-expert gate/up matvec. The selected ids are consumed on
 * the device and the output is [token][slot][out_dim]. model_map points at
 * the first expert's homogeneous gate/up matrix; expert_stride is the byte
 * distance between matrices in that tensor. */
int ds4_gpu_matmul_iq2_xs_q8_k_selected_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              expert_stride,
        uint32_t              n_total_experts,
        uint32_t              n_expert_used,
        uint32_t              in_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *x,
        uint32_t              n_tokens);

/* Variant with a device buffer of absolute expert-base addresses indexed by
 * expert id.  It is required when the model arena is split into non-adjacent
 * Vulkan buffers; the legacy stride form remains useful for one-buffer maps. */
int ds4_gpu_matmul_iq2_xs_q8_k_selected_bases_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                expert_stride,
        uint32_t                n_total_experts,
        uint32_t                n_expert_used,
        uint32_t                in_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *expert_bases,
        const ds4_gpu_tensor *x,
        uint32_t              n_tokens);

/* Qwen4Exp IQ3_XXS selected-expert gate/up matvec. The selected ids are
 * consumed on the device and the output is [token][slot][out_dim]. */
int ds4_gpu_matmul_iq3_xxs_q8_k_selected_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              expert_stride,
        uint32_t              n_total_experts,
        uint32_t              n_expert_used,
        uint32_t              in_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *x,
        uint32_t              n_tokens);

int ds4_gpu_matmul_iq3_xxs_q8_k_selected_bases_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              expert_stride,
        uint32_t              n_total_experts,
        uint32_t              n_expert_used,
        uint32_t              in_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *expert_bases,
        const ds4_gpu_tensor *x,
        uint32_t              n_tokens);

/* P4.3b routed MoE union rowlist + m_e=2 pair consumers.
 *
 * `ds4_gpu_qwen_moe_union_list_tensor` turns the exact per-row device top-k
 * table into (a) an m1 table where every entry of an expert selected by
 * exactly two rows is replaced by 0xFFFFFFFF, and (b) a compact list of
 * {expert,row0,slot0,row1,slot1} pairs plus its device-side count.  The pair
 * matvecs reproduce the selected rows4 per-row arithmetic bit-exactly, one
 * weight load serving both rows. */
int ds4_gpu_qwen_moe_union_list_tensor(
        const ds4_gpu_tensor *selected,
        ds4_gpu_tensor       *m1,
        ds4_gpu_tensor       *pairs,
        ds4_gpu_tensor       *n_pairs,
        uint32_t              n_tokens,
        uint32_t              n_slots,
        uint32_t              n_experts,
        uint32_t              cap_pairs);

int ds4_gpu_matmul_iq2_xs_q8_k_pair_bases_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              expert_stride,
        uint32_t              n_total_experts,
        uint32_t              n_tokens,
        uint32_t              n_slots,
        uint32_t              in_dim,
        uint32_t              out_dim,
        uint32_t              cap_pairs,
        const ds4_gpu_tensor *pairs,
        const ds4_gpu_tensor *n_pairs,
        const ds4_gpu_tensor *expert_bases,
        const ds4_gpu_tensor *x);

int ds4_gpu_matmul_iq3_xxs_q8_k_pair_bases_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              expert_stride,
        uint32_t              n_total_experts,
        uint32_t              n_tokens,
        uint32_t              n_slots,
        uint32_t              in_dim,
        uint32_t              out_dim,
        uint32_t              cap_pairs,
        const ds4_gpu_tensor *pairs,
        const ds4_gpu_tensor *n_pairs,
        const ds4_gpu_tensor *expert_bases,
        const ds4_gpu_tensor *x);

/* Qwen4Exp selected-expert down matvec. model_map points at the first
 * expert's homogeneous down matrix and x is [token][slot][in_dim] Q8_0. */
int ds4_gpu_matmul_iq4_nl_q8_0_selected_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              expert_stride,
        uint32_t              n_total_experts,
        uint32_t              n_expert_used,
        uint32_t              in_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *x,
        uint32_t              n_tokens);

int ds4_gpu_matmul_iq4_nl_q8_0_selected_bases_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                expert_stride,
        uint32_t                n_total_experts,
        uint32_t                n_expert_used,
        uint32_t                in_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *expert_bases,
        const ds4_gpu_tensor *x,
        uint32_t              n_tokens);

/* EXPERIMENTAL (AUDIT 2026-09-03): IQ4_NL down with DIRECT F32 activation,
 * 64-lane-per-row geometry, native subgroup size (no Wave32 override), no
 * Q8_0 quantization, no integer dot.  Selection: env
 * DS4_QWEN_EXPERIMENTAL_IQ4_F32_DECODE=1 in the decode path. */
int ds4_gpu_matmul_iq4_nl_f32_selected_bases_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                expert_stride,
        uint32_t                n_total_experts,
        uint32_t                n_expert_used,
        uint32_t                in_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *expert_bases,
        const ds4_gpu_tensor *x_f32,
        uint32_t              n_tokens);

/* Q8_0 x F32 selected-expert matvec (AUDIT-2026-10-06 Q02).  Same ABI and
 * ownership contract as the IQ4_NL F32 variant above; the row is
 * dequantized exactly (f16 d, int8 qs) and dotted against the direct F32
 * activation, matching the CPU oracle qwen_row_dot for DS4_TENSOR_Q8_0.
 * Used by the final Qwen target for routed gate/up and down.
 * x_per_slot: false = activation rows are per token (gate/up, shared by
 * the slots); true = per (token,slot) (down mid). */
int ds4_gpu_matmul_q8_0_f32_selected_bases_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                expert_stride,
        uint32_t                n_total_experts,
        uint32_t                n_expert_used,
        uint32_t                in_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *expert_bases,
        const ds4_gpu_tensor *x_f32,
        uint32_t              n_tokens,
        bool                  x_per_slot);

/* AUDIT-2026-10-07 §8 campanha #2: the whole Qwen selected-expert Q8_0 x
 * F32 batch chain (expert-major gather + T4 tiles + fused gate/up + SwiGLU
 * + T4 down + weighted slot reduction) in one call, with the same numeric
 * contract and per-(token,slot) layouts as the selected matvecs above.
 * `gate/up/mid/partials` are [n_tokens*n_expert_used][...], `out` is
 * [n_tokens][n_embd].  Returns 0 when unavailable (caller falls back to
 * the selected chain).  Vulkan only. */
int ds4_gpu_qwen_moe_q8_0_t4_batch_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *partials,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                gate_stride,
        uint64_t                up_offset,
        uint64_t                up_stride,
        uint64_t                down_offset,
        uint64_t                down_stride,
        uint32_t                n_owned,
        uint32_t                n_expert_used,
        uint32_t                n_embd,
        uint32_t                n_ff,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *gate_bases,
        const ds4_gpu_tensor *up_bases,
        const ds4_gpu_tensor *down_bases,
        const ds4_gpu_tensor *x_f32,
        uint32_t                n_tokens);

/* Qwen Q8_0 routed-slot reduction. IDs >= n_owned are remote sentinels, and
 * their unwritten partials are skipped before load. `partials` is
 * [n_tokens][n_slots][n_embd], `weights` and `selected` are
 * [n_tokens][n_slots], and `out` is [n_tokens][n_embd]. */
int ds4_gpu_qwen_moe_q8_weighted_sum_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *partials,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *selected,
        uint32_t              n_owned,
        uint32_t              n_tokens,
        uint32_t              n_embd,
        uint32_t              n_slots);

/* IQ4_NL x F32 K-window over selected experts (TP-expert down split).
 * Wave32 single-row/single-chain kernel (backend subgroup invariant) over
 * the owned complete 32-value blocks
 * [k_off_blocks, k_off_blocks+k_cnt_blocks).  Weights are WINDOW-LOCAL:
 * the caller provides exactly the window blocks densely (pack blobs in
 * production; k_off=0 over the full tensor needs no compaction).  Only
 * the activation index carries k_off (full full_in_dim rows in x_f32,
 * identical on both ranks); the two partials SUM to the full projection
 * (fp re-association only).  Strides are in BYTES (pack rows are not a
 * whole number of 18 B blocks).  expert_stride_bytes must cover
 * out_dim*row_stride_bytes.  Island vehicle for the P2 EP-vs-TP decision
 * (selected M=1 first) — the production candidate is the Q8_0 strided
 * variant below. */
int ds4_gpu_matmul_iq4_nl_f32_selected_kslice_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                expert_stride_bytes,
        uint32_t                n_total_experts,
        uint32_t                n_expert_used,
        uint32_t                full_in_dim,
        uint32_t                k_off_blocks,
        uint32_t                k_cnt_blocks,
        uint32_t                row_stride_bytes,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *x_f32,
        uint32_t              n_tokens);

/* IQ4_NL x Q8_0 K-window over selected experts (TP-expert down split,
 * P01 production candidate).  Consumes the LOCAL Q8_0 mid (ten complete
 * 32-value blocks per rank) and the rank-pack rows: weights are dense in
 * the owned window at the head of each row, row_stride_bytes is the pack
 * stride (192 B) — NOT a multiple of 18.  expert_stride_bytes must cover
 * out_dim*row_stride_bytes and the whole expert range must lie inside
 * [weight_offset, model_size).  The two ranks' partials SUM to the full
 * Q8_0 projection (the mid was quantized per-half: bounded divergence
 * from the full-640 Q8_0 baseline, documented; EP stays the control). */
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
        uint32_t              n_tokens);

/* Qwen4Exp selected-expert gate/up + SwiGLU tile. The two quantized
 * projections share the staged Q8_K activation and write mid directly as
 * [token][slot][expert_mid_dim]. The optional absolute base tables are used
 * for multipart model arenas. If `cause_out` is non-NULL it receives the
 * explicit selection result (P0): SELECTED on success or UNSUPPORTED_TYPE /
 * BAD_SHAPE / BAD_SPAN / NO_CAPABILITY / PIPELINE_MISSING /
 * DISPATCH_FAILED on the failing path. */
int ds4_gpu_qwen_moe_fused_gate_up_tensor(
        ds4_gpu_tensor       *mid,
        const void            *model_map,
        uint64_t              model_size,
        uint64_t              gate_offset,
        uint64_t              gate_expert_stride,
        uint64_t              up_offset,
        uint64_t              up_expert_stride,
        uint32_t               gate_type,
        uint32_t               n_total_experts,
        uint32_t               n_expert_used,
        uint32_t               in_dim,
        uint32_t               expert_mid_dim,
        const ds4_gpu_tensor  *selected,
        const ds4_gpu_tensor  *gate_bases,
        const ds4_gpu_tensor  *up_bases,
        const ds4_gpu_tensor  *input_q8_k,
        uint32_t               n_tokens,
        ds4_vk_path_result    *cause_out);

/* Qwen4Exp IQ4_NL down projection with in-register weighted reduction over
 * all selected experts. It writes [token][out_dim] directly and does not
 * require partial-output storage. */
int ds4_gpu_qwen_moe_down_reduce_tensor(
        ds4_gpu_tensor       *out,
        const void            *model_map,
        uint64_t              model_size,
        uint64_t              down_offset,
        uint64_t              down_expert_stride,
        uint32_t               n_total_experts,
        uint32_t               n_expert_used,
        uint32_t               expert_mid_dim,
        uint32_t               out_dim,
        const ds4_gpu_tensor  *selected,
        const ds4_gpu_tensor  *weights,
        const ds4_gpu_tensor  *down_bases,
        const ds4_gpu_tensor  *mid_q8,
        uint32_t               n_tokens,
        ds4_vk_path_result    *cause_out);

/* Qwen4Exp selected-expert batch chain. The caller owns all scratch tensors
 * and must have an active command buffer. `input_q8_k` is the device-side
 * Q8_K representation of x, `selected`/`weights` are token-major
 * [n_tokens][n_expert_used], and the three expert-bases tensors are optional
 * absolute BDA tables (all three must be supplied together). The chain keeps
 * gate/up, SwiGLU, Q8_0 down input, partial outputs and weighted output on the
 * device; only an explicit caller readback crosses the boundary. */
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
        uint32_t               n_tokens);

/* Complete Qwen4Exp routed-MoE batch chain. With an active command buffer,
 * compute router logits, device top-k/softmax, Q8_K input quantization and
 * the selected-expert chain above. All tensors are token-major and no host
 * readback is performed between stages. Scratch tensors are caller-owned. */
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
        const void            *model_map,
        uint64_t               model_size,
        uint64_t               router_offset,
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
        uint32_t               expert_base,
        uint32_t               expert_count,
        uint32_t               in_dim,
        uint32_t               expert_mid_dim,
        uint32_t               out_dim,
        const ds4_gpu_tensor  *gate_bases,
        const ds4_gpu_tensor  *up_bases,
        const ds4_gpu_tensor  *down_bases,
        const ds4_gpu_tensor  *input,
        uint32_t               n_tokens);

/* Qwen4Exp IQ2_XS decode matvec. The Vulkan implementation is a wave32
 * kernel for RDNA3/780M and requires QK_K-aligned input rows. */
int ds4_gpu_matmul_iq2_xs_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint64_t              n_tok);

/* Qwen4Exp Q4_K/Q6_K matvecs with canonical Q8_K activations. */
int ds4_gpu_matmul_q4_k_q8_k_tm2_tensor(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
        const ds4_gpu_tensor *x, uint64_t n_tok);

int ds4_gpu_matmul_q4_k_q8_k_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint64_t              n_tok);

int ds4_gpu_matmul_q6_k_q8_k_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint64_t              n_tok);

/* Explicit verify-band entry: only callers that opt in may select the
 * dedicated two-token Q6_K x F32 tile (QSA attn_k/v, GDN Q6 gate).  Inert
 * without DS4_QWEN_Q6_F32_TM2. */
int ds4_gpu_matmul_q6_k_f32_tm2_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint64_t              n_tok);

/* Explicit GDN ssm_out entry: only this caller may select the dedicated
 * two-token Q6_K x Q8_K tile (ssm_out at n_tok == 2).  Inert without
 * DS4_QWEN_Q6_TM2. */
int ds4_gpu_matmul_q6_k_q8_k_tm2_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint64_t              n_tok);

/* E4c.1 experimental: production Q6_K x Q8_K rows4 dispatch over a compact
 * local weight tensor (exact Q6_K block copy of a K-range, canonical 210 B
 * stride).  Used only by the truth island; not part of any production path. */
int ds4_gpu_matmul_q6_k_q8_k_compact_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *w_compact,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint64_t              n_tok);

/* Qwen4Exp IQ3_XXS decode matvec. The Vulkan implementation is a wave32
 * kernel for RDNA3/780M and requires QK_K-aligned input rows. */
int ds4_gpu_matmul_iq3_xxs_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint64_t              n_tok);

int ds4_gpu_matmul_quant_decode_mpp_model_view_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                weight_type,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

int ds4_gpu_matmul_quant_rows_scalar_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                weight_type,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

/* Optional fused GPU operations.
 *
 * These are acceleration hooks, not required backend primitives.  A backend
 * that does not provide the fused kernel must still define the symbol and
 * return 0.  Callers then use the portable sequence of required primitives.
 * Backends that return nonzero from a fused half-output operation must also
 * implement the matching half-input HC expansion helpers below.
 */
/* Fused Q + sparse-indexer-Q projection (plan_prefill.md): out0 and out1
 * share the same input activation x (the normalized q_lora row) but use
 * DIFFERENT weight matrices (attn_q_b and indexer.attn_q_b). One dispatch
 * streams x once and produces both outputs; per-row math is bit-exact vs
 * two separate matmul_q8_0 calls. Returns 0 when unavailable -> callers
 * fall back to the portable pair of matmul primitives. */
void ds4_gpu_tensor_retire(ds4_gpu_tensor *tensor);

int ds4_gpu_matmul_q8_0_dual_tensor(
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
        uint64_t                n_tok);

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
        uint64_t                n_tok);

/* Multi-row decode projections that preserve the one-row reduction order. */
int ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows);
int ds4_gpu_matmul_q8_0_pair_decode_rows_exact_tensor(
        ds4_gpu_tensor       *out0,
        ds4_gpu_tensor       *out1,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight0_offset,
        uint64_t              weight1_offset,
        uint64_t              in_dim,
        uint64_t              out0_dim,
        uint64_t              out1_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows);

int ds4_gpu_matmul_q8_0_f16_out_tensor(
        ds4_gpu_tensor       *out_h,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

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
        float                   clamp);

int ds4_gpu_router_shared_gate_up_q8_0_tensor(
        ds4_gpu_tensor       *router_logits,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              router_weight_offset,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint64_t              in_dim,
        uint64_t              router_out_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        float                 clamp,
        bool                  router_only);
#ifdef __APPLE__
int ds4_gpu_router_project_select_fused_tensor(
        ds4_gpu_tensor       *router_logits,
        ds4_gpu_tensor       *probs,
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              router_weight_offset,
        uint64_t              bias_offset,
        bool                  has_bias,
        const ds4_gpu_tensor *x);
#endif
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
        bool                    home_rank);

int ds4_gpu_shared_mid_swiglu_q8_0_tensor(
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        float                   clamp);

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
        float                   clamp);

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
        float                   clamp);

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
        float                   clamp);

/* Qwen4Exp shared-expert Q5_K/Q6_K gate/up matvec fused with SwiGLU. The
 * Vulkan path shares F32 activation loads and retains the gate/up outputs for
 * diagnostics; callers can fall back to the separate matvec + SwiGLU path. */
int ds4_gpu_shared_gate_up_q5_k_swiglu_rows_tensor(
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
        float                   clamp);

/* Dense-prefill Q5_K shared-expert variant.  One Wave32 decodes a weight
 * row tile into transient LDS and four Wave32 subgroups reuse it across
 * token rows.  The caller must use a token count divisible by four; other
 * shapes remain on the production token-row shader. */
int ds4_gpu_shared_gate_up_q5_k_swiglu_batch_reuse_rows_tensor(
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
        float                   clamp);

int ds4_gpu_shared_gate_up_q6_k_swiglu_rows_tensor(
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
        float                   clamp);

int ds4_gpu_matmul_f16_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

/* BF16-weight matvec with F32 activations. The Vulkan implementation reads
 * the BF16 GGUF payload directly and widens weights on the device. */
int ds4_gpu_matmul_bf16_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

/* AUDIT-2026-09-13 phase 3A: one-time IQ4_NL -> BF16 shadow conversion.
 * Reads (in_dim/32) * out_dim production IQ4_NL blocks and writes the same
 * element order as a row-major [out_dim][in_dim] BF16 matrix.  This is an
 * explicit numerical-contract change (BF16 rounds the F32 dequantized
 * value); it exists to amortize against many-token native GEMMs. */
int ds4_gpu_qwen_iq4_nl_dequant_bf16_tensor(
        ds4_gpu_tensor       *dst,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim);

/* CUDA batch path: fold an input RMS normalization into the FP16 activation
 * conversion used by the following projection. Returns 0 without touching
 * out when the optimized path is unavailable. */
int ds4_gpu_matmul_f16_rms_fold_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok,
        float                   norm_eps);

/* Exact multi-row form of the DeepSeek 4096x256 F16 router projection. */
int ds4_gpu_matmul_f16_router_rows_exact_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        const ds4_gpu_tensor *x,
        uint32_t                n_rows);

int ds4_gpu_matmul_f16_pair_tensor(
        ds4_gpu_tensor       *out_a,
        ds4_gpu_tensor       *out_b,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_a_offset,
        uint64_t                weight_b_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

/* Optional Metal decode fusion. Returns 1 when the paired projection and
 * recurrent compressor-state store were encoded, 0 when the optimized path
 * is unavailable, and -1 on an attempted-path error. */
int ds4_gpu_matmul_f16_pair_compressor_store_tensor(
        ds4_gpu_tensor       *out_kv,
        ds4_gpu_tensor       *out_score,
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_kv_offset,
        uint64_t                weight_score_offset,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint64_t                in_dim,
        uint32_t                width,
        const ds4_gpu_tensor *x,
        uint32_t                ratio,
        uint32_t                pos);

int ds4_gpu_matmul_f16_quad_compressor_store_tensor(
        ds4_gpu_tensor       *out0_kv,
        ds4_gpu_tensor       *out0_score,
        ds4_gpu_tensor       *out1_kv,
        ds4_gpu_tensor       *out1_score,
        ds4_gpu_tensor       *state0_kv,
        ds4_gpu_tensor       *state0_score,
        ds4_gpu_tensor       *state1_kv,
        ds4_gpu_tensor       *state1_score,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight0_kv_offset,
        uint64_t              weight0_score_offset,
        uint64_t              weight1_kv_offset,
        uint64_t              weight1_score_offset,
        uint64_t              ape0_offset,
        uint32_t              ape0_type,
        uint64_t              ape1_offset,
        uint32_t              ape1_type,
        uint64_t              in_dim,
        uint32_t              width0,
        uint32_t              width1,
        const ds4_gpu_tensor *x,
        uint32_t              ratio,
        uint32_t              pos);

/* Decode-only M5 fusion: emit-path compressor row finalize (norm + rope +
 * fp8/commit + indexer qat) in one dispatch.  Bit-exact vs the separate
 * dispatches.  Returns 1 when fused, 0 to fall back. */
int ds4_gpu_dsv4_comp_row_finalize_tensor(
        ds4_gpu_tensor       *attn_stage,
        ds4_gpu_tensor       *attn_cache,
        uint32_t              attn_comp_row,
        uint64_t              attn_norm_offset,
        ds4_gpu_tensor       *index_cache,
        uint32_t              index_comp_row,
        uint64_t              index_norm_offset,
        ds4_gpu_tensor       *attn_state_kv,
        ds4_gpu_tensor       *attn_state_score,
        ds4_gpu_tensor       *index_state_kv,
        ds4_gpu_tensor       *index_state_score,
        const void           *model_map,
        uint64_t              model_size,
        uint32_t              pos,
        uint32_t              n_rot,
        uint32_t              n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow,
        float                 rms_eps);

/* Decode-only M5 fusion: q_a/kv Q8 pair projection + F16 quad compressor
 * projection/store in one dispatch.  Bit-exact vs the separate dispatches.
 * Returns 1 when fused, 0 to fall back, -1 on error. */
int ds4_gpu_qkv_pair_quad_compressor_store_tensor(
        ds4_gpu_tensor       *qr,
        ds4_gpu_tensor       *kv_raw,
        ds4_gpu_tensor       *out0_kv,
        ds4_gpu_tensor       *out0_score,
        ds4_gpu_tensor       *out1_kv,
        ds4_gpu_tensor       *out1_score,
        ds4_gpu_tensor       *state0_kv,
        ds4_gpu_tensor       *state0_score,
        ds4_gpu_tensor       *state1_kv,
        ds4_gpu_tensor       *state1_score,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              q_a_offset,
        uint64_t              kv_offset,
        uint64_t              weight0_kv_offset,
        uint64_t              weight0_score_offset,
        uint64_t              weight1_kv_offset,
        uint64_t              weight1_score_offset,
        uint64_t              ape0_offset,
        uint32_t              ape0_type,
        uint64_t              ape1_offset,
        uint32_t              ape1_type,
        uint32_t              in_dim,
        uint32_t              q_rank,
        uint32_t              kv_dim,
        uint32_t              width0,
        uint32_t              width1,
        const ds4_gpu_tensor *x,
        uint32_t              ratio,
        uint32_t              pos);

int ds4_gpu_matmul_f32_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

/* Qwen router F32 batch projection.  The rows4 kernel was the production
 * path; the token-tiled specialization (4*R rows x TM tokens per workgroup,
 * optional LDS activation tile) keeps the same per-lane dot order and
 * subgroupAdd(32) tree while amortizing the weight stream over the token
 * tile.  See HANDOFF-2026-09-12-qwen-router-f32-toktile.md. */
int ds4_gpu_matmul_f32_rows4_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

int ds4_gpu_repeat_hc_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *row,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_repeat_hc_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *rows,
        uint32_t                n_tokens,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_rms_norm_plain_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        uint32_t                n,
        float                   eps);

int ds4_gpu_rms_norm_plain_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        uint32_t                n,
        uint32_t                rows,
        float                   eps);

int ds4_gpu_rms_norm_weight_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n,
        float                   eps);

int ds4_gpu_rms_norm_weight_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n,
        uint32_t                rows,
        float                   eps);

/* Learned RMSNorm with one weight vector per input row. */
int ds4_gpu_rms_norm_weight_full_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n,
        uint32_t                rows,
        float                   eps);

/* Learned RMSNorm with one weight vector per group of input rows.  The
 * group vector repeats cyclically across rows (used by token-major HC/PLE
 * batches, where each token has the same n_hc stream weights). */
int ds4_gpu_rms_norm_weight_group_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n,
        uint32_t                rows,
        uint32_t                group_rows,
        float                   eps);

int ds4_gpu_add_rms_norm_weight_tensor(
        ds4_gpu_tensor       *norm_out,
        ds4_gpu_tensor       *sum_out,
        const ds4_gpu_tensor *a,
        const ds4_gpu_tensor *b,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n,
        float                   eps);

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
        float                   eps);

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
        float                 eps);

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
        float                   eps);

int ds4_gpu_head_rms_norm_tensor(
        ds4_gpu_tensor *x,
        uint32_t          n_tok,
        uint32_t          n_head,
        uint32_t          head_dim,
        float             eps);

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
        float             eps);

int ds4_gpu_attn_q_b_f16_head_rms_rope_tail_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *q_half,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_tok,
        uint32_t              n_head,
        uint32_t              head_dim,
        uint32_t              n_rot,
        uint32_t              pos0,
        uint32_t              n_ctx_orig,
        bool                  inverse,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow,
        float                 eps);

int ds4_gpu_dsv4_fp8_kv_quantize_tensor(
        ds4_gpu_tensor *x,
        uint32_t          n_tok,
        uint32_t          head_dim,
        uint32_t          n_rot);

int ds4_gpu_dsv4_indexer_qat_tensor(
        ds4_gpu_tensor *x,
        uint32_t          n_rows,
        uint32_t          head_dim);



int ds4_gpu_rope_tail_tensor(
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
        float             beta_slow);

/* Qwen4Exp text MRoPE/NEOX.  Unlike ds4_gpu_rope_tail_tensor this rotates
 * the first n_rot channels and pairs i with i+n_rot/2; it is separate so
 * the DeepSeek V4 RoPE contract remains unchanged. */
int ds4_gpu_qwen_rope_multi_tensor(
        ds4_gpu_tensor *x,
        uint32_t        n_tok,
        uint32_t        n_head,
        uint32_t        head_dim,
        uint32_t        n_rot,
        uint32_t        pos0,
        float           freq_base);

int ds4_gpu_glm_rope_tail_tensor(
        ds4_gpu_tensor *x,
        uint32_t        n_tokens,
        uint32_t        n_head,
        uint32_t        head_dim,
        uint32_t        rot_dim,
        uint32_t        pos0,
        uint32_t        n_ctx_orig,
        float           freq_base,
        float           freq_scale,
        float           ext_factor,
        float           attn_factor,
        float           beta_fast,
        float           beta_slow);

int ds4_gpu_glm_kv_lora_rms_norm_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *kv_raw,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              n_tokens,
        uint32_t              kv_raw_dim,
        uint32_t              kv_lora_dim,
        float                 eps);

int ds4_gpu_glm_k_b_project_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *kv_norm,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              n_tokens,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              n_head);

int ds4_gpu_glm_k_b_project_typed_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *kv_norm,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              weight_type,
        uint32_t              n_tokens,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              n_head);

int ds4_gpu_glm_store_compact_kv_tensor(
        ds4_gpu_tensor       *kv_lora_cache,
        ds4_gpu_tensor       *k_rope_cache,
        const ds4_gpu_tensor *kv_norm,
        const ds4_gpu_tensor *kv_raw,
        uint32_t              pos0,
        uint32_t              n_tokens,
        uint32_t              cache_cap,
        uint32_t              kv_raw_dim,
        uint32_t              kv_lora_dim,
        uint32_t              qk_rope,
        bool                  cache_f16);

int ds4_gpu_glm_qkv_norm_store_compact_kv_tensor(
        ds4_gpu_tensor       *q_out,
        const ds4_gpu_tensor *q,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              q_weight_offset,
        uint32_t              q_n,
        ds4_gpu_tensor       *kv_lora_cache,
        ds4_gpu_tensor       *k_rope_cache,
        const ds4_gpu_tensor *kv_raw,
        uint64_t              kv_weight_offset,
        uint32_t              pos0,
        uint32_t              n_tokens,
        uint32_t              cache_cap,
        uint32_t              kv_raw_dim,
        uint32_t              kv_lora_dim,
        uint32_t              qk_rope,
        bool                  cache_f16,
        float                 eps);

int ds4_gpu_glm_store_indexer_k_tensor(
        ds4_gpu_tensor       *indexer_key_cache,
        const ds4_gpu_tensor *raw_k,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              bias_offset,
        uint32_t              pos0,
        uint32_t              n_tokens,
        uint32_t              cache_cap,
        uint32_t              head_dim,
        uint32_t              rot_dim,
        uint32_t              n_ctx_orig,
        float                 eps,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow,
        bool                  cache_f16);

int ds4_gpu_glm_build_kv_cache_tensor(
        ds4_gpu_tensor       *key_cache,
        ds4_gpu_tensor       *value_cache,
        const ds4_gpu_tensor *kv_raw,
        const ds4_gpu_tensor *k_nope,
        const ds4_gpu_tensor *value,
        uint32_t              pos0,
        uint32_t              n_tokens,
        uint32_t              cache_cap,
        uint32_t              n_head,
        uint32_t              kv_raw_dim,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              value_dim,
        uint32_t              n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow,
        bool                  cache_f16);

int ds4_gpu_glm_build_kv_cache_flash_tensor(
        ds4_gpu_tensor       *key_cache,
        ds4_gpu_tensor       *value_cache,
        const ds4_gpu_tensor *kv_raw,
        const ds4_gpu_tensor *k_nope,
        const ds4_gpu_tensor *value,
        uint32_t              pos0,
        uint32_t              n_tokens,
        uint32_t              cache_cap,
        uint32_t              n_head,
        uint32_t              kv_raw_dim,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              value_dim,
        uint32_t              n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow,
        bool                  cache_f16);

int ds4_gpu_glm_attention_full_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *key_cache,
        const ds4_gpu_tensor *value_cache,
        uint32_t              pos0,
        uint32_t              n_tokens,
        uint32_t              cache_len,
        uint32_t              cache_cap,
        uint32_t              n_head,
        uint32_t              qk_dim,
        uint32_t              value_dim,
        bool                  cache_f16);

int ds4_gpu_glm_fill_selected_range_tensor(
        ds4_gpu_tensor *selected,
        uint32_t        n_selected);

int ds4_gpu_glm_fill_selected_range_batch_tensor(
        ds4_gpu_tensor *selected,
        uint32_t        n_tokens,
        uint32_t        pos0,
        uint32_t        n_selected,
        uint32_t        pad_row);

int ds4_gpu_glm_indexer_rope_tail_tensor(
        ds4_gpu_tensor *x,
        uint32_t        n_tokens,
        uint32_t        n_head,
        uint32_t        head_dim,
        uint32_t        rot_dim,
        uint32_t        pos0,
        uint32_t        n_ctx_orig,
        float           freq_base,
        float           freq_scale,
        float           ext_factor,
        float           attn_factor,
        float           beta_fast,
        float           beta_slow);

int ds4_gpu_glm_indexer_score_one_tensor(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *indexer_key_cache,
        uint32_t              n_rows,
        uint32_t              n_head,
        uint32_t              head_dim,
        float                 scale,
        bool                  cache_f16);

int ds4_gpu_glm_indexer_scores_batch_tensor(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *indexer_key_cache,
        uint32_t              n_rows,
        uint32_t              n_tokens,
        uint32_t              pos0,
        uint32_t              n_head,
        uint32_t              head_dim,
        float                 scale,
        bool                  cache_f16);

int ds4_gpu_glm_qk_lowrank_q8_0_tensor(
        ds4_gpu_tensor       *qk_low,
        const ds4_gpu_tensor *q,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_dim);

int ds4_gpu_glm_qk_lowrank_q8_0_batch_tensor(
        ds4_gpu_tensor       *qk_low,
        const ds4_gpu_tensor *q,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              n_tokens,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_dim);

int ds4_gpu_glm_qk_lowrank_typed_tensor(
        ds4_gpu_tensor       *qk_low,
        const ds4_gpu_tensor *q,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              weight_type,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_dim);

int ds4_gpu_glm_qk_lowrank_typed_batch_tensor(
        ds4_gpu_tensor       *qk_low,
        const ds4_gpu_tensor *q,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              weight_type,
        uint32_t              n_tokens,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_dim);

int ds4_gpu_glm_value_project_q8_0_batch_heads_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *lora,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              n_tokens,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              value_dim);

int ds4_gpu_glm_value_project_typed_batch_heads_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *lora,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              weight_type,
        uint32_t              n_tokens,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              value_dim);

int ds4_gpu_glm_attention_indexed_decode_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              value_weight_offset,
        const ds4_gpu_tensor *selected,
        uint32_t              n_selected,
        uint32_t              cache_cap,
        bool                  cache_f16,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              value_dim,
        uint32_t              n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow);

int ds4_gpu_rope_tail_decode_rows_tensor(
        ds4_gpu_tensor                     *x,
        const ds4_gpu_attention_decode_row *rows,
        uint32_t                            n_rows,
        uint32_t                            n_head,
        uint32_t                            head_dim,
        uint32_t                            n_rot,
        uint32_t                            n_ctx_orig,
        bool                                inverse,
        float                               freq_base,
        float                               freq_scale,
        float                               ext_factor,
        float                               attn_factor,
        float                               beta_fast,
        float                               beta_slow);

int ds4_gpu_glm_attention_indexed_decode_typed_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              value_weight_offset,
        uint32_t              value_weight_type,
        const ds4_gpu_tensor *selected,
        uint32_t              n_selected,
        uint32_t              cache_cap,
        bool                  cache_f16,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              value_dim,
        uint32_t              n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow);

int ds4_gpu_glm_attention_indexed_decode_split_group8_tensor(
        ds4_gpu_tensor       *heads,
        ds4_gpu_tensor       *partial_lora,
        ds4_gpu_tensor       *partial_ms,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              value_weight_offset,
        const ds4_gpu_tensor *selected,
        uint32_t              n_selected,
        bool                  selected_rows_valid,
        uint32_t              cache_cap,
        bool                  cache_f16,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              value_dim,
        uint32_t              n_ctx_orig,
        uint32_t              block_rows,
        uint32_t              n_blocks,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow);

int ds4_gpu_glm_attention_indexed_decode_split_group8_typed_tensor(
        ds4_gpu_tensor       *heads,
        ds4_gpu_tensor       *partial_lora,
        ds4_gpu_tensor       *partial_ms,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              value_weight_offset,
        uint32_t              value_weight_type,
        const ds4_gpu_tensor *selected,
        uint32_t              n_selected,
        bool                  selected_rows_valid,
        uint32_t              cache_cap,
        bool                  cache_f16,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              value_dim,
        uint32_t              n_ctx_orig,
        uint32_t              block_rows,
        uint32_t              n_blocks,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow);

int ds4_gpu_glm_attention_indexed_batch_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              value_weight_offset,
        const ds4_gpu_tensor *selected,
        uint32_t              n_tokens,
        uint32_t              n_selected,
        uint32_t              cache_cap,
        bool                  cache_f16,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              value_dim,
        uint32_t              n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow);

int ds4_gpu_glm_attention_indexed_batch_typed_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              value_weight_offset,
        uint32_t              value_weight_type,
        const ds4_gpu_tensor *selected,
        uint32_t              n_tokens,
        uint32_t              n_selected,
        uint32_t              cache_cap,
        bool                  cache_f16,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              value_dim,
        uint32_t              n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow);

int ds4_gpu_sort_i32_rows_asc_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *src,
        uint32_t              row_width,
        uint32_t              n_rows);

int ds4_gpu_glm_attention_indexed_batch_lora_tensor(
        ds4_gpu_tensor       *lora_out,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        const ds4_gpu_tensor *selected,
        uint32_t              n_tokens,
        uint32_t              n_selected,
        uint32_t              cache_cap,
        bool                  cache_f16,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow);

int ds4_gpu_glm_attention_indexed_batch_lora_causal_tensor(
        ds4_gpu_tensor       *lora_out,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        uint32_t              n_tokens,
        uint32_t              pos0,
        uint32_t              n_selected,
        uint32_t              cache_cap,
        bool                  cache_f16,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow);

int ds4_gpu_glm_attention_indexed_batch_lora_valid_tensor(
        ds4_gpu_tensor       *lora_out,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        const ds4_gpu_tensor *selected,
        uint32_t              n_tokens,
        uint32_t              n_selected,
        uint32_t              cache_cap,
        bool                  cache_f16,
        uint32_t              n_head,
        uint32_t              kv_lora_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        uint32_t              n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow);

int ds4_gpu_glm_attention_flash_staged_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *key_cache,
        const ds4_gpu_tensor *value_cache,
        uint32_t              pos0,
        uint32_t              n_tokens,
        uint32_t              cache_len,
        uint32_t              cache_cap,
        uint32_t              n_head,
        uint32_t              qk_dim,
        uint32_t              value_dim,
        bool                  cache_f16);

int ds4_gpu_glm_attention_flash_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *key_cache,
        const ds4_gpu_tensor *value_cache,
        uint32_t              pos0,
        uint32_t              n_tokens,
        uint32_t              cache_len,
        uint32_t              cache_cap,
        uint32_t              n_head,
        uint32_t              qk_dim,
        uint32_t              value_dim,
        bool                  cache_f16);

/* Release decode fused KV finalizer: after the standalone RoPE kernel, this
 * performs DS4's FP8 non-RoPE KV round trip and writes the F16-rounded raw
 * attention cache row in one dispatch. */
int ds4_gpu_kv_fp8_store_raw_tensor(
        ds4_gpu_tensor *kv,
        ds4_gpu_tensor *raw_cache,
        uint32_t          raw_cap,
        uint32_t          row,
        uint32_t          head_dim,
        uint32_t          n_rot);

/* Exact multi-session form of the decode KV finalizer. KV rows are
 * contiguous, while each output row is written to its session-private cache. */
int ds4_gpu_kv_fp8_store_raw_decode_rows_tensor(
        ds4_gpu_tensor        *kv,
        ds4_gpu_tensor *const *raw_caches,
        const uint32_t        *raw_caps,
        const uint32_t        *raw_rows,
        uint32_t               n_rows,
        uint32_t               head_dim,
        uint32_t               n_rot);

/* Reference/raw-cache primitive kept for prefill and diagnostics.  Decode uses
 * ds4_gpu_kv_fp8_store_raw_tensor unless a diagnostic reference path is
 * explicitly selected by the graph driver. */
int ds4_gpu_store_raw_kv_tensor(
        ds4_gpu_tensor       *raw_cache,
        const ds4_gpu_tensor *kv,
        uint32_t                raw_cap,
        uint32_t                row,
        uint32_t                head_dim);

int ds4_gpu_store_raw_kv_batch_tensor(
        ds4_gpu_tensor       *raw_cache,
        const ds4_gpu_tensor *kv,
        uint32_t                raw_cap,
        uint32_t                pos0,
        uint32_t                n_tokens,
        uint32_t                head_dim);

/* =========================================================================
 * KV Compression and Attention.
 * =========================================================================
 *
 * Compressed layers maintain rolling score/KV state and append pooled rows at
 * ratio boundaries.  Attention kernels consume raw SWA rows, compressed rows,
 * and optional indexer masks.
 */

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
        bool                    defer_finalize);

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
        uint32_t                n_tokens);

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
        float                   rms_eps);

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
        float                   rms_eps);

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
        uint32_t                pos0);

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
        uint32_t                head_dim);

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
        int                    *fused_inv_rope);

/* Multi-session decode over contiguous Q/head rows and private KV caches.
 * The row table is copied into CUDA launch parameters, so no device-side
 * descriptor upload or synchronization is required. */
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
        float                                 beta_slow);
/* Diagnostic/public form of the dk=512 gathered decode-attention KV staging
 * step. The compressed source must be F16; dst writes chronological raw-ring
 * rows followed by compressed rows and must not overlap either source. */
int ds4_gpu_flash_kv_stage_f16_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        uint32_t                n_raw,
        const ds4_gpu_tensor *comp,
        uint32_t                comp_is_f16,
        uint32_t                n_comp,
        uint32_t                head_dim);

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
        uint32_t                head_dim);

/* P4 (AUDIT-2026-08-18 §6.4): Sparse-Attention early-exit instrumentation.
 * When DS4_VK_ATTN_SKIP_TAU is set, the prefill attention kernel counts
 * {blocks_faced, blocks_skipped} into a coherent scratch; these let the
 * harness/telemetry measure the skip rate. get() copies the current
 * values (returns 1 if the counter exists, 0 otherwise); reset() zeroes
 * it (for per-case deltas). */
int  ds4_gpu_attn_skip_stat_get(uint32_t out[2]);
void ds4_gpu_attn_skip_stat_reset(void);

/* A11: dispatch counters of the four prefill attention consumers
 * (0=dense, 1=tiled, 2=coopmat, 3=skip).  Lets a gate assert the kernel
 * it believes it measured actually ran.  The counters are process-wide
 * and reset explicitly by the caller. */
void ds4_gpu_attn_prefill_dispatch_counts(uint64_t out[4]);
void ds4_gpu_attn_prefill_dispatch_counts_reset(void);

/* A04: dense Q8_0 coopmat dispatch counter (whole batch or tail prefix). */
uint64_t ds4_gpu_q8_cm_dispatch_count(void);
void ds4_gpu_q8_cm_dispatch_count_reset(void);

/* Rectangular raw prefill attention: q is a view of the n_q query rows at
 * token positions [q_row0, q_row0 + n_q) of the chunk, raw_kv keeps all
 * n_kv rows, heads receives n_q output rows.  Used by the TP prefill row
 * split; the square entry above is the q_row0 = 0, n_q = n_kv case. */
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
        uint32_t                head_dim);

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
        uint32_t                head_dim);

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
        uint32_t                head_dim);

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
        uint32_t                head_dim);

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
        uint32_t                head_dim);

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
        uint32_t                head_dim);

/* Rectangular static-mixed prefill attention: q is a view of the n_q query
 * rows at token positions [q_row0, q_row0 + n_q) of the chunk, while raw_kv
 * keeps all n_tokens rows and comp_kv all n_comp compressed keys.  Used by
 * the TP prefill row split; the square entry above is q_row0 = 0,
 * n_q = n_tokens. */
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
        uint32_t                head_dim);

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
        uint32_t                head_dim);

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
        uint32_t                n_tokens);
int ds4_gpu_attention_output_q4_K_batch_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *low,
        ds4_gpu_tensor       *group_tmp,
        ds4_gpu_tensor       *low_tmp,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                out_b_offset,
        uint32_t                out_b_type,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups,
        uint64_t                out_dim,
        const ds4_gpu_tensor *heads,
        uint32_t                n_tokens);

int ds4_gpu_attention_output_q8_batch_f16_tensor(
        ds4_gpu_tensor       *out_h,
        ds4_gpu_tensor       *low,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                out_b_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups,
        uint64_t                out_dim,
        const ds4_gpu_tensor *heads,
        uint32_t                n_tokens);

int ds4_gpu_attention_output_low_q8_tensor(
        ds4_gpu_tensor       *low,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups,
        const ds4_gpu_tensor *heads);
int ds4_gpu_attention_output_low_q4_K_slice_tensor(
        ds4_gpu_tensor       *low,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                group0,
        uint32_t                group_cnt,
        const ds4_gpu_tensor *heads);

int ds4_gpu_attention_output_low_q8_rows_exact_tensor(
        ds4_gpu_tensor       *low,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups_total,
        uint32_t                group0,
        uint32_t                group_cnt,
        const ds4_gpu_tensor *heads,
        uint32_t                n_rows);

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
        const ds4_gpu_tensor *heads);

/* =========================================================================
 * Router, Shared Expert, and Routed MoE.
 * =========================================================================
 *
 * These kernels implement the FFN body: router probabilities/top-k or hash
 * routing, shared SwiGLU, and the IQ2_XXS/Q2_K/Q4_K routed experts.
 */

int ds4_gpu_swiglu_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *up,
        uint32_t                n,
        float                   clamp,
        float                   weight);

/* Qwen4Exp HC post-processing primitives. These optional hooks keep the
 * quantized HC projections and the recurrent graph on their existing paths
 * while moving the HC-specific elementwise work to the device. */
int ds4_gpu_qwen_hc_silu_scale_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        uint32_t              n,
        float                 scale);

/* Reconstruct the CPU Qwen Q8_0 activation round-trip on the device. Each
 * 32-value block uses an F16-rounded absmax/127 scale and writes F32 output. */
int ds4_gpu_qwen_q8_reconstruct_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        uint32_t              n);

int ds4_gpu_qwen_hc_reduce_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *norm,
        const ds4_gpu_tensor *up,
        uint32_t              n_embd,
        uint32_t              n_hc);

int ds4_gpu_qwen_hc_combine_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *residual,
        const ds4_gpu_tensor *block,
        const ds4_gpu_tensor *inject,
        uint32_t              n_embd,
        uint32_t              n_hc);

/* Qwen full-attention and PLE elementwise stages. These remain separate
 * kernels so the executor can keep all intermediate vectors in one ordered
 * device command sequence. */
int ds4_gpu_qwen_split_q_gate_tensor(
        ds4_gpu_tensor       *q,
        ds4_gpu_tensor       *gate,
        const ds4_gpu_tensor *interleaved,
        uint32_t              n_head,
        uint32_t              head_dim);

int ds4_gpu_qwen_sigmoid_mul_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *value,
        const ds4_gpu_tensor *gate,
        uint32_t              n);

int ds4_gpu_qwen_sigmoid_scale_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *value,
        const ds4_gpu_tensor *scalar,
        uint32_t              n);

int ds4_gpu_qwen_ple_gate_mix_tensor(
        ds4_gpu_tensor       *gated,
        ds4_gpu_tensor       *inject,
        const ds4_gpu_tensor *key,
        const ds4_gpu_tensor *query,
        const ds4_gpu_tensor *value,
        uint32_t              n_embd,
        uint32_t              n_hc);
int ds4_gpu_qwen_f16_round_tensor(ds4_gpu_tensor       *dst,
                                  const ds4_gpu_tensor *src,
                                  uint32_t              n);

/* Qwen4Exp Gated DeltaNet decode for one token.  The state is persistent and
 * laid out as [value_head][key_dim][value_dim] in F32.  q/k are
 * [qk_head][key_dim], v/z are [value_head][value_dim], and decay/beta are
 * [value_head].  The norm vector is read from the registered model map. */
int ds4_gpu_qwen_gdn_decode_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *state,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v,
        const ds4_gpu_tensor *decay,
        const ds4_gpu_tensor *beta,
        const ds4_gpu_tensor *z,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              norm_offset,
        uint32_t              qk_heads,
        uint32_t              value_heads,
        uint32_t              key_dim,
        uint32_t              value_dim,
        float                 eps,
        uint32_t              head_base,
        uint32_t              head_stride,
        uint32_t              qk_head_base);

/* Same GDN recurrence for a token-major prefill chunk. Tokens are walked in
 * order inside the dispatch, so state/output are equivalent to sequential
 * decode calls and the state remains usable by the next chunk. */
int ds4_gpu_qwen_gdn_prefill_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *state,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v,
        const ds4_gpu_tensor *decay,
        const ds4_gpu_tensor *beta,
        const ds4_gpu_tensor *z,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              norm_offset,
        uint32_t              n_tokens,
        uint32_t              qk_heads,
        uint32_t              value_heads,
        uint32_t              key_dim,
        uint32_t              value_dim,
        float                 eps,
        uint32_t              head_base,
        uint32_t              head_stride,
        uint32_t              qk_head_base);

/* Batched GDN prefill variant: four columns of one value head share
 * normalized Q/K tiles while preserving the sequential token loop. */
int ds4_gpu_qwen_gdn_prefill_col4_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *state,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v,
        const ds4_gpu_tensor *decay,
        const ds4_gpu_tensor *beta,
        const ds4_gpu_tensor *z,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              norm_offset,
        uint32_t              n_tokens,
        uint32_t              qk_heads,
        uint32_t              value_heads,
        uint32_t              key_dim,
        uint32_t              value_dim,
        float                 eps,
        uint32_t              head_base,
        uint32_t              head_stride,
        uint32_t              qk_head_base);

/* P2 direct-prefix GDN recurrence: B_0 is read from `state_in`, the final
 * state is written to `state_out` and B_1..B_{M-1} are written directly by the
 * shard kernel into the `snaps` entries.  Per-token arithmetic is the same
 * shared decode routine. */
int ds4_gpu_qwen_gdn_recurrence_snap_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *state_in,
        ds4_gpu_tensor       *state_out,
        ds4_gpu_tensor *const *snaps,
        uint32_t              n_snaps,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v,
        const ds4_gpu_tensor *decay,
        const ds4_gpu_tensor *beta,
        const ds4_gpu_tensor *z,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              norm_offset,
        uint32_t              n_tokens,
        uint32_t              qk_heads,
        uint32_t              value_heads,
        uint32_t              key_dim,
        uint32_t              value_dim,
        float                 eps);

/* Causal QKV projection convolution for the decode front-end. The conv1d
 * payload is F32 and stored as [channel][tap], while history is chronological
 * [history_token][channel] and remains persistent across calls. */
int ds4_gpu_qwen_gdn_conv_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *history,
        const ds4_gpu_tensor *qkv,
        const void            *model_map,
        uint64_t               model_size,
        uint64_t               conv_offset,
        uint32_t               n_tokens,
        uint32_t               channels,
        uint32_t               conv_kernel,
        uint32_t               dilation,
        uint32_t               history_tokens);

/* TP dense split of the same convolution: convolve only the contiguous
 * channel window [channel_offset, channel_offset + channel_count) of the
 * full `channels`-wide row.  The Q/K channels stay replicated and the V
 * channels are split by value head, so each rank commits only the history
 * it consumes. */
int ds4_gpu_qwen_gdn_conv_window_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *history,
        const ds4_gpu_tensor *qkv,
        const void            *model_map,
        uint64_t               model_size,
        uint64_t               conv_offset,
        uint32_t               n_tokens,
        uint32_t               channels,
        uint32_t               channel_offset,
        uint32_t               channel_count,
        uint32_t               conv_kernel,
        uint32_t               dilation,
        uint32_t               history_tokens);

/* Same as the planar batch form, but restricted to the channel window
 * [channel_offset, channel_offset + channel_count): the TP dense front-end
 * split runs one call for Q/K and one for the rank's V window while the
 * output keeps the three-plane layout the batch recurrence reads. */
int ds4_gpu_qwen_gdn_conv_planar_window_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *history,
        const ds4_gpu_tensor *qkv,
        const void            *model_map,
        uint64_t               model_size,
        uint64_t               conv_offset,
        uint32_t               n_tokens,
        uint32_t               channels,
        uint32_t               qk_channels,
        uint32_t               plane_tokens,
        uint32_t               channel_offset,
        uint32_t               channel_count,
        uint32_t               conv_kernel,
        uint32_t               dilation,
        uint32_t               history_tokens);

/* Batch form of the same causal convolution. The input remains interleaved
 * [token][Q|K|V], while the output is written as three token-major planes
 * [Q][K][V], matching ds4_gpu_qwen_gdn_prefill_tensor's views. plane_tokens
 * is the fixed stride of each plane and must be >= n_tokens. */
int ds4_gpu_qwen_gdn_conv_planar_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *history,
        const ds4_gpu_tensor *qkv,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              conv_offset,
        uint32_t              n_tokens,
        uint32_t              channels,
        uint32_t              qk_channels,
        uint32_t              plane_tokens,
        uint32_t              conv_kernel,
        uint32_t              dilation,
        uint32_t              history_tokens);

/* Transform compact GDN alpha/beta logits on the device. The model vectors
 * are F32 [n_heads] at the supplied GGUF offsets; logits and outputs are
 * token-major F32 [n_tokens][n_heads]. */
int ds4_gpu_qwen_gdn_coefficients_tensor(
        ds4_gpu_tensor       *decay,
        ds4_gpu_tensor       *beta,
        const ds4_gpu_tensor *alpha,
        const ds4_gpu_tensor *beta_logits,
        const void            *model_map,
        uint64_t               model_size,
        uint64_t               a_log_offset,
        uint64_t               dt_bias_offset,
        uint32_t               n_tokens,
        uint32_t               n_heads);

int ds4_gpu_add_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *a,
        const ds4_gpu_tensor *b,
        uint32_t                n);

int ds4_gpu_add3_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *a,
        const ds4_gpu_tensor *b,
        const ds4_gpu_tensor *c,
        uint32_t                n);

int ds4_gpu_directional_steering_project_tensor(
        ds4_gpu_tensor       *x,
        const ds4_gpu_tensor *directions,
        uint32_t                layer,
        uint32_t                width,
        uint32_t                rows,
        float                   scale);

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
        const ds4_gpu_tensor *logits);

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
        uint32_t                n_tokens);

int ds4_gpu_glm_router_select_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                bias_offset,
        const ds4_gpu_tensor *logits,
        uint32_t                n_expert,
        uint32_t                n_expert_used,
        float                   expert_weight_scale);

int ds4_gpu_glm_router_select_batch_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                bias_offset,
        const ds4_gpu_tensor *logits,
        uint32_t                n_expert,
        uint32_t                n_expert_used,
        float                   expert_weight_scale,
        uint32_t                n_tokens);

int ds4_gpu_glm_routed_moe_one_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                down_offset,
        uint32_t                gate_type,
        uint32_t                up_type,
        uint32_t                down_type,
        uint64_t                gate_expert_bytes,
        uint64_t                gate_row_bytes,
        uint64_t                up_expert_bytes,
        uint64_t                up_row_bytes,
        uint64_t                down_expert_bytes,
        uint64_t                down_row_bytes,
        uint32_t                expert_in_dim,
        uint32_t                expert_mid_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t                n_total_expert,
        uint32_t                n_expert,
        uint32_t                layer_index,
        const ds4_gpu_tensor *x,
        bool                    force_resident);

int ds4_gpu_glm_routed_moe_batch_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                down_offset,
        uint32_t                gate_type,
        uint32_t                up_type,
        uint32_t                down_type,
        uint64_t                gate_expert_bytes,
        uint64_t                gate_row_bytes,
        uint64_t                up_expert_bytes,
        uint64_t                up_row_bytes,
        uint64_t                down_expert_bytes,
        uint64_t                down_row_bytes,
        uint32_t                expert_in_dim,
        uint32_t                expert_mid_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t                n_total_expert,
        uint32_t                n_expert,
        uint32_t                layer_index,
        const ds4_gpu_tensor *x,
        uint32_t                n_tokens,
        uint32_t                mid_token_stride,
        bool                    force_resident);

int ds4_gpu_glm_routed_moe_batch_direct_scalar_q4_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                down_offset,
        uint32_t                gate_type,
        uint32_t                up_type,
        uint32_t                down_type,
        uint64_t                gate_expert_bytes,
        uint64_t                gate_row_bytes,
        uint64_t                up_expert_bytes,
        uint64_t                up_row_bytes,
        uint64_t                down_expert_bytes,
        uint64_t                down_row_bytes,
        uint32_t                expert_in_dim,
        uint32_t                expert_mid_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t                n_total_expert,
        uint32_t                n_expert,
        uint32_t                layer_index,
        const ds4_gpu_tensor *x,
        uint32_t                n_tokens,
        uint32_t                mid_token_stride);

int ds4_gpu_routed_moe_set_selected_override(const int32_t *selected, uint32_t n_selected);
void ds4_gpu_set_glm_mtp_verify_mode(bool enabled);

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
        uint32_t              n_hc);

int ds4_gpu_routed_moe_one_owned_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *experts,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint64_t              down_offset,
        uint32_t              gate_type,
        uint32_t              down_type,
        uint64_t              gate_expert_bytes,
        uint64_t              gate_row_bytes,
        uint64_t              down_expert_bytes,
        uint64_t              down_row_bytes,
        uint32_t              expert_in_dim,
        uint32_t              expert_mid_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t              n_total_expert,
        uint32_t              n_expert,
        uint32_t              resident_expert_base,
        uint32_t              resident_expert_count,
        float                 clamp,
        const ds4_gpu_tensor *x,
        ds4_gpu_tensor       *down_output,
        bool                  pack_fixed3,
        ds4_gpu_tensor       *shared_prequant);

int ds4_gpu_routed_moe_batch_owned_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *experts,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint64_t              down_offset,
        uint32_t              gate_type,
        uint32_t              down_type,
        uint64_t              gate_expert_bytes,
        uint64_t              gate_row_bytes,
        uint64_t              down_expert_bytes,
        uint64_t              down_row_bytes,
        uint32_t              expert_in_dim,
        uint32_t              expert_mid_dim,
        uint32_t              out_dim,
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        uint32_t              n_total_expert,
        uint32_t              n_expert,
        uint32_t              resident_expert_base,
        uint32_t              resident_expert_count,
        float                 clamp,
        const ds4_gpu_tensor *x,
        uint32_t              layer_index,
        uint32_t              n_tokens,
        bool                 *mid_is_f16);

int ds4_gpu_routed_moe_owned_slots_combine_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *home_slots,
        const ds4_gpu_tensor *peer_slots,
        const ds4_gpu_tensor *selected,
        uint32_t              out_dim,
        uint32_t              expert_split);

int ds4_gpu_routed_moe_owned_slots_combine_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *home_slots,
        const ds4_gpu_tensor *peer_slots,
        const ds4_gpu_tensor *selected,
        uint32_t              out_dim,
        uint32_t              expert_split,
        uint32_t              rows);

int ds4_gpu_routed_moe_owned_packed_combine_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *home_slots,
        const ds4_gpu_tensor *peer_packed,
        const ds4_gpu_tensor *selected,
        uint32_t              out_dim,
        uint32_t              expert_split);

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
        bool                    force_resident);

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
        bool                    force_resident);

/* Campanha B (2026-09-22): o consumidor fundido sum6 lê só o `mid`; os
 * stores de diagnóstico gate/up do par roteado podem ser desligados pelo
 * motor quando nenhum dump os pede.  O default é ligado (parity/microbench
 * e harnesses continuam lendo gate/up).  Backends sem par Q8_K ignoram. */
void ds4_gpu_moe_set_pair_gate_up_store(bool enable);

/* AUDIT-2026-10-07 §8 campanha 1: dispatch counter of the Q4_K x Q8_K
 * packed/DP4 decode M=1 path (Vulkan).  Used by the parity gate to prove
 * the M1 path ran instead of the F32 fallback.  Other backends: 0. */
uint64_t ds4_gpu_moe_q4k_m1_count(void);

/* Rank 13: liga/desliga o caminho cooperative-matrix f16 do dense Q8_0.
 * O engine chama no init com base na família (só DeepSeek V4; o contrato
 * f16 foi validado lá).  Backends sem coopmat ignoram. */
void ds4_gpu_set_q8_coopmat(bool enable);

/* Geometria larga (256 lanes/row) do RMSNorm em shapes n>=256.  O engine
 * liga no init com base na família (DeepSeek V4; gates byte-exatos de
 * outras famílias ficam no narrow).  Backends sem o kernel ignoram. */
void ds4_gpu_set_wide_rms_norm(bool enable);

/* Matvec f16 wide (256 lanes/row) para n_tok=1 (HC/router/output head).
 * Mesmo gate de familia (DeepSeek V4) e kill switch DS4_VK_F16_WIDE=0. */
void ds4_gpu_set_wide_f16_mv(bool enable);

/* true se o backend usa o scratch `experts`/down do MoE roteado (o Vulkan
 * não usa: o sum6 fundido lê os pesos down direto do mapa).  O motor aloca
 * o scratch só quando o backend precisa. */
bool ds4_gpu_routed_moe_down_scratch_needed(void);

/* =========================================================================
 * Hyper-Connection Kernels.
 * =========================================================================
 *
 * HC kernels reduce four residual streams before a sublayer and expand the
 * sublayer output back into four streams afterward.
 */

int ds4_gpu_hc_split_sinkhorn_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *mix,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                scale_offset,
        uint64_t                base_offset,
        uint32_t                n_hc,
        uint32_t                sinkhorn_iters,
        float                   eps);

int ds4_gpu_hc_weighted_sum_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *weights,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_hc_weighted_sum_split_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc);

/* Release decode fused HC pre-sublayer operation: split the HC mixer and
 * immediately reduce four HC streams into the active 4096-wide sublayer row. */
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
        float                   eps);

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
        float                   norm_eps);

int ds4_gpu_hc_rms_norm_mix_f16_available(void);
int ds4_gpu_hc_rms_norm_mix_f16_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              n,
        uint32_t              out_dim,
        float                 eps);

/* Batched HC RMSNorm followed by its narrow F16 mixer projection. On the
 * tuned Metal path, scale_scratch stores one float per row instead of the
 * full normalized HC tensor; other shapes retain the established fallback. */
int ds4_gpu_hc_rms_scale_project_f16_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *scale_scratch,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                in_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *x,
        uint32_t                n_rows,
        float                   eps);

#ifdef __APPLE__
int ds4_gpu_hc_rms_norm_mix_split_norm_f16_tensor(
        ds4_gpu_tensor       *mix,
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *norm_out,
        ds4_gpu_tensor       *split,
        const ds4_gpu_tensor *residual_hc,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              mix_weight_offset,
        uint64_t              scale_offset,
        uint64_t              base_offset,
        uint64_t              norm_weight_offset,
        uint32_t              n,
        uint32_t              mix_dim,
        uint32_t              n_embd,
        uint32_t              n_hc,
        uint32_t              sinkhorn_iters,
        float                 eps,
        float                 hc_eps,
        float                 norm_eps);

#endif
int ds4_gpu_output_hc_weights_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *pre,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                scale_offset,
        uint64_t                base_offset,
        uint32_t                n_hc,
        float                   eps);

int ds4_gpu_hc_expand_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *post,
        const ds4_gpu_tensor *comb,
        uint32_t                n_embd,
        uint32_t                n_hc);
int ds4_gpu_hc_expand_add_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *post,
        const ds4_gpu_tensor *comb,
        uint32_t                n_embd,
        uint32_t                n_hc);


int ds4_gpu_hc_expand_add_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *post,
        const ds4_gpu_tensor *comb,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_hc_expand_split_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_hc_expand_split_half_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out_h,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_hc_expand_add_split_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_hc_expand_add_split_half_add_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add_h,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc);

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
        uint32_t                n_hc);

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
        uint32_t                n_hc);

int ds4_gpu_shared_down_hc_expand_owned_q8_0_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *shared_out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *shared_mid,
        const ds4_gpu_tensor *home_slots,
        const ds4_gpu_tensor *peer_packed,
        const ds4_gpu_tensor *selected,
        uint32_t                expert_split,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc);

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
        uint32_t                n_hc);

/* Decode-island CUDA graph capture (CUDA backend; Metal/ROCm/CPU stub it
 * out and stay eager).  Design ported from the Entrpi/ds4 batched-serving
 * fork's per-layer decode graph capture.  The key identifies a captured
 * island: layer, island index, and the activation buffers whose addresses
 * the captured kernels bake in.  ds4_cuda.cu mirrors this struct
 * byte-for-byte (it does not include this header); keep both in sync. */
typedef struct ds4_decode_graph_key {
    uint32_t il;
    uint32_t island;    /* 0: layer top to pre-rope; 1: attn-out to layer end */
    uint32_t variant;
    uint32_t _pad;
    void    *cur_hc;
    void    *after_attn_hc;
    void    *after_ffn_hc;
    void    *attn_norm;
} ds4_decode_graph_key;

int  ds4_gpu_decode_graphs_supported(void);
/* 1: replayed (island already executed; skip encoding it)
 * 0: capturing (encode the island, then call _end)
 * -1: run eagerly */
int  ds4_gpu_decode_graph_begin(const ds4_decode_graph_key *key);
/* 0: capture committed and launched; -1: capture failed (entry retired;
 * the caller must re-encode the island eagerly -- no work was executed). */
int  ds4_gpu_decode_graph_end(const ds4_decode_graph_key *key);
void ds4_gpu_decode_graph_abort(const ds4_decode_graph_key *key);
void ds4_gpu_decode_graphs_invalidate(void);

#ifdef __cplusplus
}
#endif

#endif
