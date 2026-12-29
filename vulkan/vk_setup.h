#ifndef DS4_VK_SETUP_H
#define DS4_VK_SETUP_H

/* vulkan/vk_setup.h — all Vulkan boilerplate in one place (Directive #4).
 *
 * Owns: instance, physical device selection, device/features, queue,
 * command pool, pipeline cache, timeline semaphore (event machinery),
 * and the active command-buffer state used by ds4_vulkan.c.
 *
 * The rest of the backend (vk_mem.c, ds4_vulkan.c) only talks to Vulkan
 * through this module + vk_pipeline.h, keeping the minimal-diffusion
 * goal of the project.
 */

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan.h>
#include "../ds4_gpu.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Optional Qwen TP gate-boundary audit hooks implemented by the Vulkan
 * backend.  They are no-ops unless DS4_QWEN_GATE_AUDIT=1. */
void ds4_gpu_tp_audit_mark(ds4_tp_audit_phase phase);
void ds4_gpu_tp_audit_vk_op(const char *op, double elapsed_ms);

/* Tuned for Radeon 780M (RDNA3, Wave32) but validated on any RADV device.
 * Kernel dispatch geometry assumes a 32-lane subgroup; pipelines request
 * requiredSubgroupSize=32 and init fails hard if the device cannot do it
 * (the 780M can; so can the RX 9070 test machine). */
#define DS4_VK_WAVE32 32u
#define DS4_VK_WAVE64 64u

typedef struct ds4_vk_context {
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice device;

    uint32_t queue_family;
    VkQueue queue;

    VkCommandPool cmd_pool;
    VkPipelineCache pipeline_cache;

    /* Timeline semaphore used for the ds4_gpu_*_selected_readback event
     * machinery and for end-of-batch sequencing. Values map 1:1 to the
     * uint64 event values the engine passes around. */
    VkSemaphore timeline;
    uint64_t timeline_value;

    /* Capability report (queried at init). */
    uint32_t api_version;
    uint32_t min_host_import_align;   /* VkPhysicalDeviceExternalMemoryHostPropertiesEXT */
    uint32_t subgroup_size;           /* device-reported subgroup size (properties) */
    uint32_t pipeline_subgroup_size;  /* OT-0.1: ACTUAL subgroup size of our
                                         pipelines (probe through the normal
                                         pipeline path; requiredSubgroupSize=32
                                         applied). 0 = probe not run. */
    bool     subgroup_size_control;
    bool     has_subgroup_clustered;
    bool     has_ext_mem_host;
    bool     has_coopmat;             /* VK_KHR_cooperative_matrix (optional) */
    bool     has_integer_dot4;        /* accelerated 4x8-bit packed dot */
    bool     debug_utils;
    bool     validation;
    bool     has_pipe_exec;        /* VK_KHR_pipeline_executable_properties */
    bool     has_global_priority;  /* VK_KHR/EXT_global_priority */
    bool     has_subgroup_size_control; /* VK_EXT_subgroup_size_control (required:
                                          * Wave32 everywhere + Wave64 for the
                                          * explicit 64-lane pipelines) */
    PFN_vkGetPipelineExecutableStatisticsKHR pfn_pipe_stats;
    PFN_vkGetPipelineExecutablePropertiesKHR pfn_pipe_props;
    PFN_vkGetPipelineExecutableInternalRepresentationsKHR pfn_pipe_ir;
    bool     capture_internal_reps; /* DS4_VK_CAPTURE_INTERNAL_REPS / DS4_VK_DUMP_ISA */
    char     device_name[128];
    uint64_t device_local_bytes;      /* heap sizes for the memory report */
    uint64_t host_visible_bytes;

    /* Driver-allocated memory selection (vk_mem.c): HOST_VISIBLE |
     * HOST_COHERENT type with the biggest backing heap (on UMA this is
     * the same DRAM as imported host memory, but WITHOUT the userptr
     * pinning -- amdgpu walks every userptr BO's pinned page list at each
     * CS, which costs ~10 ns/page/submission for large imports (measured:
     * 4 GiB import => ~9 ms/submit vs 0.4 ms driver-allocated; the 80 GiB
     * arena => ~170 ms/submit, the decode bottleneck). */
    uint32_t driver_mem_type;
    uint64_t max_alloc_size;          /* VkPhysicalDeviceMaintenance3Properties */

    /* Active command buffer (one at a time, like Metal's encoder model). */
    VkCommandBuffer cb;
    bool cb_active;
    bool cb_has_work;

    /* Decode-graph island capture target (ds4_vulkan.c).  While non-NULL,
     * ds4_vk_dispatch / fill / barrier record into this command buffer
     * instead of the frame cb.  The captured buffer is recorded once with
     * SIMULTANEOUS_USE and replayed (re-submitted) for every token whose
     * decode-graph key matches; it is owned by the decode-graph cache and
     * freed only at invalidate/cleanup, after a full timeline wait. */
    VkCommandBuffer capture_cb;

    /* Debug messenger (owned when validation/debug_utils active). */
    VkDebugUtilsMessengerEXT dbg_messenger;
} ds4_vk_context;

extern ds4_vk_context g_vk;

/* Init/shutdown. Returns nonzero on success. Prints actionable errors. */
int  ds4_vk_init(void);
void ds4_vk_shutdown(void);

/* Command-buffer lifecycle (Metal-encoder-like). */
VkCommandBuffer ds4_vk_begin_cb(void);              /* NULL on failure */
int  ds4_vk_submit_cb(bool wait);                   /* submit + signal timeline; wait=host-wait */
int  ds4_vk_pending_depth(void);                    /* in-flight submitted CB count (diagnostic) */
void ds4_vk_abort_cb(void);                         /* drop work, reset state */

/* Decode-graph island capture: route ds4_vk_dispatch/fill/barrier into an
 * externally-recorded command buffer (already begun by the caller).  While
 * a capture is active the frame cb is left untouched (it is submitted at
 * the island boundary by ds4_gpu_decode_graph_begin). */
int  ds4_vk_capture_begin(VkCommandBuffer cb);      /* 1 ok, 0 busy/error */
VkCommandBuffer ds4_vk_capture_end(void);           /* NULL if none; caller ends recording */
VkCommandBuffer ds4_vk_capture_active(void);        /* current target or NULL */

/* Submit an externally recorded, reusable command buffer (decode-graph
 * replay).  Signals the timeline (value+1) like ds4_vk_submit_cb but does
 * NOT retire the buffer: the caller owns it and must not free it while
 * the GPU may still execute it (wait first). */
int  ds4_vk_submit_cb_ref(VkCommandBuffer cb, bool wait);

/* Resolve the current recording target (capture cb when active, else the
 * frame cb; NULL when idle).  Used by fill/barrier helpers outside
 * ds4_vk_dispatch. */
VkCommandBuffer ds4_vk_target_cb(void);

/* Timeline helpers: current value, signal on the queue, host wait. */
uint64_t ds4_vk_timeline_value(void);
int ds4_vk_timeline_host_wait(uint64_t value);
int ds4_vk_timeline_host_wait_timeout(uint64_t value, uint64_t timeout_ns);
int ds4_vk_timeline_signal_host(uint64_t value);    /* CPU-side signal (rare) */
/* Stream-ordered TP gates (AUDIT-2026-08-15): the kick submits the
 * pre-gate batch and returns its timeline signal (the arrival marker);
 * the service thread must signal ds4_vk_gate_planned_signal() after the
 * exchange; the NEXT submit waits on the group's last planned signal.
 * ds4_vk_gate_reset() clears the group (tp shutdown). */
uint64_t ds4_vk_gate_kick(void);
uint64_t ds4_vk_gate_planned_signal(void);
void ds4_vk_gate_reset(void);

/* Convert a VkResult into a message with the failing op name. */
void ds4_vk_fail(const char *op, VkResult res);

/* GPU-side page touch (AUDIT-2026-08-15-fase6-stream-ordered §4): run the
 * touch kernel over a device range (one 4 B read per 4 KiB page) so the
 * GPUVM/GTT first-touch page-installation cost lands at load time, not
 * inside a gate arrival window. Synchronous (submits and waits). */
int ds4_vk_gpu_touch_range(uint64_t dev_addr, uint64_t bytes);

#ifdef __cplusplus
}
#endif

#endif /* DS4_VK_SETUP_H */
