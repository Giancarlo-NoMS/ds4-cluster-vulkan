#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>
#include <sys/stat.h>
#include <pthread.h>

#include "vk_setup.h"
#include "vk_mem.h"
#include "vk_pipeline.h"
#include "../ds4_workload.h"
#include "shaders/spv/vk_touch.spv.h"

ds4_vk_context g_vk;

static double ds4_vk_audit_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

/* ---- pipeline cache persistence (warm shader-compile cache across
 * runs: RADV compiles the ACO ISA at vkCreateComputePipelines, which
 * happens lazily during the first prefill; the driver cache makes
 * later runs skip the compile). Path: DS4_VK_PCACHE, else
 * $XDG_CACHE_HOME/ds4-vk-pipeline-cache.bin, else
 * $HOME/.cache/ds4-vk-pipeline-cache.bin. Stale data (driver/GPU
 * change) fails vkCreatePipelineCache and is retried empty. */
static const char *ds4_vk_pcache_path(void) {
    static char path[1024];
    static int done;
    if (done) return path;
    done = 1;
    const char *env = getenv("DS4_VK_PCACHE");
    if (env && *env) {
        snprintf(path, sizeof(path), "%s", env);
        return path;
    }
    const char *xdg = getenv("XDG_CACHE_HOME");
    const char *home = getenv("HOME");
    if (xdg && *xdg) {
        snprintf(path, sizeof(path), "%s", xdg);
        mkdir(path, 0700);
        snprintf(path, sizeof(path), "%s/ds4-vk-pipeline-cache.bin", xdg);
    } else if (home && *home) {
        snprintf(path, sizeof(path), "%s/.cache", home);
        mkdir(path, 0700);
        snprintf(path, sizeof(path), "%s/.cache/ds4-vk-pipeline-cache.bin",
                 home);
    } else {
        path[0] = 0;
    }
    return path;
}

static void *ds4_vk_pcache_load(size_t *sz) {
    const char *path = ds4_vk_pcache_path();
    if (!path[0]) return NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    void *buf = NULL;
    if (fseek(f, 0, SEEK_END) == 0) {
        long n = ftell(f);
        if (n > 0 && n < (1L << 30) && fseek(f, 0, SEEK_SET) == 0) {
            buf = malloc((size_t)n);
            if (buf && fread(buf, 1, (size_t)n, f) != (size_t)n) {
                free(buf);
                buf = NULL;
            } else if (buf) {
                *sz = (size_t)n;
            }
        }
    }
    fclose(f);
    return buf;
}

static void ds4_vk_pcache_save(const void *data, size_t sz) {
    const char *path = ds4_vk_pcache_path();
    if (!path[0] || !data || sz == 0) return;
    /* atomic: temp file + rename (a crash mid-write never leaves a
     * truncated cache the loader would have to reject). */
    char tmp[1100];
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) return;
    const int ok = fwrite(data, 1, sz, f) == sz;
    fclose(f);
    if (ok) {
        rename(tmp, path);
    } else {
        remove(tmp);
    }
}

/* Retired command buffers waiting for the GPU to finish (freeing a pending
 * command buffer is undefined behavior: RADV silently drops the work).
 * Drained at wait points. 4096 slots: the engine flushes per layer during
 * prefill (43+ layers) without waiting, so 64 overflowed on the first
 * model run. */
/* Pending submitted command buffers, retired once the GPU has signaled
 * their timeline value. H1: the pair {cb, signal} lets the drain free
 * only the CBs the waited timeline actually covers -- the old flat list
 * freed SUBMITTED, still-in-flight CBs whenever a wait for an older
 * value drained the whole list (latent UB for the Phase-6/streaming
 * wait patterns: signal_selected_readback waits for values older than
 * the newest submit). */
typedef struct ds4_vk_pending {
    VkCommandBuffer cb;
    uint64_t signal;
    /* OT-0.3: query-pool pair range recorded into this cb (0 = none). */
    uint32_t ts_first, ts_n, ts_gen;
} ds4_vk_pending;
#define DS4_VK_MAX_PENDING 4096
static ds4_vk_pending g_pending_cbs[DS4_VK_MAX_PENDING];
static int g_n_pending_cbs;

static void ds4_vk_pending_drain(void);

static void ds4_vk_pending_push(VkCommandBuffer cb, uint64_t signal) {
    uint32_t ts_first = 0, ts_n = 0, ts_gen = 0;
    ds4_vk_ts_cb_take(cb, &ts_first, &ts_n, &ts_gen);
    if (g_n_pending_cbs < DS4_VK_MAX_PENDING) {
        g_pending_cbs[g_n_pending_cbs].cb = cb;
        g_pending_cbs[g_n_pending_cbs].signal = signal;
        g_pending_cbs[g_n_pending_cbs].ts_first = ts_first;
        g_pending_cbs[g_n_pending_cbs].ts_n = ts_n;
        g_pending_cbs[g_n_pending_cbs].ts_gen = ts_gen;
        g_n_pending_cbs++;
        return;
    }
    /* Full: never free a submitted CB. Wait for the GPU to catch up to the
     * timeline (drains inside), then push. Correctness over latency. */
    if (!ds4_vk_timeline_host_wait(g_vk.timeline_value)) {
        /* H4: wait failed (device lost) so the drain did not run and the
         * list is still full -- writing g_pending_cbs[4096] would corrupt
         * the heap. The submit that produced this CB already failed; drop
         * it (leaking one CB on a dead device is harmless). */
        fprintf(stderr, "ds4: pending list full and timeline wait failed; "
                        "dropping a command buffer (device lost?)\n");
        return;
    }
    g_pending_cbs[g_n_pending_cbs].cb = cb;
    g_pending_cbs[g_n_pending_cbs].signal = signal;
    g_pending_cbs[g_n_pending_cbs].ts_first = ts_first;
    g_pending_cbs[g_n_pending_cbs].ts_n = ts_n;
    g_pending_cbs[g_n_pending_cbs].ts_gen = ts_gen;
    g_n_pending_cbs++;
}

/* Free every pending CB whose timeline value is <= the value the GPU has
 * confirmed (g_vk.timeline_value is kept at the waited value by
 * ds4_vk_timeline_host_wait). CBs still in flight stay queued. */
static void ds4_vk_pending_drain(void) {
    if (g_n_pending_cbs == 0) return;
    /* AUDIT-2026-09-21 S3: g_vk.timeline_value tracks the highest value
     * SUBMITTED (or host-signaled), not the value the GPU confirmed;
     * freeing by it can destroy command buffers still in flight.  Ask the
     * semaphore for the real completed value; on failure keep everything
     * queued. */
    uint64_t confirmed = 0;
    if (vkGetSemaphoreCounterValue(g_vk.device, g_vk.timeline,
                                   &confirmed) != VK_SUCCESS)
        return;
    int keep = 0;
    for (int i = 0; i < g_n_pending_cbs; i++) {
        if (g_pending_cbs[i].signal <= confirmed) {
            /* OT-0.3: read this cb's timestamp pairs back into the
             * histogram (safe: the timeline wait confirmed completion). */
            if (g_pending_cbs[i].ts_n > 0)
                ds4_vk_ts_accumulate(g_pending_cbs[i].ts_first,
                                     g_pending_cbs[i].ts_n,
                                     g_pending_cbs[i].ts_gen);
            vkFreeCommandBuffers(g_vk.device, g_vk.cmd_pool, 1,
                                 &g_pending_cbs[i].cb);
        } else {
            g_pending_cbs[keep++] = g_pending_cbs[i];
        }
    }
    g_n_pending_cbs = keep;
}

/* Current in-flight submitted command-buffer count (diagnostic: the
 * large-batch segmentation sweep reports the peak as a safety gauge). */
int ds4_vk_pending_depth(void) {
    return g_n_pending_cbs;
}

static VKAPI_ATTR VkBool32 VKAPI_CALL ds4_vk_debug_callback(
        VkDebugUtilsMessageSeverityFlagBitsEXT severity,
        VkDebugUtilsMessageTypeFlagsEXT type,
        const VkDebugUtilsMessengerCallbackDataEXT *data, void *ud) {
    (void)type; (void)ud;
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        fprintf(stderr, "ds4: [VK ERROR] %s\n",
                data->pMessage ? data->pMessage : "(no message)");
    } else if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        fprintf(stderr, "ds4: [VK WARN] %s\n",
                data->pMessage ? data->pMessage : "(no message)");
    }
    return VK_FALSE;
}

void ds4_vk_fail(const char *op, VkResult res) {
    fprintf(stderr, "ds4: Vulkan %s failed: %s\n", op,
            res == VK_SUCCESS ? "success" :
            res == VK_ERROR_OUT_OF_HOST_MEMORY ? "out of host memory" :
            res == VK_ERROR_OUT_OF_DEVICE_MEMORY ? "out of device memory" :
            res == VK_ERROR_INITIALIZATION_FAILED ? "initialization failed" :
            res == VK_ERROR_DEVICE_LOST ? "device lost" :
            res == VK_ERROR_EXTENSION_NOT_PRESENT ? "extension not present" :
            res == VK_ERROR_FEATURE_NOT_PRESENT ? "feature not present" :
            "unknown error");
}

/* ---- instance ---- */

static VkResult ds4_vk_create_instance(bool want_validation) {
    VkApplicationInfo app = {0};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "ds4 (DwarfStar Vulkan backend)";
    app.applicationVersion = 1;
    app.pEngineName = "ds4";
    app.engineVersion = 1;
    app.apiVersion = VK_API_VERSION_1_3;   /* core 1.3: sync2, subgroup size control */

    const char *layer_names[1];
    const char *ext_names[2];
    uint32_t n_ext = 0;

    /* Enumerate what is available so we can ask only for what exists. */
    uint32_t inst_ext_count = 0;
    vkEnumerateInstanceExtensionProperties(NULL, &inst_ext_count, NULL);
    VkExtensionProperties *inst_exts =
        calloc(inst_ext_count, sizeof(VkExtensionProperties));
    vkEnumerateInstanceExtensionProperties(NULL, &inst_ext_count, inst_exts);
    bool have_debug_utils = false;
    for (uint32_t i = 0; i < inst_ext_count; i++) {
        if (strcmp(inst_exts[i].extensionName,
                   VK_EXT_DEBUG_UTILS_EXTENSION_NAME) == 0) have_debug_utils = true;
    }
    if (have_debug_utils) ext_names[n_ext++] = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
    free(inst_exts);

    bool have_validation_layer = false;
    uint32_t layer_count = 0;
    vkEnumerateInstanceLayerProperties(&layer_count, NULL);
    VkLayerProperties *layers = calloc(layer_count, sizeof(VkLayerProperties));
    vkEnumerateInstanceLayerProperties(&layer_count, layers);
    for (uint32_t i = 0; i < layer_count; i++) {
        if (strcmp(layers[i].layerName, "VK_LAYER_KHRONOS_validation") == 0)
            have_validation_layer = true;
    }
    free(layers);

    want_validation = want_validation && have_validation_layer;
    const uint32_t n_layers = want_validation ? 1u : 0u;
    if (n_layers) layer_names[0] = "VK_LAYER_KHRONOS_validation";

    VkInstanceCreateInfo ci = {0};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app;
    ci.enabledLayerCount = n_layers;
    ci.ppEnabledLayerNames = layer_names;
    ci.enabledExtensionCount = n_ext;
    ci.ppEnabledExtensionNames = ext_names;

    VkResult res = vkCreateInstance(&ci, NULL, &g_vk.instance);
    if (res == VK_SUCCESS) {
        g_vk.validation = want_validation;
        g_vk.debug_utils = have_debug_utils;
    }
    return res;
}

/* ---- physical device ---- */

/* Prefer an integrated GPU (the 780M on the target APU); fall back to any
 * discrete RADV device (the RX 9070 test machine). */
static int ds4_vk_pick_physical_device(void) {
    uint32_t count = 0;
    if (vkEnumeratePhysicalDevices(g_vk.instance, &count, NULL) != VK_SUCCESS ||
        count == 0) {
        fprintf(stderr, "ds4: no Vulkan physical devices found\n");
        return 0;
    }
    VkPhysicalDevice *devs = calloc(count, sizeof(VkPhysicalDevice));
    if (!devs) return 0;
    vkEnumeratePhysicalDevices(g_vk.instance, &count, devs);

    int best = -1, best_rank = -1;
    for (uint32_t i = 0; i < count; i++) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(devs[i], &props);
        /* Only RADV / AMD devices are targeted, but anything with the
         * required features will work; rank integrated GPUs first. */
        int rank = 0;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) rank += 100;
        if (props.vendorID == 0x1002) rank += 10;
        if (rank > best_rank) { best_rank = rank; best = (int)i; }
    }
    if (best < 0) { free(devs); return 0; }

    g_vk.phys = devs[best];
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(g_vk.phys, &props);
    g_vk.api_version = props.apiVersion;
    snprintf(g_vk.device_name, sizeof(g_vk.device_name), "%s", props.deviceName);
    free(devs);
    return 1;
}

/* ---- device ---- */

static int ds4_vk_create_device(void) {
    /* Queue family: compute-capable. Prefer a queue family that supports
     * compute (any queue on the 780M does; pick the first compute one). */
    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(g_vk.phys, &qf_count, NULL);
    VkQueueFamilyProperties *qfs = calloc(qf_count, sizeof(VkQueueFamilyProperties));
    if (!qfs) return 0;
    vkGetPhysicalDeviceQueueFamilyProperties(g_vk.phys, &qf_count, qfs);

    g_vk.queue_family = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; i++) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            g_vk.queue_family = i;
            break;
        }
    }
    if (g_vk.queue_family == UINT32_MAX) {
        fprintf(stderr, "ds4: no Vulkan compute queue family\n");
        free(qfs);
        return 0;
    }
    free(qfs);

    /* ---- extension presence (early, needed for feature chain) ---- */
    uint32_t ext_count_early = 0;
    vkEnumerateDeviceExtensionProperties(g_vk.phys, NULL, &ext_count_early, NULL);
    VkExtensionProperties *exts_early = calloc(ext_count_early, sizeof(VkExtensionProperties));
    vkEnumerateDeviceExtensionProperties(g_vk.phys, NULL, &ext_count_early, exts_early);
    g_vk.has_pipe_exec = false;
    for (uint32_t i = 0; i < ext_count_early; i++) {
        if (strcmp(exts_early[i].extensionName, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME) == 0)
            g_vk.has_pipe_exec = true;
    }
    free(exts_early);

    /* ---- feature queries (pNext chain) ---- */
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT ext_mem_host = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT };
    VkPhysicalDeviceSubgroupSizeControlProperties ssc_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES };
    VkPhysicalDeviceSubgroupProperties subgroup = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES };
    VkPhysicalDeviceCooperativeMatrixPropertiesKHR coopmat_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR };
    VkPhysicalDeviceShaderIntegerDotProductProperties int_dot_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES };
    VkPhysicalDeviceMaintenance3Properties maint3 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES };
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pep = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
        .pipelineExecutableInfo = VK_FALSE };

    VkPhysicalDeviceProperties2 props2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &ext_mem_host };
    ext_mem_host.pNext = &ssc_props;
    ssc_props.pNext = &subgroup;
    subgroup.pNext = &coopmat_props;
    coopmat_props.pNext = &int_dot_props;
    int_dot_props.pNext = &maint3;
    if (g_vk.has_pipe_exec) {
        maint3.pNext = &pep;
    }
    vkGetPhysicalDeviceProperties2(g_vk.phys, &props2);

    g_vk.min_host_import_align = ext_mem_host.minImportedHostPointerAlignment;
    if (g_vk.min_host_import_align == 0) g_vk.min_host_import_align = 4096;
    g_vk.subgroup_size = subgroup.subgroupSize;
    g_vk.has_subgroup_clustered =
        (subgroup.supportedOperations &
         VK_SUBGROUP_FEATURE_CLUSTERED_BIT) != 0;
    g_vk.subgroup_size_control =
        (ssc_props.minSubgroupSize <= DS4_VK_WAVE32 &&
         ssc_props.maxSubgroupSize >= DS4_VK_WAVE32) &&
        (ssc_props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;

    /* Memory heaps for the report. */
    VkPhysicalDeviceMemoryProperties mem_props;
    vkGetPhysicalDeviceMemoryProperties(g_vk.phys, &mem_props);
    g_vk.device_local_bytes = 0;
    g_vk.host_visible_bytes = 0;
    for (uint32_t i = 0; i < mem_props.memoryHeapCount; i++) {
        const VkMemoryHeap *h = &mem_props.memoryHeaps[i];
        if (h->flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            g_vk.device_local_bytes += h->size;
        else
            g_vk.host_visible_bytes += h->size;
    }

    /* Driver memory type: prefer DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT
     * (on UMA: the same system DRAM, GPU-fast); fall back to any
     * HOST_VISIBLE | HOST_COHERENT type. Ties go to the larger heap. */
    g_vk.driver_mem_type = UINT32_MAX;
    {
        /* AUDIT-2026-09-14-v20-driver-crash-arena-copy: on this 780M the
         * DEVICE_LOCAL | HOST_VISIBLE type is what TTM fills into the 2 GiB
         * VRAM carveout first; the model arena saturates that carveout and
         * command submission can then fail (v20, 2026-09-14 19:52).  The
         * opt-in switch restricts every driver span to the plain
         * HOST_VISIBLE|HOST_COHERENT GTT type, leaving the carveout to the
         * display.  Defaults unchanged. */
        const char *no_dl_env = getenv("DS4_VK_MEM_NO_DEVICE_LOCAL");
        const bool no_device_local =
            no_dl_env && no_dl_env[0] && no_dl_env[0] != '0';
        uint64_t best_score = 0;
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; i++) {
            const VkMemoryType *mt = &mem_props.memoryTypes[i];
            const uint32_t want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            if ((mt->propertyFlags & want) != want) continue;
            const int dev_local = (mt->propertyFlags &
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
            if (no_device_local && dev_local) continue;
            uint64_t heap = 0;
            if (mt->heapIndex < mem_props.memoryHeapCount)
                heap = mem_props.memoryHeaps[mt->heapIndex].size;
            const uint64_t score = heap + (dev_local ? (1ull << 62) : 0);
            if (score > best_score) {
                best_score = score;
                g_vk.driver_mem_type = i;
            }
        }
        if (no_device_local && g_vk.driver_mem_type != UINT32_MAX)
            fprintf(stderr,
                    "ds4: DS4_VK_MEM_NO_DEVICE_LOCAL=1: driver spans in "
                    "host-visible GTT memory type %u (VRAM carveout "
                    "reserved for the display)\n",
                    g_vk.driver_mem_type);
        if (g_vk.driver_mem_type == UINT32_MAX) {
            fprintf(stderr,
                    "ds4: no HOST_VISIBLE|HOST_COHERENT memory type; "
                    "driver-allocated spans unavailable\n");
        }
    }

    g_vk.max_alloc_size = maint3.maxMemoryAllocationSize;
    if (g_vk.max_alloc_size == 0)
        g_vk.max_alloc_size = 1ull << 30;   /* defensive floor */

    /* ---- feature enable chain ----
     * R11 (revisao-p0-p2): VUID-VkDeviceCreateInfo-pNext-06532 forbids
     * chaining BOTH VkPhysicalDeviceVulkan13Features and the extension
     * struct VkPhysicalDeviceSubgroupSizeControlFeatures (the feature is
     * core in 1.3).  Subgroup size control is therefore requested through
     * the core struct only; the extension name stays enabled (harmless,
     * keeps the pipeline struct path explicit on all drivers). */
    VkPhysicalDevice16BitStorageFeatures f16s = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES };
    VkPhysicalDeviceVulkan12Features f12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &f16s };
    VkPhysicalDeviceVulkan13Features f13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = &f12 };
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopmat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
        .pNext = &f13 };
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pep_enable = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
        .pNext = &coopmat,
        .pipelineExecutableInfo = g_vk.has_pipe_exec ? VK_TRUE : VK_FALSE };
    VkPhysicalDeviceFeatures2 f2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &pep_enable };
    vkGetPhysicalDeviceFeatures2(g_vk.phys, &f2);

    if (!f12.bufferDeviceAddress) {
        fprintf(stderr, "ds4: device lacks VK_KHR_buffer_device_address; required for the Vulkan backend\n");
        return 0;
    }
    if (!f12.shaderFloat16) {
        fprintf(stderr, "ds4: device lacks VK_KHR_shader_float16_int8; required for the Vulkan backend\n");
        return 0;
    }
    if (!f16s.storageBuffer16BitAccess) {
        fprintf(stderr, "ds4: device lacks 16-bit storage access; required for the Vulkan backend\n");
        return 0;
    }
    if (!f12.storageBuffer8BitAccess) {
        fprintf(stderr, "ds4: device lacks storageBuffer8BitAccess; required for the Vulkan backend\n");
        return 0;
    }
    if (!f12.timelineSemaphore) {
        fprintf(stderr, "ds4: device lacks VK_KHR_timeline_semaphore; required for the Vulkan backend\n");
        return 0;
    }
    if (!f13.synchronization2) {
        fprintf(stderr, "ds4: device lacks VK_KHR_synchronization2; required for the Vulkan backend\n");
        return 0;
    }
    if (!g_vk.subgroup_size_control) {
        fprintf(stderr, "ds4: device lacks VK_EXT_subgroup_size_control properties; Wave32 is required for the Vulkan backend\n");
        return 0;
    }
    if (!f13.subgroupSizeControl) {
        fprintf(stderr, "ds4: device reports subgroupSizeControl=FALSE; Wave32 pipelines are required for the Vulkan backend\n");
        return 0;
    }
    g_vk.has_coopmat = coopmat.cooperativeMatrix;
    g_vk.has_integer_dot4 =
        f13.shaderIntegerDotProduct &&
        (int_dot_props.integerDotProduct4x8BitPackedMixedSignednessAccelerated ||
         (int_dot_props.integerDotProduct4x8BitPackedUnsignedAccelerated &&
          int_dot_props.integerDotProduct4x8BitPackedSignedAccelerated));

    /* Keep the cooperative-matrix shape table visible in the startup log.
     * Qwen only enables a WMMA path after matching one of these advertised
     * shapes; this prevents assuming that a 16x16x16 probe is representative
     * of every RADV/GFX11 configuration. */
    if (g_vk.has_coopmat) {
        PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR get_cm =
            (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
            vkGetInstanceProcAddr(
                g_vk.instance,
                "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        uint32_t n_cm = 0;
        if (get_cm && get_cm(
                g_vk.phys, &n_cm, NULL) == VK_SUCCESS && n_cm != 0) {
            VkCooperativeMatrixPropertiesKHR *cm = calloc(
                n_cm, sizeof(*cm));
            if (cm) {
                for (uint32_t i = 0; i < n_cm; i++) {
                    cm[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                    cm[i].pNext = NULL;
                }
                if (get_cm(g_vk.phys, &n_cm, cm) == VK_SUCCESS) {
                    const uint32_t shown = n_cm < 32u ? n_cm : 32u;
                    fprintf(stderr,
                            "ds4: cooperative-matrix shapes (%u, showing %u):",
                            n_cm, shown);
                    for (uint32_t i = 0; i < shown; i++)
                        fprintf(stderr, " %ux%ux%u", cm[i].MSize,
                                cm[i].NSize, cm[i].KSize);
                    fputc('\n', stderr);
                    /* A detailed, read-only capability dump is opt-in.  The
                     * normal startup line intentionally stays compact; this
                     * diagnostic records the type/scope contract needed
                     * before any Qwen WMMA candidate is attempted. */
                    const char *dump_cm = getenv("DS4_VK_DUMP_COOPMAT");
                    if (dump_cm && dump_cm[0] && strcmp(dump_cm, "0") != 0) {
                        for (uint32_t i = 0; i < shown; i++) {
                            fprintf(stderr,
                                    "ds4: cooperative-matrix[%u]: M=%u N=%u K=%u "
                                    "AType=%u BType=%u CType=%u ResultType=%u "
                                    "scope=%u saturating=%u\n",
                                    i, cm[i].MSize, cm[i].NSize, cm[i].KSize,
                                    (unsigned)cm[i].AType,
                                    (unsigned)cm[i].BType,
                                    (unsigned)cm[i].CType,
                                    (unsigned)cm[i].ResultType,
                                    (unsigned)cm[i].scope,
                                    cm[i].saturatingAccumulation ? 1u : 0u);
                        }
                    }
                }
                free(cm);
            }
        }
    }

    /* Extension presence checks. */
    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(g_vk.phys, NULL, &ext_count, NULL);
    VkExtensionProperties *exts = calloc(ext_count, sizeof(VkExtensionProperties));
    vkEnumerateDeviceExtensionProperties(g_vk.phys, NULL, &ext_count, exts);
    g_vk.has_ext_mem_host = false;
    g_vk.has_pipe_exec = false;
    g_vk.has_global_priority = false;
    g_vk.has_subgroup_size_control = false;
    const char *global_priority_ext = NULL;
    for (uint32_t i = 0; i < ext_count; i++) {
        if (strcmp(exts[i].extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0)
            g_vk.has_ext_mem_host = true;
        if (strcmp(exts[i].extensionName,
                   VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME) == 0)
            g_vk.has_subgroup_size_control = true;
        if (strcmp(exts[i].extensionName,
                   VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME) == 0)
            g_vk.has_pipe_exec = true;
        if (strcmp(exts[i].extensionName,
                   VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME) == 0) {
            g_vk.has_global_priority = true;
            global_priority_ext = VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME;
        } else if (!g_vk.has_global_priority &&
                   strcmp(exts[i].extensionName,
                          VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME) == 0) {
            g_vk.has_global_priority = true;
            global_priority_ext = VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME;
        }
    }
    free(exts);
    if (!g_vk.has_ext_mem_host) {
        fprintf(stderr, "ds4: device lacks VK_EXT_external_memory_host; required for zero-copy host memory\n");
        return 0;
    }
    /* Subgroup control was always declared required (Wave32 everywhere,
     * Wave64 for the explicit 64-lane pipelines), but the extension was
     * never enabled at device creation, so every requiredSubgroupSize was
     * silently ignored and Wave64 kernels ran at Wave32 with half
     * coverage.  R11: the feature is now requested through the CORE 1.3
     * struct (the extension-only struct is VUID-forbidden in the same
     * chain).  Fail loudly when absent; enable below. */
    if (!g_vk.has_subgroup_size_control) {
        fprintf(stderr, "ds4: device lacks VK_EXT_subgroup_size_control; required for deterministic subgroups\n");
        return 0;
    }
    f13.subgroupSizeControl = VK_TRUE;

    /* ---- create ---- */
    const float prio = 1.0f;
    const char *queue_priority_env = getenv("DS4_VK_QUEUE_PRIORITY");
    const bool queue_priority_normal =
        queue_priority_env &&
        (!strcasecmp(queue_priority_env, "normal") ||
         !strcasecmp(queue_priority_env, "medium") ||
         !strcmp(queue_priority_env, "0"));
    const char *desktop_env = getenv("DS4_DESKTOP_FRIENDLY");
    const bool desktop_friendly = !desktop_env || desktop_env[0] != '0';
    const bool request_low_queue = desktop_friendly &&
                                   !queue_priority_normal &&
                                   g_vk.has_global_priority;
    bool low_queue_active = request_low_queue;
    VkDeviceQueueGlobalPriorityCreateInfo global_priority = {0};
    if (request_low_queue) {
        global_priority.sType =
            VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO;
        global_priority.globalPriority = VK_QUEUE_GLOBAL_PRIORITY_LOW;
    }
    VkDeviceQueueCreateInfo qci = {0};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = g_vk.queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    qci.pNext = request_low_queue ? &global_priority : NULL;

    const char *ext_names[6];
    uint32_t n_ext = 0;
    ext_names[n_ext++] = VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
    ext_names[n_ext++] = VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME;

    /* Ask for the optional extras only when present. */
    if (g_vk.has_coopmat)
        ext_names[n_ext++] = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
    if (g_vk.has_pipe_exec)
        ext_names[n_ext++] = VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME;
    if (request_low_queue)
        ext_names[n_ext++] = global_priority_ext;

    VkDeviceCreateInfo dci = {0};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = n_ext;
    dci.ppEnabledExtensionNames = ext_names;
    dci.pNext = &f2;

    VkResult res = vkCreateDevice(g_vk.phys, &dci, NULL, &g_vk.device);
    if (res != VK_SUCCESS && request_low_queue) {
        /* Some RADV/kernel combinations advertise the extension but reject
         * low-priority queues for this process. Preserve the normal backend
         * startup in that case; CPU nice/I/O priority still protect XFCE. */
        fprintf(stderr,
                "ds4: low Vulkan queue priority was rejected (%s); "
                "retrying with normal queue priority\n",
                res == VK_ERROR_NOT_PERMITTED_KHR ?
                    "not permitted" : "device creation failed");
        qci.pNext = NULL;
        dci.enabledExtensionCount = n_ext - 1u;
        res = vkCreateDevice(g_vk.phys, &dci, NULL, &g_vk.device);
        low_queue_active = false;
    }
    if (res != VK_SUCCESS) {
        ds4_vk_fail("vkCreateDevice", res);
        return 0;
    }

    if (low_queue_active) {
        fprintf(stderr,
                "ds4: Vulkan compute queue global priority=low\n");
    } else if (desktop_friendly && !g_vk.has_global_priority) {
        fprintf(stderr,
                "ds4: Vulkan global queue priority unavailable; "
                "CPU/I/O desktop policy remains active\n");
    }

    vkGetDeviceQueue(g_vk.device, g_vk.queue_family, 0, &g_vk.queue);

    /* Command pool (transient: we record one command buffer at a time). */
    VkCommandPoolCreateInfo cpci = {0};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    cpci.queueFamilyIndex = g_vk.queue_family;
    res = vkCreateCommandPool(g_vk.device, &cpci, NULL, &g_vk.cmd_pool);
    if (res != VK_SUCCESS) { ds4_vk_fail("vkCreateCommandPool", res); return 0; }

    /* Pipeline cache persisted to disk across runs: load the warm
     * driver shader cache (RADV compiles the ISA at pipeline
     * creation, lazily during the first prefill). A stale file
     * (driver/GPU changed) fails creation -> retry empty + remove. */
    size_t pcache_sz = 0;
    void *pcache_data = ds4_vk_pcache_load(&pcache_sz);
    VkPipelineCacheCreateInfo pcci = {0};
    pcci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    if (pcache_data) {
        pcci.initialDataSize = pcache_sz;
        pcci.pInitialData = pcache_data;
    }
    res = vkCreatePipelineCache(g_vk.device, &pcci, NULL, &g_vk.pipeline_cache);
    if (res != VK_SUCCESS && pcache_data) {
        fprintf(stderr, "ds4: pipeline cache file stale, rebuilding\n");
        remove(ds4_vk_pcache_path());
        free(pcache_data);
        pcache_data = NULL;
        pcci.initialDataSize = 0;
        pcci.pInitialData = NULL;
        res = vkCreatePipelineCache(g_vk.device, &pcci, NULL,
                                    &g_vk.pipeline_cache);
    }
    if (pcache_data) {
        fprintf(stderr, "ds4: pipeline cache loaded (%zu bytes)\n",
                pcache_sz);
        free(pcache_data);
    }
    if (res != VK_SUCCESS) { ds4_vk_fail("vkCreatePipelineCache", res); return 0; }

    /* Timeline semaphore. */
    VkSemaphoreTypeCreateInfo stci = {0};
    stci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    stci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    stci.initialValue = 0;
    VkSemaphoreCreateInfo sci = {0};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    sci.pNext = &stci;
    res = vkCreateSemaphore(g_vk.device, &sci, NULL, &g_vk.timeline);
    if (res != VK_SUCCESS) { ds4_vk_fail("vkCreateSemaphore", res); return 0; }
    g_vk.timeline_value = 0;

    {
        fprintf(stderr, "ds4: vk has_pipe_exec=%d pfn_stats=%p\n", g_vk.has_pipe_exec, (void*)g_vk.pfn_pipe_stats);
        fprintf(stderr, "ds4: env DS4_VK_CAPTURE_INTERNAL_REPS=%s DS4_VK_DUMP_ISA=%s DS4_VK_CAPTURE_IR=%s\n",
            getenv("DS4_VK_CAPTURE_INTERNAL_REPS") ? getenv("DS4_VK_CAPTURE_INTERNAL_REPS") : "NULL",
            getenv("DS4_VK_DUMP_ISA") ? getenv("DS4_VK_DUMP_ISA") : "NULL",
            getenv("DS4_VK_CAPTURE_IR") ? getenv("DS4_VK_CAPTURE_IR") : "NULL");
    }
    if (g_vk.has_pipe_exec) {
        if (!g_vk.pfn_pipe_stats)
            g_vk.pfn_pipe_stats = (PFN_vkGetPipelineExecutableStatisticsKHR)
                vkGetDeviceProcAddr(g_vk.device,
                                    "vkGetPipelineExecutableStatisticsKHR");
        g_vk.pfn_pipe_props = (PFN_vkGetPipelineExecutablePropertiesKHR)
            vkGetDeviceProcAddr(g_vk.device,
                                "vkGetPipelineExecutablePropertiesKHR");
        g_vk.pfn_pipe_ir = (PFN_vkGetPipelineExecutableInternalRepresentationsKHR)
            vkGetDeviceProcAddr(g_vk.device,
                                "vkGetPipelineExecutableInternalRepresentationsKHR");
        fprintf(stderr, "ds4: pfn_pipe_props=%p pfn_pipe_ir=%p\n", (void*)g_vk.pfn_pipe_props, (void*)g_vk.pfn_pipe_ir);
        g_vk.capture_internal_reps = getenv("DS4_VK_CAPTURE_INTERNAL_REPS") != NULL ||
                                     getenv("DS4_VK_DUMP_ISA") != NULL ||
                                     getenv("DS4_VK_CAPTURE_IR") != NULL;
        if (g_vk.capture_internal_reps) {
            fprintf(stderr, "ds4: pipeline capture INTERNAL_REPRESENTATIONS enabled (DS4_VK_CAPTURE_INTERNAL_REPS)\n");
        } else {
            fprintf(stderr, "ds4: pipeline capture NOT enabled (set DS4_VK_CAPTURE_INTERNAL_REPS=1 to dump ISA)\n");
        }
    } else {
        fprintf(stderr, "ds4: pipeline executable properties not available (has_pipe_exec=0)\n");
    }

    return 1;
}

int ds4_vk_init(void) {
    memset(&g_vk, 0, sizeof(g_vk));

    /* Direct Vulkan tests/microbenchmarks do not open a ds4_engine, so apply
     * the same CPU/I/O policy here before instance creation and pipeline
     * warm-up. The helper is idempotent for normal engine startup. */
    ds4_apply_desktop_workload_policy(DS4_BACKEND_VULKAN);

    const char *val = getenv("DS4_VK_VALIDATION");
    const bool want_validation = val && val[0] && val[0] != '0';

    if (ds4_vk_create_instance(want_validation) != VK_SUCCESS) {
        fprintf(stderr, "ds4: cannot create Vulkan instance (is the vulkan driver installed?)\n");
        return 0;
    }
    if (g_vk.debug_utils) {
        VkDebugUtilsMessengerCreateInfoEXT dmci = {0};
        dmci.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        dmci.messageSeverity =
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        dmci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        dmci.pfnUserCallback = ds4_vk_debug_callback;
        PFN_vkCreateDebugUtilsMessengerEXT fn =
            (PFN_vkCreateDebugUtilsMessengerEXT)
            vkGetInstanceProcAddr(g_vk.instance, "vkCreateDebugUtilsMessengerEXT");
        if (fn) fn(g_vk.instance, &dmci, NULL, &g_vk.dbg_messenger);
    }

    if (!ds4_vk_pick_physical_device()) {
        fprintf(stderr, "ds4: no suitable Vulkan physical device\n");
        ds4_vk_shutdown();
        return 0;
    }
    if (!ds4_vk_create_device()) {
        ds4_vk_shutdown();
        return 0;
    }
    if (!ds4_vk_mem_init()) {
        fprintf(stderr, "ds4: vkGetMemoryHostPointerPropertiesEXT unavailable\n");
        ds4_vk_shutdown();
        return 0;
    }

    /* OT-0.1: actual subgroup size of pipelines through the normal path
     * (requiredSubgroupSize=32 applied). The device may report 64 while
     * the override yields 32 (RADV PHOENIX reports 64); or the override
     * may be silently ignored. Parity is size-agnostic either way; the
     * number decides whether OT-1 (Wave32 enforcement) has work to do. */
    g_vk.pipeline_subgroup_size = ds4_vk_pipeline_probe_subgroup();
    if (g_vk.pipeline_subgroup_size &&
        g_vk.pipeline_subgroup_size != DS4_VK_WAVE32) {
        fprintf(stderr, "ds4: WARNING: requiredSubgroupSize=%u NOT honored; "
                        "pipelines run at subgroup %u (wave64 -> doubled VGPR "
                        "pressure, half the wave slots on ALU-bound kernels). "
                        "Correctness unaffected. See plan_ot.md OT-1.\n",
                DS4_VK_WAVE32, g_vk.pipeline_subgroup_size);
    }

    fprintf(stderr, "ds4: Vulkan backend: %s (device subgroup %u, pipelines "
                    "subgroup %u, min host import align %u, %s, %s)\n",
            g_vk.device_name, g_vk.subgroup_size,
            g_vk.pipeline_subgroup_size ? g_vk.pipeline_subgroup_size
                                        : g_vk.subgroup_size,
            g_vk.min_host_import_align,
            g_vk.has_coopmat ? "coopmat available" : "no coopmat",
            g_vk.has_integer_dot4 ? "integer-dot4 available" :
                                    "no integer-dot4");
    return 1;
}

void ds4_vk_shutdown(void) {
    if (g_vk.device) {
        if (g_vk.cb_active) ds4_vk_abort_cb();
        /* The timeline drain covers command buffers owned by DS4, but the
         * driver may still be retiring its GTT/VRAM bookkeeping.  Waiting
         * for the device before destroying the last Vulkan objects keeps a
         * following process from observing a transient double-resident
         * model and failing amdgpu command submission with ENOMEM. */
        const VkResult idle_res = vkDeviceWaitIdle(g_vk.device);
        if (idle_res != VK_SUCCESS)
            ds4_vk_fail("vkDeviceWaitIdle (shutdown)", idle_res);
        ds4_vk_gate_ts_cleanup();
        ds4_vk_qwen_gpu_stage_cleanup();
        ds4_vk_ts_cleanup();
        if (g_vk.timeline) vkDestroySemaphore(g_vk.device, g_vk.timeline, NULL);
        if (g_vk.pipeline_cache) {
            size_t sz = 0;
            if (vkGetPipelineCacheData(g_vk.device, g_vk.pipeline_cache,
                                       &sz, NULL) == VK_SUCCESS && sz > 0) {
                void *data = malloc(sz);
                if (data &&
                    vkGetPipelineCacheData(g_vk.device, g_vk.pipeline_cache,
                                           &sz, data) == VK_SUCCESS)
                    ds4_vk_pcache_save(data, sz);
                free(data);
            }
            vkDestroyPipelineCache(g_vk.device, g_vk.pipeline_cache, NULL);
        }
        if (g_vk.cmd_pool) vkDestroyCommandPool(g_vk.device, g_vk.cmd_pool, NULL);
        vkDestroyDevice(g_vk.device, NULL);
        g_vk.device = NULL;
    }
    if (g_vk.instance) {
        if (g_vk.dbg_messenger) {
            PFN_vkDestroyDebugUtilsMessengerEXT fn =
                (PFN_vkDestroyDebugUtilsMessengerEXT)
                vkGetInstanceProcAddr(g_vk.instance, "vkDestroyDebugUtilsMessengerEXT");
            if (fn) fn(g_vk.instance, g_vk.dbg_messenger, NULL);
        }
        vkDestroyInstance(g_vk.instance, NULL);
        g_vk.instance = NULL;
    }
}

/* ---- command buffer lifecycle ---- */

VkCommandBuffer ds4_vk_begin_cb(void) {
    if (g_vk.cb_active) return g_vk.cb;
    VkCommandBufferAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = g_vk.cmd_pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(g_vk.device, &ai, &g_vk.cb) != VK_SUCCESS) {
        fprintf(stderr, "ds4: vkAllocateCommandBuffers failed\n");
        return NULL;
    }
    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    const double begin_t0 = ds4_vk_audit_now_ms();
    const VkResult begin_res = vkBeginCommandBuffer(g_vk.cb, &bi);
    ds4_gpu_tp_audit_vk_op("begin_cb", ds4_vk_audit_now_ms() - begin_t0);
    if (begin_res != VK_SUCCESS) {
        fprintf(stderr, "ds4: vkBeginCommandBuffer failed\n");
        vkFreeCommandBuffers(g_vk.device, g_vk.cmd_pool, 1, &g_vk.cb);
        g_vk.cb = NULL;
        return NULL;
    }
    g_vk.cb_active = true;
    g_vk.cb_has_work = false;
    /* Campanha 3: MERGE_BEGIN do gate TP anterior (DeepSeek decode) e o
     * primeiro comando deste command buffer — o merge divide o CB com o
     * produtor seguinte.  Inerte quando nada esta armado. */
    ds4_vk_gate_ts_mark_merge_begin_if_armed(g_vk.cb);
    return g_vk.cb;
}

/* ---- stream-ordered TP gate state (AUDIT-2026-08-15 pair runs 19-21:
 * the CPU->GPU flag coherence on this APU proved unreliable in three
 * different ways; the gates now use the timeline semaphore exclusively:
 * the kick submits the pre-gate batch (its signal IS the arrival), the
 * service thread waits it, exchanges, and signals a planned value; the
 * next submit waits on that value. Zero CPU<->GPU flag writes.) ----
 *
 * Value plan per gate group (the kicks between two submits):
 *   batch A_k signals  base + (k-1)          (the k-th arrival)
 *   exchange k signals base + k + 1
 *   batch B (first submit after the group) waits base + n + 1,
 *                                           signals base + n + 2
 * The exchange signals always sit above the group's batch signals, and
 * the batch-B signal sits above all of them, so nothing collides.
 *
 * FIX 2026-08-17 (AUDIT decode-gate-combine-wait §6.1): EVERY kick now
 * CONSUMES the previous gate's group and waits on its last exchange
 * (see ds4_vk_gate_kick); groups are capped at ONE kick. The plan above
 * assumed the batch carrying a gate's combine kernels is the NEXT SUBMIT
 * (ds4_vk_submit_cb), which appended the group wait — true for the
 * prefill (end_commands per layer), FALSE for the decode, where the
 * token stays in one command stream and the submit after a kick is the
 * NEXT KICK (signal-only). The result was 2a: the combine read the
 * pre-exchange stale partial; and 2b: with the group accumulating the
 * 86 kicks of a step the batch signal of kick j+2 collided with the
 * planned exchange-j signal and the host exchange signals were swallowed
 * by the timeline no-op. With size-1 groups the plan is collision-free
 * by construction:
 *   kick 1:      no wait, signals S1 = tv+1, group {S1,1}
 *   exchange 1:  signals X1 = S1+2          (host, gate planned value)
 *   kick 2:      waits X1, signals S2 = X1+1, group {S2,1}
 *   exchange 2:  signals X2 = S2+2
 *   ...
 *   end_commands: waits X_n, signals X_n+1
 * strictly increasing; every wait value is host-signaled only, so the
 * GPU can never run ahead of the host signal that gates it (the batch
 * that would advance past X_j itself waits on X_j). */
static pthread_mutex_t g_tl_mutex = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_gate_group_base;   /* first kick's batch signal */
static uint32_t g_gate_pending;      /* kicks since the last submit */

/* Consume (wait value + clear) the pending gate group; defined below. */
static uint64_t gate_take_wait(void);

/* Submit the current command buffer and register it in the pending gate
 * group. Returns the batch's timeline signal value (the arrival marker
 * for the caller's request), 0 on failure. The batch must have work;
 * callers ensure it.
 *
 * FIX 2026-08-17 (AUDIT decode-gate-combine-wait §6.1): the kick now
 * CONSUMES the previous gate's group — the batch this kick submits
 * carries that gate's combine kernels (the token stays in ONE command
 * stream under TP, so the submit after a kick is the next kick, never
 * ds4_vk_submit_cb). It must therefore wait on the previous gate's
 * exchange before running. Without this wait the combine read the stale
 * pre-exchange partial (2a), and leaving the group to accumulate all 86
 * kicks of a step let the exchange signals collide with GPU batch
 * signals and get swallowed as host-signal no-ops (2b). Waiting here
 * also caps every group at ONE kick — collision-free by construction
 * (value plan in the group-state comment above). */
uint64_t ds4_vk_gate_kick(void) {
    if (!g_vk.cb_active || !g_vk.cb_has_work) return 0;
    /* The timestamp must be recorded while the producer command buffer is
     * still open; it denotes the end of the routed-expert production stream,
     * immediately before vkEndCommandBuffer. */
    ds4_gpu_tp_audit_gpu_mark(DS4_VK_GATE_GPU_PRODUCER_END);
    const double end_t0 = ds4_vk_audit_now_ms();
    if (vkEndCommandBuffer(g_vk.cb) != VK_SUCCESS) {
        fprintf(stderr, "ds4: vkEndCommandBuffer (gate kick) failed\n");
        g_vk.cb_active = false;
        vkFreeCommandBuffers(g_vk.device, g_vk.cmd_pool, 1, &g_vk.cb);
        g_vk.cb = NULL;
        return 0;
    }
    ds4_gpu_tp_audit_vk_op("end_cb", ds4_vk_audit_now_ms() - end_t0);
    ds4_gpu_tp_audit_mark(DS4_TP_AUDIT_T1_PRODUCER_END);
    pthread_mutex_lock(&g_tl_mutex);
    const uint64_t gate_wait = gate_take_wait();
    const uint64_t signal_value =
        gate_wait ? gate_wait + 1 : g_vk.timeline_value + 1;
    VkPipelineStageFlags wait_stage = 0;
    VkTimelineSemaphoreSubmitInfo tsi = {0};
    tsi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    if (gate_wait) {
        tsi.waitSemaphoreValueCount = 1;
        tsi.pWaitSemaphoreValues = &gate_wait;
    }
    tsi.signalSemaphoreValueCount = 1;
    tsi.pSignalSemaphoreValues = &signal_value;
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.pNext = &tsi;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &g_vk.cb;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &g_vk.timeline;
    if (gate_wait) {
        /* Same CRITICAL (audit 2026-08-15 §2) as ds4_vk_submit_cb: the
         * pNext timeline values only take effect for semaphores listed in
         * pWaitSemaphores, and pWaitDstStageMask is mandatory once
         * waitSemaphoreCount > 0 (RADV dereferences it otherwise). */
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &g_vk.timeline;
        wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        si.pWaitDstStageMask = &wait_stage;
    }
    if (getenv("DS4_TP_GATE_TRACE")) {
        struct timespec tsn;
        clock_gettime(CLOCK_MONOTONIC, &tsn);
        fprintf(stderr,
                "ds4: gate kick dbg t=%.3f signal=%llu wait=%llu\n",
                (double)tsn.tv_sec + (double)tsn.tv_nsec / 1e9,
                (unsigned long long)signal_value,
                (unsigned long long)gate_wait);
    }
    ds4_gpu_tp_audit_mark(DS4_TP_AUDIT_T2_PRODUCER_SUBMIT_BEGIN);
    const double submit_t0 = ds4_vk_audit_now_ms();
    const VkResult res = vkQueueSubmit(g_vk.queue, 1, &si, NULL);
    ds4_gpu_tp_audit_vk_op("queue_submit", ds4_vk_audit_now_ms() - submit_t0);
    ds4_gpu_tp_audit_mark(DS4_TP_AUDIT_T3_PRODUCER_SUBMIT_RETURN);
    if (res != VK_SUCCESS) {
        pthread_mutex_unlock(&g_tl_mutex);
        ds4_vk_fail("vkQueueSubmit (gate kick)", res);
        g_vk.cb_active = false;
        vkFreeCommandBuffers(g_vk.device, g_vk.cmd_pool, 1, &g_vk.cb);
        g_vk.cb = NULL;
        return 0;
    }
    g_vk.cb_active = false;
    ds4_vk_pending_push(g_vk.cb, signal_value);
    g_vk.cb = NULL;
    g_vk.timeline_value = signal_value;
    /* gate_take_wait() reset the previous group; open a fresh size-1
     * group for this kick's exchange (planned = signal_value + 2). */
    g_gate_group_base = signal_value;
    g_gate_pending = 1;
    pthread_mutex_unlock(&g_tl_mutex);
    return signal_value;
}

/* The timeline value the service thread must signal after this request's
 * exchange (base + pending + 1; see the plan above). Call after the kick.
 * Reads the group state WITHOUT the mutex (AUDIT-2026-08-15-fase6 §5.5):
 * correct by construction — only the engine calls this, strictly between
 * the kick and the request enqueue, with no submit in between — but
 * fragile by contract; do not call from the service thread or from any
 * path that can interleave a submit. */
uint64_t ds4_vk_gate_planned_signal(void) {
    const uint64_t planned =
        g_gate_group_base + (uint64_t)g_gate_pending + 1u;
    /* Defense (AUDIT-2026-08-17 §6.2): under fix 6.1 this is called strictly
     * after a kick, so the group has exactly ONE pending kick and the planned
     * value sits two above the kick's own batch signal (planned = S+2). Any
     * other pending count is a REGRESSION: several kicks between submits is
     * the unbounded-group shape that produced the 2b value collision (the
     * batch signal of kick j+2 == the planned exchange-j signal). Note a
     * planned value <= the CURRENT counter is NOT an error here — the
     * service thread may legitimately have already host-signaled this
     * exchange (fast path); the real collision surfaces in
     * ds4_vk_timeline_signal_host (value <= current → loud log). */
    if (g_gate_pending > 1) {
        fprintf(stderr,
                "ds4: gate group has %u pending kicks — unbounded-group "
                "regression (AUDIT-2026-08-17 §2b)!\n",
                (unsigned)g_gate_pending);
    } else if (g_gate_pending == 0) {
        fprintf(stderr,
                "ds4: gate planned signal called with no pending kick "
                "(plan invalid)!\n");
    }
    return planned;
}

/* Timeline value the NEXT submit must wait on (the last exchange of the
 * group), and clear the group. */
static uint64_t gate_take_wait(void) {
    if (g_gate_pending == 0) return 0;
    const uint64_t w = g_gate_group_base + (uint64_t)g_gate_pending + 1u;
    /* Defense (AUDIT-2026-08-17 §6.2): under fix 6.1 the group holds at most
     * ONE pending kick, so w = base + 2 — the value the service thread host-
     * signals for the last exchange. A pending count > 1 is the unbounded-
     * group shape that caused the 2b value collision; it must never happen
     * (the very first drain of the decode would have spent this session
     * chasing it). We deliberately do NOT compare w against the current
     * counter here: the service thread may legitimately have host-signaled
     * this exact value already (fast path), which is fine — it is the GPU
     * having signaled it that is fatal, and that surfaces as the swallowed
     * host-signal log in ds4_vk_timeline_signal_host. */
    if (g_gate_pending > 1) {
        fprintf(stderr,
                "ds4: gate group has %u pending kicks — unbounded-group "
                "regression (AUDIT-2026-08-17 §2b)!\n",
                (unsigned)g_gate_pending);
    }
    g_gate_pending = 0;
    g_gate_group_base = 0;
    return w;
}

void ds4_vk_gate_reset(void) {
    pthread_mutex_lock(&g_tl_mutex);
    g_gate_pending = 0;
    g_gate_group_base = 0;
    pthread_mutex_unlock(&g_tl_mutex);
}


int ds4_vk_submit_cb(bool wait) {
    if (!g_vk.cb_active) return 0;
    if (!g_vk.cb_has_work) {
        /* Nothing to submit. AUDIT-2026-08-15-fase6 §5.3 required the
         * pending gate group to be CONSUMED here so its wait would not
         * leak onto the next submit-with-work (under the old design a
         * group could accumulate several gates and the wait of one layer's
         * exchange would gate an unrelated later batch). Fix 2026-08-17
         * §6.3 reverses that: the kicks now consume their own groups, so a
         * group pending at a submit with no work belongs to the LAST
         * kick's exchange — its combine rides the NEXT submit-with-work
         * (a kick or this function with work), which must still wait on
         * it. With size-1 groups the leaked wait is exactly the right one;
         * an un-attached leftover is cleared by ds4_vk_gate_reset. On
         * `wait` (a real sync point) still host-wait the group's last
         * exchange below so the caller observes the transport. */
        g_vk.cb_active = false;
        vkFreeCommandBuffers(g_vk.device, g_vk.cmd_pool, 1, &g_vk.cb);
        g_vk.cb = NULL;
        if (wait) {
            pthread_mutex_lock(&g_tl_mutex);
            const uint64_t gw = (g_gate_pending != 0)
                ? g_gate_group_base + (uint64_t)g_gate_pending + 1u : 0;
            pthread_mutex_unlock(&g_tl_mutex);
            if (gw) {
                if (!ds4_vk_timeline_host_wait(gw)) return 0;
            } else {
                ds4_vk_timeline_host_wait(g_vk.timeline_value);
            }
        }
        return 1;
    }
    const double merge_end_t0 = ds4_vk_audit_now_ms();
    if (vkEndCommandBuffer(g_vk.cb) != VK_SUCCESS) {
        fprintf(stderr, "ds4: vkEndCommandBuffer failed\n");
        g_vk.cb_active = false;
        vkFreeCommandBuffers(g_vk.device, g_vk.cmd_pool, 1, &g_vk.cb);
        g_vk.cb = NULL;
        return 0;
    }
    ds4_gpu_tp_audit_vk_op("end_cb", ds4_vk_audit_now_ms() - merge_end_t0);
    ds4_gpu_tp_audit_mark(DS4_TP_AUDIT_T13_MERGE_RECORDED);

    pthread_mutex_lock(&g_tl_mutex);
    uint64_t gate_wait = gate_take_wait();
    /* AUDIT-2026-09-21 S1 discriminating test: DS4_VK_GATE_SERIALIZE=1
     * submits the consumer only after the exchange completed on the host
     * (the service host-signals the timeline), dropping the GPU-side wait.
     * The wait runs outside g_tl_mutex (the service needs it to signal). */
    if (gate_wait && getenv("DS4_VK_GATE_SERIALIZE")) {
        const uint64_t w = gate_wait;
        pthread_mutex_unlock(&g_tl_mutex);
        VkSemaphoreWaitInfo wi = {0};
        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1;
        wi.pSemaphores = &g_vk.timeline;
        wi.pValues = &w;
        const VkResult wres = vkWaitSemaphores(g_vk.device, &wi,
                                               UINT64_C(60000000000));
        pthread_mutex_lock(&g_tl_mutex);
        if (wres != VK_SUCCESS) {
            pthread_mutex_unlock(&g_tl_mutex);
            fprintf(stderr,
                    "ds4: gate serialize wait %llu failed (%d)\n",
                    (unsigned long long)w, (int)wres);
            return 0;
        }
        gate_wait = 0;
    }
    VkPipelineStageFlags wait_stage = 0;
    uint64_t signal_value;
    if (gate_wait) {
        /* Stream-ordered gate: this batch (the combine side) must not
         * start until the service thread signaled the group's last
         * exchange (timeline >= gate_wait); its own signal goes above. */
        signal_value = gate_wait + 1;
    } else {
        signal_value = g_vk.timeline_value + 1;
    }
    if (getenv("DS4_TP_GATE_TRACE")) {
        struct timespec tsn;
        clock_gettime(CLOCK_MONOTONIC, &tsn);
        fprintf(stderr,
                "ds4: submit dbg t=%.3f gate_wait=%llu signal=%llu current=%llu\n",
                (double)tsn.tv_sec + (double)tsn.tv_nsec / 1e9,
                (unsigned long long)gate_wait,
                (unsigned long long)signal_value,
                (unsigned long long)g_vk.timeline_value);
    }
    VkTimelineSemaphoreSubmitInfo tsi = {0};
    tsi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    if (gate_wait) {
        tsi.waitSemaphoreValueCount = 1;
        tsi.pWaitSemaphoreValues = &gate_wait;
    }
    tsi.signalSemaphoreValueCount = 1;
    tsi.pSignalSemaphoreValues = &signal_value;

    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.pNext = &tsi;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &g_vk.cb;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &g_vk.timeline;
    if (gate_wait) {
        /* CRITICAL (audit 2026-08-15 §2): the timeline values in the pNext
         * describe the semaphores listed in VkSubmitInfo::pWaitSemaphores —
         * without declaring the wait here the pNext values are ignored and
         * the combine batch runs immediately on stale partials. The stage
         * mask is mandatory once waitSemaphoreCount > 0 (VUID-...-parameter:
         * pWaitDstStageMask must be a valid pointer) — RADV dereferences it
         * and crashed without it. */
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &g_vk.timeline;
        wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        si.pWaitDstStageMask = &wait_stage;
    }

    /* TEMP DEBUG: DS4_VK_TIME_SUBMIT=1 splits submit vs wait cost. */
    struct timespec tsub0, tsub1, twait0;
    const bool time_submit = getenv("DS4_VK_TIME_SUBMIT") != NULL;
    if (time_submit) clock_gettime(CLOCK_MONOTONIC, &tsub0);
    /* P0 submit-gap telemetry: record the host wall clock right before
     * vkQueueSubmit; the previous submit's time is carried in the stats
     * module so the next print shows the recording gap between submits.
     * Gated by DS4_VK_TS inside the stats module (no-op otherwise). */
    {
        struct timespec tsg;
        clock_gettime(CLOCK_MONOTONIC, &tsg);
        ds4_vk_submit_gap_record((double)tsg.tv_sec * 1000.0 +
                                 (double)tsg.tv_nsec / 1e6);
    }
    ds4_gpu_tp_audit_mark(DS4_TP_AUDIT_T14_MERGE_SUBMIT_BEGIN);
    const double submit_audit_t0 = ds4_vk_audit_now_ms();
    VkResult res = vkQueueSubmit(g_vk.queue, 1, &si, NULL);
    ds4_gpu_tp_audit_vk_op("queue_submit",
                           ds4_vk_audit_now_ms() - submit_audit_t0);
    ds4_gpu_tp_audit_mark(DS4_TP_AUDIT_T15_MERGE_SUBMIT_RETURN);
    if (time_submit) {
        clock_gettime(CLOCK_MONOTONIC, &tsub1);
        fprintf(stderr, "ds4: submit cost: vkQueueSubmit=%.3f ms\n",
                (double)(tsub1.tv_sec - tsub0.tv_sec) * 1000.0 +
                (double)(tsub1.tv_nsec - tsub0.tv_nsec) / 1e6);
    }
    if (res != VK_SUCCESS) {
        ds4_vk_fail("vkQueueSubmit", res);
        g_vk.cb_active = false;
        vkFreeCommandBuffers(g_vk.device, g_vk.cmd_pool, 1, &g_vk.cb);
        g_vk.cb = NULL;
        /* AUDIT-2026-09-21 S4: the failure path used to return with
         * g_tl_mutex held, deadlocking every later submit/drain. */
        pthread_mutex_unlock(&g_tl_mutex);
        return 0;
    }
    g_vk.cb_active = false;
    /* Do NOT free a pending command buffer (UB): retire it once the GPU has
     * signaled the timeline value, or at the next wait point. */
    ds4_vk_pending_push(g_vk.cb, signal_value);
    g_vk.cb = NULL;
    g_vk.timeline_value = signal_value;
    pthread_mutex_unlock(&g_tl_mutex);

    if (wait) {
        ds4_gpu_tp_audit_mark(DS4_TP_AUDIT_T16_MERGE_WAIT_BEGIN);
        const double merge_wait_t0 = ds4_vk_audit_now_ms();
        if (time_submit) clock_gettime(CLOCK_MONOTONIC, &twait0);        if (!ds4_vk_timeline_host_wait(signal_value)) return 0;
        ds4_gpu_tp_audit_vk_op("merge_wait",
                               ds4_vk_audit_now_ms() - merge_wait_t0);
        ds4_gpu_tp_audit_mark(DS4_TP_AUDIT_T17_MERGE_COMPLETE);
        ds4_gpu_tp_audit_mark(DS4_TP_AUDIT_T19_NEXT_WORK_SUBMITTED);
        if (time_submit) {
            struct timespec twait1;
            clock_gettime(CLOCK_MONOTONIC, &twait1);
            fprintf(stderr, "ds4: submit cost: wait=%.3f ms\n",
                    (double)(twait1.tv_sec - twait0.tv_sec) * 1000.0 +
                    (double)(twait1.tv_nsec - twait0.tv_nsec) / 1e6);
        }
    }
    return 1;
}

void ds4_vk_abort_cb(void) {
    if (!g_vk.cb_active) return;
    g_vk.cb_active = false;
    vkFreeCommandBuffers(g_vk.device, g_vk.cmd_pool, 1, &g_vk.cb);
    g_vk.cb = NULL;
    /* The capture CB above was never submitted, but the pending list may
     * hold pre-island CBs the GPU is still running: wait first, then the
     * drain inside the wait is safe. */
    if (g_n_pending_cbs > 0)
        ds4_vk_timeline_host_wait(g_vk.timeline_value);
    else
        ds4_vk_pending_drain();
}

/* Decode-graph island capture target routing. */
int ds4_vk_capture_begin(VkCommandBuffer cb) {
    if (!cb || g_vk.capture_cb) return 0;
    g_vk.capture_cb = cb;
    return 1;
}

VkCommandBuffer ds4_vk_capture_end(void) {
    VkCommandBuffer cb = g_vk.capture_cb;
    g_vk.capture_cb = NULL;
    return cb;
}

VkCommandBuffer ds4_vk_capture_active(void) {
    return g_vk.capture_cb;
}

VkCommandBuffer ds4_vk_target_cb(void) {
    if (g_vk.capture_cb) return g_vk.capture_cb;
    return g_vk.cb_active ? g_vk.cb : NULL;
}

int ds4_vk_submit_cb_ref(VkCommandBuffer cb, bool wait) {
    if (!cb) return 0;
    const uint64_t signal_value = g_vk.timeline_value + 1;
    VkTimelineSemaphoreSubmitInfo tsi = {0};
    tsi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    tsi.signalSemaphoreValueCount = 1;
    tsi.pSignalSemaphoreValues = &signal_value;

    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.pNext = &tsi;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &g_vk.timeline;

    VkResult res = vkQueueSubmit(g_vk.queue, 1, &si, NULL);
    if (res != VK_SUCCESS) {
        ds4_vk_fail("vkQueueSubmit (ref cb)", res);
        return 0;
    }
    g_vk.timeline_value = signal_value;
    if (wait) {
        if (!ds4_vk_timeline_host_wait(signal_value)) return 0;
    }
    return 1;
}

uint64_t ds4_vk_timeline_value(void) {
    return g_vk.timeline_value;
}

int ds4_vk_timeline_host_wait(uint64_t value) {
    /* Short-circuit only against the real semaphore counter (the host-side
     * counter may run ahead of the GPU). */
    uint64_t current = 0;
    const double counter_t0 = ds4_vk_audit_now_ms();
    const VkResult counter_res =
        vkGetSemaphoreCounterValue(g_vk.device, g_vk.timeline, &current);
    ds4_gpu_tp_audit_vk_op("get_counter", ds4_vk_audit_now_ms() - counter_t0);
    if (counter_res != VK_SUCCESS) {
        ds4_vk_fail("vkGetSemaphoreCounterValue", counter_res);
        return 0;
    }
    if (value <= current) {
        /* Keep the host-side counter at the real one so the pending drain
         * frees every CB the GPU has actually completed. The update is
         * mutex-protected (AUDIT-2026-08-15-fase6 §5.4: the service
         * thread's signals and the engine's submits both advance the
         * counter; unlocked writes were C11 UB and a lost update could
         * desync the gate value plan). */
        pthread_mutex_lock(&g_tl_mutex);
        if (current > g_vk.timeline_value) g_vk.timeline_value = current;
        pthread_mutex_unlock(&g_tl_mutex);
        ds4_vk_pending_drain();
        return 1;
    }
    VkSemaphoreWaitInfo wi = {0};
    wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    wi.semaphoreCount = 1;
    wi.pSemaphores = &g_vk.timeline;
    wi.pValues = &value;
    const double wait_t0 = ds4_vk_audit_now_ms();
    VkResult res = vkWaitSemaphores(g_vk.device, &wi, UINT64_MAX);
    ds4_gpu_tp_audit_vk_op("wait_semaphore", ds4_vk_audit_now_ms() - wait_t0);
    if (res != VK_SUCCESS) { ds4_vk_fail("vkWaitSemaphores", res); return 0; }
    pthread_mutex_lock(&g_tl_mutex);
    if (value > g_vk.timeline_value) g_vk.timeline_value = value;
    pthread_mutex_unlock(&g_tl_mutex);
    ds4_vk_pending_drain();
    return 1;
}

/* Timed variant for the TP gate service thread (stream-ordered gates):
 * waits until the timeline reaches `value` or `timeout_ns` elapses.
 * Returns 1 on success, 0 on timeout/failure. The counter update is
 * mutex-protected (the engine's submits and the service thread's
 * signals both advance g_vk.timeline_value). */
int ds4_vk_timeline_host_wait_timeout(uint64_t value, uint64_t timeout_ns) {
    uint64_t current = 0;
    const double counter_t0 = ds4_vk_audit_now_ms();
    const VkResult counter_res =
        vkGetSemaphoreCounterValue(g_vk.device, g_vk.timeline, &current);
    ds4_gpu_tp_audit_vk_op("get_counter", ds4_vk_audit_now_ms() - counter_t0);
    if (counter_res != VK_SUCCESS) {
        ds4_vk_fail("vkGetSemaphoreCounterValue", counter_res);
        return 0;
    }
    if (value <= current) return 1;
    VkSemaphoreWaitInfo wi = {0};
    wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    wi.semaphoreCount = 1;
    wi.pSemaphores = &g_vk.timeline;
    wi.pValues = &value;
    const double wait_t0 = ds4_vk_audit_now_ms();
    const VkResult res = vkWaitSemaphores(g_vk.device, &wi, timeout_ns);
    ds4_gpu_tp_audit_vk_op("wait_semaphore", ds4_vk_audit_now_ms() - wait_t0);
    if (res == VK_TIMEOUT) return 0;
    if (res != VK_SUCCESS) { ds4_vk_fail("vkWaitSemaphores", res); return 0; }
    pthread_mutex_lock(&g_tl_mutex);
    if (value > g_vk.timeline_value) g_vk.timeline_value = value;
    pthread_mutex_unlock(&g_tl_mutex);
    return 1;
}

int ds4_vk_timeline_signal_host(uint64_t value) {
    uint64_t current = 0;
    const double counter_t0 = ds4_vk_audit_now_ms();
    const VkResult counter_res =
        vkGetSemaphoreCounterValue(g_vk.device, g_vk.timeline, &current);
    ds4_gpu_tp_audit_vk_op("get_counter", ds4_vk_audit_now_ms() - counter_t0);
    if (counter_res != VK_SUCCESS) {
        ds4_vk_fail("vkGetSemaphoreCounterValue", counter_res);
        return 0;
    }
    if (value <= current) {
        /* AUDIT-2026-08-17 §2b/§6.2: a host signal at or below the current
         * counter is a value-plan collision — some other signal (a GPU
         * batch, under bug 2b, or an out-of-order host signal) already
         * advanced the timeline past this value, so any wait armed on it
         * would be satisfied BEFORE the data this signal was supposed to
         * publish. This used to be a silent no-op and hid exactly the
         * class of bug that cost the decode divergence session. Under fix
         * 6.1 it must never fire (the batch that would advance past X_j
         * itself waits on X_j). Keep the no-op semantics but log loud. */
        fprintf(stderr,
                "ds4: timeline host signal %llu <= current %llu — value-plan "
                "collision or out-of-order host signal!\n",
                (unsigned long long)value, (unsigned long long)current);
        return 1;
    }
    /* vkSignalSemaphore: a HOST-side timeline signal — immediate, no
     * queue involvement. The old queue-submit-based signal (an empty
     * submission) entered the GPU queue BEHIND the batch that waits on
     * this value — the ordering raced the stream-ordered gates (the
     * arrival-slots test saw combine batches complete before their
     * exchange). Core 1.2. */
    VkSemaphoreSignalInfo ssi = {0};
    ssi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
    ssi.semaphore = g_vk.timeline;
    ssi.value = value;
    const double signal_t0 = ds4_vk_audit_now_ms();
    const VkResult res = vkSignalSemaphore(g_vk.device, &ssi);
    ds4_gpu_tp_audit_vk_op("signal_semaphore", ds4_vk_audit_now_ms() - signal_t0);
    if (res != VK_SUCCESS) { ds4_vk_fail("vkSignalSemaphore", res); return 0; }
    pthread_mutex_lock(&g_tl_mutex);
    if (value > g_vk.timeline_value) g_vk.timeline_value = value;
    pthread_mutex_unlock(&g_tl_mutex);
    return 1;
}

/* ---- GPU-side page touch (AUDIT-2026-08-15-fase6-stream-ordered §4) ----
 * The first GPU pass over a freshly reached arena range pays the
 * GPUVM/GTT page installation in a burst — measured 40-58 s on the pair
 * when a layer's range faults in inside a gate arrival window (leader
 * layer 10 runs 24/25/27, worker layer 16 runs 26/27), 2.5 s from the
 * amdgpu 60 s watchdog. Touch every 4 KiB page NOW (one 4 B read per
 * page via vk_touch.comp): the same cost, but at load time where no
 * timeout exists and while the engine is still starting. Synchronous.
 * DS4_VK_NO_ARENA_TOUCH=1 disables (A/B measurement).
 *
 * The per-CS cost of the install burst is SUPERLINEAR in the range size
 * (measured 2026-08-15: 400 MiB -> 1.2 ms, 4 GiB -> 11.5 ms, 75 GiB ->
 * 60.15 s — the giant CS also sits on the amdgpu watchdog and the reset
 * cancelled the next submit). The full-model span list can contain a
 * ~75 GiB tensor (single span, one arena chunk), so the touch breaks
 * every range into TOUCH_SUB_MAX sub-CSs: the install stays in the
 * linear regime and never approaches the watchdog. */
#define TOUCH_SUB_MAX (2ull << 30)   /* 2 GiB per CS: ~6 ms install */
static VkDeviceAddress g_touch_dummy_addr;   /* lazy scratch, 4 KiB */

int ds4_vk_gpu_touch_range(uint64_t dev_addr, uint64_t bytes) {
    if (!g_vk.device || !dev_addr || bytes == 0) return 1;
    const char *no = getenv("DS4_VK_NO_ARENA_TOUCH");
    if (no && no[0] && no[0] != '0') return 1;
    if (!g_touch_dummy_addr) {
        void *host = NULL;
        if (!ds4_vk_span_alloc(&host, 4096, false)) {
            fprintf(stderr, "ds4: touch scratch alloc failed\n");
            return 0;
        }
        const ds4_vk_span *s = ds4_vk_span_find(host);
        if (!s) { fprintf(stderr, "ds4: touch scratch span missing\n"); return 0; }
        g_touch_dummy_addr = s->addr;
    }
    VkPipeline pipe = ds4_vk_pipeline_get(vk_touch_spv, vk_touch_spv_len, NULL);
    if (!pipe) return 0;

    for (uint64_t off = 0; off < bytes; off += TOUCH_SUB_MAX) {
        const uint64_t sub = bytes - off < TOUCH_SUB_MAX ? bytes - off
                                                         : TOUCH_SUB_MAX;
        VkCommandBufferAllocateInfo ai = {0};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = g_vk.cmd_pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VkCommandBuffer cb = NULL;
        if (vkAllocateCommandBuffers(g_vk.device, &ai, &cb) != VK_SUCCESS ||
            !cb) {
            fprintf(stderr, "ds4: touch cb alloc failed\n");
            return 0;
        }
        VkCommandBufferBeginInfo bi = {0};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) {
            fprintf(stderr, "ds4: touch cb begin failed\n");
            vkFreeCommandBuffers(g_vk.device, g_vk.cmd_pool, 1, &cb);
            return 0;
        }
        struct { uint64_t m, dummy, size; } args = { dev_addr + off,
                                                      g_touch_dummy_addr,
                                                      sub };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdPushConstants(cb, ds4_vk_pipeline_layout(),
                           VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           (uint32_t)sizeof(args), &args);
        const uint64_t npages = (sub + 4095u) / 4096u;
        const uint32_t gx = npages > 65535u ? 65535u : (uint32_t)npages;
        const uint32_t gy = (uint32_t)((npages + 65534u) / 65535u);
        vkCmdDispatch(cb, gx, gy, 1);
        if (vkEndCommandBuffer(cb) != VK_SUCCESS) {
            fprintf(stderr, "ds4: touch cb end failed\n");
            vkFreeCommandBuffers(g_vk.device, g_vk.cmd_pool, 1, &cb);
            return 0;
        }
        pthread_mutex_lock(&g_tl_mutex);
        const uint64_t signal_value = g_vk.timeline_value + 1;
        VkTimelineSemaphoreSubmitInfo tsi = {0};
        tsi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        tsi.signalSemaphoreValueCount = 1;
        tsi.pSignalSemaphoreValues = &signal_value;
        VkSubmitInfo si = {0};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.pNext = &tsi;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &g_vk.timeline;
        const VkResult res = vkQueueSubmit(g_vk.queue, 1, &si, NULL);
        g_vk.timeline_value = signal_value;
        pthread_mutex_unlock(&g_tl_mutex);
        if (res != VK_SUCCESS) {
            ds4_vk_fail("vkQueueSubmit (touch)", res);
            vkFreeCommandBuffers(g_vk.device, g_vk.cmd_pool, 1, &cb);
            return 0;
        }
        const int waited = ds4_vk_timeline_host_wait(signal_value);
        vkFreeCommandBuffers(g_vk.device, g_vk.cmd_pool, 1, &cb);
        if (!waited) return 0;
    }
    return 1;
}
