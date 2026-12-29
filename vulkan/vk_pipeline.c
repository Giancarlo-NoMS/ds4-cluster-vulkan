#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include "vk_setup.h"
#include "vk_mem.h"
#include "vk_pipeline.h"

#include "vulkan/shaders/spv/vk_mb_subgroup.spv.h"

/* ---- pipeline cache (lazy, keyed by SPIR-V + spec hash) ---- */

typedef struct ds4_vk_pipeline_entry {
    const unsigned char *spv;
    size_t spv_len;
    uint64_t spec_hash;         /* 0 = no specialization */
    uint32_t req_size;          /* R12: requested subgroup size (32/64) */
    const char *name;           /* shader name tag (OT-0.2 register dump) */
    VkShaderModule module;
    VkPipeline pipeline;
} ds4_vk_pipeline_entry;

#define DS4_VK_PIPELINE_CACHE_MAX 512
static ds4_vk_pipeline_entry g_pipes[DS4_VK_PIPELINE_CACHE_MAX];
static uint32_t g_n_pipes;
static VkPipelineLayout g_layout;

static uint64_t spec_hash_fn(const VkSpecializationInfo *spec) {
    if (!spec || !spec->mapEntryCount) return 0;
    uint64_t h = 1469598103934665603ull;
    for (uint32_t i = 0; i < spec->mapEntryCount; i++) {
        const uint32_t *d = (const uint32_t *)
            ((const char *)spec->pData + spec->pMapEntries[i].offset);
        for (uint32_t k = 0; k < spec->pMapEntries[i].size / 4; k++) {
            h ^= d[k]; h *= 1099511628211ull;
        }
        h ^= spec->pMapEntries[i].constantID; h *= 1099511628211ull;
    }
    return h;
}

VkPipelineLayout ds4_vk_pipeline_layout(void) {
    if (g_layout) return g_layout;
    VkPushConstantRange pcr = {0};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = DS4_VK_MAX_PUSH;
    VkPipelineLayoutCreateInfo li = {0};
    li.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    li.pushConstantRangeCount = 1;
    li.pPushConstantRanges = &pcr;
    VkResult res = vkCreatePipelineLayout(g_vk.device, &li, NULL, &g_layout);
    if (res != VK_SUCCESS) ds4_vk_fail("vkCreatePipelineLayout", res);
    return g_layout;
}

VkPipeline ds4_vk_pipeline_get(const unsigned char *spv, size_t spv_len,
                               const VkSpecializationInfo *spec) {
    return ds4_vk_pipeline_get_named(spv, spv_len, spec, NULL);
}

VkPipeline ds4_vk_pipeline_get_named(const unsigned char *spv, size_t spv_len,
                                     const VkSpecializationInfo *spec,
                                     const char *name) {
    const uint64_t spec_hash = spec_hash_fn(spec);

    for (uint32_t i = 0; i < g_n_pipes; i++) {
        if (g_pipes[i].spv == spv && g_pipes[i].spv_len == spv_len &&
            g_pipes[i].spec_hash == spec_hash)
            return g_pipes[i].pipeline;
    }
    if (g_n_pipes >= DS4_VK_PIPELINE_CACHE_MAX) {
        fprintf(stderr, "ds4: Vulkan pipeline cache full\n");
        return NULL;
    }

    VkShaderModuleCreateInfo mci = {0};
    mci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    mci.codeSize = spv_len;
    mci.pCode = (const uint32_t *)spv;
    VkShaderModule module;
    VkResult res = vkCreateShaderModule(g_vk.device, &mci, NULL, &module);
    if (res != VK_SUCCESS) { ds4_vk_fail("vkCreateShaderModule", res); return NULL; }

    VkPipelineShaderStageCreateInfo sci = {0};
    sci.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    sci.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    sci.module = module;
    sci.pName = "main";
    sci.pSpecializationInfo = spec;

    /* Force Wave32 (RDNA3 native). This is the single most important
     * RDNA3-specific knob: subgroup ops below become single-cycle DPP ops
     * and the whole wave shares one scheduler. */
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req = {0};
    req.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    req.requiredSubgroupSize = DS4_VK_WAVE32;
    if (g_vk.subgroup_size_control)
        sci.pNext = &req;

    VkComputePipelineCreateInfo ci = {0};
    ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage = sci;
    ci.layout = ds4_vk_pipeline_layout();
    if (g_vk.capture_internal_reps && g_vk.has_pipe_exec) {
        ci.flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR | VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
    }

    VkPipeline pipeline;
    VkPipelineCache cache_to_use = g_vk.capture_internal_reps ? VK_NULL_HANDLE : g_vk.pipeline_cache;
    res = vkCreateComputePipelines(g_vk.device, cache_to_use, 1, &ci,
                                   NULL, &pipeline);
    if (res != VK_SUCCESS) {
        ds4_vk_fail("vkCreateComputePipelines", res);
        vkDestroyShaderModule(g_vk.device, module, NULL);
        return NULL;
    }

    ds4_vk_pipeline_entry *e = &g_pipes[g_n_pipes++];
    e->spv = spv; e->spv_len = spv_len; e->spec_hash = spec_hash;
    e->name = name; e->module = module; e->pipeline = pipeline;
    if (g_vk.capture_internal_reps && g_vk.has_pipe_exec && g_vk.pfn_pipe_props && g_vk.pfn_pipe_ir) {
        // defer dump to helper that handles file output; called immediately
        extern void ds4_vk_dump_pipeline_capture(VkPipeline pipeline, const char *name, uint64_t spec_hash);
        ds4_vk_dump_pipeline_capture(pipeline, name ? name : "unnamed", spec_hash);
    }
    return pipeline;
}

/* Capture dump helper — writes executable properties, stats, and internal reps (NIR/ACO/ASM) to files. */
void ds4_vk_dump_pipeline_capture(VkPipeline pipeline, const char *name, uint64_t spec_hash) {
    if (!g_vk.has_pipe_exec || !g_vk.pfn_pipe_props || !g_vk.pfn_pipe_stats || !g_vk.pfn_pipe_ir) return;
    const char *out_dir = getenv("DS4_VK_DUMP_DIR");
    if (!out_dir || !out_dir[0]) out_dir = "/tmp/ds4-isa";
    mkdir(out_dir, 0755);
    // sanitize name for filesystem
    char safe_name[128];
    size_t ni=0;
    for (size_t i=0; name[i] && ni+1<sizeof(safe_name); i++) {
        char c=name[i];
        if ((c>='a'&&c<='z')||(c>='A'&&c<='Z')||(c>='0'&&c<='9')||c=='_'||c=='-') safe_name[ni++]=c;
        else if (c=='/'||c==' '||c=='.') safe_name[ni++]='_';
        else safe_name[ni++]='_';
    }
    safe_name[ni]='\0';
    if (ni==0) { strcpy(safe_name, "unnamed"); }
    char base[512];
    snprintf(base, sizeof(base), "%s/%s_%016llx", out_dir, safe_name, (unsigned long long)spec_hash);
    VkPipelineInfoKHR pi={0};
    pi.sType=VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
    pi.pipeline=pipeline;
    uint32_t exec_cnt=0;
    VkResult r=g_vk.pfn_pipe_props(g_vk.device, &pi, &exec_cnt, NULL);
    if (r!=VK_SUCCESS || exec_cnt==0) {
        fprintf(stderr, "ds4: capture dump %s: no executables (%d)\n", safe_name, r);
        return;
    }
    VkPipelineExecutablePropertiesKHR *props=calloc(exec_cnt, sizeof(*props));
    for(uint32_t i=0;i<exec_cnt;i++) props[i].sType=VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
    r=g_vk.pfn_pipe_props(g_vk.device, &pi, &exec_cnt, props);
    if (r!=VK_SUCCESS) { free(props); return; }
    for(uint32_t ei=0; ei<exec_cnt; ei++){
        char exec_base[600];
        snprintf(exec_base,sizeof(exec_base),"%s_exec%u",base,ei);
        // properties file
        {
            char path[700]; snprintf(path,sizeof(path),"%s.props.txt",exec_base);
            FILE *f=fopen(path,"w"); if(f){
                fprintf(f,"name: %s\ndescription: %s\nsubgroupSize: %u\nstages: 0x%x\n",
                    props[ei].name, props[ei].description, props[ei].subgroupSize, props[ei].stages);
                fclose(f);
                fprintf(stderr,"ds4: dumped props %s\n",path);
            }
        }
        VkPipelineExecutableInfoKHR exInfo={0};
        exInfo.sType=VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR;
        exInfo.pipeline=pipeline;
        exInfo.executableIndex=ei;
        // statistics
        uint32_t scnt=0;
        r=g_vk.pfn_pipe_stats(g_vk.device,&exInfo,&scnt,NULL);
        if(r==VK_SUCCESS && scnt>0){
            VkPipelineExecutableStatisticKHR *stats=calloc(scnt,sizeof(*stats));
            for(uint32_t k=0;k<scnt;k++) stats[k].sType=VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
            r=g_vk.pfn_pipe_stats(g_vk.device,&exInfo,&scnt,stats);
            if(r==VK_SUCCESS){
                char path[700]; snprintf(path,sizeof(path),"%s.stats.txt",exec_base);
                FILE *f=fopen(path,"w"); if(f){
                    for(uint32_t k=0;k<scnt;k++){
                        const char *val="?"; char buf[64];
                        switch(stats[k].format){
                            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: val=stats[k].value.b32?"true":"false"; break;
                            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: snprintf(buf,sizeof(buf),"%lld",(long long)stats[k].value.i64); val=buf; break;
                            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: snprintf(buf,sizeof(buf),"%llu",(unsigned long long)stats[k].value.u64); val=buf; break;
                            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR: snprintf(buf,sizeof(buf),"%f",stats[k].value.f64); val=buf; break;
                            default: snprintf(buf,sizeof(buf),"?"); val=buf; break;
                        }
                        fprintf(f,"%s=%s # %s\n", stats[k].name, val, stats[k].description);
                    }
                    fclose(f);
                    fprintf(stderr,"ds4: dumped stats %s\n",path);
                }
            }
            free(stats);
        }
        // internal representations
        uint32_t ircnt=0;
        r=g_vk.pfn_pipe_ir(g_vk.device,&exInfo,&ircnt,NULL);
        if(r==VK_SUCCESS && ircnt>0){
            VkPipelineExecutableInternalRepresentationKHR *irs=calloc(ircnt,sizeof(*irs));
            for(uint32_t k=0;k<ircnt;k++) irs[k].sType=VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
            r=g_vk.pfn_pipe_ir(g_vk.device,&exInfo,&ircnt,irs);
            if(r!=VK_SUCCESS){ free(irs); continue; }
            // allocate buffers
            for(uint32_t k=0;k<ircnt;k++){
                if(irs[k].dataSize>0){
                    irs[k].pData=malloc(irs[k].dataSize+1);
                    if(irs[k].isText) ((char*)irs[k].pData)[irs[k].dataSize]='\0';
                }
            }
            uint32_t cnt2=ircnt;
            // need to reset sType after malloc? already set
            r=g_vk.pfn_pipe_ir(g_vk.device,&exInfo,&cnt2,irs);
            if(r==VK_SUCCESS){
                for(uint32_t k=0;k<cnt2;k++){
                    char safe_ir[128]; size_t ii=0;
                    for(size_t s=0; irs[k].name[s] && ii+1<sizeof(safe_ir); s++){
                        char c=irs[k].name[s];
                        if((c>='a'&&c<='z')||(c>='A'&&c<='Z')||(c>='0'&&c<='9')||c=='_'||c=='-') safe_ir[ii++]=c;
                        else safe_ir[ii++]='_';
                    }
                    safe_ir[ii]='\0';
                    char path[700];
                    const char *ext = irs[k].isText ? "txt" : "bin";
                    snprintf(path,sizeof(path),"%s.%s.%s",exec_base,safe_ir,ext);
                    FILE *f=fopen(path,"wb"); if(f){
                        if(irs[k].dataSize>0 && irs[k].pData) fwrite(irs[k].pData,1,irs[k].dataSize,f);
                        fclose(f);
                        fprintf(stderr,"ds4: dumped IR %s (%zu bytes, isText=%d)\n",path, irs[k].dataSize, irs[k].isText);
                    }
                    // also dump description file
                    char dpath[700]; snprintf(dpath,sizeof(dpath),"%s.%s.desc.txt",exec_base,safe_ir);
                    FILE *df=fopen(dpath,"w"); if(df){ fprintf(df,"name: %s\ndescription: %s\nisText: %d\ndataSize: %zu\n", irs[k].name, irs[k].description, irs[k].isText, irs[k].dataSize); fclose(df);}
                }
            }
            for(uint32_t k=0;k<ircnt;k++) free(irs[k].pData);
            free(irs);
        }
    }
    free(props);
}

/* Explicit-subgroup-size pipeline (R12, revisao-p0-p2): the caller
 * declares the REQUIRED subgroup size — 32 for the Wave32 kslice family,
 * 64 for the IQ4 F32 native 64-lane rows4 operator.  The cache key
 * includes the requested size; the requested size is recorded per entry
 * for observability (a 32-lane shader must never be requested through a
 * 64-getter and vice versa). */
VkPipeline ds4_vk_pipeline_get_subgroup(
        const unsigned char *spv, size_t spv_len,
        const VkSpecializationInfo *spec, const char *name,
        uint32_t req_size) {
    if (req_size != DS4_VK_WAVE32 && req_size != DS4_VK_WAVE64)
        return NULL;
    const uint64_t spec_hash = spec_hash_fn(spec);
    for (uint32_t i = 0; i < g_n_pipes; i++) {
        if (g_pipes[i].spv == spv && g_pipes[i].spv_len == spv_len &&
            g_pipes[i].spec_hash == spec_hash &&
            g_pipes[i].req_size == req_size)
            return g_pipes[i].pipeline;
    }
    if (g_n_pipes >= DS4_VK_PIPELINE_CACHE_MAX) {
        fprintf(stderr, "ds4: Vulkan pipeline cache full\n");
        return NULL;
    }
    VkShaderModuleCreateInfo mci = {0};
    mci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    mci.codeSize = spv_len;
    mci.pCode = (const uint32_t *)spv;
    VkShaderModule module;
    VkResult res = vkCreateShaderModule(g_vk.device, &mci, NULL, &module);
    if (res != VK_SUCCESS) { ds4_vk_fail("vkCreateShaderModule", res); return NULL; }

    VkPipelineShaderStageCreateInfo sci = {0};
    sci.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    sci.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    sci.module = module;
    sci.pName = "main";
    sci.pSpecializationInfo = spec;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req = {0};
    req.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    req.requiredSubgroupSize = req_size;
    if (g_vk.subgroup_size_control)
        sci.pNext = &req;
    else {
        fprintf(stderr,
                "ds4: subgroup-size pipeline needs VK_EXT_subgroup_size_control\n");
        vkDestroyShaderModule(g_vk.device, module, NULL);
        return NULL;
    }

    VkComputePipelineCreateInfo ci = {0};
    ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage = sci;
    ci.layout = ds4_vk_pipeline_layout();
    if (g_vk.capture_internal_reps && g_vk.has_pipe_exec) {
        ci.flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR | VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
    }

    VkPipeline pipeline;
    VkPipelineCache cache_to_use = g_vk.capture_internal_reps ? VK_NULL_HANDLE : g_vk.pipeline_cache;
    res = vkCreateComputePipelines(g_vk.device, cache_to_use, 1, &ci,
                                   NULL, &pipeline);
    if (res != VK_SUCCESS) {
        ds4_vk_fail("vkCreateComputePipelines", res);
        vkDestroyShaderModule(g_vk.device, module, NULL);
        return NULL;
    }

    static bool reported_size_by_name;
    if (!reported_size_by_name) {
        fprintf(stderr,
                "ds4: explicit-subgroup pipeline %s requested size=%u\n",
                name ? name : "unnamed", req_size);
        reported_size_by_name = true;
    }
    ds4_vk_pipeline_entry *e = &g_pipes[g_n_pipes++];
    e->spv = spv; e->spv_len = spv_len; e->spec_hash = spec_hash;
    e->req_size = req_size;
    e->name = name; e->module = module; e->pipeline = pipeline;
    if (g_vk.capture_internal_reps && g_vk.has_pipe_exec && g_vk.pfn_pipe_props && g_vk.pfn_pipe_ir) {
        extern void ds4_vk_dump_pipeline_capture(VkPipeline pipeline, const char *name, uint64_t spec_hash);
        ds4_vk_dump_pipeline_capture(pipeline, name ? name : "unnamed", spec_hash);
    }
    return pipeline;
}

/* 64-lane IQ4 F32 native rows4 operator (AUDIT 2026-09-03): see the
 * parameterized getter above; this wrapper keeps the historic name. */
VkPipeline ds4_vk_pipeline_get_native_subgroup(
        const unsigned char *spv, size_t spv_len,
        const VkSpecializationInfo *spec, const char *name) {
    return ds4_vk_pipeline_get_subgroup(spv, spv_len, spec, name,
                                        DS4_VK_WAVE64);
}

/* Wave32 kslice family (P2.5): the F32 kslice and Q8_0 kslice shaders are
 * 32-lane-per-row kernels; requesting 64 through the native getter was a
 * contract mismatch (R12). */
VkPipeline ds4_vk_pipeline_get_wave32(
        const unsigned char *spv, size_t spv_len,
        const VkSpecializationInfo *spec, const char *name) {
    return ds4_vk_pipeline_get_subgroup(spv, spv_len, spec, name,
                                        DS4_VK_WAVE32);
}

/* ---- OT-0.2: register-pressure dump (VK_KHR_pipeline_executable_ ----
 * ----     properties; RADV exposes VGPRs/SGPRs/spills)            ----
 *
 * Iterates the pipeline cache and prints, per pipeline, the executable
 * statistics (register usage, spills, code size). Enabled with
 * DS4_VK_DUMP_REGS=1 (or called directly by the harness). Criteria from
 * plan_ot.md OT-0.2: scratch/spill > 0 on a hot kernel = occupancy bug;
 * VGPR > 128 drops waves/SIMD below the maximum. */

static const char *pipe_stat_value(const VkPipelineExecutableStatisticKHR *s) {
    static __thread char buf[64];
    switch (s->format) {
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR:
            snprintf(buf, sizeof(buf), "%.0f", s->value.f64); return buf;
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
            snprintf(buf, sizeof(buf), "%lld", (long long)s->value.i64); return buf;
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
            snprintf(buf, sizeof(buf), "%llu", (unsigned long long)s->value.u64); return buf;
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
            return s->value.b32 ? "true" : "false";
        default:
            return "?";
    }
}

void ds4_vk_pipeline_dump_regs(void) {
    if (!g_vk.has_pipe_exec || !g_vk.pfn_pipe_stats) {
        fprintf(stderr, "ds4: pipeline register dump: "
                        "VK_KHR_pipeline_executable_properties unavailable\n");
        return;
    }
    fprintf(stderr, "ds4: pipeline register dump (%u pipelines):\n", g_n_pipes);
    for (uint32_t i = 0; i < g_n_pipes; i++) {
        VkPipelineExecutableInfoKHR ei = {0};
        ei.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR;
        ei.pipeline = g_pipes[i].pipeline;
        ei.executableIndex = 0;
        uint32_t n = 0;
        VkResult res = g_vk.pfn_pipe_stats(g_vk.device, &ei, &n, NULL);
        if (res != VK_SUCCESS || n == 0) {
            fprintf(stderr, "  [%2u] %-32s spec=%016llx: no stats\n", i,
                    g_pipes[i].name ? g_pipes[i].name : "(unnamed)",
                    (unsigned long long)g_pipes[i].spec_hash);
            continue;
        }
        VkPipelineExecutableStatisticKHR *stats =
            calloc(n, sizeof(*stats));
        for (uint32_t k = 0; k < n; k++)
            stats[k].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
        res = g_vk.pfn_pipe_stats(g_vk.device, &ei, &n, stats);
        if (res != VK_SUCCESS) {
            fprintf(stderr, "  [%2u] %-32s: stats query failed (%d)\n", i,
                    g_pipes[i].name ? g_pipes[i].name : "(unnamed)", (int)res);
            free(stats);
            continue;
        }
        fprintf(stderr, "  [%2u] %-32s spec=%016llx  ", i,
                g_pipes[i].name ? g_pipes[i].name : "(unnamed)",
                (unsigned long long)g_pipes[i].spec_hash);
        for (uint32_t k = 0; k < n; k++) {
            fprintf(stderr, "%s=%s ", stats[k].name, pipe_stat_value(&stats[k]));
        }
        fprintf(stderr, "\n");
        free(stats);
    }
}

/* ---- OT-0.1: actual pipeline subgroup-size probe ---- */

uint32_t ds4_vk_pipeline_probe_subgroup(void) {
    if (g_vk.pipeline_subgroup_size) return g_vk.pipeline_subgroup_size;

    void *host = NULL;
    if (!ds4_vk_span_alloc(&host, 4096, false)) {
        fprintf(stderr, "ds4: subgroup probe: span alloc failed\n");
        return 0;
    }
    const uint64_t out_addr = ds4_vk_addr_of(host);
    if (!out_addr) {
        fprintf(stderr, "ds4: subgroup probe: no device address\n");
        ds4_vk_span_release(host);
        return 0;
    }

    VkPipeline pipe = ds4_vk_pipeline_get(vk_mb_subgroup_spv,
                                          vk_mb_subgroup_spv_len, NULL);
    if (!pipe) {
        fprintf(stderr, "ds4: subgroup probe: pipeline creation failed\n");
        ds4_vk_span_release(host);
        return 0;
    }

    struct { uint64_t out; uint32_t n; uint32_t pad; } push = { out_addr, 64, 0 };
    if (!ds4_vk_begin_cb()) {
        ds4_vk_span_release(host);
        return 0;
    }
    ds4_vk_dispatch(pipe, &push, sizeof(push), 1, 1, 1);
    if (!ds4_vk_submit_cb(true)) {
        fprintf(stderr, "ds4: subgroup probe: submit failed\n");
        ds4_vk_abort_cb();
        ds4_vk_span_release(host);
        return 0;
    }

    /* Coherent mapping: visible after the timeline wait. */
    uint32_t val = ((const uint32_t *)host)[0];
    g_vk.pipeline_subgroup_size = val ? val : 0;
    ds4_vk_span_release(host);
    return g_vk.pipeline_subgroup_size;
}

/* ---- OT-0.3: per-dispatch GPU timestamps ---- */
#define DS4_VK_TS_REGION_PAIRS 65536   /* pairs per generation region
                                         (a 1024-token prefill chunk exceeds
                                         8192 dispatches; pool = 2 regions x
                                         2 slots x 65536 x 8 B = 2 MiB) */
#define DS4_VK_TS_HIST_MAX 256
typedef struct ds4_vk_ts_rec {
    const char *name;
    const char *stage;
    uint64_t spec;
    uint32_t gen;
    uint32_t path_id;
    uint32_t gx, gy;   /* grid do dispatch (shape por kernel no M=1) */
} ds4_vk_ts_rec;
typedef struct ds4_vk_ts_hist {
    const char *name;
    const char *stage;
    uint64_t spec;
    uint32_t path_id;
    uint32_t gx, gy;
    uint64_t count;
    uint64_t ns;
} ds4_vk_ts_hist;

static void ts_print(void);   /* OT-0.3: cleanup flush needs it */
static VkQueryPool g_ts_pool;
static uint32_t g_ts_cap;          /* pairs per region (2 regions) */
static float g_ts_period_ns = 1.0f;
static uint32_t g_ts_next;         /* next pair in the current region */
static uint32_t g_ts_gen;          /* stats-period generation (region = gen&1) */
static bool g_ts_enabled;
static ds4_vk_ts_rec *g_ts_recs;   /* host record per pair (both regions) */
static ds4_vk_ts_hist g_ts_hist[DS4_VK_TS_HIST_MAX];
static uint32_t g_ts_n_hist;
/* Qwen stage stack (DS4_QWEN_PROFILE): captured alongside TS */
#define DS4_QWEN_STAGE_STACK_MAX 16
static const char *g_qwen_stage_stack[DS4_QWEN_STAGE_STACK_MAX];
static int g_qwen_stage_depth;
static uint32_t g_qwen_path_id;
/* per-command-buffer range tracking (reset when the target cb changes) */
static VkCommandBuffer g_ts_last_cb;
static uint32_t g_cb_ts_first, g_cb_ts_n;

static int ds4_vk_ts_init(void) {
    if (g_ts_pool) return 1;
    g_ts_cap = DS4_VK_TS_REGION_PAIRS;
    VkQueryPoolCreateInfo qci = {0};
    qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qci.queryCount = 2u * 2u * g_ts_cap;   /* 2 regions × 2 slots per pair */
    if (vkCreateQueryPool(g_vk.device, &qci, NULL, &g_ts_pool) != VK_SUCCESS) {
        fprintf(stderr, "ds4: TS: query pool creation failed\n");
        return 0;
    }
    g_ts_recs = calloc(2u * g_ts_cap, sizeof(*g_ts_recs));
    if (!g_ts_recs) return 0;
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(g_vk.phys, &props);
    g_ts_period_ns = props.limits.timestampPeriod;
    return 1;
}

void ds4_vk_ts_cleanup(void) {
    if (g_ts_pool) {
        /* OT-0.3: prefill-only runs never hit end_commands with work, so
         * the accumulated histogram would be lost — flush it here. */
        if (g_ts_enabled && g_ts_n_hist > 0) {
            fprintf(stderr, "ds4: vk ts histogram (cleanup flush):\n");
            ts_print();
        }
        vkDestroyQueryPool(g_vk.device, g_ts_pool, NULL);
        g_ts_pool = NULL;
    }
    free(g_ts_recs); g_ts_recs = NULL;
    g_ts_enabled = false;
}

/* ---- Minimal Qwen TP gate GPU timestamps --------------------------
 * The regular DS4_VK_TS path timestamps every dispatch and is deliberately
 * not used for the gate-boundary audit: on this driver it is sufficiently
 * intrusive to perturb the decode schedule.  This separate pool records a
 * fixed four-query tuple per explicitly audited Qwen gate.  Slots are never
 * reused during a process, so no query reset or cross-generation bookkeeping
 * is needed; a fresh audit process has a fresh pool. */
#define DS4_VK_GATE_TS_MAX_GATES 16384u
typedef struct ds4_vk_gate_ts_slot {
    uint8_t marked[DS4_VK_GATE_GPU_POINT_COUNT];
} ds4_vk_gate_ts_slot;
static VkQueryPool g_gate_ts_pool;
static ds4_vk_gate_ts_slot *g_gate_ts_slots;
static uint32_t g_gate_ts_next;
static float g_gate_ts_period_ns = 1.0f;
static int g_gate_ts_disabled;

static int ds4_vk_gate_ts_enabled(void) {
    const char *e = getenv("DS4_QWEN_GATE_GPU_TS");
    return !g_gate_ts_disabled && e && e[0] && strcmp(e, "0") != 0;
}

static int ds4_vk_gate_ts_init(void) {
    if (g_gate_ts_pool) return 1;
    if (!ds4_vk_gate_ts_enabled() || !g_vk.device || !g_vk.phys)
        return 0;
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(g_vk.phys, &props);
    if (props.limits.timestampComputeAndGraphics == VK_FALSE ||
        props.limits.timestampPeriod <= 0.0f) {
        fprintf(stderr, "ds4: Qwen gate GPU timestamps unavailable on device\n");
        g_gate_ts_disabled = 1;
        return 0;
    }
    VkQueryPoolCreateInfo qci = {0};
    qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qci.queryCount = DS4_VK_GATE_TS_MAX_GATES *
                     DS4_VK_GATE_GPU_POINT_COUNT;
    if (vkCreateQueryPool(g_vk.device, &qci, NULL, &g_gate_ts_pool) != VK_SUCCESS) {
        fprintf(stderr, "ds4: Qwen gate GPU timestamp query pool creation failed\n");
        g_gate_ts_disabled = 1;
        return 0;
    }
    g_gate_ts_slots = calloc(DS4_VK_GATE_TS_MAX_GATES,
                             sizeof(*g_gate_ts_slots));
    if (!g_gate_ts_slots) {
        vkDestroyQueryPool(g_vk.device, g_gate_ts_pool, NULL);
        g_gate_ts_pool = VK_NULL_HANDLE;
        g_gate_ts_disabled = 1;
        return 0;
    }
    g_gate_ts_period_ns = props.limits.timestampPeriod;
    g_gate_ts_next = 0;
    fprintf(stderr,
            "ds4: Qwen gate GPU timestamps active (four markers/gate, "
            "period=%.1f ns)\n", g_gate_ts_period_ns);
    return 1;
}

uint32_t ds4_vk_gate_ts_begin(void) {
    if (!ds4_vk_gate_ts_init() || g_gate_ts_next >= DS4_VK_GATE_TS_MAX_GATES)
        return 0;
    /* id 0 is reserved for "not collected"/disabled. */
    return ++g_gate_ts_next;
}

void ds4_vk_gate_ts_mark(uint32_t id, VkCommandBuffer cb, uint32_t point) {
    if (!id || !cb || point >= DS4_VK_GATE_GPU_POINT_COUNT ||
        !g_gate_ts_pool || id > g_gate_ts_next)
        return;
    ds4_vk_gate_ts_slot *slot = &g_gate_ts_slots[id - 1u];
    if (slot->marked[point]) return;
    const uint32_t query = (id - 1u) * DS4_VK_GATE_GPU_POINT_COUNT + point;
    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                         g_gate_ts_pool, query);
    slot->marked[point] = 1;
}

/* Campanha 3: MERGE_BEGIN adiado para o primeiro command buffer do
 * consumidor (o merge do decode DeepSeek nao tem dispatch proprio). */
static uint32_t g_gate_ts_merge_armed;

void ds4_vk_gate_ts_arm_merge_begin(uint32_t id) {
    g_gate_ts_merge_armed = id;
}

void ds4_vk_gate_ts_mark_merge_begin_if_armed(VkCommandBuffer cb) {
    const uint32_t id = g_gate_ts_merge_armed;
    if (!id) return;
    /* Consome o arm sempre: um pool desabilitado/exaurido nao pode deixar o
     * armamento vazar para o batch seguinte. */
    g_gate_ts_merge_armed = 0;
    ds4_vk_gate_ts_mark(id, cb, DS4_VK_GATE_GPU_MERGE_BEGIN);
}

int ds4_vk_gate_ts_read_ex(uint32_t id, double *producer_ms, double *merge_ms,
                           double *exposed_ms) {
    if (producer_ms) *producer_ms = 0.0;
    if (merge_ms) *merge_ms = 0.0;
    if (exposed_ms) *exposed_ms = 0.0;
    if (!id || !g_gate_ts_pool || id > g_gate_ts_next) return 0;
    const ds4_vk_gate_ts_slot *slot = &g_gate_ts_slots[id - 1u];
    /* Campanha 3: PRODUCER_END + MERGE_BEGIN sao obrigatorios; os outros
     * dois ficam opcionais para o caminho DeepSeek (sem merge end). */
    if (!slot->marked[DS4_VK_GATE_GPU_PRODUCER_END] ||
        !slot->marked[DS4_VK_GATE_GPU_MERGE_BEGIN]) return 0;
    uint64_t q[DS4_VK_GATE_GPU_POINT_COUNT] = {0};
    const uint32_t base = (id - 1u) * DS4_VK_GATE_GPU_POINT_COUNT;
    VkResult res = vkGetQueryPoolResults(
        g_vk.device, g_gate_ts_pool, base, DS4_VK_GATE_GPU_POINT_COUNT,
        sizeof(q), q, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
    if (res != VK_SUCCESS) return 0;
    if (producer_ms && slot->marked[DS4_VK_GATE_GPU_PRODUCER_BEGIN] &&
        q[DS4_VK_GATE_GPU_PRODUCER_END] >=
        q[DS4_VK_GATE_GPU_PRODUCER_BEGIN])
        *producer_ms = (double)(q[DS4_VK_GATE_GPU_PRODUCER_END] -
                                q[DS4_VK_GATE_GPU_PRODUCER_BEGIN]) *
                       (double)g_gate_ts_period_ns / 1e6;
    if (merge_ms && slot->marked[DS4_VK_GATE_GPU_MERGE_END] &&
        q[DS4_VK_GATE_GPU_MERGE_END] >=
        q[DS4_VK_GATE_GPU_MERGE_BEGIN])
        *merge_ms = (double)(q[DS4_VK_GATE_GPU_MERGE_END] -
                             q[DS4_VK_GATE_GPU_MERGE_BEGIN]) *
                    (double)g_gate_ts_period_ns / 1e6;
    if (exposed_ms && q[DS4_VK_GATE_GPU_MERGE_BEGIN] >=
                       q[DS4_VK_GATE_GPU_PRODUCER_END])
        *exposed_ms = (double)(q[DS4_VK_GATE_GPU_MERGE_BEGIN] -
                               q[DS4_VK_GATE_GPU_PRODUCER_END]) *
                      (double)g_gate_ts_period_ns / 1e6;
    return 1;
}

int ds4_vk_gate_ts_read(uint32_t id, double *producer_ms, double *merge_ms) {
    return ds4_vk_gate_ts_read_ex(id, producer_ms, merge_ms, NULL);
}

void ds4_vk_gate_ts_cleanup(void) {
    if (g_gate_ts_pool && g_vk.device)
        vkDestroyQueryPool(g_vk.device, g_gate_ts_pool, NULL);
    g_gate_ts_pool = VK_NULL_HANDLE;
    free(g_gate_ts_slots);
    g_gate_ts_slots = NULL;
    g_gate_ts_next = 0;
    g_gate_ts_disabled = 0;
    g_gate_ts_merge_armed = 0;
}

/* Qwen stage helpers */
void ds4_vk_qwen_stage_push(const char *stage) {
    if (!stage || g_qwen_stage_depth >= DS4_QWEN_STAGE_STACK_MAX) return;
    g_qwen_stage_stack[g_qwen_stage_depth++] = stage;
}
void ds4_vk_qwen_stage_pop(void) {
    if (g_qwen_stage_depth > 0) g_qwen_stage_depth--;
}
const char *ds4_vk_qwen_stage_current(void) {
    return g_qwen_stage_depth > 0 ? g_qwen_stage_stack[g_qwen_stage_depth - 1] : NULL;
}
void ds4_vk_qwen_path_set(uint32_t path_id) { g_qwen_path_id = path_id; }
uint32_t ds4_vk_qwen_path_current(void) { return g_qwen_path_id; }

/* ---- Low-perturbation Qwen coarse GPU stage timestamps -----------------
 *
 * DS4_VK_TS timestamps every dispatch and is deliberately unsuitable for a
 * performance-authority profile.  This path records only the outer
 * batch_* stage boundaries.  The query values are kept for the lifetime of
 * the process and read after the Qwen batch's final timeline wait.  A stage
 * may cross an intentional segmented command-buffer boundary; Vulkan
 * timestamps from consecutive submissions are still comparable on the same
 * queue, so its pair remains one aggregate interval.
 */
/* The decode graph uses the same coarse markers as prefill.  A context-2048
 * diagnostic contains sixteen physical M=128 prefill batches before the
 * steady M=1 window; keep enough pairs to reach the decode markers without
 * changing the normal (disabled) production path.  AUDIT-2026-09-13 A4:
 * 256K pairs cover the full 2012-token campaign runs; the wrap path below
 * recycles the range once every closed pair has been reported. */
#define DS4_QWEN_GPU_STAGE_MAX_PAIRS 262144u
typedef struct ds4_qwen_gpu_stage_rec {
    const char *name;
    uint32_t query;
    uint32_t parent;
    uint8_t closed;
    uint8_t reported;
} ds4_qwen_gpu_stage_rec;

static VkQueryPool g_qwen_gpu_stage_pool;
static ds4_qwen_gpu_stage_rec *g_qwen_gpu_stage_recs;
static uint32_t g_qwen_gpu_stage_next;
static uint32_t g_qwen_gpu_stage_reported;
static uint32_t g_qwen_gpu_stage_need_reset;
static uint32_t g_qwen_gpu_stage_shape;
static float g_qwen_gpu_stage_period_ns = 1.0f;
static int g_qwen_gpu_stage_init_state;

static int ds4_qwen_gpu_stage_enabled(void) {
    if (g_qwen_gpu_stage_init_state == 0) {
        const char *e = getenv("DS4_QWEN_GPU_PROFILE");
        g_qwen_gpu_stage_init_state =
            (e && e[0] && strcmp(e, "0") != 0) ? 1 : -1;
    }
    return g_qwen_gpu_stage_init_state > 0;
}

static int ds4_qwen_gpu_stage_coarse_name(const char *stage) {
    /* The inner qsa_proj/indexer/select/attention/out markers occur once per
     * token in batch full-attention.  Keep them out of this deliberately
     * small marker set; the enclosing batch_attn_qsa interval is the coarse
     * authority requested by the campaign.  The MTP verify-band family
     * markers use the `vf_` prefix and are coarse by construction. */
    return stage && (strncmp(stage, "batch_", 6) == 0 ||
                     strncmp(stage, "vf_", 3) == 0);
}

static int ds4_qwen_gpu_stage_init(void) {
    if (!ds4_qwen_gpu_stage_enabled() || !g_vk.device || !g_vk.phys)
        return 0;
    if (g_qwen_gpu_stage_pool) return 1;
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(g_vk.phys, &props);
    if (props.limits.timestampComputeAndGraphics == VK_FALSE ||
        props.limits.timestampPeriod <= 0.0f) {
        fprintf(stderr,
                "ds4: Qwen coarse GPU timestamps unavailable on device\n");
        g_qwen_gpu_stage_init_state = -1;
        return 0;
    }
    VkQueryPoolCreateInfo qci = {0};
    qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qci.queryCount = 2u * DS4_QWEN_GPU_STAGE_MAX_PAIRS;
#ifdef VK_QUERY_POOL_CREATE_RESET_BIT_KHR
    /* AUDIT-2026-09-13 (A4): timestamp queries must be reset before their
     * first use.  The reset bit makes every vkCmdWriteTimestamp2 reset its
     * own query, so a pool index can be reused without an explicit reset;
     * the wrap path below additionally resets the full range once all
     * previous results have been consumed. */
    qci.flags = VK_QUERY_POOL_CREATE_RESET_BIT_KHR;
#endif
    if (vkCreateQueryPool(g_vk.device, &qci, NULL, &g_qwen_gpu_stage_pool) !=
        VK_SUCCESS) {
        fprintf(stderr,
                "ds4: Qwen coarse GPU timestamp query pool creation failed\n");
        g_qwen_gpu_stage_init_state = -1;
        return 0;
    }
    g_qwen_gpu_stage_recs = calloc(DS4_QWEN_GPU_STAGE_MAX_PAIRS,
                                   sizeof(*g_qwen_gpu_stage_recs));
    if (!g_qwen_gpu_stage_recs) {
        vkDestroyQueryPool(g_vk.device, g_qwen_gpu_stage_pool, NULL);
        g_qwen_gpu_stage_pool = VK_NULL_HANDLE;
        g_qwen_gpu_stage_init_state = -1;
        return 0;
    }
    g_qwen_gpu_stage_period_ns = props.limits.timestampPeriod;
    /* Reset the full range before the first timestamp write (AUDIT A4). */
    g_qwen_gpu_stage_need_reset = 1;
    fprintf(stderr,
            "ds4: Qwen coarse GPU timestamps active (batch stage pairs, "
            "period=%.1f ns)\n", g_qwen_gpu_stage_period_ns);
    return 1;
}

void ds4_vk_qwen_gpu_stage_mark(const char *stage, int begin) {
    if (!ds4_qwen_gpu_stage_coarse_name(stage) ||
        !ds4_qwen_gpu_stage_init()) return;
    VkCommandBuffer cb = ds4_vk_target_cb();
    if (!cb) return;
    if (g_qwen_gpu_stage_need_reset) {
        vkCmdResetQueryPool(cb, g_qwen_gpu_stage_pool, 0,
                            2u * DS4_QWEN_GPU_STAGE_MAX_PAIRS);
        g_qwen_gpu_stage_need_reset = 0;
    }
    if (begin) {
        if (g_qwen_gpu_stage_next >= DS4_QWEN_GPU_STAGE_MAX_PAIRS) {
            /* AUDIT-2026-09-13 (A4): recycle the range so the profile keeps
             * covering the whole run.  Unreported pairs (typically results
             * the GPU has not retired yet) are discarded: the reset is
             * recorded in queue order after every prior timestamp write, and
             * the record table restarts from zero. */
            static bool reported_wrap;
            if (!reported_wrap) {
                printf("ds4: Qwen coarse GPU timestamp pool recycled "
                       "(%u pairs per window)\n",
                       DS4_QWEN_GPU_STAGE_MAX_PAIRS);
                fflush(stdout);
                reported_wrap = true;
            }
            g_qwen_gpu_stage_next = 0;
            g_qwen_gpu_stage_reported = 0;
            vkCmdResetQueryPool(cb, g_qwen_gpu_stage_pool, 0,
                                2u * DS4_QWEN_GPU_STAGE_MAX_PAIRS);
        }
        const uint32_t p = g_qwen_gpu_stage_next++;
        g_qwen_gpu_stage_recs[p].name = stage;
        g_qwen_gpu_stage_recs[p].query = 2u * p;
        g_qwen_gpu_stage_recs[p].parent = UINT32_MAX;
        for (uint32_t q = p; q > 0; q--) {
            if (!g_qwen_gpu_stage_recs[q - 1u].closed) {
                g_qwen_gpu_stage_recs[p].parent = q - 1u;
                break;
            }
        }
        g_qwen_gpu_stage_recs[p].closed = 0;
        g_qwen_gpu_stage_recs[p].reported = 0;
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                             g_qwen_gpu_stage_pool, 2u * p);
        return;
    }

    /* Stage calls are properly nested in the Qwen executor.  Search from
     * the newest record so a repeated stage name still closes its own pair;
     * inner non-coarse markers never allocate records. */
    for (uint32_t p = g_qwen_gpu_stage_next; p > 0; p--) {
        ds4_qwen_gpu_stage_rec *r = &g_qwen_gpu_stage_recs[p - 1u];
        if (!r->closed && r->name && stage && !strcmp(r->name, stage)) {
            vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                 g_qwen_gpu_stage_pool, r->query + 1u);
            r->closed = 1;
            return;
        }
    }
}

void ds4_vk_qwen_gpu_stage_set_shape(uint32_t n_tokens) {
    g_qwen_gpu_stage_shape = n_tokens;
}

void ds4_vk_qwen_gpu_stage_report(void) {
    if (!g_qwen_gpu_stage_pool || !g_qwen_gpu_stage_recs ||
        g_qwen_gpu_stage_reported >= g_qwen_gpu_stage_next) return;
    typedef struct {
        const char *name;
        uint32_t count;
        uint64_t ticks;
        const char *parent_name; /* non-NULL once a nested record is seen */
    } stage_sum;
    stage_sum sums[64] = {0};
    uint32_t n_sums = 0;
    uint64_t total_ticks = 0;
    uint32_t closed = 0, unavailable = 0;
    for (uint32_t p = g_qwen_gpu_stage_reported;
         p < g_qwen_gpu_stage_next; p++) {
        ds4_qwen_gpu_stage_rec *r = &g_qwen_gpu_stage_recs[p];
        if (r->reported) continue;
        if (!r->closed) { unavailable++; continue; }
        uint64_t q[2] = {0, 0};
        const VkResult res = vkGetQueryPoolResults(
            g_vk.device, g_qwen_gpu_stage_pool, r->query, 2u,
            sizeof(q), q, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
        if (res != VK_SUCCESS || q[1] < q[0]) {
            /* The token/profile boundary can precede the queue wait.  Keep
             * this pair pending so the post-readback report can collect it. */
            unavailable++;
            continue;
        }
        r->reported = 1;
        closed++;
        const uint64_t ticks = q[1] - q[0];
        /* Nested records (currently the selected WMMA target inside
         * batch_hc_attn, vf_head_mv inside vf_head, ...) are reported
         * individually but excluded from the outer total, keeping the
         * percentages non-overlapping.  The report tags each row with
         * scope=top|child and parent=NAME so no consumer can sum the tree
         * by accident (AUDIT-2026-09-19 P0). */
        const bool is_top = (r->parent == UINT32_MAX);
        if (is_top)
            total_ticks += ticks;
        uint32_t s = UINT32_MAX;
        for (uint32_t i = 0; i < n_sums; i++) {
            if (!strcmp(sums[i].name, r->name)) { s = i; break; }
        }
        if (s == UINT32_MAX && n_sums < 64u) {
            s = n_sums++;
            sums[s].name = r->name;
        }
        if (s != UINT32_MAX) {
            sums[s].count++;
            sums[s].ticks += ticks;
            if (!is_top && !sums[s].parent_name &&
                r->parent < g_qwen_gpu_stage_next)
                sums[s].parent_name = g_qwen_gpu_stage_recs[r->parent].name;
        }
    }
    /* Retain the first unavailable pair for a later report after the
     * executor has performed its mandatory output readback/synchronization. */
    g_qwen_gpu_stage_reported = g_qwen_gpu_stage_next;
    for (uint32_t p = 0; p < g_qwen_gpu_stage_next; p++) {
        if (!g_qwen_gpu_stage_recs[p].reported) {
            g_qwen_gpu_stage_reported = p;
            break;
        }
    }
    if (closed == 0) {
        if (unavailable)
            fprintf(stderr,
                    "ds4: qwen GPU coarse profile: no completed timestamp "
                    "pairs (unavailable=%u)\n", unavailable);
        return;
    }
    for (uint32_t i = 0; i < n_sums; i++) {
        for (uint32_t j = i + 1u; j < n_sums; j++) {
            if (sums[j].ticks > sums[i].ticks) {
                stage_sum tmp = sums[i]; sums[i] = sums[j]; sums[j] = tmp;
            }
        }
    }
    fprintf(stderr,
            "ds4: qwen GPU coarse profile "
            "(timestampPeriod=%.1f ns, pairs=%u, unavailable=%u, "
            "n_tokens=%u):\n",
            g_qwen_gpu_stage_period_ns, closed, unavailable,
            g_qwen_gpu_stage_shape);
    fprintf(stderr, "ds4: qwen GPU stage                         count    "
                    "GPU ms    %%top  scope\n");
    for (uint32_t i = 0; i < n_sums; i++) {
        const double ms = (double)sums[i].ticks *
                          (double)g_qwen_gpu_stage_period_ns / 1e6;
        const double pct = total_ticks ?
            (double)sums[i].ticks * 100.0 / (double)total_ticks : 0.0;
        if (sums[i].parent_name)
            fprintf(stderr,
                    "ds4: qwen GPU stage %-26s %5u %9.3f %7.2f%%  "
                    "scope=child parent=%s\n",
                    sums[i].name, sums[i].count, ms, pct,
                    sums[i].parent_name);
        else
            fprintf(stderr,
                    "ds4: qwen GPU stage %-26s %5u %9.3f %7.2f%%  "
                    "scope=top\n",
                    sums[i].name, sums[i].count, ms, pct);
    }
    fprintf(stderr, "ds4: qwen GPU stage TOTAL closed=%u GPU_ms=%.3f\n",
            closed, (double)total_ticks * (double)g_qwen_gpu_stage_period_ns /
                   1e6);
}

void ds4_vk_qwen_gpu_stage_cleanup(void) {
    if (g_qwen_gpu_stage_pool && g_vk.device)
        vkDestroyQueryPool(g_vk.device, g_qwen_gpu_stage_pool, NULL);
    g_qwen_gpu_stage_pool = VK_NULL_HANDLE;
    free(g_qwen_gpu_stage_recs);
    g_qwen_gpu_stage_recs = NULL;
    g_qwen_gpu_stage_next = 0;
    g_qwen_gpu_stage_reported = 0;
    g_qwen_gpu_stage_need_reset = 0;
    g_qwen_gpu_stage_init_state = 0;
}

/* DS4_VK_TS_SHAPE=1: a chave do histograma passa a incluir o grid do
 * dispatch; no decode M=1 (por kernel) isso separa matvecs de shapes
 * diferentes que compartilham o mesmo SPIR-V.  Sem a env a saida fica
 * identica a historica (parsers existentes seguem validos). */
static int getenv_shape_key(void) {
    static int cached = -1;
    if (cached < 0) cached = getenv("DS4_VK_TS_SHAPE") ? 1 : 0;
    return cached;
}

/* Record begin/end timestamps around a dispatch (debug mode only). */
static void ts_record(VkCommandBuffer cb, VkPipeline pipeline,
                      uint32_t gx, uint32_t gy) {
    if (!g_ts_enabled || !cb || cb == g_vk.capture_cb) return;
    if (!ds4_vk_ts_init()) { g_ts_enabled = false; return; }
    if (g_ts_next >= g_ts_cap) {
        fprintf(stderr, "ds4: TS: pair capacity (%u) exhausted in one stats "
                        "period; further dispatches untimed\n", g_ts_cap);
        g_ts_enabled = false;
        return;
    }
    /* pipeline -> name/spec lookup */
    const char *name = NULL;
    uint64_t spec = 0;
    for (uint32_t i = 0; i < g_n_pipes; i++) {
        if (g_pipes[i].pipeline == pipeline) {
            name = g_pipes[i].name ? g_pipes[i].name : "(unnamed)";
            spec = g_pipes[i].spec_hash;
            break;
        }
    }
    const char *stage = ds4_vk_qwen_stage_current();
    if (!stage) stage = "unspecified";
    if (cb != g_ts_last_cb) { g_ts_last_cb = cb; g_cb_ts_first = g_ts_next; g_cb_ts_n = 0; }
    const uint32_t p = g_ts_next++;
    const uint32_t base = (uint32_t)((g_ts_gen & 1u) * 2u * g_ts_cap);
    g_ts_recs[p].name = name; g_ts_recs[p].stage = stage; g_ts_recs[p].spec = spec; g_ts_recs[p].gen = g_ts_gen; g_ts_recs[p].path_id = g_qwen_path_id;
    g_ts_recs[p].gx = gx; g_ts_recs[p].gy = gy;
    /* ALL_COMMANDS (not COMPUTE_SHADER) for the begin stamp: written after
     * ALL previous commands complete (incl. the barrier + the previous
     * kernel's write drain), so the delta measures THIS dispatch only.
     * COMPUTE_SHADER fired when the PREVIOUS kernel's compute ended,
     * attributing the previous drain (tens of us after big matvecs) to
     * the follower (a small rms_norm read as ~94 us). */
    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, g_ts_pool,
                         base + 2u * p);
}

static void ts_record_end(VkCommandBuffer cb) {
    if (!g_ts_enabled || !cb || cb == g_vk.capture_cb) return;
    if (g_ts_last_cb != cb) return;
    const uint32_t p = g_ts_next - 1u;
    const uint32_t base = (uint32_t)((g_ts_gen & 1u) * 2u * g_ts_cap);
    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, g_ts_pool,
                         base + 2u * p + 1u);
    g_cb_ts_n++;
}

void ds4_vk_ts_cb_take(VkCommandBuffer cb, uint32_t *first, uint32_t *n,
                       uint32_t *gen) {
    *first = *n = *gen = 0;
    /* NOT gated on g_ts_enabled: the pairs were already recorded; the
     * exhaustion path disables further recording but must not orphan the
     * pairs this cb carries (the prefill chunk exhausts the pool mid-cb). */
    if (cb != g_ts_last_cb || g_cb_ts_n == 0) return;
    *first = g_cb_ts_first; *n = g_cb_ts_n; *gen = g_ts_gen;
    g_ts_last_cb = NULL; g_cb_ts_n = 0;
}

void ds4_vk_ts_accumulate(uint32_t first, uint32_t n, uint32_t gen) {
    if (!g_ts_enabled || !g_ts_pool || n == 0) return;
    const uint32_t base = (uint32_t)((gen & 1u) * 2u * g_ts_cap);
    uint64_t buf[2];
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t p = first + i;
        if (p >= g_ts_cap) break;
        /* skip pairs overwritten by a later stats period */
        if (g_ts_recs[p].gen != gen) continue;
        VkResult res = vkGetQueryPoolResults(g_vk.device, g_ts_pool,
                                             base + 2u * p, 2, sizeof(buf),
                                             buf, sizeof(uint64_t),
                                             VK_QUERY_RESULT_64_BIT);
        if (res != VK_SUCCESS) continue;
        const uint64_t dt = buf[1] > buf[0] ? buf[1] - buf[0] : 0;
        if (dt == 0) continue;
        /* histogram accumulate by (stage, name, spec, path_id) — stage compare by string content */
        ds4_vk_ts_hist *h = NULL;
        const char *rec_stage = g_ts_recs[p].stage ? g_ts_recs[p].stage : "unspecified";
        for (uint32_t k = 0; k < g_ts_n_hist; k++) {
            const char *hist_stage = g_ts_hist[k].stage ? g_ts_hist[k].stage : "unspecified";
            if (g_ts_hist[k].name == g_ts_recs[p].name &&
                !strcmp(hist_stage, rec_stage) &&
                g_ts_hist[k].spec == g_ts_recs[p].spec &&
                g_ts_hist[k].path_id == g_ts_recs[p].path_id &&
                (getenv_shape_key() == 0 ||
                 (g_ts_hist[k].gx == g_ts_recs[p].gx &&
                  g_ts_hist[k].gy == g_ts_recs[p].gy))) { h = &g_ts_hist[k]; break; }
        }
        if (!h && g_ts_n_hist < DS4_VK_TS_HIST_MAX) {
            h = &g_ts_hist[g_ts_n_hist++];
            h->name = g_ts_recs[p].name; h->stage = g_ts_recs[p].stage;
            h->spec = g_ts_recs[p].spec; h->path_id = g_ts_recs[p].path_id;
            h->gx = g_ts_recs[p].gx; h->gy = g_ts_recs[p].gy;
            h->count = 0; h->ns = 0;
        }
        if (h) { h->count++; h->ns += (uint64_t)((double)dt * g_ts_period_ns); }
    }
}

static int ts_hist_cmp(const void *a, const void *b) {
    const ds4_vk_ts_hist *x = a, *y = b;
    return (x->ns < y->ns) - (x->ns > y->ns);
}

static void ts_print(void) {
    if (g_ts_n_hist == 0) return;
    qsort(g_ts_hist, g_ts_n_hist, sizeof(*g_ts_hist), ts_hist_cmp);
    /* First: stage totals (aggregated over kernels) */
    {
        typedef struct { const char *stage; uint64_t ns; uint64_t count; } stage_agg;
        stage_agg agg[DS4_VK_TS_HIST_MAX];
        uint32_t n_agg = 0;
        for (uint32_t k = 0; k < g_ts_n_hist; k++) {
            const char *st = g_ts_hist[k].stage ? g_ts_hist[k].stage : "unspecified";
            uint32_t idx = UINT32_MAX;
            for (uint32_t a = 0; a < n_agg; a++) if (!strcmp(agg[a].stage, st)) { idx = a; break; }
            if (idx == UINT32_MAX && n_agg < DS4_VK_TS_HIST_MAX) { idx = n_agg++; agg[idx].stage = st; agg[idx].ns = 0; agg[idx].count = 0; }
            if (idx != UINT32_MAX) { agg[idx].ns += g_ts_hist[k].ns; agg[idx].count += g_ts_hist[k].count; }
        }
        /* sort stage agg by ns descending simple bubble (small N) */
        for (uint32_t i = 0; i < n_agg; i++) for (uint32_t j = i+1; j < n_agg; j++) if (agg[j].ns > agg[i].ns) { stage_agg tmp = agg[i]; agg[i]=agg[j]; agg[j]=tmp; }
        if (n_agg > 1) {
            fprintf(stderr, "ds4: vk ts by stage (timestampPeriod=%.1f ns, %u stages):\n", g_ts_period_ns, n_agg);
            for (uint32_t a = 0; a < n_agg; a++) {
                fprintf(stderr, "  %-24s %6llu disp  %8.2f ms  %5.1f%%\n", agg[a].stage,
                        (unsigned long long)agg[a].count, (double)agg[a].ns / 1e6,
                        g_ts_n_hist ? (double)agg[a].ns * 100.0 / (double)(agg[a].ns + 1) : 0);
                /* print percent vs total sum */
            }
            /* fix percent: compute total */
            uint64_t total_ns = 0; for (uint32_t a=0;a<n_agg;a++) total_ns+=agg[a].ns;
            if (total_ns) {
                fprintf(stderr, "ds4: vk ts stage totals (recalc %%):\n");
                for (uint32_t a=0;a<n_agg;a++) fprintf(stderr, "  %-24s %8.2f ms  %5.1f%% (%llu disp)\n", agg[a].stage, (double)agg[a].ns/1e6, (double)agg[a].ns*100.0/(double)total_ns, (unsigned long long)agg[a].count);
            }
        }
    }
    fprintf(stderr, "ds4: vk ts histogram (timestampPeriod=%.1f ns, %u kernels):\n",
            g_ts_period_ns, g_ts_n_hist);
    for (uint32_t k = 0; k < g_ts_n_hist; k++) {
        const ds4_vk_ts_hist *h = &g_ts_hist[k];
        const char *st = h->stage ? h->stage : "unspecified";
        fprintf(stderr, "  %-22s %-28s [path %u] %6llu x %8.2f us  %8.2f ms\n", st, h->name, h->path_id,
                (unsigned long long)h->count,
                (double)h->ns / (double)h->count / 1000.0,
                (double)h->ns / 1e6);
    }
    if (getenv_shape_key()) {
        fprintf(stderr, "ds4: vk ts by shape (name grid=(gx,gy)):\n");
        for (uint32_t k = 0; k < g_ts_n_hist; k++) {
            const ds4_vk_ts_hist *h = &g_ts_hist[k];
            fprintf(stderr, "  %-28s %5u x %-5u %8.2f us  %8.2f ms\n",
                    h->name, h->gx, h->gy,
                    (double)h->ns / (double)(h->count ? h->count : 1) / 1000.0,
                    (double)h->ns / 1e6);
        }
    }
    g_ts_n_hist = 0;
}

/* ---- dispatch helpers ---- */

/* DS4_VK_COUNT_DISPATCHES=1: per-command-buffer dispatch/barrier counters
 * (P11 instrumentation; also validates the P2/P4 fusion effect). */
static uint64_t g_stats_dispatches, g_stats_barriers;
/* Cumulative counters are separate from the per-command-buffer counters
 * above.  Qwen's TP stage profiler can span several command buffers because
 * each gate submits a producer/transport/consumer sequence; subtracting the
 * reset-at-begin values otherwise wraps unsigned deltas. */
static uint64_t g_stats_total_dispatches, g_stats_total_barriers;
static bool g_stats_enabled;
static bool g_next_dispatch_nobarrier;

uint64_t ds4_vk_stats_get_dispatches(void) { return g_stats_total_dispatches; }
uint64_t ds4_vk_stats_get_barriers(void) { return g_stats_total_barriers; }

void ds4_vk_stats_reset(void) {
    g_stats_enabled = getenv("DS4_VK_COUNT_DISPATCHES") != NULL;
    if (g_stats_enabled) { g_stats_dispatches = 0; g_stats_barriers = 0; }
    /* OT-0.3: TS histogram period boundary. The double-buffered pool makes
     * reads of the PREVIOUS period safe; the gen check skips pairs this
     * period has already overwritten. The pool itself is created lazily on
     * the first recorded dispatch. */
    g_ts_enabled = getenv("DS4_VK_TS") != NULL;
    if (g_ts_enabled) {
        g_ts_gen++;
        g_ts_next = 0;
        g_ts_last_cb = NULL;
        g_cb_ts_n = 0;
    }
}

void ds4_vk_stats_print(const char *tag) {
    if (g_stats_enabled && tag)
        fprintf(stderr, "ds4: vk stats %s: %llu dispatches, %llu barriers\n",
                tag, (unsigned long long)g_stats_dispatches,
                (unsigned long long)g_stats_barriers);
    if (g_ts_enabled && tag) {
        ts_print();
        ds4_vk_submit_gap_print();
    }
}

/* P0 submit-gap telemetry: wall-clock gap between consecutive submits.
 * Accumulated globally (NOT reset per command buffer); each print reports
 * the window since the previous print. */
static double g_last_submit_gap_ms = -1.0;
static double g_gap_total_ms;
static double g_gap_max_ms;
static uint64_t g_gap_n;
static double g_gap_prev_total_ms;
static uint64_t g_gap_prev_n;

void ds4_vk_submit_gap_reset(void) {
    g_last_submit_gap_ms = -1.0;
}

void ds4_vk_submit_gap_record(double now_ms) {
    if (g_last_submit_gap_ms >= 0.0) {
        const double gap = now_ms - g_last_submit_gap_ms;
        g_gap_total_ms += gap;
        if (gap > g_gap_max_ms) g_gap_max_ms = gap;
        g_gap_n++;
    }
    g_last_submit_gap_ms = now_ms;
}

void ds4_vk_submit_gap_print(void) {
    const uint64_t n = g_gap_n - g_gap_prev_n;
    if (n == 0) return;
    const double total = g_gap_total_ms - g_gap_prev_total_ms;
    const double max = g_gap_max_ms;  /* cumulative max, honest */
    fprintf(stderr,
            "ds4: vk submit gaps: %llu gaps in window, avg %.3f ms, "
            "cum-max %.3f ms (host time between vkQueueSubmit calls)\n",
            (unsigned long long)n, total / (double)n, max);
    g_gap_prev_total_ms = g_gap_total_ms;
    g_gap_prev_n = g_gap_n;
}

void ds4_vk_request_next_dispatch_nobarrier(void) {
    g_next_dispatch_nobarrier = true;
}

/* B6 allowlist (AUDIT-2026-08-26): vk_rms_norm plain has w==0 legitimately
 * when has_w==0 (shader gates on has_w). Same for future optional-pointer
 * kernels; keep the detector for real dst==0 / has_w==1 && w==0 faults. */
static int vk_push_zero_is_benign(const char *name, const void *push,
                                   uint32_t push_bytes, uint32_t zero_idx) {
    if (!name || !push) return 0;
    /* vk_add3 has four addresses (0..31), followed by n and padding.  The
     * padding qwords are required to keep the GLSL std430 block size stable;
     * treating them as BDA pointers produced a false alarm at offset 40. */
    if (zero_idx >= 4 && push_bytes == 48 &&
        strstr(name, "vk_add3") != NULL) return 1;
    /* vk_rope_tail stores scalar position/stride/scale fields after its
     * pointer/packed headers; qword 5 is a legal zero scale/pad value, not a
     * device address. */
    if (zero_idx >= 4 && strstr(name, "vk_rope_tail") != NULL) return 1;
    if (zero_idx >= 4 && strstr(name, "vk_qwen_sigmoid_scale_rows") != NULL)
        return 1;
    if (zero_idx >= 4 && strstr(name, "vk_kv_stage_f16") != NULL) return 1;
    /* vk_qwen_f32_to_f16: after src/dst the block is scalar row metadata
     * (n, packed_type, n_rows, n_rows_pad, gather, raw_cap, raw_start);
     * the last two qwords are legally zero on the non-gather path. */
    if (zero_idx >= 4 && strstr(name, "vk_qwen_f32_to_f16") != NULL)
        return 1;
    if (strstr(name, "vk_rms_norm") != NULL && zero_idx >= 3) return 1;
    /* vk_gdn_recurrence_rms: qword 7 is the head_base/head_stride scalar
     * pair (zero on the replicated path), not a device address. */
    if (zero_idx == 7 && push_bytes == 64 &&
        strstr(name, "vk_gdn_recurrence_rms") != NULL) return 1;
    if (zero_idx == 1 && push_bytes >= 44 &&
        strstr(name, "vk_rms_norm") != NULL) {
        const uint32_t *u32 = (const uint32_t *)push;
        uint32_t has_w = u32[9];
        if (has_w == 0) return 1;
    }
    return 0;
}

static void emit_host_write_barrier(VkCommandBuffer cb) {
    if (!cb) return;
    VkMemoryBarrier2 mb = {0};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    mb.srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo dep = {0};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cb, &dep);
}

void ds4_vk_barrier_shader_cb(VkCommandBuffer cb) {
    if (!cb) return;
    VkMemoryBarrier2 mb = {0};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo dep = {0};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cb, &dep);
}

void ds4_vk_barrier_shader(void) {
    ds4_vk_barrier_shader_cb(ds4_vk_target_cb());
}

int ds4_vk_dispatch(VkPipeline pipeline,
                    const void *push, uint32_t push_bytes,
                    uint32_t gx, uint32_t gy, uint32_t gz) {
    if (!pipeline) return 0;
    if (push_bytes > DS4_VK_MAX_PUSH) {
        fprintf(stderr, "ds4: push constant block too large (%u bytes)\n", push_bytes);
        return 0;
    }
    /* Decode-graph island capture: record into the capture cb; the frame
     * cb is inactive while a capture is in flight (submitted at the island
     * boundary by ds4_gpu_decode_graph_begin). */
    VkCommandBuffer cb = ds4_vk_target_cb();
    if (!cb) {
        if (g_vk.capture_cb) return 0;   /* capture target must stay valid */
        if (!ds4_vk_begin_cb()) return 0;
        cb = g_vk.cb;
    }
    const bool skip_shader_barrier = g_next_dispatch_nobarrier;
    g_next_dispatch_nobarrier = false;
    g_stats_dispatches++;
    g_stats_total_dispatches++;
    /* B6 (AUDIT-2026-08-15-fase6): log ONCE when a push-constant block
     * contains a zero 64-bit word in its pointer region — the run-16
     * GPUVM fault class is a kernel writing through device address 0
     * (ds4_vk_addr_of returned 0 for an unregistered pointer). The TP
     * write points validate explicitly; this is the general net for the
     * rest of the backend. Push structs are pointer-first, so zero qwords
     * in the first 64 B are almost never legitimate.
     * AUDIT-2026-08-26: vk_rms_norm plain has w==0 when has_w==0 — benign, skip. */
    if (push_bytes > 0) {
        static int s_zero_push_logged;
        if (!s_zero_push_logged) {
            const uint64_t *qw = (const uint64_t *)push;
            const uint32_t nqw = push_bytes / 8u;
            uint32_t lim = nqw < 8u ? nqw : 8u;
            for (uint32_t i = 0; i < lim; i++) {
                if (qw[i] == 0) {
                    const char *pname = "unknown";
                    for (uint32_t pi = 0; pi < g_n_pipes; pi++) {
                        if (g_pipes[pi].pipeline == pipeline) { pname = g_pipes[pi].name ? g_pipes[pi].name : "unnamed"; break; }
                    }
                    if (vk_push_zero_is_benign(pname, push, push_bytes, i)) continue;
                    s_zero_push_logged = 1;
                    fprintf(stderr,
                            "ds4: push-constant block for pipeline %p (%s) "
                            "contains a zero 64-bit word at offset %u "
                            "(device-address 0 write risk, run-16 fault "
                            "class) qwords:",
                            (void *)pipeline, pname, i * 8u);
                    for (uint32_t k = 0; k < nqw && k < 8u; k++) fprintf(stderr, " %016llx", (unsigned long long)qw[k]);
                    fprintf(stderr, "\n");
                    break;
                }
            }
        }
    }
    /* Diagnostic dispatch trace (DS4_VK_DISPATCH_TRACE=1): kernel name,
     * grid and the first push-constant qwords (device addresses).  The
     * last line before a GPU hang identifies the dispatch stream that was
     * running and exposes a zero address.  No behavior change. */
    static int s_dispatch_trace = -1;
    if (s_dispatch_trace < 0)
        s_dispatch_trace = getenv("DS4_VK_DISPATCH_TRACE") != NULL;
    if (s_dispatch_trace) {
        const char *pname = "unknown";
        for (uint32_t pi = 0; pi < g_n_pipes; pi++) {
            if (g_pipes[pi].pipeline == pipeline) {
                pname = g_pipes[pi].name ? g_pipes[pi].name : "unnamed";
                break;
            }
        }
        fprintf(stderr, "ds4: dispatch %s grid=(%u,%u,%u) push_bytes=%u qw:",
                pname, gx, gy, gz, push_bytes);
        const uint64_t *qw = (const uint64_t *)push;
        for (uint32_t k = 0; k < push_bytes / 8u && k < 16u; k++)
            fprintf(stderr, " %016llx", (unsigned long long)qw[k]);
        fprintf(stderr, "\n");
    }
    /* Coarse full barrier before every dispatch (plan.md 1.5): correct
     * v1 serialization for UMA (cheap on the 780M); fine-grained barriers
     * are a Phase-5 tuning item. Also emits HOST_WRITE -> SHADER_READ when
     * host writes happened since the last barrier (coherent import). */
    if (ds4_vk_host_dirty()) {
        emit_host_write_barrier(cb);
        ds4_vk_host_dirty_clear();
        g_stats_barriers++;
        g_stats_total_barriers++;
    } else if (!skip_shader_barrier) {
        ds4_vk_barrier_shader_cb(cb);
        g_stats_barriers++;
        g_stats_total_barriers++;
    }
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    if (push_bytes)
        vkCmdPushConstants(cb, ds4_vk_pipeline_layout(),
                           VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
    ts_record(cb, pipeline, gx, gy);
    vkCmdDispatch(cb, gx, gy, gz);
    ts_record_end(cb);
    if (!g_vk.capture_cb) g_vk.cb_has_work = true;
    return 1;
}

/* Dispatch WITHOUT the full shader->shader barrier (P2 policy): for
 * consecutive dispatches that share NO data dependency -- disjoint write
 * regions and read-only shared inputs (e.g. the out0/out1 pair matvecs,
 * per-row decode kernels over disjoint slices). The host-write barrier is
 * still emitted when the host dirtied imported memory since the last
 * barrier (coherent import correctness). Callers must guarantee the
 * disjointness; when in doubt, use ds4_vk_dispatch. */
int ds4_vk_dispatch_nobarrier(VkPipeline pipeline,
                              const void *push, uint32_t push_bytes,
                              uint32_t gx, uint32_t gy, uint32_t gz) {
    if (!pipeline) return 0;
    if (push_bytes > DS4_VK_MAX_PUSH) {
        fprintf(stderr, "ds4: push constant block too large (%u bytes)\n", push_bytes);
        return 0;
    }
    VkCommandBuffer cb = ds4_vk_target_cb();
    if (!cb) {
        if (g_vk.capture_cb) return 0;   /* capture target must stay valid */
        if (!ds4_vk_begin_cb()) return 0;
        cb = g_vk.cb;
    }
    g_stats_dispatches++;
    g_stats_total_dispatches++;
    if (ds4_vk_host_dirty()) {
        emit_host_write_barrier(cb);
        ds4_vk_host_dirty_clear();
        g_stats_barriers++;
        g_stats_total_barriers++;
    }
    /* B6: same zero-64-bit-word net as ds4_vk_dispatch (one log per
     * process). AUDIT-2026-08-26: same benign allowlist. */
    if (push_bytes > 0) {
        static int s_zero_push_logged_nb;
        if (!s_zero_push_logged_nb) {
            const uint64_t *qw = (const uint64_t *)push;
            const uint32_t nqw = push_bytes / 8u;
            uint32_t lim = nqw < 8u ? nqw : 8u;
            for (uint32_t i = 0; i < lim; i++) {
                if (qw[i] == 0) {
                    const char *pname2 = "unknown";
                    for (uint32_t pi = 0; pi < g_n_pipes; pi++) {
                        if (g_pipes[pi].pipeline == pipeline) { pname2 = g_pipes[pi].name ? g_pipes[pi].name : "unnamed"; break; }
                    }
                    if (vk_push_zero_is_benign(pname2, push, push_bytes, i)) continue;
                    s_zero_push_logged_nb = 1;
                    fprintf(stderr,
                            "ds4: push-constant block (nobarrier) for "
                            "pipeline %p (%s) contains a zero 64-bit word at "
                            "offset %u (device-address 0 write risk) qwords:",
                            (void *)pipeline, pname2, i * 8u);
                    for (uint32_t k = 0; k < nqw && k < 8u; k++) fprintf(stderr, " %016llx", (unsigned long long)qw[k]);
                    fprintf(stderr, "\n");
                    break;
                }
            }
        }
    }
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    if (push_bytes)
        vkCmdPushConstants(cb, ds4_vk_pipeline_layout(),
                           VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
    ts_record(cb, pipeline, gx, gy);
    vkCmdDispatch(cb, gx, gy, gz);
    ts_record_end(cb);
    if (!g_vk.capture_cb) g_vk.cb_has_work = true;
    return 1;
}
