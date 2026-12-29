/* tests/test_vk_clock.c — clockARB() calibration microbench (pair run 18
 * investigation: the TP spin bound fired ~1 s into a 132e9-cycle bound,
 * so clockARB() on this RADV does not tick at the expected rate).
 * Usage: tests/test_vk_clock [seconds]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>
#include "ds4_gpu.h"
#include "../vulkan/vk_setup.h"
#include "../vulkan/vk_mem.h"
#include "../vulkan/vk_pipeline.h"
#include "vulkan/shaders/spv/vk_clock.spv.h"

static double wall_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

int main(int argc, char **argv) {
    double seconds = argc > 1 ? atof(argv[1]) : 1.0;
    if (!ds4_gpu_init()) { /* vk_setup init via the backend */
    }
    if (!ds4_vk_mem_init()) {
        fprintf(stderr, "clock: mem init failed\n");
        return 1;
    }
    VkPipeline pipe = ds4_vk_pipeline_get(vk_clock_spv, vk_clock_spv_len, NULL);
    if (!pipe) {
        fprintf(stderr, "clock: pipeline failed\n");
        return 1;
    }
    /* out: [0]=clock delta, [1]=loop counter, [2]=start, [3]=end */
    void *mem = NULL;
    if (!ds4_vk_span_alloc(&mem, 4096, false)) {
        fprintf(stderr, "clock: span alloc failed\n");
        return 1;
    }
    typedef struct {
        uint64_t out;   /* device address of the 32-byte result block */
        uint64_t iters; /* loop bound */
    } args_t;
    const VkDeviceAddress out_addr = ds4_vk_addr_of(mem);
    args_t args = { .out = out_addr, .iters = 2000000000ull };

    /* Warm up (shader compile) */
    for (int i = 0; i < 3; i++) {
        if (!ds4_vk_dispatch(pipe, &args, sizeof(args), 1, 1, 1)) {
            fprintf(stderr, "clock: dispatch failed\n");
            return 1;
        }
        ds4_gpu_synchronize();
    }

    /* Measurement: run the shader loop for ~`seconds` of wall time.
     * The shader spins reading clockARB() into an accumulator; the host
     * reads the start/end clock values and the loop count. */
    uint64_t *r = (uint64_t *)mem;
    r[0] = r[1] = r[2] = r[3] = 0;
    const double t0 = wall_s();
    if (!ds4_vk_dispatch(pipe, &args, sizeof(args), 1, 1, 1)) return 1;
    ds4_gpu_synchronize();
    const double dt = wall_s() - t0;
    const uint64_t start = r[2], end = r[3], loops = r[1];
    const uint64_t delta = end - start;
    fprintf(stderr,
            "clock: wall=%.3f s loops=%llu clock_delta=%llu "
            "clock_rate=%.3f GHz (per-loop delta=%llu)\n",
            dt, (unsigned long long)loops, (unsigned long long)delta,
            dt > 0 ? (double)delta / dt / 1e9 : 0.0,
            loops ? (unsigned long long)(delta / loops) : 0);
    return 0;
}
