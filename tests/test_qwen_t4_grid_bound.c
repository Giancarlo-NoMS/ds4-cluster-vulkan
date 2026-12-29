#include <stdint.h>
#include <stdio.h>

#include "vulkan/qwen_t4_geometry.h"

static uint64_t g_cases;

static int check_distribution(const uint32_t *counts, uint32_t n_experts,
                              uint32_t n_pairs) {
    uint64_t tile_count = 0;
    uint32_t nonempty = 0;
    for (uint32_t e = 0; e < n_experts; e++) {
        const uint32_t c = counts[e];
        if (c != 0u) {
            nonempty++;
            tile_count += ((uint64_t)c + 3u) / 4u;
        }
    }
    if (tile_count > ds4_qwen_t4_grid_y_bound(n_pairs, n_experts)) {
        fprintf(stderr, "unsafe T4 bound: P=%u E=%u nonempty=%u tiles=%llu bound=%u\n",
                n_pairs, n_experts, nonempty,
                (unsigned long long)tile_count,
                ds4_qwen_t4_grid_y_bound(n_pairs, n_experts));
        return 0;
    }
    if (tile_count > n_pairs) return 0;
    g_cases++;
    return 1;
}

static int enumerate_compositions(uint32_t *counts, uint32_t n_experts,
                                  uint32_t expert, uint32_t remaining,
                                  uint32_t n_pairs) {
    if (expert + 1u == n_experts) {
        counts[expert] = remaining;
        return check_distribution(counts, n_experts, n_pairs);
    }
    for (uint32_t c = 0; c <= remaining; c++) {
        counts[expert] = c;
        if (!enumerate_compositions(counts, n_experts, expert + 1u,
                                    remaining - c, n_pairs))
            return 0;
    }
    return 1;
}

int main(void) {
    uint32_t counts[8] = {0};
    for (uint32_t experts = 1; experts <= 6; experts++) {
        for (uint32_t pairs = 0; pairs <= 20; pairs++) {
            if (ds4_qwen_t4_grid_y_bound(pairs, experts) > pairs) {
                fprintf(stderr, "bound exceeds P: P=%u E=%u\n", pairs,
                        experts);
                return 1;
            }
            if (pairs == 0u) {
                if (ds4_qwen_t4_grid_y_bound(0u, experts) != 0u) return 1;
                continue;
            }
            if (!enumerate_compositions(counts, experts, 0u, pairs, pairs))
                return 1;
        }
    }
    if (ds4_qwen_t4_grid_y_bound(1u, 0u) != 0u) return 1;

    /* Boundary and scale checks use the same exact tile-count inequality. */
    static const uint32_t pairs_cases[] = {
        1u, 3u, 4u, 5u, 63u, 64u, 65u, 1023u, 65535u, UINT32_MAX
    };
    static const uint32_t expert_cases[] = { 1u, 2u, 64u, 256u, 512u,
                                              UINT32_MAX };
    for (size_t pi = 0; pi < sizeof(pairs_cases) / sizeof(pairs_cases[0]);
         pi++) {
        for (size_t ei = 0; ei < sizeof(expert_cases) / sizeof(expert_cases[0]);
             ei++) {
            const uint32_t p = pairs_cases[pi], e = expert_cases[ei];
            const uint32_t b = ds4_qwen_t4_grid_y_bound(p, e);
            const uint64_t min_tiles = ((uint64_t)p + 3u) / 4u;
            if (b < min_tiles || b > p) {
                fprintf(stderr, "invalid scale bound: P=%u E=%u bound=%u\n",
                        p, e, b);
                return 1;
            }
        }
    }
    printf("qwen T4 grid bound: PASS (%llu exhaustive distributions)\n",
           (unsigned long long)g_cases);
    return 0;
}
