#ifndef DS4_QWEN_T4_GEOMETRY_H
#define DS4_QWEN_T4_GEOMETRY_H

#include <stdint.h>

/* Safe grid.y bound for Qwen T4 pair/down dispatches. P is the number of
 * token-slot pairs, E the number of locally owned experts. For expert e,
 * the descriptor builder emits ceil(c_e/4) tiles. Summing
 * ceil(c_e/4) <= (c_e+3)/4 over at most min(E,P) non-empty experts gives
 * this integer upper bound. */
static inline uint32_t ds4_qwen_t4_grid_y_bound(uint32_t n_pairs,
                                                uint32_t n_owned) {
    if (n_pairs == 0u || n_owned == 0u) return 0u;
    const uint64_t nonempty = n_pairs < n_owned ? n_pairs : n_owned;
    const uint64_t bound = ((uint64_t)n_pairs + 3u * nonempty) / 4u;
    return bound > UINT32_MAX ? UINT32_MAX : (uint32_t)bound;
}

#endif
