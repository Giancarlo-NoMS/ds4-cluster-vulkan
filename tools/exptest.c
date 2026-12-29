/* expf cross-node bit test: hash the bit patterns of expf over a
 * deterministic set of float inputs. Two nodes must print the same hash
 * when their libm expf is bit-identical. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    uint64_t h = UINT64_C(1469598103934665603);
    uint32_t state = 123456789u;
    for (int i = 0; i < 2000000; i++) {
        state = state * 1664525u + 1013904223u;
        float x = ((float)(int32_t)(state >> 1) / 2147483648.0f) * 20.0f;
        float y = expf(x - 3.14159f);
        uint32_t bits;
        memcpy(&bits, &y, sizeof(bits));
        for (int b = 0; b < 4; b++) {
            h ^= (uint8_t)(bits >> (8 * b));
            h *= UINT64_C(1099511628211);
        }
    }
    printf("expf bits fnv=%016llx\n", (unsigned long long)h);
    /* Also hash expf of the exact form used by qwen_moe_route_cpu with
     * plausible router logits. */
    uint64_t h2 = UINT64_C(1469598103934665603);
    state = 987654321u;
    float logits[512];
    for (int i = 0; i < 512; i++) {
        state = state * 1664525u + 1013904223u;
        logits[i] = ((float)(int32_t)(state >> 1) / 2147483648.0f) * 8.0f;
    }
    float max = logits[0];
    for (int i = 1; i < 512; i++) if (logits[i] > max) max = logits[i];
    for (int i = 0; i < 512; i++) {
        float w = expf(logits[i] - max);
        uint32_t bits;
        memcpy(&bits, &w, sizeof(bits));
        for (int b = 0; b < 4; b++) {
            h2 ^= (uint8_t)(bits >> (8 * b));
            h2 *= UINT64_C(1099511628211);
        }
    }
    printf("route-weight fnv=%016llx\n", (unsigned long long)h2);
    return 0;
}
