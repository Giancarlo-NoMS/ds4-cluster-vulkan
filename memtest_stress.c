// memtest_stress.c — teste de RAM do host por escrita+verificacao de padroes
// pseudoaleatorios, multi-thread. Sem root, sem ECC. Uso:
//   memtest_stress <GiB> <threads> [keep]
// Saida por linha de erro:
//   MEMTEST ERRO thread=T iter=N off=<bytes> (<GiB>) esperado=.. lido=.. xor=.. bit=B
// Exit code 0 = sem erros; 2 = erros encontrados.
// "keep" continua apos o primeiro erro (para contar todos); sem ele, para no
// primeiro (veredito rapido).
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <pthread.h>
#include <time.h>
#include <unistd.h>

static uint64_t g_seed;
static uint64_t *g_base;
static volatile int g_stop;
static volatile int g_errors;
static uint64_t g_iters;
static int g_keep;

static inline uint64_t xs(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return *s = x;
}

typedef struct { uint64_t *base; size_t words; int id; } arg_t;

static void report_error(int id, uint64_t li, size_t off,
                         uint64_t expected, uint64_t read) {
    const uint64_t x = expected ^ read;
    int bit = -1;
    if (x) bit = __builtin_ctzll(x);
    fprintf(stderr,
            "MEMTEST ERRO thread=%d iter=%llu off=%zu (%.3f GiB) "
            "esperado=%016llx lido=%016llx xor=%016llx bit=%d\n",
            id, (unsigned long long)li, off,
            (double)off / 1073741824.0,
            (unsigned long long)expected, (unsigned long long)read,
            (unsigned long long)x, bit);
    fflush(stderr);
}

static void *worker(void *vp) {
    arg_t *a = (arg_t *)vp;
    uint64_t *p = a->base;
    size_t n = a->words;
    uint64_t li = 0;
    for (;;) {
        if (__atomic_load_n(&g_stop, __ATOMIC_RELAXED)) break;
        uint64_t s = g_seed + (uint64_t)a->id * 0x9e3779b97f4a7c15ULL;
        for (size_t i = 0; i < n; i++) p[i] = xs(&s);
        s = g_seed + (uint64_t)a->id * 0x9e3779b97f4a7c15ULL;
        for (size_t i = 0; i < n; i++) {
            uint64_t e = xs(&s);
            uint64_t v = p[i];
            if (v != e) {
                report_error(a->id, li, (size_t)(p + i - g_base), e, v);
                __atomic_add_fetch(&g_errors, 1, __ATOMIC_RELAXED);
                if (!g_keep) {
                    __atomic_store_n(&g_stop, 1, __ATOMIC_RELAXED);
                    return NULL;
                }
            }
        }
        li++;
        __atomic_add_fetch(&g_iters, 1, __ATOMIC_RELAXED);
        if (a->id == 0 && (li % 10u) == 0u &&
            !__atomic_load_n(&g_stop, __ATOMIC_RELAXED)) {
            fprintf(stderr, "memtest: iter=%llu ok\n", (unsigned long long)li);
            fflush(stderr);
        }
    }
    return NULL;
}

int main(int argc, char **argv) {
    size_t gib = argc > 1 ? strtoull(argv[1], NULL, 10) : 12;
    int nthreads = argc > 2 ? atoi(argv[2]) : 6;
    g_keep = argc > 3 && strcmp(argv[3], "keep") == 0;
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 64) nthreads = 64;
    if (gib < 1) gib = 1;
    size_t bytes = gib << 30;
    size_t words = bytes / sizeof(uint64_t);
    uint64_t *mem = NULL;
    if (posix_memalign((void **)&mem, 1u << 21, bytes) != 0 || !mem) {
        perror("posix_memalign");
        fprintf(stderr, "memtest: falha ao alocar %zu GiB\n", gib);
        return 1;
    }
    g_base = mem;
    g_seed = 0x243f6a8885a308d3ULL ^ (uint64_t)time(NULL) ^ (uint64_t)getpid();
    uint64_t s = g_seed;
    for (size_t i = 0; i < words; i++) mem[i] = xs(&s);
    fprintf(stderr, "memtest: %zu GiB em %p, %d threads, seed=%016llx, "
                    "modo=%s\n", gib, (void *)mem, nthreads,
            (unsigned long long)g_seed, g_keep ? "keep" : "stop-first");
    fflush(stderr);

    pthread_t th[64];
    arg_t args[64];
    size_t chunk = words / (size_t)nthreads;
    for (int t = 0; t < nthreads; t++) {
        args[t].base = mem + (size_t)t * chunk;
        args[t].words = (t == nthreads - 1) ? (words - (size_t)t * chunk) : chunk;
        args[t].id = t;
        if (pthread_create(&th[t], NULL, worker, &args[t]) != 0) {
            perror("pthread_create");
            return 1;
        }
    }
    for (int t = 0; t < nthreads; t++) pthread_join(th[t], NULL);
    const int errors = __atomic_load_n(&g_errors, __ATOMIC_RELAXED);
    fprintf(stderr, "memtest: fim, %llu iteracoes, %d erro(s), %s\n",
            (unsigned long long)g_iters, errors,
            errors ? "MEMORIA INSTAVEL" : "sem erros");
    free(mem);
    return errors ? 2 : 0;
}
