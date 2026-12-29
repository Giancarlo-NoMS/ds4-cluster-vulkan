/* pageres — page-cache residency + eviction over a file byte range.
 *
 *   pageres resident FILE OFFSET LENGTH   -> print resident/dirty bytes via mincore()
 *   pageres evict    FILE OFFSET LENGTH   -> posix_fadvise(POSIX_FADV_DONTNEED) then report
 *
 * The mapping is PROT_READ|MAP_SHARED and never dereferenced, so mincore()
 * reports the page-cache state without loading the pages itself.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static long page_size;

static int resident(const char *path, uint64_t off, uint64_t len) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open"); return 2; }
    struct stat st;
    if (fstat(fd, &st) != 0) { perror("fstat"); close(fd); return 2; }
    if (off > (uint64_t)st.st_size) { fprintf(stderr, "offset beyond EOF\n"); close(fd); return 2; }
    if (len == 0 || off + len > (uint64_t)st.st_size) len = (uint64_t)st.st_size - off;

    uint64_t aligned_off = off & ~((uint64_t)page_size - 1);
    uint64_t pad = off - aligned_off;
    uint64_t map_len = ((pad + len + (uint64_t)page_size - 1) / (uint64_t)page_size) * (uint64_t)page_size;
    void *p = mmap(NULL, map_len, PROT_READ, MAP_SHARED | MAP_NORESERVE, fd, (off_t)aligned_off);
    if (p == MAP_FAILED) { perror("mmap"); close(fd); return 2; }

    size_t npages = map_len / (size_t)page_size;
    unsigned char *vec = calloc(npages, 1);
    if (mincore(p, map_len, vec) != 0) { perror("mincore"); free(vec); munmap(p, map_len); close(fd); return 2; }

    uint64_t resident_pages = 0, dirty_pages = 0;
    for (size_t i = 0; i < npages; i++) {
        if (vec[i] & 1) resident_pages++;
        if (vec[i] & 2) dirty_pages++;
    }
    printf("file=%s offset=%llu length=%llu pages=%zu page_size=%ld resident_bytes=%llu dirty_bytes=%llu resident_pages=%llu\n",
           path, (unsigned long long)off, (unsigned long long)len, npages, page_size,
           (unsigned long long)resident_pages * (uint64_t)page_size,
           (unsigned long long)dirty_pages * (uint64_t)page_size,
           (unsigned long long)resident_pages);
    free(vec);
    munmap(p, map_len);
    close(fd);
    return 0;
}

static int evict(const char *path, uint64_t off, uint64_t len) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open"); return 2; }
    uint64_t done = 0;
    while (done < len) {
        uint64_t want = len - done;
        if (want > (1ull << 30)) want = 1ull << 30;
        int rc = posix_fadvise(fd, (off_t)(off + done), (off_t)want, POSIX_FADV_DONTNEED);
        if (rc != 0) { errno = rc; perror("posix_fadvise"); close(fd); return 2; }
        done += want;
    }
    close(fd);
    return resident(path, off, len);
}

int main(int argc, char **argv) {
    page_size = sysconf(_SC_PAGESIZE);
    if (argc != 5) {
        fprintf(stderr, "usage: %s resident|evict FILE OFFSET LENGTH\n", argv[0]);
        return 2;
    }
    uint64_t off = strtoull(argv[3], NULL, 0);
    uint64_t len = strtoull(argv[4], NULL, 0);
    if (!strcmp(argv[1], "resident")) return resident(argv[2], off, len);
    if (!strcmp(argv[1], "evict"))    return evict(argv[2], off, len);
    fprintf(stderr, "unknown mode %s\n", argv[1]);
    return 2;
}
