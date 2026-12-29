# HANDOFF — Qwen3.8-Flash-Next PLE streaming host-overhead campaign (persistent pool, fadvise) — 2026-09-18

Status: **complete**.  All new behavior is behind default-OFF experimental
flags; the current streaming reader is untouched and remains the default.

Artifacts: `docs/audits/artifacts/qwen-ple-pool-20260918/`.
Reference baselines (corrected, light monitor): MTP-OFF ds4-bench ctx512
streaming 15.357 / resident 15.460 t/s; production CLI MTP-OFF streaming
14.590 / resident 14.755 t/s; MTP-ON streaming 16.60 / resident 17.38 t/s
(cycle 113.3 / 108.3 ms), E[c]=1.8824.  **Never use smaps_rollup while
generating** (`tools/monitor_proc.sh` now keeps it opt-in via
`DS4_MON_SMAPS=1`).

---

## 0. Bottom line

| question | answer |
|---|---|
| Is `pthread_create`/`join` a significant cost? | **No.**  0.14 ms create + 0.27 ms join per decode call, out of a 65 ms token (≈0.6%); mostly overlapped with worker execution. |
| Persistent pool gain MTP-OFF | **+0.24%** ds4-bench ctx512 (15.357 → 15.393 t/s); **−0.09%** production CLI (14.590 → 14.577 t/s, neutral/negative) |
| Persistent pool gain MTP-ON | **+0.38%** vs the cold-state streaming baseline (16.60 → 16.66 t/s), mean cycle 113.32 → 112.94 ms; within noise |
| Resident gap closed | **~35%** (ds4-bench MTP-OFF), **~8%** (MTP-ON), **~0%** (CLI MTP-OFF) |
| Best worker count | **4** (pool); 8 workers lose to wake contention, 1–2 are slower on decode |
| Best scheduling | **dynamic atomic fetch-add** (626 µs vs 635 µs static per decode call) |
| FADVISE | **slightly helpful / neutral** (ON ≈ +0.3% t/s; decode reader 613 µs ON vs 880 µs OFF, prefill 57.1 ms ON vs 54.2 ms OFF) — keep ON |
| Grouped fadvise | **neutral** (no adjacent rows; 15.30–15.35 t/s) — keep OFF |
| Recommendation | **do not promote the pool**; keep it experimental.  The streaming bottleneck is storage latency/cache, not host thread management. |

**Explicit conclusions**

```
PERSISTENT POOL GAIN MTP-OFF = +0.24% (ds4-bench ctx512) / -0.09% (CLI ctx4096)
PERSISTENT POOL GAIN MTP-ON  = +0.38% (within noise; cycle -0.38 ms)
RESIDENT GAP CLOSED          = ~35% (ds4-bench MTP-OFF) / ~8% (MTP-ON) / ~0% (CLI)
BEST WORKER COUNT            = 4
FADVISE                      = helpful (small, ~+0.3% t/s; decode-cold benefit, prefill-neutral)
RECOMMENDATION               = keep current streaming default; keep persistent pool opt-in/experimental
```

---

## 1. Current reader (unchanged default)

`qwen_ple_read_rows_direct()` (ds4.c, inside the Vulkan build):

* validates the table/rows/row_bytes (90 B IQ4_NL rows, 160 values);
* issues a `posix_fadvise(WILLNEED)` prologue, one call per selected row
  (`qwen_model_fadvise_at` per row; sidecar variant uses the sidecar fd);
* creates `n_threads = min(DS4_QWEN_PLE_READER_THREADS (default 8),
  n_rows)` pthreads **per call**, each worker strides
  `start, start+stride, ...`, does one `pread` (or reads the resident
  buffer), then `qwen_ple_dequant_iq4_nl_row()` into the F32 staging;
* `pthread_join`s all workers, aggregates counters (zero preads in resident
  mode).

Call sites: one call per generated token in decode (16 rows), one per
verify window in the MTP band (32 rows), one per 2048-row batch in prefill.

## 2. Experimental flags (all default 0 / current behavior)

```
DS4_QWEN_PLE_PERSISTENT_POOL=1   persistent worker pool (default 0 = per-call threads)
DS4_QWEN_PLE_POOL_STATIC=1       static stride partition (default 0 = atomic fetch-add)
DS4_QWEN_PLE_FADVISE=0           disable the WILLNEED prologue (default 1 = current)
DS4_QWEN_PLE_FADVISE_GROUP=1     sort+coalesce adjacent rows for the prologue (diagnostic)
DS4_QWEN_PLE_READ_PROFILE=1|2    reader microprofile (1 = aggregate, 2 = per-call)
DS4_QWEN_PLE_READER_THREADS=N    worker count (already existed; now also sizes the pool)
```

Implementation notes:

* Pool is created lazily on the first streaming call per engine
  (`qwen_ple_pool_start(n)`), destroyed by `qwen_ple_pool_shutdown()` from
  `ds4_engine_close()` (set shutdown, broadcast, join, destroy mutexes/conds).
* Dispatch: fill a stack `qwen_ple_job`, publish under a mutex, bump a
  generation counter, `pthread_cond_broadcast(&work_cv)`; workers wake,
  take rows with `__atomic_fetch_add(&job->next_row, 1, RELAXED)` (dynamic)
  or by worker id (static); each worker increments `done_count` under the
  mutex and the last signals `done_cv`; the caller waits for all workers.
* No malloc, no thread create/join, no per-row locks in the hot path.
  One `run_m` mutex serializes callers; one `m` mutex guards the job
  publish/completion.
* Resident mode intentionally stays on the historical path (reference).

## 3. PLE reader microprofile (medians; `DS4_QWEN_PLE_READ_PROFILE=2`)

`setup` = validation + worker/job struct prep; `create` = pthread_create
sum; `wait` = join/condvar completion; `pread`/`dequant` = worker-side sums;
`total` = wall time of the whole reader call.  Note `total` is not the sum
of the parts: create/pread overlap with the workers.

### 3.1 MTP-OFF decode call (16 rows, µs)

| component | old streaming | pool t4 | pool dynamic t8 | pool static t8 | old fadvise OFF | pool4 fadvise OFF |
|---|---:|---:|---:|---:|---:|---:|
| setup | 0.19 | 0.02 | 0.02 | 0.02 | 0.17 | 0.02 |
| fadvise | 131.9 | 138.1 | 132.3 | 136.0 | 0 | 0 |
| pthread_create | 143.8 | 0 | 0 | 0 | 145.8 | 0 |
| dispatch | 0 | 3.8 | 6.6 | 6.7 | 0 | 6.8 |
| join/wait | 269.6 | 226.5 | 445.7 | 437.0 | 734.3 | 723.8 |
| pread (sum) | 867.5 | 648.8 | 2438.2 | 2608.8 | 4757.7 | 4494.6 |
| dequant | 4.25 | 3.83 | 4.15 | 5.06 | 4.74 | 4.92 |
| **total** | **612.7** | **426.6** | **626.1** | **634.8** | **880.4** | **732.4** |

### 3.2 MTP-OFF prefill call (2048 rows, ms)

| component | old | pool dynamic | pool static | old fadvise OFF | pool fadvise OFF |
|---|---:|---:|---:|---:|---:|
| fadvise | 56.46 | 63.91 | 53.82 | 0 | 0 |
| pthread_create | 0.147 | 0 | 0 | 0.232 | 0 |
| join/wait | 0.51 | 0.58 | 0.72 | 53.96 | 51.19 |
| pread (sum) | 2.38 | 2.62 | 2.63 | 418.73 | 407.50 |
| dequant | 0.60 | 0.75 | 0.61 | 0.59 | 0.58 |
| **total** | **57.12** | **64.47** | **54.52** | **54.23** | **51.21** |

### 3.3 MTP-ON verify window (32 rows, ms; per-run medians)

| component | old r1 | old r2 | pool4 r1 | pool4 r2 |
|---|---:|---:|---:|---:|
| fadvise | 8.59 | 8.15 | 8.07 | 2.53 |
| pthread_create | 0.173 | 0.175 | 0 | 0 |
| join/wait | 0.056 | 0.061 | 0.141 | 0.137 |
| pread (sum) | 0.050 | 0.050 | 0.217 | 0.212 |
| dequant | 0.008 | 0.008 | 0.007 | 0.007 |
| **total** | **8.83** | **8.39** | **8.28** | **2.68** |

The pool removes ~0.17 ms of thread creation per window; the window wall
is dominated by the WILLNEED prologue (2.5–8.6 ms, cache-dependent) and by
pread/storage latency.  The r2 pool window is warm (2.68 ms); the same
cache state would also make the old path ~1.5 ms (see corrected baseline).

### 3.4 Interpretation

* **pthread_create/join is not a meaningful bottleneck**: 0.14 ms create +
  0.27 ms join per decode call, out of a ~65 ms token (0.6%), and mostly
  overlapped.  For a 26.8 GiB random table the reader wall is dominated by
  fadvise/pread (storage), not host management.
* The pool's completion wake (4 workers) already beats the old 8-thread
  join (227 µs vs 270 µs), but eliminates only ~0.19 ms/decode call
  (~0.3% of the token).
* With the pool, **8 workers are worse than 4** (2.4 ms of summed pread
  contention vs 0.65 ms, and 446 µs wait): the fetch-add/wake contention
  dominates when only 16 rows are available.

## 4. Worker sweep (persistent pool, dynamic)

| workers | MTP-OFF steady t/s (N=2) | MTP-OFF decode reader total (median µs) | MTP-ON gen t/s (N=2) | MTP-ON `vf_pleprep` median (ms) |
|---:|---:|---:|---:|---:|
| 1 | 15.365 | 624.7 | 16.56 | 8.42–8.69 |
| 2 | 15.400 | 527.2 | 16.58 | 8.50–8.66 |
| 4 | **15.380** | **426.6** | **16.62** | 8.31–8.57 |
| 8 | 15.350 | 630.6 | 16.57 | 8.27–8.37 |
| old (8, per-call) | 15.345 | 612.7 | 16.60 | 8.44 (cold) / 1.54 (warm) |

MTP-ON `vf_pleprep` here is run-cold (arena load evicts the rows); the warm
value is ~1.5 ms in both paths.  Worker count does not change it.

## 5. FADVISE ON/OFF (and grouping)

| variant | MTP-OFF steady t/s (N=2) | decode reader (µs) | prefill reader (ms) |
|---|---:|---:|---:|
| old, fadvise ON (default) | 15.345 | 613 | 57.1 |
| old, fadvise OFF | 15.295 | 880 | 54.2 |
| pool4, fadvise ON | 15.365 | 427 | 64.5 (dyn) / 54.5 (static) |
| pool4, fadvise OFF | 15.315 | 732 | 51.2 |
| old, grouped fadvise | 15.325 (N=2) | 601–439 | 65.9–53.9 |

Classification: **helpful for cold decode** (WILLNEED lets the kernel queue
the 16 scattered reads while threads are being created: 613 vs 880 µs),
**neutral/slightly harmful for prefill** (the serial prologue mostly moves
I/O it would otherwise overlap with workers: 57.1 vs 54.2 ms).  Net effect
on t/s is +0.2–0.3% with ON.  Keep the default ON.  Grouping adjacent
ranges is neutral here (n-gram rows are effectively random; the sort adds
no coalescing).

## 6. Exactness

* MTP-OFF `--dump-logits`, old ×2 and pool ×2: all four JSON files are
  byte-identical (`md5 3b878a02ec6b537dc37fe328899161f3`, 3,132,698 B).
* MTP-ON promoted policy, old ×2 and pool ×2: all stdout files byte-identical
  (`md5 0ab348b773787abd9340b0105fdebcfb`, the promoted campaign hash);
  E[c]=1.8824 in every cell.
* `DS4_QWEN_PLE_VERIFY=1` with the pool: 6/6 verify calls
  `mismatches=0 max_abs=0` (rows 1504 + 5×32).
* Existing gates: `make test-qwen4exp-ple`, `test-qwen4exp-state`,
  `test-qwen4exp-hc`, `test-qwen4exp-vulkan-ple` all pass.

## 7. Final paired comparison

### 7.1 MTP-OFF ds4-bench ctx512, gen 64 (N=3, light monitor)

| mode | steady t/s | ms/token | cells |
|---|---:|---:|---|
| old streaming | 15.3567 | 65.12 | 15.35 / 15.36 / 15.36 |
| persistent pool t4 | 15.3933 | 64.96 | 15.38 / 15.40 / 15.40 |
| resident (reference) | 15.4600 | 64.68 | 15.50 / 15.38 / 15.50 |

Gain pool vs old = **+0.24%**; resident gap = +0.67%; **gap closed ≈ 35%**.

### 7.2 Production CLI MTP-OFF ctx4096, n=128 (N=3)

| mode | generation t/s | ms/token | cells |
|---|---:|---:|---|
| old streaming | 14.5900 | 68.54 | 14.66 / 14.58 / 14.53 |
| persistent pool t4 | 14.5767 | 68.60 | 14.70 / 14.54 / 14.49 |
| resident (previous corrected reference) | 14.755 | 67.77 | — |

Gain pool vs old = **−0.09%** (neutral/negative); resident reference
+1.13%; **gap closed ≈ 0%**.

### 7.3 MTP-ON promoted policy ctx4096, n=128 (N=4)

| mode | gen t/s | mean cycle ms | E[c] | stdout |
|---|---:|---:|---:|---|
| old streaming (cold cells) | 16.60 | 113.32 | 1.8824 | `0ab348b77378` |
| old streaming, warm first run | 17.23 | — | 1.8824 | `0ab348b77378` |
| persistent pool t4 | 16.6625 | 112.94 | 1.8824 | `0ab348b77378` |
| resident (reference) | 17.3800 | 108.27 | 1.8824 | `0ab348b77378` |

Gain pool vs cold old = **+0.38%**; resident +4.70%; **gap closed ≈ 8%**.

Profiled pair (`vf_pleprep` per 32-row window): old median 8.755 ms /
mean 6.075; pool4 median 8.360 / mean 5.745 — a ~0.4 ms/window change,
within the cache-induced spread (warm ≈1.5 ms).  The resident reference is
0.255 ms.

### 7.4 Disk I/O and CPU (final MTP-ON cells)

| mode | Δ `read_bytes` mean | Δ majflt mean | reader host time |
|---|---:|---:|---:|
| old streaming | 47.4 GiB | 456 | ~0.23 ms/verify window + fadvise/pread |
| persistent pool t4 | 41.2 GiB | 2132 | dispatch+wait ~0.14 ms/window |
| resident | 69.9 GiB (includes 26.8 GiB preload) | 663,776 | ~0.26 ms/window |

The `read_bytes` are dominated by the 73 GiB model arena movement, not by
the PLE (PLE ≈ 0.4 MiB logical per 128 tokens; one 4 KiB page per row).
The pool does not change the bytes read.

## 8. Deferred (documented, NOT implemented)

* **Inline fadvise** (issue WILLNEED inside each worker right before its
  pread) would parallelize the prologue with the reads; the decode
  microprofile suggests up to ~130 µs/call could be hidden.  Small change,
  but it alters the current reader semantics; left for a follow-up flag.
* **fadvise policy `auto`** (ON for small decode batches, OFF for large
  prefill batches) would keep the decode benefit and drop the prefill
  prologue; measurable only in prefill-heavy workloads.
* **io_uring / O_DIRECT / persistent row cache / GPU-side PLE** remain out
  of scope as required.

## 9. Files changed

* `ds4.c`: pool + flags + microprofile (all inside the Vulkan build); the
  default reader issues the same fadvise/pread/dequant calls in the same
  order as before — only timing branches (disabled unless profiling) and the
  flag checks were added.
* `tools/monitor_proc.sh`: smaps_rollup is now opt-in (`DS4_MON_SMAPS=1`);
  the default sampler is the validated light one.
* Tests/artifacts under `docs/audits/artifacts/qwen-ple-pool-20260918/`.

## 10. Recommendation

**Keep the current streaming reader as the default.**  The persistent pool
is exact and safe but recovers only ~0.2–0.4% end-to-end; thread creation
was measured at ~0.14 ms/call and is not the bottleneck.  The real PLE
streaming cost is storage/cache latency and its contention with the GPU
verify work, which the pool cannot remove.  Keep
`DS4_QWEN_PLE_PERSISTENT_POOL`/`DS4_QWEN_PLE_POOL_STATIC` opt-in for
experiments; keep `DS4_QWEN_PLE_FADVISE` default ON; keep grouped fadvise
OFF; best experimental pool size is 4 workers if the pool is used.
