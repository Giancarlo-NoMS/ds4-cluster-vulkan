# HANDOFF — Qwen3.8-Flash-Next PLE: llama.cpp local audit + experimental DS4 resident mode (2026-09-18)

Status: **complete, corrected.**  A measurement artifact invalidated the
first pass of the DS4 A/B numbers (see §0.1); the corrected campaign was
re-run and the numbers below are the valid ones.

Scope: isolate the cost of the PLE (`per_layer_token_embd.weight`, IQ4_NL,
26.82 GiB) by auditing the local llama.cpp benchmark build and adding an
opt-in, fully-resident PLE mode to DS4.  The DS4 streaming/default path was
NOT removed, NOT simplified and remains the default.

Artifacts: `docs/audits/artifacts/qwen-ple-resident-20260918/`.
The `*-fix*` cells are the valid corrected campaign; the cells without that
suffix were taken under the perturbing monitor and are kept only as evidence
of the artifact.

---

## 0. Bottom line (corrected)

| question | answer |
|---|---|
| llama.cpp local PLE mode | **STREAMING/LAZY** (mmap demand paging, `--lazy-mode auto`, default for this 27465 MiB tensor) |
| Did the llama.cpp reference use MTP? | **No** |
| Same PLE policy as DS4 streaming? | **YES in policy** (rows on demand), different mechanism (mmap faults vs explicit pread pool) |
| DS4 resident exactness | bit-identical (logits md5, text md5, PLE verify `mismatches=0 max_abs=0`, MTP-ON stdout md5 identical) |
| DS4 MTP-OFF resident gain | **+0.9% steady TG** (ds4-bench ctx512, 15.365 → 15.505 t/s); **+1.3%** on the production CLI (14.56 → 14.755 t/s) |
| DS4 MTP-ON resident gain | **+4.67% TG** (16.61 → 17.385 t/s), mean cycle 113.3 → 108.0 ms (**−5.3 ms/cycle**), E[c] unchanged 1.8824 |
| PLE recoverable storage cost | MTP-ON `vf_pleprep` median **1.49 → 0.26 ms/window** (~1.2 ms recovered); the rest of the measured cycle gain is I/O contention outside the timed window |
| Recommendation | **keep streaming default; offer resident opt-in** |

### 0.1 Measurement artifact found and fixed (important)

The first pass ran every cell through `tools/run_with_monitor.sh`, which read
`/proc/$PID/smaps_rollup` **once per second**.  That single read perturbs the
process badly on this host: it walks the ~79 GB mapping and contends with the
GPU page-fault/mmap path.  Controlled A/B on the same command:

| monitoring | generation |
|---|---:|
| direct (no monitor) | **14.47 t/s** |
| `smaps_rollup` every 1 s | **11.34 t/s** (−22%) |
| light monitor (status/io only) | **14.54 t/s** |

`tools/monitor_proc.sh` was fixed: smaps sampling is now opt-in
(`DS4_MON_SMAPS=1`, diagnostic only, never for benchmarks); the default
sampler only reads `status`/`stat`/`io` and sysfs GTT.  All headline numbers
below come from the corrected runs; the earlier pass (e.g. 11–12 t/s
MTP-OFF, 9.2 ms `vf_pleprep`) is **superseded and not valid as a benchmark**.

---

## A. llama.cpp local build audit (benchmark reference)

### A1. Build identification

| item | value |
|---|---|
| binary (decode benchmark) | `/home/terminator/llama.cpp/build/bin/llama-bench` |
| binary (loader/log evidence) | `/home/terminator/llama.cpp/build/bin/llama-cli` |
| source tree | `/home/terminator/llama.cpp` |
| Git commit | `159b741427337a2e9a58b08121001545d66b5825` (`159b74142`, "finetune: fix no KV cache (#27199)", 2026-09-02) |
| branch | `master` |
| working tree | **dirty**: `common/sampling.cpp`, `ggml/include/ggml-vulkan.h`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `src/llama-context.cpp` modified; `tools/qwen-vulkan-bench.sh` untracked.  The diff is diagnostic-only (`[DS4TRACE]` logs and Vulkan counters); it does not touch PLE/lazy/mmap/loader code.  The binary contains the `[DS4TRACE]` strings, so it was built from this dirty tree. |
| version | `0.3.0-dev (build 10774, commit 159b74142)`, GNU 16.1.1 |
| build date | 2026-09-09 21:04 (-0300) from the binary mtime |
| backend used | Vulkan (RADV PHOENIX, AMD Radeon 780M), `-ngl 999` |
| driver | RADV / Mesa 26.1.3-arch3.1, kernel 7.1.2-3-cachyos |

Relevant `--help` options (full captures `llama-bench-help.txt`,
`llama-cli-help.txt`):

```
-lm,  --load-mode <auto|none|mmap|mlock|mmap+mlock|dio>   (default: auto)
-lzm, --lazy-mode <on|auto|off>                           (default: auto)
        on:   read the rows of marked tensors from disk on demand (needs mmap)
        auto: on, but only for tensors larger than 4 GiB
        off:  always keep them resident
```

There is no PLE/n-gram-specific option; `--lazy-mode` is the only residency
control for the marked PLE tensor.  `--mmap`/`--direct-io` are deprecated in
favour of `--load-mode`.

Reference decode command (from `HANDOFF-2026-09-09-qwen-decode-llamacpp-executor-gap.md`,
re-run for this audit):

```
env LD_LIBRARY_PATH=/home/terminator/llama.cpp/build/bin timeout 1200s \
  /home/terminator/llama.cpp/build/bin/llama-bench \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -ngl 999 -p 0 -n 32 -d 128,512,2048,8192 \
  -b 512 -ub 512 -r 5 --no-warmup -o csv
```

**The reference benchmark has no MTP.**  No draft/speculative option or
support GGUF is passed.  The CSV records `load_mode=auto`, `lazy_mode=auto`,
`n_gpu_layers=999`, `n_batch=n_ubatch=512`, `type_k=type_v=f16`,
`flash_attn=auto`, `n_prompt=0`, `n_gen=32`.

### A2. Source audit (exact commit)

| location | role |
|---|---|
| `include/llama.h:218-220` | `LLAMA_LAZY_MODE_OFF/AUTO/ON` ("auto = lazy only for marked tensors larger than 4 GiB") |
| `common/arg.cpp:2737-2750` | `-lzm/--lazy-mode` parser, default auto |
| `tools/llama-bench/llama-bench.cpp:402,478` | benchmark default `LLAMA_LAZY_MODE_AUTO` |
| `src/llama-model-loader.h:72` | `TENSOR_READ_LAZY`: "read rows on demand instead of loading whole tensor; requires mmap" |
| `src/llama-model-loader.h:87-118` | `lazy_read { mode, add(), any(), has(), for_file(), buft() }` |
| `src/llama-model-loader.cpp:1073-1108` | `buft()` = CPU device buffer type; `add()`: OFF→false; `auto_min_size = 4 GiB`; records byte ranges; logs `"tensor ... lazy read enabled"` |
| `src/llama-model-loader.cpp:1200-1206` | lazy tensors get the CPU buffer type |
| `src/llama-model-loader.cpp:1335-1337` | `is_lazy = lazy.add(...)` in `create_tensor` |
| `src/llama-model-loader.cpp:1404-1425` | mmap created with the lazy ranges |
| `src/llama-model-loader.cpp:1616-1637` | `from_mapping = use_mmap || lazy.has(cur)`; mlock skipped for lazy tensors |
| `src/llama-mmap.cpp:468-510` | `MAP_POPULATE` only when `prefetch && lazy_ranges.empty()`; lazy ranges get `POSIX_MADV_RANDOM`; prefetch complement gets `MADV_WILLNEED` |
| `src/models/qwen4exp.cpp:187-188` | `per_layer_tok_embd = create_tensor(..., TENSOR_READ_LAZY)` |
| `src/models/qwen4exp.cpp:1050,1181` | host-side n-gram hash (`llm_graph_input_ple::set_input`) then `ggml_get_rows(per_layer_tok_embd, rows)` |

No `pread`/`pread64`/`read`/`fread` exists for the lazy tensor: the only
mechanism is mmap demand paging.  Because the tensor is on the CPU buffer
type, `GET_ROWS` runs on the CPU backend and only the tiny result reaches
Vulkan.

Conclusion: this build has both modes (`on|auto|off`); default `auto`, and
`27465 MiB > 4 GiB` selects lazy for the PLE.  No hybrid mode.

### A3. Runtime verification (empirical)

Loader log (`llama-cli -v`, default auto):

```
0.00.583.727 D create_tensor: loading tensor per_layer_token_embd.weight
0.00.583.731 I add: tensor per_layer_token_embd.weight (size = 27465 MiB) lazy read enabled
```

Reference benchmark (`llama-bench`, lazy auto, `/proc` + `fincore` evidence):

| metric | value |
|---|---|
| MemAvailable before / after | 87.87 GiB / 87.82 GiB |
| PLE page cache before | 12,083,200 B (11.5 MiB) of 26,800,138,240 B |
| PLE page cache after | 761,044,992 B (725.8 MiB, 2.6% of the table) |
| max process VmRSS | 1.27 GiB (RssAnon ~0.50, RssFile ~0.77 GiB) |
| max major faults | 185,791 (~725 MiB of 4 KiB pages; matches PLE page-cache growth) |
| max `read_bytes` | 27.07 GiB (arena/other weights, not the PLE) |
| peak GTT | 46.15 GiB (non-lazy arena; PLE absent from device memory) |
| throughput re-run | d128 16.44, d512 16.57, d2048 16.38, d8192 15.11 t/s |
| 2026-09-09 campaign | 17.59 / 17.44 / 17.09 / 15.76 t/s |

* **Is the ~26.8 GiB table resident after load/warmup?  No.**  RSS ~1.3 GiB;
  after a full four-depth run only ~0.7 GiB of the PLE range is in page
  cache, and peak GTT excludes the PLE.
* **Do PLE reads continue during generation?  Yes.**  Lazy rows are faulted
  in on first touch; major faults track the page-cache delta.  The file is
  never read in full and never copied to the device.

### A4. llama.cpp lazy/resident A/B

The build exposes the modes (`--lazy-mode auto|on|off`), but the `off`
runtime A/B was **not completed**: making the 26.8 GiB PLE resident in the
Vulkan device buffer on top of the ~46.6 GiB arena pushed this 96 GB UMA
machine into swap (`llama-bench: page allocation failure: order:0`,
VmSwap > 10 GiB); the run was killed deliberately to protect the session.
The reference benchmark used the default `auto`; the source determination of
`off` (full load) is unambiguous.

### A5. Classification

**LLAMA LOCAL PLE MODE = STREAMING/LAZY.**  Evidence: source (mmap +
`MADV_RANDOM`, no `MAP_POPULATE`, no pread), runtime (loader "lazy read
enabled", 0.7 GiB / 26.8 GiB page-cache residency after a full run, RSS
1.27 GiB, GTT 46.15 GiB).

**Historical target vs DS4 streaming: SIM (política), mecanismo diferente.**
Both stream only the selected rows; llama.cpp uses CPU `GET_ROWS` over an
mmap with demand paging, DS4 uses an explicit 8-thread `pread` + IQ4_NL
dequant.

---

## B/C. DS4 experimental resident mode

### Flag and implementation

```
DS4_QWEN_PLE_RESIDENT=1        # opt-in; default 0 = unchanged streaming
DS4_QWEN_PLE_RESIDENT_MLOCK=0  # optional: skip the best-effort mlock
```

All changes are in `ds4.c`:

* `ds4_qwen4exp_weights` gains `ple_resident` / `ple_resident_bytes`.
* `qwen_ple_resident_preload()` is called once at the end of
  `ds4_engine_open_internal` for Qwen4Exp, after all existing memory admission
  gates.  It validates the table layout, requires
  `MemAvailable >= table_bytes + DS4_MEMORY_MARGIN_GIB`, `malloc`s the full
  28,800,138,240 B, reads the complete payload with the existing multipart
  `qwen_model_pread_at`, applies `POSIX_FADV_DONTNEED` per 64 MiB chunk,
  best-effort `mlock`s the buffer (`mlock=yes|no` in the log), and reports
  size, preload time/throughput, RSS and MemAvailable before/after.  Any
  failure is a hard `ds4_die`; **there is no silent fallback**.
* `qwen_ple_read_rows_direct()` gained a `resident` row source.  The worker
  reads the same 90-byte rows from the resident copy and calls the identical
  `qwen_ple_dequant_iq4_nl_row`; in resident mode the `fadvise(WILLNEED)`
  prologue and every `pread` are skipped.
* The fast-decode fallback and the CPU `qwen_ple_tensor` path use
  `qwen_ple_row_source()` (resident when present, mmap otherwise).
* `qwen4exp_weights_free()` munlocks and frees the buffer.
* Diagnostics: startup `PLE mode: streaming|resident`; close-time
  `PLE stats rows=... logical_bytes=... resident_rows=... pread_ops=...
  pread_bytes=...`; the existing `DS4_QWEN_PLE_IO_PROFILE` `path=` field now
  reports `resident`.

The streaming path, 8-thread pread pool, `DS4_QWEN_PLE_DIRECT_READER`,
`DS4_QWEN_PLE_READER_THREADS`, sidecar and mmap fallbacks are untouched and
remain the default.

### Exactness (Phase C)

* `DS4_QWEN_PLE_VERIFY=1` compares every staged row against the mmap
  one-hot dequant:
  * MTP-OFF smoke (ctx 128): 9/9 verify calls `mismatches=0 max_abs=0`.
  * MTP-ON (ctx 4096, K=1): 6/6 verify calls `mismatches=0 max_abs=0`
    (`rows=1504` + 5 × `rows=32`, 0 mismatches).
* MTP-OFF CLI, same prompt/sampler/seed, streaming vs resident:
  `--dump-logits` JSON **byte-identical**
  (`md5 3b878a02ec6b537dc37fe328899161f3`, 3,132,698 B);
  generated text **byte-identical** (`md5 19358a84b77c3c75d161622e8816a691`).
* Corrected MTP-ON campaign: all four corrected cells stdout
  `md5 0ab348b773787abd9340b0105fdebcfb`, identical to the promoted
  `0ab348b7…` from `HANDOFF-2026-09-19`; E[c]=1.8824 in every cell.
* Counters (corrected cells): streaming `rows=9216 resident_rows=0
  pread_ops=9216`; resident `rows=9216 resident_rows=9216 pread_ops=0
  pread_bytes=0`.
* Existing gates: `make test-qwen4exp-ple`, `test-qwen4exp-state`,
  `test-qwen4exp-hc` pass; `make test-qwen-mtp-session` full phase6b suite
  passes (`qwen mtp session: ok (prime_ms=114.46 steps=50)`, K=1..4 oracle
  counts exact).

### Observed memory cost (H6)

| quantity | streaming | resident (mlock default) |
|---|---:|---:|
| nominal table | — | 26.82 GiB (28,800,138,240 B) |
| preload time / throughput | — | 12.4–24.0 s, 1.1–2.2 GiB/s |
| peak RssAnon (mlock) | 0.15 GiB | 26.97 GiB |
| MemAvailable delta | ~0 | 41.9 → 14.8 GiB (26.8 GiB) |
| arena page cache during run (`RssFile`) | ~41 GiB grows to ~43 GiB | squeezed to ~9 GiB |

The real cost is the **26.8 GiB MemAvailable drop**.  Without mlock the
kernel may page out part of the table on this host (swappiness=150); with
mlock the table is fully pinned and the arena page cache is squeezed instead.
Either way the arena locality is part of the measured end-to-end result.

---

## D. DS4 MTP-OFF paired campaign (corrected, primary apples-to-apples)

`ds4-bench --vulkan -m <Qwen3.8-Flash-Next Q2_K_XL> --prompt-file
speed-bench/promessi_sposi.txt --ctx-start 512 --ctx-max 512 --ctx-alloc 577
--step-mul 4 --gen-tokens 64`, interleaved streaming/resident, reverse order
(resident first), N=2 per mode, corrected light monitor, no MTP.

| cell | prefill t/s | gen t/s | steady t/s | steady ms/tok | PLE preads | resident rows |
|---|---:|---:|---:|---:|---:|---:|
| mtpoff-ctx512-resident-fix-r1 | 60.06 | 14.86 | 15.50 | 64.52 | 0 | 9216 |
| mtpoff-ctx512-streaming-fix-r1 | 57.86 | 14.77 | 15.38 | 65.02 | 9216 | 0 |
| mtpoff-ctx512-resident-fix-r2 | 60.03 | 14.71 | 15.51 | 64.47 | 0 | 9216 |
| mtpoff-ctx512-streaming-fix-r2 | 58.06 | 14.75 | 15.35 | 65.15 | 9216 | 0 |

| subset | streaming | resident | gain | ms/token |
|---|---:|---:|---:|---:|
| **ds4-bench ctx512 (N=2)** | **15.365** | **15.505** | **+0.91%** | 65.08 → 64.49 (−0.59) |

This is the frontier-matched comparison with `llama-bench -d 512` (both
decode at a genuine 512-token context).  The absolute values now match the
project baseline (~15 t/s), confirming the monitor artifact was the only
reason for the earlier low numbers.

### Production CLI MTP-OFF (ctx 4096, `DS4_MTP_SPEC_DISABLE=1`)

Same command as the promoted paired campaign, N=2 per mode, reverse order:

| cell | prefill t/s | generation t/s | ms/token |
|---|---:|---:|---:|
| climtpoff-fix-streaming-r1 | 34.17 | 14.53 | 68.82 |
| climtpoff-fix-resident-r1 | 35.72 | 14.81 | 67.52 |
| climtpoff-fix-streaming-r2 | 34.49 | 14.59 | 68.54 |
| climtpoff-fix-resident-r2 | 35.69 | 14.70 | 68.03 |

| subset | streaming | resident | gain |
|---|---:|---:|---:|
| **CLI MTP-OFF (N=2)** | **14.560** | **14.755** | **+1.34%** (−0.94 ms/token) |

The streaming baseline 14.56 matches `HANDOFF-2026-09-19` OFF = 14.55–14.60.
No ctx-2048 rerun was done after the monitor fix; the ctx-512 ds4-bench point
is the primary comparison and the PLE row count is context-independent.

---

## E. DS4 MTP-ON paired campaign (corrected, current promoted policy)

Command (exact MTP flags from the promoted fixture), reverse-order interleave,
N=2 per mode, corrected light monitor:

```
DS4_QWEN_MTP_STATE_BANKS=1 DS4_QWEN_MTP_VERIFY_BATCHED=full-exact \
DS4_QWEN_Q4_TM2=1 DS4_QWEN_HC_TM2=1 DS4_QWEN_Q5_TM2=1 DS4_QWEN_Q6_TM2=1 \
DS4_QWEN_GDN_SSM_OUT_BATCH=1 DS4_QWEN_QSA_PROJ_BATCH=1 DS4_QWEN_QSA_OUT_BATCH=1 \
DS4_QWEN_Q6_F32_TM2=1 DS4_QWEN_MTP_HEAD_TOPK=47149 DS4_QWEN_MTP_MOE_DEVICE=1 \
DS4_QWEN_TRACE_MTP=1 [DS4_QWEN_PLE_RESIDENT=1] \
./ds4 --vulkan --raw -m <target> --mtp <mtp.gguf> --qwen-mtp-internal \
  --qwen-mtp-k 1 --mtp-draft 2 --prompt-file prompt-ipv4.txt \
  -c 4096 -n 128 --temp 0 --seed 42
```

`DS4_QWEN_MOE_PAIR_BATCH` is NOT enabled (recorded neutral/negative).

| cell | gen t/s | cycles | E[c] | mean cycle ms | draft ms | verify ms | repair ms | stdout md5 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| mtpon-fix-streaming-r1 | 16.65 | 68 | 1.8824 | 113.04 | 5.37 | 104.55 | 2.68 | `0ab348b77378` |
| mtpon-fix-resident-r1 | 17.37 | 68 | 1.8824 | 108.17 | 6.09 | 98.79 | 2.82 | `0ab348b77378` |
| mtpon-fix-streaming-r2 | 16.57 | 68 | 1.8824 | 113.57 | 5.39 | 105.06 | 2.67 | `0ab348b77378` |
| mtpon-fix-resident-r2 | 17.40 | 68 | 1.8824 | 107.84 | 5.80 | 98.97 | 2.61 | `0ab348b77378` |

| subset | streaming | resident | gain | cycle |
|---|---:|---:|---:|---:|
| **all (N=2)** | **16.610 t/s** | **17.385 t/s** | **+4.67%** | 113.31 → 108.01 ms (**−5.30 ms/cycle**) |

The corrected streaming MTP-ON 16.61 matches `HANDOFF-2026-09-19` ON =
16.63; E[c] and stdout are unchanged, so the gain is the memory policy, not
a speculative-path difference.

---

## F. `vf_pleprep` / PLE decomposition (corrected)

Measured with `DS4_QWEN_PROFILE=1 DS4_QWEN_PLE_IO_PROFILE=1` and the light
monitor (`fixprof` cells).

**MTP-ON ctx 4096, K=1, N=128 (68 verify windows of 32 rows):**

| component | streaming | resident | recovery |
|---|---:|---:|---:|
| `vf_pleprep` per window, median | **1.490 ms** | **0.255 ms** | ~1.24 ms |
| `vf_pleprep` per window, mean | 1.268 ms | 0.260 ms | ~1.01 ms |
| verify stage per cycle (from trace) | 104.55 ms | 98.79 ms | ~5.8 ms |
| mean cycle | 113.31 ms | 108.01 ms | −5.30 ms |
| E[c] | 1.8824 | 1.8824 | 0 |

**MTP-OFF ctx 512, gen 64 (ds4-bench profiled):** the PLE host prep per
decode token is ~600 µs streaming vs ~225 µs resident, with prefill batch
stages ~33 ms → ~0.6 ms per 2048-row batch; the recoverable storage cost is
the same order (~0.4 ms/token median, up to ~1 ms end-to-end).

Interpretation: hash/index is sub-µs and IQ4_NL dequant is identical in both
modes.  The `vf_pleprep` window itself recovers only ~1.2 ms/window, but the
end-to-end cycle improves by ~5.3 ms: the streaming preads/page-faults
contend with the verify GPU work (UMA memory/IO bandwidth) outside the timed
prep window.  So `vf_pleprep` understates the real cost of streaming on this
host.  (The previously reported 5.6–9.2 ms `vf_pleprep` medians were inflated
by the smaps_rollup monitor.)

---

## E1. llama.cpp vs DS4 (current state, MTP-OFF)

| engine | MTP | PLE mode | RAM/table | TG t/s | notes |
|---|---|---|---|---|---|
| llama.cpp local (d128) | OFF | streaming/lazy | 1.3 GiB RSS, 0.7 GiB PLE cache | 16.44 | `--lazy-mode auto` |
| llama.cpp local (d512) | OFF | streaming/lazy | idem | 16.57 | reference point |
| llama.cpp local (d2048) | OFF | streaming/lazy | idem | 16.38 | |
| llama.cpp local (d8192) | OFF | streaming/lazy | idem | 15.11 | |
| llama.cpp local | OFF | resident | — | **not measured** | `--lazy-mode off` aborted: host swap/page-allocation failure |
| DS4 ds4-bench ctx512 | OFF | streaming | mmap file-backed | 15.37 | N=2, corrected |
| DS4 ds4-bench ctx512 | OFF | resident | +26.8 GiB anon | **15.51** | N=2, +0.9% |
| DS4 CLI ctx4096 | OFF | streaming | mmap file-backed | 14.56 | matches 09-19 OFF 14.55–14.60 |
| DS4 CLI ctx4096 | OFF | resident | +26.8 GiB anon | **14.76** | N=2, +1.3% |

DS4 streaming is now ≈87–93% of the llama.cpp d512 rate depending on the
harness/context.  The original 2026-09-09 gap (DS4 11.21 vs llama 17.44 =
64.3% at ctx512) predates the PLE direct reader and the QSA/Q6/MoE
promotions, so the PLE residency policy alone does not explain the
historical gap: it accounts for **+0.9–1.3%** of today's MTP-OFF DS4
throughput, while the rest of the gap is the executor/kernel-stack
difference documented previously.

**No DS4 MTP-ON number is used in this table.**

---

## H. Answers (corrected)

* **H1 (llama.cpp):** the local build streams the PLE by default
  (`--lazy-mode auto`, mmap `MADV_RANDOM`, no populate, no pread); it keeps
  it resident only with `--lazy-mode off` (not used for the reference).
  Runtime residency after a full run: ~0.7 GiB of 26.8 GiB.  It depends on
  the page cache and on the flag.
* **H2 (historical comparison):** **parcialmente apples-to-oranges.**  Both
  engines streamed the PLE (policy matched in kind), but the comparison also
  mixed different tokenizers/prompt generators, KV types and different DS4
  code states.  The PLE residency term is small (+0.9–1.3% MTP-OFF,
  +4.7% MTP-ON).
* **H3 (DS4 MTP-OFF):** steady TG **+0.91%** (ds4-bench ctx512, 15.365 →
  15.505 t/s, N=2; −0.59 ms/token) and **+1.34%** on the production CLI
  (14.56 → 14.755 t/s, N=2; −0.94 ms/token).
* **H4 (DS4 MTP-ON):** **+4.67%** TG (16.610 → 17.385 t/s, N=2), mean cycle
  **113.31 → 108.01 ms (−5.30 ms/cycle, −4.7%)**, E[c]=1.8824 and stdout
  unchanged.
* **H5 (the ~5.6 ms `vf_pleprep`):** **misto, dominado por I/O/kernel.**  The
  corrected median is **1.49 ms** streaming vs **0.26 ms** resident
  (~1.2 ms recovered inside the window); the remaining ~4 ms/cycle of the
  MTP gain comes from pread/page-fault contention with the verify GPU work.
  Hash/index is sub-µs; dequant is identical in both modes.
* **H6 (RAM cost):** nominal 26.82 GiB; observed **MemAvailable −26.8 GiB**;
  peak RssAnon 26.97 GiB with mlock (or ~23.4 GiB + ~3.8 GiB swap without);
  preload 12–24 s at 1.1–2.2 GiB/s; arena page cache squeezed from ~41 GiB
  to ~9 GiB.

---

## Deferred opportunities (documented, NOT implemented)

1. **Streaming reader overhead is partly host-side.**  The direct reader
   creates up to 8 pthreads per call (every decode token) and issues one
   `fadvise(WILLNEED)` + one `pread` per row.  A persistent pool and/or
   batched fadvise could remove part of the residual cost without changing
   the storage policy.  Not attempted (would change the streaming path).
2. **F32 staging upload (~0.2–0.6 ms/token)** is present in both modes;
   a device-side gather/dequant would remove it (GPU-side PLE was out of
   scope).
3. **Resident table + arena page-cache contention**: on this 96 GB UMA
   machine the 26.8 GiB resident table squeezes the 46.6 GiB arena cache;
   a future option could pin/reserve both or move PLE to GTT (out of scope).
4. **`--lazy-mode off` runtime A/B for llama.cpp** remains unmeasured
   (needs >105 GiB usable RAM to avoid swap).

---

## Verdict

* **LLAMA LOCAL PLE = STREAMING/LAZY**
* **DS4 MTP-OFF RESIDENT GAIN = +0.9% (ds4-bench ctx512) / +1.3% (CLI ctx4096)**
* **DS4 MTP-ON RESIDENT GAIN = +4.7% TG (−5.3 ms/cycle), E[c] and stdout unchanged**
* **PLE I/O RECOVERABLE COST = ~1.2 ms/verify-window inside `vf_pleprep`,
  ~5 ms/cycle end-to-end in the MTP path**
* **RECOMMENDATION = keep streaming default / offer resident optional**

The gain is real and repeatable but modest in the MTP-OFF path; in the MTP
path it is larger and clearly driven by the memory policy.  Do **not**
promote resident to the default; keep `DS4_QWEN_PLE_RESIDENT=1` as an
explicit opt-in for machines with enough RAM.  The streaming path must
remain the default and untouched.

**Measurement note for future campaigns:** never read `smaps_rollup` while a
model process is generating on this host (−22% throughput); use
`tools/monitor_proc.sh` defaults (smaps opt-in via `DS4_MON_SMAPS=1`).
