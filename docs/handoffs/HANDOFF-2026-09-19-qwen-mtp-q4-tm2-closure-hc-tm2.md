# HANDOFF — Qwen MTP: Q4_K TM=2 head contradiction closed; HC Q8_0 TM=2 (2026-09-19)

Continues `PROMPT-2026-09-19-qwen-mtp-q4-tm2-resume.md` (item 1 of the
small-M sequence in `AUDIT-2026-09-17-qwen-mtp-performance-recovery.md`
§8.2).  Two results: the open phase6b contradiction is closed as a **stale
test binary**, and the **HC Q8_0 TM=2 down/up** family is implemented,
qualified and measured with a clear repeatable saving.

## 1. Open contradiction closed — root cause: stale test binary

`tests/test_qwen_mtp_session` is linked from
`build/vulkan/obj/ds4_mtp_test_hooks.o` (a `-DDS4_TEST_HOOKS` copy of
`ds4.c`) plus `VULKAN_CORE_OBJS`-minus-`ds4.o`.  The failing
`tm2-final-run.log` test binary was linked at 23:59:28 while
`ds4_mtp_test_hooks.o` was built at 23:59:18 and `ds4.c` was modified at
00:00:54 (and the SPIR-V fixed at 00:06:56).  The test binary therefore did
not contain the final `ds4.c`/SPIR-V pair, while the `ds4` CLI binary used
for the A/B did.  The Makefile only rebuilds the test when the test target
itself is requested; `make vulkan-incremental` does not build it.

Fix/procedure: after any `ds4.c`/shader edit, build the test explicitly and
verify object order before running:

```bash
make vulkan-shaders && make vulkan-incremental -j1 && make tests/test_qwen_mtp_session -j1
stat -c '%y %n' ds4.c build/vulkan/obj/ds4_mtp_test_hooks.o tests/test_qwen_mtp_session
```

With the test rebuilt from current sources, the full suite passes with
`DS4_QWEN_Q4_TM2=1`:

* `tm2-qual4.log` (no A/B): rc=0, zero FAIL, `phase6b m2 head-exact
  R_max=0 logits_max=0 top_mismatch=0 argmax_mismatch=0 pass=1`,
  `prim=head-exact` pass, `qualified=0x1d`,
  `ok (prime_ms=119.79 steps=50)`.
* `q4tm2-resume.log` (with `DS4_QWEN_Q4_TM2_AB=1`): same pass plus 71 A/B
  lines, all `bad=0/248320 max_abs=0` on rows 0..4 for m=2..5.
* `ds4` relinked after the SPIR-V regeneration is byte-identical
  (`4f6c17f68d356aa2`), so the reserved measurement binary did not change.

The kernel is exonerated; no code change was needed for item 1.

## 2. HC Q8_0 TM=2 (down/up only)

Same protocol as the Q4_K head: dedicated kernel + explicit entry + phase6b
M=2 differential + CLI parity + GPU stage A/B.

| Piece | Location |
|---|---|
| Dedicated shader (one wave per row, 2 tokens, one weight load per lane) | `vulkan/shaders/vk_matvec_q8_0_tm2.comp` → `vk_matvec_q8_0_tm2_spv` |
| Dispatch (rows `out_dim`, tokens `1`) | `ds4_vulkan.c: matvec_q8_0_common_ex(..., tm2_allowed)`; TM=2 only at `n_tok == 2`, `LOAD_MODE=0`, explicit entry |
| HC-only entry | `ds4_gpu_matmul_q8_0_tm2_tensor()` (`ds4_gpu.h`), called by `qwen_vulkan_hc_mix_batch` for down and up at `n_tokens == 2` |
| Env switch | `DS4_QWEN_HC_TM2=1`; inert otherwise and without the `hc` verify policy |
| Test differential | `tests/test_qwen_mtp_session.c`: new isolated **M=2 hc** comparison (policy 1) reusing the M=2 reference |
| Inject | untouched: `exact_m1_inject` per-row M=1 path stays in the verify band |

The kernel is a verbatim copy of the M=1 `vk_matvec_q8_0.comp` per-token
arithmetic (same lane/block mapping, 8-term `sumq`, `subgroupAdd(32)` tree,
`sumf += sumq * d` order); the only addition is the token loop and the
hoisted 8×int8 weight load reused by both columns.  `LOAD_MODE=1` (uvec4
window loads) is deliberately not implemented: the explicit entry falls
back to the production kernel when that mode is requested.

### Exactness

* Phase6b isolated (`hc-tm2-qual.log`, HC only):
  `phase6b m2 hc R_max=0 logits_max=0 top_mismatch=0 argmax_mismatch=0
  pass=1`; `phase6b m2 head-exact` also pass (fallback head); full suite
  rc=0, zero FAIL, `ok (prime_ms=127.47 steps=50)`.
* Combined (`tm2-hc-q4-qual2.log`, Q4_TM2=1 + HC_TM2=1): both banners
  active, `m2 hc` and `m2 head-exact` pass, `qualified=0x1d`, rc=0.

### CLI parity (coding fixture, N=32, temp 0, seed 42, `stop=limit`)

All five stdout files are byte-identical (md5
`19358a84b77c3c75d161622e8816a691`): `hc,ple,conv` with HC off/on/repeat
and `head-exact` with Q4 only / Q4+HC.

### Performance (GPU coarse profile, same run, artifact `hc-*.log`)

| stage (total ms over the run) | baseline | HC TM2 | Δ |
|---|---:|---:|---:|
| `batch_hc_up` | 6.820 / 6.602 | 5.225 / 5.236 / 5.315 | **−1.4…−1.6 (−22%)** |
| `batch_hc_down` | 6.032 / 5.674 | 3.918 / 3.898 / 3.978 | **−1.7…−2.1 (−32%)** |
| `vf_dense2` (HC FFN mix) | 7.463 | 5.540 / 5.512 | −1.9 |
| `vf_dense1` (HC attn mix) | 30.050 | 28.208 / 28.203 | −1.8 |
| verify GPU total (`head-exact`+Q4) | 122.485 | **119.404** | **−3.08** |
| verify GPU total (`hc,ple,conv`) | 125.194 | 120.105 / 121.248 | −4.4 (mean) |

Repeatability: `hctm2` vs `hctm2b` stage totals within 0.3%, stdout equal.
The HC saving is larger than the whole-run noise (~1.1 ms).

## 2b. Shared expert split — routed M=1 + batched shared (P1.1)

Same protocol.  The band executor gains a `share` policy bit (env token
`share`; shorthands `share-exact` = hc+ple+conv+share and `full-exact` =
head+share) that keeps the **routed experts on the exact per-row M=1 device
chain** while the **shared expert runs once for the whole band**.

| Piece | Location |
|---|---|
| Routed-only mode | `qwen_moe_tensor_impl(..., bool skip_shared)` + `qwen_moe_tensor_routed_only()` (all existing callers unchanged) |
| Batched shared with M=1 contract | `qwen_vulkan_moe_shared_batch(..., bool m1_exact)`: new Q8_K gate/up branch (quantize → Q5/Q6_K × Q8_K → SwiGLU) mirroring the M=1 path; prefill keeps the F32 fused kernels |
| Band branch | `eval_verify_band`: routed per row → `batch_moe_out` → one `qwen_vulkan_moe_shared_batch(..., true)` |
| EP safety | the split branch requires `!ds4_gpu_tp_is_active()`; with a peer it falls back to the exact per-row path (batched EP exchange is P5 work) |
| Test differentials | `prim=share-exact` at M=5, `phase6b m2 share` at M=2, plus `qualified |= 0x2d` so the qualified sweep runs the split at M=2..5 |

### Exactness

* `share-qual.log` (share only): `prim=share-exact` pass=1, `m2 share` pass=1,
  `qualified=0x3d`, rc=0, zero FAIL, target-only invariance 0.
* `share-tm2-qual.log` (share + Q4 TM2 + HC TM2): same passes, rc=0.
* CLI stdout byte-identical (md5 `19358a84…`) across `hc,ple,conv`,
  `hc,ple,conv,share` (twice) and `full-exact`, plus the previous `fin` /
  `fintm2` cells.

### Performance (GPU coarse profile, artifact `share-*.log`)

| stage (run total, ms) | per-row shared | batched shared | Δ |
|---|---:|---:|---:|
| `batch_moe_shared_gate_up` | 3.110 (96 marks) | 1.923 / 1.917 (48) | −1.19 |
| `batch_moe_shared_down` | 1.632 | 1.269 / 1.252 | −0.36 |
| `vf_moe` | 45.405 | 43.408 / 43.375 | **−2.0** |
| verify GPU total | 123.188 | 121.301 / 122.153 | −1.0…−1.9 |
| verify GPU total (`full-exact`) | — | **116.676** | — |

The shared expert per band is halved (one gate/up + one down for M rows
instead of M each); repeats within 0.7%.  The `batch_moe_shared_total`
marker count changes with the split (48 vs 96) and is not comparable across
tiers; `vf_moe` and TOTAL are.

## 2c. Q5_K x Q8_K TM=2 — GDN frontend (QKV/control)

Same protocol.  The GDN frontend batch (one `attn_qkv`, one `attn_gate`,
`ssm_alpha`, `ssm_beta` per recurrent layer) re-dispatched the production
rows4 packed-activation + packed-weight-word kernel with `grid.y = n_tok`,
reading the same weights twice at M=2.

| Piece | Location |
|---|---|
| Dedicated shader (4 rows/WG, 2 tokens, one qh/qs word load per lane) | `vulkan/shaders/vk_matvec_q5_k_q8_k_tm2.comp` → `vk_matvec_q5_k_q8_k_tm2_spv` |
| Dispatch | `ds4_vulkan.c: q5_k_q8_k_impl(..., tm2_allowed)`; TM=2 only at `n_tok == 2` while the packed-weight-word contract is active |
| GDN entry | `ds4_gpu_matmul_q5_k_q8_k_tm2_tensor()` (`ds4_gpu.h`), reached through `qwen_vulkan_gdn_matvec_tensor_prequant_tm2` from `qwen_vulkan_gdn_frontend_batch(..., tm2_allowed=true)` (band only; prefill passes false) |
| Env switch | `DS4_QWEN_Q5_TM2=1`; inert otherwise |
| Test differential | new isolated `phase6b m2 conv` (policy 8) plus the existing `conv` prim at M=5; all m2 differentials include conv |

The shader is a verbatim copy of the promoted packed-act/q5w per-row
arithmetic (qh/qs word assembly, per-block clustered reduction in sublane 0)
with the token loop and the hoisted weight words.

### Exactness

* `q5-tm2-qual.log` (Q5 only): banner active, `prim=conv` (M=5) pass,
  `m2 conv` / `m2 share` / `m2 hc` / `m2 head-exact` all pass,
  `qualified=0x3d`, rc=0, zero FAIL, target-only invariance 0.
* CLI stdout byte-identical (md5 `19358a84…`) across `hc,ple,conv,share`
  off/on/repeat and `full-exact` with all three TM=2 switches.

### Performance (GPU coarse profile, artifact `q5-*.log`)

| stage (run total, ms) | Q5 TM off | Q5 TM on | Δ |
|---|---:|---:|---:|
| `batch_gdn_qkv_projection` | 14.178 | 10.102 / 10.079 | **−4.08 (−29%)** |
| `batch_gdn_control_attn_gate_q5_q8` | 7.012 | 4.451 / 4.405 | **−2.58 (−37%)** |
| `batch_gdn_control_projection` | 8.153 | 5.611 / 5.563 | −2.55 |
| `vf_dense1` | 29.832 | 23.146 / 23.066 | **−6.7 (−22%)** |
| verify GPU total | 121.238 | 116.333 / 114.700 | **−5.7 (mean)** |
| verify GPU total (`full-exact`, all TM=2) | — | **109.836** | — |

The one Q6_K `attn_gate` layer stays on its F32 kernel (~1.13 ms, unchanged);
it is not worth a separate F32 TM=2 tile under the hard-stop rule.

## 2d. Q6_K x Q8_K TM=2 + deferred ssm_out (P1.3)

Same protocol.  The band's per-row recurrence call fused the decode
recurrence and the ssm_out Q6_K [6144→2560] GEMV; the `(1,t)` shape forced
M separate weight streams.  Now the recurrence advances each row exactly as
before but the **ssm_out projection is deferred**: one small-M GEMV chain
for the whole band.

| Piece | Location |
|---|---|
| Dedicated shader (4 rows/WG, 2 tokens, one ql/qh word load per lane) | `vulkan/shaders/vk_matvec_q6_k_q8_k_tm2.comp` → `vk_matvec_q6_k_q8_k_tm2_spv` |
| Dispatch | `ds4_vulkan.c: q6_k_q8_k_impl(..., tm2_allowed)`; TM=2 only at `n_tok == 2` on the direct-activation contract |
| GDN entry | `ds4_gpu_matmul_q6_k_q8_k_tm2_tensor()` reached from the Q6 branch of `qwen_vulkan_gdn_matvec_tensor_ex` when `tm2_allowed` |
| Deferral | `qwen_vulkan_gdn_recurrence_batch(..., bool defer_ssm_out)` skips the per-row projection; band calls `qwen_vulkan_gdn_ssm_out_batch()` after the row loop |
| Env switches | `DS4_QWEN_GDN_SSM_OUT_BATCH=1` (deferral) and `DS4_QWEN_Q6_TM2=1` (kernel); single-node band only |
| Test differential | existing isolated `phase6b m2 conv` (plus `conv` at M=5); with both envs it exercises the deferred batched projection |

The shader copies the production direct2 arithmetic (native 210-byte Q6
blocks, bsum-folded `q-32` adjustment, per-block clustered reduction) with
the token loop and hoisted ql/qh/scale words.

### Exactness

* `q6ssm-qual.log`: both banners active, `prim=conv` (M=5) pass, all m2
  differentials (`head-exact`, `hc`, `share`, `conv`) pass bit-exactly,
  `qualified=0x3d`, rc=0, zero FAIL, target-only invariance 0.
* CLI stdout byte-identical (md5 `19358a84…`) for `full-exact` off/on/repeat.

### Performance (GPU coarse profile, `full-exact` + all four switches)

| stage (run total, ms) | per-row ssm_out | deferred + Q6 TM=2 | Δ |
|---|---:|---:|---:|
| `batch_gdn_recurrence` | 18.215 | 5.944 / 6.012 | −12.3 |
| `batch_gdn_ssm_out` (new) | — | 5.800 / 5.856 | +5.8 |
| `vf_attn` | 33.034 | 26.438 / 26.678 | **−6.5** |
| verify GPU total | 110.040 | **103.317 / 103.722** | **−6.5** |

Repeats within 0.4%.  The ssm_out weight stream is halved and only one
dispatch chain runs per layer instead of one per row.

## 2e. QSA frontend projection pre-pass (audit P4, first step)

Same protocol.  The band's full-attention layers called the per-row QSA node,
which re-ran the five frontend projections (attn_q, attn_k, attn_v, indexer
q/k) for every row.  The band now runs them once for the whole band and the
per-row node only executes split/norm/RoPE, cache writes, selector and
attention.

| Piece | Location |
|---|---|
| Pre-pass | `qwen_vulkan_qsa_proj_batch()` (ds4.c): one shared Q8_K activation + five `qwen_vulkan_gdn_matvec_tensor_prequant_tm2` calls into the existing `batch_qsa_*` buffers |
| Per-row consumption | `qwen_vulkan_full_attention_device(..., const qwen_qsa_precomputed *pre)`: skips the five projections and copies the precomputed rows into the canonical per-row buffers; `NULL` = unchanged behavior |
| Row views | band builds row views of `batch_qsa_full_q_proj/k/v/index_q/index_k` and frees them after the call |
| Env switch | `DS4_QWEN_QSA_PROJ_BATCH=1`, under the existing `conv` policy bit; single-node band only |
| Test differential | isolated `phase6b m2 conv` plus the other m2 differentials that include conv; `prim=conv` at M=5 also runs the pre-pass (n_tok=5 path) |

The real QSA weight types are `Q5_K, Q6_K, Q6_K, BF16, BF16`; the pre-pass
accepts every `qwen_vulkan_gdn_matvec_type_supported` type, so only attn_q
gets the Q5_K TM=2 tile while the Q6/BF16 projections are simply batched
(per-row arithmetic preserved, still bit-exact).

### Exactness

* `qsa2-qual.log`: pre-pass banner active, `prim=conv` (M=5) pass, all four
  m2 differentials bit-exact, `qualified=0x3d`, rc=0, zero FAIL.
* CLI stdout byte-identical (md5 `19358a84…`) for `full-exact` with all five
  switches off/on/repeat.

### Performance (`full-exact` + all switches)

| stage (run total, ms) | QSA pre-pass off | on | Δ |
|---|---:|---:|---:|
| `batch_qsa_proj` (child marker) | 8.558 | 0.374 / 0.373 | projections moved to the pre-pass |
| `batch_qsa_indexer` | 1.204 | 0.242 / 0.243 | remainder only |
| `vf_attn` | 26.561 | 23.433 / 23.327 | **−3.2** |
| verify GPU total | 103.510 | **100.304 / 100.969** | **−2.9 (mean)** |

## 2f. QSA output projection deferred to the band (P4 continuation)

Same protocol.  The per-row attention node still gates the attention output
(`sigmoid_mul`), but the Q5_K [6144→2560] output projection is deferred: each
row stages its gated 6144-wide vector into `batch_qsa_gated_gpu` and one
batched projection runs after the row loop (TM=2 when active).

| Piece | Location |
|---|---|
| Staging | `qwen_vulkan_full_attention_device(..., uint32_t defer_out_row)`: `UINT32_MAX` = unchanged; otherwise copies `attn_gated_gpu` to the band buffer row and skips the projection/checksum |
| Batched projection | band calls `qwen_vulkan_gdn_matvec_tensor_prequant_tm2(batch_gdn_block_out_gpu, attn_output, batch_qsa_gated_gpu, n_tokens, ...)` after the loop |
| Env switch | `DS4_QWEN_QSA_OUT_BATCH=1` under the `conv` policy; single-node band only |
| Test differential | `prim=conv` (M=5) and `phase6b m2 conv` with the switch on |

### Exactness

* `qsaout-qual.log` (both QSA switches + all TM=2): every m2 differential
  bit-exact, `prim=conv` pass, `qualified=0x3d`, rc=0, zero FAIL.
* CLI stdout byte-identical (md5 `19358a84…`) across all five cells
  (base / proj / out / both / repeat).

### Performance (all switches; artifact `qo-*.log`)

| stage (run total, ms) | base | proj only | out only | both | both repeat |
|---|---:|---:|---:|---:|---:|
| `batch_qsa_out` | 2.610 | 2.631 | 0.065 | 0.061 | 0.061 |
| `vf_attn` | 26.502 | 23.378 | 25.773 | 22.699 | 22.510 |
| verify GPU total | 104.358 | 100.375 | 102.663 | **100.134** | **99.485** |

## 2g. MoE router pre-pass — measured negative (recorded, opt-in kept)

The routed MoE is the exact-M=1 floor except its **router**, a plain F32
[2560→512] projection that the band re-ran per row
(`batch_moe_m1_router` 4.6 ms).  The production `vk_matvec_f32_rows4` kernel
already owns four token rows per workgroup with an LDS weight tile, so one
band dispatch at n_tok==2 should read the 5.24 MB router weights once.

Implemented as `DS4_QWEN_MOE_ROUTER_BATCH=1` under the `share` branch:
`qwen_moe_tensor_impl(..., pre_router_logits)` consumes a row view of
`batch_moe_logits_gpu`; the caller owns the view and the release is guarded.
The path is **bit-exact** (`router-qual.log`: pre-pass banner, all m2
differentials pass, `qualified=0x3d`, rc=0).

But the A/B (`rb-*.log`) shows no repeatable saving:

| stage | per-row | pre-pass |
|---|---:|---:|
| `batch_moe_m1_router` | 4.644 / 4.616 (96) | 0.004 (96) |
| `batch_moe_router_pre` (new) | — | 4.412 / 4.417 (48) |
| `vf_moe` | 43.590 | 43.495 / 43.378 |
| verify GPU total | 99.565 | 100.467 / 99.284 |

Per-row dispatches already run at ~110 GB/s (0.048 ms each) and the shared
LDS tile version is slower per byte (0.092 ms for the same work), i.e. the
per-row path is already at memory bandwidth with L2 serving the second row.
Per the hard-stop rule the family is recorded and **left opt-in/inert**; it
should not be enabled in the promoted policy.

## 2h. Q6_K x F32 TM=2 — marginal (recorded)

Last kernel of the sequence: `vk_matvec_q6_k_f32_tm2.comp` (copy of
`vk_matvec_q6_k_rows4` with the token loop and the ql/qh/scales block loaded
once), explicit entry `ds4_gpu_matmul_q6_k_f32_tm2_tensor`, env
`DS4_QWEN_Q6_F32_TM2`; reached through the new Q6 F32 branch of
`qwen_vulkan_gdn_matvec_tensor_ex` when `tm2_allowed` (QSA attn_k/v and the
single GDN Q6 gate layer).

Bit-exact (`q6f32-qual.log`: banner active, all m2 differentials pass,
`prim=conv`/`prim=share-exact` pass, rc=0) but the A/B shows only a
marginal saving:

| stage | off | on |
|---|---:|---:|
| `batch_gdn_control_attn_gate_q6_f32` | 1.142 | 1.001 / 1.016 |
| `vf_dense1` | 21.569 | 21.274 / 21.321 |
| `batch_qsa_proj_pre` | 5.852 | 5.941 / 5.894 |
| verify GPU total | 99.559 | 99.443 / 99.325 |

The 512-out QSA k/v projections are too small to matter and the Q6 gate is
not weight-bound.  Recorded per the hard-stop rule; kept opt-in/inert.  The
BF16 indexer TM=2 was not attempted (same expected magnitude).

## 2i. PLE reader: btrfs extent decompression found and parallelized

The audit's host profile showed `vf_pleprep` at 3.7 ms/cycle; the current runs
showed **9–15 ms** on many windows.  Root cause: the PLE table is a 26.8 GiB
IQ4_NL tensor read with one `pread` per selected row, and the model lives on
**btrfs with zstd:1 compression** — every cold row read decompresses the
containing 128 KB extent (~1–2 ms).  The band selects 32 scattered rows per
window, so a cold window decompressed ~4 MB of extents.

Fix: `qwen_ple_read_rows_direct` forced one thread for `n_rows < 256`; it now
uses the same bounded worker pool for small batches (`n_rows >= 4` → up to
`DS4_QWEN_PLE_READER_THREADS`, default 8).  Each thread writes disjoint rows;
values are unchanged.

| metric | 1 thread (old) | 8 threads |
|---|---:|---:|
| `vf_pleprep` avg (18 windows) | 9.16 ms | **5.56 / 5.68 ms** |
| cycle total avg | 132.7 ms | 129.7 / 129.8 ms |
| generation | 13.40 t/s | **13.70 / 13.69 t/s** |
| prefill | 31.5 t/s | 34.7 / 34.5 t/s |

Stdout byte-identical (md5 `19358a84…`).  More threads (16/32) do not help.

### Follow-up experiments (recorded negatives)

* **Uncompressed sidecar** (`DS4_QWEN_PLE_SIDECAR=<path>`, copies the 26.8 GiB
table once to a `FS_NOCOMP_FL` btrfs file): built and verified (flag `m`),
but cold-window staging stayed ~8.5 ms — the bottleneck is **btrfs random
4K read latency** (~0.26 ms/read, poorly parallelized), not zstd
decompression.  The 28.8 GB file was removed after measurement.
* **`posix_fadvise(WILLNEED)` batch prefetch** before the preads (both model
and sidecar): neutral (~8.5 ms cold).
* So the residual PLE cost is a filesystem/random-I/O floor on this machine,
not a code defect.  The 1 → 8-thread change remains the win.

### End-to-end position (honest ON vs OFF)

All numbers above are **MTP ON** (K=1, M=2).  The verifier GPU tier dropped
from ~123 ms to ~99.5 ms, but the *cycle* (host included) is still:

| per cycle (MTP ON) | ms |
|---|---:|
| verify host wall (`verify_ms`, GPU ~99.5) | 112.1 |
| draft | 11.6 |
| repair | 2.8 |
| traced total | 129.7 |
| E[c] | 1.778 |
| => time/token | 73.0 ms (13.70 t/s) |

MTP-OFF is **14.76 t/s (67.75 ms/token)**; MTP ON is therefore ≈0.93×.  The
+10% target needs ≤61.6 ms/token ≈ ≤109.5 ms/cycle: **≈20 ms/cycle still
missing**.  Known remaining debits: PLE random-I/O ~5.6, draft head Q8_0
(675 MB) ~7, verify host residual beyond PLE/GPU ~7.  The sidecar/prefetch
negatives close the PLE path; the next real lever is the **predictor head**
(compact/shortlist, audit P3) plus the verify host residual.

## 2j. Compact predictor head (shortlist) — draft −6.9 ms

The draft is dominated by its Q8_0 head [2560→248320] (675 MB).  A new
opt-in **compact head** (`DS4_QWEN_MTP_HEAD_TOPK=<n>`, tail of special ids
via `DS4_QWEN_MTP_HEAD_TAIL`, default 2048) copies the first n token rows
plus the tail into a device tensor once and maps the compact argmax back to
the original id.  The target verifier and the full-vocab policy are
untouched and default-OFF.

| Piece | Location |
|---|---|
| Q8_0 matvec over a device tensor | `ds4_gpu_matmul_q8_0_device_tensor()` (same kernel/geometry as the n_tok==1 baseline) |
| Lazy build + map | `qwen_mtp_head_compact_prepare()` (session), scratch `head_compact/n`, `head_map/n` |
| Draft argmax | `qwen_mtp_session_draft_ex` reads only n compact logits and maps the index |
| Test support | hook `ds4_test_session_mtp_head_map()`; oracle comparisons in `test_qwen_mtp_session.c` are map-aware |

### Measurements (N=128, coding fixture, full-exact + all switches)

| K | gen t/s | E[c] | draft_ms | verify_ms | ms/token |
|---|---:|---:|---:|---:|---:|
| full (248320) | 13.71 | 1.910 | 11.78 | 121.2 | 73.0 |
| 32768 | **14.22** | 1.882 | **4.85** | 121.3 | **70.3** |
| 47149 | 14.19 | 1.882 | 5.50 | 120.8 | 70.4 |
| 65536 | 14.10 | 1.882 | 6.54 | 120.8 | 70.9 |
| 131072 | 13.93 | 1.910 | 10.13 | 120.7 | 71.8 |

* **Stdout byte-identical (md5 `0ab348b77378…`) across all six cells**
  (full / 32k / 47149 / 65536 / 131072 / 47149 repeat): the target
  trajectory is preserved because the draft only proposes.
* Acceptance loss is tiny: E[c] 1.910 → 1.882 despite 4.5% of draft argmaxes
  falling outside K=32k..65k (measured `DS4_QWEN_MTP_HEAD_STATS`).
* Qualification: `head-qual5.log` (compact on) and `final-qual4.log`
  (default) both rc=0, zero FAIL, full phase6b/phase5 sweeps ok.

### End-to-end position after this work

MTP-ON best is now **14.22 t/s** vs OFF 14.76 t/s (0.96×, was 0.93×); the
+10% target needs ≤61.6 ms/token and we are at 70.3, i.e. **≈8.7 ms/token
(~16 ms/cycle) still missing**.  Remaining known debits: PLE random-I/O
~5.6 ms/cycle, draft residual after the head ~3.9 ms/cycle (MoE host
syncs/argmax), verify host/dispatch residual (3325 dispatches + 2845
barriers per window).

## 2k. P4.3 — real expert-ID histogram (uniform assumption falsified)

New env-gated diagnostic `DS4_QWEN_MTP_EXPERT_HIST=1`: the band reads the
device-selected routed IDs per row (readback-heavy, production build, not a
test hook), records `[cycle, layer, row, slot]` and dumps the aggregate at
exit (`expert-hist.log`).  Trajectory preserved: the N=64 histogram stdout is
an exact prefix of the N=128 reference.

Result over 1680 (cycle, layer) groups at M=2 (35 cycles × 48 layers):

| metric | measured | uniform model |
|---|---:|---:|
| selections | 33600 | 33600 |
| mean distinct experts per group | **16.355** | 19.805 |
| experts selected by both rows (m_e=2) | **6123** | ~336 |
| groups with any overlap | **1442 (85.8%)** | ~18% |
| max m_e | 2 | 2 |

The two adjacent candidate rows are strongly correlated (shared ngram /
context): **3.65 experts per layer are already duplicated**, 18× the uniform
estimate the earlier negative handoff used.  Implication: a routed-MoE
specialization that processes the `m_e=2` experts once for both rows can
amortize ~18% of the routed expert weight reads (routed family ≈33.8 ms/cycle
at M=2 → up to ~5-6 ms/cycle before kernel overhead); experts with `m_e=1`
must keep their M=1 kernel/order.  This is the audit P4 "specialize the exact
batch" step and the largest newly-identified verifier win.

## 2l. P3.1 — device-resident draft MoE reduction

Env `DS4_QWEN_MTP_MOE_DEVICE=1`.  New kernel `vk_mtp_moe_reduce.comp`
(`ds4_gpu_mtp_moe_reduce_tensor`): the host keeps the top-K weights and the
exact `1/(1+expf(-x))` shared gate, uploads them in `moe_wsg` (K+1 floats) and
one kernel produces `block_out` with the same per-element order.  The ten
expert readbacks, the host accumulation and the host->device write disappear;
the expert outputs are now rows of a stacked `exp_stack` tensor (views).

`moed-*.log` A/B (N=128, compact head K=47149, all switches, only
`DS4_QWEN_TRACE_MTP=1` — no profiler):

| cell | gen t/s | E[c] | draft_ms | verify_ms | cycle_ms |
|---|---:|---:|---:|---:|---:|
| off | 15.52 | 1.882 | 5.82 | 109.73 | 121.28 |
| on | 15.64 | 1.882 | 5.52 | 109.34 | 120.35 |
| on repeat | 15.62 | 1.882 | 5.29 | 109.68 | 120.48 |

Stdout byte-identical.  Qualification `moed-qual.log` (device MoE + compact
head + all kernels): rc=0, zero FAIL, predictor oracles within tolerance.

### Important measurement finding

These runs (no `DS4_QWEN_PROFILE`/`DS4_QWEN_GPU_PROFILE`) measure **15.5–15.6
t/s vs OFF 14.76 t/s = 1.05–1.06×**: MTP-ON is now a net win on the coding
fixture.  The profiler envs themselves cost ~10% (verify host wall 109.7 vs
121 with profiles), so earlier comparisons were conservative.  The +10%
target needs ≈16.2 t/s (61.6 ms/token); the current clean cycle is ≈64.0
ms/token → **≈2.4 ms/token (~4.5 ms/cycle) remain**.

## 3. Transient harness flake (recorded, not a kernel defect)

`tm2-hc-q4-qual.log` (first combined run) failed the pre-TM2 `target-only
invariance` check (`max_abs=1.1305244`, "target behavior changed") **before
any TM2 kernel was selected** (no TM2 banner in the log); a rerun
(`tm2-hc-q4-qual2.log`) passed with `max_abs=0`.  Across all preserved logs
this check is 0 in 9/10 runs.  It is a pre-existing flake in the
control-vs-predictor priming comparison, not attributable to the TM2
kernels; treat a single such failure as retry-required, and keep the log.

## 4. Budget

Audit K=1 +10% target: V ≤ 97.9 ms/cycle (verifier cycle cost, host
included).  GPU band: exact tier 123.2–125.2 → **99.3–100.3 ms** with the
opt-in switches, all bit-exact.  **Clean end-to-end (no profiler envs): MTP
ON 15.5–15.6 t/s vs OFF 14.76 t/s = 1.05–1.06×**; the profiler envs cost
~10% and made earlier comparisons conservative.  The +10% product target
needs ≈16.2 t/s (61.6 ms/token); the clean cycle is ≈64.0 ms/token, so
**≈2.4 ms/token (~4.5 ms/cycle) remain**.  Known remaining debits: PLE
random-I/O ~5.6 ms/cycle (filesystem floor on this btrfs), routed MoE
duplicates up to ~3–6 ms/cycle (P4.3b), P2 state copies ~2–5 ms/cycle,
draft residual ~5.3 ms and verify host/dispatch residual.

## 5. Next steps

1. P4.3b routed `m_e=2` compact rowlist + 2-row expert kernels (validated by
the histogram): best newly-identified verifier win.
2. P2 recurrence snapshots/banks: remove B0/B1 capture and restore copies.
3. P3.3/P3.4 and the PLE I/O floor.
4. P5 (TP-EP) intentionally out of scope this session.

## 6. Status vs the audit plan (P0–P5) — 2026-09-19

| Plan item | Status |
|---|---|
| P0.1 three explicit modes OFF/teacher-only/ON | 🔶 `DS4_MTP_SPEC_DISABLE` only; pure-OFF control not reworked |
| P0.2 authority counters / monotonic cycle id | ❌ single-node traces still print `cycle=0` |
| P0.3 capture real M=2..5 inputs, same-input A/B | ✅ phase6b captures, A/B, HEAD_STATS |
| P0.4 `verify_effective_policy` + per-family/shape counters | 🔶 family GPU/host profiles done; explicit effective-policy field absent |
| P0.5 GPU/wall closed per family | ✅ ongoing (`vf_*`, family JSON, per-run logs) |
| P1.1 separate shared from routed | ✅ §2b (`share` policy, m2 share) |
| P1.2 Q5/Q6 TM=2/4 + tail for M=3..5 | 🔶 TM=2 only (Q5 frontend, Q6 ssm_out); no TM=4/tail, M≥3 per-token |
| P1.3 ssm_out out of the per-row recurrence | ✅ §2d |
| P1.4 Q8 multi-token HC down/up + shared down | 🔶 HC down/up TM=2 ✅; shared down still generic per-token at n_tok=2 |
| P1.5 head multi-token + GPU top1 | ✅ TM=2 head (§2) + per-row GPU argmax |
| P1.6 compare vs M GEMVs at real size | ✅ per-family A/Bs |
| P2 direct recurrence snapshots + selectable banks | ❌ not started (no B1..BM outputs, no bank-by-index); estimated 2–5 ms/cycle of state-copy traffic (B0+B1 captures + restore ≈324 MB/cycle) |
| P3.1 device-resident draft router/reduction/argmax | 🔶 reduction done (§2l, −0.4 ms draft); router top-K and draft argmax still host |
| P3.2 compact/shortlist head | ✅ §2j |
| P3.3 requantized head alternative | ❌ (Q6_K/Q4_K compact head ≈0.3–0.5 ms more; not implemented) |
| P3.4 batched teacher forcing (prime/repair, no head) | ❌ (prime already records in one CB; batching needs a multi-token predictor step) |
| P4.1 QSA projections in band | ✅ §2e/2f |
| P4.2 selector/attention sharing evaluation | 🔶 attention/selector stay per-position; read sharing not evaluated |
| P4.3 real expert histogram / first difference | ✅ §2k: measured 3.65 shared experts/layer at M=2 (18× uniform); routed m_e=2 specialization is the next implementation step |
| P4.3b routed m_e=2 specialization | ❌ not implemented — needs compact rowlists + 2-row expert kernels per IQ format; potential ~3–6 ms/cycle |
| P5 EP integration + K-depth policy | ❌ excluded this session by instruction |

Bottom line: the dense verifier families (P1/P4 projections) and the
predictor head (P3.2) are done and bit-exact, but **P2, P3.1/3.3/3.4, P4.3
and P5 are untouched**, and the product goal (+10% over OFF) is not reached
yet (best 14.22 t/s vs 14.76 OFF).

## 7. Artifacts and hashes

Artifact dir `docs/audits/artifacts/qwen-mtp-performance-20260917/`:
`q4tm2-resume.{log,stdout}` + `q4tm2-resume-snap.txt*`, `tm2-qual4.{log}` +
`tm2-qual4-snap.txt*`, `hc-tm2-qual.{log}`, `tm2-hc-q4-qual{,2}.log` +
snapshots, `hc-{hcbase,hctm2,hctm2b,fin,fintm2}.{log,stdout}`,
`hc-tm2-perf.{log}` + `hc-tm2-perf-snap.txt*`, `share-qual.{log}`,
`share-tm2-qual.{log}`, `share-{sbase,sshare,sshare2,sfull}.{log,stdout}`,
`share-perf.{log}` + `share-perf-snap.txt*`, `q5-tm2-qual.{log}`,
`q5-{q5base,q5tm2,q5tm2b,q5all}.{log,stdout}`, `q5-perf.{log}` +
`q5-perf-snap.txt*`, `q6ssm-qual.{log}`, `q6-{q6base,q6ssm,q6ssmb}.{log,stdout}`,
`q6-perf.{log}` + `q6-perf-snap.txt*`, `all-tm2-qual.{log}`,
`final-tm2-qual.{log}` + `final-tm2-qual-snap.txt*` (all four TM=2 kernels
+ share + deferred ssm_out in one run: four banners, every m2 differential
bit-exact, `qualified=0x3d`, rc=0), `qsa-qual.{log}`, `qsa2-qual.{log}`,
`qsa-{qsabase,qsa,qsab}.{log,stdout}`, `qsa2-perf.{log}` +
`qsa2-perf-snap.txt*`, `qsaout-qual.{log}`, `qo-{qobase,qopre,qoout,qoall,qoallb}.{log,stdout}`,
`qsaout-perf.{log}` + `qsaout-perf-snap.txt*`, `router-qual.{log}`,
`rb-{rbase,rpre,rpreb}.{log,stdout}`, `router-perf.{log}` +
`router-perf-snap.txt*`, `canonical-qual.{log}` + snapshot,
`final-{a,b}.{log,stdout}` + `final-perf.{log}`,
`q6f32-qual.{log}`, `f32-{f32base,f32tm2,f32tm2b}.{log,stdout}`,
`q6f32-perf.{log}` + `q6f32-perf-snap.txt*`, `ple-{t1,t8,t8b}.{log,stdout}`,
`ple-perf.{log}` + `ple-perf-snap.txt*`, `final-qual2.{log}`,
`final-qual3.{log}` + snapshot, sidecar/fadvise experiment logs in
`/tmp/sc{,2,3}.log` (sidecar file removed after the neutral result; the
`DS4_QWEN_PLE_SIDECAR` path stays opt-in), `topk-perf.{log}` +
`topk-perf-snap.txt*`, `tk-{full,k32768,k47149,k47149b,k65536,k131072}.{log,stdout}`,
`head-qual{,2,3,4,5}.log` + snapshots, `final-qual4.{log}` + snapshot,
`expert-hist.{log,stdout}` (P4.3), `moed-{off,on,onb}.{log,stdout}`,
`moed-perf.{log}` + snapshot, `moed-qual.{log}` + snapshot.

| Item | SHA256 (first 16) |
|---|---|
| `ds4` | `6885b11beba9040c` |
| `tests/test_qwen_mtp_session` | `de62536f1389fb31` |
| `ds4.c` | `5a2110e20e7c6302` |
| `ds4_vulkan.c` | `3453acc9ceb80d17` |
| `ds4_gpu.h` | `1b921232ac4e3607` |
| `vk_mtp_moe_reduce.comp` | (new; see gen_spv output) |
| `tests/test_qwen_mtp_session.c` | `03c5dbba017023ee` |
| `ds4_vulkan.c` | `aaf266fa42c733c5` |
| `ds4_gpu.h` | `255192467ddb1b63` |
| `tests/test_qwen_mtp_session.c` (unchanged) | `4ff9fb32056d4ed9` |
| `vk_matvec_q6_k_f32_tm2.comp` | `26f47ceb4290ae78` |
| `vk_matvec_q6_k_q8_k_tm2.comp` (unchanged) | `4d4cf91132ac1433` |
| `vk_matvec_q8_0_tm2.comp` (unchanged) | `f0572fe9b7aa6e56` |

Reproduce the A/B:

```bash
M=/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf
MTP=/home/terminator/ai_models/Qwen3.8-Flash-Next/mtp-Qwen3.8-Flash-Next-Q8_0.gguf
P=docs/handoffs/artifacts/qwen-mtp-phase8-20260917/prompt-ipv4.txt
export DS4_QWEN_MTP_FILE="$MTP"
DS4_QWEN_MTP_VERIFY_BATCHED=head-exact DS4_QWEN_Q4_TM2=1 DS4_QWEN_HC_TM2=1 \
DS4_QWEN_PROFILE=1 DS4_QWEN_GPU_PROFILE=1 DS4_QWEN_TRACE_MTP=1 \
  ./ds4 --vulkan --raw -m "$M" --prompt-file "$P" -c 4096 -n 32 \
    --temp 0 --seed 42 --mtp "$MTP" --qwen-mtp-internal \
    --qwen-mtp-k 1 --mtp-draft 2
```
