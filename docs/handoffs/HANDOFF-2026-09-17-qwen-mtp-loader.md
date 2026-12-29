# HANDOFF — Qwen MTP Phase 0+1 (freeze/inventory + loader), 2026-09-17

Executed plan: `plan_mtp.md` (§1–§2 contract; §11 phases 0 and 1). This is a
loader-only change on top of the frozen pre-MTP baseline. No GPU compute,
no target placement/quantization change, no runtime MTP path.

## 0. Baseline preservation

Pre-change audited worktree hashes (plan §1) were re-verified before any
edit, including `ds4.c=e452b0f6…`, `ds4_vulkan.c=832fc29d…`,
`ds4_tp.c=04f7ce24…`, and `ds4.pre-mtp-baseline.bak=412b5f7a…`. The MTP
support GGUF was re-hashed and matches `cd87e5d1…`.

Post-phase hashes (this change):

| File | SHA256 |
|---|---|
| `ds4.c` | `93071efa3337ae945be86b1916082c1d48970bebe749ff23e97872b83e32e899` |
| `ds4.h` | `3474f288ddf015bc2fb23b37804ed3d66a5ce77422592d73007655b2c3b60f9e` |
| `ds4_cli.c` | `5c8dd958b8e6835117c43274dde4ea9286088d713bde1f40c08f29d14017ff34` |
| `ds4_help.c` | `bf090c081e94e487617ca3ffa78b6651c920c9570222da7e7ec703ea56412a27` |
| `Makefile` | `0ddecc25920bf135e4c4457c99da0820163cea114f26a3e40d5602fdf1f2a951` |
| `ds4` (Vulkan binary) | `3d23a2bed2e3e9d91c438967cb1b3f0374268c479e8e760a3720809b13b6d95b` |

The binary row was taken after the phase-2A oracle was linked in; the oracle
is inert in production builds (`DS4_TEST_HOOKS` only) but the hash is the
current worktree artifact.

Post-review deltas since the first handoff draft (same phase, no production
runtime surface):

* `qwen_mtp_support_candidate()` now requires `nextn_predict_layers != 0`
  instead of ignoring the fetched value (silences the `-Wunused-but-set`
  warning and refuses an explicit zero before binding).  A nonzero value
  other than 1 still reaches the binder and fails there with the precise
  `metadata qwen4exp.nextn_predict_layers=..., expected 1` message.
* `tests/test_qwen_mtp_loader.c` gained the `nextn_predict_layers=2`
  rejection case (13 → 14 rejection/detection cases) and the phase-2A
  real-artifact oracle step (`ds4_test_qwen_mtp_ref_step`, declaration in
  `ds4.h`).
* `Makefile` hash moved with the phase-2 test target (below).

`ds4_vulkan.c` and `ds4_tp.c` are unchanged from the audited baseline.
`ds4_qwen4exp.c/.h` changed only when phase 2A added the MTP predictor
oracle; see `HANDOFF-2026-09-17-qwen-mtp-phase2-ref.md` for the current
hashes and the real fixed-input golden.

## 1. Phase 0 — freeze and inventory

Artifacts: `docs/handoffs/artifacts/qwen-mtp-phase0-20260917/`

* `mtp-inventory.txt` — `tests/qwen4exp_gguf_inventory --metadata --names`
  output: 34 tensors, 51 metadata entries, directory end 10,946,670,
  21 q8_0 / 11 f32 / 2 bf16.
* `mtp-tensor-manifest.json` — verified directory for later tests.
* `FREEZE.txt`, `plan-sha256.txt`.
* `tests/mtp_inventory_check.py` — strict independent reader of the GGUF
  header; checks every §2.1 scalar/array value, every §2.2 tensor
  name/dim/type/payload byte count, offset alignment/containment, total
  payload `4,126,482,432` bytes, data start `10,946,688`, and complete
  tokenizer identity (tokens/token_type/merges + scalars) against the
  target's first shard.  Result: PASS.

Note: GGUF tensor offsets are relative to the 32-byte-aligned data start;
the first plan draft treated them as absolute. The verifier encodes the
correct convention.

## 2. Phase 1 — loader implementation

### 2.1 Detection and binding (`ds4.c`)

* New `DS4_SUPPORT_QWEN_MTP` support kind plus name.
* `qwen_mtp_support_candidate()`: qwen4exp arch + `nextn_predict_layers`
  metadata + `blk.48.nextn.eh_proj/enorm`, `blk.48.attn_q`,
  `blk.48.ffn_gate_exps`, `token_embd.weight`, `output.weight`.
* `ds4_qwen_mtp_weights`: one field per required tensor; explicit predictor
  profile (`block_id=48`, `full_attention_interval=4`,
  `effective_compress_ratio=4`).
* `g_qwen_mtp_specs[34]`: exact §2.2 names, ndim, type and dims with
  `offsetof` field binding.
* `qwen_mtp_weights_bind()` rejects:
  * wrong architecture / missing nextn metadata (detection = none),
  * any metadata mismatch in the §2.1 table (scalars, `rope.dimension_sections`,
    `attention.compress_ratios` prefix `[0,0,0,4]×12` + zero tail),
  * unexpected tensor name, duplicate name, or any `blk.N` with N≠48,
  * wrong ndim/dims/quant type, misaligned `rel_offset`, payload byte mismatch,
    q8_0 input dimension not divisible by 32, span outside the file,
  * non-finite values in any F32 norm/router tensor.
* `qwen_mtp_compare_tokenizer()` compares tokens/token_type/merges arrays in
  place plus tokenizer scalars and `add_bos_token`; the support file must be
  token-identical to the target.
* The zero tail entry in `compress_ratios` is validated but never used to
  select a layer kind: `blk.48` is always QSA with its own indexer weights.

### 2.2 Engine wiring

* Qwen targets return early from `ds4_engine_open_internal`, so the
  predictor is bound by a dedicated `qwen_mtp_engine_bind()` called in the
  Qwen block (inspect and non-inspect).  The generic `--mtp` block is not
  reachable for Qwen and now only serves as the non-Qwen error path.
* TP policy: leader may load the predictor; worker prints
  "draft residency is leader-only" and does not open the file.
* Phase 1 is loader-only: a runnable engine with `--mtp` refuses with
  "Qwen MTP runtime is not implemented yet (loader phase)" instead of
  silently ignoring the flag.  `--inspect` remains the validation surface.
* `qwen_mtp_ready` is separate from `mtp_ready`, so no legacy MTP runtime
  path can activate from a validated predictor.  No session graph, cache or
  support-map allocation is created in this phase.
* `startup_support_span_bytes` accounts the mapped predictor when validated;
  `ds4_engine_close()` frees the binding.

### 2.3 CLI / options / help

* `--qwen-mtp-k 1|2|3|4` (`ds4_engine_options.qwen_mtp_k`): default 1 when
  `--mtp` selects a predictor; parse rejects out-of-range at exit code 2;
  `--qwen-mtp-k` without `--mtp` fails at startup.
* Help text documents that verify capacity is `K+1`.
* `--mtp PATH` remains the single activation switch; no flags were
  repurposed.

### 2.4 Build/test additions

* `tests/test_qwen_mtp_loader.c` + Makefile target `test-qwen-mtp-loader`:
  builds sparse synthetic support fixtures (4.14 GB apparent, ~KB real)
  through `ds4_test_qwen_mtp_probe()` compiled in the Vulkan object
  namespace with `DS4_TEST_HOOKS`.  Covers the positive binder inventory
  (34 tensors, 4,126,482,432 payload bytes), tokenizer identity and
  mismatch, and rejection of: wrong arch, missing nextn metadata, wrong
  `nextn_predict_layers` value, wrong block_count, nonzero compress tail,
  wrong rope sections, missing nextn tensor, wrong base dimension, wrong
  quant type, duplicate name, unexpected block id, misaligned offset, and
  non-finite F32.  With `DS4_QWEN_MTP_FILE`/`DS4_QWEN_MTP_TARGET` it
  validates the real artifact.
* `make vulkan-incremental`: same object namespace/flags as `make vulkan`
  without `-B`, for development iteration; the release path stays
  `make vulkan`.
* CPU `ds4_cpu_test_hooks.o` did not compile before this change (missing
  Vulkan-only symbols and `DS4_NO_GPU` struct fields).  Inert fallbacks for
  `qwen_tp_pack_release`, `qwen_vulkan_split_debug`,
  `qwen_vocab_split_trace_add` and the argmax exchange counters were added
  for non-Vulkan builds; the CPU hooks object still fails later on
  unrelated `ds4_qwen4exp_cpu_scratch`/`ds4_gpu_tensor_read` bit-rot, so the
  MTP test uses the Vulkan namespace instead of masking that.

## 3. Evidence (this machine, 2026-09-17)

```
$ python3 tests/mtp_inventory_check.py --target-shard <shard1> <mtp.gguf>
ok: tokenizer identity ...
ok: size=4137429120 directory_end=10946670 data_start=10946688 tensors=34 kv=51
ok: payload=4126482432 last_end=4137429120

$ ./ds4 --inspect --cpu -m <target shard1> --mtp <mtp.gguf>
qwen-mtp: block=48 tensors=34 payload=3.84 GiB ratio=4 K=1 M=2 tokenizer=identity
...
support binding: qwen mtp tensors=34 payload=3.84 GiB block=48 ratio=4

$ ./ds4 --inspect --cpu -m <target shard1> --mtp <mtp.gguf> --qwen-mtp-k 4
qwen-mtp: block=48 tensors=34 payload=3.84 GiB ratio=4 K=4 M=5 tokenizer=identity

$ ./ds4 --cpu -m <target shard1> --mtp <mtp.gguf> -p hi -n 1
ds4: Qwen MTP predictor loaded: ... (tensors=34 payload=3.84 GiB ratio=4 K=1 M=2)
ds4: Qwen MTP runtime is not implemented yet (loader phase); use --inspect ...
exit=1

$ ./ds4 --inspect --cpu -m <target shard1>            # no --mtp
(no qwen-mtp/support output; target-only inspect unchanged)

$ DS4_QWEN_MTP_FILE=... DS4_QWEN_MTP_TARGET=... ./tests/test_qwen_mtp_loader
qwen-mtp loader: sparse fixture binder ok (34 tensors, 3.84 GiB)
qwen-mtp loader: tokenizer identity and mismatch detection ok
qwen-mtp loader: real artifact ok (34 tensors, 4126482432 payload bytes)
qwen-mtp loader: ok
```

Rejection diagnostics (verbose child stderr) each hit the intended check:
block_count, compress_ratios[48], dimension_sections[0], missing
`blk.48.nextn.hnorm.weight`, embedding_length, attn_k type, duplicate
`hc_head_down`, `blk.47.attn_v` block id, misaligned `attn_k` offset,
non-finite `indexer.k_norm`.

## 4. Phase gate status

Phase 1 STOP/GO gate from plan §11:

* Load 34 tensors without changing target shape/weights — **pass**
  (`ds4_vulkan.c`/`ds4_tp.c`/`ds4_qwen4exp.*` untouched; target-only control
  run unchanged).
* Malformed cases fail explicitly — **pass** (13-case matrix).
* No MTP allocations when OFF — **pass** (no support open/bind without
  `--mtp`; no GPU support map in this phase).
* Startup/import time and allocation ledger — measured: full inspect run
  with real artifact ≈ 0.03 s wall (headers only; F32 finiteness and
  tokenizer comparison fault ≈ 6 MB + token tables), 3.84 GiB mapped
  predictor span reported separately from GTT.

Next dependency is Phase 2 (one draft step: residual capture, flattened
norm, e/h projection, own QSA/head, local Q8 experts).  Phase 1 deliberately
does **not** advertise `ds4_engine_mtp_draft_tokens() > 0` for the predictor,
so no existing caller can enter a half-built runtime.
