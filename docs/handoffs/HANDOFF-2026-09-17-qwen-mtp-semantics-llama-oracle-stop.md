# HANDOFF — Qwen MTP semantic-truth investigation: llama.cpp oracle STOP (2026-09-17)

Phase 8 remains **PAUSED**.  This document is the STOP report required by the
task: the locally installed llama.cpp **cannot run the required target + MTP
artifact combination** in either of its supported invocation modes, so the
token-by-token truth harness could not be built and no ds4 semantic change was
made.  No internet access was used, llama.cpp was not updated, no alternative
drafter was substituted, and no ds4 source was touched.

## 0. Executive result

* Target tokenization matches ds4 exactly (token IDs verified), so a truth
  harness was methodologically feasible.
* `llama-server ... -md <mtp.gguf> --spec-type draft-mtp` fails loading the
  compact MTP head: `check_tensor_dims: tensor 'output_hc_norm.weight' not
  found` → `common_speculative_init_result: failed to load draft model`.
* `llama-server ... --spec-type draft-mtp` (no `-md`, the documented "MTP
  heads from the main model" mode) fails at context creation:
  `context type MTP requested but model doesn't contain MTP layers` →
  `failed to create MTP context`.
* Root cause: the `qwen4exp` model loader in this llama.cpp revision does not
  bind NextN/MTP tensors at all (`src/models/qwen4exp.cpp` contains **zero**
  `nextn` references and no `mtp_only`/`load_mtp` handling), while the ds4
  target GGUF ships without the MTP block and the MTP head is a separate
  compact file.  Other architectures implement the required MTP-only loader
  path (deepseek4, qwen35, glm4-moe, …), qwen4exp does not.

## 1. Frozen llama.cpp reference

| Item | Value |
|---|---|
| Tree | `/home/terminator/llama.cpp` (newest of the three local trees; `llama.cpp_old` b9857 and `IA/llama.cpp` b9899 predate the qwen4exp arch) |
| Commit | `159b741427337a2e9a58b08121001545d66b5825` |
| Describe | `b10766-8-g159b74142` |
| Binary | `/home/terminator/llama.cpp/build/bin/llama-server` / `llama-cli`, version `0.3.0-dev (build 10774, commit 159b74142)`, GNU 16.1.1 |
| Runtime | `LD_LIBRARY_PATH=/home/terminator/llama.cpp/build/bin` |
| Local modifications | `common/sampling.cpp` (DS4TRACE sampled-token log), `ggml/include/ggml-vulkan.h` + `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (Vulkan diagnostic counters), `src/llama-context.cpp` (DS4TRACE graph/dispatch dump), untracked `tools/qwen-vulkan-bench.sh`.  None of these touch MTP semantics. |
| Interfaces inspected | `--spec-type draft-mtp`, `--spec-draft-model/-md`, `--spec-draft-n-max`, `--spec-draft-ngl`; `docs/speculative.md`; `common/speculative.cpp` (MTP impl, `SPC_DBG`/`SPC_TRC`); `examples/speculative-simple/README.md` |
| Relevant local observability | `-v` enables `SPC_DBG` per-step draft candidates (top-3 with probabilities); `common_speculative_print_stats` prints #drafts/#accepted/mean-accept/acc-rate-per-pos (called by the server on shutdown) |

## 2. Artifacts used

* Target: `/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf`
  (parts 1/2/3 = 10,946,624 / 49,979,779,296 / 28,878,402,944 bytes; frozen
  baseline hashes `a4f3b21e…`, `2e3bf1ee…`, `ec8c1067…`).  Metadata:
  `qwen4exp.block_count=48`, **no `nextn_predict_layers` key**, tensor list
  ends at `blk.47.*` — the MTP block is not present.
* Predictor: `/home/terminator/ai_models/Qwen3.8-Flash-Next/mtp-Qwen3.8-Flash-Next-Q8_0.gguf`
  (4,137,429,120 bytes, SHA256 `cd87e5d1a4dadaeed63e35929f3b2f28d13e081b4cd32e00f2835095ec09351e`).
  Metadata: `qwen4exp.block_count=49`, `nextn_predict_layers=1`; 34 tensors =
  `output.weight`, `token_embd.weight`, `blk.48.{attn_*,ffn_*,hc_*,indexer.*}`
  and `blk.48.nextn.{eh_proj,enorm,hnorm,hc_head_norm,hc_head_down,hc_head_up}`.
  This is the self-contained head that does not share target layers.
* Tokenizer control (`tokenization-check.txt`): the probe prompt tokenizes to
  `[9930, 369, 279, 12515, 6105, 30, 21134, 303, 799, 11316, 13]` in **both**
  ds4 (`--dump-tokens`) and llama.cpp (`llama-tokenize --ids`).  Primary
  evidence is token IDs, as required.

## 3. llama.cpp baseline acceptance result

**Not obtainable — the combination is unsupported by this build.**  Both
supported modes were attempted (CPU-only, no GPU/driver risk):

```
llama-server -m <target> -md <mtp.gguf> --spec-type draft-mtp --spec-draft-n-max 4 \
  -ngl 0 -ngld 0 -c 4096 -b 512 -ub 512 --host 127.0.0.1 --port 8081 -v
```
→ target loads; draft load fails:
```
E llama_model_load: error loading model: check_tensor_dims: tensor 'output_hc_norm.weight' not found
E common_speculative_init_result: failed to load draft model, '…/mtp-Qwen3.8-Flash-Next-Q8_0.gguf'
E srv load_model: failed to load draft model
```

```
llama-server -m <target> --spec-type draft-mtp --spec-draft-n-max 4 \
  -ngl 0 -c 512 -b 512 -ub 512 --host 127.0.0.1 --port 8082 -v
```
→ target loads; MTP context creation fails:
```
W llama_init_from_model: context type MTP requested but model doesn't contain MTP layers
E common_speculative_init_result: failed to create MTP context
```

No draft proposals, no acceptance, no statistics exist to report.

## 4. Truth table / first divergence

Not produced.  With the oracle unable to load the predictor there is no
llama.cpp draft-1 candidate stream to align against ds4's.  Item 4 (truth
table) and item 5 (first divergence) are **N/A by oracle unavailability**, not
by a found semantic mismatch.

## 5. Root cause (evidence-based)

1. `src/models/qwen4exp.cpp` has **0** occurrences of `nextn` (and 0 of
   `mtp_only`): its loader creates the model-level
   `hc_head_norm/hc_head_down/hc_head_up` and all 48 trunk layers with the
   **required** flag, and never creates any `blk.%d.nextn.*` bindings.  It
   therefore cannot load a compact MTP-only file, nor bind an in-model MTP
   block.
2. The target GGUF contains no MTP layer tensors and no
   `nextn_predict_layers` metadata, so llama.cpp's explicit check
   (`src/llama-context.cpp:3826`, `ctx_type == MTP && n_layer_nextn == 0`)
   rejects the in-model mode.
3. Other architectures already implement exactly the missing path, e.g.
   `src/models/deepseek4.cpp:96-111`:
   `mtp_only = n_layer_nextn > 0 && !blk.0.attn_norm`, trunk tensors become
   `TENSOR_NOT_REQUIRED`, and `mtp_flags = ml.load_mtp ? 0 : TENSOR_SKIP`.
   `qwen35.cpp`, `qwen35moe.cpp`, `qwen3next.cpp`, `glm4-moe.cpp` and others
   have the same pattern.  qwen4exp does not.
4. Consequence: no invocation of this llama.cpp build can load the required
   Q8_0 MTP head.  A merged target+MTP GGUF would not help either, because the
   qwen4exp loader never creates the `nextn` tensor bindings at all.

## 6. Minimal ds4 fix

**None.**  The failure is entirely on the oracle side; no ds4 semantic
conclusion (and therefore no fix) is justified by an oracle that cannot run.
The earlier warning stands: ds4 CPU == ds4 Vulkan is not semantic proof, and
the zero-acceptance question remains open.

## 7. Post-fix acceptance / regression status

* Post-fix acceptance: N/A (no fix, no oracle run).
* Regression status: **zero ds4 source changes** were made during this
  investigation.  The phase-7b state and its green tests from
  `HANDOFF-2026-09-17-qwen-mtp-phase7b-ep-verifier.md` are untouched.

## 8. Recommendation

**Phase 8 performance testing may NOT resume.**  Unblock paths, in order:

1. Provide a llama.cpp revision/build whose `qwen4exp` model loader binds
   NextN/MTP tensors and supports the compact MTP-head draft file (the same
   support other archs already have).  Then rerun this exact investigation
   (SAME target, SAME Q8_0 head, temp 0, seed 42, token-ID control).
2. Only if explicitly authorized: apply an **oracle-only** loader patch in a
   separate llama.cpp worktree, mirroring the existing deepseek4 `mtp_only` +
   `load_mtp` pattern for qwen4exp (loader plumbing only; **no MTP math or
   semantics changes**).  This is the smallest unblock, but it must be treated
   as enabling the oracle, not as changing it, and the patch must be reviewed
   against the upstream pattern.
3. Do **not**: substitute another drafter/speculative method, merge artifacts
   as a shortcut, or resume optimizations based on ds4-internal agreement.

## 9. Evidence files

`docs/handoffs/artifacts/qwen-mtp-semantics-20260917/`:

* `prompt-ipv4.txt` — fixed prompt.
* `tokenization-check.txt` — ds4 vs llama.cpp identical token IDs.
* `llama-mtp-with-md.log` — full `-md` failure log.
* `llama-mtp-no-md.log` — full in-model MTP failure log.
* `evidence-qwen4exp-llama-mtp.txt` — commit/build, local mods, loader gaps,
  `nextn`/`mtp_only` counts, deepseek4 contrast, exact error lines.
* `llama-mtp-baseline-snap.txt` + `.postrun`, `.memlog` — guard snapshot of the
  first attempt (CPU-only; memory stayed safe: leader GTT 46 GiB mainly from
  prior state, MemAvailable min 39.9 GiB, no new GPU faults).
