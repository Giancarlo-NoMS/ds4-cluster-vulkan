# qwen-qsa-consumer-differential-20260910 — raw evidence index

Same-contract differential for the Qwen4Exp M=1 QSA full-attention consumer:
ds4 `batch_qsa_consumer` (tiled compact BF16) vs native llama.cpp
`ggml_flash_attn_ext` at the exact QSA geometry.

Decision result: **GO** for a QSA consumer kernel campaign (see
`HANDOFF-2026-09-10-qwen-qsa-consumer-differential.md`).

## Session snapshots (pre-run protocol)

Per the new machine-safety protocol, every Vulkan run in this campaign was
preceded by a session snapshot produced by `scripts/vk-session-snapshot.sh`:

| file | run |
|---|---|
| `session-before-llama-qsa-truth.txt` | llama native QSA truth, first attempt |
| `session-before-llama-qsa-truth-rerun.txt` | llama native QSA truth after the FA layout fix |
| `session-before-llama-qsa-mask.txt` | llama masked FA variants |
| `session-before-ds4-ctx2048.txt` | ds4 ctx2048 profile (aborted early: 512-token prompt) |
| `session-before-ds4-ctx2048-rerun.txt` | ds4 ctx2048 profile (long prompt) |

Every snapshot records date/uptime/kernel, memory, GPU sysfs, `vulkaninfo`
summary, display session, resident GPU processes, build hashes, existing
GPU-fault signatures, and the recovery notes.  All runs finished with no
GPUVM fault / ring timeout / reset / `VK_ERROR_DEVICE_LOST`.

## ds4 side (fixed-token ctx2048, gen=8, rc=0)

Command:

```
DS4_BENCH_FIXED_TOKEN_ID=54767 DS4_QWEN_GPU_PROFILE=1 DS4_QWEN_PROFILE=1 \
  ./ds4-bench -m Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 --ctx-max 2048 --gen-tokens 8 \
  --csv docs/handoffs/artifacts/qwen-qsa-consumer-differential-20260910/ds4-ctx2048.csv
```

Steady-state token (GPU ms/token; total 76.5–76.8 ms over the 7 steady
tokens; fixed-token authority wall = 78.864 ms):

```
batch_qsa_attention   12   6.601   (whole marker: gather + consumer + f16 round)
  batch_qsa_gather    12   0.920   (nested; adds a new diagnostic mark)
  batch_qsa_consumer  12   5.664   (nested; tiled compact attention body)
batch_qsa_proj        12   4.233
batch_qsa_out         12   1.304
batch_qsa_indexer     12   0.589
batch_qsa_select      12   0.412
```

Selector confirmation from the run log:

```
Qwen QSA cache mode=kv-bf16 k_f16=0 v_f16=0 k_bf16=1 v_bf16=1 hybrid=0 hot_window=0
QSA compact selected-K/V decode path active by default for BF16 24Q/2KV/256
QSA tiled compact M=1 production path active (12Q/2KV LDS tile, threshold=2)
```

## llama native side

Tool: `tools/qwen_native_gdn_hc_truth.cpp`, new `qsa` / `qsa_mask` modes.
Build line is the recorded native-truth line (see the GDN/HC audit README).
It builds `q = [256, 1, 24, 1]` F32, `k/v = [256, n_kv, 2, 1]` F16 or BF16,
`mask = [n_kv, 1, 1, 1]` F16 zeros, calls `ggml_flash_attn_ext` with
`scale = 1/sqrt(256)` and `GGML_PREC_F32`, and times host
`ggml_backend_graph_compute`.

Clean rerun (one session, 101 samples each; earlier session in parentheses):

| mode | KV | n_kv | host p50 ms | diag |
|---|---|---:|---:|---|
| `qsa` | F16 | 513 | 0.130 (0.076) | 2 dispatch / 2 submit per call |
| `qsa` | F16 | 2049 | 0.114 (0.114) | |
| `qsa` | BF16 | 2049 | 0.162 (0.151) | |
| `qsa_mask` | F16 | 2049 | 0.117 (0.117) | |
| `qsa_mask` | BF16 | 2049 | 0.160 (0.157) | |

Notes: the mask is F16 because both `ggml_flash_attn_ext` and the Vulkan
`supports_op` path require `src[3]->type == GGML_TYPE_F16` (the F32 check is
for `src[4]`, the sinks).  llama.cpp Vulkan does **not** implement the
`n_kv_max` sparse-mask shortcut (no reference in `ggml-vulkan.cpp` or the
shaders), so the real qwen4exp graph runs a dense FA over n_kv with the
sparse mask; at ctx2048 the selected list is already ~dense (2049 cells),
which makes this the same-work contract as the ds4 compact consumer.  The
0.04–0.05 ms host graph-compute boundary was calibrated in the GDN/HC audit
(`noop` modes).

## Same-contract comparison (per layer, ctx2048)

| component | ds4 GPU ms | llama host p50 ms | ds4/llama |
|---|---:|---:|---:|
| attention body | 0.4720 (consumer) | 0.157 (BF16 masked) | **3.0×** |
| gather + body | 0.5487 (gather+consumer) | 0.157 | **3.5×** |
| FLOP rate | 50.3 MFLOP / 0.472 ms = 107 GFLOP/s | 50.3 / 0.157 = 320 GFLOP/s | 3.0× |

Projected recovery at ctx2048 (12 QSA layers):
- consumer only, raw: 12 × (0.473 − 0.157) = **3.80 ms/token**
- consumer + gather, raw: 12 × (0.549 − 0.157) = **4.70 ms/token**
- boundary-corrected (llama net ≈ 0.112 ms): 4.33 ms and 5.24 ms

Root-cause shape (source): ds4 runs 2 workgroups (one per KV head) × 12
waves, each serially iterating 2049 slots with a per-slot subgroup reduction
and online-softmax rescale, scalar BF16 unpack + FMA, no matrix cores, no
split-K.  llama's FA is one `FLASH_ATTN_EXT` node (perf-logger trace) with a
tiled score/softmax/PV shader; on this device the source selects `FA_SCALAR`
for BF16 K/V because RADV PHOENIX reports `bf16: 0` (no shader-bf16 /
coopmat-bf16) despite `matrix cores: KHR_coopmat`, while F16 K/V can reach
the `FA_COOPMAT1` path.  The BF16 scalar FA is the fair same-dtype reference.
