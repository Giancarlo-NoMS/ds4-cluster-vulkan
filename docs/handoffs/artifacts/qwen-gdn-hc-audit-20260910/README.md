# qwen-gdn-hc-audit-20260910 — raw evidence index

Audit of the Qwen3.8-Flash-Next M=1 GDN/HC paths (ds4 Vulkan executor vs the
local llama.cpp qwen4exp Vulkan implementation).

## Files

| file | content |
|---|---|
| `ds4-ctx512.csv` | fixed-token authority result of the instrumented run (`rc=0`) |
| `ds4-ctx512.log` | full run log: coarse GPU stage tables per prefill batch and per decode token |
| `native-llama-gdn-hc-truth.txt` | native llama.cpp minimal-graph truth table (host `ggml_backend_graph_compute` boundary) |
| `dmesg-before.txt` / `dmesg-after.txt` | kernel log snapshots; no GPUVM fault / ring timeout / reset / DEVICE_LOST |

## ds4 instrumented run

Command (same fixed-token authority contract as HANDOFF-2026-09-10):

```
DS4_BENCH_FIXED_TOKEN_ID=54767 DS4_QWEN_GPU_PROFILE=1 DS4_QWEN_PROFILE=1 \
  ./ds4-bench -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  --prompt-file tests/qwen_iq2_decode_reuse_prompt512.txt \
  --ctx-start 512 --ctx-max 512 --gen-tokens 32 \
  --csv docs/handoffs/artifacts/qwen-gdn-hc-audit-20260910/ds4-ctx512.csv
```

Diagnostic-only markers added in `ds4.c` (all gated by `DS4_QWEN_GPU_PROFILE`):

- `batch_hc_attn`, `batch_hc_ffn`, `batch_output_hc` (whole mixer)
- nested `batch_hc_norm`, `batch_hc_down`, `batch_hc_low`, `batch_hc_up`,
  `batch_hc_tail`
- `batch_hc_combine_attn`, `batch_hc_combine_ffn`
- `batch_moe_shared_total` (single-token shared expert)
- `batch_logits`, `batch_embed`, `batch_ple`

Steady-state decode GPU stage table (one representative token; total varies
71.2–72.1 ms over the 12 steady tokens):

```
batch_moe_m1_down             48   8.436
batch_gdn_m1_qkv              36   7.297
batch_gdn_m1_ssm_out          36   6.643
batch_hc_ffn                  48   5.979
batch_hc_attn                 48   5.978
batch_moe_shared_total        48   5.895
batch_qsa_proj                12   4.289
batch_moe_m1_gate             48   4.174
batch_gdn_m1_control          36   4.046
batch_hc_norm                 97   3.725   (nested)
batch_moe_m1_up               48   3.585
batch_logits                   1   3.438
batch_hc_up                   97   3.310   (nested)
batch_hc_down                 97   3.170   (nested)
batch_gdn_m1_recurrence       36   2.894
batch_moe_m1_router           48   2.295
batch_qsa_attention           12   1.772
batch_hc_tail                 97   1.643   (nested)
batch_gdn_m1_conv             36   1.529
batch_qsa_out                 12   1.291
batch_qsa_indexer             12   0.593
batch_ple                      1   0.510
batch_qsa_select              12   0.207
batch_hc_low                  97   0.192   (nested)
batch_moe_m1_reduce           48   0.145
batch_output_hc                1   0.110
batch_hc_combine_ffn          48   0.064
batch_hc_combine_attn         48   0.062
... remaining MoE/GDN leaf markers < 0.08 each
TOTAL closed=1533 GPU_ms=71.359
```

Reference fixed-token authority at ctx512 (non-profiled): 74.906 ms/token.
The GPU marker total therefore closes ~96 % of the decode wall.

## Native llama.cpp truth

Build (recorded native-truth build line):

```
/usr/bin/c++ -O3 -DNDEBUG -DGGML_USE_VULKAN \
  -I/home/terminator/llama.cpp/ggml/include -I/home/terminator/llama.cpp/include \
  -I/home/terminator/llama.cpp/ggml/src \
  -o /tmp/qwen_native_gdn_hc_truth tools/qwen_native_gdn_hc_truth.cpp \
  /home/terminator/llama.cpp/build/bin/libggml.so.0.22.0 \
  /home/terminator/llama.cpp/build/bin/libggml-vulkan.so.0.22.0 \
  /home/terminator/llama.cpp/build/bin/libggml-base.so.0.22.0 \
  /home/terminator/llama.cpp/build/bin/libggml-cpu.so.0.22.0 \
  -Wl,-rpath,/home/terminator/llama.cpp/build/bin -ldl -lm -lpthread
```

Raw p50 over 201 samples (host `ggml_backend_graph_compute` boundary, the
same convention used by HANDOFF-2026-09-10):

| op | llama host p50 ms | ds4 GPU ms (in-graph) |
|---|---:|---:|
| noop boundary (1 op) | 0.038–0.052 | — |
| GDN QKV Q5_K 2560x10240 | 0.202 | 0.2027 |
| GDN gate Q5_K 2560x6144 | 0.135 | 0.1124 |
| GDN ssm_out Q6_K 6144x2560 | 0.153 | 0.1845 |
| full llama GDN island (l2 x2 + fused GDN + gated rms) | 0.124 | 0.0804 (ds4 prepass+decode+rms) |
| dense fused GATED_DELTA_NET only | 0.107 | — |
| HC full mixer Q8_0 (14 ops, no fusion) | 0.144 | 0.1244 |

Boundary caveat: the llama numbers include the host graph-compute
record/submit/wait boundary (noop floor ~0.04–0.05 ms); the ds4 numbers are
pure in-command-buffer GPU timestamp intervals. The two biases are opposite
and partially cancel; only `ssm_out` is faster in llama under every raw
reading.
