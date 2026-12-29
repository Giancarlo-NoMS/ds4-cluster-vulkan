# Session state — Qwen M=1 decode baseline

Date: 2026-09-09

## Completed

- Kept all prefill defaults unchanged: ssm_out WMMA, recurrence col4, QSA
  frontend/ordered batching, IQ3 rows4, IQ2 decode-reuse, IQ4 transient WMMA,
  shared Q5 reuse, and router F32 rows4.
- Refreshed the Vulkan build with `make vulkan -j2` successfully.
- Ran an exact frontier sweep at contexts 128/512/2048/8192, generating 32
  greedy tokens per frontier and using 31 steady-state samples.
- Confirmed M=1 selectors/fallback shaders from source and runtime logs.
- Confirmed no GPU reset/fault/device-lost/ring-timeout/submission-ENOMEM
  delta; the only dmesg addition is the ordinary amdgpu teardown VM-stat line.
- Checked the three-shard GGUF inventory: no `mtp.*`, draft, or next-token-head
  tensors.
- Created the full handoff:
  `docs/handoffs/HANDOFF-2026-09-09-qwen-decode-baseline-and-first-target.md`.

## Decode authority

| context | steady tok/s | steady ms/token | QSA online p50 |
|---:|---:|---:|---:|
| 128 | 10.38 | 96.34 | 2.31 ms |
| 512 | 11.50 | 86.96 | 8.39 ms |
| 2048 | 8.82 | 113.38 | 32.47 ms |
| 8192 | 9.32 | 107.30 | 32.43 ms |

The selected-list cap is 2051 (`top_k=2048`, compression ratio 4).  QSA
indexed online attention is the first target at contexts >=512, especially
2048/8192.  No candidate was built or integrated; existing GQA2/PIPE2 are
closed/rejected.

## Artifacts

`docs/handoffs/artifacts/qwen-decode-20260909/`

- `context-sweep.csv`
- `context-sweep.log`
- `decode-stage-averages-stable.tsv`
- `decode-token-stage.tsv`
- `dmesg-before.txt`, `dmesg-after.txt`
- `gguf-names.txt`, `gguf-metadata.txt`

## Exactly next action

Build one new decode-only QSA indexed-online K/V load-scheduling candidate
with the existing one-head/Wave32 online-softmax arithmetic and BF16 ABI.
Benchmark real selected counts 129/513/2049/2051 five times each.  Do not
reuse GQA2, score-LDS, PIPE2, approximate softmax, or FP16 accumulation.
