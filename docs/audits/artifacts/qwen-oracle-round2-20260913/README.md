# qwen-oracle-round2-20260913 — artifact index

Session: 2026-09-13, Qwen3.8-Flash-Next prefill "oracle round 2".
Deliverable: `docs/handoffs/HANDOFF-2026-09-13-qwen-prefill-oracle-round2.md`.
Crash/recovery record: `RECOVERY-NOTES.md`.

## Preflight / safety (the LAW)

`preflight-*.txt` = `scripts/vk-session-snapshot.sh` output taken immediately
before each Vulkan run (the script is mandatory before every GPU test on this
machine).  `dmesg-post-*.txt` = post-run GPU fault grep; **all are empty
(0 fault lines)**.  `dmesg-pre.log` is the boot reference.

## Campaign P0 — fresh profile

* `p0-profile-chunk128-ctx2048.log` — chunk M=128 stage profile (pre-promotion).
* `p0-fc1024-ctx4096.log` — FC1024 coarse profile (timestamp pool overflow noted).

## Campaign B — PLE page-fault / direct reader (promoted)

* `ple-ab-base{1,2}-ctx2048.log`, `ple-ab-direct{1,2}-ctx2048.log` — mmap vs
  direct interleaved A/B (`stage_ms`, `minflt`, `majflt` per batch).
* `ple-ab-fastdecode-ctx2048.log` — fast-decode control (still mmap).
* `ple-ab-fc-base-ctx4096-fc1024.log`, `ple-ab-fc-direct-ctx4096-fc1024.log`.
* `autoridade-ple-{on,off}{1,2}.{log,csv}` — authority A/B.
* `matrix-{story,security}-pledirect.log` — 4-context trajectory with direct
  reader (+ `.status`).

## Campaign F — MoE m_e histogram and threshold promotion

* `moe-analysis-m128.log`, `-m512.log`, `-m1024.log` — per-physical-batch
  histograms (`DS4_QWEN_MOE_ANALYSIS=1`).  `moe-analysis-m256.log` is empty:
  M=256 is unreachable (PREFILL_CHUNK ≤128, FULLCHUNK_CHUNK ≥512).
* `moe-histogram-summary.md` — consolidated table + branch selection.
* `moe-th-moeth{16,8,16b}.log`, `moe-th-moeth{4,4b}.log` — threshold A/B with
  stage profile; `moe-th-moeth{4,8}-greedy.log` — greedy-stream witnesses.
* `moe-th-moeth8-profile.log` — threshold 8 profile.

## Campaign C — QSA Q6_K k/v token tile (promoted)

* `qsa-q6-tiled-q6t-off{1,2}.log`, `q6t-on{1,2}.log` — interleaved A/B with
  stage profile (k/v 56.9→10.9 ms/chunk).
* `island-qsa-q6-error.log` — numerical island witness
  ([2560→512] Q6_K×F32 M=128, tiled vs notiled: max_abs=2.93e-3, RMS=5.34e-4).
* `matrix-{story,security}-q6tiled.log` — trajectory with the flag on.
* `qsa-q6-greedy-{off,on}.log`, `qsa-q6-greedy8k-{off,on}.log` — greedy
  argmax streams at ctx2048 and ctx8192 (byte-identical).
* `isa-qsa-q6/` — RADV/ACO capture for `vk_matvec_q6_k_tiled_r4` (promoted)
  and `vk_matvec_q6_k_rows4` (control).

## Final authority (all three promotions)

* `final-authority-{final-on,final-off}.log` — ctx2048 on vs Q6 rollback.
* `final2-{final2-on,final2-rollback}.log` — ctx2048 promoted defaults
  (53.80) vs threshold-16 rollback (49.51).
* `final2-fc1024.log`, `final-authority-fc1024.log` — FC1024 ctx4096.

## Reproduction

```bash
M=/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf
A=docs/audits/artifacts/qwen-oracle-round2-20260913

# mandatory snapshot before any Vulkan test
scripts/vk-session-snapshot.sh $A/preflight.txt "label" -- ./ds4-bench -m $M

# authority (promoted defaults: PLE direct reader, QSA Q6 tiled, MoE th4)
DS4_BENCH_FIXED_TOKEN_ID=54767 ./ds4-bench -m $M \
  --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 --ctx-max 2048 --gen-tokens 32

# rollbacks
DS4_QWEN_PLE_DIRECT_READER=0
DS4_QWEN_QSA_Q6_TILED=0
DS4_QWEN_MOE_IQ2_DECODE_REUSE=0        # or ..._THRESHOLD=16 for the old default
```
