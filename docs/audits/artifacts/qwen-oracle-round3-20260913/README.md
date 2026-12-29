# qwen-oracle-round3-20260913 — artifact index

Session: 2026-09-13, Qwen3.8-Flash-Next prefill "oracle round 3".
Deliverable: `docs/handoffs/HANDOFF-2026-09-13-qwen-prefill-oracle-round3.md`.

## Preflight / safety

Every Vulkan run in this session was preceded by
`scripts/vk-session-snapshot.sh` (`preflight-*.txt`) and followed by a GPU
fault grep (`dmesg-post-*.txt`, all empty).  Machine rule observed: one
model-resident process at a time.

## Phase 1 — QSA indexer BF16 token tile (PROMOTED)

* `island-bf16-tiled.log` — exact-shape [2560→512] M=128 sweep: generic
  2.9625 ms, `(RR=4,TR=8)` 0.5095 ms (5.82x), all geometries
  `65536/65536` exact, `max_abs=0`.
* `ab-bf16-off{1,2}.log` / `ab-bf16-on{1,2}.log` — interleaved model A/B
  with stage profile (idx_q 35.0→4.9 ms, indexer 37.5→6.4 ms, QSA
  172→140 ms, throughput 53.8→54.4 t/s).
* `bf16-greedy2k.log`, `bf16-greedy8k.log` — greedy argmax witnesses,
  byte-identical to the round-2 streams at ctx2048 and ctx8192.
* `isa-bf16/` — RADV/ACO for `qwen_bf16_tiled` (RR=4 TR=8: 64 VGPR, 0
  spills, LDS 0, 16 subgroups/SIMD, 1720 instructions), the generic
  `vk_matvec_bf16` control, and `vk_qwen_iq4_nl_dequant_bf16`.

## Phase 2 — maskless KQ audit (NOT APPLICABLE)

No artifact; the verdict is code evidence: zero `mask` occurrences in the
Qwen graph region (`ds4.c` 63300–66200) and in
`vk_qwen_attention_indexed_online_batch_h4` / `vk_qwen_qsa_select_batch`;
causality lives in the indexer score store (`position`, `ratio`) and the
`selected[]`+`counts[]` contract.

## Phase 3 — predequant BF16 shadow economics (CLOSED, dominated)

* `island-predequant.log` — [640→2560] IQ4_NL curve by m_e: dequant
  0.071–0.083 ms (~55 GB/s), BF16 tiled GEMM 0.06–0.60 ms, total
  0.117–0.656 ms for m_e=1..128.
* `island-transient-wmma.log` — existing transient INT8-WMMA island:
  0.114 ms at m_e=8, 0.471 ms at m_e=128 (production grouped 0.126/1.828).
  The materialized BF16 shadow loses at every m_e.

## IQ4 down transient INT8-WMMA threshold 16 -> 8 (PROMOTED, bit-exact)

* `island-transient-wmma2.log` — exact-shape island re-run: 1.094x at m_e=8,
  2.07x at 16, 3.00x at 32, `max_abs=0` everywhere.
* `thr-{thr16a,thr8a,thr16b,thr8b}.log` — interleaved ctx2048 A/B with stage
  profile (`batch_moe_down` 674.4 -> 617.6 ms, TOTAL 2226 -> 2171, authority
  54.7 -> 56.0 t/s).
* `thr8-compare.log` — in-graph `DS4_QWEN_IQ4_TRANSIENT_WMMA_COMPARE=1` at
  threshold 8: `bytes=13107200 neq=0 max_abs=0 rms=0`.
* `thr8-greedy.log`, `final3-{on,rollback16}.log`, `final3-fc1024.log` —
  greedy witness and final authority (55.83 t/s; rollback 54.53).

## Large-batch accounting

* `sweep-m128.log` / `sweep-fc512.log` / `sweep-fc1024.log` — ctx4096 with
  promoted defaults: 52.85 / 46.13 / 47.62 t/s.  M=128 (production chunk)
  remains the fastest; FULLCHUNK stays diagnostic.

## Reproduction

```bash
M=/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf
A=docs/audits/artifacts/qwen-oracle-round3-20260913

scripts/vk-session-snapshot.sh $A/preflight.txt "label" -- ./ds4-bench -m $M

# BF16 tile island (exactness + geometry sweep)
DS4_QWEN_BF16_TILED_BENCH_ONLY=1 ./tests/test_qwen_vk_microbench
# predequant economic curve
DS4_QWEN_PREDEQUANT_BENCH_ONLY=1 ./tests/test_qwen_vk_microbench
# transient WMMA control island
DS4_QWEN_IQ4_TRANSIENT_WMMA_BENCH_ONLY=1 ./tests/test_qwen_vk_microbench

# authority with promoted defaults
DS4_BENCH_FIXED_TOKEN_ID=54767 ./ds4-bench -m $M \
  --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 --ctx-max 2048 --gen-tokens 32

# rollbacks
DS4_QWEN_BF16_TILED=0            # indexer BF16 tile back to generic
DS4_QWEN_BF16_TILED_RR / _TR     # geometry tuning (4/8 default)
```
