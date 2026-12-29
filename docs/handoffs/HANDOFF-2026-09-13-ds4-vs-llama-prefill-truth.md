# HANDOFF 2026-09-13 — ds4 vs llama.cpp PREFILL TRUTH (campaign)

Status: **Phase 0 (environment/truth of both engines) complete.  Phases 1–10
are specified with exact harness commands but NOT executed in this session
(context budget); no ds4 or llama kernel was modified.**  The campaign's
measurement protocol is below so the next session can execute it end to end
without re-deriving it.

Artifacts: `docs/audits/artifacts/qwen-prefill-truth-20260913/` (created with
Phase 0 captures; fixture/bench subdirs to be filled by Phases 1–10).

## 1. EXECUTIVE VERDICT

Not yet measured.  Phase 0 (engine truth) is done; no ds4-vs-llama prefill
number in this document may be treated as authority until Phases 1–2 run.
Known context from the previous campaign: at ubatch 512 llama.cpp measured
~140 t/s prefill on this prompt history while ds4 sat at 24.9 t/s; ds4 is now
~55.8 t/s, so the expected gap is materially smaller and **must be
re-measured, not interpolated**.

## 2. MATCHING CONTRACT (Phase 0 facts, executed)

| item | value |
|---|---|
| GGUF | `Qwen3.8-Flash-Next-UD-Q2_K_XL-0000{1,2,3}-of-00003.gguf` (`/home/terminator/ai_models/Qwen3.8-Flash-Next/`, 10.9 MB + 49.98 GB + 28.88 GB) |
| ds4 revision | git `c50e4d4` + uncommitted campaign tree (rounds 1–3 promotions: PLE direct reader, QSA Q6 tiled, IQ2 threshold 4, BF16 indexer tile, IQ4 WMMA threshold 8) |
| llama.cpp | `/home/terminator/llama.cpp`, branch `master`, commit `159b74142` ("finetune: fix no KV cache (#27199)"); no local strix-halo branch |
| llama build | `build/bin/llama-bench`, `build/bin/llama-cli` (Vulkan); `qwen4_exp`/Qwen3.8 recognized in `src/llama-arch.*`, `llama-hparams.h`, `llama-kv-cache.*` |
| GPU | AMD Radeon 780M (RADV PHOENIX), uma=1, warp 64, int-dot=1, KHR_coopmat, shared mem 65536, fp16 dot2, bf16=0 |
| driver | RADV / Mesa 26.1.3-arch3.1 |
| kernel | 7.1.2-3-cachyos |
| ds4 env | `DS4_BENCH_FIXED_TOKEN_ID=54767` authority; `scripts/vk-session-snapshot.sh` mandatory before every Vulkan run |
| known mismatch | llama.cpp's internal ubatch optimum (historical 512–24576) differs from ds4's production chunk=128; measure BOTH cases (A: matched ~128, B: llama native optimum) and never conflate them |
| known mismatch | PLE: ds4 serves it with an explicit pread reader; llama.cpp's `--lazy-mode` policy differs (external oracle used `on-direct`) — document, do not count as kernel superiority |

## 3. PHASE PLAN WITH EXACT COMMANDS (to execute)

Phase 1 — token fixtures (`tests/long_context_story_prompt.txt` as source):

```bash
# capture exact token ids once with ds4's own tokenizer path, then reuse with
# llama.cpp --file / --prompt-cache equivalents so both engines see identical ids
# fixtures: 128 / 512 / 2048 / 4096 / 8192 tokens; primary = 2048
# record: count, first/last ids, sha256 of the id sequence
```

Phase 2 — uninstrumented end-to-end, warm, >=3 runs each, ds4 then llama
(sequential, never concurrent):

```bash
# ds4 (authority procedure)
scripts/vk-session-snapshot.sh $A/preflight-ds4-<ctx>.txt ...
DS4_BENCH_FIXED_TOKEN_ID=54767 ./ds4-bench -m $M --prompt-file ... \
  --ctx-start <ctx> --ctx-max <ctx> --gen-tokens 8

# llama.cpp matched points: -ub 128 (case A) and llama native optimum (case B)
# -p <n> -n 0 -r 3, same KV/FA policy, capture llama-bench CSV
/home/terminator/llama.cpp/build/bin/llama-bench -m $M -p 128,512,2048,4096,8192 \
  -n 0 -r 3 -ub 128 -ngl 999 -fa 1 ...
# repeat with -ub <llama optimum> as the separate case B
```

Phase 3 — low-perturbation llama Vulkan profiling: timestamp queries into the
existing command buffer around category boundaries, read only after natural
completion; measure perturbation (uninstrumented vs instrumented ctx2048,
gate ≤1% / 1–3% with control / >3% reject); query pool sized from the graph
op count (ds4's 65535-pair overflow at FC1024 is the cautionary case).

Phase 4 — semantic category map (ROUTED MOE / GDN / QSA / HC / PLE / OTHER)
for llama ops, every op assigned or marked UNMAPPED; category sum must
reconcile with GPU graph time within an explicit residual.

Phase 5 — matched ctx2048 stage table (ds4 ms, llama ms, ratio, delta_ms)
normalized to ms per 128-token chunk; sorted by positive delta.

Phase 6 — for the top-3 ds4 losses: exact shapes/types, multiplicity, ACO,
and clean native-body timing (`host_time(N) = intercept + N*body_time` chain
fit for small ops; GPU timestamps for large ops).  Classification:
ALGORITHM / WORK DECOMPOSITION / WEIGHT REUSE / ACTIVATION REUSE /
MATERIALIZATION / DISPATCH MULTIPLICITY / MEMORY LAYOUT / REDUCTION /
OCCUPANCY / HOST SCHEDULING / OTHER — with evidence.

Phase 7 — top-5 ds4 wins, same rigor (anti-confirmation-bias).

Phase 8 — host/graph accounting both engines: wall, GPU active, residual;
classify idle gaps (CPU / submission starvation / sync / paging / profiler).

Phase 9 — batch curve M=64/128/256/512 both engines; do not use ds4
FULLCHUNK as a production assumption to force shape parity.

Phase 10 — cold-PLE control: major/minor faults, first vs steady prefill
wall for both engines; PLE loading policy documented separately.

Validation: snapshot before every Vulkan run, sequential engines, dmesg fault
grep after each, invalid on GPUVM/ring/LOST/ENOMEM/fallback/NaN/incomplete.

## 4. WHY THE PREVIOUS GAP NUMBERS CANNOT BE REUSED

The old audit compared ds4 24.88 t/s against llama 140.6 t/s with different
tokenizers, ubatches and cache states.  ds4 has since gained PLE direct
reader, QSA Q6/BF16 tiles and two MoE threshold promotions (+45% from ~38.3).
The honest starting hypothesis is therefore "the gap is much smaller", and the
campaign's first deliverable is the measured matrix, not an interpolation.

## 5. GPU SAFETY

Phase 0 only read binaries/logs; no Vulkan workload was launched in this
session, so no snapshot was required yet.  All Phase 1–10 runs must use
`scripts/vk-session-snapshot.sh` and the post-run dmesg grep.

## 6. EXACTLY ONE NEXT RECOMMENDATION

Execute Phase 1 + Phase 2 for the primary 2048-token fixture (ds4 and llama,
sequential, >=3 warm runs each, matched ubatch 128 and llama-native ubatch as
separate cases) and write the end-to-end matrix.  That single step decides
whether the rest of the campaign has any gap to explain at all; if ds4 is at
or above llama at matched M=128, Phases 4–7 shrink to documenting ds4's wins.
