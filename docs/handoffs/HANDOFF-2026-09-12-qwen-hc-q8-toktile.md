# HANDOFF — 2026-09-12 — Qwen HC Q8_0 token-tiled GEMM (backlog #2)

Status: **promoted to production default**.  This closes item #2 (HC) of
[SESSION_STATE-2026-09-12-qwen-prefill.md](SESSION_STATE-2026-09-12-qwen-prefill.md):
the HC mixers were the target after the router, and their two Q8_0 matmuls
dominate the mixers.  The token-tiled GEMM keeps the exact production
arithmetic and changes only the work decomposition: a (rows × tokens)
register tile decodes each weight block once for TR tokens and reuses each
activation value across RR rows.  Measured in-graph, the three affected
stages drop from 94,06 + 116,86 + 21,51 ms/chunk to 63,55 + 95,62 +
16,21 ms, and the authority rises from 37,53–37,61 (rollback) to
**38,2–38,5 t/s** (+1,5–2,5 % same-session A/B).

## 1. What changed

One new shader:

- `vulkan/shaders/vk_matvec_q8_0_toktile.comp`

It extends the production `vk_matvec_q8_0_tiled.comp` (fixed 2 rows ×
32 tokens per wave) and preserves its arithmetic exactly:

- same per-lane Q8_0 block/value mapping (lane owns block
  `ix = lane/4`, offsets `ix, ix+8, …`; `il = lane%4` owns values
  `[8*il, 8*il+8)`);
- same left-to-right 8-term `sumq` per block and the same increasing-block
  order;
- same `subgroupAdd(32)` reduction tree and output layout.

Two specialization constants change only the tile:

| constant | id | meaning | production |
|---|---:|---|---|
| `TR` | 0 | tokens per workgroup | 12 (down), 16 (up/shared) |
| `RR` | 1 | output rows per subgroup | 5 (down), 3 (up/shared) |

Grid: `(ceil(ne01/RR), ceil(n_tok/TR))`.  The HC shapes are
contraction/expansion pairs over the 10240-wide residual: `[10240 → 320]`
(down) and `[320 → 10240]` (up), plus the shared down `[640 → 2560]`.
The 2×32 kernel re-reads the F32 activation tile once per row pair; the
(RR,TR) tile amortizes both weight decode (÷TR) and activation reads (÷RR).

**The hoist is the whole trick.**  The first version decoded each weight
value inside the inner loop: the ACO body had 2185 instructions for 512
FMAs (480 `v_fmac_f32`, 264 `v_cvt_f32_i32`, 460 `s_delay_alu`) and lost
to the baseline (down 0,971×, up 0,803× at 2×32).  Decoding each Q8_0
weight row to float once at load time — same values, same summation order —
turned the same tile into 1,066× at 2×32 and up to 1,465× at 5×12.

Wiring:

- `ds4_vulkan.c`: `qwen_q8_0_toktile_pipeline(tr, rr)` (spec-constant
  pipeline) and the dispatch branch in `matvec_q8_0_common_ex`, prefill
  default (`n_tok >= 32`, `out_dim >= 2`, rollback
  `DS4_QWEN_EXPERIMENTAL_Q8_TOKTILE=0`).  Shape selector:
  `in_dim >= out_dim` (contraction, HC down) → `RR=5, TR=12`; otherwise
  (expansion: HC up, shared down) → `RR=3, TR=16`.  Tuning knobs
  `DS4_QWEN_Q8_TOKTILE_{RR,TR}`.
- `ds4.c`: allowlist entries for the two knobs.
- `Makefile`: SRCS/HEADERS/deps for the new shader.
- `tests/test_qwen_vk_microbench.c`: island
  (`DS4_QWEN_HC_Q8_TOKTILE_BENCH_ONLY=1`) comparing the candidate against
  the production 2×32 tiled pipeline, with `max_diff` vs baseline and the
  exact F32 reference error counters.

## 2. Island (`DS4_QWEN_HC_Q8_TOKTILE_BENCH_ONLY=1`)

Baseline: production `vk_matvec_q8_0_tiled` (2 rows × 32 tokens).
Candidate: `vk_matvec_q8_0_toktile`.  `max_diff = 0` against the baseline
in every shape, M and geometry (the arithmetic is identical by
construction).  Re-run of the focused sweep on 13/09
(`island-q8-toktile-geometry.log`); p50 ms and speedup:

| shape | M | base ms | (3,16) ms / × | (5,12) ms / × |
|---|---:|---:|---:|---:|
| down `[10240→320]` | 128 | 0,9472 | 0,6818 / 1,389 | **0,6466 / 1,465** |
| down | 256 | 1,8758 | 1,3311 / 1,409 | **1,2866 / 1,458** |
| down | 512 | 3,7312 | 2,6229 / 1,423 | **2,6065 / 1,432** |
| up `[320→10240]` | 128 | 1,2010 | **0,9803 / 1,225** | 1,0822 / 1,110 |
| up | 256 | 2,4000 | **1,9608 / 1,224** | 2,1533 / 1,115 |
| up | 512 | 4,7849 | **3,9110 / 1,223** | (1,122)¹ |
| shared `[640→2560]` | 128 | 0,4441 | **0,3350 / 1,326** | 0,3392 / 1,309 |
| shared | 256 | 0,8769 | **0,6550 / 1,339** | 0,6663 / 1,316 |
| shared | 512 | 1,7451 | **1,2947 / 1,348** | 1,3133 / 1,329 |

¹ that one line was split by an interleaved allocator log in the artifact;
the last visible value is `speedup=1.122`.

The wider sweep (8 geometries) confirms the per-shape choice: for the
contraction shape `(5,12)` wins everywhere (1,43–1,47×); for the expansion
shapes `(3,16)` wins (up 1,22–1,23×, shared 1,33–1,35×).  (4,16) is the
best all-round fallback (down 1,40×, up 1,17×, shared 1,33×); (2,24),
(3,24) and (2,20) are strictly worse; no geometry spills.

ISA of the two production pipelines (RADV/ACO, dumps in the artifacts):

| pipeline | VGPRs | SGPRs | spills | LDS | subgrupos/SIMD |
|---|---:|---:|---:|---:|---:|
| `(5,12)` | 96 | 108 | 0 | 0 B | 10 |
| `(3,16)` | 128 | 108 | 0 | 0 B | 8 |

## 3. In-graph profile (story ctx2048, fixed token, gen 8)

Median GPU ms per printed window, `DS4_QWEN_GPU_PROFILE=1`, before
(`hc-breakdown-profile.log`) → after (`q8toktile-final-profile.log`):

| stage | before | after | delta |
|---|---:|---:|---:|
| `batch_hc_down` (Q8_0) | 94,06 | **63,55** | **−30,51** |
| `batch_hc_up` (Q8_0) | 116,86 | **95,62** | **−21,24** |
| `batch_moe_shared_down` (Q8_0) | 21,51 | **16,21** | **−5,31** |
| `batch_hc_attn` (mixer, parent) | 122,56 | 96,99 | −25,57 |
| `batch_hc_ffn` (mixer, parent) | 122,59 | 97,06 | −25,53 |
| `batch_hc_norm` | 19,35 | 19,45 | +0,10 |
| `batch_hc_tail` | 16,92 | 16,77 | −0,15 |
| `batch_moe` (parent) | 1565,20 | 1557,09 | −8,11 |
| `batch_moe_gate_up` | 775,33 | 774,55 | −0,78 |
| `batch_moe_down_matmul` | 675,90 | 674,24 | −1,66 |
| `batch_moe_shared_total` | 76,30 | 71,02 | −5,28 |

The three Q8_0 matmuls save **57,1 ms/chunk** directly; the nested mixer
markers and the MoE parent reflect the same saving (coarse markers nest, so
only the direct stage deltas are used as the campaign accounting).  All
other stages move ≤ 0,4 ms.

## 4. Authority A/B (story ctx2048, fixed token 54767, 32 gen, 31 steady)

| configuration | prefill t/s | gen steady t/s |
|---|---:|---:|
| rollback (`DS4_QWEN_EXPERIMENTAL_Q8_TOKTILE=0`), rep 1 | 37,53 | 15,56 |
| rollback, rep 2 | 37,61 | 15,57 |
| **token-tiled default (no env)**, rep 1 | **38,46** | 15,45 |
| token-tiled default, rep 2 | **38,51** | 15,43 |
| token-tiled default, rep 3 (13/09) | 38,20 | 15,46 |

Same-session A/B: **+2,5 %** (38,46 vs 37,53) and **+1,5 %** (38,20 vs
37,61).  Against the router-only authority of 37,86/37,89 the all-defaults
authority sits at 38,2–38,5 t/s (+1–1,7 %).  Decode is untouched
(15,4–15,6 t/s, the path is gated at `n_tok >= 32`).

## 5. Correctness witnesses

- **Island bit-exactness**: `max_diff=0` vs the production 2×32 tiled
  kernel for every shape × M (128/256/512) × geometry (8 pairs); the F32
  reference error counters are identical between baseline and candidate in
  every line.
- **Trajectory matrix** (story/security × 128/512/2048/8192, 32 greedy
  tokens, `--show-output`): decoded text **byte-identical** to
  `matrix-{story,security}-routertoktile.log` (the previous promoted
  default), re-verified on 13/09.
- **In-graph**: HC parent stages and every unrelated stage unchanged
  (section 3); `batch_hc_attn_q8_down` also drops 46,60 → 31,47 ms.
- **Large batch**: `FULLCHUNK=1 CHUNK=1024` at ctx4096 (gen 8) runs at
  **41,60 t/s** vs 40,90 with the triple default, with the production
  selector printed (`rr=5 tr=12`) and HC stages at ~3,7 %/2,5 %/0,6 % of
  GPU time; no fault.
- Zero `amdgpu` fault/reset/timeout and no `ds4` processes left after the
  campaign; GTT ~41 MB at rest.

## 6. Controls

| purpose | switch |
|---|---|
| roll back to the 2×32 tiled kernel | `DS4_QWEN_EXPERIMENTAL_Q8_TOKTILE=0` |
| rows per subgroup override | `DS4_QWEN_Q8_TOKTILE_RR` |
| tokens per workgroup override | `DS4_QWEN_Q8_TOKTILE_TR` |
| island only (microbench) | `DS4_QWEN_HC_Q8_TOKTILE_BENCH_ONLY=1` |
| compact-activation island (rejected) | `DS4_QWEN_HC_Q8A_BENCH_ONLY=1` |

## 7. Rejected candidates (kept as evidence)

1. **Non-hoisted v1** (`island-q8-toktile-prodorder.log`): production loop
   order with per-iteration int→float weight decode; down 0,971×, up
   0,803× at (2,32).  Not a geometry problem — an instruction-count
   problem.  Superseded by the hoisted version.
2. **Compact Q8_0 activation** (`vk_matvec_q8_0_q8a.comp`,
   `island-q8a-sweep.log`, `island-q8a-hoisted.log`): consumes the
   device-side Q8_0 activation buffer directly (same reconstruct
   arithmetic, bit-exact `max_diff=0`), cutting activation traffic 4×.
   Best case 1,23× at (4,16) for down, 0,83–0,93× at (2,32)/(2,16) — worse
   than the F32-activation kernel at the same geometry.  Conclusion: the
   kernel is not L2-bandwidth-bound on the activation stream; the win comes
   from the weight-decode hoist.  Not wired to production.
3. **INT8-WMMA HC down** (pre-existing opt-in
   `DS4_QWEN_EXPERIMENTAL_INT8_WMMA_HC_DOWN=1`,
   `hc-wmma-probe.log`): sum of HC stage medians 549,6 → 475,4 ms, but the
   direct comparison loses to the token tile (`batch_hc_down` 70,08 vs
   63,55 ms; `batch_hc_up` untouched at 116,9) and it changes the Q8 path
   (quantize + WMMA instead of reconstruct).  Not promoted.

## 8. Reproduce

```bash
M=/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf

# island geometry sweep (3 shapes x 8 pairs x M=128/256/512, ~80 s)
DS4_QWEN_HC_Q8_TOKTILE_BENCH_ONLY=1 ./tests/test_qwen_vk_microbench

# single geometry
DS4_QWEN_HC_Q8_TOKTILE_BENCH_ONLY=1 \
  DS4_QWEN_Q8_TOKTILE_RR=5 DS4_QWEN_Q8_TOKTILE_TR=12 \
  ./tests/test_qwen_vk_microbench

# authority A/B
DS4_BENCH_FIXED_TOKEN_ID=54767 ./ds4-bench -m $M \
  --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 --ctx-max 2048 --gen-tokens 32 --csv <file>.csv
DS4_QWEN_EXPERIMENTAL_Q8_TOKTILE=0 ...   # rollback control

# in-graph profile
DS4_BENCH_FIXED_TOKEN_ID=54767 DS4_QWEN_GPU_PROFILE=1 DS4_QWEN_PROFILE=1 \
  ./ds4-bench -m $M --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 --ctx-max 2048 --gen-tokens 8

# trajectory matrix (byte-identity witness)
DS4_BENCH_FIXED_TOKEN_ID=54767 ./ds4-bench -m $M \
  --prompt-file tests/long_context_<story|security>_prompt.txt \
  --ctx-start 128 --ctx-max 8192 --step-mul 4 --gen-tokens 32 --show-output
```

## 9. Artifacts

`docs/audits/artifacts/qwen-hc-20260912/` (README indexes):

- `island-q8-toktile-{sweep,prodorder,hoisted,final,geometry}.log` — the
  island campaigns: first sweep, non-hoisted v1, hoisted, extended-shapes
  final and the focused geometry re-run.
- `island-q8a-{sweep,hoisted}.log` — compact-activation candidate.
- `isa-q8toktile-{r5-t12,r3-t16}.stats.txt` — ACO stats of the production
  pipelines.
- `hc-breakdown-profile.log`, `q8toktile-{profile,r3t16-profile,final-profile}.log`
  — in-graph stage profiles (baseline and candidates).
- `hc-wmma-probe.log` — INT8-WMMA HC-down probe.
- `q8toktile-{default,default-rep2,default3,rollback,rollback2}-ctx2048.{csv,log}`
  — authority A/B and reps.
- `matrix-{story,security}-q8toktile.log` — trajectory matrix.
- `fc1024-q8toktile-profile.log` — large-batch witness.

## 10. Follow-ups

Backlog after this promotion:

1. **MoE gate/up IQ2** (775 ms/chunk, still the largest stage) — the three
   tested geometries did not win; the real path is batch 512–1024, which is
   host-bound (per-token QSA loop) and historically blocked by the P1
   continuation fault.
2. **HC glue** — norm 19,4 ms + tail 16,8 ms + combines ~10 ms per chunk
   are now the visible HC remainder.
3. **QSA k/v projections** (~57 ms each) and the shared path.
4. **WMMA** — do not retake without an F16 QSA cache (for direct
   `coopMatLoad`) or a row-mapping change; three attempts (Q5 dense,
   attention, HC down) lost to the SIMT token tile.
