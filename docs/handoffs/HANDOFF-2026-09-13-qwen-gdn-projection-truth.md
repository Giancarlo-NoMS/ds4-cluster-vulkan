# HANDOFF 2026-09-13 — GDN projection truth audit

Mission: explain why the GDN dense Q5_K×Q8_K projections appeared to run at
~0.67–0.75 TMAC/s while QSA `attn_q` appeared to run at ~1.44 TMAC/s.

**Result: the premise is a unit inconsistency in the round-3 handoff.  Root
cause classification: DISPROVEN.  There is no GDN-specific inefficiency; the
three projections run at the same ~0.7 TMAC/s (1.4 TFLOP/s) FMA-bound rate,
and the residual 13% spread is shape/variance noise.**

No shader was written; no production code changed; no GPU candidate was
needed.  This audit used the existing same-session production profile
(`ab-bf16-on1.log`, `thr-thr8a.log`) plus the selector/ACO code path.

## 1. Exact runtime path table (proven by code + profile)

All three calls at M=128, K=2560, Q5_K weights, Q8_0 292-byte Q8_K
activations, device-resident executor:

| | GDN `attn_qkv` | GDN `attn_gate` (z) | QSA `attn_q` |
|---|---|---|---|
| call site | `qwen_vulkan_gdn_matvec_tensor_prequant` | same | `qwen_vulkan_gdn_matvec_tensor` |
| host stage marker | `batch_gdn_qkv_projection` | `batch_gdn_control_attn_gate[_q5_q8]` | `batch_qsa_proj_attn_q` |
| N | 10240 | 6144 | 12288 |
| activation prequant | shared `pre_q8_k` from `batch_gdn_input_quant` (outside marker) | same shared `pre_q8_k` | none passed → quantized **inside** the matvec call, inside the marker |
| weight type | Q5_K | Q5_K | Q5_K |
| kernel | `vk_matvec_q5_k_q8_k_dp4_rows4_toktile` | identical | identical |
| TM / RR / local size | 32 / 4 / 32 | 32 / 4 / 32 | 32 / 4 / 32 |
| grid | ((N+3)/4, ceil(128/32)=4) | same | same |
| post-GEMM inside marker | none | none | none (split/norm/rope are separate stages) |
| dispatch count | 1 | 1 | 1 |

Selector: `ds4_gpu_matmul_q5_k_q8_k_tensor` → `matvec_k_q8_common`, toktile
chosen at `tm = n_tok >= 64 ? 32 : 16` (`ds4_vulkan.c:3586`), RR=4.  The GDN
calls did **not** fall onto the rows4 non-toktile path, a generic fallback,
or a different Q5 path.

## 2. Normalized GEMM-only timing (same session, promoted defaults)

MAC-normalized (the stage markers are GEMM-only; GDN excludes its shared
prequant, QSA includes its own):

| projection | N | ms/layer | GMAC | **GMAC/s** | TFLOP/s | µs/column |
|---|---:|---:|---:|---:|---:|---:|
| GDN qkv | 10240 | 5.025 | 3.355 | **667.7** | 1.34 | 0.4907 |
| GDN z/attn_gate | 6144 | 2.672 | 2.013 | **753.4** | 1.51 | 0.4349 |
| QSA attn_q | 12288 | 5.567 | 4.027 | **723.3** | 1.45 | 0.4530 |

Spread: 667–753 GMAC/s (max/min = 1.13×).  The round-3 handoff compared
`2·MAC/time` for QSA against `MAC/time` for GDN and called it a 2× gap.

## 3. Activation prequant audit (Phase 2)

* GDN quantizes the 2560-wide input to Q8_K **once** per layer in
  `batch_gdn_input_quant` (1.006 ms / 36 layers = 0.028 ms/layer) and shares
  that buffer across `attn_qkv`, `attn_gate`, and the control projections.
  Reuse already exists; no duplicate quantization.
* QSA `attn_q` passes no prequant, so its own `ds4_gpu_qwen_quantize_q8_k`
  runs inside its 5.567 ms marker.  Even with that extra work included, its
  per-column rate is faster than GDN qkv's.
* The quantization cost (~0.03 ms) is far below the 13% spread between the
  three shapes, so it cannot explain a structural gap — and there is no gap
  to explain.

## 4. N-scaling island

Not run as a separate microbench: the production profile already measures
the exact three shapes at the exact M=128 contract in one process, which is
stronger than a synthetic island for this question.  N-scaling is flat
(0.435–0.491 µs/column; 667–753 GMAC/s), so N=12288 does **not** run ~2× more
efficiently than N=6144/10240 — the three are the same rate within noise.

## 5. ACO

Not re-captured: all three calls select the same pipeline
(`vk_matvec_q5_k_q8_k_dp4_rows4_toktile`, spec TM=32) with the same RR=4 and
local size, differing only in the grid X extent.  The existing RADV/ACO
capture for this kernel family is in the round-2/round-3 artifact dirs; no
per-shape specialization exists to compare.

## 6. Destination layout / post-projection (Phase 5)

* GDN qkv writes `batch_gdn_qkv_gpu` in the fused QKV layout; the split is a
  separate stage, outside the marker.
* GDN z/attn_gate writes `batch_gdn_z_gpu` contiguously.
* QSA attn_q writes `batch_qsa_full_q_proj_gpu`; split/norm/rope are separate
  stages outside the marker.
No in-marker copy, transpose, scatter or repack for any of the three.

## 7. Dispatch geometry / tail (Phase 6)

N=6144/10240/12288 are all divisible by 4 (RR), and M=128 divides TR=32
evenly (4 token tiles).  No partial tiles, no wasted rows, no selector
branch based on N.  Occupancy is the same spec-constant binary.  Grid X
ranges 1536–3072 with the same Y=4.

## 8. Root cause classification

**PROVEN:** the reported 2× gap is an arithmetic/unit artifact
(TFLOP/s vs TMAC/s) in `HANDOFF-2026-09-13-qwen-prefill-oracle-round3.md`
§14.  All three projections run at ~0.7 TMAC/s / ~1.4 TFLOP/s.

**CORRECTED ROOFLINE:** GFX1103 is 768 FP32 FMA/cycle; at ~2.6 GHz that is
~2.0 TMAC/s (4.0 TFLOP/s) peak.  The Q5_K×Q8_K token-tiled family therefore
runs at **~35% of the FP32 FMA peak**, not 70% — consistent with a
weight-decode-bound quantized GEMM (dp4 int-dot plus in-loop Q5 decode).
This rate is identical across N=6144/10240/12288, so it is a family
property, not a GDN defect.  The corrected implication is not "no headroom
exists", but "no headroom exists *inside this data path*": every dense
projection in the graph (qkv 180.9 + z 96.2 + QSA q 66.8 + k/v 21.7 +
ssm_out 131.0 ≈ 496 ms ≈ 23% of the chunk) is bound by the same decode rate.

Consequence: the "~90–100 ms/chunk" opportunity in round-3 §14 does not
exist.  The audit is closed with no candidate.

## 9. Correctness / GPU safety

No GPU candidate and no code change; the audit reuses already-validated
runs from this session (`ab-bf16-on1.log`, `thr-thr8a.log`, both rc=0, zero
faults) plus static code paths.  No new Vulkan test was required.

## 10. Exactly ONE next recommendation (updated 2026-09-13b)

**HC E2 — CLOSED by the hard stop.**  Exact-shape traffic accounting for the
up GEMM + tail pair (96 mixers/chunk, n_embd=2560, hc=4, M=128):

* current traffic/mixer: up write 5.00 MiB + norm read 5.00 + up read 5.00 +
  dst write 1.25 = 16.25 MiB → 1.523 GiB/chunk;
* fused (epilogue consumes up in registers, up never written): norm read +
  dst = 6.25 MiB → 0.586 GiB/chunk;
* saved 0.938 GiB/chunk = **9.41 ms/chunk** at 107 GB/s;
* best-case fused up+tail = 104.1 ms vs 113.5 ms current = **1.090×** —
  below the 1.10 exact-shape gate even before epilogue register pressure and
  the one-time up-weight row re-interleave (`row = d*n_hc + stream`);
* whole-chunk ceiling 0.43%.

Rule 6 applies, so no shader was written.  This closes the HC glue campaign
(E1 in round-3 §14, E2 here).

**NEW (executed): Q5_K/Q6_K dense-family shadow + native-GEMM audit — DISPROVEN.**  Measured with the promoted native F16 tiled FMA kernel at the exact production shapes (K=2560, M=128; `island-f16-shadow.log`):

| N | production dp4 (ms @700 GMAC/s) | F16 shadow+FMA (ms) | F16 GMAC/s | ratio |
|---:|---:|---:|---:|---:|
| 6144 | 2.876 | 7.930 | 253.9 | 0.36× |
| 10240 | 4.794 | 10.000 | 335.5 | 0.48× |
| 12288 | 5.752 | 11.251 | 357.9 | 0.51× |

The native F16 route is 1.95–2.76× **slower before counting conversion**
(Q5_K→F16 shadow would add 0.40–0.79 ms one-time per matrix).  Existing
evidence agrees: BF16 FMA 329 GMAC/s `[2560→512]`, transient INT8 WMMA
446 GMAC/s at the `[640→2560]` down shape — every native-shadow/WMMA
alternative measured on GFX1103 is below the ~700 GMAC/s dp4 token-tiled
rate.  The ~35%-of-FMA-peak figure is the price of in-loop weight decode,
and it buys back more than it costs through 4-bit weight bandwidth.
No shader written; the dense-family question is closed.

**Final recommendation (executed, corrected): dispatch-count + host-span audit
— the premise is DISPROVEN.**  Extracted from the existing promoted-default
profile (`ab-bf16-on1.log`, last prefill chunk):

| block | dispatches/chunk | share | host recording span/chunk |
|---|---:|---:|---:|
| routed MoE (48 layers) | 960 | 36.9% | ~0.50 ms |
| HC mixers (96 calls) | 768 | 29.5% | ~0.40 ms |
| GDN (36 layers) | 431 | 16.6% | ~0.27 ms |
| QSA (12 layers) | 324 | 12.5% | ~0.29 ms |
| HC combines (96) | 96 | 3.7% | ~0.06 ms |
| total | **2601** | | **~1.8 ms** |

Wall for that chunk was 2466.8 ms against 2222.6 ms of summed GPU stage
timestamps — a ~244 ms gap.  The host *recording* spans account for only
~1.8 ms of it, so fusing HC/MoE dispatch pairs to reduce host recording
cannot recover the gap.  The remaining candidates are: submit gaps / GPU
idle between queue submissions, timestamp undercoverage (dispatching outside
stage markers), the PLE host reader, or sampler overhead.  The runtime
already emits the hint `set DS4_VK_TS=1 DS4_VK_COUNT_DISPATCHES=1 for gpu
stage histogram`.

**ONE next recommendation.**  Run the non-perturbative `DS4_VK_TS=1
DS4_VK_COUNT_DISPATCHES=1` accounting on one chunk128 ctx2048 prefill to
attribute the ~244 ms wall−GPU gap (submit gaps vs. uncovered dispatches vs.
PLE reader vs. sampler).  Do not fuse dispatches or touch kernels until that
attribution exists; the arithmetic for every GPU body is now closed
(MoE thresholds promoted, HC E1/E2 closed, GDN/dense-family audits
disproven, shadow/WMMA disproven).  If the gap turns out to be submit-bound,
the candidate is submit batching / fewer queue submissions, not kernel work.
