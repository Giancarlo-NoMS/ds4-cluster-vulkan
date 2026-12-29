# HANDOFF — 2026-09-11c — Qwen routed MoE native re-measurement + IQ4 native-style candidate

Status: **measurement complete (closes session-state item 8.1); one validated
candidate at island level; no production change.**

- Predecessor: [HANDOFF-2026-09-10-qwen-routed-native-llama-truth.md](HANDOFF-2026-09-10-qwen-routed-native-llama-truth.md)
  and [the IQ4 candidate rejection](HANDOFF-2026-09-10-qwen-iq4-native-vector-parity.md).
- Session checkpoint: [SESSION_STATE-2026-09-11-qwen-shared-batch-tiled.md](SESSION_STATE-2026-09-11-qwen-shared-batch-tiled.md).

## 1. Why the previous IQ2 "parity" was wrong

The 2026-09-10 truth tables compared a **native clean host time**
(`ggml_backend_graph_compute`, which includes record/submit/wait) against a
**ds4 GPU-body timestamp**.  The missing boundary is ~0.04 ms per native
graph, which is a large fraction of these kernels (~0.05-0.18 ms).  A new
same-session measurement with two independent methods shows real native
kernel advantages for both routed quant families, not just IQ4.

## 2. Boundary calibration and chain fit (this session)

`tools/qwen_native_gdn_hc_truth.cpp --op noop|noop7|noop14`
(101 clean samples, same session, same llama.cpp libs):

| op | host p50 | host mean |
|---|---:|---:|
| noop (1 node) | 0.038 ms | 0.040 ms |
| noop7 | 0.040 ms | 0.044 ms |
| noop14 | 0.057 ms | 0.062 ms |

To remove the need for a separate boundary estimate, `tools/qwen_native_mul_mat_id_truth.cpp`
gained `--chain N`: N independent MUL_MAT_ID ops in one graph.  The host
p50 is linear in N, so its slope is the per-op GPU body and its intercept is
the graph boundary:

| op | chain slope (body) | intercept | N=1 clean host |
|---|---:|---:|---:|
| IQ2_XS | **0.052 ms** | 0.038 | 0.093-0.096 |
| IQ4_NL | **0.0945 ms** | 0.049 | 0.135-0.136 |

The non-concurrent `GGML_VK_PERF_LOGGER` is **not usable** here: it reported
0.179 ms for IQ2 while the clean host total was 0.088-0.096 ms (logger adds
syncs/waits per dispatch).  The previous IQ4 logger body (0.0988) happened to
agree with the boundary-subtracted value (0.097), but that agreement was
coincidental; use the chain fit or the noop subtraction, never the logger.

## 3. Same-session ds4 controls and the real opportunity

ds4 exact-shape skinny-row benches (GPU timestamps around the production
bodies), same session: IQ2 rows4 **0.0870 ms**, IQ4 rows4 **0.1797 ms**.

| contract | ds4 body | native body | ratio | multiplicity | projected |
|---|---:|---:|---:|---:|---:|
| IQ2_XS gate/up | 0.0870 | 0.052 | **1.67x** | 94 | ~3.3 ms/token |
| IQ4_NL down | 0.1797 | 0.0945 | **1.90x** | 48 | ~4.1 ms/token |

Current decode in-graph budget (ctx2048 profile): `batch_moe_m1_down` 8.447,
`batch_moe_m1_gate` 4.188, `batch_moe_m1_up` 3.584 ms/token (routed total
~18.86).  The directional opportunity is ~7.4 ms/token (~9.5 % of the
77.9 ms/token authority) if both families reach native-class bodies.

Note this **reopens IQ2**: the 2026-09-10 "close IQ2 parity" decision was a
boundary artifact.  The native IQ2 M=1 pipeline is a small vector kernel
(subgroup 64, no WMMA/dot) with a large measured advantage under a matched
boundary.

## 4. IQ4 native-style candidate (island-validated)

New bench-only shader
`vulkan/shaders/vk_matvec_iq4_nl_f32_selected_native_rows4.comp`:
Wave64 (one subgroup per workgroup), 4 output rows per workgroup, each lane
holds 4 accumulators and consumes 8 K values per iteration, so every F32
activation value feeds four rows; the 16-value IQ4 codebook is staged in LDS;
GGUF nibble semantics (value v<16 = low nibble of `qs[v]`, value v+16 = high
nibble of `qs[v]`).

Island (`DS4_QWEN_IQ4_WAVE32_BENCH_ONLY`, same session, 51 GPU samples):

| path | GPU p50 | GB/s | correctness vs GGUF oracle |
|---|---:|---:|---|
| production rows4 (Q8_0/int-dot) | 0.1798 | 51.3 | control |
| **NATIVE_R4 (F32/codebook)** | **0.1096** | **84.1** | max_abs 0.0039, max_rel 0.00064, cosine 1, **pass** |
| native llama body | 0.0945 | — | reference point |

The candidate reaches 86 % of the native body and is **1.64x** the
production body.  It is not wired into any production selector.

## 5. Latent bug found in the quarantined F32 IQ4 variants

With a GGUF-correct CPU oracle, the quarantined candidates
`W32_K1/W32_K2/W32_K4/W32_K4_R2/W64_DIRECT` fail with max_abs ~5908 and
cosine 0.06: they decode IQ4_NL with the interleaved convention (value k =
nibble of byte `k/2`) instead of the GGUF layout (values v and v+16 share
byte v).  They are unused by production, and the island's own oracle had the
same wrong convention, which is why this was never caught.  The oracle is now
corrected; `DS4_QWEN_IQ4_WAVE32_BENCH_ONLY` returns rc=1 by design until
those shaders are deleted or fixed.  They remain slow (0.30-0.32 ms), so
deletion is the likely cleanup.

## 6. GPU incident during candidate development

The first two runs of the candidate (before the base-pointer fix) caused
**2 gfx ring resets + 1 compute ring reset** and a TCP page fault at address
0x3000.  Root cause: `iq4_block_addr()` computed `logical_block * 18` without
adding the model base pointer (`pc.w`), so the shader read near address 0.
The fix is one line; all post-fix runs have no new fault.  The GPU recovered
automatically ("no recovery needed") and the desktop stayed alive.  Full
record: `docs/handoffs/artifacts/qwen-routed-moe-noop-20260911/incident-gpu-resets.txt`.
Lesson for future shader bring-up: a shader that computes device addresses
arithmetically must be smoke-tested with a known-good scalar path or a
bounds check before full-dispatch runs.

## 7. Promotion attempt for the IQ4 native kernel (same session) — NO-GO

The validated `NATIVE_R4` kernel was wired behind an opt-in
`DS4_QWEN_IQ4_NATIVE=1`, and a Q8_0-contract sibling was built:

| path | island GPU p50 | contract vs F32 oracle | greedy behavior |
|---|---:|---|---|
| production rows4 (Q8_0/int-dot) | 0.1797 | 3.8e-3 rms | control |
| native F32 (new) | **0.1096** | **4.6e-7 rms** | flips broadly |
| native Q8 (Q8_0 dequant in-kernel) | 0.2385 | 3.8e-3 (matches control) | n/a (slower) |
| Q8 reconstruct -> native F32 | ~0.111 | values 3.8e-3; output vs control 1.2e-7 | still flips |

In-graph with the F32 path enabled: `batch_moe_m1_down` **8.452 -> 7.219
ms/token**, `batch_moe_m1_mid_quant` 0.066 -> 0 (skipped), decode TOTAL
62.12 -> 60.23 ms (-3.0 %); fixed-token steady **15.35 -> 15.72 tok/s**
(+2.4 %).  But the 2-prompt x 4-context **greedy** matrix is only **3/8
byte-identical** (story ctx 512/2048 and security ctx 512/2048/8192 diverge
from the first tokens), against the QSA split-K precedent of 6/8.

**Decision: NO-GO for the default.**  The F32 activation is numerically
better than the Q8_0 default (4.6e-7 vs 3.8e-3 against the F32 oracle), but
it changes model behavior broadly, and llama.cpp's own M=1 routed path uses
quantized (Q8_1) activations, so the Q8_0 contract is the closer production
reference.  The native F32 kernel and path stay in the tree as an
experimental diagnostic (`DS4_QWEN_IQ4_NATIVE=1`); the promoted default is
unchanged.  The Q8_0-contract native kernel is numerically identical to the
control but slower (0.2385 ms), and the reconstruct->F32 hybrid still flips
trajectories through FMA association.  Any future speed campaign for this
family must reproduce the int-dot association inside the native architecture
(bit-exact), not only the quantized values.

### 7.1 Bit-exact native architecture (attempted: correct, but slower)

Bench-only shader
`vk_matvec_iq4_nl_q8_0_selected_native_bitexact.comp` (Wave64, 4 rows x 16
lanes, lane s owns weight byte `qs[s]` = values s and s+16, whole-slot
activation staged as int8 LDS, LDS codebook, no per-block barriers) reproduces
the production arithmetic exactly: per block S is the exact int32 sum of the
32 codebook/int8 products (integer addition is order-independent) and the
epilogue is the same `row_sum += f16(d_w) * f16(d_x) * float(S)` expression.

Result: **bit-exact** (`IQ4_WAVE32_BITEXACT max_abs=0 diff_values=0` over
25,600 randomized outputs against the production control), but **slower**:
GPU p50 **0.2469 ms vs 0.1796 ms (0.73x)**.  After optimizing the staging
(int8 LDS, LDS codebook, hoisted row base) the kernel reaches VGPR 40 and 22
subgroups/SIMD (better occupancy than production's 64/16), yet the production
packed kernel is tighter (482 vs 1037 static instructions, VALU 176 vs 570).

Conclusion: the routed IQ4 M=1 production kernel has no free speedup that
preserves trajectories.  The F32 native 1.64x is inherently tied to dropping
the integer contract, so the family stays as-is unless a product decision
accepts the F32 behavioral change (`DS4_QWEN_IQ4_NATIVE=1`).

## 8. Exactly one next recommendation

The measurement is closed and the F32 default is rejected; the open work is
a **bit-exact native architecture** for the routed M=1 kernels:

1. Keep the IQ4 native F32 kernel as the opt-in diagnostic; do not flip the
default.  If a future session wants the +2.4 % anyway, the decision needs an
explicit acceptance of the 3/8 greedy-matrix divergence (this handoff is the
witness), which is a product decision, not a kernel one.
2. The IQ2_XS gate/up native port has the same contract question; measure it
with the same island + greedy/contract matrix before any wiring.
3. Do not touch QSA, GDN/HC, prefill, shared expert, TP, MTP, or the frozen
paths.

## 8. Reproduce

```
# boundary calibration
/tmp/qwen_native_gdn_hc_truth --op noop --warmup 10 --samples 101

# native body fit (chain 1..32)
/tmp/qwen_native_mul_mat_id_truth --op iq2 --chain 16 --warmup 10 --samples 101
/tmp/qwen_native_mul_mat_id_truth --op iq4 --chain 16 --warmup 10 --samples 101

# ds4 controls
DS4_QWEN_IQ2_SKINNY_ROWS_BENCH_ONLY=1 ./tests/test_qwen_vk_microbench
DS4_QWEN_IQ4_SKINNY_ROWS_BENCH_ONLY=1 ./tests/test_qwen_vk_microbench

# candidate (returns rc=1 while the old quarantined shaders fail validation)
DS4_QWEN_IQ4_WAVE32_BENCH_ONLY=1 ./tests/test_qwen_vk_microbench
```

Native harness build lines are in the tool headers; both were rebuilt this
session against `/home/terminator/llama.cpp/build/bin`.

## 9. Artifacts

`docs/handoffs/artifacts/qwen-routed-moe-noop-20260911/`:

- `native-noop{7,14}.log` — boundary calibration;
- `native-chain-iq2.txt`, `native-chain-iq4.txt`, `native-chain2.log` — chain fits;
- `native-iq{2,4}-noop-session.log`, `...-logger*.{out,err}` — native runs;
- `ds4-iq2-skinny.log`, `ds4-iq4-skinny.log`, `ds4-iq4-wave32-variants.log`,
  `ds4-iq4-native-candidate.log`, `ds4-iq4-native-fixed{2,}.log` — ds4 controls/candidate;
- `incident-gpu-resets.txt` — the candidate bring-up fault record;
- `session-before-*.txt`, `dmesg-after-routed-moe.txt`.

Harness source changes: `tools/qwen_native_mul_mat_id_truth.cpp` (`--chain`),
`tests/test_qwen_vk_microbench.c` (NATIVE_R4 candidate + corrected oracle),
`Makefile` + new shader.
