# Qwen IQ4 PIPE2 latency-hiding experiment

Date: 2026-09-03

Device: AMD Radeon 780M Graphics / RADV PHOENIX / GFX1103

Reference: [AUDIT-2026-09-03-qwen-iq4-final-isa-gap-v3.md](../audits/AUDIT-2026-09-03-qwen-iq4-final-isa-gap-v3.md)

## Decision summary

The controlled experiment confirms that the IQ4 rows4 kernel can benefit materially from deeper load/consume overlap, but the first source-level Kx2 form is not sufficient by itself.

- `PIPE2_SIMPLE` reduced the source loop from 20 one-block iterations to 10 two-block iterations, but final ACO still emitted immediate load-specific waits. It measured a repeatable small win: about 266 us GPU p50 versus 279 us for CTRL.
- `PIPE2_PINGPONG` kept the same Wave32/rows4 geometry, narrow BDA loads, Q8_0 path, integer dot, and reduction, but staged block N+1 in the alternate LDS slot while consuming block N. Final ACO shows the intended prefetch distance and the kernel measured about 196 us GPU p50.
- Both variants are correct on the direct fixture, have zero spills, use 1024 B LDS, and preserve the production selector default.

Classification:

`PIPE2_LATENCY_HIDING = CONFIRMED` via `PIPE2_PINGPONG`; `PIPE2_SIMPLE` alone is `PARTIALLY_SUPPORTED` because ACO rescheduled its loads back into the original dependency pattern.  The follow-up `PIPE2-B` transaction-width probe is now implemented and measured: `PIPE2_B_TRANSACTION_WIDTH = PARTIALLY_SUPPORTED` — aligned vector loads reach the final ISA and beat CTRL, but the added unpack/materialization cost remains slower than PINGPONG.

Recommendation: keep CTRL as production default and keep SIMPLE, PINGPONG, and PIPE2-B quarantined behind their environment flags.  PIPE2-B is ready for the next decision (leaner vector-LDS representation versus closing the experiment family); its current result does not justify promotion over PINGPONG, and PINGPONG itself remains subject to the unresolved determinism policy.

## Scope and implementation

### PIPE2-A SIMPLE

New shader: `vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2.comp`.

The implementation preserves:

- Wave32, `local_size_x = 32`, four rows per workgroup, eight lanes per row;
- the existing expert/EP addressing, including the `expert_bases` branch;
- the current IQ4_NL block layout and narrow per-lane BDA loads;
- Q8_0 activation loading and reuse across the same four output rows;
- `dotPacked4x8EXT`, clustered subgroup reduction, half scales, output addressing, grid, TP/EP push constants, and descriptor/BDA model.

The only intended hot-loop change is two staging slots and `block += 2`: activation and weight block A are loaded, then block B is loaded, one barrier is issued, and A/B are consumed independently. The two block sums use separate temporaries. No load-width, descriptor, F32, row-count, wave-size, grid, or production CTRL change was made.

### PIPE2_PINGPONG

New separate shader: `vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_pingpong.comp`.

This is not silently combined with SIMPLE. It uses `DS4_QWEN_EXPERIMENTAL_IQ4_PIPE2_PINGPONG=1` and keeps the same geometry and load mechanism. It primes LDS buffer 0, then each loop iteration:

1. issues block N+1 loads into temporary registers;
2. reads/decodes/dots/reduces/scales the already staged block N from the other LDS slot;
3. waits as required and materializes the prefetched registers into the next LDS slot;
4. crosses a barrier before the next iteration.

The direct FMA epilogue was kept equivalent to CTRL (`v_fma_mix_f32` plus `v_fmac_f32` in final ACO), avoiding an accidental arithmetic-path change. The source and generated SPIR-V are wired into the shader lists, pipeline registry, and selector. CTRL remains selected unless an experimental flag is explicitly set; ambiguous PIPE2 flags fall back to CTRL.

Selectors:

- `DS4_QWEN_EXPERIMENTAL_IQ4_PIPE2_SIMPLE=1`
- `DS4_QWEN_EXPERIMENTAL_IQ4_PIPE2_PINGPONG=1`
- `DS4_QWEN_EXPERIMENTAL_IQ4_PIPE2_B=1`

The PIPE2 flags must not be combined. Existing IQ4 v2 flags are also treated as incompatible with PIPE2 and fall back to CTRL.  The selector now enforces this for SIMPLE/PINGPONG/B, including B plus an older IQ4 v2 flag.

## Final ACO ISA comparison

The capture is from the final code after the epilogue correction. All three pipelines use the exact measured rows4 shape and the same device.

| metric | CTRL | PIPE2_SIMPLE | PIPE2_PINGPONG |
|---|---:|---:|---:|
| SGPRs | 108 | 108 | 108 |
| VGPRs | 64 | 64 | 64 |
| SGPR spills | 0 | 0 | 0 |
| VGPR spills | 0 | 0 | 0 |
| LDS | 1024 B | 1024 B | 1024 B |
| subgroups/SIMD | 16 | 16 | 16 |
| code size | 1632 B | 2876 B | 2588 B |
| instructions | 311 | 548 | 501 |
| VMEM instructions | 12 | 23 | 19 |
| SMEM instructions | 10 | 14 | 14 |
| `s_waitcnt` total | 23 | 39 | 26 |
| static `ds_store` | 7 | 13 | 9 |
| static `ds_load` | 9 | 17 | 9 |
| static packed dots | 1 | 2 | 1 |
| static clustered DPP adds | 3 | 6 | 3 |
| representative useful work between future load issue and later wait | 0 dot / 0 DPP; 0–3 address ALU | 0 dot / 0 DPP; 0–3 address ALU | 1 dot / 3 DPP / scale-accumulate plus address-unpack work |
| dynamic K-block iterations at K=640 | 20 | 10 | 20 |
| ACO loop body | one block | two block bodies, step 2 | one current body plus next-block prefetch |

The `s_waitcnt` count includes both VMEM and LDS/SMEM-related waits. The VMEM and LDS counts above are static ACO assembly counts; they are not traffic-width claims. All IQ4 weight accesses remain the existing narrow `global_load_u16`/`global_load_u8` style where applicable. No descriptor-based wide weight load was introduced.

### Load-to-wait evidence

CTRL and SIMPLE do not demonstrate the desired overlap in the final ISA:

- CTRL's representative activation and scale loads reach a full `s_waitcnt vmcnt(0)` after approximately 0–3 intervening instructions. The intervening work is address/exec bookkeeping; no dot or DPP reduction is between the load and its wait.
- SIMPLE duplicates the staging work for A and B, but ACO still emits the same immediate per-load waits. Representative load-to-full-wait distances are again approximately 0–3 instructions. The loop trip count changed, but the dependency distance did not.

PINGPONG does demonstrate a different schedule. In the final `Assembly.txt`:

- the future activation load is at line 265;
- the future weight scalar load is at line 325 and the two future weight byte loads are at lines 339–340;
- current-buffer LDS loads begin at lines 420–422 and 436–438;
- the VMEM wait group is at lines 471, 473, and 478, followed by the current dot at 481 and clustered DPP operations at 485–488;
- the current scale/accumulate path is at lines 502–504;
- the staging fence before writing the prefetched values into the next LDS slot is at line 520.

Thus the first full wait after the future weight-byte issue is roughly 137–138 assembly instructions later, rather than 0–3. The future weight scalar issue to that wait is roughly 152 instructions. The later staging fence is roughly 180–254 instructions after the future weight/activation issues and occurs after current LDS/address work, dot/reduction, and scale/accumulate. There are partial waits in this path, so these are representative static distances, not a claim that every instruction is independent or that all dynamic paths have the same latency. The important fact is that ACO no longer places the future loads immediately before their consuming staging wait; it leaves current-block work and other independent address/unpack work in between.

This is the requested distinction: SIMPLE makes the source look like Kx2, while PINGPONG makes the final ACO schedule expose useful work between future VMEM issue and the later staging dependency.

## Same-session microbench

Command path: `DS4_QWEN_IQ4_PIPE2_BENCH_ONLY=1 ./tests/test_qwen_vk_microbench`.

The harness interleaves CTRL, SIMPLE, and PINGPONG in one process with one fixture and timestamp pool. It uses `N=51` measured iterations after five warmups, K=640, `in_dim=640`, `out_dim=2560`, 10 selected slots/experts, Decode N=1, Wave32/local32, rows4, grid `640x10`, and logical weight bytes `9,216,000`.

| path | GPU p50 | GPU p95 | GPU min | host p50 | host p95 | host min | GPU logical GB/s | host logical GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CTRL | 0.278649 ms | 0.288548 ms | 0.274882 ms | 0.328695 ms | 0.580518 ms | 0.312634 ms | 33.074 | 28.038 |
| PIPE2_SIMPLE | 0.266386 ms | 0.271516 ms | 0.262659 ms | 0.315984 ms | 0.406886 ms | 0.304664 ms | 34.596 | 29.166 |
| PIPE2_PINGPONG | 0.196213 ms | 0.198136 ms | 0.192606 ms | 0.245383 ms | 0.270574 ms | 0.232953 ms | 46.969 | 37.558 |

All three paths returned `max_abs=0` against the exact fixture expectation `-66560`. Two additional same-session runs kept the GPU p50 ranges at approximately CTRL 278.5–278.7 us, SIMPLE 265.8–266.2 us, and PINGPONG 196.4 us.

Relative to CTRL, SIMPLE is about 4.4% faster and falls in the “small improvement” band. PINGPONG is about 29.6% faster and is below the 225 us “major result” threshold.

## Correctness and required gates

Builds completed:

- `make vulkan-shaders`
- `make tests/test_qwen_vk_microbench tests/test_vulkan_parity -j2`
- `make vulkan -j8`

Results:

- Direct synthetic IQ4 fixture: CTRL/SIMPLE/PINGPONG all exact, `max_abs=0`, no spills.
- `EXPERT_ROUTER_REDUCE_ONLY`: `43 checks, 0 failures` with the PINGPONG selector active.
- Full current parity equivalent: `1956 checks, 0 failures` with `DS4_VK_ALLOW_FULL_PARITY=1`. The normal safety guard first blocked the run while GTT was above the drain threshold; the allowed run completed successfully. No `DEVICE_LOST`, GPUVM fault, or device fault appeared in the final log.
- Hello greedy `-n 8`: completed with 8 generated tokens; PINGPONG generation was 12.21 t/s.
- Hello greedy `>=128`: completed with 128 generated tokens; PINGPONG generation was 11.84 t/s.
- ENSO deterministic test (`-c32768 --think --temp 0 --seed 42`, 48 generated tokens): both CTRL and PINGPONG completed 48 tokens without a GPU fault. PINGPONG generation was 11.95 t/s versus CTRL 11.31 t/s.

The ENSO and Hello text streams were not byte-identical in this session. This is recorded as an inconclusive determinism caveat, not a demonstrated PIPE2 numerical failure: CTRL also produced different text across two same-seed Hello-8 reruns in the same environment. The exact GPU fixture and full numerical parity suite passed.

## Steady-state Qwen profile

The profile used the same model/session shape, `DS4_QWEN_PROFILE=1`, timestamp collection, dispatch counting, rows4, and the selected PINGPONG or CTRL path. The steady-state sample is token position 77; token 75 includes first/warm behavior.

| steady-state metric | CTRL | PIPE2_PINGPONG |
|---|---:|---:|
| IQ4 dispatch time | 276.95 us | 193.21 us |
| IQ4 total | 13.29 ms | 9.27 ms |
| routed MoE GPU stage | 30.89 ms | 26.85 ms |
| total GPU/profile token | 86.27 ms | 82.47 ms |
| generation | 12.62 t/s | 13.51 t/s |
| dispatches / barriers | 2326 / 1954 | 2326 / 1954 |

The IQ4 component is approximately 30.2% lower in the steady profile, MoE is approximately 4.0 ms lower, and total measured GPU/profile time is approximately 3.8 ms lower. The host-side profile entry for MoE is command overhead; the routed-MoE comparison above is the GPU timestamp total.

## PIPE2-B transaction-width follow-up (implemented and measured)

PIPE2-B is the separate transaction/coalescing experiment requested after PIPE2-A.  It is a new shader, not a modification of CTRL or PINGPONG:

`vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_b.comp`

The base schedule is PIPE2-PINGPONG: Wave32, local size 32, four rows per workgroup, Q8_0 activation reuse, two LDS slots, `dotPacked4x8EXT`, clustered reduction, and the same push-constant/addressing ABI.  The only intended data-path change is the IQ4 `qs[16]` staging load:

1. `uvec4` / `global_load_b128` when `qs_addr` is 16-byte aligned;
2. `uvec2` / `global_load_b64` when it is 8-byte aligned;
3. `uint` / `global_load_b32` when it is 4-byte aligned;
4. the original two-byte-per-lane `u8` fallback for the other offsets forced by the 18-byte block stride.

The scalar f16 `d` load is unchanged.  Every vector load stays within the 16-byte `qs` payload, so the alignment path does not over-read the final BDA block.  The existing byte-addressed LDS layout is retained to keep the consumer/reduction comparison meaningful.  The selector is opt-in through `DS4_QWEN_EXPERIMENTAL_IQ4_PIPE2_B=1`; CTRL remains the default.

### Same-session comparison against the previous PIPE2-PINGPONG state

The run used the same synthetic fixture, command order, timestamp pool, `N=51` measured iterations after five warmups, `in_dim=640`, `out_dim=2560`, 10 selected slots, and the 9,216,000-byte logical weight span.  Values below are GPU timestamp medians from the final capture run:

| path | GPU p50 | GPU p95 | GPU min | logical GPU GB/s | max_abs |
|---|---:|---:|---:|---:|---:|
| CTRL | 0.277247 ms | 0.279090 ms | 0.274041 ms | 33.241 | 0 |
| PIPE2_PINGPONG (previous state) | 0.196012 ms | 0.196573 ms | 0.192726 ms | 47.017 | 0 |
| PIPE2-B | 0.242140 ms | 0.243142 ms | 0.237892 ms | 38.061 | 0 |

Relative to CTRL, PIPE2-B reduces GPU p50 by **12.66%** and raises logical throughput by **14.50%**.  Relative to the previous PINGPONG state, PIPE2-B is **23.53% slower** and has **19.05% lower** logical throughput.  PIPE2-B therefore demonstrates a useful transaction-width effect over CTRL, but does not improve the best latency-hiding schedule.

### Final ACO/RADV evidence

The B pipeline capture reports the same occupancy class as the prior paths and no spills:

| static metric | CTRL | PIPE2_PINGPONG | PIPE2-B |
|---|---:|---:|---:|
| SGPRs / VGPRs | 108 / 64 | 108 / 64 | 108 / 64 |
| SGPR/VGPR spills | 0 / 0 | 0 / 0 | 0 / 0 |
| LDS | 1024 B | 1024 B | 1024 B |
| subgroups/SIMD | 16 | 16 | 16 |
| code size | 1632 B | 2588 B | 3864 B |
| instructions | 311 | 501 | 719 |
| VMEM / SMEM instructions | 12 / 10 | 19 / 14 | 19 / 14 |
| static `s_waitcnt` | 23 | 26 | 30 |
| static `ds_store` / `ds_load` | 7 / 9 | 9 / 9 | 23 / 9 |
| static packed dots | 1 | 1 | 1 |

The final B assembly contains `global_load_b32`, `global_load_b64`, and `global_load_b128` paths in addition to the unaligned `global_load_u8` fallback.  The vector issue is therefore present in final ISA, but its code-size, branching, byte-unpack, and LDS-materialization overhead is visible: B grows from 501 to 719 instructions and from 9 to 23 static LDS stores versus PINGPONG.  This explains why the transaction improvement does not beat the previous PINGPONG result.  As with PIPE2-A, the binaries contain no hardware `s_barrier`; the wait counts are static ACO census values, not dynamic stall measurements.

### PIPE2-B correctness and integration gates

- Direct CTRL/SIMPLE/PINGPONG/B fixture: all `max_abs=0` against `-66560`.
- `DS4_VK_QWEN_EXPERT_ROUTER_REDUCE_ONLY=1` with B selected: **43 checks, 0 failures**.
- Full parity with `DS4_VK_ALLOW_FULL_PARITY=1` and B selected: **1956 checks, 0 failures**.
- `Hello -n 8`, greedy seed 42: exit 0, 8 generated tokens, B selector banner active; no `DEVICE_LOST` or GPU fault in the run.
- Ambiguous `PIPE2_B + PIPE2_PINGPONG`: selector explicitly falls back to the CTRL rows4 path and the 43-check router gate still passes.
- `make vulkan-shaders`, `make tests/test_qwen_vk_microbench -j2`, `make tests/test_vulkan_parity -j2`, and `make vulkan -j8`: passed; only pre-existing compiler warnings remain.

Evidence from this run is in `/tmp/ds4-pipe2-b-capture/`, `/tmp/ds4-pipe2-b-bench.log`, `/tmp/ds4-pipe2-b-router-parity.log`, `/tmp/ds4-pipe2-b-full-parity.log`, and `/tmp/ds4-pipe2-b-hello8.log`.

### Decision status and next choices

`PIPE2_B_TRANSACTION_WIDTH = PARTIALLY_SUPPORTED`:

- **Supported:** aligned descriptor-width loads are emitted by ACO, correctness is exact on focused and full parity gates, occupancy remains 64 VGPR / 0 spills / 16 subgroups, and B is faster than CTRL on the same-session microbench.
- **Not supported as a promotion:** B loses clearly to PIPE2-PINGPONG, and its extra LDS stores/branches make the implementation substantially larger.

Recommended next decision: keep PINGPONG as the best experimental latency path and CTRL as production default while the determinism policy remains unresolved.  If transaction-width work continues, the next probe should reduce B's materialization overhead — for example, a packed-word LDS representation or a compile-time/alignment-specialized variant — and must be judged against this exact CTRL/PINGPONG/B table.  Do not interpret the B result as evidence of DRAM saturation; the environment still lacks the L0/L1/VMEM utilization counters needed to prove that mechanism.

## Files and captured evidence

Implementation:

- [PIPE2_SIMPLE shader](../../vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2.comp)
- [PIPE2_PINGPONG shader](../../vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_pingpong.comp)
- [PIPE2-B shader](../../vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_b.comp)
- [Vulkan selector integration](../../ds4_vulkan.c)
- [same-session benchmark harness](../../tests/test_qwen_vk_microbench.c)

Final capture bundle: [artifacts/qwen-iq4-pipe2-20260903](artifacts/qwen-iq4-pipe2-20260903). It contains final CTRL/SIMPLE/PINGPONG ACO assembly, ACO IR, NIR, props, stats, the capture log, the final microbench run, full parity, Hello, ENSO, and steady-state profile logs.  PIPE2-B's follow-up capture and logs are listed in the PIPE2-B section above under `/tmp/ds4-pipe2-b-*`.

The final production decision is intentionally deferred. PIPE2 has established the latency-hiding result, and PIPE2-B has now completed the separate transaction/coalescing experiment.  Wide IQ4 `qs` loads are implemented only in the opt-in B path; CTRL remains production default and PINGPONG/B remain quarantined pending the determinism and follow-up scheduling decisions recorded above.
