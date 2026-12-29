# Qwen IQ4 PIPE3 deeper-prefetch experiment

Date: 2026-09-03

Device: AMD Radeon 780M Graphics / RADV PHOENIX / GFX1103

Reference: [HANDOFF-2026-09-03-qwen-iq4-pipe2.md](HANDOFF-2026-09-03-qwen-iq4-pipe2.md)

## Decision summary

`PIPE3_PREFETCH2` was implemented as one quarantined latency-hiding experiment. It preserves the winning PIPE2-PINGPONG geometry and narrow load mechanism, and does not modify the existing PINGPONG shader.

The answer to the only performance question is **no**: PIPE3 does not beat the PINGPONG control at approximately 196 us. In the final same-session capture it measured 233.203 us GPU p50 versus 196.814 us for PINGPONG. A second interleaved session measured 232.682 us versus 196.453 us. PIPE3 is therefore about 18.5% slower than the real performance baseline, even though it is faster than CTRL and PIPE2-B.

Final classification:

`PIPE3_DEEPER_PREFETCH = SATURATED`

The final ACO does contain a non-trivial future-load window: a steady-state `N+2` load is issued before the current block's LDS loads, unpack/index work, dot, and staging sequence. However, the first full VMEM wait for the future weight bytes is not later than PINGPONG's; it is earlier in the expanded body. The extra register rotation, duplicated helper control flow, address arithmetic, and VMEM/SMEM instruction footprint dominate. This is useful evidence that PINGPONG is near the useful latency-hiding limit on this shape, not evidence that the source schedule alone is sufficient.

CTRL remains the production default. PINGPONG remains the performance control and stays quarantined behind its existing selector. PIPE3 is also default-off and is not a new baseline.

Recommendation for exactly one next experiment: implement a quarantined `PACKED_IQ4_LDS` representation that keeps the narrow BDA loads but stores IQ4 `qs` as packed `uint32` words in LDS/registers and extracts the packed dot input directly, eliminating the byte-oriented materialization overhead. Do not implement that experiment in this handoff.

## Scope and implementation

New shader: [vk_matvec_iq4_nl_q8_0_selected_rows4_pipe3.comp](../../vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe3.comp)

Selector: `DS4_QWEN_EXPERIMENTAL_IQ4_PIPE3_PREFETCH2=1` (default off).

The implementation preserves:

- Wave32, `local_size_x = 32`, four rows per workgroup, eight lanes per row;
- Q8_0 activation reuse across the same four rows;
- native IQ4_NL block layout and the existing narrow BDA `global_load_u8`/`global_load_u16` mechanism;
- `dotPacked4x8EXT`, clustered DPP reduction, half scales, and output arithmetic;
- expert addressing, TP/EP push constants, dispatch grid, and output addressing;
- the same byte-oriented LDS representation and exactly two LDS ping-pong slots;
- zero descriptor changes, zero F32 matvec path, zero repacking, and zero vector weight loads.

The new shader has three register state sets (`first`, `pref`, and `future`) but no third LDS slot. The first three blocks are primed as block 0, block 1, and block 2. Block 0 is staged into LDS slot 0. In steady state, the register `future` holds `N+2`; it is rotated into `pref`, a new `N+2` is issued into `future`, the current `N` is consumed from LDS, and `pref` is materialized into the alternate LDS slot. A barrier then protects the next current-slot read.

The existing `vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_pingpong.comp` source was not changed. No `PIPE3_PREFETCH2_EXPLICIT` second variant was created: ACO did not pull every future load's wait immediately next to its issue, so the first variant provided enough evidence to classify the deeper-lookahead hypothesis without creating another variant.

The selector rejects PIPE3 combined with SIMPLE, PINGPONG, PIPE2-B, or the older IQ4 v2 probes and falls back to CTRL for ambiguity. The selector banner confirms PIPE3 only when the new path is actually active.

## Exact pipeline schedule

For `K=640`, there are 20 Q8/IQ4 blocks per output row.

### Prologue

1. Load block 0 into `first`.
2. Load block 1 into `pref`.
3. Load block 2 into `future`.
4. Materialize block 0 into LDS slot 0 and cross the initial barrier.

### Steady state

For current block `N` after the first iteration:

1. Copy the register state for `N+2` from `future` to `pref`.
2. Issue the next block (`N+2`) narrow activation/weight loads into `future`.
3. Load the already-staged `N` from the current LDS slot.
4. Unpack IQ4 nibbles and Q8 bytes, issue the q-value table loads, execute `dotPacked4x8EXT`, and perform the clustered DPP reduction.
5. Scale and accumulate the current block.
6. Materialize `N+1` from `pref` into the alternate LDS slot.
7. Cross the barrier and rotate the two LDS slots.

The final ISA confirms the ordering of future VMEM issue before current LDS/math work. It does not confirm that all future data remains un-waited until after the dot: the first full VMEM wait ladder for the future weight bytes still occurs before that dot, as documented below.

## Final ACO/RADV comparison

Capture: `DS4_VK_CAPTURE_INTERNAL_REPS=1`, same shader session and same device. Static values are from final RADV ACO `stats.txt`/`Assembly.txt`.

| static metric | CTRL | PIPE2_PINGPONG | PIPE3_PREFETCH2 |
|---|---:|---:|---:|
| SGPRs | 108 | 108 | 108 |
| VGPRs | 64 | 64 | 64 |
| SGPR spills | 0 | 0 | 0 |
| VGPR spills | 0 | 0 | 0 |
| LDS | 1024 B | 1024 B | 1024 B |
| subgroups/SIMD | 16 | 16 | 16 |
| code size | 1632 B | 2588 B | 4052 B |
| instructions | 311 | 501 | 784 |
| branches | 11 | 25 | 39 |
| static VMEM | 12 | 19 | 33 |
| static SMEM | 10 | 14 | 22 |
| static `s_waitcnt` | 23 | 26 | 32 |
| static `ds_load` | 9 | 9 | 9 |
| static `ds_store` | 7 | 9 | 9 |
| packed dots | 1 | 1 | 1 |
| clustered DPP adds | 3 | 3 | 3 |
| ACO latency | 10862 | 4646 | 4876 |
| ACO inverse throughput | 1358 | 932 | 1040 |

PIPE3 remains at 64 VGPR, 108 SGPR, 16 subgroups/SIMD, and zero spills, so the result is not a register-spill failure. The cost is code and instruction footprint: versus PINGPONG, code size grows 56.6%, instructions 56.5%, static VMEM 19 to 33, static SMEM 14 to 22, and branches 25 to 39. LDS traffic stays at 9 loads and 9 stores; no third LDS buffer was added.

The loop remains a 20-block loop for `K=640`. The PINGPONG backedge is `s_branch BB61` at assembly line 545. The PIPE3 backedge is `s_branch BB118` at assembly line 862. PIPE3 adds explicit lookahead/rotation branches around that loop; it does not change rows/WG or convert the loop to a Kx2 compute body.

## Annotated load-to-wait evidence

The line numbers below refer to the preserved final capture bundle. “First full VMEM wait” means the first steady-state `s_waitcnt vmcnt(0)` reached before the current dot. “Late rotation fence” is the later `s_waitcnt vmcnt(0)` immediately before the register-state rotation/materialization completion. The late fence must not be mistaken for proof that no earlier VMEM wait occurred.

| path/event | issue line | first full VMEM wait | late rotation fence | approximate distance, issue → first / late |
|---|---:|---:|---:|---:|
| PING future activation | 265 | 478 | 520 | 213 / 255 assembly lines; about 198 / 235 instruction lines |
| PING future weight `d` | 325 | 478 | 520 | 153 / 195 lines; about 146 / 183 instructions |
| PING future weight bytes | 339–340 | 478 | 520 | 138–139 / 180–181 lines; about 132–133 / 169–170 instructions |
| PIPE3 future activation (`N+2`) | 565 | 791 | 856 | 226 / 291 lines; about 208 / 263 instructions |
| PIPE3 future weight `d` (`N+2`) | 667 | 791 | 856 | 124 / 189 lines; about 118 / 173 instructions |
| PIPE3 future weight bytes (`N+2`) | 692–693 | 791 | 856 | 98–99 / 163–164 lines; about 93–94 / 148–149 instructions |

### PINGPONG steady state

The representative PINGPONG path issues the future activation at line 265, the future weight scale at line 325, and future weight bytes at lines 339–340. Current LDS loads begin at lines 420–422 and 436–438. Nibble/index unpack and address work occupies the following region; four q-value `buffer_load_b32` operations are issued at lines 459–462. The VMEM wait ladder is at lines 471, 473, and 478. The current dot is line 481, DPP reduction is lines 485–488, and scale/accumulate is lines 502–504. The late materialization fence is line 520.

Thus the PINGPONG source ordering exposes substantial work between the future issue and the late staging fence. The first full VMEM wait is earlier, at line 478, so the dot/DPP/scale must only be credited to the later state-rotation distance, not to the first full wait.

### PIPE3 steady state

For the no-`expert_bases` path used by the direct fixture, the representative PIPE3 body issues future activation `N+2` at line 565, future weight `d` at line 667, and future weight bytes at lines 692–693. Current LDS loads are lines 738–747. The current unpack/index and LDS address work is lines 748–770; q-value buffer loads are lines 772–775. The VMEM wait ladder is lines 784, 786, and 791. The current dot is line 794, DPP reduction is lines 798–801, and scale/accumulate is lines 814–817. Materialization stores occupy lines 829–852, with the late rotation fence at line 856.

This is a real source/ISA overlap window: future `N+2` traffic is issued before current LDS loads, unpack, and table-load issue. But the first full wait for the future weight bytes is only about 93–94 instruction lines after issue, versus about 132–133 for PINGPONG. The dot/DPP/scale work occurs after that first full wait and before the later rotation fence. ACO therefore did not produce the required larger *true future-weight wait window*. It produced more live pipeline state and later cleanup work instead.

This distinction is why the source-level lookahead is not called a performance success. The final ISA, not the source order, determines the conclusion.

## Same-session interleaved microbench

Command:

`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json DS4_QWEN_IQ4_PIPE2_BENCH_ONLY=1 ./tests/test_qwen_vk_microbench`

The harness interleaves all candidates in one process with one fixture and one timestamp pool. It uses 51 measured iterations after 5 warmups, `K=640`, `in_dim=640`, `out_dim=2560`, 10 selected experts/slots, Decode `N=1`, Wave32/local32, rows4, grid `640x10`, and logical weight span `9,216,000` bytes.

Final capture-session values:

| path | GPU p50 | GPU p95 | GPU min | host p50 | logical GPU GB/s | max_abs |
|---|---:|---:|---:|---:|---:|---:|
| CTRL | 0.278770 ms | 0.281896 ms | 0.274882 ms | 0.327954 ms | 33.060 | 0 |
| PIPE2_PINGPONG control | 0.196814 ms | 0.197295 ms | 0.193287 ms | 0.245883 ms | 46.826 | 0 |
| PIPE2-B context | 0.243423 ms | 0.244264 ms | 0.238854 ms | 0.292814 ms | 37.860 | 0 |
| PIPE3_PREFETCH2 | 0.233203 ms | 0.233884 ms | 0.229997 ms | 0.282273 ms | 39.519 | 0 |

The second non-capture session measured CTRL `0.278609 ms`, PINGPONG `0.196453 ms`, PIPE2-B `0.243022 ms`, and PIPE3 `0.232682 ms` GPU p50, with `max_abs=0` for every candidate. PIPE3 is `18.489%` slower than PINGPONG in the final capture and has `15.605%` lower logical GPU throughput. It does not enter the 185–195 us “small win” band; it is a clear regression against the 196 us control.

The 242–243 us PIPE2-B result remains the historical vector-load comparison, not a baseline. PIPE3's 233 us result also does not change the authority ordering:

`PIPE2_PINGPONG (~196 us) < PIPE3_PREFETCH2 (~233 us) < PIPE2-B (~243 us) < CTRL (~279 us)`.

## Correctness and safety gates

Passed:

- `glslangValidator -V --target-env vulkan1.3 -Os` for the new shader;
- `spirv-val --target-env vulkan1.3 vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe3.spv`;
- `make vulkan-shaders`;
- `make tests/test_qwen_vk_microbench -j2`;
- `make tests/test_vulkan_parity -j2`;
- `make vulkan -j8`;
- direct exact synthetic fixture for CTRL/SIMPLE/PINGPONG/PIPE2-B/PIPE3: every path `max_abs=0` against expected `-66560`;
- `DS4_VK_QWEN_EXPERT_ROUTER_REDUCE_ONLY=1` with PIPE3 selected: **43 checks, 0 failures**;
- ambiguous PIPE3 + PINGPONG selector test: selector explicitly fell back to CTRL and the router gate remained **43 checks, 0 failures**.

Final captures and logs contain no `DEVICE_LOST`, GPUVM fault, or device fault. PIPE3 has zero SGPR spills, zero VGPR spills, and zero scratch allocation.

The full 1956-check parity suite, Hello `-n 8`, Hello `>=128`, ENSO, and steady-state Qwen profile were not rerun for PIPE3 because the user-required promotion condition was not met: PIPE3 did not beat PINGPONG. The direct fixture and focused router gate are the correctness evidence for this losing experiment.

## Files and evidence

Implementation:

- [PIPE3 shader](../../vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe3.comp)
- [generated PIPE3 SPIR-V](../../vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe3.spv)
- [generated PIPE3 SPIR-V header](../../vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe3.spv.h)
- [Vulkan selector integration](../../ds4_vulkan.c)
- [same-session benchmark harness](../../tests/test_qwen_vk_microbench.c)

Durable final capture bundle: [artifacts/qwen-iq4-pipe3-20260903](artifacts/qwen-iq4-pipe3-20260903). It contains final CTRL, PINGPONG, and PIPE3 ACO IR, assembly, NIR, props, stats, the capture-session benchmark log, focused router parity log, and ambiguous-selector log. The live capture directory was `/tmp/ds4-pipe3-capture/`; the bundle is the preserved copy used by this handoff.

No E2E/profile claim is made for PIPE3 because it did not beat the PINGPONG control. The performance decision is complete for this depth: retain PINGPONG as the comparison authority, retain CTRL as production default, and take only the single packed-LDS experiment named above if the next transaction-oriented probe is authorized.
