# Qwen IQ4 PACKED_IQ4_LDS — promotion handoff

Date: 2026-09-03

Promotion validation: 2026-09-04

Device: AMD Radeon 780M Graphics / RADV PHOENIX / GFX1103

Reference: [HANDOFF-2026-09-03-qwen-iq4-pipe3.md](HANDOFF-2026-09-03-qwen-iq4-pipe3.md)

## Decision summary

The single transaction-oriented follow-up selected after PIPE3 was implemented
and subsequently promoted:

`PACKED_IQ4_LDS = PROMOTED_DEFAULT`

It beats the real PINGPONG control on the exact same-session fixture:

- PACKED_IQ4_LDS: **179.782 us GPU p50**
- PIPE2_PINGPONG: **196.774 us GPU p50**
- improvement: **9.451%**

The win is not a deeper-prefetch win.  The shader retains PINGPONG's one-block
lookahead and narrow BDA loads.  It removes the byte-oriented IQ4 `qs` LDS
materialization: each 8-lane sublane stores its two loaded bytes as one packed
`uint32`, and the consumer extracts the four nibbles directly into the
`dotPacked4x8EXT` operand.  No vector weight load is present.

PACKED is now the production default for the supported Wave32/rows4 IQ4 path.
The existing CTRL shader, SIMPLE, PINGPONG, PIPE2-B, PIPE3, and the older
IQ4 register-only/hybrid probes remain opt-in experimental paths.  CTRL is
selectable with `DS4_QWEN_EXPERIMENTAL_IQ4_CTRL=1`; the existing selectors for
the other paths are unchanged.  The real-model same-seed stress passed; no new
shader variant is pending.  PINGPONG remains the historical performance
control, not a production baseline.

The validation experiment `PACKED_IQ4_LDS_DETERMINISM_STRESS` is complete:
the exact same-seed real-model matrix passed for CTRL, PINGPONG, and PACKED,
including byte-identical logits and identical greedy output streams.  The
normal Vulkan executor does not emit selected expert IDs in its standard log;
therefore this handoff does not claim a direct route-ID dump.  Route-dependent
behavior is covered by the exact logits/output comparison and the focused
router-selected parity gate (43 checks, 0 failures).

This handoff is closed.  The promotion is a selector-policy change only: no
shader ABI, grid, layout, or generated model artifact changed.  No additional
kernel experiment is recommended by this handoff.

## Scope and implementation

New shader:

[vk_matvec_iq4_nl_q8_0_selected_rows4_packed.comp](../../vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows4_packed.comp)

Selector: PACKED is selected by default when the Wave32/rows4 IQ4 path is
available.  `DS4_QWEN_EXPERIMENTAL_IQ4_PACKED_LDS=1` remains an explicit
backward-compatible selector for PACKED.

The remaining IQ4 A/B selectors are opt-in: `DS4_QWEN_EXPERIMENTAL_IQ4_CTRL`,
`DS4_QWEN_EXPERIMENTAL_IQ4_PIPE2_SIMPLE`,
`DS4_QWEN_EXPERIMENTAL_IQ4_PIPE2_PINGPONG`,
`DS4_QWEN_EXPERIMENTAL_IQ4_PIPE2_B`, and
`DS4_QWEN_EXPERIMENTAL_IQ4_PIPE3_PREFETCH2`, each set to `1`.
The older IQ4 v2 register-only/hybrid selectors
(`DS4_QWEN_EXPERIMENTAL_IQ4_MATVEC_REG` and
`DS4_QWEN_EXPERIMENTAL_IQ4_MATVEC_HYB`) are also opt-in.

The implementation preserves:

- Wave32, `local_size_x=32`, four rows per workgroup, and eight lanes per row;
- Q8_0 activation reuse across the four rows;
- native IQ4_NL layout and the existing narrow BDA `global_load_u8` / `global_load_u16` mechanism;
- `dotPacked4x8EXT`, clustered DPP reduction, half scales, and output arithmetic;
- expert addressing, TP/EP push constants, dispatch grid, and output addressing;
- exactly two LDS ping-pong slots;
- no descriptors, F32 matvec, repacking, third LDS slot, or vector weight path.

The existing PINGPONG source was not modified.  PACKED is based on its
schedule:

1. Prime LDS slot 0 with block 0.
2. At each loop iteration, issue the narrow loads for block `N+1` into registers.
3. Read block `N` from LDS, extract the packed IQ4 nibbles, build the dot operand, reduce, and accumulate.
4. Store block `N+1` into the alternate LDS slot as packed words.
5. Rotate the two slots at the barrier.

The packed `qs` representation is `sw_qpack[2][4][8]`, one dword per sublane.
Sublanes 0--3 address the low nibble plane and sublanes 4--7 address the high
nibble plane in the same four source words.  The total LDS allocation remains
1024 bytes because the activation/scale state and alignment dominate the
allocation class.

## Final ACO/RADV comparison

Capture command used `DS4_VK_CAPTURE_INTERNAL_REPS=1` with one internal
execution repetition.  The final files are in
[artifacts/qwen-iq4-packed-20260903](artifacts/qwen-iq4-packed-20260903).

| static metric | CTRL | PIPE2_PINGPONG | PIPE3_PREFETCH2 | PACKED_IQ4_LDS |
|---|---:|---:|---:|---:|
| SGPRs | 108 | 108 | 108 | 108 |
| VGPRs | 64 | 64 | 64 | 64 |
| SGPR spills | 0 | 0 | 0 | 0 |
| VGPR spills | 0 | 0 | 0 | 0 |
| LDS | 1024 B | 1024 B | 1024 B | 1024 B |
| subgroups/SIMD | 16 | 16 | 16 | 16 |
| code size | 1632 B | 2588 B | 4052 B | 2552 B |
| instructions | 311 | 501 | 784 | 482 |
| branches | 11 | 25 | 39 | 25 |
| static VMEM | 12 | 19 | 33 | 19 |
| static SMEM | 10 | 14 | 22 | 14 |
| `s_waitcnt` | 23 | 26 | 32 | 24 |
| `ds_load` | 9 | 9 | 9 | 6 |
| `ds_store` | 7 | 9 | 9 | 9 |
| packed dot | 1 | 1 | 1 | 1 |
| clustered DPP adds | 3 | 3 | 3 | 3 |
| ACO latency | 10862 | 4646 | 4876 | 4355 |
| ACO inverse throughput | 1358 | 932 | 1040 | 791 |

PACKED has the same occupancy class as PINGPONG: 64 VGPR, 108 SGPR,
16 subgroups/SIMD, and zero scratch/spills.  It is 36 bytes and 19
instructions smaller than PINGPONG, removes three static `ds_load` operations,
and reduces static `s_waitcnt` from 26 to 24.  VMEM and SMEM instruction counts
remain identical to PINGPONG because the global IQ4 loads are intentionally
unchanged.

The final PACKED assembly contains only narrow global loads:

- `global_load_u16` for the f16 scales;
- `global_load_u8` for the two IQ4 bytes per sublane;
- no `global_load_b32`, `global_load_b64`, or `global_load_b128`.

## Annotated load-to-wait evidence

The following line numbers are from the preserved final assembly files.  The
first full VMEM wait is the `s_waitcnt vmcnt(0)` in the current-block dot path;
the late fence is the later `vmcnt(0)` before the next LDS materialization.
Instruction distances count executable assembly lines between the issue and
the wait, excluding the endpoints.

| future state | PING issue | PING first / late wait | PING distance | PACKED issue | PACKED first / late wait | PACKED distance |
|---|---:|---:|---:|---:|---:|---:|
| activation `global_load_i8` | 265 | 478 / 520 | ~196 / ~233 | 269 | 458 / 502 | ~172 / ~211 |
| weight scale `global_load_u16` | 325 | 478 / 520 | ~144 / ~181 | 329 | 458 / 502 | ~120 / ~159 |
| weight bytes `global_load_u8` clause | 339--340 | 478 / 520 | ~130 / ~167 | 343--344 | 458 / 502 | ~106 / ~145 |

### PINGPONG representative body

The future activation is issued at line 265, the future weight scale at line
325, and the future weight bytes at lines 339--340.  Current LDS loads occupy
lines 420--422 and 436--438.  The current unpack/index and address work is
followed by four q-value table loads at lines 459--462.  The VMEM wait ladder is
at lines 471, 473, and 478; the current dot is line 481, DPP reduction is
485--488, scale/accumulate is 502--504, and the late materialization fence is
line 520.

### PACKED representative body

The future activation is issued at line 269, the future weight scale at line
329, and the future weight bytes at lines 343--344.  The current packed LDS
read is line 414; current activation/scale LDS reads are lines 440--441.  The
packed-byte and nibble extraction occupies lines 421--433, followed by the
same four q-value table loads at lines 435--438.  The VMEM wait ladder is at
lines 451, 453, and 458; the dot is line 461, DPP is 465--468,
scale/accumulate is 482--484, and the late staging fence is line 502.

The PACKED distances are shorter than PINGPONG's because the representation
eliminates work.  Therefore this ACO does not demonstrate a larger useful
future-load window.  The measured win is correctly classified as reduced
LDS/unpack/materialization overhead, not as a deeper software pipeline.

## Same-session interleaved microbench

Command:

`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json DS4_QWEN_IQ4_PIPE2_BENCH_ONLY=1 ./tests/test_qwen_vk_microbench`

The harness interleaves all six candidates in one process with one fixture and
one timestamp pool.  It uses 51 measured iterations after five warmups,
`K=640`, `in_dim=640`, `out_dim=2560`, 10 selected experts/slots, Decode
`N=1`, Wave32/local32, rows4, grid `640x10`, and logical weight span
`9,216,000` bytes.  The final capture run used the same order and captured
CTRL, PINGPONG, PIPE3, PIPE2-B, and PACKED.

| path | GPU p50 | GPU p95 | GPU min | host p50 | logical GPU GB/s | max_abs |
|---|---:|---:|---:|---:|---:|---:|
| CTRL | 0.279050 ms | 0.280974 ms | 0.276646 ms | 0.328044 ms | 33.026 | 0 |
| PIPE2_SIMPLE | 0.266587 ms | 0.269993 ms | 0.263901 ms | 0.315923 ms | 34.570 | 0 |
| PIPE2_PINGPONG control | 0.196774 ms | 0.198257 ms | 0.193207 ms | 0.246003 ms | 46.835 | 0 |
| PIPE2-B context | 0.243262 ms | 0.244705 ms | 0.238694 ms | 0.292574 ms | 37.885 | 0 |
| PIPE3_PREFETCH2 | 0.233163 ms | 0.235047 ms | 0.230117 ms | 0.282153 ms | 39.526 | 0 |
| PACKED_IQ4_LDS | **0.179782 ms** | **0.180423 ms** | **0.176415 ms** | **0.228953 ms** | **51.262** | 0 |

Relative to PINGPONG, PACKED is 8.635% lower in GPU p50, 8.995% lower in
GPU p95, and 9.452% higher in logical GPU throughput.  It is also 35.574%
faster than CTRL, but CTRL is not the relevant authority for this decision.
PIPE2-B remains a regression versus PINGPONG, and PIPE3 remains a deeper
prefetch regression; neither changes the control ordering.

Ordering in this exact capture:

`PACKED (~180 us) < PIPE2_PINGPONG (~197 us) < PIPE3 (~233 us) < PIPE2-B (~243 us) < CTRL (~279 us)`.

## Correctness and safety gates

Passed:

- `glslangValidator -V --target-env vulkan1.3 -Os` for the new shader;
- `spirv-val --target-env vulkan1.3` for the generated SPIR-V;
- `make vulkan-shaders`;
- `make tests/test_qwen_vk_microbench -j2`;
- `make tests/test_vulkan_parity -j2`;
- `make vulkan -j8`;
- exact direct synthetic fixture for all six microbench candidates:
  `max_abs=0` against `-66560`;
- `DS4_VK_QWEN_EXPERT_ROUTER_REDUCE_ONLY=1` with PACKED selected:
  **43 checks, 0 failures**;
- pre-promotion ambiguous PACKED + PINGPONG selector test: the selector
  reported the conflict, fell back to CTRL, and the focused gate remained
  **43 checks, 0 failures**; after promotion, ambiguous combinations fall
  back to the PACKED production default;
- full parity with `DS4_VK_ALLOW_FULL_PARITY=1` and PACKED selected:
  **1956 checks, 0 failures**.

The benchmark, focused parity, full parity, and E2E logs contain no
`DEVICE_LOST`, GPUVM fault, or device fault.  The final PACKED capture reports
zero SGPR spills, zero VGPR spills, and zero scratch allocation.

## Determinism stress closure

The recommended validation was run on 2026-09-03 as separate processes with
the same model, seed `42`, and the same Vulkan device.  Each path was selected
alone; no shader source or ABI was changed for the stress run.

The final matrix was 15/15 successful runs:

- CTRL, PINGPONG, and PACKED each ran Hello raw prompt twice with `-c 32
  --raw-prompt -n 8`, Hello raw prompt once with `-c 512 --raw-prompt -n
  128`, ENSO once with `-c 32768 --think -n 48`, and one steady profile with
  `-c 32768 --think -n 4`.
- Every generation reached its requested limit: 8, 128, 48, and 4 tokens,
  respectively.  No stress log contains `DEVICE_LOST`, `GPUVM`, a device
  fault, reset, or ring timeout.
- The two normalized Hello-8 repetitions were identical within CTRL and
  within PACKED/PINGPONG.  The normalized generated streams were identical
  across all three paths for Hello-8 (SHA-256
  `4423b1207c3991b47208ba89ac7981ffb675238dd58bf3445dbf952fd2338225`),
  Hello-128 (`4e9ee18d56794513fa2672262f097509edcb41a8d03bff383f3f7adb043956ed`),
  and ENSO-48 (`cacfee75d34ecac74a4aacba764deab2e88ebe89560d97487d1e899dbea9bf57`).

Full next-token logits were dumped after the same raw Hello prompt and after
the ENSO prompt.  CTRL, PINGPONG, and PACKED were byte-identical in both
cases:

| prompt | prompt tokens | argmax | argmax logit | identical JSON SHA-256 |
|---|---:|---|---:|---|
| Hello raw | 1 | token 0 (`!`) | 13.6413155 | `982b386df0adf79d322acb172e409415dff838e580d7b0a24dffd47294edc5ba` |
| ENSO | 75 | token 1596 (`We`) | 21.1816101 | `2b14b5f57ac79178e2159db5dcef3218e1d1a6f4a5262473015674e35300485d` |

The normal executor keeps the selected route on device and does not print
the ten selected expert IDs.  The legacy route-check environment variables
are rejected as unknown by the current policy validator, so direct host-ID /
device-ID equality is not asserted here.  The available evidence is therefore
bounded but strong: exact logits, exact route-dependent greedy streams, the
focused router-selected parity gate (`43 checks, 0 failures`), and zero safety
faults.

The steady profiles used the same token position (`pos=77`, `2326` dispatches,
`1954` barriers):

| path | IQ4 dispatch | total GPU/profile token | generation |
|---|---:|---:|---:|
| CTRL | 275.73 us | 86.39 ms | 12.48 t/s |
| PIPE2_PINGPONG | 188.98 us | 82.69 ms | 13.07 t/s |
| PACKED_IQ4_LDS | **175.33 us** | **81.71 ms** | 13.01 t/s |

PACKED is 7.22% faster than PINGPONG for the steady IQ4 dispatch in this
repeat, and 1.19% lower for the total profiled token.  Generation throughput
is effectively tied within run noise.  This closes the determinism stress as
`PACKED_IQ4_LDS_DETERMINISM_STRESS = PASSED_FOR_THIS_EXACT_PROTOCOL` and
leaves the performance classification as `PACKED_IQ4_LDS = CONFIRMED`.

## Default promotion

After the stress closure, the Vulkan selector was changed so that no IQ4
experiment flag selects PACKED automatically whenever the existing Wave32,
clustered-DPP, and integer-dot capability path is available.  The explicit
CTRL escape is `DS4_QWEN_EXPERIMENTAL_IQ4_CTRL=1`; SIMPLE, PINGPONG, PIPE2-B,
PIPE3, and the older v2 register-only/hybrid probes remain behind their
existing experimental flags.  An ambiguous combination now warns and selects
PACKED rather than selecting an older control path.

Post-promotion validation on 2026-09-04 passed with the expected banners and
`exit=0`:

| selector | active path |
|---|---|
| no IQ4 experiment flag | PACKED, production default |
| `DS4_QWEN_EXPERIMENTAL_IQ4_CTRL=1` | CTRL staging, experimental |
| `DS4_QWEN_EXPERIMENTAL_IQ4_PIPE2_SIMPLE=1` | PIPE2-A SIMPLE, experimental |
| `DS4_QWEN_EXPERIMENTAL_IQ4_PIPE2_PINGPONG=1` | PIPE2 PINGPONG, experimental |
| `DS4_QWEN_EXPERIMENTAL_IQ4_PIPE2_B=1` | PIPE2-B WIDE, experimental |
| `DS4_QWEN_EXPERIMENTAL_IQ4_PIPE3_PREFETCH2=1` | PIPE3 PREFETCH2, experimental |

The no-flag default smoke is archived at
[ds4-packed-default-smoke-20260904.log](artifacts/qwen-iq4-packed-20260903/ds4-packed-default-smoke-20260904.log).
The `PINGPONG + PACKED` ambiguity smoke emitted exactly one warning, selected
PACKED, generated 8 tokens, and is archived at
[ds4-packed-ambiguous-postpromotion-20260904.log](artifacts/qwen-iq4-packed-20260903/ds4-packed-ambiguous-postpromotion-20260904.log).
The focused router parity run with no IQ4 selector completed with **43 checks,
0 failures**; its log is
[ds4-packed-default-router-parity-20260904.log](artifacts/qwen-iq4-packed-20260903/ds4-packed-default-router-parity-20260904.log).

## E2E Qwen validation

Because PACKED beat PINGPONG, the required real-model gates were run with
`DS4_QWEN_EXPERIMENTAL_IQ4_PACKED_LDS=1`:

| gate | result |
|---|---|
| Hello, `-c32 -n8` | exit 0, 8 tokens, 12.62 t/s |
| Hello, `-c512 -n128` | exit 0, 128 tokens, 12.05 t/s |
| ENSO prompt, `-c32768 --think -n48` | exit 0, 48 tokens, 11.97 t/s |

The generated text streams are not used as a byte-identical correctness gate:
historical runs in the same environment have shown nondeterministic CTRL text
under other launch conditions.  This handoff's exact raw/think same-seed
stress was byte-identical across all three paths.  Numerical parity and the
exact IQ4 fixture remain the authoritative correctness gates here.

## Steady-state Qwen profile

Command shape:

`DS4_QWEN_PROFILE=1 DS4_VK_TS=1 DS4_VK_COUNT_DISPATCHES=1` with the ENSO
prompt, `-c32768 --think --temp 0 --seed 42 -n4`, and PACKED selected.

The profile's steady sample is token position 77; token position 75 includes
first/warm behavior.  PACKED's timestamp histogram and profile report:

- IQ4 dispatch: **174.74 us**;
- IQ4 total: **8.39 ms/token** across 48 IQ4 dispatches;
- routed MoE GPU stage: **25.91 ms/token**;
- total GPU/profile token: **81.93 ms**;
- generation: **13.05 t/s**;
- dispatches/barriers: **2326 / 1954**.

For context, the previous PINGPONG profile was 193.21 us per IQ4 dispatch,
9.27 ms IQ4 total, 26.85 ms routed-MoE GPU stage, 82.47 ms total
GPU/profile token, and 13.51 t/s.  The profile confirms the packed IQ4
component win and a modest total-token improvement; generation t/s is a
separate noisy end-to-end measurement.

## Files and evidence

Implementation:

- [PACKED shader](../../vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows4_packed.comp)
- [generated PACKED SPIR-V](../../vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_packed.spv)
- [generated PACKED SPIR-V header](../../vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_packed.spv.h)
- [Vulkan selector integration](../../ds4_vulkan.c)
- [same-session benchmark harness](../../tests/test_qwen_vk_microbench.c)

Durable capture and run logs:

[artifacts/qwen-iq4-packed-20260903](artifacts/qwen-iq4-packed-20260903)

The bundle contains final CTRL/PINGPONG/PACKED ACO IR, assembly, NIR, props,
stats, the six-way capture-session microbench, focused router parity, full
parity, ambiguous-selector, Hello, ENSO, steady-state profile logs, and the
same-seed stress logs, normalized output hashes, and logits JSON dumps.  The
stress subset is directly available at
[artifacts/qwen-iq4-packed-20260903/stress](artifacts/qwen-iq4-packed-20260903/stress).
