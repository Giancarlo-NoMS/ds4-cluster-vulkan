# Post-PACKED bottleneck audit — 2026-09-04

## Decision

The fresh steady-state GPU profile changes the optimization target. `attn_gdn`
is now the largest stage at **26.19 ms/token (34.2%)**, narrowly ahead of
`moe` at **25.94 ms/token (33.9%)**. The largest individual path is the GDN
Q5 projection at **12.62 ms/token**, followed by routed IQ2 gate/up at
**8.63 ms/token** and routed IQ4 down at **8.40 ms/token**.

IQ4 PACKED is therefore no longer the best target. IQ4 work is stopped here:
the `PACKED+KVALUES_LUT` probe, Wave32 K-split, and llama-like diagnostic
kernel are deferred. The remaining IQ4 gap is real, but it is now only
11.0% of the GPU token and cannot outrank the GDN aggregate.

The single implementation selected for the next step is at the end of this
document.

## Fresh full-model profile

The run used the production PACKED IQ4 default, timestamp queries, dispatch
counting, and pipeline warmup. The steady-state sample is token position 24;
the run generated four tokens without a GPU fault.

Command:

```text
DS4_QWEN_PROFILE=1 DS4_VK_TS=1 DS4_VK_COUNT_DISPATCHES=1 \
DS4_VK_NO_PIPELINE_WARMUP=0 timeout 900s ./ds4 --vulkan --raw \
-m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
-c 32768 --think --temp 0 --seed 42 \
-p "Explique resumidamente o que é o sistema ENSO, El Niño, La Niña e neutralidade." -n 4
```

Evidence: `/tmp/qwen-post-packed-full-profile-default-v2-20260904.log`.
GPU timestamps, not host stage timings, are authoritative. At the selected
token the GPU total is **76.48 ms/token**, with **2,326 dispatches** and
**1,954 barriers**. Host time for the same token was 80.02 ms.

### Ranked GPU paths

The table is the timestamp histogram for the selected token. `other` is the
remainder of all 73 kernel paths after the first 20 and closes the dispatch
count to 2,326.

| Rank | Kernel/path | GPU ms/token | us/dispatch | Dispatch count | % total GPU token |
|---:|---|---:|---:|---:|---:|
| 1 | GDN Q5 projection — `vk_matvec_q5_k_q8_k_dp4_rows4_spv` | 12.62 | 180.35 | 70 | 16.5% |
| 2 | Routed IQ2 gate/up — `vk_matvec_iq2_xs_q8_k_selected_rows4_spv` | 8.63 | 91.82 | 94 | 11.3% |
| 3 | Routed IQ4 down PACKED — `vk_matvec_iq4_nl_q8_0_selected_rows4_packed_spv` | 8.40 | 174.99 | 48 | 11.0% |
| 4 | GDN Q6 projection, Q8_K rows4 — `vk_matvec_q6_k_q8_k_dp4_rows4_spv` | 8.03 | 223.06 | 36 | 10.5% |
| 5 | Shared expert Q5 gate/up + SwiGLU — `vk_shared_gate_up_q5_k_swiglu_spv` | 4.47 | 95.00 | 47 | 5.8% |
| 6 | Output/logits Q4 — `vk_matvec_q4_k_q8_k_dp4_rows4_spv` | 4.45 | 4454.70 | 1 | 5.8% |
| 7 | QSA Q5 projection — `vk_matvec_q5_k_q8_k_dp4_rows4_spv` | 3.24 | 269.92 | 12 | 4.2% |
| 8 | HC FFN Q8_0 — `matvec_q8_0` | 3.15 | 32.80 | 96 | 4.1% |
| 9 | HC attention Q8_0 — `matvec_q8_0` | 3.14 | 32.72 | 96 | 4.1% |
| 10 | Routed F32 path/reduction — `vk_matvec_f32_spv` | 2.53 | 26.35 | 96 | 3.3% |
| 11 | GDN recurrence decode — `vk_gdn_recurrence_decode_spv` | 2.19 | 60.79 | 36 | 2.9% |
| 12 | QSA output Q5 — `vk_matvec_q5_k_q8_k_dp4_rows4_spv` | 1.76 | 146.62 | 12 | 2.3% |
| 13 | HC FFN RMS norm — `vk_rms_norm_spv` | 1.73 | 36.10 | 48 | 2.3% |
| 14 | HC attention RMS norm — `vk_rms_norm_spv` | 1.73 | 36.00 | 48 | 2.3% |
| 15 | QSA Q6 projection — `vk_matvec_q6_k_rows4_spv` | 1.52 | 63.54 | 24 | 2.0% |
| 16 | GDN convolution decode — `vk_gdn_conv_decode_spv` | 1.49 | 41.52 | 36 | 1.9% |
| 17 | GDN Q6 rows4, two large projection dispatches — `vk_matvec_q6_k_rows4_spv` | 1.49 | 746.98 | 2 | 1.9% |
| 18 | Routed Q8_0 — `matvec_q8_0` | 0.78 | 16.27 | 48 | 1.0% |
| 19 | HC FFN F32 — `vk_matvec_f32_spv` | 0.75 | 15.57 | 48 | 1.0% |
| 20 | HC attention F32 — `vk_matvec_f32_spv` | 0.74 | 15.32 | 48 | 1.0% |
| — | Other 53 paths | 3.64 | 2.64 | 1,380 | 4.8% |

The top 20 paths account for 72.84 ms/token and 946 dispatches. The profile
also covers all requested categories: GDN projections, recurrence, and
convolution; routed IQ2 and IQ4; shared expert; QSA projection/output,
attention, and indexer; logits; and the HC/other kernels.

### Stage roll-up

| Stage | GPU ms/token | Dispatches | % total GPU token |
|---|---:|---:|---:|
| `attn_gdn` | 26.19 | 431 | 34.2% |
| `moe` | 25.94 | 768 | 33.9% |
| `hc_ffn` | 5.76 | 384 | 7.5% |
| `hc_attn` | 5.74 | 384 | 7.5% |
| `qsa_proj` | 4.90 | 132 | 6.4% |
| `logits` | 4.48 | 4 | 5.8% |
| `qsa_out` | 1.78 | 36 | 2.3% |
| `qsa_attention` | 0.54 | 24 | 0.7% |
| `qsa_indexer` | 0.51 | 72 | 0.7% |
| `ple` | 0.50 | 10 | 0.6% |
| `output_hc` | 0.10 | 7 | 0.1% |
| `qsa_select` | 0.05 | 24 | 0.1% |
| `hc_combine_attn` | 0.03 | 48 | 0.0% |
| `embed` | 0.00 | 2 | 0.0% |

The host profiler stage values are near-zero because most work is submitted
in one command buffer; the timestamp stage roll-up is the GPU measurement to
use for decisions.

## IQ4 decision and updated llama.cpp gap

The production PACKED IQ4 path measures **174.99 us/dispatch** in the fresh
model profile, consistent with the established 175–180 us authority. The
llama.cpp real IQ4 path is approximately 98–99 us, so PACKED remains about
**1.77–1.79x** slower, or roughly **76–77 us/dispatch** behind.

That gap is not being denied; it is being deprioritized by the new total.
Even the full 8.40 ms IQ4 accumulation is smaller than GDN Q5 alone
(12.62 ms), and the complete GDN stage is 26.19 ms. No IQ4 LUT experiment was
run after this profile because it would optimize the former bottleneck rather
than the measured current bottleneck. The forbidden historical PIPE2-B and
PIPE3 paths were not used as baselines.

The production IQ4 PACKED correctness, parity, determinism, and stress gates
remain the authority. A llama-like Wave64/FMA reference was not built: the
production-relevant profile moved the target to GDN before that diagnostic
became justified.

## Major-kernel ISA audit: GDN Q5 projection

The next major individual path is `vk_matvec_q5_k_q8_k_dp4_rows4`. Source
inspection and final ACO show the same materialization pattern that motivated
the earlier PACKED work:

- Wave32, four 8-lane row clusters, Q8_K activation, Q5 packed weights, and
  `dotPacked4x8EXT` are already present. Four-row activation reuse is
  preserved through LDS.
- The source uses `shared int sx_q[256]` for the 256 int8 values in a Q8_K
  block. ACO emits eight activation `global_load_i8` operations per wave,
  then an eight-step `s_waitcnt vmcnt(7..0)` ladder, each followed by an LDS
  store. The later consumer reads the activation back from LDS.
- The weight path is mostly direct narrow BDA byte loads, with independent
  unpack/dequant work between groups of waits. It is less obviously wasteful
  than the activation path, so the next experiment should isolate activation
  representation only.
- Final ACO has no `s_barrier` for this single-wave workgroup; the relevant
  costs are the VMEM/LDS ordering and the LDS round trip, not a visible source
  barrier instruction.

Baseline final ACO capture:

| Metric | Q5/Q8_K rows4 baseline |
|---|---:|
| SGPR / VGPR | 108 / 64 |
| Spilled SGPR / VGPR | 0 / 0 |
| Code size | 4,980 B |
| LDS | 2,048 B |
| Instructions | 799 |
| ACO latency / inverse throughput | 17,905 / 6,296 |
| VALU / SALU | 511 / 36 |
| VMEM / SMEM | 79 / 1 |
| `s_waitcnt` | 52 |
| global loads / stores | 78 / 1 |
| `ds_load` / `ds_store` | 17 / 9 |
| `ds_bpermute` | 0 |
| `v_dot4_i32` | 8 |

Capture directory:
`/tmp/q5-q8k-bcast-isa-20260904-final/`.

## Production-relevant activation-sharing probe

An opt-in two-pass Wave32 register-sharing experiment was implemented as
`vk_matvec_q5_k_q8_k_dp4_rows4_bcast.comp`. Each lane loads one packed 32-bit
activation dword; two uniform passes cover the 64 dwords in a Q8_K block, and
subgroup broadcast distributes the dword to the corresponding row clusters.
The source-level weight addresses, grid, rows/workgroup, Wave32, Q8_K, and
dotPacked structure were held constant. The default remains the baseline; the
probe is selected only with `DS4_QWEN_EXPERIMENTAL_Q5_ACTIVATION_BCAST=1`.

The benchmark interleaved baseline and probe dispatches in one session after
five warmups and measured 51 timestamped iterations per path.

The new shader was compiled and validated with `gen_spv.sh`/`spirv-val`, and
`make -B vulkan -j8` completed successfully. The generated SPIR-V/header and
the opt-in pipeline are registered in `Makefile` and `ds4_vulkan.c`; the
production default remains unchanged.

| Path | Host p50 ms | Host p95 ms | GPU p50 ms | GPU p95 ms | GPU min ms |
|---|---:|---:|---:|---:|---:|
| Q5/Q8_K baseline | 0.056291 | 0.099551 | 0.022643 | 0.046969 | 0.021882 |
| activation broadcast | 0.091281 | 0.132131 | 0.050015 | 0.081154 | 0.048452 |

The probe is **2.209x slower at GPU p50** and **1.728x slower at GPU p95**.
The direct reference result was exact: both paths produced `-180`, with
`max_abs=0` and `max_diff=0`.

The full model confirms the microbenchmark rather than hiding it:

| Full-model steady token | Host total ms | GPU timestamp total ms | GDN Q5 ms | QSA Q5 ms |
|---|---:|---:|---:|---:|
| PACKED default | 80.02 | 76.48 | 12.62 | 3.24 |
| Q5 activation broadcast opt-in | 99.35 | 95.80 | 26.36 | 6.83 |

IQ4 stayed unchanged at 8.40–8.41 ms. The probe adds approximately 19.3 ms
to the GPU token and is quarantined.

### Final ACO comparison

| Metric | Q5 baseline | Q5 activation broadcast | Delta |
|---|---:|---:|---:|
| SGPR / VGPR | 108 / 64 | 108 / 64 | 0 / 0 |
| Spilled SGPR / VGPR | 0 / 0 | 0 / 0 | 0 / 0 |
| Code size | 4,980 B | 9,912 B | +4,932 B (+99%) |
| LDS | 2,048 B | 0 B | -2,048 B |
| Instructions | 799 | 1,645 | +846 |
| ACO latency / inverse throughput | 17,905 / 6,296 | 55,227 / 14,328 | +37,322 / +8,032 |
| VALU / SALU | 511 / 36 | 1,037 / 71 | +526 / +35 |
| VMEM / SMEM | 79 / 1 | 137 / 1 | +58 / 0 |
| `s_waitcnt` | 52 | 178 | +126 |
| global loads / stores | 78 / 1 | 136 / 1 | +58 / 0 |
| `ds_load` / `ds_store` | 17 / 9 | 0 / 0 | -17 / -9 |
| `ds_bpermute` | 0 | 16 | +16 |
| `v_perm_b32` / `v_readlane` | 32 / 0 | 32 / 1 | 0 / +1 |
| `v_dot4_i32` | 8 | 16 | +8 |

The apparent LDS saving is not a hardware win on this compiler. The
subgroup-shuffle operations are lowered to `ds_bpermute`; the two-pass
mapping doubles the dot operations, and the generated code contains many more
VMEM and dependency waits. The two-pass control flow also causes additional
weight-side global loads in the final ACO, despite unchanged source-level
weight addressing. The final ACO therefore shows exactly the anti-pattern to
quarantine: a shorter source-level data path replaced by more VALU/code,
loads, and load-to-consumer synchronization.

Hard gates passed for the probe: exact direct reference, isolated Q5 parity
(`12 checks, 0 failures`) for both default and opt-in paths, zero SGPR/VGPR
spills, and no GPUVM or `DEVICE_LOST` in the final capture, full-model run, or
parity runs. The performance gate failed decisively.

## IQ2 audit

Routed IQ2 gate/up is 8.63 ms/token, about 33.3% of the routed `moe` GPU
stage, so it received the required small ISA audit. It is a large secondary
cost but not the aggregate leader.

Final ACO capture:
`/tmp/ds4-postpacked-isa-20260904/vk_matvec_iq2_xs_q8_k_selected_rows4_spv_0000000000000000_exec0.*`.

| Metric | IQ2 selected rows4 |
|---|---:|
| SGPR / VGPR | 108 / 64 |
| Spilled SGPR / VGPR | 0 / 0 |
| Code size | 4,336 B |
| LDS | 2,048 B |
| Instructions | 701 |
| ACO latency / inverse throughput | 12,840 / 4,723 |
| VALU / SALU | 407 / 87 |
| VMEM / SMEM | 25 / 11 |
| `s_waitcnt` | 46 |
| global loads / stores | 20 / 1 |
| `ds_load` / `ds_store` | 23 / 22 |
| `v_perm_b32` / `v_dot4_i32` | 32 / 8 |

The audit answers the requested questions:

- VMEM loads: eight `global_load_i8` activation loads per wave, followed by
  narrow u16/u8 weight metadata loads and four `buffer_load_b64` table loads.
  The result store is one `global_store_b32`.
- Consuming waits: the activation loads are followed by the same descending
  `vmcnt(7..0)` wait/store ladder; later LDS staging has multiple
  `lgkmcnt` waits before unpack and dot consumption.
- LDS staging: the full 256-value Q8_K activation block is placed in
  `shared int sx_q[256]`; selected IQ2 `d`, `qs`, and `scales` are also staged
  in per-cluster LDS arrays. Four row clusters reuse the activation.
- Byte materialization/repack: int8 activation bytes are sign-extended into
  32-bit LDS values and later repacked into `xbits0/xbits1`; IQ2 grid/sign
  bytes are similarly assembled before `dotPacked4x8EXT`. ACO confirms 32
  `v_perm_b32` instructions.
- Independent work: address generation and some weight unpacking exist, but
  the activation global-load-to-LDS path has little useful independent ALU
  between issue and its waits. The existing kernel already has four row
  accumulators/clusters and preserves row reuse; a blind register-only port
  would repeat the old failure mode.

This audit makes IQ2 a valid later candidate, but it does not override the
larger GDN stage. No IQ2 shader was changed in this audit.

## Deferred branches

- `PACKED+KVALUES_LUT`: not run because IQ4 is no longer the measured target.
- Register constant, packed-constant/`v_perm`, and 16-entry LDS LUT variants:
  deferred with the IQ4 probe.
- Wave32 K-split / rows4-replicated int-dot: deferred until the smaller
  production-relevant probe is resolved; it is not a baseline here.
- Wave64/F32/FMA/LUT-only llama-like reference: not built because the
  profile selected GDN before that diagnostic was justified.

## Exactly one recommended next implementation

Implement an opt-in **Q5_K × Q8_K rows4 packed-activation LDS kernel** for
`vk_matvec_q5_k_q8_k_dp4_rows4`.

Change only the activation representation: replace the 256 scalar/int8 LDS
materialization and reload with 64 packed 32-bit activation dwords in LDS,
then consume the packed bytes directly in the existing `dotPacked4x8EXT`
path. Keep Wave32, four row clusters, Q8_K, packed Q5 weights, weight global
loads, dequantization, grid, dispatch geometry, activation quantization, and
the existing scheduling unchanged. This is the smallest experiment directly
justified by the GDN Q5 ACO: it attacks the observed byte-oriented
global-load → wait → LDS-store/load → wait chain without repeating the
failed register-shuffle design.

Promotion requires the same gates: numerical/parity correctness, zero SGPR
and VGPR spills, no GPUVM/`DEVICE_LOST`, and an interleaved GPU timestamp win.
Final ACO must be checked for code size, registers, waits, global loads,
LDS operations, VALU, and the load-to-consumer dependency before promotion.
