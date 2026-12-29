# Session checkpoint — Qwen M=1 QSA tiled compact-K/V productionization

Date: 2026-09-10
Workspace: `/home/terminator/ds4`

## Campaign state

The proven exact tiled compact-K/V consumer has been productionized in the
working tree. The required final handoff is not yet written; resume by creating:

`docs/handoffs/HANDOFF-2026-09-09-qwen-qsa-tiled-production.md`

No WMMA was added. The arithmetic/order and one independent Wave32 online
softmax state per query head remain unchanged.

## Source changes already present

- `ds4.c`: M=1 tiled compact selector is now default; rollback is
  `DS4_QWEN_QSA_TILED_COMPACT=0`.
- Default tiled threshold is `2`; explicit
  `DS4_QWEN_QSA_TILED_COMPACT_THRESHOLD` accepts 1..2051.
- `DS4_QWEN_QSA_COMPACT_KV_THRESHOLD` still overrides the lower-level compact
  gate when explicitly set.
- `vulkan/shaders/vk_qwen_attention_indexed_tiled_compact.comp`: comments and
  production status updated; arithmetic was not changed.
- `ds4_gpu.h` and `ds4_vulkan.c`: production/rollback documentation updated.
- `tests/test_qwen_vk_microbench.c`: crossover mode and exact gather K/V witness
  added; benchmark build passed.

## Build checks

- `make vulkan -j2`: rc=0; log at
  `docs/handoffs/artifacts/qwen-qsa-tiled-production-20260909/make-vulkan-production.log`.
- `make tests/test_qwen_vk_microbench -j2`: rc=0 after gather-witness patch.

## Crossover result

Artifact: `docs/handoffs/artifacts/qwen-qsa-tiled-production-20260909/qsa-crossover.stdout`.

Synthetic complete-stage result: selected=1 is the only direct winner
(direct 0.003006 ms vs gather+tiled 0.003086 ms); selected>=2 is tiled-winner.
Representative combined speedups (gather+tiled vs direct) are 1.33x at 2,
4.91x at 129, 5.24x at 512, 5.17x at 1024, and 5.09x at 2051. Therefore the
production threshold is 2, not the old 1024.

## Exact real-list witness

Artifact: `qsa-real-witness.stdout` with real selected lists from
`docs/handoffs/artifacts/qwen-decode-qsa-kv-20260909/selected-real.txt`.

| selected | direct ms | gather+tiled ms | speedup | max_abs | RMS | K/V gather mismatches |
|---:|---:|---:|---:|---:|---:|---:|
|129|0.172167|0.038112|4.517x|0|0|0/0|
|513|0.672357|0.137261|4.898x|0|0|0/0|
|2049|2.701012|0.547280|4.935x|0|0|0/0|
|2051|2.712193|0.549203|4.938x|0|0|0/0|

## Full model five-pair A/B (normal greedy decode)

Completed 5 interleaved control/candidate pairs at each context with completed
prefill, first generated token excluded, 32 generated tokens, 31 steady samples.
All runs rc=0. Candidate has default tiled marker; control has no tiled marker.

| context | control min/p50/max/mean/SD tok/s | candidate min/p50/max/mean/SD tok/s | mean gain |
|---:|---|---|---:|
|128|10.270/10.490/10.520/10.420/0.107|10.470/10.650/10.730/10.634/0.095|+2.05%|
|512|11.480/11.510/11.580/11.526/0.035|12.460/12.480/12.500/12.482/0.013|+8.30%|
|2048|9.810/10.160/10.200/10.038/0.183|12.360/12.890/12.910/12.784/0.212|+27.35%|
|8192|10.140/10.150/10.150/10.146/0.0049|12.740/12.800/12.810/12.792/0.026|+26.08%|

Artifacts are `ctx{128,512,2048,8192}-pair{1..5}-{control,candidate}.{log,csv}`
under `docs/handoffs/artifacts/qwen-qsa-tiled-production-20260909/`.

## Full-model profile (ctx2048)

Artifacts: `qsa-profile-ctx2048-{control,candidate}.log/.csv`.

- Control QSA attention stage: ~26.96 ms/token; compact consumer ~26.06 ms,
  gather ~0.89 ms.
- Candidate QSA attention stage: ~6.34–6.36 ms/token; tiled consumer ~5.44
  ms, gather ~0.90–0.91 ms.
- Full token profile: control ~98.96 ms, candidate ~78.33–78.52 ms.
- Dispatch/barrier counts remain 2385/2013; this is an execution-engine win,
  not a graph-count change.

## Trajectory witness

Control/candidate `--show-output` runs completed at 128/512/2048/8192, 32
tokens each. All generated token IDs/text matched exactly; observed witness
text was `"!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"`. The 32-token witness includes the
first 8-token requirement. Artifacts are `trajectory-ctx*-{control,candidate}`.

## ACO authority

Production capture: `aco-production/` and `aco-production.log`.

Tiled shader stats:

```
Wave32; SGPR=108; VGPR=80; spills=0; scratch=0; LDS=16384 B;
subgroups/SIMD=12; instructions=510; code=2788 B;
VMEM=30; VALU=250; SALU=64; VOPD=38; WMMA=0.
```

Gather shader: SGPR108/VGPR16/LDS0/scratch0/spills0, 84 instructions.
Current compact rollback consumer: SGPR108/VGPR64/LDS0/scratch0/spills0,
739 instructions. No production ACO regression was observed.

## Additional validation complete

- Long stress: ctx2048, 256 generated tokens, rc=0; candidate steady 12.89
  tok/s; artifact `stress-ctx2048.log/.csv`.
- Prefill smoke: ctx128 and ctx512, gen=0, rc=0; artifact
  `prefill-regression.log/.csv`; batched prefill and ordered QSA markers are
  present and no M=1 tiled marker is selected.

## Fixed-token update

Old authority (from prior handoff): ds4 13.27/12.38/10.05 tok/s at
128/512/2048; llama 18.1026/17.9129/17.3717 tok/s.

New default tiled fixed-token runs completed at 128/512/2048:

- ctx128: 13.76 tok/s (72.67 ms/token)
- ctx512: 13.67 tok/s (73.15 ms/token)
- ctx2048: 12.83 tok/s (77.94 ms/token)

Artifacts: `fixed-tiled-ctx{128,512,2048}.{log,csv}` and matching dmesg files.
The first ctx8192 fixed-token attempt was interrupted during shutdown, but it
was rerun after resuming. The completed authority is 12.61 tok/s (79.302
ms/token), with production tiled marker and rc=0. Artifacts are
`fixed-tiled-ctx8192-rerun.{log,csv}` and matching dmesg snapshots. The earlier
header-only `fixed-tiled-ctx8192.csv` remains as an invalid/incomplete attempt;
do not use it.

Approximate new fixed-token ratios versus prior llama values: 75.99% (ctx128),
83.52% (ctx512), 74.12% (ctx2048). Exact table should be recomputed in the
final handoff from reciprocal ms/token.

## Kernel-log validity

Before/after dmesg snapshots exist for crossover, real witness, full A/B,
trajectory, ACO, stress, prefill, and fixed-token runs. No amdgpu GPUVM fault,
ring timeout, reset, VK_ERROR_DEVICE_LOST, or submission ENOMEM was observed.
The full-A/B dmesg diff contains unrelated UFW/BTRFS/Xorg scheduler noise; do
not attribute that OS noise to the tiled path.

## Resume checklist

1. Final handoff is now written at
   `docs/handoffs/HANDOFF-2026-09-09-qwen-qsa-tiled-production.md`.
2. Tiled compact is documented/promoted as the normal M=1 default; rollback
   remains `DS4_QWEN_QSA_TILED_COMPACT=0`.
3. Exactly one next recommendation is the fair IQ2_XS routed-MoE
   kernel-parity campaign; do not reopen QSA threshold tuning.
