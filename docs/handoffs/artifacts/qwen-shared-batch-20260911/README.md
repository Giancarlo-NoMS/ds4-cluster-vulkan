# qwen-shared-batch-20260911 — raw evidence index

Two promoted shared-expert/prefill campaigns on 2026-09-11:

1. **Batch tiled routing** (HANDOFF-2026-09-11-qwen-shared-batch-tiled.md):
   regular prefill gate/up (mixed Q5_K/Q6_K shared expert) runs the
   token-tiled F32 matvecs + SwiGLU for `n_tokens >= 32` instead of the fused
   row-per-token (Q6) / Q5 `M_TILE=4` kernels.  Bit-exact.
2. **Four-row tiled kernels** (HANDOFF-2026-09-11-qwen-tiled-rows4.md): the
   production 2-row/32-token tiled F32 matvecs are replaced by 4-row/16-token
   variants that halve the redundant L2 activation traffic.  Bit-exact,
   1.33-1.45x (Q5_K) and 2.2-2.4x (Q6_K) on the kernel.

## Islands

| file | content |
|---|---|
| `shared-batch-geom-q6.txt` | batch fused vs tiled crossover (Q6), max_abs 0 for M>=32 |
| `shared-batch-geom-q5.txt` | batch fused vs tiled vs `M_TILE=4` (Q5), max_abs 0 all sizes |
| `shared-tiled-rows4-q5.txt` | 2-row/32-token vs 4-row/16-token tiled (Q5), 1.33-1.45x, max_abs 0 |
| `shared-tiled-rows4-q6.txt` | 2-row/32-token vs 4-row/16-token tiled (Q6), 2.2-2.4x, max_abs 0 |

## In-graph profile (ctx2048, fixed token 54767, gen=8)

| file | content |
|---|---|
| `ds4-prof-default.log` | batch-tiled default: `batch_moe_shared_gate_up` 70.892 ms avg per M=128 chunk, shared_total 95.830 |
| `ds4-prof-rollback.log` | `DS4_QWEN_SHARED_BATCH_TILED=0`: gate_up 339.555, shared_total 364.268 |
| `ds4-prof-r4-default.log` | + 4-row tiled kernels: gate_up 51.307, shared_total 76.245 |
| `ds4-prof-r4-rollback.log` | + `DS4_QWEN_TILED_R4=0`: gate_up 70.849, shared_total 95.873 |

Decode M=1 windows are ~1.53 ms in all four logs (Q8_K chain unchanged).

## Authority A/B (ctx2048, 32 gen, 31 steady)

| file | prefill tok/s | gen_steady tok/s |
|---|---:|---:|
| `ds4-fixed-batchtiled.{csv,log}` | 25.00 | 15.51 |
| `ds4-fixed-rollback.{csv,log}` (`SHARED_BATCH_TILED=0`) | 23.73 | 15.53 |
| `ds4-fixed-r4.{csv,log}` (4-row default) | 25.22 | 15.50 |
| `ds4-fixed-r4-rollback.{csv,log}` (`TILED_R4=0`) | 25.07 | 15.50 |

## Correctness

| file | content |
|---|---|
| `greedy-story-ctx2048-{default,rollback}.log` | greedy 32-token story, batch-tiled vs fused, byte-identical |
| `greedy-story-ctx2048-r4.log` | greedy story with 4-row kernels, byte-identical to the 2-row tiled run |
| `matrix-story-{default,rollback}.{csv,log}` | fixed-token story, ctx 128/512/2048/8192, byte-identical |
| `matrix-security-{default,rollback}.{csv,log}` | fixed-token security, ctx 128/512/2048/8192, byte-identical |

## Protocol

| file | content |
|---|---|
| `session-before-*.txt` | pre-run snapshots for every GPU command (memory, GPU, build hashes, fault signatures) |
| `dmesg-after-all-runs.txt` | post-campaign GPU-fault signature scan + dmesg tail — no GPUVM fault, ring timeout, reset or `VK_ERROR_DEVICE_LOST` |
| `shared-q8k-smoke.txt` | regression smoke of the promoted M=1 Q8_K shared gate/up (fused 0.1931 -> Q8_K 0.0477 ms, 4.05x; deltas unchanged) |
