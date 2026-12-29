# qwen-shared-expert-20260910 — raw evidence index

Shared-expert campaign: audit of the M=1 gate/up bottleneck (78 % of the
stage at ~28–31 GB/s), three discarded experiments, and the promoted Q8_K
activation chain.  See
`HANDOFF-2026-09-10-qwen-shared-expert-audit.md` (audit) and
`HANDOFF-2026-09-10-qwen-shared-q8k-gate-up.md` (promotion).

## Session snapshots (pre-run protocol)

Every Vulkan run was preceded by `scripts/vk-session-snapshot.sh`:

| file | run |
|---|---|
| `session-before-shared-prof.txt` | M=1 stage breakdown (new sub-markers) |
| `session-before-shared-split.txt` | non-fused gate/up+swiglu |
| `session-before-shared-q6w-prof.txt` | q6w direct F32 fused |
| `session-before-shared-q6w-lds-prof.txt` | q6w + LDS staging |
| `session-before-q6-2560x640.txt` | Item-D direct2 ceiling at [2560→640] |
| `session-before-shared-check.txt` | shared-check attempt (skipped: no CPU input) |
| `session-before-shared-q8k-island.txt` | Q8_K chain island [2560→640] |
| `session-before-shared-q8k-prof.txt` | in-graph profile with Q8_K |
| `session-before-fixed-shared-control.txt` | fixed-token 32 control |
| `session-before-fixed-shared-q8k.txt` | fixed-token 32 Q8_K |
| `session-before-matrix-story-{control,q8k}.txt` | story trajectory matrix |
| `session-before-matrix-security-{control,q8k}.txt` | security trajectory matrix |
| `session-before-promotion-{default,rollback}.txt` | promotion + rollback proofs |

All runs finished with no GPUVM fault / ring timeout / reset /
`VK_ERROR_DEVICE_LOST`.

## Audit evidence (not promoted)

| file | content |
|---|---|
| `ds4-ctx2048-shared-prof.{csv,log}` | breakdown: gate_up 4.61, down 0.84, router 0.27, mid_quant 0.23, total 5.89 ms/token |
| `ds4-ctx2048-shared-split.{csv,log}` | non-fused: gate_up 4.40, total 5.66–5.80 |
| `ds4-ctx2048-shared-q6w.{csv,log}` | q6w direct: gate_up 4.45–4.49 |
| `ds4-ctx2048-shared-q6w-lds.{csv,log}` | q6w+LDS: gate_up 4.42–4.46 |
| `q6-direct2-2560x640.txt` | Q8_K direct2 ceiling: 0.0224 ms = ~120 GB/s |
| `shared-check-q6w.log` | shared-check skipped in the executor path |

## Promotion evidence (Q8_K gate/up)

| file | content |
|---|---|
| `shared-q8k-island.txt` | fused 0.1930 → Q8_K 0.0484 ms/layer (3.99×); gate_rel 0.565 %, up_rel 0.561 %, mid_rel 0.937 % |
| `ds4-ctx2048-shared-q8k.{csv,log}` | gate_up 1.53–1.56 ms/token (2.97×), total 2.74–2.77 (2.13×) |
| `ds4-fixed-ctx2048-shared-{control,q8k}.{csv,log}` | fixed-token 32: 14.66 → 15.37 tok/s, trajectory identical |
| `matrix-{story,security}-shared-{control,q8k}.{csv,log,diff}` | 2-prompt × ctx 128/512/2048/8192: byte-identical |
| `ds4-promotion-{default,rollback}-ctx2048.{csv,log}` | promoted default 15.36 tok/s; rollback 14.66 |
| `dmesg-after-all-runs.txt` | post-campaign GPU-fault signature scan + dmesg tail |
