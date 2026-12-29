# qwen-hc-norm-tail-20260910 — raw evidence index

Item B campaign: wide 256-lane geometry for the 2560-wide HC/PLE RMSNorm
rows and the HC inject F32 matvec.  Result: **promoted** (last-ULP deviation,
documented).  See `HANDOFF-2026-09-10-qwen-hc-norm-tail-wide.md` and
`SESSION_STATE-2026-09-10-qwen-hc-norm-tail-promoted.md`.

## Session snapshots (pre-run protocol)

Every Vulkan run was preceded by `scripts/vk-session-snapshot.sh`:

| file | run |
|---|---|
| `session-before-hc-mixer-island.txt` | first stage-budget probe (narrow, 8 stages) |
| `session-before-hc-wide-island.txt` | 4-variant A/B island |
| `session-before-parity-hc-wide.txt` | HC parity with wide envs on |
| `session-before-ple-wide.txt` | PLE Vulkan reference with wide norm |
| `session-before-prof-hc-wide.txt` | in-graph profile with both wide paths |
| `session-before-fixed-hc-control.txt` | fixed-token 32 control |
| `session-before-fixed-hc-wide.txt` | fixed-token 32 wide |
| `session-before-parity-hc-default.txt` | HC parity after promotion (no env) |
| `session-before-promotion-default.txt` | promoted default (no env) |
| `session-before-promotion-rollback.txt` | rollback (both wide switches off) |

All runs finished with no GPUVM fault / ring timeout / reset /
`VK_ERROR_DEVICE_LOST`.

## Evidence files

| file | content |
|---|---|
| `hc-mixer-stage-budget.txt` | per-stage p50 for the narrow mixer (rms 36.6 µs, inject 18.1 µs) |
| `hc-wide-variants.txt` | 4-variant A/B (base / wide norm / wide inject / both) with deltas |
| `ds4-ctx2048-hc-wide.{csv,log}` | in-graph profile with both wide paths |
| `parity-hc-wide.log` / `parity-hc-default.log` | `DS4_VK_QWEN_HC_ONLY=1`, 15 checks / 0 failures |
| `ple-wide.log` | `test_qwen4exp_vulkan_ple` with the wide norm |
| `ds4-fixed-ctx2048-hc-{control,wide}.{csv,log}` | fixed-token ctx2048, 32 gen, A/B + `--show-output` |
| `ds4-promotion-{default,rollback}-ctx2048.{csv,log}` | promotion proof and rollback proof |
| `dmesg-after-all-runs.txt` | post-campaign GPU-fault signature scan + dmesg tail |

Key numbers: island rms 36.5 → 6.25 µs (5.85×), inject 18.2 → 4.25 µs
(4.27×), whole mixer 1.55×; in-graph `batch_hc_norm` 3.73 → 0.75 ms/token,
`batch_hc_tail` 1.64 → 0.36 ms/token; fixed-token 13.78 → 14.64 tok/s
steady; promoted default 14.65 tok/s.
