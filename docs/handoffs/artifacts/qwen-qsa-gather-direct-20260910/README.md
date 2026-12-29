# qwen-qsa-gather-direct-20260910 — raw evidence index

Item A campaign: eliminate the QSA selected-K/V gather by reading the raw
packed-BF16 cache through `selected[]` in the split-K stage-1 consumer.
Result: **promoted** (bit-identical to gather+split-K).  See
`HANDOFF-2026-09-10-qwen-qsa-gather-direct.md` and
`SESSION_STATE-2026-09-10-qwen-gather-direct-promoted.md`.

## Session snapshots (pre-run protocol)

Every Vulkan run was preceded by `scripts/vk-session-snapshot.sh`:

| file | run |
|---|---|
| `session-before-recon.txt` | recon only (no GPU dispatch) |
| `session-before-microbench.txt` | first microbench attempt (variant loop bug, raw zeros) |
| `session-before-microbench-2.txt` | corrected microbench (5 variants, real lists) |
| `session-before-prof-raw-ctx2048.txt` | in-graph profile with `DS4_QWEN_QSA_SPLITK_RAW=1` |
| `session-before-fixed-control.txt` | fixed-token 32 control (gather+compact) |
| `session-before-fixed-raw.txt` | fixed-token 32 raw split-K |
| `session-before-promotion-default.txt` | promoted default (no env) |
| `session-before-promotion-rollback.txt` | rollback `DS4_QWEN_QSA_SPLITK_RAW=0` |

All runs finished with no GPUVM fault / ring timeout / reset /
`VK_ERROR_DEVICE_LOST`.

## Evidence files

| file | content |
|---|---|
| `splitk-raw-microbench-real.txt` | 4 real selected lists; raw vs gather+splitK p50; raw-vs-gather bit-exactness |
| `ds4-ctx2048-raw.{csv,log}` | in-graph profile with raw split-K (`batch_qsa_gather` absent) |
| `ds4-fixed-ctx2048-control.{csv,log}` | fixed-token ctx2048, 32 gen, gather+compact |
| `ds4-fixed-ctx2048-raw.{csv,log}` | fixed-token ctx2048, 32 gen, raw split-K |
| `ds4-promotion-{default,rollback}-ctx2048.{csv,log}` | promotion proof and rollback proof |
| `dmesg-after-all-runs.txt` | post-campaign GPU-fault signature scan + dmesg tail |

Key numbers: microbench 2049 0.1792 → 0.1056 ms (1.70×), 2051 ctx8192
locality 0.4386 → 0.3703 ms (1.18×), `raw_mismatch=0/6144`;
fixed-token 13.40 → 13.57 tok/s steady; in-graph attention
2.15 → 1.30 ms/token.
