# qwen-gdn-conv-wide-20260910 — raw evidence index

Item C campaign: replace the one-single-lane-workgroup-per-channel GDN
convolution geometry with one lane per channel inside a 128-lane workgroup.
Result: **promoted** (output and committed history bit-identical).  See
`HANDOFF-2026-09-10-qwen-gdn-conv-wide.md` and
`SESSION_STATE-2026-09-10-qwen-gdn-conv-promoted.md`.

## Session snapshots (pre-run protocol)

Every Vulkan run was preceded by `scripts/vk-session-snapshot.sh`:

| file | run |
|---|---|
| `session-before-conv-island.txt` | exact-shape island (A/B + bit-exact witness) |
| `session-before-prof-wide-conv.txt` | in-graph profile with `GDN_CONV_WIDE=1` |
| `session-before-parity-conv-base.txt` | conv parity, base geometry |
| `session-before-parity-conv-wide.txt` | conv parity, wide geometry |
| `session-before-fixed-conv-control.txt` | fixed-token 32 control |
| `session-before-fixed-conv-wide.txt` | fixed-token 32 wide |
| `session-before-promotion-default.txt` | promoted default (no env) |
| `session-before-promotion-rollback.txt` | rollback `DS4_QWEN_GDN_CONV_WIDE=0` |

All runs finished with no GPUVM fault / ring timeout / reset /
`VK_ERROR_DEVICE_LOST`.

## Evidence files

| file | content |
|---|---|
| `gdn-conv-geometry.txt` | island: base vs wide p50, speedup, byte-exact output/history |
| `ds4-ctx2048-wide-conv.{csv,log}` | in-graph profile with wide conv |
| `parity-conv-base.log` / `parity-conv-wide.log` | `DS4_VK_QWEN_GDN_CONV_ONLY=1`, 26 checks / 0 failures each |
| `ds4-fixed-ctx2048-conv-{control,wide}.{csv,log}` | fixed-token ctx2048, 32 gen, A/B |
| `ds4-promotion-{default,rollback}-ctx2048.{csv,log}` | promotion proof and rollback proof |
| `dmesg-after-all-runs.txt` | post-campaign GPU-fault signature scan + dmesg tail |

Key numbers: island decode 10240 0.0427 → 0.00417 ms (10.25×), PLE 4.93×,
planar t8 15.58×, zero byte mismatches; in-graph `batch_gdn_m1_conv`
1.53 → 0.165 ms/token; fixed-token 13.51 → 13.78 tok/s steady; promoted
default 13.80 tok/s.
