# qwen-q6-ssm-out-20260910 — raw evidence index

Item D campaign: Q6_K × Q8_K `ssm_out` matvec with direct Q8_K activation
reads (no LDS staging or barriers) and the `q - 32` adjustment folded into
the Q8_K `bsums`.  Result: **promoted**, bit-identical to the
packed-activation q6w kernel.  See
`HANDOFF-2026-09-10-qwen-q6-direct-act.md` and
`SESSION_STATE-2026-09-10-qwen-backlog-complete.md`.

## Session snapshots (pre-run protocol)

Every Vulkan run was preceded by `scripts/vk-session-snapshot.sh`:

| file | run |
|---|---|
| `session-before-q6-baseline.txt` | packed_act vs q6w baseline [6144→2560] |
| `session-before-q6-direct-6144.txt` | barrier-only direct variant, production shape |
| `session-before-q6-direct-2560.txt` | barrier-only direct variant, control shape |
| `session-before-q6-direct2-6144.txt` | bsum-folded direct2, production shape (fixture without bsums) |
| `session-before-q6-direct2-fixed-6144.txt` | bsum-folded direct2 after the fixture fix |
| `session-before-q6-direct2-2560.txt` | bsum-folded direct2, control shape |
| `session-before-prof-q6-direct.txt` | in-graph profile with `Q6_DIRECT_ACT=1` |
| `session-before-fixed-q6-control.txt` | fixed-token 32 control |
| `session-before-fixed-q6-direct.txt` | fixed-token 32 direct |
| `session-before-parity-q6-direct.txt` | Q6×Q8 parity with direct |
| `session-before-parity-gdn-direct.txt` | GDN decode parity with direct |
| `session-before-parity-q6-default.txt` | Q6×Q8 parity after promotion |
| `session-before-promotion-default.txt` | promoted default (no env) |
| `session-before-promotion-rollback.txt` | rollback `DS4_QWEN_Q6_DIRECT_ACT=0` |

All runs finished with no GPUVM fault / ring timeout / reset /
`VK_ERROR_DEVICE_LOST`.

## Evidence files

| file | content |
|---|---|
| `q6-words-baseline.txt` | packed_act 0.2088 / q6w 0.1821 ms GPU p50 |
| `q6-direct-6144x2560.txt`, `q6-direct-2560x6144.txt` | barrier-only variant (1.06× / 1.04×) |
| `q6-direct2-6144x2560.txt`, `q6-direct2-2560x6144.txt` | final direct2 (1.105× / 1.063×, bit-exact) |
| `ds4-ctx2048-q6-direct.{csv,log}` | in-graph profile with direct (`ssm_out` 6.64 → 6.00 ms/token) |
| `ds4-fixed-ctx2048-q6-{control,direct}.{csv,log}` | fixed-token ctx2048, 32 gen, A/B + `--show-output` |
| `parity-q6-q8-{direct,default}.log` | `DS4_VK_QWEN_Q6_Q8_ONLY=1`, 10 checks / 0 failures (env-on and promoted default) |
| `parity-gdn-{direct,default}.log` | `DS4_VK_QWEN_GDN_ONLY=1`, 17 checks / 0 failures (env-on and promoted default) |
| `ds4-promotion-{default,rollback}-ctx2048.{csv,log}` | promotion proof (14.74 tok/s) and rollback proof (14.61) |
| `dmesg-after-all-runs.txt` | post-campaign GPU-fault signature scan + dmesg tail |
