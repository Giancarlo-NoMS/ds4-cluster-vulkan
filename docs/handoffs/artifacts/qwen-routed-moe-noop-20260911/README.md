# qwen-routed-moe-noop-20260911 — raw evidence index

Routed MoE M=1 re-measurement with a noop-calibrated boundary and an N-chain
linear fit, one native-style IQ4 candidate (island-validated, NO-GO as default
because of greedy-matrix divergence), a Q8_0-contract sibling, and the latent
interleaved-nibble bug in the quarantined ds4 F32 IQ4 shaders.  No production
change (the F32 path stays opt-in via `DS4_QWEN_IQ4_NATIVE=1`).  See
[HANDOFF-2026-09-11-qwen-routed-moe-native-truth.md](../../HANDOFF-2026-09-11-qwen-routed-moe-native-truth.md)
§7 for the promotion decision.

## Boundary calibration / native truth

| file | content |
|---|---|
| `native-noop.log`, `native-noop7.log`, `native-noop14.log` | graph-compute boundary: p50 0.038 / 0.040 / 0.057 ms |
| `native-chain-iq2.txt`, `native-chain-iq4.txt`, `native-chain2.log` | `--chain N` host p50 sweep; fit gives IQ2 body 0.052 / IQ4 body 0.0945 ms |
| `native-iq{2,4}-noop-session.log`, `...-logger*.{out,err}` | clean host runs; non-concurrent logger is perturbed (not authority) |

## ds4 controls and candidates

| file | content |
|---|---|
| `ds4-iq{2,4}-skinny.log` | production rows4 bodies 0.0870 / 0.1797 ms |
| `ds4-iq4-wave32-variants.log` | quarantined F32 variants 0.30-0.32 ms (interleaved-nibble bug) |
| `ds4-iq4-native-candidate.log` | first candidate run — fault (missing `pc.w` base) |
| `ds4-iq4-native-fixed{2,}.log` | candidate after fix: 0.1096 ms, 1.64x; corrected GGUF oracle |
| `ds4-iq4-native-bases.log`, `ds4-iq4-rt-validate*.log` | bases-mode and Q8-round-trip hybrid validation (`rt_vs_ctrl_rel` 1.2e-7) |
| `ds4-iq4-native-q8{,-on,-off}.log`, `ds4-iq4-q8-isolate.log` | Q8-contract native sibling: 0.2385 ms, same error as control |
| `ds4-iq4-bitexact-{island,v2,confirm}.log` | bit-exact native architecture: `diff_values=0` / 25,600 outputs, 0.2469 ms (0.73x production) |

## Promotion attempt (F32 native) — NO-GO for default

| file | content |
|---|---|
| `greedy-iq4native-default.log`, `greedy-iq4native-rollback.log`, `greedy-iq4f32-pure.log` | ctx2048 greedy: F32 diverges, Q8 control reproduces the old text |
| `ds4-fixed-iq4f32.{csv,log}`, `ds4-fixed-iq4f32-rollback.{csv,log}` | fixed-token: 15.72 vs 15.35 tok/s steady (+2.4 %) |
| `ds4-prof-iq4f32.log`, `ds4-prof-iq4f32-rollback.log` | `batch_moe_m1_down` 8.452 -> 7.219 ms/token; mid_quant skipped; TOTAL -3.0 % |
| `greedymatrix-{story,security}-{f32,q8}.{csv,log}` | 2x4 greedy matrix: only 3/8 continuations identical |
| `final-default-smoke.log`, `final-optin-smoke.log` | final defaults: Q8 path by default, F32 with `DS4_QWEN_IQ4_NATIVE=1` |

## Protocol / incident

| file | content |
|---|---|
| `incident-gpu-resets.txt` | bring-up fault record: 2 gfx + 1 compute ring reset, TCP page fault 0x3000, root cause and fix; post-fix runs clean |
| `dmesg-after-routed-moe.txt`, `dmesg-final.txt` | post-run fault scans (only the known bring-up resets) |
| `session-before-*.txt` | pre-run snapshots for every GPU command |
