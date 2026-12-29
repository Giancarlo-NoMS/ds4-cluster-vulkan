# HANDOFF — Qwen MTP: Q4_K x Q8_K TM=2 target-head kernel (2026-09-18)

Executes item 1 of the small-M sequence in
`AUDIT-2026-09-17-qwen-mtp-performance-recovery.md` §8.2 on the exact target
output head.  Scope was kept narrow: one dedicated two-token Q4_K kernel, M=1
arithmetic preserved per row, no routed MoE / recurrence changes.

## 1. Headline

* The dedicated kernel exists and **is bit-exact against two M=1 head calls**
  on captured real verifier inputs (A/B diagnostic: 0/248320 differing
  logits on both rows) and the CLI trajectory is byte-identical to the
  exact per-row tier, repeatably.
* Head-family GPU time drops from **7.055 ms to 5.29–5.31 ms per verify**
  (M=2, –25%, two runs), i.e. **≈1.56 ms/cycle** off the whole verify.
* The harness `phase6b m2 head-exact` differential **failed in the last
  combined run** (`logits_max=10.304842`, 1 top/argmax mismatch) while the
  CLI parity and the kernel A/B passed.  That contradiction is the open item;
  it must be classified before TM=3..5 work (see §6).

## 2. Implementation

| Piece | Location |
|---|---|
| Dedicated shader (4 rows/WG, 2 tokens, one weight load per lane) | `vulkan/shaders/vk_matvec_q4_k_q8_k_tm2.comp` → `vk_matvec_q4_k_q8_k_tm2_spv` |
| Dispatch (rows `ceil(out_dim/4)`, tokens `1`) | `ds4_vulkan.c: q4_k_q8_k_impl(..., tm2_allowed)`; TM=2 only for `n_tok == 2`, `packed_act` and the explicit head entry |
| Head-only entry | `ds4_gpu_matmul_q4_k_q8_k_tm2_tensor()` (`ds4_gpu.h`), reached through `qwen_vulkan_gdn_matvec_head_tm2_tensor()` in `ds4.c` |
| Verify policy bit | `qwen_verify_batch_policy.head` (bit 16; env token `head`, shorthand `head-exact`), `eval_verify_band` runs one band matvec + per-row argmax |
| Test hook bit 16 | `ds4_test_session_mtp_verify_policy` (`DS4_TEST_HOOKS`) |
| Test differential | `tests/test_qwen_mtp_session.c`: `{29, "head-exact"}` prim plus a dedicated **M=2** bit-exact differential |
| A/B diagnostic | `DS4_QWEN_Q4_TM2_AB=1` inside the band head block: one M=1 head per row vs the TM=2 row, prints `bad/max_abs/first` |
| Env switches | `DS4_QWEN_Q4_TM2=1` enables the kernel; the band head path is `DS4_QWEN_MTP_VERIFY_BATCHED=head-exact` |

The shader is a **verbatim copy of the M=1 packed-act rows4 arithmetic**
(`vk_matvec_q4_k_q8_k_dp4_rows4_packed_act.comp`): same 8-lane cluster,
`q4_k_scale_min`, `dotPacked4x8EXT` pairing and `subgroupClusteredAdd(8)`.
The only additions are the token loop and the per-lane hoist of the eight
packed Q4 dwords, reused by both token columns.

## 3. Exactness evidence

* **CLI parity** (`p5`, `fin` runs): `hc,ple,conv` vs `head-exact TM2=1`
  stdout byte-identical, 16/32 tokens, `stop=limit`; `fin-tm2` repeated
  byte-identically (`fin-tm2b`).
* **Kernel A/B on real inputs** (`p5-tm2ab.log`, M=2 first cycle):
  `row=0 bad=0/248320 max_abs=0`, `row=1 bad=0/248320 max_abs=0`.
* **Phase6b**: `prim=head-exact` (M=5, rows4 path) `R_max=0 logits_max=0
  top/argmax=0 pass=1`, `qualified=0x1d`.
* **Default path intact**: the full `tests/test_qwen_mtp_session` with
  TM2 off (`rows4` batch head) passes rc=0, zero FAIL, `phase6b m2
  head-exact pass=1`, `ok (prime_ms=119.58 steps=50)`
  (`tm2-default-check.log`), so the tree is safe to continue from with the
  TM=2 kernel opt-in only.
* **Open failure**: the added `phase6b m2 head-exact` line reported
  `R_max=0 logits_max=10.304842 top_mismatch=1 argmax_mismatch=1 pass=0`
  in the final combined run (same binary that is exact in the CLI and in
  the A/B).  Note the pre-fix (broken `q_shift`) kernel had passed the same
  line in `tm2-qual3.log`, so the differential itself is not yet trusted:
  either it is flaky/order-dependent, or the kernel has an input-specific
  race that the CLI inputs did not hit.

## 4. Performance (correct kernel, M=2, K=1, N=32, coding fixture)

GPU coarse profile, per verify window (18 windows each):

| run | `vf_head_mv` | `vf_head` family | GPU total |
|---|---:|---:|---:|
| `hc,ple,conv` per-row (2 M=1 calls) | 7.055 ms | 7.102 ms | 124.01 ms |
| `head-exact` TM2=1 | **5.290 ms** | **5.339 ms** | **122.45 ms** |
| `head-exact` TM2=1 (repeat) | 5.307 ms | 5.354 ms | 122.50 ms |

Saving: **1.77 ms per verify on the head GEMV, ≈1.56 ms/cycle** on the whole
verify (–1.3%).  The TM=2 kernel halves the Q4_K weight traffic of two GEMVs
but the family also contains activation quantization, argmax and the output
HC; the floor is a single weight stream (~3.5 ms).

Historical reference: the unhoisted exact v1 kernel measured 6.33 ms (+10%);
the hoisted-but-wrong (missing `q_shift`) version measured 4.28 ms and
diverged — do not use those numbers.

## 5. Budget after this step

Audit K=1 +10% target: V ≤ 97.9 ms/cycle.  The exact band tier now measures
122.45 ms GPU (124.0 without the head tile), so **≈24.5 ms/cycle remain**.
The head is now the smallest of the dense families; the next targets stay:
HC Q8_0 TM=2 (inject kept on M=1), Q5/Q6 GDN QKV/control TM=2, ssm_out out
of the per-row recurrence, shared expert batched with routed MoE exact M=1.

## 6. Open item and next step

Classify the `phase6b m2 head-exact` failure before any TM=3..5 polishing:

```bash
# in-repo, under scripts/vk-test-guard.sh
export DS4_QWEN_MTP_FILE=<mtp gguf>
DS4_QWEN_Q4_TM2=1 DS4_QWEN_Q4_TM2_AB=1 \
  timeout 2400 ./tests/test_qwen_mtp_session <target shard 00001>
```

* If the `qwen-mtp-q4tm2-ab:` lines show `bad=0` for both rows while the
  differential still fails, the bug is in the test differential
  (state/policy ordering or comparison buffers) and the kernel stays.
* If a row shows `bad>0`, the kernel has an input-dependent defect; capture
  the failing row's activation band and reduce it to a synthetic fixture.

Also for the record, this work exposed two infrastructure issues:

* the shader initially dropped `q_shift` (odd Q4 groups read the low nibble):
  fixed; bit-exactness on one input does not prove the kernel, the A/B on
  real rows does;
* `make vulkan-incremental` links `ds4` before the final recompilation of
  `build/vulkan/obj/ds4_vulkan.o` in the same invocation (phony
  `vulkan-shaders`), so timestamp order is misleading; build with `-j1` and
  verify the binary used in a measurement contains the intended SPIR-V.

## 7. Artifacts and hashes

Audit artifact dir `docs/audits/artifacts/qwen-mtp-performance-20260917/`:
`fin-{perrow,tm2,tm2b}.{log,stdout}`, `p5-{base,tm2,tm2ab}.{log,stdout}`,
`tm2-qual{2,3}.log`, `tm2-final-run.log`, `tm2-*-snap.txt*`.

| Item | SHA256 (first 16) |
|---|---|
| `ds4` | `4f6c17f68d356aa2` |
| `ds4.c` | `dd02203b30948748` |
| `ds4_vulkan.c` | `72ac686d6727a3c4` |
| `vulkan/vk_pipeline.c` | `7f988aa1c770b91f` |
| `vk_matvec_q4_k_q8_k_tm2.comp` | `bc41d86338451f3f` |
| `tests/test_qwen_mtp_session` | `cce1cf85599172e0` |
