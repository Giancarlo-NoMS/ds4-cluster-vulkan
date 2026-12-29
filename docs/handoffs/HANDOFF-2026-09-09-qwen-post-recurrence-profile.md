# HANDOFF — Qwen post-recurrence production profile and next target

Date: 2026-09-09  
Scope: single-node Qwen Vulkan prefill, current production build, physical
prefill batch `M=128` unless stated.

## Executive result

The promoted GDN recurrence `col4` path is still the default on the current
build.  The clean profile log prints the selector message without an
environment override, and the old implementation remains available only as:

```text
DS4_QWEN_EXPERIMENTAL_GDN_RECURRENCE_COL4=0
```

The actual GDN `ssm_out` WMMA leaf is also active (`304.196 ms` in the clean
N=128 profile).  The previously suspicious ~747 ms value was an envelope or
marker interpretation issue, not evidence that the WMMA path had fallen back.
No source or production selector was changed in this reprofile.

Artifacts for the fresh profiles are in
[`artifacts/qwen-gdn-recurrence-20260909/reprofile-current`](artifacts/qwen-gdn-recurrence-20260909/reprofile-current).

## 1. Current production authority

Both clean profiles were run with the current defaults enabled:

- GDN `ssm_out` Q6_K x Q8_K INT8-WMMA;
- aligned QSA batching;
- IQ3_XXS rows4;
- IQ2_XS decode-reuse (`threshold=16`, `tile=32`);
- IQ4_NL transient INT8-WMMA (`threshold=16`);
- shared Q5 batch decode-reuse;
- F32 router rows4 batch;
- GDN recurrence `col4`.

| workload | result | authority evidence |
|---|---:|---|
| N=128 | `27.57 tok/s` | `n128.log`, rc=0, EOG `248046` |
| N=128 total GPU | `4325.904 ms` | low-perturbation leaf timestamps |
| N=512 | `26.40 tok/s` | `n512.log`, rc=0, EOG `248046` |
| N=512 first physical-batch GPU window | `4324.787 ms` | same leaf profile; later windows are non-additive marker windows |

The N=512 profile is a supporting multi-batch profile, not a full-prompt GPU
sum: the existing window markers overlap across physical batches.  End-to-end
throughput and completion are the authority for N=512.

The logs contain no new GPUVM fault, ring timeout, reset, device-lost, or
submission-ENOMEM signature in their before/after kernel snapshots.  The
short diagnostic runs attempted without `--raw` are explicitly non-authority
because they expanded the prompt to 137 tokens; one fallback attempt also
refused startup after the model arena reduced `MemAvailable`.  They are kept
under `reprofile-current/qsa-online-ab/` only for audit and must not be used
as performance evidence.

## 2. Clean N=128 leaf profile

GPU timestamps below are the stable leaf/envelope output from `n128.log`.
Nested envelope markers are shown only as context; they are not added to the
leaf total.

| leaf or diagnosed family | GPU ms | % of total GPU | interpretation |
|---|---:|---:|---|
| GDN QKV projection | 781.061 | 18.06% | largest single leaf; Q5_K x Q8_K, regular M=128 |
| QSA total envelope | 760.317 | 17.58% | includes projection/indexer/ordered selector+attention/output |
| routed IQ2_XS gate/up | 534.344 | 12.35% | current decode-reuse production path |
| routed IQ4_NL down | 507.744 | 11.74% | current transient WMMA production path |
| GDN control projection | 472.741 | 10.93% | previous Q6-control branch did not pass its gate |
| QSA batched projection | 425.884 | 9.84% | includes the regular frontend projections/cache work |
| shared expert total | 364.256 | 8.42% | shared Q5 batch-reuse production path |
| shared gate/up | 339.504 | 7.85% | Q5 path; prior Q5 WMMA architecture is closed |
| QSA `attn_q` | 308.831 | 7.14% | Q5_K x Q8_K, M=128,N=12288,K=2560 |
| GDN `ssm_out` WMMA body | 304.196 | 7.03% | confirmed promoted Q6_K x Q8_K path |
| QSA ordered selector+attention range | 148.278 | 3.43% | current marker covers selector, attention, and output round |
| GDN recurrence | 102.655 | 2.37% | promoted `col4`; do not reopen |
| GDN convolution | 89.990 | 2.08% | remaining GDN leaf |
| router total | 85.358 | 1.97% | F32 rows4 projection is 83.188 ms |
| QSA indexer | 36.980 | 0.85% | too small as a first dedicated campaign |

The clean full stage table remains in
[`n128.log`](artifacts/qwen-gdn-recurrence-20260909/reprofile-current/n128.log).

## 3. Ssm_out marker sanity

The log contains both:

```text
Qwen GDN recurrence col4 path active
Qwen GDN ssm_out Q6_K x Q8_K default path active
```

and the leaf pair:

```text
batch_gdn_ssm_out             306.712 ms
batch_gdn_ssm_out_int8_wmma   304.196 ms
```

The ~2.5 ms difference is the surrounding output glue.  This is the
authoritative WMMA body; no new GDN ssm_out work is justified by the old
747-ms envelope number.  `batch_attn_gdn` (1754.184 ms) is a nested envelope
over multiple GDN leaves and must not be used as an additive stage.

## 4. QSA ordered graph audit

The current aligned QSA graph is batchable for its frontend, but the selected
attention consumer is still recorded in token order.  In
`qwen_vulkan_full_attention_batch_device()`:

1. all Q/K/V and indexer frontend rows are produced at `M=128`;
2. K/V and raw index cache rows are written for the physical batch;
3. a token loop runs `qsa_select_model_tensor()`;
4. the selected list is consumed immediately by indexed attention;
5. the output is rounded and the single reusable selected buffer is overwritten
   for the next token.

For the production `24Q/2KV/256` BF16 cache contract, the default indexed
attention is `vk_qwen_attention_indexed_online_spv`:

- one Wave32 workgroup per query head;
- one token's selected list per dispatch;
- online `(m,l,O)` softmax state;
- no score LDS;
- BF16 K/V loads converted to F32;
- exact output round after attention.

The source therefore proves that causal visibility is not the only reason for
the current serialization.  Once all cache rows have been written, selector
results for different tokens are mathematically independent, but the runtime
has only one `qsa_selected_gpu` scratch list and deliberately interleaves
selector and attention to reuse it.

At N=128, the current host profile reports:

```text
qsa_batch_attention: 6144 dispatches, 6144 barriers
```

That is 12 QSA layers x 128 tokens x four average dispatches (Qwen score,
top-k, indexed attention, and F16 round).  This count is a scheduling signal,
not GPU-time authority.  The GPU marker named
`batch_qsa_batched_attention` encloses both the selector and indexed attention;
it is not a pure attention-body measurement.

## 5. Existing QSA attention authority and closed branches

The earlier QSA campaign measured the batched ordered range at approximately
`146.219 ms` versus `135.904 ms` for the token-wise graph (`+7.59%` in that
range), while the batched graph still won end-to-end.  The current clean leaf
is `148.278 ms`, consistent with that observation.

Already-closed branches remain closed:

- Q5_K x Q8_K WMMA for `attn_q`/`attn_output`;
- QSA `attn_q` rows8 DP4 (about `1.002x`, below the hard gate);
- QSA indexer WMMA as a first target;
- online GQA2, which was slower than the proven online single-head shader.

The current online shader's final ACO authority is retained in
[`vk_qwen_attention_indexed_online` stats](artifacts/qsa-online-softmax-20260905/vk_qwen_attention_indexed_online_spv_0000000000000000_exec0.stats.txt):

| resource | value |
|---|---:|
| Wave | Wave32 |
| SGPR / VGPR | 108 / 64 |
| LDS / scratch | 0 B / 0 B |
| spills | 0 |
| instructions | 1153 |
| VMEM / SALU / VALU | 48 / 184 / 483 |
| VOPD | 18 |
| code size | 6048 B |

It already has excellent occupancy; a same-shader constant or GQA2 tweak is
not the next architectural target.

## 6. Amdahl ranking after the reprofile

| candidate | current GPU share | plausible ceiling | decision now |
|---|---:|---:|---|
| GDN QKV Q5_K x Q8_K | 18.06% | large if a new DP4 schedule wins; previous Q5 WMMA is closed | defer until a separate exact-shape DP4 hypothesis exists |
| QSA frontend / `attn_q` | 9.84% / 7.14% | regular M=128 but previous rows8 was 1.002x | do not retry the rejected kernel |
| routed IQ2_XS | 12.35% | current decode-reuse is already promoted; next branch would be artifact/layout | frozen |
| routed IQ4_NL | 11.74% | transient WMMA is promoted; Q2-specific branch is closed | frozen |
| GDN control | 10.93% | previous compatible-work gate failed | frozen |
| shared gate/up | 7.85% | shared Q5 reuse already promoted; Q5 WMMA closed | frozen |
| QSA ordered selector+attention | 3.43% marker | dispatch count is large; a truly batched path could reduce scheduling and K/V traversal | **single next investigation** |

Recovering only the previously observed 12.4 ms QSA range delta would be about
`0.29%` of current total GPU, so a cosmetic barrier tweak is not enough.  The
next investigation is justified only if it tests a real architecture that
amortizes the 6144 token-loop dispatches and reaches at least a 1.5% projected
whole-GPU opportunity.

## 7. Exactly one next recommendation

**Run a diagnostic-only QSA ordered-selector/attention batching experiment:**
allocate per-token selected-ID storage, batch the already-safe selector work
after the physical-batch cache writes, and benchmark a token-major online
attention dispatch that consumes one selected row per token.  Keep the current
single-buffer token loop as control, preserve the exact BF16/F32 online
softmax contract and causal `n_kv` limits, and do not integrate until the
exact M=128 microbench is >1.10x faster and the measured coverage projects at
least 1.5% whole-GPU gain.  Do not retry Q5 WMMA, GQA2, or any GDN/MoE path in
that experiment.

