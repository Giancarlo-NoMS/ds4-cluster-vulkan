# HANDOFF — Qwen WMMA GDN control-projection decision

Date: 2026-09-07  
Scope: Qwen Vulkan, single node, prefill only  
Campaign: optimization stacking on the promoted GDN `ssm_out` WMMA path

## Executive verdict

**NO-GO. Stop this control-projection WMMA branch before implementation.**

The low-perturbation decomposition of the first physical `M=128` prefill
batch found no current GDN control projection using the proven Q6_K × Q8_K
contract:

```text
eligible Q6_K x Q8_K control GPU time = 0.000 ms
total first-batch GPU time            = 6016.231 ms
eligible share                         = 0.00%
```

This is below the required approximately 4% share gate. The one Q6_K
control tensor is currently Q6_K × F32, not Q6_K × Q8_K, and is therefore not
eligible for reuse of the successful `ssm_out` integer-WMMA architecture. The
35 remaining gate tensors are Q5_K × Q8_K, the format already rejected by the
QKV campaign. Alpha and beta are F32 projections. No control WMMA kernel,
repack cache, model flag, A/B pair, or new ISA capture was created.

The existing `ssm_out` WMMA path stayed enabled and unchanged during the
decomposition run:

```text
DS4_QWEN_EXPERIMENTAL_INT8_WMMA_GDN_SSM_OUT=1
```

## 0. Authority, workload, and validity

The authority decomposition command used the current production tree plus the
promoted `ssm_out` flag, `DS4_QWEN_GPU_PROFILE=1`, and
`DS4_QWEN_PROFILE=1`. The prompt contained 232 input tokens. The first
physical batch was `M=128` (the authority profile below); the tail was `M=104`
and remains outside the WMMA threshold decision.

The effective control was the current production tree with `ssm_out` WMMA on,
QKV WMMA off, and control WMMA off:

```text
DS4_QWEN_EXPERIMENTAL_INT8_WMMA_GDN_SSM_OUT=1
DS4_QWEN_GPU_PROFILE=1
DS4_QWEN_PROFILE=1
./ds4 --vulkan --model Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  --prompt-file /tmp/qwen-qkv-prompt.txt -n 1 --temp 0 --seed 42
```

No `DS4_QWEN_EXPERIMENTAL_INT8_WMMA_GDN_QKV` or control-WMMA flag was set.

The run returned `rc=0`, completed the requested workload, used Vulkan, and
reported no NaN, CPU fallback, ring timeout, GPU reset,
`VK_ERROR_DEVICE_LOST`, or command-submission `ENOMEM`. Before/after kernel
snapshots contain only the known benign AMDGPU process-cleanup line about VM
memory statistics being non-zero at process fini; there was no page-fault or
reset signature.

Artifacts:

- [profile and runtime log](artifacts/qwen-wmma-gdn-control-20260907/profile-m128-tail.log)
- [GGUF tensor inventory](artifacts/qwen-wmma-gdn-control-20260907/gguf-inventory.log)
- [kernel snapshot before](artifacts/qwen-wmma-gdn-control-20260907/dmesg-before.log)
- [kernel snapshot after](artifacts/qwen-wmma-gdn-control-20260907/dmesg-after.log)

Only low-perturbation GPU timestamp markers were added around the existing
three control calls in `ds4.c`; no production or experimental model path was
changed. The fresh binary was rebuilt with `make -j2 vulkan` before the
authority run.

## 1. Exact GDN control decomposition

The model has 36 recurrent GDN layers, with layer indices
`0,1,2,4,5,6,8,9,10,...,44,45,46`. The control frontend makes one
`attn_gate`, one `ssm_alpha`, and one `ssm_beta` projection call per recurrent
layer. GGUF inventory reports dimensions as `[K,N]`; the Vulkan matvec
therefore uses `K=2560`, `N=6144` for the gate and `K=2560`, `N=48` for alpha
and beta. The table is from the first `M=128` batch and uses GPU timestamps,
not dispatch count as a timing proxy.

| tensor/projection | calls and layers | weight / activation | M / N / K | current production kernel | GPU ms | % of total GPU | Q6_K × Q8_K compatible? | same contract as `ssm_out` WMMA? |
|---|---|---|---:|---|---:|---:|---|---|
| `blk.<layer>.attn_gate.weight` (35 tensors) | 35; all recurrent layers except `blk.2` | Q5_K / shared prequant Q8_K (`batch_qwen_q8_k_gpu`) | 128 / 6144 / 2560 | `vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w.comp` | 450.960 | 7.50% | **No** | **No** |
| `blk.2.attn_gate.weight` | 1; `blk.2` only | Q6_K / F32 input | 128 / 6144 / 2560 | `vk_matvec_q6_k_rows4.comp` | 18.358 | 0.31% | **No** | **No** |
| `blk.<layer>.ssm_alpha.weight` | 36; every recurrent layer | F32 / F32 | 128 / 48 / 2560 | `vk_matvec_f32.comp` | 2.382 | 0.04% | **No** | **No** |
| `blk.<layer>.ssm_beta.weight` | 36; every recurrent layer | F32 / F32 | 128 / 48 / 2560 | `vk_matvec_f32.comp` | 2.393 | 0.04% | **No** | **No** |
| **control aggregate** | **36 batches of three calls** | — | — | — | **474.103** | **7.88%** | **0.000 ms eligible** | — |

The outer control marker is 474.103 ms. The finer markers sum to 474.093 ms;
the 0.010 ms difference is timestamp/rounding overhead. The full first-batch
GPU total is 6016.231 ms. The QKV range in the same run is 785.013 ms
(13.05%), and the promoted `ssm_out` range is 306.829 ms (5.10%), including
304.294 ms (5.06%) in its integer-WMMA marker.

The Q6 gate result is not a mistaken omission: `qwen_vulkan_gdn_matvec_tensor_ex`
selects the Q6_K × Q8_K route only for the value-width `ssm_out` shape or an
explicit `DS4_QWEN_VULKAN_GDN_Q6_Q8` experiment. The `attn_gate` shape has
`K=2560`, so the authority run uses the F32-input Q6 shader.

## 2. Q6-compatible share and decision gate

The required calculation is:

```text
T(Q6_K x Q8_K control) = 0.000 ms
T(total GPU)            = 6016.231 ms
share                   = 0.000 / 6016.231 = 0.00%
```

The decision threshold is approximately 4–5% of total GPU time. The result is
an unambiguous **NO-GO**. Even incorrectly counting the incompatible lone Q6
gate would yield only `18.358 / 6016.231 = 0.305%`, still below the gate;
that number is not Q6_K × Q8_K work and is not used as eligible work.

## 3. Contract comparison with the proven `ssm_out` path

The promoted path is a Q6_K weight, existing Q8_K activation, integer WMMA
partial accumulation, exact Q6 scale semantics, and FP32 accumulation at the
production semantic point. Its shader is
`vulkan/shaders/vk_qwen_int8_wmma_fused_q6_k_q8_k.comp` and its validated
shape is the value-width `ssm_out` projection (`K=6144`).

The control family does not provide that contract:

- 35 gate matrices are Q5_K and use the production Q5_K × Q8_K shader. That
  format was measured slower than its production kernel in the preceding QKV
  campaign and is explicitly out of scope here.
- `blk.2.attn_gate.weight` is Q6_K, but its current production activation is
  F32 and its shader is the non-WMMA Q6_K/F32 rows4 path. It is not a
  Q6_K × Q8_K candidate under the current authority configuration.
- Every alpha and beta matrix is F32×F32 and has no Q6 integer contract.

`DS4_QWEN_VULKAN_GDN_Q6_Q8=1` is an unvalidated, explicit activation-
quantization experiment. Enabling it would change the authority contract and
would require a separate numerical/performance campaign; it was not enabled,
implemented, or used to manufacture eligible share in this decision.

## 4. Exact selected shape and microbench hard stop

There is **no selected Q6_K × Q8_K control shape**. The only Q6 control shape
observed is `M=128, N=6144, K=2560`, but it is Q6_K × F32 and therefore fails
the contract gate. The Q5 shape is also not selected.

Consequently the required production-versus-WMMA exact-shape microbench is
**N/A by rule**. It was not run, because doing so would invent a candidate
after the share gate had already failed. The hard stop is before candidate
microbench, repack/cache creation, ISA capture, model integration, logits
comparison, or five-pair A/B.

## 5. Correctness, ISA, integration, and cost status

No control candidate exists, so there is no candidate-vs-production
microkernel correctness table, final-ACO ISA, WMMA resource report, model
output comparison, final-logit comparison, greedy-continuation comparison, or
incremental full-model result to report. These are intentionally **not run**
after the mandatory NO-GO gate.

The control decomposition itself completed normally with the existing
`ssm_out` winner enabled. No new control repack bytes, resident cache, startup
time, or prefill latency were added. The profiling markers are diagnostic only
and do not introduce a control kernel or change decode behavior.

The A/B that would have been required if the gates had passed was therefore
not started:

```text
control:  ssm_out WMMA ON, control WMMA OFF
candidate: ssm_out WMMA ON, control WMMA ON
```

There is no incremental gain to claim over the current `ssm_out` winner and no
new cumulative gain over the original production baseline from this branch.

## 6. Decision

Do not implement another GDN control INT8-WMMA path in this campaign. Do not
touch the rejected Q5_K QKV path, the Q6/F32 gate, or the F32 alpha/beta
projections. The promoted Q6 `ssm_out` implementation remains fixed and is
the control for future optimization work.

## 7. Next recommendation (exactly one)

**QSA prefill batching: rewrite the current M=1 work into batched `M>=16/32`
prefill work.**
