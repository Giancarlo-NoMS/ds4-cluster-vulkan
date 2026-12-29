# Qwen Q8_0 audit execution artifacts — 2026-10-12

Host: Ryzen 7 8700G / Radeon 780M, headless. No model GGUF run and no worker
deployment. The worker remained Ryzen 5 8500G on the prior binary.

`qwen-wrapper.log` is the final `DS4_VK_QWEN_MOE_BATCH_ONLY=1` filtered
parity run with pipeline warmup disabled: **15,815 checks, 0 failures**.
It includes integrated T4/T8 route-plan comparisons, NaN sentinels, growth /
shrink reuse, and zero local experts.

`kslice-wrapper.log` is the final `test_kslice` run: exit 0, including the
undersized F32 input rejected before dispatch. Its `BUG REPRODUCED` line is
the intentional negative control for omitting the K-window offset.

Reproduction from the repository root:

```sh
make vulkan-shaders
make -j2 vulkan-incremental
make -j2 tests/test_vulkan_parity tests/test_kslice
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_VK_QWEN_MOE_BATCH_ONLY=1 \
  timeout 180s ./tests/test_vulkan_parity
timeout 180s ./tests/test_kslice
spirv-val --target-env vulkan1.3 \
  vulkan/shaders/spv/vk_qwen_moe_q8_weighted_sum.spv
```

The two GPU wrappers were run sequentially on the host device. Post-run state:
GTT 0.09 GiB / 88 GiB, MemAvailable 87.5 GiB, headless, no resident DS4 model
run, and no new amdgpu command-submission failures.
