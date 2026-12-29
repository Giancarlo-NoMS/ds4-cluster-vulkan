CC ?= cc
UNAME_S := $(shell uname -s)
.DEFAULT_GOAL := all

ifeq ($(UNAME_S),Darwin)
NATIVE_CPU_FLAG ?= -mcpu=native
SAMPLING_TEST :=
else
NATIVE_CPU_FLAG ?= -march=native
SAMPLING_TEST := tests/test_sampling
endif

DEBUG_FLAGS ?= -g
CFLAGS ?= -O3 -ffast-math $(DEBUG_FLAGS) $(NATIVE_CPU_FLAG) -Wall -Wextra -std=c99
OBJCFLAGS ?= -O3 -ffast-math $(DEBUG_FLAGS) $(NATIVE_CPU_FLAG) -Wall -Wextra -fobjc-arc
QUALITY_CFLAGS ?= -O3 $(DEBUG_FLAGS) $(NATIVE_CPU_FLAG) -Wall -Wextra -std=c11

LDLIBS ?= -lm -pthread
METAL_SRCS := $(wildcard metal/*.metal)
ROCM_SRCS := $(wildcard rocm/*.cuh)
DS4_TEST_MODEL ?= ds4flash.gguf
DS4_TEST_MTP ?= gguf/DeepSeek-V4-Flash-MTP-Q4K-Q8_0-F32.gguf
DS4_DSPARK_MODEL ?= $(DS4_TEST_MODEL)
DS4_DSPARK_SUPPORT ?= gguf/DeepSeek-V4-Flash-DSpark-support-0731.gguf

ifeq ($(UNAME_S),Darwin)
METAL_LDLIBS := $(LDLIBS) -framework Foundation -framework Metal
CORE_OBJS = ds4.o ds4_qwen4exp.o ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_metal.o ds4_layer_pack.o
CPU_CORE_OBJS = ds4_cpu.o ds4_qwen4exp.o ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_layer_pack.o
else
CFLAGS += -D_GNU_SOURCE -fno-finite-math-only
CUDA_HOME ?= $(shell if [ -x /usr/local/cuda/bin/nvcc ]; then \
	printf '%s' /usr/local/cuda; \
	elif command -v nvcc >/dev/null 2>&1; then \
	dirname "$$(dirname "$$(command -v nvcc)")"; \
	else \
	printf '%s' /usr/local/cuda; \
	fi)
NVCC ?= $(CUDA_HOME)/bin/nvcc
CUDA_ARCH ?=
ifneq ($(strip $(CUDA_ARCH)),)
ifneq ($(filter sm_120 sm_120a,$(strip $(CUDA_ARCH))),)
NVCC_ARCH_FLAGS := -gencode arch=compute_120a,code=sm_120a -DDS4_CUDA_HAVE_MXF4=1
else ifneq ($(filter sm_121 sm_121a,$(strip $(CUDA_ARCH))),)
NVCC_ARCH_FLAGS := -gencode arch=compute_121a,code=sm_121a -DDS4_CUDA_HAVE_MXF4=1
else
NVCC_ARCH_FLAGS := -arch=$(CUDA_ARCH)
endif
endif
NVCCFLAGS ?= -O3 -g -lineinfo --use_fast_math $(NVCC_ARCH_FLAGS) -Xcompiler $(NATIVE_CPU_FLAG) -Xcompiler -pthread
# Vendored llama.cpp mmq prefill tier (cuda/mmq/, see cuda/mmq/VENDOR.md).
MMQ_INCLUDES := -Icuda/mmq
MMQ_OBJS := cuda/mmq/ds4_ggml_stubs.o cuda/mmq/ds4_mmq.o cuda/mmq/ds4_mmq_d2r.o cuda/mmq/quantize.o cuda/mmq/mmid.o cuda/mmq/mmvq.o cuda/mmq/ds4_repack.o
CORE_OBJS = ds4.o ds4_qwen4exp.o ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_cuda.o ds4_layer_pack.o $(MMQ_OBJS)
CPU_CORE_OBJS = ds4_cpu.o ds4_qwen4exp.o ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_layer_pack.o
CUDA_LDLIBS ?= -lm -Xcompiler -pthread -L$(CUDA_HOME)/targets/sbsa-linux/lib -L$(CUDA_HOME)/lib64 -lcudart -lcublas
HIPCC ?= $(shell command -v hipcc 2>/dev/null || echo /opt/rocm/bin/hipcc)
ROCM_ARCH ?= gfx1151
ROCM_CFLAGS ?= -O3 -ffast-math -g -fno-finite-math-only -pthread -D__HIP_PLATFORM_AMD__ -Wno-unused-command-line-argument --offload-arch=$(ROCM_ARCH)
ROCM_LDLIBS ?= -lm -pthread -lhipblas -lhipblaslt
DS4_LINK ?= $(NVCC) $(NVCCFLAGS)
DS4_LINK_LIBS ?= $(CUDA_LDLIBS)
METAL_LDLIBS := $(LDLIBS)
endif

.PHONY: all help clean test-qwen4exp-profile test-qwen4exp-ple test-qwen4exp-hc test-qwen4exp-mtp-ref test-qwen4exp-gdn test-qwen4exp-moe test-qwen4exp-qsa test-qwen4exp-loader test-qwen4exp-output test-qwen4exp-state test-qwen-heads-partition test-qwen-pack-manifest test-qwen-pack-tool test-qwen-pack-loader test-iq4-kslice test-iq4-kslice-q8 test-tp-expert-chain test-qwen4exp-vulkan-session test-qwen4exp-vulkan-ple test-qwen-mtp-loader test-qwen-ple-q8 qwen4exp-gguf-inventory vulkan-incremental test-qwen-mtp-session test-metal-session-batch test-mxfp4-cuda test-cuda-session-batch test-cuda-mixed-batch dspark-acceptance dspark-verify-depth mtp-verify-depth test-tp-verify-protocol test-qwen-int8-wmma-q6 test-tp-harness cpu cuda cuda-spark cuda-generic cuda-regression strix-halo rocm vulkan-shaders vulkan-functional-gate FORCE

FORCE:

ifeq ($(UNAME_S),Darwin)
.PHONY: metal-decode-schedule-bench metal-prefill-variant-bench check-mxfp4-half-lut

all: ds4 ds4-server ds4-bench ds4-eval ds4-agent

help:
	@echo "DS4 build targets:"
	@echo "  make              Build Metal ./ds4, ./ds4-server, ./ds4-bench, ./ds4-eval, and ./ds4-agent"
	@echo "  make cpu          Build CPU-only ./ds4, ./ds4-server, ./ds4-bench, ./ds4-eval, and ./ds4-agent"
	@echo "  make test         Build and run tests"
	@echo "  make metal-decode-schedule-bench  Build the balanced Metal decode schedule benchmark"
	@echo "  make metal-prefill-variant-bench  Build the balanced Metal prefill variant benchmark"
	@echo "  make check-mxfp4-half-lut  Verify the checked-in MXFP4 half LUT matches the generator"
	@echo "  make test-mxfp4-metal  Check the MXFP4 half LUT, then run Metal MXFP4 exactness tests"
	@echo "  make dspark-verify-depth  Run DSpark speculative verification smoke if support GGUF is present"
	@echo "  make mtp-verify-depth  Run legacy MTP speculative verification smoke if MTP GGUF is present"
	@echo "  make clean        Remove build outputs"

ds4: ds4_cli.o ds4_help.o linenoise.o ds4_gpu_args.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ ds4_cli.o ds4_help.o linenoise.o ds4_gpu_args.o $(CORE_OBJS) $(METAL_LDLIBS)

ds4-server: ds4_server.o ds4_help.o ds4_kvstore.o rax.o ds4_gpu_args.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ ds4_server.o ds4_help.o ds4_kvstore.o rax.o ds4_gpu_args.o $(CORE_OBJS) $(METAL_LDLIBS)

ds4-bench: ds4_bench.o ds4_help.o ds4_gpu_args.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ ds4_bench.o ds4_help.o ds4_gpu_args.o $(CORE_OBJS) $(METAL_LDLIBS)

ds4-eval: ds4_eval.o ds4_help.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ ds4_eval.o ds4_help.o $(CORE_OBJS) $(METAL_LDLIBS)

ds4-agent: ds4_agent.o ds4_help.o ds4_web.o ds4_kvstore.o linenoise.o ds4_gpu_args.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ ds4_agent.o ds4_help.o ds4_web.o ds4_kvstore.o linenoise.o ds4_gpu_args.o $(CORE_OBJS) $(METAL_LDLIBS)

gguf-tools/quality-testing/score_official: gguf-tools/quality-testing/score_official.c ds4.h $(CORE_OBJS) rax.o ds4_gpu_args.o
	$(CC) $(QUALITY_CFLAGS) -I. -o $@ gguf-tools/quality-testing/score_official.c $(CORE_OBJS) rax.o ds4_gpu_args.o $(METAL_LDLIBS)

tests/test_metal_session_batch.o: tests/test_metal_session_batch.c ds4.h
	$(CC) $(CFLAGS) -I. -c -o $@ tests/test_metal_session_batch.c

tests/test_metal_session_batch: tests/test_metal_session_batch.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

test-metal-session-batch: tests/test_metal_session_batch
	DS4_TEST_MODEL="$(DS4_TEST_MODEL)" ./tests/test_metal_session_batch

speed-bench/metal_decode_schedule_bench.o: speed-bench/metal_decode_schedule_bench.c ds4.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

speed-bench/metal_decode_schedule_bench: speed-bench/metal_decode_schedule_bench.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

metal-decode-schedule-bench: speed-bench/metal_decode_schedule_bench

speed-bench/metal_prefill_variant_bench.o: speed-bench/metal_prefill_variant_bench.c ds4.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

speed-bench/metal_prefill_variant_bench: speed-bench/metal_prefill_variant_bench.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

metal-prefill-variant-bench: speed-bench/metal_prefill_variant_bench

tests/test_mxfp4_metal.o: tests/test_mxfp4_metal.c ds4_gpu.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

tests/test_mxfp4_metal: tests/test_mxfp4_metal.o ds4_metal.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

check-mxfp4-half-lut:
	python3 metal/generate_mxfp4_half_lut.py --check

test-mxfp4-metal: check-mxfp4-half-lut tests/test_mxfp4_metal
	./tests/test_mxfp4_metal

cpu: ds4_cli_cpu.o ds4_server_cpu.o ds4_bench_cpu.o ds4_eval_cpu.o ds4_agent_cpu.o ds4_help.o ds4_web.o ds4_kvstore.o linenoise.o rax.o ds4_gpu_args_cpu.o $(CPU_CORE_OBJS)
	$(CC) $(CFLAGS) -o ds4 ds4_cli_cpu.o ds4_help.o linenoise.o ds4_gpu_args_cpu.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o ds4-server ds4_server_cpu.o ds4_help.o ds4_kvstore.o rax.o ds4_gpu_args_cpu.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o ds4-bench ds4_bench_cpu.o ds4_help.o ds4_gpu_args_cpu.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o ds4-eval ds4_eval_cpu.o ds4_help.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o ds4-agent ds4_agent_cpu.o ds4_help.o ds4_web.o ds4_kvstore.o linenoise.o ds4_gpu_args_cpu.o $(CPU_CORE_OBJS) $(LDLIBS)

cuda-regression:
	@echo "cuda-regression requires a CUDA build"
else
# Linux production builds use Vulkan by default.  CUDA/ROCm remain explicit
# alternative targets, and `make cpu` is the explicit CPU-only diagnostics build.
all: vulkan

help:
	@echo "DS4 build targets:"
	@echo "  make                    Build the Vulkan backend by default"
	@echo "  make cuda-spark          Build CUDA for DGX Spark / GB10"
	@echo "  make cuda-generic        Build CUDA for a generic local CUDA GPU"
	@echo "  make cuda CUDA_ARCH=sm_N Build CUDA with an explicit nvcc -arch value"
	@echo "  make strix-halo          Build ROCm for Strix Halo / gfx1151"
	@echo "  make rocm                Alias for make strix-halo"
	@echo "  make cpu                 Build CPU-only ./ds4, ./ds4-server, ./ds4-bench, ./ds4-eval, and ./ds4-agent"
	@echo "  make test                Build and run tests"
	@echo "  make dspark-verify-depth Run DSpark speculative verification smoke if support GGUF is present"
	@echo "  make mtp-verify-depth    Run legacy MTP speculative verification smoke if MTP GGUF is present"
	@echo "  make clean               Remove build outputs"

cuda-spark:
	$(MAKE) -B ds4 ds4-server ds4-bench ds4-eval ds4-agent CUDA_ARCH=sm_121

cuda-generic:
	$(MAKE) -B ds4 ds4-server ds4-bench ds4-eval ds4-agent CUDA_ARCH=native

cuda:
	@if [ -z "$(strip $(CUDA_ARCH))" ]; then \
		echo "error: specify CUDA_ARCH, for example: make cuda CUDA_ARCH=sm_120"; \
		echo "       or use make cuda-spark / make cuda-generic"; \
		exit 2; \
	fi
	$(MAKE) -B ds4 ds4-server ds4-bench ds4-eval ds4-agent CUDA_ARCH="$(CUDA_ARCH)"

strix-halo:
	$(MAKE) -B ds4 ds4-server ds4-bench ds4-eval ds4-agent \
		CORE_OBJS="ds4.o ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_rocm.o ds4_rocm_compat.o ds4_rocm_unavailable.o ds4_layer_pack.o" \
		CFLAGS="$(CFLAGS) -DDS4_ROCM_BUILD" \
		DS4_LINK="$(HIPCC) $(ROCM_CFLAGS)" \
		DS4_LINK_LIBS="$(ROCM_LDLIBS)"

rocm: strix-halo

# Vulkan backend (Radeon 780M / RDNA3 and any RADV device).
# Shader sources live in vulkan/shaders/*.comp and are compiled to embedded
# SPIR-V headers by vulkan/shaders/gen_spv.sh before the C build runs.
VULKAN_BASE_CFLAGS := $(CFLAGS)
VULKAN_CFLAGS ?= $(VULKAN_BASE_CFLAGS) -DDS4_VULKAN_BUILD -I. -Ivulkan
VULKAN_LDLIBS ?= -lm -pthread -lvulkan
VULKAN_REQUIRE_GOLDEN ?= 1
VULKAN_ALLOW_GPU ?= 0
VULKAN_REQUIRED_SHADER_SRCS := \
	vulkan/shaders/vk_matvec_q8_0_dual.comp \
	vulkan/shaders/vk_matvec_q8_0_dual_tiled.comp \
	vulkan/shaders/vk_matvec_q8_0_f32_rows2.comp \
	vulkan/shaders/vk_matvec_q8_0_tm2.comp \
	vulkan/shaders/vk_mtp_moe_reduce.comp \
	vulkan/shaders/vk_qwen_moe_union_list.comp \
	vulkan/shaders/vk_qwen_moe_pair_q8_0_f32_t4.comp \
	vulkan/shaders/vk_qwen_moe_pair_q8_0_f32_t4_hoist.comp \
	vulkan/shaders/vk_qwen_moe_pair_q8_0_f32_t4_lazy_u8.comp \
	vulkan/shaders/vk_qwen_moe_pair_q8_0_f32_t8_lazy_u8.comp \
	vulkan/shaders/vk_qwen_moe_tile_build_q8.comp \
	vulkan/shaders/vk_qwen_moe_down_q8_0_f32_t4.comp \
	vulkan/shaders/vk_qwen_moe_down_q8_0_f32_t4_hoist.comp \
	vulkan/shaders/vk_qwen_moe_down_q8_0_f32_t4_lazy_u8.comp \
	vulkan/shaders/vk_qwen_moe_down_q8_0_f32_t8_lazy_u8.comp \
	vulkan/shaders/vk_qwen_moe_q8_weighted_sum.comp \
	vulkan/shaders/vk_matvec_iq2_xs_q8_k_pair_rows4.comp \
	vulkan/shaders/vk_matvec_iq3_xxs_q8_k_pair_rows4.comp \
	vulkan/shaders/vk_matvec_q8_0_toktile.comp \
	vulkan/shaders/vk_matvec_q8_0_kslice_toktile.comp \
	vulkan/shaders/vk_matvec_f16x16_toktile.comp \
	vulkan/shaders/vk_moe_down_tile_q8k.comp \
	vulkan/shaders/vk_moe_pair_swiglu_ot3_q8k_m1.comp \
	vulkan/shaders/vk_moe_pair_swiglu_q4k.comp \
	vulkan/shaders/vk_moe_pair_swiglu_q4k_q8k_t4.comp \
	vulkan/shaders/vk_moe_pair_swiglu_q4k_q8k_m1.comp \
	vulkan/shaders/vk_moe_down_tile_q4k_q8k.comp \
	vulkan/shaders/vk_moe_sum6_q4k.comp \
	vulkan/shaders/vk_moe_sum6_q4k_q8k_m1.comp \
	vulkan/shaders/vk_mb_moe_read.comp \
	vulkan/shaders/vk_dspark_markov_argmax.comp \
	vulkan/shaders/vk_moe_pair_swiglu_ot3_tile_q8k_t8.comp \
	vulkan/shaders/vk_q8_0_to_f16.comp \
	vulkan/shaders/vk_matvec_q8_0_coopmat.comp \
	vulkan/shaders/vk_matvec_q8_0_coopmat_tile.comp \
	vulkan/shaders/vk_mb_attn_gemm.comp \
	vulkan/shaders/vk_matvec_q8_0_q8a.comp \
	vulkan/shaders/vk_pack_slot_rows.comp \
	vulkan/shaders/vk_matvec_q5_k.comp \
	vulkan/shaders/vk_matvec_q5_k_tiled.comp \
	vulkan/shaders/vk_matvec_q5_k_tiled_r4.comp \
	vulkan/shaders/vk_matvec_q5_k_q8_k.comp \
	vulkan/shaders/vk_matvec_q5_k_q8_k_dp4_rows4.comp \
	vulkan/shaders/vk_matvec_q5_k_q8_k_dp4_rows4_bcast.comp \
	vulkan/shaders/vk_matvec_q5_k_q8_k_dp4_rows4_packed_act.comp \
	vulkan/shaders/vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w.comp \
	vulkan/shaders/vk_matvec_q5_k_q8_k_tm2.comp \
	vulkan/shaders/vk_matvec_q5_k_q8_k_dp4_rows4_toktile.comp \
	vulkan/shaders/vk_matvec_q4_k_q8_k.comp \
	vulkan/shaders/vk_matvec_q4_k_q8_k_dp4.comp \
	vulkan/shaders/vk_matvec_q4_k_q8_k_dp4_rows4.comp \
	vulkan/shaders/vk_matvec_q4_k_q8_k_dp4_rows4_packed_act.comp \
	vulkan/shaders/vk_matvec_q4_k_q8_k_tiled.comp \
	vulkan/shaders/vk_matvec_q4_k_q8_k_tm2.comp \
	vulkan/shaders/vk_matvec_q6_k_q8_k.comp \
	vulkan/shaders/vk_matvec_q6_k_q8_k_dp4_rows4.comp \
	vulkan/shaders/vk_matvec_q6_k_q8_k_dp4_rows4_packed_act.comp \
	vulkan/shaders/vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w.comp \
	vulkan/shaders/vk_matvec_q6_k_q8_k_dp4_rows4_toktile.comp \
	vulkan/shaders/vk_matvec_q6_k_q8_k_dp4_rows4_q6w_direct.comp \
	vulkan/shaders/vk_matvec_q6_k_q8_k_dp4_rows4_q6w_direct2.comp \
	vulkan/shaders/vk_matvec_q6_k_q8_k_tm2.comp \
	vulkan/shaders/vk_matvec_iq2_xs_q8_k.comp \
	vulkan/shaders/vk_matvec_iq3_xxs_q8_k.comp \
	vulkan/shaders/vk_matvec_iq4_nl_q8_0.comp \
	vulkan/shaders/vk_matvec_iq2_xs_q8_k_selected.comp \
	vulkan/shaders/vk_matvec_iq2_xs_q8_k_selected_rows4.comp \
	vulkan/shaders/vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act.comp \
	vulkan/shaders/vk_matvec_iq2_xs_q8_k_selected_rows1_packed_act.comp \
	vulkan/shaders/vk_matvec_iq2_xs_q8_k_selected_rows2_packed_act.comp \
	vulkan/shaders/vk_matvec_iq2_xs_q8_k_selected_rows8_packed_act.comp \
	vulkan/shaders/vk_matvec_iq2_xs_q8_k_selected_rows16_packed_act.comp \
	vulkan/shaders/vk_matvec_iq3_xxs_q8_k_selected.comp \
	vulkan/shaders/vk_matvec_iq3_xxs_q8_k_selected_rows4.comp \
	vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected.comp \
	vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows4.comp \
	vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2.comp \
	vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_pingpong.comp \
	vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_b.comp \
	vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe3.comp \
	vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows4_packed.comp \
	vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows2_packed.comp \
	vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows1_packed.comp \
	vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows8_packed.comp \
	vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows16_packed.comp \
	vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_ksplit_rows4.comp \
	vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows4_packed_act.comp \
	vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows4_packed_kvalues_lut.comp \
	vulkan/shaders/vk_matvec_iq4_nl_f32_selected_rows4.comp \
	vulkan/shaders/vk_matvec_iq4_nl_f32_selected_native_rows4.comp \
	vulkan/shaders/vk_matvec_q8_0_f32_selected.comp \
	vulkan/shaders/vk_matvec_iq4_nl_f32_selected_kslice_wave32.comp \
	vulkan/shaders/vk_matvec_iq4_nl_f32_selected_native_rows4_q8.comp \
	vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_native_bitexact.comp \
	vulkan/shaders/vk_matvec_iq4_nl_f32_wave32_k1.comp \
	vulkan/shaders/vk_matvec_iq4_nl_f32_wave32_k2.comp \
	vulkan/shaders/vk_matvec_iq4_nl_f32_wave32_k4.comp \
	vulkan/shaders/vk_matvec_iq4_nl_f32_wave32_k4_r2.comp \
	vulkan/shaders/vk_matvec_iq4_nl_f32_wave32_common.glsl \
	vulkan/shaders/vk_qwen_q4_k_q8_k_argmax.comp \
	vulkan/shaders/vk_qwen_moe_fused_gate_up_iq2_xs.comp \
	vulkan/shaders/vk_qwen_moe_fused_gate_up_iq3_xxs.comp \
	vulkan/shaders/vk_qwen_moe_down_reduce_iq4_nl.comp \
	vulkan/shaders/vk_qwen_moe_gather_rowlist.comp \
	vulkan/shaders/vk_qwen_moe_grouped_iq2_xs.comp \
	vulkan/shaders/vk_qwen_moe_grouped_iq2_xs_rows16.comp \
	vulkan/shaders/vk_qwen_moe_grouped_iq4_nl.comp \
	vulkan/shaders/vk_qwen_moe_grouped_iq4_nl_r16.comp \
	vulkan/shaders/vk_qwen_moe_grouped_iq4_nl_staged.comp \
	vulkan/shaders/vk_qwen_moe_grouped_iq4_nl_rows16.comp \
	vulkan/shaders/vk_qwen_moe_pair_iq2_xs_rowlist.comp \
	vulkan/shaders/vk_qwen_moe_pair_iq3_xxs_rowlist.comp \
	vulkan/shaders/vk_qwen_moe_down_iq4_nl_rowlist.comp \
	vulkan/shaders/vk_shared_gate_up_q5_k_swiglu.comp \
	vulkan/shaders/vk_shared_gate_up_q5_k_swiglu_split_weights.comp \
	vulkan/shaders/vk_shared_gate_up_q5_k_swiglu_batch.comp \
	vulkan/shaders/vk_shared_gate_up_q6_k_swiglu.comp \
	vulkan/shaders/vk_shared_gate_up_q6_k_swiglu_q6w.comp \
	vulkan/shaders/vk_shared_gate_up_q6_k_swiglu_q6w_lds.comp \
	vulkan/shaders/vk_matvec_q4_k.comp \
	vulkan/shaders/vk_matvec_q6_k.comp \
	vulkan/shaders/vk_matvec_q6_k_rows4.comp \
	vulkan/shaders/vk_matvec_q6_k_f32_tm2.comp \
	vulkan/shaders/vk_matvec_q6_k_tiled.comp \
	vulkan/shaders/vk_matvec_q6_k_tiled_r4.comp \
	vulkan/shaders/vk_matvec_f32.comp \
	vulkan/shaders/vk_matvec_f32_hc_inject.comp \
	vulkan/shaders/vk_matvec_f32_rows4.comp \
	vulkan/shaders/vk_matvec_f32_toktile.comp \
	vulkan/shaders/vk_rms_norm_wide.comp \
	vulkan/shaders/vk_matvec_f16_wide.comp \
	vulkan/shaders/vk_mb_d3_int8.comp \
	vulkan/shaders/vk_mb_d3_down.comp \
	vulkan/shaders/vk_matvec_q8_0_coopmat_tile64.comp \
	vulkan/shaders/vk_matvec_q8_0_coopmat_tile64_groups.comp \
	vulkan/shaders/vk_matvec_q8_0_coopmat_tile64_k64.comp \
	vulkan/shaders/vk_matvec_f16_tiled_rr.comp \
	vulkan/shaders/vk_matvec_f16_smalln.comp \
	vulkan/shaders/vk_matvec_q8_0_groups_rr.comp \
	vulkan/shaders/vk_matvec_q8_0_kslice_rr.comp \
	vulkan/shaders/vk_flash_attn_split_mh.comp \
	vulkan/shaders/vk_flash_attn_split.comp \
	vulkan/shaders/vk_flash_attn_reduce.comp \
	vulkan/shaders/vk_indexer_score_rows.comp \
	vulkan/shaders/vk_gather_rows_f32.comp \
	vulkan/shaders/vk_matvec_bf16.comp \
	vulkan/shaders/vk_matvec_bf16_tiled.comp \
	vulkan/shaders/vk_qwen_iq4_nl_dequant_bf16.comp \
	vulkan/shaders/vk_matvec_iq4_nl.comp \
	vulkan/shaders/vk_matvec_iq2_xs.comp \
	vulkan/shaders/iq2xs_tables.inc \
	vulkan/shaders/vk_matvec_iq3_xxs.comp \
	vulkan/shaders/iq3xxs_tables.inc \
	vulkan/shaders/vk_qwen_hc_silu_scale.comp \
	vulkan/shaders/vk_qwen_hc_reduce.comp \
	vulkan/shaders/vk_qwen_hc_reduce_rows.comp \
	vulkan/shaders/vk_qwen_hc_combine.comp \
	vulkan/shaders/vk_qwen_hc_combine_rows.comp \
	vulkan/shaders/vk_qwen_split_q_gate.comp \
	vulkan/shaders/vk_qwen_sigmoid_mul.comp \
	vulkan/shaders/vk_qwen_sigmoid_scale.comp \
	vulkan/shaders/vk_qwen_sigmoid_scale_rows.comp \
	vulkan/shaders/vk_qwen_ple_gate_mix.comp \
	vulkan/shaders/vk_qwen_ple_gate_mix_rows.comp \
	vulkan/shaders/vk_qwen_f16_round.comp \
	vulkan/shaders/vk_qwen_f32_to_f16.comp \
	vulkan/shaders/vk_get_row_q5_k.comp \
	vulkan/shaders/vk_get_rows_q5_k.comp \
	vulkan/shaders/vk_qwen_q8_reconstruct.comp \
	vulkan/shaders/vk_qwen_q8_k_quantize.comp \
	vulkan/shaders/vk_qwen_q8_0_quantize.comp \
	vulkan/shaders/vk_qwen_int8_wmma_fused_q8_compat.comp \
	vulkan/shaders/vk_qwen_int8_wmma_fused_q6_k_q8_k.comp \
	vulkan/shaders/vk_qwen_int8_wmma_fused_q5_k_q8_k.comp \
	vulkan/shaders/vk_qwen_int8_wmma_fused_q5_k_q8_k_v2.comp \
	vulkan/shaders/vk_qwen_ple_gather_iq4_nl.comp \
	vulkan/shaders/vk_qwen_router_select.comp \
	vulkan/shaders/vk_qwen_router_select_parallel.comp \
	vulkan/shaders/vk_qwen_attention_indexed.comp \
	vulkan/shaders/vk_qwen_attention_indexed_f16.comp \
	vulkan/shaders/vk_qwen_attention_indexed_mixed.comp \
	vulkan/shaders/vk_qwen_attention_indexed_gqa2.comp \
	vulkan/shaders/vk_qwen_attention_indexed_pipe2.comp \
	vulkan/shaders/vk_qwen_attention_indexed_online.comp \
	vulkan/shaders/vk_qwen_attention_indexed_online_compact.comp \
	vulkan/shaders/vk_qwen_attention_wmma_dense.comp \
	vulkan/shaders/vk_qwen_attention_indexed_online_batch_h4.comp \
	vulkan/shaders/vk_qwen_attention_indexed_tiled_compact.comp \
	vulkan/shaders/vk_qwen_attention_indexed_tiled_compact_splitk.comp \
	vulkan/shaders/vk_qwen_attention_indexed_tiled_compact_splitk_reduce.comp \
	vulkan/shaders/vk_qwen_attention_indexed_tiled_raw_splitk.comp \
	vulkan/shaders/vk_qwen_attention_selected_kv_gather.comp \
	vulkan/shaders/vk_qwen_attention_indexed_online_gqa2.comp \
	vulkan/shaders/vk_qwen_attention_indexed_hybrid.comp \
	vulkan/shaders/vk_qwen_qsa_select.comp \
	vulkan/shaders/vk_qwen_qsa_select_f16.comp \
	vulkan/shaders/vk_gdn_recurrence_decode.comp \
	vulkan/shaders/vk_gdn_recurrence_prefill.comp \
	vulkan/shaders/vk_gdn_recurrence_prefill_col4.comp \
	vulkan/shaders/vk_gdn_recurrence_snap.comp \
	vulkan/shaders/vk_gdn_conv_decode.comp \
	vulkan/shaders/vk_gdn_conv_decode_wide.comp \
	vulkan/shaders/vk_gdn_coefficients.comp
VULKAN_REQUIRED_SHADER_HEADERS := \
	vulkan/shaders/spv/vk_matvec_q8_0_dual.spv.h \
	vulkan/shaders/spv/vk_matvec_q8_0_dual_tiled.spv.h \
	vulkan/shaders/spv/vk_matvec_q8_0_f32_rows2.spv.h \
	vulkan/shaders/spv/vk_matvec_q8_0_tm2.spv.h \
	vulkan/shaders/spv/vk_mtp_moe_reduce.spv.h \
	vulkan/shaders/spv/vk_qwen_moe_union_list.spv.h \
	vulkan/shaders/spv/vk_qwen_moe_pair_q8_0_f32_t4.spv.h \
	vulkan/shaders/spv/vk_qwen_moe_pair_q8_0_f32_t4_hoist.spv.h \
	vulkan/shaders/spv/vk_qwen_moe_pair_q8_0_f32_t4_lazy_u8.spv.h \
	vulkan/shaders/spv/vk_qwen_moe_pair_q8_0_f32_t8_lazy_u8.spv.h \
	vulkan/shaders/spv/vk_qwen_moe_tile_build_q8.spv.h \
	vulkan/shaders/spv/vk_qwen_moe_down_q8_0_f32_t4.spv.h \
	vulkan/shaders/spv/vk_qwen_moe_down_q8_0_f32_t4_hoist.spv.h \
	vulkan/shaders/spv/vk_qwen_moe_down_q8_0_f32_t4_lazy_u8.spv.h \
	vulkan/shaders/spv/vk_qwen_moe_down_q8_0_f32_t8_lazy_u8.spv.h \
	vulkan/shaders/spv/vk_qwen_moe_q8_weighted_sum.spv.h \
	vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_pair_rows4.spv.h \
	vulkan/shaders/spv/vk_matvec_iq3_xxs_q8_k_pair_rows4.spv.h \
	vulkan/shaders/spv/vk_matvec_q8_0_toktile.spv.h \
	vulkan/shaders/spv/vk_matvec_q8_0_kslice_toktile.spv.h \
	vulkan/shaders/spv/vk_matvec_f16x16_toktile.spv.h \
	vulkan/shaders/spv/vk_moe_down_tile_q8k.spv.h \
	vulkan/shaders/spv/vk_moe_pair_swiglu_ot3_q8k_m1.spv.h \
	vulkan/shaders/spv/vk_moe_pair_swiglu_q4k.spv.h \
	vulkan/shaders/spv/vk_moe_pair_swiglu_q4k_q8k_t4.spv.h \
	vulkan/shaders/spv/vk_moe_pair_swiglu_q4k_q8k_m1.spv.h \
	vulkan/shaders/spv/vk_moe_down_tile_q4k_q8k.spv.h \
	vulkan/shaders/spv/vk_moe_sum6_q4k.spv.h \
	vulkan/shaders/spv/vk_moe_sum6_q4k_q8k_m1.spv.h \
	vulkan/shaders/spv/vk_mb_moe_read.spv.h \
	vulkan/shaders/spv/vk_moe_pair_swiglu_ot3_tile_q8k_t8.spv.h \
	vulkan/shaders/spv/vk_q8_0_to_f16.spv.h \
	vulkan/shaders/spv/vk_matvec_q8_0_coopmat.spv.h \
	vulkan/shaders/spv/vk_matvec_q8_0_coopmat_tile.spv.h \
	vulkan/shaders/spv/vk_mb_attn_gemm.spv.h \
	vulkan/shaders/spv/vk_matvec_q8_0_q8a.spv.h \
	vulkan/shaders/spv/vk_pack_slot_rows.spv.h \
	vulkan/shaders/spv/vk_matvec_q5_k.spv.h \
	vulkan/shaders/spv/vk_matvec_q5_k_kslice.spv.h \
	vulkan/shaders/spv/vk_matvec_q5_k_q8_k_kslice.spv.h \
	vulkan/shaders/spv/vk_matvec_q5_k_q8_k_kslice_rows4_packed_act_q5w.spv.h \
	vulkan/shaders/spv/vk_matvec_q6_k_q8_k_kslice.spv.h \
	vulkan/shaders/spv/vk_matvec_q6_k_q8_k_kslice_rows4_q6w_direct2.spv.h \
	vulkan/shaders/spv/vk_matvec_q6_k_q8_k_kslice_dp4_rows4_toktile.spv.h \
	vulkan/shaders/spv/vk_checksum_f32.spv.h \
	vulkan/shaders/spv/vk_dspark_markov_argmax.spv.h \
	vulkan/shaders/spv/vk_matvec_q5_k_tiled.spv.h \
	vulkan/shaders/spv/vk_matvec_q5_k_tiled_r4.spv.h \
	vulkan/shaders/spv/vk_matvec_q5_k_q8_k.spv.h \
	vulkan/shaders/spv/vk_matvec_q5_k_q8_k_dp4_rows4.spv.h \
	vulkan/shaders/spv/vk_matvec_q5_k_q8_k_dp4_rows4_bcast.spv.h \
	vulkan/shaders/spv/vk_matvec_q5_k_q8_k_dp4_rows4_packed_act.spv.h \
	vulkan/shaders/spv/vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w.spv.h \
	vulkan/shaders/spv/vk_matvec_q5_k_q8_k_tm2.spv.h \
	vulkan/shaders/spv/vk_matvec_q5_k_q8_k_dp4_rows4_toktile.spv.h \
	vulkan/shaders/spv/vk_matvec_q4_k_q8_k.spv.h \
	vulkan/shaders/spv/vk_matvec_q4_k_q8_k_dp4.spv.h \
	vulkan/shaders/spv/vk_matvec_q4_k_q8_k_dp4_rows4.spv.h \
	vulkan/shaders/spv/vk_matvec_q4_k_q8_k_dp4_rows4_packed_act.spv.h \
	vulkan/shaders/spv/vk_matvec_q4_k_q8_k_tiled.spv.h \
	vulkan/shaders/spv/vk_matvec_q4_k_q8_k_tm2.spv.h \
	vulkan/shaders/spv/vk_matvec_q6_k_q8_k.spv.h \
	vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4.spv.h \
	vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4_packed_act.spv.h \
	vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w.spv.h \
	vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4_toktile.spv.h \
	vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4_q6w_direct.spv.h \
	vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4_q6w_direct2.spv.h \
	vulkan/shaders/spv/vk_matvec_q6_k_q8_k_tm2.spv.h \
	vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k.spv.h \
	vulkan/shaders/spv/vk_matvec_iq3_xxs_q8_k.spv.h \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0.spv.h \
	vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected.spv.h \
	vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows4.spv.h \
	vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act.spv.h \
	vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows1_packed_act.spv.h \
	vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows2_packed_act.spv.h \
	vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows8_packed_act.spv.h \
	vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows16_packed_act.spv.h \
	vulkan/shaders/spv/vk_matvec_iq3_xxs_q8_k_selected.spv.h \
	vulkan/shaders/spv/vk_matvec_iq3_xxs_q8_k_selected_rows4.spv.h \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected.spv.h \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4.spv.h \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2.spv.h \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_pingpong.spv.h \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_b.spv.h \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe3.spv.h \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_packed.spv.h \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows2_packed.spv.h \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows1_packed.spv.h \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows8_packed.spv.h \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows16_packed.spv.h \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_ksplit_rows4.spv.h \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_packed_act.spv.h \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_packed_kvalues_lut.spv.h \
	vulkan/shaders/spv/vk_matvec_iq4_nl_f32_selected_rows4.spv.h \
	vulkan/shaders/spv/vk_matvec_iq4_nl_f32_selected_native_rows4.spv.h \
	vulkan/shaders/spv/vk_matvec_q8_0_f32_selected.spv.h \
	vulkan/shaders/spv/vk_matvec_iq4_nl_f32_selected_kslice_wave32.spv.h \
	vulkan/shaders/spv/vk_matvec_iq4_nl_f32_selected_native_rows4_q8.spv.h \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_native_bitexact.spv.h \
	vulkan/shaders/spv/vk_matvec_iq4_nl_f32_wave32_k1.spv.h \
	vulkan/shaders/spv/vk_matvec_iq4_nl_f32_wave32_k2.spv.h \
	vulkan/shaders/spv/vk_matvec_iq4_nl_f32_wave32_k4.spv.h \
	vulkan/shaders/spv/vk_matvec_iq4_nl_f32_wave32_k4_r2.spv.h \
	vulkan/shaders/spv/vk_qwen_q4_k_q8_k_argmax.spv.h \
	vulkan/shaders/spv/vk_qwen_moe_fused_gate_up_iq2_xs.spv.h \
	vulkan/shaders/spv/vk_qwen_moe_fused_gate_up_iq3_xxs.spv.h \
	vulkan/shaders/spv/vk_qwen_moe_down_reduce_iq4_nl.spv.h \
	vulkan/shaders/spv/vk_qwen_moe_grouped_iq2_xs.spv.h \
	vulkan/shaders/spv/vk_qwen_moe_grouped_iq2_xs_rows16.spv.h \
	vulkan/shaders/spv/vk_qwen_moe_grouped_iq4_nl.spv.h \
	vulkan/shaders/spv/vk_qwen_moe_grouped_iq4_nl_r16.spv.h \
	vulkan/shaders/spv/vk_qwen_moe_grouped_iq4_nl_staged.spv.h \
	vulkan/shaders/spv/vk_qwen_moe_grouped_iq4_nl_rows16.spv.h \
	vulkan/shaders/spv/vk_qwen_moe_gather_rowlist.spv.h \
	vulkan/shaders/spv/vk_qwen_moe_pair_iq2_xs_rowlist.spv.h \
	vulkan/shaders/spv/vk_qwen_moe_pair_iq3_xxs_rowlist.spv.h \
	vulkan/shaders/spv/vk_qwen_moe_down_iq4_nl_rowlist.spv.h \
	vulkan/shaders/spv/vk_shared_gate_up_q5_k_swiglu.spv.h \
	vulkan/shaders/spv/vk_shared_gate_up_q5_k_swiglu_split_weights.spv.h \
	vulkan/shaders/spv/vk_shared_gate_up_q5_k_swiglu_batch.spv.h \
	vulkan/shaders/spv/vk_shared_gate_up_q6_k_swiglu.spv.h \
	vulkan/shaders/spv/vk_shared_gate_up_q6_k_swiglu_q6w.spv.h \
	vulkan/shaders/spv/vk_shared_gate_up_q6_k_swiglu_q6w_lds.spv.h \
	vulkan/shaders/spv/vk_matvec_q4_k.spv.h \
	vulkan/shaders/spv/vk_matvec_q6_k.spv.h \
	vulkan/shaders/spv/vk_matvec_q6_k_rows4.spv.h \
	vulkan/shaders/spv/vk_matvec_q6_k_f32_tm2.spv.h \
	vulkan/shaders/spv/vk_matvec_q6_k_tiled.spv.h \
	vulkan/shaders/spv/vk_matvec_q6_k_tiled_r4.spv.h \
	vulkan/shaders/spv/vk_matvec_f32.spv.h \
	vulkan/shaders/spv/vk_matvec_f32_hc_inject.spv.h \
	vulkan/shaders/spv/vk_matvec_f32_rows4.spv.h \
	vulkan/shaders/spv/vk_matvec_f32_toktile.spv.h \
	vulkan/shaders/spv/vk_rms_norm_wide.spv.h \
	vulkan/shaders/spv/vk_matvec_f16_wide.spv.h \
	vulkan/shaders/spv/vk_mb_d3_int8.spv.h vulkan/shaders/spv/vk_mb_d3_down.spv.h \
	vulkan/shaders/spv/vk_mb_d3_down.spv.h \
	vulkan/shaders/spv/vk_matvec_q8_0_coopmat_tile64.spv.h \
	vulkan/shaders/spv/vk_matvec_q8_0_coopmat_tile64_groups.spv.h \
	vulkan/shaders/spv/vk_matvec_q8_0_coopmat_tile64_k64.spv.h \
	vulkan/shaders/spv/vk_matvec_f16_tiled_rr.spv.h \
	vulkan/shaders/spv/vk_matvec_f16_smalln.spv.h \
	vulkan/shaders/spv/vk_matvec_q8_0_groups_rr.spv.h \
	vulkan/shaders/spv/vk_matvec_q8_0_kslice_rr.spv.h \
	vulkan/shaders/spv/vk_flash_attn_split_mh.spv.h \
	vulkan/shaders/spv/vk_flash_attn_split.spv.h \
	vulkan/shaders/spv/vk_flash_attn_reduce.spv.h \
	vulkan/shaders/spv/vk_indexer_score_rows.spv.h \
	vulkan/shaders/spv/vk_gather_rows_f32.spv.h \
	vulkan/shaders/spv/vk_matvec_bf16.spv.h \
	vulkan/shaders/spv/vk_matvec_bf16_tiled.spv.h \
	vulkan/shaders/spv/vk_qwen_iq4_nl_dequant_bf16.spv.h \
	vulkan/shaders/spv/vk_matvec_iq4_nl.spv.h \
	vulkan/shaders/spv/vk_matvec_iq2_xs.spv.h \
	vulkan/shaders/spv/vk_matvec_iq3_xxs.spv.h \
	vulkan/shaders/spv/vk_qwen_hc_silu_scale.spv.h \
	vulkan/shaders/spv/vk_qwen_hc_reduce.spv.h \
	vulkan/shaders/spv/vk_qwen_hc_reduce_rows.spv.h \
	vulkan/shaders/spv/vk_qwen_hc_combine.spv.h \
	vulkan/shaders/spv/vk_qwen_hc_combine_rows.spv.h \
	vulkan/shaders/spv/vk_qwen_split_q_gate.spv.h \
	vulkan/shaders/spv/vk_qwen_sigmoid_mul.spv.h \
	vulkan/shaders/spv/vk_qwen_sigmoid_scale.spv.h \
	vulkan/shaders/spv/vk_qwen_sigmoid_scale_rows.spv.h \
	vulkan/shaders/spv/vk_qwen_ple_gate_mix.spv.h \
	vulkan/shaders/spv/vk_qwen_ple_gate_mix_rows.spv.h \
	vulkan/shaders/spv/vk_qwen_f16_round.spv.h \
	vulkan/shaders/spv/vk_qwen_f32_to_f16.spv.h \
	vulkan/shaders/spv/vk_get_row_q5_k.spv.h \
	vulkan/shaders/spv/vk_get_rows_q5_k.spv.h \
	vulkan/shaders/spv/vk_qwen_q8_reconstruct.spv.h \
	vulkan/shaders/spv/vk_qwen_q8_k_quantize.spv.h \
	vulkan/shaders/spv/vk_q8_k_quantize_exact.spv.h \
	vulkan/shaders/spv/vk_qwen_q8_0_quantize.spv.h \
	vulkan/shaders/spv/vk_qwen_int8_wmma_fused_q8_compat.spv.h \
	vulkan/shaders/spv/vk_qwen_int8_wmma_fused_q6_k_q8_k.spv.h \
	vulkan/shaders/spv/vk_qwen_int8_wmma_fused_q5_k_q8_k.spv.h \
	vulkan/shaders/spv/vk_qwen_int8_wmma_fused_q5_k_q8_k_v2.spv.h \
	vulkan/shaders/spv/vk_qwen_ple_gather_iq4_nl.spv.h \
	vulkan/shaders/spv/vk_qwen_router_select.spv.h \
	vulkan/shaders/spv/vk_qwen_router_select_parallel.spv.h \
	vulkan/shaders/spv/vk_qwen_attention_indexed.spv.h \
	vulkan/shaders/spv/vk_qwen_attention_indexed_f16.spv.h \
	vulkan/shaders/spv/vk_qwen_attention_indexed_mixed.spv.h \
	vulkan/shaders/spv/vk_qwen_attention_indexed_gqa2.spv.h \
	vulkan/shaders/spv/vk_qwen_attention_indexed_pipe2.spv.h \
	vulkan/shaders/spv/vk_qwen_attention_indexed_online.spv.h \
	vulkan/shaders/spv/vk_qwen_attention_indexed_online_compact.spv.h \
	vulkan/shaders/spv/vk_qwen_attention_wmma_dense.spv.h \
	vulkan/shaders/spv/vk_qwen_attention_indexed_online_batch_h4.spv.h \
	vulkan/shaders/spv/vk_qwen_attention_indexed_tiled_compact.spv.h \
	vulkan/shaders/spv/vk_qwen_attention_indexed_tiled_compact_splitk.spv.h \
	vulkan/shaders/spv/vk_qwen_attention_indexed_tiled_compact_splitk_reduce.spv.h \
	vulkan/shaders/spv/vk_qwen_attention_indexed_tiled_raw_splitk.spv.h \
	vulkan/shaders/spv/vk_qwen_attention_selected_kv_gather.spv.h \
	vulkan/shaders/spv/vk_qwen_attention_indexed_online_gqa2.spv.h \
	vulkan/shaders/spv/vk_qwen_attention_indexed_hybrid.spv.h \
	vulkan/shaders/spv/vk_qwen_qsa_select.spv.h \
	vulkan/shaders/spv/vk_qwen_qsa_select_f16.spv.h \
	vulkan/shaders/spv/vk_gdn_recurrence_decode.spv.h \
	vulkan/shaders/spv/vk_gdn_recurrence_prefill.spv.h \
	vulkan/shaders/spv/vk_gdn_recurrence_prefill_col4.spv.h \
	vulkan/shaders/spv/vk_gdn_recurrence_snap.spv.h \
	vulkan/shaders/spv/vk_gdn_conv_decode.spv.h \
	vulkan/shaders/spv/vk_gdn_conv_decode_wide.spv.h \
	vulkan/shaders/spv/vk_gdn_coefficients.spv.h

# Isolated RDNA3 WMMA campaign shaders.  They are intentionally outside the
# production shader set: the target below builds and runs only the standalone
# FMA/cooperative-matrix probe until final ACO and full-model A/B gates pass.
QWEN_WMMA_SHADER_SRCS := \
	vulkan/shaders/vk_qwen_iq2_subgroup_wmma_m1.comp \
	vulkan/shaders/vk_qwen_wmma_fma.comp \
	vulkan/shaders/vk_qwen_wmma_coopmat.comp \
	vulkan/shaders/vk_qwen_q8_0_dequant_f16.comp \
	vulkan/shaders/vk_qwen_int8_wmma_fused_q8_compat.comp \
	vulkan/shaders/vk_qwen_int8_wmma_fused_q6_k_q8_k.comp \
	vulkan/shaders/vk_qwen_int8_wmma_fused_q5_k_q8_k.comp
QWEN_WMMA_SHADER_HEADERS := \
	vulkan/shaders/spv/vk_qwen_iq2_subgroup_wmma_m1.spv.h \
	vulkan/shaders/spv/vk_qwen_wmma_fma.spv.h \
	vulkan/shaders/spv/vk_qwen_wmma_coopmat.spv.h \
	vulkan/shaders/spv/vk_qwen_q8_0_dequant_f16.spv.h \
	vulkan/shaders/spv/vk_qwen_int8_wmma_fused_q8_compat.spv.h \
	vulkan/shaders/spv/vk_qwen_int8_wmma_fused_q6_k_q8_k.spv.h \
	vulkan/shaders/spv/vk_qwen_int8_wmma_fused_q5_k_q8_k.spv.h
QWEN_WMMA_SHADER_ARTIFACTS := \
	vulkan/shaders/spv/vk_qwen_iq2_subgroup_wmma_m1.spv \
	vulkan/shaders/spv/vk_qwen_wmma_fma.spv \
	vulkan/shaders/spv/vk_qwen_wmma_coopmat.spv \
	vulkan/shaders/spv/vk_qwen_q8_0_dequant_f16.spv \
	vulkan/shaders/spv/vk_qwen_int8_wmma_fused_q8_compat.spv \
	vulkan/shaders/spv/vk_qwen_int8_wmma_fused_q6_k_q8_k.spv \
	vulkan/shaders/spv/vk_qwen_int8_wmma_fused_q5_k_q8_k.spv \
	vulkan/shaders/spv/vk_qwen_int8_wmma_fused_q5_k_q8_k_v2.spv \
  $(QWEN_WMMA_SHADER_HEADERS)

VULKAN_OBJ_DIR := build/vulkan/obj
VULKAN_FLAGS_STAMP := $(VULKAN_OBJ_DIR)/.cflags
VULKAN_CFLAGS += -MMD -MP
VULKAN_REQUIRED_SHADER_ARTIFACTS := $(VULKAN_REQUIRED_SHADER_HEADERS) \
	vulkan/shaders/spv/vk_qwen_moe_pair_q8_0_f32_t4.spv \
	vulkan/shaders/spv/vk_qwen_moe_pair_q8_0_f32_t4_hoist.spv \
	vulkan/shaders/spv/vk_qwen_moe_tile_build_q8.spv \
	vulkan/shaders/spv/vk_qwen_moe_down_q8_0_f32_t4.spv \
	vulkan/shaders/spv/vk_qwen_moe_down_q8_0_f32_t4_hoist.spv \
	vulkan/shaders/spv/vk_moe_pair_swiglu_q4k.spv \
	vulkan/shaders/spv/vk_moe_pair_swiglu_q4k_q8k_t4.spv \
	vulkan/shaders/spv/vk_moe_pair_swiglu_q4k_q8k_m1.spv \
	vulkan/shaders/spv/vk_moe_down_tile_q4k_q8k.spv \
	vulkan/shaders/spv/vk_moe_sum6_q4k.spv \
	vulkan/shaders/spv/vk_moe_sum6_q4k_q8k_m1.spv \
	vulkan/shaders/spv/vk_matvec_q8_0_dual.spv \
	vulkan/shaders/spv/vk_matvec_q8_0_dual_tiled.spv \
	vulkan/shaders/spv/vk_matvec_q8_0_f32_rows2.spv \
	vulkan/shaders/spv/vk_matvec_q8_0_tm2.spv \
	vulkan/shaders/spv/vk_mtp_moe_reduce.spv \
	vulkan/shaders/spv/vk_pack_slot_rows.spv \
	vulkan/shaders/spv/vk_matvec_q5_k.spv \
	vulkan/shaders/spv/vk_matvec_q5_k_kslice.spv \
	vulkan/shaders/spv/vk_matvec_q5_k_q8_k_kslice.spv \
	vulkan/shaders/spv/vk_matvec_q5_k_q8_k_kslice_rows4_packed_act_q5w.spv \
	vulkan/shaders/spv/vk_matvec_q6_k_q8_k_kslice.spv \
	vulkan/shaders/spv/vk_matvec_q6_k_q8_k_kslice_rows4_q6w_direct2.spv \
	vulkan/shaders/spv/vk_matvec_q6_k_q8_k_kslice_dp4_rows4_toktile.spv \
	vulkan/shaders/spv/vk_checksum_f32.spv \
	vulkan/shaders/spv/vk_matvec_q5_k_tiled.spv \
	vulkan/shaders/spv/vk_matvec_q5_k_tiled_r4.spv \
	vulkan/shaders/spv/vk_matvec_q5_k_q8_k.spv \
	vulkan/shaders/spv/vk_matvec_q5_k_q8_k_dp4_rows4.spv \
	vulkan/shaders/spv/vk_matvec_q5_k_q8_k_dp4_rows4_bcast.spv \
	vulkan/shaders/spv/vk_matvec_q5_k_q8_k_dp4_rows4_packed_act.spv \
	vulkan/shaders/spv/vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w.spv \
	vulkan/shaders/spv/vk_matvec_q5_k_q8_k_tm2.spv \
	vulkan/shaders/spv/vk_matvec_q5_k_q8_k_dp4_rows4_toktile.spv \
	vulkan/shaders/spv/vk_matvec_q4_k_q8_k.spv \
	vulkan/shaders/spv/vk_matvec_q4_k_q8_k_dp4.spv \
	vulkan/shaders/spv/vk_matvec_q4_k_q8_k_dp4_rows4.spv \
	vulkan/shaders/spv/vk_matvec_q4_k_q8_k_dp4_rows4_packed_act.spv \
	vulkan/shaders/spv/vk_matvec_q4_k_q8_k_tiled.spv \
	vulkan/shaders/spv/vk_matvec_q4_k_q8_k_tm2.spv \
	vulkan/shaders/spv/vk_matvec_q6_k_q8_k.spv \
	vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4.spv \
	vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4_packed_act.spv \
	vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w.spv \
	vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4_toktile.spv \
	vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4_q6w_direct.spv \
	vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4_q6w_direct2.spv \
	vulkan/shaders/spv/vk_matvec_q6_k_q8_k_tm2.spv \
	vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k.spv \
	vulkan/shaders/spv/vk_matvec_iq3_xxs_q8_k.spv \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0.spv \
	vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected.spv \
	vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows4.spv \
	vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act.spv \
	vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows1_packed_act.spv \
	vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows2_packed_act.spv \
	vulkan/shaders/spv/vk_matvec_iq3_xxs_q8_k_selected.spv \
	vulkan/shaders/spv/vk_matvec_iq3_xxs_q8_k_selected_rows4.spv \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected.spv \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4.spv \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2.spv \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_pingpong.spv \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_b.spv \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe3.spv \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_packed.spv \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows2_packed.spv \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows1_packed.spv \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_ksplit_rows4.spv \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_packed_act.spv \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_packed_kvalues_lut.spv \
	vulkan/shaders/spv/vk_matvec_iq4_nl_f32_selected_rows4.spv \
	vulkan/shaders/spv/vk_matvec_iq4_nl_f32_selected_native_rows4.spv \
	vulkan/shaders/spv/vk_matvec_q8_0_f32_selected.spv \
	vulkan/shaders/spv/vk_matvec_iq4_nl_f32_selected_kslice_wave32.spv \
	vulkan/shaders/spv/vk_matvec_iq4_nl_f32_selected_native_rows4_q8.spv \
	vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_native_bitexact.spv \
	vulkan/shaders/spv/vk_matvec_iq4_nl_f32_wave32_k1.spv \
	vulkan/shaders/spv/vk_matvec_iq4_nl_f32_wave32_k2.spv \
	vulkan/shaders/spv/vk_matvec_iq4_nl_f32_wave32_k4.spv \
	vulkan/shaders/spv/vk_matvec_iq4_nl_f32_wave32_k4_r2.spv \
	vulkan/shaders/spv/vk_qwen_q4_k_q8_k_argmax.spv \
	vulkan/shaders/spv/vk_qwen_moe_fused_gate_up_iq2_xs.spv \
	vulkan/shaders/spv/vk_qwen_moe_fused_gate_up_iq3_xxs.spv \
	vulkan/shaders/spv/vk_qwen_moe_grouped_iq2_xs.spv \
	vulkan/shaders/spv/vk_qwen_moe_grouped_iq2_xs_rows16.spv \
	vulkan/shaders/spv/vk_qwen_moe_grouped_iq4_nl.spv \
	vulkan/shaders/spv/vk_qwen_moe_grouped_iq4_nl_r16.spv \
	vulkan/shaders/spv/vk_qwen_moe_grouped_iq4_nl_staged.spv \
	vulkan/shaders/spv/vk_qwen_moe_grouped_iq4_nl_rows16.spv \
	vulkan/shaders/spv/vk_qwen_moe_down_reduce_iq4_nl.spv \
	vulkan/shaders/spv/vk_qwen_moe_down_iq4_nl_rowlist.spv \
	vulkan/shaders/spv/vk_qwen_moe_gather_rowlist.spv \
	vulkan/shaders/spv/vk_qwen_moe_pair_iq2_xs_rowlist.spv \
	vulkan/shaders/spv/vk_qwen_moe_pair_iq3_xxs_rowlist.spv \
	vulkan/shaders/spv/vk_shared_gate_up_q5_k_swiglu.spv \
	vulkan/shaders/spv/vk_shared_gate_up_q5_k_swiglu_split_weights.spv \
	vulkan/shaders/spv/vk_shared_gate_up_q6_k_swiglu.spv \
	vulkan/shaders/spv/vk_shared_gate_up_q6_k_swiglu_q6w.spv \
	vulkan/shaders/spv/vk_shared_gate_up_q6_k_swiglu_q6w_lds.spv \
	vulkan/shaders/spv/vk_matvec_q4_k.spv \
	vulkan/shaders/spv/vk_matvec_q6_k.spv \
	vulkan/shaders/spv/vk_matvec_q6_k_rows4.spv \
	vulkan/shaders/spv/vk_matvec_q6_k_f32_tm2.spv \
	vulkan/shaders/spv/vk_matvec_q6_k_tiled.spv \
	vulkan/shaders/spv/vk_matvec_q6_k_tiled_r4.spv \
	vulkan/shaders/spv/vk_matvec_bf16.spv \
	vulkan/shaders/spv/vk_matvec_bf16_tiled.spv \
	vulkan/shaders/spv/vk_mb_d3_int8.spv \
	vulkan/shaders/spv/vk_mb_d3_down.spv \
	vulkan/shaders/spv/vk_matvec_q8_0_coopmat_tile64.spv \
	vulkan/shaders/spv/vk_matvec_q8_0_coopmat_tile64_groups.spv \
	vulkan/shaders/spv/vk_matvec_q8_0_coopmat_tile64_k64.spv \
	vulkan/shaders/spv/vk_matvec_f16_tiled_rr.spv \
	vulkan/shaders/spv/vk_qwen_iq4_nl_dequant_bf16.spv \
	vulkan/shaders/spv/vk_matvec_iq4_nl.spv \
	vulkan/shaders/spv/vk_matvec_iq2_xs.spv \
	vulkan/shaders/spv/vk_matvec_iq3_xxs.spv \
	vulkan/shaders/spv/vk_qwen_hc_silu_scale.spv \
	vulkan/shaders/spv/vk_qwen_hc_reduce.spv \
	vulkan/shaders/spv/vk_qwen_hc_reduce_rows.spv \
	vulkan/shaders/spv/vk_qwen_hc_combine.spv \
	vulkan/shaders/spv/vk_qwen_hc_combine_rows.spv \
	vulkan/shaders/spv/vk_qwen_split_q_gate.spv \
	vulkan/shaders/spv/vk_qwen_sigmoid_mul.spv \
	vulkan/shaders/spv/vk_qwen_sigmoid_scale.spv \
	vulkan/shaders/spv/vk_qwen_sigmoid_scale_rows.spv \
	vulkan/shaders/spv/vk_qwen_ple_gate_mix.spv \
	vulkan/shaders/spv/vk_qwen_ple_gate_mix_rows.spv \
	vulkan/shaders/spv/vk_qwen_f16_round.spv \
	vulkan/shaders/spv/vk_qwen_f32_to_f16.spv \
	vulkan/shaders/spv/vk_get_row_q5_k.spv \
	vulkan/shaders/spv/vk_get_rows_q5_k.spv \
	vulkan/shaders/spv/vk_qwen_q8_reconstruct.spv \
	vulkan/shaders/spv/vk_qwen_q8_k_quantize.spv \
	vulkan/shaders/spv/vk_qwen_q8_0_quantize.spv \
	vulkan/shaders/spv/vk_qwen_ple_gather_iq4_nl.spv \
	vulkan/shaders/spv/vk_qwen_router_select.spv \
	vulkan/shaders/spv/vk_qwen_router_select_parallel.spv \
	vulkan/shaders/spv/vk_qwen_attention_indexed_f16.spv \
	vulkan/shaders/spv/vk_qwen_attention_indexed_mixed.spv \
	vulkan/shaders/spv/vk_qwen_attention_indexed_gqa2.spv \
	vulkan/shaders/spv/vk_qwen_attention_indexed_pipe2.spv \
	vulkan/shaders/spv/vk_qwen_attention_indexed_online.spv \
	vulkan/shaders/spv/vk_qwen_attention_indexed_online_compact.spv \
	vulkan/shaders/spv/vk_qwen_attention_wmma_dense.spv \
	vulkan/shaders/spv/vk_qwen_attention_indexed_online_batch_h4.spv \
	vulkan/shaders/spv/vk_qwen_attention_indexed_tiled_compact.spv \
	vulkan/shaders/spv/vk_qwen_attention_indexed_tiled_compact_splitk.spv \
	vulkan/shaders/spv/vk_qwen_attention_indexed_tiled_compact_splitk_reduce.spv \
	vulkan/shaders/spv/vk_qwen_attention_indexed_tiled_raw_splitk.spv \
	vulkan/shaders/spv/vk_qwen_attention_selected_kv_gather.spv \
	vulkan/shaders/spv/vk_qwen_attention_indexed_online_gqa2.spv \
	vulkan/shaders/spv/vk_qwen_attention_indexed_hybrid.spv \
	vulkan/shaders/spv/vk_qwen_qsa_select_f16.spv \
	vulkan/shaders/spv/vk_gdn_recurrence_decode.spv \
	vulkan/shaders/spv/vk_gdn_recurrence_prefill.spv \
	vulkan/shaders/spv/vk_gdn_conv_decode.spv \
	vulkan/shaders/spv/vk_gdn_conv_decode_wide.spv \
	vulkan/shaders/spv/vk_gdn_coefficients.spv

# Functional Vulkan targets use a private object namespace. A previous
# CPU/CUDA ds4.o or ds4_tp.o can therefore never be reused by this gate.
VULKAN_CORE_OBJS := \
	$(VULKAN_OBJ_DIR)/ds4.o \
	$(VULKAN_OBJ_DIR)/ds4_qwen4exp.o \
	$(VULKAN_OBJ_DIR)/ds4_qwen_pack.o \
	$(VULKAN_OBJ_DIR)/ds4_distributed.o \
	$(VULKAN_OBJ_DIR)/ds4_tp.o \
	$(VULKAN_OBJ_DIR)/ds4_ssd.o \
	$(VULKAN_OBJ_DIR)/ds4_layer_pack.o \
	$(VULKAN_OBJ_DIR)/ds4_vulkan.o \
	$(VULKAN_OBJ_DIR)/vulkan/vk_setup.o \
	$(VULKAN_OBJ_DIR)/vulkan/vk_mem.o \
	$(VULKAN_OBJ_DIR)/vulkan/vk_pipeline.o \
	$(VULKAN_OBJ_DIR)/vulkan/ds4_vk_stubs.o
VULKAN_TEST_OBJS := \
	$(VULKAN_OBJ_DIR)/tests/test_vulkan_parity.o \
	$(VULKAN_OBJ_DIR)/tests/test_tp_rdma_bulk.o \
	$(VULKAN_OBJ_DIR)/tests/test_vk_tp.o \
	$(VULKAN_OBJ_DIR)/tests/test_tp_verify_protocol.o \
	$(VULKAN_OBJ_DIR)/tests/test_qwen4exp_vulkan_attention.o \
	$(VULKAN_OBJ_DIR)/tests/test_qwen4exp_vulkan_qsa_select.o \
	$(VULKAN_OBJ_DIR)/tests/test_qwen4exp_vulkan_ple.o \
	$(VULKAN_OBJ_DIR)/tests/test_qwen4exp_vulkan_session.o
VULKAN_DEPS := $(VULKAN_CORE_OBJS:.o=.d) $(VULKAN_TEST_OBJS:.o=.d)

# Recompile the private objects if the compiler or Vulkan flags change. The
# stamp mtime changes only when the actual signature changes.
$(VULKAN_FLAGS_STAMP): FORCE
	@mkdir -p "$(@D)"
	@tmp="$@.tmp"; printf '%s\n' '$(CC)' '$(VULKAN_CFLAGS)' > "$$tmp"; if test -r "$@" && cmp -s "$$tmp" "$@"; then rm -f "$$tmp"; else mv -f "$$tmp" "$@"; fi

.PHONY: vulkan-shaders
vulkan-shaders: $(VULKAN_REQUIRED_SHADER_ARTIFACTS)

.PHONY: qwen-wmma-shaders
qwen-wmma-shaders:
	vulkan/shaders/gen_spv.sh

# One grouped recipe owns all generated outputs. Missing outputs or changed
# sources cause one generator process, never one process per header.
$(VULKAN_REQUIRED_SHADER_ARTIFACTS) &: $(VULKAN_REQUIRED_SHADER_SRCS) vulkan/shaders/gen_spv.sh
	@test -f vulkan/shaders/vk_matvec_q8_0_dual.comp || { echo "vulkan-shaders: missing dual source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_q8_0_tm2.comp || { echo "vulkan-shaders: missing TM=2 Q8_0 source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_mtp_moe_reduce.comp || { echo "vulkan-shaders: missing MTP MoE reduce source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_moe_union_list.comp || { echo "vulkan-shaders: missing MoE union-list source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_iq2_xs_q8_k_pair_rows4.comp || { echo "vulkan-shaders: missing IQ2 pair rows4 source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_iq3_xxs_q8_k_pair_rows4.comp || { echo "vulkan-shaders: missing IQ3 pair rows4 source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_q8_0_dual_tiled.comp || { echo "vulkan-shaders: missing dual-tiled source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_pack_slot_rows.comp || { echo "vulkan-shaders: missing pack source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_q5_k.comp || { echo "vulkan-shaders: missing Q5_K source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_q5_k_tiled.comp || { echo "vulkan-shaders: missing tiled Q5_K source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_q5_k_q8_k.comp || { echo "vulkan-shaders: missing Q5_K x Q8_K source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_q5_k_q8_k_dp4_rows4_bcast.comp || { echo "vulkan-shaders: missing Q5_K activation-broadcast source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_q5_k_q8_k_dp4_rows4_packed_act.comp || { echo "vulkan-shaders: missing Q5_K packed-activation source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w.comp || { echo "vulkan-shaders: missing Q5_K packed-weight source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_q5_k_q8_k_tm2.comp || { echo "vulkan-shaders: missing TM=2 Q5_K x Q8_K source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_q6_k_q8_k_tm2.comp || { echo "vulkan-shaders: missing TM=2 Q6_K x Q8_K source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_iq2_xs_q8_k.comp || { echo "vulkan-shaders: missing IQ2_XS x Q8_K source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_iq4_nl_q8_0.comp || { echo "vulkan-shaders: missing IQ4_NL x Q8_0 source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_q4_k.comp || { echo "vulkan-shaders: missing Q4_K source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_q4_k_q8_k_dp4_rows4_packed_act.comp || { echo "vulkan-shaders: missing Q4_K packed-activation source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_q4_k_q8_k_tiled.comp || { echo "vulkan-shaders: missing tiled Q4_K x Q8_K source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_q4_k_q8_k_tm2.comp || { echo "vulkan-shaders: missing TM=2 Q4_K x Q8_K source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_q6_k.comp || { echo "vulkan-shaders: missing Q6_K source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_q6_k_rows4.comp || { echo "vulkan-shaders: missing Q6_K rows4 source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_q6_k_f32_tm2.comp || { echo "vulkan-shaders: missing TM=2 Q6_K x F32 source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_q6_k_tiled.comp || { echo "vulkan-shaders: missing tiled Q6_K source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_router_select_parallel.comp || { echo "vulkan-shaders: missing parallel Qwen router source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_shared_gate_up_q5_k_swiglu.comp || { echo "vulkan-shaders: missing shared Q5_K fused source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_shared_gate_up_q5_k_swiglu_split_weights.comp || { echo "vulkan-shaders: missing shared Q5_K split-weight source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_shared_gate_up_q6_k_swiglu.comp || { echo "vulkan-shaders: missing shared Q6_K fused source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_shared_gate_up_q6_k_swiglu_q6w.comp || { echo "vulkan-shaders: missing shared Q6_K fused q6w source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_bf16.comp || { echo "vulkan-shaders: missing BF16 source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_bf16_tiled.comp || { echo "vulkan-shaders: missing BF16 tiled source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_iq4_nl_dequant_bf16.comp || { echo "vulkan-shaders: missing IQ4 dequant BF16 source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_iq4_nl.comp || { echo "vulkan-shaders: missing IQ4_NL source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_iq2_xs.comp || { echo "vulkan-shaders: missing IQ2_XS source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_matvec_iq3_xxs.comp || { echo "vulkan-shaders: missing IQ3_XXS source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_hc_silu_scale.comp || { echo "vulkan-shaders: missing Qwen HC SiLU source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_hc_reduce.comp || { echo "vulkan-shaders: missing Qwen HC reduce source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_split_q_gate.comp || { echo "vulkan-shaders: missing Qwen Q/gate split source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_sigmoid_mul.comp || { echo "vulkan-shaders: missing Qwen sigmoid-mul source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_sigmoid_scale.comp || { echo "vulkan-shaders: missing Qwen sigmoid-scale source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_ple_gate_mix.comp || { echo "vulkan-shaders: missing Qwen PLE gate source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_f16_round.comp || { echo "vulkan-shaders: missing Qwen F16 round source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_f32_to_f16.comp || { echo "vulkan-shaders: missing Qwen F32-to-F16 source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_get_row_q5_k.comp || { echo "vulkan-shaders: missing Qwen Q5_K row source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_gdn_recurrence_decode.comp || { echo "vulkan-shaders: missing GDN decode source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_gdn_recurrence_prefill.comp || { echo "vulkan-shaders: missing GDN prefill source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_gdn_conv_decode.comp || { echo "vulkan-shaders: missing GDN conv source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_gdn_conv_decode_wide.comp || { echo "vulkan-shaders: missing GDN conv wide source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_gdn_coefficients.comp || { echo "vulkan-shaders: missing GDN coefficients source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_q8_k_quantize.comp || { echo "vulkan-shaders: missing Qwen Q8_K quantize source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_q8_0_quantize.comp || { echo "vulkan-shaders: missing Qwen Q8_0 quantize source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_ple_gather_iq4_nl.comp || { echo "vulkan-shaders: missing Qwen PLE gather source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_attention_indexed_f16.comp || { echo "vulkan-shaders: missing Qwen indexed-attention F16 source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_attention_indexed_mixed.comp || { echo "vulkan-shaders: missing Qwen indexed-attention mixed source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_attention_indexed_gqa2.comp || { echo "vulkan-shaders: missing Qwen indexed-attention GQA2 source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_attention_indexed_pipe2.comp || { echo "vulkan-shaders: missing Qwen indexed-attention PIPE2 source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_attention_indexed_online.comp || { echo "vulkan-shaders: missing Qwen indexed-attention online source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_attention_indexed_online_compact.comp || { echo "vulkan-shaders: missing Qwen indexed-attention compact source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_attention_indexed_tiled_compact.comp || { echo "vulkan-shaders: missing Qwen tiled compact source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_attention_indexed_tiled_compact_splitk.comp || { echo "vulkan-shaders: missing Qwen split-K compact source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_attention_indexed_tiled_raw_splitk.comp || { echo "vulkan-shaders: missing Qwen split-K raw source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_attention_indexed_tiled_compact_splitk_reduce.comp || { echo "vulkan-shaders: missing Qwen split-K compact reduce source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_attention_selected_kv_gather.comp || { echo "vulkan-shaders: missing Qwen selected-K/V gather source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_attention_indexed_online_gqa2.comp || { echo "vulkan-shaders: missing Qwen indexed-attention online GQA2 source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_attention_indexed_hybrid.comp || { echo "vulkan-shaders: missing Qwen indexed-attention hybrid source" >&2; exit 1; }
	@test -f vulkan/shaders/vk_qwen_qsa_select_f16.comp || { echo "vulkan-shaders: missing Qwen QSA-select F16 source" >&2; exit 1; }
	vulkan/shaders/gen_spv.sh

# All functional-gate objects are built in the private namespace. Compiler
# dependency files add header tracking after the first compile.
$(VULKAN_OBJ_DIR)/%.o: %.c $(VULKAN_FLAGS_STAMP)
	@mkdir -p "$(@D)"
	$(CC) $(VULKAN_CFLAGS) -I. -c -o $@ $<

$(VULKAN_OBJ_DIR)/ds4_vulkan.o: vulkan-shaders ds4_vulkan.c ds4_gpu.h ds4_gpu_mgpu.h vulkan/vk_setup.h vulkan/vk_mem.h vulkan/vk_pipeline.h $(VULKAN_REQUIRED_SHADER_HEADERS)
$(VULKAN_OBJ_DIR)/ds4_vulkan.o: vulkan/qwen_t4_geometry.h
$(VULKAN_OBJ_DIR)/vulkan/vk_setup.o: ds4_workload.h vulkan/vk_setup.h
$(VULKAN_OBJ_DIR)/vulkan/vk_mem.o: vulkan/vk_mem.h vulkan/vk_setup.h
$(VULKAN_OBJ_DIR)/vulkan/vk_pipeline.o: vulkan/vk_pipeline.h vulkan/vk_setup.h vulkan/vk_mem.h vulkan/shaders/spv/vk_mb_subgroup.spv.h
$(VULKAN_OBJ_DIR)/vulkan/ds4_vk_stubs.o: ds4_gpu.h ds4_gpu_mgpu.h
$(VULKAN_OBJ_DIR)/tests/test_vulkan_parity.o: tests/test_vulkan_parity.c ds4_gpu.h ds4_qwen4exp.h ds4_iq_tables.h
$(VULKAN_OBJ_DIR)/tests/test_tp_rdma_bulk.o: tests/test_tp_rdma_bulk.c ds4_tp.h
$(VULKAN_OBJ_DIR)/tests/test_vk_tp.o: tests/test_vk_tp.c ds4_gpu.h ds4_tp.h
$(VULKAN_OBJ_DIR)/tests/test_tp_verify_protocol.o: tests/test_tp_verify_protocol.c ds4_tp.h
$(VULKAN_OBJ_DIR)/tests/test_tp_verify_protocol.o: ds4_tp_wire.h
$(VULKAN_OBJ_DIR)/ds4_tp.o: ds4_tp_wire.h
$(VULKAN_OBJ_DIR)/tests/test_qwen4exp_vulkan_attention.o: tests/test_qwen4exp_vulkan_attention.c ds4_gpu.h
$(VULKAN_OBJ_DIR)/tests/test_qwen4exp_vulkan_qsa_select.o: tests/test_qwen4exp_vulkan_qsa_select.c ds4_gpu.h
$(VULKAN_OBJ_DIR)/tests/test_qwen4exp_vulkan_ple.o: tests/test_qwen4exp_vulkan_ple.c ds4_gpu.h
$(VULKAN_OBJ_DIR)/tests/test_qwen4exp_vulkan_session.o: tests/test_qwen4exp_vulkan_session.c ds4.h

-include $(VULKAN_DEPS)

vulkan: vulkan-shaders
	$(MAKE) -B ds4 ds4-server ds4-bench ds4-eval ds4-agent \
		CORE_OBJS="$(VULKAN_CORE_OBJS)" \
		CFLAGS="$(VULKAN_CFLAGS)" \
		DS4_LINK="$(CC) $(VULKAN_CFLAGS)" \
		DS4_LINK_LIBS="$(VULKAN_LDLIBS)"

# Same object namespace and flags as `vulkan`, but lets make's normal
# dependency tracking decide what to rebuild.  Development-only convenience:
# the release path must remain `make vulkan` (forced clean rebuild).
vulkan-incremental: vulkan-shaders
	$(MAKE) ds4 ds4-server ds4-bench ds4-eval ds4-agent \
		CORE_OBJS="$(VULKAN_CORE_OBJS)" \
		CFLAGS="$(VULKAN_CFLAGS)" \
		DS4_LINK="$(CC) $(VULKAN_CFLAGS)" \
		DS4_LINK_LIBS="$(VULKAN_LDLIBS)"

# Reproducible local/CI gate for the functional Vulkan baseline. The model
# golden is mandatory by default; VULKAN_REQUIRE_GOLDEN=0 is an explicit
# opt-out for build-only environments. No target in this gate may reuse an
# old backend object. GPU execution is fail-closed and requires an explicit
# VULKAN_ALLOW_GPU=1 opt-in after the device/session health check.
vulkan-functional-gate: vulkan-shaders tests/test_tp_verify_protocol tests/test_vulkan_parity tests/test_tp_rdma_bulk tests/test_vk_tp
	@test "$(VULKAN_ALLOW_GPU)" = "1" || { echo "vulkan-functional-gate: refusing GPU execution; set VULKAN_ALLOW_GPU=1 only after a dedicated device health check" >&2; exit 2; }
	./tests/test_tp_verify_protocol
	./tests/test_vulkan_parity
	./tests/test_tp_rdma_bulk
	./tests/test_vk_tp
	@if [ -f "$(DS4_TEST_MODEL)" ]; then \
		$(MAKE) -B ds4_test CORE_OBJS="$(VULKAN_CORE_OBJS)" \
			CFLAGS="$(VULKAN_CFLAGS)" \
			DS4_LINK="$(CC) $(VULKAN_CFLAGS)" \
			DS4_LINK_LIBS="$(VULKAN_LDLIBS)"; \
		DS4_TEST_MODEL="$(DS4_TEST_MODEL)" DS4_TEST_BACKEND=vulkan ./ds4_test --long-context; \
	else \
		if [ "$(VULKAN_REQUIRE_GOLDEN)" = "1" ]; then \
			echo "vulkan-functional-gate: missing required golden $(DS4_TEST_MODEL)" >&2; \
			exit 1; \
		else \
			echo "vulkan-functional-gate: skipped --long-context (missing $(DS4_TEST_MODEL), explicit opt-out)"; \
		fi; \
	fi

ds4: ds4_cli.o ds4_help.o linenoise.o ds4_gpu_args.o $(CORE_OBJS)
	$(DS4_LINK) -o $@ $^ $(DS4_LINK_LIBS)

ds4-server: ds4_server.o ds4_help.o ds4_kvstore.o rax.o ds4_gpu_args.o $(CORE_OBJS)
	$(DS4_LINK) -o $@ $^ $(DS4_LINK_LIBS)

ds4-bench: ds4_bench.o ds4_help.o ds4_gpu_args.o $(CORE_OBJS)
	$(DS4_LINK) -o $@ $^ $(DS4_LINK_LIBS)

ds4-eval: ds4_eval.o ds4_help.o $(CORE_OBJS)
	$(DS4_LINK) -o $@ $^ $(DS4_LINK_LIBS)

ds4-agent: ds4_agent.o ds4_help.o ds4_web.o ds4_kvstore.o linenoise.o ds4_gpu_args.o $(CORE_OBJS)
	$(DS4_LINK) -o $@ $^ $(DS4_LINK_LIBS)

gguf-tools/quality-testing/score_official.o: gguf-tools/quality-testing/score_official.c ds4.h
	$(CC) $(filter-out -ffast-math,$(QUALITY_CFLAGS)) -I. -c -o $@ $<

gguf-tools/quality-testing/score_official: gguf-tools/quality-testing/score_official.o $(CORE_OBJS) rax.o ds4_gpu_args.o
	$(DS4_LINK) -o $@ $^ $(DS4_LINK_LIBS)

cpu: ds4_cli_cpu.o ds4_server_cpu.o ds4_bench_cpu.o ds4_eval_cpu.o ds4_agent_cpu.o ds4_help.o ds4_web.o ds4_kvstore.o linenoise.o rax.o ds4_gpu_args_cpu.o $(CPU_CORE_OBJS)
	$(CC) $(CFLAGS) -o ds4 ds4_cli_cpu.o ds4_help.o linenoise.o ds4_gpu_args_cpu.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o ds4-server ds4_server_cpu.o ds4_help.o ds4_kvstore.o rax.o ds4_gpu_args_cpu.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o ds4-bench ds4_bench_cpu.o ds4_help.o ds4_gpu_args_cpu.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o ds4-eval ds4_eval_cpu.o ds4_help.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o ds4-agent ds4_agent_cpu.o ds4_help.o ds4_web.o ds4_kvstore.o linenoise.o ds4_gpu_args_cpu.o $(CPU_CORE_OBJS) $(LDLIBS)

cuda-regression: tests/cuda_long_context_smoke
	./tests/cuda_long_context_smoke

tests/test_mxfp4_cuda: tests/test_mxfp4_cuda.cu $(MMQ_OBJS)
	$(NVCC) $(NVCCFLAGS) -std=c++17 $(MMQ_INCLUDES) -o $@ $^ $(CUDA_LDLIBS)

test-mxfp4-cuda: tests/test_mxfp4_cuda
	./tests/test_mxfp4_cuda
endif

ds4.o: ds4.c ds4.h ds4_ssd.h ds4_distributed.h ds4_gpu.h ds4_workload.h ds4_qwen4exp.h ds4_iq_tables.h cuda/mmq/ggml-common.h
	$(CC) $(CFLAGS) -c -o $@ ds4.c

ds4_qwen4exp.o: ds4_qwen4exp.c ds4_qwen4exp.h ds4_iq_tables.h cuda/mmq/ggml-common.h
	$(CC) $(CFLAGS) -c -o $@ ds4_qwen4exp.c

ds4_ssd.o: ds4_ssd.c ds4_ssd.h
	$(CC) $(CFLAGS) -c -o $@ ds4_ssd.c

DS4_SPV_HEADERS := $(wildcard vulkan/shaders/spv/*.spv.h)

ds4_vulkan.o: vulkan-shaders ds4_vulkan.c ds4_gpu.h ds4_gpu_mgpu.h vulkan/vk_setup.h vulkan/vk_mem.h vulkan/vk_pipeline.h $(DS4_SPV_HEADERS)
	$(CC) $(CFLAGS) -c -o $@ ds4_vulkan.c

vk_setup.o: vulkan/vk_setup.c vulkan/vk_setup.h ds4_workload.h
	$(CC) $(CFLAGS) -c -o $@ vulkan/vk_setup.c

vk_mem.o: vulkan/vk_mem.c vulkan/vk_mem.h vulkan/vk_setup.h
	$(CC) $(CFLAGS) -c -o $@ vulkan/vk_mem.c

vk_pipeline.o: vulkan/vk_pipeline.c vulkan/vk_pipeline.h vulkan/vk_setup.h vulkan/vk_mem.h vulkan/shaders/spv/vk_mb_subgroup.spv.h
	$(CC) $(VULKAN_CFLAGS) -c -o $@ vulkan/vk_pipeline.c

ds4_vk_stubs.o: vulkan/ds4_vk_stubs.c ds4_gpu.h ds4_gpu_mgpu.h
	$(CC) $(VULKAN_CFLAGS) -c -o $@ vulkan/ds4_vk_stubs.c

tests/test_vulkan_parity.o: tests/test_vulkan_parity.c ds4_gpu.h
	$(CC) $(CFLAGS) -I. -c -o $@ tests/test_vulkan_parity.c

tests/test_vulkan_parity: vulkan-shaders $(VULKAN_OBJ_DIR)/tests/test_vulkan_parity.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ $(VULKAN_OBJ_DIR)/tests/test_vulkan_parity.o $(VULKAN_CORE_OBJS) $(VULKAN_LDLIBS)

tests/test_vk_microbench.o: tests/test_vk_microbench.c vulkan/vk_setup.h vulkan/vk_mem.h vulkan/vk_pipeline.h ds4_iq_tables.h vulkan/shaders/spv/vk_matvec_f16_tiled.spv.h vulkan/shaders/spv/vk_matvec_f16_tiled_rr.spv.h vulkan/shaders/spv/vk_mb_d3_int8.spv.h vulkan/shaders/spv/vk_matvec_q8_0_coopmat_tile64.spv.h vulkan/shaders/spv/vk_moe_pair_swiglu_q4k.spv.h vulkan/shaders/spv/vk_moe_pair_swiglu_q4k_q8k_m1.spv.h vulkan/shaders/spv/vk_moe_sum6_q4k.spv.h vulkan/shaders/spv/vk_moe_sum6_q4k_q8k_m1.spv.h vulkan/shaders/spv/vk_indexer_score_rows.spv.h vulkan/shaders/spv/vk_indexer_score_one.spv.h vulkan/shaders/spv/vk_topk_block.spv.h vulkan/shaders/spv/vk_topk_merge.spv.h vulkan/shaders/spv/vk_flash_attn_split.spv.h vulkan/shaders/spv/vk_flash_attn_split_mh.spv.h vulkan/shaders/spv/vk_flash_attn_reduce.spv.h vulkan/shaders/spv/vk_rms_norm.spv.h vulkan/shaders/spv/vk_rms_norm_wide.spv.h vulkan/shaders/spv/vk_matvec_f16.spv.h vulkan/shaders/spv/vk_matvec_f16_wide.spv.h vulkan/shaders/spv/vk_mb_nop.spv.h vulkan/shaders/spv/vk_mb_stream.spv.h vulkan/shaders/spv/vk_moe_pair_swiglu_ot3.spv.h vulkan/shaders/spv/vk_moe_pair_swiglu_ot3_q8k_m1.spv.h vulkan/shaders/spv/vk_mb_moe_read.spv.h vulkan/shaders/spv/vk_moe_pair_swiglu_ab.spv.h vulkan/shaders/spv/vk_moe_sum6_ab.spv.h vulkan/shaders/spv/vk_moe_pair_swiglu_ot3_tile.spv.h vulkan/shaders/spv/vk_moe_pair_swiglu_ot3_tile_q8k.spv.h vulkan/shaders/spv/vk_moe_pair_swiglu_ot3_tile_q8k_t4.spv.h vulkan/shaders/spv/vk_moe_sum6_q8k.spv.h vulkan/shaders/spv/vk_qwen_q8_k_quantize.spv.h vulkan/shaders/spv/vk_q8_k_quantize_exact.spv.h vulkan/shaders/spv/vk_moe_pair_swiglu_ot3_tile_lds.spv.h vulkan/shaders/spv/vk_moe_pair_swiglu_ls.spv.h vulkan/shaders/spv/vk_moe_sum6_ls.spv.h vulkan/shaders/spv/vk_mb_coopmat.spv.h vulkan/shaders/spv/vk_mb_coopmat_fma.spv.h vulkan/shaders/spv/vk_mb_attn_gemm.spv.h vulkan/shaders/spv/vk_attn_prefill_cm.spv.h vulkan/shaders/spv/vk_qwen_f32_to_f16.spv.h vulkan/shaders/spv/vk_attn_prefill.spv.h vulkan/shaders/spv/vk_attn_prefill_tiled.spv.h vulkan/shaders/spv/vk_matvec_q8_0_tiled.spv.h vulkan/shaders/spv/vk_matvec_q8_0_toktile.spv.h vulkan/shaders/spv/vk_matvec_q8_0_groups_tiled.spv.h
	$(CC) $(VULKAN_CFLAGS) -c -o $@ tests/test_vk_microbench.c

tests/test_vk_microbench: tests/test_vk_microbench.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ $^ $(VULKAN_LDLIBS)

tests/test_qwen_vk_microbench.o: tests/test_qwen_vk_microbench.c vulkan/shaders/spv/vk_qwen_moe_pair_q8_0_f32_t4.spv.h vulkan/shaders/spv/vk_qwen_moe_pair_q8_0_f32_t4_hoist.spv.h vulkan/shaders/spv/vk_qwen_moe_down_q8_0_f32_t4.spv.h vulkan/shaders/spv/vk_qwen_moe_down_q8_0_f32_t4_hoist.spv.h vulkan/shaders/spv/vk_matvec_q8_0_f32_selected.spv.h vulkan/vk_setup.h vulkan/vk_mem.h vulkan/vk_pipeline.h ds4_gpu.h vulkan/shaders/spv/vk_mb_stream.spv.h vulkan/shaders/spv/vk_matvec_q5_k.spv.h vulkan/shaders/spv/vk_matvec_q8_0.spv.h vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows1_packed_act.spv.h vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows2_packed_act.spv.h vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4.spv.h vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2.spv.h vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_pingpong.spv.h vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe2_b.spv.h vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_pipe3.spv.h vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_packed.spv.h vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_packed_kvalues_lut.spv.h vulkan/shaders/spv/vk_matvec_q4_k_q8_k_dp4_rows4.spv.h vulkan/shaders/spv/vk_matvec_q4_k_q8_k_dp4_rows4_packed_act.spv.h vulkan/shaders/spv/vk_matvec_q5_k_q8_k_dp4_rows4.spv.h vulkan/shaders/spv/vk_matvec_q5_k_q8_k_dp4_rows4_bcast.spv.h vulkan/shaders/spv/vk_matvec_q5_k_q8_k_dp4_rows4_packed_act.spv.h vulkan/shaders/spv/vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w.spv.h vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4.spv.h vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4_packed_act.spv.h vulkan/shaders/spv/vk_shared_gate_up_q5_k_swiglu.spv.h vulkan/shaders/spv/vk_shared_gate_up_q5_k_swiglu_split_weights.spv.h vulkan/shaders/spv/vk_shared_gate_up_q6_k_swiglu.spv.h vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows4.spv.h vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows4_packed_act.spv.h vulkan/shaders/spv/vk_matvec_iq4_nl_f32_selected_rows4.spv.h vulkan/shaders/spv/vk_matvec_iq4_nl_f32_selected_native_rows4.spv.h vulkan/shaders/spv/vk_matvec_iq4_nl_f32_selected_native_rows4_q8.spv.h vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_native_bitexact.spv.h vulkan/shaders/spv/vk_matvec_iq4_nl_f32_wave32_k1.spv.h vulkan/shaders/spv/vk_matvec_iq4_nl_f32_wave32_k2.spv.h vulkan/shaders/spv/vk_matvec_iq4_nl_f32_wave32_k4.spv.h vulkan/shaders/spv/vk_matvec_iq4_nl_f32_wave32_k4_r2.spv.h

tests/test_qwen_vk_microbench.o: vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_packed_act.spv.h vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows2_packed.spv.h vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows1_packed.spv.h vulkan/shaders/spv/vk_qwen_attention_indexed_gqa2.spv.h vulkan/shaders/spv/vk_qwen_attention_indexed_pipe2.spv.h vulkan/shaders/spv/vk_qwen_attention_indexed_online.spv.h vulkan/shaders/spv/vk_qwen_attention_indexed_online_gqa2.spv.h

tests/test_qwen_vk_microbench.o: vulkan/shaders/spv/vk_matvec_q8_0.spv.h vulkan/shaders/spv/vk_matvec_q8_0_f32_rows2.spv.h

tests/test_qwen_vk_microbench.o: vulkan/shaders/spv/vk_matvec_q8_0_tiled.spv.h \
	vulkan/shaders/spv/vk_matvec_q8_0_toktile.spv.h \
	vulkan/shaders/spv/vk_matvec_q8_0_q8a.spv.h

tests/test_qwen_vk_microbench.o: vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4_packed_act_q6w.spv.h \
	vulkan/shaders/spv/vk_matvec_q6_k_q8_k_dp4_rows4_q6w_direct.spv.h
	$(CC) $(VULKAN_CFLAGS) -c -o $@ tests/test_qwen_vk_microbench.c

tests/test_qwen_vk_microbench.o: vulkan/shaders/spv/vk_matvec_f32_rows4.spv.h \
	vulkan/shaders/spv/vk_matvec_f32_toktile.spv.h

$(VULKAN_OBJ_DIR)/tests/test_qwen_wmma.o: qwen-wmma-shaders \
	tests/test_qwen_wmma.c vulkan/vk_setup.h vulkan/vk_mem.h \
	vulkan/vk_pipeline.h

$(VULKAN_OBJ_DIR)/tests/test_qwen_wmma_q8.o: qwen-wmma-shaders \
	tests/test_qwen_wmma_q8.c ds4_gpu.h vulkan/vk_mem.h
	$(CC) $(VULKAN_CFLAGS) -c -o $@ tests/test_qwen_wmma_q8.c

$(VULKAN_OBJ_DIR)/tests/test_qwen_int8_wmma.o: qwen-wmma-shaders \
	tests/test_qwen_int8_wmma.c ds4_gpu.h vulkan/vk_mem.h \
	vulkan/vk_pipeline.h vulkan/vk_setup.h \
	vulkan/shaders/spv/vk_qwen_int8_wmma.spv.h \
	vulkan/shaders/spv/vk_qwen_int8_wmma_epilogue.spv.h \
	vulkan/shaders/spv/vk_qwen_int8_wmma_fused.spv.h \
	vulkan/shaders/spv/vk_qwen_int8_wmma_fused_q8.spv.h \
	vulkan/shaders/spv/vk_qwen_int8_wmma_fused_q8_compat.spv.h
	$(CC) $(VULKAN_CFLAGS) -c -o $@ tests/test_qwen_int8_wmma.c

tests/test_qwen_vk_microbench: tests/test_qwen_vk_microbench.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ $^ $(VULKAN_LDLIBS)

tests/test_qwen_wmma: $(VULKAN_OBJ_DIR)/tests/test_qwen_wmma.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ $(VULKAN_OBJ_DIR)/tests/test_qwen_wmma.o \
		$(VULKAN_CORE_OBJS) $(VULKAN_LDLIBS)

.PHONY: test-qwen-wmma
test-qwen-wmma: tests/test_qwen_wmma
	./tests/test_qwen_wmma

tests/test_qwen_wmma_q8: $(VULKAN_OBJ_DIR)/tests/test_qwen_wmma_q8.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ \
		$(VULKAN_OBJ_DIR)/tests/test_qwen_wmma_q8.o \
		$(VULKAN_CORE_OBJS) $(VULKAN_LDLIBS)

.PHONY: test-qwen-wmma-q8
test-qwen-wmma-q8: tests/test_qwen_wmma_q8
	./tests/test_qwen_wmma_q8

tests/test_qwen_int8_wmma: $(VULKAN_OBJ_DIR)/tests/test_qwen_int8_wmma.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ \
		$(VULKAN_OBJ_DIR)/tests/test_qwen_int8_wmma.o \
		$(VULKAN_CORE_OBJS) $(VULKAN_LDLIBS)

$(VULKAN_OBJ_DIR)/tests/test_qwen_int8_wmma_q6.o: qwen-wmma-shaders \
	tests/test_qwen_int8_wmma_q6.c ds4_gpu.h vulkan/vk_mem.h \
	vulkan/vk_setup.h \
	vulkan/shaders/spv/vk_qwen_int8_wmma_fused_q6_k_q8_k.spv.h
	$(CC) $(VULKAN_CFLAGS) -c -o $@ tests/test_qwen_int8_wmma_q6.c

tests/test_qwen_int8_wmma_q6: $(VULKAN_OBJ_DIR)/tests/test_qwen_int8_wmma_q6.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ \
		$(VULKAN_OBJ_DIR)/tests/test_qwen_int8_wmma_q6.o \
		$(VULKAN_CORE_OBJS) $(VULKAN_LDLIBS)

$(VULKAN_OBJ_DIR)/tests/test_qwen_int8_wmma_q5.o: qwen-wmma-shaders \
	tests/test_qwen_int8_wmma_q5.c ds4_gpu.h vulkan/vk_mem.h \
	vulkan/vk_setup.h vulkan/shaders/spv/vk_qwen_int8_wmma_fused_q5_k_q8_k.spv.h
	$(CC) $(VULKAN_CFLAGS) -c -o $@ tests/test_qwen_int8_wmma_q5.c

tests/test_qwen_int8_wmma_q5: $(VULKAN_OBJ_DIR)/tests/test_qwen_int8_wmma_q5.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ \
		$(VULKAN_OBJ_DIR)/tests/test_qwen_int8_wmma_q5.o \
		$(VULKAN_CORE_OBJS) $(VULKAN_LDLIBS)

.PHONY: test-qwen-int8-wmma-q6
test-qwen-int8-wmma-q6: tests/test_qwen_int8_wmma_q6
	./tests/test_qwen_int8_wmma_q6

.PHONY: test-qwen-int8-wmma
test-qwen-int8-wmma: tests/test_qwen_int8_wmma
	./tests/test_qwen_int8_wmma

.PHONY: test-qwen-vk-microbench
test-qwen-vk-microbench: tests/test_qwen_vk_microbench
	./tests/test_qwen_vk_microbench

tests/test_vk_rdma_probe.o: tests/test_vk_rdma_probe.c vulkan/vk_setup.h vulkan/vk_mem.h
	$(CC) $(VULKAN_CFLAGS) -c -o $@ tests/test_vk_rdma_probe.c

tests/test_vk_rdma_probe: tests/test_vk_rdma_probe.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ $^ $(VULKAN_LDLIBS) -ldl

tests/test_vk_tp.o: tests/test_vk_tp.c ds4_gpu.h ds4_tp.h
	$(CC) $(VULKAN_CFLAGS) -c -o $@ tests/test_vk_tp.c

tests/test_vk_tp: $(VULKAN_OBJ_DIR)/tests/test_vk_tp.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ $(VULKAN_OBJ_DIR)/tests/test_vk_tp.o $(VULKAN_CORE_OBJS) $(VULKAN_LDLIBS)

tests/test_tp_rdma_bulk.o: tests/test_tp_rdma_bulk.c ds4_tp.h
	$(CC) $(VULKAN_CFLAGS) -c -o $@ tests/test_tp_rdma_bulk.c

tests/test_tp_rdma_bulk: $(VULKAN_OBJ_DIR)/tests/test_tp_rdma_bulk.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ $(VULKAN_OBJ_DIR)/tests/test_tp_rdma_bulk.o $(VULKAN_CORE_OBJS) $(VULKAN_LDLIBS)

tests/test_tp_verify_protocol: vulkan-shaders $(VULKAN_OBJ_DIR)/tests/test_tp_verify_protocol.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ $(VULKAN_OBJ_DIR)/tests/test_tp_verify_protocol.o $(VULKAN_CORE_OBJS) $(VULKAN_LDLIBS)

tests/test_qwen4exp_vulkan_attention: vulkan-shaders $(VULKAN_OBJ_DIR)/tests/test_qwen4exp_vulkan_attention.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ $(VULKAN_OBJ_DIR)/tests/test_qwen4exp_vulkan_attention.o $(VULKAN_CORE_OBJS) $(VULKAN_LDLIBS)

.PHONY: test-qwen4exp-vulkan-attention
test-qwen4exp-vulkan-attention: tests/test_qwen4exp_vulkan_attention
	./tests/test_qwen4exp_vulkan_attention

tests/test_qwen4exp_vulkan_qsa_select: vulkan-shaders $(VULKAN_OBJ_DIR)/tests/test_qwen4exp_vulkan_qsa_select.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ $(VULKAN_OBJ_DIR)/tests/test_qwen4exp_vulkan_qsa_select.o $(VULKAN_CORE_OBJS) $(VULKAN_LDLIBS)

.PHONY: test-qwen4exp-vulkan-qsa-select
test-qwen4exp-vulkan-qsa-select: tests/test_qwen4exp_vulkan_qsa_select
	./tests/test_qwen4exp_vulkan_qsa_select

tests/test_qwen4exp_vulkan_ple: vulkan-shaders $(VULKAN_OBJ_DIR)/tests/test_qwen4exp_vulkan_ple.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ $(VULKAN_OBJ_DIR)/tests/test_qwen4exp_vulkan_ple.o $(VULKAN_CORE_OBJS) $(VULKAN_LDLIBS)

.PHONY: test-qwen4exp-vulkan-ple
test-qwen4exp-vulkan-ple: tests/test_qwen4exp_vulkan_ple
	./tests/test_qwen4exp_vulkan_ple

tests/test_qwen4exp_vulkan_session: vulkan-shaders $(VULKAN_OBJ_DIR)/tests/test_qwen4exp_vulkan_session.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ $(VULKAN_OBJ_DIR)/tests/test_qwen4exp_vulkan_session.o $(VULKAN_CORE_OBJS) $(VULKAN_LDLIBS)

.PHONY: test-qwen4exp-vulkan-session
test-qwen4exp-vulkan-session: tests/test_qwen4exp_vulkan_session
	@test -n "$(DS4_QWEN_MODEL)" || { echo "set DS4_QWEN_MODEL=/path/to/Qwen shard 00001" >&2; exit 2; }
	./tests/test_qwen4exp_vulkan_session "$(DS4_QWEN_MODEL)"

test-tp-verify-protocol: tests/test_tp_verify_protocol
	./tests/test_tp_verify_protocol

.PHONY: test-compare-logits
test-compare-logits:
	python3 tests/test_compare_logits.py

tests/test_qwen_t4_grid_bound: tests/test_qwen_t4_grid_bound.c vulkan/qwen_t4_geometry.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_qwen_t4_grid_bound.c

.PHONY: test-qwen-t4-grid-bound
test-qwen-t4-grid-bound: tests/test_qwen_t4_grid_bound
	./tests/test_qwen_t4_grid_bound

tests/test_tp_arrival_slots.o: tests/test_tp_arrival_slots.c ds4_gpu.h ds4_tp.h
	$(CC) $(VULKAN_CFLAGS) -c -o $@ tests/test_tp_arrival_slots.c

tests/test_tp_arrival_slots: tests/test_tp_arrival_slots.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ $^ $(VULKAN_LDLIBS)

tests/test_tp_decode_gates.o: tests/test_tp_decode_gates.c ds4_gpu.h ds4_tp.h vulkan/vk_setup.h
	$(CC) $(VULKAN_CFLAGS) -c -o $@ tests/test_tp_decode_gates.c

tests/test_tp_decode_gates: tests/test_tp_decode_gates.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ $^ $(VULKAN_LDLIBS)

tests/test_kslice: tests/test_kslice.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ $^ $(VULKAN_LDLIBS)

tests/test_kslice.o: tests/test_kslice.c ds4_gpu.h
	$(CC) $(VULKAN_CFLAGS) -c -o $@ tests/test_kslice.c

tests/test_q5_kslice: tests/test_q5_kslice.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ $^ $(VULKAN_LDLIBS)

tests/test_q5_kslice.o: tests/test_q5_kslice.c ds4_gpu.h
	$(CC) $(VULKAN_CFLAGS) -c -o $@ tests/test_q5_kslice.c

tests/test_q6_kslice: tests/test_q6_kslice.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ $^ $(VULKAN_LDLIBS)

tests/test_q6_kslice.o: tests/test_q6_kslice.c ds4_gpu.h
	$(CC) $(VULKAN_CFLAGS) -c -o $@ tests/test_q6_kslice.c

ds4_cli.o: ds4_cli.c ds4.h ds4_ssd.h ds4_distributed.h ds4_help.h linenoise.h
	$(CC) $(CFLAGS) -c -o $@ ds4_cli.c

ds4_distributed.o: ds4_distributed.c ds4_distributed.h ds4.h ds4_ssd.h
	$(CC) $(CFLAGS) -c -o $@ ds4_distributed.c

ds4_tp.o: ds4_tp.c ds4_tp.h ds4_tp_wire.h ds4.h ds4_ssd.h
	$(CC) $(CFLAGS) -c -o $@ ds4_tp.c

ds4_help.o: ds4_help.c ds4_help.h
	$(CC) $(CFLAGS) -c -o $@ ds4_help.c

ds4_gpu_args.o: ds4_gpu_args.c ds4_gpu_args.h ds4_gpu_mgpu.h
	$(CC) $(CFLAGS) -c -o $@ ds4_gpu_args.c

ds4_server.o: ds4_server.c ds4.h ds4_ssd.h ds4_distributed.h ds4_help.h ds4_kvstore.h rax.h
	$(CC) $(CFLAGS) -c -o $@ ds4_server.c

ds4_bench.o: ds4_bench.c ds4.h ds4_ssd.h ds4_distributed.h ds4_help.h
	$(CC) $(CFLAGS) -c -o $@ ds4_bench.c

ds4_eval.o: ds4_eval.c ds4.h ds4_ssd.h ds4_distributed.h ds4_help.h
	$(CC) $(CFLAGS) -c -o $@ ds4_eval.c

ds4_agent.o: ds4_agent.c ds4.h ds4_ssd.h ds4_distributed.h ds4_help.h ds4_kvstore.h ds4_web.h linenoise.h
	$(CC) $(CFLAGS) -c -o $@ ds4_agent.c

ds4_web.o: ds4_web.c ds4_web.h
	$(CC) $(CFLAGS) -c -o $@ ds4_web.c

ds4_kvstore.o: ds4_kvstore.c ds4_kvstore.h ds4.h ds4_ssd.h
	$(CC) $(CFLAGS) -c -o $@ ds4_kvstore.c

ds4_test.o: tests/ds4_test.c ds4_server.c ds4.h ds4_ssd.h ds4_distributed.h ds4_help.h ds4_kvstore.h rax.h
	$(CC) $(CFLAGS) -Wno-unused-function -c -o $@ tests/ds4_test.c

ds4_agent_test.o: tests/ds4_agent_test.c ds4_agent.c ds4.h ds4_ssd.h ds4_distributed.h ds4_help.h ds4_kvstore.h ds4_web.h linenoise.h
	$(CC) $(CFLAGS) -Wno-unused-function -c -o $@ tests/ds4_agent_test.c

tests/cuda_long_context_smoke.o: tests/cuda_long_context_smoke.c ds4_gpu.h
	$(CC) $(CFLAGS) -I. -c -o $@ tests/cuda_long_context_smoke.c

rax.o: rax.c rax.h rax_malloc.h
	$(CC) $(CFLAGS) -c -o $@ rax.c

linenoise.o: linenoise.c linenoise.h
	$(CC) $(CFLAGS) -c -o $@ linenoise.c

ds4_cpu.o: ds4.c ds4.h ds4_ssd.h ds4_distributed.h ds4_gpu.h ds4_qwen4exp.h ds4_iq_tables.h cuda/mmq/ggml-common.h
	$(CC) $(CFLAGS) -Wno-unused-function -DDS4_NO_GPU -c -o $@ ds4.c

tests/test_qwen4exp_profile: tests/test_qwen4exp_profile.c ds4_qwen4exp.c ds4_qwen4exp.h ds4_iq_tables.h cuda/mmq/ggml-common.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_qwen4exp_profile.c ds4_qwen4exp.c $(LDLIBS)

test-qwen4exp-profile: tests/test_qwen4exp_profile
	./tests/test_qwen4exp_profile

tests/test_qwen4exp_ple: tests/test_qwen4exp_ple.c ds4_qwen4exp.c ds4_qwen4exp.h ds4_iq_tables.h cuda/mmq/ggml-common.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_qwen4exp_ple.c ds4_qwen4exp.c $(LDLIBS)

test-qwen4exp-ple: tests/test_qwen4exp_ple
	./tests/test_qwen4exp_ple

tests/test_qwen4exp_hc: tests/test_qwen4exp_hc.c ds4_qwen4exp.c ds4_qwen4exp.h ds4_iq_tables.h cuda/mmq/ggml-common.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_qwen4exp_hc.c ds4_qwen4exp.c $(LDLIBS)

test-qwen4exp-hc: tests/test_qwen4exp_hc
	./tests/test_qwen4exp_hc

tests/test_qwen4exp_mtp_ref: tests/test_qwen4exp_mtp_ref.c ds4_qwen4exp.c ds4_qwen4exp.h ds4_iq_tables.h cuda/mmq/ggml-common.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_qwen4exp_mtp_ref.c ds4_qwen4exp.c $(LDLIBS)

test-qwen4exp-mtp-ref: tests/test_qwen4exp_mtp_ref
	./tests/test_qwen4exp_mtp_ref

tests/test_qwen4exp_gdn: tests/test_qwen4exp_gdn.c ds4_qwen4exp.c ds4_qwen4exp.h ds4_iq_tables.h cuda/mmq/ggml-common.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_qwen4exp_gdn.c ds4_qwen4exp.c $(LDLIBS)

test-qwen4exp-gdn: tests/test_qwen4exp_gdn
	./tests/test_qwen4exp_gdn

tests/test_qwen4exp_moe: tests/test_qwen4exp_moe.c ds4_qwen4exp.c ds4_qwen4exp.h ds4_iq_tables.h cuda/mmq/ggml-common.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_qwen4exp_moe.c ds4_qwen4exp.c $(LDLIBS)

test-qwen4exp-moe: tests/test_qwen4exp_moe
	./tests/test_qwen4exp_moe

tests/test_qwen4exp_qsa: tests/test_qwen4exp_qsa.c ds4_qwen4exp.c ds4_qwen4exp.h ds4_iq_tables.h cuda/mmq/ggml-common.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_qwen4exp_qsa.c ds4_qwen4exp.c $(LDLIBS)

test-qwen4exp-qsa: tests/test_qwen4exp_qsa
	./tests/test_qwen4exp_qsa

tests/test_qwen4exp_loader.o: tests/test_qwen4exp_loader.c ds4.h
	$(CC) $(CFLAGS) -DDS4_TEST_HOOKS -DDS4_NO_GPU -I. -c -o $@ $<

tests/test_qwen4exp_loader: tests/test_qwen4exp_loader.o ds4_cpu_test_hooks.o ds4_qwen4exp.o ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_layer_pack.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

# Loader-only Qwen MTP predictor tests.  The production ds4.c is compiled in
# the private Vulkan object namespace with DS4_TEST_HOOKS so the real binder
# can be driven without creating a GPU session; only GGUF headers and a few
# F32 pages are touched.  This deliberately does not use
# ds4_cpu_test_hooks.o, whose DS4_NO_GPU build currently lags Vulkan-only
# symbols (see support_model stubs).
$(VULKAN_OBJ_DIR)/ds4_mtp_test_hooks.o: ds4.c ds4.h ds4_gpu.h ds4_gpu_mgpu.h ds4_layer_pack.h $(VULKAN_FLAGS_STAMP)
	@mkdir -p "$(@D)"
	$(CC) $(VULKAN_CFLAGS) -Wno-unused-function -DDS4_TEST_HOOKS -c -o $@ ds4.c

MTP_LOADER_TEST_CORE_OBJS := $(filter-out $(VULKAN_OBJ_DIR)/ds4.o,$(VULKAN_CORE_OBJS))

$(VULKAN_OBJ_DIR)/tests/test_qwen_mtp_loader.o: tests/test_qwen_mtp_loader.c ds4.h ds4_qwen4exp.h
	@mkdir -p "$(@D)"
	$(CC) $(VULKAN_CFLAGS) -DDS4_TEST_HOOKS -c -o $@ $<

tests/test_qwen_mtp_loader: $(VULKAN_OBJ_DIR)/tests/test_qwen_mtp_loader.o $(VULKAN_OBJ_DIR)/ds4_mtp_test_hooks.o $(MTP_LOADER_TEST_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ $^ $(VULKAN_LDLIBS)

test-qwen-mtp-loader: tests/test_qwen_mtp_loader
	./tests/test_qwen_mtp_loader

# AUDIT-2026-10-06 §8: PLE Q8_0 row decoder + geometry gate (CPU-only hooks
# from the DS4_TEST_HOOKS build of ds4.c; no GPU session).
$(VULKAN_OBJ_DIR)/tests/test_qwen_ple_q8.o: tests/test_qwen_ple_q8.c ds4.h
	@mkdir -p "$(@D)"
	$(CC) $(VULKAN_CFLAGS) -DDS4_TEST_HOOKS -c -o $@ $<

tests/test_qwen_ple_q8: $(VULKAN_OBJ_DIR)/tests/test_qwen_ple_q8.o $(VULKAN_OBJ_DIR)/ds4_mtp_test_hooks.o $(MTP_LOADER_TEST_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ $^ $(VULKAN_LDLIBS)

test-qwen-ple-q8: tests/test_qwen_ple_q8
	./tests/test_qwen_ple_q8

# Phase 2C real-target predictor session gate (leader/single-node).
$(VULKAN_OBJ_DIR)/tests/test_qwen_mtp_session.o: tests/test_qwen_mtp_session.c ds4.h
	@mkdir -p "$(@D)"
	$(CC) $(VULKAN_CFLAGS) -DDS4_TEST_HOOKS -c -o $@ $<

tests/test_qwen_mtp_session: $(VULKAN_OBJ_DIR)/tests/test_qwen_mtp_session.o $(VULKAN_OBJ_DIR)/ds4_mtp_test_hooks.o $(MTP_LOADER_TEST_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ $^ $(VULKAN_LDLIBS)

test-qwen-mtp-session: tests/test_qwen_mtp_session
	@test -n "$(DS4_QWEN_MODEL)" || { echo "set DS4_QWEN_MODEL=/path/to/Qwen shard 00001" >&2; exit 2; }
	./tests/test_qwen_mtp_session "$(DS4_QWEN_MODEL)"

test-qwen4exp-loader: tests/test_qwen4exp_loader
	./tests/test_qwen4exp_loader

tests/test_qwen4exp_output: tests/test_qwen4exp_output.c ds4_qwen4exp.c ds4_qwen4exp.h ds4_iq_tables.h cuda/mmq/ggml-common.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_qwen4exp_output.c ds4_qwen4exp.c $(LDLIBS)

test-qwen4exp-output: tests/test_qwen4exp_output
	./tests/test_qwen4exp_output

tests/test_qwen4exp_state: tests/test_qwen4exp_state.c ds4_qwen4exp.c ds4_qwen4exp.h ds4_iq_tables.h cuda/mmq/ggml-common.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_qwen4exp_state.c ds4_qwen4exp.c $(LDLIBS)

test-qwen4exp-state: tests/test_qwen4exp_state
	./tests/test_qwen4exp_state

tests/test_qwen_heads_partition: tests/test_qwen_heads_partition.c ds4_qwen4exp.c ds4_qwen4exp.h ds4_iq_tables.h cuda/mmq/ggml-common.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_qwen_heads_partition.c ds4_qwen4exp.c $(LDLIBS)

test-qwen-heads-partition: tests/test_qwen_heads_partition
	./tests/test_qwen_heads_partition

# A10 (AUDIT-2026-09-23): CPU-only contract tests for the TP A/B harness
# (fake ds4/ssh/dmesg; no GPU, no model, no network).
test-tp-harness:
	bash tests/test_tp_harness.sh

tests/test_qwen_pack_manifest: tests/test_qwen_pack_manifest.c ds4_qwen_pack.c ds4_qwen_pack.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_qwen_pack_manifest.c ds4_qwen_pack.c $(LDLIBS)

test-qwen-pack-manifest: tests/test_qwen_pack_manifest
	./tests/test_qwen_pack_manifest

tools/qwen_tp_pack: tools/qwen_tp_pack.c ds4_qwen_pack.c ds4_qwen_pack.h
	$(CC) $(CFLAGS) -I. -o $@ tools/qwen_tp_pack.c ds4_qwen_pack.c $(LDLIBS)

tests/test_qwen_pack_tool: tests/test_qwen_pack_tool.c ds4_qwen_pack.c ds4_qwen_pack.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_qwen_pack_tool.c ds4_qwen_pack.c $(LDLIBS)

tests/test_qwen_pack_loader: tests/test_qwen_pack_loader.c ds4_qwen_pack.c ds4_qwen_pack.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_qwen_pack_loader.c ds4_qwen_pack.c $(LDLIBS)

tests/test_iq4_kslice: tests/test_iq4_kslice.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ $^ $(VULKAN_LDLIBS)

tests/test_iq4_kslice.o: tests/test_iq4_kslice.c ds4_gpu.h
	$(CC) $(VULKAN_CFLAGS) -c -o $@ tests/test_iq4_kslice.c

test-iq4-kslice: tests/test_iq4_kslice
	./tests/test_iq4_kslice

tests/test_q6_compact_ssm_out: tests/test_q6_compact_ssm_out.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ tests/test_q6_compact_ssm_out.o $(VULKAN_CORE_OBJS) $(VULKAN_LDLIBS)

tests/test_q6_compact_ssm_out.o: tests/test_q6_compact_ssm_out.c ds4_gpu.h
	$(CC) $(VULKAN_CFLAGS) -c -o $@ tests/test_q6_compact_ssm_out.c

test-q6-compact-ssm-out: tests/test_q6_compact_ssm_out
	./tests/test_q6_compact_ssm_out

tests/test_qsa_head_ownership: tests/test_qsa_head_ownership.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ tests/test_qsa_head_ownership.o $(VULKAN_CORE_OBJS) $(VULKAN_LDLIBS)

tests/test_qsa_head_ownership.o: tests/test_qsa_head_ownership.c ds4_gpu.h
	$(CC) $(VULKAN_CFLAGS) -c -o $@ tests/test_qsa_head_ownership.c

test-qsa-head-ownership: tests/test_qsa_head_ownership
	./tests/test_qsa_head_ownership

tests/test_qsa_head_window: tests/test_qsa_head_window.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ tests/test_qsa_head_window.o $(VULKAN_CORE_OBJS) $(VULKAN_LDLIBS)

tests/test_qsa_head_window.o: tests/test_qsa_head_window.c ds4_gpu.h
	$(CC) $(VULKAN_CFLAGS) -c -o $@ tests/test_qsa_head_window.c

test-qsa-head-window: tests/test_qsa_head_window
	./tests/test_qsa_head_window

tests/test_iq4_kslice_q8: tests/test_iq4_kslice_q8.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ $^ $(VULKAN_LDLIBS)

tests/test_iq4_kslice_q8.o: tests/test_iq4_kslice_q8.c ds4_gpu.h
	$(CC) $(VULKAN_CFLAGS) -c -o $@ tests/test_iq4_kslice_q8.c

test-iq4-kslice-q8: tests/test_iq4_kslice_q8
	./tests/test_iq4_kslice_q8

tests/test_tp_expert_chain: tests/test_tp_expert_chain.o $(VULKAN_CORE_OBJS)
	$(CC) $(VULKAN_CFLAGS) -o $@ $^ $(VULKAN_LDLIBS)

tests/test_tp_expert_chain.o: tests/test_tp_expert_chain.c ds4_gpu.h ds4_qwen_pack.h
	$(CC) $(VULKAN_CFLAGS) -c -o $@ tests/test_tp_expert_chain.c

test-tp-expert-chain: tests/test_tp_expert_chain
	./tests/test_tp_expert_chain

test-qwen-pack-loader: tests/test_qwen_pack_loader
	./tests/test_qwen_pack_loader

test-qwen-pack-tool: tools/qwen_tp_pack tests/test_qwen_pack_tool
	./tests/test_qwen_pack_tool

tests/qwen4exp_gguf_inventory: tests/qwen4exp_gguf_inventory.c
	$(CC) $(CFLAGS) -I. -o $@ tests/qwen4exp_gguf_inventory.c

qwen4exp-gguf-inventory: tests/qwen4exp_gguf_inventory

ds4_cli_cpu.o: ds4_cli.c ds4.h ds4_ssd.h ds4_distributed.h ds4_help.h linenoise.h
	$(CC) $(CFLAGS) -DDS4_NO_GPU -c -o $@ ds4_cli.c

ds4_gpu_args_cpu.o: ds4_gpu_args.c ds4_gpu_args.h ds4_gpu_mgpu.h
	$(CC) $(CFLAGS) -DDS4_NO_GPU -c -o $@ ds4_gpu_args.c

ds4_server_cpu.o: ds4_server.c ds4.h ds4_ssd.h ds4_distributed.h ds4_help.h ds4_kvstore.h rax.h
	$(CC) $(CFLAGS) -DDS4_NO_GPU -c -o $@ ds4_server.c

ds4_bench_cpu.o: ds4_bench.c ds4.h ds4_ssd.h ds4_distributed.h ds4_help.h
	$(CC) $(CFLAGS) -DDS4_NO_GPU -c -o $@ ds4_bench.c

ds4_eval_cpu.o: ds4_eval.c ds4.h ds4_ssd.h ds4_distributed.h ds4_help.h
	$(CC) $(CFLAGS) -DDS4_NO_GPU -c -o $@ ds4_eval.c

ds4_agent_cpu.o: ds4_agent.c ds4.h ds4_ssd.h ds4_distributed.h ds4_help.h ds4_kvstore.h ds4_web.h linenoise.h
	$(CC) $(CFLAGS) -DDS4_NO_GPU -c -o $@ ds4_agent.c

ds4_metal.o: ds4_metal.m ds4_gpu.h $(METAL_SRCS)
	$(CC) $(OBJCFLAGS) -c -o $@ ds4_metal.m

ds4_cuda.o: ds4_cuda.cu ds4_gpu.h ds4_gpu_mgpu.h ds4_iq2_tables_cuda.inc cuda/mmq/ds4_mmq.h
	$(NVCC) $(NVCCFLAGS) -c -o $@ ds4_cuda.cu

# Vendored mmq pieces (see cuda/mmq/VENDOR.md).  ds4_mmq.cu transitively
# pulls in mmq.cuh which has heavy template instantiation -- each piece
# compiles in its own TU and links in.
cuda/mmq/ds4_ggml_stubs.o: cuda/mmq/ds4_ggml_stubs.cu cuda/mmq/ds4_ggml_stubs.h cuda/mmq/common.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 $(MMQ_INCLUDES) -c -o $@ $<

cuda/mmq/ds4_mmq.o: cuda/mmq/ds4_mmq.cu cuda/mmq/ds4_mmq.h cuda/mmq/ds4_mmq_d2r.cuh cuda/mmq/mmq.cuh cuda/mmq/common.cuh cuda/mmq/ds4_ggml_stubs.h cuda/mmq/quantize.cuh cuda/mmq/mmid.cuh cuda/mmq/vecdotq.cuh cuda/mmq/mma.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 $(MMQ_INCLUDES) -c -o $@ $<

cuda/mmq/ds4_mmq_d2r.o: cuda/mmq/ds4_mmq_d2r.cu cuda/mmq/ds4_mmq_d2r.cuh cuda/mmq/mmq.cuh cuda/mmq/common.cuh cuda/mmq/ds4_ggml_stubs.h cuda/mmq/vecdotq.cuh cuda/mmq/mma.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 $(MMQ_INCLUDES) -c -o $@ $<

cuda/mmq/quantize.o: cuda/mmq/quantize.cu cuda/mmq/quantize.cuh cuda/mmq/common.cuh cuda/mmq/ds4_ggml_stubs.h cuda/mmq/mmq.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 $(MMQ_INCLUDES) -c -o $@ $<

cuda/mmq/mmid.o: cuda/mmq/mmid.cu cuda/mmq/mmid.cuh cuda/mmq/common.cuh cuda/mmq/ds4_ggml_stubs.h
	$(NVCC) $(NVCCFLAGS) -std=c++17 $(MMQ_INCLUDES) -c -o $@ $<

cuda/mmq/mmvq.o: cuda/mmq/mmvq.cu cuda/mmq/mmvq.cuh cuda/mmq/common.cuh cuda/mmq/ds4_ggml_stubs.h cuda/mmq/quantize.cuh cuda/mmq/vecdotq.cuh cuda/mmq/unary.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 $(MMQ_INCLUDES) -c -o $@ $<

cuda/mmq/ds4_repack.o: cuda/mmq/ds4_repack.cu cuda/mmq/ds4_repack.h
	$(NVCC) $(NVCCFLAGS) -std=c++17 -c -o $@ $<

ds4_rocm.o: ds4_rocm.cu ds4_gpu.h ds4_iq2_tables_cuda.inc $(ROCM_SRCS)
	$(HIPCC) $(ROCM_CFLAGS) -c -o $@ ds4_rocm.cu

ds4_rocm_compat.o: ds4_rocm_compat.cu ds4_gpu.h ds4_gpu_mgpu.h ds4_gpu_args.h
	$(HIPCC) $(ROCM_CFLAGS) -c -o $@ ds4_rocm_compat.cu

ds4_rocm_unavailable.o: ds4_rocm_unavailable.cu
	$(HIPCC) $(ROCM_CFLAGS) -c -o $@ ds4_rocm_unavailable.cu

tests/cuda_long_context_smoke: tests/cuda_long_context_smoke.o ds4_cuda.o $(MMQ_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

tests/test_layer_pack.o: tests/test_layer_pack.c ds4_layer_pack.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

tests/test_layer_pack: tests/test_layer_pack.o ds4_layer_pack.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tests/test_gpu_args.o: tests/test_gpu_args.c ds4_gpu_args.h ds4_gpu_mgpu.h
	$(CC) $(CFLAGS) -I. -DDS4_NO_GPU -c -o $@ $<

tests/test_gpu_args: tests/test_gpu_args.o ds4_gpu_args_cpu.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

ds4_cpu_test_hooks.o: ds4.c ds4.h ds4_gpu.h ds4_gpu_mgpu.h ds4_layer_pack.h
	$(CC) $(CFLAGS) -Wno-unused-function -DDS4_NO_GPU -DDS4_TEST_HOOKS -c -o $@ ds4.c

tests/test_engine_mgpu_placement.o: tests/test_engine_mgpu_placement.c ds4.h ds4_gpu_mgpu.h ds4_layer_pack.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

tests/test_engine_mgpu_placement: tests/test_engine_mgpu_placement.o ds4_cpu_test_hooks.o ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_layer_pack.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

ifneq ($(UNAME_S),Darwin)
tests/test_gpu_xdev.o: tests/test_gpu_xdev.c ds4_gpu.h ds4_gpu_mgpu.h
	$(CC) $(CFLAGS) -I. -I$(CUDA_HOME)/include -c -o $@ $<

tests/test_gpu_xdev: tests/test_gpu_xdev.o ds4_cuda.o $(MMQ_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

tests/test_gpu_model_cache.o: tests/test_gpu_model_cache.c ds4_gpu.h
	$(CC) $(CFLAGS) -I. -I$(CUDA_HOME)/include -c -o $@ $<

tests/test_gpu_model_cache: tests/test_gpu_model_cache.o ds4_cuda.o $(MMQ_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

tests/test_gpu_lookup_cache_strict.o: tests/test_gpu_lookup_cache_strict.c ds4_gpu.h ds4_gpu_mgpu.h
	$(CC) $(CFLAGS) -I. -I$(CUDA_HOME)/include -c -o $@ $<

tests/test_gpu_lookup_cache_strict: tests/test_gpu_lookup_cache_strict.o ds4_cuda.o $(MMQ_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

ds4_cuda_test_hooks.o: ds4.c ds4.h ds4_gpu.h ds4_gpu_mgpu.h ds4_layer_pack.h
	$(CC) $(CFLAGS) -Wno-unused-function -DDS4_TEST_HOOKS -I$(CUDA_HOME)/include -c -o $@ ds4.c

tests/test_engine_mgpu_refusal.o: tests/test_engine_mgpu_refusal.c ds4.h ds4_gpu_mgpu.h
	$(CC) $(CFLAGS) -I. -I$(CUDA_HOME)/include -c -o $@ $<

tests/test_engine_mgpu_refusal: tests/test_engine_mgpu_refusal.o ds4_gpu_args.o ds4_kvstore.o rax.o $(CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

tests/test_engine_mgpu_runtime.o: tests/test_engine_mgpu_runtime.c ds4.h ds4_gpu_mgpu.h
	$(CC) $(CFLAGS) -DDS4_TEST_HOOKS -I. -I$(CUDA_HOME)/include -c -o $@ $<

tests/test_engine_mgpu_runtime: tests/test_engine_mgpu_runtime.o ds4_cuda_test_hooks.o ds4_gpu_args.o ds4_kvstore.o rax.o ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_cuda.o ds4_layer_pack.o $(MMQ_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

tests/test_engine_correctness.o: tests/test_engine_correctness.c ds4.h ds4_gpu_mgpu.h
	$(CC) $(CFLAGS) -I. -I$(CUDA_HOME)/include -c -o $@ $<

tests/test_engine_correctness: tests/test_engine_correctness.o ds4_gpu_args.o ds4_kvstore.o rax.o $(CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

tests/test_sampling.o: tests/test_sampling.c ds4.h
	$(CC) $(CFLAGS) -DDS4_TEST_HOOKS -I. -c -o $@ $<

tests/test_sampling: tests/test_sampling.o ds4_cuda_test_hooks.o ds4_gpu_args.o ds4_kvstore.o rax.o ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_cuda.o ds4_layer_pack.o $(MMQ_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

tests/test_cuda_session_batch.o: tests/test_cuda_session_batch.c ds4.h ds4_gpu_args.h ds4_gpu_mgpu.h
	$(CC) $(CFLAGS) -I. -I$(CUDA_HOME)/include -c -o $@ $<

tests/test_cuda_session_batch: tests/test_cuda_session_batch.o ds4_gpu_args.o ds4_kvstore.o rax.o $(CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

test-cuda-session-batch: tests/test_cuda_session_batch
	DS4_TEST_MODEL="$(DS4_TEST_MODEL)" ./tests/test_cuda_session_batch

tests/test_cuda_mixed_batch.o: tests/test_cuda_mixed_batch.c ds4.h ds4_gpu_args.h ds4_gpu_mgpu.h
	$(CC) $(CFLAGS) -DDS4_TEST_HOOKS -I. -I$(CUDA_HOME)/include -c -o $@ $<

tests/test_cuda_mixed_batch: tests/test_cuda_mixed_batch.o ds4_cuda_test_hooks.o ds4_gpu_args.o ds4_kvstore.o rax.o ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_cuda.o ds4_layer_pack.o $(MMQ_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

test-cuda-mixed-batch: tests/test_cuda_mixed_batch
	DS4_TEST_MODEL="$(DS4_TEST_MODEL)" ./tests/test_cuda_mixed_batch
endif

ds4_test: ds4_test.o ds4_help.o ds4_kvstore.o rax.o $(CORE_OBJS)
ifeq ($(UNAME_S),Darwin)
	$(CC) $(CFLAGS) -o $@ ds4_test.o ds4_help.o ds4_kvstore.o rax.o $(CORE_OBJS) $(METAL_LDLIBS)
else
	$(DS4_LINK) -o $@ ds4_test.o ds4_help.o ds4_kvstore.o rax.o $(CORE_OBJS) $(DS4_LINK_LIBS)
endif

ds4_agent_test: ds4_agent_test.o ds4_help.o ds4_web.o ds4_kvstore.o linenoise.o $(CORE_OBJS)
ifeq ($(UNAME_S),Darwin)
	$(CC) $(CFLAGS) -o $@ ds4_agent_test.o ds4_help.o ds4_web.o ds4_kvstore.o linenoise.o $(CORE_OBJS) $(METAL_LDLIBS)
else
	$(DS4_LINK) -o $@ ds4_agent_test.o ds4_help.o ds4_web.o ds4_kvstore.o linenoise.o $(CORE_OBJS) $(DS4_LINK_LIBS)
endif

test: ds4_test ds4_agent_test ds4-eval q4k-dot-test mxfp4-dot-test \
	tests/test_qwen_t4_grid_bound \
	tests/test_qwen4exp_profile \
	tests/test_qwen4exp_ple tests/test_qwen4exp_hc tests/test_qwen4exp_gdn tests/test_qwen4exp_moe tests/test_qwen4exp_qsa tests/test_qwen4exp_loader tests/test_qwen4exp_output tests/test_qwen4exp_state \
	tests/test_layer_pack tests/test_engine_mgpu_placement tests/test_gpu_args \
	$(SAMPLING_TEST) ds4 ds4-server ds4-bench ds4-agent tests/test_vulkan_parity
	./ds4-eval --self-test-extractors
	./tests/test_qwen_t4_grid_bound
	./tests/test_qwen4exp_profile
	./tests/test_qwen4exp_ple
	./tests/test_qwen4exp_hc
	./tests/test_qwen4exp_gdn
	./tests/test_qwen4exp_moe
	./tests/test_qwen4exp_qsa
	./tests/test_qwen4exp_loader
	./tests/test_qwen4exp_output
	./tests/test_qwen4exp_state
	./ds4_agent_test
	./ds4_test
	./tests/test_layer_pack
	./tests/test_engine_mgpu_placement
	./tests/test_gpu_args
	./tests/test_gpu_args_cli.sh
ifneq ($(UNAME_S),Darwin)
	./tests/test_sampling
endif
	./tests/test_vulkan_parity

dspark-acceptance: ds4
	DS4_DSPARK_MODEL="$(DS4_DSPARK_MODEL)" \
	DS4_DSPARK_SUPPORT="$(DS4_DSPARK_SUPPORT)" \
	sh tests/dspark_acceptance_fixture.sh

dspark-verify-depth: ds4_test
	@if [ ! -f "$(DS4_TEST_MODEL)" ]; then \
		echo "dspark-verify-depth: skipped, missing model $(DS4_TEST_MODEL)"; \
	elif [ ! -f "$(DS4_DSPARK_SUPPORT)" ]; then \
		echo "dspark-verify-depth: skipped, missing DSpark support $(DS4_DSPARK_SUPPORT)"; \
		echo "dspark-verify-depth: run ./download_model.sh ds4f-dspark or set DS4_DSPARK_SUPPORT=FILE"; \
	else \
		DS4_TEST_MODEL="$(DS4_TEST_MODEL)" DS4_TEST_DSPARK="$(DS4_DSPARK_SUPPORT)" ./ds4_test --dspark-verify-depth; \
	fi

mtp-verify-depth: ds4_test
	@if [ ! -f "$(DS4_TEST_MODEL)" ]; then \
		echo "mtp-verify-depth: skipped, missing model $(DS4_TEST_MODEL)"; \
	elif [ ! -f "$(DS4_TEST_MTP)" ]; then \
		echo "mtp-verify-depth: skipped, missing MTP support $(DS4_TEST_MTP)"; \
		echo "mtp-verify-depth: set DS4_TEST_MTP=FILE to a legacy support GGUF"; \
	else \
		DS4_TEST_MODEL="$(DS4_TEST_MODEL)" DS4_TEST_MTP="$(DS4_TEST_MTP)" ./ds4_test --mtp-verify-depth; \
	fi

q4k-dot-test: tests/test_q4k_dot.c
	$(CC) -O2 -Wall -Wextra -std=c99 -o tests/test_q4k_dot tests/test_q4k_dot.c -lm -pthread
	./tests/test_q4k_dot

mxfp4-dot-test: tests/test_mxfp4_dot.c
	$(CC) -O2 -Wall -Wextra -std=c99 -o tests/test_mxfp4_dot tests/test_mxfp4_dot.c -lm
	./tests/test_mxfp4_dot

clean:
	rm -f ds4 ds4-server ds4-bench ds4-eval ds4-agent ds4_cpu ds4_native ds4_server_test ds4_test ds4_agent_test tests/test_qwen4exp_profile tests/test_qwen4exp_ple tests/test_qwen4exp_hc tests/test_qwen4exp_gdn tests/test_qwen4exp_moe tests/test_qwen4exp_loader tests/test_qwen4exp_output tests/test_qwen4exp_state tests/test_qwen_heads_partition tests/test_qwen_pack_manifest tests/test_qwen_pack_tool tests/test_qwen_pack_loader tests/test_iq4_kslice tests/test_iq4_kslice_q8 tests/test_tp_expert_chain tools/qwen_tp_pack tests/qwen4exp_gguf_inventory gguf-tools/quality-testing/score_official gguf-tools/quality-testing/score_official.o speed-bench/metal_decode_schedule_bench speed-bench/metal_prefill_variant_bench speed-bench/*.o tests/test_q4k_dot tests/test_mxfp4_dot tests/test_mxfp4_metal tests/test_mxfp4_cuda tests/test_metal_session_batch tests/test_gpu_xdev tests/test_gpu_model_cache tests/test_gpu_lookup_cache_strict tests/test_engine_mgpu_refusal tests/test_engine_mgpu_runtime tests/test_engine_correctness tests/test_sampling tests/test_cuda_session_batch tests/test_cuda_mixed_batch tests/*.o *.o tests/cuda_long_context_smoke tests/cuda_long_context_smoke.o
