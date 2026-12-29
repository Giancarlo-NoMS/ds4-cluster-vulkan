/* Diagnostic-only pipeline register dump for the Qwen selected rows4 family.
 * Creates the CONTROL / REG / HYB / F1c / selected pipelines and prints the
 * RADV executable statistics (VGPR/SGPR/LDS/spills/occupancy) via the same
 * ds4_vk_pipeline_dump_regs() used by the parity harness.  Not linked into
 * production; built standalone for the 19ms-gap audit (2026-09-03). */
#include <stdio.h>
#include <string.h>
#include "ds4_gpu.h"
#include "vulkan/vk_pipeline.h"
#include "vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows4_f32.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows4_reg.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows4_hyb.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_reg.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_q8_0_selected_rows4_hyb.spv.h"
#include "vulkan/shaders/spv/vk_matvec_iq4_nl_f32_selected_rows4.spv.h"
#include "vulkan/shaders/spv/vk_gdn_recurrence_decode.spv.h"
#include "vulkan/shaders/spv/vk_qwen_router_select.spv.h"

static void make(const unsigned char *spv, size_t len, const char *name) {
    VkPipeline p = ds4_vk_pipeline_get_named(spv, len, NULL, name);
    if (!p) fprintf(stderr, "FAILED to create %s\n", name);
}

int main(void) {
    if (!ds4_gpu_init()) { fprintf(stderr, "init failed\n"); return 1; }
    make(vk_matvec_iq2_xs_q8_k_selected_spv,
         vk_matvec_iq2_xs_q8_k_selected_spv_len, "iq2_selected");
    make(vk_matvec_iq2_xs_q8_k_selected_rows4_spv,
         vk_matvec_iq2_xs_q8_k_selected_rows4_spv_len, "iq2_rows4_CTRL");
    make(vk_matvec_iq2_xs_q8_k_selected_rows4_f32_spv,
         vk_matvec_iq2_xs_q8_k_selected_rows4_f32_spv_len, "iq2_rows4_F1c_f32");
    make(vk_matvec_iq2_xs_q8_k_selected_rows4_reg_spv,
         vk_matvec_iq2_xs_q8_k_selected_rows4_reg_spv_len, "iq2_rows4_REG");
    make(vk_matvec_iq2_xs_q8_k_selected_rows4_hyb_spv,
         vk_matvec_iq2_xs_q8_k_selected_rows4_hyb_spv_len, "iq2_rows4_HYB");
    make(vk_matvec_iq4_nl_q8_0_selected_spv,
         vk_matvec_iq4_nl_q8_0_selected_spv_len, "iq4_selected");
    make(vk_matvec_iq4_nl_q8_0_selected_rows4_spv,
         vk_matvec_iq4_nl_q8_0_selected_rows4_spv_len, "iq4_rows4_CTRL");
    make(vk_matvec_iq4_nl_q8_0_selected_rows4_reg_spv,
         vk_matvec_iq4_nl_q8_0_selected_rows4_reg_spv_len, "iq4_rows4_REG");
    make(vk_matvec_iq4_nl_q8_0_selected_rows4_hyb_spv,
         vk_matvec_iq4_nl_q8_0_selected_rows4_hyb_spv_len, "iq4_rows4_HYB");
    make(vk_matvec_iq4_nl_f32_selected_rows4_spv,
         vk_matvec_iq4_nl_f32_selected_rows4_spv_len, "iq4_rows4_F32_64L");
    make(vk_gdn_recurrence_decode_spv, vk_gdn_recurrence_decode_spv_len,
         "gdn_recurrence_decode");
    make(vk_qwen_router_select_spv, vk_qwen_router_select_spv_len,
         "qwen_router_select");
    ds4_vk_pipeline_dump_regs();
    ds4_gpu_cleanup();
    return 0;
}