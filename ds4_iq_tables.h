/*
 * Host copies of the IQ lookup tables used by the CPU reference kernels.
 *
 * ggml-common.h is shared by the CUDA MMQ implementation and exposes its
 * tables through GGML_COMMON_IMPL_C.  Keep the canonical table data there;
 * this small wrapper only renames the three symbols already owned by ds4.c
 * so the header can be included without duplicate definitions.
 */
#ifndef DS4_IQ_TABLES_H
#define DS4_IQ_TABLES_H

#define GGML_COMMON_IMPL_C
#define kmask_iq2xs ds4_ggml_kmask_iq2xs
#define ksigns_iq2xs ds4_ggml_ksigns_iq2xs
#define iq2xxs_grid ds4_ggml_iq2xxs_grid
#include "cuda/mmq/ggml-common.h"
#undef iq2xxs_grid
#undef ksigns_iq2xs
#undef kmask_iq2xs
#undef GGML_COMMON_IMPL_C
#undef GGML_COMMON_IMPL
#undef GGML_TABLE_BEGIN
#undef GGML_TABLE_END

#endif
