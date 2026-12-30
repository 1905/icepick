#pragma once

#include "common-context.cuh"
#include "../ggml-icepick.h"

// The kernels of Icepick were written for the RTX 5090 (compute capability 12.0). Those that need only mma.sync, ldmatrix and cp.async also run on Ampere (8.6)
// and Ada (8.9): the same 99 KiB of shared memory for a block, 64K registers per SM and 32 lanes per warp. What depends on the number of SMs reads it from the device.
// Not for DGX Spark (12.1), which has its own tuning, and not for Rubin.
// ICEPICK_OFF=ampere-kernels: Ampere and Ada go back to the kernels of upstream, all at once. Each family has a switch of its own too, the same one as on the RTX 5090.
static inline bool ggml_cuda_icepick_ampere_ada(const int cc) {
    static const bool off = icepick_off("ampere-kernels");
    return !off && (cc == GGML_CUDA_CC_AMPERE_GA10X || cc == GGML_CUDA_CC_ADA_LOVELACE);
}

static inline bool ggml_cuda_icepick_card(const int cc) {
    return cc == GGML_CUDA_CC_BLACKWELL || ggml_cuda_icepick_ampere_ada(cc);
}

// shared memory that a kernel asks for at launch
static inline bool ggml_cuda_fits_smem(const size_t nbytes_shared) {
    return nbytes_shared <= ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo;
}
