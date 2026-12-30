#pragma once

#include "common-context.cuh"
#include "muse.cuh"

// nv8-flow: NVFP4 weights times a prompt block with 8-bit src1, in Muse Glimmer the matrices of the attention. Same bits as mul_mat_q. ICEPICK_OFF=nv8-flow
// whether a MUL_MAT can be computed by it
bool ggml_cuda_nv8_supported(const ggml_tensor * mm);
// n <= MUSE_MAX_PRODUCTS supported MUL_MATs with the same src1 and weights of the same row length, whose results do not overlap
void ggml_cuda_op_mul_mat_nv8(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, int n);
