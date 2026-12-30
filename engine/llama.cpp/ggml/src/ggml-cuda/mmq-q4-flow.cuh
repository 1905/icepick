#pragma once

#include "common-context.cuh"
#include "mm.cuh"

// Own reading kernels for prompt blocks (256 rows and more) times Q4_K weights, in Muse Glimmer all matrices of a layer. qwen4-q4 has no plain matmul with Q4_K weights.
// Both add up in another order than mul_mat_q, so the bits are not the same and both are off by default:
// - ICEPICK_ON=q4-flow: exact weights, the rows of src1 rounded to 8 bits with a scale per 32 values as in mul_mat_q. The same error. See mmq-q4-flow-kernel.cuh
// - ICEPICK_ON=q4-int8: weights and rows as int8 with a scale per 128 values. Faster, about twice the error of
//   the arithmetic. See mmq-q4-int8-kernel.cuh. ICEPICK_ON=q4-int8-glu: only gate and up with their SwiGLU, the other matrices as q4-flow

// whether the kernel takes this MUL_MAT
bool ggml_cuda_q4_flow_supported(const ggml_tensor * mm);

// n <= MUSE_MAX_PRODUCTS supported MUL_MATs with the same src1 and weights of the same row length, whose results do not overlap
void ggml_cuda_op_mul_mat_q4_flow(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, int n);

// ICEPICK_ON=nv-int8: the same job with NVFP4 weights and 8-bit src1 (ggml_cuda_nv8_supported), in Muse Glimmer the matrices of the attention, as int8 with a scale per 128 values
// on both sides. About twice the error of the arithmetic of nv8-flow. Only 256 rows and more. false: nothing was launched
bool ggml_cuda_op_mul_mat_nv_int8(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, int n);

// up*src1, gate*src1 and their SwiGLU. false: nothing was launched
bool ggml_cuda_mul_mat_q4_flow_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * src1, ggml_tensor * glu, const ggml_cuda_mm_fusion_args_host & fusion);
