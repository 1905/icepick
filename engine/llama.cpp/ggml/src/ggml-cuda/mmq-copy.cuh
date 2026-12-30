#pragma once

#include "common-context.cuh"
#include "mm.cuh"

// copy-rows: own kernels for Q4_K matrices with 25 to 72 rows of src1, see mmq-copy-kernel.cuh. A step of Muse Glimmer that checks 64 copied tokens has 65 rows.
// The bits are those of mul_mat_q. qwen4-q4 has no plain matmul with Q4_K weights. Switch it off with ICEPICK_OFF=copy-rows

// whether these kernels take the matmul (or its fusion with a gate and a SwiGLU)
bool ggml_cuda_copy_rows_supported(const ggml_tensor * mm);

// n matmuls with the same src1 in one job
void ggml_cuda_mul_mat_q_copy(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, int n);

// up*src1, gate*src1 and their GLU. false: nothing was launched, mul_mat_q has to do it
bool ggml_cuda_mul_mat_q_copy_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * src1, ggml_tensor * glu, const ggml_cuda_mm_fusion_args_host & fusion);
