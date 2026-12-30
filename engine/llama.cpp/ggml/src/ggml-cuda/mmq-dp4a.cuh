#pragma once

#include "common-context.cuh"

// dp4a-t16: another kernel for Q4_K matrices with 2 to 16 rows of src1, see mmq-dp4a-kernel.cuh. Without it 2 and 3 rows go through mul_mat_vec_q (or muse_products) and
// 4 to 24 through the few-row MMQ. Not measured yet, so it is off: ICEPICK_ON=dp4a-t16 switches it on

// whether this kernel takes the matmul
bool ggml_cuda_dp4a_supported(const ggml_tensor * mm);

// n matmuls with the same src1 in one job
void ggml_cuda_mul_mat_q_dp4a(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, int n);
