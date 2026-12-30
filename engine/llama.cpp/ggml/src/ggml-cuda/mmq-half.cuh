#pragma once

#include "common-context.cuh"
#include "mm.cuh"

// whether the products of the experts of a prompt block run in FP16, see mmq-half-kernel.cuh
bool ggml_cuda_experts_half_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion);

void ggml_cuda_experts_half(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion, cudaStream_t stream, const ggml_tensor * shares = nullptr, ggml_tensor * dst_sum = nullptr);

// experts-sum: the down matrix of the experts with the weighted sum behind it. Returns the number of nodes after i that it covers, or 0
int ggml_cuda_try_fuse_experts_sum(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i);
