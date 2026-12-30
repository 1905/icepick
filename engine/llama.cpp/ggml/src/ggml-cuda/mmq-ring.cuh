#pragma once

#include "common-context.cuh"
#include "mmq-config.cuh"

// Matrix products with many columns (prompt blocks) where the next piece of both matrices is copied to shared memory while the
// current one is multiplied. Same bits as mul_mat_q. false if this product is not supported or the kernel is switched off.
bool ggml_cuda_mul_mat_q_ring(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
