#pragma once

#include "common-context.cuh"
#include "mmq-config.cuh"

// The expert matrices of a prompt block with two thread blocks per SM: one reads weights while the other one multiplies.
// Same bits as mul_mat_q. false if this product is not supported or the kernel is switched off.
bool ggml_cuda_mul_mat_q_experts(const mmq_args & args, cudaStream_t stream);
