#pragma once

#include "common-context.cuh"
#include "mmq-config.cuh"

// fp4-flow: own reading kernel for prompt blocks (256 rows and more) times NVFP4 weights with 4-bit inputs, in Muse Glimmer the feed-forward part. See mmq-fp4-flow-kernel.cuh.
// It takes the rows of src1 as quantize_mmq_fp4_cuda writes them for mul_mat_q, so every product is the same. The tiles are cut at other places of k, so sums can differ in the last bits:
// off by default, ICEPICK_ON=fp4-flow
// false: nothing was launched
bool ggml_cuda_mul_mat_q_fp4_flow(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
