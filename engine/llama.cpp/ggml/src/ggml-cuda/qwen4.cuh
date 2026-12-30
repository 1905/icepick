#pragma once

#include "common-context.cuh"

// Own kernels for the hyper-connection mixer of qwen4exp (Qwen4-35B-A3B) on an RTX 5090. A mixer has 4 streams of 2048
// values, a down matrix of 8192 x 260 and an up matrix of 256 x 8192. The kernels take 1 to 5 rows, the cases of writing,
// and give the same bits as the single jobs. ICEPICK_OFF=mixer switches all of them off,
// mixer-in the first half, mixer-down the down matmul and mixer-up the second half of a mixer.

// tries to replace the nodes from i on by one job, returns the number of nodes after i that it covers or 0
int ggml_cuda_try_fuse_qwen4(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i);

// the down matmul of a mixer in place of mul_mat_vec_q or, with 5 rows, of mul_mat_q_few. Returns whether it was launched
bool ggml_cuda_qwen4_try_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// keeps the inputs of the joined jobs alive until their last output, so that no output can overlap them
void ggml_cuda_qwen4_add_alloc_deps(ggml_cgraph * cgraph, int i, ggml_backend_graph_optimize_params * params);

// logs how many jobs were joined since the start
void ggml_cuda_qwen4_log_counts();
