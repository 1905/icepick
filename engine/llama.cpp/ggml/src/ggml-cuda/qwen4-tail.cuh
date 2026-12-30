#pragma once

#include "common-context.cuh"

// Own kernels for the small jobs between the large matmuls of qwen4exp (Qwen4-35B-A3B) on an RTX 5090, for 1 to 5 rows, the
// cases of writing. They give the same bits as the single jobs. Each has a name for ICEPICK_OFF, see qwen4-tail.cu.

// tries to replace the nodes from i on by one job, returns the number of nodes after i that it covers or 0
int ggml_cuda_try_fuse_qwen4_tail(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i);

// puts the nodes of the joined jobs side by side and keeps their inputs alive until their last output
void ggml_cuda_qwen4_tail_optimize(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// for tests: switches all of them off or on again, for graphs that are split and computed afterwards
void ggml_cuda_qwen4_tail_set_off(bool off);

// logs how many jobs were joined since the start and frees what belongs to the context, at its end
void ggml_cuda_qwen4_tail_end(const ggml_backend_cuda_context * ctx);
