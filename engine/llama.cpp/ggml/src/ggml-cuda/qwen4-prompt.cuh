#pragma once

#include "common-context.cuh"

// The hyper-connection mixer of qwen4exp (Qwen4-35B-A3B) for prompt blocks of 256 tokens or more on an RTX 5090. qwen4.cu has the
// kernels for writing. The values are the same bit for bit as those of the single jobs.
// ICEPICK_OFF=prompt-mixer brings back the single jobs, ICEPICK_OFF=hc-inplace the residual update into new memory.

// tries to replace the nodes from i on by the jobs of a mixer, returns the number of nodes after i that they cover or 0
int ggml_cuda_try_fuse_qwen4_prompt(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i);

// the output of a gated delta net, in place of rms_norm_mul_sigmoid_f32. Returns whether it was launched (ICEPICK_OFF=prompt-norm-gate)
bool ggml_cuda_qwen4_prompt_norm_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * mul, const ggml_tensor * gate, ggml_tensor * out, float eps);

// dst = silu(x)*g or sigmoid(x)*g, in place of unary_gated_op_kernel. Returns whether it was launched (ICEPICK_OFF=prompt-gated)
bool ggml_cuda_qwen4_prompt_gated(ggml_backend_cuda_context & ctx, bool is_silu, const ggml_tensor * x, const ggml_tensor * g, ggml_tensor * dst);

// a product with Q8_0 weights [ne0 = 2048, 64 to 256 rows] whose src1 rows are ready. Returns whether it was launched (ICEPICK_OFF=q8-parts)
bool ggml_cuda_qwen4_prompt_mul_mat_parts(ggml_backend_cuda_context & ctx, const char * w, int64_t ne0, int64_t n_rows, int64_t row_bytes,
        const void * rows, int64_t n, float * dst, int64_t s_dst);

// whether the kernels here write the rows of node for the next matmuls in the layout of MMQ, if it is a part of a prompt block
bool ggml_cuda_qwen4_prompt_writes_rows(const ggml_tensor * node);

// marks the residual updates of prompt blocks that may take the memory of the old residual (called from graph_optimize)
void ggml_cuda_qwen4_prompt_optimize(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph);
