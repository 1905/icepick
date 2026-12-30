#include "common-context.cuh"

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_top_k_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// whether the F16 mask op of the same selection can be computed together with the I32 list op
bool ggml_cuda_top_k_rows_with_mask_supported(const ggml_tensor * rows, const ggml_tensor * mask);
void ggml_cuda_op_top_k_rows_with_mask(ggml_backend_cuda_context & ctx, ggml_tensor * rows, const ggml_tensor * mask);

// the same for lists of a group of rows, on Blackwell (ICEPICK_OFF=lists-and-mask)
bool ggml_cuda_top_k_lists_supported(const ggml_tensor * rows, const ggml_tensor * mask);
void ggml_cuda_op_top_k_lists(ggml_backend_cuda_context & ctx, ggml_tensor * rows, const ggml_tensor * mask);
