#include "common-context.cuh"

// fill: the FILL that makes the weights, the kernels take its value and do not read src[2]
void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * fill = nullptr);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);
