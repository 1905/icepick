#pragma once

#include "common-context.cuh"

// GGML_OP_ARGMAX with a mode other than GGML_ARGMAX_ANY
void ggml_cuda_pick(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
