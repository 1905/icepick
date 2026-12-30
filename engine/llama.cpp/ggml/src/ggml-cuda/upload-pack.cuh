#pragma once

#include "common.cuh"

// Copy host data to tensors with one job on the stream of the backend instead of one copy engine job for each tensor.
// The host memory is free when this returns. false if nothing was done: too many tensors, too large, or not whole words.
bool ggml_cuda_set_tensors_packed(ggml_backend_t backend, ggml_tensor * const * tensors, const void * const * data, int n_tensors);

// pinned host memory and device memory for the data on its way, freed with the backend
struct ggml_cuda_upload_ring;
void ggml_cuda_upload_ring_free(ggml_cuda_upload_ring * ring);
