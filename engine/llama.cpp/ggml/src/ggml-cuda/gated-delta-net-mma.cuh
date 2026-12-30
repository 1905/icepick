#pragma once

#include "common-context.cuh"

#include <cstdint>

// T: type of q, k and v (float or nv_bfloat16)
template <typename T>
struct ggml_cuda_gdn_mma_args {
    const T *     q;
    const T *     k;
    const T *     v;
    const float * g;
    const float * beta;
    const float * state;
    float *       dst;
    float *       state_out;

    int64_t H;
    int64_t H_k;
    int64_t n_tokens;
    int64_t n_seqs;
    int64_t rq3;
    // strides in elements
    int64_t sq1;
    int64_t sq2;
    int64_t sq3;
    int64_t sv1;
    int64_t sv2;
    int64_t sv3;
    int64_t sb1;
    int64_t sb2;
    int64_t sb3;
    float   scale;
    bool    eligible;
};

// true when ggml_cuda_gdn_mma_launch would run the chunked kernel for these args
template <typename T>
bool ggml_cuda_gdn_mma_supported(int device, const ggml_cuda_gdn_mma_args<T> & args);
template <typename T>
bool ggml_cuda_gdn_mma_launch(int device, const ggml_cuda_gdn_mma_args<T> & args, cudaStream_t stream);

// The inputs that gdn_chunks_prepare computes itself, see ggml_cuda_gated_delta_net_prologue: q and k are then the raw rows, beta the
// logits and g the alpha of the gate.
struct ggml_cuda_gdn_chunks_prologue {
    float         eps;
    float         qk_scale;
    const float * dt; // [H]
    const float * a;  // [H]

    // copy the first n_part tokens (at most 16) of k, v, g and beta, 0: no copies
    int     n_part;
    float * part_dst[4];
    int64_t part_nb2[4]; // token stride in floats
};

// Prompt blocks of one sequence: what does not depend on the state is computed for all chunks at the same time, then the chunks run
// one after the other. Same bits as ggml_cuda_gdn_mma_launch.
bool ggml_cuda_gdn_chunks_supported(int device, const ggml_cuda_gdn_mma_args<float> & args);
void ggml_cuda_gdn_chunks_launch(
    ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_mma_args<float> & args, const ggml_cuda_gdn_chunks_prologue * pro, cudaStream_t stream);
