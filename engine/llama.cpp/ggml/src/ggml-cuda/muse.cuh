#pragma once

#include "common-context.cuh"

// Joined jobs for Muse Glimmer (Q4_K or NVFP4 weights in plain matmuls, 2 key/value heads of 128 values). qwen4-q4 has no plain matmul with such weights, so nothing here
// can match its graph. Switch it off with ICEPICK_OFF=join-products

// move the matmuls that read the same rows next to the first of them: queries, values, keys and the gate of a layer (called from graph_optimize, before the memory is planned)
void ggml_cuda_muse_optimize(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph);

// returns the number of nodes after i that the joined job computes, or 0
int ggml_cuda_try_fuse_muse(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i);

// up to MUSE_MAX_PRODUCTS matrices with the same row length that multiply the same rows of src1. The blocks of all matrices are one launch
static constexpr int MUSE_MAX_PRODUCTS = 4;
struct ggml_cuda_products {
    const char *  x[MUSE_MAX_PRODUCTS];
    const float * scale[MUSE_MAX_PRODUCTS]; // the scale of an NVFP4 matrix, or nullptr
    float *       dst[MUSE_MAX_PRODUCTS];
    int          nrows[MUSE_MAX_PRODUCTS];
    int          end[MUSE_MAX_PRODUCTS];   // the first block behind this matrix. The last matrix has the last block of the grid, unused places too
    int          stride_col_dst[MUSE_MAX_PRODUCTS];
};

// describes n matmuls for blocks of rows_per_block rows, returns the number of blocks
int ggml_cuda_products_init(ggml_cuda_products & p, ggml_tensor * const * nodes, int n, int rows_per_block);

// for the kernels: the matrix of a block, and its first block
static __device__ __forceinline__ int ggml_cuda_products_find(const ggml_cuda_products & p, const int block, int & begin) {
    int m = 0;
    begin = 0;
#pragma unroll
    for (int k = 0; k < MUSE_MAX_PRODUCTS - 1; ++k) {
        if (block >= p.end[k]) {
            m     = k + 1;
            begin = p.end[k];
        }
    }
    return m;
}

// mmq-few.cu: 4 to 24 rows
bool ggml_cuda_mul_mat_q_few_joined_ok(ggml_tensor * const * nodes, int n);
void ggml_cuda_mul_mat_q_few_joined(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, int n);
