#pragma once

// The device code of mmq-experts.cu, a header so that tools/cuda-5090/mm-check can run it on the CPU.

#include "mmq.cuh"

// mul_mat_q is compiled for one block per SM and takes up to 255 registers per thread, which is the whole register file of an SM.
// With narrow tiles most of them only hold loads and products that could be done one after the other. The limit of 128
// registers lets two blocks run at the same time. The work of a block is the same as in mul_mat_q with one tile per block.
template <ggml_type type, int J, bool has_fusion>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(type, J, false, GGML_PREC_Q8), 2)
static __global__ void mul_mat_q_experts(
        const char * __restrict__ x, const char * __restrict__ x_gate, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, void * __restrict__ dst, const ggml_glu_op glu_op, const float glu_limit,
        const int blocks_per_ne00, const int nrows_x, const int stride_row_x, const int ncols_y, const int stride_col_dst,
        const int stride_channel_x, const ggml_type type_dst, const bool prefetch) {
    constexpr bool fallback = false;
    constexpr int  warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int  nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int  I         = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int  I_dst     = has_fusion ? I/2 : I; // the fused kernel writes the GLU of I/2 up rows and I/2 gate rows per tile
    static_assert(J <= nwarps*warp_size, "one thread per column");

    const ggml_cuda_mm_id_tile_spec ts = tile_spec[blockIdx.x];
    const int it = blockIdx.y;
    if (ts.col_low == ts.col_high) {
        return;
    }

    extern __shared__ int ids_dst_shared[]; // at the beginning of shared memory, as in mul_mat_q
    const int tid = threadIdx.y*warp_size + threadIdx.x;
    if (tid < J) {
        ids_dst_shared[tid] = ids_dst[ts.col_low + tid];
    }
    __syncthreads();

    const int offset_x = ts.expert*stride_channel_x + it*I_dst*stride_row_x;
    const int offset_y = ts.col_low*(sizeof(block_q8_1_mmq)/sizeof(int));

    mul_mat_q_process_tile<type, J, fallback, /*fixup =*/ false, GGML_PREC_Q8, has_fusion>(
        x, x_gate, offset_x, y + offset_y, ids_dst_shared, dst, it*I_dst, nullptr, nullptr, glu_op, glu_limit, nullptr, nullptr,
        stride_row_x, ncols_y, stride_col_dst, nrows_x - it*I_dst - 1, ts.col_high - ts.col_low, 0, blocks_per_ne00, type_dst, prefetch);
}
