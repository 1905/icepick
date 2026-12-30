#pragma once

#include "common.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "quantize.cuh"

// [TAG_CONVERT_SCRATCH] for elementwise kernels: store one q8_1 block, lane i of each group of 32 lanes holds value i of the block
// same arithmetic as quantize_q8_1, a block of zeros gives the padding that it writes
static __device__ __forceinline__ void ggml_cuda_store_q8_1(block_q8_1 * y, const int lane, const float xi) {
    const float amax = warp_reduce_max<QK8_1>(fabsf(xi));

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    const int sum = warp_reduce_sum<QK8_1, true>((int) q);

    y->qs[lane] = q;

    if (lane == 0) {
        y->ds = make_half2(d, d * sum);
    }
}

// HIP char4 can contain unsigned plain char. Q8_1 codes must be signed.
struct alignas(4) mmq_i8x4 { int8_t x, y, z, w; };
static_assert(sizeof(mmq_i8x4) == 4);

// Stores the 4 values xi of a thread, values [iu, iu + 4) of column g in a unit of 256 values, in the column group yg of the unit, see quantize.cuh for the layouts.
template <mmq_q8_1_ds_layout ds_layout, bool wmma>
static __device__ __forceinline__ void quantize_mmq_few_store(const float4 xi, int4 * yg, const int iu, const int g) {
    // the 32 values of a sub-block are held by 8 threads
    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
    amax = warp_reduce_max<8>(amax);

    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    mmq_i8x4 q;
    q.x = roundf(xi.x*d_inv);
    q.y = roundf(xi.y*d_inv);
    q.z = roundf(xi.z*d_inv);
    q.w = roundf(xi.w*d_inv);
    const float d = amax == 0.0f ? 0.0f : 1.0f / d_inv;

    [[maybe_unused]] float sum = 0.0f;
    if constexpr (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        sum = d*warp_reduce_sum<8, true>(q.x + q.y + q.z + q.w);
    }

    const int s = iu / QK8_1; // sub-block
    const int k = iu % QK8_1; // first value in sub-block

    if constexpr (wmma) {
        ggml_cuda_memcpy_1<4>((int *) yg + (s*MMQ_FEW_WMMA_NCOLS + g)*8 + k/4, &q);
        if (k == 0) {
            int * ds = (int *) (yg + 8*MMQ_FEW_WMMA_NCOLS*2) + (s*2 + g % 2)*8 + g/2;
            if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
                *(float *) ds = d;
            } else {
                *(half2 *) ds = make_half2(d, sum);
            }
        }
        return;
    }

    ggml_cuda_memcpy_1<4>((int *) (yg + (s/2)*WARP_SIZE + 4*g + (k % 16)/4) + 2*(s % 2) + k/16, &q);
    if (k == 0) {
        int4 * ds = yg + 4*WARP_SIZE + 4*(g/2) + s/2;
        if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
            ((float *) ds)[2*(s % 2) + g % 2] = d;
        } else {
            ((half2 *) ds)[2*(s % 2) + g % 2] = make_half2(d, sum);
        }
    }
}

// [TAG_CONVERT_SCRATCH] few-rows: a kernel that computes src1 of the few-row MMQ also writes it in the layout of that kernel. One type for each value of
// ggml_cuda_few_layout, a pointer to it counts in int4
struct ggml_cuda_few_ds4 { // GGML_CUDA_FEW_DS4
    int4 v;
};
struct ggml_cuda_few_nvfp4 { // GGML_CUDA_FEW_NVFP4_Q8
    int4 v;
};

// xi are the values [i0, i0 + 4) of row, 8 lanes next to each other hold the 32 values of a sub-block. Same arithmetic as quantize_mmq_few_q8_1.
// Columns of the last group that no row fills keep what is there: the matmul computes each column alone and does not write these.
static __device__ __forceinline__ void ggml_cuda_store_few(ggml_cuda_few_ds4 * rows, const float4 xi, const int i0, const int row, const int nrows) {
    const int ncg = (nrows + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
    int4 * yg = (int4 *) rows + (int64_t(i0/QK_K)*ncg + row/MMQ_FEW_NCOLS)*MMQ_FEW_Q8_1_INT4;
    quantize_mmq_few_store<MMQ_Q8_1_DS_LAYOUT_DS4, false>(xi, yg, i0 % QK_K, row % MMQ_FEW_NCOLS);
}

// The same rows as quantize_mmq_few_q8_1 with nvfp4_order. There a thread has the values 2m, 2m + 8, 2m + 1, 2m + 9 of 16 values and writes them as one word,
// here it has 4 values next to each other and writes each one to its place
static __device__ __forceinline__ void ggml_cuda_store_few(ggml_cuda_few_nvfp4 * rows, const float4 xi, const int i0, const int row, const int nrows) {
    const int ncg = (nrows + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
    const int g   = row % MMQ_FEW_NCOLS;
    int4 * yg = (int4 *) rows + (int64_t(i0/QK_K)*ncg + row/MMQ_FEW_NCOLS)*MMQ_FEW_Q8_1_INT4;

    const float amax  = warp_reduce_max<8>(fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w))));
    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    const float d     = amax == 0.0f ? 0.0f : 1.0f / d_inv;
    const float x[4]  = { xi.x, xi.y, xi.z, xi.w };

    const int iu = i0 % QK_K;
    const int s  = iu / QK8_1;
    const int k  = iu % QK8_1;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int p    = k % 16 + j;             // place in the 16 values
        const int m    = (p % 8)/2;              // the thread that has it there
        const int byte = 2*(p % 2) + p/8;
        int8_t * word = (int8_t *) ((int *) (yg + (s/2)*WARP_SIZE + 4*g + m) + 2*(s % 2) + k/16);
        word[byte] = roundf(x[j]*d_inv);
    }
    if (k == 0) {
        ((float *) (yg + 4*WARP_SIZE + 4*(g/2) + s/2))[2*(s % 2) + g % 2] = d;
    }
}
