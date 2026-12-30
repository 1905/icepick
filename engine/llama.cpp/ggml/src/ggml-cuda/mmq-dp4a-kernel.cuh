#pragma once

// dp4a-t16: Q4_K weights times 2 to 16 rows of src1 with DP4A in place of the tensor cores. A step of Muse Glimmer that checks a draft has 4, 8 or 16 rows.
// The layout of the work is that of k_dp4a_t16_q4k in Tundra (https://github.com/alesha-pro/Tundra, engine/src/glimmer/glimmer_dp4a_t16.cuh), written anew for the
// types of ggml and for several matrices in one job:
//   Copyright (c) 2026 Niko1221 and the Strata contributors
//   Copyright (c) 2026 Alexey Fateev (alesha-pro)
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the
//   Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
//   Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright notice and this permission
//   notice shall be included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
//   INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
//   HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
//   SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
// A header so that tools/cuda-5090/mm-check can run it on the CPU.

#include "common-launch.cuh"
#include "common-math.cuh"
#include "muse.cuh"
#include "vecdotq.cuh"

static constexpr int DP4A_NTHREADS  = 128;
static constexpr int DP4A_OCCUPANCY = 4;  // blocks per SM: 128 registers per thread, 9 KiB of shared memory per block
static constexpr int DP4A_MAX_ROWS  = 16; // of src1
static constexpr int DP4A_NARROW    = 512; // matrices with up to so many rows in total: 4 rows per block and not 16, else most SMs have no work
static constexpr int DP4A_WORDS     = QK_K/QK8_1*(int) (sizeof(block_q8_1)/sizeof(int)); // of a row of src1 for 256 values
static_assert(sizeof(block_q8_1) == 36 && offsetof(block_q8_1, qs) == 4 && DP4A_WORDS == 72, "a block is the scale and the scaled sum as halves, then 32 values");
static_assert(sizeof(block_q4_K) == 9*16 && offsetof(block_q4_K, scales) == 4 && offsetof(block_q4_K, qs) == 16, "a block is one piece of 16 bytes with the scales and 8 with the values");

static constexpr __host__ __device__ int dp4a_rows_per_block(const bool narrow) {
    return narrow ? DP4A_NTHREADS/WARP_SIZE : DP4A_NTHREADS/8;
}

// 8 lanes work on a row of the weights, each has 32 of its 256 values. narrow: the four groups of 8 lanes of a warp have the same row and share the columns, else each
// has a row of its own and all columns. The sum of a result is the same in both: over k for each lane, then over the 8 lanes
template <int NT, bool narrow>
__launch_bounds__(DP4A_NTHREADS, DP4A_OCCUPANCY)
static __global__ void mul_mat_q4_K_dp4a(const ggml_cuda_products p, const block_q8_1 * y, const int nunits, const int ncols, const int stride_col_y) {
    static_assert(NT == 4 || NT == 8 || NT == 16, "bad number of columns");
    constexpr int NG      = narrow ? 4 : 1; // groups of lanes that share the columns
    constexpr int nc      = NT/NG;
    constexpr int n_load  = DP4A_NTHREADS/NT; // threads that copy a column
    constexpr int n_block = dp4a_rows_per_block(narrow);

    int begin;
    const int m     = ggml_cuda_products_find(p, blockIdx.x, begin);
    const int tid   = WARP_SIZE*threadIdx.y + threadIdx.x;
    const int lane  = threadIdx.x;
    const int s     = lane % 8;                 // the 32 values of this lane
    const int first = narrow ? 0 : lane - s;    // the lane with the scales of this row
    const int col0  = narrow ? lane/8 : 0;
    const int row   = (blockIdx.x - begin)*n_block + (narrow ? threadIdx.y : tid/8);
    const bool valid = row < p.nrows[m];        // the last block of a matrix can have fewer rows
    const int4 * x  = (const int4 *) p.x[m] + int64_t(valid ? row : 0)*nunits*9;
    const int  c_ld = tid/n_load;               // the column that this thread copies, and its first word
    const int  w_ld = tid%n_load;
    const int * y_c = (const int *) (y + int64_t(c_ld)*stride_col_y);

    // two units: a barrier per unit also keeps the one before from being written while it is read
    __shared__ int tile[2][NT][DP4A_WORDS];

    ggml_cuda_pdl_sync();

    float sum[nc] = { 0.0f };
#pragma unroll 1
    for (int iu = 0; iu < nunits; ++iu) {
        int4 hdr = make_int4(0, 0, 0, 0);
        int4 q   = make_int4(0, 0, 0, 0);
        if (valid && lane == first) {
            hdr = x[0];
        }
        if (valid && (!narrow || lane < 8)) {
            q = x[1 + s];
        }
        x += 9;

        int (&t)[NT][DP4A_WORDS] = tile[iu % 2];
#pragma unroll
        for (int w0 = 0; w0 < DP4A_WORDS; w0 += n_load) {
            const int w = w0 + w_ld;
            if (w < DP4A_WORDS) {
                t[c_ld][w] = c_ld < ncols ? y_c[w] : 0;
            }
        }
        y_c += DP4A_WORDS;

        const int scales[3] = { __shfl_sync(0xFFFFFFFF, hdr.y, first), __shfl_sync(0xFFFFFFFF, hdr.z, first), __shfl_sync(0xFFFFFFFF, hdr.w, first) };
        const int dm_bits   =   __shfl_sync(0xFFFFFFFF, hdr.x, first);
        const float2 dm = __half22float2(*(const half2 *) &dm_bits);
        const int   k   = s/4, shift = 8*(s % 4);
        const int   sc  = ((k == 0 ? unpack_scales_q45_K(scales, 0) : unpack_scales_q45_K(scales, 1)) >> shift) & 0xFF;
        const int   mn  = ((k == 0 ? unpack_scales_q45_K(scales, 2) : unpack_scales_q45_K(scales, 3)) >> shift) & 0xFF;
        const float d_x = dm.x*sc;
        const float m_x = dm.y*mn;

        // 64 values lie in 32 bytes: the first 32 in the low 4 bits, the others in the high ones. Two lanes loaded 16 bytes each
        const int src = first + (s & ~1);
        const int hi  = 4*(s % 2);
        const int qw[4] = { q.x, q.y, q.z, q.w };
        int v[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i + 0] = (__shfl_sync(0xFFFFFFFF, qw[i], src + 0) >> hi) & 0x0F0F0F0F;
            v[i + 4] = (__shfl_sync(0xFFFFFFFF, qw[i], src + 1) >> hi) & 0x0F0F0F0F;
        }
        __syncthreads();

#pragma unroll
        for (int c = 0; c < nc; ++c) {
            const int * b = &t[col0 + c*NG][9*s];
            const float2 ds = __half22float2(*(const half2 *) b); // the scale, and the scaled sum of the 32 values, as in vec_dot_q4_K_q8_1
            int dot = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot = ggml_cuda_dp4a(v[i], b[1 + i], dot);
            }
            sum[c] += d_x*ds.x*float(dot);
            sum[c] -= m_x*ds.y;
        }
    }

    ggml_cuda_pdl_lc();

    float * dst = p.dst[m];
#pragma unroll
    for (int c = 0; c < nc; ++c) {
#pragma unroll
        for (int d = 4; d > 0; d /= 2) {
            sum[c] += __shfl_xor_sync(0xFFFFFFFF, sum[c], d);
        }
        const int col = col0 + c*NG;
        if (s == 0 && valid && col < ncols) {
            dst[int64_t(col)*p.stride_col_dst[m] + row] = sum[c];
        }
    }
}
