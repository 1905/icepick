#pragma once

// The device code of top_k_rows_one, a header so that tools/cuda-5090/mm-check can run it on the CPU.

#include "common-launch.cuh"
#include "common-reduce.cuh"

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// The k largest values of each row in one job: top_k_radix_* need ten jobs, and five of them read all values. Here a block keeps the
// keys of its row in shared memory and does the four passes of 8 bits alone. The result has the same columns: all values above the
// threshold, then the ties with the lowest columns. The order is not specified, as for top_k_radix_gather.
static constexpr int TOP_K_ONE_NTHREADS = 512;
static constexpr int TOP_K_ONE_NBINS    = 256;

struct top_k_one_shared {
    int hist[TOP_K_ONE_NBINS];
    int warp_count[TOP_K_ONE_NTHREADS/32];
    int bin;
    int rank;
    int n_greater;
    int pad;
    uint32_t keys[4]; // ncols
};

static constexpr size_t top_k_one_nbytes_shared(const int ncols) {
    return sizeof(top_k_one_shared) + ncols*sizeof(uint32_t);
}

__launch_bounds__(TOP_K_ONE_NTHREADS, 1)
static __global__ void top_k_rows_one(const float * GGML_CUDA_RESTRICT src, int * GGML_CUDA_RESTRICT dst, const int ncols, const int k) {
    constexpr int NT     = TOP_K_ONE_NTHREADS;
    constexpr int nwarps = NT/WARP_SIZE;

    extern __shared__ int data_top_k_one[];
    top_k_one_shared & s = *(top_k_one_shared *) data_top_k_one;

    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    ggml_cuda_pdl_sync();
    src += int64_t(blockIdx.x)*ncols;
    dst += int64_t(blockIdx.x)*k;

    for (int col = tid; col < ncols; col += NT) {
        s.keys[col] = top_k_float_to_ordered(src[col]);
    }
    if (tid == 0) {
        s.n_greater = 0;
    }

    uint32_t prefix = 0;
    uint32_t mask   = 0;
    int      rank   = k; // of the threshold among the keys that begin with prefix
#pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < TOP_K_ONE_NBINS) {
            s.hist[tid] = 0;
        }
        __syncthreads();
        for (int col = tid; col < ncols; col += NT) {
            const uint32_t key = s.keys[col];
            if ((key & mask) == prefix) {
                atomicAdd(&s.hist[(key >> shift) & (TOP_K_ONE_NBINS - 1)], 1);
            }
        }
        __syncthreads();

        // the keys in this bin and in the bins above it, first in a warp of 32 bins
        const int count = tid < TOP_K_ONE_NBINS ? s.hist[tid] : 0;
        int above = count;
#pragma unroll
        for (int offset = 1; offset < WARP_SIZE; offset *= 2) {
            const int other = __shfl_down_sync(~0u, above, offset);
            above += lane + offset < WARP_SIZE ? other : 0;
        }
        if (lane == 0) {
            s.warp_count[warp] = above;
        }
        __syncthreads();
        for (int w = warp + 1; w < nwarps; ++w) {
            above += s.warp_count[w];
        }
        if (above >= rank && above - count < rank) { // one thread
            s.bin  = tid;
            s.rank = rank - (above - count);
        }
        __syncthreads();
        prefix |= (uint32_t) s.bin << shift;
        mask   |= (uint32_t) (TOP_K_ONE_NBINS - 1) << shift;
        rank    = s.rank;
        __syncthreads();
    }

    for (int col = tid; col < ncols; col += NT) {
        if (s.keys[col] > prefix) {
            dst[atomicAdd(&s.n_greater, 1)] = col;
        }
    }

    // the ties in the order of the columns
    int n_ties = 0;
    for (int col0 = 0; col0 < ncols && n_ties < rank; col0 += NT) {
        const int  col    = col0 + tid;
        const bool is_tie = col < ncols && s.keys[col] == prefix;
        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        if (lane == 0) {
            s.warp_count[warp] = ggml_cuda_popc(ties);
        }
        __syncthreads();
        int before = n_ties;
        for (int w = 0; w < nwarps; ++w) {
            before += w < warp ? s.warp_count[w] : 0;
            n_ties += s.warp_count[w];
        }
        __syncthreads();
        const int pos = before + ggml_cuda_popc(ties & ((ggml_cuda_thread_mask_t(1) << lane) - 1));
        if (is_tie && pos < rank) {
            dst[k - rank + pos] = col;
        }
    }
}

// The lists of top_k_rows_grouped_kernel (I32) and their masks (F16) in one job, 4 entries at a time: blocks of 4 cells, the extra cells
// of a group are a multiple of 4. The marks are in shared memory. One block per group, the same entries at the same places.
struct top_k_lists_params {
    const int32_t * top_k;  // [n_top, n_rows]
    const float   * score;  // [n_pick, n_rows]
    const int32_t * blocks; // [4, n_pick]
    const int32_t * extra;  // [n_extra, n_rows]
    int32_t       * list;   // [n_res, groups]
    half          * mask;   // [n_res, groups*n_group]

    int n_res;
    int n_rows;
    int n_kv;
    int n_group;
    int n_top;
    int n_pick;
    int n_extra;

    int64_t s_top_k;
    int64_t s_score;
    int64_t s_extra;
    int64_t s_list;
    int64_t s_mask;
};

static constexpr size_t top_k_lists_nbytes_shared(const int n_pick) {
    return (TOP_K_ONE_NTHREADS/32 + n_pick)*sizeof(uint32_t);
}

__launch_bounds__(TOP_K_ONE_NTHREADS, 1)
static __global__ void top_k_rows_lists(const top_k_lists_params p) {
    constexpr int NT     = TOP_K_ONE_NTHREADS;
    constexpr int nwarps = NT/WARP_SIZE;

    extern __shared__ int data_top_k_one[];
    int      * warp_count = data_top_k_one;
    uint32_t * rows_of    = (uint32_t *) data_top_k_one + nwarps;

    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const int row0 = blockIdx.x*p.n_group;

    int32_t * list = p.list + blockIdx.x*p.s_list;
    half    * mask = p.mask + row0*p.s_mask;

    // e: a multiple of 4. rows: for each cell, bit j is set if row j of the group sees it
    const auto emit = [&](const int e, const int4 cells, const uint4 rows) {
        const auto valid = [&](const int c) { return c >= 0 && c < p.n_kv; };
        const bool v0 = valid(cells.x), v1 = valid(cells.y), v2 = valid(cells.z), v3 = valid(cells.w);
        *(int4 *) (list + e) = make_int4(v0 ? cells.x : -1, v1 ? cells.y : -1, v2 ? cells.z : -1, v3 ? cells.w : -1);
        const uint32_t r0 = v0 ? rows.x : 0, r1 = v1 ? rows.y : 0, r2 = v2 ? rows.z : 0, r3 = v3 ? rows.w : 0;
#pragma unroll 1
        for (int j = 0; j < p.n_group; ++j) {
            // F16: 0 is 0x0000, -inf is 0xFC00
            *(uint2 *) (mask + j*p.s_mask + e) = make_uint2(
                ((r0 >> j) & 1 ? 0u : 0xFC00u) | ((r1 >> j) & 1 ? 0u : 0xFC000000u),
                ((r2 >> j) & 1 ? 0u : 0xFC00u) | ((r3 >> j) & 1 ? 0u : 0xFC000000u));
        }
    };

    ggml_cuda_pdl_sync();

    for (int i = tid; i < p.n_pick; i += NT) {
        rows_of[i] = 0;
    }
    __syncthreads();
    for (int i = tid; i < p.n_group*p.n_top; i += NT) {
        const int j   = i / p.n_top;
        const int row = row0 + j;
        if (row >= p.n_rows) {
            break;
        }
        const int pick = p.top_k[row*p.s_top_k + i % p.n_top];
        if (pick >= 0 && pick < p.n_pick && p.score[row*p.s_score + pick] > -INFINITY) {
            atomicOr(&rows_of[pick], 1u << j);
        }
    }
    __syncthreads();

    // the marked picks in their order
    int n_listed = 0;
    for (int i0 = 0; i0 < p.n_pick; i0 += NT) {
        const int      i    = i0 + tid;
        const uint32_t rows = i < p.n_pick ? rows_of[i] : 0;
        const ggml_cuda_thread_mask_t marked = ggml_cuda_ballot(rows != 0);
        if (lane == 0) {
            warp_count[warp] = ggml_cuda_popc(marked);
        }
        __syncthreads();
        int before = n_listed;
        for (int w = 0; w < nwarps; ++w) {
            before   += w < warp ? warp_count[w] : 0;
            n_listed += warp_count[w];
        }
        __syncthreads();
        if (rows != 0) {
            const int at = before + ggml_cuda_popc(marked & ((ggml_cuda_thread_mask_t(1) << lane) - 1));
            emit(4*at, ((const int4 *) p.blocks)[i], make_uint4(rows, rows, rows, rows));
        }
    }

    // each row's own extra cells, then the padding
    for (int i = tid; i < p.n_group*p.n_extra/4; i += NT) {
        int      cells[4];
        uint32_t rows [4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int j   = (4*i + c) / p.n_extra;
            const int row = row0 + j;
            cells[c] = row < p.n_rows ? p.extra[row*p.s_extra + (4*i + c) % p.n_extra] : -1;
            rows [c] = 1u << j;
        }
        emit(4*(n_listed + i), make_int4(cells[0], cells[1], cells[2], cells[3]), make_uint4(rows[0], rows[1], rows[2], rows[3]));
    }
    for (int i = n_listed + p.n_group*p.n_extra/4 + tid; i < p.n_res/4; i += NT) {
        emit(4*i, make_int4(-1, -1, -1, -1), make_uint4(0, 0, 0, 0));
    }
}
