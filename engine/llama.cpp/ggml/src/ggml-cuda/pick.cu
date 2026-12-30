#include "pick.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "../ggml-pick.h"

#include <algorithm>
#include <climits>

// the best value of a set of columns: idx is the lowest column that has it, INT_MAX if there is none
struct pick_state {
    float best = -INFINITY;
    int   idx  = INT_MAX;
    int   bad  = 0; // the best value occurs more than once, or there is a NaN
};

static __device__ __forceinline__ void pick_add(pick_state & s, const float v, const int col) {
    if (v > s.best || (v == s.best && s.idx == INT_MAX)) {
        s.best = v;
        s.idx  = col;
        s.bad &= 2;
    } else if (v == s.best) {
        s.bad |= 1;
        s.idx  = min(s.idx, col);
    }
    s.bad |= (v != v) ? 2 : 0;
}

// a and b are the states of disjoint columns, bit 0 of bad only counts for the value that wins
static __device__ __forceinline__ void pick_merge(pick_state & a, const pick_state & b) {
    const int nan = (a.bad | b.bad) & 2;
    if (b.idx != INT_MAX && (a.idx == INT_MAX || b.best > a.best)) {
        a = b;
    } else if (b.idx != INT_MAX && b.best == a.best) {
        a.idx  = min(a.idx, b.idx);
        a.bad |= 1;
    }
    a.bad |= nan;
}

static __device__ __forceinline__ void pick_reduce_warp(pick_state & s) {
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        pick_state o;
        o.best = ggml_cuda_shfl_xor(s.best, offset, WARP_SIZE);
        o.idx  = ggml_cuda_shfl_xor(s.idx,  offset, WARP_SIZE);
        o.bad  = ggml_cuda_shfl_xor(s.bad,  offset, WARP_SIZE);
        pick_merge(s, o);
    }
}

static constexpr int PICK_BLOCK_SIZE = 1024;
static constexpr int PICK_UNROLL     = 8;

// One block for each row. A block waits long for each read, so a thread requests PICK_UNROLL vectors of four values
// before it looks at the first one.
static __global__ void k_pick(const float * GGML_CUDA_RESTRICT x, int32_t * GGML_CUDA_RESTRICT dst, const int ncols, const int64_t s01, const bool unique) {
    ggml_cuda_pdl_sync();

    const int      row  = blockIdx.x;
    const float  * rowx = x + row*s01;
    const float4 * rowv = (const float4 *) rowx;
    const int      nvec = ncols/4;

    pick_state s;

    constexpr int step = PICK_BLOCK_SIZE*PICK_UNROLL;

    int first = 0;
    for (; first + step <= nvec; first += step) {
        float4 v[PICK_UNROLL];
#pragma unroll
        for (int k = 0; k < PICK_UNROLL; ++k) {
            v[k] = rowv[first + k*PICK_BLOCK_SIZE + threadIdx.x];
        }
#pragma unroll
        for (int k = 0; k < PICK_UNROLL; ++k) {
            const int col = 4*(first + k*PICK_BLOCK_SIZE + (int) threadIdx.x);
            pick_add(s, v[k].x, col + 0);
            pick_add(s, v[k].y, col + 1);
            pick_add(s, v[k].z, col + 2);
            pick_add(s, v[k].w, col + 3);
        }
    }
    for (int col = 4*first + threadIdx.x; col < ncols; col += PICK_BLOCK_SIZE) {
        pick_add(s, rowx[col], col);
    }

    pick_reduce_warp(s);

    constexpr int n_warps = PICK_BLOCK_SIZE/WARP_SIZE;
    static_assert(n_warps <= WARP_SIZE, "one warp must hold the results of all warps");

    __shared__ float shared_best[WARP_SIZE];
    __shared__ int   shared_idx [WARP_SIZE];
    __shared__ int   shared_bad [WARP_SIZE];

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    if (lane == 0) {
        shared_best[warp] = s.best;
        shared_idx [warp] = s.idx;
        shared_bad [warp] = s.bad;
    }

    __syncthreads();

    if (warp != 0) {
        return;
    }

    pick_state r;
    if (lane < n_warps) {
        r.best = shared_best[lane];
        r.idx  = shared_idx [lane];
        r.bad  = shared_bad [lane];
    }
    pick_reduce_warp(r);

    if (lane == 0) {
        if (unique) {
            dst[row] = r.bad || r.idx == INT_MAX ? -1 : r.idx;
        } else {
            dst[row] = r.idx == INT_MAX ? 0 : r.idx;
        }
    }
}

// The n_top highest values of a row in order, one block for each row. A copied passage gives 65 rows of 202,048 scores in a step of Muse Glimmer: without
// this the host gets all of them and looks for the best 64 of each row.
// 1. the highest value of each thread, 2. a bound that at least n_top threads reach, 3. a list of the values that reach it, 4. each value counts the better ones.
static constexpr int PICK_TOP_LIST = 1024; // a thread for each value
static constexpr int PICK_TOP_MAX  = 256;

template <typename F>
static __device__ __forceinline__ void pick_for_each(const float * rowx, const int ncols, const F & f) {
    const float4 * rowv = (const float4 *) rowx;
    const int      nvec = ncols/4;
    constexpr int  step = PICK_BLOCK_SIZE*PICK_UNROLL;

    int first = 0;
    for (; first + step <= nvec; first += step) {
        float4 v[PICK_UNROLL];
#pragma unroll
        for (int k = 0; k < PICK_UNROLL; ++k) {
            v[k] = rowv[first + k*PICK_BLOCK_SIZE + threadIdx.x];
        }
#pragma unroll
        for (int k = 0; k < PICK_UNROLL; ++k) {
            const int col = 4*(first + k*PICK_BLOCK_SIZE + (int) threadIdx.x);
            f(v[k].x, col + 0);
            f(v[k].y, col + 1);
            f(v[k].z, col + 2);
            f(v[k].w, col + 3);
        }
    }
    for (int col = 4*first + threadIdx.x; col < ncols; col += PICK_BLOCK_SIZE) {
        f(rowx[col], col);
    }
}

__launch_bounds__(PICK_BLOCK_SIZE, 1)
static __global__ void k_pick_top(const float * GGML_CUDA_RESTRICT x, int32_t * GGML_CUDA_RESTRICT dst, const int ncols, const int64_t s01, const int n_top) {
    __shared__ int   s_count[2][WARP_SIZE];
    __shared__ float s_val[PICK_TOP_LIST];
    __shared__ int   s_col[PICK_TOP_LIST];
    __shared__ int   s_n;

    ggml_cuda_pdl_sync();

    const float * rowx = x + int64_t(blockIdx.x)*s01;
    dst += int64_t(blockIdx.x)*2*n_top;

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    static_assert(PICK_BLOCK_SIZE/WARP_SIZE == WARP_SIZE, "one warp must hold the results of all warps");

    float best = -INFINITY;
    int   nan  = 0;
    pick_for_each(rowx, ncols, [&](const float v, const int) {
        best = v > best ? v : best;
        nan |= v != v;
    });
    if (threadIdx.x == 0) {
        s_n = 0;
    }
    const bool ok = __syncthreads_or(nan) == 0 && ncols >= n_top;

    // the number of threads with a value of at least t
    int turn = 0;
    const auto count = [&](const float t) {
        const int n = __popc(__ballot_sync(0xFFFFFFFFu, best >= t));
        if (lane == 0) {
            s_count[turn][warp] = n;
        }
        __syncthreads();
        const int sum = warp_reduce_sum<WARP_SIZE>(s_count[turn][lane]);
        turn ^= 1; // the others may still read this one
        return sum;
    };

    // all threads reach lo at the start, so that there are always at least n_top values
    float lo = -warp_reduce_max<WARP_SIZE>(-best);
    float hi =  warp_reduce_max<WARP_SIZE>( best);
    if (lane == 0) {
        s_val[warp]             = lo;
        s_val[warp + WARP_SIZE] = hi;
    }
    __syncthreads();
    lo = -warp_reduce_max<WARP_SIZE>(-s_val[lane]);
    hi =  warp_reduce_max<WARP_SIZE>( s_val[lane + WARP_SIZE]);
    __syncthreads(); // s_val is the list from here on
    if (ncols < PICK_BLOCK_SIZE) {
        lo = -INFINITY;
    } else {
        for (int i = 0; ok && i < 16; ++i) {
            const float t = 0.5f*lo + 0.5f*hi;
            const int   n = count(t);
            if (n >= n_top) {
                lo = t;
                if (n <= 2*n_top) {
                    break;
                }
            } else {
                hi = t;
            }
        }
    }

    if (ok && best >= lo) {
        pick_for_each(rowx, ncols, [&](const float v, const int col) {
            if (v >= lo) {
                const int l = atomicAdd(&s_n, 1);
                if (l < PICK_TOP_LIST) {
                    s_val[l] = v;
                    s_col[l] = col;
                }
            }
        });
    }
    __syncthreads();

    const int n = s_n;
    if (!ok || n > PICK_TOP_LIST) {
        if ((int) threadIdx.x < 2*n_top) {
            dst[threadIdx.x] = -1;
        }
        return;
    }
    const int l = threadIdx.x;
    if (l >= n) {
        return;
    }
    const float v    = s_val[l];
    const int   col  = s_col[l];
    int         rank = 0;
    for (int k = 0; k < n; ++k) {
        rank += s_val[k] > v || (s_val[k] == v && s_col[k] < col);
    }
    if (rank < n_top) {
        dst[rank]                    = col;
        ((float *) dst)[n_top + rank] = v;
    }
}

void ggml_cuda_pick(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_matrix(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_is_contiguous_rows(src0));
    // the kernel reads vectors of four values, a tensor starts at a multiple of 128 bytes but a view or a short row may not
    GGML_ASSERT((uintptr_t) src0->data % sizeof(float4) == 0 && (src0->nb[1] % sizeof(float4) == 0 || src0->ne[1] == 1));

    const int64_t ncols = src0->ne[0];
    const int64_t nrows = src0->ne[1];
    GGML_ASSERT(ncols <= INT32_MAX - PICK_BLOCK_SIZE);

    const int32_t mode = ggml_get_op_params_i32(dst, 0);
    if (mode == GGML_ARGMAX_TOP) {
        const int n_top = ggml_get_op_params_i32(dst, 1);
        GGML_ASSERT(n_top > 0 && n_top <= PICK_TOP_MAX && dst->ne[0] == 2*n_top);
        ggml_cuda_kernel_launch(k_pick_top,
                ggml_cuda_kernel_launch_params(dim3(nrows, 1, 1), dim3(PICK_BLOCK_SIZE, 1, 1), 0, ctx.stream()),
                (const float *) src0->data, (int32_t *) dst->data, (int) ncols, (int64_t) (src0->nb[1]/sizeof(float)), n_top);
        return;
    }
    GGML_ASSERT(mode == GGML_ARGMAX_UNIQUE || mode == GGML_ARGMAX_FIRST);

    ggml_cuda_kernel_launch(k_pick,
            ggml_cuda_kernel_launch_params(dim3(nrows, 1, 1), dim3(PICK_BLOCK_SIZE, 1, 1), 0, ctx.stream()),
            (const float *) src0->data, (int32_t *) dst->data, (int) ncols, (int64_t) (src0->nb[1]/sizeof(float)), mode == GGML_ARGMAX_UNIQUE);
}
